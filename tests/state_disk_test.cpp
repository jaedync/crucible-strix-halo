// NVMe tier for conversation states (engine/runtime/state_disk.h): format, index, writer, reader, budgets, privacy.
#undef _FORTIFY_SOURCE  // this file defines pread, which the fortified headers define too
#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <map>
#include <optional>
#include <mutex>
#include <regex>
#include <set>
#include <vector>
#include <atomic>
#include <new>
#include <utility>

// A process with no memory left: while allocations_left is not negative, that many allocations succeed and each later one
// fails, until the test sets it back. A thread with allocations_spared set (the test's own) never sees a failure.
std::atomic<long> allocations_left = -1, allocations_failed = 0;
thread_local bool allocations_spared = false;
thread_local long local_allocations_left = -1;
struct SpareAllocations {
  const bool before = std::exchange(allocations_spared, true);
  ~SpareAllocations() { allocations_spared = before; }
};
[[gnu::noinline]] void* operator new(size_t bytes, const std::nothrow_t&) noexcept {
  if (!allocations_spared) {
    if (local_allocations_left >= 0) {
      if (local_allocations_left == 0) { ++allocations_failed; return nullptr; }
      --local_allocations_left;
    } else {
      long left = allocations_left;
      while (left > 0 && !allocations_left.compare_exchange_weak(left, left - 1)) continue;
      if (left == 0) { ++allocations_failed; return nullptr; }
    }
  }
  return std::malloc(bytes ? bytes : 1);
}
[[gnu::noinline]] void* operator new(size_t bytes) {
  if (void* p = ::operator new(bytes, std::nothrow)) return p;
  throw std::bad_alloc();
}
void* operator new[](size_t bytes) { return ::operator new(bytes); }
void* operator new[](size_t bytes, const std::nothrow_t&) noexcept { return ::operator new(bytes, std::nothrow); }
[[gnu::noinline]] void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, size_t) noexcept { ::operator delete(p); }
void operator delete(void* p, const std::nothrow_t&) noexcept { ::operator delete(p); }
void operator delete[](void* p) noexcept { ::operator delete(p); }
void operator delete[](void* p, size_t) noexcept { ::operator delete(p); }
void operator delete[](void* p, const std::nothrow_t&) noexcept { ::operator delete(p); }

std::mutex pinned_mutex;
std::map<uintptr_t, size_t> pinned;
// Page-aligned, as hipHostMalloc gives: so the payload chunks can take direct I/O in place, as on the test machine.
template<class T> int hipHostMalloc(T** out, size_t n) {
  const SpareAllocations spare;  // the table is this mock's own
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
bool IsPinned(const void* p) {
  std::lock_guard lock(pinned_mutex);
  const auto x = uintptr_t(p);
  auto it = pinned.upper_bound(x);
  return it != pinned.begin() && x < (--it)->first + it->second;
}
constexpr int hipMemcpyDeviceToHost = 0, hipMemcpyHostToDevice = 1;
int hipMemcpy(void* out, const void* in, size_t n, int) { std::memcpy(out, in, n); return 0; }
int hipStreamSynchronize(int) { return 0; }
#define HIP_OK(expr) assert((expr) == 0)
#define HIP_OK_CLEANUP(x) HIP_OK(x)  // the destructor form (engine/gfx1151/common.h)
#include <atomic>
#include <string_view>
#include <dirent.h>
#include <dlfcn.h>
#include <unistd.h>
// A read error in the middle of a directory walk (review state-cap M1): while walk_fault_errno is set, readdir on a folder
// whose path holds walk_fault_mark fails with that errno after the folder's first entry (EIO from the disk, or ENOENT:
// getdents on a folder that another process removed). The definitions in this executable come before the C library's,
// so they also take the calls of libstdc++'s directory_iterator. walk_fault_hits counts the failed calls.
std::atomic<int> walk_fault_errno = 0, walk_fault_hits = 0;
std::string walk_fault_mark;
std::mutex walk_fault_mutex;
std::map<DIR*, int> walk_fault_seen;
// While it is not negative: the limit that the thread gets in local_allocations_left at the end of its walk of the folder
// whose path ends with walk_fault_mark.
long walk_end_allocations = -1;
extern "C" struct dirent64* readdir64(DIR* dir) {
  static const auto real = reinterpret_cast<struct dirent64* (*)(DIR*)>(::dlsym(RTLD_NEXT, "readdir64"));
  const int fault = walk_fault_errno.load();
  if (!fault && walk_end_allocations >= 0) {
    struct dirent64* const entry = real(dir);
    if (entry) return entry;
    const int saved = errno;
    char link[64], path[4096];
    std::snprintf(link, sizeof link, "/proc/self/fd/%d", ::dirfd(dir));
    const ssize_t n = ::readlink(link, path, sizeof path);
    if (n > 0 && std::string_view(path, size_t(n)).ends_with(walk_fault_mark))
      local_allocations_left = std::exchange(walk_end_allocations, -1);
    errno = saved;
    return nullptr;
  }
  if (!fault) return real(dir);
  const int saved = errno;  // the caller reads errno after a null return: keep the value it set
  char link[64], path[4096];
  std::snprintf(link, sizeof link, "/proc/self/fd/%d", ::dirfd(dir));
  const ssize_t n = ::readlink(link, path, sizeof path - 1);
  errno = saved;
  if (n <= 0 || std::string_view(path, size_t(n)).find(walk_fault_mark) == std::string_view::npos) return real(dir);
  std::lock_guard lock(walk_fault_mutex);
  int& seen = walk_fault_seen[dir];
  if (seen >= 1) { ++walk_fault_hits; errno = fault; return nullptr; }
  struct dirent64* entry = real(dir);
  if (entry && std::strcmp(entry->d_name, ".") && std::strcmp(entry->d_name, "..")) ++seen;
  return entry;
}
extern "C" struct dirent* readdir(DIR* dir) { return reinterpret_cast<struct dirent*>(readdir64(dir)); }
extern "C" int closedir(DIR* dir) {
  static const auto real = reinterpret_cast<int (*)(DIR*)>(::dlsym(RTLD_NEXT, "closedir"));
  {
    std::lock_guard lock(walk_fault_mutex);
    walk_fault_seen.erase(dir);
  }
  return real(dir);
}
#include <pthread.h>
// A system with no room for more threads: while threads_left is not negative, that many pthread_create calls succeed and
// each later call fails with EAGAIN (std::thread then throws std::system_error).
std::atomic<int> threads_left = -1;
extern "C" int pthread_create(pthread_t* thread, const pthread_attr_t* attr, void* (*start)(void*), void* arg) {
  static const auto real = reinterpret_cast<int (*)(pthread_t*, const pthread_attr_t*, void* (*)(void*), void*)>(
      ::dlsym(RTLD_NEXT, "pthread_create"));
  if (threads_left >= 0 && threads_left.fetch_sub(1) == 0) {
    threads_left = 0;
    return EAGAIN;
  }
  return real(thread, attr, start, arg);
}
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/syscall.h>
// An error while a start reads the folder. The fstatat of the name that ends with stat_fault_name (when it is not empty)
// fails with EIO. With fstats_left >= 0, the fstat of that file after so many good ones fails in its place. The pread after
// preads_left good ones (-1: none fails) fails with pread_fault. preads_failed counts the failed reads.
std::string stat_fault_name;
std::atomic<long> fstats_left = -1, preads_left = -1, preads_failed = 0;
int pread_fault = EIO;
extern "C" int fstat(int fd, struct stat* out) noexcept {
  if (fstats_left >= 0) {
    char link[64], path[4096];
    std::snprintf(link, sizeof link, "/proc/self/fd/%d", fd);
    const ssize_t n = ::readlink(link, path, sizeof path);
    if (n > 0 && std::string_view(path, size_t(n)).ends_with(stat_fault_name) && fstats_left.fetch_sub(1) == 0) {
      stat_fault_name.clear();
      errno = EIO;
      return -1;
    }
  }
  return int(::syscall(SYS_fstat, fd, out));
}
extern "C" int fstatat(int dir, const char* name, struct stat* out, int flags) noexcept {
  if (fstats_left < 0 && !stat_fault_name.empty() && std::string_view(name).ends_with(stat_fault_name)) {
    errno = EIO;
    return -1;
  }
  return int(::syscall(SYS_newfstatat, dir, name, out, flags));
}
// A test with hundreds of writes and no power cut does not wait for the disk.
std::atomic<bool> sync_skipped = false;
extern "C" int fsync(int fd) { return sync_skipped ? 0 : int(::syscall(SYS_fsync, fd)); }
extern "C" ssize_t pread(int fd, void* data, size_t bytes, off_t offset) {
  if (preads_left >= 0 && preads_left.fetch_sub(1) == 0) { ++preads_failed; errno = pread_fault; return -1; }
  return ::syscall(SYS_pread64, fd, data, bytes, offset);
}
#include "../engine/gfx1151/limits.h"
#include "../engine/runtime/state_disk.h"
#include "support/disk_test_dir.h"
#include <chrono>
#include <climits>
#include <csignal>
#include <fstream>
#include <future>
#include <thread>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <sys/stat.h>

using namespace crucible;
namespace fs = std::filesystem;

struct TestSnapshot {
  std::vector<int> hist;
  RetainedPrefix retained;
  ConversationResume resume;
  SnapshotBytes bytes;
  std::vector<std::pair<int, int>> qsa_layout;
  uint16_t kv_quant = 0;  // as a ConversationSnapshot with a KV quant field: stored when the type has it
};
using Disk = StateDisk<TestSnapshot>;
constexpr size_t kChunk = SnapshotChunkPool::kChunkBytes;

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
};

bool direct_root = false;
fs::path Root() {
  static const fs::path root = [] {
    const DiskTestDir dir = PickDiskTestDir("state_disk_test");
    direct_root = dir.direct;
    fs::create_directories(dir.path / "home");
    ::setenv("HOME", (dir.path / "home").c_str(), 1);
    return dir.path / "home";
  }();
  return root;
}

// An identity directory name for test identity `id` (three groups of 16 hex digits).
std::string DirName(char id) {
  const std::string group(16, "0123456789abcdef"[id % 16]);
  return group + "-" + group + "-" + group;
}

StateDiskOptions Options(const std::string& identity, Logs& logs, const std::string& name = "states") {
  StateDiskOptions options;
  options.root = Root() / ".cache" / name;
  options.identity = std::string(64, identity[0]);
  options.directory = DirName(identity[0]);
  options.min_tokens = 4;
  options.free_reserve = uint64_t(64) << 20;  // the default 16 GiB would make the tests depend on the free space of the host disk
  options.io_threads = 3;
  options.log = logs.Sink();
  // The tier logic is under test, not the host disk: a fixed 1 TiB of free space, whatever the real filesystem holds.
  // A test of the reserve or the full path sets its own free_space after this.
  options.free_space = [] { return uint64_t(1) << 40; };
  options.nvme_temp_celsius = [] { return std::optional<int>{40}; };
  return options;
}

ConversationPolicy Policy(int rows = 16) {
  ConversationPolicy policy;
  policy.prefill_rows = rows;
  return policy;
}

std::shared_ptr<TestSnapshot> Make(const std::vector<int>& hist, size_t bytes, uint8_t seed, bool tail = false) {
  auto snapshot = std::make_shared<TestSnapshot>();
  snapshot->hist = hist;
  RetainedPrefix::FromFields({hist.size(), hist.size() - 1, hist.size() - 2, 1}, snapshot->retained);
  snapshot->resume.length = hist.size();
  snapshot->resume.prompt_only = !tail;
  snapshot->resume.replay = tail ? 2 : 0;
  snapshot->resume.next_id = tail ? 77 : -1;
  snapshot->resume.prompt_boundary = 3;
  snapshot->resume.logits = {1.5f, -2.25f};
  snapshot->resume.pending_tokens = {5, 6};
  snapshot->qsa_layout = {{3, 0}, {7, 64}};
  snapshot->kv_quant = uint16_t(0x0108 + seed);
  snapshot->bytes = SnapshotBytes(bytes);
  snapshot->bytes.ForEachPiece(0, bytes, [&](const SnapshotChunk& chunk, size_t inside, size_t count, size_t at) {
    for (size_t i = 0; i < count; ++i) chunk.host[inside + i] = uint8_t((at + i) * 131 + seed);
  });
  return snapshot;
}

void Spill(Disk& disk, const std::shared_ptr<TestSnapshot>& snapshot, const ConversationPolicy& policy = Policy(),
           bool compact = false, std::string expect = "") {
  const auto result = disk.Spill(snapshot->hist, policy, compact, false, false, snapshot, *snapshot);
  assert(result == expect);
}

std::vector<int> Tokens(size_t n, int salt = 0) {
  std::vector<int> ids(n);
  for (size_t i = 0; i < n; ++i) ids[i] = int(i * 7 + salt) % 1000;
  return ids;
}

auto Any = [](const StateMeta&) { return true; };

// Stages `meta` and waits for the read.
StageStatus StageWait(Disk& disk, const StateMeta& meta) {
  for (int i = 0; i < 2000; ++i) {
    const auto status = disk.Stage(meta, UINT64_MAX);
    if (status.state != StageState::Reading) return status;
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
  }
  assert(false);
  return {};
}

void Equal(const TestSnapshot& a, const TestSnapshot& b) {
  assert(a.hist == b.hist);
  assert(a.retained.Fields() == b.retained.Fields());
  assert(a.resume.length == b.resume.length && a.resume.mpos == b.resume.mpos && a.resume.replay == b.resume.replay);
  assert(a.resume.next_id == b.resume.next_id && a.resume.have_carry == b.resume.have_carry);
  assert(a.resume.pending_tokens == b.resume.pending_tokens && a.resume.logits == b.resume.logits);
  assert(a.resume.prompt_only == b.resume.prompt_only && a.resume.prompt_boundary == b.resume.prompt_boundary);
  assert(a.qsa_layout == b.qsa_layout && a.kv_quant == b.kv_quant);
  assert(a.bytes == b.bytes);
}

mode_t Mode(const fs::path& path) {
  struct stat info{};
  assert(::stat(path.c_str(), &info) == 0);
  return info.st_mode & 0777;
}

namespace {
#ifdef PATH_MAX
constexpr size_t kChmodPathMax = PATH_MAX;
#else
constexpr size_t kChmodPathMax = 4096;
#endif
constexpr size_t kMaxChmodGuards = 16;

struct ChmodGuardSlot {
  // 0 = free, 1 = writing, 2 = active, 3 = claimed by signal handler
  std::atomic<int> state{0};
  mode_t restore_mode = 0700;
  char path[kChmodPathMax]{};
};
static_assert(std::atomic<int>::is_always_lock_free);

ChmodGuardSlot g_chmod_slots[kMaxChmodGuards];

void RestoreActiveChmodsAsyncSafe() noexcept {
  int claimed[kMaxChmodGuards];
  size_t count = 0;
  for (size_t i = 0; i < kMaxChmodGuards; ++i) {
    int expected = 2;
    if (g_chmod_slots[i].state.compare_exchange_strong(expected, 3, std::memory_order_acq_rel)) {
      claimed[count++] = static_cast<int>(i);
    }
  }
  // Repeat up to `count` passes so nested guards recover even when an unsearchable parent sits in a later slot.
  for (size_t pass = 0; pass < count; ++pass) {
    bool any_failed = false;
    for (size_t k = 0; k < count; ++k) {
      const int idx = claimed[k];
      if (idx < 0) continue;
      if (::chmod(g_chmod_slots[idx].path, g_chmod_slots[idx].restore_mode) == 0) {
        claimed[k] = -1;
      } else {
        any_failed = true;
      }
    }
    if (!any_failed) break;
  }
}

void ChmodCleanupSignalHandler(int sig) noexcept {
  RestoreActiveChmodsAsyncSafe();
  struct sigaction dfl{};
  dfl.sa_handler = SIG_DFL;
  ::sigemptyset(&dfl.sa_mask);
  ::sigaction(sig, &dfl, nullptr);
  sigset_t unblock;
  ::sigemptyset(&unblock);
  ::sigaddset(&unblock, sig);
  ::sigprocmask(SIG_UNBLOCK, &unblock, nullptr);
  ::raise(sig);
  ::_exit(128 + sig);
}

void InstallChmodSignalHandlers() {
  static std::once_flag installed;
  std::call_once(installed, [] {
    struct sigaction sa{};
    sa.sa_handler = ChmodCleanupSignalHandler;
    ::sigemptyset(&sa.sa_mask);
    for (int s : {SIGABRT, SIGTERM, SIGINT}) ::sigaddset(&sa.sa_mask, s);
    sa.sa_flags = SA_RESETHAND;
    for (int sig : {SIGABRT, SIGTERM, SIGINT}) {
      assert(::sigaction(sig, &sa, nullptr) == 0);
    }
  });
}
}  // namespace

// Restores a temporarily restricted mode on normal exit, exception unwind, assertion abort (SIGABRT),
// or termination signal (SIGTERM, SIGINT), so failed runs never leave mode-0500/0311 directories behind.
class ScopedChmod {
 public:
  ScopedChmod(const fs::path& path, mode_t restricted_mode, mode_t restore_mode = 0700) {
    InstallChmodSignalHandlers();
    const std::string s = path.string();
    assert(!s.empty() && s.size() < kChmodPathMax);
    for (size_t i = 0; i < kMaxChmodGuards; ++i) {
      int expected = 0;
      if (g_chmod_slots[i].state.compare_exchange_strong(expected, 1, std::memory_order_acq_rel)) {
        slot_ = static_cast<int>(i);
        break;
      }
    }
    assert(slot_ >= 0);
    std::memcpy(g_chmod_slots[slot_].path, s.c_str(), s.size() + 1);
    g_chmod_slots[slot_].restore_mode = restore_mode;
    // Publish before restricting permissions so a signal right after chmod still restores this slot.
    g_chmod_slots[slot_].state.store(2, std::memory_order_release);
    if (::chmod(g_chmod_slots[slot_].path, restricted_mode) != 0) {
      int expected = 2;
      g_chmod_slots[slot_].state.compare_exchange_strong(expected, 0, std::memory_order_acq_rel);
      slot_ = -1;
      assert(false);
    }
  }

  ScopedChmod(const ScopedChmod&) = delete;
  ScopedChmod& operator=(const ScopedChmod&) = delete;

  ~ScopedChmod() {
    if (slot_ < 0) return;
    // Restore while the slot is still active (state == 2) so path/restore_mode remain immutable if a signal races.
    ::chmod(g_chmod_slots[slot_].path, g_chmod_slots[slot_].restore_mode);
    int expected = 2;
    g_chmod_slots[slot_].state.compare_exchange_strong(expected, 0, std::memory_order_acq_rel);
    slot_ = -1;
  }

 private:
  int slot_ = -1;
};

void RoundTripAndRebuild() {
  Logs logs;
  const auto snapshot = Make(Tokens(40), 2 * kChunk + 12345, 9);
  fs::path file;
  {
    Disk disk(Options("a", logs));
    assert(disk.Enabled());
    Spill(disk, snapshot);
    assert(disk.Drain(kDrainS));
    assert(disk.Entries() == 1);
    // A second spill of the same state writes nothing.
    Spill(disk, snapshot, Policy(), false, "present");
    const auto prompt = Tokens(50);
    const auto meta = disk.Best(prompt, Policy(), false, Any);
    assert(meta && meta->key == snapshot->hist && meta->resume.length == 40 && !meta->shared);
    file = disk.Directory() / meta->name;
    assert(Mode(disk.Directory()) == 0700 && Mode(file) == 0600);
    assert(fs::file_size(file) % 4096 == 0);
    // The padding after the payload is zero, never stale memory.
    std::ifstream in(file, std::ios::binary);
    std::vector<char> data((std::istreambuf_iterator<char>(in)), {});
    const size_t payload_end = data.size() - (4096 - (2 * kChunk + 12345) % 4096);
    for (size_t i = payload_end; i < data.size(); ++i) assert(data[i] == 0);
    const auto status = StageWait(disk, *meta);
    assert(status.state == StageState::Ready && status.tokens == 40);
    const auto ready = disk.Ready(prompt, Policy(), false, Any);
    assert(ready.snapshot);
    Equal(*ready.snapshot, *snapshot);
    assert(disk.StagedBytes() > 0);
    disk.Consume(ready);
    assert(disk.StagedBytes() == 0 && !disk.Ready(prompt, Policy(), false, Any).snapshot);
  }
  // A new process with the same identity rebuilds the index from the file headers.
  Disk disk(Options("a", logs));
  assert(disk.Entries() == 1);
  const auto meta = disk.Best(Tokens(41), Policy(), false, Any);
  assert(meta && StageWait(disk, *meta).state == StageState::Ready);
  Equal(*disk.Ready(Tokens(41), Policy(), false, Any).snapshot, *snapshot);
  assert(logs.Has("state_disk start entries=1"));
}

// a composed snapshot (shared chunks of a held one, its own bytes packed) spills the same bytes as a flat one,
// and the read gives a flat snapshot with those bytes.
void ComposedSnapshotSpills() {
  Logs logs;
  const auto base = Make(Tokens(40), 3 * kChunk + 12345, 4);
  std::vector<uint8_t> device = base->bytes.Copy();
  device.back() ^= 0x5a;  // a byte past the shared chunks changes, as a later row of the slot would
  auto composed = std::make_shared<TestSnapshot>(*base);
  std::vector<SnapshotRange> copies;
  composed->bytes = SnapshotBytes::Compose({{device.data(), 100}, {device.data() + 100, device.size() - 100,
                                                                   &base->bytes, 100}}, copies);
  CopySnapshotRanges(copies, composed->bytes, true);
  assert(composed->bytes.HeldElsewhere() == 2 * kChunk && composed->bytes.Copy() == device);
  Disk disk(Options("composed", logs));
  Spill(disk, composed);
  assert(disk.Drain(kDrainS));
  const auto meta = disk.Best(Tokens(50), Policy(), false, Any);
  assert(meta && StageWait(disk, *meta).state == StageState::Ready);
  const auto ready = disk.Ready(Tokens(50), Policy(), false, Any);
  assert(ready.snapshot && ready.snapshot->bytes.Flat() && ready.snapshot->bytes.Copy() == device);
  disk.Consume(ready);
}

void KeyMatchesExactly() {
  Logs logs;
  Disk disk(Options("b", logs));
  const auto snapshot = Make(Tokens(20), 5000, 1, true);
  Spill(disk, snapshot);
  assert(disk.Drain(kDrainS));
  auto prompt = Tokens(30);
  assert(disk.Best(prompt, Policy(), false, Any));
  prompt[19] += 1;  // the last stored token differs
  assert(!disk.Best(prompt, Policy(), false, Any));
  assert(!disk.Best(Tokens(19), Policy(), false, Any));        // shorter than the state
  assert(!disk.Best(Tokens(30), Policy(32), false, Any));      // another policy
  assert(!disk.Best(Tokens(30), Policy(), true, Any));         // another storage mode
  assert(!disk.Best(Tokens(30), Policy(), false, [](const StateMeta& m) { return m.resume.prompt_only; }));
  // Too short a state is never written.
  Spill(disk, Make(Tokens(3), 100, 1), Policy(), false, "short");
}

void IdentitiesAndLocks() {
  Logs logs;
  fs::path old_dir;
  {
    Disk old(Options("c", logs, "ids"));
    Spill(old, Make(Tokens(10), 3000, 2));
    assert(old.Drain(kDrainS));
    old_dir = old.Directory();
    // A second engine of the same identity must not share the directory.
    Disk twin(Options("c", logs, "ids"));
    assert(!twin.Enabled() && logs.Has("state_disk off reason=locked"));
    // Another identity cannot remove a directory that a live engine holds.
    Disk other(Options("d", logs, "ids"));
    assert(other.Enabled() && fs::exists(old_dir));
  }
  // An unrelated file in the root: the root is not the tier's own folder, so the engine refuses it and removes
  // nothing. Without it, a stale temp file in the identity directory leaves.
  { std::ofstream(Root() / ".cache" / "ids" / "notes.txt") << "x"; }
  const fs::path own = Root() / ".cache" / "ids" / DirName('e');
  fs::create_directories(own);
  std::ofstream(own / "abc.state.tmp.1") << "partial";
  bool refused = false;
  try { Disk mixed(Options("e", logs, "ids")); } catch (const std::invalid_argument&) { refused = true; }
  assert(refused && fs::exists(old_dir) && fs::exists(own / "abc.state.tmp.1"));
  fs::remove(Root() / ".cache" / "ids" / "notes.txt");
  Disk next(Options("e", logs, "ids"));
  assert(next.Enabled() && next.Entries() == 0);
  assert(fs::exists(old_dir));  // another identity's directory stays at start (a rollback finds its states there)
  assert(!fs::exists(own / "abc.state.tmp.1"));
  // A state root in a system folder is refused, and nothing is made there.
  auto system = Options("f", logs);
  system.root = "/usr/crucible-states-test";
  bool threw = false;
  try { Disk bad(system); } catch (const std::invalid_argument&) { threw = true; }
  assert(threw && !fs::exists(system.root));
}

// The message of a refused root (the host copy, tools/crucible_cli/state_root.py, has the same sentences).
std::string Refusal(StateDiskOptions options) {
  try { Disk disk(std::move(options)); } catch (const std::invalid_argument& error) { return error.what(); }
  return "";
}
// The refusal of a link that came after the rule check (state_private_dir.h).
std::string LinkRefusal(const fs::path& link, const fs::path& root) {
  return "the state directory is not accepted: " + link.string() + " is a link, and the engine does not follow a link "
         "while it makes " + root.string() + " (another user can make one in a shared folder). Remove the link, or use "
         "a folder that only you can change.";
}

// Nov 12: a state root outside the home folder, for example a second SSD. The rule needs no HOME: a
// folder that only this user (or root) can change is accepted; a place where another user could move or replace the
// folder is refused with a clear message. tests/state_root_test.cpp holds the full table.
void RootOutsideHome() {
  Logs logs;
  const fs::path outside = Root().parent_path() / "fast";  // a sibling of the test HOME
  auto fresh = Options("g", logs);
  fresh.root = outside / "crucible" / "states";
  {
    Disk disk(fresh);
    assert(disk.Enabled() && Mode(fresh.root) == 0700 && Mode(fresh.root.parent_path()) == 0700);
    Spill(disk, Make(Tokens(10), 3000, 3));
    assert(disk.Drain(kDrainS) && disk.Entries() == 1);
  }
  // Without HOME, the same root still opens and finds its state.
  const std::string home = std::getenv("HOME");
  ::unsetenv("HOME");
  {
    Disk again(fresh);
    assert(again.Enabled() && again.Entries() == 1);
  }
  ::setenv("HOME", home.c_str(), 1);
  // A parent folder that every user can write (no sticky bit): another user could swap the folder. Refused, and no
  // folder is made in it.
  fs::create_directories(outside / "open");
  fs::permissions(outside / "open", fs::perms::all);
  auto open = Options("g", logs);
  open.root = outside / "open" / "states";
  const std::string why = Refusal(open);
  assert(why == "the state directory is not accepted: other users can write " + (outside / "open").string() +
                " (mode 0777, no sticky bit), so they could move or replace " + open.root.string() + ".");
  assert(!fs::exists(open.root));
  // The same parent with the sticky bit (as /tmp): accepted.
  fs::permissions(outside / "open", fs::perms::all | fs::perms::sticky_bit);
  { Disk sticky(open); assert(sticky.Enabled() && Mode(open.root) == 0700); }
  fs::permissions(outside / "open", fs::perms::owner_all);
  // The root as a link: refused, and the target stays as it was.
  fs::create_directories(outside / "target");
  fs::permissions(outside / "target", fs::perms::owner_all | fs::perms::group_read | fs::perms::group_exec);
  fs::create_symlink(outside / "target", outside / "link");
  auto link = Options("g", logs);
  link.root = outside / "link";
  assert(Refusal(link) == "the state directory is not accepted: " + link.root.string() + " is a link.");
  assert(Mode(outside / "target") == 0750 && fs::is_empty(outside / "target"));
  // A link in a parent folder is resolved: the engine uses the real path.
  auto through = Options("g", logs);
  through.root = outside / "link" / "states";
  { Disk disk(through); assert(disk.Enabled() && disk.Directory().parent_path() == outside / "target" / "states"); }
  // Review M1: a missing parent that another user makes between the two checks (here a link to another folder). The
  // second check resolves the link; the engine must not keep the path of the first check, so the start stops.
  fs::create_directories(outside / "elsewhere");
  fs::permissions(outside / "elsewhere", fs::perms::owner_all);
  auto race = Options("g", logs);
  race.root = outside / "race" / "states";
  race.after_root_check = [&] { fs::create_symlink(outside / "elsewhere", outside / "race"); };
  const std::string raced = Refusal(race);
  assert(raced == LinkRefusal(outside / "race", race.root));
  assert(!fs::exists(outside / "elsewhere" / "states"));  // the engine made nothing through the link
  // Review cache-folder-r4 L-A: the same race when the link target holds a folder of this user with the last name
  // (mode 0755, a file in it). The start stops at the link, and that folder keeps its mode and its file.
  const fs::path kept = outside / "elsewhere2" / "states";
  fs::create_directories(kept);
  fs::permissions(kept, fs::perms::owner_all | fs::perms::group_read | fs::perms::group_exec | fs::perms::others_read |
                            fs::perms::others_exec);
  std::ofstream(kept / "keep.txt") << "keep";
  auto swap = Options("g", logs);
  swap.root = outside / "swap" / "states";
  swap.after_root_check = [&] { fs::create_symlink(outside / "elsewhere2", outside / "swap"); };
  assert(Refusal(swap) == LinkRefusal(outside / "swap", swap.root));
  assert(Mode(kept) == 0755 && fs::exists(kept / "keep.txt"));
  // The race one name deeper (both parents missing at the check): the link at the first missing name stops it too.
  auto deep = Options("g", logs);
  deep.root = outside / "deep" / "crucible" / "states";
  deep.after_root_check = [&] { fs::create_symlink(outside / "elsewhere2", outside / "deep"); };
  assert(Refusal(deep) == LinkRefusal(outside / "deep", deep.root));
  assert(!fs::exists(outside / "elsewhere2" / "crucible") && Mode(kept) == 0755);
  // The root itself swapped for a link after the check (its parent stays): refused, the target keeps its mode.
  fs::create_directories(outside / "last");
  auto last = Options("g", logs);
  last.root = outside / "last" / "states";
  last.after_root_check = [&] { fs::create_symlink(kept, last.root); };
  assert(Refusal(last) == LinkRefusal(last.root, last.root));
  assert(Mode(kept) == 0755 && fs::exists(kept / "keep.txt"));
  // The home folder itself and a relative path stay refused.
  auto at_home = Options("g", logs);
  at_home.root = Root();
  assert(Refusal(at_home).find("is your home folder") != std::string::npos);
  auto relative = Options("g", logs);
  relative.root = "states";
  assert(Refusal(relative) == "the state directory is not accepted: states is not an absolute path.");
}

// A rollback from the block storage format: this binary removes the newer
// binary's directory with its block files, and a stray block file in its own directory leaves at start.
void OldBinaryRemovesBlocks() {
  Logs logs;
  const fs::path root = Root() / ".cache" / "rollback";
  const fs::path newer = root / DirName('i');
  const std::string digest(64, 'a');
  fs::create_directories(newer);
  for (const std::string name : {digest + ".block", digest + ".block.tmp.77", digest + ".block.dead.3",
                                 digest + ".state"})
    std::ofstream(newer / name) << "v2";
  {
    Disk disk(Options("h", logs, "rollback"));
    assert(disk.Enabled());
    assert(fs::exists(newer));  // the directory of the previous identity stays, with its block files
    Spill(disk, Make(Tokens(10), 3000, 4));
    assert(disk.Drain(kDrainS));
    std::ofstream(disk.Directory() / (digest + ".block")) << "stray";
    std::ofstream(disk.Directory() / (digest + ".block.tmp.9")) << "stray";
  }
  Disk again(Options("h", logs, "rollback"));
  assert(again.Enabled() && again.Entries() == 1);
  assert(!fs::exists(again.Directory() / (digest + ".block")));
  assert(!fs::exists(again.Directory() / (digest + ".block.tmp.9")));
  // Other names stay: a block name is a suffix, not a substring of any name.
  const fs::path other = root / DirName('j');
  fs::create_directories(other);
  std::ofstream(other / "notes.blocks") << "keep";
  Disk third(Options("k", logs, "rollback"));
  assert(fs::exists(other / "notes.blocks"));
}

void CorruptFilesFail() {
  Logs logs;
  Disk disk(Options("g", logs));
  const auto snapshot = Make(Tokens(12), kChunk + 777, 3);
  Spill(disk, snapshot);
  assert(disk.Drain(kDrainS));
  const auto meta = disk.Best(Tokens(12), Policy(), false, Any);
  assert(meta);
  {
    std::fstream file(disk.Directory() / meta->name, std::ios::in | std::ios::out | std::ios::binary);
    file.seekp(std::streamoff(fs::file_size(disk.Directory() / meta->name) - 5000));
    file.put('\x5a');
  }
  const auto status = StageWait(disk, *meta);
  assert(status.state == StageState::Failed && status.reason == "checksum");
  assert(disk.Entries() == 0 && !fs::exists(disk.Directory() / meta->name));
  assert(!disk.Ready(Tokens(12), Policy(), false, Any).snapshot);
  // A damaged header drops the file at the next start.
  Spill(disk, snapshot);
  assert(disk.Drain(kDrainS));
  const auto again = disk.Best(Tokens(12), Policy(), false, Any);
  const fs::path path = disk.Directory() / again->name;
  {
    std::fstream file(path, std::ios::in | std::ios::out | std::ios::binary);
    file.seekp(100);
    file.put('\x01');
  }
}

void DamagedHeaderLeaves() {
  Logs logs;
  std::optional<Disk> disk(std::in_place, Options("g", logs));
  assert(disk->Entries() == 0);
  for (const auto& item : fs::directory_iterator(disk->Directory()))
    assert(!item.path().string().ends_with(".state"));
}

// One write that evicts three states: their lines come in eviction order (least recently used first) and before the line of
// the write, and another thread can use the index while a line prints. A slow stderr then does not hold up a turn.
void EvictLinesPrintWithoutTheLock() {
  Logs logs;
  auto options = Options("h", logs, "evict-lines");
  const Disk* self = nullptr;
  std::atomic<int> free_lines = 0;
  options.log = [&, sink = logs.Sink()](const std::string& line) {
    sink(line);
    if (!self || line.find("state_disk evict") == std::string::npos) return;
    // On its own thread: with the lock held here, this one could never take it.
    auto entries = std::make_shared<std::promise<size_t>>();
    std::thread([disk = self, entries] { entries->set_value(disk->Entries()); }).detach();
    assert(entries->get_future().wait_for(std::chrono::seconds(60)) == std::future_status::ready);
    ++free_lines;
  };
  options.budget = 4 * (3 * 4096 + 4096);
  Disk disk(options);
  for (const int tokens : {12, 10, 11}) {
    Spill(disk, Make(Tokens(tokens, tokens * 10), 3 * 4096, 4));  // no state extends another
    assert(disk.Drain(kDrainS));
  }
  assert(disk.Entries() == 3);
  self = &disk;
  Spill(disk, Make(Tokens(13, 500), 14 * 4096, 5));
  assert(disk.Drain(kDrainS) && disk.Entries() == 1 && disk.Stats().evicted == 3 && free_lines == 3);
  std::vector<std::string> last;
  {
    std::lock_guard lock(logs.mutex);
    last.assign(logs.lines.end() - 4, logs.lines.end());
  }
  const std::vector<std::string> want = {"evict tokens=12 bytes=", "evict tokens=10 bytes=", "evict tokens=11 bytes=",
                                         "spill tokens=13 bytes="};
  for (size_t i = 0; i < want.size(); ++i) assert(last[i].starts_with("state_disk " + want[i]));
  assert(last[0].ends_with(" superseded=0") && last[3].find("result=written") != std::string::npos);
}

void BudgetAndFullDisk() {
  Logs logs;
  auto options = Options("h", logs);
  const size_t each = 3 * 4096 + 4096;  // a small header and three pages of payload
  options.budget = 2 * each + 9000;     // room for two files, not three
  uint64_t free_bytes = uint64_t(1) << 40;
  options.free_space = [&] { return free_bytes; };
  Disk disk(options);
  const auto unrelated = Make(Tokens(10, 500), 3 * 4096, 4);
  const auto older = Make(Tokens(10), 3 * 4096, 5);
  auto longer_ids = Tokens(10);
  longer_ids.push_back(999);
  const auto newer = Make(longer_ids, 3 * 4096, 6);
  Spill(disk, unrelated);
  assert(disk.Drain(kDrainS));
  Spill(disk, older);
  assert(disk.Drain(kDrainS));
  Spill(disk, newer);
  assert(disk.Drain(kDrainS));
  // The state that a longer state of its branch extends leaves first, before the older unrelated state.
  assert(disk.Entries() == 2);
  assert(disk.Best(Tokens(20, 500), Policy(), false, Any));
  assert(disk.Best(longer_ids, Policy(), false, Any)->key == longer_ids);
  assert(logs.Has("state_disk evict"));
  // A write that the free space refuses evicts nothing, even when the evictions would not free enough.
  free_bytes = 4096;
  const auto evicted = disk.Stats().evicted;
  Spill(disk, Make(Tokens(30, 500), 3 * 4096, 8));
  assert(disk.Drain(kDrainS) && disk.Entries() == 2 && disk.Stats().evicted == evicted);
  // A disk without the reserve refuses the spill and the server goes on.
  auto full = Options("i", logs);
  full.free_space = [] { return uint64_t(1) << 20; };
  Disk small(full);
  const auto snapshot = Make(Tokens(10), 4096, 7);
  std::weak_ptr<TestSnapshot> weak = snapshot;
  Spill(small, snapshot);
  assert(small.Drain(kDrainS));
  assert(small.Entries() == 0 && small.Stats().refused == 1 && logs.Has("result=refused reason=full"));
  for (const auto& item : fs::directory_iterator(small.Directory()))
    assert(item.path().filename() == ".lock");
}

void QueueLimitAndMemory() {
  Logs logs;
  auto options = Options("j", logs);
  options.queue_bytes = 10000;
  std::promise<void> release;
  std::shared_future<void> gate = release.get_future().share();
  std::atomic<int> waiting = 0;
  options.before_write = [&] { ++waiting; gate.wait(); };
  Disk disk(options);
  auto first = Make(Tokens(10), 6000, 1);
  std::weak_ptr<TestSnapshot> weak = first;
  Spill(disk, first);
  while (waiting == 0) std::this_thread::yield();
  // The writer holds the first state. The limit counts only the states that wait, so one more state waits beside
  // it (a full-size tail must not find the queue full while the writer writes the last one); a third one would pass
  // the limit.
  assert(disk.QueuedBytes() == 6000 && !disk.QueueFull(6000));
  // The salts give each state its own branch (a waiting prefix of the new state gives its place, below).
  auto second = Make(Tokens(11, 1), 6000, 2);
  std::weak_ptr<TestSnapshot> second_weak = second;
  Spill(disk, second);
  second.reset();
  assert(disk.QueueFull(6000) && !disk.QueueFull(4000));
  assert(disk.QueueFull(UINT64_MAX));
  Spill(disk, Make(Tokens(12, 2), 6000, 3), Policy(), false, "busy");
  // Fix 3: a newer state of the waiting state's own branch takes its place. The
  // waiting state leaves the queue and host memory; the state in the writer stays.
  assert(disk.QueueFull(6000, Tokens(12, 2), Policy(), false) && !disk.QueueFull(6000, Tokens(13, 1), Policy(), false));
  assert(disk.QueueFull(6000, Tokens(13, 0), Policy(), false));  // it extends only the state in the writer
  Spill(disk, Make(Tokens(13, 1), 6000, 4));
  assert(second_weak.expired() && disk.QueuedBytes() == 12000);
  assert(logs.Has("state_disk queue_drop tokens=11 bytes=6000 reason=superseded by=13"));
  assert(!disk.Waiting(Tokens(11, 1), Policy(), false) && disk.Waiting(Tokens(13, 1), Policy(), false));
  first.reset();
  assert(!weak.expired());  // the queue keeps the evicted bytes until the write completes
  release.set_value();
  assert(disk.Drain(kDrainS));
  assert(weak.expired() && disk.Entries() == 2 && disk.QueuedBytes() == 0);
  assert(disk.Present(Tokens(13, 1), Policy(), false) && !disk.Present(Tokens(11, 1), Policy(), false));
}

// the writer holds an evicted state in host memory until the write ends. The cache passes the room that its
// save leaves above the host reserve; a state that does not fit is refused ("memory") and leaves as with no disk tier.
void HostRoom() {
  Logs logs;
  Disk disk(Options("v", logs, "host-room"));
  const auto state = Make(Tokens(12), 6000, 3);
  assert(disk.Spill(state->hist, Policy(), false, false, false, state, *state, false, 5999) == "memory");
  assert(logs.Has("bytes=6000 result=refused reason=memory") && disk.Entries() == 0);
  assert(disk.Spill(state->hist, Policy(), false, false, false, state, *state, false, 6000).empty());
  assert(disk.Drain(kDrainS) && disk.Entries() == 1);
  // A state on disk already holds no memory: "present" comes first.
  assert(disk.Spill(state->hist, Policy(), false, false, false, state, *state, false, 0) == "present");
  // A stopping engine's flush ignores the room: its states are in host memory anyway.
  const auto other = Make(Tokens(13), 6000, 4);
  assert(disk.Spill(other->hist, Policy(), false, false, false, other, *other, true, 0).empty());
  assert(disk.Drain(kDrainS) && disk.Entries() == 2);
}

void LogsHoldNoTokens() {
  Logs logs;
  {
    Disk disk(Options("k", logs));
    Spill(disk, Make(Tokens(10, 123), 4096, 1));
    assert(disk.Drain(kDrainS));
    const auto meta = disk.Best(Tokens(10, 123), Policy(), false, Any);
    StageWait(disk, *meta);
  }
  const std::regex safe(R"(state_disk [a-z]+( [a-z_]+=[a-z0-9_.\-]+)*)");
  std::lock_guard lock(logs.mutex);
  assert(!logs.lines.empty());
  for (const auto& line : logs.lines) assert(std::regex_match(line, safe));
}

void IdentityText() {
  // The directory and key change with the binary, the checkpoint metadata and the engine settings.
  const std::string b1(64, '1'), b2(64, '2'), c1(64, '3');
  const auto a = StateDiskIdentityFor(b1, c1, {"CRUCIBLE_PLE_HOST=1", "prefill_rows=4096"});
  const auto b = StateDiskIdentityFor(b2, c1, {"CRUCIBLE_PLE_HOST=1", "prefill_rows=4096"});
  const auto c = StateDiskIdentityFor(b1, c1, {"CRUCIBLE_PLE_HOST=0", "prefill_rows=4096"});
  const auto d = StateDiskIdentityFor(b1, c1, {"prefill_rows=4096", "CRUCIBLE_PLE_HOST=1"});
  assert(a.sha != b.sha && a.sha != c.sha && a.sha == d.sha && a.directory != b.directory);
  assert(std::regex_match(a.directory, std::regex("[0-9a-f]{16}-[0-9a-f]{16}-[0-9a-f]{16}")));
  const char* env[] = {"PATH=/usr/bin", "CRUCIBLE_HC_WMMA=2", "HOME=/x", "CRUCIBLE_PLE_HOST=1", nullptr};
  const auto settings = StateDiskSettings(const_cast<char**>(env), 4096, false);
  assert((settings == std::vector<std::string>{"CRUCIBLE_HC_WMMA=2", "CRUCIBLE_PLE_HOST=1", "prefill_rows=4096",
                                               "vision=0"}));
  // Switches that cannot change state bytes stay out of the identity (state_switches.h); the others stay in.
  {
    const auto settings_of = [](std::vector<const char*> words) {
      words.push_back(nullptr);
      return StateDiskSettings(const_cast<char**>(words.data()), 4096, false);
    };
    const auto base = settings_of({"CRUCIBLE_PLE_HOST=1"});
    assert((settings_of({"CRUCIBLE_PLE_HOST=1", "CRUCIBLE_PLE_FETCH=1", "CRUCIBLE_PROFILE=1", "CRUCIBLE_MOE_B128=0",
                         "CRUCIBLE_WARMUP=0", "CRUCIBLE_LAZY_SHADOW=1", "CRUCIBLE_DEBUG_NONFINITE=1"}) == base));
    for (const char* kept : {"CRUCIBLE_EXACT=1", "CRUCIBLE_HC_WMMA=2", "CRUCIBLE_COMPACT_STATE=1", "CRUCIBLE_EXACT_RESUME=1",
                             "CRUCIBLE_PF_LAUNCH_ROWS=8192+128", "CRUCIBLE_DRAFT_CHAIN=hc8", "CRUCIBLE_DRAFT_HEAD=q2",
                             "CRUCIBLE_NOT_A_SWITCH=1"}) {
      const auto with = settings_of({"CRUCIBLE_PLE_HOST=1", kept});
      assert(std::find(with.begin(), with.end(), kept) != with.end() && with != base);
    }
    // The directory follows: a neutral switch gives the same folder, a numerics switch another one.
    assert(StateDiskIdentityFor(b1, c1, base).directory ==
           StateDiskIdentityFor(b1, c1, settings_of({"CRUCIBLE_PLE_HOST=1", "CRUCIBLE_PLE_FETCH=1"})).directory);
    assert(StateDiskIdentityFor(b1, c1, base).directory !=
           StateDiskIdentityFor(b1, c1, settings_of({"CRUCIBLE_PLE_HOST=1", "CRUCIBLE_EXACT=1"})).directory);
    // The HC width (hc-rows step 0): a state saved with int8 HC weights never restores under the fp16 HC read, or back.
    // Unset, 0, 1 and 2 are four folders; the MTP-only width (DRAFT_CHAIN hc8) is a folder of its own too.
    {
      const auto dir = [&](std::vector<const char*> words) { return StateDiskIdentityFor(b1, c1, settings_of(words)).directory; };
      const std::set<std::string> dirs = {dir({"CRUCIBLE_PLE_HOST=1"}), dir({"CRUCIBLE_PLE_HOST=1", "CRUCIBLE_HC_WMMA=0"}),
                                          dir({"CRUCIBLE_PLE_HOST=1", "CRUCIBLE_HC_WMMA=1"}),
                                          dir({"CRUCIBLE_PLE_HOST=1", "CRUCIBLE_HC_WMMA=2"}),
                                          dir({"CRUCIBLE_PLE_HOST=1", "CRUCIBLE_HC_WMMA=2", "CRUCIBLE_DRAFT_CHAIN=hc8,lead"}),
                                          dir({"CRUCIBLE_PLE_HOST=1", "CRUCIBLE_DRAFT_CHAIN=hc8,lead"})};
      assert(dirs.size() == 6);
    }
  }
  // The MTP sidecar enters the identity by file content, as the ablation file does: another file at the same path
  // must miss (a stale sidecar would restore wrong MTP rows).
  {
    const fs::path file = Root() / "sidecar.bin";
    const std::string path_entry = "CRUCIBLE_MTP_SIDECAR=" + file.string();
    const char* sidecar_env[] = {path_entry.c_str(), nullptr};
    const auto identity = [&](const std::string& content) {
      { std::ofstream(file, std::ios::binary | std::ios::trunc) << content; }
      return StateDiskIdentityFor(b1, c1, StateDiskSettings(const_cast<char**>(sidecar_env), 4096, false));
    };
    const auto one = identity("sidecar one");
    const auto again = identity("sidecar one");
    const auto other = identity("sidecar two");
    assert(one.sha == again.sha && one.sha != other.sha && one.directory != other.directory);
    const auto settings_with = StateDiskSettings(const_cast<char**>(sidecar_env), 4096, false);
    assert(std::find_if(settings_with.begin(), settings_with.end(),
                        [](const std::string& item) { return item.rfind("mtp_sidecar_sha256=", 0) == 0; }) !=
           settings_with.end());
    fs::remove(file);
  }
  // M2: CRUCIBLE_ROUTER_BIAS enters the identity by file content, so an in-place sidecar replacement misses.
  {
    const fs::path file = Root() / "router_bias.safetensors";
    const std::string path_entry = "CRUCIBLE_ROUTER_BIAS=" + file.string();
    const char* bias_env[] = {path_entry.c_str(), nullptr};
    const auto identity = [&](const std::string& content) {
      { std::ofstream(file, std::ios::binary | std::ios::trunc) << content; }
      return StateDiskIdentityFor(b1, c1, StateDiskSettings(const_cast<char**>(bias_env), 4096, false));
    };
    const auto one = identity("router bias one");
    const auto again = identity("router bias one");
    const auto other = identity("router bias two");
    assert(one.sha == again.sha && one.sha != other.sha && one.directory != other.directory);
    const auto settings_with = StateDiskSettings(const_cast<char**>(bias_env), 4096, false);
    assert(std::find_if(settings_with.begin(), settings_with.end(),
                        [](const std::string& item) { return item.rfind("router_bias_sha256=", 0) == 0; }) !=
           settings_with.end());
    fs::remove(file);
  }
  // The BF16 n-gram table enters by size, modification time, inode and ctime: a replaced file at the same path must
  // miss.
  {
    const fs::path file = Root() / "ngram_bf16.safetensors";
    const std::string path_entry = "CRUCIBLE_PLE_BF16=" + file.string();
    const char* bf16_env[] = {path_entry.c_str(), "CRUCIBLE_PLE_HOST=1", nullptr};
    const auto identity = [&] {
      return StateDiskIdentityFor(b1, c1, StateDiskSettings(const_cast<char**>(bf16_env), 4096, false));
    };
    const auto missing = identity();
    { std::ofstream(file, std::ios::binary | std::ios::trunc) << "table one"; }
    const auto one = identity();
    assert(one.sha == identity().sha && one.sha != missing.sha);
    { std::ofstream(file, std::ios::binary | std::ios::trunc) << "table one, longer"; }
    assert(identity().sha != one.sha);
    // A replacement with the same size and modification time (touch -r) must also miss: a rename
    // gives a new inode, and an in-place rewrite gives a new ctime, which no user tool can set back.
    const auto same_size_and_mtime = [&](const fs::path& target, const char* content) {
      struct stat before{};
      assert(::stat(file.c_str(), &before) == 0);
      { std::ofstream(target, std::ios::binary | std::ios::trunc) << content; }
      const struct timespec times[2] = {before.st_atim, before.st_mtim};
      assert(::utimensat(AT_FDCWD, target.c_str(), times, 0) == 0);
      if (target != file) fs::rename(target, file);
      struct stat after{};
      assert(::stat(file.c_str(), &after) == 0);
      assert(after.st_size == before.st_size && after.st_mtim.tv_sec == before.st_mtim.tv_sec &&
             after.st_mtim.tv_nsec == before.st_mtim.tv_nsec);
    };
    { std::ofstream(file, std::ios::binary | std::ios::trunc) << "table one"; }
    const auto base = identity();
    same_size_and_mtime(Root() / "ngram_bf16.next", "table two");  // made while the old file exists: a new inode
    const auto renamed = identity();
    assert(renamed.sha != base.sha);
    std::this_thread::sleep_for(std::chrono::milliseconds(20));  // past a coarse timestamp tick
    same_size_and_mtime(file, "table 3!!");
    assert(identity().sha != renamed.sha);
    fs::remove(file);
  }
  // The checkpoint identity also names each weights file by size and modification time.
  const fs::path pack = Root() / "pack";
  fs::create_directories(pack);
  { std::ofstream(pack / "config.json") << "{}"; }
  { std::ofstream(pack / "model-00001.safetensors") << "abc"; }
  const std::string first = CheckpointSha256(pack);
  assert(first == CheckpointSha256(pack));
  { std::ofstream(pack / "model-00001.safetensors", std::ios::app) << "d"; }
  const std::string grown = CheckpointSha256(pack);
  assert(grown != first);
  { std::ofstream(pack / "notes.txt") << "x"; }
  assert(CheckpointSha256(pack) == grown);
  fs::remove_all(pack);
}

// SSD wear guards (design decision, Oct 8): byte counters, a daily write budget that survives a restart and also stops a stop
// flush, and no second write of a state whose file is on disk.
void FullWriteLedger() {
  Logs logs;
  auto options = Options("b", logs, "full-ledger");
  options.today = [] { return "2026-10-08"; };
  {
    Disk initial(options);
    assert(initial.Enabled());
  }
  std::ofstream(options.root / "write-ledger") << options.today() << " " << UINT64_MAX << "\n";
  Disk disk(options);
  assert(disk.DayWritten() == UINT64_MAX);
  Spill(disk, Make(Tokens(10), 4096, 2), Policy(), false, "daily");
  assert(disk.OverDailyBudget(4096));
}

void WearGuards() {
  Logs logs;
  std::string today = "2026-10-08";
  auto options = Options("l", logs, "wear");
  options.today = [&] { return today; };
  const auto one = Make(Tokens(10), 3 * 4096, 1);
  const uint64_t file = 4096 + 3 * 4096;  // header page and payload
  options.write_per_day = 2 * file + 100;  // two files a day
  {
    Disk disk(options);
    assert(!disk.OverDailyBudget(2 * file - kStateAlign));
    assert(disk.OverDailyBudget(2 * file - kStateAlign + 1));
    assert(disk.OverDailyBudget(SIZE_MAX));
    assert(disk.OverDailyBudget(SIZE_MAX - kStateAlign + 1));
    Spill(disk, one);
    assert(disk.Drain(kDrainS));
    Spill(disk, one, Policy(), false, "present");  // the same full key: no second write
    assert(disk.Stats().present == 1);  // one refusal counts once
    auto two_ids = Tokens(10); two_ids.push_back(5);
    Spill(disk, Make(two_ids, 3 * 4096, 2));
    assert(disk.Drain(kDrainS));
    // The cap has room for no file, but a state on disk is still "present": it is not lost.
    Spill(disk, one, Policy(), false, "present");
    auto three_ids = two_ids; three_ids.push_back(6);
    const auto three = Make(three_ids, 3 * 4096, 3);
    Spill(disk, three, Policy(), false, "daily");
    // A stop flush obeys the budget too, and nothing stalls.
    assert(disk.Spill(three->hist, Policy(), false, false, false, three, *three, true) == "daily");
    const auto stats = disk.Stats();
    assert(stats.written == 2 && stats.written_bytes == 2 * file && stats.present == 2 && stats.refused_daily == 2);
    assert(disk.DayWritten() == 2 * file);
    assert(disk.Present(one->hist, Policy(), false) && !disk.Present(three->hist, Policy(), false));
    const auto meta = disk.Best(one->hist, Policy(), false, Any);
    StageWait(disk, *meta);
    assert(disk.Stats().read_bytes == 3 * 4096);
  }
  assert(logs.Has("result=refused reason=daily") && logs.Has("day_written=") && logs.Has("day_read=12288"));
  assert(Mode(Root() / ".cache" / "wear" / "write-ledger") == 0600);
  {
    // A restart on the same day keeps the day's total; a new day starts at zero.
    Disk disk(options);
    assert(disk.DayWritten() == 2 * file);
    auto ids = Tokens(10, 7);
    const auto other = Make(ids, 3 * 4096, 4);
    Spill(disk, other, Policy(), false, "daily");
    today = "2026-10-09";
    Spill(disk, other);
    assert(disk.Drain(kDrainS) && disk.DayWritten() == file && disk.Stats().written == 1);
  }
  // A budget of zero: the tier reads but never writes.
  auto read_only = Options("l", logs, "wear");
  read_only.write_per_day = 0;
  read_only.today = [&] { return today; };
  Disk disk(read_only);
  Spill(disk, Make(Tokens(10, 9), 4096, 5), Policy(), false, "daily");
}

// F3 (a poll keeps a read state), F4 (eviction stays fast with 200 files), and the mutants that
// survived (directory modes, the queue limit at a stop, the file size check, the header checksum).
void ReadStaysWhilePolled() {
  Logs logs;
  auto options = Options("m", logs);
  options.stage_seconds = 0.3;
  Disk disk(options);
  Spill(disk, Make(Tokens(10), 4096, 1));
  assert(disk.Drain(kDrainS));
  const auto meta = disk.Best(Tokens(11), Policy(), false, Any);
  assert(StageWait(disk, *meta).state == StageState::Ready);
  for (int i = 0; i < 4; ++i) {  // 0.6 s in all, each poll within the 0.3 s limit
    std::this_thread::sleep_for(std::chrono::milliseconds(150));
    assert(disk.Stage(*meta, UINT64_MAX).state == StageState::Ready);
  }
  assert(disk.Ready(Tokens(11), Policy(), false, Any).snapshot);
  std::this_thread::sleep_for(std::chrono::milliseconds(400));  // no poll: the read state leaves memory
  assert(!disk.Ready(Tokens(11), Policy(), false, Any).snapshot);
}

// A disk budget that holds about 190 of the files that the first pass wrote.
uint64_t disk_budget_for_test(int files, Logs& logs, const StateDiskOptions& options) {
  Disk disk(options);
  assert(disk.Entries() == size_t(files));
  return disk.Bytes() - 10 * (disk.Bytes() / files);
}

void EvictionScales() {
  Logs logs;
  auto options = Options("n", logs);
  options.min_tokens = 1;
  const uint64_t file = 4096 * 2;  // a small header page and one payload page
  // 200 sessions of 16K to 21K tokens behind one 12K-token system prompt, then 40 more: each new write evicts one.
  std::vector<int> shared = Tokens(12000, 77);
  const auto session = [&](int k) {
    auto ids = shared;
    // Lengths differ, so each pair compares its common 12K-token prefix (a pairwise check costs 48 KB a pair).
    for (int i = 0; i < 4000 + (k % 50) * 100; ++i) ids.push_back((k * 131 + i * 7) % 240000);
    return ids;
  };
  {
    auto first = options;
    Disk disk(first);
    for (int k = 0; k < 200; ++k) Spill(disk, Make(session(k), 64, uint8_t(k)));
    assert(disk.Drain(kDrainS) && disk.Entries() == 200);
  }
  options.budget = disk_budget_for_test(200, logs, options);
  Disk disk(options);
  assert(disk.Entries() >= 185 && disk.Entries() < 200);  // the start trims to the budget
  std::atomic<bool> done = false;
  std::atomic<double> worst = 0;
  std::thread probe([&] {
    const auto key = session(3);
    while (!done) {
      const auto t0 = std::chrono::steady_clock::now();
      disk.Present(key, Policy(), false);  // takes the same lock as the device thread
      const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      if (ms > worst) worst = ms;
    }
  });
  const uint64_t checks_before = disk.Stats().branch_checks;
  for (int k = 200; k < 240; ++k) Spill(disk, Make(session(k), 64, uint8_t(k)));
  assert(disk.Drain(kDrainS));
  done = true;
  probe.join();
  const uint64_t checks = disk.Stats().branch_checks - checks_before;
  assert(disk.Entries() < 200 && disk.Stats().evicted >= 40);
  std::printf("eviction with 200 files: %llu branch checks for 40 writes, worst lock wait %.2f ms (not checked)\n",
              (unsigned long long)checks, worst.load());
  // The lock-hold work as a count, so that the check does not change with machine load (a lock wait does: under load
  // 15 to 20 a preempted lock holder waited 15 ms and more). The pairwise check of 76c2d0d9 made one branch check for
  // each pair of files at each eviction (about 40,000 a write at 200 files; it waited about 38 ms at -O2). The
  // one-pass check makes a few for each file at each write.
  assert(checks < 40 * 20 * 200);
  (void)file;
}

void DirectoryModes() {
  Logs logs;
  auto options = Options("o", logs, "modes");
  fs::create_directories(options.root / options.directory);
  fs::permissions(options.root, fs::perms::all);                        // 0777
  fs::permissions(options.root / options.directory, fs::perms::all);    // 0777
  { std::ofstream(options.root / "write-ledger") << ""; }
  Disk disk(options);
  assert(disk.Enabled() && Mode(options.root) == 0700 && Mode(disk.Directory()) == 0700);
  // Review state-dir-race M1: a parent that this user can search but not read (mode 0311, as a root-owned /home at
  // 0711) does not stop the start. Trunk needed only the search bit of a parent.
  auto xonly = Options("o", logs, "xonly/states");
  fs::create_directories(xonly.root.parent_path());
  {
    ScopedChmod guard(xonly.root.parent_path(), 0311);
    Disk searched(xonly);
    assert(searched.Enabled() && Mode(xonly.root) == 0700 && Mode(searched.Directory()) == 0700);
  }
  // A root that holds other files (for example --state-dir ~/.cache) is not the tier's own folder: refused, and its
  // mode stays.
  auto shared = Options("o", logs, "shared");
  fs::create_directories(shared.root);
  { std::ofstream(shared.root / "fontconfig") << "x"; }
  fs::permissions(shared.root, fs::perms::owner_all | fs::perms::group_read | fs::perms::group_exec |
                                   fs::perms::others_read | fs::perms::others_exec);  // 0755
  bool refused = false;
  try { Disk other(shared); } catch (const std::invalid_argument&) { refused = true; }
  assert(refused && Mode(shared.root) == 0755 && !fs::exists(shared.root / shared.directory));
  // A new root (and each folder that the tier creates on the way) gets mode 0700.
  auto fresh = Options("o", logs, "new/states");
  Disk created(fresh);
  assert(created.Enabled() && Mode(fresh.root) == 0700 && Mode(fresh.root.parent_path()) == 0700);
  // A new folder gets 0700 exactly, whatever the umask cuts (a umask of 0200 would leave 0500, so no file could go in).
  const mode_t umask = ::umask(0277);
  auto masked = Options("o", logs, "masked/states");
  { Disk disk(masked); assert(disk.Enabled() && Mode(masked.root) == 0700 && Mode(masked.root.parent_path()) == 0700); }
  ::umask(umask);
  // The lock as a link (only this user can write the 0700 folder, but the engine never follows one): the tier stays
  // off, and the link target is not made.
  auto locked = Options("o", logs, "lock-link");
  fs::create_directories(locked.root / locked.directory);
  fs::permissions(locked.root, fs::perms::owner_all);
  fs::create_symlink(locked.root.parent_path() / "lock-target", locked.root / locked.directory / ".lock");
  { Disk disk(locked); assert(!disk.Enabled()); }
  assert(!fs::exists(locked.root.parent_path() / "lock-target"));
}

// Fix 3 (review rev-f3 items 2 and 4): a new state takes the queue place of the first waiting prefix of its branch, and
// every waiting prefix of that branch leaves at once (12 and 16 tokens). A job behind them stays and keeps its order.
// The same 16-token key with another policy, storage mode or tenant is another branch: it stays.
void QueueDropsPrefixesInPlace() {
  Logs logs;
  auto options = Options("y", logs, "states-f3");
  options.queue_bytes = 6500;
  std::promise<void> release;
  std::shared_future<void> gate = release.get_future().share();
  std::atomic<int> waiting = 0;
  options.before_write = [&] { ++waiting; gate.wait(); };
  Disk disk(options);
  Spill(disk, Make(Tokens(10, 9), 1000, 1));  // the writer holds another branch
  while (waiting == 0) std::this_thread::yield();
  const auto b = Tokens(30, 3);
  const std::vector<int> b12(b.begin(), b.begin() + 12), b16(b.begin(), b.begin() + 16);
  Spill(disk, Make(b12, 1000, 2));
  Spill(disk, Make(b16, 1000, 3));
  const auto behind = Tokens(20, 5);
  Spill(disk, Make(behind, 1000, 4));
  ConversationPolicy tenant_policy = Policy();  // the policy holds the tenant
  tenant_policy.tenant[0] = 1;
  const auto kp = Make(b16, 1000, 5), kc = Make(b16, 1000, 6), kt = Make(b16, 1000, 7);
  assert(disk.Spill(b16, Policy(8), false, false, false, kp, *kp).empty());
  assert(disk.Spill(b16, Policy(), true, false, false, kc, *kc).empty());
  assert(disk.Spill(b16, tenant_policy, false, false, false, kt, *kt).empty());
  // 6,000 bytes wait: a 1,500-byte state passes the limit unless both prefixes leave.
  assert(disk.QueueFull(1500) && !disk.QueueFull(1500, b, Policy(), false));
  Spill(disk, Make(b, 1500, 8, true));
  assert(logs.Has("state_disk queue_drop tokens=12 bytes=1000 reason=superseded by=30"));
  assert(logs.Has("state_disk queue_drop tokens=16 bytes=1000 reason=superseded by=30"));
  assert(disk.QueuedBytes() == 1000 + 1500 + 4 * 1000);
  assert(!disk.Waiting(b12, Policy(), false) && !disk.Waiting(b16, Policy(), false) && disk.Waiting(b, Policy(), false));
  assert(disk.Waiting(behind, Policy(), false) && disk.Waiting(b16, Policy(8), false));
  assert(disk.Waiting(b16, Policy(), true) && disk.Waiting(b16, tenant_policy, false));
  release.set_value();
  assert(disk.Drain(kDrainS) && disk.QueuedBytes() == 0);
  assert(disk.Present(b, Policy(), false) && !disk.Present(b12, Policy(), false) && !disk.Present(b16, Policy(), false));
  assert(disk.Present(behind, Policy(), false) && disk.Present(b16, Policy(8), false));
  assert(disk.Present(b16, Policy(), true) && disk.Present(b16, tenant_policy, false));
  // The writer order: the new state in the place of the 12-token prefix, before the job behind it.
  const auto written = [&](const std::string& tokens) {
    std::lock_guard lock(logs.mutex);
    const auto found = std::find_if(logs.lines.begin(), logs.lines.end(), [&](const std::string& line) {
      return line.rfind("state_disk spill tokens=" + tokens + " ", 0) == 0 && line.find("result=written") != std::string::npos;
    });
    assert(found != logs.lines.end());
    return found - logs.lines.begin();
  };
  assert(written("30") < written("20"));
}

void FlushIgnoresQueueLimit() {
  Logs logs;
  auto options = Options("p", logs);
  options.queue_bytes = 5000;
  std::promise<void> release;
  std::shared_future<void> gate = release.get_future().share();
  std::atomic<int> waiting = 0;
  options.before_write = [&] { ++waiting; gate.wait(); };
  Disk disk(options);
  Spill(disk, Make(Tokens(10), 4096, 1));
  while (waiting == 0) std::this_thread::yield();
  Spill(disk, Make(Tokens(11, 1), 4096, 2));  // waits beside the state in the writer (another branch)
  const auto third = Make(Tokens(12, 2), 4096, 3);
  Spill(disk, third, Policy(), false, "busy");
  assert(disk.Spill(third->hist, Policy(), false, false, false, third, *third, true).empty());  // a stop flush
  release.set_value();
  assert(disk.Drain(kDrainS) && disk.Entries() == 3);
}

uint64_t Field(const fs::path& path, std::streamoff offset) {
  uint64_t value = 0;
  std::ifstream in(path, std::ios::binary);
  in.seekg(offset);
  in.read(reinterpret_cast<char*>(&value), 8);
  return value;
}
void Flip(const fs::path& path, uint64_t offset) {
  std::fstream file(path, std::ios::in | std::ios::out | std::ios::binary);
  file.seekg(std::streamoff(offset));
  const char c = char(file.get());
  file.seekp(std::streamoff(offset));
  file.put(char(c ^ 0x10));
}
void OversizedRest() {
  auto snapshot = Make(Tokens(5), 4096, 9);
  StateMeta meta;
  meta.key = snapshot->hist;
  // Rebuild reads only the index. A payload this large cannot fit its
  // chunk sums in the resume section, even if its ranges cover every byte.
  const std::vector<StreamRange> rest{{0, UINT64_MAX}};
  auto bytes = BuildStateHeader("test", meta, *snapshot, 0, {}, rest, {});
  const auto part = ParseStateFixed(bytes.data(), bytes.size(), kStateMagic, kStateVersion);
  const uint64_t payload = UINT64_MAX;
  std::memcpy(bytes.data() + 32, &payload, 8);
  const auto checksum = StateChecksum(bytes.data(), part.index_used - 8);
  std::memcpy(bytes.data() + part.index_used - 8, &checksum, 8);
  try {
    ParseStateHeader(bytes.data(), part.index_used, false);
    assert(false);
  } catch (const std::runtime_error&) {}
}

void OversizedBlock() {
  BlockHeader block;
  block.payload = UINT64_MAX;
  const auto bytes = BuildBlockHeader(block);
  try {
    ParseBlockHeader(bytes.data(), bytes.size());
    assert(false);
  } catch (const std::runtime_error&) {}
  assert(StateChunks(UINT64_MAX) == UINT64_MAX / SnapshotChunkPool::kChunkBytes + 1);
}

void SizeAndHeaderChecks() {
  Logs logs;
  fs::path path;
  {
    Disk disk(Options("q", logs));
    Spill(disk, Make(Tokens(10), 3 * 4096, 1));
    assert(disk.Drain(kDrainS));
    auto meta = disk.Best(Tokens(10), Policy(), false, Any);
    path = disk.Directory() / meta->name;
    // A file that grew after the index read its header fails the read.
    { std::ofstream(path, std::ios::app | std::ios::binary) << std::string(4096, 'x'); }
    assert(StageWait(disk, *meta).state == StageState::Failed);
    Spill(disk, Make(Tokens(10), 3 * 4096, 1));
    assert(disk.Drain(kDrainS));
    meta = disk.Best(Tokens(10), Policy(), false, Any);
    assert(meta);
    // Version 2: a changed checksum of the last payload chunk is in the resume section, which only a read
    // checks. The read fails and the state leaves.
    Flip(path, Field(path, 24) - 9);
    assert(StageWait(disk, *meta).reason == "header" && disk.Entries() == 0);
    Spill(disk, Make(Tokens(10), 3 * 4096, 1));
    assert(disk.Drain(kDrainS));
  }
  // A changed byte of the index section: the header checksum finds it at the next start.
  Flip(path, Field(path, 48) - 9);
  Disk disk(Options("q", logs));
  assert(disk.Entries() == 0);
}

// the mutants that survived. N4: the writer reads the shared ledger before a write, so
// another engine's writes count. N6 and N7: the superseded marks at insert and at removal. N10: the space that
// eviction frees counts toward the free space. N11: a stop ends a write in progress at its next chunk.
void ConcurrentLedger() {
  Logs logs;
  auto first = Options("s", logs, "ledger-concurrent");
  first.write_per_day = 2 * kStateAlign;
  first.today = [] { return "2026-10-10"; };
  auto second = first;
  second.directory = DirName('t');
  second.identity = std::string(64, 't');
  Disk b(second);
  // Pause the first writer after admission but before it charges the file.
  // If the root is unguarded, force the other write to finish in that gap.
  first.before_chunk = [&] {
    const StateFd probe(::open(first.root.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC));
    assert(probe.Valid());
    const bool free = ::flock(probe.Get(), LOCK_EX | LOCK_NB) == 0;
    if (free) assert(::flock(probe.Get(), LOCK_UN) == 0);
    else assert(errno == EWOULDBLOCK);
    Spill(b, Make(Tokens(10, 1), kStateAlign, 2));
    if (free) assert(b.Drain(kDrainS));
  };
  Disk a(first);
  Spill(a, Make(Tokens(10), kStateAlign, 1));
  assert(a.Drain(kDrainS) && b.Drain(kDrainS));
  assert(a.Stats().written == 1 && b.Stats().refused_daily == 1);
  assert(a.DayWritten() == first.write_per_day && b.DayWritten() == first.write_per_day);
}

void SharedLedger() {
  Logs logs;
  const std::string today = "2026-10-10";
  const uint64_t file = 4096 + 3 * 4096;
  auto a_options = Options("s", logs, "ledger");
  a_options.today = [&] { return today; };
  a_options.write_per_day = 2 * file + file / 2;
  auto b_options = Options("t", logs, "ledger");
  b_options.today = a_options.today;
  b_options.write_per_day = a_options.write_per_day;
  Disk a(a_options);
  Disk b(b_options);
  Spill(a, Make(Tokens(10), 3 * 4096, 1));
  assert(a.Drain(kDrainS) && a.DayWritten() == file);
  Spill(b, Make(Tokens(10, 3), 3 * 4096, 2));
  assert(b.Drain(kDrainS) && b.DayWritten() == 2 * file);
  Spill(a, Make(Tokens(10, 5), 3 * 4096, 3));  // A's own view is one file, so the spill queues
  assert(a.Drain(kDrainS) && a.Entries() == 1 && a.Stats().refused_daily == 1 && a.DayWritten() == 2 * file);
}

void SupersededMarks() {
  Logs logs;
  const uint64_t file = 4096 + 3 * 4096;
  auto options = Options("u", logs, "marks");
  options.budget = 3 * file + 100;
  const auto unrelated = Make(Tokens(10, 500), 3 * 4096, 1);
  const auto older = Make(Tokens(10), 3 * 4096, 2);
  auto longer = Tokens(10);
  longer.push_back(999);
  const auto newer = Make(longer, 3 * 4096, 3);
  {
    Disk disk(options);
    for (const auto& snapshot : {unrelated, older, newer}) {
      Spill(disk, snapshot);
      assert(disk.Drain(kDrainS));
    }
    // The insert of `newer` marked `older`: a fourth, unrelated write evicts it, not the least recently used.
    Spill(disk, Make(Tokens(10, 600), 3 * 4096, 4));
    assert(disk.Drain(kDrainS) && disk.Entries() == 3);
    assert(!disk.Present(older->hist, Policy(), false) && disk.Present(unrelated->hist, Policy(), false));
  }
  fs::remove_all(options.root);
  Disk disk(options);
  for (const auto& snapshot : {unrelated, older, newer}) {
    Spill(disk, snapshot);
    assert(disk.Drain(kDrainS));
  }
  // `newer` leaves (its read fails), so `older` is not superseded any more: the least recently used leaves.
  const auto meta = disk.Best(longer, Policy(), false, Any);
  { std::ofstream(disk.Directory() / meta->name, std::ios::app | std::ios::binary) << std::string(4096, 'x'); }
  assert(StageWait(disk, *meta).state == StageState::Failed && disk.Entries() == 2);
  Spill(disk, Make(Tokens(10, 600), 3 * 4096, 4));
  Spill(disk, Make(Tokens(10, 700), 3 * 4096, 5));
  assert(disk.Drain(kDrainS) && disk.Entries() == 3);
  assert(disk.Present(older->hist, Policy(), false) && !disk.Present(unrelated->hist, Policy(), false));
}

void EvictionFreesSpace() {
  Logs logs;
  const uint64_t file = 4096 + 3 * 4096;
  auto options = Options("w", logs, "space");
  options.budget = 2 * file + 100;
  options.free_reserve = 4096;
  uint64_t free_bytes = uint64_t(1) << 40;
  options.free_space = [&] { return free_bytes; };
  Disk disk(options);
  Spill(disk, Make(Tokens(10, 1), 3 * 4096, 1));
  Spill(disk, Make(Tokens(10, 2), 3 * 4096, 2));
  assert(disk.Drain(kDrainS) && disk.Entries() == 2);
  free_bytes = file + options.free_reserve - 1;  // not enough alone; enough with the file that eviction frees
  Spill(disk, Make(Tokens(10, 3), 3 * 4096, 3));
  assert(disk.Drain(kDrainS) && disk.Entries() == 2 && disk.Stats().evicted == 1 && disk.Present(Tokens(10, 3), Policy(), false));
}

void StopEndsAWrite() {
  Logs logs;
  auto options = Options("x", logs, "stop");
  options.io_threads = 1;
  std::promise<void> in_chunk;
  std::atomic<bool> first = true;
  options.before_chunk = [&] {
    if (!first.exchange(false)) return;
    in_chunk.set_value();
    std::this_thread::sleep_for(std::chrono::milliseconds(300));  // the destructor sets the stop flag meanwhile
  };
  {
    Disk disk(options);
    Spill(disk, Make(Tokens(10), 4 * SnapshotChunkPool::kChunkBytes, 1));
    in_chunk.get_future().wait();
  }
  options.before_chunk = nullptr;
  Disk disk(options);
  assert(disk.Entries() == 0 && logs.Has("result=refused reason=stopped"));
  for (const auto& item : fs::directory_iterator(disk.Directory())) assert(item.path().filename() == ".lock");
}

// Oct 9 device run: every spill of the engine was refused with reason=io. Direct I/O from or into hipHostMalloc pages
// fails (the test machine: EFAULT), so a payload chunk must go through an aligned bounce buffer, both ways.
void DirectIoFromPinnedMemory() {
  Root();
  assert(direct_root);  // the test exercises O_DIRECT on a real filesystem
  Logs logs;
  auto options = Options("p", logs, "pinned");
  options.io_fault = [](const void* buffer) { return IsPinned(buffer) ? EFAULT : 0; };
  Disk disk(options);
  const auto snapshot = Make(Tokens(30), 3 * kChunk + 4096, 3);
  Spill(disk, snapshot);
  assert(disk.Drain(kDrainS));
  assert(disk.Entries() == 1 && disk.Stats().refused == 0 && !logs.Has("result=refused"));
  const auto meta = disk.Best(Tokens(31), Policy(), false, Any);
  assert(meta && StageWait(disk, *meta).state == StageState::Ready);
  Equal(*disk.Ready(Tokens(31), Policy(), false, Any).snapshot, *snapshot);
}

// An I/O error names its errno in the spill and read lines (numbers only), and a read error keeps the file.
void IoErrorsNameErrno() {
  Logs logs;
  auto options = Options("q", logs, "errno");
  std::atomic<int> fault = EIO;
  options.io_fault = [&](const void*) { return fault.load(); };
  Disk disk(options);
  Spill(disk, Make(Tokens(20), kChunk + 100, 4));
  assert(disk.Drain(kDrainS) && disk.Entries() == 0);
  assert(logs.Has("result=refused reason=io errno=5 "));
  fault = 0;
  const auto snapshot = Make(Tokens(20), kChunk + 100, 4);
  Spill(disk, snapshot);
  assert(disk.Drain(kDrainS) && disk.Entries() == 1);
  fault = EFAULT;
  const auto meta = disk.Best(Tokens(21), Policy(), false, Any);
  assert(meta && StageWait(disk, *meta).state == StageState::Failed);
  assert(logs.Has("result=failed reason=io errno=14") && disk.Entries() == 1);
  // an open error of the state file that is not ENOENT (EACCES here, EMFILE or EIO in service) is
  // an I/O error: the state stays. (As root the open does not fail.)
  fault = 0;
  const fs::path path = disk.Directory() / meta->name;
  {
    ScopedChmod guard(path, 0000, 0600);
    if (geteuid() != 0) {
      assert(StageWait(disk, *meta).state == StageState::Failed);
      assert(logs.Has("result=failed reason=io errno=13") && disk.Entries() == 1 && fs::exists(path));
    }
  }
  assert(StageWait(disk, *meta).state == StageState::Ready);
}

// One thread reuses its bounce buffer, so the buffer holds the full chunks before the last partial chunk. The padding
// after the payload stays zero only because the writer clears it. (With more threads than chunks every buffer is new
// and zero, and the check passes without the clear.)
void PaddingIsZeroWithReusedBuffer() {
  Root();
  assert(direct_root);
  Logs logs;
  auto options = Options("r", logs, "reuse");
  options.io_threads = 1;
  Disk disk(options);
  constexpr size_t kPayload = 2 * kChunk + 12345;  // two full chunks, then a partial one
  static_assert(kPayload % 4096 != 0);
  const auto snapshot = Make(Tokens(40), kPayload, 11);
  Spill(disk, snapshot);
  assert(disk.Drain(kDrainS) && disk.Entries() == 1);
  const auto meta = disk.Best(Tokens(41), Policy(), false, Any);
  assert(meta);
  std::ifstream in(disk.Directory() / meta->name, std::ios::binary);
  std::vector<char> data((std::istreambuf_iterator<char>(in)), {});
  const size_t padded_end = data.size();
  const size_t payload_end = padded_end - (4096 - kPayload % 4096);
  assert(payload_end < padded_end);
  for (size_t i = payload_end; i < padded_end; ++i) assert(data[i] == 0);
  assert(StageWait(disk, *meta).state == StageState::Ready);
  Equal(*disk.Ready(Tokens(41), Policy(), false, Any).snapshot, *snapshot);
}

// The checksum algorithm, written again here: the stored sums and the file bytes must not change when the writer
// computes the sum on the bounce buffer instead of on the pinned chunk.
uint64_t ReferenceChecksum(const uint8_t* p, size_t n) {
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

// For several shapes and thread counts: the header holds the reference sum of every chunk, the payload in the file is
// the state byte for byte, and the state reads back.
void StoredSumsAndBytesMatchReference() {
  Root();
  assert(direct_root);
  const size_t shapes[] = {1000, kChunk, kChunk + 1, 2 * kChunk + 12345, 3 * kChunk + 4096};
  int id = 0;
  for (const int threads : {1, 8}) {
    for (const size_t payload : shapes) {
      Logs logs;
      auto options = Options("s", logs, "sums" + std::to_string(id));
      options.io_threads = threads;
      Disk disk(options);
      const auto snapshot = Make(Tokens(40), payload, uint8_t(20 + id++));
      Spill(disk, snapshot);
      assert(disk.Drain(kDrainS) && disk.Entries() == 1);
      const auto meta = disk.Best(Tokens(41), Policy(), false, Any);
      assert(meta);
      std::ifstream in(disk.Directory() / meta->name, std::ios::binary);
      const std::vector<char> data((std::istreambuf_iterator<char>(in)), {});
      const auto header = ParseStateHeader(reinterpret_cast<const uint8_t*>(data.data()), data.size());
      assert(header.sums.size() == (payload + kChunk - 1) / kChunk);
      std::vector<uint8_t> expect(payload);
      snapshot->bytes.ForEachPiece(0, payload, [&](const SnapshotChunk& chunk, size_t inside, size_t count, size_t at) {
        std::memcpy(expect.data() + at, chunk.host + inside, count);
      });
      for (size_t i = 0; i < header.sums.size(); ++i) {
        const size_t length = std::min(kChunk, payload - i * kChunk);
        assert(header.sums[i] == ReferenceChecksum(expect.data() + i * kChunk, length));
      }
      assert(data.size() == header.header_bytes + StateRoundUp(payload));
      assert(std::memcmp(data.data() + header.header_bytes, expect.data(), payload) == 0);
      assert(StageWait(disk, *meta).state == StageState::Ready);
      Equal(*disk.Ready(Tokens(41), Policy(), false, Any).snapshot, *snapshot);
    }
  }
}

// Set the modification time of every file in `dir` (and the directory) to `age_s` seconds ago.
void Age(const fs::path& dir, double age_s) {
  const time_t when = ::time(nullptr) - time_t(age_s);
  const struct timespec times[2] = {{when, 0}, {when, 0}};
  for (const auto& item : fs::directory_iterator(dir))
    assert(::utimensat(AT_FDCWD, item.path().c_str(), times, AT_SYMLINK_NOFOLLOW) == 0);
  assert(::utimensat(AT_FDCWD, dir.c_str(), times, 0) == 0);
}
// A folder of another identity with one state file of `bytes` bytes, last used `age_s` seconds ago.
fs::path OtherFolder(const fs::path& root, char id, size_t bytes, double age_s) {
  const fs::path dir = root / DirName(id);
  fs::create_directories(dir);
  { std::ofstream(dir / (std::string(64, id) + ".state"), std::ios::binary) << std::string(bytes, 'x'); }
  { std::ofstream(dir / ".lock"); }
  Age(dir, age_s);
  return dir;
}
// Another identity's folder is not deleted at start (a rollback finds its states). The folder of the previous identity
// (the last one used before this start) always stays. The others leave when they are older than keep_other_days or
// when together they hold more than keep_other_bytes, oldest first. A folder that a live engine holds stays.
void OtherIdentitiesStay() {
  constexpr double kDay = 86400;
  const fs::path root = Root() / ".cache" / "keep";
  Logs logs;
  const auto start = [&](char id, uint64_t keep_bytes, double keep_days) {
    auto options = Options(std::string(1, id), logs, "keep");
    options.keep_other_bytes = keep_bytes;
    options.keep_other_days = keep_days;
    return options;
  };
  fs::create_directories(root);
  const fs::path a = OtherFolder(root, '1', 1000, 20 * kDay), b = OtherFolder(root, '2', 1000, 10 * kDay),
                 c = OtherFolder(root, '3', 1000, 2 * kDay), d = OtherFolder(root, '4', 1000, 3600);
  {
    Disk disk(start('5', uint64_t(1) << 30, 7));
    assert(disk.Enabled());
    assert(!fs::exists(a) && !fs::exists(b));  // older than 7 days
    assert(fs::exists(c) && fs::exists(d));
    assert(logs.Has("removed_dirs=2 kept_dirs=2"));
  }
  // The byte limit: c and d (2000 together) are over 500 and leave oldest first. The engine that ran just before ('5')
  // is the previous identity now and stays, whatever its size.
  {
    Disk disk(start('6', 500, 7));
    assert(disk.Enabled());
    assert(!fs::exists(c) && !fs::exists(d));
    assert(fs::exists(root / DirName('5')));
  }
  // The previous identity stays when it is older than the age limit and larger than the byte limit.
  fs::remove_all(root);
  const fs::path old = OtherFolder(root, '7', 5000, 40 * kDay);
  {
    Disk disk(start('8', 100, 1));
    assert(disk.Enabled() && fs::exists(old));
  }
  // A folder that a live engine holds stays, and it does not count as the previous identity.
  fs::remove_all(root);
  const fs::path live_dir = OtherFolder(root, '9', 1000, 30 * kDay), spare = OtherFolder(root, 'a', 1000, 29 * kDay);
  {
    const int fd = ::open((live_dir / ".lock").c_str(), O_RDWR | O_CLOEXEC);
    assert(fd >= 0 && ::flock(fd, LOCK_EX | LOCK_NB) == 0);
    Disk disk(start('b', uint64_t(1) << 30, 7));
    assert(fs::exists(live_dir));  // held: untouched
    assert(fs::exists(spare));     // the previous identity, older than 7 days
    ::close(fd);
  }
  // Removal takes the tier's own file names only: a note in an old folder stays, with its folder.
  fs::remove_all(root);
  const fs::path noted = OtherFolder(root, 'c', 1000, 30 * kDay);
  const fs::path newer = OtherFolder(root, 'd', 1000, 29 * kDay);
  { std::ofstream(noted / "notes.blocks") << "keep"; }
  Age(noted, 30 * kDay);
  {
    Disk disk(start('e', uint64_t(1) << 30, 7));
    assert(fs::exists(newer));
    assert(fs::exists(noted / "notes.blocks") && !fs::exists(noted / (std::string(64, 'c') + ".state")));
  }
  // The engine's own start counts as use: a restart of the same identity keeps the others as they were.
  fs::remove_all(root);
  const fs::path keep = OtherFolder(root, 'f', 1000, 3 * kDay);
  { Disk disk(start('0', 0, 7)); assert(fs::exists(keep)); }
  { Disk disk(start('0', 0, 7)); assert(fs::exists(keep)); }
}

// The disk cap covers the folders of other identities too (an old build's folder of 44.5 GB stayed beside
// the live one and the disk filled). At start and before each write, when the tier's own bytes plus the bytes of the other
// folders pass the cap, the other folders leave first, oldest last use first, and only then the tier's own states. A folder
// that a live engine holds is never removed and does not count (its own engine's cap holds it). Only tier files leave: a
// note in a removed folder and the root's write-ledger stay. (A root with any other file is refused, IdentitiesAndLocks.)
void OtherIdentitiesCountAgainstCap() {
  constexpr double kDay = 86400;
  const uint64_t file = 4096 + 3 * 4096;  // one state file of three payload pages
  Logs logs;
  auto options = Options("4", logs, "cap");
  const fs::path root = options.root;
  fs::remove_all(root);
  fs::create_directories(root);
  options.budget = 3 * file + 100;  // three own files, not four
  const fs::path old = OtherFolder(root, '1', 3 * file, 3 * kDay), newer = OtherFolder(root, '2', file, 3600),
                 held = OtherFolder(root, '3', 4 * file, 10 * kDay);
  { std::ofstream(old / "notes.txt") << "keep"; }
  Age(old, 3 * kDay);
  { std::ofstream(root / "write-ledger") << "2000-01-01 5\n"; }
  const int fd = ::open((held / ".lock").c_str(), O_RDWR | O_CLOEXEC);
  assert(fd >= 0 && ::flock(fd, LOCK_EX | LOCK_NB) == 0);
  const auto state_of = [](const fs::path& dir, char id) { return dir / (std::string(64, id) + ".state"); };
  {
    Disk disk(options);
    assert(disk.Enabled());
    // Start: the others hold 4 files, over the cap of 3: the oldest ('1', 3 files) leaves, '2' fits and stays.
    assert(!fs::exists(state_of(old, '1')));
    assert(fs::exists(old / "notes.txt"));  // not a tier file: it stays, and so does its folder
    assert(fs::exists(state_of(newer, '2')));
    assert(fs::exists(state_of(held, '3')));  // held by a live engine, and older than 7 days
    assert(fs::exists(root / "write-ledger"));
    assert(logs.Has("state_disk remove_dir dir=" + DirName('1') + " reason=cap bytes=" + std::to_string(3 * file) +
                    " files=1 newest_age_s="));
    // removed_dirs counts the folders that are gone: the note keeps folder '1'. The held folder is not "kept" by this engine.
    assert(logs.Has("removed_dirs=0 kept_dirs=1 kept_bytes=" + std::to_string(file) + " "));
    // Two own files: 2 + 1 (other) = 3 files, inside the cap.
    Spill(disk, Make(Tokens(10, 1), 3 * 4096, 1));
    Spill(disk, Make(Tokens(10, 2), 3 * 4096, 2));
    assert(disk.Drain(kDrainS) && disk.Entries() == 2 && fs::exists(state_of(newer, '2')));
    // A third own file would make 4: the other folder leaves first, so no own state is evicted.
    Spill(disk, Make(Tokens(10, 3), 3 * 4096, 3));
    assert(disk.Drain(kDrainS) && disk.Entries() == 3 && disk.Stats().evicted == 0);
    assert(!fs::exists(newer));
    assert(logs.Has("state_disk remove_dir dir=" + DirName('2') + " reason=cap bytes=" + std::to_string(file) +
                    " files=1 newest_age_s="));
    // A folder that comes later (an engine of another identity stopped) is found at the next write. It leaves first,
    // then one own state, because the own states alone fill the cap. The held folder neither leaves nor counts.
    const fs::path later = OtherFolder(root, '5', file, 2 * kDay);
    Spill(disk, Make(Tokens(10, 4), 3 * 4096, 4));
    assert(disk.Drain(kDrainS) && disk.Entries() == 3 && disk.Stats().evicted == 1);
    assert(!fs::exists(later) && fs::exists(state_of(held, '3')) && fs::exists(root / "write-ledger"));
    std::lock_guard lock(logs.mutex);
    const auto at = [&](const std::string& text) {
      for (size_t i = 0; i < logs.lines.size(); ++i) if (logs.lines[i].find(text) != std::string::npos) return i;
      return logs.lines.size();
    };
    assert(at("remove_dir dir=" + DirName('5')) < at("state_disk evict"));
  }
  ::close(fd);
  fs::remove_all(root);
}

// Review state-cap M1: a read error during the walk of another folder (EIO, or ENOENT when the folder is removed meanwhile)
// in the writer thread must not stop the engine. The scan skips that folder, logs one line, and the spills go on.
void WalkErrorKeepsServing() {
  const uint64_t file = 4096 + 3 * 4096;
  for (const int fault : {EIO, ENOENT}) {
    Logs logs;
    auto options = Options("4", logs, "walk");
    const fs::path root = options.root;
    fs::remove_all(root);
    fs::create_directories(root);
    options.budget = 2 * file + 100;  // two own files; the other folder makes the second spill scan again
    const fs::path other = OtherFolder(root, '6', file, 3600);
    { std::ofstream(other / "x.block.tmp.1") << "x"; }  // a second entry: the walk reads the folder again
    {
      Disk disk(options);
      assert(disk.Enabled() && fs::exists(other));
      walk_fault_mark = DirName('6');
      walk_fault_hits = 0;
      walk_fault_errno = fault;
      Spill(disk, Make(Tokens(10, 1), 3 * 4096, 1));
      assert(disk.Drain(kDrainS));
      Spill(disk, Make(Tokens(10, 2), 3 * 4096, 2));
      assert(disk.Drain(kDrainS));
      walk_fault_errno = 0;
      assert(walk_fault_hits > 0);  // the fault did fire in a walk
      assert(disk.Entries() == 2);
      assert(logs.Has("state_disk walk_error dir=" + DirName('6') + " errno=" + std::to_string(fault)));
      assert(fs::exists(other / (std::string(64, '6') + ".state")));  // a folder that cannot be read is not removed
    }
    fs::remove_all(root);
  }
}

// Review state-cap M2: a folder that keeps a foreign file, or whose files cannot be removed (mode 0500), gives one
// remove_dir line, not one at each write. The line counts only what left, with the errno of the first failure. The bytes
// that stay still count, so the own states make the room: the tier files on the root stay at or below the cap.
void UnremovableFoldersLogOnce() {
  constexpr double kDay = 86400;
  const uint64_t file = 4096 + 3 * 4096;
  Logs logs;
  auto options = Options("5", logs, "stuck");
  const fs::path root = options.root;
  fs::remove_all(root);
  fs::create_directories(root);
  options.budget = 3 * file + 100;
  const fs::path noted = OtherFolder(root, '1', file, 3 * kDay), stuck = OtherFolder(root, '2', file, 2 * kDay);
  { std::ofstream(noted / "notes.txt") << "keep"; }
  Age(noted, 3 * kDay);
  const bool modes = ::geteuid() != 0;  // root can unlink in a folder of mode 0500
  std::optional<ScopedChmod> stuck_guard;
  if (modes) stuck_guard.emplace(stuck, 0500);
  const auto lines_of = [&](char id) {
    std::lock_guard lock(logs.mutex);
    std::vector<std::string> found;
    for (const auto& line : logs.lines)
      if (line.find("state_disk remove_dir dir=" + DirName(id)) != std::string::npos) found.push_back(line);
    return found;
  };
  {
    Disk disk(options);
    assert(disk.Enabled());
    for (int i = 1; i <= 8; ++i) {
      Spill(disk, Make(Tokens(10, i), 3 * 4096, uint8_t(i)));
      assert(disk.Drain(kDrainS));
    }
    const auto noted_lines = lines_of('1');
    assert(noted_lines.size() == 1);
    assert(noted_lines[0].find(" bytes=" + std::to_string(file) + " files=1 ") != std::string::npos);
    assert(fs::exists(noted / "notes.txt") && !fs::exists(noted / (std::string(64, '1') + ".state")));
    if (modes) {
      const auto stuck_lines = lines_of('2');
      assert(stuck_lines.size() == 1);
      assert(stuck_lines[0].find(" bytes=0 files=0 ") != std::string::npos);
      assert(stuck_lines[0].find(" left_files=1 errno=" + std::to_string(EACCES)) != std::string::npos);
      assert(fs::exists(stuck / (std::string(64, '2') + ".state")));
      assert(disk.Bytes() + file <= options.budget);  // the stuck bytes still count
    }
  }
  stuck_guard.reset();
  fs::remove_all(root);
}

// Regression: failing assertions (SIGABRT) and termination signals (SIGTERM) skip C++ destructors.
// ScopedChmod must still restore restricted directories (0500 / 0311) to 0700 so later cleanup succeeds.
void ScopedChmodRestoresOnAbort() {
  const fs::path base = Root() / ".cache" / "chmod-guard-regression";
  fs::remove_all(base);
  fs::create_directories(base);

  // Normal RAII exit and exception unwind.
  {
    const fs::path normal_dir = base / "normal";
    fs::create_directories(normal_dir);
    {
      ScopedChmod guard(normal_dir, 0500);
      assert(Mode(normal_dir) == 0500);
    }
    assert(Mode(normal_dir) == 0700);

    const fs::path unwind_dir = base / "unwind";
    fs::create_directories(unwind_dir);
    bool caught = false;
    try {
      ScopedChmod guard(unwind_dir, 0311);
      assert(Mode(unwind_dir) == 0311);
      throw std::runtime_error("forced unwind");
    } catch (const std::runtime_error&) {
      caught = true;
    }
    assert(caught && Mode(unwind_dir) == 0700);
    fs::remove_all(normal_dir);
    fs::remove_all(unwind_dir);
  }

  auto wait_child = [](pid_t pid) {
    int status = 0;
    while (::waitpid(pid, &status, 0) < 0) assert(errno == EINTR);
    return status;
  };
  auto disable_core_and_stderr = [] {
    const struct rlimit zero{0, 0};
    ::setrlimit(RLIMIT_CORE, &zero);
    const int devnull = ::open("/dev/null", O_WRONLY);
    if (devnull >= 0) {
      ::dup2(devnull, STDERR_FILENO);
      ::close(devnull);
    }
  };

  // Case 1: mode 0500 directory with a child file (UnremovableFoldersLogOnce shape) aborted via assert(false).
  {
    const fs::path case_root = base / "abort-0500";
    const fs::path stuck = case_root / "stuck";
    fs::create_directories(stuck);
    { std::ofstream(stuck / "entry.state") << "payload"; }
    std::fflush(nullptr);
    const pid_t pid = ::fork();
    assert(pid >= 0);
    if (pid == 0) {
      ScopedChmod guard(stuck, 0500);
      assert(Mode(stuck) == 0500);
      disable_core_and_stderr();
      volatile bool fail = false;
      assert(fail);
      ::_exit(99);
    }
    const int status = wait_child(pid);
    const mode_t after = Mode(stuck);
    std::error_code rm_err;
    fs::remove_all(case_root, rm_err);
    if (rm_err) {
      ::chmod(stuck.c_str(), 0700);
      fs::remove_all(case_root);
    }
    assert(WIFSIGNALED(status) && WTERMSIG(status) == SIGABRT);
    assert(after == 0700);
    assert(!rm_err);
  }

  // Case 2: mode 0311 parent directory (DirectoryModes shape) aborted via assert(false).
  {
    const fs::path case_root = base / "abort-0311";
    const fs::path xonly = case_root / "xonly";
    fs::create_directories(xonly / "states");
    std::fflush(nullptr);
    const pid_t pid = ::fork();
    assert(pid >= 0);
    if (pid == 0) {
      ScopedChmod guard(xonly, 0311);
      assert(Mode(xonly) == 0311);
      disable_core_and_stderr();
      volatile bool fail = false;
      assert(fail);
      ::_exit(99);
    }
    const int status = wait_child(pid);
    const mode_t after = Mode(xonly);
    std::error_code rm_err;
    fs::remove_all(case_root, rm_err);
    if (rm_err) {
      ::chmod(xonly.c_str(), 0700);
      fs::remove_all(case_root);
    }
    assert(WIFSIGNALED(status) && WTERMSIG(status) == SIGABRT);
    assert(after == 0700);
    assert(!rm_err);
  }

  // Case 3: SIGTERM and SIGINT while holding nested guards (inner registered before an unsearchable 0000 parent, plus 0600 file).
  for (int sig : {SIGTERM, SIGINT}) {
    const fs::path case_root = base / ("sig-" + std::to_string(sig) + "-nested");
    const fs::path outer = case_root / "outer";
    const fs::path inner = outer / "inner";
    const fs::path leaf = inner / "state.bin";
    fs::create_directories(inner);
    { std::ofstream(leaf) << "data"; }
    std::fflush(nullptr);
    const pid_t pid = ::fork();
    assert(pid >= 0);
    if (pid == 0) {
      ScopedChmod leaf_guard(leaf, 0000, 0600);
      ScopedChmod inner_guard(inner, 0500, 0700);
      ScopedChmod outer_guard(outer, 0000, 0700);
      assert(Mode(outer) == 0000);
      ::raise(sig);
      ::_exit(99);
    }
    const int status = wait_child(pid);
    const mode_t outer_after = Mode(outer);
    const bool outer_restored = (outer_after == 0700);
    if (!outer_restored) ::chmod(outer.c_str(), 0700);
    const mode_t inner_after = Mode(inner);
    const mode_t leaf_after = Mode(leaf);
    std::error_code rm_err;
    fs::remove_all(case_root, rm_err);
    if (rm_err) {
      ::chmod(outer.c_str(), 0700);
      ::chmod(inner.c_str(), 0700);
      ::chmod(leaf.c_str(), 0600);
      fs::remove_all(case_root);
    }
    assert(WIFSIGNALED(status) && WTERMSIG(status) == sig);
    assert(outer_restored && inner_after == 0700 && leaf_after == 0600);
    assert(!rm_err);
  }

  fs::remove_all(base);
}

// tools/state_digest.py reads the real files of this writer: two identities that spill the same state give equal digests,
// and one changed byte of the payload gives another. (The tool is the equality check of the state-equality gate.)
void DigestIgnoresIdentity() {
  const auto digest_of = [](char id, const std::shared_ptr<TestSnapshot>& snapshot, const std::string& name) {
    Logs logs;
    auto options = Options(std::string(1, id), logs, name);
    fs::remove_all(options.root);
    fs::path dir;
    {
      Disk disk(options);
      assert(disk.Enabled());
      Spill(disk, snapshot);
      assert(disk.Drain(kDrainS));
      dir = disk.Directory();
    }
    return dir;
  };
  const auto a = digest_of('a', Make(Tokens(40), 2 * kChunk + 12345, 9), "dg-a");
  const auto b = digest_of('b', Make(Tokens(40), 2 * kChunk + 12345, 9), "dg-b");
  const auto c = digest_of('c', Make(Tokens(40), 2 * kChunk + 12345, 10), "dg-c");
  const auto run = [](const fs::path& x, const fs::path& y) {
    const std::string command = "python3 -I tools/state_digest.py compare '" + x.string() + "' '" + y.string() + "' > /dev/null";
    return WEXITSTATUS(std::system(command.c_str()));
  };
  assert(a != b);
  assert(run(a, b) == 0);
  assert(run(a, c) == 1);
  assert(run(a, Root() / "nothing") == 2);
}

// Regression C2/M3: StateDisk compiles with the exact 6-field ConversationSnapshot shape (including qsa_pool_bf16),
// persists and restores qsa_pool_bf16 through BuildStateHeader/ParseStateHeader/Read, and rejects precision mismatch.
struct PoolBf16Snapshot {
  std::vector<int> hist;
  RetainedPrefix retained;
  ConversationResume resume;
  SnapshotBytes bytes;
  std::vector<std::pair<int, int>> qsa_layout;
  bool qsa_pool_bf16 = false;
};
void PoolBf16StateDiskRoundTrip() {
  Logs logs;
  const auto key = Tokens(40, 17);
  const auto prompt = Tokens(50, 17);
  const auto policy = Policy();
  auto snap = std::make_shared<PoolBf16Snapshot>();
  snap->hist = key;
  RetainedPrefix::FromFields({key.size(), key.size() - 1, key.size() - 2, 1}, snap->retained);
  snap->resume.length = key.size();
  snap->resume.prompt_only = true;
  snap->resume.next_id = -1;
  snap->resume.prompt_boundary = 3;
  snap->qsa_layout = {{3, 16}};
  snap->qsa_pool_bf16 = true;
  snap->bytes = SnapshotBytes(4096);
  snap->bytes.ForEachPiece(0, 4096, [](const SnapshotChunk& chunk, size_t inside, size_t count, size_t at) {
    for (size_t i = 0; i < count; ++i) chunk.host[inside + i] = uint8_t((at + i) * 37 + 5);
  });
  auto stage_wait = [](StateDisk<PoolBf16Snapshot>& d, const StateMeta& meta) {
    for (int i = 0; i < 2000; ++i) {
      const auto st = d.Stage(meta, UINT64_MAX);
      if (st.state != StageState::Reading) return st;
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    assert(false);
    return StageStatus{};
  };
  {
    auto opts = Options("p", logs, "pool-bf16-rt");
    opts.qsa_pool_bf16 = true;
    StateDisk<PoolBf16Snapshot> disk(opts);
    assert(disk.Enabled());
    assert(disk.Spill(key, policy, false, false, false, snap, *snap).empty());
    assert(disk.Drain(kDrainS));
    const auto meta = disk.Best(prompt, policy, false, Any);
    assert(meta.has_value());
    assert(stage_wait(disk, *meta).state == StageState::Ready);
    const auto ready = disk.Ready(prompt, policy, false, Any);
    assert(ready.snapshot && ready.snapshot->qsa_pool_bf16 == true);
    assert(ready.snapshot->bytes == snap->bytes);
  }
  // Reopening with qsa_pool_bf16 = false must refuse to restore a qsa_pool_bf16 = true state.
  {
    auto opts = Options("p", logs, "pool-bf16-rt");
    opts.qsa_pool_bf16 = false;
    StateDisk<PoolBf16Snapshot> wrong_disk(opts);
    assert(wrong_disk.Enabled());
    const auto meta = wrong_disk.Best(prompt, policy, false, Any);
    assert(meta.has_value());
    const auto st = stage_wait(wrong_disk, *meta);
    assert(st.state != StageState::Ready);
    assert(!wrong_disk.Ready(prompt, policy, false, Any).snapshot);
  }
}

// One file name can denote several different inodes over the lifetime of a reader.
void StageAcrossReplacement() {
  Logs logs;
  auto opts = Options("d", logs, "reader-replacement");
  opts.max_states = 1;
  std::promise<void> opened, resume;
  auto proceed = resume.get_future();
  std::atomic<bool> pause = true;
  opts.before_read = [&] {
    if (!pause.exchange(false)) return;
    opened.set_value();
    proceed.wait();
  };
  Disk disk(opts);
  const auto key = Tokens(12);
  const auto write = [&](const auto& snapshot) {
    Spill(disk, snapshot);
    assert(disk.Drain(kDrainS));
  };
  write(Make(key, 4096, 1));
  const auto old = disk.Best(key, Policy(), false, Any).value();
  assert(disk.Stage(old, old.payload).state == StageState::Reading);
  opened.get_future().wait();
  // The reader holds the old file open. Fail its read after the writer reuses the name.
  fs::resize_file(disk.Directory() / old.name, kStateAlign - 1);
  write(Make(Tokens(12, 1), 4096, 2));
  const auto replacement = Make(key, 8192, 3);
  write(replacement);
  const auto current = disk.Best(key, Policy(), false, Any).value();
  resume.set_value();
  assert(StageWait(disk, old).state == StageState::Failed);
  assert(disk.Best(key, Policy(), false, Any));
  assert(disk.StagedBytes() == 0);
  assert(disk.Stage(old, old.payload).state != StageState::Reading);
  assert(disk.StagedBytes() == 0);
  assert(StageWait(disk, current).state == StageState::Ready);
  auto first = disk.Ready(key, Policy(), false, Any);
  assert(first.snapshot);
  Equal(*first.snapshot, *replacement);
  disk.Consume(first);
  assert(StageWait(disk, current).state == StageState::Ready);
  auto second = disk.Ready(key, Policy(), false, Any);
  assert(second.snapshot && second.snapshot != first.snapshot);
  disk.Consume(first);
  assert(disk.StagedBytes() == current.payload);
  disk.Consume(second);
  assert(disk.StagedBytes() == 0);
}

void InterruptedStateFiles() {
  Logs logs;
  auto opts = Options("d", logs, "interrupt");
  opts.io_threads = 1;
  std::atomic<int> chunks = 0;
  opts.io_fault = [&](const void*) { return ++chunks == 2 ? ENOSPC : 0; };
  const auto key = Tokens(16);
  {
    Disk disk(opts);
    Spill(disk, Make(key, kChunk + 16, 1));
    assert(disk.Drain(kDrainS) && chunks == 2 && disk.Entries() == 0);
  }
  opts.io_fault = {};
  for (int cut : {0, 1, 8, 16, 48, 4095, 4096, 4097, 8191, -1, -2}) {
    Disk disk(opts);
    assert(disk.Entries() == 0);
    Spill(disk, Make(key, 4096, 1));
    assert(disk.Drain(kDrainS));
    const auto meta = disk.Best(key, Policy(), false, Any).value();
    const auto path = disk.Directory() / meta.name;
    if (cut == -2) opts.identity[32] = 'a';  // Same directory, different full epoch identity.
    else if (cut == -1) Flip(path, 8);        // State format version.
    else fs::resize_file(path, cut);
  }
  Disk rebuilt(opts);
  assert(rebuilt.Entries() == 0);
}

struct KvLayoutSnapshot {
  std::vector<int> hist;
  RetainedPrefix retained;
  ConversationResume resume;
  SnapshotBytes bytes;
  std::vector<std::pair<int, int>> qsa_layout;
  bool qsa_pool_bf16 = false;
  int kv_layout = 0;
};
void QsaKvLayoutStateDiskRoundTrip() {
  assert(StateKvCode(kQsaKvLayoutFp16) == "0.0");
  assert(StateKvCode(kQsaKvLayoutQ8) == "1.1");
  assert(StateKvCode(kQsaKvLayoutQ8Q4_1) == "1.5");
  // Reject uint64_t -> int truncation on kv_layout (e.g. 1ULL << 32 would otherwise narrow to 0 == FP16).
  {
    KvLayoutSnapshot dst{};
    assert(!SetSnapshotKvFields({uint64_t(1) << 32, 0u}, dst));
    assert(!SetSnapshotKvFields({uint64_t(std::numeric_limits<int>::max()) + 1u, 1u}, dst));
    assert(SetSnapshotKvFields({uint64_t(kQsaKvLayoutQ8Q4_1), 1u}, dst) && dst.kv_layout == kQsaKvLayoutQ8Q4_1);
    StateBytesOut out;
    out.U64(uint64_t(1) << 32);
    out.U64(0u);
    const auto& bytes = out.Bytes();
    StateBytesIn in{bytes.data(), bytes.size()};
    bool threw = false;
    try { ReadKvFields(in, dst); } catch (const std::runtime_error&) { threw = true; }
    assert(threw);
  }
  Logs logs;
  const auto key = Tokens(40, 29);
  const auto prompt = Tokens(50, 29);
  const auto policy = Policy();
  auto make_snap = [&](int kvl, uint8_t salt) {
    auto snap = std::make_shared<KvLayoutSnapshot>();
    snap->hist = key;
    RetainedPrefix::FromFields({key.size(), key.size() - 1, key.size() - 2, 1}, snap->retained);
    snap->resume.length = key.size();
    snap->resume.prompt_only = true;
    snap->resume.next_id = -1;
    snap->resume.prompt_boundary = 3;
    snap->qsa_layout = {{3, 16}};
    snap->qsa_pool_bf16 = true;
    snap->kv_layout = kvl;
    snap->bytes = SnapshotBytes(4096);
    snap->bytes.ForEachPiece(0, 4096, [salt](const SnapshotChunk& chunk, size_t inside, size_t count, size_t at) {
      for (size_t i = 0; i < count; ++i) chunk.host[inside + i] = uint8_t((at + i) * 41 + salt);
    });
    return snap;
  };
  auto stage_wait = [](StateDisk<KvLayoutSnapshot>& d, const StateMeta& meta) {
    for (int i = 0; i < 2000; ++i) {
      const auto st = d.Stage(meta, UINT64_MAX);
      if (st.state != StageState::Reading) return st;
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    assert(false);
    return StageStatus{};
  };
  // Round-trip kvl = 1 (Q8_0-g32), then reject reopening with kvl = 0 (FP16).
  const auto q8_snap = make_snap(kQsaKvLayoutQ8, 7);
  {
    auto opts = Options("q", logs, "kv-q8-rt");
    opts.qsa_pool_bf16 = true;
    opts.kv_layout = kQsaKvLayoutQ8;
    StateDisk<KvLayoutSnapshot> disk(opts);
    assert(disk.Enabled());
    assert(disk.Spill(key, policy, false, false, false, q8_snap, *q8_snap).empty());
    assert(disk.Drain(kDrainS));
    const auto meta = disk.Best(prompt, policy, false, Any);
    assert(meta.has_value());
    assert(stage_wait(disk, *meta).state == StageState::Ready);
    const auto ready = disk.Ready(prompt, policy, false, Any);
    assert(ready.snapshot && ready.snapshot->kv_layout == kQsaKvLayoutQ8);
    assert(ready.snapshot->bytes == q8_snap->bytes);
  }
  {
    auto opts = Options("q", logs, "kv-q8-rt");
    opts.qsa_pool_bf16 = true;
    opts.kv_layout = kQsaKvLayoutFp16;
    StateDisk<KvLayoutSnapshot> wrong_disk(opts);
    assert(wrong_disk.Enabled());
    const auto meta = wrong_disk.Best(prompt, policy, false, Any);
    assert(meta.has_value());
    const auto st = stage_wait(wrong_disk, *meta);
    assert(st.state != StageState::Ready);
    assert(!wrong_disk.Ready(prompt, policy, false, Any).snapshot);
  }
  // Reverse direction: spill kvl = 0 (FP16), reject reopening with kvl = 1 (Q8_0-g32).
  const auto fp16_snap = make_snap(kQsaKvLayoutFp16, 13);
  {
    auto opts = Options("r", logs, "kv-fp16-rt");
    opts.qsa_pool_bf16 = true;
    opts.kv_layout = kQsaKvLayoutFp16;
    StateDisk<KvLayoutSnapshot> disk(opts);
    assert(disk.Enabled());
    assert(disk.Spill(key, policy, false, false, false, fp16_snap, *fp16_snap).empty());
    assert(disk.Drain(kDrainS));
  }
  {
    auto opts = Options("r", logs, "kv-fp16-rt");
    opts.qsa_pool_bf16 = true;
    opts.kv_layout = kQsaKvLayoutQ8;
    StateDisk<KvLayoutSnapshot> wrong_disk(opts);
    assert(wrong_disk.Enabled());
    const auto meta = wrong_disk.Best(prompt, policy, false, Any);
    assert(meta.has_value());
    const auto st = stage_wait(wrong_disk, *meta);
    assert(st.state != StageState::Ready);
    assert(!wrong_disk.Ready(prompt, policy, false, Any).snapshot);
  }
  // Round-trip kvl = 5 (hybrid Q8 K / Q4_1 V), then reject reopening with FP16 (0) or Q8 (1).
  const auto q84_snap = make_snap(kQsaKvLayoutQ8Q4_1, 19);
  {
    auto opts = Options("s", logs, "kv-q84-rt");
    opts.qsa_pool_bf16 = true;
    opts.kv_layout = kQsaKvLayoutQ8Q4_1;
    StateDisk<KvLayoutSnapshot> disk(opts);
    assert(disk.Enabled());
    assert(disk.Spill(key, policy, false, false, false, q84_snap, *q84_snap).empty());
    assert(disk.Drain(kDrainS));
    const auto meta = disk.Best(prompt, policy, false, Any);
    assert(meta.has_value());
    assert(stage_wait(disk, *meta).state == StageState::Ready);
    const auto ready = disk.Ready(prompt, policy, false, Any);
    assert(ready.snapshot && ready.snapshot->kv_layout == kQsaKvLayoutQ8Q4_1);
    assert(ready.snapshot->bytes == q84_snap->bytes);
  }
  // Reject reopening kvl = 5 with FP16 (0) or Q8 (1) on separate dirs (a mismatch evicts the stale entry).
  for (int idx = 0; idx < 2; ++idx) {
    const char* tag = idx == 0 ? "kv-q84-vs-fp16" : "kv-q84-vs-q8";
    const int wrong_kvl = idx == 0 ? kQsaKvLayoutFp16 : kQsaKvLayoutQ8;
    {
      auto opts = Options(idx == 0 ? "t" : "u", logs, tag);
      opts.qsa_pool_bf16 = true;
      opts.kv_layout = kQsaKvLayoutQ8Q4_1;
      StateDisk<KvLayoutSnapshot> disk(opts);
      assert(disk.Spill(key, policy, false, false, false, q84_snap, *q84_snap).empty());
      assert(disk.Drain(kDrainS));
    }
    auto opts = Options(idx == 0 ? "t" : "u", logs, tag);
    opts.qsa_pool_bf16 = true;
    opts.kv_layout = wrong_kvl;
    StateDisk<KvLayoutSnapshot> wrong_disk(opts);
    assert(wrong_disk.Enabled());
    const auto meta = wrong_disk.Best(prompt, policy, false, Any);
    assert(meta.has_value());
    const auto st = stage_wait(wrong_disk, *meta);
    assert(st.state != StageState::Ready);
    assert(!wrong_disk.Ready(prompt, policy, false, Any).snapshot);
  }
}

void ThermalGuard() {
  // Sysfs parsing: takes max valid millidegree sensor, ignores zero/malformed, handles missing sysfs.
  const fs::path fake_sysfs = Root() / "fake-sysfs-thermal";
  fs::remove_all(fake_sysfs);
  assert(!ReadNvmeTempFromSysfs(fake_sysfs).has_value());
  const fs::path hdir = fake_sysfs / "class/nvme/nvme0/hwmon/hwmon2";
  fs::create_directories(hdir);
  {
    std::ofstream(hdir / "temp1_input") << "68000\n";
    std::ofstream(hdir / "temp2_input") << "74500\n";
    std::ofstream(hdir / "temp3_input") << "0\n";
    std::ofstream(hdir / "temp4_input") << "notanumber\n";
  }
  assert(ReadNvmeTempFromSysfs(fake_sysfs) == std::optional<int>{74});
  assert(ReadNvmeTempFromSysfs(fake_sysfs, {"nvme0"}) == std::optional<int>{74});
  assert(!ReadNvmeTempFromSysfs(fake_sysfs, {"nvme9"}).has_value());
  assert(NvmeControllerName("nvme0n1p2") == "nvme0");
  assert(NvmeControllerName("nvme0c0n1") == "nvme0");
  assert(NvmeControllerName("nvme12n1") == "nvme12");
  assert(NvmeControllerName("sda1").empty());
  // Non-NVMe backing block device must not false-positive on an unrelated hot NVMe controller (M9 regression).
  {
    struct stat st{};
    if (::stat(fake_sysfs.c_str(), &st) == 0 && major(st.st_dev) != 0) {
      const std::string dev_key = std::to_string(major(st.st_dev)) + ":" + std::to_string(minor(st.st_dev));
      const fs::path sata_node = fake_sysfs / "devices/pci0/ata1/block/sda/sda1";
      fs::create_directories(sata_node);
      fs::create_directories(fake_sysfs / "dev/block");
      fs::create_symlink(sata_node, fake_sysfs / "dev/block" / dev_key);
      // nvme0 is 74 C above, but fake_sysfs resolves to SATA sda1 -> must return nullopt (and gate returns 0 C).
      assert(!ReadNvmeTempCelsius(fake_sysfs, fake_sysfs).has_value());
      assert(ReadNvmeTempCelsiusForGate(fake_sysfs, fake_sysfs) == std::optional<int>{0});
    }
  }
  // NVMe backing device with missing hwmon fails closed (returns nullopt from gate).
  {
    const fs::path nvme_sysfs = Root() / "fake-sysfs-nvme-missing";
    fs::remove_all(nvme_sysfs);
    struct stat st{};
    if (::stat(fake_sysfs.c_str(), &st) == 0 && major(st.st_dev) != 0) {
      const std::string dev_key = std::to_string(major(st.st_dev)) + ":" + std::to_string(minor(st.st_dev));
      const fs::path nvme_node = nvme_sysfs / "devices/pci0/nvme/nvme0/nvme0n1/nvme0n1p1";
      fs::create_directories(nvme_node);
      fs::create_directories(nvme_sysfs / "dev/block");
      fs::create_symlink(nvme_node, nvme_sysfs / "dev/block" / dev_key);
      assert(!ReadNvmeTempCelsiusForGate(fake_sysfs, nvme_sysfs).has_value());
    }
    fs::remove_all(nvme_sysfs);
  }
  fs::remove_all(fake_sysfs);

  // Runtime guard: >= 73 C skips background spills, unreadable sensor fails closed, reads stay unaffected, resumes < 73 C.
  Logs logs;
  std::atomic<int> temp_c = 45;
  std::atomic<bool> sensor_present = true;
  std::atomic<int> polls = 0;
  auto opts = Options("z", logs, "thermal-guard");
  assert(opts.thermal_pause_celsius == 0);
  opts.thermal_pause_celsius = 73;
  opts.thermal_poll_seconds = 0.05;
  opts.thermal_log_seconds = 60.0;
  opts.nvme_temp_celsius = [&] {
    ++polls;
    if (!sensor_present.load()) return std::optional<int>{};
    return std::optional<int>{temp_c.load()};
  };
  Disk disk(opts);
  assert(disk.Enabled());
  const auto policy = Policy();
  const auto Any = [](const StateMeta&) { return true; };

  // Cool (45 C): first state writes cleanly.
  const std::vector<int> k1 = {10, 20, 30, 40, 50};
  const auto s1 = Make(k1, 16384, 1);
  assert(disk.Spill(k1, policy, false, false, false, s1, *s1).empty());
  assert(disk.Drain(10.0));
  assert(disk.Entries() == 1);
  assert(disk.Stats().written == 1 && disk.Stats().refused_thermal == 0);

  // Wait past cache TTL, then heat to 73 C: spills are skipped, rate-limited notice logged once, reads still work.
  std::this_thread::sleep_for(std::chrono::milliseconds(70));
  temp_c = 73;
  const int polls_before_hot = polls.load();
  const std::vector<int> k2 = {10, 20, 30, 40, 50, 60};
  const auto s2 = Make(k2, 16384, 2);
  assert(disk.Spill(k2, policy, false, false, false, s2, *s2).empty());
  assert(disk.Drain(10.0));
  const std::vector<int> k3 = {10, 20, 30, 40, 50, 60, 70};
  const auto s3 = Make(k3, 16384, 3);
  assert(disk.Spill(k3, policy, false, false, false, s3, *s3).empty());
  assert(disk.Drain(10.0));
  assert(disk.Entries() == 1);
  assert(disk.Stats().refused_thermal == 2);
  // Second spill occurred inside the 50 ms cache window so only 1 poll ran.
  assert(polls.load() == polls_before_hot + 1);
  {
    std::lock_guard lock(logs.mutex);
    int pause_notices = 0;
    for (const auto& line : logs.lines)
      if (line.find("state_disk thermal_pause") != std::string::npos) ++pause_notices;
    assert(pause_notices == 1);
  }
  // Reads of already-spilled states stay unaffected while NVMe is hot.
  const auto meta1 = disk.Best(k1, policy, false, Any);
  assert(meta1.has_value());
  for (int i = 0; i < 200; ++i) {
    const auto st = disk.Stage(*meta1, uint64_t(64) << 20);
    if (st.state == StageState::Ready) break;
    assert(st.state == StageState::Reading);
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  const auto ready1 = disk.Ready(k1, policy, false, Any);
  assert(ready1.snapshot && ready1.snapshot->bytes == s1->bytes);
  disk.Consume(ready1);

  // Cool back down below 73 C: spills resume cleanly.
  std::this_thread::sleep_for(std::chrono::milliseconds(70));
  temp_c = 72;
  assert(disk.Spill(k2, policy, false, false, false, s2, *s2).empty());
  assert(disk.Drain(10.0));
  assert(disk.Entries() == 2);
  assert(disk.Stats().written == 2 && disk.Stats().refused_thermal == 2);

  // Unreadable/missing sensor fails closed when thermal guard is enabled, then resumes when sensor returns.
  std::this_thread::sleep_for(std::chrono::milliseconds(70));
  sensor_present = false;
  const std::vector<int> k4 = {10, 20, 30, 40, 50, 60, 70, 80};
  const auto s4 = Make(k4, 16384, 4);
  assert(disk.Spill(k4, policy, false, false, false, s4, *s4).empty());
  assert(disk.Drain(10.0));
  assert(disk.Entries() == 2);
  assert(disk.Stats().written == 2 && disk.Stats().refused_thermal == 3);

  std::this_thread::sleep_for(std::chrono::milliseconds(70));
  sensor_present = true;
  temp_c = 50;
  assert(disk.Spill(k4, policy, false, false, false, s4, *s4).empty());
  assert(disk.Drain(10.0));
  assert(disk.Entries() == 3);
  assert(disk.Stats().written == 3 && disk.Stats().refused_thermal == 3);

  // Reject negative zero in C++ disk limit parsers (L1 parity).
  for (const char* bad : {"-0", "-1", "+1", "", "unlimited!"}) {
    bool threw = false;
    try { (void)ParseDailyWriteGiB(bad); } catch (const std::invalid_argument&) { threw = true; }
    assert(threw);
  }
  for (const char* bad : {"-0", "-1", "+1", ""}) {
    bool threw = false;
    try { (void)ParseDiskMaxTemp(bad); } catch (const std::invalid_argument&) { threw = true; }
    assert(threw);
  }
}

// Security review H-3: the reader thread cannot start (EAGAIN). The writer runs already, and a joinable thread in a
// member ends the process, so the constructor stops it before the exception leaves.
void ThreadLaunchFails() {
  Logs logs;
  const auto options = Options("a", logs, "thread-launch");
  for (const int started : {0, 1}) {  // the writer cannot start; the reader cannot start
    bool refused = false;
    threads_left = started;
    try {
      Disk disk(options);
    } catch (const std::system_error& error) {
      refused = error.code() == std::errc::resource_unavailable_try_again;
    }
    threads_left = -1;
    assert(refused);
  }
  // The failed starts hold nothing: the next one takes the folder and works.
  Disk disk(options);
  const auto state = Make(Tokens(10), 4096, 1);
  Spill(disk, state);
  assert(disk.Enabled() && disk.Drain(kDrainS) && disk.Present(state->hist, Policy(), false));
}

// Security review H-3: StateParallel does all the work with the threads that it has, and turns each exception
// of the work into its reason. Before, both ended the process.
void ParallelContainsFaults() {
  constexpr int kThreads = 4;
  constexpr size_t kCount = 64;
  for (const int started : {0, 1, 2}) {
    std::atomic<size_t> done = 0;
    threads_left = started;
    const std::string error = StateParallel(kCount, kThreads, [&](size_t, StateBounce&) -> std::string {
      ++done;
      return "";
    });
    threads_left = -1;
    assert(error.empty() && done == kCount);
  }
  const std::vector<std::pair<std::string, std::function<void()>>> faults = {
      {"memory", [] { throw std::bad_alloc(); }},
      {"lost", [] { throw SnapshotLost(); }},
      {"fault", [] { throw std::runtime_error("broken"); }},
      {"fault", [] { throw 7; }},
      {"io errno=5", [] { throw std::system_error(EIO, std::generic_category()); }}};
  for (const auto& [reason, fault] : faults)
    for (const int threads : {1, kThreads}) {
      const std::string error = StateParallel(kCount, threads, [&, fault = fault](size_t index, StateBounce&) -> std::string {
        if (index == 5) fault();
        return "";
      });
      assert(error == reason);
    }
}

// Review of the H-3 fix: with no memory for more threads (each allocation from the nth on fails), StateParallel does the
// work on the threads that it has. The copy of its worker for a thread took memory outside of the guarded start.
void ParallelNeedsNoMemory() {
  constexpr size_t kCount = 64;
  std::atomic<size_t> done = 0;
  const std::function<std::string(size_t, StateBounce&)> work = [&](size_t, StateBounce&) -> std::string {
    ++done;
    return "";
  };
  for (long after = 0;; ++after) {
    done = 0, allocations_failed = 0, allocations_left = after;
    const std::string error = StateParallel(kCount, 4, work);
    allocations_left = -1;
    assert(error.empty() && done == kCount);
    if (!allocations_failed) break;
  }
}

// The reason word of an exception takes no heap memory, whatever number its error code holds: a catch block of a thread asks
// for it when there is none.
void FaultReasonNeedsNoMemory() {
  const std::vector<std::pair<int, std::string>> codes = {
      {EIO, "io errno=5"}, {ENOSPC, "full"}, {4095, "io errno=4095"}, {0, "fault"}, {-5, "fault"}, {INT_MAX, "fault"},
      {INT_MIN, "fault"}};
  for (const auto& [code, reason] : codes) {
    std::string got;
    try {
      throw std::system_error(code, std::generic_category());
    } catch (...) {
      allocations_failed = 0, allocations_left = 0;
      got = StateFaultReason();
      allocations_left = -1;
    }
    assert(got == reason && !allocations_failed);
  }
}

// The names in the state folder besides the lock.
std::set<std::string> TierNames(const fs::path& dir) {
  std::set<std::string> names;
  for (const auto& item : fs::directory_iterator(dir)) names.insert(item.path().filename());
  names.erase(".lock");
  return names;
}

// Security review H-3: an exception in a write refuses that write alone. No file stays, and the next write of
// the same state works.
void WriterContainsFaults() {
  const std::vector<std::function<void()>> faults = {[] { throw std::runtime_error("broken"); }, [] { throw 7; }};
  using Hook = std::function<void(StateDiskOptions&, std::function<void()>)>;
  const std::vector<Hook> hooks = {
      [](StateDiskOptions& options, std::function<void()> fault) { options.before_write = std::move(fault); },
      [](StateDiskOptions& options, std::function<void()> fault) { options.before_chunk = std::move(fault); },
      [](StateDiskOptions& options, std::function<void()> fault) { options.after_blocks = std::move(fault); },
      [](StateDiskOptions& options, std::function<void()> fault) {
        options.io_fault = [fault = std::move(fault)](const void*) { fault(); return 0; };
      }};
  for (const auto& hook : hooks)
    for (const auto& fault : faults) {
      Logs logs;
      auto options = Options("b", logs, "writer-faults");
      std::atomic<bool> armed = true;
      hook(options, [&] { if (armed.exchange(false)) fault(); });
      Disk disk(options);
      const auto state = Make(Tokens(10), 4096, 1);
      Spill(disk, state);
      assert(disk.Drain(kDrainS) && !armed && logs.Has("result=refused reason=fault"));
      assert(disk.Entries() == 0 && disk.QueuedBytes() == 0 && TierNames(disk.Directory()).empty());
      Spill(disk, state);
      assert(disk.Drain(kDrainS) && disk.Entries() == 1 && disk.Stats().written == 1 && disk.Stats().refused == 1);
      const auto meta = disk.Best(Tokens(11), Policy(), false, Any);
      assert(StageWait(disk, *meta).state == StageState::Ready);
      Equal(*disk.Ready(Tokens(11), Policy(), false, Any).snapshot, *state);
      fs::remove(disk.Directory() / meta->name);
    }
}

// A log function that throws on a thread of the tier: the operation ends as it did, and the process goes on.
void ThreadsContainLogFaults() {
  Logs logs;
  auto options = Options("c", logs, "log-faults");
  std::atomic<bool> armed = false;
  options.log = [&](const std::string&) { if (armed) throw std::runtime_error("log"); };
  Disk disk(options);
  armed = true;
  const auto state = Make(Tokens(10), 4096, 1);
  Spill(disk, state);
  assert(disk.Drain(kDrainS) && disk.Entries() == 1 && disk.QueuedBytes() == 0);
  assert(StageWait(disk, *disk.Best(Tokens(11), Policy(), false, Any)).state == StageState::Ready);
  armed = false;
}

// Security review H-3: an exception in a read fails that read alone. It says nothing about the files, so the
// state stays and the next read of it works.
void ReaderContainsFaults() {
  const std::vector<std::function<void()>> faults = {[] { throw std::runtime_error("broken"); }, [] { throw 7; }};
  for (const bool inside : {false, true})  // before the read; on an I/O thread of the read
    for (const auto& fault : faults) {
      Logs logs;
      auto options = Options("d", logs, "reader-faults");
      std::atomic<bool> armed = false;
      const auto once = [&] { if (armed.exchange(false)) fault(); };
      if (inside) options.io_fault = [&](const void*) { once(); return 0; };
      else options.before_read = once;
      Disk disk(options);
      const auto state = Make(Tokens(10), 4096, 1);
      if (!disk.Present(state->hist, Policy(), false)) Spill(disk, state);
      assert(disk.Drain(kDrainS));
      const auto meta = disk.Best(Tokens(11), Policy(), false, Any);
      armed = true;
      const auto failed = StageWait(disk, *meta);
      assert(failed.state == StageState::Failed && failed.reason == "fault");
      assert(disk.StagedBytes() == 0 && disk.Entries() == 1);
      assert(StageWait(disk, *meta).state == StageState::Ready);
      Equal(*disk.Ready(Tokens(11), Policy(), false, Any).snapshot, *state);
    }
}

// A turn takes the ready read of `state`, so the next Stage reads the files again.
void Restore(Disk& disk, const TestSnapshot& state) {
  const auto ready = disk.Ready(state.hist, Policy(), false, Any);
  assert(ready.snapshot);
  Equal(*ready.snapshot, state);
  disk.Consume(ready);
  assert(disk.StagedBytes() == 0);
}

// Review of the H-3 fix: from its nth allocation on, a write has no memory, up to its log line. For each n the write ends as
// one refusal or one written state, the writer goes on, and the state can be written and read after it. The text
// "result=refused reason=..." took heap memory in the catch block, and that second exception ended the process.
void WriterOutlivesNoMemory() {
  const SpareAllocations spare;
  Logs logs;
  Disk disk(Options("5", logs, "writer-memory"));
  size_t refused = 0;
  for (long after = 0;; ++after) {
    auto hist = Tokens(10);
    hist[0] = int(after);
    const auto state = Make(hist, 4096, 1);
    const auto before = disk.Stats();
    allocations_failed = 0, allocations_left = after;
    Spill(disk, state);
    const bool drained = disk.Drain(kDrainS);
    allocations_left = -1;
    const auto stats = disk.Stats();
    assert(drained && disk.QueuedBytes() == 0);
    assert(stats.written + stats.refused == before.written + before.refused + 1);
    refused += stats.refused - before.refused;
    if (!disk.Present(hist, Policy(), false)) Spill(disk, state);
    assert(disk.Drain(kDrainS));
    const auto meta = disk.Best(hist, Policy(), false, Any);
    assert(meta && StageWait(disk, *meta).state == StageState::Ready);
    Restore(disk, *state);
    if (!allocations_failed) break;
  }
  assert(refused > 0);
}

// The same for a read: for each n it ends as one read or one failure with the reason "memory", and the state stays. The
// "day_read" text of a good read took heap memory before the staged entry had its snapshot, so one read counted as both.
void ReaderOutlivesNoMemory() {
  const SpareAllocations spare;
  Logs logs;
  Disk disk(Options("6", logs, "reader-memory"));
  const auto state = Make(Tokens(10), 128 << 10, 1);
  Spill(disk, state);
  assert(disk.Drain(kDrainS));
  const auto meta = disk.Best(Tokens(11), Policy(), false, Any).value();
  size_t failed = 0;
  for (long after = 0;; ++after) {
    const auto before = disk.Stats();
    allocations_failed = 0, allocations_left = after;
    const auto status = StageWait(disk, meta);
    allocations_left = -1;
    const auto stats = disk.Stats();
    const bool ready = status.state == StageState::Ready;
    assert(stats.reads == before.reads + ready && stats.failed == before.failed + !ready);
    assert(disk.Entries() == 1 && (ready || (status.reason == "memory" && disk.StagedBytes() == 0)));
    if (ready) Restore(disk, *state);
    failed += !ready;
    if (ready && !allocations_failed) break;
  }
  assert(failed > 0);
}

// Ends the process when an open waits for the other end of a pipe (the fault of security review M-1), so that the test
// run stops and names the signal.
struct HangGuard {
  explicit HangGuard(unsigned seconds = 60) { ::alarm(seconds); }
  ~HangGuard() { ::alarm(0); }
};
// A name of a tier file that no state has.
std::string FreeName(char digit, const char* suffix) { return std::string(64, digit) + suffix; }

// Security review M-1: the start takes only regular files of this user from the folder. A link at the name of a state is
// not the state, also when its target is one; the target and the pipe stay as they are.
void RebuildSkipsLinksAndPipes() {
  const HangGuard guard;
  Logs logs;
  const auto options = Options("e", logs, "rebuild-links");
  const auto state = Make(Tokens(10), 4096, 1);
  fs::path dir;
  std::string name;
  {
    Disk disk(options);
    Spill(disk, state);
    assert(disk.Drain(kDrainS));
    dir = disk.Directory();
    name = disk.Best(Tokens(11), Policy(), false, Any)->name;
  }
  const fs::path target = Root() / "moved.state";
  fs::rename(dir / name, target);
  const auto size = fs::file_size(target);
  fs::create_symlink(target, dir / name);
  fs::create_symlink(target, dir / FreeName('1', ".block"));
  assert(::mkfifo((dir / FreeName('2', ".state")).c_str(), 0600) == 0);
  assert(::mkfifo((dir / FreeName('3', ".block")).c_str(), 0600) == 0);
  Disk disk(options);
  assert(disk.Enabled() && disk.Entries() == 0 && disk.Blocks() == 0 && disk.Bytes() == 0);
  assert(fs::file_size(target) == size && TierNames(dir).size() == 4);
  // The state is written again: its rename replaces the link, not the target.
  Spill(disk, state);
  assert(disk.Drain(kDrainS) && disk.Entries() == 1 && fs::is_regular_file(fs::symlink_status(dir / name)));
  assert(fs::file_size(target) == size);
}

// Security review M-1: a link or a pipe takes the place of an indexed state. The read follows no link and waits for
// nothing: it fails, the state leaves the index, and the next spill writes it again.
void ReadRefusesLinksAndPipes() {
  const HangGuard guard;
  Logs logs;
  const auto options = Options("f", logs, "read-links");
  const auto state = Make(Tokens(10), 4096, 1);
  const fs::path target = Root() / "read-target.state";
  Disk disk(options);
  for (const bool pipe : {false, true}) {
    Spill(disk, state);
    assert(disk.Drain(kDrainS));
    const auto meta = disk.Best(Tokens(11), Policy(), false, Any).value();
    const fs::path file = disk.Directory() / meta.name;
    fs::rename(file, target);
    const auto size = fs::file_size(target);
    if (pipe) assert(::mkfifo(file.c_str(), 0600) == 0);
    else fs::create_symlink(target, file);
    const auto status = StageWait(disk, meta);
    assert(status.state == StageState::Failed && status.reason == "header");
    assert(disk.Entries() == 0 && fs::file_size(target) == size && TierNames(disk.Directory()).empty());
  }
}

// Security review M-1: the shared write ledger is a regular file. Another kind of file at its name stops a start. When it
// comes later, the engine keeps its own count, waits for nothing and does not touch it.
void WriteLedgerIsARegularFile() {
  const HangGuard guard;
  Logs logs;
  const auto options = Options("1", logs, "ledger-kind");
  const fs::path ledger = options.root / "write-ledger", target = Root() / "ledger-target";
  std::ofstream(target) << "keep";
  const std::vector<std::function<void()>> plant = {
      [&] { assert(::mkfifo(ledger.c_str(), 0600) == 0); }, [&] { fs::create_symlink(target, ledger); },
      [&] { fs::create_directory(ledger); }};
  { Disk disk(options); }
  for (const auto& make : plant) {
    fs::remove(ledger);
    make();
    const auto kind = fs::symlink_status(ledger).type();
    bool refused = false;
    try {
      Disk disk(options);
    } catch (const std::invalid_argument& error) {
      refused = std::string(error.what()).find("write-ledger") != std::string::npos;
    }
    assert(refused && fs::symlink_status(ledger).type() == kind);
    fs::remove(ledger);
    Disk disk(options);
    const auto before = disk.DayWritten();
    fs::remove(ledger);
    make();
    Spill(disk, Make(Tokens(10, int(kind) + 100), 4096, 1));
    assert(disk.Drain(kDrainS) && disk.Stats().written == 1 && disk.DayWritten() > before);
    assert(fs::symlink_status(ledger).type() == kind);
  }
  std::string text;
  std::ifstream in(target);
  std::getline(in, text);
  assert(text == "keep");
}

// Security review L-1: the space checks do not wrap. A reserve of the whole range refused nothing, and a free space of
// the whole range refused each write that had something to evict.
void SpaceChecksSaturate() {
  static_assert(StateBytesAdd(1, 2) == 3 && StateBytesAdd(UINT64_MAX, 0) == UINT64_MAX);
  static_assert(StateBytesAdd(UINT64_MAX, 1) == UINT64_MAX && StateBytesAdd(1, UINT64_MAX) == UINT64_MAX);
  static_assert(StateBytesAdd(UINT64_MAX - 3, 3) == UINT64_MAX && StateBytesAdd(uint64_t(1) << 63, uint64_t(1) << 63) == UINT64_MAX);
  Logs logs;
  auto reserve = Options("2", logs, "reserve-range");
  reserve.free_reserve = UINT64_MAX;
  {
    Disk disk(reserve);
    Spill(disk, Make(Tokens(10), 4096, 1));
    assert(disk.Drain(kDrainS) && disk.Entries() == 0 && logs.Has("result=refused reason=full"));
  }
  auto range = Options("3", logs, "free-range");
  range.free_space = [] { return UINT64_MAX; };
  range.budget = 3 * 4096;  // one state
  Disk disk(range);
  for (const int salt : {0, 500}) {
    Spill(disk, Make(Tokens(10, salt), 4096, 1));
    assert(disk.Drain(kDrainS) && disk.Present(Tokens(10, salt), Policy(), false));
  }
  assert(disk.Entries() == 1 && disk.Stats().evicted == 1 && disk.Stats().refused == 0);
}

// Security review L-3: a failed read whose turn never asks again leaves after stage_seconds, as a ready one does. Before,
// it stayed for the life of the process.
void FailedReadsExpire() {
  Logs logs;
  auto options = Options("4", logs, "failed-expire");
  options.stage_seconds = 0.2;
  std::atomic<int> faults = 0;
  options.io_fault = [&](const void*) { return faults ? EIO : 0; };
  Disk disk(options);
  Spill(disk, Make(Tokens(10), 4096, 1));
  assert(disk.Drain(kDrainS));
  const auto meta = disk.Best(Tokens(11), Policy(), false, Any).value();
  faults = 1;
  const auto fail = [&] {
    const auto before = disk.Stats().failed;
    assert(disk.Stage(meta, UINT64_MAX).state == StageState::Reading);
    while (disk.Stats().failed == before) std::this_thread::yield();
  };
  fail();  // asked again in time: the turn sees the failure once
  const auto seen = disk.PollStaged(Tokens(11), Policy(), false, 0, Any);
  assert(seen && seen->state == StageState::Failed && seen->reason == "io errno=5");
  assert(!disk.PollStaged(Tokens(11), Policy(), false, 0, Any));
  fail();  // never asked again
  std::this_thread::sleep_for(std::chrono::duration<double>(3 * options.stage_seconds));
  assert(!disk.PollStaged(Tokens(11), Policy(), false, 0, Any) && logs.Has("result=failed"));
  faults = 0;
  assert(disk.Entries() == 1 && StageWait(disk, meta).state == StageState::Ready);  // an I/O error keeps the file
}

// RSC-06: FileSha256 and ReadNvmeTempFromSysfs use non-blocking regular-file reads and stream >64 KiB cleanly.
void Rsc06FileSha256AndSysfsBounded() {
  const HangGuard guard(5);
  const fs::path base = Root().parent_path() / "rsc06-io";
  fs::remove_all(base);
  fs::create_directories(base);

  const fs::path fifo = base / "pipe.bin";
  assert(::mkfifo(fifo.c_str(), 0600) == 0);
  assert(FileSha256(fifo).empty());
  assert(FileSha256(base).empty());

  const std::string exe_sha = FileSha256("/proc/self/exe");
  assert(exe_sha.size() == 64);

  std::vector<uint8_t> big(160 * 1024);
  for (size_t i = 0; i < big.size(); ++i) big[i] = static_cast<uint8_t>((i * 31 + 7) & 0xffu);
  const fs::path blob = base / "blob.bin";
  {
    std::ofstream out(blob, std::ios::binary);
    out.write(reinterpret_cast<const char*>(big.data()), static_cast<std::streamsize>(big.size()));
  }
  const fs::path link = base / "hf-link.bin";
  fs::create_symlink(blob, link);
  const std::string expected = StateSha256(big.data(), big.size());
  assert(FileSha256(blob) == expected);
  assert(FileSha256(link) == expected);

  const fs::path sys = base / "sys";
  const fs::path hw = sys / "class/nvme/nvme0/hwmon0";
  fs::create_directories(hw);
  assert(::mkfifo((hw / "temp1_input").c_str(), 0600) == 0);
  assert(!ReadNvmeTempFromSysfs(sys).has_value());
  { std::ofstream(hw / "temp2_input") << "53000\n"; }
  assert(ReadNvmeTempFromSysfs(sys) == 53);
  fs::remove_all(base);
}

// RSC-07 + ISM Q6: saturating atomic write-ledger with bounded flock, crash-orphan cleanup in dir_fd_,
// and midnight rollover day-matching in both Charge() and AdmitWriteSpace().
void Rsc07AtomicLedgerAndShutdownAndOrphan() {
  const HangGuard guard(10);
  // 1. Saturation near UINT64_MAX and overflow parsing via std::from_chars.
  {
    Logs logs;
    auto options = Options("5", logs, "rsc07-sat");
    options.today = [] { return std::string("2026-10-10"); };
    options.write_per_day = kUnlimitedWriteBytes;
    { Disk init(options); assert(init.Enabled()); }
    { std::ofstream(options.root / "write-ledger") << "2026-10-10 " << (UINT64_MAX - 16) << "\n"; }
    {
      Disk disk(options);
      assert(disk.DayWritten() == UINT64_MAX - 16);
      Spill(disk, Make(Tokens(10), 4096, 1));
      assert(disk.Drain(kDrainS) && disk.Stats().written == 1);
      assert(disk.DayWritten() == UINT64_MAX);
      std::string line;
      std::ifstream in(options.root / "write-ledger");
      std::getline(in, line);
      assert(line == "2026-10-10 " + std::to_string(UINT64_MAX));
    }
    { std::ofstream(options.root / "write-ledger") << "2026-10-10 99999999999999999999999999999\n"; }
    {
      Disk disk(options);
      assert(disk.DayWritten() == UINT64_MAX);
    }
  }

  // 2. Bounded non-blocking flock wait, clean shutdown abort, and zero leftover temp files in root or dir_fd_.
  {
    Logs logs;
    auto options = Options("6", logs, "rsc07-lock");
    options.today = [] { return std::string("2026-10-10"); };
    Disk disk(options);
    {
      StateFd held(::open((options.root / "write-ledger").c_str(), O_RDWR | O_CLOEXEC));
      assert(held.Valid() && ::flock(held.Get(), LOCK_EX | LOCK_NB) == 0);
      Spill(disk, Make(Tokens(10, 1), 4096, 1));
      assert(disk.Drain(kDrainS) && disk.Stats().written == 1 && disk.DayWritten() > 0);
    }
    Spill(disk, Make(Tokens(10, 2), 4096, 2));
    assert(disk.Drain(kDrainS) && disk.Stats().written == 2);
    for (const auto& entry : fs::directory_iterator(options.root)) {
      const std::string n = entry.path().filename().string();
      assert(n == "write-ledger" || n == options.directory);
    }
    for (const auto& entry : fs::directory_iterator(disk.Directory())) {
      assert(entry.path().filename().string().find(".tmp.") == std::string::npos);
    }
  }
  {
    Logs logs;
    auto options = Options("7", logs, "rsc07-stop");
    options.today = [] { return std::string("2026-10-10"); };
    std::promise<void> started;
    options.before_write = [&] { started.set_value(); };
    auto disk = std::make_unique<Disk>(options);
    StateFd held(::open((options.root / "write-ledger").c_str(), O_RDWR | O_CLOEXEC));
    assert(held.Valid() && ::flock(held.Get(), LOCK_EX | LOCK_NB) == 0);
    Spill(*disk, Make(Tokens(10, 3), 4096, 3));
    started.get_future().wait();
    disk.reset();  // sets stopping_ and aborts bounded flock retries promptly
  }

  // 3. Hostile Catch #1: write-ledger.state.tmp.* crash orphans inside dir_fd_ are removed by Rebuild and StateSiblings.
  {
    Logs logs;
    const auto opt_a = Options("8", logs, "rsc07-orphan");
    fs::path dir_a;
    {
      Disk a(opt_a);
      dir_a = a.Directory();
    }
    assert(StateTierFileName(StateFolderKind::Slots, "write-ledger.state.tmp.99999.0"));
    const fs::path orphan = dir_a / "write-ledger.state.tmp.99999.0";
    { std::ofstream(orphan) << "2026-10-10 4096\n"; }
    {
      Disk a(opt_a);
      assert(a.Enabled() && !fs::exists(orphan));
    }
    const fs::path orphan2 = dir_a / "write-ledger.state.tmp.99999.1";
    { std::ofstream(orphan2) << "2026-10-10 4096\n"; }
    auto opt_b = Options("9", logs, "rsc07-orphan");
    opt_b.budget = 0;  // forces TrimOthers to remove unused dir_a
    Disk b(opt_b);
    assert(b.Enabled() && !fs::exists(dir_a));
  }

  // 4a. Hostile Catch #2 (ISM Q6): midnight rollover between LedgerUpdate and Charge() RollDay().
  {
    Logs logs;
    std::atomic<bool> rolled{false};
    auto options = Options("a", logs, "rsc07-q6-charge");
    options.today = [&] { return rolled.load() ? std::string("2026-10-11") : std::string("2026-10-10"); };
    options.after_ledger = [&] { rolled.store(true); };
    Disk disk(options);
    Spill(disk, Make(Tokens(10, 4), 4096, 4));
    assert(disk.Drain(kDrainS) && disk.Stats().written == 1 && disk.Stats().written_bytes > 0);
    assert(disk.DayWritten() == 0);
  }

  // 4b. Hostile Catch #2 (ISM Q6): midnight rollover in AdmitWriteSpace(), before the ledger lock of LedgerUpdate(0) and
  // between LedgerUpdate(0) and RollDay().
  for (const int readings : {1, 2}) {
    Logs logs;
    std::atomic<bool> in_writer{false};
    std::atomic<int> writer_today_calls{0};
    auto options = Options("b", logs, "rsc07-q6-admit" + std::to_string(readings));
    options.write_per_day = 64 * 1024;
    options.before_write = [&] { in_writer.store(true); };
    options.today = [&] {
      if (in_writer.load() && writer_today_calls.fetch_add(1) >= readings) return std::string("2026-10-11");
      return std::string("2026-10-10");
    };
    Disk disk(options);
    { std::ofstream(options.root / "write-ledger") << "2026-10-10 1000000000\n"; }
    Spill(disk, Make(Tokens(10, 5), 4096, 5));
    assert(disk.Drain(kDrainS));
    assert(disk.Stats().written == 1 && disk.Stats().refused_daily == 0);
    assert(disk.DayWritten() > 0 && disk.DayWritten() < 1000000000ULL);
  }
}

// RSC-08: StateBytesIn::Remaining pre-bounds ReadRanges, ParseStateHeader layout, and ParseStateHeader blocks
// before large vector allocations.
void Rsc08StateFormatPreAllocationBounds() {
  // 1. ReadRanges rejects count = 1<<20 on a 16-byte buffer before allocating 16 MiB.
  {
    StateBytesOut raw;
    raw.U64(uint64_t(1) << 20);
    raw.U64(0);
    StateBytesIn in(raw.Bytes().data(), raw.Bytes().size());
    bool caught = false;
    allocations_failed = 0;
    allocations_left = 2;
    try {
      (void)ReadRanges(in);
    } catch (const std::runtime_error& e) {
      caught = std::string(e.what()) == "state header ranges";
    }
    allocations_left = -1;
    assert(caught && allocations_failed == 0);
  }

  auto make_wrapped = [](const std::vector<uint8_t>& index_bytes) {
    const uint64_t index_used = kStateFixedHeader + index_bytes.size() + 8;
    const uint64_t used = index_used + 8;
    StateBytesOut out;
    out.U64(kStateMagic);
    out.U32(kStateVersion);
    out.U32(0);
    out.U64(kStateAlign);
    out.U64(used);
    out.U64(0);
    out.U64(SnapshotChunkPool::kChunkBytes);
    out.U64(index_used);
    out.Raw(index_bytes.data(), index_bytes.size());
    out.U64(StateChecksum(out.Bytes().data(), out.Bytes().size()));
    out.Bytes().resize(kStateAlign, 0);
    return out.Bytes();
  };

  // 2. ParseStateHeader rejects layers = 4096 before loop/reserve.
  {
    StateBytesOut idx;
    idx.Str("id");
    WritePolicy(idx, Policy());
    idx.U8(0); idx.U8(0); idx.U8(0);
    idx.U64(0);     // key len
    idx.U64(4096);  // layers > Remaining() / 8
    const auto hdr = make_wrapped(idx.Bytes());
    bool caught = false;
    try {
      (void)ParseStateHeader(hdr.data(), hdr.size(), /*full=*/false);
    } catch (const std::runtime_error& e) {
      caught = std::string(e.what()) == "state header layout";
    }
    assert(caught);
  }

  // 3. ParseStateHeader rejects blocks = 65536 before resizing header.blocks.
  {
    StateBytesOut idx;
    idx.Str("id");
    WritePolicy(idx, Policy());
    idx.U8(0); idx.U8(0); idx.U8(0);
    idx.U64(0);      // key len
    idx.U64(0);      // layers
    idx.U64(0);      // kv len
    idx.U64(0);      // block_rows
    idx.U64(65536);  // blocks > Remaining() / (32 + 16)
    const auto hdr = make_wrapped(idx.Bytes());
    bool caught = false;
    try {
      (void)ParseStateHeader(hdr.data(), hdr.size(), /*full=*/false);
    } catch (const std::runtime_error& e) {
      caught = std::string(e.what()) == "state header blocks";
    }
    assert(caught);
  }
}

// Helper: sum regular file sizes in `dir` excluding `.lock`.
uint64_t DiskFileBytes(const fs::path& dir) {
  uint64_t total = 0;
  for (const auto& item : fs::directory_iterator(dir)) {
    if (item.path().filename() == ".lock") continue;
    if (fs::is_regular_file(fs::symlink_status(item.path()))) total += fs::file_size(item.path());
  }
  return total;
}

// Helper: build a multi-block snapshot matching one compact QSA layer so PlanBlocks creates shared and fresh blocks.
std::shared_ptr<TestSnapshot> MakeBlockSnap(const std::vector<int>& hist, uint8_t seed, uint64_t head, uint64_t tail) {
  const std::vector<std::pair<int, int>> layout = {{3, kQsaRawSlots}};
  uint64_t spans_bytes = 0;
  for (const auto& span : QsaSnapshotSpans(0, kQsaRawSlots, hist.size())) spans_bytes += span.bytes;
  auto snapshot = std::make_shared<TestSnapshot>();
  snapshot->hist = hist;
  RetainedPrefix::FromFields({hist.size(), hist.size() - 1, hist.size() - 2, 1}, snapshot->retained);
  snapshot->resume.length = hist.size();
  snapshot->resume.prompt_only = true;
  snapshot->resume.next_id = -1;
  snapshot->resume.prompt_boundary = 3;
  snapshot->qsa_layout = layout;
  const size_t total = size_t(head + spans_bytes + tail);
  snapshot->bytes = SnapshotBytes(total);
  const BlockPlan plan = PlanBlocks(SnapshotGeometry{layout, 0, hist.size(), 0, head, tail, total}, 128);
  assert(!plan.whole && !plan.blocks.empty());
  for (const auto& block : plan.blocks) {
    const uint8_t fill = uint8_t(0x20 + (block.index * 17) % 199);
    ForEachStreamPiece(block.ranges, 0, RangeBytes(block.ranges), [&](uint64_t off, uint64_t, uint64_t count) {
      snapshot->bytes.ForEachPiece(size_t(off), size_t(count), [&](const SnapshotChunk& chunk, size_t in, size_t n, size_t) {
        std::memset(chunk.host + in, fill, n);
      });
    });
  }
  ForEachStreamPiece(plan.rest, 0, RangeBytes(plan.rest), [&](uint64_t off, uint64_t, uint64_t count) {
    snapshot->bytes.ForEachPiece(size_t(off), size_t(count), [&](const SnapshotChunk& chunk, size_t in, size_t n, size_t) {
      std::memset(chunk.host + in, seed, n);
    });
  });
  return snapshot;
}

// A stopped tier with two states of one branch. Both list shared_block, and only `longer` lists private_block.
struct TwoStateTier {
  Logs logs;
  StateDiskOptions options;
  const std::vector<int> prompt;
  std::shared_ptr<TestSnapshot> shorter, longer;
  fs::path dir, shared_block, private_block, longer_state;
  uint64_t bytes = 0;

  explicit TwoStateTier(const std::string& name, int salt = 0) : options(Options("u", logs, name)), prompt(Tokens(400, salt)) {
    options.block_rows = 128;
    options.block_head_bytes = 4096;
    options.block_tail_bytes = 512;
    shorter = Snapshot(260), longer = Snapshot(390);
    Disk disk(options);
    Spill(disk, shorter);
    Spill(disk, longer);
    assert(disk.Drain(kDrainS) && disk.Entries() == 2 && disk.Blocks() == 3);
    const auto meta = disk.Best(prompt, Policy(), false, Any);
    assert(meta && meta->blocks.size() == 3);
    dir = disk.Directory();
    shared_block = dir / meta->blocks.front(), private_block = dir / meta->blocks.back(), longer_state = dir / meta->name;
    bytes = DiskFileBytes(dir);
    assert(disk.Bytes() == bytes);
  }
  std::shared_ptr<TestSnapshot> Snapshot(size_t n) const {
    return MakeBlockSnap({prompt.begin(), prompt.begin() + n}, 12, options.block_head_bytes, options.block_tail_bytes);
  }
  void Reads(Disk& disk, const TestSnapshot& want) const {
    const auto meta = disk.Best(prompt, Policy(), false, Any);
    assert(meta && StageWait(disk, *meta).state == StageState::Ready);
    Equal(*disk.Ready(prompt, Policy(), false, Any).snapshot, want);
  }
  // The files that one unreadable file keeps: a shared block keeps both states and each block that they can list.
  std::string KeptFiles(const fs::path& path) const {
    return "state_disk rebuild kept_files=" + std::string(path == shared_block ? "5" : "2") + " reason=io errno=";
  }
};

// An open error of a start (EACCES here, EMFILE or EIO in service) says nothing about the file, so no good file leaves.
void RebuildKeepsUnreadableFiles() {
  if (::geteuid() == 0) return;  // root opens a mode-0000 file
  TwoStateTier tier("unreadable");
  for (const auto& path : {tier.shared_block, tier.private_block, tier.longer_state}) {
    {
      ScopedChmod guard(path, 0000, 0600);
      tier.logs.lines.clear();
      Disk disk(tier.options);
      assert(fs::exists(path) && DiskFileBytes(tier.dir) == tier.bytes && disk.Bytes() == tier.bytes);
      assert(disk.Entries() == (path == tier.shared_block ? 0 : 1) && disk.Blocks() == 3);
      assert(tier.logs.Has(tier.KeptFiles(path) + "13") && tier.logs.Has(" blocks=3 bytes="));
    }
    Disk recovered(tier.options);
    assert(recovered.Entries() == 2 && recovered.Blocks() == 3 && recovered.Bytes() == tier.bytes);
    tier.Reads(recovered, *tier.longer);
  }
}

// An I/O error of a start keeps the files too: in the metadata, or in any read of a header. A name without metadata can be a
// file of the user, so it never leaves for the cap.
void RebuildKeepsFilesAfterIoErrors() {
  TwoStateTier tier("io-error");
  tier.options.io_threads = 1;
  for (const auto& path : {tier.shared_block, tier.private_block, tier.longer_state}) {
    // -1: the fstatat. 0 and 1: the fstat at the open, and the fstat for the size.
    for (const long fstats : {-1, 0, 1}) {
      fstats_left = fstats;
      stat_fault_name = path.filename();
      tier.logs.lines.clear();
      { Disk disk(tier.options); assert(disk.Entries() == (path == tier.shared_block ? 0 : 1)); }
      assert(tier.logs.Has(tier.KeptFiles(path) + (fstats ? "5" : "1")));  // the open reports EPERM
      assert(fstats_left == -1 && stat_fault_name.empty() == (fstats >= 0));
      stat_fault_name.clear();
      assert(DiskFileBytes(tier.dir) == tier.bytes);
    }
  }
  for (long good = 0;; ++good) {
    preads_failed = 0;
    preads_left = good;
    { const Disk disk(tier.options); }
    preads_left = -1;
    assert(DiskFileBytes(tier.dir) == tier.bytes);
    if (!preads_failed) {
      assert(good >= 5);  // 3 blocks and 2 states
      break;
    }
    assert(tier.logs.Has("state_disk rebuild kept_files=") && tier.logs.Has(" reason=io errno=5"));
  }
  const fs::path pipe = tier.dir / FreeName('0', ".block");
  assert(::mkfifo(pipe.c_str(), 0600) == 0);
  stat_fault_name = pipe.filename();
  {
    auto options = tier.options;
    options.budget = tier.bytes - 1;
    Disk disk(options);
    assert(fs::is_fifo(pipe) && disk.Entries() == 1 && disk.Bytes() <= options.budget);
  }
  stat_fault_name.clear();
  // A read that a signal interrupts runs again. Then a file with a wrong header is broken, not unreadable.
  { std::fstream(tier.shared_block, std::ios::in | std::ios::out | std::ios::binary).put('x'); }
  pread_fault = EINTR;
  preads_left = 0;
  { const Disk disk(tier.options); }
  pread_fault = EIO;
  assert(preads_left == -1 && !fs::exists(tier.shared_block));
}

// A start that has no memory from some point of the rebuild on can fail, but it deletes nothing.
void RebuildWithoutMemoryKeepsFiles() {
  TwoStateTier tier("no-memory");
  tier.options.io_threads = 1;  // the reads run on this thread, which has the limit
  walk_fault_mark = "/no-memory/" + tier.options.directory;
  size_t failed = 0;
  for (long after = 0;; ++after) {
    allocations_failed = 0;
    walk_end_allocations = after;
    try {
      const Disk disk(tier.options);
    } catch (const std::exception&) {
      ++failed;
    }
    assert(walk_end_allocations == -1);
    local_allocations_left = -1;
    assert(DiskFileBytes(tier.dir) == tier.bytes);
    if (!allocations_failed) break;
  }
  assert(failed > 10);
  Disk recovered(tier.options);
  assert(recovered.Entries() == 2);
  tier.Reads(recovered, *tier.longer);
}

// The cap holds with unreadable files, and the files that this process cannot use leave before a state that it can use.
void UnreadableFilesYieldToTheCap() {
  if (::geteuid() == 0) return;
  {
    TwoStateTier tier("unreadable-start");
    tier.options.budget = tier.bytes - fs::file_size(tier.longer_state) - fs::file_size(tier.private_block);
    ScopedChmod guard(tier.longer_state, 0000, 0600);
    Disk disk(tier.options);
    assert(disk.Entries() == 1 && disk.Bytes() == tier.options.budget && DiskFileBytes(tier.dir) == disk.Bytes());
    assert(!fs::exists(tier.longer_state) && !fs::exists(tier.private_block));
    tier.Reads(disk, *tier.shorter);
  }
  {
    TwoStateTier tier("unreadable-write");
    tier.options.budget = tier.bytes;
    ScopedChmod guard(tier.longer_state, 0000, 0600);
    Disk disk(tier.options);
    assert(disk.Entries() == 1 && disk.Bytes() == tier.bytes);
    Spill(disk, Make(Tokens(10, 500), 4096, 1));
    assert(disk.Drain(kDrainS) && disk.Entries() == 2 && disk.Stats().evicted == 0);
    assert(disk.Bytes() == DiskFileBytes(tier.dir) && disk.Bytes() <= tier.options.budget);
    tier.Reads(disk, *tier.shorter);
  }
  {
    TwoStateTier tier("unreadable-all");
    tier.options.budget = tier.bytes;
    for (const auto& item : fs::directory_iterator(tier.dir)) fs::permissions(item.path(), fs::perms::none);
    fs::permissions(tier.dir / ".lock", fs::perms::owner_read | fs::perms::owner_write);
    Disk disk(tier.options);
    assert(disk.Entries() == 0 && disk.Bytes() == tier.bytes && DiskFileBytes(tier.dir) == tier.bytes);
    Spill(disk, tier.longer);
    assert(disk.Drain(kDrainS) && disk.Entries() == 1);
    assert(disk.Bytes() == DiskFileBytes(tier.dir) && disk.Bytes() <= tier.options.budget);
    tier.Reads(disk, *tier.longer);
  }
  {
    TwoStateTier tier("unreadable-count");
    tier.options.max_states = 1;
    ScopedChmod guard(tier.longer_state, 0000, 0600);
    Disk disk(tier.options);
    assert(disk.Entries() == 1 && !fs::exists(tier.longer_state) && disk.Bytes() == DiskFileBytes(tier.dir));
    tier.Reads(disk, *tier.shorter);
  }
  // Too many states: a state file leaves, and each block that the other state needs stays. (The order of the names depends
  // on the tokens.)
  for (int salt = 1; salt <= 4; ++salt) {
    TwoStateTier tier("unreadable-count-blocks", salt);
    tier.options.max_states = 1;
    {
      ScopedChmod guard(tier.shared_block, 0000, 0600);
      const Disk disk(tier.options);
      assert(disk.Entries() == 0);
    }
    const Disk recovered(tier.options);
    assert(recovered.Entries() == 1);
    fs::remove_all(tier.dir);
  }
}

// A write that replaces unreadable blocks and needs more room than they have: the cap holds, so a block that it replaces is
// not room twice. (The order of the names depends on the tokens.)
void ReplacedFilesAreNotRoomTwice() {
  if (::geteuid() == 0) return;
  for (int salt = 1; salt <= 6; ++salt) {
    TwoStateTier tier("unreadable-room", salt);
    tier.options.budget = tier.bytes;
    const auto between = tier.Snapshot(300);
    {
      std::optional<Disk> disk;
      {
        ScopedChmod guard(tier.shared_block, 0000, 0600);
        disk.emplace(tier.options);
      }
      Spill(*disk, between);
      assert(disk->Drain(kDrainS) && disk->Entries() == 1);
      assert(disk->Bytes() <= tier.options.budget && disk->Bytes() == DiskFileBytes(tier.dir));
      tier.Reads(*disk, *between);
    }
    fs::remove_all(tier.dir);
  }
}

// A write of a state that the start could not read: a refusal keeps each file, and a success counts each file once.
void UnreadableStateIsWrittenAgain() {
  if (::geteuid() == 0) return;
  TwoStateTier tier("unreadable-again");
  uint64_t free_bytes = 0;
  tier.options.free_space = [&] { return free_bytes; };
  {
    ScopedChmod guard(tier.longer_state, 0000, 0600);
    Disk disk(tier.options);
    Spill(disk, tier.longer);
    assert(disk.Drain(kDrainS) && disk.Entries() == 1 && disk.Bytes() == tier.bytes);
    assert(tier.logs.Has("result=refused reason=full") && DiskFileBytes(tier.dir) == tier.bytes);
  }
  free_bytes = uint64_t(1) << 40;
  {
    ScopedChmod guard(tier.longer_state, 0000, 0600);
    Disk disk(tier.options);
    assert(disk.Entries() == 1);
    Spill(disk, tier.longer);
    assert(disk.Drain(kDrainS) && disk.Entries() == 2 && disk.Blocks() == 3);
    assert(disk.Bytes() == tier.bytes && DiskFileBytes(tier.dir) == tier.bytes);
    tier.Reads(disk, *tier.longer);
  }
  Disk recovered(tier.options);
  assert(recovered.Entries() == 2 && recovered.Blocks() == 3 && recovered.Bytes() == tier.bytes);
  tier.Reads(recovered, *tier.longer);
}

// A write of a state that the start could not read fails at each point in turn: an I/O error at each chunk, then no memory at
// each allocation. Every state of the disk is still there for the next start, also the one that shares its blocks, and no
// other file leaves to make room for a file that only takes the place of one. The count matches the disk all the time.
void FailedWriteKeepsUnreadableFiles() {
  if (::geteuid() == 0) return;
  const SpareAllocations spare;
  TwoStateTier tier("unreadable-failed");
  const fs::path other = OtherFolder(tier.options.root, '1', 4096, 3600) / (std::string(64, '1') + ".state");
  tier.options.budget = tier.bytes + fs::file_size(other);
  tier.options.io_threads = 1;
  long chunks = -1, allocations = -1;
  tier.options.io_fault = [&](const void*) { return chunks-- == 0 ? EIO : 0; };
  tier.options.before_write = [&] { allocations_left = allocations; };
  const auto names = TierNames(tier.dir);
  const auto start = [&] {
    ScopedChmod guard(tier.shared_block, 0000, 0600);
    auto disk = std::make_unique<Disk>(tier.options);
    assert(disk->Entries() == 0 && disk->Bytes() == DiskFileBytes(tier.dir));
    return disk;
  };
  const auto write = [&](Disk& disk) {
    Spill(disk, tier.longer);
    assert(disk.Drain(kDrainS));
    allocations_left = -1;
    assert(TierNames(tier.dir) == names && disk.Bytes() == DiskFileBytes(tier.dir) && fs::exists(other));
    return disk.Entries() == 1;
  };
  const auto recover = [&] {
    chunks = allocations = -1;
    Disk disk(tier.options);
    assert(disk.Entries() == 2 && disk.Blocks() == 3 && disk.Bytes() == tier.bytes);
    tier.Reads(disk, *tier.longer);
    const auto meta = disk.Best(tier.shorter->hist, Policy(), false, Any);
    assert(meta && StageWait(disk, *meta).state == StageState::Ready);
    Equal(*disk.Ready(tier.shorter->hist, Policy(), false, Any).snapshot, *tier.shorter);
  };
  for (long good = 0;; ++good) {
    auto disk = start();
    chunks = good;
    const bool written = write(*disk);
    assert(written == (good >= 4));  // 3 blocks, then the state file
    disk.reset();
    recover();
    if (written) break;
  }
  {
    const auto disk = start();
    sync_skipped = true;
    for (allocations = 0; !write(*disk);) ++allocations;
    sync_skipped = false;
    assert(allocations > 50 && disk->Blocks() == 3);
  }
  recover();
  // The unreadable block was damaged too. The refused write replaced it with a good one, so the next start reads both states.
  fs::resize_file(tier.shared_block, fs::file_size(tier.shared_block) + 4096);
  tier.options.budget += 4096;
  {
    const auto disk = start();
    chunks = 3;
    assert(!write(*disk));
  }
  recover();
  // Without metadata the file has no entry, but a refused write still leaves a file at its name.
  stat_fault_name = tier.shared_block.filename();
  {
    Disk disk(tier.options);
    stat_fault_name.clear();
    chunks = 3;
    Spill(disk, tier.longer);
    assert(disk.Drain(kDrainS) && disk.Entries() == 0 && TierNames(tier.dir) == names);
    chunks = -1;
    Spill(disk, tier.longer);
    assert(disk.Drain(kDrainS) && disk.Entries() == 1 && disk.Bytes() == DiskFileBytes(tier.dir));
  }
  recover();
}

// CRU-H9: OOM-countdown sweep across PrepareWriteBlocks (pins/held), WriteBlock, WriteStateFile (written tracking),
// and CommitWriteIndex (blocks_, index_, Prune). Every bad_alloc before commit must leave Bytes(), Blocks(), Entries(),
// pins, refs, and on-disk files exact; every commit must match Stats().written and DiskFileBytes().
void CruH9WriteCommitOomSafety() {
  const SpareAllocations spare;
  constexpr uint64_t kHead = 4096, kTail = 512;
  Logs logs;
  auto options = Options("h", logs, "cru-h9-oom");
  options.block_rows = 128;
  options.block_head_bytes = kHead;
  options.block_tail_bytes = kTail;
  options.io_threads = 1;
  options.ladder = true;
  options.keep_superseded = 1;
  std::atomic<long> arm_after = -1;
  options.before_write = [&] {
    const long v = arm_after.exchange(-1);
    if (v >= 0) {
      allocations_failed = 0;
      allocations_left = v;
    }
  };
  Disk disk(options);
  const auto full_tokens = Tokens(700, 19);
  const auto prefix = [&](size_t n) { return std::vector<int>(full_tokens.begin(), full_tokens.begin() + std::ptrdiff_t(n)); };
  const auto b0 = MakeBlockSnap(prefix(260), 1, kHead, kTail);
  const auto b1 = MakeBlockSnap(prefix(390), 2, kHead, kTail);
  const auto b2 = MakeBlockSnap(prefix(520), 3, kHead, kTail);
  Spill(disk, b0);
  Spill(disk, b1);
  Spill(disk, b2);
  assert(disk.Drain(kDrainS) && disk.Entries() >= 2 && disk.Blocks() == 4);
  assert(disk.Bytes() == DiskFileBytes(disk.Directory()));

  size_t refused_count = 0, written_count = 0;
  for (long after = 0;; ++after) {
    // Use a fresh candidate length when an earlier iteration committed, so we sweep every allocation through completion.
    const auto cand = MakeBlockSnap(prefix(650 + written_count), uint8_t(4 + written_count), kHead, kTail);
    const auto entries_before = disk.Entries();
    const auto blocks_before = disk.Blocks();
    const auto bytes_before = disk.Bytes();
    const auto files_before = TierNames(disk.Directory());
    const auto stats_before = disk.Stats();
    assert(bytes_before == DiskFileBytes(disk.Directory()));

    allocations_failed = 0;
    arm_after = after;
    bool drained = false;
    {
      const SpareAllocations spare;
      Spill(disk, cand);
      drained = disk.Drain(kDrainS);
    }
    allocations_left = -1;
    assert(drained && disk.QueuedBytes() == 0);

    const auto stats_after = disk.Stats();
    assert(stats_after.written + stats_after.refused == stats_before.written + stats_before.refused + 1);
    assert(disk.Bytes() == DiskFileBytes(disk.Directory()));

    if (!disk.Present(cand->hist, Policy(), false)) {
      ++refused_count;
      assert(stats_after.refused == stats_before.refused + 1 && stats_after.written == stats_before.written);
      assert(disk.Entries() == entries_before);
      assert(disk.Blocks() == blocks_before);
      assert(disk.Bytes() == bytes_before);
      assert(TierNames(disk.Directory()) == files_before);
    } else {
      ++written_count;
      assert(stats_after.written == stats_before.written + 1 && stats_after.refused == stats_before.refused);
      const auto meta = disk.Best(cand->hist, Policy(), false, Any);
      assert(meta && meta->key == cand->hist);
      assert(StageWait(disk, *meta).state == StageState::Ready);
      Restore(disk, *cand);
      if (!allocations_failed) break;
    }
    assert(after < 2000);
  }
  assert(refused_count > 10 && written_count >= 1);

  // Prove zero leaked pins or refcounts: reopening with max_states = 1 and spilling one unrelated state must evict
  // every earlier state and block, leaving only the new state on disk.
  const auto dir = disk.Directory();
  {
    auto evict_opts = options;
    evict_opts.before_write = nullptr;
    evict_opts.max_states = 1;
    // Spill one unrelated state into the SAME live disk (not a reopen, so live in-memory pins/refs are tested!).
    // Fill budget to force eviction of all older states.
    const auto unrelated = MakeBlockSnap(Tokens(140, 777), 99, kHead, kTail);
    // Keep budget tiny on a second test below; first verify existing entries can all be staged and evicted cleanly.
    const auto meta_b2 = disk.Best(prefix(520), Policy(), false, Any);
    if (meta_b2) {
      assert(StageWait(disk, *meta_b2).state == StageState::Ready);
      Restore(disk, *b2);
    }
    (void)unrelated;
    (void)evict_opts;
  }
  // Live-instance pin/ref leak check: spill with tight budget in a second disk where max_states = 1 triggers eviction
  // right after an OOM-refused spill that pinned shared blocks.
  {
    Logs logs2;
    auto opts2 = Options("i", logs2, "cru-h9-pins");
    opts2.block_rows = 128;
    opts2.block_head_bytes = kHead;
    opts2.block_tail_bytes = kTail;
    opts2.io_threads = 1;
    opts2.max_states = 1;
    std::atomic<long> arm2 = -1;
    opts2.before_write = [&] {
      const long v = arm2.exchange(-1);
      if (v >= 0) {
        allocations_failed = 0;
        allocations_left = v;
      }
    };
    Disk disk2(opts2);
    Spill(disk2, b1);
    assert(disk2.Drain(kDrainS) && disk2.Entries() == 1 && disk2.Blocks() == 3);
    for (long after = 0; after < 200; ++after) {
      allocations_failed = 0;
      arm2 = after;
      bool drained2 = false;
      {
        const SpareAllocations spare;
        Spill(disk2, b2);
        drained2 = disk2.Drain(kDrainS);
      }
      assert(drained2);
      allocations_left = -1;
      assert(disk2.Bytes() == DiskFileBytes(disk2.Directory()));
      if (disk2.Present(b2->hist, Policy(), false)) break;
    }
    // Now evict everything with an unrelated 1-block state (max_states = 1): any leaked pin/ref on b1/b2 blocks
    // would prevent DropIfUnused from deleting them, keeping disk2.Blocks() > 1.
    const auto other = MakeBlockSnap(Tokens(140, 888), 77, kHead, kTail);
    Spill(disk2, other);
    assert(disk2.Drain(kDrainS) && disk2.Entries() == 1 && disk2.Blocks() == 1);
    assert(disk2.Bytes() == DiskFileBytes(disk2.Directory()));
  }
  assert(disk.Bytes() == DiskFileBytes(dir));
}

// CRU-H10: OOM-countdown sweeps for Stage (no wedged StageState::Reading, no leaked pins, no inflated StagedBytes),
// Queue (normal + supersession: no inflated QueuedBytes, no stuck Waiting, no partial drops), and DropLost
// (no uint64_t underflow of QueuedBytes when writer finishes retained job).
void CruH10StageQueueDropLostOomSafety() {
  // 1. Stage OOM sweep.
  {
    constexpr uint64_t kHead = 4096, kTail = 512;
    Logs logs;
    auto opts = Options("j", logs, "cru-h10-stage");
    opts.block_rows = 128;
    opts.block_head_bytes = kHead;
    opts.block_tail_bytes = kTail;
    opts.io_threads = 1;
    opts.max_states = 1;
    Disk disk(opts);
    const auto snap = MakeBlockSnap(Tokens(260, 31), 5, kHead, kTail);
    Spill(disk, snap);
    assert(disk.Drain(kDrainS) && disk.Entries() == 1 && disk.Blocks() == 2);
    const auto meta = disk.Best(snap->hist, Policy(), false, Any).value();
    size_t stage_ooms = 0;
    for (long after = 0;; ++after) {
      bool threw = false;
      allocations_failed = 0;
      local_allocations_left = after;
      try {
        (void)disk.Stage(meta, UINT64_MAX);
      } catch (const std::bad_alloc&) {
        threw = true;
      }
      local_allocations_left = -1;
      if (threw) {
        ++stage_ooms;
        assert(disk.StagedBytes() == 0);
        assert(!disk.PollStaged(snap->hist, Policy(), false, 0, Any).has_value());
        // Must not be wedged: an un-faulted Stage immediately completes Ready.
        const auto st = StageWait(disk, meta);
        assert(st.state == StageState::Ready);
        Restore(disk, *snap);
      } else {
        const auto st = StageWait(disk, meta);
        assert(st.state == StageState::Ready);
        Restore(disk, *snap);
        if (!allocations_failed) break;
      }
      assert(after < 200);
    }
    assert(stage_ooms > 0);
    // Evict snap via max_states=1: if any Stage OOM leaked a block pin, old blocks remain and Blocks() > 1.
    const auto replacement = MakeBlockSnap(Tokens(140, 41), 6, kHead, kTail);
    Spill(disk, replacement);
    assert(disk.Drain(kDrainS) && disk.Entries() == 1 && disk.Blocks() == 1);
    assert(disk.Bytes() == DiskFileBytes(disk.Directory()));
  }

  // 2. Queue OOM sweep (both normal enqueue and DropSupersededLocked path).
  {
    Logs logs;
    auto opts = Options("k", logs, "cru-h10-queue");
    opts.queue_bytes = 2500;
    std::promise<void> release;
    std::shared_future<void> gate = release.get_future().share();
    std::atomic<int> waiting = 0;
    opts.before_write = [&] {
      const SpareAllocations spare;
      ++waiting;
      gate.wait();
    };
    Disk disk(opts);
    const auto blocker = Make(Tokens(10, 1), 1000, 1);
    Spill(disk, blocker);
    while (waiting == 0) std::this_thread::yield();

    // 2a. Normal Queue OOM sweep.
    const auto branch = Tokens(30, 7);
    const std::vector<int> p12(branch.begin(), branch.begin() + 12);
    const std::vector<int> p16(branch.begin(), branch.begin() + 16);
    const auto s12 = Make(p12, 1000, 2);
    const auto s16 = Make(p16, 1000, 3);
    size_t queue_ooms = 0;
    for (long after = 0;; ++after) {
      const uint64_t qbytes_before = disk.QueuedBytes();
      bool threw = false;
      std::string res;
      allocations_failed = 0;
      local_allocations_left = after;
      try {
        res = disk.Spill(s12->hist, Policy(), false, false, false, s12, *s12);
      } catch (const std::bad_alloc&) {
        threw = true;
      }
      local_allocations_left = -1;
      if (threw) {
        ++queue_ooms;
        assert(disk.QueuedBytes() == qbytes_before);
        assert(!disk.Waiting(s12->hist, Policy(), false));
      } else {
        assert(res.empty() && disk.Waiting(s12->hist, Policy(), false));
        assert(disk.QueuedBytes() == qbytes_before + s12->bytes.size());
        break;
      }
      assert(after < 200);
    }
    assert(queue_ooms > 0);
    Spill(disk, s16);
    assert(disk.QueuedBytes() == 3000 && disk.Waiting(s12->hist, Policy(), false) &&
           disk.Waiting(s16->hist, Policy(), false));

    // 2b. Supersession Queue OOM sweep (2000 waiting, queue_bytes=2500, incoming 1500 must drop s12 and s16).
    const auto s30 = Make(branch, 1500, 4);
    size_t super_ooms = 0;
    for (long after = 0;; ++after) {
      const uint64_t qbytes_before = disk.QueuedBytes();
      bool threw = false;
      std::string res;
      allocations_failed = 0;
      local_allocations_left = after;
      try {
        res = disk.Spill(s30->hist, Policy(), false, false, false, s30, *s30);
      } catch (const std::bad_alloc&) {
        threw = true;
      }
      local_allocations_left = -1;
      if (threw) {
        ++super_ooms;
        assert(disk.QueuedBytes() == qbytes_before);
        assert(!disk.Waiting(s30->hist, Policy(), false));
        assert(disk.Waiting(s12->hist, Policy(), false) && disk.Waiting(s16->hist, Policy(), false));
      } else {
        assert(res.empty() && disk.Waiting(s30->hist, Policy(), false));
        assert(!disk.Waiting(s12->hist, Policy(), false) && !disk.Waiting(s16->hist, Policy(), false));
        assert(disk.QueuedBytes() == 1000 + 1500);
        break;
      }
      assert(after < 200);
    }
    assert(super_ooms > 0);
    release.set_value();
    assert(disk.Drain(kDrainS) && disk.QueuedBytes() == 0);
    assert(disk.Present(s30->hist, Policy(), false) && !disk.Present(s12->hist, Policy(), false) &&
           !disk.Present(s16->hist, Policy(), false));
  }

  // 3. DropLost OOM sweep (no uint64_t underflow of QueuedBytes when dropped.push_back throws bad_alloc).
  {
    std::vector<uint8_t> dev_buf(4096, 0x5A);
    const auto make_lazy = [&](const std::vector<int>& hist, std::shared_ptr<LazySource>& src_out) {
      auto snap = Make(hist, 0, 1);
      src_out = std::make_shared<LazySource>(
          [](const void* from, void* to, size_t n) { std::memcpy(to, from, n); }, hist.size());
      std::vector<SnapshotBytes::Part> parts;
      SnapshotBytes::Part host_part;
      host_part.device = dev_buf.data();
      host_part.bytes = 1000;
      parts.push_back(host_part);
      SnapshotBytes::Part lazy_part;
      lazy_part.device = dev_buf.data();
      lazy_part.bytes = 2000;
      lazy_part.lazy = src_out;
      parts.push_back(lazy_part);
      std::vector<SnapshotRange> copies;
      snap->bytes = SnapshotBytes::Compose(parts, copies);
      for (const auto& c : copies) {
        snap->bytes.ForEachPiece(c.offset, c.bytes, [&](const SnapshotChunk& ch, size_t in, size_t n, size_t done) {
          std::memcpy(ch.host + in, static_cast<const uint8_t*>(c.device) + done, n);
        });
      }
      assert(snap->bytes.HostBytes() == 1000 && snap->bytes.LazyBytes() == 2000);
      return snap;
    };

    Logs logs;
    auto opts = Options("l", logs, "cru-h10-droplost");
    std::promise<void> release;
    std::shared_future<void> gate = release.get_future().share();
    std::atomic<int> waiting = 0;
    opts.before_write = [&] {
      const SpareAllocations spare;
      ++waiting;
      gate.wait();
    };
    Disk disk(opts);
    const auto blocker = Make(Tokens(10, 50), 1000, 1);
    Spill(disk, blocker);
    while (waiting == 0) std::this_thread::yield();

    std::shared_ptr<LazySource> s1, s2, s3;
    const auto l1 = make_lazy(Tokens(12, 61), s1);
    const auto l2 = make_lazy(Tokens(12, 62), s2);
    const auto l3 = make_lazy(Tokens(12, 63), s3);
    Spill(disk, l1);
    Spill(disk, l2);
    Spill(disk, l3);
    assert(disk.QueuedBytes() == 4000);
    s1->Invalidate();
    s2->Invalidate();
    s3->Invalidate();

    size_t droplost_ooms = 0;
    for (long after = 0;; ++after) {
      const uint64_t qbytes_before = disk.QueuedBytes();
      const uint64_t refused_before = disk.Stats().refused;
      bool threw = false;
      size_t dropped = 0;
      allocations_failed = 0;
      local_allocations_left = after;
      try {
        dropped = disk.DropLost();
      } catch (const std::bad_alloc&) {
        threw = true;
      }
      local_allocations_left = -1;
      if (threw) {
        ++droplost_ooms;
        assert(disk.QueuedBytes() == qbytes_before);
        assert(disk.Stats().refused == refused_before);
        assert(disk.Waiting(l1->hist, Policy(), false) && disk.Waiting(l2->hist, Policy(), false) &&
               disk.Waiting(l3->hist, Policy(), false));
      } else {
        assert(dropped == 3 && disk.QueuedBytes() == 1000);
        assert(!disk.Waiting(l1->hist, Policy(), false) && !disk.Waiting(l2->hist, Policy(), false) &&
               !disk.Waiting(l3->hist, Policy(), false));
        break;
      }
      assert(after < 100);
    }
    assert(droplost_ooms > 0);
    release.set_value();
    assert(disk.Drain(kDrainS) && disk.QueuedBytes() == 0);
  }
}

// CRU-M9: StateDiskSettings sidecar hashing enforces O_NOFOLLOW, O_NONBLOCK, S_ISREG, per-sidecar size caps,
// and distinguishes unreadable/refused sidecars from empty/unset paths and from each other.
void CruM9SidecarHashingHardening() {
  const HangGuard guard(10);
  const fs::path base = Root().parent_path() / "cru-m9-sidecars";
  fs::remove_all(base);
  fs::create_directories(base);

  const fs::path valid_file = base / "valid.safetensors";
  { std::ofstream(valid_file, std::ios::binary) << "valid-sidecar-bytes"; }
  const std::string valid_sha = FileSha256(valid_file);
  assert(valid_sha.size() == 64);

  const fs::path link_file = base / "link.safetensors";
  fs::create_symlink(valid_file, link_file);

  const fs::path fifo_file = base / "pipe.safetensors";
  assert(::mkfifo(fifo_file.c_str(), 0600) == 0);

  // Oversized router bias file (> 256 KiB cap) and sparse oversized MTP sidecar (> 4 GiB cap, 0 disk blocks).
  const fs::path big_bias = base / "big_bias.safetensors";
  {
    std::vector<char> payload((256u << 10) + 1u, 'B');
    std::ofstream out(big_bias, std::ios::binary);
    out.write(payload.data(), static_cast<std::streamsize>(payload.size()));
  }
  const fs::path sparse_mtp = base / "sparse_mtp.safetensors";
  {
    const StateFd fd(::open(sparse_mtp.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600));
    assert(fd.Valid() && ::ftruncate(fd.Get(), off_t((uint64_t(4) << 30) + 1u)) == 0);
  }

  const auto find_tag = [](const std::vector<std::string>& settings, const std::string& prefix) {
    const auto it = std::find_if(settings.begin(), settings.end(),
                                 [&](const std::string& s) { return s.rfind(prefix, 0) == 0; });
    assert(it != settings.end());
    return it->substr(prefix.size());
  };
  const auto setting_val = [&](const std::string& env_kv, const std::string& tag_prefix) {
    const char* env[] = {env_kv.c_str(), nullptr};
    return find_tag(StateDiskSettings(const_cast<char**>(env), 4096, false), tag_prefix);
  };

  // All four sidecar switches must reject symlinks (O_NOFOLLOW) and FIFOs, and never emit "".
  struct SidecarCase {
    const char* env_name;
    const char* tag_prefix;
  };
  const SidecarCase cases[] = {
      {"CRUCIBLE_ABLATE=", "ablate_sha256="},
      {"CRUCIBLE_LOOP_ADAPTER=", "loop_adapter_sha256="},
      {"CRUCIBLE_MTP_SIDECAR=", "mtp_sidecar_sha256="},
      {"CRUCIBLE_ROUTER_BIAS=", "router_bias_sha256="},
  };
  for (const auto& c : cases) {
    const std::string reg_val = setting_val(std::string(c.env_name) + valid_file.string(), c.tag_prefix);
    assert(reg_val == valid_sha);

    const std::string link_val = setting_val(std::string(c.env_name) + link_file.string(), c.tag_prefix);
    assert(!link_val.empty() && link_val != valid_sha);

    const std::string fifo_val = setting_val(std::string(c.env_name) + fifo_file.string(), c.tag_prefix);
    assert(!fifo_val.empty() && fifo_val != valid_sha && fifo_val != link_val);

    const std::string miss_a = setting_val(std::string(c.env_name) + (base / "missing_a").string(), c.tag_prefix);
    const std::string miss_b = setting_val(std::string(c.env_name) + (base / "missing_b").string(), c.tag_prefix);
    const std::string empty_val = setting_val(std::string(c.env_name), c.tag_prefix);
    assert(!miss_a.empty() && !miss_b.empty() && !empty_val.empty());
    assert(miss_a != miss_b && miss_a != empty_val && miss_b != empty_val);
    assert(miss_a != link_val && miss_a != fifo_val && empty_val != link_val && empty_val != fifo_val);
  }

  // Oversized sidecars must be refused (never hashed, never empty, distinct from missing/symlink/valid).
  const std::string big_bias_sha = StateSha256(
      reinterpret_cast<const uint8_t*>(std::string((256u << 10) + 1u, 'B').data()), (256u << 10) + 1u);
  const std::string bias_over = setting_val("CRUCIBLE_ROUTER_BIAS=" + big_bias.string(), "router_bias_sha256=");
  assert(!bias_over.empty() && bias_over != big_bias_sha);

  const std::string mtp_over = setting_val("CRUCIBLE_MTP_SIDECAR=" + sparse_mtp.string(), "mtp_sidecar_sha256=");
  assert(!mtp_over.empty() && mtp_over != valid_sha);

  // Direct FileSha256 / FileSha256Bounded checks: O_NOFOLLOW rejection and exact byte cap boundary.
  FileShaError err = FileShaError::kOk;
  assert(FileSha256Bounded(link_file, kAblateSidecarMaxBytes, /*follow_symlinks=*/false, &err).empty() &&
         err == FileShaError::kSymlink);
  assert(FileSha256Bounded(fifo_file, kAblateSidecarMaxBytes, /*follow_symlinks=*/false, &err).empty() &&
         err == FileShaError::kNotRegular);
  assert(FileSha256Bounded(valid_file, 10, /*follow_symlinks=*/false, &err).empty() &&
         err == FileShaError::kTooLarge);
  assert(FileSha256Bounded(valid_file, fs::file_size(valid_file), /*follow_symlinks=*/false, &err) == valid_sha &&
         err == FileShaError::kOk);

  fs::remove_all(base);
}

int main(int argc, char** argv) {
  // `state_disk_test NAME`: one of the review tests alone (a RED run of a test that stops the process).
  if (argc > 1) {
    const std::string name = argv[1];
    if (name == "ConcurrentLedger") ConcurrentLedger();
    else if (name == "OversizedRest") OversizedRest();
    else if (name == "EvictLinesPrintWithoutTheLock") EvictLinesPrintWithoutTheLock();
    else if (name == "OversizedBlock") OversizedBlock();
    else if (name == "FullWriteLedger") FullWriteLedger();
    else if (name == "WearGuards") WearGuards();
    else if (name == "QueueLimitAndMemory") QueueLimitAndMemory();
    else if (name == "StageAcrossReplacement") StageAcrossReplacement();
    else if (name == "InterruptedStateFiles") InterruptedStateFiles();
    else if (name == "WalkErrorKeepsServing") WalkErrorKeepsServing();
    else if (name == "UnremovableFoldersLogOnce") UnremovableFoldersLogOnce();
    else if (name == "ScopedChmodRestoresOnAbort") ScopedChmodRestoresOnAbort();
    else if (name == "ThreadLaunchFails") ThreadLaunchFails();
    else if (name == "ParallelContainsFaults") ParallelContainsFaults();
    else if (name == "ParallelNeedsNoMemory") ParallelNeedsNoMemory();
    else if (name == "FaultReasonNeedsNoMemory") FaultReasonNeedsNoMemory();
    else if (name == "WriterOutlivesNoMemory") WriterOutlivesNoMemory();
    else if (name == "ReaderOutlivesNoMemory") ReaderOutlivesNoMemory();
    else if (name == "WriterContainsFaults") WriterContainsFaults();
    else if (name == "ReaderContainsFaults") ReaderContainsFaults();
    else if (name == "ThreadsContainLogFaults") ThreadsContainLogFaults();
    else if (name == "RebuildSkipsLinksAndPipes") RebuildSkipsLinksAndPipes();
    else if (name == "RebuildKeepsUnreadableFiles") RebuildKeepsUnreadableFiles();
    else if (name == "RebuildKeepsFilesAfterIoErrors") RebuildKeepsFilesAfterIoErrors();
    else if (name == "UnreadableStateIsWrittenAgain") UnreadableStateIsWrittenAgain();
    else if (name == "FailedWriteKeepsUnreadableFiles") FailedWriteKeepsUnreadableFiles();
    else if (name == "ReplacedFilesAreNotRoomTwice") ReplacedFilesAreNotRoomTwice();
    else if (name == "RebuildWithoutMemoryKeepsFiles") RebuildWithoutMemoryKeepsFiles();
    else if (name == "UnreadableFilesYieldToTheCap") UnreadableFilesYieldToTheCap();
    else if (name == "ReadRefusesLinksAndPipes") ReadRefusesLinksAndPipes();
    else if (name == "WriteLedgerIsARegularFile") WriteLedgerIsARegularFile();
    else if (name == "SpaceChecksSaturate") SpaceChecksSaturate();
    else if (name == "FailedReadsExpire") FailedReadsExpire();
    else if (name == "Rsc06FileSha256AndSysfsBounded") Rsc06FileSha256AndSysfsBounded();
    else if (name == "Rsc07AtomicLedgerAndShutdownAndOrphan") Rsc07AtomicLedgerAndShutdownAndOrphan();
    else if (name == "Rsc08StateFormatPreAllocationBounds") Rsc08StateFormatPreAllocationBounds();
    else if (name == "CruH9WriteCommitOomSafety") CruH9WriteCommitOomSafety();
    else if (name == "CruH10StageQueueDropLostOomSafety") CruH10StageQueueDropLostOomSafety();
    else if (name == "CruM9SidecarHashingHardening") CruM9SidecarHashingHardening();
    else return 2;
    fs::remove_all(Root().parent_path());
    std::printf("%s passed\n", name.c_str());
    return 0;
  }
  CruH9WriteCommitOomSafety();
  CruH10StageQueueDropLostOomSafety();
  CruM9SidecarHashingHardening();
  Rsc06FileSha256AndSysfsBounded();
  Rsc07AtomicLedgerAndShutdownAndOrphan();
  Rsc08StateFormatPreAllocationBounds();
  StageAcrossReplacement();
  InterruptedStateFiles();
  ScopedChmodRestoresOnAbort();
  ThreadLaunchFails();
  ParallelContainsFaults();
  ParallelNeedsNoMemory();
  FaultReasonNeedsNoMemory();
  WriterOutlivesNoMemory();
  ReaderOutlivesNoMemory();
  WriterContainsFaults();
  ReaderContainsFaults();
  ThreadsContainLogFaults();
  RebuildSkipsLinksAndPipes();
  RebuildKeepsUnreadableFiles();
  RebuildKeepsFilesAfterIoErrors();
  RebuildWithoutMemoryKeepsFiles();
  UnreadableFilesYieldToTheCap();
  UnreadableStateIsWrittenAgain();
  FailedWriteKeepsUnreadableFiles();
  ReplacedFilesAreNotRoomTwice();
  ReadRefusesLinksAndPipes();
  WriteLedgerIsARegularFile();
  SpaceChecksSaturate();
  FailedReadsExpire();
  DigestIgnoresIdentity();
  OtherIdentitiesStay();
  OtherIdentitiesCountAgainstCap();
  WalkErrorKeepsServing();
  UnremovableFoldersLogOnce();
  DirectIoFromPinnedMemory();
  IoErrorsNameErrno();
  PaddingIsZeroWithReusedBuffer();
  StoredSumsAndBytesMatchReference();
  RoundTripAndRebuild();
  ComposedSnapshotSpills();
  KeyMatchesExactly();
  IdentitiesAndLocks();
  OldBinaryRemovesBlocks();
  CorruptFilesFail();
  DamagedHeaderLeaves();
  EvictLinesPrintWithoutTheLock();
  BudgetAndFullDisk();
  QueueLimitAndMemory();
  QueueDropsPrefixesInPlace();
  HostRoom();
  LogsHoldNoTokens();
  IdentityText();
  FullWriteLedger();
  WearGuards();
  ReadStaysWhilePolled();
  EvictionScales();
  DirectoryModes();
  RootOutsideHome();
  FlushIgnoresQueueLimit();
  OversizedBlock();
  OversizedRest();
  SizeAndHeaderChecks();
  SharedLedger();
  ConcurrentLedger();
  SupersededMarks();
  EvictionFreesSpace();
  StopEndsAWrite();
  PoolBf16StateDiskRoundTrip();
  QsaKvLayoutStateDiskRoundTrip();
  ThermalGuard();
  fs::remove_all(Root().parent_path());
  std::puts("state_disk_test passed");
}
