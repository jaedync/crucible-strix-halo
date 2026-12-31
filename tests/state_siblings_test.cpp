// One disk cap for the whole state folder (engine/runtime/state_siblings.h, issue #344): the paged KV store
// (kv_spill_io.h) and the slot-state store (state_disk.h) count and remove the unused identity folders of both, keep the
// folders of live engines, and never follow a link or remove a foreign file.
#undef _FORTIFY_SOURCE  // this file defines openat, which the fortified headers define too
#include <atomic>
#include <cassert>
#include <cerrno>
#include <cstdarg>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <set>
#include <string>
#include <utility>
#include <vector>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>

template<class T> int hipHostMalloc(T** out, size_t n) {
  *out = static_cast<T*>(std::aligned_alloc(4096, (n + 4095) / 4096 * 4096));
  return 0;
}
int hipHostFree(void* p) { std::free(p); return 0; }
constexpr int hipMemcpyDeviceToHost = 0, hipMemcpyHostToDevice = 1;
int hipMemcpy(void* out, const void* in, size_t n, int) { std::memcpy(out, in, n); return 0; }
int hipStreamSynchronize(int) { return 0; }
#define HIP_OK(expr) assert((expr) == 0)
#define HIP_OK_CLEANUP(x) HIP_OK(x)

// A test cannot chown. An inode in this set belongs to another user for every fstat and fstatat of this program (these
// definitions come before the C library's).
std::set<ino_t> foreign_inodes;
std::set<ino_t> negative_size_inodes;
static int Disown(int result, struct stat* info) {
  if (result == 0 && foreign_inodes.contains(info->st_ino)) info->st_uid = ::geteuid() + 1;
  if (result == 0 && negative_size_inodes.contains(info->st_ino)) info->st_size = -1;
  return result;
}
// What another engine does just before the next fstat call or the next exclusive flock on a file of this program (one time).
std::function<void()> before_fstat, before_flock;
// What another engine does just before each flock of this program.
std::function<void(int fd, int operation)> on_flock;
// The errno that mkdirat or openat gives (0: the real call), what follows a mkdirat, and what follows an unlinkat.
std::function<int(const char* name, int flags)> openat_fault;
std::function<int(const char* name)> mkdirat_fault;
std::function<void(const char* name)> after_mkdirat, after_unlinkat;
// The directories look this many seconds older to an fstat (a change time cannot be set), and the fstatat calls so far.
int directory_age_s = 0;
std::atomic<uint64_t> file_stats{0};
// A file system with coarse time steps: with a value, each directory has this change time (seconds). What another engine does
// just before the next fstatat of a store file (one time), and how far CLOCK_REALTIME is ahead.
int64_t directory_time_s = 0;
std::function<void()> before_file_stat;
int file_stat_error = 0;  // the next fstatat of a store file fails with this
int64_t clock_ahead_s = 0;
bool clock_fails = false;
extern "C" int clock_gettime(clockid_t clock, struct timespec* time) noexcept {
  if (clock_fails && clock == CLOCK_REALTIME) return errno = EINVAL, -1;
  const int result = int(::syscall(SYS_clock_gettime, clock, time));
  if (result == 0 && clock == CLOCK_REALTIME) time->tv_sec += clock_ahead_s;
  return result;
}
extern "C" int fstat(int fd, struct stat* info) noexcept {
  if (before_fstat) std::exchange(before_fstat, nullptr)();
  const int result = Disown(int(::syscall(SYS_fstat, fd, info)), info);
  if (result == 0 && S_ISDIR(info->st_mode)) info->st_mtim.tv_sec -= directory_age_s, info->st_ctim.tv_sec -= directory_age_s;
  if (result == 0 && S_ISDIR(info->st_mode) && directory_time_s) info->st_mtim = info->st_ctim = {directory_time_s, 0};
  return result;
}
extern "C" int flock(int fd, int operation) noexcept {
  struct stat info{};
  if (before_flock && (operation & LOCK_EX) && ::syscall(SYS_fstat, fd, &info) == 0 && S_ISREG(info.st_mode))
    std::exchange(before_flock, nullptr)();
  if (on_flock) on_flock(fd, operation);
  return int(::syscall(SYS_flock, fd, operation));
}
extern "C" int openat(int dir, const char* name, int flags, ...) {
  mode_t mode = 0;
  if (flags & O_CREAT) {
    va_list list;
    va_start(list, flags);
    mode = va_arg(list, mode_t);
    va_end(list);
  }
  if (openat_fault)
    if (const int fault = openat_fault(name, flags)) { errno = fault; return -1; }
  return int(::syscall(SYS_openat, dir, name, flags, mode));
}
extern "C" int mkdirat(int dir, const char* name, mode_t mode) noexcept {
  if (mkdirat_fault)
    if (const int fault = mkdirat_fault(name)) { errno = fault; return -1; }
  const int result = int(::syscall(SYS_mkdirat, dir, name, mode));
  const int saved = errno;
  if (after_mkdirat) after_mkdirat(name);
  errno = saved;
  return result;
}
extern "C" int unlinkat(int dir, const char* name, int flags) noexcept {
  const int result = int(::syscall(SYS_unlinkat, dir, name, flags));
  const int saved = errno;
  if (after_unlinkat) after_unlinkat(name);
  errno = saved;
  return result;
}
extern "C" int fstatat(int dir, const char* name, struct stat* info, int flags) noexcept {
  ++file_stats;
  if (before_file_stat && std::strstr(name, ".state")) std::exchange(before_file_stat, nullptr)();
  if (file_stat_error && std::strstr(name, ".state")) return errno = std::exchange(file_stat_error, 0), -1;
  return Disown(int(::syscall(SYS_newfstatat, dir, name, info, flags)), info);
}

#include "../engine/gfx1151/limits.h"
#include "../engine/runtime/kv_spill_io.h"
#include "../engine/runtime/state_disk.h"
#include "support/disk_test_dir.h"
#include <chrono>
#include <cstdio>
#include <fstream>
#include <optional>
#include <thread>
#include <sys/wait.h>

using namespace crucible;
using nemochonk::KvPageSpillStore;
using nemochonk::SpillStoreConfig;
namespace fs = std::filesystem;

namespace {

struct TestSnapshot {
  std::vector<int> hist;
  RetainedPrefix retained;
  ConversationResume resume;
  SnapshotBytes bytes;
  std::vector<std::pair<int, int>> qsa_layout;
};
using Disk = StateDisk<TestSnapshot>;

constexpr uint64_t kPayload = 4096;
constexpr uint64_t kKvFile = 144 + kPayload + 32;  // header, payload, digest
constexpr uint64_t kSlotFile = 4096 + kPayload;    // one header page, one payload page

struct Logs {
  std::mutex mutex;
  std::vector<std::string> lines;
  std::function<void(const std::string&)> Sink() {
    return [this](const std::string& line) { std::lock_guard lock(mutex); lines.push_back(line); };
  }
  size_t Count(const std::string& text) {
    std::lock_guard lock(mutex);
    return size_t(std::count_if(lines.begin(), lines.end(), [&](const auto& l) { return l.find(text) != l.npos; }));
  }
} logs;

fs::path Base() {
  static const fs::path base = [] {
    ::umask(022);
    const DiskTestDir dir = PickDiskTestDir("state_siblings_test");
    fs::create_directories(dir.path / "home");
    ::setenv("HOME", (dir.path / "home").c_str(), 1);
    return dir.path;
  }();
  return base;
}
// A new, empty state folder (mode 0700).
fs::path NewRoot(const std::string& name) {
  const fs::path root = Base() / name;
  fs::remove_all(root);
  fs::create_directories(root);
  fs::permissions(root, fs::perms::owner_all);
  return root;
}

SpillStoreConfig KvConfig(const fs::path& root, const std::string& id, uint64_t cap) {
  SpillStoreConfig config;
  config.state_dir = root.string();
  config.max_disk_bytes = cap;
  config.page_payload_bytes = kPayload;
  config.runtime_identity = KvPageSpillStore::ComputeRuntimeIdentity(id);
  config.sibling_scan_seconds = 0;
  config.log = logs.Sink();
  return config;
}
fs::path KvFolder(const std::string& id) {
  return fs::path("kv_pages_v1") / KvPageSpillStore::IdentityDirName(KvPageSpillStore::ComputeRuntimeIdentity(id));
}
PageKey Key(uint32_t tag) {
  PageKey key{};
  std::memcpy(key.prefix_block_hash.data(), &tag, sizeof tag);
  return key;
}
// One page write. Returns whether it is on disk.
bool Write(KvPageSpillStore& store, uint32_t tag) {
  store.EnqueueSpill(1, Key(tag), std::vector<uint8_t>(store.PagePayloadBytes(), uint8_t(tag)), 1);
  store.Flush();
  const auto done = store.DrainCompleted();
  assert(done.size() == 1);
  return done[0].succeeded;
}

fs::path SlotFolder(char digit) {
  const std::string group(16, digit);
  return group + "-" + group + "-" + group;
}
StateDiskOptions SlotOptions(const fs::path& root, char digit, uint64_t cap) {
  StateDiskOptions options;
  options.root = root;
  options.identity = std::string(64, digit);
  options.directory = SlotFolder(digit).string();
  options.budget = cap;
  options.min_tokens = 4;
  options.free_reserve = 0;
  options.keep_other_bytes = UINT64_MAX;  // the cap alone is under test
  options.keep_other_days = 1e6;
  options.other_scan_seconds = 0;
  options.io_threads = 2;
  options.log = logs.Sink();
  options.free_space = [] { return uint64_t(1) << 40; };
  return options;
}
void Write(Disk& disk, int salt) {
  auto snapshot = std::make_shared<TestSnapshot>();
  for (int i = 0; i < 10; ++i) snapshot->hist.push_back(salt * 16 + i);
  RetainedPrefix::FromFields({10, 9, 8, 1}, snapshot->retained);
  snapshot->resume.length = 10;
  snapshot->resume.prompt_only = true;
  snapshot->resume.logits = {1.5f};
  snapshot->bytes = SnapshotBytes(kPayload);
  snapshot->bytes.ForEachPiece(0, kPayload, [&](const SnapshotChunk& chunk, size_t inside, size_t count, size_t) {
    std::memset(chunk.host + inside, salt, count);
  });
  ConversationPolicy policy;
  policy.prefill_rows = 16;
  assert(disk.Spill(snapshot->hist, policy, false, false, false, snapshot, *snapshot) == "");
  assert(disk.Drain(kDrainS));
  assert(disk.Present(snapshot->hist, policy, false));
}

// What the test sees on the disk, without the code under test.
struct Seen {
  uint64_t bytes = 0;
  std::set<std::string> files;  // without .lock
  int64_t used_ns = 0;
  bool held = false;
};
std::map<std::string, Seen> Look(const fs::path& root) {
  std::map<std::string, Seen> folders;
  const auto look = [&](const fs::path& parent, size_t length) {
    if (!fs::is_directory(fs::symlink_status(parent))) return;
    for (const auto& item : fs::directory_iterator(parent)) {
      if (item.path().filename().string().size() != length || !fs::is_directory(item.symlink_status())) continue;
      Seen& seen = folders[item.path().lexically_relative(root).string()];
      for (const auto& file : fs::directory_iterator(item.path())) {
        struct stat info{};
        assert(::lstat(file.path().c_str(), &info) == 0);
        const std::string name = file.path().filename().string();
        if (name == ".lock" || name.ends_with(".kvp") || name.ends_with(".state"))
          seen.used_ns = std::max(seen.used_ns, int64_t(info.st_mtim.tv_sec) * 1'000'000'000 + info.st_mtim.tv_nsec);
        if (name != ".lock") seen.files.insert(name);
        if (name.ends_with(".kvp") || name.ends_with(".state")) seen.bytes += uint64_t(info.st_size);
      }
      if (const int fd = ::open((item.path() / ".lock").c_str(), O_RDWR | O_CLOEXEC | O_NOFOLLOW); fd >= 0) {
        seen.held = ::flock(fd, LOCK_SH | LOCK_NB) != 0;
        ::close(fd);
      }
    }
  };
  look(root, 50);
  look(root / "kv_pages_v1", 32);
  return folders;
}
uint64_t UnheldBytes(const fs::path& root) {
  uint64_t bytes = 0;
  for (const auto& [name, seen] : Look(root)) if (!seen.held) bytes += seen.bytes;
  return bytes;
}

void Age(const fs::path& folder, double seconds) {
  const time_t when = ::time(nullptr) - time_t(seconds);
  const struct timespec times[2] = {{when, 0}, {when, 0}};
  for (const auto& item : fs::directory_iterator(folder))
    assert(::utimensat(AT_FDCWD, item.path().c_str(), times, AT_SYMLINK_NOFOLLOW) == 0);
  assert(::utimensat(AT_FDCWD, folder.c_str(), times, 0) == 0);
}
void Put(const fs::path& path, uint64_t bytes) { std::ofstream(path, std::ios::binary) << std::string(bytes, 'x'); }
// The folder of an engine that stopped `age_s` seconds ago, with `files` files.
fs::path Unused(const fs::path& root, const fs::path& folder, int files, double age_s, bool lock = true) {
  const bool kv = folder.has_parent_path();
  fs::create_directories(root / folder);
  for (int i = 0; i < files; ++i)
    Put(root / folder / (std::string(63, 'a') + char('0' + i) + (kv ? ".kvp" : ".state")), kv ? kKvFile : kSlotFile);
  if (lock) Put(root / folder / ".lock", 0);
  Age(root / folder, age_s);
  return root / folder;
}

// The report of issue #344: A, A again, then B with another identity, each closed before the next one opens.
void Issue344() {
  const fs::path root = NewRoot("issue344");
  constexpr uint64_t kCap = 500000;
  for (const char* id : {"A", "A", "B"}) {
    auto config = KvConfig(root, id, kCap);
    config.page_payload_bytes = SpillStoreConfig{}.page_payload_bytes;
    config.sibling_scan_seconds = SpillStoreConfig{}.sibling_scan_seconds;
    KvPageSpillStore store(config);
    assert(Write(store, uint32_t(id[0])));
    assert(store.DiskUsedBytes() == 412080);
  }
  const uint64_t combined = UnheldBytes(root);
  std::printf("issue #344: combined=%llu cap=%llu\n", static_cast<unsigned long long>(combined),
              static_cast<unsigned long long>(kCap));
  assert(combined <= kCap);
  assert(!fs::exists(root / KvFolder("A")));  // the empty folder leaves too
}

void StartRemovesOldestFirst() {
  const fs::path root = NewRoot("start");
  const auto oldest = Unused(root, KvFolder("1"), 2, 5000, /*lock=*/false);  // an engine from before the lock
  const auto slots = Unused(root, SlotFolder('2'), 1, 4000);
  const auto newer = Unused(root, KvFolder("3"), 2, 3000);
  Put(root / "write-ledger", 5);
  Put(root / "kv_pages_v1/write-ledger", 5);
  KvPageSpillStore store(KvConfig(root, "4", 2 * kKvFile));
  assert(!fs::exists(oldest) && !fs::exists(slots) && fs::exists(newer));
  assert(Look(root).at(KvFolder("3").string()).bytes == 2 * kKvFile);
  assert(fs::exists(root / "write-ledger") && fs::exists(root / "kv_pages_v1/write-ledger"));
  assert(logs.Count("state_disk remove_dir dir=" + KvFolder("1").string() + " reason=cap bytes=" +
                    std::to_string(2 * kKvFile) + " files=2 ") == 1);
}

// The other folders leave when the live engine grows, one at a time, before any own page.
void GrowthRemovesOthersBeforeOwnPages() {
  const fs::path root = NewRoot("growth");
  const auto old = Unused(root, KvFolder("1"), 2, 5000), newer = Unused(root, KvFolder("2"), 2, 3000);
  KvPageSpillStore store(KvConfig(root, "3", 6 * kKvFile));
  for (uint32_t i = 0; i < 2; ++i) assert(Write(store, i));
  assert(fs::exists(old) && fs::exists(newer));
  assert(Write(store, 2));
  assert(!fs::exists(old) && fs::exists(newer));
  assert(Write(store, 3) && fs::exists(newer));
  for (uint32_t i = 4; i < 6; ++i) assert(Write(store, i));
  assert(!fs::exists(newer) && store.SpilledPagesOnDisk() == 6);
  for (uint32_t i = 6; i < 9; ++i) assert(Write(store, i));  // now the own oldest pages leave
  assert(store.SpilledPagesOnDisk() == 6 && store.HasPage(Key(8)) && !store.HasPage(Key(0)));
  assert(UnheldBytes(root) == 0);
}

// A restart keeps its own pages: the unused folder leaves for them, also when it alone fits.
void RestartKeepsOwnPages() {
  const fs::path root = NewRoot("restart");
  { KvPageSpillStore store(KvConfig(root, "own", 4 * kKvFile)); assert(Write(store, 1) && Write(store, 2)); }
  const auto other = Unused(root, KvFolder("other"), 2, 60);
  KvPageSpillStore store(KvConfig(root, "own", 3 * kKvFile));
  assert(!fs::exists(other) && store.HasPage(Key(1)) && store.HasPage(Key(2)));
}

// Two live engines on one root: neither removes or counts the files of the other. A stopped one counts.
void LiveFoldersStay() {
  const fs::path root = NewRoot("live");
  KvPageSpillStore a(KvConfig(root, "a", 3 * kKvFile));
  {
    KvPageSpillStore b(KvConfig(root, "b", 3 * kKvFile));
    Disk slots(SlotOptions(root, '7', 3 * kSlotFile));
    assert(slots.Enabled());
    for (uint32_t i = 0; i < 5; ++i) {
      assert(Write(a, i) && Write(b, 100 + i));
      Write(slots, int(i));
    }
    for (uint32_t i = 2; i < 5; ++i) assert(a.HasPage(Key(i)) && b.HasPage(Key(100 + i)));
    const auto seen = Look(root);
    assert(seen.at(KvFolder("a").string()).bytes == 3 * kKvFile && seen.at(KvFolder("a").string()).held);
    assert(seen.at(KvFolder("b").string()).bytes == 3 * kKvFile && seen.at(KvFolder("b").string()).held);
    assert(seen.at(SlotFolder('7').string()).bytes == 3 * kSlotFile && seen.at(SlotFolder('7').string()).held);
    std::vector<uint8_t> page(kPayload);
    assert(b.TryReloadPage(Key(104), page.data(), page.size()));
  }
  assert(Write(a, 9));
  assert(a.DiskUsedBytes() + UnheldBytes(root) <= 3 * kKvFile);
  assert(!fs::exists(root / KvFolder("b")) && !fs::exists(root / SlotFolder('7')));
}

// The lock of another process (the tests above hold it in this process).
void OtherProcessHolds() {
  const fs::path root = NewRoot("process");
  int ready[2], stop[2];
  assert(::pipe(ready) == 0 && ::pipe(stop) == 0);
  const pid_t child = ::fork();
  assert(child >= 0);
  char byte = 0;
  if (child == 0) {
    ::close(stop[1]);
    int bad = 0;
    {
      KvPageSpillStore store(KvConfig(root, "child", 4 * kKvFile));
      for (uint32_t i = 0; i < 4; ++i) bad += !Write(store, i);
      bad += ::write(ready[1], &byte, 1) != 1;
      bad += ::read(stop[0], &byte, 1) != 0;  // until the parent closes its end
      std::vector<uint8_t> page(kPayload);
      for (uint32_t i = 0; i < 4; ++i) bad += !store.TryReloadPage(Key(i), page.data(), page.size());
    }
    ::_exit(bad ? 1 : 0);
  }
  ::close(stop[0]);
  assert(::read(ready[0], &byte, 1) == 1);
  {
    KvPageSpillStore store(KvConfig(root, "parent", kKvFile));
    for (uint32_t i = 0; i < 3; ++i) assert(Write(store, i));
    assert(Look(root).at(KvFolder("child").string()).bytes == 4 * kKvFile);
  }
  ::close(stop[1]);
  int status = 0;
  assert(::waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == 0);
  for (const int fd : {ready[0], ready[1]}) ::close(fd);
  KvPageSpillStore store(KvConfig(root, "parent", kKvFile));
  assert(!fs::exists(root / KvFolder("child")));  // the child stopped: its folder counts now
}

// A second engine of the same identity runs without the tier, and changes no file of the first.
void SameIdentityIsOff() {
  const fs::path root = NewRoot("same");
  auto first = KvPageSpillStore::Open(KvConfig(root, "x", 4 * kKvFile));
  assert(first && first->Enabled() && Write(*first, 1));
  Put(root / KvFolder("x") / "page.kvp.tmp.9", 10);  // a write in progress of the first engine
  const auto rollback = Unused(root, KvFolder("rollback"), 2, 3000), slots = Unused(root, SlotFolder('4'), 2, 3000);
  const auto before = Look(root).at(KvFolder("x").string()).files;
  assert(!KvPageSpillStore::Open(KvConfig(root, "x", kKvFile)));
  // An engine that gets no folder removes nothing, whatever its limit is.
  assert(Look(root).at(KvFolder("rollback").string()).files.size() == 2 && fs::exists(slots));
  assert(logs.Count("kv-pool: spill off reason=locked dir=" + KvFolder("x").string()) == 1);
  {
    KvPageSpillStore second(KvConfig(root, "x", kKvFile));
    assert(!second.Enabled() && !second.HasPage(Key(1)) && second.DiskUsedBytes() == 0);
    assert(!Write(second, 2));  // fails at once: the pool frees the page
    second.EnqueueGdpSpill(Key(3), {1, 2, 3}, SpillTicket{7, 8, 3, 1, true});
    const auto done = second.DrainCompleted();
    assert(done.size() == 1 && done[0].is_gdp && !done[0].succeeded && done[0].aux_ticket.ticket_id == 7);
  }
  assert(Look(root).at(KvFolder("x").string()).files == before);
  fs::remove_all(rollback);
  fs::remove_all(slots);
  assert(Write(*first, 4));
  first.reset();
  first = KvPageSpillStore::Open(KvConfig(root, "x", 4 * kKvFile));
  assert(first && first->HasPage(Key(1)) && first->HasPage(Key(4)));
}

// The two stores share one cap, in both directions, beside a held folder of each kind.
void StoresShareOneCap() {
  const fs::path root = NewRoot("shared");
  std::optional<Disk> live_slots;
  live_slots.emplace(SlotOptions(root, 'a', 4 * kSlotFile));
  auto live_kv = KvPageSpillStore::Open(KvConfig(root, "live", 4 * kSlotFile));
  for (int i = 0; i < 3; ++i) { Write(*live_slots, i); assert(Write(*live_kv, uint32_t(i))); }
  // Slot states of the last model stay while the paged model has room, and leave as it grows.
  const auto slots = Unused(root, SlotFolder('b'), 2, 3000);
  {
    KvPageSpillStore store(KvConfig(root, "paged", 4 * kSlotFile));
    for (uint32_t i = 0; i < 3; ++i) assert(Write(store, i));
    assert(fs::exists(slots) && 2 * kSlotFile + 3 * kKvFile <= 4 * kSlotFile);
    assert(Write(store, 3) && !fs::exists(slots));
  }
  // The paged files of that model count for the next slot-state engine, at its start and before each write.
  {
    Disk disk(SlotOptions(root, 'c', 4 * kSlotFile));
    assert(disk.Enabled() && fs::exists(root / KvFolder("paged")));
    Write(disk, 1);
    assert(fs::exists(root / KvFolder("paged")));
    Write(disk, 2);
    assert(!fs::exists(root / KvFolder("paged")) && disk.Entries() == 2 && disk.Stats().evicted == 0);
  }
  const auto paged = Unused(root, KvFolder("old"), 2, 9000);
  { Disk disk(SlotOptions(root, 'c', 2 * kSlotFile + kKvFile)); assert(disk.Entries() == 2 && !fs::exists(paged)); }
  assert(live_kv->SpilledPagesOnDisk() == 3 && live_slots->Entries() == 3);
  const auto seen = Look(root);
  assert(seen.at(KvFolder("live").string()).bytes == 3 * kKvFile);
  assert(seen.at(SlotFolder('a').string()).bytes == 3 * kSlotFile);
}

// The 7-day rule of the slot states does not reach the paged folders: only the cap removes them.
void AgeRuleLeavesPagedFolders() {
  const fs::path root = NewRoot("age");
  const auto paged = Unused(root, KvFolder("old"), 1, 90 * 86400);
  const auto aged = Unused(root, SlotFolder('1'), 1, 90 * 86400), previous = Unused(root, SlotFolder('2'), 1, 60);
  auto options = SlotOptions(root, '3', 100 * kSlotFile);
  options.keep_other_days = 7;
  Disk disk(options);
  assert(fs::exists(paged) && !fs::exists(aged) && fs::exists(previous));
}

// Links, files of another user, foreign files and folders with other names: never followed, counted or removed.
void ForeignEntriesStay() {
  const fs::path root = NewRoot("foreign"), outside = NewRoot("outside");
  const auto target = Unused(outside, KvFolder("target"), 3, 9000);
  Put(outside / "victim.kvp", 5000);
  Put(outside / "lock", 0);
  fs::create_directories(root / "kv_pages_v1");
  fs::create_directory_symlink(target, root / KvFolder("link"));       // a link to a folder
  Put(root / KvFolder("file"), 9000);                                   // a file with the name of a folder
  Unused(root, "kv_pages_v1/not-an-identity", 1, 9000);
  const auto mixed = Unused(root, KvFolder("mixed"), 1, 8000);
  fs::create_symlink(outside / "victim.kvp", mixed / "link.kvp");
  fs::create_directories(mixed / "folder.kvp");
  Put(mixed / "notes.txt", 10);
  const auto linked_lock = Unused(root, KvFolder("linked-lock"), 1, 7000, /*lock=*/false);
  fs::create_symlink(outside / "lock", linked_lock / ".lock");
  const auto theirs = Unused(root, KvFolder("theirs"), 1, 6000);
  const auto part = Unused(root, SlotFolder('5'), 2, 5000);
  struct stat info{};
  const auto disown = [&](const fs::path& path) {
    assert(::lstat(path.c_str(), &info) == 0);
    foreign_inodes.insert(info.st_ino);
  };
  disown(theirs);
  const auto their_file = part / (std::string(63, 'a') + "1.state");
  disown(their_file);
  Put(root / "write-ledger", 5);
  Put(root / "kv_pages_v1/write-ledger", 5);
  Put(root / "kv_pages_v1/write-ledger.tmp.notes", 5);
  Put(root / "kv_pages_v1/write-ledger.tmp.3", 5);  // a killed engine left it: the next write removes it (F5)
  const auto check = [&] {
    assert(fs::is_symlink(root / KvFolder("link")) && Look(outside).at(KvFolder("target").string()).files.size() == 3);
    assert(fs::is_regular_file(root / KvFolder("file")) && fs::exists(root / "kv_pages_v1/not-an-identity"));
    assert(fs::is_symlink(mixed / "link.kvp") && fs::file_size(outside / "victim.kvp") == 5000);
    assert(fs::is_directory(mixed / "folder.kvp") && fs::exists(mixed / "notes.txt"));
    assert(!fs::exists(mixed / (std::string(63, 'a') + "0.kvp")));  // the one file that is ours
    assert(fs::is_symlink(linked_lock / ".lock") && fs::exists(linked_lock / (std::string(63, 'a') + "0.kvp")));
    assert(fs::exists(theirs / (std::string(63, 'a') + "0.kvp")) && fs::exists(their_file));
    assert(!fs::exists(part / (std::string(63, 'a') + "0.state")));
    // A write updates the ledgers; no removal takes them.
    for (const char* name : {"write-ledger", "kv_pages_v1/write-ledger", "kv_pages_v1/write-ledger.tmp.notes"})
      assert(fs::file_size(root / name) >= 5);
    assert(!fs::exists(root / "kv_pages_v1/write-ledger.tmp.3"));
  };
  {
    KvPageSpillStore store(KvConfig(root, "own", kKvFile));
    for (uint32_t i = 0; i < 3; ++i) assert(Write(store, i));
    assert(store.SpilledPagesOnDisk() == 1);
    check();
    assert(logs.Count("walk_error dir=" + KvFolder("linked-lock").string() + " errno=" + std::to_string(ELOOP)) == 1);
  }
  Disk disk(SlotOptions(root, '9', kSlotFile));
  assert(disk.Enabled());
  Write(disk, 1);
  check();
  assert(!fs::exists(root / KvFolder("own")));
  foreign_inodes.clear();

  // A paged folder that is a link: a running slot-state engine does not go through it.
  const fs::path other = NewRoot("foreign-parent");
  Disk before(SlotOptions(other, '9', kSlotFile));
  fs::create_directory_symlink(outside / "kv_pages_v1", other / "kv_pages_v1");
  Write(before, 2);
  assert(Look(outside).at(KvFolder("target").string()).files.size() == 3);
}

// Files that cannot leave still count: the own pages make the room, and a write that has none is refused.
void UnremovableBytesCount() {
  if (::geteuid() == 0) { std::puts("skipped: UnremovableBytesCount (root removes files in a 0500 folder)"); return; }
  const fs::path root = NewRoot("stuck");
  const auto stuck = Unused(root, KvFolder("stuck"), 2, 5000);
  fs::permissions(stuck, fs::perms::owner_read | fs::perms::owner_exec);
  {
    KvPageSpillStore store(KvConfig(root, "own", 4 * kKvFile));
    for (uint32_t i = 0; i < 5; ++i) assert(Write(store, i));
    assert(store.SpilledPagesOnDisk() == 2 && store.DiskUsedBytes() + UnheldBytes(root) <= 4 * kKvFile);
    assert(logs.Count("remove_dir dir=" + KvFolder("stuck").string() + " reason=cap bytes=0 files=0 ") == 1);
  }
  {
    KvPageSpillStore store(KvConfig(root, "own", 2 * kKvFile));
    assert(store.SpilledPagesOnDisk() == 0 && !Write(store, 1) && store.SpilledPagesOnDisk() == 0);
  }
  fs::permissions(stuck, fs::perms::owner_all);
}

// A scan or a removal of another engine holds the lock for a moment: the start waits for it and never takes a lock file
// that the removal unlinked.
void StartWaitsForRemoval() {
  const fs::path root = NewRoot("wait");
  const auto folder = Unused(root, KvFolder("w"), 1, 100);
  const int lock = ::open((folder / ".lock").c_str(), O_RDWR | O_CLOEXEC);
  assert(lock >= 0 && ::flock(lock, LOCK_EX | LOCK_NB) == 0);
  std::thread removal([&] {
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    fs::remove_all(folder);
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    ::close(lock);
  });
  const auto store = KvPageSpillStore::Open(KvConfig(root, "w", 4 * kKvFile));
  removal.join();
  assert(store && Write(*store, 1));
  const auto seen = Look(root).at(KvFolder("w").string());
  assert(seen.held && seen.bytes == kKvFile);
}

// The removal unlinks the lock file between the open and the flock of a start: that lock is no hold.
void UnlinkedLockIsNoHold() {
  const fs::path root = NewRoot("unlinked");
  const auto folder = Unused(root, KvFolder("u"), 1, 100);
  before_flock = [&] { fs::remove_all(folder); };
  const auto hold = HoldStateIdentity([&] {
    fs::create_directories(folder);
    return StateFd(::open(folder.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC));
  });
  assert(!before_flock && hold.Ok() && Look(root).at(KvFolder("u").string()).held);
}

// An engine starts in, or removes, a folder between the scan and the removal of this engine.
void FolderChangesAfterScan() {
  const fs::path root = NewRoot("after-scan");
  StateSiblings siblings(StateFd(::open(root.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC)), "own", logs.Sink(), 0);
  const auto folder = Unused(root, KvFolder("f"), 2, 100);
  auto found = siblings.Scan();
  assert(found.size() == 1 && found[0].bytes == 2 * kKvFile && found[0].files == 2);
  {
    const StateFd lock(::open((folder / ".lock").c_str(), O_RDWR | O_CLOEXEC));
    assert(::flock(lock.Get(), LOCK_EX | LOCK_NB) == 0);
    assert(!siblings.Remove(found[0], "cap") && found[0].held && !found[0].cut);
    assert(Look(root).at(KvFolder("f").string()).files.size() == 2);
  }
  found = siblings.Scan();
  before_fstat = [&] { fs::remove_all(folder); };  // when it opened kv_pages_v1, then the folder itself
  assert(!siblings.Remove(found[0], "cap") && found[0].held);
  Unused(root, KvFolder("f"), 2, 100);
  found = siblings.Scan();
  int calls = 0;
  std::function<void()> second = [&] { if (++calls == 2) fs::remove_all(folder); else before_fstat = second; };
  before_fstat = second;
  assert(!siblings.Remove(found[0], "cap") && calls == 2 && found[0].held && !found[0].cut);
  // The race is no failure: the same folder leaves at once when it comes back.
  Unused(root, KvFolder("f"), 2, 100);
  assert(siblings.Trim(0, 0, kKvFile, true).removed == 1 && !fs::exists(folder) && siblings.Bytes() == 0);
}

StateSiblings Siblings(const fs::path& root) {
  return StateSiblings(StateFd(::open(root.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC)), "own", logs.Sink(), 60);
}

// Another engine used the folder between the scan and the removal, so it holds other bytes than the scan saw. The count
// after the trim is the bytes on the disk: too few pass the cap, too many refuse writes and remove more folders.
void SizeChangesAfterScan() {
  {
    const fs::path root = NewRoot("grows");
    Unused(root, KvFolder("1"), 1, 5000);
    const auto second = Unused(root, KvFolder("2"), 3, 3000);
    auto siblings = Siblings(root);
    before_flock = [&] { Unused(root, KvFolder("1"), 4, 5000); };
    siblings.Trim(0, 0, 2 * kKvFile, true);
    assert(!before_flock && UnheldBytes(root) <= 2 * kKvFile && siblings.Bytes() == UnheldBytes(root));
    assert(!fs::exists(second));
  }
  {
    const fs::path root = NewRoot("shrinks");
    const auto first = Unused(root, KvFolder("1"), 3, 5000), second = Unused(root, KvFolder("2"), 1, 3000);
    auto siblings = Siblings(root);
    before_flock = [&] {
      for (const char digit : {'0', '1', '2'}) fs::remove(first / (std::string(63, 'a') + digit + ".kvp"));
    };
    siblings.Trim(0, 0, kKvFile, true);
    assert(!before_flock && fs::exists(second) && siblings.Bytes() == kKvFile && UnheldBytes(root) == kKvFile);
  }
}

// A full disk has no room for the .lock that a removal makes in the folder of an old engine. One file leaves for it, and
// no more without the lock: an engine that starts in the folder meanwhile keeps its lock and its files.
void FullDiskRemovalTakesTheLock() {
  const fs::path root = NewRoot("full-removal");
  const auto old = Unused(root, KvFolder("v056"), 3, 5000, /*lock=*/false);
  const auto pages = [&] { return Look(root).at(KvFolder("v056").string()).files.size(); };
  auto siblings = Siblings(root);
  bool full = true;
  openat_fault = [&](const char* name, int flags) {
    return full && !std::strcmp(name, ".lock") && (flags & O_CREAT) && !fs::exists(old / ".lock") ? ENOSPC : 0;
  };
  // Still full after one file: the rest stays and counts, and the next trim tries again at once.
  siblings.Trim(0, 0, 0, true);
  assert(pages() == 2 && !fs::exists(old / ".lock") && siblings.Bytes() == 2 * kKvFile);
  // The file that leaves makes room, and another engine takes the folder first.
  StateFd engine;
  after_unlinkat = [&](const char* name) {
    if (engine.Valid() || !std::string_view(name).ends_with(".kvp")) return;
    full = false;
    engine = StateFd(::open((old / ".lock").c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0600));
    assert(::flock(engine.Get(), LOCK_EX | LOCK_NB) == 0);
  };
  siblings.Trim(0, 0, 0, true);
  after_unlinkat = nullptr;
  assert(engine.Valid() && pages() == 1);
  struct stat held{}, named{};
  assert(::fstat(engine.Get(), &held) == 0 && ::lstat((old / ".lock").c_str(), &named) == 0);
  assert(held.st_ino == named.st_ino && siblings.Bytes() == 0);  // a held folder does not count
  engine = StateFd();
  siblings.Trim(0, 0, 0, true);
  assert(!fs::exists(old));
  // Room after one file: the removal takes the lock and ends its work.
  Unused(root, KvFolder("v056"), 3, 5000, /*lock=*/false);
  full = true;
  after_unlinkat = [&](const char*) { full = false; };
  siblings.Trim(0, 0, 0, true);
  after_unlinkat = nullptr;
  openat_fault = nullptr;
  assert(!fs::exists(old) && siblings.Bytes() == 0);
}

// F1: the folder of an old engine has no .lock, and the disk is full. An engine takes the folder just after the removal finds no
// room for a .lock. The removal takes no file from it.
void FullDiskRemovalKeepsHeldFolder() {
  fs::path root = NewRoot("full-held");
  const auto start_at_full_disk = [&](const fs::path& folder, const std::function<void()>& start) {
    fs::remove(root / folder / ".lock");
    const auto files = Look(root).at(folder.string()).files;
    auto siblings = Siblings(root);
    bool started = false;
    openat_fault = [&](const char* name, int flags) {
      if (std::strcmp(name, ".lock") || !(flags & O_CREAT) || started) return 0;
      started = true;
      start();
      return ENOSPC;
    };
    siblings.Trim(0, 0, 0, true);
    openat_fault = nullptr;
    const auto seen = Look(root).at(folder.string());
    assert(started && seen.held && files.size() == 3 && seen.files == files && siblings.Bytes() == 0);
  };
  { KvPageSpillStore store(KvConfig(root, "a", 4 * kKvFile)); for (uint32_t i = 0; i < 3; ++i) assert(Write(store, i)); }
  std::unique_ptr<KvPageSpillStore> paged;
  start_at_full_disk(KvFolder("a"), [&] { paged = KvPageSpillStore::Open(KvConfig(root, "a", 4 * kKvFile)); });
  std::vector<uint8_t> page(kPayload);
  for (uint32_t i = 0; i < 3; ++i) assert(paged->TryReloadPage(Key(i), page.data(), page.size()));
  // The slot-state store takes the same hold.
  root = NewRoot("full-held-slots");
  { Disk disk(SlotOptions(root, '1', 4 * kSlotFile)); for (int i = 0; i < 3; ++i) Write(disk, i); }
  std::optional<Disk> disk;
  start_at_full_disk(SlotFolder('1'), [&] { disk.emplace(SlotOptions(root, '1', 4 * kSlotFile)); });
  assert(disk->Enabled() && disk->Entries() == 3);
}

// A start holds the folder and has no .lock yet, and the disk stays full. The removal gives up after a limited number of tries,
// takes nothing and counts the files. It does not wait one hour before the next try.
void BusyFolderStillCounts() {
  const fs::path root = NewRoot("busy-folder");
  const auto old = Unused(root, KvFolder("old"), 3, 5000, /*lock=*/false);
  auto siblings = Siblings(root);
  openat_fault = [](const char* name, int flags) { return !std::strcmp(name, ".lock") && (flags & O_CREAT) ? ENOSPC : 0; };
  int tries = 0;
  on_flock = [&](int, int) { assert(++tries < 5000); };
  {
    const StateFd start(::open(old.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC));
    assert(::flock(start.Get(), LOCK_EX | LOCK_NB) == 0);
    siblings.Trim(0, 0, 0, true);
    assert(UnheldBytes(root) == 3 * kKvFile && siblings.Bytes() == 3 * kKvFile);
  }
  siblings.Trim(0, 0, 0, true);  // the start failed: one file leaves
  assert(UnheldBytes(root) == 2 * kKvFile && siblings.Bytes() == 2 * kKvFile);
  on_flock = nullptr;
  // A start that finds no room keeps no lock on its folder, so it stops no removal.
  const auto hold = HoldStateIdentity([&] { return StateFd(::open(old.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC)); });
  openat_fault = nullptr;
  assert(!hold.Ok() && hold.error == ENOSPC);
  const StateFd other(::open(old.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC));
  assert(::flock(other.Get(), LOCK_EX | LOCK_NB) == 0);
}

// F2: scans of other engines hold the lock of an unused folder (shared) at the first 20 tries of a removal. The removal waits
// for them: the folder leaves, and the own pages stay.
void RemovalWaitsForScans() {
  const fs::path root = NewRoot("scan-busy");
  { KvPageSpillStore store(KvConfig(root, "a", 4 * kKvFile)); assert(Write(store, 1) && Write(store, 2)); }
  const auto unused = Unused(root, KvFolder("unused"), 2, 3000);
  StateFd scan(::open((unused / ".lock").c_str(), O_RDWR | O_CLOEXEC));
  assert(::syscall(SYS_flock, scan.Get(), LOCK_SH | LOCK_NB) == 0);
  struct stat lock{}, info{};
  assert(::lstat((unused / ".lock").c_str(), &lock) == 0);
  int tries = 0;
  on_flock = [&](int fd, int operation) {
    if ((operation & LOCK_EX) && ::syscall(SYS_fstat, fd, &info) == 0 && info.st_ino == lock.st_ino && ++tries == 20) scan = StateFd();
  };
  KvPageSpillStore store(KvConfig(root, "a", 2 * kKvFile));
  on_flock = nullptr;
  assert(!fs::exists(unused) && store.SpilledPagesOnDisk() == 2 && UnheldBytes(root) == 0);
}

// F2: a scan that keeps the lock (a stopped process) ends the wait. The bytes of the folder still count, and the next trim tries
// again at once.
void EndlessScanStillCounts() {
  const fs::path root = NewRoot("scan-endless");
  const auto unused = Unused(root, KvFolder("unused"), 2, 3000);
  auto siblings = Siblings(root);
  int tries = 0;
  on_flock = [&](int, int) { assert(++tries < 5000); };
  {
    const StateFd scan(::open((unused / ".lock").c_str(), O_RDWR | O_CLOEXEC));
    assert(::syscall(SYS_flock, scan.Get(), LOCK_SH | LOCK_NB) == 0);
    siblings.Trim(0, 0, 0, true);
    assert(Look(root).at(KvFolder("unused").string()).files.size() == 2 && siblings.Bytes() == 2 * kKvFile);
  }
  on_flock = nullptr;
  assert(siblings.Trim(0, 0, 0, true).removed == 1 && !fs::exists(unused) && siblings.Bytes() == 0);
}

// F7: two engines remove one folder, and the disk is full. The slower one counts only the files that are still there, so it
// keeps its own pages.
void FullDiskCountsOnlyFilesThatStay() {
  const auto other_engine_removes = [](const fs::path& folder, int files) {
    openat_fault = [folder, files, done = false](const char* name, int flags) mutable {
      if (std::strcmp(name, ".lock") || !(flags & O_CREAT) || !fs::exists(folder)) return 0;
      if (!std::exchange(done, true)) {
        fs::remove(folder / ".lock");
        for (int i = 0; i < files; ++i) fs::remove(folder / (std::string(63, 'a') + char('0' + i) + ".kvp"));
      }
      return ENOSPC;
    };
  };
  for (const int removed : {2, 3, 4}) {
    const fs::path root = NewRoot("full-count");
    const auto folder = Unused(root, KvFolder("other"), 4, 3000);
    auto siblings = Siblings(root);
    other_engine_removes(folder, removed);
    siblings.Trim(0, 0, 0, true);
    openat_fault = nullptr;
    // With no .lock and no room for one, this removal takes one file.
    assert(UnheldBytes(root) == uint64_t(std::max(0, 3 - removed)) * kKvFile && siblings.Bytes() == UnheldBytes(root));
  }
  for (const bool walk_fails : {false, true}) {
    // The other engine removes the folder itself while this removal is between its last try for a .lock and its walk. The walk
    // of a removed folder ends with no error (glibc) or gives ENOENT.
    const fs::path root = NewRoot("full-count-gone");
    const auto folder = Unused(root, KvFolder("other"), 4, 3000);
    auto siblings = Siblings(root);
    fs::remove(folder / ".lock");
    int tries = 0;
    openat_fault = [&](const char* name, int flags) {
      if (walk_fails && tries == 3 && !std::strcmp(name, ".") && !fs::exists(folder)) return ENOENT;
      if (std::strcmp(name, ".lock") || !(flags & O_CREAT)) return 0;
      if (++tries == 3) fs::remove_all(folder);
      return ENOSPC;
    };
    siblings.Trim(0, 0, 0, true);
    openat_fault = nullptr;
    assert(tries == 3 && siblings.Bytes() == 0);
  }
  const fs::path root = NewRoot("full-count-own");
  { KvPageSpillStore store(KvConfig(root, "a", 4 * kKvFile)); assert(Write(store, 1) && Write(store, 2)); }
  // The own folder has its .lock, so only the folder of the other engine meets the full disk.
  const auto folder = Unused(root, KvFolder("other"), 1, 3000);
  other_engine_removes(folder, 1);
  const auto inner = openat_fault;
  int own = 0;  // the first .lock of this start is its own hold
  openat_fault = [&](const char* name, int flags) {
    return !std::strcmp(name, ".lock") && (flags & O_CREAT) && own++ == 0 ? 0 : inner(name, flags);
  };
  KvPageSpillStore store(KvConfig(root, "a", 2 * kKvFile));
  openat_fault = nullptr;
  assert(store.SpilledPagesOnDisk() == 2 && UnheldBytes(root) == 0);
}

// The files of old identities filled the disk: a start with a new identity removes what is above the cap, then gets its
// folder. With the others inside the cap it removes nothing and gives the reason.
void FullDiskStartMakesRoom() {
  const fs::path root = NewRoot("full-start");
  const auto old = Unused(root, KvFolder("old"), 3, 5000), newer = Unused(root, KvFolder("newer"), 1, 3000);
  const std::string own = KvFolder("own").filename().string();
  mkdirat_fault = [&](const char* name) { return own == name && fs::exists(old) ? ENOSPC : 0; };
  { KvPageSpillStore store(KvConfig(root, "own", 2 * kKvFile)); assert(store.Enabled() && Write(store, 1)); }
  assert(!fs::exists(old) && fs::exists(newer));
  fs::remove_all(root / KvFolder("own"));
  mkdirat_fault = [&](const char* name) { return own == name ? ENOSPC : 0; };
  bool threw = false;
  try { KvPageSpillStore store(KvConfig(root, "own", 2 * kKvFile)); }
  catch (const std::runtime_error& error) { threw = std::string(error.what()).find(std::strerror(ENOSPC)) != std::string::npos; }
  mkdirat_fault = nullptr;
  assert(threw && fs::exists(newer));
}

// Only a regular .lock of this user is a lock, and only while the folder names that same file.
void OnlyOwnLockFilesCount() {
  const fs::path root = NewRoot("lock-files");
  const auto theirs = Unused(root, KvFolder("theirs"), 1, 5000), pipe = Unused(root, KvFolder("pipe"), 1, 4000, false);
  assert(::mkfifo((pipe / ".lock").c_str(), 0600) == 0);
  struct stat info{};
  assert(::lstat((theirs / ".lock").c_str(), &info) == 0);
  foreign_inodes.insert(info.st_ino);
  auto siblings = Siblings(root);
  siblings.Trim(0, 0, 0, true);
  assert(siblings.Bytes() == 0 && fs::exists(theirs / ".lock") && fs::is_fifo(pipe / ".lock"));
  for (const auto& folder : {theirs, pipe}) assert(fs::exists(folder / (std::string(63, 'a') + "0.kvp")));
  for (const char* id : {"theirs", "pipe"}) {
    bool threw = false;
    try { KvPageSpillStore store(KvConfig(root, id, kKvFile)); } catch (const std::runtime_error&) { threw = true; }
    assert(threw);
  }
  foreign_inodes.clear();
  // Another lock file took the name between the open and the flock; the old one lives on under a second name.
  const auto folder = Unused(root, KvFolder("replaced"), 1, 100);
  before_flock = [&] {
    fs::create_hard_link(folder / ".lock", root / "kv_pages_v1/second-name");
    fs::remove(folder / ".lock");
    Put(folder / ".lock", 0);
  };
  const auto store = KvPageSpillStore::Open(KvConfig(root, "replaced", 4 * kKvFile));
  assert(!before_flock && store && Look(root).at(KvFolder("replaced").string()).held);
  // The same change before the flock of a removal: the engine that holds the new lock keeps its files.
  const fs::path second = NewRoot("lock-files-removal");
  const auto taken = Unused(second, KvFolder("taken"), 2, 100);
  auto others = Siblings(second);
  StateFd engine;
  before_flock = [&] {
    fs::create_hard_link(taken / ".lock", second / "kv_pages_v1/second-name");
    fs::remove(taken / ".lock");
    engine = StateFd(::open((taken / ".lock").c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0600));
    assert(::flock(engine.Get(), LOCK_EX | LOCK_NB) == 0);
  };
  others.Trim(0, 0, 0, true);
  assert(!before_flock && Look(second).at(KvFolder("taken").string()).files.size() == 2 && fs::exists(taken / ".lock"));
}

// The identity folder of a start: another user's folder and a link stop it, and another mode becomes 0700.
void OwnFolderRules() {
  const fs::path root = NewRoot("own-folder");
  const auto stops = [&] {
    int stopped = 0;
    try { KvPageSpillStore store(KvConfig(root, "o", 4 * kKvFile)); } catch (const std::runtime_error&) { ++stopped; }
    try { Disk disk(SlotOptions(root, '1', 4 * kSlotFile)); } catch (const std::invalid_argument&) { ++stopped; }
    return stopped == 2;
  };
  const fs::path folders[] = {root / KvFolder("o"), root / SlotFolder('1')};
  for (const auto& folder : folders) {
    fs::create_directories(folder);
    fs::permissions(folder, fs::perms::owner_all);
    struct stat info{};
    assert(::lstat(folder.c_str(), &info) == 0);
    foreign_inodes.insert(info.st_ino);
  }
  assert(stops());
  foreign_inodes.clear();
  for (const auto& folder : folders) fs::permissions(folder, fs::perms(0300));
  {
    KvPageSpillStore store(KvConfig(root, "o", 4 * kKvFile));
    Disk disk(SlotOptions(root, '1', 4 * kSlotFile));
    assert(store.Enabled() && disk.Enabled());
  }
  const fs::path target = Base() / "own-folder-target";
  fs::create_directories(target);
  for (const auto& folder : folders) {
    assert(fs::status(folder).permissions() == fs::perms::owner_all);
    fs::remove_all(folder);
    fs::create_directory_symlink(target, folder);
  }
  assert(stops() && fs::is_empty(target));
}

// A removal takes the folder between the mkdir and the open of a start: both stores try again. When it never gets its
// folder, the engine runs without the tier.
void FolderVanishesAtStart() {
  const fs::path root = NewRoot("vanishes");
  int calls = 0;
  const auto vanish = [&](const fs::path& folder, int times) {
    calls = 0;
    after_mkdirat = [&calls, name = folder.filename().string(), path = root / folder, times](const char* made) {
      if (name == made && calls < times) ++calls, ::rmdir(path.c_str());
    };
  };
  vanish(SlotFolder('1'), 2);
  { Disk disk(SlotOptions(root, '1', 4 * kSlotFile)); assert(calls == 2 && disk.Enabled()); Write(disk, 1); }
  vanish(KvFolder("k"), 2);
  { KvPageSpillStore store(KvConfig(root, "k", 4 * kKvFile)); assert(calls == 2 && store.Enabled() && Write(store, 1)); }
  fs::remove_all(root / KvFolder("k"));
  vanish(KvFolder("k"), INT32_MAX);
  assert(!KvPageSpillStore::Open(KvConfig(root, "k", 4 * kKvFile)));
  vanish(SlotFolder('2'), INT32_MAX);
  assert(!Disk(SlotOptions(root, '2', 4 * kSlotFile)).Enabled());
  assert(logs.Count("state_disk off reason=lock errno=" + std::to_string(ENOENT)) == 1);
  after_mkdirat = nullptr;
  assert(logs.Count("kv-pool: spill off reason=lock errno=" + std::to_string(ENOENT)) == 1);
}

// A slot-state engine starts beside files that cannot leave: its own states make the room at once, not at a write.
void SlotStartBesideStuckFiles() {
  if (::geteuid() == 0) { std::puts("skipped: SlotStartBesideStuckFiles (root removes files in a 0500 folder)"); return; }
  const fs::path root = NewRoot("slot-stuck");
  { Disk disk(SlotOptions(root, '1', 4 * kSlotFile)); for (int i = 0; i < 4; ++i) Write(disk, i); assert(disk.Entries() == 4); }
  const auto stuck = Unused(root, SlotFolder('2'), 2, 5000);
  fs::permissions(stuck, fs::perms::owner_read | fs::perms::owner_exec);
  {
    Disk disk(SlotOptions(root, '1', 4 * kSlotFile));
    assert(disk.Entries() == 2 && disk.Bytes() + UnheldBytes(root) <= 4 * kSlotFile);
  }
  fs::permissions(stuck, fs::perms::owner_all);
}

// The default scan period is not 0: a write that needs room scans at once, and a write that has room scans when the last
// scan is old, so the folder of an engine that stopped counts from then on.
void ScanPeriod() {
  const fs::path root = NewRoot("period");
  auto config = KvConfig(root, "a", 4 * kKvFile);
  config.sibling_scan_seconds = 3600;
  {
    const auto unused = Unused(root, KvFolder("unused"), 2, 3000);
    KvPageSpillStore store(config);
    assert(Write(store, 1) && Write(store, 2) && fs::exists(unused));
    assert(Write(store, 3) && !fs::exists(unused));
  }
  constexpr double kPeriod = 0.5;
  config.sibling_scan_seconds = kPeriod;
  KvPageSpillStore store(config);
  auto other = KvPageSpillStore::Open(KvConfig(root, "b", 4 * kKvFile));
  for (uint32_t i = 0; i < 4; ++i) assert(Write(*other, i));
  other.reset();
  std::this_thread::sleep_for(std::chrono::duration<double>(kPeriod));
  assert(Write(store, 4));  // four own pages fit: only the age of the count makes this scan
  assert(!fs::exists(root / KvFolder("b")) && store.SpilledPagesOnDisk() == 4);
}

// A scan may take the count of an earlier walk of a folder that did not change. Random changes by other engines never make
// that count differ from the one of a full walk, a held folder is left out at once, and an unchanged tree needs no fstatat
// of a tier file.
void UnchangedFoldersKeepTheirCount() {
  struct Restore { ~Restore() { directory_age_s = 0; } } restore;
  const fs::path root = NewRoot("walks");
  std::mt19937 rng(44);
  std::vector<fs::path> folders;
  for (int i = 0; i < 6; ++i)
    folders.push_back(Unused(root, i % 2 ? SlotFolder(char('1' + i)) : KvFolder("w" + std::to_string(i)), 3 + i, 4000 - i));
  const auto open_root = [&] { return StateFd(::open(root.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC)); };
  StateSiblings kept(open_root(), "none", logs.Sink(), 0), fresh(open_root(), "none", logs.Sink(), 0);
  const auto text = [](const std::vector<StateSiblings::Folder>& list) {
    std::string out;
    for (const auto& f : list)
      out += f.name + " " + std::to_string(f.bytes) + " " + std::to_string(f.files) + " " + std::to_string(f.used_ns) +
             (f.lock ? " lock\n" : "\n");
    return out;
  };
  const auto same = [&] { assert(text(kept.Scan(true, true)) == text(fresh.Scan())); };
  same();
  // A folder that changed less than 2 seconds ago gets a full walk each time.
  uint64_t before = file_stats;
  kept.Scan(true, true);
  assert(file_stats - before >= 33);
  directory_age_s = 10;
  same();
  before = file_stats;
  assert(kept.Scan(true, true).size() == 6);
  const uint64_t reused = file_stats - before;
  assert(reused <= 12);  // only the names of the .lock files
  int serial = 0;
  for (int step = 0; step < 120; ++step) {
    const fs::path& folder = folders[rng() % folders.size()];
    const std::string extension = folder.parent_path().filename() == "kv_pages_v1" ? ".kvp" : ".state";
    std::vector<fs::path> files;
    if (fs::exists(folder))
      for (const auto& item : fs::directory_iterator(folder))
        if (item.path().extension() == extension) files.push_back(item.path());
    std::optional<StateFd> hold;
    switch (rng() % 6) {
      case 0: case 1: {  // a write: a temporary file, then its name
        fs::create_directories(folder);
        const fs::path name = folder / (std::to_string(serial++) + std::string(59, 'b') + extension);
        Put(name.string() + ".tmp.1", 100 + rng() % 5000);
        fs::rename(name.string() + ".tmp.1", name);
        break;
      }
      case 2: if (!files.empty()) fs::remove(files[rng() % files.size()]); break;
      case 3: if (fs::exists(folder)) Put(folder / "note.txt", 10); break;
      case 4: if (rng() % 3 == 0) fs::remove_all(folder); break;
      default:
        if (fs::exists(folder / ".lock")) {
          hold.emplace(::open((folder / ".lock").c_str(), O_RDWR | O_CLOEXEC));
          assert(::flock(hold->Get(), LOCK_EX | LOCK_NB) == 0);
          ::futimens(hold->Get(), nullptr);  // a start of an engine marks the use of its folder
        }
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(12));  // more than one clock step of an old kernel
    same();
    hold.reset();
    same();
  }
  // The count of a folder that something else removed leaves with the next scan.
  for (const auto& folder : folders) fs::create_directories(folder), Put(folder / "note.txt", 10);
  const fs::path removed = Unused(root, SlotFolder('8'), 2, 80);
  kept.Scan(true, true);
  const size_t counts = kept.KeptCounts();
  assert(counts > 0);
  fs::remove_all(removed);
  same();
  assert(kept.KeptCounts() == counts - 1);
  // A choice to remove always comes from a full walk: a file that changed in place counts with its size of now.
  const fs::path big = Unused(root, SlotFolder('9'), 2, 90);
  uint64_t total = 0;
  for (const auto& folder : kept.Scan(true, true)) total += folder.bytes;
  fs::resize_file(big / (std::string(63, 'a') + "0.state"), 10 * kSlotFile);
  kept.Trim(0, 1, total, /*force=*/false);
  assert(UnheldBytes(root) == kept.Bytes() && kept.Bytes() < total);
}

// A walk can take longer than the settle time. A change in the time step of the fstat before that walk gives the directory no
// new time, so the count of the walk must not stay.
void SlowWalkKeepsNoCount() {
  struct Restore { ~Restore() { directory_time_s = clock_ahead_s = 0, before_file_stat = nullptr; } } restore;
  const fs::path root = NewRoot("slow-walk");
  const fs::path folder = Unused(root, SlotFolder('1'), 2, 50);
  const auto open_root = [&] { return StateFd(::open(root.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC)); };
  StateSiblings kept(open_root(), "none", logs.Sink(), 0), fresh(open_root(), "none", logs.Sink(), 0);
  directory_time_s = int64_t(::time(nullptr)) + 60;  // not settled, also when this process waits
  before_file_stat = [&] {
    Put(folder / (std::string(64, 'c') + ".state"), kSlotFile);
    clock_ahead_s = 120;
  };
  kept.Scan(true, true);
  assert(!before_file_stat && kept.KeptCounts() == 0);
  assert(kept.Scan(true, true).at(0).bytes == fresh.Scan().at(0).bytes);
  assert(kept.KeptCounts() == 1);  // the directory is settled now
}

// A file whose size could not be read is not in the count of that walk, so the count must not stay.
void UnreadFileKeepsNoCount() {
  const fs::path root = NewRoot("unread-file");
  Unused(root, SlotFolder('1'), 2, 50);
  StateSiblings kept(StateFd(::open(root.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC)), "none", logs.Sink(), 0);
  directory_age_s = 60;
  file_stat_error = EIO;
  const uint64_t part = kept.Scan(true, true).at(0).bytes;
  assert(!file_stat_error && part < UnheldBytes(root) && kept.KeptCounts() == 0);
  assert(kept.Scan(true, true).at(0).bytes == UnheldBytes(root) && kept.KeptCounts() == 1);
  directory_age_s = 0;
}

// Without a clock no directory is settled, also one with a time before 1970 or at the end of the range.
void NoClockKeepsNoCount() {
  struct Restore { ~Restore() { directory_time_s = 0, clock_fails = false; } } restore;
  const fs::path root = NewRoot("no-clock");
  Unused(root, SlotFolder('1'), 2, 50);
  StateSiblings kept(StateFd(::open(root.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC)), "none", logs.Sink(), 0);
  for (const int64_t time : {int64_t(-60), INT64_MIN / 1'000'000'000}) {
    directory_time_s = time;
    clock_fails = true;
    kept.Scan(true, true);
    assert(kept.KeptCounts() == 0);
    clock_fails = false;
    kept.Scan(true, true);
    assert(kept.KeptCounts() == 1);
  }
}

// Engines of many identities start, write and stop at the same time on one root with a small cap. Each start gets its
// folder, each write lands, and a live engine keeps its newest page.
void ConcurrentEngines() {
  const fs::path root = NewRoot("concurrent");
  std::vector<std::thread> engines;
  for (int t = 0; t < 4; ++t)
    engines.emplace_back([&, t] {
      for (int round = 0; round < 60; ++round) {
        const int id = t * 2 + round % 2;
        if (t == 3) {
          Disk disk(SlotOptions(root, char('0' + id), 2 * kSlotFile));
          assert(disk.Enabled());
          Write(disk, round);
          continue;
        }
        const auto store = KvPageSpillStore::Open(KvConfig(root, std::to_string(id), 3 * kKvFile));
        assert(store);
        for (uint32_t i = 0; i < 3; ++i) {
          const uint32_t tag = uint32_t(round * 8) + i;
          assert(Write(*store, tag));
          std::vector<uint8_t> page(kPayload);
          assert(store->TryReloadPage(Key(tag), page.data(), page.size()) && page[7] == uint8_t(tag));
        }
      }
    });
  for (auto& engine : engines) engine.join();
  KvPageSpillStore last(KvConfig(root, "last", 3 * kKvFile));
  assert(UnheldBytes(root) <= 3 * kKvFile);
}

// CRU-M9: StateSiblings must clamp negative st_size to 0 in ScanFolder and UnlinkTierFiles instead of wrapping uint64_t.
void NegativeStSizeClampedToZero() {
  const fs::path root = NewRoot("negative-size");
  const fs::path sibling_rel = KvFolder("neg");
  const fs::path sibling_dir = root / sibling_rel;
  fs::create_directories(sibling_dir);
  fs::permissions(root / "kv_pages_v1", fs::perms::owner_all);
  fs::permissions(sibling_dir, fs::perms::owner_all);
  const fs::path good_file = sibling_dir / "good0001.kvp";
  const fs::path neg_file = sibling_dir / "neg00002.kvp";
  { std::ofstream(good_file, std::ios::binary) << std::string(4096, 'g'); }
  { std::ofstream(neg_file, std::ios::binary) << std::string(4096, 'n'); }
  struct stat st{};
  assert(::lstat(neg_file.c_str(), &st) == 0);
  negative_size_inodes.insert(st.st_ino);

  StateFd root_fd(::open(root.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC));
  assert(root_fd.Valid());
  StateSiblings siblings(std::move(root_fd), KvFolder("own").string(), logs.Sink(), 0);

  // 1. ScanFolder must clamp neg_file's negative st_size to 0 rather than wrapping folder.bytes.
  auto scanned = siblings.Scan();
  assert(scanned.size() == 1 && scanned[0].files == 2 && scanned[0].bytes == 4096);

  // 2. UnlinkTierFiles left_bytes path (read-only dir causes OpenStateLock to fail EACCES -> counts staying files).
  fs::permissions(sibling_dir, fs::perms::owner_read | fs::perms::owner_exec);
  auto blocked = scanned[0];
  assert(siblings.Remove(blocked, "cap"));
  assert(blocked.left_files == 2 && blocked.left_bytes == 4096);

  // 3. UnlinkTierFiles removed_bytes path (writable dir unlinks both files -> clamps neg_file size to 0).
  fs::permissions(sibling_dir, fs::perms::owner_all);
  auto removable = scanned[0];
  assert(siblings.Remove(removable, "cap"));
  assert(removable.removed_files == 2 && removable.removed_bytes == 4096 && removable.gone);

  negative_size_inodes.erase(st.st_ino);
}

// Random starts, writes, stops and restarts of 5 paged and 4 slot-state identities, up to 3 live at once. After each
// step of a live engine: its own bytes plus the bytes of all unheld folders are at or below the cap; the files of the
// other live engines are the same; the folders that left are the ones used longest ago, and no more than needed.
void RandomSequences(uint32_t seed, int steps) {
  std::mt19937 random(seed);
  const auto below = [&](size_t n) { return size_t(random() % n); };
  const fs::path root = NewRoot("random");
  constexpr uint64_t kCap = 5 * kSlotFile + 100;
  struct Engine { std::string folder; int id; std::unique_ptr<KvPageSpillStore> kv; std::unique_ptr<Disk> slots;
                  bool Live() const { return kv || slots; } };
  std::vector<Engine> engines;
  for (int i = 0; i < 5; ++i) engines.push_back({KvFolder(std::to_string(i)).string(), i, {}, {}});
  for (int i = 5; i < 9; ++i) engines.push_back({SlotFolder(char('0' + i)).string(), i, {}, {}});
  Put(root / "write-ledger", 0);
  int serial = 0, removed_total = 0;
  for (int step = 0; step < steps; ++step) {
    Engine& engine = engines[below(engines.size())];
    const bool paged = engine.id < 5;
    const auto live = std::count_if(engines.begin(), engines.end(), [](const Engine& e) { return e.Live(); });
    const auto before = Look(root);
    uint64_t need = 0;
    if (!engine.Live()) {
      if (before.contains(engine.folder) && below(6) == 0) {  // an old folder, or one with a foreign file
        if (below(2)) Age(root / engine.folder, double(1 + below(5000)));
        else Put(root / engine.folder / "notes.txt", 100000);
        continue;
      }
      if (live == 3) continue;
      if (paged) engine.kv = KvPageSpillStore::Open(KvConfig(root, std::to_string(engine.id), kCap));
      else engine.slots = std::make_unique<Disk>(SlotOptions(root, char('0' + engine.id), kCap));
      assert(paged ? engine.kv != nullptr : engine.slots->Enabled());
    } else if (below(4) == 0) {
      engine.kv.reset();
      engine.slots.reset();
      // The bytes of this engine count for the others from now on: when no engine is live, the next start trims.
      continue;
    } else if (paged) {
      need = kKvFile;
      assert(Write(*engine.kv, uint32_t(++serial)) && engine.kv->HasPage(Key(uint32_t(serial))));
    } else {
      need = kSlotFile;
      Write(*engine.slots, ++serial);
    }
    const auto after = Look(root);
    const uint64_t own = after.at(engine.folder).bytes;
    const uint64_t own_before = before.contains(engine.folder) ? before.at(engine.folder).bytes : 0;
    assert(own == (paged ? engine.kv->DiskUsedBytes() : engine.slots->Bytes()));
    assert(own + UnheldBytes(root) <= kCap);
    std::vector<std::pair<int64_t, std::string>> unused;
    for (const auto& [name, seen] : before) {
      if (name == engine.folder) continue;
      if (seen.held) assert(after.contains(name) && after.at(name).held && after.at(name).files == seen.files);
      else if (seen.bytes) unused.emplace_back(seen.used_ns, name);
    }
    std::sort(unused.begin(), unused.end());
    bool kept = false;
    uint64_t last_removed = 0, stay = 0;
    for (const auto& [used, name] : unused) {
      const uint64_t bytes = after.contains(name) ? after.at(name).bytes : 0;
      if (bytes) {
        assert(bytes == before.at(name).bytes);
        kept = true, stay += bytes;
      } else {
        assert(!kept);  // oldest last use first
        last_removed = before.at(name).bytes, ++removed_total;
        // The folder leaves with its last file; a foreign file keeps it, without the lock.
        assert(after.contains(name) == before.at(name).files.contains("notes.txt"));
        assert(!after.contains(name) || after.at(name).files == std::set<std::string>{"notes.txt"});
      }
    }
    if (last_removed) assert(own_before + need + stay + last_removed > kCap);
    assert(fs::exists(root / "write-ledger"));
  }
  assert(removed_total > 0);
  for (auto& engine : engines) engine.kv.reset(), engine.slots.reset();
  { KvPageSpillStore last(KvConfig(root, "0", kCap)); }
  assert(UnheldBytes(root) <= kCap);
}

}  // namespace

// `state_siblings_test NAME`: one test alone (a RED run of a test that stops the process).
int main(int argc, char** argv) {
#define TEST(name) {#name, name}
  const std::pair<const char*, void (*)()> tests[] = {
      TEST(OtherProcessHolds),  // first: it forks, so no other thread may run
      TEST(Issue344), TEST(StartRemovesOldestFirst), TEST(GrowthRemovesOthersBeforeOwnPages),
      TEST(RestartKeepsOwnPages), TEST(LiveFoldersStay), TEST(SameIdentityIsOff), TEST(StoresShareOneCap),
      TEST(AgeRuleLeavesPagedFolders), TEST(ForeignEntriesStay), TEST(UnremovableBytesCount), TEST(StartWaitsForRemoval),
      TEST(UnlinkedLockIsNoHold), TEST(FolderChangesAfterScan), TEST(SizeChangesAfterScan),
      TEST(FullDiskRemovalTakesTheLock), TEST(FullDiskRemovalKeepsHeldFolder), TEST(BusyFolderStillCounts),
      TEST(RemovalWaitsForScans), TEST(EndlessScanStillCounts), TEST(FullDiskCountsOnlyFilesThatStay), TEST(FullDiskStartMakesRoom), TEST(OnlyOwnLockFilesCount), TEST(OwnFolderRules),
      TEST(FolderVanishesAtStart), TEST(SlotStartBesideStuckFiles), TEST(ScanPeriod), TEST(UnchangedFoldersKeepTheirCount), TEST(SlowWalkKeepsNoCount), TEST(UnreadFileKeepsNoCount), TEST(NoClockKeepsNoCount),
      TEST(ConcurrentEngines),
      TEST(NegativeStSizeClampedToZero)};
#undef TEST
  bool found = argc < 2;
  for (const auto& [name, test] : tests)
    if (argc < 2 || !std::strcmp(argv[1], name)) test(), found = true;
  if (!found) return 2;
  if (argc > 1) {
    fs::remove_all(Base());
    std::printf("%s passed\n", argv[1]);
    return 0;
  }
  const char* seeds = std::getenv("STATE_SIBLINGS_SEEDS");
  for (int seed = 1; seed <= (seeds ? std::atoi(seeds) : 4); ++seed) {
    std::printf("random sequence seed=%d\n", seed);
    std::fflush(stdout);
    RandomSequences(uint32_t(seed), 250);
  }
  fs::remove_all(Base());
  std::puts("state_siblings_test passed");
}
