// One disk cap for the whole state folder (engine/runtime/state_siblings.h, issue #344): the paged KV store
// (kv_spill_io.h) and the slot-state store (state_disk.h) count and remove the unused identity folders of both, keep the
// folders of live engines, and never follow a link or remove a foreign file.
#include <cassert>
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
static int Disown(int result, struct stat* info) {
  if (result == 0 && foreign_inodes.contains(info->st_ino)) info->st_uid = ::geteuid() + 1;
  return result;
}
// What another engine does just before the next fstat or flock call of this program (one time).
std::function<void()> before_fstat, before_flock;
extern "C" int fstat(int fd, struct stat* info) noexcept {
  if (before_fstat) std::exchange(before_fstat, nullptr)();
  return Disown(int(::syscall(SYS_fstat, fd, info)), info);
}
extern "C" int flock(int fd, int operation) noexcept {
  if (before_flock) std::exchange(before_flock, nullptr)();
  return int(::syscall(SYS_flock, fd, operation));
}
extern "C" int fstatat(int dir, const char* name, struct stat* info, int flags) noexcept {
  return Disown(int(::syscall(SYS_newfstatat, dir, name, info, flags)), info);
}

#include "../engine/runtime/kv_spill_io.h"
#include "../engine/runtime/state_disk.h"
#include "support/disk_test_dir.h"
#include <chrono>
#include <cstdio>
#include <fstream>
#include <optional>
#include <thread>
#include <fcntl.h>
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
  const auto before = Look(root).at(KvFolder("x").string()).files;
  assert(!KvPageSpillStore::Open(KvConfig(root, "x", kKvFile)));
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
  Put(root / "kv_pages_v1/write-ledger.tmp.3", 5);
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
    for (const char* name : {"write-ledger", "kv_pages_v1/write-ledger", "kv_pages_v1/write-ledger.tmp.3"})
      assert(fs::file_size(root / name) >= 5);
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

int main() {
  OtherProcessHolds();  // first: it forks, so no other thread may run
  Issue344();
  StartRemovesOldestFirst();
  GrowthRemovesOthersBeforeOwnPages();
  RestartKeepsOwnPages();
  LiveFoldersStay();
  SameIdentityIsOff();
  StoresShareOneCap();
  AgeRuleLeavesPagedFolders();
  ForeignEntriesStay();
  UnremovableBytesCount();
  StartWaitsForRemoval();
  UnlinkedLockIsNoHold();
  FolderChangesAfterScan();
  ConcurrentEngines();
  const char* seeds = std::getenv("STATE_SIBLINGS_SEEDS");
  for (int seed = 1; seed <= (seeds ? std::atoi(seeds) : 4); ++seed) {
    std::printf("random sequence seed=%d\n", seed);
    std::fflush(stdout);
    RandomSequences(uint32_t(seed), 250);
  }
  fs::remove_all(Base());
  std::puts("state_siblings_test passed");
}
