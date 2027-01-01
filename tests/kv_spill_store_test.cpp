// The paged KV store (engine/runtime/kv_spill_io.h) beside its worker thread and beside other engines on one state folder:
// a failed reload never removes a page that is good or newer, and the daily write ledger keeps each write of each engine.
// Formal verification #1 found the faults F3 to F6 that these tests reproduce.
#undef _FORTIFY_SOURCE  // this file defines openat and read, which the fortified headers define too
#include <atomic>
#include <cassert>
#include <cerrno>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <new>
#include <string>
#include <string_view>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <unistd.h>

// What the test does at a system call of the store (these definitions come before the C library's). An errno from
// before_openat or before_read replaces the call. The hooks change only while the worker thread waits for a job.
std::function<int(std::string_view name, int flags)> before_openat;
std::function<void(std::string_view name, int flags)> after_openat;
std::function<int()> before_read;
// The bytes that the next read of `bytes` takes (a short read), or a negative errno.
std::function<ssize_t(size_t bytes)> before_read_bytes;
// The bytes that the next write of `bytes` takes (a short write), or a negative errno.
std::function<ssize_t(size_t bytes)> before_write;
std::function<int(int fd)> before_fsync;
std::function<void(std::string_view name)> after_renameat;
extern "C" int openat(int dir, const char* name, int flags, ...) {
  mode_t mode = 0;
  if (flags & O_CREAT) {
    va_list list;
    va_start(list, flags);
    mode = va_arg(list, mode_t);
    va_end(list);
  }
  if (before_openat)
    if (const int fault = before_openat(name, flags)) { errno = fault; return -1; }
  const int result = int(::syscall(SYS_openat, dir, name, flags, mode));
  const int saved = errno;
  if (after_openat) after_openat(name, flags);
  errno = saved;
  return result;
}
extern "C" ssize_t read(int fd, void* data, size_t bytes) {
  if (before_read)
    if (const int fault = before_read()) { errno = fault; return -1; }
  if (before_read_bytes) {
    const ssize_t takes = before_read_bytes(bytes);
    if (takes < 0) { errno = int(-takes); return -1; }
    bytes = size_t(takes);
  }
  return ::syscall(SYS_read, fd, data, bytes);
}
extern "C" int fsync(int fd) {
  if (before_fsync)
    if (const int fault = before_fsync(fd)) { errno = fault; return -1; }
  return int(::syscall(SYS_fsync, fd));
}
extern "C" ssize_t write(int fd, const void* data, size_t bytes) {
  if (before_write) {
    const ssize_t takes = before_write(bytes);
    if (takes < 0) { errno = int(-takes); return -1; }
    bytes = size_t(takes);
  }
  return ::syscall(SYS_write, fd, data, bytes);
}
extern "C" int renameat(int from, const char* old_name, int to, const char* name) noexcept {
  const int result = int(::syscall(SYS_renameat, from, old_name, to, name));
  const int saved = errno;
  if (after_renameat) after_renameat(name);
  errno = saved;
  return result;
}

// ASan-safe std::malloc-forwarding OOM injector (same pattern as snapshot_bytes_test.cpp).
std::atomic<uint64_t> g_worker_oom_epoch{0};
thread_local long allocations_left = -1, allocations_failed = 0;
thread_local bool allocations_one_shot = false;
thread_local size_t large_allocations = 0;
constexpr size_t kLargeCheckpoint = 17u << 20;
// A new block of at least kLargeCheckpoint bytes has this mark in its last byte.
constexpr uint8_t kUntouched = 0xa5;
thread_local const volatile uint8_t* large_block_end = nullptr;
thread_local uint64_t allocations_epoch = 0;
[[gnu::noinline]] void* operator new(size_t bytes) {
  if (bytes >= kLargeCheckpoint) ++large_allocations;
  if (allocations_left >= 0 && allocations_epoch != 0 &&
      allocations_epoch != g_worker_oom_epoch.load(std::memory_order_acquire)) {
    allocations_left = -1;
    allocations_epoch = 0;
  }
  if (allocations_left == 0) {
    if (allocations_one_shot) allocations_left = -1;
    ++allocations_failed;
    throw std::bad_alloc();
  }
  if (allocations_left > 0) --allocations_left;
  if (void* p = std::malloc(bytes ? bytes : 1)) {
    if (bytes >= kLargeCheckpoint) {
      auto* last = static_cast<uint8_t*>(p) + bytes - 1;
      *last = kUntouched;
      large_block_end = last;
    }
    return p;
  }
  throw std::bad_alloc();
}
[[gnu::noinline]] void* operator new(size_t bytes, const std::nothrow_t&) noexcept {
  if (allocations_left >= 0 && allocations_epoch != 0 &&
      allocations_epoch != g_worker_oom_epoch.load(std::memory_order_acquire)) {
    allocations_left = -1;
    allocations_epoch = 0;
  }
  if (allocations_left == 0) {
    if (allocations_one_shot) allocations_left = -1;
    ++allocations_failed;
    return nullptr;
  }
  if (allocations_left > 0) --allocations_left;
  return std::malloc(bytes ? bytes : 1);
}
[[gnu::noinline]] void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, size_t) noexcept { ::operator delete(p); }
void operator delete(void* p, const std::nothrow_t&) noexcept { ::operator delete(p); }

#include "../engine/runtime/kv_spill_policy.h"
#include "support/disk_test_dir.h"
#include "support/memlock.h"
#include <chrono>
#include <filesystem>
#include <fstream>
#include <future>
#include <memory>
#include <random>
#include <set>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

using namespace crucible;
using nemochonk::KvPageSpillStore;
using nemochonk::SpillStoreConfig;
namespace fs = std::filesystem;

namespace {

constexpr uint64_t kPayload = 512;
constexpr uint64_t kFile = 144 + kPayload + 32;  // header, payload, digest

fs::path Base() {
  static const fs::path base = [] {
    ::umask(022);
    return PickDiskTestDir("kv_spill_store_test").path;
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
SpillStoreConfig Config(const fs::path& root, const std::string& id, uint64_t cap_files) {
  SpillStoreConfig config;
  config.state_dir = root.string();
  config.max_disk_bytes = cap_files * kFile;
  config.page_payload_bytes = kPayload;
  config.runtime_identity = KvPageSpillStore::ComputeRuntimeIdentity(id);
  config.log = [](const std::string&) {};
  return config;
}
PageKey Key(uint32_t tag) {
  PageKey key{};
  std::memcpy(key.prefix_block_hash.data(), &tag, sizeof tag);
  return key;
}
std::vector<uint8_t> Payload(uint32_t tag) { return std::vector<uint8_t>(kPayload, uint8_t(tag)); }

// The two file types of the store: a KV page (.kvp) and a checkpoint (.gdp). Both use the same rules.
struct FileType {
  bool gdp;
  const char* Extension() const { return gdp ? ".gdp" : ".kvp"; }
  // True for the open of a reload, false for the staging file of the worker.
  bool Reads(std::string_view name, int flags) const { return name.ends_with(Extension()) && !(flags & O_CREAT); }
  void Enqueue(KvPageSpillStore& store, uint32_t tag, uint64_t day = 0) const {
    if (gdp) store.EnqueueGdpSpill(Key(tag), Payload(tag), SpillTicket{}, day);
    else store.EnqueueSpill(int32_t(tag), Key(tag), Payload(tag), day);
  }
  bool Write(KvPageSpillStore& store, uint32_t tag, uint64_t day = 0) const {
    Enqueue(store, tag, day);
    store.Flush();
    const auto done = store.DrainCompleted();
    return done.size() == 1 && done[0].succeeded;
  }
  // A hit always has the right bytes.
  bool Reload(KvPageSpillStore& store, uint32_t tag) const {
    std::vector<uint8_t> bytes(kPayload);
    const bool hit = gdp ? store.TryReloadGdpCheckpoint(Key(tag), bytes, kPayload)
                         : store.TryReloadPage(Key(tag), bytes.data(), bytes.size());
    assert(!hit || bytes == Payload(tag));
    return hit;
  }
  bool Has(KvPageSpillStore& store, uint32_t tag) const {
    return gdp ? store.HasGdpCheckpoint(Key(tag)) : store.HasPage(Key(tag));
  }
  fs::path Path(const KvPageSpillStore& store, uint32_t tag) const {
    return store.PageDirectory() / (store.PageFileStem(Key(tag)) + Extension());
  }
};
constexpr FileType kPage{false}, kCheckpoint{true};

size_t FilesIn(const fs::path& folder) {
  size_t files = 0;
  for (const auto& item : fs::directory_iterator(folder)) files += item.path().filename() != ".lock";
  return files;
}

// The caller already owns the only descriptor needed for a verified read.
void ReloadAtDescriptorLimit() {
  auto file = std::tmpfile();
  assert(file);
  int fd = ::fileno(file);
  std::vector<uint8_t> payload(16384, 42);
  assert(::write(fd, payload.data(), payload.size()) == ssize_t(payload.size()));
  auto owner = std::make_unique<nemochonk::KvReloadBuffer>();
  {
    nemochonk::KvReloadBuffer::Lease lease(*owner, payload.size());
    if (!lease.ReadFixed(fd)) {
      std::fclose(file);
      return;  // The host denied fixed reads even before lowering the limit.
    }
  }
  rlimit saved{};
  assert(::getrlimit(RLIMIT_NOFILE, &saved) == 0);
  const rlimit none{0, saved.rlim_max};
  assert(::setrlimit(RLIMIT_NOFILE, &none) == 0);
  // A second store cannot create its ring while the process has no spare
  // descriptors. The next lease must retry setup after pressure subsides.
  nemochonk::KvReloadBuffer later;
  {
    nemochonk::KvReloadBuffer::Lease lease(later, payload.size());
    assert(!lease.ReadFixed(fd));
  }
  {
    nemochonk::KvReloadBuffer::Lease lease(*owner, payload.size());
    assert(lease.ReadFixed(fd));
    assert(std::equal(payload.begin(), payload.end(), lease.Bytes().begin()));
  }
  assert(::setrlimit(RLIMIT_NOFILE, &saved) == 0);
  owner.reset();  // Both leases must also work on hosts with only one arena of lock budget.
  nemochonk::KvReloadBuffer::Lease recovered(later, payload.size());
  assert(recovered.ReadFixed(fd));
  assert(::fclose(file) == 0);
}

void LowMemlockReload() {
  if (CanBypassMemlock()) return;
  auto cfg = Config(NewRoot("low-memlock"), "engine", 1024);
  cfg.page_payload_bytes = 16384;
  KvPageSpillStore store(cfg);
  std::vector<uint8_t> payload(cfg.page_payload_bytes, 7), dst(payload.size());
  store.EnqueueSpill(1, Key(1), payload);
  store.Flush();
  rlimit saved{};
  assert(::getrlimit(RLIMIT_MEMLOCK, &saved) == 0);
  const rlimit small{0, saved.rlim_max};
  assert(::setrlimit(RLIMIT_MEMLOCK, &small) == 0);
  assert(store.TryReloadPage(Key(1), dst.data(), dst.size()) && dst == payload);
  assert(::setrlimit(RLIMIT_MEMLOCK, &saved) == 0);
  assert(store.FixedReads() == 0 && store.BufferedReads() == 1);
}

void LargeCheckpointPublishesOnce() {
  KvPageSpillStore store(Config(NewRoot("large-checkpoint"), "engine", 65536));
  std::vector<uint8_t> source(kLargeCheckpoint, 0x3c), dst;
  source.back() = 1;
  store.EnqueueGdpSpill(Key(1), source, {});
  store.Flush();
  // The payload is the first write to the block of the result: nothing clears the block before.
  size_t large_reads = 0;
  before_read_bytes = [&](size_t bytes) -> ssize_t {
    if (bytes != 32) {
      assert(large_block_end && *large_block_end == kUntouched);
      ++large_reads;
    }
    return ssize_t(bytes);
  };
  large_allocations = 0;
  assert(store.TryReloadGdpCheckpoint(Key(1), dst, source.size()) && dst == source);
  before_read_bytes = nullptr;
  assert(large_allocations == 1 && large_reads > 1);
  const auto reload = [&] {
    std::vector<uint8_t> bytes;
    assert(store.TryReloadGdpCheckpoint(Key(1), bytes, source.size()) && bytes == source);
  };
  std::thread other(reload);
  reload();
  other.join();
  const auto path = kCheckpoint.Path(store, 1);
  // Short reads give the same bytes. An error in the middle of the payload keeps the old output and the file.
  before_read_bytes = [](size_t bytes) -> ssize_t { return ssize_t((bytes + 1) / 2); };
  dst.assign(5, 0x33);
  assert(store.TryReloadGdpCheckpoint(Key(1), dst, source.size()) && dst == source);
  int reads = 0;
  before_read_bytes = [&](size_t bytes) -> ssize_t { return ++reads == 3 ? -EIO : ssize_t(bytes); };
  dst.assign(5, 0x33);
  assert(!store.TryReloadGdpCheckpoint(Key(1), dst, source.size()));
  before_read_bytes = nullptr;
  assert(store.HasGdpCheckpoint(Key(1)) && dst == std::vector<uint8_t>(5, 0x33));
  const int fd = ::open(path.c_str(), O_WRONLY | O_CLOEXEC);
  assert(fd >= 0 && ::pwrite(fd, "x", 1, 144) == 1);
  assert(::close(fd) == 0);
  assert(!store.TryReloadGdpCheckpoint(Key(1), dst, source.size()));
  assert(!store.HasGdpCheckpoint(Key(1)) && dst == std::vector<uint8_t>(5, 0x33));
  store.EnqueueGdpSpill(Key(1), source, {});
  store.Flush();
  before_read_bytes = [](size_t bytes) -> ssize_t { return bytes == 32 ? 0 : ssize_t(bytes); };
  assert(!store.TryReloadGdpCheckpoint(Key(1), dst, source.size()));
  before_read_bytes = nullptr;
  assert(!store.HasGdpCheckpoint(Key(1)) && dst == std::vector<uint8_t>(5, 0x33));
}

void LargeReloadRejectsCorruption() {
  auto cfg = Config(NewRoot("fixed"), "engine", 1024);
  cfg.page_payload_bytes = 411904;
  KvPageSpillStore store(cfg);
  std::vector<uint8_t> source(cfg.page_payload_bytes), dst(source.size());
  for (size_t i = 0; i < source.size(); ++i) source[i] = uint8_t(17 * i + (i >> 10));
  store.EnqueueSpill(1, Key(1), source);
  store.Flush();
  assert(store.TryReloadPage(Key(1), dst.data(), dst.size()) && dst == source);
  assert(store.FixedReads() + store.BufferedReads() == 1);
  std::printf("KV: fixed=%llu buffered=%llu\n", static_cast<unsigned long long>(store.FixedReads()),
              static_cast<unsigned long long>(store.BufferedReads()));
  const int fd = ::open(kPage.Path(store, 1).c_str(), O_WRONLY | O_CLOEXEC);
  assert(fd >= 0 && ::pwrite(fd, "x", 1, 144) == 1);
  assert(::close(fd) == 0);
  std::fill(dst.begin(), dst.end(), 0x55);
  assert(!store.TryReloadPage(Key(1), dst.data(), dst.size()));
  assert(dst == std::vector<uint8_t>(source.size(), 0x55));
  assert(!store.HasPage(Key(1)));
}

// F3: the cap evicts the file between the lookup and the open of a reload, and the worker writes it again before the reload
// ends. The reload misses. The new file and its entry stay.
void FailedReloadKeepsNewFile() {
  for (const FileType type : {kPage, kCheckpoint}) {
    KvPageSpillStore store(Config(NewRoot("new-file"), "engine", 1));
    assert(type.Write(store, 1));
    int before = 0, after = 0;
    before_openat = [&](std::string_view name, int flags) {
      if (type.Reads(name, flags) && !before++) assert(type.Write(store, 2) && !type.Has(store, 1));
      return 0;
    };
    after_openat = [&](std::string_view name, int flags) {
      if (type.Reads(name, flags) && !after++) assert(type.Write(store, 1));
    };
    assert(!type.Reload(store, 1));
    before_openat = nullptr;
    after_openat = nullptr;
    assert(before == 1 && after == 1);
    assert(type.Has(store, 1) && fs::exists(type.Path(store, 1)) && store.DiskUsedBytes() == kFile);
    assert(type.Reload(store, 1));
  }
}

// F3, second order: the reload ends while the worker is between the rename and the record of the new file. The store never
// lists a page that has no file.
void ReloadDuringRenameLeavesNoPhantom() {
  for (const FileType type : {kPage, kCheckpoint}) {
    KvPageSpillStore store(Config(NewRoot("phantom"), "engine", 1));
    assert(type.Write(store, 1));
    std::promise<void> renamed, reload_ended;
    int before = 0, after = 0, renames = 0;
    before_openat = [&](std::string_view name, int flags) {
      if (type.Reads(name, flags) && !before++) assert(type.Write(store, 2));
      return 0;
    };
    after_openat = [&](std::string_view name, int flags) {
      if (!type.Reads(name, flags) || after++) return;
      type.Enqueue(store, 1);
      renamed.get_future().wait();
    };
    after_renameat = [&](std::string_view) {
      if (++renames != 2) return;  // the first one is file 2
      renamed.set_value();
      // A store that renames under its lock makes the reload wait for this thread, so the wait here has an end.
      reload_ended.get_future().wait_for(std::chrono::milliseconds(100));
    };
    assert(!type.Reload(store, 1));
    reload_ended.set_value();
    store.Flush();
    before_openat = nullptr;
    after_openat = nullptr;
    after_renameat = nullptr;
    const auto done = store.DrainCompleted();
    assert(done.size() == 1 && done[0].succeeded && renames == 2);
    assert(type.Has(store, 1) && fs::exists(type.Path(store, 1)));
    assert(type.Reload(store, 1));
  }
}

// F6: an error of the system (no free file descriptor, an I/O error) is a miss. The good file stays for the next reload.
void ReadErrorKeepsGoodFile() {
  for (const FileType type : {kPage, kCheckpoint}) {
    KvPageSpillStore store(Config(NewRoot("read-error"), "engine", 2));
    assert(type.Write(store, 1));
    for (const int error : {EMFILE, ENFILE, ENOMEM, EIO, EACCES}) {
      before_openat = [&](std::string_view name, int flags) { return type.Reads(name, flags) ? error : 0; };
      assert(!type.Reload(store, 1));
      before_openat = nullptr;
      assert(type.Has(store, 1) && fs::exists(type.Path(store, 1)) && type.Reload(store, 1));
    }
    before_read = [] { return EIO; };
    assert(!type.Reload(store, 1));
    before_read = nullptr;
    assert(type.Has(store, 1) && fs::exists(type.Path(store, 1)) && type.Reload(store, 1));
  }
}

// A file that is gone, or that has other content than the store wrote, still leaves with its entry.
void WrongFileLeaves() {
  const std::pair<const char*, std::function<void(const fs::path&)>> changes[] = {
      {"gone", [](const fs::path& file) { fs::remove(file); }},
      {"changed byte", [](const fs::path& file) {
         std::fstream io(file, std::ios::binary | std::ios::in | std::ios::out);
         io.seekp(200);
         io.put('\x7f');
       }},
      {"short", [](const fs::path& file) { fs::resize_file(file, kFile - 1); }},
      {"link", [](const fs::path& file) {
         fs::rename(file, Base() / "link-target");
         fs::create_symlink(Base() / "link-target", file);
       }},
  };
  for (const FileType type : {kPage, kCheckpoint}) {
    KvPageSpillStore store(Config(NewRoot("wrong-file"), "engine", 2));
    for (const auto& [name, change] : changes) {
      assert(type.Write(store, 1));
      change(type.Path(store, 1));
      const bool left = !type.Reload(store, 1) && !type.Has(store, 1) &&
                        !fs::exists(fs::symlink_status(type.Path(store, 1))) && store.DiskUsedBytes() == 0;
      if (!left) std::fprintf(stderr, "the file stays: %s\n", name);
      assert(left);
    }
    assert(fs::file_size(Base() / "link-target") == kFile);
    // The file becomes shorter after the size check: the read ends early.
    assert(type.Write(store, 1));
    before_read = [&] { fs::resize_file(type.Path(store, 1), 10); return 0; };
    assert(!type.Reload(store, 1));
    before_read = nullptr;
    assert(!type.Has(store, 1) && FilesIn(store.PageDirectory()) == 0);
  }
}

// Random writes, reloads and read errors, with the worker at a random place in its queue. After each round the entries are
// the files on the disk, and with room for all pages no page that the store wrote is lost.
void RandomReloadsKeepTheBooks(uint32_t seed) {
  constexpr uint32_t kKeys = 4;
  std::mt19937 random(seed);
  const uint64_t cap = seed % 2 ? 1 + random() % (2 * kKeys - 1) : 2 * kKeys;
  KvPageSpillStore store(Config(NewRoot("random"), "engine", cap));
  std::set<std::pair<bool, uint32_t>> written;
  const auto controller = std::this_thread::get_id();
  const auto at_random_place = [&] {
    if (random() % 4 == 0) store.Flush();
    else if (random() % 2) std::this_thread::yield();
  };
  before_openat = [&](std::string_view, int flags) {
    if (std::this_thread::get_id() != controller || (flags & O_CREAT)) return 0;
    at_random_place();
    return random() % 5 == 0 ? EMFILE : 0;
  };
  after_openat = [&](std::string_view, int flags) {
    if (std::this_thread::get_id() == controller && !(flags & O_CREAT)) at_random_place();
  };
  for (int round = 0; round < 40; ++round) {
    for (int step = 0; step < 6; ++step) {
      const FileType type = random() % 2 ? kPage : kCheckpoint;
      const uint32_t tag = random() % kKeys;
      if (random() % 2) type.Enqueue(store, tag), written.emplace(type.gdp, tag);
      else type.Reload(store, tag);
    }
    store.Flush();
    for (const auto& done : store.DrainCompleted()) assert(done.succeeded);
    size_t listed = 0;
    for (const FileType type : {kPage, kCheckpoint})
      for (uint32_t tag = 0; tag < kKeys; ++tag) {
        const bool has = type.Has(store, tag);
        listed += has;
        assert(has == fs::exists(type.Path(store, tag)));
        if (cap == 2 * kKeys) assert(has == written.contains({type.gdp, tag}));
      }
    assert(listed == store.DiskFileCount() && listed == FilesIn(store.PageDirectory()));
    assert(store.DiskUsedBytes() == listed * kFile && listed <= cap);
  }
  before_openat = nullptr;
  after_openat = nullptr;
}

// --- The daily write ledger (kv_pages_v1/write-ledger) ------------------------------------------------------------------

std::string Ledger(const fs::path& root) {
  std::ifstream in(root / "kv_pages_v1/write-ledger");
  std::string line;
  std::getline(in, line);
  return line;
}
std::string Line(uint64_t day, uint64_t pages) { return std::to_string(day) + " " + std::to_string(pages * kPayload); }
void Put(const fs::path& path, const std::string& text) { std::ofstream(path) << text; }
size_t LedgerStaging(const fs::path& root) {
  size_t files = 0;
  for (const auto& item : fs::directory_iterator(root / "kv_pages_v1"))
    files += item.path().filename().string().starts_with("write-ledger.tmp.");
  return files;
}
StateFd TakeLedgerLock(const fs::path& root) {
  StateFd lock(::open((root / "kv_pages_v1/write-ledger.lock").c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0600));
  assert(lock.Valid() && ::flock(lock.Get(), LOCK_EX | LOCK_NB) == 0);
  return lock;
}

// F4: engines of other identities on one state folder write in turn. The ledger holds the sum.
void LedgerAddsAllEngines() {
  const fs::path root = NewRoot("ledger-sum");
  KvPageSpillStore a(Config(root, "a", 10)), b(Config(root, "b", 10));
  assert(a.ReadDailyLedger(1) == 0 && b.ReadDailyLedger(1) == 0);
  for (uint32_t tag = 1; tag <= 3; ++tag) assert(kPage.Write(a, tag, 1));
  assert(kPage.Write(b, 4, 1) && Ledger(root) == Line(1, 4));
  assert(kCheckpoint.Write(a, 5, 1) && Ledger(root) == Line(1, 5));
  KvPageSpillStore c(Config(root, "c", 10));
  assert(c.ReadDailyLedger(1) == 5 * kPayload);
}

// F4 with all engines at the same time.
void LedgerAddsConcurrentEngines() {
  constexpr uint32_t kEngines = 4, kWrites = 50;
  const fs::path root = NewRoot("ledger-concurrent");
  {
    std::vector<std::unique_ptr<KvPageSpillStore>> stores;
    for (uint32_t e = 0; e < kEngines; ++e)
      stores.push_back(std::make_unique<KvPageSpillStore>(Config(root, std::to_string(e), 2 * kWrites)));
    for (uint32_t tag = 0; tag < kWrites; ++tag)
      for (auto& store : stores) kPage.Enqueue(*store, tag, 1);
  }  // a stop writes the whole queue
  assert(Ledger(root) == Line(1, kEngines * kWrites) && LedgerStaging(root) == 0);
}

// F4: two running engines share one daily limit. The completion of each write gives the count of all engines to the guard.
void RunningEnginesShareTheDailyLimit() {
  static constexpr PoolClock kClock{0.0, 20261224, 40.0};
  struct Engine {
    KvPagePool pool;
    KvPageSpillStore store;
    struct Admission {
      KvPagePool& pool;
      void CompleteSpill(int32_t page, bool succeeded, PoolClock) { pool.CompleteSpill(page, succeeded); }
    } admission{pool};
    Engine(const KvPagePoolConfig& config, const fs::path& root, const std::string& id)
        : pool(config), store(Config(root, id, 10)) {
      pool.RestoreDailyWrittenBytes(kClock.day_id, store.ReadDailyLedger(kClock.day_id));
    }
    // One checkpoint write through the guard.
    SpillDecision Write(uint32_t tag) {
      SpillTicket ticket;
      const auto decision = pool.TryReserveAuxiliarySpill(kPayload, kClock, ticket);
      if (decision != SpillDecision::Enqueue) return decision;
      store.EnqueueGdpSpill(Key(tag), Payload(tag), ticket, kClock.day_id);
      store.Flush();
      CompleteSpills(pool, admission, store.DrainCompleted(), kClock);
      return decision;
    }
    uint64_t Pages() const { return pool.GetSpillBudget().DayWrittenBytes() / kPayload; }
  };
  KvPagePoolConfig config;
  config.total_pages = 4;
  config.spill.daily_write_cap_bytes = 4 * kPayload;
  const fs::path root = NewRoot("daily-limit");
  Engine a(config, root, "a"), b(config, root, "b");
  for (uint32_t tag = 1; tag <= 3; ++tag) assert(a.Write(tag) == SpillDecision::Enqueue && a.Pages() == tag);
  assert(b.Pages() == 0 && b.Write(4) == SpillDecision::Enqueue && b.Pages() == 4);
  assert(b.Write(5) == SpillDecision::DropWriteCap && Ledger(root) == Line(kClock.day_id, 4));
}

// Another engine keeps the ledger lock (a stopped process). The write ends, and its bytes go to the ledger with the next
// charge or at the stop of the engine.
void BusyLedgerLockDelaysTheCharge() {
  const fs::path root = NewRoot("ledger-busy");
  auto store = std::make_unique<KvPageSpillStore>(Config(root, "engine", 10));
  assert(kPage.Write(*store, 1, 1) && Ledger(root) == Line(1, 1));
  {
    const StateFd lock = TakeLedgerLock(root);
    assert(kPage.Write(*store, 2, 1) && kPage.Write(*store, 3, 1) && Ledger(root) == Line(1, 1));
    KvPageSpillStore other(Config(root, "other", 10));
    assert(other.ReadDailyLedger(1) == kPayload);  // a start does not wait for ever
  }
  assert(kPage.Write(*store, 4, 1) && Ledger(root) == Line(1, 4));
  {
    const StateFd lock = TakeLedgerLock(root);
    assert(kPage.Write(*store, 5, 1) && Ledger(root) == Line(1, 4));
  }
  store.reset();
  assert(Ledger(root) == Line(1, 5));
}

StateFd LedgerFolder(const fs::path& root) {
  fs::create_directories(root / "kv_pages_v1");
  return StateFd(::open((root / "kv_pages_v1").c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC));
}
void Quiet(const std::string&) {}

// Another engine keeps the ledger lock during a whole stop. The bytes that wait stay on the disk in a parked name, and the
// next engine that has the lock counts them: at its start, at its charge, or at its own stop with no write of its own.
void LedgerStopParksUnderABusyLock() {
  for (const std::string next : {"start", "charge", "stop"}) {
    const fs::path root = NewRoot("ledger-park-" + next);
    const StateFd folder = LedgerFolder(root);
    std::optional<KvWriteLedger> last;
    last.emplace(folder.Get(), Quiet);
    assert(last->Start(1) == 0);
    {
      const StateFd lock = TakeLedgerLock(root);
      for (int engine = 0; engine < 3; ++engine) {  // equal counts give names that differ
        KvWriteLedger ledger(folder.Get(), Quiet);
        assert(ledger.Charge(1, kPayload).day == 0);
      }
      assert(Ledger(root).empty() && LedgerStaging(root) == 3);
    }
    if (next == "start") assert(last->Start(1) == 3 * kPayload && Ledger(root) == Line(1, 3));
    if (next == "charge") assert(last->Charge(1, kPayload).bytes == 4 * kPayload);
    if (next == "stop") last.reset();
    assert(Ledger(root) == Line(1, next == "charge" ? 4 : 3) && LedgerStaging(root) == 0);
  }
}

// The holder of the lock can leave between the last try of a stop and its park. The stop tries the lock once more, so no
// parked name stays when no other engine runs.
void LedgerStopTakesItsParkedBytes() {
  const fs::path root = NewRoot("ledger-park-late");
  const StateFd folder = LedgerFolder(root);
  StateFd lock = TakeLedgerLock(root);
  {
    KvWriteLedger ledger(folder.Get(), Quiet);
    ledger.Charge(1, kPayload);
    before_openat = [&](std::string_view name, int flags) {
      if ((flags & O_CREAT) && name.starts_with("write-ledger.tmp.0")) lock = StateFd();
      return 0;
    };
  }
  before_openat = nullptr;
  assert(!lock.Valid() && Ledger(root) == Line(1, 1) && LedgerStaging(root) == 0);
}

// No memory at any point of a stop: the count is in the file or in a parked name.
void LedgerStopSurvivesOom() {
  long points = 0;
  for (bool failed = true; failed; ++points) {
    const fs::path root = NewRoot("ledger-stop-oom");
    const StateFd folder = LedgerFolder(root);
    {
      std::optional<KvWriteLedger> ledger;
      ledger.emplace(folder.Get(), Quiet);
      {
        const StateFd lock = TakeLedgerLock(root);
        ledger->Charge(1, kPayload);
        KvWriteLedger(folder.Get(), Quiet).Charge(1, kPayload);
      }
      const long before = allocations_failed;
      allocations_one_shot = true;
      allocations_left = points;
      ledger.reset();
      allocations_left = -1;
      allocations_one_shot = false;
      failed = allocations_failed != before;
    }
    assert(KvWriteLedger(folder.Get(), Quiet).Start(1) == 2 * kPayload && LedgerStaging(root) == 0);
  }
  assert(points > 5);
}

// A stop with an I/O error parks its bytes too. A parked name of a day that ended leaves with no count, and one of a later
// day waits for that day. When no name can be made, the log gives the bytes that the count lost.
void LedgerParkedDays() {
  const fs::path root = NewRoot("ledger-park-days");
  const StateFd folder = LedgerFolder(root);
  before_openat = [](std::string_view name, int) { return name == "write-ledger" ? EMFILE : 0; };
  for (const uint64_t day : {uint64_t(1), uint64_t(2), uint64_t(3)}) KvWriteLedger(folder.Get(), Quiet).Charge(day, day * kPayload);
  before_openat = nullptr;
  assert(LedgerStaging(root) == 3);
  assert(KvWriteLedger(folder.Get(), Quiet).Start(2) == 2 * kPayload);
  assert(Ledger(root) == Line(2, 2) && LedgerStaging(root) == 1);
  assert(KvWriteLedger(folder.Get(), Quiet).Start(3) == 3 * kPayload && LedgerStaging(root) == 0);

  std::vector<std::string> lines;
  {
    KvWriteLedger ledger(folder.Get(), [&](const std::string& line) { lines.push_back(line); });
    before_openat = [](std::string_view name, int) { return name.starts_with("write-ledger") ? ENOSPC : 0; };
    ledger.Charge(3, kPayload);
  }
  before_openat = nullptr;
  assert(lines.size() == 2 && lines[1] == "kv-pool: write-ledger errno=28 (the stop lost the count of " +
                                              std::to_string(kPayload) + " bytes)");
  assert(Ledger(root) == Line(3, 3) && LedgerStaging(root) == 0);

  // A stop after midnight, when another engine counts the new day: the bytes and the parked name of the old day leave.
  {
    KvWriteLedger late(folder.Get(), Quiet);
    assert(late.Start(3) == 3 * kPayload);
    assert(KvWriteLedger(folder.Get(), Quiet).Charge(4, kPayload).bytes == kPayload);
    const StateFd lock = TakeLedgerLock(root);
    KvWriteLedger(folder.Get(), Quiet).Charge(3, kPayload);
    late.Charge(3, kPayload);
    assert(LedgerStaging(root) == 1);
  }
  assert(Ledger(root) == Line(4, 1) && LedgerStaging(root) == 0);
}

// Day 0 is no day: a charge of it counts for no day, and a stop writes no line and parks no name for it. A name with day 0
// that is there already leaves with no count.
void LedgerIgnoresDayZero() {
  for (const bool started : {false, true}) {
    for (const bool busy : {false, true}) {
      const fs::path root = NewRoot("ledger-day-zero");
      const StateFd folder = LedgerFolder(root);
      {
        const StateFd lock = busy ? TakeLedgerLock(root) : StateFd();
        KvWriteLedger ledger(folder.Get(), Quiet);
        if (started) assert(ledger.Start(1) == 0);
        assert(ledger.Charge(0, kPayload).day == 0);
      }
      assert(Ledger(root).empty() && LedgerStaging(root) == 0);
    }
  }
  const fs::path root = NewRoot("ledger-park-zero");
  const StateFd folder = LedgerFolder(root);
  const std::string name = "write-ledger.tmp.0" + std::string(20, '0') + "00000000000000004096" + "0";
  assert(StateFd(::openat(folder.Get(), name.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0600)).Valid() && LedgerStaging(root) == 1);
  { KvWriteLedger(folder.Get(), Quiet).Charge(0, kPayload); }
  assert(Ledger(root).empty());
  KvWriteLedger ledger(folder.Get(), Quiet);
  assert(ledger.Charge(1, kPayload).bytes == kPayload);
  assert(Ledger(root) == Line(1, 1) && LedgerStaging(root) == 0);
}

// A log that throws while bytes wait does not end the process at the stop, and the bytes are parked.
void LedgerStopSurvivesTheLog() {
  const fs::path root = NewRoot("ledger-stop-log");
  fs::create_directories(root / "kv_pages_v1");
  const StateFd folder(::open((root / "kv_pages_v1").c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC));
  const StateFd lock = TakeLedgerLock(root);
  int lines = 0;
  {
    KvWriteLedger ledger(folder.Get(), [&](const std::string&) { ++lines; throw std::runtime_error("log"); });
    bool threw = false;
    try { ledger.Charge(1, kPayload); } catch (const std::runtime_error&) { threw = true; }
    assert(threw && lines == 1);
  }
  assert(lines == 1 && Ledger(root).empty() && LedgerStaging(root) == 1);
  {
    KvWriteLedger ledger(folder.Get(), [&](const std::string&) { ++lines; throw std::runtime_error("log"); });
    before_openat = [](std::string_view name, int) { return name.starts_with("write-ledger") ? ENOSPC : 0; };
    try { ledger.Charge(1, kPayload); } catch (const std::runtime_error&) {}
  }
  before_openat = nullptr;
  assert(lines == 3);
}

// A ledger that cannot be read keeps its number: the charge waits and does not write a smaller one.
void LedgerReadErrorKeepsTheCount() {
  const fs::path root = NewRoot("ledger-read-error");
  KvPageSpillStore a(Config(root, "a", 10)), b(Config(root, "b", 10));
  assert(kPage.Write(a, 1, 1) && kPage.Write(a, 2, 1));
  before_openat = [](std::string_view name, int) { return name == "write-ledger" ? EMFILE : 0; };
  assert(kPage.Write(b, 3, 1));
  before_openat = nullptr;
  assert(Ledger(root) == Line(1, 2));
  assert(kPage.Write(b, 4, 1) && Ledger(root) == Line(1, 4));
}

// Security review L-4: a signal (EINTR) or a short write does not end the write of the ledger line. A write that takes
// nothing, or fails, keeps the old line.
void LedgerWriteFinishes() {
  const fs::path root = NewRoot("ledger-short-write");
  StateFd folder;
  {
    KvPageSpillStore store(Config(root, "a", 10));
    folder = StateFd(::open((root / "kv_pages_v1").c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC));
  }
  assert(folder.Valid());
  KvWriteLedger ledger(folder.Get(), [](const std::string&) {});
  assert(ledger.Start(1) == 0);
  size_t calls = 0;
  before_write = [&](size_t bytes) -> ssize_t {
    ++calls;
    return calls == 1 || calls == 3 ? -EINTR : ssize_t(std::min<size_t>(bytes, 2));  // two bytes at a time
  };
  ledger.Charge(1, 3 * kPayload);
  before_write = nullptr;
  assert(calls > 3 && Ledger(root) == Line(1, 3) && LedgerStaging(root) == 0);
  for (const ssize_t result : {ssize_t(0), ssize_t(-EIO)}) {
    before_write = [&](size_t) { return result; };
    ledger.Charge(1, kPayload);
    before_write = nullptr;
    assert(Ledger(root) == Line(1, 3) && LedgerStaging(root) == 0);
  }
  ledger.Charge(1, kPayload);  // the pages that a failed charge left wait for this one
  assert(Ledger(root) == Line(1, 6));
}

// CRU-M8: KvWriteLedger::Read loops across EINTR and short reads to EOF, rejects truncated lines without a
// trailing newline or trailing garbage, and Write fsyncs the staging file before renameat and the parent dir after.
void LedgerPartialReadTruncatedAndFsync() {
  const fs::path root = NewRoot("ledger-m8-durability");
  StateFd folder;
  {
    KvPageSpillStore store(Config(root, "a", 10));
    folder = StateFd(::open((root / "kv_pages_v1").c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC));
  }
  assert(folder.Valid());
  KvWriteLedger ledger(folder.Get(), [](const std::string&) {});

  // 1. Short reads + EINTR loop to EOF.
  Put(root / "kv_pages_v1/write-ledger", "20261229 4096\n");
  size_t read_calls = 0;
  before_read_bytes = [&](size_t bytes) -> ssize_t {
    ++read_calls;
    if (read_calls == 1 || read_calls == 3) return -EINTR;
    return ssize_t(std::min<size_t>(bytes, 2));
  };
  const uint64_t read_val = ledger.Start(20261229);
  before_read_bytes = nullptr;
  assert(read_calls > 4 && read_val == 4096);

  // 2. Truncated line without trailing newline and malformed/extra-token lines must be rejected.
  for (const char* bad : {"20261229 4096", "20261229 4096 extra\n", "20261229 4096\n20261229 9999\n",
                          "-1 4096\n", "20261229 -4096\n", "20261229  4096\n", " 20261229 4096\n"}) {
    Put(root / "kv_pages_v1/write-ledger", bad);
    assert(ledger.Start(20261229) == 0);
  }

  // 3. Write must fsync the temp fd before renameat and fsync folder_ after renameat.
  Put(root / "kv_pages_v1/write-ledger", "20261229 0\n");
  std::vector<std::string> events;
  before_fsync = [&](int fd) {
    events.push_back(fd == folder.Get() ? "fsync_dir" : "fsync_file");
    return 0;
  };
  after_renameat = [&](std::string_view name) {
    if (name == "write-ledger") events.push_back("rename");
  };
  const KvDayWrites charged = ledger.Charge(20261229, kPayload);
  before_fsync = nullptr;
  after_renameat = nullptr;
  assert(charged.day == 20261229 && charged.bytes == kPayload);
  assert((events == std::vector<std::string>{"fsync_file", "rename", "fsync_dir"}));

  // 4. An EIO from temp-file fsync aborts renameat, removes the staging file, keeps old ledger, and retries later.
  bool renamed_on_eio = false;
  before_fsync = [&](int fd) { return fd == folder.Get() ? 0 : EIO; };
  after_renameat = [&](std::string_view name) {
    if (name == "write-ledger") renamed_on_eio = true;
  };
  const KvDayWrites failed = ledger.Charge(20261229, kPayload);
  before_fsync = nullptr;
  after_renameat = nullptr;
  assert(failed.day == 0 && !renamed_on_eio && Ledger(root) == Line(20261229, 1) && LedgerStaging(root) == 0);

  const KvDayWrites retried = ledger.Charge(20261229, kPayload);
  assert(retried.day == 20261229 && retried.bytes == 3 * kPayload && Ledger(root) == Line(20261229, 3));
}

// Midnight: an engine that already writes on the new day keeps its count when a late write of the old day ends.
void LedgerFollowsTheNewestDay() {
  const fs::path root = NewRoot("ledger-day");
  KvPageSpillStore a(Config(root, "a", 10)), b(Config(root, "b", 10));
  assert(a.ReadDailyLedger(20261223) == 0 && b.ReadDailyLedger(20261223) == 0);
  assert(kPage.Write(a, 1, 20261223) && kPage.Write(b, 2, 20261223) && Ledger(root) == Line(20261223, 2));
  assert(kPage.Write(a, 3, 20261224) && Ledger(root) == Line(20261224, 1));
  assert(kPage.Write(b, 4, 20261223) && Ledger(root) == Line(20261224, 1));
  assert(kPage.Write(b, 5, 20261224) && Ledger(root) == Line(20261224, 2));
  // A line from a clock that was ahead does not stop the count of today.
  Put(root / "kv_pages_v1/write-ledger", Line(20991231, 7) + "\n");
  KvPageSpillStore c(Config(root, "c", 10));
  assert(c.ReadDailyLedger(20261224) == 0);
  assert(kPage.Write(c, 6, 20261224) && Ledger(root) == Line(20261224, 1));
}

// F5: a kill between the open and the rename leaves a staging file. The next start removes it, and a charge never fails
// because of one. Only the staging files of the ledger leave.
void LedgerStagingNeverStays() {
  const fs::path root = NewRoot("ledger-staging");
  { KvPageSpillStore first(Config(root, "engine", 10)); }
  const fs::path folder = root / "kv_pages_v1";
  const auto kill_leaves = [&] { for (const char* n : {"1", "2", "77"}) Put(folder / ("write-ledger.tmp." + std::string(n)), "1 9"); };
  kill_leaves();
  Put(folder / "write-ledger.tmp.notes", "x");
  {
    KvPageSpillStore store(Config(root, "engine", 10));
    assert(store.ReadDailyLedger(1) == 0);
    assert(LedgerStaging(root) == 1 && fs::exists(folder / "write-ledger.tmp.notes"));
  }
  kill_leaves();
  KvPageSpillStore store(Config(root, "engine", 10));
  assert(kPage.Write(store, 1, 1) && Ledger(root) == Line(1, 1) && LedgerStaging(root) == 1);
}

// XCONST-010: when mem_info_gtt_total > 0 is readable and mem_info_gtt_used is missing or unreadable,
// ProbeDrm must fail GTT closed (gtt_used = gtt_total) instead of skipping the card to nullopt.
void ProbeDrmFailsClosedWhenGttUsedIsUnreadable() {
  using nemochonk::GpuMemHasRoomForSegment;
  using nemochonk::HostPressureReader;
  using nemochonk::HostPressureSample;
  const fs::path drm = NewRoot("drm-fail-closed");
  assert(!HostPressureReader::ProbeDrm(drm).has_value());
  fs::create_directories(drm / "card0/device");
  fs::create_directories(drm / "card1/device");
  constexpr uint64_t kLargeGtt = 100ULL << 30;
  constexpr uint64_t kSmallGtt = 1ULL << 30;
  Put(drm / "card0/device/mem_info_gtt_total", std::to_string(kLargeGtt) + "\n");
  Put(drm / "card1/device/mem_info_gtt_total", std::to_string(kSmallGtt) + "\n");
  Put(drm / "card1/device/mem_info_gtt_used", "0\n");

  // Missing gtt_used on the largest-GTT card must fail closed instead of falling back to card1 or nullopt.
  const auto missing = HostPressureReader::ProbeDrm(drm);
  assert(missing.has_value());
  assert(missing->gtt_total == kLargeGtt && missing->gtt_used == kLargeGtt);
  HostPressureSample sample;
  sample.gpu = missing;
  assert(!GpuMemHasRoomForSegment(sample, 0, 1ULL << 30, 0));

  // Unparseable gtt_used must also fail closed.
  Put(drm / "card0/device/mem_info_gtt_used", "corrupt\n");
  const auto corrupt = HostPressureReader::ProbeDrm(drm);
  assert(corrupt.has_value());
  assert(corrupt->gtt_total == kLargeGtt && corrupt->gtt_used == kLargeGtt);
  sample.gpu = corrupt;
  assert(!GpuMemHasRoomForSegment(sample, 0, 1ULL << 30, 0));

  // Readable VRAM counters still apply while GTT remains closed.
  Put(drm / "card0/device/mem_info_vram_total", std::to_string(16ULL << 30) + "\n");
  Put(drm / "card0/device/mem_info_vram_used", std::to_string(4ULL << 30) + "\n");
  const auto with_vram = HostPressureReader::ProbeDrm(drm);
  assert(with_vram.has_value());
  assert(with_vram->gtt_total == kLargeGtt && with_vram->gtt_used == kLargeGtt);
  assert(with_vram->vram_total == (16ULL << 30) && with_vram->vram_used == (4ULL << 30));
  sample.gpu = with_vram;
  assert(GpuMemHasRoomForSegment(sample, 0, 4ULL << 30, 4ULL << 30));
  assert(!GpuMemHasRoomForSegment(sample, 0, 10ULL << 30, 4ULL << 30));
}

// SEC-14: KvPageSpillStore enforces CheckStateRoot before OpenPrivateDirectory, re-checks after open,
// pins fd inode to canonical path, and throws std::runtime_error on every refusal.
void Sec14RootGuardRejectsUnsafeRoots() {
  struct HomeGuard {
    std::string saved;
    bool had = false;
    HomeGuard() {
      if (const char* h = std::getenv("HOME")) { had = true; saved = h; }
    }
    ~HomeGuard() {
      if (had) ::setenv("HOME", saved.c_str(), 1);
      else ::unsetenv("HOME");
    }
  } home_guard;

  auto mode_of = [](const fs::path& p) {
    struct stat st{};
    assert(::lstat(p.c_str(), &st) == 0);
    return st.st_mode & 0777;
  };
  auto expect_runtime_error = [](SpillStoreConfig cfg) {
    bool caught = false;
    try {
      KvPageSpillStore store(std::move(cfg));
    } catch (const std::runtime_error&) {
      caught = true;
    }
    assert(caught);
  };

  const fs::path fake_home = Base() / "sec14-home";
  fs::remove_all(fake_home);
  fs::create_directories(fake_home);
  fs::permissions(fake_home, fs::perms::owner_all | fs::perms::group_read | fs::perms::group_exec);
  ::setenv("HOME", fake_home.c_str(), 1);
  expect_runtime_error(Config(fake_home, "home-root", 4));
  assert(mode_of(fake_home) == 0750 && fs::is_empty(fake_home));

  const fs::path foreign_root = Base() / "sec14-foreign";
  fs::remove_all(foreign_root);
  fs::create_directories(foreign_root);
  fs::permissions(foreign_root, fs::perms::owner_all | fs::perms::group_read | fs::perms::group_exec);
  Put(foreign_root / "notes.txt", "keep");
  expect_runtime_error(Config(foreign_root, "foreign-root", 4));
  assert(mode_of(foreign_root) == 0750);

  const fs::path target = Base() / "sec14-target";
  const fs::path leaf_link = Base() / "sec14-leaf-link";
  fs::remove_all(target);
  fs::remove(leaf_link);
  fs::create_directories(target);
  fs::permissions(target, fs::perms::owner_all | fs::perms::group_read | fs::perms::group_exec);
  fs::create_symlink(target, leaf_link);
  expect_runtime_error(Config(leaf_link, "link-leaf", 4));
  assert(mode_of(target) == 0750 && fs::is_empty(target));

  const fs::path elsewhere = Base() / "sec14-elsewhere";
  const fs::path race_parent = Base() / "sec14-race-parent";
  fs::remove_all(elsewhere);
  fs::remove_all(race_parent);
  fs::create_directories(elsewhere);
  fs::permissions(elsewhere, fs::perms::owner_all | fs::perms::group_read | fs::perms::group_exec);
  auto race_cfg = Config(race_parent / "states", "race-parent", 4);
  race_cfg.after_root_check = [&] { fs::create_symlink(elsewhere, race_parent); };
  expect_runtime_error(std::move(race_cfg));
  assert(mode_of(elsewhere) == 0750 && fs::is_empty(elsewhere));

  const fs::path real_parent = Base() / "sec14-real-parent";
  const fs::path parent_link = Base() / "sec14-parent-link";
  fs::remove_all(real_parent);
  fs::remove(parent_link);
  fs::create_directories(real_parent);
  fs::permissions(real_parent, fs::perms::owner_all);
  fs::create_symlink(real_parent, parent_link);
  KvPageSpillStore canonical_store(Config(parent_link / "states", "parent-link", 4));
  assert(canonical_store.Enabled());
  assert(canonical_store.PageDirectory().parent_path().parent_path() == fs::canonical(real_parent) / "states");
}

// RSC-06: FIFOs in page dir, DRM sysfs, and hwmon sysfs never hang ScanExistingFiles, TryReloadPage, or probes.
void Rsc06FifoDoesNotHangSpillStore() {
  struct AlarmGuard {
    explicit AlarmGuard(unsigned sec) { ::alarm(sec); }
    ~AlarmGuard() { ::alarm(0); }
  } guard(5);

  const fs::path scan_root = NewRoot("rsc06-scan");
  fs::path page_dir;
  {
    KvPageSpillStore init(Config(scan_root, "scan", 4));
    page_dir = init.PageDirectory();
  }
  assert(::mkfifo((page_dir / (std::string(64, 'a') + ".kvp")).c_str(), 0600) == 0);
  assert(::mkfifo((page_dir / (std::string(64, 'b') + ".gdp")).c_str(), 0600) == 0);
  {
    KvPageSpillStore reopened(Config(scan_root, "scan", 4));
    assert(reopened.Enabled() && reopened.DiskFileCount() == 0);
  }

  const fs::path reload_root = NewRoot("rsc06-reload");
  {
    KvPageSpillStore store(Config(reload_root, "reload", 4));
    assert(kPage.Write(store, 1));
    const fs::path page_path = kPage.Path(store, 1);
    fs::remove(page_path);
    assert(::mkfifo(page_path.c_str(), 0600) == 0);
    assert(!kPage.Reload(store, 1));
    assert(!kPage.Has(store, 1) && !fs::exists(fs::symlink_status(page_path)));
  }

  const fs::path drm = NewRoot("rsc06-drm");
  fs::create_directories(drm / "card0/device");
  assert(::mkfifo((drm / "card0/device/mem_info_gtt_total").c_str(), 0600) == 0);
  assert(!nemochonk::HostPressureReader::ProbeDrm(drm).has_value());

  const fs::path hwmon = NewRoot("rsc06-hwmon");
  fs::create_directories(hwmon / "hwmon0");
  assert(::mkfifo((hwmon / "hwmon0/name").c_str(), 0600) == 0);
  assert(nemochonk::NvmeThermalReader::ProbeSysfs(hwmon) == 40.0);
}

// Threads read the files of a large store at start. The index is the one of a serial walk: the unprotected files leave
// first, in the order of the walk, and each file keeps its own flags and size.
void StartScanKeepsTheWalkOrder() {
  const fs::path root = NewRoot("scan-order");
  constexpr uint32_t kFiles = 300, kLeave = 50;
  fs::path folder;
  {
    KvPageSpillStore store(Config(root, "scan", 1000));
    for (uint32_t tag = 1; tag <= kFiles; ++tag) (tag % 10 ? kPage : kCheckpoint).Enqueue(store, tag);
    store.Flush();
    assert(store.DiskFileCount() == kFiles);
    folder = store.PageDirectory();
  }
  std::mt19937 rng(11);
  std::set<std::string> kept_first;
  uint64_t bytes = 0, page_bytes = 0, pages = 0, protected_bytes = 0;
  for (const auto& item : fs::directory_iterator(folder)) {
    const std::string name = item.path().filename();
    if (name == ".lock") continue;
    if (rng() % 3 == 0) {  // the protected flag of the header
      std::fstream file(item.path(), std::ios::in | std::ios::out | std::ios::binary);
      file.seekp(12);
      file.put(1);
      kept_first.insert(name);
    }
    if (rng() % 7 == 0) std::ofstream(item.path(), std::ios::app | std::ios::binary) << "tail";
  }
  std::ofstream(folder / "x.kvp.tmp.3") << "partial";
  std::ofstream(folder / "notes.txt") << "not a page";
  std::vector<std::pair<std::string, uint64_t>> probation;
  for (const auto& item : fs::directory_iterator(folder)) {
    const std::string name = item.path().filename();
    if (!name.ends_with(".kvp") && !name.ends_with(".gdp")) continue;
    const uint64_t size = fs::file_size(item.path());
    bytes += size;
    if (name.ends_with(".kvp")) page_bytes += size, ++pages;
    if (kept_first.contains(name)) protected_bytes += size;
    else probation.push_back({name, size});
  }
  {
    KvPageSpillStore store(Config(root, "scan", 1000));
    assert(store.DiskFileCount() == kFiles && store.DiskUsedBytes() == bytes && store.SpilledPagesOnDisk() == pages);
    assert(store.SpilledBytesOnDisk() == page_bytes && store.ProtectedBytesOnDisk() == protected_bytes);
    assert(!fs::exists(folder / "x.kvp.tmp.3") && fs::exists(folder / "notes.txt"));
  }
  uint64_t cap = bytes;
  for (uint32_t i = 0; i < kLeave; ++i) cap -= probation[i].second;
  auto config = Config(root, "scan", 1);
  config.max_disk_bytes = cap;
  KvPageSpillStore store(config);
  assert(store.DiskFileCount() == kFiles - kLeave && store.DiskUsedBytes() == cap);
  for (uint32_t i = 0; i < probation.size(); ++i) assert(fs::exists(folder / probation[i].first) == (i >= kLeave));
  for (const auto& name : kept_first) assert(fs::exists(folder / name));
}

// RSC-08: GpuMemHasRoomForSegment saturates capacity, used, and pool growth delta without wraparound.
void Rsc08GpuMemHasRoomSaturatesOverflow() {
  using nemochonk::GpuMemCounters;
  using nemochonk::GpuMemHasRoomForSegment;
  using nemochonk::HostPressureSample;

  HostPressureSample ps;
  GpuMemCounters g;
  g.gtt_total = 100ULL << 30;
  g.vram_total = 16ULL << 30;
  g.gtt_used = UINT64_MAX;
  g.vram_used = 1;
  ps.gpu = g;
  assert(!GpuMemHasRoomForSegment(ps, 0, 1024, 0));

  g.gtt_used = UINT64_MAX - 10;
  g.vram_used = 0;
  g.pool_bytes_at_sample = 0;
  ps.gpu = g;
  assert(!GpuMemHasRoomForSegment(ps, 100, 1024, 0));

  g.gtt_total = UINT64_MAX;
  g.vram_total = 100;
  g.gtt_used = 0;
  g.vram_used = 0;
  ps.gpu = g;
  assert(GpuMemHasRoomForSegment(ps, 0, 1024, 1024));
}

size_t TmpFilesIn(const fs::path& folder) {
  size_t count = 0;
  for (const auto& item : fs::directory_iterator(folder))
    count += item.path().filename().string().find(".tmp.") != std::string::npos;
  return count;
}

// PR-T1a: TouchDiskEntry and DemoteProtectedToCapLocked use allocation-free std::list::splice so OOM
// cannot leave a dangling list iterator in disk_map_ (ASan heap-use-after-free).
void TouchAndDemoteSurviveOomWithoutUaf() {
  const auto main_tid = std::this_thread::get_id();
  for (long k = 0; k <= 16; ++k) {
    KvPageSpillStore store(Config(NewRoot("oom-touch-demote"), "engine", 4));  // ProtectedCapBytes = 2 * kFile
    for (uint32_t tag : {1u, 2u, 3u}) assert(kPage.Write(store, tag));
    assert(store.DiskFileCount() == 3 && store.DiskUsedBytes() == 3 * kFile && store.ProtectedBytesOnDisk() == 0);
    bool arm = false;
    after_openat = [&](std::string_view name, int flags) {
      if (arm && std::this_thread::get_id() == main_tid && kPage.Reads(name, flags)) {
        allocations_one_shot = false;
        allocations_left = k;
      }
    };
    for (uint32_t tag : {1u, 2u, 3u}) {
      std::vector<uint8_t> buf(kPayload);
      allocations_failed = 0;
      arm = true;
      try {
        (void)store.TryReloadPage(Key(tag), buf.data(), buf.size());
      } catch (const std::bad_alloc&) {
      }
      arm = false;
      allocations_left = -1;
      assert(store.DiskFileCount() == 3 && store.DiskUsedBytes() == 3 * kFile);
      assert(store.ProtectedBytesOnDisk() <= 2 * kFile);
      // Reloading every file dereferences disk_map_ iterators and catches any dangling list node under ASan.
      for (uint32_t check : {1u, 2u, 3u}) {
        assert(kPage.Has(store, check) && kPage.Reload(store, check));
      }
    }
    after_openat = nullptr;
  }
  // Confirm zero heap allocations happen during promotion and demotion when k == 0.
  KvPageSpillStore store(Config(NewRoot("oom-touch-zero"), "engine", 4));
  for (uint32_t tag : {1u, 2u, 3u}) assert(kPage.Write(store, tag));
  bool arm = false;
  after_openat = [&](std::string_view name, int flags) {
    if (arm && std::this_thread::get_id() == main_tid && kPage.Reads(name, flags)) {
      allocations_one_shot = false;
      allocations_left = 0;
    }
  };
  for (uint32_t tag : {1u, 2u, 3u}) {
    std::vector<uint8_t> buf(kPayload);
    allocations_failed = 0;
    arm = true;
    const bool hit = store.TryReloadPage(Key(tag), buf.data(), buf.size());
    arm = false;
    allocations_left = -1;
    assert(hit && buf == Payload(tag) && allocations_failed == 0);
  }
  after_openat = nullptr;
  assert(store.DiskFileCount() == 3 && store.DiskUsedBytes() == 3 * kFile && store.ProtectedBytesOnDisk() == 2 * kFile);
}

// PR-T1a: WriteVerifiedFile pre-allocates list/map nodes and reserves disk_map_ buckets BEFORE renameat
// so OOM unlinks .tmp. before publishing and RecordDiskEntryLocked never throws after renameat.
void WriteVerifiedFilePreallocatesBeforeRename() {
  const auto main_tid = std::this_thread::get_id();
  const auto check_books = [](KvPageSpillStore& store, uint32_t max_tag, size_t cap) {
    assert(TmpFilesIn(store.PageDirectory()) == 0);
    size_t listed = 0;
    for (uint32_t tag = 1; tag <= max_tag; ++tag) {
      const bool has = kPage.Has(store, tag);
      assert(has == fs::exists(kPage.Path(store, tag)));
      if (has) {
        ++listed;
        assert(kPage.Reload(store, tag));
      }
    }
    assert(listed == store.DiskFileCount() && listed == FilesIn(store.PageDirectory()));
    assert(store.DiskUsedBytes() == listed * kFile && listed <= cap);
  };

  for (const bool overwrite : {false, true}) {
    for (long k = 0; k <= 12; ++k) {
      KvPageSpillStore store(Config(NewRoot("oom-write-cap2"), "engine", 2));
      assert(kPage.Write(store, 1) && kPage.Write(store, 2));
      const uint64_t epoch = g_worker_oom_epoch.fetch_add(1, std::memory_order_acq_rel) + 1;
      before_openat = [&](std::string_view name, int) {
        if (std::this_thread::get_id() != main_tid && name.find(".tmp.") != std::string_view::npos) {
          allocations_epoch = epoch;
          allocations_one_shot = true;
          allocations_left = k;
        }
        return 0;
      };
      const uint32_t target = overwrite ? 1u : 3u;
      kPage.Enqueue(store, target);
      store.Flush();
      (void)store.DrainCompleted();
      g_worker_oom_epoch.fetch_add(1, std::memory_order_acq_rel);
      before_openat = nullptr;
      check_books(store, 3, 2);
      assert(kPage.Write(store, target));
      check_books(store, 3, 2);
    }
  }

  // Trigger disk_map_.reserve bucket allocation OOM right before renameat (0->1 and geometric growth boundaries).
  for (const uint32_t prefill : {0u, 1u, 2u, 5u, 11u, 12u, 13u}) {
    KvPageSpillStore store(Config(NewRoot("oom-write-grow"), "engine", 20));
    for (uint32_t tag = 1; tag <= prefill; ++tag) assert(kPage.Write(store, tag));
    const uint64_t epoch = g_worker_oom_epoch.fetch_add(1, std::memory_order_acq_rel) + 1;
    before_openat = [&](std::string_view name, int) {
      if (std::this_thread::get_id() != main_tid && name.find(".tmp.") != std::string_view::npos) {
        allocations_epoch = epoch;
        allocations_one_shot = true;
        allocations_left = 0;
      }
      return 0;
    };
    kPage.Enqueue(store, prefill + 1);
    store.Flush();
    (void)store.DrainCompleted();
    g_worker_oom_epoch.fetch_add(1, std::memory_order_acq_rel);
    before_openat = nullptr;
    check_books(store, prefill + 1, 20);
    assert(kPage.Write(store, prefill + 1));
    check_books(store, prefill + 1, 20);
  }

  // PR-T1a R1 M-1: after shrinking disk_map_ below existing bucket capacity, writing new entries must not
  // shrink-rehash or allocate under disk_mu_ (even under OOM).
  {
    KvPageSpillStore store(Config(NewRoot("oom-no-shrink-rehash"), "engine", 30));
    for (uint32_t tag = 1; tag <= 20; ++tag) assert(kPage.Write(store, tag));
    assert(store.DiskFileCount() == 20);
    // Remove 15 files on disk and reload them so disk_map_ shrinks from 20 to 5 while keeping >= 23 buckets.
    for (uint32_t tag = 1; tag <= 15; ++tag) {
      fs::remove(kPage.Path(store, tag));
      assert(!kPage.Reload(store, tag));
    }
    assert(store.DiskFileCount() == 5);
    for (uint32_t tag = 21; tag <= 25; ++tag) {
      const uint64_t epoch = g_worker_oom_epoch.fetch_add(1, std::memory_order_acq_rel) + 1;
      before_openat = [&](std::string_view name, int) {
        if (std::this_thread::get_id() != main_tid && name.find(".tmp.") != std::string_view::npos) {
          allocations_epoch = epoch;
          allocations_one_shot = true;
          allocations_left = 0;
        }
        return 0;
      };
      const bool ok = kPage.Write(store, tag);
      g_worker_oom_epoch.fetch_add(1, std::memory_order_acq_rel);
      before_openat = nullptr;
      assert(ok);
    }
    check_books(store, 25, 30);
  }

  // Explicit post-renameat zero-allocation check: RecordDiskEntryLocked must not allocate after renameat.
  {
    KvPageSpillStore store(Config(NewRoot("oom-post-rename"), "engine", 2));
    assert(kPage.Write(store, 1) && kPage.Write(store, 2));
    const uint64_t epoch = g_worker_oom_epoch.fetch_add(1, std::memory_order_acq_rel) + 1;
    after_renameat = [&](std::string_view) {
      if (std::this_thread::get_id() != main_tid) {
        allocations_epoch = epoch;
        allocations_one_shot = true;
        allocations_left = 0;
      }
    };
    const bool ok = kPage.Write(store, 3);
    g_worker_oom_epoch.fetch_add(1, std::memory_order_acq_rel);
    after_renameat = nullptr;
    assert(ok);
    check_books(store, 3, 2);
  }
}

// A full disk fails each page, so a run of failed writes gives one line, with the reason of its first failure. A good write
// ends the run. The store keeps the count and the newest reason.
void FailedWritesLogOncePerRun() {
  auto config = Config(NewRoot("write-failures"), "engine", 20);
  std::vector<std::string> lines;  // the worker adds a line before Flush() returns
  config.log = [&](const std::string& line) { lines.push_back(line); };
  KvPageSpillStore store(std::move(config));
  const fs::path folder = store.PageDirectory();
  assert(store.WriteFailures().count == 0 && store.WriteFailures().last_error.empty());

  uint32_t tag = 0;
  uint64_t failures = 0;
  const auto fails = [&](FileType type, const std::string& reason) {
    assert(!type.Write(store, ++tag) && !type.Has(store, tag));
    const auto status = store.WriteFailures();
    assert(status.count == ++failures && status.last_error == reason);
    assert(TmpFilesIn(folder) == 0);
  };
  const auto run_ends = [&](const std::string& reason) {
    assert(lines == std::vector<std::string>{"kv-pool: spill write failed reason=" + reason});
    assert(kPage.Write(store, ++tag) && kPage.Reload(store, tag) && lines.size() == 1);
    assert(store.WriteFailures().count == failures && !store.WriteFailures().last_error.empty());
    lines.clear();
  };

  const std::pair<ssize_t, std::string> writes[] = {
      {-EIO, "io errno=5"}, {-ENOSPC, "full"}, {-EDQUOT, "full"}, {0, "full"}};
  for (const auto& [result, reason] : writes) {
    before_write = [&](size_t) { return result; };
    for (const FileType type : {kPage, kCheckpoint}) fails(type, reason);
    before_write = nullptr;
    run_ends(reason);
  }

  before_openat = [](std::string_view name, int) { return name.find(".tmp.") != name.npos ? EACCES : 0; };
  fails(kPage, "io errno=13");
  before_openat = nullptr;
  before_write = [](size_t) { return -EIO; };
  fails(kPage, "io errno=5");  // another reason in the same run
  before_write = nullptr;
  run_ends("io errno=13");

  const fs::path in_the_way = kPage.Path(store, tag + 1);
  fs::create_directory(in_the_way);
  fails(kPage, "io errno=21");  // the rename
  fs::remove(in_the_way);
  run_ends("io errno=21");

  before_openat = [](std::string_view, int) -> int { throw std::bad_alloc(); };
  fails(kPage, "memory");
  before_openat = nullptr;
  run_ends("memory");

  before_openat = [](std::string_view, int) -> int { throw std::runtime_error("open"); };
  fails(kPage, "fault");
  before_openat = nullptr;
  run_ends("fault");

  store.EnqueueSpill(0, Key(++tag), std::vector<uint8_t>(20 * kFile));
  store.Flush();
  const auto done = store.DrainCompleted();
  assert(done.size() == 1 && !done[0].succeeded && store.WriteFailures().count == ++failures);
  run_ends("budget");
  assert(store.WriteFailures().last_error == "budget");
}

// The file is in place before the store counts it, so a fault in the count (no memory, or a log that throws) leaves a good
// write. The bytes wait for the next charge. A log that throws on a failed write does not stop the worker.
void GoodWriteSurvivesItsCount() {
  const fs::path root = NewRoot("write-count-fault");
  auto config = Config(root, "engine", 10);
  std::atomic<bool> refuse{false};
  config.log = [&](const std::string&) { if (refuse) throw std::runtime_error("log"); };
  KvPageSpillStore store(std::move(config));
  refuse = true;
  before_openat = [](std::string_view name, int) { return name == "write-ledger" ? EMFILE : 0; };
  for (const FileType type : {kPage, kCheckpoint}) assert(type.Write(store, 1, 1) && type.Reload(store, 1));
  before_openat = nullptr;
  assert(Ledger(root).empty());
  assert(kPage.Write(store, 2, 1) && Ledger(root) == Line(1, 3));

  for (long after = 0; after <= 8; ++after) {
    const uint64_t epoch = g_worker_oom_epoch.fetch_add(1, std::memory_order_acq_rel) + 1;
    after_renameat = [&](std::string_view name) {
      if (!name.ends_with(kPage.Extension())) return;
      allocations_epoch = epoch;
      allocations_one_shot = true;
      allocations_left = after;
    };
    const bool ok = kPage.Write(store, 3, 1);
    g_worker_oom_epoch.fetch_add(1, std::memory_order_acq_rel);
    after_renameat = nullptr;
    assert(ok && kPage.Reload(store, 3));
  }
  assert(kPage.Write(store, 4, 1) && Ledger(root) == Line(1, 13));

  before_write = [](size_t) { return -EIO; };
  assert(!kPage.Write(store, 5, 1) && !kPage.Write(store, 6, 1));
  before_write = nullptr;
  assert(kPage.Write(store, 5, 1) && Ledger(root) == Line(1, 14));
}

}  // namespace

// kv_spill_store_test NAME: one test alone.
int main(int argc, char** argv) {
#define TEST(name) {#name, name}
  const std::pair<const char*, std::function<void()>> tests[] = {
      TEST(LargeCheckpointPublishesOnce), TEST(ReloadAtDescriptorLimit), TEST(LargeReloadRejectsCorruption),
      TEST(LowMemlockReload), TEST(FailedReloadKeepsNewFile), TEST(ReloadDuringRenameLeavesNoPhantom), TEST(ReadErrorKeepsGoodFile),
      TEST(WrongFileLeaves), {"RandomReloadsKeepTheBooks", [] { for (uint32_t s = 1; s <= 12; ++s) RandomReloadsKeepTheBooks(s); }},
      TEST(LedgerAddsAllEngines), TEST(LedgerAddsConcurrentEngines), TEST(RunningEnginesShareTheDailyLimit), TEST(BusyLedgerLockDelaysTheCharge),
      TEST(LedgerStopParksUnderABusyLock), TEST(LedgerStopTakesItsParkedBytes), TEST(LedgerStopSurvivesOom), TEST(LedgerParkedDays), TEST(LedgerIgnoresDayZero),
      TEST(LedgerReadErrorKeepsTheCount), TEST(LedgerWriteFinishes), TEST(LedgerPartialReadTruncatedAndFsync), TEST(LedgerFollowsTheNewestDay), TEST(LedgerStagingNeverStays),
      TEST(LedgerStopSurvivesTheLog), TEST(ProbeDrmFailsClosedWhenGttUsedIsUnreadable),
      TEST(Sec14RootGuardRejectsUnsafeRoots), TEST(Rsc06FifoDoesNotHangSpillStore),
      TEST(StartScanKeepsTheWalkOrder),
      TEST(Rsc08GpuMemHasRoomSaturatesOverflow), TEST(TouchAndDemoteSurviveOomWithoutUaf),
      TEST(WriteVerifiedFilePreallocatesBeforeRename), TEST(FailedWritesLogOncePerRun), TEST(GoodWriteSurvivesItsCount)};
#undef TEST
  bool found = false;
  for (const auto& [name, test] : tests) {
    if (argc > 1 && std::strcmp(argv[1], name)) continue;
    test();
    found = true;
  }
  fs::remove_all(Base());
  if (!found) return 2;
  std::puts("kv_spill_store_test passed");
}
