// The paged KV store (engine/runtime/kv_spill_io.h) beside its worker thread:
// a failed reload never removes a page that is good or newer.
// Formal verification #1 found the faults F3 and F6 that these tests reproduce.
#undef _FORTIFY_SOURCE  // this file defines openat and read, which the fortified headers define too
#include <cassert>
#include <cerrno>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <string>
#include <string_view>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/syscall.h>
#include <unistd.h>

// What the test does at a system call of the store (these definitions come before the C library's). An errno from
// before_openat or before_read replaces the call. The hooks change only while the worker thread waits for a job.
std::function<int(std::string_view name, int flags)> before_openat;
std::function<void(std::string_view name, int flags)> after_openat;
std::function<int()> before_read;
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
  return ::syscall(SYS_read, fd, data, bytes);
}
extern "C" int renameat(int from, const char* old_name, int to, const char* name) noexcept {
  const int result = int(::syscall(SYS_renameat, from, old_name, to, name));
  const int saved = errno;
  if (after_renameat) after_renameat(name);
  errno = saved;
  return result;
}

#include "../engine/runtime/kv_spill_policy.h"
#include "support/disk_test_dir.h"
#include <chrono>
#include <filesystem>
#include <fstream>
#include <future>
#include <memory>
#include <random>
#include <set>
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

}  // namespace

// kv_spill_store_test NAME: one test alone.
int main(int argc, char** argv) {
#define TEST(name) {#name, name}
  const std::pair<const char*, std::function<void()>> tests[] = {
      TEST(FailedReloadKeepsNewFile), TEST(ReloadDuringRenameLeavesNoPhantom), TEST(ReadErrorKeepsGoodFile),
      TEST(WrongFileLeaves), {"RandomReloadsKeepTheBooks", [] { for (uint32_t s = 1; s <= 12; ++s) RandomReloadsKeepTheBooks(s); }}};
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
