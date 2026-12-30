// The read-ahead of a paged KV restore (engine/runtime/kv_read_ahead.h, KvPageSpillStore::PageReload). A restore with
// threads must leave the bytes, the disk index and the counters that one TryReloadPage per page leaves.
#include <cstdlib>
#include <new>

// The allocations of this thread that still succeed (-1: all).
thread_local long allocations_left = -1;
[[gnu::noinline]] void* operator new(size_t bytes) {
  if (allocations_left == 0) throw std::bad_alloc();
  if (allocations_left > 0) --allocations_left;
  if (void* p = std::malloc(bytes ? bytes : 1)) return p;
  throw std::bad_alloc();
}
[[gnu::noinline]] void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, size_t) noexcept { ::operator delete(p); }

#include "../engine/runtime/kv_spill_policy.h"
#include "support/disk_test_dir.h"

#include <atomic>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <limits>
#include <memory>
#include <optional>
#include <random>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

using namespace crucible;
using nemochonk::KvPageSpillStore;
using nemochonk::KvReadAhead;
using nemochonk::SpillStoreConfig;
namespace fs = std::filesystem;

namespace {

constexpr size_t kPayload = 20480;  // larger than a sector, so a reload tries the direct read
constexpr uint64_t kFile = 144 + kPayload + 32;

const fs::path& Base() {
  static const fs::path base = [] {
    ::umask(022);
    return PickDiskTestDir("kv_read_ahead_test").path;
  }();
  return base;
}

std::unique_ptr<KvPageSpillStore> NewStore(const std::string& name, uint64_t cap_files, uint64_t payload = kPayload) {
  const fs::path root = Base() / name;
  fs::remove_all(root);
  fs::create_directories(root);
  fs::permissions(root, fs::perms::owner_all);
  SpillStoreConfig config;
  config.state_dir = root.string();
  config.max_disk_bytes = cap_files * kFile;
  config.page_payload_bytes = payload;
  config.runtime_identity = KvPageSpillStore::ComputeRuntimeIdentity("engine");
  config.log = [](const std::string&) {};
  return std::make_unique<KvPageSpillStore>(config);
}

PageKey Key(uint32_t tag) {
  PageKey key{};
  std::memcpy(key.prefix_block_hash.data(), &tag, sizeof tag);
  return key;
}

std::vector<uint8_t> Payload(uint32_t tag) {
  std::vector<uint8_t> bytes(kPayload);
  for (size_t i = 0; i < bytes.size(); ++i) bytes[i] = uint8_t(tag * 31 + i * 7 + (i >> 8));
  return bytes;
}

void Write(KvPageSpillStore& store, uint32_t tag) {
  store.EnqueueSpill(int32_t(tag), Key(tag), Payload(tag));
  store.Flush();
  store.DrainCompleted();
}

fs::path PathOf(const KvPageSpillStore& store, uint32_t tag) {
  return store.PageDirectory() / (store.PageFileStem(Key(tag)) + ".kvp");
}

void LimitsBoundThreadsAndMemory() {
  for (const size_t count : {0u, 1u, 2u, 3u, 9u, 4096u}) {
    for (const size_t bytes : {size_t(0), size_t(512), size_t(411904), size_t(2) << 20, size_t(64) << 20}) {
      for (const size_t cpus : {0u, 1u, 4u, 32u}) {
        const auto limits = KvReadAhead::LimitsFor(count, bytes, cpus);
        if (count < 2 || !bytes) {
          assert(!limits.threads && !limits.window);
          continue;
        }
        assert(limits.threads >= 1 && limits.threads <= KvReadAhead::kMaxThreads && limits.threads < limits.window);
        assert(limits.window <= count && (limits.window == 2 || limits.window * bytes <= KvReadAhead::kWindowBytes));
      }
    }
  }
}

// Each item comes once, in order, with its own bytes. An item that fails or throws on a thread is null. No thread reads
// past the window, also when the consumer stops early.
void ItemsComeInOrder(uint32_t seed) {
  std::mt19937 random(seed);
  const size_t count = 1 + random() % 60, bytes = 1 + random() % 64;
  const KvReadAhead::Limits limits{random() % 6, random() % 9};
  const size_t stop = random() % 3 ? count : random() % (count + 1);
  std::vector<int> outcome(count);
  for (int& way : outcome) way = random() % 8 < 6 ? 0 : 1 + int(random() % 2);
  std::vector<std::atomic<int>> reads(count);
  std::atomic<size_t> taken{0};
  {
    KvReadAhead ahead(count, bytes, limits, [&](size_t item, std::span<uint8_t> out) {
      assert(out.size() == bytes && item < taken.load() + limits.window);
      ++reads[item];
      if (item % 5 == seed % 5) std::this_thread::yield();
      if (outcome[item] == 1) return false;
      if (outcome[item] == 2) throw std::runtime_error("read");
      std::memset(out.data(), int(item & 0xff), bytes);
      return true;
    });
    for (size_t item = 0; item < stop; ++item) {
      taken.store(item);
      const uint8_t* data = ahead.Next();
      if (data) {
        assert(outcome[item] == 0);
        std::this_thread::yield();  // no thread may write this slot before the next call
        for (size_t i = 0; i < bytes; ++i) assert(data[i] == uint8_t(item));
      }
    }
    if (stop == count) assert(!ahead.Next());
  }
  for (const auto& read : reads) assert(read.load() <= 1);
}

// A page that is absent, short, changed or of another key.
void Damage(const KvPageSpillStore& store, uint32_t tag, uint32_t way) {
  const fs::path path = PathOf(store, tag);
  if (way == 0) {
    fs::remove(path);
  } else if (way == 1) {
    fs::resize_file(path, kFile / 2);
  } else {
    const int fd = ::open(path.c_str(), O_WRONLY | O_CLOEXEC);
    const uint8_t wrong = uint8_t(~Payload(tag)[4096]);
    assert(fd >= 0 && ::pwrite(fd, way == 2 ? &wrong : reinterpret_cast<const uint8_t*>("X"), 1,
                               way == 2 ? 144 + 4096 : 48) == 1);
    ::close(fd);
  }
}

struct Books {
  std::vector<bool> pages, files;
  uint64_t used, protected_bytes, spilled, reloaded;
  bool operator==(const Books&) const = default;
};
Books BooksOf(KvPageSpillStore& store, uint32_t tags) {
  Books books{{}, {}, store.DiskUsedBytes(), store.ProtectedBytesOnDisk(), store.SpilledPagesOnDisk(),
              store.PagesReloadedTotal()};
  for (uint32_t tag = 0; tag < tags; ++tag) {
    books.pages.push_back(store.HasPage(Key(tag)));
    books.files.push_back(fs::exists(PathOf(store, tag)));
  }
  return books;
}

// Two equal stores: one restores page by page, the other with PageReload. Later writes evict in LRU order, so equal books
// after each write mean an equal order.
void RestoreEqualsSerialReloads(uint32_t seed) {
  std::mt19937 random(seed);
  constexpr uint32_t kTags = 24, kMore = 24;
  const uint64_t cap = 16 + random() % 12;
  auto serial = NewStore("serial", cap), ahead = NewStore("ahead", cap);
  for (uint32_t tag = 0; tag < kTags; ++tag) {
    if (random() % 16 == 0) continue;
    Write(*serial, tag);
    Write(*ahead, tag);
  }
  for (int round = 0; round < 3; ++round) {
    if (random() % 2) {
      const uint32_t tag = random() % kTags, way = random() % 4;
      if (serial->HasPage(Key(tag)) && fs::exists(PathOf(*serial, tag))) {
        Damage(*serial, tag, way);
        Damage(*ahead, tag, way);
      }
    }
    const uint32_t first = random() % kTags, count = 1 + random() % (kTags - first);
    const uint32_t stop = random() % 3 ? count : random() % (count + 1);
    const bool through_miss = random() % 2;  // the callers stop at a miss, but the order must hold in any case
    std::vector<PageKey> keys;
    for (uint32_t i = 0; i < count; ++i) keys.push_back(Key(first + i));
    {
      KvPageSpillStore::PageReload reload(*ahead, keys, kPayload);
      std::vector<uint8_t> bytes(kPayload);
      for (uint32_t i = 0; i < stop; ++i) {
        const bool hit = serial->TryReloadPage(keys[i], bytes.data(), bytes.size());
        const uint8_t* payload = reload.Next();
        assert(hit == (payload != nullptr));
        if (hit) assert(bytes == Payload(first + i) && !std::memcmp(payload, bytes.data(), kPayload));
        if (!hit && !through_miss) break;
      }
      if (stop == count && through_miss) assert(!reload.Next());
    }
    assert(BooksOf(*serial, kTags + kMore) == BooksOf(*ahead, kTags + kMore));
  }
  for (uint32_t tag = kTags; tag < kTags + kMore; ++tag) {
    Write(*serial, tag);
    Write(*ahead, tag);
    assert(BooksOf(*serial, kTags + kMore) == BooksOf(*ahead, kTags + kMore));
  }
}

// No memory at any point of the start: the constructor throws before a thread runs, or the threads that started and the
// consumer do the work.
void StartNeedsNoMemory() {
  size_t refused = 0, fewer = 0;
  for (long after = 0;; ++after) {
    KvReadAhead::ReadItem read = [](size_t item, std::span<uint8_t> out) {
      std::memset(out.data(), int(item), out.size());
      return true;
    };
    std::optional<KvReadAhead> ahead;
    allocations_left = after;
    try {
      ahead.emplace(20, 4096, KvReadAhead::Limits{8, 16}, std::move(read));
    } catch (const std::bad_alloc&) {
      ++refused;
    }
    allocations_left = -1;
    if (!ahead) continue;
    const size_t threads = ahead->ThreadsForTest();
    for (size_t item = 0; item < 20; ++item) {
      const uint8_t* data = ahead->Next();
      assert(!data || (data[0] == item && data[4095] == item));
    }
    if (threads == 8) break;
    ++fewer;
  }
  assert(refused && fewer);
}

// The cap evicts pages that the threads can have read already. They are a miss, as they are for one reload per page. The
// check holds for each order of the threads; the rounds make the early read likely.
void EvictedPageIsAMiss() {
  for (int round = 0; round < 20; ++round) {
    auto store = NewStore("evicted", 4);
    std::vector<PageKey> keys;
    for (uint32_t tag = 0; tag < 4; ++tag) Write(*store, tag), keys.push_back(Key(tag));
    KvPageSpillStore::PageReload reload(*store, keys, kPayload);
    assert(reload.Next());
    Write(*store, 100);
    Write(*store, 101);
    assert(!store->HasPage(Key(1)));
    for (uint32_t tag = 1; tag < 4; ++tag) assert((reload.Next() != nullptr) == store->HasPage(Key(tag)));
  }
}

void WrongPageSizeIsAMiss() {
  auto store = NewStore("size", 8);
  Write(*store, 1);
  Write(*store, 2);
  const std::vector<PageKey> keys{Key(1), Key(2)};
  KvPageSpillStore::PageReload reload(*store, keys, kPayload / 2);
  assert(!reload.Next() && !reload.Next() && !reload.Next());
  assert(store->PagesReloadedTotal() == 0 && store->HasPage(Key(1)));
}

// A page size that no file of the store can have (another size than the store, or more than the 32-bit size field of a
// file) is a miss that costs no memory and starts no thread.
void UnusablePageSizeAllocatesNothing() {
  constexpr uint64_t kTooLarge = uint64_t(std::numeric_limits<uint32_t>::max()) + 1;
  const std::vector<PageKey> keys{Key(1), Key(2), Key(3)};
  for (const auto& [store_bytes, page_bytes] : {std::pair<uint64_t, uint64_t>{kPayload, kPayload / 2},
                                                {kPayload, kTooLarge}, {kTooLarge, kTooLarge}}) {
    auto store = NewStore("unusable", 8, store_bytes);
    bool allocated = false;
    allocations_left = 0;
    try {
      KvPageSpillStore::PageReload reload(*store, keys, page_bytes);
      for (size_t i = 0; i <= keys.size(); ++i) assert(!reload.Next());
    } catch (const std::bad_alloc&) {
      allocated = true;
    }
    allocations_left = -1;
    assert(!allocated);
  }
}

// The writer replaces and evicts pages while restores run. A page that comes back always has the right bytes, and the
// index still lists exactly the files on disk.
void RestoreBesideTheWriter() {
  constexpr uint32_t kTags = 40;
  auto store = NewStore("writer", 28);
  for (uint32_t tag = 0; tag < 24; ++tag) Write(*store, tag);
  std::atomic<bool> stop{false};
  std::thread writer([&] {
    std::mt19937 random(7);
    while (!stop.load()) {
      const uint32_t tag = random() % kTags;
      store->EnqueueSpill(int32_t(tag), Key(tag), Payload(tag));
      if (random() % 4 == 0) store->Flush();
      store->DrainCompleted();
    }
  });
  std::mt19937 random(11);
  size_t hits = 0;
  for (int round = 0; round < 60; ++round) {
    const uint32_t first = random() % 8, count = 2 + random() % (kTags - 10);
    std::vector<PageKey> keys;
    for (uint32_t i = 0; i < count; ++i) keys.push_back(Key(first + i));
    KvPageSpillStore::PageReload reload(*store, keys, kPayload);
    for (uint32_t i = 0; i < count; ++i) {
      const uint8_t* payload = reload.Next();
      if (!payload) continue;
      const auto expected = Payload(first + i);
      assert(!std::memcmp(payload, expected.data(), kPayload));
      ++hits;
    }
  }
  stop = true;
  writer.join();
  store->Flush();
  assert(hits && store->PagesReloadedTotal() == hits);
  size_t listed = 0;
  for (uint32_t tag = 0; tag < kTags; ++tag) {
    assert(store->HasPage(Key(tag)) == fs::exists(PathOf(*store, tag)));
    listed += store->HasPage(Key(tag));
  }
  assert(listed == store->DiskFileCount() && store->DiskUsedBytes() == listed * kFile && listed <= 28);
}

}  // namespace

int main() {
  LimitsBoundThreadsAndMemory();
  for (uint32_t seed = 1; seed <= 400; ++seed) ItemsComeInOrder(seed);
  for (uint32_t seed = 1; seed <= 40; ++seed) RestoreEqualsSerialReloads(seed);
  StartNeedsNoMemory();
  EvictedPageIsAMiss();
  WrongPageSizeIsAMiss();
  UnusablePageSizeAllocatesNothing();
  RestoreBesideTheWriter();
  fs::remove_all(Base());
  std::puts("kv_read_ahead_test passed");
}
