// Runtime routed-expert store for DeepSeek-V4.1-Flash.
//
// The checkpoint's routed experts stay in an O_DIRECT-friendly sidecar on NVMe. A bounded UMA
// arena holds a byte-addressed layered LRU cache of complete expert records (tiles already in Crucible
// layout + F16 scales). Before each MoE sublayer the caller copies the router ids to host, this
// store makes the selected experts resident, points one device descriptor table at their cache
// slots, and the existing kernels run unchanged.
#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <functional>
#include <limits>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "../../exl3/host_exl3.h"
#include "../../gfx1151/fixed_read.h"
#include "../../gfx1151/registered_arena.h"
#include "../../runtime/fatal.h"
#include "../../runtime/sha256.h"
#include "arena_plan.h"
#include "device_layout.h"

// Same contract as engine/gfx1151/common.h. Repeated here so this pure-host header can be
// included directly in a unit test without pulling in the gfx1151 device intrinsics.
#ifndef HIP_OK
#define HIP_OK(x)                                                                         \
  do {                                                                                    \
    hipError_t e_ = (x);                                                                  \
    if (e_ != hipSuccess) crucible::HipFailed(hipGetErrorString(e_), __FILE__, __LINE__, #x); \
  } while (0)
#endif
#ifndef HIP_OK_CLEANUP
#define HIP_OK_CLEANUP(x)                                                                             \
  do {                                                                                                \
    hipError_t e_ = (x);                                                                              \
    if (e_ != hipSuccess) crucible::HipCleanupFailed(hipGetErrorString(e_), __FILE__, __LINE__, #x); \
  } while (0)
#endif

namespace crucible::deepseekv41 {

struct Dsv41ExpertStreamSettings {
  bool enabled = false;
  size_t cache_bytes = 0;
  std::string store_dir;
  std::string checkpoint_dir;
  bool trace = false;
  // Optional internal hint from the parent Rust server after it verified the source-weight
  // fingerprint. Empty means this store computes the fingerprint itself.
  std::string expected_fingerprint;
};

inline bool Dsv41IsEngramSidecarName(const std::string& name) {
  static const std::string kSuffix = ".safetensors";
  if (name.size() <= kSuffix.size() ||
      name.compare(name.size() - kSuffix.size(), kSuffix.size(), kSuffix) != 0) {
    return false;
  }
  const std::string stem = name.substr(0, name.size() - kSuffix.size());
  if (stem == "ngram_embedding") return true;
  const std::string sharded = "ngram_embedding-";
  if (stem.size() > sharded.size() && stem.compare(0, sharded.size(), sharded) == 0) return true;
  const std::string engram = "engram-";
  return stem.size() > engram.size() && stem.compare(0, engram.size(), engram) == 0;
}

// "-" for a missing file. Every other error throws: a fingerprint must not match because a file could not be read.
inline std::string Dsv41FileSha256(const std::string& path) {
  const auto fail = [&](const std::string& why) {
    throw std::runtime_error("deepseek_v41 expert_store: cannot read " + st::BaseName(path) + ": " + why);
  };
  // A Hugging Face snapshot links its files to ../../blobs, so the open follows symlinks.
  const detail::ScopedFd file(::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK));
  if (file.fd < 0 && errno == ENOENT) return "-";
  if (file.fd < 0) fail(std::system_category().message(errno));
  struct stat sb{};
  if (::fstat(file.fd, &sb) != 0) fail(std::system_category().message(errno));
  if (!S_ISREG(sb.st_mode) || sb.st_size < 0) fail("not a regular file");
  crucible::Sha256 hash;
  std::vector<uint8_t> storage(std::min<uint64_t>(std::max<uint64_t>(static_cast<uint64_t>(sb.st_size), 1), 1u << 20));
  uint8_t* const buf = storage.data();
  const uint64_t size = static_cast<uint64_t>(sb.st_size);
  for (uint64_t off = 0; off < size;) {
    const ssize_t got = ::pread(file.fd, buf, std::min<uint64_t>(storage.size(), size - off), static_cast<off_t>(off));
    if (got < 0 && errno == EINTR) continue;
    if (got < 0) fail(std::system_category().message(errno));
    if (got == 0) fail("the file became shorter during the read");
    hash.Update(buf, static_cast<size_t>(got));
    // Source shards are read only to bind the sidecar fingerprint; do not leave their pages in
    // the page cache on memory-tight UMA machines.
    (void)::posix_fadvise(file.fd, static_cast<off_t>(off), got, POSIX_FADV_DONTNEED);
    off += static_cast<uint64_t>(got);
  }
  return hash.HexDigest();
}

// Direct source weight files, in the order of the fingerprint. The builder skips the same names.
inline std::vector<std::string> Dsv41SourceWeightNames(const std::string& dir_path) {
  struct CloseDir {
    void operator()(DIR* d) const noexcept { ::closedir(d); }
  };
  const auto fail = [&](const std::string& why) { throw std::runtime_error("deepseek_v41 expert_store: " + why); };
  const std::unique_ptr<DIR, CloseDir> dir(::opendir(dir_path.c_str()));
  if (!dir) fail("cannot list the checkpoint directory: " + std::system_category().message(errno));
  std::vector<std::string> names;
  for (;;) {
    errno = 0;
    const dirent* ent = ::readdir(dir.get());
    if (!ent && errno != 0) fail("cannot list the checkpoint directory: " + std::system_category().message(errno));
    if (!ent) break;
    const std::string name = ent->d_name;
    if (name[0] == '.' || !name.ends_with(".safetensors") || Dsv41IsEngramSidecarName(name)) continue;
    struct stat sb{};
    if (::fstatat(::dirfd(dir.get()), name.c_str(), &sb, 0) != 0) {
      if (errno == ENOENT) continue;  // a dangling link
      fail("cannot read " + name + ": " + std::system_category().message(errno));
    }
    if (S_ISDIR(sb.st_mode)) continue;
    if (!S_ISREG(sb.st_mode)) fail("source weight is not a regular file: " + name);
    names.push_back(name);
  }
  std::sort(names.begin(), names.end());
  return names;
}

// The digest of each file, hashed on up to 8 threads. The checkpoint shards are independent files of several GiB, and one
// core hashes slower than an NVMe drive reads. The first error in the order of `paths` is the one that a loop over the
// files would throw: the threads take the files in order, and a file that is taken always runs to its end.
inline std::vector<std::string> Dsv41FileSha256All(const std::vector<std::string>& paths) {
  constexpr size_t kThreads = 8;
  std::vector<std::string> digests(paths.size());
  std::vector<std::exception_ptr> errors(paths.size());
  std::atomic<size_t> next{0};
  std::atomic<bool> failed{false};
  const auto run = [&]() noexcept {
    while (!failed.load(std::memory_order_relaxed)) {
      const size_t i = next.fetch_add(1, std::memory_order_relaxed);
      if (i >= paths.size()) return;
      try {
        digests[i] = Dsv41FileSha256(paths[i]);
        if (digests[i] == "-") failed.store(true, std::memory_order_relaxed);  // the caller refuses a missing shard
      } catch (...) {
        errors[i] = std::current_exception();
        failed.store(true, std::memory_order_relaxed);
      }
    }
  };
  {
    std::vector<std::jthread> pool;
    const size_t helpers = std::min(kThreads, paths.size());
    try {
      pool.reserve(helpers);
      while (pool.size() + 1 < helpers) pool.emplace_back(run);
    } catch (const std::exception&) {
      // Without more threads, this thread hashes the rest.
    }
    run();
  }
  for (size_t i = 0; i < paths.size(); ++i) {
    if (errors[i]) std::rethrow_exception(errors[i]);
    if (digests[i] == "-") break;  // the files after it can be without a digest
  }
  return digests;
}

// The sidecar is bound to the checkpoint metadata and source weight content that determined its
// geometry and packing. This is the same digest tools/build_dsv41_expert_sidecar.py writes into
// manifest.tsv. The source weight lines cover every direct *.safetensors file except the Engram
// sidecars (which are streamed separately and can exceed 128 GiB).
inline std::string Dsv41CheckpointFingerprint(const std::string& checkpoint_dir) {
  std::string base = checkpoint_dir;
  while (base.size() > 1 && base.back() == '/') base.pop_back();
  base += "/";
  std::string text;
  for (const char* name : {"config.json", "quantization_config.json", "model.safetensors.index.json"}) {
    text += std::string(name) + ":" + Dsv41FileSha256(base + name) + "\n";
  }
  const std::vector<std::string> names = Dsv41SourceWeightNames(base);
  std::vector<std::string> paths;
  paths.reserve(names.size());
  for (const auto& name : names) paths.push_back(base + name);
  const std::vector<std::string> digests = Dsv41FileSha256All(paths);
  for (size_t i = 0; i < names.size(); ++i) {
    if (digests[i] == "-") throw std::runtime_error("deepseek_v41 expert_store: source weight disappeared: " + names[i]);
    text += names[i] + ":" + digests[i] + "\n";
  }
  crucible::Sha256 hash;
  hash.Update(reinterpret_cast<const uint8_t*>(text.data()), text.size());
  return hash.HexDigest();
}

// Default sidecar directory next to the checkpoint, without a doubled slash when the caller passed
// a checkpoint spelling that already ended in '/'.
inline std::string Dsv41DefaultExpertStoreDir(const std::string& checkpoint_dir) {
  size_t end = checkpoint_dir.size();
  while (end > 1 && checkpoint_dir[end - 1] == '/') --end;
  return checkpoint_dir.substr(0, end) + "-expert-sidecar";
}

struct Dsv41ExpertProjectionRecord {
  int k = 0;
  uint64_t tiles_off = 0;
  uint64_t tiles_bytes = 0;
  uint64_t in_off = 0;
  uint64_t in_bytes = 0;
  uint64_t out_off = 0;
  uint64_t out_bytes = 0;
};

struct Dsv41ExpertRecord {
  bool valid = false;
  uint64_t offset = 0;
  uint64_t length = 0;
  std::string sha256;
  Dsv41ExpertProjectionRecord p[3];  // w1, w2, w3
};

class Dsv41ExpertStore {
 public:
  static constexpr uint64_t kNoOffset = ~uint64_t{0};

  Dsv41ExpertStore(const Dsv41ExpertStreamSettings& settings, int n_layers, int n_experts, int hidden, int inter)
      : settings_(settings),
        n_layers_(n_layers),
        n_experts_(n_experts),
        hidden_(hidden),
        inter_(inter) {
    try {
      constexpr int64_t kMaxRecords = int64_t(1) << 20;  // V4.1 Flash has 40 x 384
      if (!settings_.enabled || settings_.checkpoint_dir.empty() || settings_.store_dir.empty() || n_layers <= 0 ||
          n_experts <= 0 || hidden <= 0 || inter <= 0 || (hidden % 128) != 0 || (inter % 128) != 0 ||
          int64_t(n_layers) * n_experts > kMaxRecords) {
        throw std::runtime_error("deepseek_v41 expert_store: invalid settings or geometry");
      }
      const size_t total = static_cast<size_t>(n_layers) * static_cast<size_t>(n_experts);
      records_.resize(total);
      entries_.resize(total);
      protected_epoch_.resize(total, 0);
      lru_.resize(static_cast<size_t>(n_layers));
      lru_iter_.resize(total);
      LoadManifest();
      const std::string bin = settings_.store_dir + "/experts.bin";
      const int open_flags = O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK;
      fd_ = ::open(bin.c_str(), open_flags | O_DIRECT);
      if (fd_ >= 0) direct_ = true;
      if (fd_ < 0) {
        std::fprintf(stderr, "deepseek_v41: O_DIRECT open failed (errno=%d). Trying buffered reads.\n", errno);
        fd_ = ::open(bin.c_str(), open_flags);
        if (fd_ >= 0) (void)::posix_fadvise(fd_, 0, 0, POSIX_FADV_RANDOM);
      }
      if (fd_ < 0) {
        throw std::runtime_error("deepseek_v41 expert_store: cannot open " + bin + ": " +
                                 std::system_category().message(errno));
      }
      struct stat sb{};
      if (::fstat(fd_, &sb) != 0 || !S_ISREG(sb.st_mode) || sb.st_size <= 0) {
        throw std::runtime_error("deepseek_v41 expert_store: invalid sidecar file " + bin);
      }
      const uint64_t file_size = static_cast<uint64_t>(sb.st_size);
      std::vector<std::pair<uint64_t, uint64_t>> record_spans;
      record_spans.reserve(records_.size());
      for (const auto& r : records_) {
        if (!r.valid) throw std::runtime_error("deepseek_v41 expert_store: incomplete manifest");
        if (r.offset > file_size || r.length > file_size - r.offset) {
          throw std::runtime_error("deepseek_v41 expert_store: manifest record lies outside experts.bin");
        }
        record_spans.emplace_back(r.offset, r.offset + r.length);
        max_record_ = std::max(max_record_, r.length);
      }
      std::sort(record_spans.begin(), record_spans.end());
      for (size_t i = 1; i < record_spans.size(); ++i) {
        if (record_spans[i].first < record_spans[i - 1].second) {
          throw std::runtime_error("deepseek_v41 expert_store: overlapping manifest records");
        }
      }
      if (settings_.cache_bytes < max_record_) {
        throw std::runtime_error("deepseek_v41 expert_store: cache is smaller than the largest expert record");
      }
      // The cache must hold one whole layer's routed experts: a single MoE pass (or a whole
      // prefill row pass) may select any subset of them, and pinning all selected records must
      // never exhaust the arena or force a dispatch-changing split inside a forward pass.
      uint64_t max_layer_bytes = 0;
      for (int layer = 0; layer < n_layers_; ++layer) {
        uint64_t layer_bytes = 0;
        for (int expert = 0; expert < n_experts_; ++expert) {
          const uint64_t len = records_[Index(layer, expert)].length;
          if (layer_bytes > std::numeric_limits<uint64_t>::max() - len) {
            throw std::runtime_error("deepseek_v41 expert_store: layer record bytes overflow");
          }
          layer_bytes += len;
        }
        max_layer_bytes = std::max(max_layer_bytes, layer_bytes);
      }
      if (settings_.cache_bytes < max_layer_bytes) {
        throw std::runtime_error(
            "deepseek_v41 expert_store: cache is smaller than one layer's routed-expert working set");
      }

      // Ordinary anonymous pages support both Linux direct I/O and a HIP
      // alias. Only the configured capacity participates in admission.
      const size_t arena_cap = static_cast<size_t>(AlignUpTo(settings_.cache_bytes, 4096));
      int device = 0, integrated = 0;
      if (hipGetDevice(&device) == hipSuccess &&
          hipDeviceGetAttribute(&integrated, hipDeviceAttributeIntegrated, device) == hipSuccess &&
          integrated && host_mapping_.Allocate(arena_cap)) {
        arena_ = host_mapping_.Data();
        arena_dev_ = host_mapping_.Device();
        host_arena_ = true;
        if (direct_) fixed_.Register(arena_, host_mapping_.Size());
      } else {
        // Consume a failed optional HIP probe before the next kernel check.
        (void)hipGetLastError();
        HIP_OK(hipMalloc(&arena_, arena_cap));
        arena_dev_ = arena_;
      }
      arena_cap_ = arena_cap;
      free_.emplace(0, static_cast<uint64_t>(arena_cap));

      // One descriptor table per layer: entries only change when an expert is loaded, moves,
      // or is evicted. Previously one shared table was zeroed and rebuilt on every MoE sublayer
      // (40x per decode pass); per-layer tables let untouched hits skip the table copy completely.
      const size_t table_entries = static_cast<size_t>(n_layers_) * static_cast<size_t>(n_experts_);
      const size_t table_bytes = CheckedMul(sizeof(Dsv41DeviceExpert), table_entries, "expert_table");
      const size_t table_alloc = AlignUpTo(table_bytes, 4096);
      table_host_ = static_cast<Dsv41DeviceExpert*>(std::aligned_alloc(4096, table_alloc));
      if (!table_host_) throw std::runtime_error("deepseek_v41 expert_store: cannot allocate expert table staging");
      if (hipHostRegister(table_host_, table_alloc, hipHostRegisterDefault) != hipSuccess) {
        throw std::runtime_error("deepseek_v41 expert_store: cannot pin expert table staging");
      }
      table_host_pinned_ = true;
      std::memset(table_host_, 0, table_bytes);
      table_dirty_.assign(static_cast<size_t>(n_layers_), 0);
      HIP_OK(hipMalloc(&d_table_, table_bytes));
      HIP_OK(hipMemset(d_table_, 0, table_bytes));

      if (!host_arena_) {
        const size_t stage_cap = static_cast<size_t>(AlignUpTo(max_record_, 4096));
        auto alloc_stage = [&](uint8_t*& dst, bool& pinned) {
          // O_DIRECT needs a 4 KiB-aligned host buffer; register that same allocation for async DMA.
          dst = static_cast<uint8_t*>(std::aligned_alloc(4096, stage_cap));
          pinned = false;
          if (dst) {
            if (hipHostRegister(dst, stage_cap, hipHostRegisterDefault) == hipSuccess) {
              pinned = true;
            } else {
              // Pinning is optional for staging; consume the sticky error so later HIP_OK checks
              // are not aborted by this failed probe.
              (void)hipGetLastError();
            }
          }
        };
        alloc_stage(stage_, stage_pinned_);
        alloc_stage(stage2_, stage2_pinned_);
        if (!stage_ || !stage2_) {
          throw std::runtime_error("deepseek_v41 expert_store: cannot allocate staging buffers");
        }
        stage_cap_ = stage_cap;
      }
      if (!host_arena_) {
        HIP_OK(hipStreamCreateWithFlags(&load_stream_, hipStreamNonBlocking));
      }
      std::fprintf(stderr,
                   "deepseek_v41 expert_store: %d layers x %d experts, cache %.2f GiB, sidecar %s (%s%s)\n", n_layers_,
                   n_experts_, static_cast<double>(arena_cap) / (1024.0 * 1024.0 * 1024.0), settings_.store_dir.c_str(),
                   fixed_.Ready() ? "O_DIRECT io_uring" : (direct_ ? "O_DIRECT" : "buffered"),
                   host_arena_ ? ", registered UMA arena" : ", staged");
      StartWorkers();
    } catch (...) {
      StopWorkers();
      Cleanup();
      throw;
    }
  }

  ~Dsv41ExpertStore() {
    StopWorkers();
    const uint64_t lookups = hits_ + misses_;
    if (lookups > 0) {
      std::fprintf(stderr,
                   "deepseek_v41 expert_store: lookups=%llu hits=%llu (%.2f%%) misses=%llu evictions=%llu "
                   "read=%.2f GiB load=%.1f ms\n",
                   static_cast<unsigned long long>(lookups), static_cast<unsigned long long>(hits_),
                   100.0 * static_cast<double>(hits_) / static_cast<double>(lookups),
                   static_cast<unsigned long long>(misses_), static_cast<unsigned long long>(evictions_),
                   static_cast<double>(bytes_read_) / (1024.0 * 1024.0 * 1024.0), load_ms_);
    }
    Cleanup();
  }

  Dsv41ExpertStore(const Dsv41ExpertStore&) = delete;
  Dsv41ExpertStore& operator=(const Dsv41ExpertStore&) = delete;

  enum class RawRead { kOk, kRetryBuffered, kFailed };
  using RawReadHookForTest =
      std::function<RawRead(bool direct, uint8_t* dst, size_t n, uint64_t off, std::string& err)>;

  void SetRawReadHookForTest(RawReadHookForTest hook, bool force_direct = false) {
    std::lock_guard<std::mutex> lock(mu_);
    raw_read_hook_for_test_ = std::move(hook);
    if (force_direct) direct_ = true;
  }
  bool IsDirectForTest() const noexcept { return direct_; }

  // Base of the per-layer device descriptor tables (layer 0).
  const Dsv41DeviceExpert* DeviceTable() const noexcept { return d_table_; }
  const Dsv41DeviceExpert* DeviceTable(int layer) const noexcept {
    return d_table_ + static_cast<size_t>(layer) * static_cast<size_t>(n_experts_);
  }

  // Fills host-side metadata (dims, K widths) with null pointers. Used for width detection and
  // the per-layer host descriptor vector; the actual device descriptors live in DeviceTable().
  void FillMetadata(int layer, std::vector<Dsv41DeviceExpert>& experts) const {
    if (layer < 0 || layer >= n_layers_) throw std::runtime_error("deepseek_v41 expert_store: bad layer");
    experts.assign(static_cast<size_t>(n_experts_), Dsv41DeviceExpert{});
    for (int e = 0; e < n_experts_; ++e) {
      const auto& rec = records_[static_cast<size_t>(layer) * static_cast<size_t>(n_experts_) + static_cast<size_t>(e)];
      SetLinear(experts[static_cast<size_t>(e)].w1, rec.p[0], hidden_, inter_, nullptr);
      SetLinear(experts[static_cast<size_t>(e)].w2, rec.p[1], inter_, hidden_, nullptr);
      SetLinear(experts[static_cast<size_t>(e)].w3, rec.p[2], hidden_, inter_, nullptr);
    }
  }

  // Makes every expert id in ids resident for layer, points the shared device table at them, and
  // queues the table copy on compute_stream. The caller must have no kernel still using the old
  // table (RunDeviceMoeSublayer has just synchronized after the router gate).
  void PrepareLayer(int layer, const std::vector<int>& ids, hipStream_t compute_stream) {
    std::lock_guard<std::mutex> lock(mu_);
    if (layer < 0 || layer >= n_layers_) throw std::runtime_error("deepseek_v41 expert_store: bad layer");
    if (fixed_.LostCompletions()) throw std::runtime_error("deepseek_v41: reload the expert store after an I/O wait failure");
    const auto t0 = std::chrono::steady_clock::now();
    // The caller synchronized compute_stream after the router gate; no kernel is using the old table.

    std::vector<int> uniq;
    uniq.reserve(ids.size());
    std::vector<uint8_t> seen(static_cast<size_t>(n_experts_), 0);
    for (int id : ids) {
      if (id < 0 || id >= n_experts_) continue;
      if (!seen[static_cast<size_t>(id)]) {
        seen[static_cast<size_t>(id)] = 1;
        uniq.push_back(id);
      }
    }
    if (uniq.empty()) return;

    // With no pass marker in the router API, a repeated or lower layer
    // starts a new pass. Skipped layers still count towards distance.
    if (layer <= previous_layer_) ++pass_;
    previous_layer_ = layer;
    ++epoch_;
    for (int id : uniq) protected_epoch_[Index(layer, id)] = epoch_;

    std::vector<Miss> misses;
    misses.reserve(uniq.size());
    ReserveFreeNodes(uniq.size());
    uint64_t call_hits = 0, call_misses = 0;
    const uint64_t ev_before = evictions_;
    bool compacted = false;
    try {
      for (int id : uniq) {
        const uint32_t idx = Index(layer, id);
        auto& ent = entries_[idx];
        if (ent.resident) {
          ++call_hits;
          ++hits_;
          continue;
        }
        ++call_misses;
        ++misses_;
        const auto& rec = records_[idx];
        uint64_t off = AllocBlock(static_cast<size_t>(rec.length));
        while (off == kNoOffset) {
          try {
            EvictOne(layer);
          } catch (const std::runtime_error&) {
            if (compacted) throw;
            CompactArena(misses);
            compacted = true;
            off = AllocBlock(static_cast<size_t>(rec.length));
            if (off == kNoOffset) {
              throw std::runtime_error("deepseek_v41 expert_store: cache exhausted with no evictable expert");
            }
            break;
          }
          off = AllocBlock(static_cast<size_t>(rec.length));
        }
        ent.arena_off = off;
        misses.push_back({idx, off, rec.length, rec.offset});
      }
      if (host_arena_) {
        LoadVerified(misses);
      } else {
        UploadStaged(misses);
      }
      // Pre-allocate all new LRU nodes before mutating resident flags so committing misses cannot
      // throw partway through and leave half-committed LRU entries or stale device tables.
      std::list<uint32_t> new_lru_nodes;
      for (const auto& m : misses) new_lru_nodes.push_back(m.idx);
      auto& queue = lru_[layer];
      for (const auto& m : misses) {
        auto it = new_lru_nodes.begin();
        queue.splice(queue.end(), new_lru_nodes, it);
        lru_iter_[m.idx] = it;
        auto& ent = entries_[m.idx];
        ent.resident = 1;
        ent.arena_off = m.off;
        bytes_read_ += m.len;
        ++loads_;
      }

      // Only the descriptors that changed need uploading. On a cache hit the per-layer device
      // table already points at the same arena slots, so the common decode path copies nothing.
      // Keep FIFO order within a round, including mixed hits and misses.
      for (int id : uniq) {
        const uint32_t idx = Index(layer, id);
        queue.splice(queue.end(), queue, lru_iter_[idx]);
        entries_[idx].last_pass = pass_;
        WriteTableEntry(idx);
      }
      UploadDirtyTables(compute_stream);
    } catch (...) {
      // Always synchronize dirty device tables on rollback, even under sustained host OOM.
      struct TableSyncGuard {
        Dsv41ExpertStore* store;
        hipStream_t stream;
        ~TableSyncGuard() noexcept { store->UploadDirtyTablesCleanup(stream); }
      } sync_guard{this, compute_stream};
      // Roll back every miss of this pass (whether uncommitted or already marked resident before a
      // failed table upload) without allocating memory.
      if (!misses.empty()) {
        if (load_stream_) HIP_OK_CLEANUP(hipStreamSynchronize(load_stream_));
        for (const auto& m : misses) {
          if (m.off == kNoOffset) continue;
          auto& ent = entries_[m.idx];
          if (ent.resident) {
            DropResident(m.idx);
            if (bytes_read_ >= m.len) bytes_read_ -= m.len;
            if (loads_ > 0) --loads_;
          } else if (ent.arena_off == m.off) {
            ent.arena_off = 0;
          }
          FreeBlockNoexcept(m.off, static_cast<size_t>(m.len));
        }
      }
      throw;
    }

    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    load_ms_ += ms;
    if (settings_.trace) {
      std::fprintf(stderr,
                   "deepseek_v41 expert_store: layer=%d unique=%zu hits=%llu misses=%llu evicted=%llu ms=%.2f\n",
                   layer, uniq.size(), static_cast<unsigned long long>(call_hits),
                   static_cast<unsigned long long>(call_misses),
                   static_cast<unsigned long long>(evictions_ - ev_before), ms);
    }
  }

 private:
  struct Entry {
    uint8_t resident = 0;
    uint64_t arena_off = 0;
    uint64_t last_pass = 0;
  };

  struct Miss {
    uint32_t idx;
    uint64_t off;
    uint64_t len;
    uint64_t file_off;
  };

  uint32_t Index(int layer, int expert) const noexcept {
    return static_cast<uint32_t>(int64_t(layer) * n_experts_ + expert);
  }

  static void SetLinear(Dsv41DeviceLinear& lin, const Dsv41ExpertProjectionRecord& p, int in_dim, int out_dim,
                        uint8_t* base) {
    lin.striped = 0;
    lin.in_dim = in_dim;
    lin.out_dim = out_dim;
    lin.exl3_k = p.k;
    lin.tiles = base ? reinterpret_cast<const uint32_t*>(base + p.tiles_off) : nullptr;
    lin.in_scale = base ? reinterpret_cast<const __half*>(base + p.in_off) : nullptr;
    lin.out_scale = base ? reinterpret_cast<const __half*>(base + p.out_off) : nullptr;
    lin.weight_f32 = nullptr;
    lin.weight_f16 = nullptr;
  }

  void WriteTableEntry(uint32_t idx) {
    const size_t layer = static_cast<size_t>(idx) / static_cast<size_t>(n_experts_);
    const size_t expert = static_cast<size_t>(idx) % static_cast<size_t>(n_experts_);
    const auto& rec = records_[idx];
    Dsv41DeviceExpert ex;
    uint8_t* base = arena_dev_ + entries_[idx].arena_off;
    SetLinear(ex.w1, rec.p[0], hidden_, inter_, base);
    SetLinear(ex.w2, rec.p[1], inter_, hidden_, base);
    SetLinear(ex.w3, rec.p[2], hidden_, inter_, base);
    auto& slot = table_host_[layer * static_cast<size_t>(n_experts_) + expert];
    if (std::memcmp(&slot, &ex, sizeof(ex)) != 0) {
      slot = ex;
      table_dirty_[layer] = 1;
    }
  }

  void ClearTableEntry(uint32_t idx) noexcept {
    const size_t layer = static_cast<size_t>(idx) / static_cast<size_t>(n_experts_);
    const size_t expert = static_cast<size_t>(idx) % static_cast<size_t>(n_experts_);
    auto& slot = table_host_[layer * static_cast<size_t>(n_experts_) + expert];
    const Dsv41DeviceExpert empty{};
    if (std::memcmp(&slot, &empty, sizeof(empty)) != 0) {
      slot = empty;
      table_dirty_[layer] = 1;
    }
  }

  void UploadDirtyTables(hipStream_t stream) {
    const size_t layer_bytes = sizeof(Dsv41DeviceExpert) * static_cast<size_t>(n_experts_);
    for (size_t layer = 0; layer < table_dirty_.size(); ++layer) {
      if (!table_dirty_[layer]) continue;
      const size_t layer_base = layer * static_cast<size_t>(n_experts_);
      HIP_OK(hipMemcpyAsync(d_table_ + layer_base, table_host_ + layer_base, layer_bytes, hipMemcpyHostToDevice,
                            stream));
      table_dirty_[layer] = 0;
    }
  }

  void UploadDirtyTablesCleanup(hipStream_t stream) noexcept {
    const size_t layer_bytes = sizeof(Dsv41DeviceExpert) * static_cast<size_t>(n_experts_);
    for (size_t layer = 0; layer < table_dirty_.size(); ++layer) {
      if (!table_dirty_[layer]) continue;
      const size_t layer_base = layer * static_cast<size_t>(n_experts_);
      const hipError_t err =
          hipMemcpyAsync(d_table_ + layer_base, table_host_ + layer_base, layer_bytes, hipMemcpyHostToDevice, stream);
      if (err == hipSuccess) {
        table_dirty_[layer] = 0;
      } else {
        crucible::HipCleanupFailed(hipGetErrorString(err), __FILE__, __LINE__, "hipMemcpyAsync");
      }
    }
  }

  static bool IsLowerHexSha256(const std::string& s) {
    if (s.size() != 64) return false;
    for (char c : s) {
      if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
    }
    return true;
  }

  void Cleanup() noexcept {
    if (load_stream_) {
      HIP_OK_CLEANUP(hipStreamDestroy(load_stream_));
      load_stream_ = nullptr;
    }
    auto free_stage = [](uint8_t*& p, bool& pinned) {
      if (!p) return;
      if (pinned) {
        HIP_OK_CLEANUP(hipHostUnregister(p));
        pinned = false;
      }
      std::free(p);
      p = nullptr;
    };
    free_stage(stage_, stage_pinned_);
    free_stage(stage2_, stage2_pinned_);
    if (table_host_) {
      if (table_host_pinned_) {
        HIP_OK_CLEANUP(hipHostUnregister(table_host_));
        table_host_pinned_ = false;
      }
      std::free(table_host_);
      table_host_ = nullptr;
    }
    if (fd_ >= 0) {
      ::close(fd_);
      fd_ = -1;
    }
    if (d_table_) {
      HIP_OK_CLEANUP(hipFree(d_table_));
      d_table_ = nullptr;
    }
    if (arena_) {
      if (host_arena_) {
        fixed_.Reset();
        host_mapping_.Reset();
        host_arena_ = false;
      } else {
        HIP_OK_CLEANUP(hipFree(arena_));
      }
      arena_ = nullptr;
      arena_dev_ = nullptr;
    }
  }

  static uint64_t ParseU64(const std::string& s, const char* what) {
    if (s.empty() || s[0] == '-' || s[0] == '+') {
      throw std::runtime_error(std::string("deepseek_v41 expert_store: invalid ") + what);
    }
    uint64_t v = 0;
    const auto [end, ec] = std::from_chars(s.data(), s.data() + s.size(), v);
    if (ec != std::errc{} || end != s.data() + s.size()) {
      throw std::runtime_error(std::string("deepseek_v41 expert_store: invalid ") + what);
    }
    return v;
  }

  static int ParseInt(const std::string& s, const char* what) {
    if (s.empty() || s[0] == '+') {
      throw std::runtime_error(std::string("deepseek_v41 expert_store: invalid ") + what);
    }
    int v = 0;
    const auto [end, ec] = std::from_chars(s.data(), s.data() + s.size(), v);
    if (ec != std::errc{} || end != s.data() + s.size()) {
      throw std::runtime_error(std::string("deepseek_v41 expert_store: invalid ") + what);
    }
    return v;
  }

  void LoadManifest() {
    const std::string path = settings_.store_dir + "/manifest.tsv";
    const int manifest_fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
    if (manifest_fd < 0) {
      throw std::runtime_error("deepseek_v41 expert_store: cannot open " + path + ": " +
                               std::system_category().message(errno));
    }
    struct ManifestFd {
      int fd;
      ~ManifestFd() {
        if (fd >= 0) ::close(fd);
      }
    } guard{manifest_fd};
    static constexpr uint64_t kMaxManifestBytes = 64ull << 20;
    struct stat sb{};
    if (::fstat(guard.fd, &sb) != 0 || !S_ISREG(sb.st_mode) || sb.st_size <= 0 ||
        static_cast<uint64_t>(sb.st_size) > kMaxManifestBytes) {
      throw std::runtime_error("deepseek_v41 expert_store: invalid manifest size or type " + path);
    }
    std::string content(static_cast<size_t>(sb.st_size), '\0');
    size_t done = 0;
    while (done < content.size()) {
      const ssize_t got = ::pread(guard.fd, content.data() + done, content.size() - done, static_cast<off_t>(done));
      if (got < 0 && errno == EINTR) continue;
      if (got <= 0) throw std::runtime_error("deepseek_v41 expert_store: cannot read " + path);
      done += static_cast<size_t>(got);
    }
    std::istringstream in(content);
    std::string expected_fingerprint;
    if (!settings_.expected_fingerprint.empty()) {
      if (!IsLowerHexSha256(settings_.expected_fingerprint)) {
        throw std::runtime_error("deepseek_v41 expert_store: invalid expected checkpoint fingerprint");
      }
      expected_fingerprint = settings_.expected_fingerprint;
    } else {
      expected_fingerprint = Dsv41CheckpointFingerprint(settings_.checkpoint_dir);
    }
    static constexpr const char* kColumns =
        "layer\texpert\toffset\tlength\t"
        "w1_k\tw1_tiles_off\tw1_tiles_bytes\tw1_in_off\tw1_in_bytes\tw1_out_off\tw1_out_bytes\t"
        "w2_k\tw2_tiles_off\tw2_tiles_bytes\tw2_in_off\tw2_in_bytes\tw2_out_off\tw2_out_bytes\t"
        "w3_k\tw3_tiles_off\tw3_tiles_bytes\tw3_in_off\tw3_in_bytes\tw3_out_off\tw3_out_bytes\tsha256";
    const int in_dims[3] = {hidden_, inter_, hidden_};
    const int out_dims[3] = {inter_, hidden_, inter_};

    std::unordered_map<std::string, std::string> metadata;
    bool saw_columns = false;
    size_t loaded = 0;
    std::string line;
    while (std::getline(in, line)) {
      if (!line.empty() && line.back() == '\r') line.pop_back();
      if (line.empty()) continue;
      if (line[0] == '#') {
        if (saw_columns) throw std::runtime_error("deepseek_v41 expert_store: manifest metadata after columns");
        size_t start = 1;
        while (start < line.size() && (line[start] == ' ' || line[start] == '\t')) ++start;
        const size_t eq = line.find('=', start);
        if (eq == std::string::npos || eq == start) {
          throw std::runtime_error("deepseek_v41 expert_store: bad manifest metadata in " + path);
        }
        const std::string key = line.substr(start, eq - start);
        const std::string value = line.substr(eq + 1);
        if (!metadata.emplace(key, value).second) {
          throw std::runtime_error("deepseek_v41 expert_store: duplicate manifest metadata " + key);
        }
        continue;
      }
      if (!saw_columns) {
        const auto expect_meta = [&](const char* key) -> const std::string& {
          const auto it = metadata.find(key);
          if (it == metadata.end()) {
            throw std::runtime_error(std::string("deepseek_v41 expert_store: manifest missing metadata ") + key);
          }
          return it->second;
        };
        if (metadata.size() != 7 || expect_meta("format") != "crucible-dsv41-expert-sidecar" ||
            expect_meta("version") != "3" ||
            ParseU64(expect_meta("layers"), "manifest layers") != static_cast<uint64_t>(n_layers_) ||
            ParseU64(expect_meta("experts"), "manifest experts") != static_cast<uint64_t>(n_experts_) ||
            ParseU64(expect_meta("hidden"), "manifest hidden") != static_cast<uint64_t>(hidden_) ||
            ParseU64(expect_meta("inter"), "manifest inter") != static_cast<uint64_t>(inter_) ||
            expect_meta("checkpoint_fingerprint") != expected_fingerprint) {
          throw std::runtime_error("deepseek_v41 expert_store: manifest metadata does not match the checkpoint");
        }
        if (line != kColumns) {
          throw std::runtime_error("deepseek_v41 expert_store: unexpected manifest columns in " + path);
        }
        saw_columns = true;
        continue;
      }
      std::vector<std::string> f;
      size_t start = 0;
      while (true) {
        const size_t tab = line.find('\t', start);
        f.push_back(line.substr(start, tab == std::string::npos ? std::string::npos : tab - start));
        if (tab == std::string::npos) break;
        start = tab + 1;
      }
      if (f.size() != 26) throw std::runtime_error("deepseek_v41 expert_store: bad manifest row in " + path);
      const int layer = ParseInt(f[0], "manifest layer");
      const int expert = ParseInt(f[1], "manifest expert");
      if (layer < 0 || layer >= n_layers_ || expert < 0 || expert >= n_experts_) {
        throw std::runtime_error("deepseek_v41 expert_store: manifest layer/expert out of range");
      }
      Dsv41ExpertRecord rec;
      rec.valid = true;
      rec.offset = ParseU64(f[2], "manifest offset");
      rec.length = ParseU64(f[3], "manifest length");
      if (rec.length == 0 || (rec.offset % 4096) != 0 || (rec.length % 4096) != 0) {
        throw std::runtime_error("deepseek_v41 expert_store: unaligned manifest record");
      }
      if (!IsLowerHexSha256(f[25])) {
        throw std::runtime_error("deepseek_v41 expert_store: invalid record digest in manifest");
      }
      rec.sha256 = f[25];
      std::vector<std::pair<uint64_t, uint64_t>> spans;
      spans.reserve(3);
      for (int p = 0; p < 3; ++p) {
        const size_t b = 4 + static_cast<size_t>(p) * 7;
        const int k = ParseInt(f[b + 0], "manifest k");
        if (!crucible::exl3_host::IsSupportedHostExl3K(k)) {
          throw std::runtime_error("deepseek_v41 expert_store: invalid EXL3 k in manifest");
        }
        rec.p[p].k = k;
        rec.p[p].tiles_off = ParseU64(f[b + 1], "manifest tiles offset");
        rec.p[p].tiles_bytes = ParseU64(f[b + 2], "manifest tiles bytes");
        rec.p[p].in_off = ParseU64(f[b + 3], "manifest in offset");
        rec.p[p].in_bytes = ParseU64(f[b + 4], "manifest in bytes");
        rec.p[p].out_off = ParseU64(f[b + 5], "manifest out offset");
        rec.p[p].out_bytes = ParseU64(f[b + 6], "manifest out bytes");
        if ((rec.p[p].tiles_off % 256) != 0 || (rec.p[p].in_off % 256) != 0 || (rec.p[p].out_off % 256) != 0) {
          throw std::runtime_error("deepseek_v41 expert_store: unaligned manifest section");
        }
        const uint64_t tiles_expected = static_cast<uint64_t>(out_dims[p] / 16) *
                                        static_cast<uint64_t>(in_dims[p] / 16) *
                                        static_cast<uint64_t>(crucible::TileDwords(k)) * 4ull;
        const uint64_t in_expected = static_cast<uint64_t>(in_dims[p]) * 2ull;
        const uint64_t out_expected = static_cast<uint64_t>(out_dims[p]) * 2ull;
        if (rec.p[p].tiles_bytes != tiles_expected || rec.p[p].in_bytes != in_expected ||
            rec.p[p].out_bytes != out_expected) {
          throw std::runtime_error("deepseek_v41 expert_store: section size does not match manifest geometry");
        }
        const auto in_record = [&](uint64_t off, uint64_t bytes) {
          if (off > rec.length || bytes > rec.length - off) {
            throw std::runtime_error("deepseek_v41 expert_store: manifest section lies outside record");
          }
          return std::pair<uint64_t, uint64_t>{off, off + bytes};
        };
        spans.push_back(in_record(rec.p[p].tiles_off, rec.p[p].tiles_bytes));
        spans.push_back(in_record(rec.p[p].in_off, rec.p[p].in_bytes));
        spans.push_back(in_record(rec.p[p].out_off, rec.p[p].out_bytes));
      }
      std::sort(spans.begin(), spans.end());
      for (size_t i = 1; i < spans.size(); ++i) {
        if (spans[i].first < spans[i - 1].second) {
          throw std::runtime_error("deepseek_v41 expert_store: overlapping manifest sections");
        }
      }
      const uint32_t idx = Index(layer, expert);
      if (records_[idx].valid) throw std::runtime_error("deepseek_v41 expert_store: duplicate manifest entry");
      records_[idx] = rec;
      ++loaded;
    }
    if (in.bad()) throw std::runtime_error("deepseek_v41 expert_store: read failed for " + path);
    if (!saw_columns) throw std::runtime_error("deepseek_v41 expert_store: missing manifest header in " + path);
    if (loaded != records_.size()) {
      throw std::runtime_error("deepseek_v41 expert_store: manifest has " + std::to_string(loaded) + " of " +
                               std::to_string(records_.size()) + " experts");
    }
  }

  static uint64_t AlignUpTo(uint64_t bytes, uint64_t align) {
    return CheckedAdd(bytes, align - 1u, "expert_store_align") & ~(align - 1u);
  }

  static uint64_t AlignUpNoexcept(uint64_t bytes, uint64_t align) noexcept {
    return (bytes + (align - 1u)) & ~(align - 1u);
  }

  uint64_t BlockAlign() const noexcept { return host_arena_ ? 4096ull : 256ull; }

  void ReserveFreeNodes(size_t want) {
    if (free_nodes_.size() >= want) return;
    free_nodes_.reserve(want);
    while (free_nodes_.size() < want) {
      std::map<uint64_t, uint64_t> tmp;
      auto it = tmp.emplace(0u, 0u).first;
      free_nodes_.push_back(tmp.extract(it));
    }
  }

  void RecycleFreeNode(std::map<uint64_t, uint64_t>::node_type&& node) noexcept {
    if (node && free_nodes_.size() < free_nodes_.capacity()) {
      free_nodes_.push_back(std::move(node));
    }
  }

  uint64_t AllocBlock(size_t bytes) {
    const uint64_t need = AlignUpTo(bytes, BlockAlign());
    auto best = free_.end();
    for (auto it = free_.begin(); it != free_.end(); ++it) {
      if (it->second >= need && (best == free_.end() || it->second < best->second)) best = it;
    }
    if (best == free_.end()) return kNoOffset;
    const uint64_t off = best->first;
    const uint64_t sz = best->second;
    auto node = free_.extract(best);
    if (sz > need) {
      node.key() = off + need;
      node.mapped() = sz - need;
      free_.insert(std::move(node));
    } else {
      RecycleFreeNode(std::move(node));
    }
    return off;
  }

  bool MergeFreeBlockInPlace(uint64_t off, uint64_t sz) noexcept {
    auto next = free_.lower_bound(off);
    const bool merge_prev =
        (next != free_.begin()) && (std::prev(next)->first + std::prev(next)->second == off);
    const bool merge_next = (next != free_.end()) && (off + sz == next->first);
    if (merge_prev) {
      auto prev = std::prev(next);
      prev->second += sz;
      if (merge_next) {
        prev->second += next->second;
        RecycleFreeNode(free_.extract(next));
      }
      return true;
    }
    if (merge_next) {
      auto node = free_.extract(next);
      node.key() = off;
      node.mapped() += sz;
      free_.insert(std::move(node));
      return true;
    }
    return false;
  }

  void FreeBlock(uint64_t off, size_t bytes) {
    const uint64_t sz = AlignUpTo(bytes, BlockAlign());
    if (MergeFreeBlockInPlace(off, sz)) return;
    free_.emplace(off, sz);
  }

  void FreeBlockNoexcept(uint64_t off, size_t bytes) noexcept {
    const uint64_t sz = AlignUpNoexcept(bytes, BlockAlign());
    if (MergeFreeBlockInPlace(off, sz)) return;
    if (!free_nodes_.empty()) {
      auto node = std::move(free_nodes_.back());
      free_nodes_.pop_back();
      node.key() = off;
      node.mapped() = sz;
      free_.insert(std::move(node));
      return;
    }
    std::fprintf(stderr, "deepseek_v41 expert_store: rollback free_nodes_ exhausted\n");
  }

  // Recompute the free map from the resident entries after a failed compaction. The arena can be
  // left with valid blocks only where entries_ points, so deriving the complement makes the
  // store safe for future sessions even though an in-progress run is about to throw.
  void RebuildFreeFromResident() {
    std::vector<std::pair<uint64_t, uint64_t>> live;
    live.reserve(entries_.size());
    for (size_t i = 0; i < entries_.size(); ++i) {
      if (!entries_[i].resident) continue;
      const uint64_t off = entries_[i].arena_off;
      const uint64_t len = records_[i].length;
      if (off > arena_cap_ || len > arena_cap_ - off) continue;
      live.emplace_back(off, off + len);
    }
    std::sort(live.begin(), live.end());
    free_.clear();
    uint64_t cursor = 0;
    for (const auto& [start, end] : live) {
      if (start > cursor) free_.emplace(cursor, start - cursor);
      if (end > cursor) cursor = end;
    }
    if (cursor < arena_cap_) free_.emplace(cursor, static_cast<uint64_t>(arena_cap_) - cursor);
  }

  void DropResident(uint32_t idx) noexcept {
    if (entries_[idx].resident) lru_[idx / n_experts_].erase(lru_iter_[idx]);
    entries_[idx].resident = 0;
    entries_[idx].arena_off = 0;
    ClearTableEntry(idx);
  }

  void CompactArena(std::vector<Miss>& misses) {
    struct Block {
      uint64_t off;
      uint64_t len;
      uint32_t idx;
      size_t miss_index;
      bool miss;
    };
    std::vector<Block> blocks;
    blocks.reserve(entries_.size() + misses.size());
    for (size_t i = 0; i < entries_.size(); ++i) {
      if (entries_[i].resident) {
        blocks.push_back({entries_[i].arena_off, records_[i].length, static_cast<uint32_t>(i), 0, false});
      }
    }
    for (size_t j = 0; j < misses.size(); ++j) {
      blocks.push_back({misses[j].off, misses[j].len, misses[j].idx, j, true});
    }
    std::sort(blocks.begin(), blocks.end(), [](const Block& a, const Block& b) { return a.off < b.off; });

    // Validate every source and destination before touching the arena. A rejection here leaves
    // entries_, misses and free_ exactly as they were.
    std::vector<uint64_t> new_offsets(blocks.size());
    uint64_t cursor = 0;
    for (size_t i = 0; i < blocks.size(); ++i) {
      const auto& b = blocks[i];
      const uint64_t new_off = cursor;
      const uint64_t aligned_len = AlignUpTo(b.len, BlockAlign());
      if (b.off > arena_cap_ || b.len > arena_cap_ - b.off || new_off > arena_cap_ ||
          aligned_len > arena_cap_ - new_off) {
        throw std::runtime_error("deepseek_v41 expert_store: compaction exceeds arena");
      }
      if (!host_arena_ && !b.miss && b.off != new_off && b.len > stage_cap_) {
        throw std::runtime_error("deepseek_v41 expert_store: compaction staging too small");
      }
      new_offsets[i] = new_off;
      cursor = new_off + aligned_len;
    }

    size_t current = blocks.size();
    try {
      for (size_t i = 0; i < blocks.size(); ++i) {
        current = i;
        const auto& b = blocks[i];
        const uint64_t new_off = new_offsets[i];
        if (!b.miss && b.off != new_off) {
          if (host_arena_) {
            // Blocks are compacted toward offset 0 in ascending order: the destination never
            // overlaps a later block's source, and memmove handles self-overlap.
            std::memmove(arena_ + new_off, arena_ + b.off, static_cast<size_t>(b.len));
          } else {
            HIP_OK(hipMemcpy(stage_, arena_ + b.off, static_cast<size_t>(b.len), hipMemcpyDeviceToHost));
            HIP_OK(hipMemcpy(arena_ + new_off, stage_, static_cast<size_t>(b.len), hipMemcpyHostToDevice));
          }
        }
        if (b.miss) misses[b.miss_index].off = new_off;
        entries_[b.idx].arena_off = new_off;
        if (!b.miss) WriteTableEntry(b.idx);
      }
    } catch (...) {
      // Earlier blocks moved successfully and their entries point at the new copies. The block
      // whose copy failed may overlap its old range, so drop that resident rather than risk
      // serving partially overwritten bytes. All other blocks are untouched. Rebuild free_ from
      // the surviving residents, and mark the pending misses superseded so PrepareLayer's
      // rollback does not free them a second time.
      if (current < blocks.size()) {
        const auto& b = blocks[current];
        if (b.miss) {
          entries_[b.idx].arena_off = 0;
        } else {
          DropResident(b.idx);
        }
      }
      RebuildFreeFromResident();
      for (auto& m : misses) {
        entries_[m.idx].arena_off = 0;
        m.off = kNoOffset;
      }
      throw;
    }
    std::map<uint64_t, uint64_t>::node_type tail;
    if (cursor < arena_cap_ && !free_.empty()) tail = free_.extract(free_.begin());
    free_.clear();
    if (cursor < arena_cap_) {
      if (tail) {
        tail.key() = cursor;
        tail.mapped() = static_cast<uint64_t>(arena_cap_) - cursor;
        free_.insert(std::move(tail));
      } else {
        free_.emplace(cursor, static_cast<uint64_t>(arena_cap_) - cursor);
      }
    }
  }

  void EvictOne(int current) {
    // Least-Stale protects the current pass. Within each class use LLRU:
    // completed rounds since the last request, then cyclic distance to the
    // next use of the layer. Only the oldest eligible node per layer matters.
    uint32_t victim = static_cast<uint32_t>(entries_.size());
    std::tuple<bool, uint64_t, int> best{};
    for (int layer = 0; layer < n_layers_; ++layer) {
      const auto& queue = lru_[layer];
      auto it = queue.begin();
      while (it != queue.end() && protected_epoch_[*it] == epoch_) ++it;
      if (it == queue.end()) continue;
      const uint64_t last = entries_[*it].last_pass;
      const uint64_t rounds = pass_ - last - (layer > current);
      const int distance = (layer + n_layers_ - current) % n_layers_;
      const auto priority = std::tuple{last < pass_, rounds, distance};
      if (victim == entries_.size() || priority > best) {
        victim = *it;
        best = priority;
      }
    }
    if (victim == entries_.size())
      throw std::runtime_error("deepseek_v41 expert_store: cache exhausted with no evictable expert");
    FreeBlock(entries_[victim].arena_off, static_cast<size_t>(records_[victim].length));
    DropResident(victim);
    ++evictions_;
  }

  void SwitchToBuffered() {
    if (!direct_) return;
    const int flags = ::fcntl(fd_, F_GETFL);
    if (flags < 0) {
      throw std::runtime_error(std::string("deepseek_v41 expert_store: cannot read file flags: ") +
                               std::system_category().message(errno));
    }
    if (::fcntl(fd_, F_SETFL, flags & ~O_DIRECT) != 0) {
      throw std::runtime_error(std::string("deepseek_v41 expert_store: cannot switch to buffered I/O: ") +
                               std::system_category().message(errno));
    }
    std::fprintf(stderr, "deepseek_v41: O_DIRECT read failed. Retrying with buffered reads.\n");
    direct_ = false;
    // Record reads are random, not sequential metadata scans. Without this hint, buffered pread
    // of multi-MiB records triggers readahead past the record end and wastes NVMe bandwidth.
    (void)::posix_fadvise(fd_, 0, 0, POSIX_FADV_RANDOM);
  }

  RawRead ReadRecordRaw(uint8_t* dst, size_t n, uint64_t off, std::string& err) const {
    if (raw_read_hook_for_test_) return raw_read_hook_for_test_(direct_, dst, n, off, err);
    size_t done = 0;
    while (done < n) {
      const size_t want = n - done;
      const ssize_t got = ::pread(fd_, dst + done, want, static_cast<off_t>(off + done));
      if (got < 0 && errno == EINTR) continue;
      if (got < 0 && (errno == EINVAL || errno == EFAULT || errno == EOPNOTSUPP) && direct_) return RawRead::kRetryBuffered;
      if (got < 0) {
        const int saved_errno = errno;
        err = std::string("deepseek_v41 expert_store: pread failed: ") +
              std::system_category().message(saved_errno);
        return RawRead::kFailed;
      }
      if (got == 0) {
        err = "deepseek_v41 expert_store: unexpected EOF at offset " + std::to_string(off + done);
        return RawRead::kFailed;
      }
      done += static_cast<size_t>(got);
      if (direct_ && static_cast<size_t>(got) < want && (static_cast<size_t>(got) % 4096u) != 0) {
        return RawRead::kRetryBuffered;
      }
    }
    if (!direct_) {
      // Drop the whole record from the page cache in one 4 KiB-aligned range. Per-chunk advice
      // can leave an unaligned tail page resident on 128 GiB UMA machines.
      constexpr uint64_t kPage = 4096ull;
      const uint64_t aligned_off = off & ~(kPage - 1ull);
      const uint64_t aligned_end = (off + n + kPage - 1ull) & ~(kPage - 1ull);
      (void)::posix_fadvise(fd_, static_cast<off_t>(aligned_off),
                            static_cast<off_t>(aligned_end - aligned_off), POSIX_FADV_DONTNEED);
    }
    return RawRead::kOk;
  }

  std::string DigestError(uint32_t idx) const {
    return "deepseek_v41 expert_store: record digest mismatch for layer " +
           std::to_string(idx / static_cast<uint32_t>(n_experts_)) + " expert " +
           std::to_string(idx % static_cast<uint32_t>(n_experts_));
  }

  // Only the caller touches HIP. Reuse the two UMA-budgeted staging buffers after
  // the previous DMA completes, and publish neither record until both digests match.
  void UploadStaged(std::span<const Miss> pending) {
    while (!pending.empty()) {
      const auto batch = pending.first(std::min<size_t>(2, pending.size()));
      LoadVerified(batch);
      for (size_t i = 0; i < batch.size(); ++i) {
        const auto& m = batch[i];
        HIP_OK(hipMemcpyAsync(arena_ + m.off, i ? stage2_ : stage_, static_cast<size_t>(m.len),
                              hipMemcpyHostToDevice, load_stream_));
      }
      HIP_OK(hipStreamSynchronize(load_stream_));
      pending = pending.subspan(batch.size());
    }
  }

  RawRead LoadOne(const Miss& m, size_t index, std::string& err, bool preloaded = false) const {
    uint8_t* dst = host_arena_ ? arena_ + m.off : (index ? stage2_ : stage_);
    if (!preloaded) {
      const RawRead r = ReadRecordRaw(dst, static_cast<size_t>(m.len), m.file_off, err);
      if (r != RawRead::kOk) return r;
    }
    crucible::Sha256 record_hash;
    record_hash.Update(dst, static_cast<size_t>(m.len));
    if (record_hash.HexDigest() != records_[m.idx].sha256) {
      err = DigestError(m.idx);
      return RawRead::kFailed;
    }
    return RawRead::kOk;
  }

  struct LoadJob {
    std::span<const Miss> misses;
    bool preloaded = false;
    std::atomic<size_t> next{0};
    std::atomic<bool> retry_buffered{false};
    std::atomic<bool> fatal{false};
    std::mutex err_mu;
    std::string err;
  };

  void StartWorkers() {
    if (!workers_.empty()) return;
    const unsigned hw = std::thread::hardware_concurrency();
    const size_t count = host_arena_ ? std::clamp(hw, 2u, 8u) : 2u;
    workers_stop_ = false;
    job_generation_ = 0;
    active_workers_ = 0;
    try {
      workers_.reserve(count);
      for (size_t i = 0; i < count; ++i) workers_.emplace_back([this] { WorkerLoop(); });
    } catch (...) {
      // A host without thread support still serves correctly with inline record loads.
      StopWorkers();
    }
  }

  void StopWorkers() noexcept {
    if (workers_.empty()) return;
    {
      std::lock_guard<std::mutex> lk(job_mu_);
      workers_stop_ = true;
      ++job_generation_;
    }
    job_cv_.notify_all();
    for (auto& worker : workers_) {
      if (!worker.joinable()) continue;
      try {
        worker.join();
      } catch (...) {
      }
    }
    workers_.clear();
    workers_stop_ = false;
    active_workers_ = 0;
    job_.misses = {};
  }

  void RunWorkerJob() noexcept {
    const auto misses = job_.misses;
    for (;;) {
      // Once any worker has asked for buffered fallback or reported a fatal error, remaining
      // workers skip queued records instead of issuing reads that will be rolled back.
      if (job_.retry_buffered.load(std::memory_order_acquire) ||
          job_.fatal.load(std::memory_order_acquire)) {
        return;
      }
      const size_t i = job_.next.fetch_add(1, std::memory_order_relaxed);
      if (i >= misses.size()) return;
      std::string err;
      RawRead r;
      try {
        r = LoadOne(misses[i], i, err, job_.preloaded);
      } catch (const std::exception& e) {
        err = e.what();
        r = RawRead::kFailed;
      } catch (...) {
        err = "deepseek_v41 expert_store: unknown load error";
        r = RawRead::kFailed;
      }
      if (r == RawRead::kRetryBuffered) {
        job_.retry_buffered.store(true, std::memory_order_release);
        return;
      }
      if (r == RawRead::kFailed) {
        std::lock_guard<std::mutex> lk(job_.err_mu);
        if (!job_.fatal.load(std::memory_order_relaxed)) {
          job_.err = std::move(err);
          job_.fatal.store(true, std::memory_order_release);
        }
        return;
      }
    }
  }

  void StartWorkersJob(std::span<const Miss> misses, bool preloaded = false) {
    {
      std::lock_guard<std::mutex> lk(job_mu_);
      job_.misses = misses;
      job_.preloaded = preloaded;
      job_.next.store(0, std::memory_order_relaxed);
      job_.retry_buffered.store(false, std::memory_order_release);
      job_.fatal.store(false, std::memory_order_release);
      {
        std::lock_guard<std::mutex> elk(job_.err_mu);
        job_.err.clear();
      }
      active_workers_ = static_cast<int>(workers_.size());
      ++job_generation_;
    }
    job_cv_.notify_all();
  }

  void WaitWorkersJob() {
    std::unique_lock<std::mutex> lk(job_mu_);
    job_done_cv_.wait(lk, [&] { return active_workers_ == 0; });
    job_.misses = {};
  }

  void WorkerLoop() noexcept {
    uint64_t seen = 0;
    for (;;) {
      {
        std::unique_lock<std::mutex> lk(job_mu_);
        job_cv_.wait(lk, [&] { return workers_stop_ || job_generation_ != seen; });
        if (workers_stop_) return;
        seen = job_generation_;
      }
      RunWorkerJob();
      bool last = false;
      {
        std::lock_guard<std::mutex> lk(job_mu_);
        last = (--active_workers_ == 0);
      }
      if (last) job_done_cv_.notify_all();
    }
  }

  // The caller owns the ring. The workers can hash the previous group while
  // the next group fills disjoint slots. Always join before retry or rollback.
  bool LoadFixed(std::span<const Miss> pending) {
    std::array<uma::ReadRange, uma::FixedReadRing::kDepth> ranges{};
    bool hashing = false;
    auto finish = [&] {
      if (!hashing) return;
      WaitWorkersJob();
      hashing = false;
      if (job_.fatal.load(std::memory_order_acquire)) throw std::runtime_error(job_.err);
    };
    while (!pending.empty()) {
      const auto group = pending.first(std::min(pending.size(), ranges.size()));
      for (size_t i = 0; i < group.size(); ++i)
        ranges[i] = {group[i].file_off, group[i].off, static_cast<size_t>(group[i].len)};
      const int error = fixed_.Read(fd_, std::span(ranges).first(group.size()));
      finish();
      if (fixed_.LostCompletions()) {
        // Never reuse a slot that the kernel may still be filling.
        throw std::runtime_error("deepseek_v41: lost an I/O completion; reload the expert store");
      }
      if (error) {
        std::fprintf(stderr, "deepseek_v41: fixed read failed (errno=%d). Retrying with pread.\n", error);
        fixed_.Reset();
        if (error == EINVAL || error == EFAULT || error == EOPNOTSUPP) SwitchToBuffered();
        return false;
      }
      if (workers_.empty() || group.size() == 1) {
        std::string err;
        for (const auto& m : group)
          if (LoadOne(m, 0, err, true) != RawRead::kOk) throw std::runtime_error(err);
      } else {
        StartWorkersJob(group, true);
        hashing = true;
      }
      pending = pending.subspan(group.size());
    }
    finish();
    return true;
  }

  void LoadVerified(std::span<const Miss> misses) {
    if (misses.empty()) return;
    if (fixed_.Ready() && direct_ && !raw_read_hook_for_test_ && LoadFixed(misses)) return;
    for (;;) {
      if (misses.size() == 1 || workers_.empty()) {
        size_t i = 0;
        for (; i < misses.size(); ++i) {
          std::string err;
          const RawRead r = LoadOne(misses[i], i, err);
          if (r == RawRead::kRetryBuffered) {
            if (direct_) break;
            throw std::runtime_error("deepseek_v41 expert_store: unexpected buffered retry");
          }
          if (r == RawRead::kFailed) throw std::runtime_error(err);
        }
        if (i == misses.size()) return;
      } else {
        StartWorkersJob(misses);
        WaitWorkersJob();
        // Check O_DIRECT fallback before fatal so a direct-I/O failure on one worker does not
        // mask another worker's buffered-retry signal. Fail closed if direct_ is already false.
        if (job_.retry_buffered.load(std::memory_order_acquire)) {
          if (direct_) {
            SwitchToBuffered();
            continue;
          }
          if (job_.fatal.load(std::memory_order_acquire)) {
            std::lock_guard<std::mutex> lk(job_.err_mu);
            throw std::runtime_error(job_.err);
          }
          throw std::runtime_error("deepseek_v41 expert_store: unexpected buffered retry");
        }
        if (job_.fatal.load(std::memory_order_acquire)) {
          std::lock_guard<std::mutex> lk(job_.err_mu);
          throw std::runtime_error(job_.err);
        }
        return;
      }
      // Change descriptor flags only after all readers have stopped, then reread and verify.
      SwitchToBuffered();
    }
  }

  Dsv41ExpertStreamSettings settings_;
  int n_layers_ = 0;
  int n_experts_ = 0;
  int hidden_ = 0;
  int inter_ = 0;
  std::vector<Dsv41ExpertRecord> records_;
  std::vector<Entry> entries_;
  std::vector<uint64_t> protected_epoch_;
  std::vector<std::list<uint32_t>::iterator> lru_iter_;
  std::vector<std::list<uint32_t>> lru_;
  int previous_layer_ = -1;
  uint64_t pass_ = 0;
  std::map<uint64_t, uint64_t> free_;
  std::vector<std::map<uint64_t, uint64_t>::node_type> free_nodes_;
  uint64_t epoch_ = 0;
  uma::RegisteredArena host_mapping_;
  uma::FixedReadRing fixed_;
  int fd_ = -1;
  bool direct_ = false;
  bool host_arena_ = false;
  uint8_t* arena_ = nullptr;
  uint8_t* arena_dev_ = nullptr;
  size_t arena_cap_ = 0;
  Dsv41DeviceExpert* d_table_ = nullptr;
  Dsv41DeviceExpert* table_host_ = nullptr;
  bool table_host_pinned_ = false;
  std::vector<uint8_t> table_dirty_;
  uint8_t* stage_ = nullptr;
  uint8_t* stage2_ = nullptr;
  bool stage_pinned_ = false;
  bool stage2_pinned_ = false;
  size_t stage_cap_ = 0;
  hipStream_t load_stream_ = nullptr;
  uint64_t max_record_ = 0;
  RawReadHookForTest raw_read_hook_for_test_;
  LoadJob job_;
  std::vector<std::thread> workers_;
  std::mutex job_mu_;
  std::condition_variable job_cv_;
  std::condition_variable job_done_cv_;
  bool workers_stop_ = false;
  uint64_t job_generation_ = 0;
  int active_workers_ = 0;
  std::mutex mu_;

  uint64_t hits_ = 0;
  uint64_t misses_ = 0;
  uint64_t loads_ = 0;
  uint64_t evictions_ = 0;
  uint64_t bytes_read_ = 0;
  double load_ms_ = 0.0;
};

}  // namespace crucible::deepseekv41
