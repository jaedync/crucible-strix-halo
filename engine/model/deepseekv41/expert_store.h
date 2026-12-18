// Runtime routed-expert store for DeepSeek-V4.1-Flash.
//
// The checkpoint's routed experts stay in an O_DIRECT-friendly sidecar on NVMe. A bounded UMA
// arena holds a byte-addressed LRU cache of complete expert records (tiles already in Crucible
// layout + F16 scales). Before each MoE sublayer the caller copies the router ids to host, this
// store makes the selected experts resident, points one device descriptor table at their cache
// slots, and the existing kernels run unchanged.
#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <list>
#include <map>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "../../exl3/host_exl3.h"
#include "../../gfx1151/common.h"
#include "../../runtime/sha256.h"
#include "device_layout.h"

namespace crucible::deepseekv41 {

struct Dsv41ExpertStreamSettings {
  bool enabled = false;
  size_t cache_bytes = 0;
  std::string store_dir;
  std::string checkpoint_dir;
  bool trace = false;
};

// The sidecar is bound to the checkpoint metadata that determined its geometry and packing.
// This is the same digest tools/build_dsv41_expert_sidecar.py writes into manifest.tsv.
inline std::string Dsv41CheckpointFingerprint(const std::string& checkpoint_dir) {
  std::string base = checkpoint_dir;
  if (!base.empty() && base.back() == '/') base.pop_back();
  base += "/";
  std::string text;
  for (const char* name : {"config.json", "quantization_config.json", "model.safetensors.index.json"}) {
    std::string sha = "-";
    std::ifstream in(base + name, std::ios::binary);
    if (in) {
      crucible::Sha256 hash;
      char buf[65536];
      while (in) {
        in.read(buf, sizeof(buf));
        const std::streamsize got = in.gcount();
        if (got > 0) hash.Update(reinterpret_cast<const uint8_t*>(buf), static_cast<size_t>(got));
      }
      sha = hash.HexDigest();
    }
    text += std::string(name) + ":" + sha + "\n";
  }
  crucible::Sha256 hash;
  hash.Update(reinterpret_cast<const uint8_t*>(text.data()), text.size());
  return hash.HexDigest();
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
        inter_(inter),
        records_(static_cast<size_t>(n_layers) * static_cast<size_t>(n_experts)),
        entries_(records_.size()),
        protected_epoch_(records_.size(), 0),
        in_lru_(records_.size(), 0) {
    try {
      if (!settings_.enabled || settings_.checkpoint_dir.empty() || settings_.store_dir.empty() || n_layers <= 0 ||
          n_experts <= 0 || hidden <= 0 || inter <= 0 || (hidden % 128) != 0 || (inter % 128) != 0) {
        throw std::runtime_error("deepseek_v41 expert_store: invalid settings or geometry");
      }
      lru_iter_.resize(records_.size());
      LoadManifest();
      const std::string bin = settings_.store_dir + "/experts.bin";
      fd_ = ::open(bin.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
      if (fd_ >= 0) direct_ = true;
      if (fd_ < 0) fd_ = ::open(bin.c_str(), O_RDONLY | O_CLOEXEC);
      if (fd_ < 0) {
        throw std::runtime_error("deepseek_v41 expert_store: cannot open " + bin + ": " + std::strerror(errno));
      }
      struct stat sb{};
      if (::fstat(fd_, &sb) != 0 || !S_ISREG(sb.st_mode)) {
        throw std::runtime_error("deepseek_v41 expert_store: invalid sidecar file " + bin);
      }
      const uint64_t file_size = static_cast<uint64_t>(sb.st_size);
      for (const auto& r : records_) {
        if (!r.valid) throw std::runtime_error("deepseek_v41 expert_store: incomplete manifest");
        if (r.offset > file_size || r.length > file_size - r.offset) {
          throw std::runtime_error("deepseek_v41 expert_store: manifest record lies outside experts.bin");
        }
        max_record_ = std::max(max_record_, r.length);
      }
      if (settings_.cache_bytes < max_record_) {
        throw std::runtime_error("deepseek_v41 expert_store: cache is smaller than the largest expert record");
      }

      const size_t arena_cap = static_cast<size_t>(AlignUp256(settings_.cache_bytes));
      HIP_OK(hipMalloc(&arena_, arena_cap));
      arena_cap_ = arena_cap;
      free_.emplace(0, static_cast<uint64_t>(arena_cap));

      const size_t table_bytes = sizeof(Dsv41DeviceExpert) * static_cast<size_t>(n_experts_);
      const size_t table_alloc = (table_bytes + 4095u) & ~size_t(4095);
      table_host_ = static_cast<Dsv41DeviceExpert*>(std::aligned_alloc(4096, table_alloc));
      if (!table_host_) throw std::runtime_error("deepseek_v41 expert_store: cannot allocate expert table staging");
      if (hipHostRegister(table_host_, table_alloc, hipHostRegisterDefault) != hipSuccess) {
        throw std::runtime_error("deepseek_v41 expert_store: cannot pin expert table staging");
      }
      table_host_pinned_ = true;
      std::memset(table_host_, 0, table_bytes);
      HIP_OK(hipMalloc(&d_table_, table_bytes));
      HIP_OK(hipMemset(d_table_, 0, table_bytes));

      const size_t stage_cap = static_cast<size_t>((max_record_ + 4095ull) & ~4095ull);
      auto alloc_stage = [&](uint8_t*& dst, bool& pinned) {
        // O_DIRECT needs a 4 KiB-aligned host buffer; register that same allocation for async DMA.
        dst = static_cast<uint8_t*>(std::aligned_alloc(4096, stage_cap));
        pinned = false;
        if (dst && hipHostRegister(dst, stage_cap, hipHostRegisterDefault) == hipSuccess) pinned = true;
      };
      alloc_stage(stage_, stage_pinned_);
      alloc_stage(stage2_, stage2_pinned_);
      if (!stage_ || !stage2_) throw std::runtime_error("deepseek_v41 expert_store: cannot allocate staging buffers");
      stage_cap_ = stage_cap;
      if (direct_ && ((reinterpret_cast<uintptr_t>(stage_) % 4096) != 0 ||
                      (reinterpret_cast<uintptr_t>(stage2_) % 4096) != 0)) {
        const int new_fd = ::open(bin.c_str(), O_RDONLY | O_CLOEXEC);
        if (new_fd < 0) throw std::runtime_error("deepseek_v41 expert_store: cannot reopen " + bin);
        ::close(fd_);
        fd_ = new_fd;
        direct_ = false;
      }
      HIP_OK(hipStreamCreateWithFlags(&load_stream_, hipStreamNonBlocking));
      for (int i = 0; i < 2; ++i) HIP_OK(hipEventCreateWithFlags(&load_ev_[i], hipEventDisableTiming));
      std::fprintf(stderr,
                   "deepseek_v41 expert_store: %d layers x %d experts, cache %.2f GiB, sidecar %s (%s)\n", n_layers_,
                   n_experts_, static_cast<double>(arena_cap) / (1024.0 * 1024.0 * 1024.0), settings_.store_dir.c_str(),
                   direct_ ? "O_DIRECT" : "buffered");
    } catch (...) {
      Cleanup();
      throw;
    }
  }

  ~Dsv41ExpertStore() {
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

  const Dsv41DeviceExpert* DeviceTable() const noexcept { return d_table_; }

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

    ++epoch_;
    for (int id : uniq) protected_epoch_[Index(layer, id)] = epoch_;

    std::vector<Miss> misses;
    misses.reserve(uniq.size());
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
          Touch(idx);
          continue;
        }
        ++call_misses;
        ++misses_;
        const auto& rec = records_[idx];
        uint64_t off = AllocBlock(static_cast<size_t>(rec.length));
        while (off == kNoOffset) {
          try {
            EvictOne();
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
      // Double-buffered load pipeline: pread the next record into the other aligned buffer while the
      // previous hipMemcpyAsync is still transferring on the dedicated load stream.
      for (size_t j = 0; j < misses.size(); ++j) {
        const int b = static_cast<int>(j & 1u);
        if (j >= 2) HIP_OK(hipEventSynchronize(load_ev_[b]));
        uint8_t* buf = b ? stage2_ : stage_;
        const auto& m = misses[j];
        ReadExact(buf, static_cast<size_t>(m.len), m.file_off);
        HIP_OK(hipMemcpyAsync(arena_ + m.off, buf, static_cast<size_t>(m.len), hipMemcpyHostToDevice, load_stream_));
        HIP_OK(hipEventRecord(load_ev_[b], load_stream_));
      }
      if (!misses.empty()) HIP_OK(hipStreamSynchronize(load_stream_));
      for (auto& m : misses) {
        Touch(m.idx);
        auto& ent = entries_[m.idx];
        ent.resident = 1;
        ent.arena_off = m.off;
        bytes_read_ += m.len;
        ++loads_;
      }

      std::memset(table_host_, 0, sizeof(Dsv41DeviceExpert) * static_cast<size_t>(n_experts_));
      for (int id : uniq) {
        const uint32_t idx = Index(layer, id);
        Dsv41DeviceExpert ex;
        const auto& rec = records_[idx];
        uint8_t* base = arena_ + entries_[idx].arena_off;
        SetLinear(ex.w1, rec.p[0], hidden_, inter_, base);
        SetLinear(ex.w2, rec.p[1], inter_, hidden_, base);
        SetLinear(ex.w3, rec.p[2], hidden_, inter_, base);
        table_host_[static_cast<size_t>(id)] = ex;
      }
      HIP_OK(hipMemcpyAsync(d_table_, table_host_, sizeof(Dsv41DeviceExpert) * static_cast<size_t>(n_experts_),
                            hipMemcpyHostToDevice, compute_stream));
    } catch (...) {
      // Every miss that did not reach the resident state must return its arena block. The init
      // has not marked any misses resident before the load pipeline succeeds, and the commit
      // loop marks each entry only after Touch succeeds.
      if (!misses.empty()) {
        if (load_stream_) (void)hipStreamSynchronize(load_stream_);
        for (const auto& m : misses) {
          auto& ent = entries_[m.idx];
          if (ent.resident) continue;
          if (ent.arena_off == m.off) ent.arena_off = 0;
          FreeBlock(m.off, static_cast<size_t>(m.len));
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
  };

  struct Miss {
    uint32_t idx;
    uint64_t off;
    uint64_t len;
    uint64_t file_off;
  };

  static uint64_t Align256(uint64_t n) noexcept { return (n + 255ull) & ~255ull; }

  uint32_t Index(int layer, int expert) const noexcept {
    return static_cast<uint32_t>(layer * n_experts_ + expert);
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

  void Cleanup() noexcept {
    for (int i = 0; i < 2; ++i) {
      if (load_ev_[i]) {
        HIP_OK_CLEANUP(hipEventDestroy(load_ev_[i]));
        load_ev_[i] = nullptr;
      }
    }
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
      HIP_OK_CLEANUP(hipFree(arena_));
      arena_ = nullptr;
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
    std::ifstream in(path);
    if (!in) throw std::runtime_error("deepseek_v41 expert_store: cannot open " + path);
    const std::string expected_fingerprint = Dsv41CheckpointFingerprint(settings_.checkpoint_dir);
    static constexpr const char* kColumns =
        "layer\texpert\toffset\tlength\t"
        "w1_k\tw1_tiles_off\tw1_tiles_bytes\tw1_in_off\tw1_in_bytes\tw1_out_off\tw1_out_bytes\t"
        "w2_k\tw2_tiles_off\tw2_tiles_bytes\tw2_in_off\tw2_in_bytes\tw2_out_off\tw2_out_bytes\t"
        "w3_k\tw3_tiles_off\tw3_tiles_bytes\tw3_in_off\tw3_in_bytes\tw3_out_off\tw3_out_bytes";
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
            expect_meta("version") != "2" ||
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
      if (f.size() != 25) throw std::runtime_error("deepseek_v41 expert_store: bad manifest row in " + path);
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

  uint64_t AllocBlock(size_t bytes) {
    const uint64_t need = Align256(bytes);
    auto best = free_.end();
    for (auto it = free_.begin(); it != free_.end(); ++it) {
      if (it->second >= need && (best == free_.end() || it->second < best->second)) best = it;
    }
    if (best == free_.end()) return kNoOffset;
    const uint64_t off = best->first;
    const uint64_t sz = best->second;
    free_.erase(best);
    if (sz > need) free_.emplace(off + need, sz - need);
    return off;
  }

  void FreeBlock(uint64_t off, size_t bytes) {
    uint64_t sz = Align256(bytes);
    auto next = free_.lower_bound(off);
    if (next != free_.begin()) {
      auto prev = std::prev(next);
      if (prev->first + prev->second == off) {
        off = prev->first;
        sz += prev->second;
        free_.erase(prev);
      }
    }
    if (next != free_.end() && off + sz == next->first) {
      sz += next->second;
      free_.erase(next);
    }
    free_.emplace(off, sz);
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
    uint64_t cursor = 0;
    for (const auto& b : blocks) {
      const uint64_t new_off = cursor;
      const uint64_t aligned_len = Align256(b.len);
      if (new_off > arena_cap_ || aligned_len > arena_cap_ - new_off) {
        throw std::runtime_error("deepseek_v41 expert_store: compaction exceeds arena");
      }
      if (b.off != new_off && !b.miss) {
        if (b.len > stage_cap_) throw std::runtime_error("deepseek_v41 expert_store: compaction staging too small");
        HIP_OK(hipMemcpy(stage_, arena_ + b.off, static_cast<size_t>(b.len), hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(arena_ + new_off, stage_, static_cast<size_t>(b.len), hipMemcpyHostToDevice));
      }
      if (b.miss) misses[b.miss_index].off = new_off;
      entries_[b.idx].arena_off = new_off;
      cursor = new_off + aligned_len;
    }
    free_.clear();
    if (cursor < arena_cap_) free_.emplace(cursor, static_cast<uint64_t>(arena_cap_) - cursor);
  }

  void EvictOne() {
    for (auto it = lru_.begin(); it != lru_.end(); ++it) {
      const uint32_t idx = *it;
      if (protected_epoch_[idx] == epoch_) continue;
      auto& ent = entries_[idx];
      FreeBlock(ent.arena_off, static_cast<size_t>(records_[idx].length));
      ent.resident = 0;
      ent.arena_off = 0;
      in_lru_[idx] = 0;
      lru_.erase(it);
      ++evictions_;
      return;
    }
    throw std::runtime_error("deepseek_v41 expert_store: cache exhausted with no evictable expert");
  }

  void Touch(uint32_t idx) {
    if (in_lru_[idx]) lru_.erase(lru_iter_[idx]);
    lru_.push_back(idx);
    lru_iter_[idx] = std::prev(lru_.end());
    in_lru_[idx] = 1;
  }

  void SwitchToBuffered() {
    if (!direct_) return;
    const std::string bin = settings_.store_dir + "/experts.bin";
    const int new_fd = ::open(bin.c_str(), O_RDONLY | O_CLOEXEC);
    if (new_fd < 0) {
      throw std::runtime_error("deepseek_v41 expert_store: cannot reopen " + bin + " buffered: " +
                               std::strerror(errno));
    }
    ::close(fd_);
    fd_ = new_fd;
    direct_ = false;
  }

  void ReadExact(uint8_t* dst, size_t n, uint64_t off) {
    size_t done = 0;
    while (done < n) {
      const size_t want = n - done;
      const ssize_t got = ::pread(fd_, dst + done, want, static_cast<off_t>(off + done));
      if (got < 0 && errno == EINTR) continue;
      if (got < 0 && errno == EINVAL && direct_) {
        SwitchToBuffered();
        continue;
      }
      if (got < 0) {
        throw std::runtime_error(std::string("deepseek_v41 expert_store: pread failed: ") + std::strerror(errno));
      }
      if (got == 0) {
        throw std::runtime_error("deepseek_v41 expert_store: unexpected EOF at offset " +
                                 std::to_string(off + done));
      }
      done += static_cast<size_t>(got);
      // O_DIRECT requires aligned offset, length and buffer on every call. After a short read,
      // switch to buffered I/O for the remainder rather than retrying at an unaligned offset.
      if (direct_ && static_cast<size_t>(got) < want) SwitchToBuffered();
    }
  }

  Dsv41ExpertStreamSettings settings_;
  int n_layers_ = 0;
  int n_experts_ = 0;
  int hidden_ = 0;
  int inter_ = 0;
  std::vector<Dsv41ExpertRecord> records_;
  std::vector<Entry> entries_;
  std::vector<uint32_t> protected_epoch_;
  std::vector<uint8_t> in_lru_;
  std::vector<std::list<uint32_t>::iterator> lru_iter_;
  std::list<uint32_t> lru_;
  std::map<uint64_t, uint64_t> free_;
  uint32_t epoch_ = 0;
  int fd_ = -1;
  bool direct_ = false;
  uint8_t* arena_ = nullptr;
  size_t arena_cap_ = 0;
  Dsv41DeviceExpert* d_table_ = nullptr;
  Dsv41DeviceExpert* table_host_ = nullptr;
  bool table_host_pinned_ = false;
  uint8_t* stage_ = nullptr;
  uint8_t* stage2_ = nullptr;
  bool stage_pinned_ = false;
  bool stage2_pinned_ = false;
  size_t stage_cap_ = 0;
  hipStream_t load_stream_ = nullptr;
  hipEvent_t load_ev_[2] = {nullptr, nullptr};
  uint64_t max_record_ = 0;
  std::mutex mu_;

  uint64_t hits_ = 0;
  uint64_t misses_ = 0;
  uint64_t loads_ = 0;
  uint64_t evictions_ = 0;
  uint64_t bytes_read_ = 0;
  double load_ms_ = 0.0;
};

}  // namespace crucible::deepseekv41
