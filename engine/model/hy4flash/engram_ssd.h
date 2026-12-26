// NVMe Engram. The model owns one reader and one prefetch pool, in that order.
// Only the owner publishes passes. Workers share immutable descriptors and a striped row cache.
#pragma once

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include "../../layers/engram_prefetch.h"
#include "../../layers/engram_row_cache.h"
#include "../../runtime/sha256.h"
#ifdef __HIPCC__
#include "../deepseekv41/pinned_host_buf.h"
#endif
#include "device_layout.h"
#include "engram.h"

namespace crucible::hy4flash {

// Build windows from a local copy of each slot's committed history. A rejected
// suffix never enters the checkpoint. Neither padding, images nor EOS reset it.
inline TokenWindow Hy4EngramWindow(Hy4EngramHistory& history, int32_t token) {
  if (token < 0 || token >= kVocab) throw std::invalid_argument("Hy4.1: invalid Engram token");
  const TokenWindow window{token, history.previous, history.older};
  history.Advance(token);
  return window;
}

namespace engram_ssd {
using Path = std::filesystem::path;
using PackedCache = engram::RawRowCache<50>;
using DenseCache = engram::RawRowCache<192>;
static_assert(sizeof(PackedCache) <= (254u << 20) && sizeof(DenseCache) <= (254u << 20));
static_assert(sizeof(PackedCache::Row) == 2 * kPackedWords && sizeof(DenseCache::Row) == 2 * kChannels);
static_assert(sizeof(off_t) >= 8 && std::endian::native == std::endian::little);

struct Counters {
  std::atomic<uint64_t> hits{}, pread_calls{}, pread_bytes{}, advice_calls{};
};

inline void PreadExact(int fd, uint64_t offset, void* dst, size_t bytes, Counters* io = nullptr) {
  auto* out = static_cast<uint8_t*>(dst);
  for (size_t done = 0; done < bytes;) {
    if (io) io->pread_calls.fetch_add(1, std::memory_order_relaxed);
    const ssize_t got = ::pread(fd, out + done, bytes - done, off_t(offset + done));
    if (got < 0 && errno == EINTR) continue;
    if (got < 0) throw std::system_error(errno, std::generic_category(), "Hy4.1: Engram pread");
    if (got == 0) throw std::runtime_error("Hy4.1: unexpected EOF in Engram data");
    if (io) io->pread_bytes.fetch_add(uint64_t(got), std::memory_order_relaxed);
    done += size_t(got);
  }
}

// Do not print the parent directory of a private sidecar in a load error.
inline std::filesystem::file_status Status(const Path& path) {
  std::error_code ec;
  const auto status = std::filesystem::symlink_status(path, ec);
  if (ec && ec != std::errc::no_such_file_or_directory)
    throw std::system_error(ec, "Hy4.1: stat " + path.filename().string());
  return status;
}

struct File {
  int fd;
  explicit File(const Path& path, bool external = false)
      : fd(::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK | (external ? O_NOFOLLOW : 0))) {
    if (fd < 0) {
      const int error = errno;
      throw std::system_error(error, std::generic_category(), "Hy4.1: open " + path.filename().string());
    }
  }
  File(const File&) = delete;
  File& operator=(const File&) = delete;
  ~File() { ::close(fd); }

  uint64_t Size() const {
    struct stat sb{};
    Require(::fstat(fd, &sb) == 0 && S_ISREG(sb.st_mode) && sb.st_size > 0, "Engram file");
    return uint64_t(sb.st_size);
  }

  std::string Text(uint64_t offset, size_t bytes) const {
    std::string text(bytes, '\0');
    PreadExact(fd, offset, text.data(), bytes);
    return text;
  }
};

// st::Checkpoint::Info maps the shard, even with NoMappedReads. Use only its
// index. Parse the bounded header and validate each range before binding it.
class Shard {
 public:
  explicit Shard(const Path& path, bool external = false)
      : file_(path, external), size_(file_.Size()), json_(Header()), fields_(json_) {}

  int Fd() const { return file_.fd; }
  const config::Fields& Fields() const { return fields_; }

  // Match CheckTableMetadata, but validate the header we already read. Reopening
  // the path could check the metadata of a different file after a replacement.
  void CheckPackedMetadata(const Hy4FlashConfig& cfg) const {
    Require(json_.size() <= (1u << 20), "Engram header size");
    const config::Fields metadata(fields_.Get("__metadata__"));
    metadata.Text("format", "exl3_ngram_trellis");
    metadata.Text("version", "1");
    metadata.Text("K", "4");
    metadata.Text("codebook", "mul1");
    metadata.Text("row_dim", std::to_string(kChannels));
    int64_t total = 0;
    for (int i = 0; i < kEngramLayerCount; ++i) total += cfg.Rows(i);
    metadata.Text("rows", std::to_string(total));
  }

  uint64_t Bind(const std::string& key, const char* dtype, const std::vector<int64_t>& shape, uint64_t bytes) {
    const config::Fields tensor(fields_.Get(key));
    tensor.Text("dtype", dtype);
    tensor.List("shape", shape);
    const auto offsets = tensor.Reader("data_offsets").IntArray();
    const uint64_t base = 8 + json_.size();
    Require(offsets.size() == 2 && offsets[0] >= 0 && offsets[1] >= offsets[0] &&
            uint64_t(offsets[1]) <= size_ - base && uint64_t(offsets[1] - offsets[0]) == bytes, key);
    for (const auto& [begin, end] : ranges_)
      Require(offsets[1] <= begin || end <= offsets[0], "overlapping Engram tensors");
    ranges_.emplace_back(offsets[0], offsets[1]);
    return base + uint64_t(offsets[0]);
  }

  void Read(const std::string& key, const char* dtype, const std::vector<int64_t>& shape, auto& dst) {
    const size_t bytes = dst.size() * sizeof(dst[0]);
    const auto offset = Bind(key, dtype, shape, bytes);
    PreadExact(Fd(), offset, dst.data(), bytes);
  }

 private:
  std::string Header() const {
    const int rc = ::posix_fadvise(Fd(), 0, 0, POSIX_FADV_RANDOM);
    if (rc) throw std::system_error(rc, std::generic_category(), "Hy4.1: Engram random access advice");
    uint64_t n;
    PreadExact(Fd(), 0, &n, sizeof(n));
    Require(n > 0 && n <= (64u << 20) && n + 8 <= size_, "Engram header size");
    return file_.Text(8, n);
  }

  File file_;
  uint64_t size_;
  std::string json_;
  config::Fields fields_;  // Views into json_.
  std::vector<std::pair<int64_t, int64_t>> ranges_;
};

inline std::string LayerKey(int i) {
  return "model.layers." + std::to_string(kEngramLayers[i]) + ".engram_layer.";
}
inline std::string TableKey(int i) { return LayerKey(i) + "multi_head_embedding.embedding."; }

struct Layout {
  bool packed = false, manifest = false;
  std::array<Path, kEngramLayerCount> files;
};

// Like the other NVMe packs, the manifest names local files, never URLs or
// paths. A partial manifest is an error even if a packed table is present.
inline Layout ReadManifest(const Path& root) {
  const File file(root / "external_engram.json", true);
  const auto size = file.Size();
  Require(size <= (64u << 10), "external_engram.json size");
  const auto json = file.Text(0, size);
  const config::Fields doc(json);
  auto sc = doc.Reader("weight_map");
  sc.Expect('{');
  std::map<std::string, std::string> names;
  while (!sc.Peek('}')) {
    auto key = sc.Str();
    sc.Expect(':');
    auto name = sc.Str();
    Require(name.ends_with(".safetensors") && name.front() != '.' && name.find("..") == std::string::npos &&
            name.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_.") ==
                std::string::npos && names.emplace(key, name).second, "external Engram shard or duplicate key");
    sc.Separator('}');
  }
  sc.Expect('}');
  Require(names.size() == kEngramLayerCount, "external Engram weight_map");
  Layout layout;
  layout.manifest = true;
  for (int i = 0; i < kEngramLayerCount; ++i) {
    const auto key = TableKey(i) + "weight";
    Require(names.contains(key), key);
    auto& path = layout.files[i];
    path = root / names.at(key);
    if (!std::filesystem::exists(Status(path))) {
      const auto nested = root / "external_engram";
      Require(std::filesystem::is_directory(Status(nested)), "external_engram directory");
      path = nested / names.at(key);
    }
  }
  return layout;
}

inline Layout Resolve(const Path& root, const Path& external) {
  Layout layout;
  if (!external.empty()) {
    constexpr std::array ids{"00102", "00072", "00040", "00001"};
    int found = 0;
    for (int i = 0; i < kEngramLayerCount; ++i) {
      auto& path = layout.files[i];
      path = external / (std::string("model-") + ids[i] + "-of-00132.safetensors");
      found += std::filesystem::exists(Status(path));
    }
    Require(found == 0 || found == kEngramLayerCount, "incomplete BF16 Engram directory");
    if (found) return layout;
  } else if (std::filesystem::exists(Status(root / "external_engram.json"))) {
    return ReadManifest(root);
  }
  layout.packed = true;
  layout.files.fill((external.empty() ? root : external) / "ngram_embedding.safetensors");
  return layout;
}

struct Layer {
  static constexpr int head_dim = kEngramHeadDim;
  int fd = -1;
  int64_t rows = 0;
  uint64_t offset = 0;
  EngramHash hash;
  Moduli offsets{};
  EngramRows bias{};

  void BindPacked(Shard& table, const std::string& key) {
    Moduli sizes;
    Multipliers multipliers;
    std::array<uint16_t, kEngramDim> values;
    table.Read(key + "head_vocab_sizes", "I64", {kEngramHeads}, sizes);
    table.Read(key + "head_offsets", "I64", {kEngramHeads}, offsets);
    table.Read(key + "layer_multipliers", "I64", {3}, multipliers);
    table.Read(key + "head_bias", "F16", {kEngramHeads, kChannels}, values);
    Require(sizes == hash.primes && multipliers == hash.multipliers, key + "hash parameters");
    int64_t base = 0;
    for (int h = 0; h < kEngramHeads; ++h) {
      Require(offsets[h] == base, key + "head_offsets");
      base += sizes[h];
      for (int j = 0; j < kChannels; ++j) bias[h][j] = exl3_host::HalfBitsToF32(values[h * kChannels + j]);
    }
    offset = table.Bind(key + "trellis", "I16", {rows, kPackedWords}, rows * sizeof(PackedCache::Row));
  }
};

// The token map comes from the backbone, not from the optional BF16 directory.
inline EngramHash ReadHash(const st::Checkpoint& index, const Hy4FlashConfig& cfg, int i,
                           std::map<Path, Shard>& backbone) {
  const auto key = LayerKey(i) + "lookup_table";
  Require(index.Has(key), key);
  const Path path = index.PathOf(index.IndexMap().at(key));
  auto& shard = backbone.try_emplace(path, path).first->second;
  const config::Fields tensor(shard.Fields().Get(key));
  const auto shape = tensor.Reader("shape").IntArray();
  Require(shape.size() == 1 && shape[0] > kPad && shape[0] <= kVocab, key);
  std::vector<int32_t> map(static_cast<size_t>(shape[0]));
  shard.Read(key, "I32", shape, map);
  return MakeHash(cfg, i, std::move(map));
}

}  // namespace engram_ssd

class Hy4EngramReader {
 public:
  struct RowStats {
    uint64_t hits, pread_calls, pread_bytes, advice_calls;
    size_t cache_bytes;
  };

  Hy4EngramReader(const Hy4FlashConfig& cfg, const std::filesystem::path& model_dir,
                  const std::filesystem::path& external_dir = {}, const st::Checkpoint* index = nullptr) {
    const auto layout = engram_ssd::Resolve(model_dir, external_dir);
    std::optional<st::Checkpoint> local;
    if (!index) index = &local.emplace(model_dir.string());
    std::map<engram_ssd::Path, engram_ssd::Shard> backbone;
    Sha256 digest;
    const uint8_t format = layout.packed ? 4 : 16;
    digest.Update(&format, sizeof(format));
    for (int i = 0; i < kEngramLayerCount; ++i) {
      auto& layer = layers_[i];
      layer.hash = engram_ssd::ReadHash(*index, cfg, i, backbone);
      const auto& map = layer.hash.map;
      const uint64_t entries = map.size();
      digest.Update(reinterpret_cast<const uint8_t*>(&entries), sizeof(entries));
      digest.Update(reinterpret_cast<const uint8_t*>(map.data()), entries * sizeof(int32_t));
      const auto& path = layout.files[i];
      auto& table = tables_.try_emplace(path, path, layout.manifest).first->second;
      layer.fd = table.Fd();
      layer.rows = cfg.Rows(i);
      const auto key = engram_ssd::TableKey(i);
      if (layout.packed) layer.BindPacked(table, key);
      else layer.offset = table.Bind(key + "weight", "BF16", {layer.rows, kChannels},
                                     layer.rows * sizeof(engram_ssd::DenseCache::Row));
    }
    const auto id = digest.Digest();
    std::memcpy(&hash_, id.data(), sizeof(hash_));
    if (layout.packed) {
      tables_.at(layout.files[0]).CheckPackedMetadata(cfg);
      packed_ = std::make_unique_for_overwrite<engram_ssd::PackedCache>();
    } else {
      dense_ = std::make_unique_for_overwrite<engram_ssd::DenseCache>();
    }
  }

  bool IsOpen() const noexcept { return packed_ || dense_; }
  bool Packed() const noexcept { return bool(packed_); }
  uint64_t Hash() const noexcept { return hash_; }
  const auto& Layers() const noexcept { return layers_; }

  // Count row reads, not header reads or physical NVMe commands. Drain first for a complete pass.
  RowStats Stats() const noexcept {
    return {io_.hits.load(std::memory_order_relaxed), io_.pread_calls.load(std::memory_order_relaxed),
            io_.pread_bytes.load(std::memory_order_relaxed), io_.advice_calls.load(std::memory_order_relaxed),
            Packed() ? sizeof(*packed_) : sizeof(*dense_)};
  }

  std::vector<int64_t> Hashes(std::span<const TokenWindow> windows) const {
    if (windows.empty() || windows.size() > kMaxPrefillRows) throw std::invalid_argument("Hy4.1: Engram pass size");
    std::vector<int64_t> hashes(windows.size() * kEngramLayerCount * kEngramHeads);
    auto dst = hashes.begin();
    for (const auto& window : windows) {
      // No reads for the masked residual. The device also masks the update after projection biases.
      if (window[0] == kPad || window[0] == kImage) {
        if (window[1] < 0 || window[1] >= kVocab || window[2] < 0 || window[2] >= kVocab)
          throw std::invalid_argument("Hy4.1: invalid Engram history");
        dst = std::fill_n(dst, kEngramLayerCount * kEngramHeads, kMasked);
        continue;
      }
      for (const auto& layer : layers_) {
        const auto ids = layer.hash.Rows(window);
        dst = std::copy(ids.begin(), ids.end(), dst);
      }
    }
    return hashes;
  }

  bool AdviseRow(int slot, int64_t row) const noexcept {
    if (slot < 0 || slot >= kEngramLayerCount) return false;
    if (row == kMasked) return true;
    const auto& layer = layers_[slot];
    if (row < 0 || row >= layer.rows) return false;
    if (Packed() ? packed_->Find(slot, row, nullptr) : dense_->Find(slot, row, nullptr)) return true;
    const size_t width = Packed() ? sizeof(engram_ssd::PackedCache::Row) : sizeof(engram_ssd::DenseCache::Row);
    io_.advice_calls.fetch_add(1, std::memory_order_relaxed);
    return ::posix_fadvise(layer.fd, off_t(layer.offset + row * width), off_t(width), POSIX_FADV_WILLNEED) == 0;
  }

  void LookupSingleRow(int slot, int64_t row, float* dst) const {
    const auto& layer = layers_.at(slot);
    if (!dst) throw std::invalid_argument("Hy4.1: null Engram row");
    if (row == kMasked) {
      std::fill_n(dst, kChannels, 0.f);
      return;
    }
    if (row < 0 || row >= layer.rows) throw std::out_of_range("Hy4.1: Engram row");
    if (Packed()) {
      const auto words = Read(*packed_, slot, row);
      const auto& offsets = layer.offsets;
      const auto h = std::upper_bound(offsets.begin(), offsets.end(), row) - offsets.begin() - 1;
      const auto values = DecodeK4(words.data(), layer.bias[h]);
      std::copy(values.begin(), values.end(), dst);
    } else {
      const auto words = Read(*dense_, slot, row);
      std::transform(words.begin(), words.end(), dst, exl3_host::Bf16BitsToF32);
    }
  }

 private:
  static constexpr int64_t kMasked = INT64_MIN;  // Staging only. Never store a sentinel in token history.

  template <size_t Bytes>
  std::array<uint16_t, Bytes / 2> Read(engram::RawRowCache<Bytes>& cache, int slot, int64_t row) const {
    typename engram::RawRowCache<Bytes>::Row raw;
    if (cache.Find(slot, row, &raw)) {
      io_.hits.fetch_add(1, std::memory_order_relaxed);
    } else {
      const auto& layer = layers_[slot];
      engram_ssd::PreadExact(layer.fd, layer.offset + row * Bytes, raw.data(), Bytes, &io_);
      cache.Insert(slot, row, raw);
    }
    return std::bit_cast<std::array<uint16_t, Bytes / 2>>(raw);
  }

  uint64_t hash_ = 0;
  std::map<engram_ssd::Path, engram_ssd::Shard> tables_;
  std::array<engram_ssd::Layer, kEngramLayerCount> layers_;
  std::unique_ptr<engram_ssd::PackedCache> packed_;
  std::unique_ptr<engram_ssd::DenseCache> dense_;
  mutable engram_ssd::Counters io_;
};

// The owner fences any pending DMA with engram::PrefetchDrainGuard before reuse.
// A pageable fallback needs PassWait::Pause around the synchronous host copy.
template <class Buffer>
class Hy4EngramStaging {
 public:
  static constexpr char kErrorPrefix[] = "hy4flash: ";
  using Pool = engram::EngramPrefetchPool<Buffer, kEngramHeads, kErrorPrefix>;
  explicit Hy4EngramStaging(const Hy4EngramReader& reader) : reader_(reader) {
    pool_.Start(&reader_, kEngramLayerCount, kEngramHeads, kEngramHeadDim);
  }
  Hy4EngramStaging(Hy4EngramReader&&) = delete;

  void EnqueuePass(std::span<const TokenWindow> windows, engram::PassKind pass) {
    pool_.EnqueuePass(reader_.Hashes(windows), int(windows.size()), pass);
  }
  const float* WaitSlot(int slot) const { return pool_.WaitSlot(slot); }
  bool Pinned(int slot) const { return pool_.Pinned(slot); }
  void DrainAll() const noexcept { pool_.DrainAll(); }

 private:
  const Hy4EngramReader& reader_;
  Pool pool_;
};

#ifdef __HIPCC__
using Hy4EngramPrefetch = Hy4EngramStaging<deepseekv41::Dsv41PinnedHostBuf>;
#else
struct Hy4HostBuf {
  std::vector<float> storage;
  float* ptr = nullptr;
  static constexpr bool pinned = false;
  void Resize(size_t bytes) {
    storage.resize(bytes / sizeof(float));
    ptr = storage.data();
  }
};
using Hy4EngramPrefetch = Hy4EngramStaging<Hy4HostBuf>;
#endif

}  // namespace crucible::hy4flash
