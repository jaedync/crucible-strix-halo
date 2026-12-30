#pragma once

#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <limits>
#include <memory>
#include <sys/stat.h>
#include <unistd.h>
#include <utility>
#include <vector>

#include "../../exl3/host_exl3.h"
#include "schema.h"

namespace crucible::hy4flash {

using EngramRow = std::array<float, kChannels>;
using EngramRows = std::array<EngramRow, kEngramHeads>;
using TokenWindow = std::array<int, 3>;  // current, previous, oldest; left pad with kPad
using Multipliers = std::array<uint64_t, 3>;
using RowIds = std::array<uint64_t, kEngramHeads>;
inline constexpr int kPackedWords = 1 + kChannels / 4;
inline constexpr int PackedWordsForK(int k) noexcept { return 1 + (kChannels * k) / 16; }

struct EngramHash {
  Moduli primes;
  Multipliers multipliers;
  std::vector<int32_t> map;

  TokenWindow Map(const TokenWindow& tokens) const {
    TokenWindow result;
    for (size_t i = 0; i < tokens.size(); ++i) {
      const int id = tokens[i];
      Require(id >= 0 && id < kVocab, "token");
      result[i] = map.at(size_t(id) < map.size() ? id : kPad);
    }
    return result;
  }

  RowIds Rows(const TokenWindow& tokens) const {
    const auto ids = Map(tokens);
    const uint64_t two = ids[0] * multipliers[0] ^ ids[1] * multipliers[1];
    const uint64_t three = two ^ ids[2] * multipliers[2];
    RowIds result;
    uint64_t base = 0;
    for (int h = 0; h < kEngramHeads; ++h) {
      result[h] = base + (h < 8 ? two : three) % primes[h];
      base += primes[h];
    }
    return result;
  }
};

inline EngramHash MakeHash(const Hy4FlashConfig& cfg, size_t slot, std::vector<int32_t> map) {
  Require(map.size() > kPad && map.size() <= kVocab, "lookup_table length");
  const auto [lo, hi] = std::minmax_element(map.begin(), map.end());
  Require(*lo >= 0 && *hi < kVocab, "lookup_table range");
  const uint64_t bound = INT64_MAX / (uint64_t(*hi) + 1) / 2;
  engram::NumPyPcg64 rng(10007 * (kEngramLayers.at(slot) + 1));
  Multipliers multipliers;
  for (auto& m : multipliers) m = rng.BoundedU64(bound) * 2 + 1;
  for (auto p : cfg.primes.at(slot)) Require(p > 0 && p <= 10313201, "Engram modulus");
  return {cfg.primes[slot], multipliers, std::move(map)};
}

// Unlike GEMM tiles, these are 96-symbol tail-biting rings. Each state ends at the current nibble.
inline EngramRow DecodeK4(const uint16_t* words, const EngramRow& bias) {
  const float scale = exl3_host::HalfBitsToF32(words[0]);
  auto symbol = [&](int i) { return (words[1 + i / 4] >> (4 * (i % 4))) & 15; };
  EngramRow row;
  for (int i = 0; i < kChannels; ++i) {
    unsigned state = 0;
    for (int j = 0; j < 4; ++j) state |= symbol((i + kChannels - j) % kChannels) << (4 * j);
    row[i] = exl3_host::DecodeMul1State(state) * scale + bias[i];
  }
  return row;
}

inline EngramRow DecodeK3(const uint16_t* words, const EngramRow& bias) {
  const float scale = exl3_host::HalfBitsToF32(words[0]);
  const uint16_t* stream = words + 1;
  constexpr int kStreamWords = (kChannels * 3) / 16;
  uint32_t sym[kChannels];
  for (int i = 0; i < kChannels; ++i) {
    const int bit = i * 3;
    const int w = bit >> 4;
    const int sh = bit & 15;
    const int w_next = (w + 1 == kStreamWords) ? 0 : (w + 1);
    const uint32_t win = uint32_t(stream[w]) | (uint32_t(stream[w_next]) << 16);
    sym[i] = (win >> sh) & 7u;
  }
  EngramRow row;
  for (int i = 0; i < kChannels; ++i) {
    unsigned state = 0;
    for (int j = 0; j < 6; ++j) state |= sym[(i + kChannels - j) % kChannels] << (3 * j);
    row[i] = exl3_host::DecodeMul1State(state & 0xFFFFu) * scale + bias[i];
  }
  return row;
}

inline EngramRow DecodePacked(const uint16_t* words, int k, const EngramRow& bias) {
  return k == 3 ? DecodeK3(words, bias) : DecodeK4(words, bias);
}

inline uint64_t CheckedEngramRowOffset(uint64_t row, int width) {
  Require(width > 0, "Engram row width");
  const uint64_t row_bytes = uint64_t(width) * 2ULL;
  Require(row <= std::numeric_limits<uint64_t>::max() / row_bytes, "Engram row offset");
  return row * row_bytes;
}

inline EngramRow ReadRow(st::Checkpoint& file, const std::string& name, uint64_t row,
                         bool packed, const EngramRow& bias) {
  const auto& info = file.Info(name);
  int packed_k = 4;
  if (packed && info.shape.size() == 2 && info.shape[1] == PackedWordsForK(3)) packed_k = 3;
  const int width = packed ? PackedWordsForK(packed_k) : kChannels;
  const uint64_t byte_offset = CheckedEngramRowOffset(row, width);
  Require(info.dtype == (packed ? "I16" : "BF16") && info.shape.size() == 2 && info.shape[1] == width &&
          info.shape[0] > 0 && row < uint64_t(info.shape[0]), name);
  std::array<uint16_t, kChannels> words;
  file.ReadRange(name, byte_offset, words.data(), size_t(width) * 2);
  if (packed) return DecodePacked(words.data(), packed_k, bias);
  EngramRow values;
  std::transform(words.begin(), words.end(), values.begin(), exl3_host::Bf16BitsToF32);
  return values;
}

namespace engram_detail {

struct ScopedFd {
  int fd = -1;
  uint64_t size = 0;

  ScopedFd() = default;
  explicit ScopedFd(const std::filesystem::path& path) {
    // Omit O_NOFOLLOW so Hugging Face snapshot symlinks to ../../blobs/<sha256> remain valid.
    fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK);
    if (fd < 0) {
      throw std::runtime_error("Hy4.1: cannot open " + path.filename().string() + ": " + std::strerror(errno));
    }
    struct stat sb{};
    if (::fstat(fd, &sb) != 0 || !S_ISREG(sb.st_mode) || sb.st_size < 8) {
      ::close(fd);
      fd = -1;
      throw std::runtime_error("Hy4.1: invalid Engram regular file: " + path.filename().string());
    }
    size = uint64_t(sb.st_size);
  }
  ~ScopedFd() {
    if (fd >= 0) ::close(fd);
  }
  ScopedFd(const ScopedFd&) = delete;
  ScopedFd& operator=(const ScopedFd&) = delete;
  ScopedFd(ScopedFd&& o) noexcept : fd(o.fd), size(o.size) {
    o.fd = -1;
    o.size = 0;
  }
  ScopedFd& operator=(ScopedFd&& o) noexcept {
    if (this != &o) {
      if (fd >= 0) ::close(fd);
      fd = o.fd;
      size = o.size;
      o.fd = -1;
      o.size = 0;
    }
    return *this;
  }
};

inline void PreadExact(int fd, uint64_t offset, void* dst, size_t bytes, const char* what = "Engram data") {
  constexpr uint64_t kMaxOff = uint64_t(std::numeric_limits<off_t>::max());
  auto* out = static_cast<uint8_t*>(dst);
  size_t done = 0;
  while (done < bytes) {
    Require(offset <= kMaxOff && uint64_t(done) <= kMaxOff - offset, what);
    const uint64_t pos = offset + uint64_t(done);
    const ssize_t got = ::pread(fd, out + done, bytes - done, off_t(pos));
    if (got < 0) {
      if (errno == EINTR) continue;
      throw std::runtime_error(std::string("Hy4.1: ") + what + " read failed: " + std::strerror(errno));
    }
    if (got == 0) throw std::runtime_error(std::string("Hy4.1: unexpected EOF in ") + what);
    done += size_t(got);
  }
}

inline std::string ReadHeaderJson(const ScopedFd& f, uint64_t max_header) {
  Require(f.size >= 8, "Engram header");
  uint8_t len8[8];
  PreadExact(f.fd, 0, len8, sizeof(len8), "Engram header");
  uint64_t size = 0;
  for (int i = 7; i >= 0; --i) size = (size << 8) | len8[i];
  Require(size > 0 && size <= max_header && size <= f.size - 8, "Engram header");
  std::string json(size_t(size), '\0');
  PreadExact(f.fd, 8, json.data(), size_t(size), "Engram header");
  return json;
}

class ShardFile {
 public:
  ShardFile(const std::filesystem::path& path, uint64_t max_header)
      : fd_(path), json_(ReadHeaderJson(fd_, max_header)), data_begin_(8 + json_.size()), fields_(json_) {}
  ShardFile(const ShardFile&) = delete;
  ShardFile& operator=(const ShardFile&) = delete;

  int Fd() const noexcept { return fd_.fd; }
  const config::Fields& Fields() const noexcept { return fields_; }
  bool Has(const std::string& name) const { return fields_.Has(name); }

  uint64_t Bind(const std::string& name, const char* dtype, const std::vector<int64_t>& shape, uint64_t bytes) {
    const config::Fields tensor(fields_.Get(name));
    tensor.Text("dtype", dtype);
    tensor.List("shape", shape);
    const auto offsets = tensor.Reader("data_offsets").IntArray();
    Require(offsets.size() == 2 && offsets[0] >= 0 && offsets[1] >= offsets[0] &&
            uint64_t(offsets[1]) <= fd_.size - data_begin_ &&
            uint64_t(offsets[1] - offsets[0]) == bytes, name);
    const uint64_t b = uint64_t(offsets[0]);
    const uint64_t e = uint64_t(offsets[1]);
    for (const auto& [rb, re] : ranges_) {
      Require(e <= rb || re <= b, "overlapping Engram tensors");
    }
    ranges_.emplace_back(b, e);
    return data_begin_ + b;
  }

  void Read(const std::string& name, const char* dtype, const std::vector<int64_t>& shape, void* dst, size_t bytes) {
    const uint64_t offset = Bind(name, dtype, shape, uint64_t(bytes));
    PreadExact(fd_.fd, offset, dst, bytes, "Engram tensor");
  }

 private:
  ScopedFd fd_;
  std::string json_;
  uint64_t data_begin_ = 0;
  config::Fields fields_;  // Views into json_; ShardFile is non-movable.
  std::vector<std::pair<uint64_t, uint64_t>> ranges_;
};

}  // namespace engram_detail

inline int CheckTableMetadataFields(const config::Fields& header, const Hy4FlashConfig& cfg) {
  const config::Fields metadata(header.Get("__metadata__"));
  metadata.Text("format", "exl3_ngram_trellis");
  metadata.Text("version", "1");
  const std::string ks = metadata.Reader("K").Str();
  Require(ks == "3" || ks == "4", "K");
  const int k = ks[0] - '0';
  metadata.Text("codebook", "mul1");
  metadata.Text("row_dim", std::to_string(kChannels));
  int64_t total = 0;
  for (size_t slot = 0; slot < kEngramLayers.size(); ++slot) total += cfg.Rows(slot);
  metadata.Text("rows", std::to_string(total));
  return k;
}

inline void CheckTableMetadata(const std::filesystem::path& path, const Hy4FlashConfig& cfg) {
  const engram_detail::ScopedFd f(path);
  const std::string json = engram_detail::ReadHeaderJson(f, 1u << 20);
  const config::Fields header(json);
  CheckTableMetadataFields(header, cfg);
}

class EngramTable {
 public:
  // Only four official shards are needed. Header mappings stay on the host.
  EngramTable(st::Checkpoint& backbone, const Hy4FlashConfig& cfg, const std::filesystem::path& root,
              const std::filesystem::path& bf16_dir = {})
      : packed_(bf16_dir.empty()) {
    if (packed_) {
      auto shard = std::make_unique<engram_detail::ShardFile>(root / "ngram_embedding.safetensors", 1u << 20);
      packed_k_ = CheckTableMetadataFields(shard->Fields(), cfg);
      shards_.push_back(std::move(shard));
    } else {
      for (auto shard : {"00102", "00072", "00040", "00001"}) {
        shards_.push_back(std::make_unique<engram_detail::ShardFile>(
            bf16_dir / (std::string("model-") + shard + "-of-00132.safetensors"), 64u << 20));
      }
    }
    for (size_t i = 0; i < layers_.size(); ++i) {
      const auto layer = "model.layers." + std::to_string(kEngramLayers[i]) + ".engram_layer.";
      const auto key = layer + "multi_head_embedding.embedding.";
      auto& data = layers_[i];
      data.name = key + (packed_ ? "trellis" : "weight");
      const int width = packed_ ? PackedWordsForK(packed_k_) : kChannels;
      const int64_t row_count = cfg.Rows(i);
      Require(row_count > 0, data.name);
      const uint64_t total_bytes = CheckedEngramRowOffset(uint64_t(row_count), width);
      engram_detail::ShardFile& shard = FindShard(data.name);
      data.fd = shard.Fd();
      data.rows = uint64_t(row_count);
      data.offset = shard.Bind(data.name, packed_ ? "I16" : "BF16", {row_count, width}, total_bytes);
      backbone.Require(layer + "lookup_table", {"I32"}, {kVocab});
      std::vector<int32_t> map(kVocab);
      backbone.ReadBytes(layer + "lookup_table", map.data(), map.size() * sizeof(int32_t));
      data.hash = MakeHash(cfg, i, std::move(map));
      if (packed_) CheckAux(shard, key, data);
    }
  }

  EngramRows Lookup(size_t slot, const TokenWindow& window) {
    const auto& data = layers_.at(slot);
    const auto ids = data.hash.Rows(window);
    const int width = packed_ ? PackedWordsForK(packed_k_) : kChannels;
    EngramRows rows;
    for (int h = 0; h < kEngramHeads; ++h) {
      Require(ids[h] < data.rows, data.name);
      const uint64_t row_off = CheckedEngramRowOffset(ids[h], width);
      std::array<uint16_t, kChannels> words;
      engram_detail::PreadExact(data.fd, data.offset + row_off, words.data(), size_t(width) * 2, "Engram row");
      if (packed_) {
        rows[h] = DecodePacked(words.data(), packed_k_, data.bias[h]);
      } else {
        std::transform(words.begin(), words.end(), rows[h].begin(), exl3_host::Bf16BitsToF32);
      }
    }
    return rows;
  }

 private:
  struct Layer {
    EngramHash hash;
    std::string name;
    int fd = -1;
    uint64_t offset = 0;
    uint64_t rows = 0;
    EngramRows bias{};
  };

  engram_detail::ShardFile& FindShard(const std::string& name) {
    engram_detail::ShardFile* found = nullptr;
    for (const auto& shard : shards_) {
      if (shard->Has(name)) {
        Require(found == nullptr, "duplicate " + name);
        found = shard.get();
      }
    }
    Require(found != nullptr, name);
    return *found;
  }

  void CheckAux(engram_detail::ShardFile& shard, const std::string& key, Layer& data) {
    Moduli sizes, offsets;
    Multipliers multipliers;
    std::array<uint16_t, kEngramHeads * kChannels> bias;
    const auto read = [&](const std::string& suffix, auto& values) {
      shard.Read(key + suffix, "I64", {int64_t(values.size())}, values.data(), sizeof(values));
    };
    read("head_vocab_sizes", sizes);
    read("head_offsets", offsets);
    read("layer_multipliers", multipliers);
    Require(sizes == data.hash.primes && multipliers == data.hash.multipliers, key + "hash parameters");
    shard.Read(key + "head_bias", "F16", {kEngramHeads, kChannels}, bias.data(), sizeof(bias));
    int64_t base = 0;
    for (int h = 0; h < kEngramHeads; ++h) {
      Require(offsets[h] == base, key + "head_offsets");
      base += sizes[h];
      for (int j = 0; j < kChannels; ++j)
        data.bias[h][j] = exl3_host::HalfBitsToF32(bias[h * kChannels + j]);
    }
  }

  bool packed_;
  int packed_k_ = 4;
  std::vector<std::unique_ptr<engram_detail::ShardFile>> shards_;
  std::array<Layer, 4> layers_;
};

}  // namespace crucible::hy4flash
