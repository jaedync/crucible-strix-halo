// Streaming NVMe SSD reader for DeepSeek-V4.1 Engram n-gram tables and indexed FP8 projections,
// exact NumPy PCG64 hash multiplier generator, prime bucket layout, NgramHashState, and FP8/FP4 helpers.
// Pure host C++20 with zero HIP dependency.
#pragma once

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "../../exl3/host_exl3.h"
#include "../../exl3/safetensors.h"
#include "../../gfx1151/fixed_read.h"
#include "../../layers/engram_hash.h"
#include "../../layers/engram_row_cache.h"
#include "config.h"

namespace crucible::deepseekv41 {

// The file that supplied the tensor offsets of a shard. Another inode or size at the same path is another file.
struct Dsv41ShardIdentity {
  dev_t dev = 0;
  ino_t ino = 0;
  off_t size = 0;
  bool valid = false;
  // An open O_PATH descriptor. While it is open, the filesystem cannot give the inode number to another file.
  std::shared_ptr<const detail::ScopedFd> pin = nullptr;
  static Dsv41ShardIdentity Of(const struct stat& sb) noexcept { return {sb.st_dev, sb.st_ino, sb.st_size, true}; }
  bool operator==(const Dsv41ShardIdentity& o) const noexcept {
    return dev == o.dev && ino == o.ino && size == o.size && valid == o.valid;
  }
};

// ---------------------------------------------------------------------------
// Exact FP8 E4M3FN, UE8M0FNU, and FP4 E2M1FN conversion & block quantization
// matching ds1214/inference/kernel.py and PyTorch float8/float4 dtypes.
// ---------------------------------------------------------------------------

inline float F8E8M0ToF32(uint8_t b) noexcept {
  uint32_t bits = 0;
  if (b == 0u) {
    bits = 0x00400000u;  // 2^-127 (subnormal float32)
  } else if (b == 255u) {
    bits = 0x7FC00000u;  // NaN
  } else {
    bits = static_cast<uint32_t>(b) << 23;
  }
  float out = 0.0f;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
}

inline float F8E4M3FnToF32(uint8_t b) noexcept {
  const uint32_t sign = static_cast<uint32_t>(b & 0x80u) << 24;
  const uint32_t exp = (b >> 3) & 0x0Fu;
  const uint32_t man = b & 0x07u;
  uint32_t bits = 0;
  if (exp == 0x0Fu && man == 0x07u) {
    bits = sign | 0x7FC00000u;  // NaN (no infinities in E4M3FN)
  } else if (exp == 0u) {
    if (man == 0u) {
      bits = sign;
    } else {
      int e = -6;
      uint32_t m = man;
      while ((m & 0x08u) == 0u) {
        m <<= 1;
        --e;
      }
      m &= 0x07u;
      bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 20);
    }
  } else {
    bits = sign | ((exp + 120u) << 23) | (man << 20);
  }
  float out = 0.0f;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
}

inline uint8_t F32ToF8E4M3Fn(float x) noexcept {
  if (std::isnan(x)) return 0x7Fu;
  const uint8_t sign = std::signbit(x) ? 0x80u : 0x00u;
  float ax = std::fabs(x);
  if (ax >= 448.0f) return static_cast<uint8_t>(sign | 0x7Eu);
  if (ax == 0.0f) return sign;
  // Nearest even among the 127 finite non-negative E4M3FN magnitudes.
  uint8_t best_code = 0;
  float best_err = ax;
  for (uint8_t code = 1; code <= 0x7Eu; ++code) {
    const float v = F8E4M3FnToF32(code);
    const float err = std::fabs(ax - v);
    if (err < best_err || (err == best_err && (code & 1u) == 0u)) {
      best_err = err;
      best_code = code;
    }
  }
  return static_cast<uint8_t>(sign | best_code);
}

inline float QuantizeDequantizeFp4Scalar(float x) noexcept {
  static constexpr float kFp4Mag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
  const float s = std::signbit(x) ? -1.0f : 1.0f;
  const float ax = std::fabs(x);
  int best = 0;
  float best_err = ax;
  for (int i = 1; i < 8; ++i) {
    const float err = std::fabs(ax - kFp4Mag[i]);
    if (err < best_err || (err == best_err && (i & 1) == 0)) {
      best_err = err;
      best = i;
    }
  }
  return s * kFp4Mag[best];
}

// IEEE-754 exact fast_round_scale from ds1214/inference/kernel.py: 2^ceil(log2(val)).
inline float FastRoundPow2Scale(float val) noexcept {
  uint32_t bits = 0;
  std::memcpy(&bits, &val, sizeof(bits));
  int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127;
  const uint32_t man = bits & 0x007FFFFFu;
  if (man != 0u) ++exp;
  if (exp < -126) exp = -126;
  if (exp > 127) exp = 127;
  const uint32_t out_bits = static_cast<uint32_t>(exp + 127) << 23;
  float out = 0.0f;
  std::memcpy(&out, &out_bits, sizeof(out));
  return out;
}

// Block-wise FP8 E4M3FN quant+dequant with UE8M0 power-of-2 scales (kernel.py act_quant inplace=True).
inline void ActQuantFp8Ue8m0Inplace(float* x, int n, int block_size = 32) noexcept {
  constexpr float kFp8Max = 448.0f;
  constexpr float kFp8MaxInv = 1.0f / kFp8Max;
  for (int base = 0; base < n; base += block_size) {
    const int len = std::min(block_size, n - base);
    float amax = 1e-4f;
    for (int i = 0; i < len; ++i) amax = std::max(amax, std::fabs(x[base + i]));
    const float scale = FastRoundPow2Scale(amax * kFp8MaxInv);
    for (int i = 0; i < len; ++i) {
      const float clamped = std::clamp(x[base + i] / scale, -kFp8Max, kFp8Max);
      const float q = F8E4M3FnToF32(F32ToF8E4M3Fn(clamped));
      x[base + i] = crucible::exl3_host::Bf16BitsToF32(crucible::exl3_host::F32ToBf16Bits(q * scale));
    }
  }
}

// Block-wise FP4 E2M1FN quant+dequant with UE8M0 (indexer) or E4M3FN (compressed KV) scales.
inline void Fp4ActQuantInplace(float* x, int n, int block_size, bool scale_e4m3) noexcept {
  constexpr float kFp4Max = 6.0f;
  constexpr float kFp4MaxInv = 1.0f / kFp4Max;
  const float min_amax = scale_e4m3 ? (6.0f * std::ldexp(1.0f, -9)) : (6.0f * std::ldexp(1.0f, -126));
  for (int base = 0; base < n; base += block_size) {
    const int len = std::min(block_size, n - base);
    float amax = min_amax;
    for (int i = 0; i < len; ++i) amax = std::max(amax, std::fabs(x[base + i]));
    const float scale = scale_e4m3 ? F8E4M3FnToF32(F32ToF8E4M3Fn(amax / kFp4Max))
                                   : FastRoundPow2Scale(amax * kFp4MaxInv);
    for (int i = 0; i < len; ++i) {
      const float clamped = std::clamp(x[base + i] / scale, -kFp4Max, kFp4Max);
      const float q = QuantizeDequantizeFp4Scalar(clamped);
      x[base + i] = crucible::exl3_host::Bf16BitsToF32(crucible::exl3_host::F32ToBf16Bits(q * scale));
    }
  }
}

// ---------------------------------------------------------------------------
// Exact NumPy SeedSequence + PCG64 multipliers & prime bucket layout
// matching ds1214/inference/engram.py bit-for-bit.
// ---------------------------------------------------------------------------

namespace engram_detail {

using engram::FindNextPrime;
using engram::IsPrime64;
using engram::NumPyPcg64;
using engram::NumPySeedSequenceGenerateU32;

}  // namespace engram_detail

struct EngramBucketLayout {
  int max_ngram_size = 1;
  int n_heads = 0;
  int head_dim = 0;
  std::vector<int> layer_ids;
  std::vector<int64_t> num_embeddings;
  // primes[layer_idx][col] where col = (ngram_idx * n_heads + head), ngram_idx in 0..max_ngram_size-2.
  std::vector<std::vector<int64_t>> primes;
  std::vector<std::vector<int64_t>> offsets;
  // multipliers[layer_idx][shift], shift in 0..max_ngram_size-1.
  std::vector<std::vector<int64_t>> multipliers;

  int NumLayers() const noexcept { return static_cast<int>(layer_ids.size()); }
  int NumHashCols() const noexcept { return (max_ngram_size > 1) ? ((max_ngram_size - 1) * n_heads) : 0; }
};

inline EngramBucketLayout BuildEngramBucketLayout(const DeepseekV41Config& cfg) {
  EngramBucketLayout layout;
  layout.max_ngram_size = cfg.geom.engram_max_ngram_size;
  layout.n_heads = cfg.geom.engram_n_heads;
  layout.head_dim = cfg.geom.engram_head_dim;
  layout.layer_ids = cfg.engram_layer_ids;
  layout.num_embeddings = cfg.engram_num_embeddings;
  if (layout.layer_ids.empty() || layout.max_ngram_size <= 1 || layout.n_heads <= 0) return layout;

  if (layout.layer_ids.size() != layout.num_embeddings.size() ||
      static_cast<int64_t>(layout.max_ngram_size - 1) * layout.n_heads > std::numeric_limits<int>::max()) {
    throw std::runtime_error("deepseek_v41 engram: invalid layer count or hash column count");
  }

  const int n_layers = layout.NumLayers();
  const int n_ngrams = layout.max_ngram_size - 1;
  const int n_cols = layout.NumHashCols();
  layout.primes.assign(static_cast<size_t>(n_layers), std::vector<int64_t>(static_cast<size_t>(n_cols), 0));
  layout.offsets.assign(static_cast<size_t>(n_layers), std::vector<int64_t>(static_cast<size_t>(n_cols), 0));
  layout.multipliers.assign(static_cast<size_t>(n_layers),
                            std::vector<int64_t>(static_cast<size_t>(layout.max_ngram_size), 0));

  std::unordered_set<int64_t> seen;
  for (int li = 0; li < n_layers; ++li) {
    int64_t cum = 0;
    for (int ng = 0; ng < n_ngrams; ++ng) {
      int64_t cur = static_cast<int64_t>(cfg.geom.engram_vocab_size) - 1;
      for (int h = 0; h < layout.n_heads; ++h) {
        cur = engram_detail::FindNextPrime(cur, seen);
        if (cur <= 0 || cum > std::numeric_limits<int64_t>::max() - cur) {
          throw std::runtime_error("deepseek_v41 engram: prime bucket sum exceeds int64");
        }
        const size_t col = static_cast<size_t>(ng * layout.n_heads + h);
        layout.primes[static_cast<size_t>(li)][col] = cur;
        layout.offsets[static_cast<size_t>(li)][col] = cum;
        cum += cur;
      }
    }
    if (cum > layout.num_embeddings[static_cast<size_t>(li)]) {
      throw std::runtime_error("deepseek_v41 engram: prime bucket sum exceeds engram_num_embeddings");
    }
  }

  const int64_t max_long = std::numeric_limits<int64_t>::max();
  const int64_t vocab_sz = std::max(1, cfg.geom.engram_compressed_vocab_size);
  const uint64_t mult_bound = static_cast<uint64_t>(std::max<int64_t>(1, (max_long / vocab_sz) / 2));
  for (int li = 0; li < n_layers; ++li) {
    const uint64_t seed = 10007ULL * static_cast<uint64_t>(layout.layer_ids[static_cast<size_t>(li)]);
    engram_detail::NumPyPcg64 rng(seed);
    for (int s = 0; s < layout.max_ngram_size; ++s) {
      layout.multipliers[static_cast<size_t>(li)][static_cast<size_t>(s)] =
          static_cast<int64_t>(rng.BoundedU64(mult_bound) * 2ULL + 1ULL);
    }
  }
  return layout;
}

// Test-only switch for synthetic checkpoints, which have no tokenizer.json: an empty token map then becomes
// `i % engram_compressed_vocab_size`. The server never sets it. On a real checkpoint that map sends every token to a wrong
// Engram row, and the output stays fluent, so nothing downstream reports the fault.
inline std::atomic<bool>& EngramIdentityMapForTest() noexcept {
  static std::atomic<bool> enabled{false};
  return enabled;
}

// Per-sequence Engram n-gram hash state across prefill and decode (matches engram.py::NgramHashState).
class EngramHashState {
 public:
  using History = std::vector<int32_t>;
  static constexpr int32_t kDead = -1;
  // The geometry check allows no longer context (max_position_embeddings). A session enforces its own, lower limit.
  static constexpr size_t kMaxPositions = size_t(1) << 24;

  EngramHashState() = default;

  void Init(const DeepseekV41Config& cfg, std::vector<int> token_map) {
    layout_ = BuildEngramBucketLayout(cfg);
    if (token_map.empty() && EngramIdentityMapForTest().load(std::memory_order_relaxed)) {
      const int v = std::max(cfg.geom.vocab_size, cfg.geom.engram_compressed_vocab_size);
      token_map.resize(static_cast<size_t>(v));
      for (int i = 0; i < v; ++i) token_map[static_cast<size_t>(i)] = i % std::max(1, cfg.geom.engram_compressed_vocab_size);
    }
    // A compressed id also selects the hash products, which fit in int64 only below the compressed vocabulary size.
    for (const int id : token_map) {
      if (id < 0 || id >= cfg.geom.engram_compressed_vocab_size) {
        throw std::out_of_range("deepseek_v41 engram: compressed token id out of range in token_map");
      }
    }
    token_map_ = std::move(token_map);
    const int pad_raw = cfg.geom.engram_pad_token_id;
    pad_id_ = (pad_raw >= 0 && static_cast<size_t>(pad_raw) < token_map_.size()) ? token_map_[static_cast<size_t>(pad_raw)] : 0;
    cache_.clear();
  }

  // False when the checkpoint has Engram layers but no token map is installed. A session refuses the request then;
  // sessions exist before the server sends the map, so Init itself accepts the empty map.
  bool Ready() const noexcept { return layout_.NumLayers() == 0 || !token_map_.empty(); }

  void Reset() noexcept { cache_.clear(); }
  void Truncate(size_t new_len) noexcept {
    if (cache_.size() > new_len) cache_.resize(new_len);
  }
  void ReserveHistory(size_t n) { cache_.reserve(n); }
  const History& Cache() const noexcept { return cache_; }
  void RestoreCache(const History& saved) { cache_ = saved; }
  const EngramBucketLayout& Layout() const noexcept { return layout_; }

  // Computes [seqlen][n_engram_layers][n_hash_cols] flat int64 hash IDs for tokens starting at start_pos.
  // token_mask (optional, length seqlen): 1 for text tokens, 0 for image-span tokens (cached as kDead).
  std::vector<int64_t> ComputeHashes(const std::vector<int>& input_ids, int start_pos,
                                     const std::vector<uint8_t>* token_mask = nullptr) {
    if (start_pos < 0) {
      throw std::invalid_argument("deepseek_v41 engram: start_pos must be non-negative");
    }
    if (token_mask != nullptr && token_mask->size() < input_ids.size()) {
      throw std::invalid_argument("deepseek_v41 engram: token_mask shorter than input_ids");
    }
    const size_t seqlen = input_ids.size();
    const int n_layers = layout_.NumLayers();
    const int n_cols = layout_.NumHashCols();
    const size_t max_ng = static_cast<size_t>(layout_.max_ngram_size);
    if (seqlen == 0 || n_layers == 0 || n_cols == 0) return {};
    if (!Ready()) {
      throw std::runtime_error("deepseek_v41 engram: no compressed token map is installed (set_engram_token_map)");
    }

    const size_t start = static_cast<size_t>(start_pos);
    if (start > kMaxPositions || seqlen > kMaxPositions - start) {
      throw std::out_of_range("deepseek_v41 engram: positions exceed the maximum context length");
    }
    const size_t row_hashes = static_cast<size_t>(n_layers) * static_cast<size_t>(n_cols);  // two int32 values
    if (row_hashes > std::numeric_limits<size_t>::max() / sizeof(int64_t) / seqlen) {
      throw std::overflow_error("deepseek_v41 engram: hash output size overflow");
    }
    std::vector<int64_t> out(seqlen * row_hashes, 0);
    if (cache_.size() < start + seqlen) cache_.resize(start + seqlen, kDead);
    for (size_t t = 0; t < seqlen; ++t) {
      const int raw = input_ids[t];
      if (raw < 0 || static_cast<size_t>(raw) >= token_map_.size()) {
        throw std::out_of_range("deepseek_v41 engram: token id out of compressed token_map range");
      }
      const bool alive = (token_mask == nullptr) || ((*token_mask)[t] != 0);
      cache_[start + t] = alive ? token_map_[static_cast<size_t>(raw)] : kDead;
    }

    std::vector<int64_t> lookback(max_ng, pad_id_);
    for (size_t t = 0; t < seqlen; ++t) {
      const size_t pos = start + t;
      bool blocked = false;
      for (size_t shift = 0; shift < max_ng; ++shift) {
        blocked = blocked || pos < shift || cache_[pos - shift] == kDead;
        lookback[shift] = blocked ? pad_id_ : cache_[pos - shift];
      }
      for (int li = 0; li < n_layers; ++li) {
        const auto& mults = layout_.multipliers[static_cast<size_t>(li)];
        const auto& primes = layout_.primes[static_cast<size_t>(li)];
        const auto& offsets = layout_.offsets[static_cast<size_t>(li)];
        // Rolling int64 XOR matches PyTorch int64 bitwise_xor and Euclidean/non-negative modulo
        // (both lookback >= 0 and mults > 0 and lookback * mults <= INT64_MAX, so values are strictly >= 0).
        int64_t rolling = lookback[0] * mults[0];
        const size_t base = t * row_hashes + static_cast<size_t>(li) * static_cast<size_t>(n_cols);
        for (size_t i = 1; i < max_ng; ++i) {
          rolling ^= (lookback[i] * mults[i]);
          for (int h = 0; h < layout_.n_heads; ++h) {
            const size_t col = (i - 1) * static_cast<size_t>(layout_.n_heads) + static_cast<size_t>(h);
            const int64_t p = primes[col];
            int64_t rem = rolling % p;
            if (rem < 0) rem += p;
            out[base + col] = rem + offsets[col];
          }
        }
      }
    }
    return out;
  }

 private:
  EngramBucketLayout layout_;
  std::vector<int> token_map_;
  int64_t pad_id_ = 0;
  History cache_;
};

namespace engram_detail {

// Preserve the FP8 row layout, set count and hash mapping of the original slab.
struct Fp8Row {
  uint8_t weight[256];
  uint8_t scale[8];
};
inline constexpr size_t kCacheBudget = (254u << 20) + 4096 * sizeof(std::mutex) + alignof(int64_t) - 1;
using RawRowCache = engram::RawRowCache<264, Fp8Row, kCacheBudget>;

}  // namespace engram_detail

// One owner opens, moves or closes the table only when all readers have stopped.
// Slots share checked shard descriptors and one raw row cache.
class EngramSsdTable {
 public:
  struct Range {
    int fd = -1;
    uint64_t offset = 0;
  };

  struct Projection {
    Range weight, scale, q, k;
    size_t rows = 0, cols = 0, norm_elems = 0;
    explicit operator bool() const noexcept { return weight.fd >= 0; }
  };

  struct LayerSlice {
    int layer_id = -1;
    int64_t rows = 0;
    int head_dim = 0;
    int scale_cols = 0;
    uint64_t weight_file_offset = 0;
    uint64_t scale_file_offset = 0;
    int weight_fd = -1, scale_fd = -1;
    Projection fp8;
  };

  struct RowStats {
    uint64_t hits, pread_calls, pread_bytes, advice_calls;
    size_t cache_bytes;
    uint64_t fixed_calls, fixed_bytes;
  };

  EngramSsdTable() = default;
  EngramSsdTable(const EngramSsdTable&) = delete;
  EngramSsdTable& operator=(const EngramSsdTable&) = delete;
  EngramSsdTable(EngramSsdTable&&) noexcept = default;
  EngramSsdTable& operator=(EngramSsdTable&&) noexcept = default;

  void Close() noexcept {
    shards_.clear();
    layers_.clear();
    io_.reset();
  }

  bool IsOpen() const noexcept { return io_ != nullptr; }
  const std::vector<LayerSlice>& Layers() const noexcept { return layers_; }

  // Exclude headers and projections. Count logical fixed ranges and pread
  // attempts, not physical SSD commands. Drain the workers before sampling.
  RowStats Stats() const noexcept {
    if (!io_) return {};
    return {io_->hits.load(std::memory_order_relaxed), io_->pread_calls.load(std::memory_order_relaxed),
            io_->pread_bytes.load(std::memory_order_relaxed), io_->advice_calls.load(std::memory_order_relaxed),
            io_->cache ? sizeof(*io_->cache) + sizeof(*io_) + sizeof(io_) + RowIo::kWindowBudget : 0,
            io_->fixed_calls.load(std::memory_order_relaxed), io_->fixed_bytes.load(std::memory_order_relaxed)};
  }

  void Open(const std::string& path, const DeepseekV41Config& cfg) { OpenImpl(path, nullptr, cfg); }

  // Info() maps an entire shard. Use only the checked index filenames here.
  void Open(const st::Checkpoint& ck, const DeepseekV41Config& cfg) {
    OpenImpl(ck.PathOf("ngram_embedding.safetensors"), &ck, cfg);
  }

  void EnableRowCacheForTesting() {
    if (io_ && !io_->cache) {
      io_->cache = std::make_unique_for_overwrite<engram_detail::RawRowCache>();
    }
  }

 private:
  friend class Dsv41TensorReader;
  struct Shard {
    int fd = -1;
    Dsv41ShardIdentity id;
    std::unordered_map<std::string, st::TensorInfo> tensors;
    Shard() = default;
    Shard(const Shard&) = delete;
    Shard& operator=(const Shard&) = delete;
    ~Shard() {
      if (fd >= 0) ::close(fd);
    }
  };

  // A checkpoint shard. A Hugging Face snapshot links it to ../../blobs, so the open follows symlinks.
  static void ReadHeader(const std::string& path, Shard& guard) {
    guard.fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK);
    ReadOpenHeader(path, guard);
  }

  // Sidecar files are read below one open checkpoint directory. No component below it can be a symlink. O_PATH needs
  // only the search permission on the directories, as a path open does.
  static constexpr int kSidecarFlags = O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK;
  struct SidecarDirs {
    detail::ScopedFd root;
    detail::ScopedFd nested{-1};  // external_engram/, opened when the first shard is not at the root
  };

  // Only a missing root file moves the lookup to external_engram/. A symlink or an unreadable file is an error.
  static void ReadSidecarHeader(SidecarDirs& dirs, const std::string& leaf, Shard& guard) {
    guard.fd = ::openat(dirs.root.fd, leaf.c_str(), kSidecarFlags);
    if (guard.fd < 0 && errno == ENOENT) {
      if (dirs.nested.fd < 0) {
        dirs.nested.fd = ::openat(dirs.root.fd, "external_engram", O_PATH | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
      }
      if (dirs.nested.fd < 0 && errno != ENOENT) {
        throw std::runtime_error("deepseek_v41 engram: external_engram must be a directory, not a symlink or a file");
      }
      if (dirs.nested.fd >= 0) guard.fd = ::openat(dirs.nested.fd, leaf.c_str(), kSidecarFlags);
    }
    ReadOpenHeader(leaf, guard);
  }

  // Takes errno of the caller's open when guard.fd is not open.
  static void ReadOpenHeader(const std::string& path, Shard& guard) {
    if (guard.fd < 0) {
      throw std::runtime_error("deepseek_v41 engram: cannot open " + path + ": " + std::strerror(errno));
    }
    struct stat sb{};
    if (::fstat(guard.fd, &sb) != 0 || !S_ISREG(sb.st_mode) || sb.st_size < 8) {
      throw std::runtime_error("deepseek_v41 engram: invalid safetensors file " + path);
    }
    guard.id = Dsv41ShardIdentity::Of(sb);
    // Disable kernel 128 KiB readahead amplification on 264-byte random row fetches.
    const int advice = ::posix_fadvise(guard.fd, 0, 0, POSIX_FADV_RANDOM);
    if (advice != 0) {
      throw std::runtime_error(std::string("deepseek_v41 engram: random access advice failed: ") + std::strerror(advice));
    }
    const uint64_t file_size = static_cast<uint64_t>(sb.st_size);

    uint8_t len_buf[8];
    PreadExact(guard.fd, len_buf, 8, 0, path.c_str());
    uint64_t hlen = 0;
    for (int i = 0; i < 8; ++i) hlen |= static_cast<uint64_t>(len_buf[i]) << (8 * i);
    if (hlen == 0 || hlen > (64u << 20) || hlen > file_size - 8) {
      throw std::runtime_error("deepseek_v41 engram: invalid header length in " + path);
    }
    std::string header(static_cast<size_t>(hlen), '\0');
    PreadExact(guard.fd, reinterpret_cast<uint8_t*>(header.data()), static_cast<size_t>(hlen), 8, path.c_str());
    const uint64_t data0 = 8 + hlen;
    const uint64_t payload_bytes = file_size - data0;

    std::vector<std::pair<uint64_t, uint64_t>> spans;
    st::Scanner sc(header, path, /*recover=*/true);
    sc.Expect('{');
    while (!sc.Peek('}')) {
      const std::string name = sc.Str();
      sc.Expect(':');
      if (name == "__metadata__") {
        sc.Skip();
      } else {
        st::TensorInfo pm;
        std::vector<int64_t> offsets;
        unsigned fields = 0;
        sc.Expect('{');
        while (!sc.Peek('}')) {
          const std::string key = sc.Str();
          sc.Expect(':');
          const unsigned bit = key == "dtype" ? 1 : key == "shape" ? 2 : key == "data_offsets" ? 4 : 0;
          if (fields & bit) throw std::runtime_error("deepseek_v41 engram: duplicate field on " + name);
          fields |= bit;
          if (key == "dtype") pm.dtype = sc.Str();
          else if (key == "shape") pm.shape = sc.IntArray();
          else if (key == "data_offsets") offsets = sc.IntArray();
          else sc.Skip();
          sc.Separator('}');
        }
        sc.Expect('}');
        if (fields != 7 || offsets.size() != 2 || offsets[0] < 0 || offsets[1] < offsets[0] ||
            static_cast<uint64_t>(offsets[1]) > payload_bytes) {
          throw std::runtime_error("deepseek_v41 engram: invalid data_offsets for " + name);
        }
        pm.begin = data0 + static_cast<uint64_t>(offsets[0]);
        pm.end = data0 + static_cast<uint64_t>(offsets[1]);
        uint64_t size = pm.dtype == "F8_E8M0" ? 1 : st::DtypeBytes(pm.dtype);
        if (!size) throw std::runtime_error("deepseek_v41 engram: unsupported dtype on " + name);
        for (const int64_t dim : pm.shape) {
          if (dim <= 0 || size > payload_bytes / static_cast<uint64_t>(dim)) {
            throw std::runtime_error("deepseek_v41 engram: invalid shape or size on " + name);
          }
          size *= static_cast<uint64_t>(dim);
        }
        if (size != pm.end - pm.begin) throw std::runtime_error("deepseek_v41 engram: byte size mismatch on " + name);
        spans.emplace_back(pm.begin, pm.end);
        if (!guard.tensors.emplace(name, std::move(pm)).second) {
          throw std::runtime_error("deepseek_v41 engram: duplicate tensor " + name);
        }
      }
      sc.Separator('}');
    }
    sc.Expect('}');
    sc.Finish();

    std::sort(spans.begin(), spans.end());
    for (size_t i = 1; i < spans.size(); ++i) {
      if (spans[i].first < spans[i - 1].second) throw std::runtime_error("deepseek_v41 engram: overlapping ranges");
    }
  }

  using ExternalMap = std::unordered_map<std::string, std::string>;

  // The source field is descriptive. Only local shard basenames can supply rows.
  static ExternalMap ExternalEmbeddings(const SidecarDirs& dirs, const DeepseekV41Config& cfg) {
    const std::string path = "external_engram.json";
    const detail::ScopedFd manifest(::openat(dirs.root.fd, path.c_str(), kSidecarFlags));
    if (manifest.fd < 0) {
      if (errno == ENOENT) return {};
      throw std::runtime_error("deepseek_v41: cannot open external_engram.json");
    }
    constexpr off_t kMaxManifest = 64 * 1024;
    struct stat sb{};
    if (::fstat(manifest.fd, &sb) || !S_ISREG(sb.st_mode) || sb.st_size <= 0 || sb.st_size > kMaxManifest)
      throw std::runtime_error("deepseek_v41: invalid external_engram.json size or type");
    std::string json(static_cast<size_t>(sb.st_size), '\0');
    PreadExact(manifest.fd, reinterpret_cast<uint8_t*>(json.data()), json.size(), 0, path.c_str());
    st::Scanner sc(json, path, /*recover=*/true);
    ExternalMap files;
    bool found = false;
    sc.Expect('{');
    while (!sc.Peek('}')) {
      const auto key = sc.Str();
      sc.Expect(':');
      if (key == "weight_map") {
        if (found) throw std::runtime_error("deepseek_v41: duplicate external weight_map");
        found = true;
        sc.Expect('{');
        while (!sc.Peek('}')) {
          const auto name = sc.Str();
          sc.Expect(':');
          const auto file = sc.Str();
          if (!file.ends_with(".safetensors") || file.front() == '.' || file.find("..") != std::string::npos ||
              file.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_.") !=
                  std::string::npos || !files.emplace(name, file).second)
            throw std::runtime_error("deepseek_v41: invalid external Engram shard or repeated tensor");
          sc.Separator('}');
        }
        sc.Expect('}');
      } else {
        sc.Skip();
      }
      sc.Separator('}');
    }
    sc.Expect('}');
    sc.Finish();
    if (!found || files.size() != 2 * cfg.engram_layer_ids.size())
      throw std::runtime_error("deepseek_v41: incomplete external Engram index");
    return files;
  }

  void OpenImpl(const std::string& legacy, const st::Checkpoint* ck, const DeepseekV41Config& cfg) {
    Close();
    if (cfg.engram_layer_ids.size() != cfg.engram_num_embeddings.size()) {
      throw std::runtime_error("deepseek_v41 engram: invalid layer count");
    }
    const bool indexed = ck && std::any_of(ck->IndexMap().begin(), ck->IndexMap().end(), [](const auto& entry) {
      return entry.first.ends_with(".engram.embed.weight") || entry.first.ends_with(".engram.embed.scale") ||
             entry.first.ends_with(".engram.wkv.scale");
    });
    if (cfg.engram_layer_ids.empty() && !indexed) return;
    // Mia's One-DGX-Spark pack stores the two external shards under external_engram/.
    // Accept either that layout or the shards at the checkpoint root.
    const bool may_have_sidecar = ck && !indexed;
    SidecarDirs dirs{detail::ScopedFd(
        may_have_sidecar ? ::open(ck->PathOf("").c_str(), O_PATH | O_DIRECTORY | O_CLOEXEC) : -1)};
    if (may_have_sidecar && dirs.root.fd < 0) {
      throw std::runtime_error(std::string("deepseek_v41 engram: cannot open the checkpoint directory: ") +
                               std::strerror(errno));
    }
    const auto external = may_have_sidecar ? ExternalEmbeddings(dirs, cfg) : ExternalMap{};

    // Bind a tensor to the exact shard in the index. A partial split must not
    // pick up any missing rows or scales from a stale 1017 file.
    std::unordered_map<std::string, Shard> shards;
    std::unordered_set<std::string> bound;
    auto resolve = [&](const std::string& name, const char* dtype, int64_t rows, int cols, bool use_index) -> Range {
      if (use_index && !ck->Has(name)) throw std::runtime_error("deepseek_v41 engram: missing index entry " + name);
      const bool sidecar = !use_index && !external.empty();
      if (sidecar && !external.contains(name)) throw std::runtime_error("deepseek_v41: missing external entry " + name);
      const auto& file = use_index ? ck->IndexMap().at(name) : (sidecar ? external.at(name) : legacy);
      auto [it, inserted] = shards.try_emplace(file);
      Shard& shard = it->second;
      if (inserted && sidecar) ReadSidecarHeader(dirs, file, shard);
      else if (inserted) ReadHeader(use_index ? ck->PathOf(file) : legacy, shard);
      auto t = shard.tensors.find(name);
      if (t == shard.tensors.end() || t->second.dtype != dtype || t->second.shape != std::vector<int64_t>{rows, cols}) {
        throw std::runtime_error("deepseek_v41 engram: missing or invalid tensor " + name);
      }
      bound.insert(name);
      return {shard.fd, t->second.begin};
    };

    std::vector<LayerSlice> slices;
    slices.reserve(cfg.engram_layer_ids.size());
    for (size_t i = 0; i < cfg.engram_layer_ids.size(); ++i) {
      const int lid = cfg.engram_layer_ids[i];
      const int64_t want_rows = cfg.engram_num_embeddings[i];
      const int want_dim = cfg.geom.engram_head_dim;
      const int want_scols = want_dim / 32;
      if (want_rows <= 0 || want_dim <= 0 || (want_dim % 32) != 0 || want_scols <= 0) {
        throw std::runtime_error("deepseek_v41 engram: invalid configured table dimensions for layer " +
                                 std::to_string(lid));
      }
      const std::string base = "layers." + std::to_string(lid) + ".engram.";
      const auto w = resolve(base + "embed.weight", "F8_E4M3", want_rows, want_dim, indexed);
      const auto s = resolve(base + "embed.scale", "F8_E8M0", want_rows, want_scols, indexed);
      LayerSlice layer{lid, want_rows, want_dim, want_scols, w.offset, s.offset, w.fd, s.fd, {}};
      if (ck && ck->Has(base + "wkv.scale")) {
        const auto& g = cfg.geom;
        const int rows = g.hidden_size * (g.hc_mult + 1), cols = g.EngramConcatDim();
        if (rows <= 0 || cols <= 0 || rows % 32 || cols % 32 || ck->Has(base + "wkv.trellis") ||
            ck->Has(base + "wkv.mcg") || ck->Has(base + "wkv.out_scales")) {
          throw std::runtime_error("deepseek_v41 engram: invalid FP8 projection " + base);
        }
        layer.fp8 = {resolve(base + "wkv.weight", "F8_E4M3", rows, cols, true),
                     resolve(base + "wkv.scale", "F8_E8M0", rows / 32, cols / 32, true),
                     resolve(base + "q_weight", "BF16", g.hc_mult, g.hidden_size, true),
                     resolve(base + "k_weight", "BF16", g.hc_mult, g.hidden_size, true),
                     static_cast<size_t>(rows), static_cast<size_t>(cols), static_cast<size_t>(g.HcFlatDim())};
      }
      slices.push_back(layer);
    }
    // Do not let a mixed or incomplete index send any Engram shard down the
    // normal ck.Info()/Prefetch() path (which would mmap its entire payload).
    if (ck) {
      for (const auto& [name, file] : ck->IndexMap()) {
        if (!bound.contains(name) && (file.starts_with("engram-") || file.starts_with("ngram_embedding") ||
                                      shards.contains(file) || name.find(".engram.embed.") != std::string::npos ||
                                      name.ends_with(".engram.wkv.scale"))) {
          throw std::runtime_error("deepseek_v41 engram: unexpected index entry " + name);
        }
      }
    }

    auto io = std::make_unique<RowIo>();
    for (const auto& [file, shard] : shards) {
      // Tiny tables fit in one cached sector. Keep their original descriptor.
      if (shard.id.size < static_cast<off_t>(uma::kBlock)) continue;
      auto& owned = io->direct.try_emplace(shard.fd, -1).first->second;
      owned.fd = uma::OpenDirect(shard.fd);
    }
    if (!slices.empty() && cfg.geom.engram_head_dim == 256) {
      io->cache = std::make_unique_for_overwrite<engram_detail::RawRowCache>();
    }
    io_ = std::move(io);
    shards_ = std::move(shards);
    layers_ = std::move(slices);
  }

 public:
  // Lookup tables (thread-safe C++20 static init, 0-ULP identical to F8E8M0ToF32 / F8E4M3FnToF32).
  static const float* F8E8M0Table() noexcept {
    static const struct Table {
      float v[256];
      Table() noexcept {
        for (int i = 0; i < 256; ++i) v[i] = F8E8M0ToF32(static_cast<uint8_t>(i));
      }
    } tbl;
    return tbl.v;
  }

  static const float* F8E4M3FnTable() noexcept {
    static const struct Table {
      float v[256];
      Table() noexcept {
        for (int i = 0; i < 256; ++i) v[i] = F8E4M3FnToF32(static_cast<uint8_t>(i));
      }
    } tbl;
    return tbl.v;
  }

  // The small projections share the table files in 1214. Read only their ranges,
  // with one raw buffer and the caller's output stage. Keep row counters separate.
  template <class WeightSink, class NormSink>
  void StreamProjection(int slot, uint8_t* stage, size_t bytes, WeightSink weights, NormSink norms) const {
    const auto& p = layers_.at(static_cast<size_t>(slot)).fp8;
    if (!IsOpen() || !p || !stage || bytes < 64 || reinterpret_cast<uintptr_t>(stage) % alignof(float)) {
      throw std::invalid_argument("deepseek_v41 engram: missing projection or invalid staging buffer");
    }
    std::vector<uint8_t> raw(bytes);
    const auto* w_lut = F8E4M3FnTable();
    const auto* s_lut = F8E8M0Table();
    auto* half = reinterpret_cast<uint16_t*>(stage);
    const size_t strip = p.cols * 32;
    const size_t capacity = bytes / sizeof(uint16_t) / 32 * 32;
    // Full 32-row strips share one scale row each. If a strip cannot fit,
    // split at row boundaries so its scale range stays contiguous and small.
    for (size_t pos = 0; pos < p.rows * p.cols;) {
      const size_t n = capacity >= strip ? std::min(capacity / strip * strip, p.rows * p.cols - pos)
                                         : std::min(capacity, p.cols - pos % p.cols);
      const size_t scale_pos = pos / strip * (p.cols / 32) + pos % p.cols / 32;
      const size_t scale_count = capacity >= strip ? n / (32 * 32) : n / 32;
      ReadRange(p.weight.fd, raw.data(), n, p.weight.offset + pos, "wkv.weight");
      ReadRange(p.scale.fd, raw.data() + n, scale_count, p.scale.offset + scale_pos, "wkv.scale");
      for (size_t i = 0; i < n; i += 32) {
        const float scale = s_lut[raw[n + i / strip * (p.cols / 32) + i % p.cols / 32]];
        for (size_t j = i; j < i + 32; ++j) {
          // E4M3 * power of two is exact in IEEE FP16 across the F16 range.
          half[j] = crucible::exl3_host::F32ToHalfBits(w_lut[raw[j]] * scale);
          if ((half[j] & 0x7c00u) == 0x7c00u) throw std::runtime_error("deepseek_v41 engram: nonfinite wkv");
        }
      }
      weights(pos, half, n);
      (void)::posix_fadvise(p.weight.fd, static_cast<off_t>(p.weight.offset + pos), static_cast<off_t>(n),
                            POSIX_FADV_DONTNEED);
      pos += n;
    }
    auto* out = reinterpret_cast<float*>(stage);
    for (bool query : {true, false}) {
      const auto& src = query ? p.q : p.k;
      for (size_t pos = 0; pos < p.norm_elems;) {
        const size_t n = std::min(bytes / sizeof(float), p.norm_elems - pos);
        ReadRange(src.fd, raw.data(), n * 2, src.offset + pos * 2, query ? "q_weight" : "k_weight");
        for (size_t i = 0; i < n; ++i) {
          uint16_t b;
          std::memcpy(&b, raw.data() + i * 2, 2);
          if ((b & 0x7f80u) == 0x7f80u) throw std::runtime_error("deepseek_v41 engram: nonfinite q/k norm");
          out[i] = crucible::exl3_host::Bf16BitsToF32(b);
        }
        norms(query, pos, out, n);
        pos += n;
      }
    }
  }

  static bool CacheableRow(const LayerSlice& ls) noexcept {
    return static_cast<size_t>(ls.head_dim) <= sizeof(engram_detail::RawRowCache::Row::weight) &&
           static_cast<size_t>(ls.scale_cols) <= sizeof(engram_detail::RawRowCache::Row::scale);
  }

  // Hint only the pages for one hash. Sequential read-ahead would fetch
  // unrelated rows from the large, sparsely accessed Engram table.
  bool AdviseRow(int layer_slot, int64_t row) const noexcept {
    if (!IsOpen() || layer_slot < 0 || static_cast<size_t>(layer_slot) >= layers_.size()) return false;
    const auto& ls = layers_[static_cast<size_t>(layer_slot)];
    if (row < 0 || row >= ls.rows) return false;
    if (io_->cache && CacheableRow(ls) && io_->cache->Find(layer_slot, row, nullptr)) return true;
    const auto advise = [&](int fd, uint64_t base, int width) {
      // WILLNEED would fetch a second copy into a cache that O_DIRECT bypasses.
      if (io_->ready.load(std::memory_order_relaxed) && io_->Direct(fd) >= 0) return true;
      const auto offset = static_cast<off_t>(base + static_cast<uint64_t>(row) * width);
      io_->advice_calls.fetch_add(1, std::memory_order_relaxed);
      return ::posix_fadvise(fd, offset, width, POSIX_FADV_WILLNEED) == 0;
    };
    return advise(ls.weight_fd, ls.weight_file_offset, ls.head_dim) &&
           advise(ls.scale_fd, ls.scale_file_offset, ls.scale_cols);
  }

  // Publish a row only after both the weight and the scale reads complete.
  // Thread-safe for concurrent callers sharing the read-only shard descriptors (NVMe QD>1).
  void LookupSingleRow(int layer_slot, int64_t row, float* dst_f32) const {
    if (!IsOpen() || layer_slot < 0 || static_cast<size_t>(layer_slot) >= layers_.size()) {
      throw std::invalid_argument("deepseek_v41 engram: invalid table state or layer_slot");
    }
    const LayerSlice& ls = layers_[static_cast<size_t>(layer_slot)];
    if (row < 0 || row >= ls.rows) {
      throw std::out_of_range("deepseek_v41 engram: hash row out of range");
    }
    engram_detail::RawRowCache::Row raw{};
    uint8_t* wptr = raw.weight;
    uint8_t* sptr = raw.scale;
    std::vector<uint8_t> wide;
    const bool cacheable = io_->cache && CacheableRow(ls);
    if (cacheable && io_->cache->Find(layer_slot, row, &raw)) {
      io_->hits.fetch_add(1, std::memory_order_relaxed);
    } else {
      if (!CacheableRow(ls)) {
        // Wider, non-Flash geometries bypass the fixed-width cache.
        wide.resize(static_cast<size_t>(ls.head_dim) + ls.scale_cols);
        wptr = wide.data();
        sptr = wptr + ls.head_dim;
      }
      const uint64_t w_off = ls.weight_file_offset + static_cast<uint64_t>(row) * ls.head_dim;
      const uint64_t s_off = ls.scale_file_offset + static_cast<uint64_t>(row) * ls.scale_cols;
      ReadRange(ls.weight_fd, wptr, ls.head_dim, w_off, "embed.weight", true);
      ReadRange(ls.scale_fd, sptr, ls.scale_cols, s_off, "embed.scale", true);
      if (io_->cache && wide.empty()) io_->cache->Insert(layer_slot, row, raw);
    }
    const float* e8_lut = F8E8M0Table();
    const float* e4_lut = F8E4M3FnTable();
    for (int blk = 0; blk < ls.scale_cols; ++blk) {
      const float sc = e8_lut[sptr[blk]];
      const int base = blk * 32;
      for (int j = 0; j < 32; ++j) {
        const float v = e4_lut[wptr[base + j]] * sc;
        dst_f32[base + j] = crucible::exl3_host::Bf16BitsToF32(crucible::exl3_host::F32ToBf16Bits(v));
      }
    }
  }

  // Fetches `n_cols` rows for one token at `layer_slot`, dequantizes F8_E4M3 * F8_E8M0 into BF16-rounded
  // float32 output of length `n_cols * head_dim` (matching ParallelEngramEmbedding.forward).
  void LookupTokenRows(int layer_slot, const int64_t* hash_ids, int n_cols, float* out_f32) const {
    if (!IsOpen() || layer_slot < 0 || static_cast<size_t>(layer_slot) >= layers_.size()) {
      throw std::invalid_argument("deepseek_v41 engram: invalid table state or layer_slot");
    }
    const int hd = layers_[static_cast<size_t>(layer_slot)].head_dim;
    for (int c = 0; c < n_cols; ++c) {
      LookupSingleRow(layer_slot, hash_ids[c], out_f32 + static_cast<size_t>(c) * static_cast<size_t>(hd));
    }
  }

 private:
  struct RowIo {
    std::atomic<uint64_t> hits{0}, pread_calls{0}, pread_bytes{0}, advice_calls{0};
    std::atomic<uint64_t> fixed_calls{0}, fixed_bytes{0};
    std::unique_ptr<engram_detail::RawRowCache> cache;
    std::unordered_map<int, detail::ScopedFd> direct;
    std::atomic<bool> disabled{false}, ready{false};
    static constexpr size_t kWindowBytes = 64u << 10, kSlots = 8;
    static constexpr size_t kWindowBudget = kSlots * kWindowBytes;
    struct Slot {
      std::mutex mu;
      bool attempted = false;
      uma::FixedWindow window;
    };
    std::array<Slot, kSlots> slots;
    int Direct(int fd) const noexcept {
      if (disabled.load(std::memory_order_relaxed)) return -1;
      const auto it = direct.find(fd);
      return it == direct.end() ? -1 : it->second.fd;
    }
  };
  // Include tags, FIFO cursors, locks and counters. Reserve at least 1 MiB for
  // allocator metadata and page rounding within the 256 MiB cap.
  static_assert(sizeof(engram_detail::RawRowCache) + sizeof(RowIo) + sizeof(std::unique_ptr<RowIo>) +
                RowIo::kWindowBudget <= (255u << 20));

  void ReadRange(int fd, uint8_t* dst, size_t n, uint64_t offset, const char* label, bool row = false) const {
    const int direct = io_->Direct(fd);
    if (direct >= 0) {
      // The eight prefetch workers can issue reads independently. Extra
      // callers fall back rather than wait for a busy window.
      for (auto& slot : io_->slots) {
        std::unique_lock lock(slot.mu, std::try_to_lock);
        if (!lock) continue;
        if (!slot.attempted) {
          slot.attempted = true;
          if (!slot.window.Init(RowIo::kWindowBytes)) {
            io_->disabled.store(true, std::memory_order_relaxed);
            break;
          }
        }
        if (!slot.window.Copy(direct, offset, dst, n)) {
          io_->disabled.store(true, std::memory_order_relaxed);
          break;
        }
        io_->ready.store(true, std::memory_order_relaxed);
        if (row) {
          io_->fixed_calls.fetch_add(1, std::memory_order_relaxed);
          io_->fixed_bytes.fetch_add(n, std::memory_order_relaxed);
        }
        return;
      }
    }
    PreadExact(fd, dst, n, offset, label, row ? io_.get() : nullptr);
  }

  static void PreadExact(int fd, uint8_t* dst, size_t n, uint64_t offset, const char* label, RowIo* io = nullptr) {
    size_t done = 0;
    while (done < n) {
      if (io) io->pread_calls.fetch_add(1, std::memory_order_relaxed);
      const ssize_t r = ::pread(fd, dst + done, n - done, static_cast<off_t>(offset + done));
      if (r < 0) {
        if (errno == EINTR) continue;
        throw std::runtime_error(std::string("deepseek_v41 engram pread failed on ") + label + ": " + std::strerror(errno));
      }
      if (r == 0) {
        throw std::runtime_error(std::string("deepseek_v41 engram unexpected EOF on ") + label);
      }
      if (io) io->pread_bytes.fetch_add(static_cast<uint64_t>(r), std::memory_order_relaxed);
      done += static_cast<size_t>(r);
    }
  }

  std::unordered_map<std::string, Shard> shards_;
  std::vector<LayerSlice> layers_;
  std::unique_ptr<RowIo> io_;
};

}  // namespace crucible::deepseekv41
