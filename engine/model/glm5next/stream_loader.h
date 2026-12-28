// Bounded-memory, single-shard-at-a-time streaming checkpoint uploader for glm5_next (GitHub Issue #69).
// Pure host C++20 with zero HIP dependency so CPU unit tests verify exact byte parity, shard/offset ordering,
// open-fd cap (<= 1), POSIX_FADV_DONTNEED eviction, and fail-closed I/O error handling under ASan+UBSan.
#pragma once

#include "../../runtime/fatal.h"
#include "pack_reader.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

namespace crucible::glm5next {

enum class Glm5NextUploadOpKind : uint8_t {
  kRawDirect = 0,
  kExl3Trellis = 1,
  kToF32 = 2,
  kToF16 = 3,
  kToBf16 = 4,
  kSplitKvF16 = 5,
};

enum class Glm5NextSrcDtype : uint8_t {
  kF32 = 0,
  kBf16 = 1,
  kF16 = 2,
  kI16 = 3,
};

inline Glm5NextSrcDtype ParseGlm5NextSrcDtype(const std::string& dt, const std::string& name) {
  if (dt == "F32") return Glm5NextSrcDtype::kF32;
  if (dt == "BF16") return Glm5NextSrcDtype::kBf16;
  if (dt == "F16") return Glm5NextSrcDtype::kF16;
  if (dt == "I16") return Glm5NextSrcDtype::kI16;
  throw std::runtime_error("glm5_next stream_loader: unsupported dtype " + dt + " on " + name);
}

inline size_t Glm5NextSrcElemBytes(Glm5NextSrcDtype dt) noexcept {
  return dt == Glm5NextSrcDtype::kF32 ? 4u : 2u;
}

// The file that supplied the offsets of a plan. Another inode or size at the same path is another file.
struct Glm5NextShardIdentity {
  dev_t dev = 0;
  ino_t ino = 0;
  off_t size = 0;
  bool valid = false;
  // An open O_PATH descriptor. While it is open, the filesystem cannot give the inode number to another file.
  std::shared_ptr<const detail::ScopedFd> pin = nullptr;
  bool operator==(const Glm5NextShardIdentity& o) const noexcept {
    return dev == o.dev && ino == o.ino && size == o.size && valid == o.valid;
  }
};
using Glm5NextShardIdentityMap = std::map<std::string, Glm5NextShardIdentity>;

// stat follows the shard links of a Hugging Face snapshot and does not block on a FIFO. The result is not valid when
// the file is missing: the later open reports that with the shard name.
inline Glm5NextShardIdentity StatGlm5NextShard(const std::string& path) {
  struct stat sb{};
  if (::stat(path.c_str(), &sb) != 0) return {};
  if (!S_ISREG(sb.st_mode)) {
    throw std::runtime_error("glm5_next stream_loader: not a regular file: " + st::BaseName(path));
  }
  return {sb.st_dev, sb.st_ino, sb.st_size, true};
}

inline Glm5NextShardIdentity PinGlm5NextShard(const std::string& path) {
  auto pin = std::make_shared<const detail::ScopedFd>(::open(path.c_str(), O_PATH | O_CLOEXEC));
  if (pin->fd < 0 && errno == ENOENT) return {};
  struct stat sb{};
  if (pin->fd < 0 || ::fstat(pin->fd, &sb) != 0 || !S_ISREG(sb.st_mode)) {
    throw std::runtime_error("glm5_next stream_loader: cannot open a regular file: " + st::BaseName(path));
  }
  return {sb.st_dev, sb.st_ino, sb.st_size, true, std::move(pin)};
}

// Take the identities before the first header read and compare them after the last one. Then the metadata, the plan and
// the payload all come from the same files. Keep the map until the end of the upload: it pins the files.
inline Glm5NextShardIdentityMap CaptureGlm5NextShards(const st::Checkpoint& ck) {
  Glm5NextShardIdentityMap shards;
  for (const auto& [name, file] : ck.IndexMap()) {
    if (const auto [it, inserted] = shards.try_emplace(file); inserted) it->second = PinGlm5NextShard(ck.PathOf(file));
  }
  return shards;
}

inline void RequireUnchangedGlm5NextShards(const st::Checkpoint& ck, const Glm5NextShardIdentityMap& shards) {
  for (const auto& [file, identity] : shards) {
    if (StatGlm5NextShard(ck.PathOf(file)) != identity) {
      throw std::runtime_error("glm5_next stream_loader: shard changed during validation: " + file);
    }
  }
}

inline size_t CheckedStreamMul(size_t a, size_t b, const std::string& what) {
  if (a != 0 && b > std::numeric_limits<size_t>::max() / a) {
    throw std::overflow_error("glm5_next stream_loader: size overflow on " + what);
  }
  return a * b;
}

// Bytes of a trellis [in/16][out/16][TileDwords(k)] with dimensions that the tile loops can use.
inline size_t Glm5NextTrellisBytes(int in_dim, int out_dim, int k, const std::string& what) {
  if (in_dim <= 0 || out_dim <= 0 || (in_dim % 128) != 0 || (out_dim % 128) != 0 || !crucible::LoadableExpertK(k)) {
    throw std::runtime_error("glm5_next stream_loader: invalid EXL3 geometry or K on " + what);
  }
  const size_t tiles = CheckedStreamMul(static_cast<size_t>(in_dim / 16), static_cast<size_t>(out_dim / 16), what);
  return CheckedStreamMul(tiles, static_cast<size_t>(crucible::TileDwords(k)) * sizeof(uint32_t), what);
}

struct Glm5NextSplitKvElems {
  size_t uk = 0, uv = 0, total = 0;
  Glm5NextSplitKvElems(int H, int Dk, int Dv, int R, const std::string& what) {
    if (H <= 0 || Dk <= 0 || Dv <= 0 || R <= 0) {
      throw std::runtime_error("glm5_next stream_loader: invalid SplitKv geometry on " + what);
    }
    const size_t rows = CheckedStreamMul(static_cast<size_t>(H), static_cast<size_t>(R), what);
    total = CheckedStreamMul(rows, static_cast<size_t>(Dk) + static_cast<size_t>(Dv), what);
    uk = rows * static_cast<size_t>(Dk);
    uv = rows * static_cast<size_t>(Dv);
  }
};

struct Glm5NextUploadOp {
  std::string shard;
  Glm5NextShardIdentity shard_id;
  uint64_t file_offset = 0;
  size_t file_bytes = 0;
  uint8_t* dst = nullptr;
  uint8_t* dst2 = nullptr;  // second output (w_uv) for kSplitKvF16
  size_t dst_bytes = 0;
  size_t dst2_bytes = 0;
  size_t elems = 0;
  Glm5NextUploadOpKind kind = Glm5NextUploadOpKind::kRawDirect;
  Glm5NextSrcDtype src_dtype = Glm5NextSrcDtype::kF16;
  int p0 = 0;  // in_dim (EXL3) or H (SplitKv)
  int p1 = 0;  // out_dim (EXL3) or Dk (SplitKv)
  int p2 = 0;  // k (EXL3) or Dv (SplitKv)
  int p3 = 0;  // R (SplitKv)
};

struct Glm5NextStreamConfig {
  int num_workers = 4;
  size_t stage_bytes = size_t(16) << 20;   // 16 MiB per worker (64 MiB pinned + 64 MiB raw across 4 workers)
  size_t window_bytes = size_t(64) << 20;  // 64 MiB sequential eviction window per shard
};

struct Glm5NextStreamStats {
  size_t shards_loaded = 0;
  size_t ops_completed = 0;
  size_t windows_processed = 0;
  size_t max_open_shard_fds = 0;
  size_t fadvise_dontneed_calls = 0;
  size_t bytes_read = 0;
  size_t bytes_evicted = 0;
  size_t large_exl3_strip_ops = 0;
};

inline Glm5NextUploadOp MakeRawDirectOp(st::Checkpoint& ck, const std::string& name, uint8_t* dst, size_t bytes) {
  const st::TensorInfo ti = ck.Info(name);
  if (static_cast<size_t>(ti.end - ti.begin) != bytes) {
    throw std::runtime_error("glm5_next stream_loader: raw byte count mismatch on " + name);
  }
  Glm5NextUploadOp op;
  op.shard = ti.file;
  op.shard_id = StatGlm5NextShard(ck.PathOf(ti.file));
  op.file_offset = ti.begin;
  op.file_bytes = bytes;
  op.dst = dst;
  op.dst_bytes = bytes;
  op.kind = Glm5NextUploadOpKind::kRawDirect;
  op.src_dtype = ParseGlm5NextSrcDtype(ti.dtype, name);
  return op;
}

inline Glm5NextUploadOp MakeExl3TrellisOp(st::Checkpoint& ck, const std::string& name, uint8_t* dst,
                                          int in_dim, int out_dim, int k) {
  const st::TensorInfo ti = ck.Info(name);
  const size_t bytes = Glm5NextTrellisBytes(in_dim, out_dim, k, name);
  if (ti.dtype != "I16" || ti.shape != std::vector<int64_t>{in_dim / 16, out_dim / 16, 2 * crucible::TileDwords(k)}) {
    throw std::runtime_error("glm5_next stream_loader: trellis dtype or shape mismatch on " + name);
  }
  if (static_cast<size_t>(ti.end - ti.begin) != bytes) {
    throw std::runtime_error("glm5_next stream_loader: trellis byte count mismatch on " + name);
  }
  Glm5NextUploadOp op;
  op.shard = ti.file;
  op.shard_id = StatGlm5NextShard(ck.PathOf(ti.file));
  op.file_offset = ti.begin;
  op.file_bytes = bytes;
  op.dst = dst;
  op.dst_bytes = bytes;
  op.kind = Glm5NextUploadOpKind::kExl3Trellis;
  op.src_dtype = Glm5NextSrcDtype::kI16;
  op.p0 = in_dim;
  op.p1 = out_dim;
  op.p2 = k;
  return op;
}

inline Glm5NextUploadOp MakeToF32Op(st::Checkpoint& ck, const std::string& name, uint8_t* dst, size_t elems) {
  const st::TensorInfo ti = ck.Info(name);
  const Glm5NextSrcDtype sdt = ParseGlm5NextSrcDtype(ti.dtype, name);
  if (sdt == Glm5NextSrcDtype::kI16) {
    throw std::runtime_error("glm5_next stream_loader: integer dtype I16 not allowed for F32 op on " + name);
  }
  const size_t file_bytes = CheckedStreamMul(elems, Glm5NextSrcElemBytes(sdt), name);
  if (static_cast<size_t>(ti.end - ti.begin) != file_bytes) {
    throw std::runtime_error("glm5_next stream_loader: F32 source byte mismatch on " + name);
  }
  Glm5NextUploadOp op;
  op.shard = ti.file;
  op.shard_id = StatGlm5NextShard(ck.PathOf(ti.file));
  op.file_offset = ti.begin;
  op.file_bytes = file_bytes;
  op.dst = dst;
  op.dst_bytes = CheckedStreamMul(elems, sizeof(float), name);
  op.elems = elems;
  op.kind = (sdt == Glm5NextSrcDtype::kF32) ? Glm5NextUploadOpKind::kRawDirect : Glm5NextUploadOpKind::kToF32;
  op.src_dtype = sdt;
  return op;
}

inline Glm5NextUploadOp MakeToF16Op(st::Checkpoint& ck, const std::string& name, uint8_t* dst, size_t elems) {
  const st::TensorInfo ti = ck.Info(name);
  const Glm5NextSrcDtype sdt = ParseGlm5NextSrcDtype(ti.dtype, name);
  if (sdt == Glm5NextSrcDtype::kI16) {
    throw std::runtime_error("glm5_next stream_loader: integer dtype I16 not allowed for F16 op on " + name);
  }
  const size_t file_bytes = CheckedStreamMul(elems, Glm5NextSrcElemBytes(sdt), name);
  if (static_cast<size_t>(ti.end - ti.begin) != file_bytes) {
    throw std::runtime_error("glm5_next stream_loader: F16 source byte mismatch on " + name);
  }
  Glm5NextUploadOp op;
  op.shard = ti.file;
  op.shard_id = StatGlm5NextShard(ck.PathOf(ti.file));
  op.file_offset = ti.begin;
  op.file_bytes = file_bytes;
  op.dst = dst;
  op.dst_bytes = CheckedStreamMul(elems, sizeof(uint16_t), name);
  op.elems = elems;
  op.kind = (sdt == Glm5NextSrcDtype::kF16) ? Glm5NextUploadOpKind::kRawDirect : Glm5NextUploadOpKind::kToF16;
  op.src_dtype = sdt;
  return op;
}

inline Glm5NextUploadOp MakeToBf16Op(st::Checkpoint& ck, const std::string& name, uint8_t* dst, size_t elems) {
  const st::TensorInfo ti = ck.Info(name);
  const Glm5NextSrcDtype sdt = ParseGlm5NextSrcDtype(ti.dtype, name);
  if (sdt == Glm5NextSrcDtype::kI16) {
    throw std::runtime_error("glm5_next stream_loader: integer dtype I16 not allowed for BF16 op on " + name);
  }
  const size_t file_bytes = CheckedStreamMul(elems, Glm5NextSrcElemBytes(sdt), name);
  if (static_cast<size_t>(ti.end - ti.begin) != file_bytes) {
    throw std::runtime_error("glm5_next stream_loader: BF16 source byte mismatch on " + name);
  }
  Glm5NextUploadOp op;
  op.shard = ti.file;
  op.shard_id = StatGlm5NextShard(ck.PathOf(ti.file));
  op.file_offset = ti.begin;
  op.file_bytes = file_bytes;
  op.dst = dst;
  op.dst_bytes = CheckedStreamMul(elems, sizeof(uint16_t), name);
  op.elems = elems;
  op.kind = (sdt == Glm5NextSrcDtype::kBf16) ? Glm5NextUploadOpKind::kRawDirect : Glm5NextUploadOpKind::kToBf16;
  op.src_dtype = sdt;
  return op;
}

inline Glm5NextUploadOp MakeSplitKvF16Op(st::Checkpoint& ck, const std::string& name, uint8_t* dst_uk, uint8_t* dst_uv,
                                         int H, int Dk, int Dv, int R) {
  const st::TensorInfo ti = ck.Info(name);
  const Glm5NextSrcDtype sdt = ParseGlm5NextSrcDtype(ti.dtype, name);
  if (sdt == Glm5NextSrcDtype::kI16) {
    throw std::runtime_error("glm5_next stream_loader: integer dtype I16 not allowed for SplitKv op on " + name);
  }
  const Glm5NextSplitKvElems split(H, Dk, Dv, R, name);
  const size_t file_bytes = CheckedStreamMul(split.total, Glm5NextSrcElemBytes(sdt), name);
  if (static_cast<size_t>(ti.end - ti.begin) != file_bytes) {
    throw std::runtime_error("glm5_next stream_loader: SplitKv byte mismatch on " + name);
  }
  Glm5NextUploadOp op;
  op.shard = ti.file;
  op.shard_id = StatGlm5NextShard(ck.PathOf(ti.file));
  op.file_offset = ti.begin;
  op.file_bytes = file_bytes;
  op.dst = dst_uk;
  op.dst2 = dst_uv;
  op.dst_bytes = split.uk * sizeof(uint16_t);  // at most file_bytes
  op.dst2_bytes = split.uv * sizeof(uint16_t);
  op.elems = split.total;
  op.kind = Glm5NextUploadOpKind::kSplitKvF16;
  op.src_dtype = sdt;
  op.p0 = H;
  op.p1 = Dk;
  op.p2 = Dv;
  op.p3 = R;
  return op;
}

namespace stream_detail {

inline void PreadExact(int fd, uint8_t* dst, size_t n, uint64_t offset, const std::string& shard) {
  for (size_t done = 0; done < n;) {
    const ssize_t got = pread(fd, dst + done, n - done, static_cast<off_t>(offset + done));
    if (got < 0 && errno == EINTR) continue;
    if (got < 0) {
      throw std::runtime_error("glm5_next stream_loader: pread failed on " + shard + ": " + std::strerror(errno));
    }
    if (got == 0) {
      throw std::runtime_error("glm5_next stream_loader: truncated read (EOF) on " + shard);
    }
    done += static_cast<size_t>(got);
  }
}

inline float DecodeSrcFloat(const uint8_t* src, size_t idx, Glm5NextSrcDtype dt) noexcept {
  if (dt == Glm5NextSrcDtype::kF32) {
    float v = 0.0f;
    std::memcpy(&v, src + idx * 4u, 4u);
    return v;
  }
  uint16_t b = 0;
  std::memcpy(&b, src + idx * 2u, 2u);
  return (dt == Glm5NextSrcDtype::kBf16) ? detail::Bf16BitsToF32(b) : crucible::EmbedF16ToF32(b);
}

using ScopedFd = detail::ScopedFd;

// The upload loops derive every read and write from these fields, so check all operations before the first upload.
inline void CheckUploadOp(const Glm5NextUploadOp& op) {
  const size_t src_bytes = Glm5NextSrcElemBytes(op.src_dtype);
  const auto converts_to = [&](size_t dst_elem_bytes) {
    return op.src_dtype != Glm5NextSrcDtype::kI16 && op.file_bytes == CheckedStreamMul(op.elems, src_bytes, op.shard) &&
           op.dst_bytes == CheckedStreamMul(op.elems, dst_elem_bytes, op.shard);
  };
  bool ok = false;
  switch (op.kind) {
    case Glm5NextUploadOpKind::kRawDirect:
      ok = op.dst_bytes == op.file_bytes;
      break;
    case Glm5NextUploadOpKind::kExl3Trellis:
      ok = op.file_bytes == Glm5NextTrellisBytes(op.p0, op.p1, op.p2, op.shard) && op.dst_bytes == op.file_bytes;
      break;
    case Glm5NextUploadOpKind::kToF32:
      ok = converts_to(sizeof(float));
      break;
    case Glm5NextUploadOpKind::kToF16:
    case Glm5NextUploadOpKind::kToBf16:
      ok = converts_to(sizeof(uint16_t));
      break;
    case Glm5NextUploadOpKind::kSplitKvF16: {
      const Glm5NextSplitKvElems split(op.p0, op.p1, op.p2, op.p3, op.shard);
      ok = op.src_dtype != Glm5NextSrcDtype::kI16 && op.elems == split.total &&
           op.file_bytes == CheckedStreamMul(split.total, src_bytes, op.shard) &&
           op.dst_bytes == split.uk * sizeof(uint16_t) && op.dst2_bytes == split.uv * sizeof(uint16_t) && op.dst2;
      break;
    }
  }
  if (!ok || (op.file_bytes != 0 && !op.dst)) {
    throw std::runtime_error("glm5_next stream_loader: inconsistent upload operation on " + op.shard);
  }
}

// The open shard must be the file that supplied the offsets, and it must hold every byte range of the plan.
inline void CheckOpenShard(int fd, const std::string& shard, const std::vector<Glm5NextUploadOp>& ops,
                           const std::vector<size_t>& indices, const Glm5NextShardIdentityMap* expected_shards) {
  struct stat sb{};
  if (::fstat(fd, &sb) != 0 || !S_ISREG(sb.st_mode) || sb.st_size < 0) {
    throw std::runtime_error("glm5_next stream_loader: not a regular shard file: " + shard);
  }
  const Glm5NextShardIdentity actual{sb.st_dev, sb.st_ino, sb.st_size, true};
  bool same = true;
  if (expected_shards) {
    const auto expected = expected_shards->find(shard);
    same = expected != expected_shards->end() && expected->second == actual;
  }
  const uint64_t size = static_cast<uint64_t>(sb.st_size);
  for (const size_t i : indices) {
    const auto& op = ops[i];
    same = same && (!op.shard_id.valid || op.shard_id == actual);
    if (op.file_offset > size || op.file_bytes > size - op.file_offset) {
      throw std::runtime_error("glm5_next stream_loader: upload range lies outside shard " + shard);
    }
  }
  if (!same) throw std::runtime_error("glm5_next stream_loader: shard changed after validation: " + shard);
}

struct DefaultStageProvider {
  std::vector<std::vector<uint8_t>> stages;
  void Init(int workers, size_t stage_bytes) {
    stages.resize(static_cast<size_t>(workers));
    for (auto& s : stages) s.resize(stage_bytes);
  }
  uint8_t* StageFor(int worker, size_t need_bytes) {
    auto& s = stages[static_cast<size_t>(worker)];
    if (s.size() < need_bytes) s.resize(need_bytes);
    return s.data();
  }
};

}  // namespace stream_detail

// Executes all upload ops strictly one shard at a time in ascending file-offset order.
// Evicts Linux page cache via POSIX_FADV_DONTNEED after every bounded window and after each shard.
// DeviceSink must provide Copy1D(dst, src, bytes, worker) and Copy2D(dst, dpitch, src, spitch, width, height, worker).
// StageProvider (optional) provides StageFor(worker, need_bytes) -> uint8_t* (e.g. pinned hipHostMalloc buffer).
// expected_shards (optional) holds the identity of every shard at validation time.
template <class DeviceSink, class StageProvider = stream_detail::DefaultStageProvider>
inline Glm5NextStreamStats ExecuteGlm5NextStreamPlan(const std::string& dir, const std::vector<Glm5NextUploadOp>& ops,
                                                     const Glm5NextStreamConfig& cfg, DeviceSink& sink,
                                                     StageProvider* stage_provider = nullptr,
                                                     const Glm5NextShardIdentityMap* expected_shards = nullptr) {
  Glm5NextStreamStats stats;
  if (ops.empty()) return stats;
  for (const auto& op : ops) stream_detail::CheckUploadOp(op);
  const crucible::FatalMode caller_fatal_mode = crucible::CurrentFatalMode();

  const int workers = std::max(1, cfg.num_workers);
  const size_t stage_bytes = std::max<size_t>(4096u, cfg.stage_bytes);
  const size_t window_bytes = std::max<size_t>(stage_bytes, cfg.window_bytes);

  stream_detail::DefaultStageProvider default_stages;
  if constexpr (std::is_same_v<StageProvider, stream_detail::DefaultStageProvider>) {
    if (!stage_provider) {
      default_stages.Init(workers, stage_bytes);
      stage_provider = &default_stages;
    }
  } else {
    if (!stage_provider) throw std::invalid_argument("glm5_next stream_loader: null StageProvider");
  }

  // Group ops by shard and sort strictly by ascending file_offset within each shard.
  std::map<std::string, std::vector<size_t>> by_shard;
  for (size_t i = 0; i < ops.size(); ++i) {
    by_shard[ops[i].shard].push_back(i);
  }
  for (auto& [shard, indices] : by_shard) {
    std::sort(indices.begin(), indices.end(), [&](size_t a, size_t b) {
      return ops[a].file_offset < ops[b].file_offset;
    });
  }

  // Reusable per-worker host read buffers (bounded to stage_bytes; never allocates 476 MB / 1.26 GB vectors).
  std::vector<std::vector<uint8_t>> raw_bufs(static_cast<size_t>(workers));
  for (auto& b : raw_bufs) b.resize(stage_bytes);

  std::atomic<size_t> fadvise_calls{0};
  std::atomic<size_t> bytes_read{0};
  std::atomic<size_t> bytes_evicted{0};
  std::atomic<size_t> large_exl3_ops{0};

  auto run_op = [&](int fd, const Glm5NextUploadOp& op, int w) {
    auto& raw_vec = raw_bufs[static_cast<size_t>(w)];
    auto ensure_raw = [&](size_t n) -> uint8_t* {
      if (raw_vec.size() < n) raw_vec.resize(n);
      return raw_vec.data();
    };

    if (op.kind == Glm5NextUploadOpKind::kRawDirect) {
      const bool per_chunk_evict = op.file_bytes > stage_bytes;
      for (size_t off = 0; off < op.file_bytes; off += stage_bytes) {
        const size_t n = std::min(stage_bytes, op.file_bytes - off);
        uint8_t* stage = stage_provider->StageFor(w, n);
        stream_detail::PreadExact(fd, stage, n, op.file_offset + off, op.shard);
        bytes_read.fetch_add(n, std::memory_order_relaxed);
        sink.Copy1D(op.dst + off, stage, n, w);
        if (per_chunk_evict) {
          (void)posix_fadvise(fd, static_cast<off_t>(op.file_offset + off), static_cast<off_t>(n),
                              POSIX_FADV_DONTNEED);
          fadvise_calls.fetch_add(1, std::memory_order_relaxed);
          bytes_evicted.fetch_add(n, std::memory_order_relaxed);
        }
      }
      return;
    }

    if (op.kind == Glm5NextUploadOpKind::kExl3Trellis) {
      const int A = op.p0 / 16;
      const int B = op.p1 / 16;
      const size_t t_bytes = static_cast<size_t>(crucible::TileDwords(op.p2)) * sizeof(uint32_t);
      const size_t row_bytes = static_cast<size_t>(B) * t_bytes;
      if (op.file_bytes <= stage_bytes) {
        uint8_t* raw = ensure_raw(op.file_bytes);
        uint8_t* stage = stage_provider->StageFor(w, op.file_bytes);
        stream_detail::PreadExact(fd, raw, op.file_bytes, op.file_offset, op.shard);
        bytes_read.fetch_add(op.file_bytes, std::memory_order_relaxed);
        for (int a = 0; a < A; ++a) {
          const uint8_t* src_row = raw + static_cast<size_t>(a) * row_bytes;
          for (int b = 0; b < B; ++b) {
            std::memcpy(stage + (static_cast<size_t>(b) * static_cast<size_t>(A) + static_cast<size_t>(a)) * t_bytes,
                        src_row + static_cast<size_t>(b) * t_bytes, t_bytes);
          }
        }
        sink.Copy1D(op.dst, stage, op.file_bytes, w);
      } else {
        // Large matrix (e.g. 476 MB lm_head): stream A-strips <= stage_bytes and upload via 2D strided Copy2D!
        large_exl3_ops.fetch_add(1, std::memory_order_relaxed);
        const int a_chunk =
            static_cast<int>(std::clamp<size_t>(stage_bytes / row_bytes, 1u, static_cast<size_t>(A)));
        const size_t need = static_cast<size_t>(a_chunk) * row_bytes;
        uint8_t* raw = ensure_raw(need);
        uint8_t* stage = stage_provider->StageFor(w, need);
        for (int a0 = 0; a0 < A; a0 += a_chunk) {
          const int ac = std::min(a_chunk, A - a0);
          const size_t strip_bytes = static_cast<size_t>(ac) * row_bytes;
          const uint64_t strip_off = op.file_offset + static_cast<uint64_t>(a0) * row_bytes;
          stream_detail::PreadExact(fd, raw, strip_bytes, strip_off, op.shard);
          bytes_read.fetch_add(strip_bytes, std::memory_order_relaxed);
          for (int a = 0; a < ac; ++a) {
            const uint8_t* src_row = raw + static_cast<size_t>(a) * row_bytes;
            for (int b = 0; b < B; ++b) {
              std::memcpy(
                  stage + (static_cast<size_t>(b) * static_cast<size_t>(ac) + static_cast<size_t>(a)) * t_bytes,
                  src_row + static_cast<size_t>(b) * t_bytes, t_bytes);
            }
          }
          sink.Copy2D(op.dst + static_cast<size_t>(a0) * t_bytes, static_cast<size_t>(A) * t_bytes, stage,
                      static_cast<size_t>(ac) * t_bytes, static_cast<size_t>(ac) * t_bytes, static_cast<size_t>(B), w);
          (void)posix_fadvise(fd, static_cast<off_t>(strip_off), static_cast<off_t>(strip_bytes), POSIX_FADV_DONTNEED);
          fadvise_calls.fetch_add(1, std::memory_order_relaxed);
          bytes_evicted.fetch_add(strip_bytes, std::memory_order_relaxed);
        }
      }
      return;
    }

    if (op.kind == Glm5NextUploadOpKind::kToF32 || op.kind == Glm5NextUploadOpKind::kToF16 ||
        op.kind == Glm5NextUploadOpKind::kToBf16) {
      const size_t src_eb = Glm5NextSrcElemBytes(op.src_dtype);
      const size_t dst_eb = (op.kind == Glm5NextUploadOpKind::kToF32) ? 4u : 2u;
      const size_t max_eb = std::max(src_eb, dst_eb);
      const size_t chunk_elems = std::max<size_t>(1u, stage_bytes / max_eb);
      const bool per_chunk_evict = op.elems > chunk_elems;
      for (size_t e0 = 0; e0 < op.elems; e0 += chunk_elems) {
        const size_t ec = std::min(chunk_elems, op.elems - e0);
        const size_t sb = ec * src_eb;
        const size_t db = ec * dst_eb;
        const uint64_t chunk_off = op.file_offset + e0 * src_eb;
        uint8_t* raw = ensure_raw(sb);
        uint8_t* stage = stage_provider->StageFor(w, db);
        stream_detail::PreadExact(fd, raw, sb, chunk_off, op.shard);
        bytes_read.fetch_add(sb, std::memory_order_relaxed);
        if (op.kind == Glm5NextUploadOpKind::kToF32) {
          float* out = reinterpret_cast<float*>(stage);
          for (size_t i = 0; i < ec; ++i) out[i] = stream_detail::DecodeSrcFloat(raw, i, op.src_dtype);
        } else if (op.kind == Glm5NextUploadOpKind::kToF16) {
          uint16_t* out = reinterpret_cast<uint16_t*>(stage);
          for (size_t i = 0; i < ec; ++i) {
            out[i] = detail::HostF32ToF16Bits(stream_detail::DecodeSrcFloat(raw, i, op.src_dtype));
          }
        } else {
          uint16_t* out = reinterpret_cast<uint16_t*>(stage);
          for (size_t i = 0; i < ec; ++i) {
            out[i] = detail::HostF32ToBf16Bits(stream_detail::DecodeSrcFloat(raw, i, op.src_dtype));
          }
        }
        sink.Copy1D(op.dst + e0 * dst_eb, stage, db, w);
        if (per_chunk_evict) {
          (void)posix_fadvise(fd, static_cast<off_t>(chunk_off), static_cast<off_t>(sb), POSIX_FADV_DONTNEED);
          fadvise_calls.fetch_add(1, std::memory_order_relaxed);
          bytes_evicted.fetch_add(sb, std::memory_order_relaxed);
        }
      }
      return;
    }

    if (op.kind == Glm5NextUploadOpKind::kSplitKvF16) {
      const int H = op.p0, Dk = op.p1, Dv = op.p2, R = op.p3;
      const size_t src_eb = Glm5NextSrcElemBytes(op.src_dtype);
      const size_t head_elems = (static_cast<size_t>(Dk) + static_cast<size_t>(Dv)) * static_cast<size_t>(R);
      const size_t uk_elems = static_cast<size_t>(Dk) * static_cast<size_t>(R);
      const size_t uv_elems = static_cast<size_t>(Dv) * static_cast<size_t>(R);
      const size_t head_src_bytes = head_elems * src_eb;
      const size_t head_dst_bytes = head_elems * sizeof(uint16_t);
      const int h_chunk = static_cast<int>(
          std::clamp<size_t>(stage_bytes / std::max(head_src_bytes, head_dst_bytes), 1u, static_cast<size_t>(H)));
      const bool per_chunk_evict = H > h_chunk;
      uint8_t* raw = ensure_raw(static_cast<size_t>(h_chunk) * head_src_bytes);
      uint8_t* stage = stage_provider->StageFor(w, static_cast<size_t>(h_chunk) * head_dst_bytes);
      for (int h0 = 0; h0 < H; h0 += h_chunk) {
        const int hc = std::min(h_chunk, H - h0);
        const size_t sb = static_cast<size_t>(hc) * head_src_bytes;
        const uint64_t chunk_off = op.file_offset + static_cast<uint64_t>(h0) * head_src_bytes;
        stream_detail::PreadExact(fd, raw, sb, chunk_off, op.shard);
        bytes_read.fetch_add(sb, std::memory_order_relaxed);
        uint16_t* uk_stage = reinterpret_cast<uint16_t*>(stage);
        uint16_t* uv_stage = uk_stage + static_cast<size_t>(hc) * uk_elems;
        if (op.src_dtype == Glm5NextSrcDtype::kF16) {
          for (int h = 0; h < hc; ++h) {
            const uint8_t* hs = raw + static_cast<size_t>(h) * head_src_bytes;
            std::memcpy(uk_stage + static_cast<size_t>(h) * uk_elems, hs, uk_elems * sizeof(uint16_t));
            std::memcpy(uv_stage + static_cast<size_t>(h) * uv_elems, hs + uk_elems * sizeof(uint16_t),
                        uv_elems * sizeof(uint16_t));
          }
        } else {
          for (int h = 0; h < hc; ++h) {
            const size_t base = static_cast<size_t>(h) * head_elems;
            uint16_t* duk = uk_stage + static_cast<size_t>(h) * uk_elems;
            uint16_t* duv = uv_stage + static_cast<size_t>(h) * uv_elems;
            for (size_t i = 0; i < uk_elems; ++i) {
              duk[i] = detail::HostF32ToF16Bits(stream_detail::DecodeSrcFloat(raw, base + i, op.src_dtype));
            }
            for (size_t i = 0; i < uv_elems; ++i) {
              duv[i] = detail::HostF32ToF16Bits(stream_detail::DecodeSrcFloat(raw, base + uk_elems + i, op.src_dtype));
            }
          }
        }
        sink.Copy1D(op.dst + static_cast<size_t>(h0) * uk_elems * sizeof(uint16_t),
                    reinterpret_cast<const uint8_t*>(uk_stage), static_cast<size_t>(hc) * uk_elems * sizeof(uint16_t), w);
        sink.Copy1D(op.dst2 + static_cast<size_t>(h0) * uv_elems * sizeof(uint16_t),
                    reinterpret_cast<const uint8_t*>(uv_stage), static_cast<size_t>(hc) * uv_elems * sizeof(uint16_t), w);
        if (per_chunk_evict) {
          (void)posix_fadvise(fd, static_cast<off_t>(chunk_off), static_cast<off_t>(sb), POSIX_FADV_DONTNEED);
          fadvise_calls.fetch_add(1, std::memory_order_relaxed);
          bytes_evicted.fetch_add(sb, std::memory_order_relaxed);
        }
      }
      return;
    }
  };

  for (const auto& [shard, indices] : by_shard) {
    const std::string path = (shard.find('/') == std::string::npos) ? (dir + "/" + shard) : shard;
    const stream_detail::ScopedFd fd_guard(::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK));
    const int raw_fd = fd_guard.fd;
    if (raw_fd < 0) {
      throw std::runtime_error("glm5_next stream_loader: cannot open shard " + shard + ": " + std::strerror(errno));
    }
    stream_detail::CheckOpenShard(raw_fd, shard, ops, indices, expected_shards);
    stats.max_open_shard_fds = std::max<size_t>(stats.max_open_shard_fds, 1u);
    (void)posix_fadvise(raw_fd, 0, 0, POSIX_FADV_SEQUENTIAL);

    // Process ops in bounded sequential windows so Linux page cache never exceeds ~window_bytes.
    for (size_t pos = 0; pos < indices.size();) {
      const size_t win_start_idx = pos;
      const uint64_t win_file_begin = ops[indices[pos]].file_offset;
      uint64_t win_file_end = win_file_begin;
      size_t win_bytes = 0;
      while (pos < indices.size()) {
        const auto& op = ops[indices[pos]];
        if (pos > win_start_idx && op.file_bytes > window_bytes - win_bytes) break;
        win_bytes += op.file_bytes;
        win_file_end = std::max(win_file_end, op.file_offset + op.file_bytes);
        ++pos;
        if (win_bytes >= window_bytes) break;
      }
      const size_t win_count = pos - win_start_idx;
      const int active_workers = static_cast<int>(std::min(static_cast<size_t>(workers), win_count));
      if (active_workers <= 1) {
        for (size_t k = 0; k < win_count; ++k) run_op(raw_fd, ops[indices[win_start_idx + k]], 0);
      } else {
        std::atomic<size_t> next{0};
        std::exception_ptr first_err;
        std::mutex err_mu;
        auto worker_fn = [&](int w) {
          const crucible::FatalScope fatal_scope(caller_fatal_mode);
          try {
            for (size_t k; (k = next.fetch_add(1, std::memory_order_relaxed)) < win_count;) {
              run_op(raw_fd, ops[indices[win_start_idx + k]], w);
            }
          } catch (...) {
            next.store(win_count, std::memory_order_relaxed);
            std::lock_guard<std::mutex> lock(err_mu);
            if (!first_err) first_err = std::current_exception();
          }
        };
        std::vector<std::thread> pool;
        pool.reserve(static_cast<size_t>(active_workers - 1));
        try {
          for (int w = 1; w < active_workers; ++w) pool.emplace_back(worker_fn, w);
        } catch (...) {
          next.store(win_count, std::memory_order_relaxed);
          for (auto& t : pool) {
            if (t.joinable()) t.join();
          }
          throw;
        }
        worker_fn(0);
        for (auto& t : pool) t.join();
        if (first_err) std::rethrow_exception(first_err);
      }

      if (win_file_end > win_file_begin) {
        const size_t span = static_cast<size_t>(win_file_end - win_file_begin);
        (void)posix_fadvise(raw_fd, static_cast<off_t>(win_file_begin), static_cast<off_t>(span), POSIX_FADV_DONTNEED);
        fadvise_calls.fetch_add(1, std::memory_order_relaxed);
        bytes_evicted.fetch_add(span, std::memory_order_relaxed);
      }
      ++stats.windows_processed;
      stats.ops_completed += win_count;
    }

    (void)posix_fadvise(raw_fd, 0, 0, POSIX_FADV_DONTNEED);
    fadvise_calls.fetch_add(1, std::memory_order_relaxed);
    ++stats.shards_loaded;
  }

  stats.fadvise_dontneed_calls = fadvise_calls.load(std::memory_order_relaxed);
  stats.bytes_read = bytes_read.load(std::memory_order_relaxed);
  stats.bytes_evicted = bytes_evicted.load(std::memory_order_relaxed);
  stats.large_exl3_strip_ops = large_exl3_ops.load(std::memory_order_relaxed);
  return stats;
}

}  // namespace crucible::glm5next
