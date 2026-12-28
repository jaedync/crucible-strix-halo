// Bounded-staging, single-shard-at-a-time streaming checkpoint validator and uploader for deepseek_v41.
// Pure host C++20 with zero HIP dependency so CPU unit tests verify exact byte parity, shard/offset ordering,
// open-fd cap (<= 1), POSIX_FADV_DONTNEED eviction, wo_a.slice.{0..7}, EXL3 K=1..8, and fail-closed I/O.
#pragma once

#include <fcntl.h>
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

#include "expert_stripe.h"
#include "../../exl3/host_exl3.h"
#include "../../exl3/safetensors.h"
#include "../../runtime/fatal.h"
#include "config.h"
#include "fp8_checkpoint.h"

namespace crucible::deepseekv41 {

enum class Dsv41UploadOpKind : uint8_t {
  kRawDirect = 0,
  kExl3Trellis = 1,
  kToF32 = 2,
  kToF16 = 3,
  kToBf16 = 4,
};

enum class Dsv41SrcDtype : uint8_t {
  kF32 = 0,
  kBf16 = 1,
  kF16 = 2,
  kI16 = 3,
  kE4M3 = 4,
  kE8M0 = 5,
};

inline Dsv41SrcDtype ParseDsv41SrcDtype(const std::string& dt, const std::string& name) {
  if (dt == "F32") return Dsv41SrcDtype::kF32;
  if (dt == "BF16") return Dsv41SrcDtype::kBf16;
  if (dt == "F16") return Dsv41SrcDtype::kF16;
  if (dt == "I16") return Dsv41SrcDtype::kI16;
  throw std::runtime_error("deepseek_v41 stream_loader: unsupported dtype " + dt + " on " + name);
}

inline size_t Dsv41SrcElemBytes(Dsv41SrcDtype dt) noexcept {
  if (dt == Dsv41SrcDtype::kE4M3 || dt == Dsv41SrcDtype::kE8M0) return 1u;
  return dt == Dsv41SrcDtype::kF32 ? 4u : 2u;
}

struct Dsv41UploadOp {
  bool striped = false;

  // Keep the existing 2D upload for matrices that exceed one staging buffer.
  bool StripeIfFits(size_t stage_bytes) {
    striped = kind == Dsv41UploadOpKind::kExl3Trellis && Dsv41ExpertColumn::Supports(p2) && file_bytes <= stage_bytes;
    return striped;
  }

  std::string shard;
  Dsv41ShardIdentity shard_id;
  uint64_t file_offset = 0;
  size_t file_bytes = 0;
  uint8_t* dst = nullptr;
  size_t dst_bytes = 0;
  size_t elems = 0;
  Dsv41UploadOpKind kind = Dsv41UploadOpKind::kRawDirect;
  Dsv41SrcDtype src_dtype = Dsv41SrcDtype::kF16;
  int p0 = 0;  // in_dim (EXL3)
  int p1 = 0;  // out_dim (EXL3)
  int p2 = 0;  // k (EXL3)
  std::shared_ptr<const st::TensorInfo> fp8_weights;  // For range checks on the matching scale op.
  Dsv41ShardIdentity fp8_weight_shard_id;
};

// Defaults enforce <= 64 MiB combined host staging across 4 workers (8 MiB raw + 8 MiB pinned per worker)
// and a 64 MiB POSIX_FADV_DONTNEED eviction window.
struct Dsv41StreamConfig {
  int num_workers = 4;
  size_t stage_bytes = size_t(8) << 20;
  size_t window_bytes = size_t(64) << 20;
};

inline size_t CheckedStreamMul(size_t a, size_t b, const char* what) {
  if (a != 0u && b > std::numeric_limits<size_t>::max() / a) {
    throw std::overflow_error(std::string("deepseek_v41 stream_loader overflow: ") + what);
  }
  return a * b;
}

inline bool ValidDsv41Exl3Dim(int dim) noexcept { return dim > 0 && dim % 128 == 0; }

// Bytes of one in-tile row [out/16][TileDwords(k)] of a trellis.
inline size_t Dsv41TrellisRowBytes(int out_dim, int k) {
  if (!ValidDsv41Exl3Dim(out_dim) || !crucible::exl3_host::IsSupportedHostExl3K(k)) {
    throw std::invalid_argument("deepseek_v41 stream_loader: invalid EXL3 output width or K");
  }
  return CheckedStreamMul(static_cast<size_t>(out_dim / 16),
                          static_cast<size_t>(crucible::TileDwords(k)) * sizeof(uint32_t), "exl3_row_bytes");
}

inline size_t Dsv41StageBytes(const std::vector<Dsv41UploadOp>& ops, const Dsv41StreamConfig& cfg) {
  size_t stage = std::max<size_t>(4096, cfg.stage_bytes);
  // A transposed EXL3 strip must hold at least one complete row of tiles.
  for (const auto& op : ops) {
    if (op.kind == Dsv41UploadOpKind::kExl3Trellis)
      stage = std::max(stage, Dsv41TrellisRowBytes(op.p1, op.p2));
  }
  if (stage > (size_t{32} << 20) / std::max(1, cfg.num_workers))
    throw std::invalid_argument("deepseek_v41: reduce upload workers or stage size to fit 64 MiB");
  return stage;
}

struct Dsv41StreamStats {
  size_t shards_loaded = 0;
  size_t ops_completed = 0;
  size_t windows_processed = 0;
  size_t max_open_shard_fds = 0;
  size_t fadvise_dontneed_calls = 0;
  size_t bytes_read = 0;
  size_t bytes_evicted = 0;
  size_t large_exl3_strip_ops = 0;
  size_t staging_bytes = 0;
};

// The reader took the identity when it read the header. A plain checkpoint keeps none, so take the current file.
inline Dsv41ShardIdentity PlannedDsv41Shard(const auto& ck, const std::string& file) {
  if constexpr (std::is_same_v<std::remove_cvref_t<decltype(ck)>, Dsv41TensorReader>) return ck.ShardIdentity(file);
  else return StatDsv41Shard(ck.PathOf(file));
}

inline Dsv41UploadOp MakeDsv41RawDirectOp(auto& ck, const std::string& name, uint8_t* dst, size_t bytes) {
  const st::TensorInfo& ti = ck.Info(name);
  if (static_cast<size_t>(ti.end - ti.begin) != bytes) {
    throw std::runtime_error("deepseek_v41 stream_loader: raw byte count mismatch on " + name);
  }
  Dsv41UploadOp op;
  op.shard = ti.file;
  op.shard_id = PlannedDsv41Shard(ck, ti.file);
  op.file_offset = ti.begin;
  op.file_bytes = bytes;
  op.dst = dst;
  op.dst_bytes = bytes;
  op.kind = Dsv41UploadOpKind::kRawDirect;
  if (ti.dtype == "F8_E8M0") {
    if (!name.ends_with(".scale")) throw std::runtime_error("deepseek_v41: expected FP8 scale suffix");
    const auto& w = ck.Info(name.substr(0, name.size() - 6) + ".weight");
    if (w.dtype != "F8_E4M3" || w.shape.size() != 2 || w.shape[0] <= 0 || w.shape[1] <= 0 ||
        w.shape[0] % 32 || w.shape[1] % 32 || ti.shape != std::vector<int64_t>{w.shape[0] / 32, w.shape[1] / 32})
      throw std::runtime_error("deepseek_v41: mismatched block scale on " + name);
    op.fp8_weights = std::make_shared<st::TensorInfo>(w);
    op.fp8_weight_shard_id = PlannedDsv41Shard(ck, w.file);
  }
  // Only raw copies support FP8. Scalar conversion ops must not interpret byte codes as halves.
  op.src_dtype = ti.dtype == "F8_E4M3" ? Dsv41SrcDtype::kE4M3 :
                 ti.dtype == "F8_E8M0" ? Dsv41SrcDtype::kE8M0 : ParseDsv41SrcDtype(ti.dtype, name);
  return op;
}

inline Dsv41UploadOp MakeDsv41Exl3TrellisOp(auto& ck, const std::string& name, uint8_t* dst, int in_dim,
                                            int out_dim, int k) {
  if (!crucible::exl3_host::IsSupportedHostExl3K(k) || in_dim <= 0 || out_dim <= 0 || (in_dim % 128) != 0 ||
      (out_dim % 128) != 0) {
    throw std::runtime_error("deepseek_v41 stream_loader: invalid EXL3 shape/width on " + name);
  }
  const st::TensorInfo& ti = ck.Info(name);
  if (ti.dtype != "I16" || ti.shape.size() != 3 || ti.shape[0] != (in_dim / 16) || ti.shape[1] != (out_dim / 16)) {
    throw std::runtime_error("deepseek_v41 stream_loader: invalid EXL3 trellis metadata on " + name);
  }
  const size_t n_tiles = CheckedStreamMul(static_cast<size_t>(in_dim / 16), static_cast<size_t>(out_dim / 16), "exl3_tiles");
  const size_t bytes =
      CheckedStreamMul(n_tiles, CheckedStreamMul(static_cast<size_t>(crucible::TileDwords(k)), sizeof(uint32_t), "exl3_tbytes"),
                       "exl3_bytes");
  if (static_cast<size_t>(ti.end - ti.begin) != bytes) {
    throw std::runtime_error("deepseek_v41 stream_loader: trellis byte count mismatch on " + name);
  }
  Dsv41UploadOp op;
  op.shard = ti.file;
  op.shard_id = PlannedDsv41Shard(ck, ti.file);
  op.file_offset = ti.begin;
  op.file_bytes = bytes;
  op.dst = dst;
  op.dst_bytes = bytes;
  op.kind = Dsv41UploadOpKind::kExl3Trellis;
  op.src_dtype = Dsv41SrcDtype::kI16;
  op.p0 = in_dim;
  op.p1 = out_dim;
  op.p2 = k;
  return op;
}

inline Dsv41UploadOp MakeDsv41ToF32Op(auto& ck, const std::string& name, uint8_t* dst, size_t elems,
                                      size_t elem_offset = 0) {
  const st::TensorInfo& ti = ck.Info(name);
  const Dsv41SrcDtype sdt = ParseDsv41SrcDtype(ti.dtype, name);
  if (sdt == Dsv41SrcDtype::kI16) {
    throw std::runtime_error("deepseek_v41 stream_loader: integer dtype I16 not allowed for F32 op on " + name);
  }
  const size_t eb = Dsv41SrcElemBytes(sdt);
  const size_t file_bytes = CheckedStreamMul(elems, eb, "to_f32_file_bytes");
  const size_t byte_off = CheckedStreamMul(elem_offset, eb, "to_f32_byte_off");
  const size_t dst_bytes = CheckedStreamMul(elems, sizeof(float), "to_f32_dst_bytes");
  const size_t total_tensor_bytes = static_cast<size_t>(ti.end - ti.begin);
  if (byte_off > total_tensor_bytes || file_bytes > total_tensor_bytes - byte_off) {
    throw std::runtime_error("deepseek_v41 stream_loader: F32 source byte mismatch on " + name);
  }
  if (elem_offset == 0 && file_bytes != total_tensor_bytes) {
    throw std::runtime_error("deepseek_v41 stream_loader: F32 full tensor byte mismatch on " + name);
  }
  Dsv41UploadOp op;
  op.shard = ti.file;
  op.shard_id = PlannedDsv41Shard(ck, ti.file);
  op.file_offset = ti.begin + byte_off;
  op.file_bytes = file_bytes;
  op.dst = dst;
  op.dst_bytes = dst_bytes;
  op.elems = elems;
  op.kind = (sdt == Dsv41SrcDtype::kF32) ? Dsv41UploadOpKind::kRawDirect : Dsv41UploadOpKind::kToF32;
  op.src_dtype = sdt;
  return op;
}

inline Dsv41UploadOp MakeDsv41SliceToF32Op(auto& ck, const std::string& name, uint8_t* dst, size_t elems,
                                           size_t elem_offset) {
  const st::TensorInfo& ti = ck.Info(name);
  const Dsv41SrcDtype sdt = ParseDsv41SrcDtype(ti.dtype, name);
  if (sdt == Dsv41SrcDtype::kI16) {
    throw std::runtime_error("deepseek_v41 stream_loader: integer dtype I16 not allowed for slice F32 op on " + name);
  }
  const size_t eb = Dsv41SrcElemBytes(sdt);
  const size_t file_bytes = CheckedStreamMul(elems, eb, "slice_f32_file_bytes");
  const size_t byte_off = CheckedStreamMul(elem_offset, eb, "slice_f32_byte_off");
  const size_t dst_bytes = CheckedStreamMul(elems, sizeof(float), "slice_f32_dst_bytes");
  const size_t total_tensor_bytes = static_cast<size_t>(ti.end - ti.begin);
  if (byte_off > total_tensor_bytes || file_bytes > total_tensor_bytes - byte_off) {
    throw std::runtime_error("deepseek_v41 stream_loader: slice F32 byte range exceeds tensor on " + name);
  }
  Dsv41UploadOp op;
  op.shard = ti.file;
  op.shard_id = PlannedDsv41Shard(ck, ti.file);
  op.file_offset = ti.begin + byte_off;
  op.file_bytes = file_bytes;
  op.dst = dst;
  op.dst_bytes = dst_bytes;
  op.elems = elems;
  op.kind = (sdt == Dsv41SrcDtype::kF32) ? Dsv41UploadOpKind::kRawDirect : Dsv41UploadOpKind::kToF32;
  op.src_dtype = sdt;
  return op;
}

inline Dsv41UploadOp MakeDsv41ToF16Op(auto& ck, const std::string& name, uint8_t* dst, size_t elems) {
  const st::TensorInfo& ti = ck.Info(name);
  const Dsv41SrcDtype sdt = ParseDsv41SrcDtype(ti.dtype, name);
  if (sdt == Dsv41SrcDtype::kI16) {
    throw std::runtime_error("deepseek_v41 stream_loader: integer dtype I16 not allowed for F16 op on " + name);
  }
  const size_t file_bytes = CheckedStreamMul(elems, Dsv41SrcElemBytes(sdt), "to_f16_file_bytes");
  const size_t dst_bytes = CheckedStreamMul(elems, sizeof(uint16_t), "to_f16_dst_bytes");
  if (static_cast<size_t>(ti.end - ti.begin) != file_bytes) {
    throw std::runtime_error("deepseek_v41 stream_loader: F16 source byte mismatch on " + name);
  }
  Dsv41UploadOp op;
  op.shard = ti.file;
  op.shard_id = PlannedDsv41Shard(ck, ti.file);
  op.file_offset = ti.begin;
  op.file_bytes = file_bytes;
  op.dst = dst;
  op.dst_bytes = dst_bytes;
  op.elems = elems;
  op.kind = (sdt == Dsv41SrcDtype::kF16) ? Dsv41UploadOpKind::kRawDirect : Dsv41UploadOpKind::kToF16;
  op.src_dtype = sdt;
  return op;
}

inline Dsv41UploadOp MakeDsv41ToBf16Op(auto& ck, const std::string& name, uint8_t* dst, size_t elems) {
  const st::TensorInfo& ti = ck.Info(name);
  const Dsv41SrcDtype sdt = ParseDsv41SrcDtype(ti.dtype, name);
  if (sdt == Dsv41SrcDtype::kI16) {
    throw std::runtime_error("deepseek_v41 stream_loader: integer dtype I16 not allowed for BF16 op on " + name);
  }
  const size_t file_bytes = CheckedStreamMul(elems, Dsv41SrcElemBytes(sdt), "to_bf16_file_bytes");
  const size_t dst_bytes = CheckedStreamMul(elems, sizeof(uint16_t), "to_bf16_dst_bytes");
  if (static_cast<size_t>(ti.end - ti.begin) != file_bytes) {
    throw std::runtime_error("deepseek_v41 stream_loader: BF16 source byte mismatch on " + name);
  }
  Dsv41UploadOp op;
  op.shard = ti.file;
  op.shard_id = PlannedDsv41Shard(ck, ti.file);
  op.file_offset = ti.begin;
  op.file_bytes = file_bytes;
  op.dst = dst;
  op.dst_bytes = dst_bytes;
  op.elems = elems;
  op.kind = (sdt == Dsv41SrcDtype::kBf16) ? Dsv41UploadOpKind::kRawDirect : Dsv41UploadOpKind::kToBf16;
  op.src_dtype = sdt;
  return op;
}

// Fail-closed metadata + EXL3 mul1 marker validation (zero full-shard payload reads via st::NoMappedReads).
struct Dsv41ValidatedLinear {
  int in_dim = 0;
  int out_dim = 0;
  int exl3_k = 0;  // 0 => dense; >0 => EXL3 mul1 K in {1, 15, 2, 25, 3, 35, 4..8}
  std::string prefix;
};

namespace stream_detail {

inline void PreadExact(int fd, uint8_t* dst, size_t n, uint64_t offset, const std::string& shard) {
  for (size_t done = 0; done < n;) {
    const ssize_t got = ::pread(fd, dst + done, n - done, static_cast<off_t>(offset + done));
    if (got < 0 && errno == EINTR) continue;
    if (got < 0) {
      throw std::runtime_error("deepseek_v41 stream_loader: pread failed on " + shard + ": " + std::strerror(errno));
    }
    if (got == 0) {
      throw std::runtime_error("deepseek_v41 stream_loader: truncated read (EOF) on " + shard);
    }
    done += static_cast<size_t>(got);
  }
}

inline float DecodeSrcFloat(const uint8_t* src, size_t idx, Dsv41SrcDtype dt) noexcept {
  if (dt == Dsv41SrcDtype::kF32) {
    float v = 0.0f;
    std::memcpy(&v, src + idx * 4u, 4u);
    return v;
  }
  uint16_t b = 0;
  std::memcpy(&b, src + idx * 2u, 2u);
  return (dt == Dsv41SrcDtype::kBf16) ? crucible::exl3_host::Bf16BitsToF32(b) : crucible::exl3_host::HalfBitsToF32(b);
}

inline std::string ShardPath(const std::string& dir, const std::string& shard) {
  return shard.find('/') == std::string::npos ? dir + "/" + shard : shard;
}

// The upload loops derive every read and write from these fields, so check all operations before the first upload.
inline void CheckUploadOp(const Dsv41UploadOp& op) {
  const auto converts_to = [&](size_t dst_elem_bytes) {
    const bool is_float = op.src_dtype == Dsv41SrcDtype::kF32 || op.src_dtype == Dsv41SrcDtype::kBf16 ||
                          op.src_dtype == Dsv41SrcDtype::kF16;
    return is_float && op.file_bytes == CheckedStreamMul(op.elems, Dsv41SrcElemBytes(op.src_dtype), "op_file_bytes") &&
           op.dst_bytes == CheckedStreamMul(op.elems, dst_elem_bytes, "op_dst_bytes");
  };
  bool ok = false;
  switch (op.kind) {
    case Dsv41UploadOpKind::kRawDirect:
      ok = op.dst_bytes == op.file_bytes;
      break;
    case Dsv41UploadOpKind::kExl3Trellis:
      ok = ValidDsv41Exl3Dim(op.p0) && op.dst_bytes == op.file_bytes &&
           op.file_bytes == CheckedStreamMul(static_cast<size_t>(op.p0 / 16), Dsv41TrellisRowBytes(op.p1, op.p2),
                                             "op_trellis_bytes");
      break;
    case Dsv41UploadOpKind::kToF32:
      ok = converts_to(sizeof(float));
      break;
    case Dsv41UploadOpKind::kToF16:
    case Dsv41UploadOpKind::kToBf16:
      ok = converts_to(sizeof(uint16_t));
      break;
  }
  if (!ok || (op.file_bytes != 0 && !op.dst)) {
    throw std::runtime_error("deepseek_v41 stream_loader: inconsistent upload operation on " + op.shard);
  }
}

// Codes up to 246 cannot overflow: 448 * 2^119 fits in FP32. For higher
// exponents the answer depends on the corresponding 32x32 tile. Reuse the
// idle upload stages and close each scale file before opening its weights.
// These reads are a check, not a part of the upload, so the stream statistics leave them out.
inline void CheckLargeFp8Scales(const std::string& dir, const Dsv41UploadOp& op, uint8_t* scales,
                               uint8_t* weights, size_t stage_bytes) {
  const auto& w = *op.fp8_weights;
  if (w.shape.size() != 2 || w.shape[0] <= 0 || w.shape[1] <= 0 || w.shape[0] % 32 || w.shape[1] % 32 ||
      w.end < w.begin) {
    throw std::runtime_error("deepseek_v41: invalid FP8 weight for the scale in " + op.shard);
  }
  const size_t rows = static_cast<size_t>(w.shape[0]), cols = static_cast<size_t>(w.shape[1]), scale_cols = cols / 32;
  if (CheckedStreamMul(rows, cols, "fp8_weight_bytes") != w.end - w.begin || op.file_bytes != rows / 32 * scale_cols) {
    throw std::runtime_error("deepseek_v41: FP8 scale and weight sizes differ in " + op.shard);
  }
  for (size_t base = 0; base < op.file_bytes; base += stage_bytes) {
    const size_t n = std::min(stage_bytes, op.file_bytes - base);
    {
      const Dsv41ShardFile file(ShardPath(dir, op.shard), op.shard_id);
      file.RequireRange(op.file_offset, op.file_bytes);
      PreadExact(file.Fd(), scales, n, op.file_offset + base, op.shard);
      (void)::posix_fadvise(file.Fd(), static_cast<off_t>(op.file_offset + base), static_cast<off_t>(n),
                            POSIX_FADV_DONTNEED);
    }
    const auto peak = *std::max_element(scales, scales + n);
    if (peak == 255) throw std::runtime_error("deepseek_v41: invalid UE8M0 scale in " + op.shard);
    if (peak <= 246) continue;
    const Dsv41ShardFile file(ShardPath(dir, w.file), op.fp8_weight_shard_id);
    file.RequireRange(w.begin, w.end - w.begin);
    for (size_t i = 0; i < n; ++i) {
      if (scales[i] <= 246) continue;
      const size_t tile = base + i;
      const size_t start = (tile / scale_cols) * 32 * cols + (tile % scale_cols) * 32;
      const float scale = F8E8M0ToF32(scales[i]);
      for (int r = 0; r < 32; ++r) {
        PreadExact(file.Fd(), weights, 32, w.begin + start + static_cast<size_t>(r) * cols, w.file);
        for (int j = 0; j < 32; ++j) {
          if (!std::isfinite(F8E4M3FnToF32(weights[j]) * scale))
            throw std::runtime_error("deepseek_v41: FP8 block overflows FP32 in " + w.file);
        }
      }
    }
    // Once for all tiles: tiles in one block row share pages.
    (void)::posix_fadvise(file.Fd(), static_cast<off_t>(w.begin), static_cast<off_t>(w.end - w.begin),
                          POSIX_FADV_DONTNEED);
  }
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

inline std::string PickExistingName(const Dsv41TensorReader& ck, const std::string& a, const std::string& b) {
  if (ck.Has(a)) return a;
  if (ck.Has(b)) return b;
  return a;
}

inline void ValidateDenseShape(Dsv41TensorReader& ck, const std::string& name, const std::vector<int64_t>& shape) {
  const st::TensorInfo& ti = ck.Info(name);
  if (ti.dtype != "F32" && ti.dtype != "BF16" && ti.dtype != "F16") {
    throw std::runtime_error("deepseek_v41 validate: expected F32/BF16/F16 on " + name + ", got " + ti.dtype);
  }
  if (ti.shape != shape) {
    throw std::runtime_error("deepseek_v41 validate: shape mismatch on " + name);
  }
}

inline Dsv41ValidatedLinear ValidateLinearMeta(Dsv41TensorReader& ck, const std::string& prefix, int in_dim, int out_dim) {
  Dsv41ValidatedLinear out;
  out.in_dim = in_dim;
  out.out_dim = out_dim;
  out.prefix = prefix;

  if (ck.Has(prefix + ".mcg")) {
    throw std::runtime_error("deepseek_v41 validate: unsupported .mcg codebook on " + prefix);
  }
  if (ck.Has(prefix + ".out_scales")) {
    throw std::runtime_error("deepseek_v41 validate: unfused .out_scales not supported on " + prefix);
  }
  const std::string trellis_name = prefix + ".trellis";
  if (ck.Has(trellis_name)) {
    if ((in_dim % 128) != 0 || (out_dim % 128) != 0) {
      throw std::runtime_error("deepseek_v41 validate: EXL3 dims must be multiples of 128 on " + prefix);
    }
    const st::TensorInfo& ti = ck.Info(trellis_name);
    if (ti.dtype != "I16" || ti.shape.size() != 3 || ti.shape[0] != (in_dim / 16) || ti.shape[1] != (out_dim / 16)) {
      throw std::runtime_error("deepseek_v41 validate: invalid EXL3 trellis shape/dtype on " + trellis_name);
    }
    const int k = crucible::exl3_host::WidthCodeFromTrellisWords(ti.shape[2]);
    if (!crucible::exl3_host::IsSupportedHostExl3K(k)) {
      throw std::runtime_error("deepseek_v41 validate: unsupported EXL3 trellis width on " + trellis_name);
    }
    const std::string mul1_name = prefix + ".mul1";
    if (!ck.Has(mul1_name)) {
      throw std::runtime_error("deepseek_v41 validate: missing .mul1 codebook marker on " + prefix);
    }
    const st::TensorInfo& mi = ck.Info(mul1_name);
    if (mi.dtype != "I32" || (mi.end - mi.begin) != sizeof(uint32_t)) {
      throw std::runtime_error("deepseek_v41 validate: .mul1 marker must be 4-byte I32 scalar on " + prefix);
    }
    uint32_t marker = 0;
    ck.ReadBytes(mul1_name, &marker, sizeof(marker));
    const int cb = crucible::Exl3CodebookOfMarker(marker, false, prefix);
    if (cb != crucible::kCbMul1) {
      throw std::runtime_error("deepseek_v41 validate: non-mul1 codebook on " + prefix);
    }
    const st::TensorInfo& in_sc = ck.Info(prefix + ".suh");
    const st::TensorInfo& out_sc = ck.Info(prefix + ".svh");
    if (in_sc.dtype != "F16" || in_sc.shape.size() != 1 || in_sc.shape[0] != in_dim || out_sc.dtype != "F16" ||
        out_sc.shape.size() != 1 || out_sc.shape[0] != out_dim) {
      throw std::runtime_error("deepseek_v41 validate: invalid EXL3 scale shapes/dtypes on " + prefix);
    }
    out.exl3_k = k;
    return out;
  }

  if (Dsv41BlockFp8(ck, prefix, in_dim, out_dim)) return out;
  ValidateDenseShape(ck, prefix + ".weight", {out_dim, in_dim});
  out.exl3_k = 0;
  return out;
}

inline Dsv41ValidatedLinear ValidateLinearAlt(Dsv41TensorReader& ck, const std::string& p1, const std::string& p2,
                                              int in_dim, int out_dim) {
  if (ck.Has(p1 + ".trellis") || ck.Has(p1 + ".weight")) return ValidateLinearMeta(ck, p1, in_dim, out_dim);
  return ValidateLinearMeta(ck, p2, in_dim, out_dim);
}

inline void ValidateWoA(Dsv41TensorReader& ck, const std::string& prefix, int in, int rank, int groups) {
  if (Dsv41BlockFp8(ck, prefix, in, rank * groups)) {
    if (rank % 32) throw std::runtime_error("deepseek_v41: unaligned FP8 group on " + prefix);
  } else {
    ValidateDenseShape(ck, prefix + ".weight", {rank * groups, in});
  }
}

struct Dsv41VisionPrefixes {
  std::string vision;   // "vision" or "model.vision"
  std::string aligner;  // "aligner" or "model.aligner"
  std::string delim;    // "" or "model."
};

inline Dsv41VisionPrefixes ResolveDsv41VisionPrefixes(const Dsv41TensorReader& ck) {
  Dsv41VisionPrefixes p;
  if (ck.Has("vision.patch_embed.proj.weight")) p.vision = "vision";
  else if (ck.Has("model.vision.patch_embed.proj.weight")) p.vision = "model.vision";
  else {
    throw std::runtime_error(
        "deepseek_v41 validate: --vision 1 requested, but checkpoint is missing vision.patch_embed.proj.weight");
  }
  p.aligner = (ck.Has("aligner.w1.trellis") || ck.Has("aligner.w1.weight")) ? "aligner" : "model.aligner";
  p.delim = ck.Has("image_start") ? "" : "model.";
  return p;
}

inline void ValidatePatchEmbedShape(Dsv41TensorReader& ck, const std::string& name, int hidden, int patch_size) {
  const st::TensorInfo& ti = ck.Info(name);
  if (ti.dtype != "F32" && ti.dtype != "BF16" && ti.dtype != "F16") {
    throw std::runtime_error("deepseek_v41 validate: expected F32/BF16/F16 on " + name + ", got " + ti.dtype);
  }
  const int pdim = 3 * patch_size * patch_size;
  const bool ok2 = (ti.shape.size() == 2 && ti.shape[0] == hidden && ti.shape[1] == pdim);
  const bool ok4 = (ti.shape.size() == 4 && ti.shape[0] == hidden && ti.shape[1] == 3 &&
                    ti.shape[2] == patch_size && ti.shape[3] == patch_size);
  if (!ok2 && !ok4) {
    throw std::runtime_error("deepseek_v41 validate: invalid patch embed shape on " + name);
  }
}

}  // namespace stream_detail

struct Dsv41PackValidationSummary {
  size_t exl3_matrices = 0;
  size_t dense_matrices = 0;
  bool has_dspark = false;
  bool has_vision = false;
  bool vision_is_exl3 = false;
  EngramSsdTable engram_table;
};

// Reuse one upload stage after the normal model stream releases its raw buffers.
// Only the dequantized wkv projection and the two norms go to the device.
template <class DeviceSink>
inline void UploadDsv41EngramProjection(const EngramSsdTable& table, int slot, uint8_t* wkv, uint8_t* q, uint8_t* k,
                                        uint8_t* stage, size_t stage_bytes, DeviceSink& sink) {
  table.StreamProjection(
      slot, stage, stage_bytes,
      [&](size_t pos, const uint16_t* data, size_t n) {
        sink.Copy1D(wkv + pos * 2, reinterpret_cast<const uint8_t*>(data), n * 2, 0);
      },
      [&](bool query, size_t pos, const float* data, size_t n) {
        sink.Copy1D((query ? q : k) + pos * 4, reinterpret_cast<const uint8_t*>(data), n * 4, 0);
      });
}

// Validate Engram headers via pread before any model shard can be mapped.
// Validate all backbone (and optional DSpark MTP) tensors under st::NoMappedReads.
inline Dsv41PackValidationSummary ValidateDeepseekV41Pack(Dsv41TensorReader& ck, const DeepseekV41Config& cfg,
                                                          bool include_mtp, bool include_vision = false) {
  const DeepseekV41Geometry& g = cfg.geom;
  st::NoMappedReads no_map(ck.Index());
  Dsv41PackValidationSummary sum;
  sum.engram_table.Open(ck.Index(), cfg);
  ck.PrefetchMarkers();

  auto count_lin = [&](const Dsv41ValidatedLinear& vl) {
    if (vl.exl3_k > 0) ++sum.exl3_matrices;
    else ++sum.dense_matrices;
  };

  stream_detail::ValidateDenseShape(
      ck, stream_detail::PickExistingName(ck, "embed.weight", "model.embed_tokens.weight"),
      {g.vocab_size, g.hidden_size});
  stream_detail::ValidateDenseShape(
      ck, stream_detail::PickExistingName(ck, "norm.weight", "model.norm.weight"), {g.hidden_size});
  count_lin(stream_detail::ValidateLinearAlt(ck, "head", "lm_head", g.hidden_size, g.vocab_size));

  const int grp_in = g.OGroupInDim();
  for (int layer_idx = 0; layer_idx < g.num_hidden_layers; ++layer_idx) {
    const std::string lp = ck.Has("layers." + std::to_string(layer_idx) + ".attn_norm.weight")
                               ? ("layers." + std::to_string(layer_idx))
                               : ("model.layers." + std::to_string(layer_idx));
    const std::string ap = ck.Has(lp + ".attn.attn_sink") ? (lp + ".attn") : (lp + ".self_attn");
    const std::string fp =
        (ck.Has(lp + ".ffn.gate.weight") || ck.Has(lp + ".ffn.gate.trellis")) ? (lp + ".ffn") : (lp + ".mlp");

    stream_detail::ValidateDenseShape(ck, lp + ".attn_norm.weight", {g.hidden_size});
    stream_detail::ValidateDenseShape(ck, lp + ".ffn_norm.weight", {g.hidden_size});
    stream_detail::ValidateDenseShape(ck, lp + ".hc_attn_fn", {g.MixHcDim(), g.HcFlatDim()});
    stream_detail::ValidateDenseShape(ck, lp + ".hc_attn_base", {g.MixHcDim()});
    stream_detail::ValidateDenseShape(ck, lp + ".hc_attn_scale", {3});
    stream_detail::ValidateDenseShape(ck, lp + ".hc_ffn_fn", {g.MixHcDim(), g.HcFlatDim()});
    stream_detail::ValidateDenseShape(ck, lp + ".hc_ffn_base", {g.MixHcDim()});
    stream_detail::ValidateDenseShape(ck, lp + ".hc_ffn_scale", {3});

    stream_detail::ValidateDenseShape(ck, ap + ".attn_sink", {g.num_attention_heads});
    count_lin(stream_detail::ValidateLinearMeta(ck, ap + ".wq_a", g.hidden_size, g.q_lora_rank));
    stream_detail::ValidateDenseShape(ck, ap + ".q_norm.weight", {g.q_lora_rank});
    count_lin(stream_detail::ValidateLinearMeta(ck, ap + ".wq_b", g.q_lora_rank, g.num_attention_heads * g.head_dim));
    count_lin(stream_detail::ValidateLinearMeta(ck, ap + ".wkv", g.hidden_size, g.head_dim));
    stream_detail::ValidateDenseShape(ck, ap + ".kv_norm.weight", {g.head_dim});

    if (ck.Has(ap + ".wo_a.slice.0.trellis") || ck.Has(ap + ".wo_a.slice.0.weight")) {
      for (int grp = 0; grp < g.o_groups; ++grp) {
        count_lin(stream_detail::ValidateLinearMeta(ck, ap + ".wo_a.slice." + std::to_string(grp), grp_in, g.o_lora_rank));
      }
    } else {
      stream_detail::ValidateWoA(ck, ap + ".wo_a", grp_in, g.o_lora_rank, g.o_groups);
      sum.dense_matrices += static_cast<size_t>(g.o_groups);
    }
    count_lin(stream_detail::ValidateLinearMeta(ck, ap + ".wo_b", g.OTotalRank(), g.hidden_size));

    if (cfg.IsKvSource(layer_idx)) {
      count_lin(stream_detail::ValidateLinearMeta(ck, ap + ".compressor.wkv", g.hidden_size, g.head_dim));
      if (cfg.CompressRatio(layer_idx) > 1) {
        count_lin(stream_detail::ValidateLinearMeta(ck, ap + ".compressor.wgate", g.hidden_size, g.head_dim));
      }
      stream_detail::ValidateDenseShape(ck, ap + ".compressor.norm.weight", {g.head_dim});
    }
    if (cfg.IsIndexSource(layer_idx)) {
      count_lin(stream_detail::ValidateLinearMeta(ck, ap + ".indexer.wq_b", g.q_lora_rank,
                                                  g.index_n_heads * g.index_head_dim));
      count_lin(stream_detail::ValidateLinearMeta(ck, ap + ".indexer.weights_proj", g.hidden_size, g.index_n_heads));
      if (cfg.IsKvSource(layer_idx)) {
        count_lin(stream_detail::ValidateLinearMeta(ck, ap + ".indexer.wk", g.head_dim, g.index_head_dim));
        stream_detail::ValidateDenseShape(ck, ap + ".indexer.k_norm.weight", {g.index_head_dim});
      }
    }
    if (const int slot = cfg.EngramSlotIndex(layer_idx); slot >= 0) {
      if (sum.engram_table.Layers()[slot].fp8) {
        ++sum.dense_matrices;  // The table reader already validated the projection and both norms.
      } else {
        count_lin(stream_detail::ValidateLinearMeta(ck, lp + ".engram.wkv", g.EngramConcatDim(),
                                                    g.hidden_size * (g.hc_mult + 1)));
        stream_detail::ValidateDenseShape(ck, lp + ".engram.q_weight", {g.hc_mult, g.hidden_size});
        stream_detail::ValidateDenseShape(ck, lp + ".engram.k_weight", {g.hc_mult, g.hidden_size});
      }
    }

    count_lin(stream_detail::ValidateLinearMeta(ck, fp + ".gate", g.hidden_size, g.n_routed_experts));
    stream_detail::ValidateDenseShape(
        ck, stream_detail::PickExistingName(ck, fp + ".gate.bias", fp + ".gate.e_score_correction_bias"),
        {g.n_routed_experts});
    if (ck.Has(fp + ".gate.bias_vl")) {
      stream_detail::ValidateDenseShape(ck, fp + ".gate.bias_vl", {g.n_routed_experts});
    }
    for (int e = 0; e < g.n_routed_experts; ++e) {
      const std::string ep = fp + ".experts." + std::to_string(e);
      count_lin(stream_detail::ValidateLinearMeta(ck, ep + ".w1", g.hidden_size, g.moe_intermediate_size));
      count_lin(stream_detail::ValidateLinearMeta(ck, ep + ".w2", g.moe_intermediate_size, g.hidden_size));
      count_lin(stream_detail::ValidateLinearMeta(ck, ep + ".w3", g.hidden_size, g.moe_intermediate_size));
    }
    if (g.n_shared_experts > 0) {
      const int shared_inter = g.moe_intermediate_size * g.n_shared_experts;
      count_lin(stream_detail::ValidateLinearMeta(ck, fp + ".shared_experts.w1", g.hidden_size, shared_inter));
      count_lin(stream_detail::ValidateLinearMeta(ck, fp + ".shared_experts.w2", shared_inter, g.hidden_size));
      count_lin(stream_detail::ValidateLinearMeta(ck, fp + ".shared_experts.w3", g.hidden_size, shared_inter));
    }
  }

  if (include_mtp && g.num_nextn_predict_layers > 0 &&
      (ck.Has("mtp.0.main_proj.trellis") || ck.Has("mtp.0.main_proj.weight"))) {
    const int n_taps = std::max<int>(1, static_cast<int>(cfg.dspark_target_layer_ids.size()));
    const int dspark_e = g.dspark_n_routed_experts > 0 ? g.dspark_n_routed_experts : g.n_routed_experts;
    count_lin(stream_detail::ValidateLinearMeta(ck, "mtp.0.main_proj", n_taps * g.hidden_size, g.hidden_size));
    stream_detail::ValidateDenseShape(ck, "mtp.0.main_norm.weight", {g.hidden_size});

    for (int m = 0; m < g.num_nextn_predict_layers; ++m) {
      const std::string mp = "mtp." + std::to_string(m);
      const std::string ap = mp + ".attn";
      const std::string fp = mp + ".ffn";
      stream_detail::ValidateDenseShape(ck, mp + ".attn_norm.weight", {g.hidden_size});
      stream_detail::ValidateDenseShape(ck, mp + ".ffn_norm.weight", {g.hidden_size});
      stream_detail::ValidateDenseShape(ck, mp + ".hc_attn_fn", {g.MixHcDim(), g.HcFlatDim()});
      stream_detail::ValidateDenseShape(ck, mp + ".hc_attn_base", {g.MixHcDim()});
      stream_detail::ValidateDenseShape(ck, mp + ".hc_attn_scale", {3});
      stream_detail::ValidateDenseShape(ck, mp + ".hc_ffn_fn", {g.MixHcDim(), g.HcFlatDim()});
      stream_detail::ValidateDenseShape(ck, mp + ".hc_ffn_base", {g.MixHcDim()});
      stream_detail::ValidateDenseShape(ck, mp + ".hc_ffn_scale", {3});
      stream_detail::ValidateDenseShape(ck, ap + ".attn_sink", {g.num_attention_heads});
      count_lin(stream_detail::ValidateLinearMeta(ck, ap + ".wq_a", g.hidden_size, g.q_lora_rank));
      stream_detail::ValidateDenseShape(ck, ap + ".q_norm.weight", {g.q_lora_rank});
      count_lin(stream_detail::ValidateLinearMeta(ck, ap + ".wq_b", g.q_lora_rank, g.num_attention_heads * g.head_dim));
      count_lin(stream_detail::ValidateLinearMeta(ck, ap + ".wkv", g.hidden_size, g.head_dim));
      stream_detail::ValidateDenseShape(ck, ap + ".kv_norm.weight", {g.head_dim});
      if (ck.Has(ap + ".wo_a.slice.0.trellis") || ck.Has(ap + ".wo_a.slice.0.weight")) {
        for (int grp = 0; grp < g.o_groups; ++grp) {
          count_lin(stream_detail::ValidateLinearMeta(ck, ap + ".wo_a.slice." + std::to_string(grp), grp_in, g.o_lora_rank));
        }
      } else {
        stream_detail::ValidateWoA(ck, ap + ".wo_a", grp_in, g.o_lora_rank, g.o_groups);
        sum.dense_matrices += static_cast<size_t>(g.o_groups);
      }
      count_lin(stream_detail::ValidateLinearMeta(ck, ap + ".wo_b", g.OTotalRank(), g.hidden_size));
      count_lin(stream_detail::ValidateLinearMeta(ck, fp + ".gate", g.hidden_size, dspark_e));
      stream_detail::ValidateDenseShape(
          ck, stream_detail::PickExistingName(ck, fp + ".gate.bias", fp + ".gate.e_score_correction_bias"), {dspark_e});
      for (int e = 0; e < dspark_e; ++e) {
        const std::string ep = fp + ".experts." + std::to_string(e);
        count_lin(stream_detail::ValidateLinearMeta(ck, ep + ".w1", g.hidden_size, g.moe_intermediate_size));
        count_lin(stream_detail::ValidateLinearMeta(ck, ep + ".w2", g.moe_intermediate_size, g.hidden_size));
        count_lin(stream_detail::ValidateLinearMeta(ck, ep + ".w3", g.hidden_size, g.moe_intermediate_size));
      }
      if (g.n_shared_experts > 0) {
        const int shared_inter = g.moe_intermediate_size * g.n_shared_experts;
        count_lin(stream_detail::ValidateLinearMeta(ck, fp + ".shared_experts.w1", g.hidden_size, shared_inter));
        count_lin(stream_detail::ValidateLinearMeta(ck, fp + ".shared_experts.w2", shared_inter, g.hidden_size));
        count_lin(stream_detail::ValidateLinearMeta(ck, fp + ".shared_experts.w3", g.hidden_size, shared_inter));
      }
    }

    const std::string last = "mtp." + std::to_string(g.num_nextn_predict_layers - 1);
    stream_detail::ValidateDenseShape(ck, last + ".norm.weight", {g.hidden_size});
    if (g.dspark_markov_rank > 0) {
      stream_detail::ValidateDenseShape(
          ck,
          stream_detail::PickExistingName(ck, last + ".markov_head.markov_w1.weight", last + ".markov_head.embed.weight"),
          {g.vocab_size, g.dspark_markov_rank});
      count_lin(stream_detail::ValidateLinearAlt(ck, last + ".markov_head.markov_w2", last + ".markov_head.head",
                                                 g.dspark_markov_rank, g.vocab_size));
    }
    if (ck.Has(last + ".confidence_head.proj.weight") || ck.Has(last + ".confidence_head.proj.trellis")) {
      count_lin(stream_detail::ValidateLinearMeta(ck, last + ".confidence_head.proj",
                                                  g.hidden_size + g.dspark_markov_rank, 1));
    }
    sum.has_dspark = true;
  }

  if (include_vision) {
    if (!cfg.has_vision || !cfg.vision.IsValid()) {
      throw std::runtime_error("deepseek_v41 validate: --vision 1 requested, but config.json has no valid vision_config");
    }
    const DeepseekV41VisionGeometry& vg = cfg.vision;
    const int VH = vg.hidden_size;
    const int VI = vg.intermediate_size;
    const int D = g.hidden_size;
    const auto vp = stream_detail::ResolveDsv41VisionPrefixes(ck);

    stream_detail::ValidatePatchEmbedShape(ck, vp.vision + ".patch_embed.proj.weight", VH, vg.patch_size);
    stream_detail::ValidateDenseShape(ck, vp.vision + ".patch_embed.proj.bias", {VH});
    stream_detail::ValidateDenseShape(ck, vp.vision + ".norm.weight", {VH});

    auto count_vis_lin = [&](const Dsv41ValidatedLinear& vl) {
      count_lin(vl);
      if (vl.exl3_k > 0) sum.vision_is_exl3 = true;
    };

    for (int l = 0; l < vg.num_hidden_layers; ++l) {
      const std::string bp = vp.vision + ".blocks." + std::to_string(l);
      stream_detail::ValidateDenseShape(ck, bp + ".norm1.weight", {VH});
      stream_detail::ValidateDenseShape(ck, bp + ".norm2.weight", {VH});

      const std::string qkv_p = bp + ".attn.wqkv";
      const std::string qp = bp + ".attn.q_proj";
      const std::string kp = bp + ".attn.k_proj";
      const std::string vp_p = bp + ".attn.v_proj";
      if (ck.Has(qkv_p + ".trellis")) {
        count_vis_lin(stream_detail::ValidateLinearMeta(ck, qkv_p, VH, 3 * VH));
        stream_detail::ValidateDenseShape(ck, qkv_p + ".bias", {3 * VH});
      } else if (ck.Has(qp + ".trellis")) {
        count_vis_lin(stream_detail::ValidateLinearMeta(ck, qp, VH, VH));
        count_vis_lin(stream_detail::ValidateLinearMeta(ck, kp, VH, VH));
        count_vis_lin(stream_detail::ValidateLinearMeta(ck, vp_p, VH, VH));
        stream_detail::ValidateDenseShape(ck, qp + ".bias", {VH});
        stream_detail::ValidateDenseShape(ck, kp + ".bias", {VH});
        stream_detail::ValidateDenseShape(ck, vp_p + ".bias", {VH});
      } else if (ck.Has(qkv_p + ".weight")) {
        count_vis_lin(stream_detail::ValidateLinearMeta(ck, qkv_p, VH, 3 * VH));
        stream_detail::ValidateDenseShape(ck, qkv_p + ".bias", {3 * VH});
      } else {
        count_vis_lin(stream_detail::ValidateLinearMeta(ck, qp, VH, VH));
        count_vis_lin(stream_detail::ValidateLinearMeta(ck, kp, VH, VH));
        count_vis_lin(stream_detail::ValidateLinearMeta(ck, vp_p, VH, VH));
        stream_detail::ValidateDenseShape(ck, qp + ".bias", {VH});
        stream_detail::ValidateDenseShape(ck, kp + ".bias", {VH});
        stream_detail::ValidateDenseShape(ck, vp_p + ".bias", {VH});
      }

      count_vis_lin(stream_detail::ValidateLinearMeta(ck, bp + ".attn.wo", VH, VH));
      stream_detail::ValidateDenseShape(ck, bp + ".attn.wo.bias", {VH});

      const std::string w1_p = bp + ".mlp.w1";
      const std::string gp = bp + ".mlp.gate_proj";
      const std::string up = bp + ".mlp.up_proj";
      if (ck.Has(w1_p + ".trellis")) {
        count_vis_lin(stream_detail::ValidateLinearMeta(ck, w1_p, VH, 2 * VI));
      } else if (ck.Has(gp + ".trellis")) {
        count_vis_lin(stream_detail::ValidateLinearMeta(ck, gp, VH, VI));
        count_vis_lin(stream_detail::ValidateLinearMeta(ck, up, VH, VI));
      } else if (ck.Has(w1_p + ".weight")) {
        count_vis_lin(stream_detail::ValidateLinearMeta(ck, w1_p, VH, 2 * VI));
      } else {
        count_vis_lin(stream_detail::ValidateLinearMeta(ck, gp, VH, VI));
        count_vis_lin(stream_detail::ValidateLinearMeta(ck, up, VH, VI));
      }
      count_vis_lin(stream_detail::ValidateLinearMeta(ck, bp + ".mlp.w2", VI, VH));
    }

    count_vis_lin(stream_detail::ValidateLinearMeta(ck, vp.aligner + ".w1", vg.AlignerInDim(), D));
    stream_detail::ValidateDenseShape(ck, vp.aligner + ".w1.bias", {D});
    count_vis_lin(stream_detail::ValidateLinearMeta(ck, vp.aligner + ".w2", D, D));
    stream_detail::ValidateDenseShape(ck, vp.aligner + ".w2.bias", {D});
    stream_detail::ValidateDenseShape(ck, vp.delim + "image_start", {D});
    stream_detail::ValidateDenseShape(ck, vp.delim + "image_newline", {D});
    stream_detail::ValidateDenseShape(ck, vp.delim + "image_end", {D});
    sum.has_vision = true;
  }

  return sum;
}

inline Dsv41PackValidationSummary ValidateDeepseekV41Pack(st::Checkpoint& index, const DeepseekV41Config& cfg,
                                                          bool include_mtp, bool include_vision = false) {
  Dsv41TensorReader ck(index);
  return ValidateDeepseekV41Pack(ck, cfg, include_mtp, include_vision);
}

// Executes upload ops strictly one shard at a time in ascending file-offset order.
// Evicts Linux page cache via POSIX_FADV_DONTNEED after every large chunk, every bounded window, and each shard.
// DeviceSink must provide Copy1D(dst, src, bytes, worker) and Copy2D(dst, dpitch, src, spitch, width, height, worker).
template <class DeviceSink, class StageProvider = stream_detail::DefaultStageProvider>
inline Dsv41StreamStats ExecuteDsv41StreamPlan(const std::string& dir, const std::vector<Dsv41UploadOp>& ops,
                                               const Dsv41StreamConfig& cfg, DeviceSink& sink,
                                               StageProvider* stage_provider = nullptr) {
  Dsv41StreamStats stats;
  if (ops.empty()) return stats;

  const crucible::FatalMode caller_fatal_mode = crucible::CurrentFatalMode();
  const int workers = std::max(1, cfg.num_workers);
  const size_t stage_bytes = Dsv41StageBytes(ops, cfg);
  for (const auto& op : ops) stream_detail::CheckUploadOp(op);
  stats.staging_bytes = size_t(workers) * 2 * stage_bytes;
  const size_t window_bytes = std::max<size_t>(stage_bytes, cfg.window_bytes);

  stream_detail::DefaultStageProvider default_stages;
  if constexpr (std::is_same_v<StageProvider, stream_detail::DefaultStageProvider>) {
    if (!stage_provider) {
      default_stages.Init(workers, stage_bytes);
      stage_provider = &default_stages;
    }
  } else {
    if (!stage_provider) throw std::invalid_argument("deepseek_v41 stream_loader: null StageProvider");
  }

  std::map<std::string, std::vector<size_t>> by_shard;
  for (size_t i = 0; i < ops.size(); ++i) by_shard[ops[i].shard].push_back(i);
  for (auto& [shard, indices] : by_shard) {
    std::sort(indices.begin(), indices.end(), [&](size_t a, size_t b) {
      return ops[a].file_offset < ops[b].file_offset;
    });
  }

  // A vector that grows from a K5 to a K6 strip can double its capacity. Use
  // one fixed allocation so no worker ever holds two raw strips at once.
  auto raw_bufs = std::make_unique_for_overwrite<uint8_t[]>(size_t(workers) * stage_bytes);
  const auto check_fp8_scales = [&] {
    for (const auto& op : ops) {
      if (op.fp8_weights)
        stream_detail::CheckLargeFp8Scales(dir, op, stage_provider->StageFor(0, stage_bytes), raw_bufs.get(), stage_bytes);
    }
  };
  check_fp8_scales();  // before the first upload
  std::atomic<bool> large_scales{false};

  std::atomic<size_t> fadvise_calls{0};
  std::atomic<size_t> bytes_read{0};
  std::atomic<size_t> bytes_evicted{0};
  std::atomic<size_t> large_exl3_ops{0};

  auto run_op = [&](int fd, const Dsv41UploadOp& op, int w) {
    auto ensure_raw = [&](size_t n) -> uint8_t* {
      if (n > stage_bytes) throw std::runtime_error("deepseek_v41: raw upload exceeds stage");
      return raw_bufs.get() + size_t(w) * stage_bytes;
    };

    if (op.kind == Dsv41UploadOpKind::kRawDirect) {
      const bool per_chunk_evict = op.file_bytes > stage_bytes;
      for (size_t off = 0; off < op.file_bytes; off += stage_bytes) {
        const size_t n = std::min(stage_bytes, op.file_bytes - off);
        uint8_t* stage = stage_provider->StageFor(w, n);
        stream_detail::PreadExact(fd, stage, n, op.file_offset + off, op.shard);
        bytes_read.fetch_add(n, std::memory_order_relaxed);
        if (op.src_dtype == Dsv41SrcDtype::kE8M0) {
          const auto peak = *std::max_element(stage, stage + n);
          if (peak == 255) throw std::runtime_error("deepseek_v41: invalid UE8M0 scale in " + op.shard);
          if (peak > 246) large_scales.store(true, std::memory_order_relaxed);
        }
        if (op.src_dtype == Dsv41SrcDtype::kE4M3 && (std::memchr(stage, 127, n) || std::memchr(stage, 255, n)))
          throw std::runtime_error("deepseek_v41: invalid E4M3FN weight in " + op.shard);
        sink.Copy1D(op.dst + off, stage, n, w);
        if (per_chunk_evict) {
          (void)::posix_fadvise(fd, static_cast<off_t>(op.file_offset + off), static_cast<off_t>(n),
                                POSIX_FADV_DONTNEED);
          fadvise_calls.fetch_add(1, std::memory_order_relaxed);
          bytes_evicted.fetch_add(n, std::memory_order_relaxed);
        }
      }
      return;
    }

    if (op.kind == Dsv41UploadOpKind::kExl3Trellis) {
      const int A = op.p0 / 16;
      const int B = op.p1 / 16;
      const size_t t_bytes = static_cast<size_t>(crucible::TileDwords(op.p2)) * sizeof(uint32_t);
      const size_t row_bytes = static_cast<size_t>(B) * t_bytes;
      if (op.striped && op.file_bytes > stage_bytes) {
        throw std::runtime_error("deepseek_v41 stream_loader: expert stripe exceeds the planned stage");
      }
      if (op.file_bytes <= stage_bytes) {
        uint8_t* raw = ensure_raw(op.file_bytes);
        uint8_t* stage = stage_provider->StageFor(w, op.file_bytes);
        stream_detail::PreadExact(fd, raw, op.file_bytes, op.file_offset, op.shard);
        bytes_read.fetch_add(op.file_bytes, std::memory_order_relaxed);
        for (int a = 0; a < A; ++a) {
          const uint8_t* src_row = raw + static_cast<size_t>(a) * row_bytes;
          for (int b = 0; b < B; ++b) {
            const Dsv41ExpertColumn col(b, A, B, op.striped);
            std::memcpy(stage + (col.base + col.Offset(a)) * t_bytes, src_row + size_t(b) * t_bytes, t_bytes);
          }
        }
        sink.Copy1D(op.dst, stage, op.file_bytes, w);
      } else {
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
          (void)::posix_fadvise(fd, static_cast<off_t>(strip_off), static_cast<off_t>(strip_bytes),
                                POSIX_FADV_DONTNEED);
          fadvise_calls.fetch_add(1, std::memory_order_relaxed);
          bytes_evicted.fetch_add(strip_bytes, std::memory_order_relaxed);
        }
      }
      return;
    }

    if (op.kind == Dsv41UploadOpKind::kToF32 || op.kind == Dsv41UploadOpKind::kToF16 ||
        op.kind == Dsv41UploadOpKind::kToBf16) {
      const size_t src_eb = Dsv41SrcElemBytes(op.src_dtype);
      const size_t dst_eb = (op.kind == Dsv41UploadOpKind::kToF32) ? 4u : 2u;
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
        if (op.kind == Dsv41UploadOpKind::kToF32) {
          float* out = reinterpret_cast<float*>(stage);
          for (size_t i = 0; i < ec; ++i) out[i] = stream_detail::DecodeSrcFloat(raw, i, op.src_dtype);
        } else if (op.kind == Dsv41UploadOpKind::kToF16) {
          uint16_t* out = reinterpret_cast<uint16_t*>(stage);
          for (size_t i = 0; i < ec; ++i) {
            out[i] = crucible::exl3_host::F32ToHalfBits(stream_detail::DecodeSrcFloat(raw, i, op.src_dtype));
          }
        } else {
          uint16_t* out = reinterpret_cast<uint16_t*>(stage);
          for (size_t i = 0; i < ec; ++i) {
            out[i] = crucible::exl3_host::F32ToBf16Bits(stream_detail::DecodeSrcFloat(raw, i, op.src_dtype));
          }
        }
        sink.Copy1D(op.dst + e0 * dst_eb, stage, db, w);
        if (per_chunk_evict) {
          (void)::posix_fadvise(fd, static_cast<off_t>(chunk_off), static_cast<off_t>(sb), POSIX_FADV_DONTNEED);
          fadvise_calls.fetch_add(1, std::memory_order_relaxed);
          bytes_evicted.fetch_add(sb, std::memory_order_relaxed);
        }
      }
      return;
    }
  };

  for (const auto& [shard, indices] : by_shard) {
    const Dsv41ShardFile file(stream_detail::ShardPath(dir, shard), ops[indices.front()].shard_id);
    for (const size_t i : indices) {
      file.Require(ops[i].shard_id);
      file.RequireRange(ops[i].file_offset, ops[i].file_bytes);
    }
    const int raw_fd = file.Fd();
    stats.max_open_shard_fds = std::max<size_t>(stats.max_open_shard_fds, 1u);
    (void)::posix_fadvise(raw_fd, 0, 0, POSIX_FADV_SEQUENTIAL);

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
        (void)::posix_fadvise(raw_fd, static_cast<off_t>(win_file_begin), static_cast<off_t>(span),
                              POSIX_FADV_DONTNEED);
        fadvise_calls.fetch_add(1, std::memory_order_relaxed);
        bytes_evicted.fetch_add(span, std::memory_order_relaxed);
      }
      ++stats.windows_processed;
      stats.ops_completed += win_count;
    }

    (void)::posix_fadvise(raw_fd, 0, 0, POSIX_FADV_DONTNEED);
    fadvise_calls.fetch_add(1, std::memory_order_relaxed);
    ++stats.shards_loaded;
  }

  // An in-place write after the first check keeps the identity of the file, so check again what the device holds.
  if (large_scales.load(std::memory_order_relaxed)) check_fp8_scales();
  stats.fadvise_dontneed_calls = fadvise_calls.load(std::memory_order_relaxed);
  stats.bytes_read = bytes_read.load(std::memory_order_relaxed);
  stats.bytes_evicted = bytes_evicted.load(std::memory_order_relaxed);
  stats.large_exl3_strip_ops = large_exl3_ops.load(std::memory_order_relaxed);
  return stats;
}

}  // namespace crucible::deepseekv41
