// Bounded-RAM, fail-closed DeepSeek-V4.1 DSpark EXL3/dense draft overlay loader and SHA-256 verifier.
// Pure host C++20 with zero HIP dependency. Streams and validates single-file safetensors overlays
// emitted by tools/spec_train/dspark_export.py with O_NOFOLLOW, pinned fstat identity, strict schema
// coverage, finite float/scale verification, EXL3 mul1 marker checks, and POSIX_FADV_DONTNEED eviction.
#pragma once

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "../../exl3/host_exl3.h"
#include "../../exl3/safetensors.h"
#include "../../runtime/sha256.h"
#include "config.h"
#include "engram_reader.h"
#include "fp8_checkpoint.h"

namespace crucible::deepseekv41 {

inline constexpr uint64_t kDsv41MaxOverlayFileBytes = uint64_t{64} << 30;
inline constexpr uint64_t kDsv41MaxOverlayHeaderBytes = uint64_t{64} << 20;
inline constexpr size_t kDsv41OverlayStreamChunkBytes = size_t{4} << 20;
inline constexpr size_t kDsv41OverlayMaxMetaStrBytes = 65536u;

inline std::string NormalizeDsv41OverlaySha256(std::string_view hex) {
  if (hex.size() != 64u) {
    throw std::invalid_argument("deepseek_v41 draft overlay: --draft-overlay-sha256 must be 64 hexadecimal characters");
  }
  std::string out;
  out.reserve(64u);
  for (unsigned char c : hex) {
    if (std::isxdigit(c) == 0) {
      throw std::invalid_argument(
          "deepseek_v41 draft overlay: --draft-overlay-sha256 must be 64 hexadecimal characters");
    }
    out.push_back(static_cast<char>(std::tolower(c)));
  }
  return out;
}

inline void ValidateDsv41OverlayOptions(const DeepseekV41Config& cfg, bool mtp_enabled, const std::string& path,
                                        const std::string& expected_sha256) {
  if (!expected_sha256.empty() && path.empty()) {
    throw std::invalid_argument("deepseek_v41 draft overlay: --draft-overlay-sha256 requires --draft-overlay");
  }
  if (path.empty()) return;
  if (path.size() > 4096u ||
      std::any_of(path.begin(), path.end(), [](unsigned char c) { return c < 32u || c == 127u; })) {
    throw std::invalid_argument("deepseek_v41 draft overlay: invalid --draft-overlay path");
  }
  if (cfg.geom.num_nextn_predict_layers <= 0) {
    throw std::runtime_error(
        "deepseek_v41 draft overlay: checkpoint config has num_nextn_predict_layers == 0");
  }
  if (!mtp_enabled) {
    throw std::runtime_error(
        "deepseek_v41 draft overlay: --draft-overlay cannot be combined with --mtp-window 0");
  }
  if (!expected_sha256.empty()) (void)NormalizeDsv41OverlaySha256(expected_sha256);
}

namespace overlay_detail {

inline void PreadExact(int fd, uint8_t* dst, size_t n, uint64_t offset, const char* label) {
  size_t done = 0;
  while (done < n) {
    const ssize_t got = ::pread(fd, dst + done, n - done, static_cast<off_t>(offset + done));
    if (got < 0) {
      if (errno == EINTR) continue;
      throw std::runtime_error(std::string("deepseek_v41 draft overlay: pread failed on ") + label + ": " +
                               std::strerror(errno));
    }
    if (got == 0) {
      throw std::runtime_error(std::string("deepseek_v41 draft overlay: unexpected EOF on ") + label);
    }
    done += static_cast<size_t>(got);
  }
}

inline bool IsAllowedOverlayDtype(std::string_view dt) noexcept {
  return dt == "I16" || dt == "F16" || dt == "BF16" || dt == "F32" || dt == "I32";
}

inline bool IsFloatOverlayDtype(std::string_view dt) noexcept {
  return dt == "F32" || dt == "BF16" || dt == "F16";
}

inline void CheckChunkFinite(std::string_view dtype, const uint8_t* data, size_t bytes, const std::string& name) {
  if (dtype == "F32") {
    for (size_t i = 0; i < bytes; i += 4u) {
      float v = 0.0f;
      std::memcpy(&v, data + i, 4u);
      if (!std::isfinite(v)) {
        throw std::runtime_error("deepseek_v41 draft overlay: non-finite F32 weight in " + name);
      }
    }
  } else if (dtype == "BF16") {
    for (size_t i = 0; i < bytes; i += 2u) {
      uint16_t bits = 0;
      std::memcpy(&bits, data + i, 2u);
      if ((bits & 0x7F80u) == 0x7F80u) {
        throw std::runtime_error("deepseek_v41 draft overlay: non-finite BF16 weight in " + name);
      }
    }
  } else if (dtype == "F16") {
    for (size_t i = 0; i < bytes; i += 2u) {
      uint16_t bits = 0;
      std::memcpy(&bits, data + i, 2u);
      if ((bits & 0x7C00u) == 0x7C00u) {
        throw std::runtime_error("deepseek_v41 draft overlay: non-finite F16 weight or scale in " + name);
      }
    }
  }
}

inline st::TensorInfo ParseOverlayTensorEntry(st::Scanner& sc, const std::string& shard_key,
                                              const std::string& name, uint64_t data0, uint64_t payload_size) {
  st::TensorInfo ti;
  ti.file = shard_key;
  std::vector<int64_t> offsets;
  unsigned fields = 0u;
  sc.Expect('{');
  while (!sc.Peek('}')) {
    const std::string key = sc.Str(st::kMaxNameBytes);
    sc.Expect(':');
    if (key == "dtype") {
      if ((fields & 1u) != 0u) throw std::runtime_error("deepseek_v41 draft overlay: duplicate dtype on " + name);
      fields |= 1u;
      ti.dtype = sc.Str(st::kMaxDtypeBytes);
    } else if (key == "shape") {
      if ((fields & 2u) != 0u) throw std::runtime_error("deepseek_v41 draft overlay: duplicate shape on " + name);
      fields |= 2u;
      ti.shape = sc.IntArray(st::kMaxRank);
    } else if (key == "data_offsets") {
      if ((fields & 4u) != 0u) {
        throw std::runtime_error("deepseek_v41 draft overlay: duplicate data_offsets on " + name);
      }
      fields |= 4u;
      offsets = sc.IntArray(4u);
    } else {
      throw std::runtime_error("deepseek_v41 draft overlay: unexpected tensor field " + key + " on " + name);
    }
    sc.Separator('}');
  }
  sc.Expect('}');
  if (fields != 7u) {
    throw std::runtime_error("deepseek_v41 draft overlay: missing dtype, shape, or data_offsets on " + name);
  }
  if (!IsAllowedOverlayDtype(ti.dtype)) {
    throw std::runtime_error("deepseek_v41 draft overlay: unsupported dtype " + ti.dtype + " on " + name);
  }
  if (offsets.size() != 2u || offsets[0] < 0 || offsets[1] < offsets[0] ||
      static_cast<uint64_t>(offsets[1]) > payload_size) {
    throw std::runtime_error("deepseek_v41 draft overlay: data_offsets out of bounds on " + name);
  }
  uint64_t bytes = st::DtypeBytes(ti.dtype);
  for (int64_t dim : ti.shape) {
    if (dim <= 0) {
      throw std::runtime_error("deepseek_v41 draft overlay: non-positive shape dim on " + name);
    }
    if (bytes > std::numeric_limits<uint64_t>::max() / static_cast<uint64_t>(dim)) {
      throw std::runtime_error("deepseek_v41 draft overlay: shape byte size overflow on " + name);
    }
    bytes *= static_cast<uint64_t>(dim);
  }
  if (bytes != static_cast<uint64_t>(offsets[1] - offsets[0])) {
    throw std::runtime_error("deepseek_v41 draft overlay: tensor byte length mismatch on " + name);
  }
  ti.begin = data0 + static_cast<uint64_t>(offsets[0]);
  ti.end = data0 + static_cast<uint64_t>(offsets[1]);
  return ti;
}

inline void ParseOverlayMetadata(st::Scanner& sc) {
  std::unordered_set<std::string> meta_keys;
  sc.Expect('{');
  while (!sc.Peek('}')) {
    const std::string key = sc.Str(st::kMaxNameBytes);
    if (!meta_keys.insert(key).second) {
      throw std::runtime_error("deepseek_v41 draft overlay: duplicate __metadata__ key");
    }
    sc.Expect(':');
    (void)sc.Str(kDsv41OverlayMaxMetaStrBytes);
    sc.Separator('}');
  }
  sc.Expect('}');
}

}  // namespace overlay_detail

// Validated, pinned single-file DeepSeek-V4.1 DSpark safetensors overlay.
// Matches the reader interface of Dsv41TensorReader (Has, Info, ReadBytes, Data, ShardIdentity)
// so both host CPU DSpark loading and GPU streaming upload consume it directly with zero fallback
// to base mtp.* checkpoint tensors.
class Dsv41DraftOverlay {
 public:
  Dsv41DraftOverlay() = default;
  Dsv41DraftOverlay(const Dsv41DraftOverlay&) = delete;
  Dsv41DraftOverlay& operator=(const Dsv41DraftOverlay&) = delete;
  Dsv41DraftOverlay(Dsv41DraftOverlay&&) noexcept = default;
  Dsv41DraftOverlay& operator=(Dsv41DraftOverlay&&) noexcept = default;

  Dsv41DraftOverlay(const DeepseekV41Config& cfg, bool mtp_enabled, const std::string& path = {},
                    const std::string& expected_sha256 = {}) {
    ValidateDsv41OverlayOptions(cfg, mtp_enabled, path, expected_sha256);
    if (path.empty()) return;
    const std::string expected_norm =
        expected_sha256.empty() ? std::string{} : NormalizeDsv41OverlaySha256(expected_sha256);
    OpenPinned(path);
    crucible::Sha256 sha;
    std::vector<OrderedTensor> ordered;
    const uint64_t data0 = ParseAndCheckHeader(path, sha, ordered);
    ValidateSchema(cfg);
    VerifyPayloadAndDigest(data0, ordered, sha, expected_norm);
    std::fprintf(stderr, "deepseek_v41 draft overlay loaded: sha256=%s tensors=%zu\n", sha256_.c_str(),
                 tensors_.size());
  }

  bool Loaded() const noexcept { return !tensors_.empty(); }
  const std::string& Sha256Hex() const noexcept { return sha256_; }
  const std::string& ShardKey() const noexcept { return shard_key_; }

  Dsv41ShardIdentity ShardIdentity(const std::string& file) const {
    return file == shard_key_ ? shard_id_ : Dsv41ShardIdentity{};
  }

  bool Has(const std::string& name) const { return tensors_.contains(name); }

  const st::TensorInfo& Info(const std::string& name) const {
    const auto it = tensors_.find(name);
    if (it == tensors_.end()) {
      throw std::runtime_error("deepseek_v41 draft overlay: missing tensor " + name);
    }
    return it->second;
  }

  void VerifyUnmodified() const {
    if (!fd_owner_ || fd_owner_->fd < 0) return;
    struct stat sb{};
    if (::fstat(fd_owner_->fd, &sb) != 0 || !S_ISREG(sb.st_mode) || Dsv41ShardIdentity::Of(sb) != shard_id_ ||
        sb.st_mtim.tv_sec != mtime_.tv_sec || sb.st_mtim.tv_nsec != mtime_.tv_nsec ||
        sb.st_ctim.tv_sec != ctime_.tv_sec || sb.st_ctim.tv_nsec != ctime_.tv_nsec) {
      throw std::runtime_error("deepseek_v41 draft overlay: file changed after validation");
    }
  }

  void ReadBytes(const std::string& name, void* dst, size_t n) const {
    const st::TensorInfo& ti = Info(name);
    if (ti.end - ti.begin != n) {
      throw std::runtime_error("deepseek_v41 draft overlay: incorrect byte count for " + name);
    }
    if (const auto m = markers_.find(name); m != markers_.end()) {
      std::memcpy(dst, &m->second, n);
      return;
    }
    VerifyUnmodified();
    overlay_detail::PreadExact(fd_owner_->fd, static_cast<uint8_t*>(dst), n, ti.begin, name.c_str());
    (void)::posix_fadvise(fd_owner_->fd, static_cast<off_t>(ti.begin), static_cast<off_t>(n), POSIX_FADV_DONTNEED);
    VerifyUnmodified();
  }

  // Host CPU reference path: reuses one bounded scratch buffer so full-file buffering never happens.
  const uint8_t* Data(const std::string& name) {
    const st::TensorInfo& ti = Info(name);
    scratch_.resize(static_cast<size_t>(ti.end - ti.begin));
    ReadBytes(name, scratch_.data(), scratch_.size());
    return scratch_.data();
  }

 private:
  void OpenPinned(const std::string& path) {
    const int raw_fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK | O_NOFOLLOW);
    if (raw_fd < 0) {
      if (errno == ELOOP) {
        throw std::runtime_error("deepseek_v41 draft overlay: symbolic links are refused");
      }
      throw std::runtime_error("deepseek_v41 draft overlay: cannot open file: " + std::string(std::strerror(errno)));
    }
    auto owner = std::make_shared<const detail::ScopedFd>(raw_fd);
    struct stat sb{};
    if (::fstat(owner->fd, &sb) != 0 || !S_ISREG(sb.st_mode)) {
      throw std::runtime_error("deepseek_v41 draft overlay: path is not a regular file");
    }
    if (sb.st_size < 8 || static_cast<uint64_t>(sb.st_size) > kDsv41MaxOverlayFileBytes) {
      throw std::runtime_error("deepseek_v41 draft overlay: invalid file length");
    }
    shard_id_ = Dsv41ShardIdentity::Of(sb);
    shard_id_.pin = owner;
    fd_owner_ = std::move(owner);
    mtime_ = sb.st_mtim;
    ctime_ = sb.st_ctim;
    const std::string proc_fd = "/proc/self/fd/" + std::to_string(fd_owner_->fd);
    struct stat proc_sb{};
    if (::stat(proc_fd.c_str(), &proc_sb) == 0 && S_ISREG(proc_sb.st_mode) &&
        Dsv41ShardIdentity::Of(proc_sb) == shard_id_) {
      shard_key_ = proc_fd;
    } else {
      shard_key_ = path.find('/') == std::string::npos ? ("./" + path) : path;
    }
    (void)::posix_fadvise(fd_owner_->fd, 0, 0, POSIX_FADV_SEQUENTIAL);
  }

  struct OrderedTensor {
    const std::string* name = nullptr;
    const st::TensorInfo* info = nullptr;
  };

  uint64_t ParseAndCheckHeader(const std::string& path, crucible::Sha256& sha,
                               std::vector<OrderedTensor>& ordered) {
    const uint64_t file_size = static_cast<uint64_t>(shard_id_.size);
    uint8_t len_bytes[8]{};
    overlay_detail::PreadExact(fd_owner_->fd, len_bytes, 8u, 0u, "overlay_header_len");
    uint64_t hlen = 0u;
    for (int b = 0; b < 8; ++b) hlen |= static_cast<uint64_t>(len_bytes[b]) << (8 * b);
    if (hlen == 0u || hlen > kDsv41MaxOverlayHeaderBytes || hlen > file_size - 8u) {
      throw std::runtime_error("deepseek_v41 draft overlay: invalid safetensors header length");
    }
    std::string header(static_cast<size_t>(hlen), '\0');
    overlay_detail::PreadExact(fd_owner_->fd, reinterpret_cast<uint8_t*>(header.data()), header.size(), 8u,
                               "overlay_header");
    sha.Update(len_bytes, 8u);
    sha.Update(reinterpret_cast<const uint8_t*>(header.data()), header.size());

    const uint64_t data0 = 8u + hlen;
    const uint64_t payload_size = file_size - data0;
    st::Scanner sc(header, st::BaseName(path), /*recover=*/true);
    sc.Expect('{');
    bool seen_metadata = false;
    while (!sc.Peek('}')) {
      const std::string name = sc.Str(st::kMaxNameBytes);
      sc.Expect(':');
      if (name == "__metadata__") {
        if (seen_metadata) throw std::runtime_error("deepseek_v41 draft overlay: duplicate __metadata__");
        seen_metadata = true;
        overlay_detail::ParseOverlayMetadata(sc);
      } else {
        if (name.empty() || tensors_.size() == st::kMaxShardTensors) {
          throw std::runtime_error("deepseek_v41 draft overlay: invalid or excessive tensor count");
        }
        st::TensorInfo ti = overlay_detail::ParseOverlayTensorEntry(sc, shard_key_, name, data0, payload_size);
        if (!tensors_.emplace(name, std::move(ti)).second) {
          throw std::runtime_error("deepseek_v41 draft overlay: duplicate tensor name " + name);
        }
      }
      sc.Separator('}');
    }
    sc.Expect('}');
    sc.Finish();
    if (tensors_.empty()) {
      throw std::runtime_error("deepseek_v41 draft overlay: safetensors file has no tensors");
    }

    // Verify contiguous non-overlapping payload from data0 to file_size with zero gaps or trailing bytes.
    ordered.clear();
    ordered.reserve(tensors_.size());
    for (const auto& [name, ti] : tensors_) ordered.push_back({&name, &ti});
    std::sort(ordered.begin(), ordered.end(), [](const OrderedTensor& a, const OrderedTensor& b) {
      return a.info->begin < b.info->begin || (a.info->begin == b.info->begin && a.info->end < b.info->end);
    });
    uint64_t cursor = data0;
    for (const auto& item : ordered) {
      if (item.info->begin != cursor) {
        throw std::runtime_error("deepseek_v41 draft overlay: non-contiguous or overlapping offsets on " + *item.name);
      }
      cursor = item.info->end;
    }
    if (cursor != file_size) {
      throw std::runtime_error("deepseek_v41 draft overlay: payload length does not match file size");
    }
    return data0;
  }

  void ValidateSchema(const DeepseekV41Config& cfg) {
    const DeepseekV41Geometry& g = cfg.geom;
    const int n_mtp = g.num_nextn_predict_layers;
    const int n_taps = std::max<int>(1, static_cast<int>(cfg.dspark_target_layer_ids.size()));
    const int dspark_e = g.dspark_n_routed_experts > 0 ? g.dspark_n_routed_experts : g.n_routed_experts;
    const int grp_in = g.OGroupInDim();
    std::unordered_set<std::string> visited;
    visited.reserve(tensors_.size());

    auto mark = [&](const std::string& name) -> const st::TensorInfo& {
      const auto it = tensors_.find(name);
      if (it == tensors_.end()) {
        throw std::runtime_error("deepseek_v41 draft overlay: missing required tensor " + name);
      }
      if (!visited.insert(name).second) {
        throw std::runtime_error("deepseek_v41 draft overlay: duplicate schema match on " + name);
      }
      return it->second;
    };

    auto check_float = [&](const std::string& name, const std::vector<int64_t>& shape) {
      const st::TensorInfo& ti = mark(name);
      if (!overlay_detail::IsFloatOverlayDtype(ti.dtype)) {
        throw std::runtime_error("deepseek_v41 draft overlay: expected float dtype on " + name + ", got " + ti.dtype);
      }
      if (ti.shape != shape) {
        throw std::runtime_error("deepseek_v41 draft overlay: shape mismatch on " + name);
      }
    };

    auto check_alias = [&](const std::string& primary, const std::string& alt) -> std::string {
      const bool has_p = Has(primary);
      const bool has_a = Has(alt);
      if (has_p && has_a) {
        throw std::runtime_error("deepseek_v41 draft overlay: ambiguous tensor aliases " + primary + " and " + alt);
      }
      if (has_p) return primary;
      if (has_a) return alt;
      throw std::runtime_error("deepseek_v41 draft overlay: missing required tensor " + primary);
    };

    auto check_linear = [&](const std::string& prefix, int in_dim, int out_dim) {
      if (Has(prefix + ".mcg") || Has(prefix + ".out_scales") || Has(prefix + ".scale")) {
        throw std::runtime_error("deepseek_v41 draft overlay: unsupported quantization format on " + prefix);
      }
      const bool has_trellis = Has(prefix + ".trellis");
      const bool has_weight = Has(prefix + ".weight");
      if (has_trellis && has_weight) {
        throw std::runtime_error("deepseek_v41 draft overlay: conflicting EXL3 and dense tensors on " + prefix);
      }
      if (has_trellis) {
        if (in_dim <= 0 || out_dim <= 0 || (in_dim % 128) != 0 || (out_dim % 128) != 0) {
          throw std::runtime_error("deepseek_v41 draft overlay: EXL3 dimensions must be multiples of 128 on " + prefix);
        }
        const st::TensorInfo& ti = mark(prefix + ".trellis");
        if (ti.dtype != "I16" || ti.shape.size() != 3u || ti.shape[0] != (in_dim / 16) ||
            ti.shape[1] != (out_dim / 16)) {
          throw std::runtime_error("deepseek_v41 draft overlay: invalid EXL3 trellis shape/dtype on " + prefix);
        }
        const int k = crucible::exl3_host::WidthCodeFromTrellisWords(ti.shape[2]);
        if (!crucible::exl3_host::IsSupportedHostExl3K(k)) {
          throw std::runtime_error("deepseek_v41 draft overlay: unsupported EXL3 width on " + prefix);
        }
        const st::TensorInfo& suh = mark(prefix + ".suh");
        const st::TensorInfo& svh = mark(prefix + ".svh");
        if (suh.dtype != "F16" || suh.shape != std::vector<int64_t>{in_dim} || svh.dtype != "F16" ||
            svh.shape != std::vector<int64_t>{out_dim}) {
          throw std::runtime_error("deepseek_v41 draft overlay: invalid EXL3 scale shape/dtype on " + prefix);
        }
        const st::TensorInfo& mi = mark(prefix + ".mul1");
        const bool ok_shape = mi.shape.empty() || (mi.shape.size() == 1u && mi.shape[0] == 1);
        if (mi.dtype != "I32" || !ok_shape || (mi.end - mi.begin) != sizeof(uint32_t)) {
          throw std::runtime_error("deepseek_v41 draft overlay: invalid EXL3 .mul1 marker on " + prefix);
        }
        return;
      }
      if (!has_weight) {
        throw std::runtime_error("deepseek_v41 draft overlay: missing linear weight " + prefix);
      }
      check_float(prefix + ".weight", {out_dim, in_dim});
    };

    check_linear("mtp.0.main_proj", n_taps * g.hidden_size, g.hidden_size);
    check_float("mtp.0.main_norm.weight", {g.hidden_size});

    for (int m = 0; m < n_mtp; ++m) {
      const std::string mp = "mtp." + std::to_string(m);
      const std::string ap = mp + ".attn";
      const std::string fp = mp + ".ffn";

      check_float(mp + ".attn_norm.weight", {g.hidden_size});
      check_float(mp + ".ffn_norm.weight", {g.hidden_size});
      check_float(mp + ".hc_attn_fn", {g.MixHcDim(), g.HcFlatDim()});
      check_float(mp + ".hc_attn_base", {g.MixHcDim()});
      check_float(mp + ".hc_attn_scale", {3});
      check_float(mp + ".hc_ffn_fn", {g.MixHcDim(), g.HcFlatDim()});
      check_float(mp + ".hc_ffn_base", {g.MixHcDim()});
      check_float(mp + ".hc_ffn_scale", {3});

      check_float(ap + ".attn_sink", {g.num_attention_heads});
      check_linear(ap + ".wq_a", g.hidden_size, g.q_lora_rank);
      check_float(ap + ".q_norm.weight", {g.q_lora_rank});
      check_linear(ap + ".wq_b", g.q_lora_rank, g.num_attention_heads * g.head_dim);
      check_linear(ap + ".wkv", g.hidden_size, g.head_dim);
      check_float(ap + ".kv_norm.weight", {g.head_dim});

      const bool has_sliced = Has(ap + ".wo_a.slice.0.trellis") || Has(ap + ".wo_a.slice.0.weight");
      const bool has_dense_woa = Has(ap + ".wo_a.weight");
      if (has_sliced && has_dense_woa) {
        throw std::runtime_error("deepseek_v41 draft overlay: ambiguous wo_a layout on " + ap);
      }
      if (has_sliced) {
        for (int grp = 0; grp < g.o_groups; ++grp) {
          check_linear(ap + ".wo_a.slice." + std::to_string(grp), grp_in, g.o_lora_rank);
        }
      } else {
        check_float(ap + ".wo_a.weight", {g.OTotalRank(), grp_in});
      }
      check_linear(ap + ".wo_b", g.OTotalRank(), g.hidden_size);

      check_linear(fp + ".gate", g.hidden_size, dspark_e);
      check_float(check_alias(fp + ".gate.bias", fp + ".gate.e_score_correction_bias"), {dspark_e});
      for (int e = 0; e < dspark_e; ++e) {
        const std::string ep = fp + ".experts." + std::to_string(e);
        check_linear(ep + ".w1", g.hidden_size, g.moe_intermediate_size);
        check_linear(ep + ".w2", g.moe_intermediate_size, g.hidden_size);
        check_linear(ep + ".w3", g.hidden_size, g.moe_intermediate_size);
      }
      if (g.n_shared_experts > 0) {
        const int shared_inter = g.moe_intermediate_size * g.n_shared_experts;
        check_linear(fp + ".shared_experts.w1", g.hidden_size, shared_inter);
        check_linear(fp + ".shared_experts.w2", shared_inter, g.hidden_size);
        check_linear(fp + ".shared_experts.w3", g.hidden_size, shared_inter);
      }
    }

    const std::string last = "mtp." + std::to_string(n_mtp - 1);
    check_float(last + ".norm.weight", {g.hidden_size});
    if (g.dspark_markov_rank > 0) {
      check_float(check_alias(last + ".markov_head.markov_w1.weight", last + ".markov_head.embed.weight"),
                  {g.vocab_size, g.dspark_markov_rank});
      const std::string p1 = last + ".markov_head.markov_w2";
      const std::string p2 = last + ".markov_head.head";
      const bool has1 = Has(p1 + ".weight") || Has(p1 + ".trellis");
      const bool has2 = Has(p2 + ".weight") || Has(p2 + ".trellis");
      if (has1 && has2) {
        throw std::runtime_error("deepseek_v41 draft overlay: ambiguous markov_w2/head aliases");
      }
      check_linear(has1 ? p1 : p2, g.dspark_markov_rank, g.vocab_size);
    }
    check_linear(last + ".confidence_head.proj", g.hidden_size + g.dspark_markov_rank, 1);

    if (visited.size() != tensors_.size()) {
      for (const auto& [name, _] : tensors_) {
        if (!visited.contains(name)) {
          throw std::runtime_error("deepseek_v41 draft overlay: unexpected tensor " + name);
        }
      }
    }
  }

  void VerifyPayloadAndDigest(uint64_t data0, const std::vector<OrderedTensor>& ordered, crucible::Sha256& sha,
                              const std::string& expected_norm) {
    std::vector<uint8_t> buf(kDsv41OverlayStreamChunkBytes);
    for (const auto& item : ordered) {
      const std::string& name = *item.name;
      const st::TensorInfo& ti = *item.info;
      const size_t total = static_cast<size_t>(ti.end - ti.begin);
      const size_t eb = st::DtypeBytes(ti.dtype);
      const size_t max_chunk = (buf.size() / eb) * eb;
      if (ti.dtype == "I32") {
        uint32_t marker = 0;
        overlay_detail::PreadExact(fd_owner_->fd, reinterpret_cast<uint8_t*>(&marker), sizeof(marker), ti.begin,
                                   name.c_str());
        sha.Update(reinterpret_cast<const uint8_t*>(&marker), sizeof(marker));
        const int cb = crucible::Exl3CodebookOfMarker(marker, false, name);
        if (cb != crucible::kCbMul1) {
          throw std::runtime_error("deepseek_v41 draft overlay: non-mul1 codebook on " + name);
        }
        markers_.emplace(name, marker);
        continue;
      }
      for (size_t done = 0; done < total;) {
        const size_t chunk = std::min(max_chunk, total - done);
        const uint64_t off = ti.begin + done;
        overlay_detail::PreadExact(fd_owner_->fd, buf.data(), chunk, off, name.c_str());
        sha.Update(buf.data(), chunk);
        if (overlay_detail::IsFloatOverlayDtype(ti.dtype)) {
          overlay_detail::CheckChunkFinite(ti.dtype, buf.data(), chunk, name);
        }
        (void)::posix_fadvise(fd_owner_->fd, static_cast<off_t>(off), static_cast<off_t>(chunk), POSIX_FADV_DONTNEED);
        done += chunk;
      }
    }
    (void)::posix_fadvise(fd_owner_->fd, 0, static_cast<off_t>(data0), POSIX_FADV_DONTNEED);
    VerifyUnmodified();
    const std::string actual = sha.HexDigest();
    if (!expected_norm.empty() && actual != expected_norm) {
      throw std::runtime_error("deepseek_v41 draft overlay: SHA-256 mismatch (expected " + expected_norm + ", got " +
                               actual + ")");
    }
    sha256_ = actual;
  }

  std::shared_ptr<const detail::ScopedFd> fd_owner_;
  Dsv41ShardIdentity shard_id_;
  timespec mtime_{};
  timespec ctime_{};
  std::string shard_key_;
  std::string sha256_;
  std::unordered_map<std::string, st::TensorInfo> tensors_;
  std::unordered_map<std::string, uint32_t> markers_;
  std::vector<uint8_t> scratch_;
};

}  // namespace crucible::deepseekv41
