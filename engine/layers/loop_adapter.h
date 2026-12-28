// Opt-in Looped Qwen3.8-Flash-Next (qwen4_exp) recurrent-depth adapter (CRUCIBLE_LOOP_ADAPTER).
// Host-side safetensors/JSON loader, per-pass gate pre-folding, EXL3 Hadamard input pre-rotation
// for out_proj/o_proj LoRAs, and bit-exact CPU reference functions matching loop_adapter_device.h.
#pragma once

#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/stat.h>
#include <unistd.h>
#include <utility>
#include <vector>

#include "../exl3/loop_rotate.h"
#include "../exl3/safetensors.h"
#include "../model/flashnext/geometry.h"

namespace crucible {

enum class LoopTarget : int {
  kGdnQkv = 0,
  kGdnZ = 1,
  kGdnA = 2,
  kGdnB = 3,
  kGdnOut = 4,
  kQsaQ = 5,
  kQsaK = 6,
  kQsaV = 7,
  kQsaO = 8,
  kMoeGate = 9,
  kShGate = 10,
  kShUp = 11,
  kShDown = 12,
  kCount = 13,
};

inline constexpr int kLoopMaxPasses = 8;
inline constexpr int kLoopMaxRank = 128;
inline constexpr size_t kLoopMaxFileBytes = size_t(1024) << 20;      // 1 GiB safety cap
inline constexpr size_t kLoopMaxHeaderBytes = size_t(64) << 20;      // 64 MiB header cap
inline constexpr size_t kLoopMaxSidecarJsonBytes = size_t(4) << 20;  // 4 MiB sidecar JSON cap
inline constexpr uint64_t kLoopMaxDecodedBytes = uint64_t(kLoopMaxFileBytes) * 2ull;  // 2 GiB decoded F32 cap

// Triangular (total_passes, pass) slot index for 2 <= total_passes <= max_passes, 1 <= pass < total_passes.
// Pre-folded gates depend on both pass_idx = pass - 1 and rem_idx = total_passes - 1 - pass.
inline int LoopPassSlotCount(int max_passes) {
  return (max_passes >= 2) ? (max_passes * (max_passes - 1) / 2) : 0;
}

inline int LoopPassSlot(int total_passes, int pass) {
  return (total_passes - 2) * (total_passes - 1) / 2 + (pass - 1);
}

inline std::pair<int, int> LoopTargetDims(LoopTarget target) {
  switch (target) {
    case LoopTarget::kGdnQkv: return {kHidden, kGdnQkvWidth};
    case LoopTarget::kGdnZ: return {kHidden, kGdnValueWidth};
    case LoopTarget::kGdnA: return {kHidden, kGdnHeads};
    case LoopTarget::kGdnB: return {kHidden, kGdnHeads};
    case LoopTarget::kGdnOut: return {kGdnValueWidth, kHidden};
    case LoopTarget::kQsaQ: return {kHidden, kQsaQWidth};
    case LoopTarget::kQsaK: return {kHidden, kQsaKvWidth};
    case LoopTarget::kQsaV: return {kHidden, kQsaKvWidth};
    case LoopTarget::kQsaO: return {kQsaOutWidth, kHidden};
    case LoopTarget::kMoeGate: return {kHidden, kExperts};
    case LoopTarget::kShGate: return {kHidden, kMoeInter};
    case LoopTarget::kShUp: return {kHidden, kMoeInter};
    case LoopTarget::kShDown: return {kMoeInter, kHidden};
    default: return {0, 0};
  }
}

inline bool LoopTargetMatchesLayer(LoopTarget target, int layer) {
  const bool qsa = IsQsa(layer);
  switch (target) {
    case LoopTarget::kGdnQkv:
    case LoopTarget::kGdnZ:
    case LoopTarget::kGdnA:
    case LoopTarget::kGdnB:
    case LoopTarget::kGdnOut:
      return !qsa;
    case LoopTarget::kQsaQ:
    case LoopTarget::kQsaK:
    case LoopTarget::kQsaV:
    case LoopTarget::kQsaO:
      return qsa;
    case LoopTarget::kMoeGate:
    case LoopTarget::kShGate:
    case LoopTarget::kShUp:
    case LoopTarget::kShDown:
      return true;
    default:
      return false;
  }
}

inline const char* LoopTargetSuffix(LoopTarget target) {
  switch (target) {
    case LoopTarget::kGdnQkv: return "linear_attn.in_proj_qkv";
    case LoopTarget::kGdnZ: return "linear_attn.in_proj_z";
    case LoopTarget::kGdnA: return "linear_attn.in_proj_a";
    case LoopTarget::kGdnB: return "linear_attn.in_proj_b";
    case LoopTarget::kGdnOut: return "linear_attn.out_proj";
    case LoopTarget::kQsaQ: return "self_attn.q_proj";
    case LoopTarget::kQsaK: return "self_attn.k_proj";
    case LoopTarget::kQsaV: return "self_attn.v_proj";
    case LoopTarget::kQsaO: return "self_attn.o_proj";
    case LoopTarget::kMoeGate: return "mlp.gate";
    case LoopTarget::kShGate: return "mlp.shared_expert.gate_proj";
    case LoopTarget::kShUp: return "mlp.shared_expert.up_proj";
    case LoopTarget::kShDown: return "mlp.shared_expert.down_proj";
    default: return "";
  }
}

struct LoopAdapterConfig {
  int core_start = 16;
  int core_end = 32;
  int coda_lora_layers = 8;
  int t_max = 9;
  int max_passes = 2;
  float lora_alpha = 32.0f;
  float cd_omega = 0.0f;
  bool per_pass_conditioning = true;
  std::string mode = "gated_workspace";
  int entry_rank = 128;
  int mixer_rank = 128;

  int CoreLen() const { return core_end - core_start; }
  int ExtraPasses() const { return max_passes > 1 ? max_passes - 1 : 0; }
};

struct LoopHostTensor {
  std::vector<int64_t> shape;
  std::vector<float> data;
};

struct LoopHostLora {
  int rank = 0;
  int in_dim = 0;
  int out_dim = 0;
  std::vector<float> a;      // [rank, in_dim]
  std::vector<float> b_eff;  // [out_dim, rank] (alpha/rank * pass_gate pre-folded)
  bool Valid() const { return rank > 0 && !a.empty() && !b_eff.empty(); }
};

struct LoopHostWorkspaceEntry {
  std::vector<float> norm_s_w;                // [kWide]
  std::vector<float> norm_a_w;                // [kWide]
  std::vector<float> entry_a;                 // [entry_rank, 2 * kWide]
  std::vector<float> entry_b;                 // [kWide, entry_rank]
  std::vector<std::vector<float>> gs_eff;     // [LoopPassSlotCount(max_passes)][kWide] (tanh applied)
  std::vector<std::vector<float>> gm_eff;     // [LoopPassSlotCount(max_passes)][kWide]
};

struct LoopHostMixer {
  std::vector<float> norm_w;                  // [kWide]
  std::vector<float> mix_a;                   // [mixer_rank, kWide]
  std::vector<float> mix_b;                   // [kWide, mixer_rank]
  std::vector<std::vector<float>> g_eff;      // [LoopPassSlotCount(max_passes)][kWide]
  std::vector<std::vector<float>> dk_eff;     // [LoopPassSlotCount(max_passes)][kWide]
};

struct LoopHostAdapter {
  LoopAdapterConfig cfg;
  LoopHostWorkspaceEntry workspace_entry;
  std::vector<LoopHostMixer> mixers;   // [core_len]
  // [LoopPassSlotCount(max_passes)][core_len][kCount]
  std::vector<LoopHostLora> core_loras;
  // [coda_lora_layers][kCount]
  std::vector<LoopHostLora> coda_loras;
  int total_lora_hooks = 0;

  const LoopHostLora* CoreLora(int total_passes, int pass, int layer, LoopTarget target) const {
    if (total_passes < 2 || total_passes > cfg.max_passes || pass < 1 || pass >= total_passes ||
        layer < cfg.core_start || layer >= cfg.core_end)
      return nullptr;
    const int slot = LoopPassSlot(total_passes, pass);
    const size_t idx = ((size_t)slot * (size_t)cfg.CoreLen() + (size_t)(layer - cfg.core_start)) *
                           (size_t)LoopTarget::kCount +
                       (size_t)target;
    return idx < core_loras.size() && core_loras[idx].Valid() ? &core_loras[idx] : nullptr;
  }

  const LoopHostLora* CodaLora(int layer, LoopTarget target) const {
    if (layer < cfg.core_end || layer >= cfg.core_end + cfg.coda_lora_layers) return nullptr;
    const size_t idx = (size_t)(layer - cfg.core_end) * (size_t)LoopTarget::kCount + (size_t)target;
    return idx < coda_loras.size() && coda_loras[idx].Valid() ? &coda_loras[idx] : nullptr;
  }
};

namespace loop_detail {

[[noreturn]] inline void Reject(const std::string& reason) {
  throw std::invalid_argument("loop adapter: " + reason);
}

inline int ClampSlot(int idx, int n_slots, int max_slot) {
  int cap = n_slots - 1;
  if (max_slot >= 0) cap = std::min(cap, max_slot);
  return std::max(0, std::min(idx, cap));
}

inline float Bf16ToF32(uint16_t bits) {
  const uint32_t u = uint32_t(bits) << 16;
  float f = 0.f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

inline float F16ToF32(uint16_t bits) {
  const uint32_t sign = uint32_t(bits >> 15) << 31;
  uint32_t exp = (bits >> 10) & 0x1Fu;
  uint32_t mant = bits & 0x3FFu;
  uint32_t out = 0;
  if (exp == 0) {
    if (mant == 0) {
      out = sign;
    } else {
      exp = 127 - 14;
      while ((mant & 0x400u) == 0) {
        mant <<= 1;
        --exp;
      }
      mant &= 0x3FFu;
      out = sign | (exp << 23) | (mant << 13);
    }
  } else if (exp == 31) {
    out = sign | 0x7F800000u | (mant << 13);
  } else {
    out = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
  }
  float f = 0.f;
  std::memcpy(&f, &out, sizeof(f));
  return f;
}

inline int ParseIntField(st::Scanner& sc, const char* key) {
  const int64_t v = sc.Int();
  if (v < std::numeric_limits<int>::min() || v > std::numeric_limits<int>::max()) {
    Reject(std::string("integer field out of range: ") + key);
  }
  return static_cast<int>(v);
}

// Parse optional nested loop_config or top-level keys from sidecar JSON.
inline void ParseConfigObject(st::Scanner& sc, std::string_view text, LoopAdapterConfig& cfg, bool allow_nested) {
  sc.Expect('{');
  while (!sc.Peek('}')) {
    const std::string key = sc.Str();
    sc.Expect(':');
    if (allow_nested && key == "loop_config" && sc.Peek('{')) {
      ParseConfigObject(sc, text, cfg, false);
    } else if (key == "core_start") {
      cfg.core_start = ParseIntField(sc, "core_start");
    } else if (key == "core_end") {
      cfg.core_end = ParseIntField(sc, "core_end");
    } else if (key == "coda_lora_layers") {
      cfg.coda_lora_layers = ParseIntField(sc, "coda_lora_layers");
    } else if (key == "max_trained_passes" || key == "T_max" || key == "t_max") {
      cfg.t_max = ParseIntField(sc, key.c_str());
    } else if (key == "lora_alpha") {
      sc.Ws();
      const size_t start = sc.pos();
      sc.Skip();
      const std::string tok(text.substr(start, sc.pos() - start));
      if (tok != "null") {
        const float val = std::stof(tok);
        if (!std::isfinite(val) || val < 0.f) Reject("invalid lora_alpha value");
        cfg.lora_alpha = val;
      }
    } else if (key == "per_pass_conditioning") {
      sc.Ws();
      const size_t start = sc.pos();
      sc.Skip();
      const std::string tok(text.substr(start, sc.pos() - start));
      if (tok == "true") cfg.per_pass_conditioning = true;
      else if (tok == "false") cfg.per_pass_conditioning = false;
    } else if (key == "mode") {
      cfg.mode = sc.Str();
    } else {
      sc.Skip();
    }
    sc.Separator('}');
  }
  sc.Expect('}');
}

struct ScopedFd {
  int fd = -1;
  ScopedFd() noexcept = default;
  explicit ScopedFd(int f) noexcept : fd(f) {}
  ~ScopedFd() {
    if (fd >= 0) ::close(fd);
  }
  ScopedFd(const ScopedFd&) = delete;
  ScopedFd& operator=(const ScopedFd&) = delete;
  ScopedFd(ScopedFd&& o) noexcept : fd(o.fd) { o.fd = -1; }
  ScopedFd& operator=(ScopedFd&& o) noexcept {
    if (this != &o) {
      if (fd >= 0) ::close(fd);
      fd = o.fd;
      o.fd = -1;
    }
    return *this;
  }
};

inline ScopedFd OpenRegularFile(const std::string& path, bool allow_missing, uint64_t min_bytes, uint64_t max_bytes,
                                uint64_t& size_out) {
  ScopedFd file(::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK | O_NOFOLLOW));
  if (file.fd < 0) {
    const int err = errno;
    if (allow_missing && err == ENOENT) {
      size_out = 0;
      return {};
    }
    if (err == ELOOP) Reject(path + " must not be a symlink");
    Reject("cannot open " + path + ": " + std::strerror(err));
  }
  struct stat st_buf {};
  if (::fstat(file.fd, &st_buf) != 0) Reject("cannot stat " + path + ": " + std::strerror(errno));
  if (!S_ISREG(st_buf.st_mode)) Reject(path + " must be a regular file");
  if (st_buf.st_size < 0) Reject("invalid file size for " + path);
  const uint64_t fsize = static_cast<uint64_t>(st_buf.st_size);
  if (fsize < min_bytes || fsize > max_bytes) Reject("file size out of range: " + path);
  size_out = fsize;
  return file;
}

inline void PreadExact(int fd, void* dst, size_t nbytes, uint64_t offset, const std::string& what) {
  if (nbytes == 0) return;
  const uint64_t max_off = static_cast<uint64_t>(std::numeric_limits<off_t>::max());
  if (offset > max_off || nbytes > max_off - offset) Reject("read offset out of range in " + what);
  auto* out = static_cast<uint8_t*>(dst);
  size_t done = 0;
  while (done < nbytes) {
    const ssize_t got = ::pread(fd, out + done, nbytes - done, static_cast<off_t>(offset + done));
    if (got < 0) {
      if (errno == EINTR) continue;
      Reject("cannot read " + what + ": " + std::strerror(errno));
    }
    if (got == 0) Reject("truncated read in " + what);
    done += static_cast<size_t>(got);
  }
}

inline void CheckNoTrailingBytes(int fd, uint64_t fsize, const std::string& path) {
  const uint64_t max_off = static_cast<uint64_t>(std::numeric_limits<off_t>::max());
  if (fsize > max_off) Reject("file size out of range: " + path);
  uint8_t extra = 0;
  for (;;) {
    const ssize_t got = ::pread(fd, &extra, 1, static_cast<off_t>(fsize));
    if (got < 0) {
      if (errno == EINTR) continue;
      Reject("cannot verify EOF for " + path + ": " + std::strerror(errno));
    }
    if (got > 0) Reject("file grew during read: " + path);
    return;
  }
}

inline void LoadSidecarJson(const std::string& safetensors_path, LoopAdapterConfig& cfg) {
  std::string jpath = safetensors_path;
  const size_t dot = jpath.rfind(".safetensors");
  if (dot == std::string::npos || dot + 12 != jpath.size()) return;
  jpath.replace(dot, 12, ".json");
  uint64_t fsize = 0;
  const ScopedFd file = OpenRegularFile(jpath, /*allow_missing=*/true, 0, kLoopMaxSidecarJsonBytes, fsize);
  if (file.fd < 0) return;
  std::string text(static_cast<size_t>(fsize), '\0');
  PreadExact(file.fd, text.data(), text.size(), 0, jpath);
  CheckNoTrailingBytes(file.fd, fsize, jpath);
  if (text.empty()) return;
  try {
    st::Scanner sc(text, jpath, true);
    ParseConfigObject(sc, text, cfg, true);
    sc.Finish();
  } catch (const std::exception& e) {
    Reject("malformed sidecar JSON " + jpath + ": " + e.what());
  }
}

inline std::map<std::string, LoopHostTensor> ReadSafetensorsF32(const std::string& path) {
  uint64_t fsize = 0;
  const ScopedFd file = OpenRegularFile(path, /*allow_missing=*/false, 8, kLoopMaxFileBytes, fsize);
  uint8_t hlen_buf[8] = {};
  PreadExact(file.fd, hlen_buf, sizeof(hlen_buf), 0, path);
  uint64_t hlen = 0;
  for (int i = 0; i < 8; ++i) hlen |= uint64_t(hlen_buf[i]) << (8 * i);
  if (hlen == 0 || hlen > kLoopMaxHeaderBytes || hlen > fsize - 8)
    Reject("invalid safetensors header length in " + path);
  std::string hdr(static_cast<size_t>(hlen), '\0');
  PreadExact(file.fd, hdr.data(), hdr.size(), 8, path);

  const uint64_t data_base = 8ull + hlen;
  const uint64_t payload_bytes = fsize - data_base;

  struct Entry {
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t off0 = 0, off1 = 0;
  };
  std::map<std::string, Entry> entries;
  bool seen_metadata = false;
  try {
    st::Scanner sc(hdr, path, true);
    sc.Expect('{');
    while (!sc.Peek('}')) {
      const std::string name = sc.Str();
      sc.Expect(':');
      if (name == "__metadata__") {
        if (seen_metadata) Reject("duplicate __metadata__ key in " + path);
        seen_metadata = true;
        sc.Skip();
        sc.Separator('}');
        continue;
      }
      Entry e;
      unsigned fields = 0;
      sc.Expect('{');
      while (!sc.Peek('}')) {
        const std::string key = sc.Str();
        sc.Expect(':');
        if (key == "dtype") {
          if (fields & 1u) Reject("duplicate dtype for " + name);
          e.dtype = sc.Str();
          fields |= 1u;
        } else if (key == "shape") {
          if (fields & 2u) Reject("duplicate shape for " + name);
          e.shape = sc.IntArray();
          fields |= 2u;
        } else if (key == "data_offsets") {
          if (fields & 4u) Reject("duplicate data_offsets for " + name);
          const auto offs = sc.IntArray();
          if (offs.size() != 2 || offs[0] < 0 || offs[1] < offs[0] || uint64_t(offs[1]) > payload_bytes)
            Reject("invalid data_offsets for " + name);
          e.off0 = uint64_t(offs[0]);
          e.off1 = uint64_t(offs[1]);
          fields |= 4u;
        } else {
          sc.Skip();
        }
        sc.Separator('}');
      }
      sc.Expect('}');
      if (fields != 7u) Reject("missing dtype/shape/data_offsets for " + name);
      if (!entries.emplace(name, std::move(e)).second) Reject("duplicate tensor key '" + name + "'");
      sc.Separator('}');
    }
    sc.Expect('}');
    sc.Finish();
  } catch (const std::runtime_error& e) {
    Reject(std::string("malformed safetensors header: ") + e.what());
  }

  // Pass 1: validate every tensor's dtype, checked element product, exact byte length, and cumulative budget
  // before reading any tensor payload or allocating output vectors.
  struct ValidatedEntry {
    uint64_t nelem = 0;
    uint64_t nbytes = 0;
  };
  std::map<std::string, ValidatedEntry> validated;
  uint64_t total_decoded_bytes = 0;
  for (const auto& [name, e] : entries) {
    uint64_t elem_bytes = 0;
    if (e.dtype == "F32") elem_bytes = 4;
    else if (e.dtype == "BF16" || e.dtype == "F16") elem_bytes = 2;
    else Reject("unsupported dtype " + e.dtype + " for " + name);

    const uint64_t nbytes = e.off1 - e.off0;
    if ((nbytes % elem_bytes) != 0) Reject(e.dtype + " byte mismatch for " + name);
    const uint64_t expected_elems = nbytes / elem_bytes;
    if (e.shape.size() > 32) Reject("tensor rank exceeds limit in " + name);

    uint64_t nelem = 1;
    for (int64_t d : e.shape) {
      if (d < 0) Reject("negative dimension in " + name);
      const uint64_t ud = static_cast<uint64_t>(d);
      if (ud == 0) {
        nelem = 0;
      } else if (nelem > std::numeric_limits<uint64_t>::max() / ud) {
        Reject("shape element count overflow in " + name);
      } else {
        nelem *= ud;
      }
    }
    if (nelem != expected_elems) Reject(e.dtype + " byte mismatch for " + name);
    if (nelem > (kLoopMaxDecodedBytes - total_decoded_bytes) / sizeof(float)) {
      Reject("decoded adapter size exceeds budget at " + name);
    }
    total_decoded_bytes += nelem * sizeof(float);
    validated.emplace(name, ValidatedEntry{nelem, nbytes});
  }

  std::map<std::string, LoopHostTensor> out;
  std::vector<uint8_t> raw;
  for (const auto& [name, e] : entries) {
    const ValidatedEntry ve = validated.at(name);
    raw.resize(static_cast<size_t>(ve.nbytes));
    if (ve.nbytes > 0) {
      PreadExact(file.fd, raw.data(), static_cast<size_t>(ve.nbytes), data_base + e.off0, name);
    }

    LoopHostTensor ht;
    ht.shape = e.shape;
    ht.data.resize(static_cast<size_t>(ve.nelem));
    if (ve.nbytes > 0) {
      if (e.dtype == "F32") {
        std::memcpy(ht.data.data(), raw.data(), static_cast<size_t>(ve.nbytes));
      } else if (e.dtype == "BF16") {
        const auto* src = reinterpret_cast<const uint16_t*>(raw.data());
        for (uint64_t i = 0; i < ve.nelem; ++i) ht.data[static_cast<size_t>(i)] = Bf16ToF32(src[i]);
      } else {
        const auto* src = reinterpret_cast<const uint16_t*>(raw.data());
        for (uint64_t i = 0; i < ve.nelem; ++i) ht.data[static_cast<size_t>(i)] = F16ToF32(src[i]);
      }
    }
    for (float v : ht.data) {
      if (!std::isfinite(v)) Reject("non-finite value in " + name);
    }
    out.emplace(name, std::move(ht));
  }
  CheckNoTrailingBytes(file.fd, fsize, path);
  return out;
}

inline void RequireShape1D(const LoopHostTensor& t, int64_t dim, const std::string& name) {
  if (t.shape.size() != 1 || t.shape[0] != dim || t.data.size() != static_cast<size_t>(dim)) {
    Reject("shape mismatch for '" + name + "'");
  }
}

inline void RequireShape2D(const LoopHostTensor& t, int64_t rows, int64_t cols, const std::string& name) {
  if (t.shape.size() != 2 || t.shape[0] != rows || t.shape[1] != cols) {
    Reject("shape mismatch for '" + name + "'");
  }
}

struct GatePassQuad {
  const LoopHostTensor* a_pass = nullptr;
  const LoopHostTensor* a_rem = nullptr;
  const LoopHostTensor* b_pass = nullptr;
  const LoopHostTensor* b_rem = nullptr;
  int n_slots = 0;
  bool active = false;
};

inline GatePassQuad LoadGatePassQuad(const std::map<std::string, LoopHostTensor>& tensors, const std::string& owner,
                                     const std::string& a_pass_name, const std::string& a_rem_name,
                                     const std::string& b_pass_name, const std::string& b_rem_name) {
  const auto it_ap = tensors.find(a_pass_name);
  const auto it_ar = tensors.find(a_rem_name);
  const auto it_bp = tensors.find(b_pass_name);
  const auto it_br = tensors.find(b_rem_name);
  const int present = int(it_ap != tensors.end()) + int(it_ar != tensors.end()) + int(it_bp != tensors.end()) +
                      int(it_br != tensors.end());
  if (present == 0) return {};
  if (present != 4) Reject("incomplete per-pass conditioning tensors for " + owner);

  const LoopHostTensor* all[4] = {&it_ap->second, &it_ar->second, &it_bp->second, &it_br->second};
  const int64_t nsl = all[0]->shape.size() == 2 ? all[0]->shape[0] : 0;
  if (nsl < 1 || nsl > std::numeric_limits<int>::max()) {
    Reject("invalid per-pass slot count for " + owner);
  }
  for (const LoopHostTensor* t : all) {
    if (t->shape.size() != 2 || t->shape[0] != nsl || t->shape[1] != kWide) {
      Reject("per-pass conditioning shape mismatch for " + owner);
    }
  }
  return GatePassQuad{all[0], all[1], all[2], all[3], static_cast<int>(nsl), true};
}

inline LoopHostLora FoldLora(const std::map<std::string, LoopHostTensor>& tensors, const std::string& pfx,
                             LoopTarget target, int layer, float lora_alpha, int p_idx, int rem_idx, bool per_pass,
                             int max_slot) {
  const auto ita = tensors.find(pfx + ".lora_a");
  const auto itb = tensors.find(pfx + ".lora_b");
  if (ita == tensors.end() && itb == tensors.end()) return {};
  if (ita == tensors.end() || itb == tensors.end()) Reject("incomplete LoRA pair for " + pfx);
  if (!LoopTargetMatchesLayer(target, layer)) {
    Reject("LoRA target " + pfx + " does not match layer " + std::to_string(layer) + " kind");
  }
  const auto [expected_in, expected_out] = LoopTargetDims(target);
  if (expected_in <= 0 || expected_out <= 0) Reject("unknown LoRA target for " + pfx);
  const auto& ta = ita->second;
  const auto& tb = itb->second;
  if (ta.shape.size() != 2 || tb.shape.size() != 2 || ta.shape[0] != tb.shape[1])
    Reject("invalid LoRA shape for " + pfx);
  if (ta.shape[0] <= 0 || ta.shape[0] > kLoopMaxRank) Reject("unsupported LoRA rank for " + pfx);
  if (ta.shape[1] != int64_t(expected_in) || tb.shape[0] != int64_t(expected_out)) {
    Reject("LoRA projection geometry mismatch for " + pfx);
  }
  const int rank = static_cast<int>(ta.shape[0]);
  const int in_dim = expected_in;
  const int out_dim = expected_out;

  const float scale = (lora_alpha > 0.f) ? (lora_alpha / float(rank)) : 1.f;
  std::vector<float> gate((size_t)rank, 1.f);
  if (per_pass && p_idx >= 0 && rem_idx >= 0) {
    const auto itp = tensors.find(pfx + ".pass_delta");
    const auto itr = tensors.find(pfx + ".rem_delta");
    if ((itp != tensors.end()) != (itr != tensors.end())) {
      Reject("incomplete pass_delta/rem_delta pair for " + pfx);
    }
    if (itp != tensors.end()) {
      const auto& tp = itp->second;
      const auto& tr = itr->second;
      if (tp.shape.size() != 2 || tr.shape.size() != 2 || tp.shape[0] < 1 ||
          tp.shape[0] > std::numeric_limits<int>::max() || tr.shape[0] != tp.shape[0] || tp.shape[1] != rank ||
          tr.shape[1] != rank) {
        Reject("invalid pass_delta/rem_delta shape for " + pfx);
      }
      const int ns = static_cast<int>(tp.shape[0]);
      const int pi = ClampSlot(p_idx, ns, max_slot);
      const int ri = ClampSlot(rem_idx, ns, max_slot);
      for (int r = 0; r < rank; ++r) {
        gate[(size_t)r] += tp.data[(size_t)pi * (size_t)rank + (size_t)r] +
                           tr.data[(size_t)ri * (size_t)rank + (size_t)r];
      }
    }
  }
  LoopHostLora dst;
  dst.rank = rank;
  dst.in_dim = in_dim;
  dst.out_dim = out_dim;
  dst.a = ta.data;
  dst.b_eff.resize((size_t)out_dim * (size_t)rank);
  for (int o = 0; o < out_dim; ++o) {
    for (int r = 0; r < rank; ++r) {
      dst.b_eff[(size_t)o * (size_t)rank + (size_t)r] =
          tb.data[(size_t)o * (size_t)rank + (size_t)r] * (gate[(size_t)r] * scale);
    }
  }
  return dst;
}

}  // namespace loop_detail

// Load and pre-fold a Looped Qwen3.8-Flash-Next adapter checkpoint on the host.
inline LoopHostAdapter LoadLoopAdapterHost(const std::string& safetensors_path, int max_passes = 2,
                                           float cd_omega = 0.0f) {
  using loop_detail::ClampSlot;
  using loop_detail::Reject;
  if (max_passes < 2 || max_passes > kLoopMaxPasses)
    Reject("max_passes must be in [2, " + std::to_string(kLoopMaxPasses) + "]");
  if (!std::isfinite(cd_omega)) Reject("cd_omega must be finite");

  LoopAdapterConfig cfg;
  cfg.max_passes = max_passes;
  cfg.cd_omega = cd_omega;
  loop_detail::LoadSidecarJson(safetensors_path, cfg);

  if (cfg.core_start < 0 || cfg.core_end <= cfg.core_start || cfg.core_end > kLayers)
    Reject("invalid core range");
  if (cfg.coda_lora_layers < 0) Reject("invalid coda_lora_layers");
  if (!std::isfinite(cfg.lora_alpha) || cfg.lora_alpha < 0.f) Reject("invalid lora_alpha");
  if (cfg.mode != "gated_workspace")
    Reject("unsupported mode '" + cfg.mode + "' (only gated_workspace is supported)");

  const auto tensors = loop_detail::ReadSafetensorsF32(safetensors_path);
  auto req = [&](const std::string& name) -> const LoopHostTensor& {
    const auto it = tensors.find(name);
    if (it == tensors.end()) Reject("missing required tensor '" + name + "'");
    return it->second;
  };

  const int n_slots = LoopPassSlotCount(max_passes);
  const int core_len = cfg.CoreLen();
  const int max_slot = cfg.t_max >= 2 ? std::max(0, cfg.t_max - 2) : -1;

  LoopHostAdapter out;
  out.cfg = cfg;

  // 1. WorkspaceEntry
  {
    const auto& ns_w = req("workspace_entry.norm_s.weight");
    const auto& na_w = req("workspace_entry.norm_a.weight");
    const auto& ea = req("workspace_entry.entry_a");
    const auto& eb = req("workspace_entry.entry_b");
    const auto& gsb = req("workspace_entry.g_state_base");
    const auto& gmb = req("workspace_entry.g_mix_base");
    loop_detail::RequireShape1D(ns_w, kWide, "workspace_entry.norm_s.weight");
    loop_detail::RequireShape1D(na_w, kWide, "workspace_entry.norm_a.weight");
    loop_detail::RequireShape1D(gsb, kWide, "workspace_entry.g_state_base");
    loop_detail::RequireShape1D(gmb, kWide, "workspace_entry.g_mix_base");
    if (ea.shape.size() != 2 || ea.shape[1] != 2 * kWide || ea.shape[0] <= 0 || ea.shape[0] > kLoopMaxRank)
      Reject("workspace_entry tensor shape mismatch");
    out.cfg.entry_rank = static_cast<int>(ea.shape[0]);
    loop_detail::RequireShape2D(eb, kWide, out.cfg.entry_rank, "workspace_entry.entry_b");

    out.workspace_entry.norm_s_w = ns_w.data;
    out.workspace_entry.norm_a_w = na_w.data;
    out.workspace_entry.entry_a = ea.data;
    out.workspace_entry.entry_b = eb.data;
    out.workspace_entry.gs_eff.resize((size_t)n_slots);
    out.workspace_entry.gm_eff.resize((size_t)n_slots);

    const loop_detail::GatePassQuad quad =
        cfg.per_pass_conditioning
            ? loop_detail::LoadGatePassQuad(tensors, "workspace_entry", "workspace_entry.g_state_pass",
                                            "workspace_entry.g_state_rem", "workspace_entry.g_mix_pass",
                                            "workspace_entry.g_mix_rem")
            : loop_detail::GatePassQuad{};
    for (int total_p = 2; total_p <= max_passes; ++total_p) {
      for (int p = 1; p < total_p; ++p) {
        const int slot = LoopPassSlot(total_p, p);
        const int p_idx = p - 1;
        const int rem_idx = total_p - 1 - p;
        std::vector<float> gs = gsb.data;
        std::vector<float> gm = gmb.data;
        if (quad.active) {
          const int pi = ClampSlot(p_idx, quad.n_slots, max_slot);
          const int ri = ClampSlot(rem_idx, quad.n_slots, max_slot);
          for (int j = 0; j < kWide; ++j) {
            gs[(size_t)j] += quad.a_pass->data[(size_t)pi * kWide + (size_t)j] +
                             quad.a_rem->data[(size_t)ri * kWide + (size_t)j];
            gm[(size_t)j] += quad.b_pass->data[(size_t)pi * kWide + (size_t)j] +
                             quad.b_rem->data[(size_t)ri * kWide + (size_t)j];
          }
        }
        for (float& v : gs) v = std::tanh(v);
        out.workspace_entry.gs_eff[(size_t)slot] = std::move(gs);
        out.workspace_entry.gm_eff[(size_t)slot] = std::move(gm);
      }
    }
  }

  // 2. CrossPassMixers
  out.mixers.resize((size_t)core_len);
  for (int i = 0; i < core_len; ++i) {
    const std::string pfx = "core_steps." + std::to_string(i) + ".mixer.";
    const auto& nw = req(pfx + "norm.weight");
    const auto& ma = req(pfx + "mix_a");
    const auto& mb = req(pfx + "mix_b");
    const auto& gm = req(pfx + "gamma");
    const auto& dk = req(pfx + "delta_kappa");
    loop_detail::RequireShape1D(nw, kWide, pfx + "norm.weight");
    loop_detail::RequireShape1D(gm, kWide, pfx + "gamma");
    loop_detail::RequireShape1D(dk, kWide, pfx + "delta_kappa");
    if (ma.shape.size() != 2 || ma.shape[1] != kWide || ma.shape[0] <= 0 || ma.shape[0] > kLoopMaxRank)
      Reject("mixer shape mismatch at core_step " + std::to_string(i));
    const int step_rank = static_cast<int>(ma.shape[0]);
    loop_detail::RequireShape2D(mb, kWide, step_rank, pfx + "mix_b");
    if (i == 0) {
      out.cfg.mixer_rank = step_rank;
    } else if (step_rank != out.cfg.mixer_rank) {
      Reject("mixer rank mismatch at core_step " + std::to_string(i));
    }

    auto& mx = out.mixers[(size_t)i];
    mx.norm_w = nw.data;
    mx.mix_a = ma.data;
    mx.mix_b = mb.data;
    mx.g_eff.resize((size_t)n_slots);
    mx.dk_eff.resize((size_t)n_slots);
    const loop_detail::GatePassQuad quad =
        cfg.per_pass_conditioning
            ? loop_detail::LoadGatePassQuad(tensors, "core_step " + std::to_string(i) + " mixer", pfx + "gamma_pass",
                                            pfx + "gamma_rem", pfx + "dkappa_pass", pfx + "dkappa_rem")
            : loop_detail::GatePassQuad{};
    for (int total_p = 2; total_p <= max_passes; ++total_p) {
      for (int p = 1; p < total_p; ++p) {
        const int slot = LoopPassSlot(total_p, p);
        const int p_idx = p - 1;
        const int rem_idx = total_p - 1 - p;
        std::vector<float> gv = gm.data;
        std::vector<float> dv = dk.data;
        if (quad.active) {
          const int pi = ClampSlot(p_idx, quad.n_slots, max_slot);
          const int ri = ClampSlot(rem_idx, quad.n_slots, max_slot);
          for (int j = 0; j < kWide; ++j) {
            gv[(size_t)j] += quad.a_pass->data[(size_t)pi * kWide + (size_t)j] +
                             quad.a_rem->data[(size_t)ri * kWide + (size_t)j];
            dv[(size_t)j] += quad.b_pass->data[(size_t)pi * kWide + (size_t)j] +
                             quad.b_rem->data[(size_t)ri * kWide + (size_t)j];
          }
        }
        mx.g_eff[(size_t)slot] = std::move(gv);
        mx.dk_eff[(size_t)slot] = std::move(dv);
      }
    }
  }

  // 3. Core per-pass LoRAs, pre-folded for every (total_p, p) slot.
  const size_t n_tgt = (size_t)LoopTarget::kCount;
  out.core_loras.resize((size_t)n_slots * (size_t)core_len * n_tgt);
  int hooks = 0;
  for (int total_p = 2; total_p <= max_passes; ++total_p) {
    for (int p = 1; p < total_p; ++p) {
      const int slot = LoopPassSlot(total_p, p);
      const int p_idx = p - 1;
      const int rem_idx = total_p - 1 - p;
      for (int i = 0; i < core_len; ++i) {
        const std::string lpfx = "core_steps." + std::to_string(i) + ".layer.";
        for (int t = 0; t < (int)LoopTarget::kCount; ++t) {
          const auto target = static_cast<LoopTarget>(t);
          LoopHostLora folded = loop_detail::FoldLora(
              tensors, lpfx + LoopTargetSuffix(target), target, cfg.core_start + i, cfg.lora_alpha, p_idx, rem_idx,
              cfg.per_pass_conditioning, max_slot);
          if (slot == 0 && folded.Valid()) ++hooks;
          out.core_loras[((size_t)slot * (size_t)core_len + (size_t)i) * n_tgt + (size_t)t] = std::move(folded);
        }
      }
    }
  }

  // 4. Coda LoRAs
  const int n_coda = std::max(0, std::min(cfg.coda_lora_layers, kLayers - cfg.core_end));
  out.cfg.coda_lora_layers = n_coda;
  out.coda_loras.resize((size_t)n_coda * n_tgt);
  for (int j = 0; j < n_coda; ++j) {
    const std::string cpfx = "coda." + std::to_string(j) + ".";
    for (int t = 0; t < (int)LoopTarget::kCount; ++t) {
      const auto target = static_cast<LoopTarget>(t);
      LoopHostLora folded = loop_detail::FoldLora(
          tensors, cpfx + LoopTargetSuffix(target), target, cfg.core_end + j, cfg.lora_alpha, -1, -1, false, max_slot);
      if (folded.Valid()) ++hooks;
      out.coda_loras[(size_t)j * n_tgt + (size_t)t] = std::move(folded);
    }
  }

  out.total_lora_hooks = hooks;
  return out;
}

// CPU reference kernels matching loop_adapter_device.h.
inline void LoopGroupedRmsNormRef(const float* x, const float* w, float* out, float* rms_out, int n_tok) {
  for (int t = 0; t < n_tok; ++t) {
    for (int c = 0; c < kStreams; ++c) {
      const size_t base = ((size_t)t * kStreams + (size_t)c) * kHidden;
      const float* xr = x + base;
      const float* wr = w + (size_t)c * kHidden;
      float* yr = out + base;
      float sum = 0.f;
      for (int i = 0; i < kHidden; ++i) sum += xr[i] * xr[i];
      const float ms = sum / float(kHidden) + kEps;
      const float rms = std::sqrt(ms);
      const float inv = 1.f / rms;
      if (rms_out) rms_out[(size_t)t * kStreams + (size_t)c] = rms;
      for (int i = 0; i < kHidden; ++i) yr[i] = xr[i] * inv * wr[i];
    }
  }
}

inline void LoopWorkspaceEntryRef(const float* anchor, const float* m_prev, const LoopHostWorkspaceEntry& we,
                                  int pass_idx, int rank, float* r_out, int n_tok) {
  std::vector<float> ns((size_t)n_tok * kWide);
  std::vector<float> na((size_t)n_tok * kWide);
  std::vector<float> rms_a((size_t)n_tok * kStreams);
  LoopGroupedRmsNormRef(m_prev, we.norm_s_w.data(), ns.data(), nullptr, n_tok);
  LoopGroupedRmsNormRef(anchor, we.norm_a_w.data(), na.data(), rms_a.data(), n_tok);
  const float* gs = we.gs_eff[(size_t)pass_idx].data();
  const float* gm = we.gm_eff[(size_t)pass_idx].data();
  std::vector<float> tmp((size_t)rank);
  for (int t = 0; t < n_tok; ++t) {
    const float* nsr = ns.data() + (size_t)t * kWide;
    const float* nar = na.data() + (size_t)t * kWide;
    for (int r = 0; r < rank; ++r) {
      const float* ar = we.entry_a.data() + (size_t)r * (2 * kWide);
      float s = 0.f;
      for (int k = 0; k < kWide; ++k) s += nsr[k] * ar[k] + nar[k] * ar[kWide + k];
      tmp[(size_t)r] = s;
    }
    const float* anc = anchor + (size_t)t * kWide;
    float* out = r_out + (size_t)t * kWide;
    for (int j = 0; j < kWide; ++j) {
      const int c = j / kHidden;
      const float s_hat = nsr[j] * rms_a[(size_t)t * kStreams + (size_t)c];
      const float* br = we.entry_b.data() + (size_t)j * (size_t)rank;
      float delta = 0.f;
      for (int r = 0; r < rank; ++r) delta += tmp[(size_t)r] * br[r];
      out[j] = anc[j] + gs[j] * (s_hat - anc[j]) + gm[j] * delta;
    }
  }
}

inline void LoopCrossPassMixerRef(const float* x, const float* m_prev, const LoopHostMixer& mx, int pass_idx,
                                  int rank, float* r_out, int n_tok) {
  std::vector<float> ns((size_t)n_tok * kWide);
  LoopGroupedRmsNormRef(m_prev, mx.norm_w.data(), ns.data(), nullptr, n_tok);
  const float* gv = mx.g_eff[(size_t)pass_idx].data();
  const float* dv = mx.dk_eff[(size_t)pass_idx].data();
  std::vector<float> tmp((size_t)rank);
  for (int t = 0; t < n_tok; ++t) {
    const float* nsr = ns.data() + (size_t)t * kWide;
    for (int r = 0; r < rank; ++r) {
      const float* ar = mx.mix_a.data() + (size_t)r * kWide;
      float s = 0.f;
      for (int k = 0; k < kWide; ++k) s += nsr[k] * ar[k];
      tmp[(size_t)r] = s;
    }
    const float* xr = x + (size_t)t * kWide;
    float* out = r_out + (size_t)t * kWide;
    for (int j = 0; j < kWide; ++j) {
      const float* br = mx.mix_b.data() + (size_t)j * (size_t)rank;
      float delta = 0.f;
      for (int r = 0; r < rank; ++r) delta += tmp[(size_t)r] * br[r];
      out[j] = xr[j] + dv[j] * xr[j] + gv[j] * delta;
    }
  }
}

inline void LoopLoraAddRef(const float* x, int x_ld, const LoopHostLora& lora, float* y, int y_ld, int n_tok) {
  std::vector<float> tmp((size_t)lora.rank);
  for (int t = 0; t < n_tok; ++t) {
    const float* xr = x + (size_t)t * (size_t)x_ld;
    for (int r = 0; r < lora.rank; ++r) {
      const float* ar = lora.a.data() + (size_t)r * (size_t)lora.in_dim;
      float s = 0.f;
      for (int k = 0; k < lora.in_dim; ++k) s += xr[k] * ar[k];
      tmp[(size_t)r] = s;
    }
    float* yr = y + (size_t)t * (size_t)y_ld;
    for (int o = 0; o < lora.out_dim; ++o) {
      const float* br = lora.b_eff.data() + (size_t)o * (size_t)lora.rank;
      float acc = 0.f;
      for (int r = 0; r < lora.rank; ++r) acc += tmp[(size_t)r] * br[r];
      yr[o] += acc;
    }
  }
}

}  // namespace crucible
