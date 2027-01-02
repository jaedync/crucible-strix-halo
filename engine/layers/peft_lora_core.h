// SPDX-License-Identifier: Apache-2.0
// Target-neutral PEFT LoRA primitives: safe adapter directory and file access, strict adapter_config.json and
// safetensors header parsing, finite and exact-zero scans, and canonical hash helpers.
// Every failure throws std::invalid_argument. A model family adds its own geometry and target names:
// peft_lora.h (Qwen4, Flash-Next) and model/nemochonk/nemochonk_lora.h.
#pragma once

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "../exl3/safetensors.h"
#include "../runtime/sha256.h"

namespace crucible {

inline constexpr int kPeftLoraMaxRank = 256;
inline constexpr int kPeftLoraMaxLayers = 4096;
inline constexpr size_t kPeftLoraMaxPathBytes = 4096;
inline constexpr size_t kPeftLoraMaxConfigBytes = size_t(1) << 20;     // 1 MiB
inline constexpr size_t kPeftLoraMaxWeightsBytes = size_t(512) << 20;  // 512 MiB
inline constexpr size_t kPeftLoraMaxHeaderBytes = size_t(16) << 20;    // 16 MiB

struct PeftLoraConfig {
  int r = 0;
  double lora_alpha = 0.0;
  bool use_rslora = false;
  float scale = 0.0f;
  std::string peft_type;
  std::string base_model_name_or_path;
  std::vector<std::string> target_modules;
  std::vector<int> layers_to_transform;
};

namespace peft_lora_detail {

[[noreturn]] inline void Reject(const std::string& reason) {
  throw std::invalid_argument("peft lora: " + reason);
}

inline float Bf16ToF32(uint16_t bits) {
  const uint32_t u = static_cast<uint32_t>(bits) << 16;
  float out = 0.f;
  std::memcpy(&out, &u, sizeof(out));
  return out;
}

inline void ValidatePathSyntax(std::string_view path) {
  if (path.empty() || path.size() > kPeftLoraMaxPathBytes) Reject("path must be 1 to 4096 bytes");
  for (char c : path) {
    const unsigned char uc = static_cast<unsigned char>(c);
    if (uc < 0x20 || uc == 0x7f) Reject("path contains control characters");
  }
  for (size_t pos = 0; pos <= path.size();) {
    const size_t slash = path.find('/', pos);
    const std::string_view comp =
        (slash == std::string_view::npos) ? path.substr(pos) : path.substr(pos, slash - pos);
    if (comp == "..") Reject("path must not contain '..' traversal components");
    if (slash == std::string_view::npos) break;
    pos = slash + 1;
  }
}

struct ScopedFd {
  int fd = -1;
  explicit ScopedFd(int f = -1) : fd(f) {}
  ~ScopedFd() { if (fd >= 0) ::close(fd); }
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

// Opens a regular file with O_NONBLOCK | O_CLOEXEC (following HF snapshot symlinks), checks fstat S_ISREG,
// enforces strict byte limits, handles EINTR, and rejects files that shrink or grow after fstat.
inline std::vector<uint8_t> ReadRegularFileAt(int dir_fd, const char* name, size_t min_bytes, size_t max_bytes) {
  ScopedFd file_fd(::openat(dir_fd, name, O_RDONLY | O_CLOEXEC | O_NONBLOCK));
  if (file_fd.fd < 0) {
    if (errno == ENOENT) Reject(std::string("missing required file ") + name);
    Reject(std::string("cannot open ") + name + ": " + std::strerror(errno));
  }
  struct stat st_buf {};
  if (::fstat(file_fd.fd, &st_buf) != 0) Reject(std::string("cannot stat ") + name + ": " + std::strerror(errno));
  if (!S_ISREG(st_buf.st_mode)) Reject(std::string(name) + " must be a regular file");
  if (st_buf.st_size < 0 || static_cast<uint64_t>(st_buf.st_size) < min_bytes ||
      static_cast<uint64_t>(st_buf.st_size) > max_bytes) {
    Reject(std::string(name) + " size is out of supported range");
  }
  const size_t total = static_cast<size_t>(st_buf.st_size);
  std::vector<uint8_t> buf(total);
  for (size_t off = 0; off < total;) {
    const ssize_t n = ::read(file_fd.fd, buf.data() + off, total - off);
    if (n < 0) {
      if (errno == EINTR) continue;
      Reject(std::string("cannot read ") + name + ": " + std::strerror(errno));
    }
    if (n == 0) Reject(std::string("unexpected EOF reading ") + name);
    off += static_cast<size_t>(n);
  }
  uint8_t extra = 0;
  for (;;) {
    const ssize_t n = ::read(file_fd.fd, &extra, 1);
    if (n < 0 && errno == EINTR) continue;
    if (n < 0) Reject(std::string("cannot verify EOF for ") + name + ": " + std::strerror(errno));
    if (n > 0) Reject(std::string(name) + " grew during read");
    break;
  }
  return buf;
}

// The adapter files are in DIR, or in DIR/peft when DIR itself holds neither file.
struct AdapterDir {
  ScopedFd root, peft;
  int Fd() const { return peft.fd >= 0 ? peft.fd : root.fd; }
};

inline AdapterDir OpenAdapterDir(const std::string& dir_path) {
  ValidatePathSyntax(dir_path);
  AdapterDir dir;
  dir.root = ScopedFd(::open(dir_path.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NONBLOCK));
  if (dir.root.fd < 0) {
    const int err = errno;
    if (err == ENOTDIR) Reject("adapter path must be a directory");
    if (err == ENOENT) Reject("adapter directory does not exist");
    Reject(std::string("cannot open adapter directory: ") + std::strerror(err));
  }

  struct stat st_cfg {}, st_wt {};
  const bool root_has_cfg = (::fstatat(dir.root.fd, "adapter_config.json", &st_cfg, AT_SYMLINK_NOFOLLOW) == 0);
  const bool root_has_wt = (::fstatat(dir.root.fd, "adapter_model.safetensors", &st_wt, AT_SYMLINK_NOFOLLOW) == 0);

  if (!root_has_cfg && !root_has_wt) {
    struct stat st_peft {};
    if (::fstatat(dir.root.fd, "peft", &st_peft, 0) == 0 && S_ISDIR(st_peft.st_mode)) {
      dir.peft = ScopedFd(::openat(dir.root.fd, "peft", O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NONBLOCK));
      if (dir.peft.fd < 0)
        Reject(std::string("cannot open peft subdirectory: ") + std::strerror(errno));
    }
  }
  return dir;
}

inline bool ParseBoolOrNull(st::Scanner& sc, std::string_view text, const char* field, bool default_val) {
  sc.Ws();
  const size_t start = sc.pos();
  sc.Skip();
  const std::string_view tok = text.substr(start, sc.pos() - start);
  if (tok == "null") return default_val;
  if (tok == "true") return true;
  if (tok == "false") return false;
  Reject(std::string("adapter_config.json field '") + field + "' must be boolean or null");
}

inline bool IsEmptyDelimOrNull(st::Scanner& sc, std::string_view text, char open_c, char close_c, const char* field) {
  sc.Ws();
  if (sc.Peek('n')) {
    const size_t start = sc.pos();
    sc.Skip();
    if (text.substr(start, sc.pos() - start) == "null") return true;
    Reject(std::string("adapter_config.json invalid literal for '") + field + "'");
  }
  if (sc.Peek(open_c)) {
    sc.Expect(open_c);
    if (sc.Peek(close_c)) {
      sc.Expect(close_c);
      return true;
    }
    return false;
  }
  Reject(std::string("adapter_config.json field '") + field + "' has unsupported type");
}

inline std::vector<std::string> ParseTargetModules(st::Scanner& sc) {
  std::vector<std::string> out;
  sc.Ws();
  if (sc.Peek('[')) {
    sc.Expect('[');
    while (!sc.Peek(']')) {
      if (out.size() >= 1024) Reject("adapter_config.json target_modules exceeds 1024 entries");
      const std::string item = sc.Str(kPeftLoraMaxPathBytes);
      if (item.empty()) Reject("adapter_config.json target_modules entries must be non-empty");
      out.push_back(item);
      sc.Separator(']');
    }
    sc.Expect(']');
  } else if (sc.Peek('"')) {
    const std::string item = sc.Str(kPeftLoraMaxPathBytes);
    if (item.empty()) Reject("adapter_config.json target_modules must be non-empty");
    out.push_back(item);
  } else {
    Reject("adapter_config.json target_modules must be a string or string array");
  }
  if (out.empty()) Reject("adapter_config.json target_modules must not be empty");
  return out;
}

inline std::vector<int> ParseLayersToTransform(st::Scanner& sc, std::string_view text) {
  std::vector<int> out;
  sc.Ws();
  if (sc.Peek('n')) {
    const size_t start = sc.pos();
    sc.Skip();
    if (text.substr(start, sc.pos() - start) != "null")
      Reject("adapter_config.json invalid literal for 'layers_to_transform'");
    return out;
  }
  auto check_layer = [](int64_t v) -> int {
    if (v < 0 || v > std::numeric_limits<int>::max())
      Reject("adapter_config.json layers_to_transform entries must be non-negative integers");
    return static_cast<int>(v);
  };
  if (sc.Peek('[')) {
    for (int64_t v : sc.IntArray(kPeftLoraMaxLayers)) out.push_back(check_layer(v));
    if (out.empty()) Reject("adapter_config.json layers_to_transform array cannot be empty");
  } else {
    out.push_back(check_layer(sc.Int()));
  }
  std::sort(out.begin(), out.end());
  out.erase(std::unique(out.begin(), out.end()), out.end());
  return out;
}

struct ConfigParseState {
  PeftLoraConfig cfg;
  bool seen_peft_type = false;
  bool seen_target_modules = false;
  bool seen_r = false;
  bool seen_alpha = false;
};

inline void ParseUnsupportedConfigField(st::Scanner& sc, std::string_view text, const std::string& key) {
  if (key == "bias") {
    sc.Ws();
    if (sc.Peek('"')) {
      const std::string b = sc.Str(64);
      if (b != "none") Reject("unsupported LoRA bias '" + b + "'; only bias=\"none\" is supported");
      return;
    }
    const size_t start = sc.pos();
    sc.Skip();
    if (text.substr(start, sc.pos() - start) != "null") Reject("adapter_config.json bias must be \"none\" or null");
  } else if (key == "fan_in_fan_out" || key == "use_dora" || key == "dora" || key == "use_qalora" ||
             key == "lora_bias" || key == "use_alora") {
    if (ParseBoolOrNull(sc, text, key.c_str(), false)) {
      if (key == "use_dora" || key == "dora") Reject("DoRA (" + key + ") is not supported");
      if (key == "use_qalora") Reject("QALoRA (use_qalora=true) is not supported");
      Reject(key + "=true is not supported");
    }
  } else if (key == "loftq_config" || key == "eva_config" || key == "corda_config" || key == "megatron_config" ||
             key == "arrow_config" || key == "bdlora_config" || key == "rank_pattern" || key == "alpha_pattern") {
    if (!IsEmptyDelimOrNull(sc, text, '{', '}', key.c_str())) Reject("non-empty " + key + " is not supported");
  } else if (key == "modules_to_save" || key == "target_parameters" || key == "layer_replication" ||
             key == "alora_invocation_tokens") {
    if (!IsEmptyDelimOrNull(sc, text, '[', ']', key.c_str())) Reject("non-empty " + key + " is not supported");
  } else if (key == "trainable_token_indices") {
    sc.Ws();
    const bool ok = sc.Peek('{') ? IsEmptyDelimOrNull(sc, text, '{', '}', "trainable_token_indices")
                                 : IsEmptyDelimOrNull(sc, text, '[', ']', "trainable_token_indices");
    if (!ok) Reject("trainable_token_indices is not supported");
  } else {
    sc.Skip();
  }
}

inline void ParseConfigField(st::Scanner& sc, std::string_view text, const std::string& key, ConfigParseState& st_cfg) {
  if (key == "peft_type") {
    st_cfg.cfg.peft_type = sc.Str(64);
    st_cfg.seen_peft_type = true;
  } else if (key == "base_model_name_or_path") {
    sc.Ws();
    if (sc.Peek('"')) st_cfg.cfg.base_model_name_or_path = sc.Str(kPeftLoraMaxPathBytes);
    else sc.Skip();
  } else if (key == "target_modules") {
    st_cfg.cfg.target_modules = ParseTargetModules(sc);
    st_cfg.seen_target_modules = true;
  } else if (key == "r") {
    const int64_t r = sc.Int();
    if (r < 1 || r > kPeftLoraMaxRank)
      Reject("adapter_config.json rank r must be an integer in [1, " + std::to_string(kPeftLoraMaxRank) + "]");
    st_cfg.cfg.r = static_cast<int>(r);
    st_cfg.seen_r = true;
  } else if (key == "lora_alpha") {
    const double alpha = sc.Real();
    if (!std::isfinite(alpha) || alpha <= 0.0) Reject("adapter_config.json lora_alpha must be finite and positive");
    st_cfg.cfg.lora_alpha = alpha;
    st_cfg.seen_alpha = true;
  } else if (key == "use_rslora") {
    st_cfg.cfg.use_rslora = ParseBoolOrNull(sc, text, "use_rslora", false);
  } else if (key == "layers_to_transform") {
    st_cfg.cfg.layers_to_transform = ParseLayersToTransform(sc, text);
  } else {
    ParseUnsupportedConfigField(sc, text, key);
  }
}

inline bool StripPrefix(std::string_view& sv, std::string_view prefix) {
  if (sv.size() < prefix.size() || sv.substr(0, prefix.size()) != prefix) return false;
  sv.remove_prefix(prefix.size());
  return true;
}

inline bool StripSuffix(std::string_view& sv, std::string_view suffix) {
  if (sv.size() < suffix.size() || sv.substr(sv.size() - suffix.size()) != suffix) return false;
  sv.remove_suffix(suffix.size());
  return true;
}

inline bool ParseLayerNumber(std::string_view digits, int& out_layer) {
  if (digits.empty() || digits.size() > 6 || (digits.size() > 1 && digits[0] == '0')) return false;
  int value = 0;
  for (char c : digits) {
    if (c < '0' || c > '9') return false;
    value = value * 10 + (c - '0');
  }
  out_layer = value;
  return true;
}

struct StEntry {
  std::string dtype;
  std::vector<int64_t> shape;
  uint64_t off0 = 0;
  uint64_t off1 = 0;
};

inline StEntry ParseStEntry(st::Scanner& sc, const std::string& name, uint64_t payload_bytes) {
  StEntry e;
  unsigned fields = 0;
  sc.Expect('{');
  while (!sc.Peek('}')) {
    const std::string key = sc.Str(64);
    sc.Expect(':');
    if (key == "dtype") {
      if (fields & 1u) Reject("duplicate dtype for '" + name + "'");
      e.dtype = sc.Str(32);
      fields |= 1u;
    } else if (key == "shape") {
      if (fields & 2u) Reject("duplicate shape for '" + name + "'");
      e.shape = sc.IntArray(32);
      fields |= 2u;
    } else if (key == "data_offsets") {
      if (fields & 4u) Reject("duplicate data_offsets for '" + name + "'");
      const auto offs = sc.IntArray(4);
      if (offs.size() != 2 || offs[0] < 0 || offs[1] < offs[0] || static_cast<uint64_t>(offs[1]) > payload_bytes)
        Reject("invalid data_offsets for tensor '" + name + "'");
      e.off0 = static_cast<uint64_t>(offs[0]);
      e.off1 = static_cast<uint64_t>(offs[1]);
      fields |= 4u;
    } else {
      sc.Skip();
    }
    sc.Separator('}');
  }
  sc.Expect('}');
  if (fields != 7u) Reject("incomplete metadata for tensor '" + name + "'");
  return e;
}

inline std::map<std::string, StEntry> ParseSafetensorsHeader(std::string_view header, uint64_t payload_bytes) {
  std::map<std::string, StEntry> entries;
  bool seen_metadata = false;
  try {
    st::Scanner sc(header, "adapter_model.safetensors", true);
    sc.Expect('{');
    while (!sc.Peek('}')) {
      const std::string name = sc.Str(kPeftLoraMaxPathBytes);
      sc.Expect(':');
      if (name == "__metadata__") {
        if (seen_metadata) Reject("duplicate __metadata__ in adapter_model.safetensors");
        seen_metadata = true;
        sc.Skip();
      } else {
        if (entries.count(name)) Reject("duplicate tensor '" + name + "' in adapter_model.safetensors");
        entries.emplace(name, ParseStEntry(sc, name, payload_bytes));
      }
      sc.Separator('}');
    }
    sc.Expect('}');
    sc.Finish();
  } catch (const std::invalid_argument&) {
    throw;
  } catch (const std::exception& e) {
    Reject(std::string("malformed safetensors header: ") + e.what());
  }

  std::vector<std::pair<uint64_t, uint64_t>> spans;
  spans.reserve(entries.size());
  for (const auto& [name, e] : entries) spans.emplace_back(e.off0, e.off1);
  std::sort(spans.begin(), spans.end());
  for (size_t i = 1; i < spans.size(); ++i) {
    if (spans[i].first < spans[i - 1].second) Reject("overlapping data_offsets in adapter_model.safetensors");
  }
  return entries;
}

inline uint64_t ValidateTensorMeta(const StEntry& e, const std::string& name, int64_t d0, int64_t d1) {
  if (e.shape.size() != 2 || e.shape[0] != d0 || e.shape[1] != d1) {
    Reject("shape mismatch for '" + name + "': expected [" + std::to_string(d0) + ", " + std::to_string(d1) + "]");
  }
  const uint64_t elem_bytes = (e.dtype == "BF16" || e.dtype == "F16") ? 2 : (e.dtype == "F32" ? 4 : 0);
  if (elem_bytes == 0)
    Reject("unsupported dtype '" + e.dtype + "' for tensor '" + name + "' (expected BF16, F16, or F32)");
  const uint64_t nelem = static_cast<uint64_t>(d0) * static_cast<uint64_t>(d1);
  if (nelem > std::numeric_limits<uint64_t>::max() / elem_bytes || (e.off1 - e.off0) != nelem * elem_bytes)
    Reject("byte length mismatch for '" + name + "'");
  return nelem;
}

// Validates finiteness of EVERY element before sparse-skip and returns true iff all elements are exact IEEE-754 zero.
inline bool ScanFiniteAndCheckZero(const uint8_t* ptr, uint64_t nelem, std::string_view dtype,
                                   const std::string& name) {
  bool all_zero = true;
  if (dtype == "BF16" || dtype == "F16") {
    const uint16_t exp_mask = (dtype == "BF16") ? 0x7F80u : 0x7C00u;
    for (uint64_t i = 0; i < nelem; ++i) {
      uint16_t raw = 0;
      std::memcpy(&raw, ptr + i * 2, 2);
      if ((raw & exp_mask) == exp_mask) Reject("non-finite weight in '" + name + "'");
      if ((raw & 0x7FFFu) != 0u) all_zero = false;
    }
  } else {
    for (uint64_t i = 0; i < nelem; ++i) {
      uint32_t raw = 0;
      std::memcpy(&raw, ptr + i * 4, 4);
      if ((raw & 0x7F800000u) == 0x7F800000u) Reject("non-finite weight in '" + name + "'");
      if ((raw & 0x7FFFFFFFu) != 0u) all_zero = false;
    }
  }
  return all_zero;
}

struct SafetensorsHeader {
  std::string json;
  uint64_t payload_bytes = 0;
};

// Checks the 8-byte length prefix. `size` is the size of the whole file.
inline uint64_t CheckedHeaderLength(const uint8_t* prefix, uint64_t size) {
  uint64_t header_len = 0;
  std::memcpy(&header_len, prefix, 8);
  if (header_len == 0 || header_len > kPeftLoraMaxHeaderBytes || header_len > size - 8)
    Reject("invalid safetensors header length");
  return header_len;
}

// Reads only the header. The payload size comes from fstat, so the caller can check every offset without reading weights.
inline SafetensorsHeader ReadSafetensorsHeaderAt(int dir_fd, const char* name) {
  ScopedFd file_fd(::openat(dir_fd, name, O_RDONLY | O_CLOEXEC | O_NONBLOCK));
  if (file_fd.fd < 0) {
    if (errno == ENOENT) Reject(std::string("missing required file ") + name);
    Reject(std::string("cannot open ") + name + ": " + std::strerror(errno));
  }
  struct stat st_buf {};
  if (::fstat(file_fd.fd, &st_buf) != 0) Reject(std::string("cannot stat ") + name + ": " + std::strerror(errno));
  if (!S_ISREG(st_buf.st_mode)) Reject(std::string(name) + " must be a regular file");
  if (st_buf.st_size < 8 || static_cast<uint64_t>(st_buf.st_size) > kPeftLoraMaxWeightsBytes)
    Reject(std::string(name) + " size is out of supported range");
  const uint64_t size = static_cast<uint64_t>(st_buf.st_size);
  auto read_at = [&](void* dst, size_t bytes, off_t at) {
    for (size_t off = 0; off < bytes;) {
      const ssize_t n = ::pread(file_fd.fd, static_cast<uint8_t*>(dst) + off, bytes - off, at + static_cast<off_t>(off));
      if (n < 0 && errno == EINTR) continue;
      if (n < 0) Reject(std::string("cannot read ") + name + ": " + std::strerror(errno));
      if (n == 0) Reject(std::string("unexpected EOF reading ") + name);
      off += static_cast<size_t>(n);
    }
  };
  uint8_t prefix[8] = {};
  read_at(prefix, sizeof(prefix), 0);
  SafetensorsHeader out;
  out.json.resize(static_cast<size_t>(CheckedHeaderLength(prefix, size)));
  read_at(out.json.data(), out.json.size(), 8);
  out.payload_bytes = size - 8 - out.json.size();
  return out;
}

inline void HashU32(Sha256& h, uint32_t v) {
  const uint8_t b[4] = {uint8_t(v), uint8_t(v >> 8), uint8_t(v >> 16), uint8_t(v >> 24)};
  h.Update(b, 4);
}

inline void HashU64(Sha256& h, uint64_t v) {
  uint8_t b[8];
  for (int i = 0; i < 8; ++i) b[i] = uint8_t(v >> (8 * i));
  h.Update(b, 8);
}

inline void HashString(Sha256& h, std::string_view s) {
  HashU64(h, static_cast<uint64_t>(s.size()));
  if (!s.empty()) h.Update(reinterpret_cast<const uint8_t*>(s.data()), s.size());
}

}  // namespace peft_lora_detail

// Parses and validates PEFT adapter_config.json strictly (fail closed). `hook(scanner, text, key)` sees every key first
// and returns true after it consumed the value, so a target can support a key that the shared parser rejects.
template <class Hook>
inline PeftLoraConfig ParsePeftLoraConfigWith(std::string_view json_text, Hook&& hook) {
  if (json_text.empty() || json_text.size() > kPeftLoraMaxConfigBytes)
    peft_lora_detail::Reject("adapter_config.json is empty or exceeds size limit");

  peft_lora_detail::ConfigParseState state;
  std::set<std::string> keys;
  try {
    st::Scanner sc(json_text, "adapter_config.json", true);
    sc.Expect('{');
    while (!sc.Peek('}')) {
      const std::string key = sc.Str(128);
      if (!keys.insert(key).second)
        peft_lora_detail::Reject("duplicate key '" + key + "' in adapter_config.json");
      sc.Expect(':');
      if (!hook(sc, json_text, key)) peft_lora_detail::ParseConfigField(sc, json_text, key, state);
      sc.Separator('}');
    }
    sc.Expect('}');
    sc.Finish();
  } catch (const std::invalid_argument&) {
    throw;
  } catch (const std::exception& e) {
    peft_lora_detail::Reject(std::string("malformed adapter_config.json: ") + e.what());
  }

  if (!state.seen_peft_type || state.cfg.peft_type != "LORA")
    peft_lora_detail::Reject("unsupported peft_type (expected \"LORA\")");
  if (!state.seen_target_modules || state.cfg.target_modules.empty())
    peft_lora_detail::Reject("adapter_config.json is missing required non-empty 'target_modules'");
  if (!state.seen_r) peft_lora_detail::Reject("adapter_config.json is missing required field 'r'");
  if (!state.seen_alpha) peft_lora_detail::Reject("adapter_config.json is missing required field 'lora_alpha'");

  const double scale = state.cfg.use_rslora ? (state.cfg.lora_alpha / std::sqrt(static_cast<double>(state.cfg.r)))
                                            : (state.cfg.lora_alpha / static_cast<double>(state.cfg.r));
  if (!std::isfinite(scale) || scale <= 0.0 || scale > static_cast<double>(std::numeric_limits<float>::max()))
    peft_lora_detail::Reject("computed LoRA scale is not finite or out of range");
  state.cfg.scale = static_cast<float>(scale);
  if (!std::isfinite(state.cfg.scale) || state.cfg.scale <= 0.f)
    peft_lora_detail::Reject("computed LoRA scale underflows float32");
  return state.cfg;
}

inline PeftLoraConfig ParsePeftLoraConfig(std::string_view json_text) {
  return ParsePeftLoraConfigWith(json_text, [](st::Scanner&, std::string_view, const std::string&) { return false; });
}

}  // namespace crucible
