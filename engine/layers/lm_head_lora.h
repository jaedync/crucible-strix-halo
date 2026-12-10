// Startup lm_head-only PEFT LoRA adapter loader, fail-closed validator, and CPU reference.
// Supports PEFT LORA adapters targeting lm_head exclusively (e.g. LPFchan/Qwen3.8-Flash-Next-Multilingual-Fix-LoRA):
//   adapter_config.json + adapter_model.safetensors (at DIR or DIR/peft)
//   tensors: {base_model.model.,}lm_head.lora_{A,B}{.default,}.weight  ([r, H] and [V, r], BF16/F16/F32)
//   math: logits[t, v] += (scale * (x[t] @ A^T)) @ B^T, scale = use_rslora ? alpha / sqrt(r) : alpha / r.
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
#include <vector>

#include "../exl3/safetensors.h"
#include "../runtime/sha256.h"

namespace crucible {

inline constexpr int kLmHeadLoraMaxRank = 256;
inline constexpr size_t kLmHeadLoraMaxPathBytes = 4096;
inline constexpr size_t kLmHeadLoraMaxConfigBytes = size_t(1) << 20;     // 1 MiB
inline constexpr size_t kLmHeadLoraMaxWeightsBytes = size_t(512) << 20;  // 512 MiB

struct LmHeadLoraConfig {
  int r = 0;
  double lora_alpha = 0.0;
  bool use_rslora = false;
  float scale = 0.0f;
  std::string peft_type;
  std::string base_model_name_or_path;
};

struct LmHeadLoraHost {
  LmHeadLoraConfig cfg;
  int hidden = 0;
  int vocab = 0;
  std::string dtype;
  std::string sha256;
  std::vector<float> a;           // [r, hidden] FP32 row-major
  bool b_is_bf16 = false;
  std::vector<uint16_t> b_bf16_t; // [r, vocab] BF16 transposed for coalesced GPU loads
  std::vector<float> b_f32_t;     // [r, vocab] FP32 transposed for coalesced GPU loads

  bool Valid() const {
    return cfg.r > 0 && hidden > 0 && vocab > 0 && !a.empty() &&
           (b_is_bf16 ? !b_bf16_t.empty() : !b_f32_t.empty());
  }
};

namespace lm_head_lora_detail {

[[noreturn]] inline void Reject(const std::string& reason) {
  throw std::invalid_argument("lm_head lora: " + reason);
}

inline float Bf16ToF32(uint16_t bits) {
  const uint32_t u = static_cast<uint32_t>(bits) << 16;
  float out = 0.f;
  std::memcpy(&out, &u, sizeof(out));
  return out;
}

inline float F16ToF32(uint16_t bits) {
  const uint32_t sign = (static_cast<uint32_t>(bits) & 0x8000u) << 16;
  const uint32_t exp = (static_cast<uint32_t>(bits) >> 10) & 0x1Fu;
  const uint32_t mant = static_cast<uint32_t>(bits) & 0x3FFu;
  uint32_t out_bits = 0;
  if (exp == 0) {
    if (mant == 0) {
      out_bits = sign;
    } else {
      // Normalize subnormal FP16 into FP32.
      uint32_t m = mant;
      int e = -14;
      while ((m & 0x400u) == 0) {
        m <<= 1;
        --e;
      }
      m &= 0x3FFu;
      out_bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
    }
  } else if (exp == 0x1Fu) {
    out_bits = sign | 0x7F800000u | (mant << 13);
  } else {
    out_bits = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  float out = 0.f;
  std::memcpy(&out, &out_bits, sizeof(out));
  return out;
}

inline bool HasDotDotComponent(std::string_view path) {
  size_t pos = 0;
  while (pos <= path.size()) {
    const size_t slash = path.find('/', pos);
    const std::string_view comp =
        (slash == std::string_view::npos) ? path.substr(pos) : path.substr(pos, slash - pos);
    if (comp == "..") return true;
    if (slash == std::string_view::npos) break;
    pos = slash + 1;
  }
  return false;
}

inline void ValidatePathSyntax(std::string_view path) {
  if (path.empty() || path.size() > kLmHeadLoraMaxPathBytes)
    Reject("path must be 1 to 4096 bytes");
  for (char c : path) {
    const unsigned char uc = static_cast<unsigned char>(c);
    if (uc < 0x20 || uc == 0x7f) Reject("path contains control characters");
  }
  if (HasDotDotComponent(path)) Reject("path must not contain '..' traversal components");
}

struct ScopedFd {
  int fd = -1;
  explicit ScopedFd(int f = -1) : fd(f) {}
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

inline std::vector<uint8_t> ReadRegularFileAt(int dir_fd, const char* name, size_t min_bytes, size_t max_bytes) {
  ScopedFd file_fd(::openat(dir_fd, name, O_RDONLY | O_NOFOLLOW | O_CLOEXEC | O_NONBLOCK));
  if (file_fd.fd < 0) {
    if (errno == ELOOP) Reject(std::string(name) + " must not be a symlink");
    if (errno == ENOENT) Reject(std::string("missing required file ") + name);
    Reject(std::string("cannot open ") + name + ": " + std::strerror(errno));
  }
  struct stat st_buf {};
  if (::fstat(file_fd.fd, &st_buf) != 0)
    Reject(std::string("cannot stat ") + name + ": " + std::strerror(errno));
  if (!S_ISREG(st_buf.st_mode)) Reject(std::string(name) + " must be a regular file");
  if (st_buf.st_size < 0 || static_cast<uint64_t>(st_buf.st_size) < min_bytes ||
      static_cast<uint64_t>(st_buf.st_size) > max_bytes) {
    Reject(std::string(name) + " size is out of supported range");
  }
  const size_t total = static_cast<size_t>(st_buf.st_size);
  std::vector<uint8_t> buf(total);
  size_t off = 0;
  while (off < total) {
    const ssize_t n = ::read(file_fd.fd, buf.data() + off, total - off);
    if (n < 0) {
      if (errno == EINTR) continue;
      Reject(std::string("cannot read ") + name + ": " + std::strerror(errno));
    }
    if (n == 0) Reject(std::string("unexpected EOF reading ") + name);
    off += static_cast<size_t>(n);
  }
  return buf;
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

inline bool IsEmptyObjectOrNull(st::Scanner& sc, std::string_view text, const char* field) {
  sc.Ws();
  if (sc.Peek('n')) {
    const size_t start = sc.pos();
    sc.Skip();
    if (text.substr(start, sc.pos() - start) == "null") return true;
    Reject(std::string("adapter_config.json invalid literal for '") + field + "'");
  }
  if (sc.Peek('{')) {
    sc.Expect('{');
    const bool empty = sc.Peek('}');
    if (empty) {
      sc.Expect('}');
      return true;
    }
    return false;
  }
  Reject(std::string("adapter_config.json field '") + field + "' must be an empty object or null");
}

inline bool IsEmptyArrayOrNull(st::Scanner& sc, std::string_view text, const char* field) {
  sc.Ws();
  if (sc.Peek('n')) {
    const size_t start = sc.pos();
    sc.Skip();
    if (text.substr(start, sc.pos() - start) == "null") return true;
    Reject(std::string("adapter_config.json invalid literal for '") + field + "'");
  }
  if (sc.Peek('[')) {
    sc.Expect('[');
    const bool empty = sc.Peek(']');
    if (empty) {
      sc.Expect(']');
      return true;
    }
    return false;
  }
  Reject(std::string("adapter_config.json field '") + field + "' must be an empty array or null");
}

inline bool IsLoraATensorName(std::string_view name) {
  return name == "base_model.model.lm_head.lora_A.weight" ||
         name == "base_model.model.lm_head.lora_A.default.weight" ||
         name == "lm_head.lora_A.weight" ||
         name == "lm_head.lora_A.default.weight";
}

inline bool IsLoraBTensorName(std::string_view name) {
  return name == "base_model.model.lm_head.lora_B.weight" ||
         name == "base_model.model.lm_head.lora_B.default.weight" ||
         name == "lm_head.lora_B.weight" ||
         name == "lm_head.lora_B.default.weight";
}

}  // namespace lm_head_lora_detail

// Parses and validates PEFT adapter_config.json strictly (fail closed).
inline LmHeadLoraConfig ParseLmHeadLoraConfig(std::string_view json_text) {
  if (json_text.empty() || json_text.size() > kLmHeadLoraMaxConfigBytes)
    lm_head_lora_detail::Reject("adapter_config.json is empty or exceeds size limit");

  LmHeadLoraConfig cfg;
  bool seen_peft_type = false;
  bool seen_target_modules = false;
  bool seen_r = false;
  bool seen_alpha = false;
  std::vector<std::string> targets;
  std::set<std::string> keys;

  try {
    st::Scanner sc(json_text, "adapter_config.json", true);
    sc.Expect('{');
    while (!sc.Peek('}')) {
      const std::string key = sc.Str();
      if (!keys.insert(key).second)
        lm_head_lora_detail::Reject("duplicate key '" + key + "' in adapter_config.json");
      sc.Expect(':');
      if (key == "peft_type") {
        cfg.peft_type = sc.Str();
        seen_peft_type = true;
      } else if (key == "base_model_name_or_path") {
        sc.Ws();
        if (sc.Peek('"')) cfg.base_model_name_or_path = sc.Str();
        else sc.Skip();
      } else if (key == "target_modules") {
        seen_target_modules = true;
        sc.Ws();
        if (sc.Peek('[')) {
          sc.Expect('[');
          while (!sc.Peek(']')) {
            targets.push_back(sc.Str());
            sc.Separator(']');
          }
          sc.Expect(']');
        } else if (sc.Peek('"')) {
          targets.push_back(sc.Str());
        } else {
          lm_head_lora_detail::Reject("adapter_config.json target_modules must be a string or string array");
        }
      } else if (key == "r") {
        const int64_t r = sc.Int();
        if (r < 1 || r > kLmHeadLoraMaxRank)
          lm_head_lora_detail::Reject("adapter_config.json rank r must be an integer in [1, " +
                                      std::to_string(kLmHeadLoraMaxRank) + "]");
        cfg.r = static_cast<int>(r);
        seen_r = true;
      } else if (key == "lora_alpha") {
        const double alpha = sc.Real();
        if (!std::isfinite(alpha) || alpha <= 0.0)
          lm_head_lora_detail::Reject("adapter_config.json lora_alpha must be finite and positive");
        cfg.lora_alpha = alpha;
        seen_alpha = true;
      } else if (key == "use_rslora") {
        cfg.use_rslora = lm_head_lora_detail::ParseBoolOrNull(sc, json_text, "use_rslora", false);
      } else if (key == "bias") {
        sc.Ws();
        if (sc.Peek('"')) {
          const std::string b = sc.Str();
          if (b != "none")
            lm_head_lora_detail::Reject("unsupported LoRA bias '" + b + "'; only bias=\"none\" is supported");
        } else {
          const size_t start = sc.pos();
          sc.Skip();
          if (json_text.substr(start, sc.pos() - start) != "null")
            lm_head_lora_detail::Reject("adapter_config.json bias must be \"none\" or null");
        }
      } else if (key == "fan_in_fan_out") {
        if (lm_head_lora_detail::ParseBoolOrNull(sc, json_text, "fan_in_fan_out", false))
          lm_head_lora_detail::Reject("fan_in_fan_out=true is not supported");
      } else if (key == "use_dora") {
        if (lm_head_lora_detail::ParseBoolOrNull(sc, json_text, "use_dora", false))
          lm_head_lora_detail::Reject("DoRA (use_dora=true) is not supported");
      } else if (key == "use_qalora") {
        if (lm_head_lora_detail::ParseBoolOrNull(sc, json_text, "use_qalora", false))
          lm_head_lora_detail::Reject("QALoRA (use_qalora=true) is not supported");
      } else if (key == "modules_to_save") {
        if (!lm_head_lora_detail::IsEmptyArrayOrNull(sc, json_text, "modules_to_save"))
          lm_head_lora_detail::Reject("modules_to_save is not supported");
      } else if (key == "rank_pattern") {
        if (!lm_head_lora_detail::IsEmptyObjectOrNull(sc, json_text, "rank_pattern"))
          lm_head_lora_detail::Reject("non-empty rank_pattern is not supported");
      } else if (key == "alpha_pattern") {
        if (!lm_head_lora_detail::IsEmptyObjectOrNull(sc, json_text, "alpha_pattern"))
          lm_head_lora_detail::Reject("non-empty alpha_pattern is not supported");
      } else if (key == "layers_to_transform") {
        if (!lm_head_lora_detail::IsEmptyArrayOrNull(sc, json_text, "layers_to_transform"))
          lm_head_lora_detail::Reject("layers_to_transform is not supported");
      } else if (key == "layers_pattern") {
        sc.Ws();
        if (sc.Peek('[')) {
          if (!lm_head_lora_detail::IsEmptyArrayOrNull(sc, json_text, "layers_pattern"))
            lm_head_lora_detail::Reject("layers_pattern is not supported");
        } else {
          const size_t start = sc.pos();
          sc.Skip();
          if (json_text.substr(start, sc.pos() - start) != "null")
            lm_head_lora_detail::Reject("layers_pattern is not supported");
        }
      } else {
        sc.Skip();
      }
      sc.Separator('}');
    }
    sc.Expect('}');
    sc.Finish();
  } catch (const std::invalid_argument&) {
    throw;
  } catch (const std::exception& e) {
    lm_head_lora_detail::Reject(std::string("malformed adapter_config.json: ") + e.what());
  }

  if (!seen_peft_type || cfg.peft_type != "LORA")
    lm_head_lora_detail::Reject("unsupported peft_type (expected \"LORA\")");
  if (!seen_target_modules || targets.size() != 1 || targets[0] != "lm_head")
    lm_head_lora_detail::Reject("only lm_head-only LoRA adapters (target_modules: [\"lm_head\"]) are supported");
  if (!seen_r) lm_head_lora_detail::Reject("adapter_config.json is missing required field 'r'");
  if (!seen_alpha) lm_head_lora_detail::Reject("adapter_config.json is missing required field 'lora_alpha'");

  const double scale = cfg.use_rslora ? (cfg.lora_alpha / std::sqrt(static_cast<double>(cfg.r)))
                                      : (cfg.lora_alpha / static_cast<double>(cfg.r));
  if (!std::isfinite(scale) || scale <= 0.0 || scale > static_cast<double>(std::numeric_limits<float>::max()))
    lm_head_lora_detail::Reject("computed LoRA scale is not finite or out of range");
  cfg.scale = static_cast<float>(scale);
  if (!std::isfinite(cfg.scale) || cfg.scale <= 0.f)
    lm_head_lora_detail::Reject("computed LoRA scale underflows float32");
  return cfg;
}

// Parses and validates adapter_model.safetensors bytes against cfg and expected model geometry.
inline LmHeadLoraHost ParseLmHeadLoraSafetensors(const uint8_t* bytes, size_t size, const LmHeadLoraConfig& cfg,
                                                 int expected_hidden, int expected_vocab) {
  if (!bytes || size < 8 || size > kLmHeadLoraMaxWeightsBytes)
    lm_head_lora_detail::Reject("adapter_model.safetensors size is out of range");
  if (expected_hidden <= 0 || expected_vocab <= 0)
    lm_head_lora_detail::Reject("expected hidden and vocab dimensions must be positive");
  if (cfg.r < 1 || cfg.r > kLmHeadLoraMaxRank || !std::isfinite(cfg.scale) || cfg.scale <= 0.f)
    lm_head_lora_detail::Reject("invalid LoRA config");

  uint64_t header_len = 0;
  std::memcpy(&header_len, bytes, 8);
  if (header_len == 0 || header_len > size - 8)
    lm_head_lora_detail::Reject("invalid safetensors header length");
  const std::string_view header(reinterpret_cast<const char*>(bytes + 8), static_cast<size_t>(header_len));
  const uint64_t data_base = 8ull + header_len;
  const uint64_t payload_bytes = static_cast<uint64_t>(size) - data_base;

  struct Entry {
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t off0 = 0;
    uint64_t off1 = 0;
  };
  std::map<std::string, Entry> entries;
  try {
    st::Scanner sc(header, "adapter_model.safetensors", true);
    sc.Expect('{');
    while (!sc.Peek('}')) {
      const std::string name = sc.Str();
      sc.Expect(':');
      if (name == "__metadata__") {
        sc.Skip();
        sc.Separator('}');
        continue;
      }
      if (entries.count(name))
        lm_head_lora_detail::Reject("duplicate tensor '" + name + "' in adapter_model.safetensors");
      Entry e;
      unsigned fields = 0;
      sc.Expect('{');
      while (!sc.Peek('}')) {
        const std::string key = sc.Str();
        sc.Expect(':');
        if (key == "dtype") {
          e.dtype = sc.Str();
          fields |= 1u;
        } else if (key == "shape") {
          e.shape = sc.IntArray();
          fields |= 2u;
        } else if (key == "data_offsets") {
          const auto offs = sc.IntArray();
          if (offs.size() != 2 || offs[0] < 0 || offs[1] < offs[0] ||
              static_cast<uint64_t>(offs[1]) > payload_bytes) {
            lm_head_lora_detail::Reject("invalid data_offsets for tensor '" + name + "'");
          }
          e.off0 = static_cast<uint64_t>(offs[0]);
          e.off1 = static_cast<uint64_t>(offs[1]);
          fields |= 4u;
        } else {
          sc.Skip();
        }
        sc.Separator('}');
      }
      sc.Expect('}');
      if (fields != 7u) lm_head_lora_detail::Reject("incomplete metadata for tensor '" + name + "'");
      entries.emplace(name, std::move(e));
      sc.Separator('}');
    }
    sc.Expect('}');
    sc.Finish();
  } catch (const std::invalid_argument&) {
    throw;
  } catch (const std::exception& e) {
    lm_head_lora_detail::Reject(std::string("malformed safetensors header: ") + e.what());
  }

  const Entry* entry_a = nullptr;
  const Entry* entry_b = nullptr;
  std::string name_a, name_b;
  for (const auto& [name, entry] : entries) {
    if (lm_head_lora_detail::IsLoraATensorName(name)) {
      if (entry_a) lm_head_lora_detail::Reject("multiple lm_head lora_A tensors in adapter_model.safetensors");
      entry_a = &entry;
      name_a = name;
    } else if (lm_head_lora_detail::IsLoraBTensorName(name)) {
      if (entry_b) lm_head_lora_detail::Reject("multiple lm_head lora_B tensors in adapter_model.safetensors");
      entry_b = &entry;
      name_b = name;
    } else {
      lm_head_lora_detail::Reject("unsupported tensor '" + name + "'; only lm_head lora_A/lora_B weights are supported");
    }
  }
  if (!entry_a || !entry_b)
    lm_head_lora_detail::Reject("adapter_model.safetensors must contain both lm_head lora_A and lora_B weights");

  auto check_shape = [](const Entry& e, const std::string& name, int64_t d0, int64_t d1) {
    if (e.shape.size() != 2 || e.shape[0] != d0 || e.shape[1] != d1) {
      lm_head_lora_detail::Reject("shape mismatch for '" + name + "': expected [" + std::to_string(d0) + ", " +
                                  std::to_string(d1) + "]");
    }
  };
  check_shape(*entry_a, name_a, cfg.r, expected_hidden);
  check_shape(*entry_b, name_b, expected_vocab, cfg.r);

  auto elem_bytes = [](const std::string& dtype, const std::string& name) -> uint64_t {
    if (dtype == "BF16" || dtype == "F16") return 2;
    if (dtype == "F32") return 4;
    lm_head_lora_detail::Reject("unsupported dtype '" + dtype + "' for tensor '" + name + "' (expected BF16, F16, or F32)");
  };

  const uint64_t nelem_a = static_cast<uint64_t>(cfg.r) * static_cast<uint64_t>(expected_hidden);
  const uint64_t nelem_b = static_cast<uint64_t>(expected_vocab) * static_cast<uint64_t>(cfg.r);
  const uint64_t bytes_a = elem_bytes(entry_a->dtype, name_a);
  const uint64_t bytes_b = elem_bytes(entry_b->dtype, name_b);
  if (entry_a->off1 - entry_a->off0 != nelem_a * bytes_a)
    lm_head_lora_detail::Reject("byte length mismatch for '" + name_a + "'");
  if (entry_b->off1 - entry_b->off0 != nelem_b * bytes_b)
    lm_head_lora_detail::Reject("byte length mismatch for '" + name_b + "'");

  LmHeadLoraHost out;
  out.cfg = cfg;
  out.hidden = expected_hidden;
  out.vocab = expected_vocab;
  out.dtype = (entry_a->dtype == entry_b->dtype) ? entry_a->dtype : (entry_a->dtype + "/" + entry_b->dtype);

  // Decode A into FP32 [r, H] and reject non-finite entries.
  out.a.resize(static_cast<size_t>(nelem_a));
  const uint8_t* ptr_a = bytes + data_base + entry_a->off0;
  if (entry_a->dtype == "F32") {
    for (uint64_t i = 0; i < nelem_a; ++i) {
      float v = 0.f;
      std::memcpy(&v, ptr_a + i * 4, 4);
      if (!std::isfinite(v)) lm_head_lora_detail::Reject("non-finite weight in '" + name_a + "'");
      out.a[static_cast<size_t>(i)] = v;
    }
  } else if (entry_a->dtype == "BF16") {
    for (uint64_t i = 0; i < nelem_a; ++i) {
      uint16_t raw = 0;
      std::memcpy(&raw, ptr_a + i * 2, 2);
      const float v = lm_head_lora_detail::Bf16ToF32(raw);
      if (!std::isfinite(v)) lm_head_lora_detail::Reject("non-finite weight in '" + name_a + "'");
      out.a[static_cast<size_t>(i)] = v;
    }
  } else {
    for (uint64_t i = 0; i < nelem_a; ++i) {
      uint16_t raw = 0;
      std::memcpy(&raw, ptr_a + i * 2, 2);
      const float v = lm_head_lora_detail::F16ToF32(raw);
      if (!std::isfinite(v)) lm_head_lora_detail::Reject("non-finite weight in '" + name_a + "'");
      out.a[static_cast<size_t>(i)] = v;
    }
  }

  // Transpose B [V, r] -> B_T [r, V] for 100% coalesced wave32 loads on GPU.
  // Keep BF16 storage for BF16 adapters (lossless, half DRAM traffic) and FP32 for F16/F32 adapters.
  const uint8_t* ptr_b = bytes + data_base + entry_b->off0;
  const int R = cfg.r;
  const int V = expected_vocab;
  if (entry_b->dtype == "BF16") {
    out.b_is_bf16 = true;
    out.b_bf16_t.resize(static_cast<size_t>(nelem_b));
    for (int v = 0; v < V; ++v) {
      for (int k = 0; k < R; ++k) {
        uint16_t raw = 0;
        std::memcpy(&raw, ptr_b + (static_cast<size_t>(v) * R + k) * 2, 2);
        if (!std::isfinite(lm_head_lora_detail::Bf16ToF32(raw)))
          lm_head_lora_detail::Reject("non-finite weight in '" + name_b + "'");
        out.b_bf16_t[static_cast<size_t>(k) * V + v] = raw;
      }
    }
  } else if (entry_b->dtype == "F16") {
    out.b_is_bf16 = false;
    out.b_f32_t.resize(static_cast<size_t>(nelem_b));
    for (int v = 0; v < V; ++v) {
      for (int k = 0; k < R; ++k) {
        uint16_t raw = 0;
        std::memcpy(&raw, ptr_b + (static_cast<size_t>(v) * R + k) * 2, 2);
        const float val = lm_head_lora_detail::F16ToF32(raw);
        if (!std::isfinite(val)) lm_head_lora_detail::Reject("non-finite weight in '" + name_b + "'");
        out.b_f32_t[static_cast<size_t>(k) * V + v] = val;
      }
    }
  } else {
    out.b_is_bf16 = false;
    out.b_f32_t.resize(static_cast<size_t>(nelem_b));
    for (int v = 0; v < V; ++v) {
      for (int k = 0; k < R; ++k) {
        float val = 0.f;
        std::memcpy(&val, ptr_b + (static_cast<size_t>(v) * R + k) * 4, 4);
        if (!std::isfinite(val)) lm_head_lora_detail::Reject("non-finite weight in '" + name_b + "'");
        out.b_f32_t[static_cast<size_t>(k) * V + v] = val;
      }
    }
  }
  return out;
}

// Loads and validates a PEFT lm_head-only LoRA adapter from a directory.
// Accepts adapter_config.json + adapter_model.safetensors at dir_path, or at dir_path/peft when neither exists at root.
// Rejects symlinks, traversal components ('..'), non-regular files, and unsupported adapter configs/tensors.
inline LmHeadLoraHost LoadLmHeadLora(const std::string& dir_path, int expected_hidden, int expected_vocab) {
  lm_head_lora_detail::ValidatePathSyntax(dir_path);
  std::string open_path = dir_path;
  while (open_path.size() > 1) {
    if (open_path.back() == '/') {
      open_path.pop_back();
    } else if (open_path.size() >= 2 && open_path.compare(open_path.size() - 2, 2, "/.") == 0) {
      open_path.resize(open_path.size() - 2);
      if (open_path.empty()) open_path = "/";
    } else {
      break;
    }
  }

  lm_head_lora_detail::ScopedFd root_fd(::open(open_path.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC));
  if (root_fd.fd < 0) {
    const int err = errno;
    if (err == ELOOP || err == ENOTDIR) {
      struct stat st_link {};
      if (::lstat(open_path.c_str(), &st_link) == 0 && S_ISLNK(st_link.st_mode))
        lm_head_lora_detail::Reject("adapter directory must not be a symlink");
    }
    if (err == ELOOP) lm_head_lora_detail::Reject("adapter directory must not be a symlink");
    if (err == ENOTDIR) lm_head_lora_detail::Reject("adapter path must be a directory");
    if (err == ENOENT) lm_head_lora_detail::Reject("adapter directory does not exist");
    lm_head_lora_detail::Reject(std::string("cannot open adapter directory: ") + std::strerror(err));
  }

  // Check if adapter_config.json or adapter_model.safetensors exists at root; if neither exists and peft/ exists,
  // descend into peft/ (the layout of Hugging Face repos such as LPFchan/Qwen3.8-Flash-Next-Multilingual-Fix-LoRA).
  struct stat st_cfg {}, st_wt {};
  const bool root_has_cfg = (::fstatat(root_fd.fd, "adapter_config.json", &st_cfg, AT_SYMLINK_NOFOLLOW) == 0);
  const bool root_has_wt = (::fstatat(root_fd.fd, "adapter_model.safetensors", &st_wt, AT_SYMLINK_NOFOLLOW) == 0);

  lm_head_lora_detail::ScopedFd peft_fd;
  int use_fd = root_fd.fd;
  if (!root_has_cfg && !root_has_wt) {
    struct stat st_peft {};
    if (::fstatat(root_fd.fd, "peft", &st_peft, AT_SYMLINK_NOFOLLOW) == 0) {
      if (S_ISLNK(st_peft.st_mode))
        lm_head_lora_detail::Reject("peft subdirectory must not be a symlink");
      if (S_ISDIR(st_peft.st_mode)) {
        peft_fd = lm_head_lora_detail::ScopedFd(::openat(root_fd.fd, "peft", O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC));
        if (peft_fd.fd < 0)
          lm_head_lora_detail::Reject(std::string("cannot open peft subdirectory: ") + std::strerror(errno));
        use_fd = peft_fd.fd;
      }
    }
  }

  const std::vector<uint8_t> cfg_bytes =
      lm_head_lora_detail::ReadRegularFileAt(use_fd, "adapter_config.json", 2, kLmHeadLoraMaxConfigBytes);
  const LmHeadLoraConfig cfg = ParseLmHeadLoraConfig(
      std::string_view(reinterpret_cast<const char*>(cfg_bytes.data()), cfg_bytes.size()));

  const std::vector<uint8_t> wt_bytes =
      lm_head_lora_detail::ReadRegularFileAt(use_fd, "adapter_model.safetensors", 8, kLmHeadLoraMaxWeightsBytes);
  LmHeadLoraHost out = ParseLmHeadLoraSafetensors(wt_bytes.data(), wt_bytes.size(), cfg, expected_hidden, expected_vocab);

  Sha256 hasher;
  hasher.Update(cfg_bytes.data(), cfg_bytes.size());
  const uint8_t sep = 0;
  hasher.Update(&sep, 1);
  hasher.Update(wt_bytes.data(), wt_bytes.size());
  out.sha256 = hasher.HexDigest();
  return out;
}

// CPU reference for logits[t, v] += scale * (B @ (A @ x[t]))[v] in FP32 accumulation.
inline void LmHeadLoraAddRef(const LmHeadLoraHost& lora, const float* x, int x_ld,
                             float* logits, int logits_ld, int R) {
  if (!lora.Valid() || R <= 0) return;
  const int r = lora.cfg.r;
  const int H = lora.hidden;
  const int V = lora.vocab;
  const float scale = lora.cfg.scale;
  std::vector<float> mid(static_cast<size_t>(R) * static_cast<size_t>(r), 0.f);
  for (int t = 0; t < R; ++t) {
    const float* xr = x + static_cast<size_t>(t) * static_cast<size_t>(x_ld);
    for (int k = 0; k < r; ++k) {
      const float* ar = lora.a.data() + static_cast<size_t>(k) * static_cast<size_t>(H);
      float sum = 0.f;
      for (int d = 0; d < H; ++d) sum = std::fmaf(xr[d], ar[d], sum);
      mid[static_cast<size_t>(t) * r + k] = sum * scale;
    }
  }
  for (int t = 0; t < R; ++t) {
    float* lr = logits + static_cast<size_t>(t) * static_cast<size_t>(logits_ld);
    const float* mr = mid.data() + static_cast<size_t>(t) * r;
    for (int v = 0; v < V; ++v) {
      float acc = 0.f;
      if (lora.b_is_bf16) {
        for (int k = 0; k < r; ++k) {
          const float bv = lm_head_lora_detail::Bf16ToF32(lora.b_bf16_t[static_cast<size_t>(k) * V + v]);
          acc = std::fmaf(mr[k], bv, acc);
        }
      } else {
        for (int k = 0; k < r; ++k) {
          acc = std::fmaf(mr[k], lora.b_f32_t[static_cast<size_t>(k) * V + v], acc);
        }
      }
      lr[v] += acc;
    }
  }
}

}  // namespace crucible
