// Unified host-side PEFT LoRA adapter loader, fail-closed validator, exact IEEE-754 sparse-skip tracker,
// EXL3 Hadamard pre-rotation bridge, and FP32 CPU reference for Qwen4-35B-A3B and Flash-Next.
// Supports all 14 internal transformer + lm_head targets:
//   GDN: linear_attn.{in_proj_qkv, in_proj_z, in_proj_a, in_proj_b, out_proj}
//   QSA: self_attn.{q_proj, k_proj, v_proj, o_proj}
//   MoE: mlp.gate, mlp.shared_expert.{gate_proj, up_proj, down_proj}
//   Head: lm_head
// Math: out[t, o] += (scale * (x[t] @ A^T)) @ B^T, scale = use_rslora ? alpha / sqrt(r) : alpha / r.
#pragma once

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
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

#include "../exl3/loop_rotate.h"
#include "../exl3/safetensors.h"
#include "../model/flashnext/geometry.h"
#include "../runtime/sha256.h"

namespace crucible {

enum class PeftLoraTarget : int {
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
  kLmHead = 13,
  kCount = 14,
};

inline constexpr int kPeftLoraTrunkTargetCount = 13;
inline constexpr int kPeftLoraTargetCount = static_cast<int>(PeftLoraTarget::kCount);
inline constexpr int kPeftLoraMaxRank = 256;
inline constexpr int kPeftLoraMaxLayers = 4096;
inline constexpr size_t kPeftLoraMaxPathBytes = 4096;
inline constexpr size_t kPeftLoraMaxConfigBytes = size_t(1) << 20;     // 1 MiB
inline constexpr size_t kPeftLoraMaxWeightsBytes = size_t(512) << 20;  // 512 MiB
inline constexpr size_t kPeftLoraMaxHeaderBytes = size_t(16) << 20;    // 16 MiB

inline const char* PeftLoraTargetSuffix(PeftLoraTarget target) {
  static constexpr std::array<const char*, kPeftLoraTargetCount> kSuffixes = {
      "linear_attn.in_proj_qkv",   "linear_attn.in_proj_z",   "linear_attn.in_proj_a",
      "linear_attn.in_proj_b",     "linear_attn.out_proj",    "self_attn.q_proj",
      "self_attn.k_proj",          "self_attn.v_proj",        "self_attn.o_proj",
      "mlp.gate",                  "mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj",
      "mlp.shared_expert.down_proj", "lm_head",
  };
  const int idx = static_cast<int>(target);
  return (idx >= 0 && idx < kPeftLoraTargetCount) ? kSuffixes[static_cast<size_t>(idx)] : "";
}

struct PeftLoraGeometry {
  int num_layers = 0;
  int qsa_period = 0;
  int hidden = 0;
  int gdn_qkv_width = 0;
  int gdn_value_width = 0;
  int gdn_heads = 0;
  int qsa_q_width = 0;
  int qsa_kv_width = 0;
  int qsa_out_width = 0;
  int experts = 0;
  int moe_inter = 0;
  int vocab = 0;

  bool operator==(const PeftLoraGeometry&) const = default;

  bool Valid() const {
    return num_layers > 0 && num_layers <= kPeftLoraMaxLayers && qsa_period > 0 && hidden > 0 &&
           gdn_qkv_width > 0 && gdn_value_width > 0 && gdn_heads > 0 && qsa_q_width > 0 &&
           qsa_kv_width > 0 && qsa_out_width > 0 && experts > 0 && moe_inter > 0 && vocab > 0;
  }

  bool IsQsaLayer(int layer) const {
    return qsa_period > 0 && layer >= 0 && layer < num_layers && (layer % qsa_period) == (qsa_period - 1);
  }

  std::pair<int, int> TargetDims(PeftLoraTarget target) const {
    switch (target) {
      case PeftLoraTarget::kGdnQkv: return {hidden, gdn_qkv_width};
      case PeftLoraTarget::kGdnZ: return {hidden, gdn_value_width};
      case PeftLoraTarget::kGdnA:
      case PeftLoraTarget::kGdnB: return {hidden, gdn_heads};
      case PeftLoraTarget::kGdnOut: return {gdn_value_width, hidden};
      case PeftLoraTarget::kQsaQ: return {hidden, qsa_q_width};
      case PeftLoraTarget::kQsaK:
      case PeftLoraTarget::kQsaV: return {hidden, qsa_kv_width};
      case PeftLoraTarget::kQsaO: return {qsa_out_width, hidden};
      case PeftLoraTarget::kMoeGate: return {hidden, experts};
      case PeftLoraTarget::kShGate:
      case PeftLoraTarget::kShUp: return {hidden, moe_inter};
      case PeftLoraTarget::kShDown: return {moe_inter, hidden};
      case PeftLoraTarget::kLmHead: return {hidden, vocab};
      default: return {0, 0};
    }
  }

  bool TargetMatchesLayer(PeftLoraTarget target, int layer) const {
    if (target == PeftLoraTarget::kLmHead) return layer == -1;
    if (layer < 0 || layer >= num_layers) return false;
    const int ti = static_cast<int>(target);
    if (ti >= 0 && ti <= 4) return !IsQsaLayer(layer);
    if (ti >= 5 && ti <= 8) return IsQsaLayer(layer);
    return ti >= 9 && ti <= 12;
  }

  static PeftLoraGeometry FromCompileTarget() {
    return PeftLoraGeometry{kLayers,    kQsaPeriod,  kHidden,       kGdnQkvWidth,
                            kGdnValueWidth, kGdnHeads, kQsaQWidth,  kQsaKvWidth,
                            kQsaOutWidth, kExperts,  kMoeInter,     kVocab};
  }
};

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

struct PeftLoraModule {
  int layer = -1;
  PeftLoraTarget target = PeftLoraTarget::kLmHead;
  int rank = 0;
  int in_dim = 0;
  int out_dim = 0;
  float scale = 0.0f;
  bool registered = false;
  bool active = false;
  bool a_is_bf16 = false;
  bool b_is_bf16 = false;
  std::string dtype_a;
  std::string dtype_b;
  std::vector<uint16_t> a_bf16;    // [rank, in_dim] BF16 row-major (when active && a_is_bf16)
  std::vector<float> a_f32;        // [rank, in_dim] FP32 row-major (when active)
  std::vector<uint16_t> b_bf16_t;  // [rank, out_dim] BF16 transposed (when active && b_is_bf16)
  std::vector<float> b_f32_t;      // [rank, out_dim] FP32 transposed (when active && !b_is_bf16)

  bool Active() const {
    if (!active || rank <= 0 || in_dim <= 0 || out_dim <= 0) return false;
    const size_t na = static_cast<size_t>(rank) * static_cast<size_t>(in_dim);
    const size_t nb = static_cast<size_t>(rank) * static_cast<size_t>(out_dim);
    return a_f32.size() == na && (!a_is_bf16 || a_bf16.size() == na) &&
           (b_is_bf16 ? b_bf16_t.size() == nb : b_f32_t.size() == nb);
  }
};

struct PeftLoraHost {
  PeftLoraConfig cfg;
  PeftLoraGeometry geom;
  std::string sha256;
  int registered_modules = 0;
  int active_modules = 0;
  int skipped_zero_modules = 0;
  std::vector<PeftLoraModule> trunk;  // [num_layers * kPeftLoraTrunkTargetCount]
  PeftLoraModule lm_head;
  std::vector<uint32_t> layer_active_mask;
  bool has_trunk_targets = false;

  bool Valid() const { return cfg.r > 0 && geom.Valid() && registered_modules > 0 && sha256.size() == 64; }

  const PeftLoraModule* FindRegistered(int layer, PeftLoraTarget target) const {
    if (target == PeftLoraTarget::kLmHead) return (layer == -1 && lm_head.registered) ? &lm_head : nullptr;
    const int ti = static_cast<int>(target);
    if (layer < 0 || layer >= geom.num_layers || ti < 0 || ti >= kPeftLoraTrunkTargetCount) return nullptr;
    const size_t idx = static_cast<size_t>(layer) * kPeftLoraTrunkTargetCount + static_cast<size_t>(ti);
    return (idx < trunk.size() && trunk[idx].registered) ? &trunk[idx] : nullptr;
  }

  const PeftLoraModule* Find(int layer, PeftLoraTarget target) const {
    const PeftLoraModule* mod = FindRegistered(layer, target);
    return (mod && mod->Active()) ? mod : nullptr;
  }

  bool HasLayerMask(int li, uint32_t mask) const {
    return li >= 0 && static_cast<size_t>(li) < layer_active_mask.size() && (layer_active_mask[li] & mask) != 0u;
  }

  bool HasTarget(int layer, PeftLoraTarget target) const { return Find(layer, target) != nullptr; }
  bool HasGdnLayer(int li) const { return HasLayerMask(li, 0x001Fu); }       // bits 0..4
  bool HasQsaLayer(int li) const { return HasLayerMask(li, 0x01E0u); }       // bits 5..8
  bool HasMoeGate(int li) const { return HasLayerMask(li, 1u << 9); }        // bit 9
  bool HasSharedGateUp(int li) const { return HasLayerMask(li, 0x0C00u); }   // bits 10..11
  bool HasSharedDown(int li) const { return HasLayerMask(li, 1u << 12); }    // bit 12
  bool HasAnyLayerTarget(int li) const { return HasLayerMask(li, 0x1FFFu); } // bits 0..12
  bool HasTrunkTargets() const { return has_trunk_targets; }
  bool HasLmHead() const { return lm_head.Active(); }

  size_t ActiveWeightBytes(bool exl3_rotated_a = false) const {
    auto mod_bytes = [exl3_rotated_a](const PeftLoraModule& m) -> size_t {
      if (!m.Active()) return 0;
      const size_t a_bytes = (exl3_rotated_a || !m.a_is_bf16) ? sizeof(float) : sizeof(uint16_t);
      const size_t b_bytes = m.b_is_bf16 ? sizeof(uint16_t) : sizeof(float);
      return static_cast<size_t>(m.rank) * static_cast<size_t>(m.in_dim) * a_bytes +
             static_cast<size_t>(m.rank) * static_cast<size_t>(m.out_dim) * b_bytes;
    };
    size_t total = mod_bytes(lm_head);
    for (const auto& m : trunk) total += mod_bytes(m);
    return total;
  }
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

inline float F16ToF32(uint16_t bits) { return Exl3F16BitsToF32(bits); }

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

struct ParsedTensorKey {
  int layer = -1;
  PeftLoraTarget target = PeftLoraTarget::kLmHead;
  bool is_b = false;
};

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

inline ParsedTensorKey ParseTensorKey(std::string_view full_name, const PeftLoraGeometry& geom) {
  std::string_view sv = full_name;
  bool is_b = false;
  if (StripSuffix(sv, ".lora_A.weight") || StripSuffix(sv, ".lora_A.default.weight")) {
    is_b = false;
  } else if (StripSuffix(sv, ".lora_B.weight") || StripSuffix(sv, ".lora_B.default.weight")) {
    is_b = true;
  } else {
    Reject("unsupported tensor '" + std::string(full_name) + "'");
  }

  StripPrefix(sv, "base_model.model.");
  if (sv == "lm_head" || sv == "language_model.lm_head") return ParsedTensorKey{-1, PeftLoraTarget::kLmHead, is_b};

  if (!StripPrefix(sv, "model.language_model.layers.") && !StripPrefix(sv, "model.layers.") &&
      !StripPrefix(sv, "language_model.layers.") && !StripPrefix(sv, "layers.")) {
    Reject("unsupported tensor '" + std::string(full_name) + "'");
  }
  const size_t dot = sv.find('.');
  int layer = -1;
  if (dot == std::string_view::npos || !ParseLayerNumber(sv.substr(0, dot), layer))
    Reject("unsupported tensor '" + std::string(full_name) + "'");
  if (layer < 0 || layer >= geom.num_layers) {
    Reject("layer index " + std::to_string(layer) + " out of range [0, " + std::to_string(geom.num_layers) +
           ") for '" + std::string(full_name) + "'");
  }
  const std::string_view tail = sv.substr(dot + 1);
  for (int ti = 0; ti < kPeftLoraTrunkTargetCount; ++ti) {
    const auto target = static_cast<PeftLoraTarget>(ti);
    if (tail == PeftLoraTargetSuffix(target)) {
      if (!geom.TargetMatchesLayer(target, layer)) {
        Reject("target '" + std::string(PeftLoraTargetSuffix(target)) + "' does not match layer " +
               std::to_string(layer) + " kind");
      }
      return ParsedTensorKey{layer, target, is_b};
    }
  }
  Reject("unsupported tensor '" + std::string(full_name) + "'");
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

inline void DecodeTensorA(const uint8_t* ptr, uint64_t nelem, std::string_view dtype, PeftLoraModule& mod) {
  mod.a_f32.resize(static_cast<size_t>(nelem));
  mod.a_is_bf16 = (dtype == "BF16");
  if (mod.a_is_bf16) mod.a_bf16.resize(static_cast<size_t>(nelem));
  if (dtype == "F32") {
    std::memcpy(mod.a_f32.data(), ptr, static_cast<size_t>(nelem * 4));
    return;
  }
  for (uint64_t i = 0; i < nelem; ++i) {
    uint16_t raw = 0;
    std::memcpy(&raw, ptr + i * 2, 2);
    if (mod.a_is_bf16) mod.a_bf16[static_cast<size_t>(i)] = raw;
    mod.a_f32[static_cast<size_t>(i)] = mod.a_is_bf16 ? Bf16ToF32(raw) : F16ToF32(raw);
  }
}

inline void DecodeTensorBTransposed(const uint8_t* ptr, int out_dim, int rank, std::string_view dtype,
                                    PeftLoraModule& mod) {
  const size_t nelem = static_cast<size_t>(out_dim) * static_cast<size_t>(rank);
  mod.b_is_bf16 = (dtype == "BF16");
  if (mod.b_is_bf16) mod.b_bf16_t.resize(nelem);
  else mod.b_f32_t.resize(nelem);
  for (int o = 0; o < out_dim; ++o) {
    for (int k = 0; k < rank; ++k) {
      const size_t src_idx = static_cast<size_t>(o) * static_cast<size_t>(rank) + static_cast<size_t>(k);
      const size_t dst_idx = static_cast<size_t>(k) * static_cast<size_t>(out_dim) + static_cast<size_t>(o);
      if (mod.b_is_bf16) {
        std::memcpy(&mod.b_bf16_t[dst_idx], ptr + src_idx * 2, 2);
      } else if (dtype == "F16") {
        uint16_t raw = 0;
        std::memcpy(&raw, ptr + src_idx * 2, 2);
        mod.b_f32_t[dst_idx] = F16ToF32(raw);
      } else {
        std::memcpy(&mod.b_f32_t[dst_idx], ptr + src_idx * 4, 4);
      }
    }
  }
}

struct TensorPairRef {
  const StEntry* a = nullptr;
  const StEntry* b = nullptr;
  std::string name_a;
  std::string name_b;
};

using TensorPairMap = std::map<std::pair<int, int>, TensorPairRef>;

inline TensorPairMap GroupTensorPairs(const std::map<std::string, StEntry>& entries, const PeftLoraConfig& cfg,
                                      const PeftLoraGeometry& geom) {
  TensorPairMap pairs;
  for (const auto& [name, entry] : entries) {
    const auto parsed = ParseTensorKey(name, geom);
    if (parsed.layer >= 0 && !cfg.layers_to_transform.empty() &&
        std::find(cfg.layers_to_transform.begin(), cfg.layers_to_transform.end(), parsed.layer) ==
            cfg.layers_to_transform.end()) {
      Reject("tensor '" + name + "' layer is outside layers_to_transform");
    }
    auto& pair = pairs[{parsed.layer, static_cast<int>(parsed.target)}];
    if (parsed.is_b) {
      if (pair.b) Reject("duplicate lora_B tensor '" + name + "'");
      pair.b = &entry;
      pair.name_b = name;
    } else {
      if (pair.a) Reject("duplicate lora_A tensor '" + name + "'");
      pair.a = &entry;
      pair.name_a = name;
    }
  }
  return pairs;
}

inline void LoadModulePair(const std::pair<int, int>& slot, const TensorPairRef& pair, const uint8_t* bytes,
                           uint64_t data_base, const PeftLoraConfig& cfg, const PeftLoraGeometry& geom,
                           PeftLoraHost& out) {
  const int layer = slot.first;
  const auto target = static_cast<PeftLoraTarget>(slot.second);
  if (!pair.a) Reject("missing lora_A partner for '" + pair.name_b + "'");
  if (!pair.b) Reject("missing lora_B partner for '" + pair.name_a + "'");

  const auto [in_dim, out_dim] = geom.TargetDims(target);
  const uint64_t nelem_a = ValidateTensorMeta(*pair.a, pair.name_a, cfg.r, in_dim);
  const uint64_t nelem_b = ValidateTensorMeta(*pair.b, pair.name_b, out_dim, cfg.r);

  // Validate finiteness of BOTH A and B BEFORE applying sparse-skip.
  const uint8_t* ptr_a = bytes + data_base + pair.a->off0;
  const uint8_t* ptr_b = bytes + data_base + pair.b->off0;
  const bool a_zero = ScanFiniteAndCheckZero(ptr_a, nelem_a, pair.a->dtype, pair.name_a);
  const bool b_zero = ScanFiniteAndCheckZero(ptr_b, nelem_b, pair.b->dtype, pair.name_b);

  PeftLoraModule& dst = (target == PeftLoraTarget::kLmHead)
                            ? out.lm_head
                            : out.trunk[static_cast<size_t>(layer) * kPeftLoraTrunkTargetCount +
                                        static_cast<size_t>(slot.second)];
  dst.layer = layer;
  dst.target = target;
  dst.rank = cfg.r;
  dst.in_dim = in_dim;
  dst.out_dim = out_dim;
  dst.scale = cfg.scale;
  dst.registered = true;
  dst.dtype_a = pair.a->dtype;
  dst.dtype_b = pair.b->dtype;
  ++out.registered_modules;

  if (a_zero || b_zero) {
    dst.active = false;
    ++out.skipped_zero_modules;
    return;
  }

  dst.active = true;
  DecodeTensorA(ptr_a, nelem_a, pair.a->dtype, dst);
  DecodeTensorBTransposed(ptr_b, out_dim, cfg.r, pair.b->dtype, dst);
  ++out.active_modules;
  if (target != PeftLoraTarget::kLmHead) {
    out.layer_active_mask[static_cast<size_t>(layer)] |= (1u << static_cast<unsigned>(slot.second));
    out.has_trunk_targets = true;
  }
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

inline std::string ComputeCanonicalSha256(const PeftLoraConfig& cfg, const TensorPairMap& pairs,
                                          const uint8_t* bytes, uint64_t data_base) {
  Sha256 h;
  HashString(h, "crucible_peft_lora_v1");
  HashString(h, cfg.peft_type);
  HashU32(h, static_cast<uint32_t>(cfg.r));
  uint64_t alpha_bits = 0;
  std::memcpy(&alpha_bits, &cfg.lora_alpha, sizeof(alpha_bits));
  HashU64(h, alpha_bits);
  HashU32(h, cfg.use_rslora ? 1u : 0u);
  uint32_t scale_bits = 0;
  std::memcpy(&scale_bits, &cfg.scale, sizeof(scale_bits));
  HashU32(h, scale_bits);
  HashString(h, cfg.base_model_name_or_path);
  HashU64(h, static_cast<uint64_t>(cfg.target_modules.size()));
  for (const auto& tm : cfg.target_modules) HashString(h, tm);
  HashU64(h, static_cast<uint64_t>(cfg.layers_to_transform.size()));
  for (int li : cfg.layers_to_transform) HashU32(h, static_cast<uint32_t>(li));

  HashU64(h, static_cast<uint64_t>(pairs.size()));
  for (const auto& [slot, pair] : pairs) {
    HashU32(h, static_cast<uint32_t>(slot.first));
    HashU32(h, static_cast<uint32_t>(slot.second));
    for (const StEntry* e : {pair.a, pair.b}) {
      HashString(h, e->dtype);
      HashU64(h, static_cast<uint64_t>(e->shape[0]));
      HashU64(h, static_cast<uint64_t>(e->shape[1]));
      const uint64_t len = e->off1 - e->off0;
      HashU64(h, len);
      h.Update(bytes + data_base + e->off0, static_cast<size_t>(len));
    }
  }
  return h.HexDigest();
}

}  // namespace peft_lora_detail

// Parses and validates PEFT adapter_config.json strictly (fail closed).
inline PeftLoraConfig ParsePeftLoraConfig(std::string_view json_text) {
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
      peft_lora_detail::ParseConfigField(sc, json_text, key, state);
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

// Parses and validates adapter_model.safetensors bytes against cfg and expected model geometry.
inline PeftLoraHost ParsePeftLoraSafetensors(const uint8_t* bytes, size_t size, const PeftLoraConfig& cfg,
                                             const PeftLoraGeometry& geom = PeftLoraGeometry::FromCompileTarget()) {
  if (!bytes || size < 8 || size > kPeftLoraMaxWeightsBytes)
    peft_lora_detail::Reject("adapter_model.safetensors size is out of range");
  if (!geom.Valid()) peft_lora_detail::Reject("invalid model geometry");
  if (cfg.r < 1 || cfg.r > kPeftLoraMaxRank || !std::isfinite(cfg.scale) || cfg.scale <= 0.f ||
      (!cfg.peft_type.empty() && cfg.peft_type != "LORA")) {
    peft_lora_detail::Reject("invalid LoRA config");
  }

  uint64_t header_len = 0;
  std::memcpy(&header_len, bytes, 8);
  if (header_len == 0 || header_len > kPeftLoraMaxHeaderBytes || header_len > size - 8)
    peft_lora_detail::Reject("invalid safetensors header length");
  const std::string_view header(reinterpret_cast<const char*>(bytes + 8), static_cast<size_t>(header_len));
  const uint64_t data_base = 8ull + header_len;
  const uint64_t payload_bytes = static_cast<uint64_t>(size) - data_base;

  const auto entries = peft_lora_detail::ParseSafetensorsHeader(header, payload_bytes);
  if (entries.empty()) peft_lora_detail::Reject("adapter_model.safetensors contains no LoRA tensors");
  const auto pairs = peft_lora_detail::GroupTensorPairs(entries, cfg, geom);

  PeftLoraHost out;
  out.cfg = cfg;
  out.geom = geom;
  out.trunk.resize(static_cast<size_t>(geom.num_layers) * kPeftLoraTrunkTargetCount);
  out.layer_active_mask.assign(static_cast<size_t>(geom.num_layers), 0u);
  for (const auto& [slot, pair] : pairs) {
    peft_lora_detail::LoadModulePair(slot, pair, bytes, data_base, cfg, geom, out);
  }
  out.sha256 = peft_lora_detail::ComputeCanonicalSha256(cfg, pairs, bytes, data_base);
  return out;
}

// Loads and validates a PEFT LoRA adapter from a directory (accepting DIR or DIR/peft layouts).
inline PeftLoraHost LoadPeftLora(const std::string& dir_path,
                                 const PeftLoraGeometry& geom = PeftLoraGeometry::FromCompileTarget()) {
  peft_lora_detail::ValidatePathSyntax(dir_path);
  peft_lora_detail::ScopedFd root_fd(::open(dir_path.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NONBLOCK));
  if (root_fd.fd < 0) {
    const int err = errno;
    if (err == ENOTDIR) peft_lora_detail::Reject("adapter path must be a directory");
    if (err == ENOENT) peft_lora_detail::Reject("adapter directory does not exist");
    peft_lora_detail::Reject(std::string("cannot open adapter directory: ") + std::strerror(err));
  }

  struct stat st_cfg {}, st_wt {};
  const bool root_has_cfg = (::fstatat(root_fd.fd, "adapter_config.json", &st_cfg, AT_SYMLINK_NOFOLLOW) == 0);
  const bool root_has_wt = (::fstatat(root_fd.fd, "adapter_model.safetensors", &st_wt, AT_SYMLINK_NOFOLLOW) == 0);

  peft_lora_detail::ScopedFd peft_fd;
  int use_fd = root_fd.fd;
  if (!root_has_cfg && !root_has_wt) {
    struct stat st_peft {};
    if (::fstatat(root_fd.fd, "peft", &st_peft, 0) == 0 && S_ISDIR(st_peft.st_mode)) {
      peft_fd = peft_lora_detail::ScopedFd(
          ::openat(root_fd.fd, "peft", O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NONBLOCK));
      if (peft_fd.fd < 0)
        peft_lora_detail::Reject(std::string("cannot open peft subdirectory: ") + std::strerror(errno));
      use_fd = peft_fd.fd;
    }
  }

  const std::vector<uint8_t> cfg_bytes =
      peft_lora_detail::ReadRegularFileAt(use_fd, "adapter_config.json", 2, kPeftLoraMaxConfigBytes);
  const PeftLoraConfig cfg = ParsePeftLoraConfig(
      std::string_view(reinterpret_cast<const char*>(cfg_bytes.data()), cfg_bytes.size()));

  const std::vector<uint8_t> wt_bytes =
      peft_lora_detail::ReadRegularFileAt(use_fd, "adapter_model.safetensors", 8, kPeftLoraMaxWeightsBytes);
  return ParsePeftLoraSafetensors(wt_bytes.data(), wt_bytes.size(), cfg, geom);
}

// Pre-rotates an active module's A matrix [rank, in_dim] for EXL3 xh inputs using F16 scale vector suh_f16.
inline std::vector<float> RotatePeftLoraAForExl3F16Scale(const PeftLoraModule& mod, const uint16_t* suh_f16) {
  if (!mod.Active()) return {};
  std::vector<float> rotated = RotateLoraAForExl3F16Scale(mod.a_f32, mod.rank, mod.in_dim, suh_f16);
  for (float v : rotated) {
    if (!std::isfinite(v)) peft_lora_detail::Reject("EXL3 Hadamard pre-rotation produced non-finite weight");
  }
  return rotated;
}

// Exact FP32-accumulated out[t, o] += (scale * (x[t] @ A^T)) @ B^T.
// Pass a_override ([mod.rank, mod.in_dim] FP32) to verify Hadamard-rotated A on EXL3 xh activations.
inline void PeftLoraAddRef(const PeftLoraModule& mod, const float* x, int x_ld, float* out, int out_ld, int R,
                           const float* a_override = nullptr) {
  if (!mod.Active() || R <= 0) return;
  if (!x || !out || x_ld < mod.in_dim || out_ld < mod.out_dim)
    peft_lora_detail::Reject("invalid pointers or leading dimensions in PeftLoraAddRef");
  const int r = mod.rank;
  const int in_dim = mod.in_dim;
  const int out_dim = mod.out_dim;
  const float* a_ptr = a_override ? a_override : mod.a_f32.data();

  std::vector<float> mid(static_cast<size_t>(R) * static_cast<size_t>(r), 0.f);
  for (int t = 0; t < R; ++t) {
    const float* xr = x + static_cast<size_t>(t) * static_cast<size_t>(x_ld);
    for (int k = 0; k < r; ++k) {
      const float* ar = a_ptr + static_cast<size_t>(k) * static_cast<size_t>(in_dim);
      float sum = 0.f;
      for (int d = 0; d < in_dim; ++d) sum = std::fmaf(xr[d], ar[d], sum);
      mid[static_cast<size_t>(t) * static_cast<size_t>(r) + static_cast<size_t>(k)] = sum * mod.scale;
    }
  }
  for (int t = 0; t < R; ++t) {
    float* out_row = out + static_cast<size_t>(t) * static_cast<size_t>(out_ld);
    const float* mr = mid.data() + static_cast<size_t>(t) * static_cast<size_t>(r);
    for (int o = 0; o < out_dim; ++o) {
      float acc = 0.f;
      for (int k = 0; k < r; ++k) {
        const size_t bi = static_cast<size_t>(k) * static_cast<size_t>(out_dim) + static_cast<size_t>(o);
        const float bv = mod.b_is_bf16 ? peft_lora_detail::Bf16ToF32(mod.b_bf16_t[bi]) : mod.b_f32_t[bi];
        acc = std::fmaf(mr[k], bv, acc);
      }
      out_row[o] += acc;
    }
  }
}

inline void PeftLoraAddRef(const PeftLoraHost& host, int layer, PeftLoraTarget target, const float* x, int x_ld,
                           float* out, int out_ld, int R, const float* a_override = nullptr) {
  const PeftLoraModule* mod = host.Find(layer, target);
  if (!mod) return;
  PeftLoraAddRef(*mod, x, x_ld, out, out_ld, R, a_override);
}

}  // namespace crucible
