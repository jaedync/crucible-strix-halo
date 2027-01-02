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
#include "../model/flashnext/geometry.h"
#include "peft_lora_core.h"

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

inline float F16ToF32(uint16_t bits) { return Exl3F16BitsToF32(bits); }

struct ParsedTensorKey {
  int layer = -1;
  PeftLoraTarget target = PeftLoraTarget::kLmHead;
  bool is_b = false;
};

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
  const auto dir = peft_lora_detail::OpenAdapterDir(dir_path);
  const int use_fd = dir.Fd();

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
