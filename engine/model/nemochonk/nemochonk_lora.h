// SPDX-License-Identifier: Apache-2.0
// Opt-in PEFT LoRA and rsLoRA adapters for Mistral 5 Nano (NemoChonk). This header holds no device code: it has the
// module map, the fail-closed loader, the canonical digest, the placement of the weights and a host reference.
//
//   mid = eff * (RoundBf(x) @ A^T)    y = RoundBf(y + mid @ B^T)
//   eff = scale * alpha / (use_rslora ? sqrt(rank) : rank)
//
// A PEFT layer number is a logical block: one mixer and its optional FFN. Modules per sublayer kind:
//   '*' DSA    self_attn.{q_proj, k_proj, v_proj, o_proj}
//   'M' GDP    self_attn.o_proj
//   'E' MoE    ffn.{shared_w1, shared_w2, routed_expert_down_proj, routed_expert_up_proj}
//   '-' dense  ffn.{w1, w2}
// routed_expert_down_proj keeps an FP32 result, as the base projection does.
#pragma once

#include "../../layers/peft_lora_core.h"
#include "../../runtime/fatal.h"
#include "ablation.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace crucible::nemochonk {

class NemoLoraError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

class NemoLoraCapacityError : public NemoLoraError {
 public:
  using NemoLoraError::NemoLoraError;
};

struct NemoLoraInfo {
  std::string sha256;            // 64 lowercase hex digits, the canonical adapter digest; empty if not loaded
  std::string runtime_fp;        // 64 lowercase hex digits, digest and scale; empty if no module is active
  int rank = 0;                  // largest registered rank
  int active_modules = 0;        // modules with a nonzero A and a nonzero B
  int registered_modules = 0;    // A/B pairs in the file
  float scale = 1.0f;            // runtime multiplier, finite and above zero
  uint64_t estimated_bytes = 0;  // device weights and scratch
  bool loaded() const { return !sha256.empty(); }
};

// The order is the digest order within a sublayer. Do not reorder it.
enum class LoraTarget : uint8_t { kQ, kK, kV, kO, kW1, kW2, kDown, kUp };
inline constexpr int kLoraTargets = 8;
inline constexpr int kLoraGdpHeads = kWidth / 2;  // output heads of a GDP mixer
inline constexpr int kLoraKvWidth = 256;
inline constexpr int kLoraDecodeRows = 16;        // rows of one fused decode pass
inline constexpr int kLoraMidRows = 8;            // rows of one group in the rank buffer

// First sublayer of a block, or -1. This inverts BlockOfLayer.
constexpr int LoraMixerLayer(int block) noexcept {
  for (size_t i = 0; i < kPattern.size(); ++i)
    if ((kPattern[i] == 'M' || kPattern[i] == '*') && BlockOfLayer(i) == block) return int(i);
  return -1;
}
// The FFN sublayer of a block, or -1 for a block with only a mixer.
constexpr int LoraFfnLayer(int block) noexcept {
  const int ffn = LoraMixerLayer(block) + 1;
  if (ffn < 1 || ffn >= int(kPattern.size())) return -1;
  return kPattern[size_t(ffn)] == 'E' || kPattern[size_t(ffn)] == '-' ? ffn : -1;
}
static_assert([] {
  for (size_t i = 0; i < kPattern.size(); ++i) {
    const bool mixer = kPattern[i] == 'M' || kPattern[i] == '*';
    const int block = BlockOfLayer(i);
    if ((mixer ? LoraMixerLayer(block) : LoraFfnLayer(block)) != int(i)) return false;
  }
  return LoraMixerLayer(-1) == -1 && LoraMixerLayer(kNemoBlocks) == -1 && LoraFfnLayer(kNemoBlocks) == -1;
}());

struct LoraShape {
  int in = 0, out = 0;
  constexpr bool operator==(const LoraShape&) const = default;
};
// {0, 0} means the sublayer kind has no such module.
constexpr LoraShape LoraShapeOf(char kind, LoraTarget target) noexcept {
  switch (target) {
    case LoraTarget::kQ: return kind == '*' ? LoraShape{kWidth, kInner} : LoraShape{};
    case LoraTarget::kK:
    case LoraTarget::kV: return kind == '*' ? LoraShape{kWidth, kLoraKvWidth} : LoraShape{};
    case LoraTarget::kO:
      return kind == '*' ? LoraShape{kInner, kWidth} : kind == 'M' ? LoraShape{kLoraGdpHeads, kWidth} : LoraShape{};
    case LoraTarget::kW1:
      return kind == 'E' ? LoraShape{kWidth, kInner} : kind == '-' ? LoraShape{kWidth, kDenseWidth} : LoraShape{};
    case LoraTarget::kW2:
      return kind == 'E' ? LoraShape{kInner, kWidth} : kind == '-' ? LoraShape{kDenseWidth, kWidth} : LoraShape{};
    case LoraTarget::kDown: return kind == 'E' ? LoraShape{kWidth, kLatent} : LoraShape{};
    case LoraTarget::kUp: return kind == 'E' ? LoraShape{kLatent, kWidth} : LoraShape{};
  }
  return {};
}

// One placed module. Null pointers mean that the module is absent or inactive.
struct LoraView {
  const uint16_t* a = nullptr;  // BF16 [rank, in]
  const uint16_t* b = nullptr;  // BF16 [rank, out], transposed from the file
  int in = 0, out = 0, rank = 0;
  float eff = 0.f;
  explicit operator bool() const noexcept { return a != nullptr; }
};
struct LoraLayer {
  std::array<LoraView, kLoraTargets> views{};
  const LoraView& operator[](LoraTarget t) const noexcept { return views[size_t(t)]; }
  LoraView& operator[](LoraTarget t) noexcept { return views[size_t(t)]; }
  bool Any() const noexcept {
    return std::any_of(views.begin(), views.end(), [](const LoraView& v) { return bool(v); });
  }
};

struct NemoLoraModule {
  int block = 0, layer = 0;  // logical block and kPattern sublayer
  LoraTarget target = LoraTarget::kQ;
  LoraShape shape;
  int rank = 0;
  double alpha = 0;
  float eff = 0.f;
  bool active = false;
  std::vector<uint16_t> a, b;  // BF16 [rank, in] and [rank, out]; empty if inactive or only inspected
};
struct NemoLoraHost {
  NemoLoraInfo info;
  std::vector<NemoLoraModule> modules;  // sorted by sublayer, then target
};

namespace nemo_lora_detail {

using peft_lora_detail::Reject;
using peft_lora_detail::StEntry;

inline float UnpackBfHost(uint16_t bits) noexcept { return std::bit_cast<float>(uint32_t(bits) << 16); }
inline float RoundBfHost(float x) noexcept {
  const uint32_t u = std::bit_cast<uint32_t>(x);
  if ((u & 0x7fffffffu) > 0x7f800000u) return x;
  return UnpackBfHost(uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16));
}

struct TargetName {
  std::string_view name;
  LoraTarget target;
  char ffn;  // 0 for a mixer module, otherwise the FFN kind it belongs to
};
inline constexpr std::array<TargetName, 10> kTargetNames{{
    {"self_attn.q_proj", LoraTarget::kQ, 0},
    {"self_attn.k_proj", LoraTarget::kK, 0},
    {"self_attn.v_proj", LoraTarget::kV, 0},
    {"self_attn.o_proj", LoraTarget::kO, 0},
    {"ffn.shared_w1", LoraTarget::kW1, 'E'},
    {"ffn.shared_w2", LoraTarget::kW2, 'E'},
    {"ffn.routed_expert_down_proj", LoraTarget::kDown, 'E'},
    {"ffn.routed_expert_up_proj", LoraTarget::kUp, 'E'},
    {"ffn.w1", LoraTarget::kW1, '-'},
    {"ffn.w2", LoraTarget::kW2, '-'},
}};

// rank_pattern and alpha_pattern keys, and target_modules entries, are literal dotted names here. PEFT also takes
// regular expressions; those are refused, because a literal reading would silently pick other modules.
inline void CheckLiteralName(std::string_view name, const char* field) {
  const bool plain = !name.empty() && name.front() != '.' && name.back() != '.' &&
      std::all_of(name.begin(), name.end(), [](char c) {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' || c == '.';
      });
  if (!plain || name.find("..") != std::string_view::npos)
    Reject(std::string(field) + " entry '" + std::string(name) + "' must be a literal module name");
}
// PEFT matches a name to a whole module path or to its end after a dot.
inline bool NameMatches(std::string_view module, std::string_view name) {
  return module == name || (module.size() > name.size() && module.ends_with(name) &&
                            module[module.size() - name.size() - 1] == '.');
}

using Pattern = std::map<std::string, double>;
inline Pattern ParsePattern(st::Scanner& sc, std::string_view text, const std::string& field, bool integer) {
  Pattern out;
  if (peft_lora_detail::IsEmptyDelimOrNull(sc, text, '{', '}', field.c_str())) return out;
  // IsEmptyDelimOrNull consumed the opening brace.
  while (!sc.Peek('}')) {
    const std::string key = sc.Str(kPeftLoraMaxPathBytes);
    CheckLiteralName(key, field.c_str());
    sc.Expect(':');
    const double value = integer ? double(sc.Int()) : sc.Real();
    if (integer ? value < 1 || value > kPeftLoraMaxRank : !std::isfinite(value) || value <= 0)
      Reject(field + " value for '" + key + "' is out of range");
    if (!out.emplace(key, value).second) Reject("duplicate " + field + " entry '" + key + "'");
    if (out.size() > 1024) Reject(field + " exceeds 1024 entries");
    sc.Separator('}');
  }
  sc.Expect('}');
  return out;
}

struct Config {
  PeftLoraConfig peft;
  Pattern ranks, alphas;
};
inline Config ParseConfig(std::string_view json) {
  Config out;
  out.peft = ParsePeftLoraConfigWith(json, [&](st::Scanner& sc, std::string_view text, const std::string& key) {
    if (key == "rank_pattern") out.ranks = ParsePattern(sc, text, key, true);
    else if (key == "alpha_pattern") out.alphas = ParsePattern(sc, text, key, false);
    else return false;
    return true;
  });
  for (const auto& name : out.peft.target_modules) CheckLiteralName(name, "target_modules");
  return out;
}

struct ModuleName {
  std::string module;  // path below base_model.model
  int block = 0, layer = 0;
  LoraTarget target = LoraTarget::kQ;
  LoraShape shape;
  bool is_b = false;
};
inline ModuleName ParseTensorName(const std::string& name) {
  using peft_lora_detail::StripPrefix;
  using peft_lora_detail::StripSuffix;
  ModuleName out;
  std::string_view s = name;
  if (!StripSuffix(s, ".default.weight") && !StripSuffix(s, ".weight"))
    Reject("unsupported tensor '" + name + "' (expected <module>.lora_A.weight or <module>.lora_B.weight)");
  if (StripSuffix(s, ".lora_B")) out.is_b = true;
  else if (!StripSuffix(s, ".lora_A"))
    Reject("unsupported tensor '" + name + "' (expected <module>.lora_A.weight or <module>.lora_B.weight)");
  StripPrefix(s, "base_model.model.");
  out.module = s;
  if (!StripPrefix(s, "model.language_model.") && !StripPrefix(s, "language_model.")) StripPrefix(s, "model.");
  if (!StripPrefix(s, "layers."))
    Reject("module '" + out.module + "' is not supported: only target layers take an adapter (no lm_head, mtp or vision)");
  const size_t dot = s.find('.');
  if (dot == std::string_view::npos || !peft_lora_detail::ParseLayerNumber(s.substr(0, dot), out.block) ||
      out.block >= kNemoBlocks)
    Reject("module '" + out.module + "' has no valid block number (expected 0 to " + std::to_string(kNemoBlocks - 1) + ")");
  const std::string_view leaf = s.substr(dot + 1);
  const auto known = std::find_if(kTargetNames.begin(), kTargetNames.end(),
                                  [&](const TargetName& t) { return t.name == leaf; });
  if (known == kTargetNames.end()) Reject("module '" + out.module + "' is not a supported NemoChonk LoRA target");
  out.target = known->target;
  out.layer = known->ffn ? LoraFfnLayer(out.block) : LoraMixerLayer(out.block);
  const std::string where = "module '" + out.module + "': block " + std::to_string(out.block);
  if (out.layer < 0) Reject(where + " has no FFN");
  const char kind = kPattern[size_t(out.layer)];
  if (known->ffn && known->ffn != kind)
    Reject(where + (kind == 'E' ? " is MoE and takes ffn.shared_w1, ffn.shared_w2, ffn.routed_expert_down_proj and "
                                  "ffn.routed_expert_up_proj"
                                : " is dense and takes ffn.w1 and ffn.w2"));
  out.shape = LoraShapeOf(kind, out.target);
  if (!out.shape.in) Reject(where + " is a GDP mixer and takes only self_attn.o_proj");
  return out;
}

struct Pair {
  NemoLoraModule module;
  std::string path, a_name, b_name;
  StEntry a, b;
};

// Checks everything except the weight values. The result is sorted by sublayer, then target.
inline std::vector<Pair> PlanModules(const Config& cfg, const std::map<std::string, StEntry>& entries,
                                     uint64_t payload_bytes, float scale) {
  if (!std::isfinite(scale) || scale <= 0.f) Reject("the runtime scale must be finite and above zero");
  // The parser refuses overlaps and ends past the file, so equal sizes mean that the tensors cover the payload.
  uint64_t covered = 0;
  for (const auto& entry : entries) covered += entry.second.off1 - entry.second.off0;
  if (covered != payload_bytes) Reject("adapter_model.safetensors has bytes that belong to no tensor");
  std::map<std::pair<int, LoraTarget>, Pair> pairs;
  for (const auto& [name, entry] : entries) {
    ModuleName id = ParseTensorName(name);
    Pair& p = pairs[{id.layer, id.target}];
    if (p.path.empty()) {
      p.path = id.module;
      p.module.block = id.block;
      p.module.layer = id.layer;
      p.module.target = id.target;
      p.module.shape = id.shape;
    } else if (p.path != id.module) {
      Reject("modules '" + p.path + "' and '" + id.module + "' are the same NemoChonk module");
    }
    std::string& slot = id.is_b ? p.b_name : p.a_name;
    if (!slot.empty()) Reject("tensors '" + slot + "' and '" + name + "' are the same matrix");
    slot = name;
    (id.is_b ? p.b : p.a) = entry;
  }
  if (pairs.empty()) Reject("adapter_model.safetensors has no LoRA tensors");

  std::set<std::string> used;
  const auto pick = [&](const Pattern& pattern, const char* field, const std::string& module, double fallback) {
    const std::string* found = nullptr;
    for (const auto& [key, value] : pattern) {
      if (!NameMatches(module, key)) continue;
      if (found) Reject(std::string(field) + " entries '" + *found + "' and '" + key + "' both match '" + module + "'");
      found = &key;
      fallback = value;
    }
    if (found) used.insert(field + (":" + *found));
    return fallback;
  };
  std::vector<Pair> out;
  for (auto& [key, p] : pairs) {
    NemoLoraModule& m = p.module;
    if (p.a_name.empty() || p.b_name.empty()) Reject("module '" + p.path + "' needs both lora_A and lora_B");
    bool listed = false;
    for (const auto& name : cfg.peft.target_modules) {
      if (!NameMatches(p.path, name)) continue;
      used.insert("target_modules:" + name);
      listed = true;
    }
    if (!listed) Reject("module '" + p.path + "' is not in target_modules");
    const auto& blocks = cfg.peft.layers_to_transform;
    if (!blocks.empty() && !std::binary_search(blocks.begin(), blocks.end(), m.block))
      Reject("module '" + p.path + "' is not in layers_to_transform");
    m.rank = int(pick(cfg.ranks, "rank_pattern", p.path, cfg.peft.r));
    m.alpha = pick(cfg.alphas, "alpha_pattern", p.path, cfg.peft.lora_alpha);
    const double eff = double(scale) * m.alpha / (cfg.peft.use_rslora ? std::sqrt(double(m.rank)) : double(m.rank));
    m.eff = eff <= double(std::numeric_limits<float>::max()) ? static_cast<float>(eff) : 0.f;
    if (!std::isnormal(m.eff)) Reject("the effective scale of '" + p.path + "' is outside the FP32 range");
    for (const auto* t : {&p.a, &p.b})
      if (t->dtype != "BF16")
        Reject("tensor '" + (t == &p.a ? p.a_name : p.b_name) + "' is " + t->dtype + "; NemoChonk adapters must be BF16");
    (void)peft_lora_detail::ValidateTensorMeta(p.a, p.a_name, m.rank, m.shape.in);
    (void)peft_lora_detail::ValidateTensorMeta(p.b, p.b_name, m.shape.out, m.rank);
    out.push_back(std::move(p));
  }
  // An entry without a module is a typo or a missing tensor. Both would change the adapter without notice.
  const auto check_used = [&](const char* field, const std::string& key) {
    if (!used.contains(field + (":" + key))) Reject(std::string(field) + " entry '" + key + "' matches no tensor");
  };
  for (const auto& entry : cfg.ranks) check_used("rank_pattern", entry.first);
  for (const auto& entry : cfg.alphas) check_used("alpha_pattern", entry.first);
  for (const auto& name : cfg.peft.target_modules) check_used("target_modules", name);
  return out;
}

inline NemoLoraInfo Summary(const std::vector<Pair>& pairs, float scale) {
  NemoLoraInfo info;
  info.scale = scale;
  info.registered_modules = int(pairs.size());
  for (const auto& p : pairs) info.rank = std::max(info.rank, p.module.rank);
  return info;
}

// Reads the values of one pair. Both matrices must be finite, also when the module is inactive.
inline void ReadValues(Pair& p, const uint8_t* payload) {
  NemoLoraModule& m = p.module;
  const size_t rank = size_t(m.rank), in = size_t(m.shape.in), width = size_t(m.shape.out);
  const bool a_zero = peft_lora_detail::ScanFiniteAndCheckZero(payload + p.a.off0, rank * in, "BF16", p.a_name);
  const bool b_zero = peft_lora_detail::ScanFiniteAndCheckZero(payload + p.b.off0, width * rank, "BF16", p.b_name);
  m.active = !a_zero && !b_zero;
  if (!m.active) return;
  m.a.resize(rank * in);
  std::memcpy(m.a.data(), payload + p.a.off0, m.a.size() * sizeof(uint16_t));
  m.b.resize(rank * width);
  for (size_t o = 0; o < width; ++o)
    for (size_t k = 0; k < rank; ++k)
      std::memcpy(&m.b[k * width + o], payload + p.b.off0 + (o * rank + k) * sizeof(uint16_t), sizeof(uint16_t));
}

// The digest covers the adapter as used, so JSON spelling and tensor order do not change it.
inline std::string CanonicalDigest(const std::vector<Pair>& pairs, bool use_rslora, const uint8_t* payload) {
  using namespace peft_lora_detail;
  Sha256 h;
  HashString(h, "crucible_nemochonk_peft_lora_v1");
  HashU32(h, use_rslora ? 1u : 0u);
  HashU32(h, uint32_t(pairs.size()));
  for (const auto& p : pairs) {
    HashU32(h, uint32_t(p.module.layer));
    HashU32(h, uint32_t(p.module.target));
    HashU32(h, uint32_t(p.module.shape.in));
    HashU32(h, uint32_t(p.module.shape.out));
    HashU32(h, uint32_t(p.module.rank));
    HashU64(h, std::bit_cast<uint64_t>(p.module.alpha));
    h.Update(payload + p.a.off0, size_t(p.a.off1 - p.a.off0));
    h.Update(payload + p.b.off0, size_t(p.b.off1 - p.b.off0));
  }
  return h.HexDigest();
}

inline std::string RuntimeDigest(const std::string& sha256, float scale) {
  static constexpr std::string_view kDomain = "crucible_nemochonk_peft_lora_runtime_v1";
  Sha256 h;
  h.Update(reinterpret_cast<const uint8_t*>(kDomain.data()), kDomain.size());
  h.Update(reinterpret_cast<const uint8_t*>(sha256.data()), sha256.size());
  peft_lora_detail::HashU32(h, std::bit_cast<uint32_t>(scale));
  return h.HexDigest();
}

// One arena: the rank buffer, the raw input copy for W1 in fused decode, then A and B of each module.
struct Placement {
  uint64_t raw = 0, weights = 0, bytes = 0;
};
template <class Modules, class Use>
inline Placement PlanArena(const Modules& modules, int rows, Use use) {
  if (rows < 1 || rows > (1 << 20)) Reject("invalid row limit");
  Placement plan;
  int rank = 0;
  bool w1 = false;
  uint64_t weights = 0;
  for (const NemoLoraModule& m : modules) {
    if (!use(m)) continue;
    rank = std::max(rank, m.rank);
    w1 |= m.target == LoraTarget::kW1;
    for (const int width : {m.shape.in, m.shape.out}) weights += Aligned(uint64_t(m.rank) * uint64_t(width) * sizeof(uint16_t));
  }
  if (!rank) return plan;
  const uint64_t groups = uint64_t(rows + kLoraMidRows - 1) / kLoraMidRows;
  plan.raw = Aligned(groups * kLoraMidRows * uint64_t(rank) * sizeof(float));
  plan.weights = plan.raw + (w1 ? Aligned(uint64_t(kLoraDecodeRows) * kWidth * sizeof(float)) : 0);
  plan.bytes = plan.weights + weights;
  return plan;
}

// The shared loader throws std::invalid_argument; preserve FatalError for device failures and map OOM to capacity refusal.
template <class F>
inline auto Guard(F run) {
  try {
    return run();
  } catch (const crucible::FatalError&) {
    throw;
  } catch (const std::bad_alloc& e) {
    throw NemoLoraCapacityError(std::string("NemoChonk LoRA: ") + e.what());
  } catch (const NemoLoraError&) {
    throw;
  } catch (const std::exception& e) {
    throw NemoLoraError(std::string("NemoChonk LoRA: ") + e.what());
  }
}

}  // namespace nemo_lora_detail

// Checks the directory (DIR or DIR/peft), adapter_config.json, the safetensors header and the scale. It reads no
// weights, so the digests stay empty, active_modules stays 0 and estimated_bytes counts every registered module.
inline NemoLoraInfo InspectNemoLora(const std::string& lora_dir, float lora_scale = 1.0f, int max_prompt_rows = 16384) {
  using namespace nemo_lora_detail;
  return Guard([&] {
    const auto dir = peft_lora_detail::OpenAdapterDir(lora_dir);
    const auto json = peft_lora_detail::ReadRegularFileAt(dir.Fd(), "adapter_config.json", 2, kPeftLoraMaxConfigBytes);
    const auto cfg = ParseConfig({reinterpret_cast<const char*>(json.data()), json.size()});
    const auto header = peft_lora_detail::ReadSafetensorsHeaderAt(dir.Fd(), "adapter_model.safetensors");
    const auto pairs = PlanModules(cfg, peft_lora_detail::ParseSafetensorsHeader(header.json, header.payload_bytes),
                                   header.payload_bytes, lora_scale);
    NemoLoraInfo info = Summary(pairs, lora_scale);
    std::vector<NemoLoraModule> modules;
    for (const auto& p : pairs) modules.push_back(p.module);
    info.estimated_bytes = PlanArena(modules, max_prompt_rows, [](const NemoLoraModule&) { return true; }).bytes;
    return info;
  });
}

// Reads and checks a whole adapter. estimated_bytes counts the active modules, which is what PlaceNemoLora allocates.
inline NemoLoraHost LoadNemoLoraHost(const std::string& lora_dir, float lora_scale, int max_prompt_rows) {
  using namespace nemo_lora_detail;
  return Guard([&] {
    const auto dir = peft_lora_detail::OpenAdapterDir(lora_dir);
    const auto json = peft_lora_detail::ReadRegularFileAt(dir.Fd(), "adapter_config.json", 2, kPeftLoraMaxConfigBytes);
    const auto cfg = ParseConfig({reinterpret_cast<const char*>(json.data()), json.size()});
    const auto file = peft_lora_detail::ReadRegularFileAt(dir.Fd(), "adapter_model.safetensors", 8, kPeftLoraMaxWeightsBytes);
    const uint64_t header = peft_lora_detail::CheckedHeaderLength(file.data(), file.size());
    const uint8_t* payload = file.data() + 8 + header;
    const uint64_t payload_bytes = file.size() - 8 - header;
    auto pairs = PlanModules(
        cfg, peft_lora_detail::ParseSafetensorsHeader({reinterpret_cast<const char*>(file.data()) + 8, size_t(header)},
                                                      payload_bytes),
        payload_bytes, lora_scale);
    NemoLoraHost host;
    host.info = Summary(pairs, lora_scale);
    for (auto& p : pairs) ReadValues(p, payload);
    host.info.sha256 = CanonicalDigest(pairs, cfg.peft.use_rslora, payload);
    for (auto& p : pairs) {
      host.info.active_modules += p.module.active;
      host.modules.push_back(std::move(p.module));
    }
    if (host.info.active_modules) host.info.runtime_fp = RuntimeDigest(host.info.sha256, lora_scale);
    host.info.estimated_bytes =
        PlanArena(host.modules, max_prompt_rows, [](const NemoLoraModule& m) { return m.active; }).bytes;
    return host;
  });
}

// Buf is the engine Buffer: device memory in a HIP build, host memory in a CPU build.
template <class Buf>
struct NemoLoraArena {
  Buf storage;
  std::array<LoraLayer, kPattern.size()> layers{};
  float* mid = nullptr;    // rank results of up to `rows` rows
  float* raw_x = nullptr;  // [kLoraDecodeRows, kWidth], only with an active W1 module
  int rows = 0;
  int max_rank = 0;        // largest active rank placed in this arena
};

// Returns null for an adapter without an active module. Throws NemoLoraCapacityError if memory is unavailable;
// the caller keeps its old state. Uploads each active tensor directly to avoid a third staging copy in UMA.
template <class Buf>
inline std::unique_ptr<NemoLoraArena<Buf>> PlaceNemoLora(const NemoLoraHost& host, int rows) {
  using namespace nemo_lora_detail;
  return Guard([&]() -> std::unique_ptr<NemoLoraArena<Buf>> {
    const auto active = [](const NemoLoraModule& m) { return m.active; };
    for (const NemoLoraModule& m : host.modules) {
      if (!m.active) continue;
      if (m.rank <= 0 || m.shape.in <= 0 || m.shape.out <= 0 ||
          m.a.size() != size_t(m.rank) * size_t(m.shape.in) || m.b.size() != size_t(m.rank) * size_t(m.shape.out)) {
        Reject("active LoRA module has inconsistent tensor dimensions");
      }
    }
    const Placement plan = PlanArena(host.modules, rows, active);
    if (!plan.bytes) return nullptr;
    auto out = std::make_unique<NemoLoraArena<Buf>>();
    if (!out->storage.TryAllocate(size_t(plan.bytes)))
      throw NemoLoraCapacityError("NemoChonk LoRA: cannot allocate " + std::to_string(plan.bytes) +
                                  " bytes for the adapter");
    auto* base = reinterpret_cast<uint8_t*>(out->storage.Data());
    out->rows = rows;
    out->mid = reinterpret_cast<float*>(base);
    if (plan.weights > plan.raw) out->raw_x = reinterpret_cast<float*>(base + plan.raw);
    uint64_t at = 0;
    const auto put = [&](const std::vector<uint16_t>& values) {
      const size_t bytes = values.size() * sizeof(uint16_t);
      uint8_t* dst = base + plan.weights + at;
      Buf::Upload(dst, values.data(), bytes);
      at += Aligned(bytes);
      return reinterpret_cast<const uint16_t*>(dst);
    };
    for (const NemoLoraModule& m : host.modules) {
      if (!m.active) continue;
      out->max_rank = std::max(out->max_rank, m.rank);
      LoraView& v = out->layers[size_t(m.layer)][m.target];
      v.a = put(m.a);
      v.b = put(m.b);
      v.in = m.shape.in;
      v.out = m.shape.out;
      v.rank = m.rank;
      v.eff = m.eff;
    }
    return out;
  });
}

// Index into the rank buffer, also for the device kernels. Groups of eight rows keep the values of one rank next to each other.
constexpr size_t LoraMidIndex(int row, int k, int rank) {
  return (size_t(row / kLoraMidRows) * size_t(rank) + size_t(k)) * kLoraMidRows + size_t(row % kLoraMidRows);
}

// Host reference. It adds in the order of kernels/lora.h, so the results match the device bit for bit: 32 lanes of every
// 256 inputs (8 contiguous elements per lane), then a pairwise sum over the lanes.
inline void LoraProjectACpu(const float* x, int rows, const LoraView& v, float* mid) {
  for (int r = 0; r < rows; ++r) {
    const float* row = x + size_t(r) * size_t(v.in);
    for (int k = 0; k < v.rank; ++k) {
      const uint16_t* a = v.a + size_t(k) * size_t(v.in);
      float lanes[32]{};
      for (int base = 0; base < v.in; base += 256)
        for (int l = 0; l < 32; ++l) {
          const int col0 = base + 8 * l;
          for (int c = 0; c < 8; ++c) {
            const int j = col0 + c;
            if (j >= v.in) break;
            lanes[l] = fmaf(nemo_lora_detail::RoundBfHost(row[j]), nemo_lora_detail::UnpackBfHost(a[j]), lanes[l]);
          }
        }
      for (int d = 16; d; d /= 2)
        for (int l = 0; l < d; ++l) lanes[l] += lanes[l + d];
      mid[LoraMidIndex(r, k, v.rank)] = lanes[0] * v.eff;
    }
  }
}
inline void LoraAddBCpu(const float* mid, int rows, const LoraView& v, float* y, bool round = true) {
  for (int r = 0; r < rows; ++r)
    for (int o = 0; o < v.out; ++o) {
      float sum = 0.f;
      for (int k = 0; k < v.rank; ++k)
        sum = fmaf(mid[LoraMidIndex(r, k, v.rank)],
                   nemo_lora_detail::UnpackBfHost(v.b[size_t(k) * size_t(v.out) + size_t(o)]), sum);
      float& dst = y[size_t(r) * size_t(v.out) + size_t(o)];
      dst = round ? nemo_lora_detail::RoundBfHost(dst + sum) : dst + sum;
    }
}

// The host side of NemoLoraRun. kernels/lora.h has the device side.
struct LoraHostExec {
  template <bool Activate, class Input>
  static void Project(const Input* x, int rows, const LoraView& v, float* mid, const uint16_t* = nullptr) {
    static_assert(!Activate, "the host forward pass applies the activation itself");
    LoraProjectACpu(x, rows, v, mid);
  }
  static void ProjectPair(const float* x, int rows, const LoraView& v0, float* mid0, const LoraView& v1, float* mid1) {
    LoraProjectACpu(x, rows, v0, mid0);
    LoraProjectACpu(x, rows, v1, mid1);
  }
  template <bool Round>
  static void Add(const float* mid, int rows, const LoraView& v, float* y) {
    LoraAddBCpu(mid, rows, v, y, Round);
  }
};

// The adapter of one model, and its modules in the sublayer that runs now. A forward path calls Begin for a target pass,
// then Enter and Leave around each sublayer. Outside a sublayer no module is on, so the drafter never uses an adapter.
template <class Buf, class Exec>
class NemoLoraRun {
  // Fused decode projects the routed input of a MoE layer with the mixer before it, so a pass also knows the next layer.
  struct Pass {
    const LoraLayer* cur = nullptr;
    const LoraLayer* next = nullptr;
    std::array<int, kLoraTargets> cur_rows{}, next_rows{};
  };

 public:
  // Restores the sublayer of an outer pass: a layer pause can run another pass.
  class Scope {
   public:
    explicit Scope(Pass& slot) noexcept : slot_(slot), prev_(std::exchange(slot, {})) {}
    ~Scope() { slot_ = prev_; }
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;

   private:
    Pass& slot_;
    const Pass prev_;
  };

  // `rows` is the longest pass. Must run before the first pass; a failed load leaves the model as it was.
  void Load(const std::string& dir, float scale, int rows) {
    if (passed_) throw NemoLoraError("NemoChonk LoRA: cannot load an adapter after inference has started");
    if (info_.loaded()) throw NemoLoraError("NemoChonk LoRA: an adapter is already loaded");
    NemoLoraHost host = LoadNemoLoraHost(dir, scale, rows);
    arena_ = PlaceNemoLora<Buf>(host, rows);
    info_ = std::move(host.info);
  }
  const NemoLoraInfo& Info() const noexcept { return info_; }
  // Any active module at a sublayer, independent of the pass.
  bool At(size_t layer) const noexcept { return arena_ && arena_->layers[layer].Any(); }

  [[nodiscard]] Scope Begin() noexcept {
    passed_ = true;
    return Scope(pass_);
  }
  void Enter(size_t layer) noexcept {
    if (!arena_) return;
    pass_.cur = &arena_->layers[layer];
    pass_.next = layer + 1 < kPattern.size() ? &arena_->layers[layer + 1] : nullptr;
    pass_.cur_rows = std::exchange(pass_.next_rows, {});
  }
  // A path that skips a module, or applies it twice, gives plausible but wrong text. Each module must see every row once.
  void Leave(int rows) {
    if (!pass_.cur) return;
    for (size_t t = 0; t < pass_.cur_rows.size(); ++t)
      if (pass_.cur_rows[t] != (pass_.cur->views[t] ? rows : 0))
        throw std::runtime_error("NemoChonk: a forward path missed rows of a LoRA module");
    pass_.cur = pass_.next = nullptr;
  }

  bool On(LoraTarget t) const noexcept { return pass_.cur && (*pass_.cur)[t]; }
  bool Dense() const noexcept { return On(LoraTarget::kW1) || On(LoraTarget::kW2); }
  bool Any() const noexcept { return pass_.cur && pass_.cur->Any(); }
  bool NextDown() const noexcept { return pass_.next && (*pass_.next)[LoraTarget::kDown]; }
  // [kLoraDecodeRows, kWidth] for the W1 input of a fused pass. Null without an active W1 module.
  float* RawX() const noexcept { return arena_ ? arena_->raw_x : nullptr; }

  // Adds one module to y. x is the projection input before any MX preparation.
  template <bool Round = true, class Input>
  void Add(LoraTarget t, const Input* x, float* y, int rows) {
    if (!On(t)) return;
    Project<false>((*pass_.cur)[t], x, rows);
    Exec::template Add<Round>(arena_->mid, rows, (*pass_.cur)[t], y);
    pass_.cur_rows[size_t(t)] += rows;
  }
  void AddQkv(const float* x, float* q, float* k, float* v, int rows) {
    if (On(LoraTarget::kQ) && On(LoraTarget::kV) && !On(LoraTarget::kK) && rows > 1) {
      const LoraView& vq = (*pass_.cur)[LoraTarget::kQ];
      const LoraView& vv = (*pass_.cur)[LoraTarget::kV];
      if (vq.rank <= 8 && vv.rank <= 8 && vq.rank + vv.rank <= arena_->max_rank) {
        if (rows > arena_->rows) throw std::runtime_error("NemoChonk: a pass exceeds the LoRA rank buffer");
        const size_t groups = size_t(rows + kLoraMidRows - 1) / kLoraMidRows;
        float* mid0 = arena_->mid;
        float* mid1 = arena_->mid + groups * kLoraMidRows * size_t(vq.rank);
        Exec::ProjectPair(x, rows, vq, mid0, vv, mid1);
        Exec::template Add<true>(mid0, rows, vq, q);
        Exec::template Add<true>(mid1, rows, vv, v);
        pass_.cur_rows[size_t(LoraTarget::kQ)] += rows;
        pass_.cur_rows[size_t(LoraTarget::kV)] += rows;
        return;
      }
    }
    Add(LoraTarget::kQ, x, q, rows);
    Add(LoraTarget::kK, x, k, rows);
    Add(LoraTarget::kV, x, v, rows);
  }
  // The W2 input is gone when W2 has its result, so read it first. No other module may run in between.
  template <bool Activate>
  void W2In(const float* x, int rows, const uint16_t* act_lut = nullptr) {
    if (On(LoraTarget::kW2)) Project<Activate>((*pass_.cur)[LoraTarget::kW2], x, rows, act_lut);
  }
  void W2Out(float* y, int rows) {
    if (!On(LoraTarget::kW2)) return;
    Exec::template Add<true>(arena_->mid, rows, (*pass_.cur)[LoraTarget::kW2], y);
    pass_.cur_rows[size_t(LoraTarget::kW2)] += rows;
  }
  // The routed down projection of the next sublayer. Its result stays unrounded, as in the base model.
  void AddNextDown(const float* x, float* y, int rows) {
    if (!NextDown()) return;
    Project<false>((*pass_.next)[LoraTarget::kDown], x, rows);
    Exec::template Add<false>(arena_->mid, rows, (*pass_.next)[LoraTarget::kDown], y);
    pass_.next_rows[size_t(LoraTarget::kDown)] += rows;
  }

 private:
  template <bool Activate, class Input>
  void Project(const LoraView& v, const Input* x, int rows, const uint16_t* act_lut = nullptr) {
    if (rows < 1 || rows > arena_->rows) throw std::runtime_error("NemoChonk: a pass exceeds the LoRA rank buffer");
    Exec::template Project<Activate>(x, rows, v, arena_->mid, act_lut);
  }

  std::unique_ptr<NemoLoraArena<Buf>> arena_;  // null without an active module
  NemoLoraInfo info_;
  Pass pass_;
  bool passed_ = false;
};

}  // namespace crucible::nemochonk
