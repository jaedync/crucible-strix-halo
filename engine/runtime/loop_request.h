// Per-request looped adapter configuration and capabilities (CRUCIBLE_LOOP_ADAPTER).
// Single switch syntax: PATH[,mode=request|all][,request][,passes=2..8][,omega=FLOAT].
// Integrates with Architecture 3 AddonPipeline (AddonSet / DeriveAddonTenant / AddonLoopStateLayer).
#pragma once

#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "../gfx1151/limits.h"
#include "../model/flashnext/geometry.h"
#include "../switches.h"
#include "addon_pipeline.h"
#include "sha256.h"
#include "tenant.h"

namespace crucible {

// Base key for extra pass state slots in SequenceState::qc / gstate / ghist / gpend.
// Disjoint from base layers [0..47] and MTP (kLayers == 48).
inline constexpr int kLoopStateBase = kAddonLoopStateBase;

inline int LoopStateLayer(int physical_layer, int pass, int core_start = kAddonDefaultCoreStart,
                          int core_end = kAddonDefaultCoreEnd) {
  if (pass <= 0) return physical_layer;
  const int core_len = core_end - core_start;
  return kLoopStateBase + (pass - 1) * core_len + (physical_layer - core_start);
}

inline constexpr int kMaxLoopPoolBanks = kMaxStreams * (kAddonMaxLoopPasses - 1);
inline constexpr int kMinLoopCtx = 128;
inline constexpr int kMaxLoopCtx = 1048576;

struct LoopAdapterSwitch {
  bool enabled = false;
  std::string path;
  bool request_mode = false;
  int max_passes = 2;
  float cd_omega = 0.0f;
  // Pooled pass-bank mode (0 = legacy eager per-slot extra buffers).
  int pool_banks = 0;
  // Optional context cap for extra loop pass banks (0 = full engine context).
  int loop_ctx = 0;
};

// Parses CRUCIBLE_LOOP_ADAPTER:
//   PATH[,mode=request|all][,request][,passes=2..8][,omega=FLOAT][,banks=1..56][,loop_ctx=128..1048576]
// Empty or null returns enabled=false. Rejects unknown options, duplicate keys,
// empty path, passes outside [2, 8], non-finite omega, banks/loop_ctx without mode=request,
// banks outside [1, 56], or loop_ctx outside [128, 1048576] or not a multiple of 128.
inline LoopAdapterSwitch ParseLoopAdapterSwitch(const char* raw) {
  LoopAdapterSwitch cfg;
  if (!raw || *raw == '\0') return cfg;
  const std::string_view input(raw);
  bool saw_mode = false, saw_passes = false, saw_omega = false, saw_banks = false, saw_loop_ctx = false;

  size_t pos = 0;
  bool first = true;
  while (pos <= input.size()) {
    const size_t comma = input.find(',', pos);
    const std::string_view tok = comma == std::string_view::npos ? input.substr(pos) : input.substr(pos, comma - pos);
    if (first) {
      if (tok.empty()) throw std::invalid_argument("CRUCIBLE_LOOP_ADAPTER path must not be empty");
      cfg.path = std::string(tok);
      cfg.enabled = true;
      first = false;
    } else {
      if (tok.empty()) throw std::invalid_argument("CRUCIBLE_LOOP_ADAPTER contains an empty option");
      if (tok == "request" || tok == "mode=request") {
        if (saw_mode) throw std::invalid_argument("CRUCIBLE_LOOP_ADAPTER duplicate mode option");
        cfg.request_mode = true;
        saw_mode = true;
      } else if (tok == "all" || tok == "mode=all") {
        if (saw_mode) throw std::invalid_argument("CRUCIBLE_LOOP_ADAPTER duplicate mode option");
        cfg.request_mode = false;
        saw_mode = true;
      } else if (tok.rfind("passes=", 0) == 0) {
        if (saw_passes) throw std::invalid_argument("CRUCIBLE_LOOP_ADAPTER duplicate passes option");
        const std::string val_str(tok.substr(7));
        if (val_str.empty()) throw std::invalid_argument("CRUCIBLE_LOOP_ADAPTER passes must be in [2, 8]");
        char* end = nullptr;
        const long val = std::strtol(val_str.c_str(), &end, 10);
        if (end == val_str.c_str() || *end != '\0' || val < 2 || val > kAddonMaxLoopPasses)
          throw std::invalid_argument("CRUCIBLE_LOOP_ADAPTER passes must be an integer in [2, 8]");
        cfg.max_passes = int(val);
        saw_passes = true;
      } else if (tok.rfind("omega=", 0) == 0) {
        if (saw_omega) throw std::invalid_argument("CRUCIBLE_LOOP_ADAPTER duplicate omega option");
        const std::string val_str(tok.substr(6));
        if (val_str.empty()) throw std::invalid_argument("CRUCIBLE_LOOP_ADAPTER omega must be a finite float");
        char* end = nullptr;
        const float val = std::strtof(val_str.c_str(), &end);
        if (end == val_str.c_str() || *end != '\0' || !std::isfinite(val))
          throw std::invalid_argument("CRUCIBLE_LOOP_ADAPTER omega must be a finite float");
        cfg.cd_omega = val;
        saw_omega = true;
      } else if (tok.rfind("banks=", 0) == 0) {
        if (saw_banks) throw std::invalid_argument("CRUCIBLE_LOOP_ADAPTER duplicate banks option");
        const std::string val_str(tok.substr(6));
        if (val_str.empty()) throw std::invalid_argument("CRUCIBLE_LOOP_ADAPTER banks must be in [1, 112]");
        char* end = nullptr;
        const long val = std::strtol(val_str.c_str(), &end, 10);
        if (end == val_str.c_str() || *end != '\0' || val < 1 || val > kMaxLoopPoolBanks)
          throw std::invalid_argument("CRUCIBLE_LOOP_ADAPTER banks must be an integer in [1, 112]");
        cfg.pool_banks = int(val);
        saw_banks = true;
      } else if (tok.rfind("loop_ctx=", 0) == 0) {
        if (saw_loop_ctx) throw std::invalid_argument("CRUCIBLE_LOOP_ADAPTER duplicate loop_ctx option");
        const std::string val_str(tok.substr(9));
        if (val_str.empty()) throw std::invalid_argument("CRUCIBLE_LOOP_ADAPTER loop_ctx must be a multiple of 128 in [128, 1048576]");
        char* end = nullptr;
        const long val = std::strtol(val_str.c_str(), &end, 10);
        if (end == val_str.c_str() || *end != '\0' || val < kMinLoopCtx || val > kMaxLoopCtx || (val % 128) != 0)
          throw std::invalid_argument("CRUCIBLE_LOOP_ADAPTER loop_ctx must be a multiple of 128 in [128, 1048576]");
        cfg.loop_ctx = int(val);
        saw_loop_ctx = true;
      } else {
        throw std::invalid_argument("CRUCIBLE_LOOP_ADAPTER unknown option: " + std::string(tok));
      }
    }
    if (comma == std::string_view::npos) break;
    pos = comma + 1;
  }
  if (cfg.pool_banks > 0 && !cfg.request_mode)
    throw std::invalid_argument("CRUCIBLE_LOOP_ADAPTER banks requires mode=request");
  if (cfg.loop_ctx > 0 && !cfg.request_mode)
    throw std::invalid_argument("CRUCIBLE_LOOP_ADAPTER loop_ctx requires mode=request");
  return cfg;
}

inline LoopAdapterSwitch LoopAdapterSwitchFromEnv() {
  return ParseLoopAdapterSwitch(SwitchText("CRUCIBLE_LOOP_ADAPTER"));
}

// Extracts the safetensors file path from a CRUCIBLE_LOOP_ADAPTER switch value (before any ',option').
inline std::string LoopAdapterSwitchPath(std::string_view value) {
  const size_t comma = value.find(',');
  return std::string(comma == std::string_view::npos ? value : value.substr(0, comma));
}

// Runtime addon capability summary exposed by Engine::AddonCapabilities().
struct EngineAddonCapabilities {
  bool ablate_request = false;
  bool loop_request = false;
  int loop_max_passes = 0;
  int loop_pass_banks = 0;
  int loop_ctx = 0;

  bool SupportsLoopPasses(int passes) const noexcept {
    if (passes == 0) return true;
    if (!loop_request || passes < 1 || passes > loop_max_passes) return false;
    if (loop_pass_banks > 0 && passes >= 2 && (passes - 1) > loop_pass_banks) return false;
    return true;
  }

  bool Supports(const AddonSet& addons) const noexcept {
    if (addons.IsStock()) return true;
    if (!addons.lora_ids().empty() || addons.HasSteer()) return false;
    if (addons.HasAblate() && (!ablate_request || !addons.ablate_id().empty())) return false;
    if (addons.HasLoop() && (!SupportsLoopPasses(addons.loop_passes()) || !addons.loop_id().empty())) return false;
    return true;
  }
};

// Extra logical state layers (state_layer_id, is_qsa) required for extra_passes over [core_start, core_end).
inline std::vector<std::pair<int, bool>> LoopExtraStateLayers(int extra_passes,
                                                              int core_start = kAddonDefaultCoreStart,
                                                              int core_end = kAddonDefaultCoreEnd) {
  std::vector<std::pair<int, bool>> out;
  if (extra_passes <= 0) return out;
  for (int p = 1; p <= extra_passes; ++p) {
    for (int l = core_start; l < core_end; ++l) {
      out.emplace_back(LoopStateLayer(l, p, core_start, core_end), IsQsa(l));
    }
  }
  return out;
}

// State tenant of a looped request: sha256 of fixed tag, pass count, and base tenant.
// loop_passes == 0 (stock) keeps the unmodified tenant so existing stock caches stay valid.
// Matches DeriveAddonTenant(tenant, AddonSet{loop_passes=N}) bit for bit.
inline StateTenant LoopedTenant(const StateTenant& tenant, int loop_passes) {
  if (loop_passes <= 0) return tenant;
  const std::string tag = "crucible-loop-request-v1:" + std::to_string(loop_passes);
  Sha256 sha;
  sha.Update(reinterpret_cast<const uint8_t*>(tag.data()), tag.size());
  sha.Update(tenant.data(), tenant.size());
  return sha.Digest();
}

}  // namespace crucible
