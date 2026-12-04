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
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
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
inline constexpr size_t kLoopMaxFileBytes = size_t(1024) << 20;  // 1 GiB safety cap

// Triangular (total_passes, pass) slot index for 2 <= total_passes <= max_passes, 1 <= pass < total_passes.
// Pre-folded gates depend on both pass_idx = pass - 1 and rem_idx = total_passes - 1 - pass.
inline int LoopPassSlotCount(int max_passes) {
  return (max_passes >= 2) ? (max_passes * (max_passes - 1) / 2) : 0;
}

inline int LoopPassSlot(int total_passes, int pass) {
  return (total_passes - 2) * (total_passes - 1) / 2 + (pass - 1);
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

// Parse optional nested loop_config or top-level keys from sidecar JSON.
inline void ParseConfigObject(st::Scanner& sc, std::string_view text, LoopAdapterConfig& cfg, bool allow_nested) {
  sc.Expect('{');
  while (!sc.Peek('}')) {
    const std::string key = sc.Str();
    sc.Expect(':');
    if (allow_nested && key == "loop_config" && sc.Peek('{')) {
      ParseConfigObject(sc, text, cfg, false);
    } else if (key == "core_start") {
      cfg.core_start = (int)sc.Int();
    } else if (key == "core_end") {
      cfg.core_end = (int)sc.Int();
    } else if (key == "coda_lora_layers") {
      cfg.coda_lora_layers = (int)sc.Int();
    } else if (key == "max_trained_passes" || key == "T_max" || key == "t_max") {
      cfg.t_max = (int)sc.Int();
    } else if (key == "lora_alpha") {
      sc.Ws();
      const size_t start = sc.pos();
      sc.Skip();
      const std::string tok(text.substr(start, sc.pos() - start));
      if (tok != "null") cfg.lora_alpha = std::stof(tok);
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

inline void LoadSidecarJson(const std::string& safetensors_path, LoopAdapterConfig& cfg) {
  std::string jpath = safetensors_path;
  const size_t dot = jpath.rfind(".safetensors");
  if (dot == std::string::npos || dot + 12 != jpath.size()) return;
  jpath.replace(dot, 12, ".json");
  std::ifstream jf(jpath);
  if (!jf) return;
  const std::string text((std::istreambuf_iterator<char>(jf)), std::istreambuf_iterator<char>());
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
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) Reject("cannot open " + path + ": " + std::strerror(errno));
  const std::streamoff fsize = f.tellg();
  if (fsize < 8 || uint64_t(fsize) > kLoopMaxFileBytes) Reject("file size out of range: " + path);
  f.seekg(0);
  uint64_t hlen = 0;
  f.read(reinterpret_cast<char*>(&hlen), 8);
  if (!f || hlen == 0 || hlen > uint64_t(fsize) - 8) Reject("invalid safetensors header length in " + path);
  std::string hdr((size_t)hlen, '\0');
  f.read(hdr.data(), (std::streamsize)hlen);
  if (!f) Reject("truncated safetensors header in " + path);

  const uint64_t data_base = 8ull + hlen;
  const uint64_t payload_bytes = uint64_t(fsize) - data_base;

  struct Entry {
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t off0 = 0, off1 = 0;
  };
  std::map<std::string, Entry> entries;
  try {
    st::Scanner sc(hdr, path, true);
    sc.Expect('{');
    while (!sc.Peek('}')) {
      const std::string name = sc.Str();
      sc.Expect(':');
      if (name == "__metadata__") {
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
        if (key == "dtype") { e.dtype = sc.Str(); fields |= 1; }
        else if (key == "shape") { e.shape = sc.IntArray(); fields |= 2; }
        else if (key == "data_offsets") {
          const auto offs = sc.IntArray();
          if (offs.size() != 2 || offs[0] < 0 || offs[1] < offs[0] || uint64_t(offs[1]) > payload_bytes)
            Reject("invalid data_offsets for " + name);
          e.off0 = uint64_t(offs[0]);
          e.off1 = uint64_t(offs[1]);
          fields |= 4;
        } else {
          sc.Skip();
        }
        sc.Separator('}');
      }
      sc.Expect('}');
      if (fields != 7) Reject("missing dtype/shape/data_offsets for " + name);
      entries.emplace(name, std::move(e));
      sc.Separator('}');
    }
    sc.Expect('}');
    sc.Finish();
  } catch (const std::runtime_error& e) {
    Reject(std::string("malformed safetensors header: ") + e.what());
  }

  std::map<std::string, LoopHostTensor> out;
  std::vector<uint8_t> raw;
  for (const auto& [name, e] : entries) {
    uint64_t nelem = 1;
    for (int64_t d : e.shape) {
      if (d < 0) Reject("negative dimension in " + name);
      nelem *= uint64_t(d);
    }
    const uint64_t nbytes = e.off1 - e.off0;
    raw.resize((size_t)nbytes);
    f.seekg((std::streamoff)(data_base + e.off0), std::ios::beg);
    f.read(reinterpret_cast<char*>(raw.data()), (std::streamsize)nbytes);
    if (!f) Reject("truncated tensor payload for " + name);

    LoopHostTensor ht;
    ht.shape = e.shape;
    ht.data.resize((size_t)nelem);
    if (e.dtype == "F32") {
      if (nbytes != nelem * 4) Reject("F32 byte mismatch for " + name);
      std::memcpy(ht.data.data(), raw.data(), (size_t)nbytes);
    } else if (e.dtype == "BF16") {
      if (nbytes != nelem * 2) Reject("BF16 byte mismatch for " + name);
      const auto* src = reinterpret_cast<const uint16_t*>(raw.data());
      for (uint64_t i = 0; i < nelem; ++i) ht.data[(size_t)i] = Bf16ToF32(src[i]);
    } else if (e.dtype == "F16") {
      if (nbytes != nelem * 2) Reject("F16 byte mismatch for " + name);
      const auto* src = reinterpret_cast<const uint16_t*>(raw.data());
      for (uint64_t i = 0; i < nelem; ++i) ht.data[(size_t)i] = F16ToF32(src[i]);
    } else {
      Reject("unsupported dtype " + e.dtype + " for " + name);
    }
    for (float v : ht.data) {
      if (!std::isfinite(v)) Reject("non-finite value in " + name);
    }
    out.emplace(name, std::move(ht));
  }
  return out;
}

inline LoopHostLora FoldLora(const std::map<std::string, LoopHostTensor>& tensors, const std::string& pfx,
                             float lora_alpha, int p_idx, int rem_idx, bool per_pass, int max_slot) {
  const auto ita = tensors.find(pfx + ".lora_a");
  const auto itb = tensors.find(pfx + ".lora_b");
  if (ita == tensors.end() || itb == tensors.end()) return {};
  const auto& ta = ita->second;
  const auto& tb = itb->second;
  if (ta.shape.size() != 2 || tb.shape.size() != 2 || ta.shape[0] != tb.shape[1])
    Reject("invalid LoRA shape for " + pfx);
  const int rank = (int)ta.shape[0];
  const int in_dim = (int)ta.shape[1];
  const int out_dim = (int)tb.shape[0];
  if (rank <= 0 || rank > kLoopMaxRank) Reject("unsupported LoRA rank for " + pfx);

  const float scale = (lora_alpha > 0.f) ? (lora_alpha / float(rank)) : 1.f;
  std::vector<float> gate((size_t)rank, 1.f);
  if (per_pass && p_idx >= 0 && rem_idx >= 0) {
    const auto itp = tensors.find(pfx + ".pass_delta");
    const auto itr = tensors.find(pfx + ".rem_delta");
    if (itp != tensors.end() && itr != tensors.end() && itp->second.shape.size() == 2 &&
        itp->second.shape[1] == rank) {
      const int ns = (int)itp->second.shape[0];
      const int pi = ClampSlot(p_idx, ns, max_slot);
      const int ri = ClampSlot(rem_idx, ns, max_slot);
      for (int r = 0; r < rank; ++r) {
        gate[(size_t)r] += itp->second.data[(size_t)pi * (size_t)rank + (size_t)r] +
                           itr->second.data[(size_t)ri * (size_t)rank + (size_t)r];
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

  LoopAdapterConfig cfg;
  cfg.max_passes = max_passes;
  cfg.cd_omega = cd_omega;
  loop_detail::LoadSidecarJson(safetensors_path, cfg);

  if (cfg.core_start < 0 || cfg.core_end <= cfg.core_start || cfg.core_end > kLayers)
    Reject("invalid core range");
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
    if ((int)ns_w.data.size() != kWide || (int)na_w.data.size() != kWide || ea.shape.size() != 2 ||
        ea.shape[1] != 2 * kWide || eb.shape.size() != 2 || eb.shape[0] != kWide || eb.shape[1] != ea.shape[0])
      Reject("workspace_entry tensor shape mismatch");
    out.cfg.entry_rank = (int)ea.shape[0];
    if (out.cfg.entry_rank <= 0 || out.cfg.entry_rank > kLoopMaxRank) Reject("workspace_entry rank out of range");

    out.workspace_entry.norm_s_w = ns_w.data;
    out.workspace_entry.norm_a_w = na_w.data;
    out.workspace_entry.entry_a = ea.data;
    out.workspace_entry.entry_b = eb.data;
    out.workspace_entry.gs_eff.resize((size_t)n_slots);
    out.workspace_entry.gm_eff.resize((size_t)n_slots);

    const auto it_gsp = tensors.find("workspace_entry.g_state_pass");
    const auto it_gsr = tensors.find("workspace_entry.g_state_rem");
    const auto it_gmp = tensors.find("workspace_entry.g_mix_pass");
    const auto it_gmr = tensors.find("workspace_entry.g_mix_rem");
    for (int total_p = 2; total_p <= max_passes; ++total_p) {
      for (int p = 1; p < total_p; ++p) {
        const int slot = LoopPassSlot(total_p, p);
        const int p_idx = p - 1;
        const int rem_idx = total_p - 1 - p;
        std::vector<float> gs = gsb.data;
        std::vector<float> gm = gmb.data;
        if (cfg.per_pass_conditioning && it_gsp != tensors.end() && it_gsr != tensors.end() &&
            it_gmp != tensors.end() && it_gmr != tensors.end()) {
          const int nsl = (int)it_gsp->second.shape[0];
          const int pi = ClampSlot(p_idx, nsl, max_slot);
          const int ri = ClampSlot(rem_idx, nsl, max_slot);
          for (int j = 0; j < kWide; ++j) {
            gs[(size_t)j] += it_gsp->second.data[(size_t)pi * kWide + (size_t)j] +
                             it_gsr->second.data[(size_t)ri * kWide + (size_t)j];
            gm[(size_t)j] += it_gmp->second.data[(size_t)pi * kWide + (size_t)j] +
                             it_gmr->second.data[(size_t)ri * kWide + (size_t)j];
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
    if ((int)nw.data.size() != kWide || ma.shape.size() != 2 || ma.shape[1] != kWide || mb.shape.size() != 2 ||
        mb.shape[0] != kWide || mb.shape[1] != ma.shape[0])
      Reject("mixer shape mismatch at core_step " + std::to_string(i));
    out.cfg.mixer_rank = (int)ma.shape[0];
    if (out.cfg.mixer_rank <= 0 || out.cfg.mixer_rank > kLoopMaxRank) Reject("mixer rank out of range");

    auto& mx = out.mixers[(size_t)i];
    mx.norm_w = nw.data;
    mx.mix_a = ma.data;
    mx.mix_b = mb.data;
    mx.g_eff.resize((size_t)n_slots);
    mx.dk_eff.resize((size_t)n_slots);
    const auto it_gp = tensors.find(pfx + "gamma_pass");
    const auto it_gr = tensors.find(pfx + "gamma_rem");
    const auto it_dp = tensors.find(pfx + "dkappa_pass");
    const auto it_dr = tensors.find(pfx + "dkappa_rem");
    for (int total_p = 2; total_p <= max_passes; ++total_p) {
      for (int p = 1; p < total_p; ++p) {
        const int slot = LoopPassSlot(total_p, p);
        const int p_idx = p - 1;
        const int rem_idx = total_p - 1 - p;
        std::vector<float> gv = gm.data;
        std::vector<float> dv = dk.data;
        if (cfg.per_pass_conditioning && it_gp != tensors.end() && it_gr != tensors.end() &&
            it_dp != tensors.end() && it_dr != tensors.end()) {
          const int nsl = (int)it_gp->second.shape[0];
          const int pi = ClampSlot(p_idx, nsl, max_slot);
          const int ri = ClampSlot(rem_idx, nsl, max_slot);
          for (int j = 0; j < kWide; ++j) {
            gv[(size_t)j] += it_gp->second.data[(size_t)pi * kWide + (size_t)j] +
                             it_gr->second.data[(size_t)ri * kWide + (size_t)j];
            dv[(size_t)j] += it_dp->second.data[(size_t)pi * kWide + (size_t)j] +
                             it_dr->second.data[(size_t)ri * kWide + (size_t)j];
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
          LoopHostLora folded = loop_detail::FoldLora(
              tensors, lpfx + LoopTargetSuffix((LoopTarget)t), cfg.lora_alpha, p_idx, rem_idx,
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
      LoopHostLora folded = loop_detail::FoldLora(
          tensors, cpfx + LoopTargetSuffix((LoopTarget)t), cfg.lora_alpha, -1, -1, false, max_slot);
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
