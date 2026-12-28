// SPDX-License-Identifier: Apache-2.0
// Pure-host single-file safetensors validator and loader for NemoChonk DFlash 2 drafters.
// Supports:
//   - Dense BF16/F16/F32 checkpoints (81 tensors: tlwu, sh0wie, TensorFold)
//   - Full EXL3 mul1 checkpoints (219 tensors: abliter8-ai EXL3-8bpw, where fc, all 5 layers'
//     attention_conv/mlp_conv kernel_projection, q/k/v/o, and gate/up/down are EXL3 mul1)
//   - Mixed EXL3 mul1 + dense conv_proj checkpoints (189 tensors)
#pragma once

#include "../../exl3/host_exl3.h"
#include "dflash2_geometry.h"

#include <algorithm>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace crucible::nemochonk {

enum class NemoDFlashPackFormat {
  kDenseBf16 = 0,
  kExl3Mul1 = 1,
};

struct NemoDFlashExl3Meta {
  std::string prefix;
  int in_dim = 0;
  int out_dim = 0;
  int k = 0;  // 1..8, 15, 25, 35
  uint32_t mul1_marker = 0;
};

struct NemoDFlashSafetensorsHeader {
  uint64_t file_bytes = 0;
  uint64_t data_begin = 0;
  std::map<std::string, st::TensorInfo> tensors;
};

struct NemoDFlashPackSummary {
  NemoDFlashPackFormat format = NemoDFlashPackFormat::kDenseBf16;
  int tensor_count = 0;
  std::vector<NemoDFlashExl3Meta> exl3_linears;
};

struct NemoDFlashHostLinear {
  int in_dim = 0;
  int out_dim = 0;
  int k = 0;  // 0 = dense FP32 [out_dim, in_dim], otherwise EXL3 mul1 width code
  std::vector<float> dense;
  std::vector<uint32_t> tiles;  // Crucible column-block-major order [B, A, TileDwords(k)]
  std::vector<uint16_t> suh;    // FP16 [in_dim]
  std::vector<uint16_t> svh;    // FP16 [out_dim]

  bool IsExl3() const noexcept { return k != 0; }
};

struct NemoDFlashHostLayerWeights {
  std::vector<uint16_t> attn_conv_base, mlp_conv_base;  // BF16 [2, conv_taps, D]
  NemoDFlashHostLinear attn_conv_proj, mlp_conv_proj;   // [NC, D] (dense OR EXL3!)
  std::vector<float> input_norm, post_attn_norm;        // F32 [D]
  std::vector<float> q_norm, k_norm;                    // F32 [HD]
  NemoDFlashHostLinear q_proj, k_proj, v_proj, o_proj;
  NemoDFlashHostLinear gate_proj, up_proj, down_proj;
};

struct NemoDFlashHostWeights {
  NemoDFlashGeometry geom;
  NemoDFlashPackFormat format = NemoDFlashPackFormat::kDenseBf16;
  NemoDFlashHostLinear sel_hidden_proj;        // [R, D] (dense F16/BF16 or EXL3)
  std::vector<uint16_t> sel_pred, sel_succ;    // BF16 [V, R]
  NemoDFlashHostLinear fc;                     // [D, FeatureWidth]
  std::vector<float> hidden_norm, norm;        // F32 [D]
  std::vector<NemoDFlashHostLayerWeights> layers;
};

inline uint64_t NemoDFlashElems(const std::vector<int64_t>& shape) {
  uint64_t n = 1;
  for (int64_t d : shape) {
    if (d < 0) throw std::runtime_error("nemochonk dflash2: negative tensor dimension");
    const uint64_t ud = uint64_t(d);
    if (ud != 0 && n > std::numeric_limits<uint64_t>::max() / ud) {
      throw std::runtime_error("nemochonk dflash2: tensor element count overflow");
    }
    n *= ud;
  }
  return n;
}

// Byte size of one device buffer. Throws instead of wrapping, so a bad factor can never give a short allocation.
inline size_t NemoDFlashBufferBytes(size_t elem_bytes, std::initializer_list<int64_t> factors) {
  uint64_t n = elem_bytes;
  for (const int64_t f : factors) {
    if (f < 0 || __builtin_mul_overflow(n, uint64_t(f), &n)) {
      throw std::length_error("nemochonk dflash2: device buffer size out of range");
    }
  }
  return size_t(n);
}

inline NemoDFlashSafetensorsHeader ParseNemoDFlashSafetensorsHeader(const std::string& json, uint64_t header_len,
                                                                    uint64_t file_bytes, const std::string& origin) {
  NemoDFlashSafetensorsHeader h;
  h.file_bytes = file_bytes;
  if (header_len > std::numeric_limits<uint64_t>::max() - 8) {
    throw std::runtime_error("nemochonk dflash2: header length overflow in " + origin);
  }
  h.data_begin = 8 + header_len;
  if (h.data_begin > file_bytes) throw std::runtime_error("nemochonk dflash2: header past EOF in " + origin);
  const uint64_t data_bytes = file_bytes - h.data_begin;

  // recover: a malformed drafter must fail this load, not exit the server.
  st::Scanner s(json, origin, /*recover=*/true);
  s.Expect('{');
  while (!s.Peek('}')) {
    const std::string name = s.Str();
    s.Expect(':');
    if (name == "__metadata__") {
      s.Skip();
      s.Separator('}');
      continue;
    }
    st::TensorInfo ti;
    std::vector<int64_t> off;
    bool have_dtype = false, have_shape = false, have_off = false;
    s.Expect('{');
    while (!s.Peek('}')) {
      const std::string k = s.Str();
      s.Expect(':');
      if ((k == "dtype" && have_dtype) || (k == "shape" && have_shape) || (k == "data_offsets" && have_off)) {
        throw std::runtime_error("nemochonk dflash2: duplicate tensor field " + k + " on " + name);
      }
      if (k == "dtype") {
        ti.dtype = s.Str();
        have_dtype = true;
      } else if (k == "shape") {
        ti.shape = s.IntArray();
        have_shape = true;
      } else if (k == "data_offsets") {
        off = s.IntArray();
        have_off = true;
      } else {
        throw std::runtime_error("nemochonk dflash2: unknown tensor field " + k + " on " + name);
      }
      s.Separator('}');
    }
    s.Expect('}');
    if (!have_dtype || !have_shape || !have_off || off.size() != 2 || off[0] < 0 || off[1] < off[0]) {
      throw std::runtime_error("nemochonk dflash2: malformed tensor entry " + name);
    }
    if (uint64_t(off[1]) > data_bytes) {
      throw std::runtime_error("nemochonk dflash2: tensor past end of file " + name);
    }
    const size_t bpe = st::DtypeBytes(ti.dtype);
    if (bpe == 0) throw std::runtime_error("nemochonk dflash2: unsupported dtype " + ti.dtype + " on " + name);
    const uint64_t elems = NemoDFlashElems(ti.shape);
    if (elems > std::numeric_limits<uint64_t>::max() / uint64_t(bpe)) {
      throw std::runtime_error("nemochonk dflash2: tensor byte size overflow on " + name);
    }
    if (elems * uint64_t(bpe) != uint64_t(off[1] - off[0])) {
      throw std::runtime_error("nemochonk dflash2: byte size mismatch on " + name);
    }
    ti.begin = h.data_begin + uint64_t(off[0]);
    ti.end = h.data_begin + uint64_t(off[1]);
    if (!h.tensors.emplace(name, std::move(ti)).second) {
      throw std::runtime_error("nemochonk dflash2: duplicate tensor " + name);
    }
    s.Separator('}');
  }
  s.Expect('}');
  s.Finish();

  std::vector<std::pair<uint64_t, uint64_t>> spans;
  spans.reserve(h.tensors.size());
  for (const auto& [n, t] : h.tensors) spans.emplace_back(t.begin, t.end);
  std::sort(spans.begin(), spans.end());
  for (size_t i = 1; i < spans.size(); ++i) {
    if (spans[i].first < spans[i - 1].second) {
      throw std::runtime_error("nemochonk dflash2: overlapping tensors in " + origin);
    }
  }
  return h;
}

inline NemoDFlashSafetensorsHeader ReadNemoDFlashSafetensorsHeader(const File& f, const std::string& origin) {
  const std::string json = f.Header();
  return ParseNemoDFlashSafetensorsHeader(json, json.size(), f.size, origin);
}

namespace dflash2_pack_detail {

inline bool IsFloat(const std::string& dt) noexcept { return dt == "BF16" || dt == "F16" || dt == "F32"; }

inline st::TensorInfo Require(const NemoDFlashSafetensorsHeader& h, const std::string& name) {
  const auto it = h.tensors.find(name);
  if (it == h.tensors.end()) throw std::runtime_error("nemochonk dflash2: missing tensor " + name);
  return it->second;
}

inline st::TensorInfo RequireFloat(const NemoDFlashSafetensorsHeader& h, const std::string& name,
                                   const std::vector<int64_t>& shape) {
  st::TensorInfo ti = Require(h, name);
  if (!IsFloat(ti.dtype)) throw std::runtime_error("nemochonk dflash2: invalid float dtype on " + name);
  if (ti.shape != shape) throw std::runtime_error("nemochonk dflash2: shape mismatch on " + name);
  return ti;
}

inline constexpr bool IsSupportedNemoDFlashExl3K(int k) noexcept {
  return k == 2 || k == 3 || k == 4 || k == 5 || k == 6 || k == 8;
}

inline NemoDFlashExl3Meta ValidateExl3(const NemoDFlashSafetensorsHeader& h, const File& f,
                                       const std::string& prefix, int in_dim, int out_dim) {
  if ((in_dim % 128) != 0 || (out_dim % 128) != 0) {
    throw std::runtime_error("nemochonk dflash2: unaligned EXL3 dims on " + prefix);
  }
  const st::TensorInfo tr = Require(h, prefix + ".trellis");
  const st::TensorInfo suh = Require(h, prefix + ".suh");
  const st::TensorInfo svh = Require(h, prefix + ".svh");
  const st::TensorInfo mul1 = Require(h, prefix + ".mul1");
  if (tr.dtype != "I16" || tr.shape.size() != 3 || tr.shape[0] != in_dim / 16 || tr.shape[1] != out_dim / 16) {
    throw std::runtime_error("nemochonk dflash2: bad trellis shape/dtype on " + prefix);
  }
  const int k = crucible::exl3_host::WidthCodeFromTrellisWords(tr.shape[2]);
  if (!crucible::exl3_host::IsSupportedHostExl3K(k) || !IsSupportedNemoDFlashExl3K(k)) {
    throw std::runtime_error("nemochonk dflash2: unsupported EXL3 K on " + prefix);
  }
  if (suh.dtype != "F16" || suh.shape != std::vector<int64_t>{in_dim}) {
    throw std::runtime_error("nemochonk dflash2: bad suh on " + prefix);
  }
  if (svh.dtype != "F16" || svh.shape != std::vector<int64_t>{out_dim}) {
    throw std::runtime_error("nemochonk dflash2: bad svh on " + prefix);
  }
  if (mul1.dtype != "I32" || !mul1.shape.empty()) {
    throw std::runtime_error("nemochonk dflash2: bad mul1 on " + prefix);
  }
  uint32_t marker = 0;
  f.Read(mul1.begin, &marker, sizeof(marker));
  if (marker != crucible::kMul1) {
    throw std::runtime_error("nemochonk dflash2: invalid mul1 marker on " + prefix);
  }
  return NemoDFlashExl3Meta{prefix, in_dim, out_dim, k, marker};
}

inline std::vector<uint16_t> ReadHalfWords(const File& f, const st::TensorInfo& ti) {
  std::vector<uint16_t> raw(size_t(NemoDFlashElems(ti.shape)));
  f.Read(ti.begin, raw.data(), raw.size() * sizeof(uint16_t));
  return raw;
}

// Each float reader checks dtype and shape, so the element count comes from the geometry and not from the file.
inline std::vector<float> ReadFloatF32(const NemoDFlashSafetensorsHeader& h, const File& f, const std::string& name,
                                       const std::vector<int64_t>& shape) {
  const st::TensorInfo ti = RequireFloat(h, name, shape);
  std::vector<float> out(size_t(NemoDFlashElems(shape)));
  if (ti.dtype == "F32") {
    f.Read(ti.begin, out.data(), out.size() * sizeof(float));
    return out;
  }
  const std::vector<uint16_t> raw = ReadHalfWords(f, ti);
  const auto widen = ti.dtype == "BF16" ? crucible::exl3_host::Bf16BitsToF32 : crucible::exl3_host::HalfBitsToF32;
  std::transform(raw.begin(), raw.end(), out.begin(), widen);
  return out;
}

inline std::vector<uint16_t> ReadFloatAsBf16(const NemoDFlashSafetensorsHeader& h, const File& f,
                                             const std::string& name, const std::vector<int64_t>& shape) {
  const st::TensorInfo ti = RequireFloat(h, name, shape);
  if (ti.dtype == "BF16") return ReadHalfWords(f, ti);
  const std::vector<float> wide = ReadFloatF32(h, f, name, shape);
  std::vector<uint16_t> out(wide.size());
  for (size_t i = 0; i < wide.size(); ++i) out[i] = NemoDFlashF32ToBf16(wide[i]);
  return out;
}

inline NemoDFlashHostLinear ReadLinear(const NemoDFlashSafetensorsHeader& h, const File& f,
                                       const std::string& prefix, int in_dim, int out_dim) {
  NemoDFlashHostLinear lin;
  if (h.tensors.find(prefix + ".trellis") != h.tensors.end()) {
    const NemoDFlashExl3Meta m = ValidateExl3(h, f, prefix, in_dim, out_dim);
    lin.in_dim = m.in_dim;
    lin.out_dim = m.out_dim;
    lin.k = m.k;
    const size_t t_dwords = size_t(crucible::TileDwords(m.k));
    const size_t n_tiles = size_t(m.in_dim / 16) * size_t(m.out_dim / 16);
    std::vector<uint8_t> raw(n_tiles * t_dwords * sizeof(uint32_t));
    f.Read(Require(h, prefix + ".trellis").begin, raw.data(), raw.size());
    lin.tiles.resize(n_tiles * t_dwords);
    crucible::exl3_host::RepackTrellisToCrucible(raw.data(), m.in_dim, m.out_dim, m.k, lin.tiles.data());
    lin.suh.resize(size_t(m.in_dim));
    lin.svh.resize(size_t(m.out_dim));
    f.Read(Require(h, prefix + ".suh").begin, lin.suh.data(), lin.suh.size() * sizeof(uint16_t));
    f.Read(Require(h, prefix + ".svh").begin, lin.svh.data(), lin.svh.size() * sizeof(uint16_t));
  } else {
    lin.in_dim = in_dim;
    lin.out_dim = out_dim;
    lin.k = 0;
    lin.dense = ReadFloatF32(h, f, prefix + ".weight", {out_dim, in_dim});
  }
  return lin;
}

}  // namespace dflash2_pack_detail

inline NemoDFlashPackSummary ValidateNemoDFlashPack(const NemoDFlashSafetensorsHeader& h, const File& f,
                                                    const NemoDFlashGeometry& g, bool allow_synthetic_target) {
  if (!g.IsValid(allow_synthetic_target)) throw std::invalid_argument("nemochonk dflash2: invalid geometry");

  const int64_t D = g.hidden, R = g.selector_rank, V = g.vocab, F = g.FeatureWidth();
  const int64_t Q = g.QDim(), KV = g.KvDim(), I = g.intermediate, HD = g.head_dim, NC = g.ConvProjOut();

  NemoDFlashPackSummary sum;
  int expected_tensors = 0;

  auto check_lin = [&](const std::string& prefix, int in_d, int out_d) {
    if (h.tensors.find(prefix + ".trellis") != h.tensors.end()) {
      sum.format = NemoDFlashPackFormat::kExl3Mul1;
      sum.exl3_linears.push_back(dflash2_pack_detail::ValidateExl3(h, f, prefix, in_d, out_d));
      expected_tensors += 4;
    } else {
      dflash2_pack_detail::RequireFloat(h, prefix + ".weight", {out_d, in_d});
      expected_tensors += 1;
    }
  };

  check_lin("candidate_selector.hidden_projection", int(D), int(R));
  dflash2_pack_detail::RequireFloat(h, "candidate_selector.predecessor_codebook", {V, R});
  dflash2_pack_detail::RequireFloat(h, "candidate_selector.successor_codebook", {V, R});
  dflash2_pack_detail::RequireFloat(h, "hidden_norm.weight", {D});
  dflash2_pack_detail::RequireFloat(h, "norm.weight", {D});
  expected_tensors += 4;

  check_lin("fc", int(F), int(D));
  for (int l = 0; l < g.layers; ++l) {
    const std::string p = "layers." + std::to_string(l) + ".";
    dflash2_pack_detail::RequireFloat(h, p + "attention_conv.base_kernel", {2, g.conv_taps, D});
    check_lin(p + "attention_conv.kernel_projection", int(D), int(NC));
    dflash2_pack_detail::RequireFloat(h, p + "input_layernorm.weight", {D});
    dflash2_pack_detail::RequireFloat(h, p + "mlp_conv.base_kernel", {2, g.conv_taps, D});
    check_lin(p + "mlp_conv.kernel_projection", int(D), int(NC));
    dflash2_pack_detail::RequireFloat(h, p + "post_attention_layernorm.weight", {D});
    dflash2_pack_detail::RequireFloat(h, p + "self_attn.q_norm.weight", {HD});
    dflash2_pack_detail::RequireFloat(h, p + "self_attn.k_norm.weight", {HD});
    expected_tensors += 6;
    check_lin(p + "self_attn.q_proj", int(D), int(Q));
    check_lin(p + "self_attn.k_proj", int(D), int(KV));
    check_lin(p + "self_attn.v_proj", int(D), int(KV));
    check_lin(p + "self_attn.o_proj", int(Q), int(D));
    check_lin(p + "mlp.gate_proj", int(D), int(I));
    check_lin(p + "mlp.up_proj", int(D), int(I));
    check_lin(p + "mlp.down_proj", int(I), int(D));
  }
  if (int(h.tensors.size()) != expected_tensors) {
    throw std::runtime_error("nemochonk dflash2: unexpected tensor count (" + std::to_string(h.tensors.size()) +
                             " vs expected " + std::to_string(expected_tensors) + ")");
  }
  sum.tensor_count = expected_tensors;
  return sum;
}

inline NemoDFlashPackSummary ValidateNemoDFlashPack(const std::string& path, const NemoDFlashGeometry& g,
                                                    bool allow_synthetic_target = false) {
  const File f = OpenNemoDFlashFile(path);
  return ValidateNemoDFlashPack(ReadNemoDFlashSafetensorsHeader(f, path), f, g, allow_synthetic_target);
}

// One open and one header parse: the reads below use the exact header and bytes that passed validation.
inline NemoDFlashHostWeights LoadNemoDFlashWeights(const std::string& path, const NemoDFlashGeometry& g,
                                                   bool allow_synthetic_target = false) {
  const File f = OpenNemoDFlashFile(path);
  const NemoDFlashSafetensorsHeader h = ReadNemoDFlashSafetensorsHeader(f, path);
  const NemoDFlashPackSummary sum = ValidateNemoDFlashPack(h, f, g, allow_synthetic_target);
  const int64_t D = g.hidden, R = g.selector_rank, V = g.vocab, HD = g.head_dim;

  NemoDFlashHostWeights w;
  w.geom = g;
  w.format = sum.format;
  w.sel_hidden_proj = dflash2_pack_detail::ReadLinear(h, f, "candidate_selector.hidden_projection", g.hidden,
                                                      g.selector_rank);
  w.sel_pred = dflash2_pack_detail::ReadFloatAsBf16(h, f, "candidate_selector.predecessor_codebook", {V, R});
  w.sel_succ = dflash2_pack_detail::ReadFloatAsBf16(h, f, "candidate_selector.successor_codebook", {V, R});
  w.fc = dflash2_pack_detail::ReadLinear(h, f, "fc", g.FeatureWidth(), g.hidden);
  w.hidden_norm = dflash2_pack_detail::ReadFloatF32(h, f, "hidden_norm.weight", {D});
  w.norm = dflash2_pack_detail::ReadFloatF32(h, f, "norm.weight", {D});
  w.layers.resize(size_t(g.layers));

  for (int l = 0; l < g.layers; ++l) {
    const std::string p = "layers." + std::to_string(l) + ".";
    auto& L = w.layers[size_t(l)];
    L.attn_conv_base = dflash2_pack_detail::ReadFloatAsBf16(h, f, p + "attention_conv.base_kernel", {2, g.conv_taps, D});
    L.attn_conv_proj = dflash2_pack_detail::ReadLinear(h, f, p + "attention_conv.kernel_projection", g.hidden,
                                                       g.ConvProjOut());
    L.input_norm = dflash2_pack_detail::ReadFloatF32(h, f, p + "input_layernorm.weight", {D});
    L.mlp_conv_base = dflash2_pack_detail::ReadFloatAsBf16(h, f, p + "mlp_conv.base_kernel", {2, g.conv_taps, D});
    L.mlp_conv_proj = dflash2_pack_detail::ReadLinear(h, f, p + "mlp_conv.kernel_projection", g.hidden,
                                                     g.ConvProjOut());
    L.post_attn_norm = dflash2_pack_detail::ReadFloatF32(h, f, p + "post_attention_layernorm.weight", {D});
    L.q_norm = dflash2_pack_detail::ReadFloatF32(h, f, p + "self_attn.q_norm.weight", {HD});
    L.k_norm = dflash2_pack_detail::ReadFloatF32(h, f, p + "self_attn.k_norm.weight", {HD});
    L.q_proj = dflash2_pack_detail::ReadLinear(h, f, p + "self_attn.q_proj", g.hidden, g.QDim());
    L.k_proj = dflash2_pack_detail::ReadLinear(h, f, p + "self_attn.k_proj", g.hidden, g.KvDim());
    L.v_proj = dflash2_pack_detail::ReadLinear(h, f, p + "self_attn.v_proj", g.hidden, g.KvDim());
    L.o_proj = dflash2_pack_detail::ReadLinear(h, f, p + "self_attn.o_proj", g.QDim(), g.hidden);
    L.gate_proj = dflash2_pack_detail::ReadLinear(h, f, p + "mlp.gate_proj", g.hidden, g.intermediate);
    L.up_proj = dflash2_pack_detail::ReadLinear(h, f, p + "mlp.up_proj", g.hidden, g.intermediate);
    L.down_proj = dflash2_pack_detail::ReadLinear(h, f, p + "mlp.down_proj", g.intermediate, g.hidden);
  }
  return w;
}

// 672 MiB covers a pass of 4096 rows. The target taps hold every row of a wider pass.
constexpr uint64_t NemoDFlashWorkspaceBytes(int prompt_rows) noexcept {
  return (672ULL << 20) + uint64_t(prompt_rows - 4096) * kNemoDFlashTlwu.FeatureWidth() * sizeof(uint16_t);
}
inline constexpr uint64_t kNemoDFlashWorkspaceBytes = NemoDFlashWorkspaceBytes(kPromptRows);

// The GpuRuntime buffers that grow with the drafter geometry: target taps, commit rows and draft rows. IsValid bounds
// every factor, so the sum stays far below 2^64.
constexpr uint64_t NemoDFlashRowBufferBytes(const NemoDFlashGeometry& g) noexcept {
  const uint64_t D = uint64_t(g.hidden), Q = uint64_t(g.QDim()), KV = uint64_t(g.KvDim()), I = uint64_t(g.intermediate);
  const uint64_t NC = uint64_t(g.ConvProjOut()), FW = uint64_t(g.FeatureWidth());
  const uint64_t commit_floats = FW + D + 2 * KV;
  const uint64_t draft_floats = 5 * D + 2 * NC + 2 * Q + 2 * KV + 3 * I;
  const uint64_t draft_halves = D + std::max({FW, D, Q, I});
  return 2 * FW * kPromptRows + 64 * 4 * commit_floats +
         uint64_t(kMaxSlots) * kDFlashMaxBlock * (4 * draft_floats + 2 * draft_halves);
}

// kNemoDFlashWorkspaceBytes covers both verified drafters. A larger geometry must also pay for its larger buffers.
constexpr uint64_t NemoDFlashExtraWorkspaceBytes(const NemoDFlashGeometry& g) noexcept {
  const uint64_t covered =
      std::max(NemoDFlashRowBufferBytes(kNemoDFlashTlwu), NemoDFlashRowBufferBytes(kNemoDFlashBlockReadout));
  return std::max(NemoDFlashRowBufferBytes(g), covered) - covered;
}

inline constexpr uint64_t NemoDFlashExtraSlotBytes(uint64_t kv_bytes_per_slot, int slots) noexcept {
  if (slots <= 1 || kv_bytes_per_slot == 0) return 0;
  return NemoDFlashSatMul(uint64_t(slots - 1), kv_bytes_per_slot);
}

// Throws when the sum does not fit. The caller adds the result to its own total, so UINT64_MAX would wrap there.
inline uint64_t NemoDFlashReservationBytes(const std::string& dir, int slots = 1,
                                           bool allow_synthetic_target = false,
                                           int global_window_override = 0) {
  const std::string cfg_path = dir + "/config.json";
  const std::string st_path = dir + "/model.safetensors";
  const NemoDFlashGeometry g = ParseNemoDFlashConfigJson(cfg_path, allow_synthetic_target, global_window_override);
  const File f = OpenNemoDFlashFile(st_path);
  const uint64_t rings = NemoDFlashSatMul(uint64_t(std::max(1, slots)), g.RingKvBytesPerSlot());
  const uint64_t workspace = kNemoDFlashWorkspaceBytes + NemoDFlashExtraWorkspaceBytes(g);
  const uint64_t total = NemoDFlashSatAdd(NemoDFlashSatAdd(f.size, workspace), rings);
  if (total == std::numeric_limits<uint64_t>::max()) {
    throw std::length_error("nemochonk dflash2: reservation size out of range for " + dir);
  }
  return total;
}

inline NemoDFlashHostWeights LoadNemoDFlashDir(const std::string& dir, bool allow_synthetic_target = false,
                                               int global_window_override = 0) {
  const NemoDFlashGeometry g =
      ParseNemoDFlashConfigJson(dir + "/config.json", allow_synthetic_target, global_window_override);
  return LoadNemoDFlashWeights(dir + "/model.safetensors", g, allow_synthetic_target);
}

}  // namespace crucible::nemochonk
