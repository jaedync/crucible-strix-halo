// SPDX-License-Identifier: Apache-2.0
// Pure-host fail-closed checkpoint validator and host weight loader for Meta Muse-Glimmer-1.5-30B.
// Supports both Honkware EXL3 mul1 packs (standard exl3 and exl3-SC, integer K=2..8 and half-integer
// K=1.5/2.5/3.5) and dense BF16/F16/F32 checkpoints. Only the separate vision loader reads image weights.
#pragma once

#include "../../exl3/host_exl3.h"
#include "../../exl3/kernels/codebook.h"
#include "../../exl3/safetensors.h"
#include "geometry.h"

#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace crucible::muse_glimmer {

inline constexpr uint32_t kExl3Mul1Marker = crucible::kMul1;

enum class PackFormat {
  kDenseBf16 = 0,
  kExl3Mul1 = 1,
};

struct Exl3LinearMeta {
  std::string prefix;
  int in_dim = 0;
  int out_dim = 0;
  int k = 0;  // 1..8 or 15 (1.5), 25 (2.5), 35 (3.5)
  uint32_t mul1_marker = 0;
};

struct PackSummary {
  PackFormat format = PackFormat::kDenseBf16;
  int lm_head_out_dim = 0;
  int lm_head_k = 0;
  std::string key_prefix = "model.language_model.";
  std::vector<Exl3LinearMeta> linears;
};

// Host representation of one linear matrix (either dense FP32 [O, I] or EXL3 mul1 in Crucible order).
struct HostLinear {
  int in_dim = 0;
  int out_dim = 0;
  int k = 0;  // 0 = dense FP32, otherwise EXL3 mul1 width code (1..8, 15, 25, 35)
  std::vector<float> dense;
  std::vector<uint32_t> tiles;
  std::vector<uint16_t> suh;
  std::vector<uint16_t> svh;

  bool IsExl3() const noexcept { return k != 0; }
};

struct HostLayerWeights {
  std::vector<float> input_norm;
  std::vector<float> post_attn_norm;
  std::vector<float> pre_ffn_norm;
  std::vector<float> post_ffn_norm;
  HostLinear q_proj;
  HostLinear k_proj;
  HostLinear v_proj;
  HostLinear gate_proj;
  HostLinear o_proj;
  HostLinear mlp_gate;
  HostLinear mlp_up;
  HostLinear mlp_down;
};

struct HostModelWeights {
  MuseGlimmerGeometry geom;
  PackFormat format = PackFormat::kDenseBf16;
  std::vector<float> embed_tokens;  // [vocab, hidden] raw unnormalized embeddings (used by both target & DFlash2)
  std::vector<float> final_norm;    // [hidden] non-centered RMSNorm weights
  HostLinear lm_head;               // [lm_head_out_dim, hidden], valid rows [0, vocab)
  std::vector<HostLayerWeights> layers;
};

namespace detail {

inline bool IsFloatDtype(const std::string& dt) noexcept {
  return dt == "F32" || dt == "BF16" || dt == "F16";
}

inline st::TensorInfo RequireTensor(st::Checkpoint& ck, const std::string& name) {
  if (!ck.Has(name)) throw std::runtime_error("muse_glimmer pack: missing required tensor " + name);
  return ck.Info(name);
}

inline void RequireFloatShape(st::Checkpoint& ck, const std::string& name, const std::vector<int64_t>& shape) {
  const st::TensorInfo ti = RequireTensor(ck, name);
  if (!IsFloatDtype(ti.dtype)) {
    throw std::runtime_error("muse_glimmer pack: tensor " + name + " has unsupported dtype " + ti.dtype);
  }
  if (ti.shape != shape) {
    throw std::runtime_error("muse_glimmer pack: tensor " + name + " shape mismatch");
  }
}

inline Exl3LinearMeta ValidateExl3Linear(st::Checkpoint& ck, const std::string& prefix, int in_dim, int out_dim,
                                         bool allow_padded_out = false) {
  if ((in_dim % 128) != 0 || (!allow_padded_out && (out_dim % 128) != 0)) {
    throw std::runtime_error("muse_glimmer pack: unaligned EXL3 dimensions on " + prefix);
  }
  if (ck.Has(prefix + ".mcg")) {
    throw std::runtime_error("muse_glimmer pack: unsupported mcg codebook on " + prefix);
  }
  if (ck.Has(prefix + ".out_scales")) {
    throw std::runtime_error("muse_glimmer pack: unsupported unfused out_scales on " + prefix);
  }
  const st::TensorInfo tr = RequireTensor(ck, prefix + ".trellis");
  const st::TensorInfo suh = RequireTensor(ck, prefix + ".suh");
  const st::TensorInfo svh = RequireTensor(ck, prefix + ".svh");
  const st::TensorInfo mul1 = RequireTensor(ck, prefix + ".mul1");

  if (tr.dtype != "I16" || tr.shape.size() != 3) {
    throw std::runtime_error("muse_glimmer pack: bad trellis dtype/rank on " + prefix);
  }
  if (tr.shape[0] != in_dim / 16) {
    throw std::runtime_error("muse_glimmer pack: trellis in-tile count mismatch on " + prefix);
  }
  const int k = crucible::exl3_host::WidthCodeFromTrellisWords(tr.shape[2]);
  if (!crucible::exl3_host::IsSupportedHostExl3K(k)) {
    throw std::runtime_error("muse_glimmer pack: unsupported trellis bitwidth on " + prefix);
  }
  if (tr.shape[1] <= 0 || tr.shape[1] > std::numeric_limits<int>::max() / 16) {
    throw std::runtime_error("muse_glimmer pack: trellis out dimension overflow on " + prefix);
  }
  const int64_t actual_out = tr.shape[1] * 16;
  if ((actual_out % 128) != 0 || (allow_padded_out ? (actual_out < out_dim) : (actual_out != out_dim))) {
    throw std::runtime_error("muse_glimmer pack: trellis out-tile count mismatch on " + prefix);
  }
  if (suh.dtype != "F16" || suh.shape != std::vector<int64_t>{in_dim}) {
    throw std::runtime_error("muse_glimmer pack: bad suh on " + prefix);
  }
  if (svh.dtype != "F16" || svh.shape != std::vector<int64_t>{actual_out}) {
    throw std::runtime_error("muse_glimmer pack: bad svh on " + prefix);
  }
  if (mul1.dtype != "I32" || !mul1.shape.empty()) {
    throw std::runtime_error("muse_glimmer pack: bad mul1 marker on " + prefix);
  }
  uint32_t marker = 0;
  ck.ReadBytes(prefix + ".mul1", &marker, sizeof(marker));
  if (marker != kExl3Mul1Marker) {
    throw std::runtime_error("muse_glimmer pack: unsupported mul1 marker value on " + prefix);
  }
  return Exl3LinearMeta{prefix, in_dim, int(actual_out), k, marker};
}

inline std::vector<float> ReadFloatTensorF32(st::Checkpoint& ck, const std::string& name) {
  const st::TensorInfo ti = RequireTensor(ck, name);
  size_t elems = 1;
  for (int64_t d : ti.shape) elems *= size_t(d);
  std::vector<float> out(elems);
  if (ti.dtype == "F32") {
    ck.ReadBytes(name, out.data(), elems * sizeof(float));
  } else if (ti.dtype == "BF16") {
    std::vector<uint16_t> raw(elems);
    ck.ReadBytes(name, raw.data(), elems * sizeof(uint16_t));
    for (size_t i = 0; i < elems; ++i) out[i] = crucible::exl3_host::Bf16BitsToF32(raw[i]);
  } else if (ti.dtype == "F16") {
    std::vector<uint16_t> raw(elems);
    ck.ReadBytes(name, raw.data(), elems * sizeof(uint16_t));
    for (size_t i = 0; i < elems; ++i) out[i] = crucible::exl3_host::HalfBitsToF32(raw[i]);
  } else {
    throw std::runtime_error("muse_glimmer pack: unsupported float dtype " + ti.dtype + " on " + name);
  }
  return out;
}

inline HostLinear LoadHostLinear(st::Checkpoint& ck, const std::string& prefix, int in_dim, int out_dim,
                                 bool exl3, bool allow_padded_out = false) {
  HostLinear lin;
  if (exl3) {
    const Exl3LinearMeta m = ValidateExl3Linear(ck, prefix, in_dim, out_dim, allow_padded_out);
    lin.in_dim = m.in_dim;
    lin.out_dim = m.out_dim;
    lin.k = m.k;
    const size_t t_dwords = size_t(crucible::TileDwords(m.k));
    const size_t n_tiles = size_t(m.in_dim / 16) * size_t(m.out_dim / 16);
    std::vector<uint8_t> raw(n_tiles * t_dwords * sizeof(uint32_t));
    ck.ReadBytes(prefix + ".trellis", raw.data(), raw.size());
    lin.tiles.resize(n_tiles * t_dwords);
    crucible::exl3_host::RepackTrellisToCrucible(raw.data(), m.in_dim, m.out_dim, m.k, lin.tiles.data());
    lin.suh.resize(size_t(m.in_dim));
    lin.svh.resize(size_t(m.out_dim));
    ck.ReadBytes(prefix + ".suh", lin.suh.data(), lin.suh.size() * sizeof(uint16_t));
    ck.ReadBytes(prefix + ".svh", lin.svh.data(), lin.svh.size() * sizeof(uint16_t));
  } else {
    RequireFloatShape(ck, prefix + ".weight", {out_dim, in_dim});
    lin.in_dim = in_dim;
    lin.out_dim = out_dim;
    lin.k = 0;
    lin.dense = ReadFloatTensorF32(ck, prefix + ".weight");
  }
  return lin;
}

}  // namespace detail

inline std::string DetectLanguagePrefix(st::Checkpoint& ck) {
  if (ck.Has("model.language_model.embed_tokens.weight")) return "model.language_model.";
  if (ck.Has("model.embed_tokens.weight")) return "model.";
  throw std::runtime_error("muse_glimmer pack: missing embed_tokens.weight");
}

// Validates every required LM tensor fail-closed. Extra vision tower tensors are allowed and untouched.
inline PackSummary ValidatePack(st::Checkpoint& ck, const MuseGlimmerGeometry& g) {
  if (!g.IsValid()) throw std::runtime_error("muse_glimmer pack: invalid geometry");
  st::NoMappedReads no_mapped_reads(ck);
  PackSummary out;
  out.key_prefix = DetectLanguagePrefix(ck);
  const std::string& kp = out.key_prefix;

  detail::RequireFloatShape(ck, kp + "embed_tokens.weight", {g.vocab, g.hidden});
  detail::RequireFloatShape(ck, kp + "norm.weight", {g.hidden});

  const bool exl3 = ck.Has(kp + "layers.0.self_attn.q_proj.trellis");
  out.format = exl3 ? PackFormat::kExl3Mul1 : PackFormat::kDenseBf16;

  const int q_dim = g.QDim();
  const int kv_dim = g.KvDim();
  for (int l = 0; l < g.layers; ++l) {
    const std::string lp = kp + "layers." + std::to_string(l) + ".";
    detail::RequireFloatShape(ck, lp + "input_layernorm.weight", {g.hidden});
    detail::RequireFloatShape(ck, lp + "post_attention_layernorm.weight", {g.hidden});
    detail::RequireFloatShape(ck, lp + "pre_feedforward_layernorm.weight", {g.hidden});
    detail::RequireFloatShape(ck, lp + "post_feedforward_layernorm.weight", {g.hidden});

    if (exl3) {
      out.linears.push_back(detail::ValidateExl3Linear(ck, lp + "self_attn.q_proj", g.hidden, q_dim));
      out.linears.push_back(detail::ValidateExl3Linear(ck, lp + "self_attn.k_proj", g.hidden, kv_dim));
      out.linears.push_back(detail::ValidateExl3Linear(ck, lp + "self_attn.v_proj", g.hidden, kv_dim));
      out.linears.push_back(detail::ValidateExl3Linear(ck, lp + "self_attn.gate_proj", g.hidden, q_dim));
      out.linears.push_back(detail::ValidateExl3Linear(ck, lp + "self_attn.o_proj", q_dim, g.hidden));
      out.linears.push_back(detail::ValidateExl3Linear(ck, lp + "mlp.gate_proj", g.hidden, g.intermediate));
      out.linears.push_back(detail::ValidateExl3Linear(ck, lp + "mlp.up_proj", g.hidden, g.intermediate));
      out.linears.push_back(detail::ValidateExl3Linear(ck, lp + "mlp.down_proj", g.intermediate, g.hidden));
    } else {
      detail::RequireFloatShape(ck, lp + "self_attn.q_proj.weight", {q_dim, g.hidden});
      detail::RequireFloatShape(ck, lp + "self_attn.k_proj.weight", {kv_dim, g.hidden});
      detail::RequireFloatShape(ck, lp + "self_attn.v_proj.weight", {kv_dim, g.hidden});
      detail::RequireFloatShape(ck, lp + "self_attn.gate_proj.weight", {q_dim, g.hidden});
      detail::RequireFloatShape(ck, lp + "self_attn.o_proj.weight", {g.hidden, q_dim});
      detail::RequireFloatShape(ck, lp + "mlp.gate_proj.weight", {g.intermediate, g.hidden});
      detail::RequireFloatShape(ck, lp + "mlp.up_proj.weight", {g.intermediate, g.hidden});
      detail::RequireFloatShape(ck, lp + "mlp.down_proj.weight", {g.hidden, g.intermediate});
    }
  }

  if (exl3) {
    const Exl3LinearMeta hm = detail::ValidateExl3Linear(ck, "lm_head", g.hidden, g.vocab, /*allow_padded_out=*/true);
    out.lm_head_out_dim = hm.out_dim;
    out.lm_head_k = hm.k;
    out.linears.push_back(hm);
  } else {
    detail::RequireFloatShape(ck, "lm_head.weight", {g.vocab, g.hidden});
    out.lm_head_out_dim = g.vocab;
    out.lm_head_k = 0;
  }
  return out;
}

inline HostModelWeights LoadHostModelWeights(st::Checkpoint& ck, const MuseGlimmerGeometry& g) {
  const PackSummary sum = ValidatePack(ck, g);
  st::NoMappedReads no_mapped_reads(ck);
  const bool exl3 = (sum.format == PackFormat::kExl3Mul1);
  const std::string& kp = sum.key_prefix;

  HostModelWeights w;
  w.geom = g;
  w.format = sum.format;
  w.embed_tokens = detail::ReadFloatTensorF32(ck, kp + "embed_tokens.weight");
  w.final_norm = detail::ReadFloatTensorF32(ck, kp + "norm.weight");
  w.lm_head = detail::LoadHostLinear(ck, "lm_head", g.hidden, g.vocab, exl3, /*allow_padded_out=*/true);
  w.layers.resize(size_t(g.layers));

  const int q_dim = g.QDim();
  const int kv_dim = g.KvDim();
  for (int l = 0; l < g.layers; ++l) {
    const std::string lp = kp + "layers." + std::to_string(l) + ".";
    auto& L = w.layers[size_t(l)];
    L.input_norm = detail::ReadFloatTensorF32(ck, lp + "input_layernorm.weight");
    L.post_attn_norm = detail::ReadFloatTensorF32(ck, lp + "post_attention_layernorm.weight");
    L.pre_ffn_norm = detail::ReadFloatTensorF32(ck, lp + "pre_feedforward_layernorm.weight");
    L.post_ffn_norm = detail::ReadFloatTensorF32(ck, lp + "post_feedforward_layernorm.weight");
    L.q_proj = detail::LoadHostLinear(ck, lp + "self_attn.q_proj", g.hidden, q_dim, exl3);
    L.k_proj = detail::LoadHostLinear(ck, lp + "self_attn.k_proj", g.hidden, kv_dim, exl3);
    L.v_proj = detail::LoadHostLinear(ck, lp + "self_attn.v_proj", g.hidden, kv_dim, exl3);
    L.gate_proj = detail::LoadHostLinear(ck, lp + "self_attn.gate_proj", g.hidden, q_dim, exl3);
    L.o_proj = detail::LoadHostLinear(ck, lp + "self_attn.o_proj", q_dim, g.hidden, exl3);
    L.mlp_gate = detail::LoadHostLinear(ck, lp + "mlp.gate_proj", g.hidden, g.intermediate, exl3);
    L.mlp_up = detail::LoadHostLinear(ck, lp + "mlp.up_proj", g.hidden, g.intermediate, exl3);
    L.mlp_down = detail::LoadHostLinear(ck, lp + "mlp.down_proj", g.intermediate, g.hidden, exl3);
  }
  return w;
}

inline constexpr bool IsMuseFrontExl3K(int k) noexcept {
  return k == 3 || k == 35 || k == 4 || k == 5 || k == 6;
}

// Deterministic FrontTile split count S for EXL3 mul1 matrices (K in {3, 3.5, 4, 5, 6}).
// Guarantees (in_dim / S) % 128 == 0 and FrontFitsShape(in_dim/16, out_dim/16, S) so every split
// holds whole 128-input WHT blocks and fits LDS cleanly across R=1..4. Pass group_out_dim as the
// combined output width of co-launched projections (e.g., Q+K+V+Gate or mlp_gate+mlp_up).
inline constexpr int SelectMuseFrontSplits(int in_dim, int group_out_dim, int k) noexcept {
  if (!IsMuseFrontExl3K(k) || in_dim <= 0 || group_out_dim <= 0 ||
      (in_dim % 128) != 0 || (group_out_dim % 128) != 0) {
    return 0;
  }
  const int n_wht = in_dim / 128;
  const int groups = group_out_dim / 128;
  // Very wide matrices (lm_head: 1579 groups) already saturate 40 CUs at S = 1 with zero partials.
  if (groups >= 512) return 1;
  for (int s = 1; s <= n_wht; ++s) {
    if ((n_wht % s) != 0) continue;
    if (groups * s >= 180 && (in_dim / s) <= 3328) return s;
  }
  for (int s = 1; s <= n_wht; ++s) {
    if ((n_wht % s) != 0) continue;
    if (groups * s >= 128 && (in_dim / s) <= 4096) return s;
  }
  return 1;
}

// One schema binds validation, the host oracle and the GPU upload. Unlike the text tower,
// the patch projection and positional table remain dense in quantized packs.
template<class Linear, class Tensor>
struct VisionWeights {
  struct Norm { Tensor weight{}, bias{}; };
  struct Layer {
    Norm norm1, norm2;
    Linear q{}, k{}, v{}, output{}, up{}, down{};
    Tensor qb{}, kb{}, vb{}, ob{}, ub{}, db{};
  };
  VisionGeometry geom{};
  Linear patch{}, fc1{}, fc2{}, projection{};
  Tensor positions{};
  Norm pre, post;
  std::vector<Layer> layers;
};
using HostVisionWeights = VisionWeights<HostLinear, std::vector<float>>;

template<class Weights, class MatrixReader, class TensorReader>
inline Weights ReadVisionSchema(const VisionGeometry& v, MatrixReader matrix, TensorReader tensor) {
  if (v != kMuseVision && v != kTinyVision) throw std::invalid_argument("muse_glimmer: unknown vision geometry");
  Weights w;
  w.geom = v;
  const std::string root = "model.vision_tower.";
  const int h = v.hidden;
  auto norm = [&](const std::string& name) {
    return typename Weights::Norm{tensor(name + ".weight", {h}), tensor(name + ".bias", {h})};
  };
  w.patch = matrix(root + "patch_embedder.patch_embedding", v.patch_dim, h);
  w.positions = tensor(root + "patch_embedder.position_embedding_table.weight", {v.side * v.side, h});
  w.pre = norm(root + "ln_pre");
  w.post = norm(root + "ln_post");
  w.layers.resize(v.layers);
  for (int i = 0; i < v.layers; ++i) {
    const auto prefix = root + "layers." + std::to_string(i) + ".";
    auto& l = w.layers[i];
    l.norm1 = norm(prefix + "norm1");
    l.norm2 = norm(prefix + "norm2");
    auto biased = [&](const char* op, int in, int out, auto& bias) {
      bias = tensor(prefix + op + ".bias", {out});
      return matrix(prefix + op, in, out);
    };
    l.q = biased("attn.q_proj", h, h, l.qb);
    l.k = biased("attn.k_proj", h, h, l.kb);
    l.v = biased("attn.v_proj", h, h, l.vb);
    l.output = biased("attn.proj", h, h, l.ob);
    l.up = biased("mlp.fc1", h, v.intermediate, l.ub);
    l.down = biased("mlp.fc2", v.intermediate, h, l.db);
  }
  w.fc1 = matrix("model.vision_adapter.fc1", h * 4, v.projector);
  w.fc2 = matrix("model.vision_adapter.fc2", v.projector, v.projector);
  w.projection = matrix("model.vision_projection", v.projector, v.text);
  return w;
}

inline void ValidateVisionPack(st::Checkpoint& ck, const VisionGeometry& v) {
  st::NoMappedReads no_maps(ck);
  size_t count = 0;
  auto dense = [&](const std::string& name, const std::vector<int64_t>& shape) {
    detail::RequireFloatShape(ck, name, shape);
    ++count;
    return 0;
  };
  ReadVisionSchema<VisionWeights<int, int>>(v, [&](const std::string& name, int in, int out) {
    if (!ck.Has(name + ".trellis")) return dense(name + ".weight", {out, in});
    detail::ValidateExl3Linear(ck, name, in, out);
    count += 4;
    return 0;
  }, dense);
  // Every expected key above is distinct. Reject mixed representations, extra layers or unconsumed biases.
  size_t actual = 0;
  for (const auto& name : ck.NamesEndingWith("")) {
    if (name.starts_with("model.vision_")) ++actual;
  }
  if (actual != count) throw std::runtime_error("muse_glimmer: unexpected vision tensor");
}

inline HostVisionWeights LoadVisionWeights(st::Checkpoint& ck, const VisionGeometry& v) {
  ValidateVisionPack(ck, v);
  st::NoMappedReads no_maps(ck);
  return ReadVisionSchema<HostVisionWeights>(v, [&](const std::string& name, int in, int out) {
    return detail::LoadHostLinear(ck, name, in, out, ck.Has(name + ".trellis"));
  }, [&](const std::string& name, const std::vector<int64_t>&) {
    return detail::ReadFloatTensorF32(ck, name);
  });
}

}  // namespace crucible::muse_glimmer
