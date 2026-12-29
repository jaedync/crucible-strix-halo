// Fail-closed checkpoint validator and host FP32 tensor loader for glm5_next (GLM-5.3-Flash) packs.
// Supports ExLlamaV3 mul1 packs (turboderp/GLM-5.3-Flash-exl3@sc_2.60bpw) and dense BF16/F16/F32 packs.
// Pure host C++20 with zero HIP dependency.
#pragma once

#include "../../exl3/decode_support.h"
#include "../../exl3/embed_trellis.h"
#include "../../exl3/kernels/lane_window.h"
#include "../../exl3/safetensors.h"
#include "config.h"
#include "tensors.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace crucible::glm5next {

struct Exl3LinearMeta {
  std::string prefix;
  int in_dim = 0;
  int out_dim = 0;
  int k = 0;
  uint32_t mul1_marker = 0;
  bool has_bias = false;
};

struct Glm5NextPackSummary {
  PackFormat format = PackFormat::kDenseBf16;
  int num_layers_validated = 0;
  int num_mtp_layers_validated = 0;
  int num_vision_blocks_validated = 0;
  int vision_exl3_split_blocks = 0;
  int vision_qkv_fallback_blocks = 0;
  int fp16_to_fp32_upcasts = 0;
  size_t total_tensors_validated = 0;
  std::vector<Exl3LinearMeta> linears;
};

namespace detail {

inline float Bf16BitsToF32(uint16_t b) noexcept {
  const uint32_t u = static_cast<uint32_t>(b) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

inline uint16_t HostF32ToF16Bits(float f) noexcept {
  uint32_t u = 0;
  std::memcpy(&u, &f, 4);
  const uint16_t sign = static_cast<uint16_t>((u >> 16) & 0x8000u);
  const uint32_t exp = (u >> 23) & 0xFFu;
  const uint32_t mant = u & 0x7FFFFFu;
  if (exp == 0xFFu) {
    return static_cast<uint16_t>(sign | 0x7C00u | (mant ? 0x0200u : 0u));
  }
  const int e = static_cast<int>(exp) - 127 + 15;
  if (e >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
  if (e <= 0) {
    if (e < -10) return sign;
    const uint32_t m = mant | 0x800000u;
    const int shift = 14 - e;
    const uint32_t half_bit = 1u << (shift - 1);
    const uint32_t rounded = (m + half_bit - 1u + ((m >> shift) & 1u)) >> shift;
    return static_cast<uint16_t>(sign | rounded);
  }
  const uint32_t rounded = mant + 0x0FFFu + ((mant >> 13) & 1u);
  if (rounded & 0x800000u) {
    if (e + 1 >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(e + 1) << 10));
  }
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(e) << 10) | (rounded >> 13));
}

inline uint16_t HostF32ToBf16Bits(float f) noexcept {
  uint32_t u = 0;
  std::memcpy(&u, &f, 4);
  if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) {
    return static_cast<uint16_t>((u >> 16) | 0x0040u);
  }
  return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

inline bool IsFloatDtype(const std::string& dt) noexcept {
  return dt == "F32" || dt == "BF16" || dt == "F16";
}

inline st::TensorInfo RequireTensor(st::Checkpoint& ck, const std::string& name) {
  if (!ck.Has(name)) throw std::runtime_error("glm5_next pack: missing required tensor " + name);
  return ck.Info(name);
}

inline size_t TensorElemCount(const st::TensorInfo& ti, const std::string& name) {
  size_t elems = 1;
  for (const int64_t d : ti.shape) {
    if (d <= 0) throw std::runtime_error("glm5_next pack: non-positive shape dim on " + name);
    const size_t ud = static_cast<size_t>(d);
    if (elems > std::numeric_limits<size_t>::max() / ud) {
      throw std::runtime_error("glm5_next pack: shape element overflow on " + name);
    }
    elems *= ud;
  }
  return elems;
}

inline void RecordValidated(Glm5NextPackSummary& out, const st::TensorInfo& ti, const std::string& name) {
  ++out.total_tensors_validated;
  if (ti.dtype == "F16" && IsStrictFp32Tensor(name)) ++out.fp16_to_fp32_upcasts;
}

inline st::TensorInfo RequireFloatShape(st::Checkpoint& ck, const std::string& name,
                                        const std::vector<int64_t>& shape, Glm5NextPackSummary& out) {
  const st::TensorInfo ti = RequireTensor(ck, name);
  if (!IsFloatDtype(ti.dtype)) {
    throw std::runtime_error("glm5_next pack: tensor " + name + " has unsupported float dtype " + ti.dtype);
  }
  if (ti.shape != shape) {
    throw std::runtime_error("glm5_next pack: tensor " + name + " shape mismatch");
  }
  RecordValidated(out, ti, name);
  return ti;
}

inline st::TensorInfo RequireFloatAnyShape(st::Checkpoint& ck, const std::string& name,
                                           const std::vector<std::vector<int64_t>>& allowed_shapes,
                                           Glm5NextPackSummary& out) {
  const st::TensorInfo ti = RequireTensor(ck, name);
  if (!IsFloatDtype(ti.dtype)) {
    throw std::runtime_error("glm5_next pack: tensor " + name + " has unsupported float dtype " + ti.dtype);
  }
  for (const auto& allowed : allowed_shapes) {
    if (ti.shape == allowed) {
      RecordValidated(out, ti, name);
      return ti;
    }
  }
  throw std::runtime_error("glm5_next pack: tensor " + name + " shape mismatch");
}

inline st::TensorInfo RequireFloatElemCount(st::Checkpoint& ck, const std::string& name, size_t min_elems,
                                            size_t max_elems, Glm5NextPackSummary& out) {
  const st::TensorInfo ti = RequireTensor(ck, name);
  if (!IsFloatDtype(ti.dtype)) {
    throw std::runtime_error("glm5_next pack: tensor " + name + " has unsupported float dtype " + ti.dtype);
  }
  const size_t elems = TensorElemCount(ti, name);
  if (elems < min_elems || elems > max_elems) {
    throw std::runtime_error("glm5_next pack: tensor " + name + " element count out of expected bounds");
  }
  RecordValidated(out, ti, name);
  return ti;
}

inline int64_t CheckedMulInt64(int64_t a, int64_t b, const char* label) {
  if (a < 0 || b < 0 || (a > 0 && b > std::numeric_limits<int64_t>::max() / a)) {
    throw std::runtime_error(std::string("glm5_next pack: integer overflow computing ") + label);
  }
  return a * b;
}

inline int64_t CheckedAddInt64(int64_t a, int64_t b, const char* label) {
  if (a < 0 || b < 0 || a > std::numeric_limits<int64_t>::max() - b) {
    throw std::runtime_error(std::string("glm5_next pack: integer overflow computing ") + label);
  }
  return a + b;
}

// Width code of an EXL3 trellis with `words` int16 words per 16x16 tile (0 = unsupported).
// Integer widths K=2..8 have 16*K words; half-integer widths K2.5 (code 25, 40 words) and
// K3.5 (code 35, 56 words) are permitted on routed experts only (matching exl3/decode_support.h).
inline int Glm5NextTrellisK(int64_t words, bool allow_half_width) noexcept {
  if (words > 0 && words <= 8 * 13 && (words % 16) == 8) {
    if (!allow_half_width) return 0;
    const int code = static_cast<int>((words / 8 - 1) / 2) * 10 + 5;
    return crucible::HalfDecodeK(code) ? code : 0;
  }
  if (words <= 0 || (words % 16) != 0) return 0;
  const int64_t k = words / 16;
  if (k > std::numeric_limits<int>::max()) return 0;
  return crucible::LoadableDecodeK(static_cast<int>(k)) ? static_cast<int>(k) : 0;
}

inline Exl3LinearMeta ValidateExl3Linear(st::Checkpoint& ck, const std::string& prefix, int in_dim, int out_dim,
                                         bool require_bias, bool allow_optional_bias, bool allow_half_width,
                                         Glm5NextPackSummary& out) {
  if (in_dim <= 0 || out_dim <= 0 || (in_dim % 16) != 0 || (out_dim % 16) != 0) {
    throw std::runtime_error("glm5_next pack: unaligned EXL3 dimensions on " + prefix);
  }
  if (ck.Has(prefix + ".mcg")) {
    throw std::runtime_error("glm5_next pack: unsupported mcg codebook marker on " + prefix);
  }
  if (ck.Has(prefix + ".out_scales")) {
    throw std::runtime_error("glm5_next pack: unsupported unfused out_scales tensor on " + prefix);
  }

  const st::TensorInfo tr = RequireTensor(ck, prefix + ".trellis");
  const st::TensorInfo suh = RequireTensor(ck, prefix + ".suh");
  const st::TensorInfo svh = RequireTensor(ck, prefix + ".svh");
  const st::TensorInfo mul1 = RequireTensor(ck, prefix + ".mul1");

  if (tr.dtype != "I16" || tr.shape.size() != 3) {
    throw std::runtime_error("glm5_next pack: bad trellis dtype/rank on " + prefix);
  }
  if (tr.shape[0] != in_dim / 16) {
    throw std::runtime_error("glm5_next pack: trellis in-tile count mismatch on " + prefix);
  }
  if (tr.shape[1] != out_dim / 16) {
    throw std::runtime_error("glm5_next pack: trellis out-tile count mismatch on " + prefix);
  }
  const int k = Glm5NextTrellisK(tr.shape[2], allow_half_width);
  if (k == 0) {
    throw std::runtime_error("glm5_next pack: unsupported trellis K width on " + prefix);
  }
  if (suh.dtype != "F16" || suh.shape != std::vector<int64_t>{in_dim}) {
    throw std::runtime_error("glm5_next pack: bad suh on " + prefix);
  }
  if (svh.dtype != "F16" || svh.shape != std::vector<int64_t>{out_dim}) {
    throw std::runtime_error("glm5_next pack: bad svh on " + prefix);
  }
  if (mul1.dtype != "I32" || !mul1.shape.empty()) {
    throw std::runtime_error("glm5_next pack: bad mul1 marker tensor on " + prefix);
  }
  uint32_t marker = 0;
  ck.ReadBytes(prefix + ".mul1", &marker, sizeof(marker));
  if (marker != kExl3Mul1Marker) {
    throw std::runtime_error("glm5_next pack: unsupported EXL3 codebook marker on " + prefix);
  }
  out.total_tensors_validated += 4;

  bool has_bias = false;
  if (require_bias || (allow_optional_bias && ck.Has(prefix + ".bias"))) {
    RequireFloatShape(ck, prefix + ".bias", {out_dim}, out);
    has_bias = true;
  }
  return Exl3LinearMeta{prefix, in_dim, out_dim, k, marker, has_bias};
}

[[noreturn]] inline void ThrowMixedLinear(const std::string& prefix) {
  throw std::runtime_error("glm5_next pack: mixed dense/EXL3 tensors on " + prefix);
}

inline void RejectExl3Tensors(const st::Checkpoint& ck, const std::string& prefix) {
  for (const char* suffix : {".trellis", ".suh", ".svh", ".mul1", ".mcg", ".out_scales"}) {
    if (ck.Has(prefix + suffix)) ThrowMixedLinear(prefix);
  }
}

// A linear in an EXL3 pack can stay dense (community packs with a dense indexer.wq_b, vision linear or lm_head).
// Each prefix decides for itself, as the uploader does. Without either tensor, the EXL3 check names the missing trellis.
inline bool IsExl3Prefix(const st::Checkpoint& ck, const std::string& prefix, bool exl3_pack) {
  return exl3_pack && (ck.Has(prefix + ".trellis") || !ck.Has(prefix + ".weight"));
}

// The width code of a trellis that the uploader can size and split into tiles.
inline int RequireUploadTrellis(st::Checkpoint& ck, const std::string& prefix, int in_dim, int out_dim,
                                bool allow_half_width) {
  if (in_dim <= 0 || out_dim <= 0 || (in_dim % 128) != 0 || (out_dim % 128) != 0) {
    throw std::invalid_argument("glm5_next pack: EXL3 matrix dims must be positive multiples of 128 on " + prefix);
  }
  if (ck.Has(prefix + ".weight")) ThrowMixedLinear(prefix);
  const st::TensorInfo tr = RequireTensor(ck, prefix + ".trellis");
  if (tr.dtype != "I16" || tr.shape.size() != 3 || tr.shape[0] != in_dim / 16 || tr.shape[1] != out_dim / 16) {
    throw std::runtime_error("glm5_next pack: bad trellis dtype or shape on " + prefix);
  }
  const int k = Glm5NextTrellisK(tr.shape[2], allow_half_width);
  if (k == 0) throw std::runtime_error("glm5_next pack: unsupported trellis K width on " + prefix);
  return k;
}

inline st::TensorInfo RequireUploadWeight(st::Checkpoint& ck, const std::string& prefix, int in_dim, int out_dim) {
  RejectExl3Tensors(ck, prefix);
  const st::TensorInfo wi = RequireTensor(ck, prefix + ".weight");
  if (in_dim <= 0 || out_dim <= 0 || !IsFloatDtype(wi.dtype) || wi.shape != std::vector<int64_t>{out_dim, in_dim}) {
    throw std::runtime_error("glm5_next pack: bad dense weight dtype or shape on " + prefix);
  }
  return wi;
}

inline void ValidateLinear(st::Checkpoint& ck, const std::string& prefix, int in_dim, int out_dim, bool exl3,
                           bool require_bias, bool allow_optional_bias, Glm5NextPackSummary& out,
                           bool allow_half_width = false) {
  if (exl3) {
    if (ck.Has(prefix + ".weight")) ThrowMixedLinear(prefix);
    out.linears.push_back(
        ValidateExl3Linear(ck, prefix, in_dim, out_dim, require_bias, allow_optional_bias, allow_half_width, out));
  } else {
    RejectExl3Tensors(ck, prefix);
    RequireFloatShape(ck, prefix + ".weight", {out_dim, in_dim}, out);
    if (require_bias || (allow_optional_bias && ck.Has(prefix + ".bias"))) {
      RequireFloatShape(ck, prefix + ".bias", {out_dim}, out);
    }
  }
}

inline void ValidateMhcTensors(st::Checkpoint& ck, const std::string& lp, const Glm5NextGeometry& g,
                               Glm5NextPackSummary& out) {
  if (!g.mhc) return;
  const int64_t n = g.hc_mult;
  const int64_t h = g.hidden_size;
  const int64_t base_elems = CheckedMulInt64(n, CheckedAddInt64(n, 2, "hc_mult+2"), "hc_base");
  const int64_t fn_elems = CheckedMulInt64(base_elems, CheckedMulInt64(n, h, "hc_mult*hidden"), "hc_fn");
  for (const char* tag : {"hc_attn_", "hc_ffn_"}) {
    // Allow 1D or 2D storage layouts for base/fn/scale while enforcing exact total element counts.
    RequireFloatElemCount(ck, lp + tag + "base", static_cast<size_t>(base_elems), static_cast<size_t>(base_elems), out);
    RequireFloatElemCount(ck, lp + tag + "fn", static_cast<size_t>(fn_elems), static_cast<size_t>(fn_elems), out);
    RequireFloatElemCount(ck, lp + tag + "scale", 3, static_cast<size_t>(n + 2), out);
  }
}

inline void ValidateKdaAttn(st::Checkpoint& ck, const std::string& lp, const Glm5NextGeometry& g, bool exl3,
                            Glm5NextPackSummary& out) {
  const std::string ap = lp + "self_attn.";
  const int64_t kw = g.KdaProjWidth();
  const int64_t qkv_out = CheckedMulInt64(3, kw, "3*KdaProjWidth");
  if (qkv_out > std::numeric_limits<int>::max()) {
    throw std::runtime_error("glm5_next pack: KDA qkv_proj width exceeds int32");
  }
  ValidateLinear(ck, ap + "qkv_proj", g.hidden_size, static_cast<int>(qkv_out), exl3, false, false, out);
  ValidateLinear(ck, ap + "o_proj", static_cast<int>(kw), g.hidden_size, exl3, false, false, out);
  RequireFloatAnyShape(ck, ap + "o_norm.weight", {{g.kda_head_dim}, {kw}}, out);

  // Low-rank decay (f) and output-gate (g) bottleneck projections: enforce exact inner-rank match.
  const st::TensorInfo fa = RequireTensor(ck, ap + "f_a_proj.weight");
  const st::TensorInfo fb = RequireTensor(ck, ap + "f_b_proj.weight");
  if (!IsFloatDtype(fa.dtype) || !IsFloatDtype(fb.dtype) || fa.shape.size() != 2 || fb.shape.size() != 2 ||
      fa.shape[1] != g.hidden_size || fb.shape[0] != kw || fa.shape[0] <= 0 || fa.shape[0] != fb.shape[1]) {
    throw std::runtime_error("glm5_next pack: invalid KDA f_a_proj/f_b_proj shape at " + ap);
  }
  RecordValidated(out, fa, ap + "f_a_proj.weight");
  RecordValidated(out, fb, ap + "f_b_proj.weight");

  const st::TensorInfo ga = RequireTensor(ck, ap + "g_a_proj.weight");
  const st::TensorInfo gb = RequireTensor(ck, ap + "g_b_proj.weight");
  if (!IsFloatDtype(ga.dtype) || !IsFloatDtype(gb.dtype) || ga.shape.size() != 2 || gb.shape.size() != 2 ||
      ga.shape[1] != g.hidden_size || gb.shape[0] != kw || ga.shape[0] <= 0 || ga.shape[0] != gb.shape[1]) {
    throw std::runtime_error("glm5_next pack: invalid KDA g_a_proj/g_b_proj shape at " + ap);
  }
  RecordValidated(out, ga, ap + "g_a_proj.weight");
  RecordValidated(out, gb, ap + "g_b_proj.weight");

  RequireFloatElemCount(ck, ap + "A_log", static_cast<size_t>(g.kda_num_heads),
                        static_cast<size_t>(g.kda_num_heads), out);
  RequireFloatShape(ck, ap + "b_proj.weight", {g.kda_num_heads, g.hidden_size}, out);
  RequireFloatAnyShape(ck, ap + "conv1d.weight",
                       {{qkv_out, 1, g.kda_short_conv_kernel}, {qkv_out, g.kda_short_conv_kernel}}, out);
  RequireFloatAnyShape(ck, ap + "dt_bias", {{kw}, {g.kda_num_heads}}, out);
}

inline void ValidateMlaDsaAttn(st::Checkpoint& ck, const std::string& lp, const Glm5NextGeometry& g, bool exl3,
                               Glm5NextPackSummary& out) {
  const std::string ap = lp + "self_attn.";
  ValidateLinear(ck, ap + "q_a_proj", g.hidden_size, g.q_lora_rank, exl3, false, false, out);
  RequireFloatShape(ck, ap + "q_a_layernorm.weight", {g.q_lora_rank}, out);
  ValidateLinear(ck, ap + "q_b_proj", g.q_lora_rank, g.MlaQWidth(), exl3, false, false, out);
  ValidateLinear(ck, ap + "kv_a_proj_with_mqa", g.hidden_size, g.kv_lora_rank + g.qk_rope_head_dim, exl3, false,
                 false, out);
  RequireFloatShape(ck, ap + "kv_a_layernorm.weight", {g.kv_lora_rank}, out);
  const int64_t kv_b_rows = CheckedMulInt64(
      g.num_attention_heads, CheckedAddInt64(g.qk_nope_head_dim, g.v_head_dim, "qk_nope+v_dim"), "kv_b_proj rows");
  RequireFloatShape(ck, ap + "kv_b_proj.weight", {kv_b_rows, g.kv_lora_rank}, out);
  ValidateLinear(ck, ap + "o_proj", g.MlaVWidth(), g.hidden_size, exl3, false, false, out);

  // DSA pooled Lightning Indexer (verified against real sc_2.60bpw headers: ape is F32 [4, 128],
  // gate is F16 [128, 4096] = [index_head_dim, hidden_size]).
  // Community EXL3 packs (e.g. tekosML/GLM-5.3-Flash-EXL3-91GB) store indexer.wq_b.weight as
  // unquantized F16/BF16/F32 instead of an EXL3 trellis; fall back when .weight is present without EXL3 tensors.
  const std::string wq_b = ap + "indexer.wq_b";
  ValidateLinear(ck, wq_b, g.q_lora_rank, g.IndexerQWidth(), IsExl3Prefix(ck, wq_b, exl3), false, false, out);
  RequireFloatShape(ck, ap + "indexer.wk.weight", {g.index_head_dim, g.hidden_size}, out);
  RequireFloatShape(ck, ap + "indexer.k_norm.weight", {g.index_head_dim}, out);
  RequireFloatShape(ck, ap + "indexer.k_norm.bias", {g.index_head_dim}, out);
  RequireFloatShape(ck, ap + "indexer.weights_proj.weight", {g.index_n_heads, g.hidden_size}, out);
  RequireFloatShape(ck, ap + "indexer.index_kpool_compress_ape", {g.index_kpool, g.index_head_dim}, out);
  RequireFloatShape(ck, ap + "indexer.index_kpool_compress_gate", {g.index_head_dim, g.hidden_size}, out);
}

inline void ValidateDenseMlp(st::Checkpoint& ck, const std::string& lp, const Glm5NextGeometry& g, bool exl3,
                             Glm5NextPackSummary& out) {
  const std::string mp = lp + "mlp.";
  ValidateLinear(ck, mp + "gate_proj", g.hidden_size, g.intermediate_size, exl3, false, false, out);
  ValidateLinear(ck, mp + "up_proj", g.hidden_size, g.intermediate_size, exl3, false, false, out);
  ValidateLinear(ck, mp + "down_proj", g.intermediate_size, g.hidden_size, exl3, false, false, out);
}

inline void ValidateMoeMlp(st::Checkpoint& ck, const std::string& lp, const Glm5NextGeometry& g, bool exl3,
                           Glm5NextPackSummary& out) {
  const std::string mp = lp + "mlp.";
  RequireFloatShape(ck, mp + "gate.weight", {g.n_routed_experts, g.hidden_size}, out);
  RequireFloatShape(ck, mp + "gate.e_score_correction_bias", {g.n_routed_experts}, out);
  if (g.n_shared_experts > 0) {
    const int64_t sw64 = CheckedMulInt64(g.n_shared_experts, g.moe_intermediate_size, "shared_experts width");
    if (sw64 > std::numeric_limits<int>::max()) {
      throw std::runtime_error("glm5_next pack: shared_experts width exceeds int32");
    }
    const int sw = static_cast<int>(sw64);
    ValidateLinear(ck, mp + "shared_experts.gate_proj", g.hidden_size, sw, exl3, false, false, out);
    ValidateLinear(ck, mp + "shared_experts.up_proj", g.hidden_size, sw, exl3, false, false, out);
    ValidateLinear(ck, mp + "shared_experts.down_proj", sw, g.hidden_size, exl3, false, false, out);
  }
  for (int e = 0; e < g.n_routed_experts; ++e) {
    const std::string ep = mp + "experts." + std::to_string(e) + ".";
    // Routed experts may carry half-integer EXL3 widths (K2.5 = 40 words, K3.5 = 56 words).
    ValidateLinear(ck, ep + "gate_proj", g.hidden_size, g.moe_intermediate_size, exl3, false, false, out,
                   /*allow_half_width=*/true);
    ValidateLinear(ck, ep + "up_proj", g.hidden_size, g.moe_intermediate_size, exl3, false, false, out,
                   /*allow_half_width=*/true);
    ValidateLinear(ck, ep + "down_proj", g.moe_intermediate_size, g.hidden_size, exl3, false, false, out,
                   /*allow_half_width=*/true);
  }
}

inline void ValidateVisionTower(st::Checkpoint& ck, const Glm5NextVisionGeometry& v, bool exl3,
                                Glm5NextPackSummary& out) {
  const auto validate_linear = [&](const std::string& prefix, int in_dim, int out_dim, bool require_bias,
                                   bool allow_optional_bias) {
    ValidateLinear(ck, prefix, in_dim, out_dim, IsExl3Prefix(ck, prefix, exl3), require_bias, allow_optional_bias, out);
  };
  const int64_t qkv_rows = CheckedMulInt64(3, v.hidden_size, "3*vision.hidden_size");
  if (qkv_rows <= 0 || qkv_rows > std::numeric_limits<int>::max() || v.hidden_size > kVisionMaxHiddenSize) {
    throw std::runtime_error("glm5_next pack: vision qkv width exceeds limits");
  }
  RequireFloatShape(ck, "model.visual.patch_embed.proj.weight",
                    {v.hidden_size, v.in_channels, v.temporal_patch_size, v.patch_size, v.patch_size}, out);
  RequireFloatShape(ck, "model.visual.patch_embed.proj.bias", {v.hidden_size}, out);

  for (int b = 0; b < v.depth; ++b) {
    const std::string bp = VisionBlockPrefix(b);
    RequireFloatShape(ck, bp + "norm1.weight", {v.hidden_size}, out);
    RequireFloatShape(ck, bp + "norm2.weight", {v.hidden_size}, out);
    RequireFloatAnyShape(ck, bp + "attn.q_norm.weight", {{v.HeadDim()}, {v.hidden_size}}, out);
    RequireFloatAnyShape(ck, bp + "attn.k_norm.weight", {{v.HeadDim()}, {v.hidden_size}}, out);

    // The uploader takes either three EXL3 projections or the fused dense qkv, so a partial split is an error.
    RejectExl3Tensors(ck, bp + "attn.qkv");
    const bool has_split_exl3 = exl3 && (ck.Has(bp + "attn.q_proj.trellis") || ck.Has(bp + "attn.k_proj.trellis") ||
                                         ck.Has(bp + "attn.v_proj.trellis"));
    if (!has_split_exl3) {
      for (const char* name : {"attn.q_proj", "attn.k_proj", "attn.v_proj"}) RejectExl3Tensors(ck, bp + name);
    }
    if (has_split_exl3) {
      ValidateLinear(ck, bp + "attn.q_proj", v.hidden_size, v.hidden_size, true, v.attention_bias, false, out);
      ValidateLinear(ck, bp + "attn.k_proj", v.hidden_size, v.hidden_size, true, v.attention_bias, false, out);
      ValidateLinear(ck, bp + "attn.v_proj", v.hidden_size, v.hidden_size, true, v.attention_bias, false, out);
      ++out.vision_exl3_split_blocks;
      // Real sc_2.60bpw also retains unquantized attn.qkv.{weight,bias}; validate if present.
      if (ck.Has(bp + "attn.qkv.weight")) {
        RequireFloatShape(ck, bp + "attn.qkv.weight", {qkv_rows, v.hidden_size}, out);
        if (v.attention_bias && ck.Has(bp + "attn.qkv.bias")) {
          RequireFloatShape(ck, bp + "attn.qkv.bias", {qkv_rows}, out);
        }
        ++out.vision_qkv_fallback_blocks;
      }
    } else if (ck.Has(bp + "attn.qkv.weight")) {
      RequireFloatShape(ck, bp + "attn.qkv.weight", {qkv_rows, v.hidden_size}, out);
      if (v.attention_bias) RequireFloatShape(ck, bp + "attn.qkv.bias", {qkv_rows}, out);
      ++out.vision_qkv_fallback_blocks;
    } else {
      throw std::runtime_error("glm5_next pack: missing vision QKV tensors at " + bp);
    }

    validate_linear(bp + "attn.proj", v.hidden_size, v.hidden_size, v.attention_bias, false);
    validate_linear(bp + "mlp.gate_proj", v.hidden_size, v.intermediate_size, v.attention_bias, false);
    validate_linear(bp + "mlp.up_proj", v.hidden_size, v.intermediate_size, v.attention_bias, false);
    validate_linear(bp + "mlp.down_proj", v.intermediate_size, v.hidden_size, v.attention_bias, false);
    ++out.num_vision_blocks_validated;
  }

  RequireFloatShape(ck, "model.visual.post_layernorm.weight", {v.hidden_size}, out);
  const st::TensorInfo ds = RequireFloatAnyShape(
      ck, "model.visual.downsample.weight",
      {{v.out_hidden_size, v.hidden_size, v.spatial_merge_size, v.spatial_merge_size},
       {v.MergedWidth(), v.hidden_size, v.spatial_merge_size, v.spatial_merge_size}},
      out);
  const int merged_in = static_cast<int>(ds.shape[0]);
  RequireFloatShape(ck, "model.visual.downsample.bias", {merged_in}, out);

  validate_linear("model.visual.merger.proj", merged_in, v.out_hidden_size, false, true);
  RequireFloatShape(ck, "model.visual.merger.post_projection_norm.weight", {v.out_hidden_size}, out);
  RequireFloatShape(ck, "model.visual.merger.post_projection_norm.bias", {v.out_hidden_size}, out);
  validate_linear("model.visual.merger.gate_proj", v.out_hidden_size, v.projection_intermediate_size, false, true);
  validate_linear("model.visual.merger.up_proj", v.out_hidden_size, v.projection_intermediate_size, false, true);
  validate_linear("model.visual.merger.down_proj", v.projection_intermediate_size, v.out_hidden_size, false, true);
}

}  // namespace detail

// Detects pack format (EXL3 mul1 vs dense BF16/F16/F32) and fail-closed validates every required tensor
// in ck against cfg (text trunk, MTP layers, and vision tower when cfg.has_vision).
inline Glm5NextPackSummary ValidateGlm5NextPack(st::Checkpoint& ck, const Glm5NextConfig& cfg) {
  const Glm5NextGeometry& g = cfg.geom;
  if (!g.IsValid()) throw std::runtime_error("glm5_next pack: invalid text geometry");
  if (cfg.layer_types.size() != static_cast<size_t>(g.num_hidden_layers) ||
      cfg.mlp_layer_types.size() != static_cast<size_t>(g.num_hidden_layers)) {
    throw std::runtime_error("glm5_next pack: layer_types/mlp_layer_types length mismatch");
  }
  if (cfg.has_vision && !cfg.vision.IsValid()) {
    throw std::runtime_error("glm5_next pack: invalid vision geometry");
  }

  st::NoMappedReads no_mapped_reads(ck);
  Glm5NextPackSummary out;
  const bool exl3 = ck.Has("model.language_model.layers.0.self_attn.qkv_proj.trellis") ||
                    ck.Has("model.language_model.layers.0.self_attn.q_a_proj.trellis") ||
                    ck.Has("lm_head.trellis");
  out.format = exl3 ? PackFormat::kExl3Mul1 : PackFormat::kDenseBf16;
  if (exl3) {
    ck.Prefetch(ck.NamesEndingWith(".mul1"));
  }

  detail::RequireFloatShape(ck, "model.language_model.embed_tokens.weight", {g.vocab_size, g.hidden_size}, out);
  detail::RequireFloatShape(ck, "model.language_model.norm.weight", {g.hidden_size}, out);
  if (!g.tie_word_embeddings) {
    detail::ValidateLinear(ck, "lm_head", g.hidden_size, g.vocab_size, detail::IsExl3Prefix(ck, "lm_head", exl3), false,
                           false, out);
  }

  for (int l = 0; l < g.num_hidden_layers; ++l) {
    const std::string lp = LayerPrefix(l);
    detail::ValidateMhcTensors(ck, lp, g, out);
    detail::RequireFloatShape(ck, lp + "input_layernorm.weight", {g.hidden_size}, out);
    detail::RequireFloatShape(ck, lp + "post_attention_layernorm.weight", {g.hidden_size}, out);
    if (cfg.layer_types[static_cast<size_t>(l)] == LayerKind::kLinearKda) {
      detail::ValidateKdaAttn(ck, lp, g, exl3, out);
    } else {
      detail::ValidateMlaDsaAttn(ck, lp, g, exl3, out);
    }
    if (cfg.mlp_layer_types[static_cast<size_t>(l)] == MlpKind::kDense) {
      detail::ValidateDenseMlp(ck, lp, g, exl3, out);
    } else {
      detail::ValidateMoeMlp(ck, lp, g, exl3, out);
    }
    ++out.num_layers_validated;
  }

  for (int m = 0; m < g.num_nextn_predict_layers; ++m) {
    const std::string lp = LayerPrefix(g.num_hidden_layers + m);
    detail::RequireFloatShape(ck, lp + "enorm.weight", {g.hidden_size}, out);
    detail::RequireFloatShape(ck, lp + "hnorm.weight", {g.hidden_size}, out);
    const int64_t eh_in64 = detail::CheckedMulInt64(2, g.hidden_size, "2*hidden_size");
    if (eh_in64 > std::numeric_limits<int>::max()) {
      throw std::runtime_error("glm5_next pack: MTP eh_proj input width exceeds int32");
    }
    detail::ValidateLinear(ck, lp + "eh_proj", static_cast<int>(eh_in64), g.hidden_size, exl3, false, false, out);
    detail::RequireFloatShape(ck, lp + "shared_head.norm.weight", {g.hidden_size}, out);
    detail::RequireFloatShape(ck, lp + "input_layernorm.weight", {g.hidden_size}, out);
    detail::RequireFloatShape(ck, lp + "post_attention_layernorm.weight", {g.hidden_size}, out);
    detail::ValidateMlaDsaAttn(ck, lp, g, exl3, out);
    detail::ValidateMoeMlp(ck, lp, g, exl3, out);
    ++out.num_mtp_layers_validated;
  }

  if (cfg.has_vision) {
    detail::ValidateVisionTower(ck, cfg.vision, exl3, out);
  }

  return out;
}

// Reads an F32, BF16, or F16 tensor from ck into host float32.
inline std::vector<float> LoadTensorF32(st::Checkpoint& ck, const std::string& name, size_t expected_elems) {
  const st::TensorInfo ti = detail::RequireTensor(ck, name);
  const size_t elems = detail::TensorElemCount(ti, name);
  if (elems != expected_elems) {
    throw std::runtime_error("glm5_next pack: element count mismatch on " + name);
  }
  const uint8_t* raw = ck.Data(name);
  std::vector<float> out(elems);
  if (ti.dtype == "F32") {
    std::memcpy(out.data(), raw, elems * sizeof(float));
  } else if (ti.dtype == "BF16") {
    for (size_t i = 0; i < elems; ++i) {
      uint16_t b = 0;
      std::memcpy(&b, raw + i * 2, 2);
      out[i] = detail::Bf16BitsToF32(b);
    }
  } else if (ti.dtype == "F16") {
    for (size_t i = 0; i < elems; ++i) {
      uint16_t b = 0;
      std::memcpy(&b, raw + i * 2, 2);
      out[i] = crucible::EmbedF16ToF32(b);
    }
  } else {
    throw std::runtime_error("glm5_next pack: cannot widen dtype " + ti.dtype + " on " + name);
  }
  return out;
}

// Repacks row-major EXL3 safetensors trellis [A=I/16, B=O/16, words] I16 into Crucible
// column-block-major order [B, A, TileDwords(k)] U32 consumed by engine/exl3/ kernels.
// Supports both integer K=2..8 and half-integer routed-expert K2.5 (code 25, 20 dwords) / K3.5 (code 35, 28 dwords).
inline void RepackExl3TrellisToCrucible(const uint8_t* src_bytes, int in_dim, int out_dim, int k,
                                        uint32_t* dst_tiles) {
  if (!src_bytes || !dst_tiles) {
    throw std::invalid_argument("glm5_next pack: null pointer in RepackExl3TrellisToCrucible");
  }
  if (in_dim <= 0 || out_dim <= 0 || (in_dim % 128) != 0 || (out_dim % 128) != 0 || !crucible::LoadableExpertK(k)) {
    throw std::invalid_argument("glm5_next pack: invalid EXL3 geometry or K for tile repack");
  }
  const int a_blocks = in_dim / 16;
  const int b_blocks = out_dim / 16;
  const size_t t_dwords = static_cast<size_t>(crucible::TileDwords(k));
  const size_t t_bytes = t_dwords * sizeof(uint32_t);
  // Read src_bytes sequentially in row-major order [a][b] to avoid strided page-fault thrashing.
  for (int a = 0; a < a_blocks; ++a) {
    const uint8_t* src_row = src_bytes + static_cast<size_t>(a) * static_cast<size_t>(b_blocks) * t_bytes;
    for (int b = 0; b < b_blocks; ++b) {
      const size_t dst_tile = static_cast<size_t>(b) * static_cast<size_t>(a_blocks) + static_cast<size_t>(a);
      std::memcpy(dst_tiles + dst_tile * t_dwords, src_row + static_cast<size_t>(b) * t_bytes, t_bytes);
    }
  }
}

// Pure-host Mul1 codebook decode matching engine/exl3/kernels/exl3_gemv.h (Mul1Product + Mul1Pair).
inline float DecodeExl3Mul1State(uint32_t state16) noexcept {
  const uint32_t p = (state16 & 0xFFFFu) * kExl3Mul1Marker;
  const uint32_t bsum = (p & 0xFFu) + ((p >> 8) & 0xFFu) + ((p >> 16) & 0xFFu) + ((p >> 24) & 0xFFu);
  const float base = crucible::EmbedF16ToF32(static_cast<uint16_t>(0x6400u + bsum));
  const float inv = crucible::EmbedF16ToF32(0x1EEEu);
  const float bias = crucible::EmbedF16ToF32(0xC931u);
  return std::fma(base, inv, bias);
}

// Pure-host orthonormal 128-point Walsh-Hadamard transform (matching engine/gfx1151/common.h Wht128 * kHadNorm).
inline void HostWht128Norm(float* x) noexcept {
  for (int len = 1; len < 128; len <<= 1) {
    for (int i = 0; i < 128; i += (len << 1)) {
      for (int j = 0; j < len; ++j) {
        const float u = x[i + j];
        const float v = x[i + j + len];
        x[i + j] = u + v;
        x[i + j + len] = u - v;
      }
    }
  }
  constexpr float kNorm = 0.08838834764831844f;  // 1 / sqrt(128)
  for (int i = 0; i < 128; ++i) x[i] *= kNorm;
}

// Pure-host exact EXL3 mul1 linear forward y[O] = (H_O(W_hat^T H_I(x * suh))) * svh + bias
// matching engine/exl3/exl3.h for both integer K=2..8 and half-integer K2.5 (25) / K3.5 (35).
inline void HostExl3Mul1MatVec(const uint32_t* crucible_tiles, const uint16_t* suh_f16, const uint16_t* svh_f16,
                               const float* bias, const float* x_in, int in_dim, int out_dim, int k, float* y_out) {
  if (!crucible_tiles || !suh_f16 || !svh_f16 || !x_in || !y_out) {
    throw std::invalid_argument("glm5_next pack: null pointer in HostExl3Mul1MatVec");
  }
  if (in_dim <= 0 || out_dim <= 0 || (in_dim % 128) != 0 || (out_dim % 128) != 0 || !crucible::LoadableExpertK(k)) {
    throw std::invalid_argument("glm5_next pack: invalid dims or K in HostExl3Mul1MatVec");
  }
  std::vector<float> xh(static_cast<size_t>(in_dim));
  for (int blk = 0; blk < in_dim; blk += 128) {
    for (int i = 0; i < 128; ++i) {
      xh[static_cast<size_t>(blk + i)] = x_in[blk + i] * crucible::EmbedF16ToF32(suh_f16[blk + i]);
    }
    HostWht128Norm(xh.data() + blk);
  }

  const int A = in_dim / 16;
  const int B = out_dim / 16;
  const int T = crucible::TileDwords(k);
  std::vector<float> partial(static_cast<size_t>(out_dim), 0.0f);

  auto run_k = [&]<int KCode>() {
    for (int b = 0; b < B; ++b) {
      double col_acc[16] = {};
      for (int a = 0; a < A; ++a) {
        const uint32_t* tile = crucible_tiles + (static_cast<size_t>(b) * A + a) * static_cast<size_t>(T);
        for (int lane = 0; lane < 32; ++lane) {
          const crucible::LaneWindow<KCode> win(lane);
          const uint32_t w0 = tile[win.d0];
          const uint32_t w1 = tile[(win.d0 + 1) % T];
          const uint32_t w2 = tile[(win.d0 + 2) % T];
          uint32_t st[8];
          crucible::LaneStates<KCode>(w0, w1, w2, win.shift, st);
          const int r0 = 2 * (lane & 3);
          const int c0 = lane >> 2;
          const int rows[4] = {r0, r0 + 1, r0 + 8, r0 + 9};
          for (int e = 0; e < 4; ++e) {
            col_acc[c0] += double(DecodeExl3Mul1State(st[e])) * double(xh[static_cast<size_t>(a * 16 + rows[e])]);
            col_acc[c0 + 8] +=
                double(DecodeExl3Mul1State(st[e + 4])) * double(xh[static_cast<size_t>(a * 16 + rows[e])]);
          }
        }
      }
      for (int c = 0; c < 16; ++c) partial[static_cast<size_t>(b * 16 + c)] = static_cast<float>(col_acc[c]);
    }
  };

  switch (k) {
    case 2: run_k.template operator()<2>(); break;
    case 3: run_k.template operator()<3>(); break;
    case 4: run_k.template operator()<4>(); break;
    case 5: run_k.template operator()<5>(); break;
    case 6: run_k.template operator()<6>(); break;
    case 7: run_k.template operator()<7>(); break;
    case 8: run_k.template operator()<8>(); break;
    case 25: run_k.template operator()<25>(); break;
    case 35: run_k.template operator()<35>(); break;
    default: throw std::invalid_argument("glm5_next pack: unsupported EXL3 K");
  }

  for (int blk = 0; blk < out_dim; blk += 128) {
    float buf[128];
    std::memcpy(buf, partial.data() + blk, 128 * sizeof(float));
    HostWht128Norm(buf);
    for (int i = 0; i < 128; ++i) {
      float v = buf[i] * crucible::EmbedF16ToF32(svh_f16[blk + i]);
      if (bias) v += bias[blk + i];
      y_out[blk + i] = v;
    }
  }
}

}  // namespace crucible::glm5next
