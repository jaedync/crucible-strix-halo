// Fail-closed checkpoint validator and host F32 tensor loader for inkling2_loop packs.
// Supports public ExLlamaV3 mul1 packs (turboderp, trjxter), upstream NVFP4/MXFP8 packs, and dense BF16/F32 packs.
#pragma once

#include "../../exl3/decode_support.h"
#include "../../exl3/embed_trellis.h"
#include "../../exl3/safetensors.h"
#include "geometry.h"
#include "quant_embed.h"
#include "tensors.h"

#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace crucible::inkling2 {

struct Exl3LinearMeta {
  std::string prefix;
  int in_dim = 0;
  int out_dim = 0;
  int k = 0;
  uint32_t mul1_marker = 0;
};

struct PackSummary {
  PackFormat format = PackFormat::kDenseBf16;
  bool quantized_embed = false;
  int embed_k = 0;
  int unembed_out_dim = 0;
  int unembed_k = 0;
  bool bf16_head = false;
  int fp16_to_fp32_upcasts = 0;
  std::vector<Exl3LinearMeta> linears;

  bool Exl3Attention() const {
    return format == PackFormat::kExl3Mul1 || format == PackFormat::kExl3WithBlockFpExperts;
  }
  bool BlockFpExperts() const {
    return format == PackFormat::kUpstreamBlockFp || format == PackFormat::kExl3WithBlockFpExperts;
  }
};

namespace detail {

inline float Bf16BitsToF32(uint16_t b) noexcept {
  uint32_t u = uint32_t(b) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

inline bool IsFloatDtype(const std::string& dt) noexcept {
  return dt == "F32" || dt == "BF16" || dt == "F16";
}

inline st::TensorInfo RequireTensor(st::Checkpoint& ck, const std::string& name) {
  if (!ck.Has(name)) throw std::runtime_error("inkling2 pack: missing required tensor " + name);
  return ck.Info(name);
}

inline void RequireFloatShape(st::Checkpoint& ck, const std::string& name, const std::vector<int64_t>& shape,
                              int* upcast_counter = nullptr) {
  const st::TensorInfo& ti = RequireTensor(ck, name);
  if (!IsFloatDtype(ti.dtype)) {
    throw std::runtime_error("inkling2 pack: tensor " + name + " has unsupported float dtype " + ti.dtype);
  }
  if (ti.shape != shape) {
    throw std::runtime_error("inkling2 pack: tensor " + name + " shape mismatch");
  }
  if (upcast_counter && ti.dtype == "F16" && IsStrictFp32Tensor(name)) ++(*upcast_counter);
}

inline Exl3LinearMeta ValidateExl3Linear(st::Checkpoint& ck, const std::string& prefix, int in_dim, int out_dim,
                                         bool allow_padded_out = false) {
  if ((in_dim % 16) != 0 || (!allow_padded_out && (out_dim % 16) != 0)) {
    throw std::runtime_error("inkling2 pack: unaligned EXL3 dimensions on " + prefix);
  }
  if (ck.Has(prefix + ".mcg")) {
    throw std::runtime_error("inkling2 pack: unsupported mcg codebook marker on " + prefix);
  }
  if (ck.Has(prefix + ".out_scales")) {
    throw std::runtime_error("inkling2 pack: unsupported unfused out_scales tensor on " + prefix);
  }
  const st::TensorInfo tr = RequireTensor(ck, prefix + ".trellis");
  const st::TensorInfo suh = RequireTensor(ck, prefix + ".suh");
  const st::TensorInfo svh = RequireTensor(ck, prefix + ".svh");
  const st::TensorInfo mul1 = RequireTensor(ck, prefix + ".mul1");

  if (tr.dtype != "I16" || tr.shape.size() != 3) {
    throw std::runtime_error("inkling2 pack: bad trellis dtype/rank on " + prefix);
  }
  if (tr.shape[0] != in_dim / 16) {
    throw std::runtime_error("inkling2 pack: trellis in-tile count mismatch on " + prefix);
  }
  if (tr.shape[2] <= 0 || (tr.shape[2] % 16) != 0) {
    throw std::runtime_error("inkling2 pack: trellis K dimension not multiple of 16 on " + prefix);
  }
  const int64_t k = tr.shape[2] / 16;
  if (k > crucible::kMaxWideDecodeK || !crucible::LoadableDecodeK(int(k))) {
    throw std::runtime_error("inkling2 pack: trellis K out of range [2,8] on " + prefix);
  }
  if (tr.shape[1] <= 0 || tr.shape[1] > std::numeric_limits<int>::max() / 16) {
    throw std::runtime_error("inkling2 pack: trellis out dimension overflow on " + prefix);
  }
  const int64_t actual_out = tr.shape[1] * 16;
  if (allow_padded_out ? (actual_out < out_dim) : (actual_out != out_dim)) {
    throw std::runtime_error("inkling2 pack: trellis out-tile count mismatch on " + prefix);
  }
  if (suh.dtype != "F16" || suh.shape != std::vector<int64_t>{in_dim}) {
    throw std::runtime_error("inkling2 pack: bad suh on " + prefix);
  }
  if (svh.dtype != "F16" || svh.shape != std::vector<int64_t>{actual_out}) {
    throw std::runtime_error("inkling2 pack: bad svh on " + prefix);
  }
  if (mul1.dtype != "I32" || !mul1.shape.empty()) {
    throw std::runtime_error("inkling2 pack: bad mul1 marker tensor on " + prefix);
  }
  uint32_t marker = 0;
  ck.ReadBytes(prefix + ".mul1", &marker, sizeof(marker));
  if (marker != kExl3Mul1Marker) {
    throw std::runtime_error("inkling2 pack: unsupported EXL3 codebook marker on " + prefix);
  }
  return Exl3LinearMeta{prefix, in_dim, int(actual_out), int(k), marker};
}

inline void ValidateBlockFpExperts(st::Checkpoint& ck, int l, const Inkling2Geometry& g) {
  const std::string p = "model.llm.layers." + std::to_string(l) + ".mlp.experts.";
  const st::TensorInfo& w13 = RequireTensor(ck, p + "w13_weight");
  const st::TensorInfo& w2 = RequireTensor(ck, p + "w2_weight");
  const st::TensorInfo& s13 = RequireTensor(ck, p + "w13_weight_scale");
  const st::TensorInfo& s2 = RequireTensor(ck, p + "w2_weight_scale");
  const int rows13 = 2 * g.moe_inter;
  if (w13.dtype == "U8" && w2.dtype == "U8") {
    if ((g.hidden % 16) != 0 || (g.moe_inter % 16) != 0) {
      throw std::runtime_error("inkling2 pack: NVFP4 dimensions must be multiples of 16");
    }
    if (w13.shape != std::vector<int64_t>{g.n_experts, rows13, g.hidden / 2} ||
        w2.shape != std::vector<int64_t>{g.n_experts, g.hidden, g.moe_inter / 2}) {
      throw std::runtime_error("inkling2 pack: NVFP4 expert shape mismatch at layer " + std::to_string(l));
    }
    if (s13.dtype != "F8_E4M3" || s13.shape != std::vector<int64_t>{g.n_experts, rows13, g.hidden / 16} ||
        s2.dtype != "F8_E4M3" || s2.shape != std::vector<int64_t>{g.n_experts, g.hidden, g.moe_inter / 16}) {
      throw std::runtime_error("inkling2 pack: NVFP4 scale mismatch at layer " + std::to_string(l));
    }
    RequireFloatShape(ck, p + "w13_weight_amax", {g.n_experts});
    RequireFloatShape(ck, p + "w13_weight_outer_scale_denominator", {1});
    RequireFloatShape(ck, p + "w2_weight_amax", {g.n_experts});
    RequireFloatShape(ck, p + "w2_weight_outer_scale_denominator", {1});
  } else if (w13.dtype == "F8_E4M3" && w2.dtype == "F8_E4M3") {
    if ((g.hidden % 32) != 0 || (g.moe_inter % 32) != 0) {
      throw std::runtime_error("inkling2 pack: MXFP8 dimensions must be multiples of 32");
    }
    if (w13.shape != std::vector<int64_t>{g.n_experts, rows13, g.hidden} ||
        w2.shape != std::vector<int64_t>{g.n_experts, g.hidden, g.moe_inter}) {
      throw std::runtime_error("inkling2 pack: MXFP8 expert shape mismatch at layer " + std::to_string(l));
    }
    if (s13.dtype != "U8" || s13.shape != std::vector<int64_t>{g.n_experts, rows13, g.hidden / 32} ||
        s2.dtype != "U8" || s2.shape != std::vector<int64_t>{g.n_experts, g.hidden, g.moe_inter / 32}) {
      throw std::runtime_error("inkling2 pack: MXFP8 scale mismatch at layer " + std::to_string(l));
    }
  } else {
    throw std::runtime_error("inkling2 pack: unsupported expert dtype at layer " + std::to_string(l));
  }
}

inline void ValidateLayerCommon(st::Checkpoint& ck, int l, const Inkling2Geometry& g, PackSummary& out) {
  const std::string lp = "model.llm.layers." + std::to_string(l) + ".";
  const int q_dim = g.q_heads * g.head_dim;
  const int kv_dim = g.kv_heads * g.head_dim;
  const int r_dim = g.q_heads * g.d_rel;
  int* up = &out.fp16_to_fp32_upcasts;

  if (out.Exl3Attention()) {
    out.linears.push_back(ValidateExl3Linear(ck, lp + "attn.wq_du", g.hidden, q_dim));
    out.linears.push_back(ValidateExl3Linear(ck, lp + "attn.wk_dv", g.hidden, kv_dim));
    out.linears.push_back(ValidateExl3Linear(ck, lp + "attn.wv_dv", g.hidden, kv_dim));
    out.linears.push_back(ValidateExl3Linear(ck, lp + "attn.wo_ud", q_dim, g.hidden));
    out.linears.push_back(ValidateExl3Linear(ck, lp + "attn.gate_attn", g.hidden, q_dim));
    out.linears.push_back(ValidateExl3Linear(ck, lp + "attn.wr_du", g.hidden, r_dim));
  } else {
    RequireFloatShape(ck, lp + "attn.wq_du.weight", {q_dim, g.hidden}, up);
    RequireFloatShape(ck, lp + "attn.wk_dv.weight", {kv_dim, g.hidden}, up);
    RequireFloatShape(ck, lp + "attn.wv_dv.weight", {kv_dim, g.hidden}, up);
    RequireFloatShape(ck, lp + "attn.wo_ud.weight", {g.hidden, q_dim}, up);
    RequireFloatShape(ck, lp + "attn.gate_attn.weight", {q_dim, g.hidden}, up);
    RequireFloatShape(ck, lp + "attn.wr_du.weight", {r_dim, g.hidden}, up);
  }
  RequireFloatShape(ck, lp + "attn.attn_sink_proj.weight", {g.q_heads, g.hidden}, up);
  RequireFloatShape(ck, lp + "attn.q_l2_clip.scale", {g.q_heads, g.head_dim}, up);
  RequireFloatShape(ck, lp + "attn.rel_l2_clip.scale", {g.q_heads, g.d_rel}, up);
  const int rel_ext = g.IsFullAttn(l) ? g.rel_extent : g.sliding_window;
  RequireFloatShape(ck, lp + "attn.rel_logits_proj.proj", {g.d_rel, rel_ext}, up);

  if (g.IsFullAttn(l)) {
    RequireFloatShape(ck, lp + "attn.k_sconv.static_w", {g.sconv_kernel, kv_dim}, up);
    RequireFloatShape(ck, lp + "attn.k_sconv.weight_proj", {g.kv_heads * g.sconv_kernel, g.hidden}, up);
    RequireFloatShape(ck, lp + "attn.v_sconv.static_w", {g.sconv_kernel, kv_dim}, up);
    RequireFloatShape(ck, lp + "attn.v_sconv.weight_proj", {g.kv_heads * g.sconv_kernel, g.hidden}, up);
    RequireFloatShape(ck, lp + "q_input_norm.weight", {g.hidden}, up);
    RequireFloatShape(ck, lp + "k_input_norm.weight", {g.hidden}, up);
    RequireFloatShape(ck, lp + "v_input_norm.weight", {g.hidden}, up);
  } else {
    RequireFloatShape(ck, lp + "attn.k_sconv.weight", {kv_dim, 1, g.sconv_kernel}, up);
    RequireFloatShape(ck, lp + "attn.v_sconv.weight", {kv_dim, 1, g.sconv_kernel}, up);
    RequireFloatShape(ck, lp + "attn_norm.weight", {g.hidden}, up);
  }
  RequireFloatShape(ck, lp + "attn_sconv.weight", {g.hidden, 1, g.sconv_kernel}, up);
  RequireFloatShape(ck, lp + "mlp_norm.weight", {g.hidden}, up);
  RequireFloatShape(ck, lp + "mlp_sconv.weight", {g.hidden, 1, g.sconv_kernel}, up);
  RequireFloatShape(ck, lp + "mlp.gate.weight", {g.n_experts, g.hidden}, up);
  RequireFloatShape(ck, lp + "mlp.gate.bias", {g.n_experts}, up);

  if (out.format == PackFormat::kExl3Mul1) {
    for (int e = 0; e < g.n_experts; ++e) {
      const std::string ep = lp + "mlp.experts." + std::to_string(e) + ".";
      out.linears.push_back(ValidateExl3Linear(ck, ep + "gate_proj", g.hidden, g.moe_inter));
      out.linears.push_back(ValidateExl3Linear(ck, ep + "up_proj", g.hidden, g.moe_inter));
      out.linears.push_back(ValidateExl3Linear(ck, ep + "down_proj", g.moe_inter, g.hidden));
    }
  } else if (out.BlockFpExperts()) {
    if (ck.Has(lp + "mlp.experts.0.gate_proj.trellis")) {
      throw std::runtime_error("inkling2 pack: ambiguous block FP and EXL3 experts at layer " + std::to_string(l));
    }
    ValidateBlockFpExperts(ck, l, g);
  } else {
    RequireFloatShape(ck, lp + "mlp.experts.w13_weight", {g.n_experts, 2 * g.moe_inter, g.hidden}, up);
    RequireFloatShape(ck, lp + "mlp.experts.w2_weight", {g.n_experts, g.hidden, g.moe_inter}, up);
  }

  if (g.IsLoopLayer(l)) {
    for (const char* tag : {"attn", "k", "v", "mlp"}) {
      const std::string cp = lp + "controllers." + tag + ".";
      RequireFloatShape(ck, cp + "down_weight", {g.loop_gate_rank, 2 * g.hidden}, up);
      RequireFloatShape(ck, cp + "gain_weight", {g.hidden, g.loop_gate_rank}, up);
      RequireFloatShape(ck, cp + "forget_weight", {g.hidden, g.loop_gate_rank}, up);
    }
  }
}

}  // namespace detail

// Detects format and validates every required text-trunk tensor in ck against g. Fails closed via std::runtime_error.
inline PackSummary ValidatePack(st::Checkpoint& ck, const Inkling2Geometry& g) {
  if (!g.IsValid()) throw std::runtime_error("inkling2 pack: invalid geometry");
  st::NoMappedReads no_mapped_reads(ck);
  PackSummary out;
  const bool block_fp = ck.Has("model.llm.layers.0.mlp.experts.w13_weight_scale");
  if (ck.Has("model.llm.layers.0.attn.wq_du.trellis")) {
    out.format = block_fp ? PackFormat::kExl3WithBlockFpExperts : PackFormat::kExl3Mul1;
    ck.Prefetch(ck.NamesEndingWith(".mul1"));
  } else if (block_fp) {
    out.format = PackFormat::kUpstreamBlockFp;
  } else {
    out.format = PackFormat::kDenseBf16;
  }

  int* up = &out.fp16_to_fp32_upcasts;
  if (ck.Has("model.llm.embed.trellis")) {
    const st::TensorInfo& tr = detail::RequireTensor(ck, "model.llm.embed.trellis");
    const st::TensorInfo& sg = detail::RequireTensor(ck, "model.llm.embed.signs");
    if (tr.dtype != "I16" || tr.shape.size() != 2 || tr.shape[0] != g.vocab) {
      throw std::runtime_error("inkling2 pack: bad embed.trellis dtype or shape");
    }
    const int k = crucible::EmbedTrellisK(tr.shape[1], g.hidden);
    if (k == 0) throw std::runtime_error("inkling2 pack: invalid embed.trellis row width");
    const int groups = crucible::EmbedTrellisGroups(g.hidden);
    if (sg.dtype != "F16" || sg.shape != std::vector<int64_t>{groups, crucible::kEmbedGroupDim}) {
      throw std::runtime_error("inkling2 pack: bad embed.signs dtype or shape");
    }
    out.quantized_embed = true;
    out.embed_k = k;
  } else {
    detail::RequireFloatShape(ck, "model.llm.embed.weight", {g.vocab, g.hidden}, up);
  }
  detail::RequireFloatShape(ck, "model.llm.embed_norm.weight", {g.hidden}, up);
  detail::RequireFloatShape(ck, "model.llm.norm.weight", {g.hidden}, up);

  if (out.Exl3Attention() && ck.Has("model.llm.unembed.trellis")) {
    const auto head = detail::ValidateExl3Linear(ck, "model.llm.unembed", g.hidden, g.unpadded_vocab,
                                                 /*allow_padded_out=*/true);
    out.unembed_out_dim = head.out_dim;
    out.unembed_k = head.k;
    out.linears.push_back(head);
  } else {
    const st::TensorInfo& uh = detail::RequireTensor(ck, "model.llm.unembed.weight");
    if (!detail::IsFloatDtype(uh.dtype) || uh.shape.size() != 2 || uh.shape[0] < g.unpadded_vocab ||
        uh.shape[1] != g.hidden) {
      throw std::runtime_error("inkling2 pack: bad unembed.weight dtype or shape");
    }
    out.unembed_out_dim = int(uh.shape[0]);
    out.bf16_head = uh.dtype == "BF16";
  }

  detail::RequireFloatShape(ck, "model.llm.attn_res.output_query", {g.hidden}, up);
  for (int l = 0; l < g.layers; ++l) {
    detail::RequireFloatShape(ck, "model.llm.attn_res.mlp_queries." + std::to_string(l), {g.hidden}, up);
    if (l > 0) {
      const std::string qname = "model.llm.attn_res.attn_queries." + std::to_string(AttnQueryIndexForLayer(l));
      const std::vector<int64_t> want = g.IsFullAttn(l) ? std::vector<int64_t>{3, g.hidden}
                                                        : std::vector<int64_t>{g.hidden};
      detail::RequireFloatShape(ck, qname, want, up);
    }
  }
  if (g.loop_passes > 1) {
    detail::RequireFloatShape(ck, "model.llm.middle_cycle_cross_pass_queries", {2 * g.LoopLen(), g.hidden}, up);
    detail::RequireFloatShape(ck, "model.llm.middle_cycle_cross_pass_kv_queries", {2 * g.LoopLen(), g.hidden}, up);
  }

  for (int l = 0; l < g.layers; ++l) detail::ValidateLayerCommon(ck, l, g, out);
  return out;
}

// Reads an F32, BF16, or F16 tensor from ck into host float32 (handles F16->F32 strict upcasting).
inline std::vector<float> LoadTensorF32(st::Checkpoint& ck, const std::string& name, size_t expected_elems) {
  const st::TensorInfo& ti = detail::RequireTensor(ck, name);
  size_t elems = 1;
  for (int64_t d : ti.shape) elems *= size_t(d);
  if (elems != expected_elems) {
    throw std::runtime_error("inkling2 pack: element count mismatch on " + name);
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
    throw std::runtime_error("inkling2 pack: cannot widen dtype " + ti.dtype + " on " + name);
  }
  return out;
}

}  // namespace crucible::inkling2
