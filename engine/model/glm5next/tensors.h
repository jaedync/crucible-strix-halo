// Canonical tensor naming, 151,554-tensor inventory, and strict-FP32 table for glm5_next (GLM-5.3-Flash).
// Pure host C++20 with zero HIP dependency.
#pragma once

#include "config.h"
#include "geometry.h"

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace crucible::glm5next {

inline constexpr uint32_t kExl3Mul1Marker = 0x83DCD12Du;

enum class PackFormat : uint8_t {
  kExl3Mul1 = 0,
  kDenseBf16 = 1,
};

// Tensors that must remain in FP32 (or be widened to FP32 at load time) for numerical stability:
// mHC manifold matrices/scales, KDA recurrence log-decay/dt_bias, MoE router weights/correction bias,
// and DSA indexer compression/weights projections.
inline bool IsStrictFp32Tensor(std::string_view name) noexcept {
  static constexpr std::string_view kNeedles[] = {
      ".hc_attn_base",
      ".hc_attn_fn",
      ".hc_attn_scale",
      ".hc_ffn_base",
      ".hc_ffn_fn",
      ".hc_ffn_scale",
      ".self_attn.A_log",
      ".self_attn.dt_bias",
      ".mlp.gate.weight",
      ".mlp.gate.e_score_correction_bias",
      ".indexer.index_kpool_compress_ape",
      ".indexer.index_kpool_compress_gate",
      ".indexer.weights_proj.weight",
      ".indexer.k_norm.weight",
      ".indexer.k_norm.bias",
  };
  for (std::string_view needle : kNeedles) {
    if (name.find(needle) != std::string_view::npos) return true;
  }
  return false;
}

inline std::string LayerPrefix(int layer_idx) {
  return "model.language_model.layers." + std::to_string(layer_idx) + ".";
}

inline std::string VisionBlockPrefix(int block_idx) {
  return "model.visual.blocks." + std::to_string(block_idx) + ".";
}

namespace detail {

inline void AppendLinearNames(std::vector<std::string>& out, const std::string& prefix, bool exl3,
                              bool with_bias = false) {
  if (exl3) {
    out.push_back(prefix + ".suh");
    out.push_back(prefix + ".svh");
    if (with_bias) out.push_back(prefix + ".bias");
    out.push_back(prefix + ".mul1");
    out.push_back(prefix + ".trellis");
  } else {
    out.push_back(prefix + ".weight");
    if (with_bias) out.push_back(prefix + ".bias");
  }
}

inline void AppendKdaAttnNames(std::vector<std::string>& out, const std::string& lp, bool exl3) {
  const std::string ap = lp + "self_attn.";
  AppendLinearNames(out, ap + "qkv_proj", exl3);
  AppendLinearNames(out, ap + "o_proj", exl3);
  out.push_back(ap + "o_norm.weight");
  out.push_back(ap + "f_a_proj.weight");
  out.push_back(ap + "f_b_proj.weight");
  out.push_back(ap + "g_a_proj.weight");
  out.push_back(ap + "g_b_proj.weight");
  out.push_back(ap + "A_log");
  out.push_back(ap + "b_proj.weight");
  out.push_back(ap + "conv1d.weight");
  out.push_back(ap + "dt_bias");
}

inline void AppendMlaDsaAttnNames(std::vector<std::string>& out, const std::string& lp, bool exl3) {
  const std::string ap = lp + "self_attn.";
  AppendLinearNames(out, ap + "q_a_proj", exl3);
  out.push_back(ap + "q_a_layernorm.weight");
  AppendLinearNames(out, ap + "q_b_proj", exl3);
  AppendLinearNames(out, ap + "kv_a_proj_with_mqa", exl3);
  out.push_back(ap + "kv_a_layernorm.weight");
  out.push_back(ap + "kv_b_proj.weight");
  AppendLinearNames(out, ap + "o_proj", exl3);
  AppendLinearNames(out, ap + "indexer.wq_b", exl3);
  out.push_back(ap + "indexer.wk.weight");
  out.push_back(ap + "indexer.k_norm.weight");
  out.push_back(ap + "indexer.k_norm.bias");
  out.push_back(ap + "indexer.weights_proj.weight");
  out.push_back(ap + "indexer.index_kpool_compress_ape");
  out.push_back(ap + "indexer.index_kpool_compress_gate");
}

inline void AppendDenseMlpNames(std::vector<std::string>& out, const std::string& lp, bool exl3) {
  const std::string mp = lp + "mlp.";
  AppendLinearNames(out, mp + "gate_proj", exl3);
  AppendLinearNames(out, mp + "up_proj", exl3);
  AppendLinearNames(out, mp + "down_proj", exl3);
}

inline void AppendMoeMlpNames(std::vector<std::string>& out, const std::string& lp, const Glm5NextGeometry& g,
                              bool exl3) {
  const std::string mp = lp + "mlp.";
  out.push_back(mp + "gate.weight");
  out.push_back(mp + "gate.e_score_correction_bias");
  if (g.n_shared_experts > 0) {
    AppendLinearNames(out, mp + "shared_experts.gate_proj", exl3);
    AppendLinearNames(out, mp + "shared_experts.up_proj", exl3);
    AppendLinearNames(out, mp + "shared_experts.down_proj", exl3);
  }
  for (int e = 0; e < g.n_routed_experts; ++e) {
    const std::string ep = mp + "experts." + std::to_string(e) + ".";
    AppendLinearNames(out, ep + "gate_proj", exl3);
    AppendLinearNames(out, ep + "up_proj", exl3);
    AppendLinearNames(out, ep + "down_proj", exl3);
  }
}

}  // namespace detail

// Enumerates the exact canonical tensor name inventory for a glm5_next checkpoint.
// When exl3_pack is true and include_vision_qkv_fallback is true on kGlm5NextFlash + kGlm5NextVision,
// this produces all 151,554 tensors in turboderp/GLM-5.3-Flash-exl3@sc_2.60bpw verbatim.
inline std::vector<std::string> ExpectedGlm5NextTensorNames(const Glm5NextConfig& cfg, bool exl3_pack,
                                                            bool include_vision_qkv_fallback = true) {
  const Glm5NextGeometry& g = cfg.geom;
  if (!g.IsValid()) throw std::invalid_argument("glm5_next tensors: invalid text geometry");
  if (cfg.layer_types.size() != static_cast<size_t>(g.num_hidden_layers) ||
      cfg.mlp_layer_types.size() != static_cast<size_t>(g.num_hidden_layers)) {
    throw std::invalid_argument("glm5_next tensors: layer_types/mlp_layer_types length mismatch");
  }
  if (cfg.has_vision && !cfg.vision.IsValid()) {
    throw std::invalid_argument("glm5_next tensors: invalid vision geometry");
  }

  std::vector<std::string> out;
  out.reserve(exl3_pack && g.num_hidden_layers == 45 ? 152000 : 1024);

  // Non-layer text tensors.
  out.push_back("model.language_model.embed_tokens.weight");
  out.push_back("model.language_model.norm.weight");
  if (!g.tie_word_embeddings) {
    detail::AppendLinearNames(out, "lm_head", exl3_pack);
  }

  // Trunk layers 0..num_hidden_layers-1.
  for (int l = 0; l < g.num_hidden_layers; ++l) {
    const std::string lp = LayerPrefix(l);
    if (g.mhc) {
      out.push_back(lp + "hc_attn_base");
      out.push_back(lp + "hc_attn_fn");
      out.push_back(lp + "hc_attn_scale");
      out.push_back(lp + "hc_ffn_base");
      out.push_back(lp + "hc_ffn_fn");
      out.push_back(lp + "hc_ffn_scale");
    }
    out.push_back(lp + "input_layernorm.weight");
    out.push_back(lp + "post_attention_layernorm.weight");
    if (cfg.layer_types[static_cast<size_t>(l)] == LayerKind::kLinearKda) {
      detail::AppendKdaAttnNames(out, lp, exl3_pack);
    } else {
      detail::AppendMlaDsaAttnNames(out, lp, exl3_pack);
    }
    if (cfg.mlp_layer_types[static_cast<size_t>(l)] == MlpKind::kDense) {
      detail::AppendDenseMlpNames(out, lp, exl3_pack);
    } else {
      detail::AppendMoeMlpNames(out, lp, g, exl3_pack);
    }
  }

  // MTP layers num_hidden_layers .. num_hidden_layers + num_nextn_predict_layers - 1 (no hc_* tensors).
  for (int m = 0; m < g.num_nextn_predict_layers; ++m) {
    const std::string lp = LayerPrefix(g.num_hidden_layers + m);
    out.push_back(lp + "enorm.weight");
    out.push_back(lp + "hnorm.weight");
    detail::AppendLinearNames(out, lp + "eh_proj", exl3_pack);
    out.push_back(lp + "shared_head.norm.weight");
    out.push_back(lp + "input_layernorm.weight");
    out.push_back(lp + "post_attention_layernorm.weight");
    detail::AppendMlaDsaAttnNames(out, lp, exl3_pack);
    detail::AppendMoeMlpNames(out, lp, g, exl3_pack);
  }

  // Multimodal vision encoder (model.visual.*).
  if (cfg.has_vision) {
    const Glm5NextVisionGeometry& v = cfg.vision;
    out.push_back("model.visual.patch_embed.proj.weight");
    out.push_back("model.visual.patch_embed.proj.bias");
    for (int b = 0; b < v.depth; ++b) {
      const std::string bp = VisionBlockPrefix(b);
      out.push_back(bp + "norm1.weight");
      out.push_back(bp + "norm2.weight");
      out.push_back(bp + "attn.q_norm.weight");
      out.push_back(bp + "attn.k_norm.weight");
      if (exl3_pack) {
        detail::AppendLinearNames(out, bp + "attn.q_proj", true, v.attention_bias);
        detail::AppendLinearNames(out, bp + "attn.k_proj", true, v.attention_bias);
        detail::AppendLinearNames(out, bp + "attn.v_proj", true, v.attention_bias);
        detail::AppendLinearNames(out, bp + "attn.proj", true, v.attention_bias);
        detail::AppendLinearNames(out, bp + "mlp.gate_proj", true, v.attention_bias);
        detail::AppendLinearNames(out, bp + "mlp.up_proj", true, v.attention_bias);
        detail::AppendLinearNames(out, bp + "mlp.down_proj", true, v.attention_bias);
        if (include_vision_qkv_fallback) {
          out.push_back(bp + "attn.qkv.weight");
          if (v.attention_bias) out.push_back(bp + "attn.qkv.bias");
        }
      } else {
        detail::AppendLinearNames(out, bp + "attn.qkv", false, v.attention_bias);
        detail::AppendLinearNames(out, bp + "attn.proj", false, v.attention_bias);
        detail::AppendLinearNames(out, bp + "mlp.gate_proj", false, v.attention_bias);
        detail::AppendLinearNames(out, bp + "mlp.up_proj", false, v.attention_bias);
        detail::AppendLinearNames(out, bp + "mlp.down_proj", false, v.attention_bias);
      }
    }
    out.push_back("model.visual.post_layernorm.weight");
    out.push_back("model.visual.downsample.weight");
    out.push_back("model.visual.downsample.bias");
    detail::AppendLinearNames(out, "model.visual.merger.proj", exl3_pack, false);
    out.push_back("model.visual.merger.post_projection_norm.weight");
    out.push_back("model.visual.merger.post_projection_norm.bias");
    detail::AppendLinearNames(out, "model.visual.merger.gate_proj", exl3_pack, false);
    detail::AppendLinearNames(out, "model.visual.merger.up_proj", exl3_pack, false);
    detail::AppendLinearNames(out, "model.visual.merger.down_proj", exl3_pack, false);
  }

  return out;
}

}  // namespace crucible::glm5next
