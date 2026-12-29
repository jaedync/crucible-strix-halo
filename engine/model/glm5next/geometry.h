// Leaf descriptor for the glm5_next multimodal family (Glm5NextForConditionalGeneration / GLM-5.3-Flash).
// Standard library headers only: may be included by any module rank.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace crucible::glm5next {

// The noaux_tc router stores these tables in LDS.
inline constexpr int kMoeMaxExperts = 512;
inline constexpr int kMoeMaxGroups = 32;
inline constexpr int kVisionMaxHiddenSize = 65536;
static_assert(int64_t(3) * int64_t(kVisionMaxHiddenSize) <= std::numeric_limits<int>::max());

enum class LayerKind : uint8_t {
  kLinearKda = 0,
  kMlaDsa = 1,
};

enum class MlpKind : uint8_t {
  kDense = 0,
  kSparseMoe = 1,
};

struct Glm5NextVisionGeometry {
  int depth = 0;
  int hidden_size = 0;
  int intermediate_size = 0;
  int num_heads = 0;
  int image_size = 0;
  int in_channels = 3;
  int patch_size = 0;
  int temporal_patch_size = 0;
  int spatial_merge_size = 0;
  int out_hidden_size = 0;
  int projection_intermediate_size = 0;
  float swiglu_limit = 10.0f;
  bool attention_bias = true;
  float rms_norm_eps = 1e-5f;

  constexpr int HeadDim() const noexcept { return num_heads > 0 ? (hidden_size / num_heads) : 0; }
  constexpr int GridPatchesPerSide() const noexcept { return patch_size > 0 ? (image_size / patch_size) : 0; }
  constexpr int MergedWidth() const noexcept { return hidden_size * spatial_merge_size * spatial_merge_size; }

  constexpr bool operator==(const Glm5NextVisionGeometry&) const = default;

  static constexpr bool IsFinite(float x) noexcept {
    return x == x && x != std::numeric_limits<float>::infinity() && x != -std::numeric_limits<float>::infinity();
  }

  constexpr bool IsValid() const noexcept {
    constexpr int64_t kMaxInt = std::numeric_limits<int>::max();
    if (depth <= 0 || depth > 256) return false;
    if (hidden_size <= 0 || hidden_size > kVisionMaxHiddenSize || intermediate_size <= 0 || num_heads <= 0) return false;
    if ((hidden_size % num_heads) != 0) return false;
    const int hd = HeadDim();
    if (hd <= 0 || (hd % 4) != 0) return false;
    if (image_size <= 0 || in_channels <= 0 || patch_size <= 0 || temporal_patch_size <= 0) return false;
    if ((image_size % patch_size) != 0) return false;
    if (spatial_merge_size <= 0 || (GridPatchesPerSide() % spatial_merge_size) != 0) return false;
    if (out_hidden_size <= 0 || projection_intermediate_size <= 0) return false;
    if (!IsFinite(swiglu_limit) || !(swiglu_limit > 0.0f)) return false;
    if (!IsFinite(rms_norm_eps) || !(rms_norm_eps >= 0.0f)) return false;
    if (int64_t(3) * int64_t(hidden_size) > kMaxInt) return false;
    if (int64_t(hidden_size) * int64_t(spatial_merge_size) > kMaxInt / int64_t(spatial_merge_size)) return false;
    if (int64_t(in_channels) * temporal_patch_size > kMaxInt / patch_size / patch_size) {
      return false;
    }
    return true;
  }
};

// The transient selection row holds complete pools and up to kpool - 1 extra
// tokens. Round to four IDs so that the HIP scatter can store int4 vectors.
constexpr int DsaSelectionStride(int index_topk, int kpool) noexcept {
  return (index_topk + kpool - 1 + 3) & ~3;
}

struct Glm5NextGeometry {
  // Core transformer dimensions.
  int hidden_size = 0;
  int num_hidden_layers = 0;
  int first_k_dense_replace = 0;
  int intermediate_size = 0;
  int vocab_size = 0;
  int max_position_embeddings = 0;
  float rms_norm_eps = 1e-5f;
  float swiglu_limit = 10.0f;
  bool tie_word_embeddings = false;
  int pad_token_id = 0;
  int num_nextn_predict_layers = 0;

  // 4-stream manifold-constrained hyper-connections (mHC).
  bool mhc = true;
  int hc_mult = 4;
  int hc_sinkhorn_iters = 20;
  float hc_eps = 1e-6f;

  // Hybrid schedule default stride: 3 KDA + 1 MLA/DSA (layers 3, 7, 11, ...).
  int full_attn_stride = 4;

  // KDA (linear_attention) geometry.
  int kda_num_heads = 0;
  int kda_head_dim = 0;
  int kda_short_conv_kernel = 0;
  float kda_gate_lower_bound = -5.0f;

  // MLA + DSA (deepseek_sparse_attention) geometry.
  int num_attention_heads = 0;
  int num_key_value_heads = 0;
  int q_lora_rank = 0;
  int kv_lora_rank = 0;
  int qk_head_dim = 0;
  int qk_nope_head_dim = 0;
  int qk_rope_head_dim = 0;
  int v_head_dim = 0;
  bool mla_use_nope = true;

  // DSA pooled Lightning Indexer geometry.
  int index_n_heads = 0;
  int index_head_dim = 0;
  int index_kpool = 0;
  bool index_kpool_compress = true;
  bool index_kpool_always_select_tail = true;
  int index_topk = 0;
  bool indexer_rope_interleave = true;
  bool index_share_for_mtp_iteration = true;
  float indexer_rope_theta = 10000.0f;

  // Sparse MoE geometry.
  int n_routed_experts = 0;
  int num_experts_per_tok = 0;
  int n_shared_experts = 0;
  int moe_intermediate_size = 0;
  int n_group = 1;
  int topk_group = 1;
  bool norm_topk_prob = true;
  float routed_scaling_factor = 2.5f;
  // Runtime MoE top_k override + Eq. 4 alpha_norm (0 native_num_experts_per_tok means native == num_experts_per_tok).
  int native_num_experts_per_tok = 0;
  bool moe_alpha_norm = false;

  constexpr int NativeTopK() const noexcept {
    return native_num_experts_per_tok > 0 ? native_num_experts_per_tok : num_experts_per_tok;
  }

  // Multimodal special token IDs (top-level config.json).
  int image_token_id = 154854;
  int video_token_id = 154855;
  int image_start_token_id = 154830;
  int image_end_token_id = 154831;
  int video_start_token_id = 154832;
  int video_end_token_id = 154833;

  constexpr bool DefaultIsMlaLayer(int layer) const noexcept {
    return full_attn_stride > 0 && layer >= 0 && layer < num_hidden_layers &&
           ((layer + 1) % full_attn_stride) == 0;
  }

  constexpr int DefaultNumMlaLayers() const noexcept {
    int count = 0;
    for (int l = 0; l < num_hidden_layers; ++l) {
      if (DefaultIsMlaLayer(l)) ++count;
    }
    return count;
  }

  constexpr int DefaultNumKdaLayers() const noexcept { return num_hidden_layers - DefaultNumMlaLayers(); }

  constexpr bool DefaultIsDenseMlp(int layer) const noexcept {
    return layer >= 0 && layer < first_k_dense_replace;
  }

  constexpr int KdaProjWidth() const noexcept { return kda_num_heads * kda_head_dim; }
  constexpr int MlaQWidth() const noexcept { return num_attention_heads * qk_head_dim; }
  constexpr int MlaVWidth() const noexcept { return num_attention_heads * v_head_dim; }
  constexpr int IndexerQWidth() const noexcept { return index_n_heads * index_head_dim; }
  constexpr int DsaDenseKeys(int visible) const noexcept {
    return index_kpool_always_select_tail ? visible : visible - visible % index_kpool;
  }

  std::vector<LayerKind> DefaultLayerTypes() const {
    std::vector<LayerKind> out;
    out.reserve(size_t(num_hidden_layers));
    for (int l = 0; l < num_hidden_layers; ++l) {
      out.push_back(DefaultIsMlaLayer(l) ? LayerKind::kMlaDsa : LayerKind::kLinearKda);
    }
    return out;
  }

  std::vector<MlpKind> DefaultMlpTypes() const {
    std::vector<MlpKind> out;
    out.reserve(size_t(num_hidden_layers));
    for (int l = 0; l < num_hidden_layers; ++l) {
      out.push_back(DefaultIsDenseMlp(l) ? MlpKind::kDense : MlpKind::kSparseMoe);
    }
    return out;
  }

  constexpr bool operator==(const Glm5NextGeometry&) const = default;

  static constexpr bool IsFinite(float x) noexcept {
    return x == x && x != std::numeric_limits<float>::infinity() && x != -std::numeric_limits<float>::infinity();
  }

  constexpr bool IsValid() const noexcept {
    constexpr int64_t kMaxInt = std::numeric_limits<int>::max();
    if (hidden_size <= 0 || num_hidden_layers <= 0 || num_hidden_layers > 1024) return false;
    if (first_k_dense_replace < 0 || first_k_dense_replace > num_hidden_layers) return false;
    if (intermediate_size <= 0 || vocab_size <= 0 || max_position_embeddings <= 0) return false;
    if (num_nextn_predict_layers < 0 || num_nextn_predict_layers > 8) return false;
    if (!IsFinite(rms_norm_eps) || !(rms_norm_eps >= 0.0f)) return false;
    if (!IsFinite(swiglu_limit) || !(swiglu_limit > 0.0f)) return false;

    if (mhc) {
      if (hc_mult < 2 || hc_mult > 16 || hc_sinkhorn_iters < 1 || hc_sinkhorn_iters > 256) return false;
      if (!IsFinite(hc_eps) || !(hc_eps > 0.0f)) return false;
      if (int64_t(hc_mult) * int64_t(hidden_size) > kMaxInt) return false;
    } else if (hc_mult != 1) {
      return false;
    }

    if (kda_num_heads <= 0 || kda_head_dim <= 0 || kda_short_conv_kernel <= 0 || kda_short_conv_kernel > 32) {
      return false;
    }
    if (!IsFinite(kda_gate_lower_bound) || !(kda_gate_lower_bound <= 0.0f)) return false;
    if (int64_t(kda_num_heads) * int64_t(kda_head_dim) > kMaxInt) return false;

    if (num_attention_heads <= 0 || num_key_value_heads <= 0) return false;
    if ((num_attention_heads % num_key_value_heads) != 0) return false;
    if (q_lora_rank <= 0 || kv_lora_rank <= 0) return false;
    if (qk_head_dim <= 0 || qk_nope_head_dim <= 0 || qk_rope_head_dim < 0 || v_head_dim <= 0) return false;
    if (qk_nope_head_dim + qk_rope_head_dim != qk_head_dim) return false;
    if (!mla_use_nope || qk_rope_head_dim != 0) return false;
    if (int64_t(num_attention_heads) * int64_t(qk_head_dim) > kMaxInt) return false;
    if (int64_t(num_attention_heads) * int64_t(v_head_dim) > kMaxInt) return false;

    if (index_n_heads <= 0 || index_head_dim <= 0 || (index_head_dim % 2) != 0) return false;
    if (index_kpool <= 0 || index_kpool > 64 || index_topk <= 0 || (index_topk % index_kpool) != 0) return false;
    if (!IsFinite(indexer_rope_theta) || !(indexer_rope_theta > 0.0f)) return false;
    if (int64_t(index_n_heads) * int64_t(index_head_dim) > kMaxInt) return false;

    if (first_k_dense_replace < num_hidden_layers) {
      if (n_routed_experts <= 0 || num_experts_per_tok <= 0 || num_experts_per_tok > n_routed_experts) return false;
      if (n_shared_experts < 0 || moe_intermediate_size <= 0) return false;
      if (n_group <= 0 || topk_group <= 0 || topk_group > n_group || (n_routed_experts % n_group) != 0) return false;
      if (num_experts_per_tok > (n_routed_experts / n_group) * topk_group) return false;
      if (!IsFinite(routed_scaling_factor) || !(routed_scaling_factor > 0.0f)) return false;
    }
    return true;
  }
};

// Exact upstream turboderp/GLM-5.3-Flash-exl3@sc_2.60bpw text geometry.
inline constexpr Glm5NextGeometry kGlm5NextFlash = {
    .hidden_size = 4096,
    .num_hidden_layers = 45,
    .first_k_dense_replace = 3,
    .intermediate_size = 12288,
    .vocab_size = 154880,
    .max_position_embeddings = 1048576,
    .rms_norm_eps = 1e-5f,
    .swiglu_limit = 10.0f,
    .tie_word_embeddings = false,
    .pad_token_id = 154820,
    .num_nextn_predict_layers = 1,
    .mhc = true,
    .hc_mult = 4,
    .hc_sinkhorn_iters = 20,
    .hc_eps = 1e-6f,
    .full_attn_stride = 4,
    .kda_num_heads = 64,
    .kda_head_dim = 128,
    .kda_short_conv_kernel = 4,
    .kda_gate_lower_bound = -5.0f,
    .num_attention_heads = 64,
    .num_key_value_heads = 64,
    .q_lora_rank = 1536,
    .kv_lora_rank = 512,
    .qk_head_dim = 256,
    .qk_nope_head_dim = 256,
    .qk_rope_head_dim = 0,
    .v_head_dim = 256,
    .mla_use_nope = true,
    .index_n_heads = 32,
    .index_head_dim = 128,
    .index_kpool = 4,
    .index_kpool_compress = true,
    .index_kpool_always_select_tail = true,
    .index_topk = 2048,
    .indexer_rope_interleave = true,
    .index_share_for_mtp_iteration = true,
    .indexer_rope_theta = 10000.0f,
    .n_routed_experts = 288,
    .num_experts_per_tok = 8,
    .n_shared_experts = 1,
    .moe_intermediate_size = 2048,
    .n_group = 1,
    .topk_group = 1,
    .norm_topk_prob = true,
    .routed_scaling_factor = 2.5f,
    .image_token_id = 154854,
    .video_token_id = 154855,
    .image_start_token_id = 154830,
    .image_end_token_id = 154831,
    .video_start_token_id = 154832,
    .video_end_token_id = 154833,
};

inline constexpr std::array<int, 3> kGlm5NextFlashEosIds = {154820, 154827, 154829};

// Exact upstream turboderp/GLM-5.3-Flash-exl3@sc_2.60bpw vision geometry (glm5_next_vision).
inline constexpr Glm5NextVisionGeometry kGlm5NextVision = {
    .depth = 24,
    .hidden_size = 1024,
    .intermediate_size = 4096,
    .num_heads = 16,
    .image_size = 448,
    .in_channels = 3,
    .patch_size = 14,
    .temporal_patch_size = 2,
    .spatial_merge_size = 2,
    .out_hidden_size = 4096,
    .projection_intermediate_size = 10240,
    .swiglu_limit = 10.0f,
    .attention_bias = true,
    .rms_norm_eps = 1e-5f,
};

// Compact synthetic geometry for fast CPU oracle and plugin ABI tests (4 layers = 3 KDA + 1 MLA/DSA).
inline constexpr Glm5NextGeometry kGlm5NextTiny = {
    .hidden_size = 32,
    .num_hidden_layers = 4,
    .first_k_dense_replace = 1,
    .intermediate_size = 64,
    .vocab_size = 64,
    .max_position_embeddings = 128,
    .rms_norm_eps = 1e-5f,
    .swiglu_limit = 10.0f,
    .tie_word_embeddings = false,
    .pad_token_id = 0,
    .num_nextn_predict_layers = 1,
    .mhc = true,
    .hc_mult = 4,
    .hc_sinkhorn_iters = 20,
    .hc_eps = 1e-6f,
    .full_attn_stride = 4,
    .kda_num_heads = 4,
    .kda_head_dim = 8,
    .kda_short_conv_kernel = 4,
    .kda_gate_lower_bound = -5.0f,
    .num_attention_heads = 4,
    .num_key_value_heads = 4,
    .q_lora_rank = 16,
    .kv_lora_rank = 12,
    .qk_head_dim = 8,
    .qk_nope_head_dim = 8,
    .qk_rope_head_dim = 0,
    .v_head_dim = 8,
    .mla_use_nope = true,
    .index_n_heads = 2,
    .index_head_dim = 8,
    .index_kpool = 4,
    .index_kpool_compress = true,
    .index_kpool_always_select_tail = true,
    .index_topk = 16,
    .indexer_rope_interleave = true,
    .index_share_for_mtp_iteration = true,
    .indexer_rope_theta = 10000.0f,
    .n_routed_experts = 8,
    .num_experts_per_tok = 2,
    .n_shared_experts = 1,
    .moe_intermediate_size = 24,
    .n_group = 1,
    .topk_group = 1,
    .norm_topk_prob = true,
    .routed_scaling_factor = 2.5f,
    .image_token_id = 60,
    .video_token_id = 61,
    .image_start_token_id = 56,
    .image_end_token_id = 57,
    .video_start_token_id = 58,
    .video_end_token_id = 59,
};

inline constexpr Glm5NextVisionGeometry kGlm5NextVisionTiny = {
    .depth = 2,
    .hidden_size = 16,
    .intermediate_size = 32,
    .num_heads = 2,
    .image_size = 16,
    .in_channels = 3,
    .patch_size = 4,
    .temporal_patch_size = 2,
    .spatial_merge_size = 2,
    .out_hidden_size = 32,
    .projection_intermediate_size = 48,
    .swiglu_limit = 10.0f,
    .attention_bias = true,
    .rms_norm_eps = 1e-5f,
};

}  // namespace crucible::glm5next
