// Leaf descriptor for the deepseek_v41 family (DeepseekV41ForCausalLM / DeepSeek-V4.1-Flash).
// Standard library headers only: may be included by any module rank.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace crucible::deepseekv41 {

inline constexpr int kMaxDeepseekV41Layers = 128;
inline constexpr int kMaxDeepseekV41KvSources = 16;
inline constexpr int kMaxDeepseekV41IndexSources = 32;
inline constexpr int kMaxDeepseekV41EngramLayers = 8;
inline constexpr int kMaxDeepseekV41DsparkTargets = 8;
inline constexpr int kDeepseekV41MaxThinkMoeTopK = 32;
inline constexpr uint32_t kDsv41MaxGridDimY = 65535u;

// Dynamic thinking-only MoE router override (top_k = 0 selects checkpoint native num_experts_per_tok).
struct Dsv41MoeRoute {
  int top_k = 0;
  bool alpha_norm = false;

  constexpr bool operator==(const Dsv41MoeRoute&) const = default;
};

// Clamps a 2D kernel launch gridDim.y count to HIP's 16-bit hardware limit (65535) for grid-strided kernels.
constexpr uint32_t ClampGridDimY(size_t count, uint32_t max_grid_y = kDsv41MaxGridDimY) noexcept {
  if (count == 0u) return 0u;
  const uint32_t cap = (max_grid_y == 0u || max_grid_y > kDsv41MaxGridDimY) ? kDsv41MaxGridDimY : max_grid_y;
  return (count > static_cast<size_t>(cap)) ? cap : static_cast<uint32_t>(count);
}

struct DeepseekV41VisionGeometry {
  int num_hidden_layers = 0;
  int hidden_size = 0;
  int num_attention_heads = 0;
  int intermediate_size = 0;
  int patch_size = 0;
  float rope_theta = 10000.0f;
  int downsample_ratio = 0;
  int max_image_tokens = 0;
  int min_pixels = 0;
  int max_wh_ratio = 0;        // 0 => null (unset, matches DeepSeek-V4.1-Flash config.json)
  float rms_norm_eps = 1e-6f;  // vision.py:25 RMSNorm default eps = 1e-6

  constexpr int HeadDim() const noexcept {
    return num_attention_heads > 0 ? (hidden_size / num_attention_heads) : 0;
  }

  constexpr int PatchDim() const noexcept { return 3 * patch_size * patch_size; }

  constexpr int AlignerInDim() const noexcept { return hidden_size * downsample_ratio * downsample_ratio; }

  constexpr int VitGridH(int height_px) const noexcept { return patch_size > 0 ? (height_px / patch_size) : 0; }
  constexpr int VitGridW(int width_px) const noexcept { return patch_size > 0 ? (width_px / patch_size) : 0; }

  constexpr int LlmGridH(int height_px) const noexcept {
    const int nh = VitGridH(height_px);
    return downsample_ratio > 0 ? ((nh + downsample_ratio - 1) / downsample_ratio) : 0;
  }

  constexpr int LlmGridW(int width_px) const noexcept {
    const int nw = VitGridW(width_px);
    return downsample_ratio > 0 ? ((nw + downsample_ratio - 1) / downsample_ratio) : 0;
  }

  constexpr int NumImageTokens(int height_px, int width_px) const noexcept {
    const int lh = LlmGridH(height_px);
    const int lw = LlmGridW(width_px);
    return (lh > 0 && lw > 0) ? (lh * (lw + 1) + 2) : 0;
  }

  // Upper bound on ViT patch count for a single image whose LLM token count is <= max_image_tokens.
  constexpr int MaxVitPatches() const noexcept {
    if (max_image_tokens < 4 || downsample_ratio <= 0) return 0;
    const int max_llm_cells = max_image_tokens - 3;  // single-row extreme: 1 * (lw + 1) + 2 <= max_image_tokens
    return max_llm_cells * downsample_ratio * downsample_ratio;
  }

  static constexpr bool IsFinite(float x) noexcept {
    return x == x && x != std::numeric_limits<float>::infinity() &&
           x != -std::numeric_limits<float>::infinity();
  }

  constexpr bool IsValid() const noexcept {
    if (num_hidden_layers <= 0 || num_hidden_layers > 256) return false;
    if (hidden_size <= 0 || hidden_size > 16384 || intermediate_size <= 0 || intermediate_size > 65536 ||
        num_attention_heads <= 0 || num_attention_heads > 256) {
      return false;
    }
    if ((hidden_size % num_attention_heads) != 0) return false;
    if (HeadDim() <= 0 || HeadDim() > 128 || (HeadDim() % 4) != 0) return false;
    if (patch_size <= 0 || patch_size > 128 || downsample_ratio <= 0 || downsample_ratio > 16 ||
        max_image_tokens < 4 || max_image_tokens > 4096 || min_pixels <= 0 || min_pixels > 16777216) {
      return false;
    }
    if (max_wh_ratio < 0) return false;
    if (!IsFinite(rope_theta) || !(rope_theta > 0.0f)) return false;
    if (!IsFinite(rms_norm_eps) || !(rms_norm_eps >= 0.0f)) return false;
    return true;
  }

  constexpr bool operator==(const DeepseekV41VisionGeometry&) const = default;
};

struct DeepseekV41Geometry {
  // Core dimensions.
  int vocab_size = 0;
  int hidden_size = 0;
  int moe_intermediate_size = 0;
  int num_hidden_layers = 0;
  int num_nextn_predict_layers = 0;
  int max_position_embeddings = 0;
  float rms_norm_eps = 1e-20f;
  float swiglu_limit = 10.0f;
  bool tie_word_embeddings = false;
  int bos_token_id = 0;
  int eos_token_id = 1;
  int pad_token_id = 2;
  int image_token_id = 129264;

  // Shared-KV latent attention + grouped low-rank output projection.
  int num_attention_heads = 0;
  int num_key_value_heads = 1;
  int head_dim = 0;
  int qk_rope_head_dim = 0;
  int q_lora_rank = 0;
  int o_lora_rank = 0;
  int o_groups = 0;
  int sliding_window = 0;

  // RoPE + YaRN extrapolation (compressed layers use compress_rope_theta + YaRN; sliding-only uses rope_theta).
  float rope_theta = 10000.0f;
  float compress_rope_theta = 160000.0f;
  int original_max_position_embeddings = 0;
  float rope_factor = 16.0f;
  float beta_fast = 32.0f;
  float beta_slow = 1.0f;

  // Compression and two-level sparse indexer.
  int index_n_heads = 0;
  int index_head_dim = 0;
  int index_topk = 0;
  int candidate_source_layer_id = -1;
  int candidate_topk_blocks = 0;
  int candidate_block_size = 0;

  // Shifted 4-stream Hyper-Connections.
  int hc_mult = 4;
  int hc_sinkhorn_iters = 20;
  float hc_eps = 1e-6f;

  // Sparse MoE.
  int n_routed_experts = 0;
  int n_shared_experts = 1;
  int num_experts_per_tok = 0;
  float gate_temp = 1.0f;
  float routed_scaling_factor = 1.5f;
  bool norm_topk_prob = true;

  // Engram SSD n-gram tables.
  int engram_max_ngram_size = 1;
  int engram_vocab_size = 0;
  int engram_n_heads = 0;
  int engram_head_dim = 0;
  int engram_pad_token_id = 2;
  int engram_compressed_vocab_size = 0;

  // DSpark speculative drafter.
  int dspark_block_size = 0;
  int dspark_noise_token_id = 128799;
  int dspark_markov_rank = 256;
  int dspark_n_routed_experts = 0;
  int dspark_num_experts_per_tok = 0;

  static constexpr bool IsFinite(float x) noexcept {
    return x == x && x != std::numeric_limits<float>::infinity() &&
           x != -std::numeric_limits<float>::infinity();
  }

  constexpr int MixHcDim() const noexcept { return (2 + hc_mult) * hc_mult; }
  constexpr int HcFlatDim() const noexcept { return hc_mult * hidden_size; }
  constexpr int OGroupInDim() const noexcept {
    return o_groups > 0 ? (num_attention_heads * head_dim / o_groups) : 0;
  }
  constexpr int OTotalRank() const noexcept { return o_groups * o_lora_rank; }
  constexpr int EngramHashCols() const noexcept {
    return (engram_max_ngram_size > 1 && engram_n_heads > 0) ? ((engram_max_ngram_size - 1) * engram_n_heads) : 0;
  }
  constexpr int EngramConcatDim() const noexcept { return EngramHashCols() * engram_head_dim; }
  constexpr int MaxRouteK() const noexcept {
    if (n_routed_experts <= 0) return 0;
    return n_routed_experts < kDeepseekV41MaxThinkMoeTopK ? n_routed_experts : kDeepseekV41MaxThinkMoeTopK;
  }
  constexpr Dsv41MoeRoute ResolveMoeRoute(Dsv41MoeRoute route) const noexcept {
    const int k = route.top_k > 0 ? route.top_k : num_experts_per_tok;
    return {k, route.alpha_norm && k != num_experts_per_tok};
  }

  constexpr bool IsValid() const noexcept {
    if (vocab_size <= 0 || vocab_size > 2000000) return false;
    if (hidden_size <= 0 || hidden_size > 65536) return false;
    if (moe_intermediate_size <= 0 || moe_intermediate_size > 65536) return false;
    if (num_hidden_layers <= 0 || num_hidden_layers > kMaxDeepseekV41Layers) return false;
    if (num_nextn_predict_layers < 0 || num_nextn_predict_layers > 16) return false;
    if (max_position_embeddings <= 0 || max_position_embeddings > 16777216) return false;
    if (!IsFinite(rms_norm_eps) || !(rms_norm_eps >= 0.0f)) return false;
    if (!IsFinite(swiglu_limit) || !(swiglu_limit >= 0.0f)) return false;
    if (num_attention_heads <= 0 || num_attention_heads > 1024 || num_key_value_heads != 1) return false;
    if (head_dim <= 0 || head_dim > 4096 || (head_dim % 32) != 0) return false;
    if (qk_rope_head_dim <= 0 || qk_rope_head_dim > head_dim || (qk_rope_head_dim % 2) != 0) return false;
    if (q_lora_rank <= 0 || q_lora_rank > 16384 || o_lora_rank <= 0 || o_lora_rank > 16384) return false;
    if (o_groups <= 0 || o_groups > 256 || (num_attention_heads % o_groups) != 0) return false;
    if (sliding_window <= 0 || sliding_window > max_position_embeddings) return false;
    if (!IsFinite(rope_theta) || !(rope_theta > 1.0f)) return false;
    if (!IsFinite(compress_rope_theta) || !(compress_rope_theta > 1.0f)) return false;
    if (original_max_position_embeddings < 0) return false;
    if (!IsFinite(rope_factor) || !(rope_factor > 0.0f)) return false;
    if (!IsFinite(beta_fast) || !IsFinite(beta_slow)) return false;
    if (original_max_position_embeddings > 0 && (!(beta_fast > 0.0f) || !(beta_slow > 0.0f))) return false;
    if (hc_mult <= 0 || hc_mult > 16 || hc_sinkhorn_iters <= 0 || hc_sinkhorn_iters > 100) return false;
    if (!IsFinite(hc_eps) || !(hc_eps > 0.0f)) return false;
    if (n_routed_experts <= 0 || n_routed_experts > 16384 || num_experts_per_tok <= 0 ||
        num_experts_per_tok > n_routed_experts) {
      return false;
    }
    if (n_shared_experts < 0 || n_shared_experts > 4) return false;
    if (!IsFinite(gate_temp) || !(gate_temp > 0.0f)) return false;
    if (!IsFinite(routed_scaling_factor) || !(routed_scaling_factor > 0.0f)) return false;
    if (index_n_heads < 0 || index_n_heads > 256 || index_head_dim < 0 || index_head_dim > 4096 ||
        index_topk < 0 || index_topk > max_position_embeddings) {
      return false;
    }
    if (index_n_heads > 0 &&
        (index_head_dim <= 0 || (index_head_dim % 32) != 0 || qk_rope_head_dim > index_head_dim)) {
      return false;
    }
    if (candidate_source_layer_id >= 0 &&
        (candidate_topk_blocks <= 0 || candidate_topk_blocks > max_position_embeddings ||
         candidate_block_size <= 0 || candidate_block_size > max_position_embeddings)) {
      return false;
    }
    if (engram_max_ngram_size < 1 || engram_max_ngram_size > 8) return false;
    if (engram_n_heads < 0 || engram_n_heads > 128 || engram_head_dim < 0 || engram_head_dim > 4096) return false;
    if (engram_max_ngram_size > 1 && engram_n_heads > 0) {
      if (engram_head_dim <= 0 || (engram_head_dim % 32) != 0 || engram_vocab_size <= 0 ||
          engram_vocab_size > 64000000 || engram_compressed_vocab_size <= 0 ||
          engram_compressed_vocab_size > 2000000) {
        return false;
      }
    }
    if (dspark_block_size < 0 || dspark_block_size > 64 || dspark_markov_rank < 0 || dspark_markov_rank > 16384 ||
        dspark_n_routed_experts < 0 || dspark_n_routed_experts > 16384 ||
        dspark_num_experts_per_tok < 0 || dspark_num_experts_per_tok > 16384) {
      return false;
    }
    return true;
  }

  constexpr bool operator==(const DeepseekV41Geometry&) const = default;
};

// Verified DeepSeek-V4.1-Flash (1017 / 1214) production geometry.
inline constexpr DeepseekV41Geometry kDeepseekV41Flash = {
    .vocab_size = 129280,
    .hidden_size = 5120,
    .moe_intermediate_size = 2304,
    .num_hidden_layers = 40,
    .num_nextn_predict_layers = 3,
    .max_position_embeddings = 1048576,
    .rms_norm_eps = 1e-20f,
    .swiglu_limit = 10.0f,
    .tie_word_embeddings = false,
    .bos_token_id = 0,
    .eos_token_id = 1,
    .pad_token_id = 2,
    .image_token_id = 129264,
    .num_attention_heads = 64,
    .num_key_value_heads = 1,
    .head_dim = 512,
    .qk_rope_head_dim = 64,
    .q_lora_rank = 1280,
    .o_lora_rank = 1024,
    .o_groups = 8,
    .sliding_window = 128,
    .rope_theta = 10000.0f,
    .compress_rope_theta = 160000.0f,
    .original_max_position_embeddings = 65536,
    .rope_factor = 16.0f,
    .beta_fast = 32.0f,
    .beta_slow = 1.0f,
    .index_n_heads = 32,
    .index_head_dim = 128,
    .index_topk = 512,
    .candidate_source_layer_id = 20,
    .candidate_topk_blocks = 2048,
    .candidate_block_size = 8,
    .hc_mult = 4,
    .hc_sinkhorn_iters = 20,
    .hc_eps = 1e-6f,
    .n_routed_experts = 384,
    .n_shared_experts = 1,
    .num_experts_per_tok = 6,
    .routed_scaling_factor = 1.5f,
    .norm_topk_prob = true,
    .engram_max_ngram_size = 4,
    .engram_vocab_size = 16000000,
    .engram_n_heads = 8,
    .engram_head_dim = 256,
    .engram_pad_token_id = 2,
    .engram_compressed_vocab_size = 99092,
    .dspark_block_size = 5,
    .dspark_noise_token_id = 128799,
    .dspark_markov_rank = 256,
    .dspark_n_routed_experts = 128,
    .dspark_num_experts_per_tok = 3,
};

inline constexpr DeepseekV41VisionGeometry kDeepseekV41Vision = {
    .num_hidden_layers = 32,
    .hidden_size = 1024,
    .num_attention_heads = 16,
    .intermediate_size = 2816,
    .patch_size = 14,
    .rope_theta = 10000.0f,
    .downsample_ratio = 3,
    .max_image_tokens = 1024,
    .min_pixels = 295936,
};

inline constexpr std::array<int, 43> kDeepseekV41FlashCompressRatios = {
    0, 0,
    2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    0, 0, 0,
};
inline constexpr std::array<int, 4> kDeepseekV41FlashKvSourceLayers = {2, 8, 14, 20};
inline constexpr std::array<int, 8> kDeepseekV41FlashIndexSourceLayers = {2, 8, 14, 20, 24, 28, 32, 36};
inline constexpr std::array<int, 2> kDeepseekV41FlashEngramLayers = {1, 14};
inline constexpr std::array<int64_t, 2> kDeepseekV41FlashEngramRows = {384006168LL, 384016682LL};
inline constexpr std::array<int, 3> kDeepseekV41FlashDsparkTargets = {37, 38, 39};

// Tiny 6-layer synthetic geometry covering every DeepSeek-V4.1 mechanism:
// L0: sliding-only + MoE; L1: Engram + sliding-only; L2: KV source r=2 + Indexer owns_k;
// L3: shared KV r=2 + shared topk_idxs; L4: KV source r=1 + Level-1 candidate source;
// L5: shared KV r=1 + Level-2 candidate-filtered Indexer.
inline constexpr DeepseekV41Geometry kDeepseekV41Tiny = {
    .vocab_size = 256,
    .hidden_size = 128,
    .moe_intermediate_size = 128,
    .num_hidden_layers = 6,
    .num_nextn_predict_layers = 0,
    .max_position_embeddings = 256,
    .rms_norm_eps = 1e-20f,
    .swiglu_limit = 10.0f,
    .tie_word_embeddings = false,
    .bos_token_id = 0,
    .eos_token_id = 1,
    .pad_token_id = 2,
    .image_token_id = 250,
    .num_attention_heads = 4,
    .num_key_value_heads = 1,
    .head_dim = 64,
    .qk_rope_head_dim = 16,
    .q_lora_rank = 64,
    .o_lora_rank = 32,
    .o_groups = 2,
    .sliding_window = 6,
    .rope_theta = 10000.0f,
    .compress_rope_theta = 160000.0f,
    .original_max_position_embeddings = 64,
    .rope_factor = 4.0f,
    .beta_fast = 32.0f,
    .beta_slow = 1.0f,
    .index_n_heads = 4,
    .index_head_dim = 32,
    .index_topk = 4,
    .candidate_source_layer_id = 4,
    .candidate_topk_blocks = 2,
    .candidate_block_size = 4,
    .hc_mult = 4,
    .hc_sinkhorn_iters = 20,
    .hc_eps = 1e-6f,
    .n_routed_experts = 8,
    .n_shared_experts = 1,
    .num_experts_per_tok = 2,
    .routed_scaling_factor = 1.5f,
    .norm_topk_prob = true,
    .engram_max_ngram_size = 4,
    .engram_vocab_size = 100,
    .engram_n_heads = 2,
    .engram_head_dim = 32,
    .engram_pad_token_id = 2,
    .engram_compressed_vocab_size = 64,
    .dspark_block_size = 0,
    .dspark_noise_token_id = 255,
    .dspark_markov_rank = 16,
    .dspark_n_routed_experts = 0,
    .dspark_num_experts_per_tok = 0,
};

inline constexpr DeepseekV41VisionGeometry kDeepseekV41TinyVision = {
    .num_hidden_layers = 2,
    .hidden_size = 128,
    .num_attention_heads = 4,
    .intermediate_size = 128,
    .patch_size = 4,
    .rope_theta = 10000.0f,
    .downsample_ratio = 3,
    .max_image_tokens = 128,
    .min_pixels = 16,
    .max_wh_ratio = 0,
    .rms_norm_eps = 1e-6f,
};

static_assert(kDeepseekV41Flash.IsValid());
static_assert(kDeepseekV41Vision.IsValid());
static_assert(kDeepseekV41Tiny.IsValid());
static_assert(kDeepseekV41TinyVision.IsValid());

}  // namespace crucible::deepseekv41
