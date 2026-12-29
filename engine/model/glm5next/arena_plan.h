// Pure-host 128 GB UMA slot memory planner and multi-arena weight layout estimator for glm5_next.
// Calculates exact byte budgets for:
//   - 34 KDA linear_attention recurrent states (64 x 128 x 128) + conv4 rings (~71 MB/slot in BF16)
//   - 11 MLA/DSA FP8 E4M3FN latent KV caches (512 rank + per-token FP32 scale, ~5.5 KiB/tok)
//   - kpool=4 compressed DSA Lightning Indexer keys + raw tail ring
//   - optional 1-layer MTP state (sharing indexer when index_share_for_mtp_iteration=true)
#pragma once

#include "../../exl3/decode_support.h"
#include "../../exl3/head_screen_policy.h"
#include "config.h"
#include "geometry.h"
#include "scratch_plan.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace crucible::glm5next {

// Default tight-headroom element widths for 128 GB UMA serving of GLM-5.3-Flash (~101.3 GiB EXL3 sc_2.60bpw):
// - KDA recurrent state S[64, 128, 128] stored as BF16 (2 B -> 71.3 MB / 68.0 MiB across 34 layers).
// - MLA latent c_kv[512] stored as FP8 E4M3FN (1 B -> 5.5 KiB/tok across 11 layers) + 4 B per-token FP32 scale.
// - Compressed kpool=4 DSA indexer keys stored as BF16 (2 B -> 176 MiB at 256K across 11 layers).
inline constexpr size_t kDefaultKdaStateElemBytes = 2;
inline constexpr size_t kDefaultMlaKvElemBytes = 1;
inline constexpr size_t kDefaultIndexerKeyElemBytes = 2;
inline constexpr int kGlm5NextMoeTaskRowSpan = 256;  // 1x RM<=8 or 2-pass L2-cached (WT_CACHE=0) m0 per block

inline constexpr int kGlm5NextMoeShortRows = 64;

struct Glm5NextMoeGrid {
  int low;
  int high;
  int all;
};

// One route starts an expert's first tile. A long tile needs at least 65 routes.
// Each additional tile of the same type costs a full span, regardless of skew.
inline constexpr Glm5NextMoeGrid Glm5NextMoeTileBounds(int experts, int routes) noexcept {
  if (experts <= 0 || routes <= 0) return {};
  const int first = std::min(experts, routes);
  constexpr int min_high = kGlm5NextMoeShortRows + 1;
  const int first_high = std::min(experts, routes / min_high);
  return {first, first_high + (routes - first_high * min_high) / kGlm5NextMoeTaskRowSpan,
          first + (routes - first) / kGlm5NextMoeTaskRowSpan};
}

// Computes a balanced 128-aligned output-column strip width O_strip so (in_dim * O_strip * 2) <= cap_elems * 2 B.
// Returns 0 if even a single 128-column strip exceeds cap_elems or inputs are invalid.
inline int ComputeGlm5NextHalfCopyStripCols(int in_dim, int out_dim,
                                            size_t cap_elems = kGlm5NextHalfCopyMaxElems) noexcept {
  if (in_dim <= 0 || out_dim <= 0 || (out_dim % 128) != 0) return 0;
  const size_t max_cols_raw = cap_elems / static_cast<size_t>(in_dim);
  const size_t max_cols = max_cols_raw & ~size_t(127u);
  if (max_cols < 128u) return 0;
  if (static_cast<size_t>(out_dim) <= max_cols) return out_dim;
  const size_t n_strips = (static_cast<size_t>(out_dim) + max_cols - 1u) / max_cols;
  const size_t balanced = (((static_cast<size_t>(out_dim) + n_strips - 1u) / n_strips) + 127u) & ~size_t(127u);
  const size_t chosen = (balanced <= max_cols) ? balanced : max_cols;
  return static_cast<int>(chosen);
}

// Pure-host byte size of MLA prefill absorbed-Q + latent-O scratch for a given chunk size and geometry.
// When 64-head R=512 half-IO applies (GLM-5.3-Flash), both buffers store 2 B elements (BF16 q_abs + FP16 o_lat),
// with q_abs floored at 32 * nh * R * 4 B to cover batched decode LaunchMlaFastDispatch scratch (<= 16 tokens).
inline size_t ComputeGlm5NextMlaChunkScratchBytes(const Glm5NextGeometry& g, int max_rows,
                                                  int mla_chunk_cap = kGlm5NextDefaultMlaPrefillChunk) {
  if (!g.IsValid() || max_rows <= 0 || mla_chunk_cap <= 0) {
    throw std::invalid_argument("glm5next: invalid geometry or chunk bounds for MLA scratch");
  }
  const size_t chunk = static_cast<size_t>(std::min(max_rows, mla_chunk_cap));
  const size_t nh = static_cast<size_t>(g.num_attention_heads);
  const size_t r = static_cast<size_t>(g.kv_lora_rank);
  const bool half_io =
      (g.num_attention_heads == 64 && g.kv_lora_rank == 512 && (g.qk_nope_head_dim % 16) == 0 && (g.v_head_dim % 128) == 0);
  if (half_io) {
    const size_t qabs_prefill = CheckedMul4(chunk, nh, r, sizeof(uint16_t));
    const size_t qabs_decode_floor = CheckedMul4(32u, nh, r, sizeof(float));
    const size_t qabs_b = std::max(qabs_prefill, qabs_decode_floor);
    const size_t olat_b = CheckedMul4(chunk, nh, r, sizeof(uint16_t));
    return CheckedAddBytes(qabs_b, olat_b);
  }
  return CheckedMulBytes(2u, CheckedMul4(chunk, nh, r, sizeof(float)));
}

struct Glm5NextSlotStorageOptions {
  size_t kda_state_elem_bytes = kDefaultKdaStateElemBytes;  // 2 (BF16, ~71 MB/slot) or 4 (FP32 exact, ~143 MB/slot)
  size_t mla_kv_elem_bytes = kDefaultMlaKvElemBytes;        // 1 (FP8 E4M3FN + FP32 scale) or 2 (BF16)
  size_t indexer_elem_bytes = kDefaultIndexerKeyElemBytes;  // 1 (FP8) or 2 (BF16) or 4 (FP32)
  bool include_mtp = true;
  bool head_screen = true;
};

struct Glm5NextSlotMemoryBreakdown {
  size_t kda_recurrent_bytes = 0;
  size_t kda_conv_bytes = 0;
  size_t mla_latent_kv_bytes = 0;
  size_t dsa_indexer_bytes = 0;
  size_t mtp_state_bytes = 0;
  size_t last_hidden_bytes = 0;

  size_t TotalBytes() const {
    size_t bytes = CheckedAddBytes(kda_recurrent_bytes, kda_conv_bytes);
    bytes = CheckedAddBytes(bytes, mla_latent_kv_bytes);
    bytes = CheckedAddBytes(bytes, dsa_indexer_bytes);
    return CheckedAddBytes(CheckedAddBytes(bytes, mtp_state_bytes), last_hidden_bytes);
  }
};

// Computes exact per-slot runtime state bytes for a GLM-5.3-Flash stream at `ctx` tokens.
inline Glm5NextSlotMemoryBreakdown PlanGlm5NextSlotBytes(const Glm5NextConfig& cfg, int ctx,
                                                         const Glm5NextSlotStorageOptions& opts = {}) {
  const auto& g = cfg.geom;
  if (!g.IsValid()) throw std::invalid_argument("glm5next: invalid geometry");
  if (cfg.layer_types.size() != size_t(g.num_hidden_layers) ||
      cfg.mlp_layer_types.size() != size_t(g.num_hidden_layers)) {
    throw std::invalid_argument("glm5next: layer_types and mlp_layer_types must match num_hidden_layers");
  }
  if (ctx <= 0 || ctx > g.max_position_embeddings) {
    throw std::invalid_argument("glm5next: context must be in [1, max_position_embeddings]");
  }
  if (opts.kda_state_elem_bytes != 2 && opts.kda_state_elem_bytes != 4) {
    throw std::invalid_argument("glm5next: kda_state_elem_bytes must be 2 (BF16) or 4 (FP32)");
  }
  if (opts.mla_kv_elem_bytes != 1 && opts.mla_kv_elem_bytes != 2 && opts.mla_kv_elem_bytes != 4) {
    throw std::invalid_argument("glm5next: mla_kv_elem_bytes must be 1 (FP8), 2 (BF16), or 4 (FP32)");
  }
  if (opts.indexer_elem_bytes != 1 && opts.indexer_elem_bytes != 2 && opts.indexer_elem_bytes != 4) {
    throw std::invalid_argument("glm5next: indexer_elem_bytes must be 1 (FP8), 2 (BF16), or 4 (FP32)");
  }

  const size_t n_kda = size_t(cfg.NumKdaLayers());
  const size_t n_mla = size_t(cfg.NumMlaLayers());
  const size_t ctx_u = size_t(ctx);

  Glm5NextSlotMemoryBreakdown out;
  // Each independent bump in Glm5NextDeviceState rounds up, including the separate scale array.
  const size_t width = CheckedMulBytes(size_t(g.kda_num_heads), size_t(g.kda_head_dim));
  out.kda_recurrent_bytes = CheckedMulBytes(n_kda, Align256(CheckedMul3(width, size_t(g.kda_head_dim),
                                                                      opts.kda_state_elem_bytes)));
  const size_t history = size_t(g.kda_short_conv_kernel - 1);
  out.kda_conv_bytes = CheckedMulBytes(n_kda, Align256(CheckedMul4(3u, width, history, sizeof(float))));
  const auto rows = [](size_t n, size_t dim, size_t bytes) {
    const size_t data = Align256(CheckedMul3(n, dim, bytes));
    return bytes == 1 ? CheckedAddBytes(data, Align256(CheckedMulBytes(n, sizeof(float)))) : data;
  };
  const size_t kv = rows(ctx_u, size_t(g.kv_lora_rank), opts.mla_kv_elem_bytes);
  out.mla_latent_kv_bytes = CheckedMulBytes(n_mla, kv);
  const size_t pool = size_t(g.index_kpool), dim = size_t(g.index_head_dim);
  const size_t keys = rows(CeilDiv(ctx_u, pool), dim, opts.indexer_elem_bytes);
  const size_t tail = Align256(CheckedMul3(pool, dim, sizeof(float)));
  const size_t index = CheckedAddBytes(keys, CheckedMulBytes(2, tail));
  out.dsa_indexer_bytes = CheckedMulBytes(n_mla, index);
  if (opts.include_mtp && g.num_nextn_predict_layers > 0) {
    const size_t extra = g.index_share_for_mtp_iteration && n_mla > 0 ? 0 : index;
    out.mtp_state_bytes = CheckedMulBytes(size_t(g.num_nextn_predict_layers), CheckedAddBytes(kv, extra));
  }
  out.last_hidden_bytes = Align256(CheckedMulBytes(size_t(g.hidden_size), sizeof(float)));
  return out;
}

// Exact 256B-aligned device allocation size of Glm5NextDeviceState (matching gpu_state.h byte-for-byte).
// Pure-host so CPU tests verify Glm5NextDeviceState stays <= PlanGlm5NextSlotBytes at 256K/524K/1M.
inline size_t ComputeGlm5NextDeviceStateAllocBytes(const Glm5NextConfig& cfg, int max_ctx) {
  const auto& g = cfg.geom;
  if (!g.IsValid() || max_ctx <= 0) {
    throw std::invalid_argument("glm5next: invalid config or max_ctx for device state layout");
  }
  if (cfg.layer_types.size() != size_t(g.num_hidden_layers)) {
    throw std::invalid_argument("glm5next: layer_types length must match num_hidden_layers");
  }
  const size_t conv_bytes = CheckedMul3(size_t(std::max(0, g.kda_short_conv_kernel - 1)),
                                        CheckedMulBytes(3u, size_t(g.KdaProjWidth())), sizeof(float));
  const size_t kda_s_bytes = CheckedMul4(size_t(g.kda_num_heads), size_t(g.kda_head_dim), size_t(g.kda_head_dim),
                                         sizeof(uint16_t));
  const size_t kv_fp8_bytes = CheckedMulBytes(size_t(max_ctx), size_t(g.kv_lora_rank));
  const size_t kv_sc_bytes = CheckedMulBytes(size_t(max_ctx), sizeof(float));
  const size_t n_blocks = CeilDiv(size_t(max_ctx), size_t(g.index_kpool));
  const size_t pool_bf16_bytes = CheckedMul3(n_blocks, size_t(g.index_head_dim), sizeof(uint16_t));
  const size_t tail_f32_bytes = CheckedMul3(size_t(g.index_kpool), size_t(g.index_head_dim), sizeof(float));

  size_t off = 0;
  auto bump = [&](size_t b) { off = CheckedAddBytes(off, Align256(b)); };

  bool has_mla_layer = false;
  for (size_t l = 0; l < size_t(g.num_hidden_layers); ++l) {
    if (cfg.layer_types[l] == LayerKind::kLinearKda) {
      bump(conv_bytes);
      bump(kda_s_bytes);
    } else {
      has_mla_layer = true;
      bump(kv_fp8_bytes);
      bump(kv_sc_bytes);
      bump(pool_bf16_bytes);
      bump(tail_f32_bytes);
      bump(tail_f32_bytes);
    }
  }
  const bool share_mtp_idx = g.index_share_for_mtp_iteration && has_mla_layer;
  for (int m = 0; m < g.num_nextn_predict_layers; ++m) {
    bump(kv_fp8_bytes);
    bump(kv_sc_bytes);
    if (!share_mtp_idx) {
      bump(pool_bf16_bytes);
      bump(tail_f32_bytes);
      bump(tail_f32_bytes);
    }
  }
  bump(CheckedMulBytes(size_t(g.hidden_size), sizeof(float)));
  return off;
}

inline constexpr size_t kGlm5NextMaxImagePixels = 4194304;

enum class Glm5NextHeadMode { kOff, kAuto, kOn };

// Glm5NextHeadQ2WmmaKernel stages one tile, independent of the shared EXL3 screen.
inline constexpr int kGlm5HeadScreenMaxRows = 16;

inline constexpr bool UseGlm5NextTargetHead(Glm5NextHeadMode mode, HeadScreenHint hint, int rows) {
  if (mode == Glm5NextHeadMode::kOff || hint == HeadScreenHint::kExact || rows < 1 || rows > kGlm5HeadScreenMaxRows) {
    return false;
  }
  // With a shared full projection, sparse K6 reads cost more at wide batches. The crossover depends on B.
  constexpr int greedy_limit = 10, sampled_limit = 4;
  return mode == Glm5NextHeadMode::kOn || rows <= (hint == HeadScreenHint::kGreedy ? greedy_limit : sampled_limit);
}

// The draft and target share one read-only table. Both reuse dead EXL3 workspace for block selection.
inline constexpr size_t Glm5NextHeadQ2Bytes(int hidden, int vocab, bool exact) {
  if (exact || hidden != 4096 || vocab <= 0 || vocab % 128 || vocab / 128 > kHeadScreenMaxBlocks) return 0;
  return HeadScreenWeightBytes(hidden, vocab);
}

inline constexpr bool Glm5NextHeadFits(size_t device_free, size_t host_free, size_t bytes) {
  return bytes && HeadScreenFitsMemory(device_free, host_free, bytes);
}

struct Glm5NextMemoryPlan {
  size_t head_q2_bytes = 0;
  size_t weights_bytes = 0;
  size_t workspace_bytes = 0;
  size_t rollback_bytes = 0;
  size_t vision_workspace_bytes = 0;
  size_t per_slot_bytes = 0;
  size_t slots_total_bytes = 0;
  size_t conversation_cache_bytes = 0;
  size_t reserve_bytes = 0;
  size_t total_need_bytes = 0;
  Glm5NextSlotMemoryBreakdown slot_breakdown;

  bool FitsBudget(size_t budget_bytes) const noexcept { return total_need_bytes <= budget_bytes; }
};

// Keep the residual across layers. On one stream the three other panels can change roles
// between patch embedding, QKV, the two MLP inputs and their product, and the merger.
struct Glm5NextVisionScratch {
  size_t residual_bytes, panel_bytes, total_bytes;

  Glm5NextVisionScratch(const Glm5NextVisionGeometry& v, size_t merged) {
    const size_t patches = CheckedMul3(merged, v.spatial_merge_size, v.spatial_merge_size);
    const size_t pixels = CheckedMul4(v.in_channels, v.temporal_patch_size, v.patch_size, v.patch_size);
    const size_t hidden = CheckedMulBytes(patches, v.hidden_size);
    const size_t panel = std::max({CheckedMulBytes(patches, pixels), CheckedMulBytes(3, hidden),
                                   CheckedMulBytes(patches, v.intermediate_size),
                                   CheckedMulBytes(merged, v.out_hidden_size),
                                   CheckedMulBytes(merged, v.projection_intermediate_size)});
    residual_bytes = Align256(CheckedMulBytes(hidden, sizeof(float)));
    panel_bytes = Align256(CheckedMulBytes(panel, sizeof(float)));
    total_bytes = CheckedAddBytes(residual_bytes, CheckedMulBytes(3, panel_bytes));
  }
};

// Computes total UMA memory requirement (weights + activation/vision scratch + N slots + cache + host reserve).
inline Glm5NextMemoryPlan PlanGlm5NextMemoryBytes(const Glm5NextConfig& cfg, size_t weights_bytes,
                                                  size_t reserve_bytes, int streams, int ctx, int cache_mib,
                                                  int max_prefill_rows = 2048,
                                                  const Glm5NextSlotStorageOptions& opts = {},
                                                  int max_kda_rank = 128, bool exact = false) {
  if (streams <= 0) throw std::invalid_argument("glm5next: streams must be positive");
  if (cache_mib < 0) throw std::invalid_argument("glm5next: cache_mib must be non-negative");
  if (max_prefill_rows <= 0) throw std::invalid_argument("glm5next: max_prefill_rows must be positive");

  const auto& g = cfg.geom;
  Glm5NextMemoryPlan plan;
  plan.weights_bytes = weights_bytes;
  if (opts.include_mtp || opts.head_screen) {
    plan.head_q2_bytes = Glm5NextHeadQ2Bytes(g.hidden_size, g.vocab_size, exact);
  }
  plan.reserve_bytes = reserve_bytes;
  // DeviceState always allocates the configured draft KV, even when --no-mtp disables proposals.
  auto storage = opts;
  storage.include_mtp = true;
  plan.slot_breakdown = PlanGlm5NextSlotBytes(cfg, ctx, storage);
  plan.per_slot_bytes = plan.slot_breakdown.TotalBytes();
  plan.slots_total_bytes = CheckedMulBytes(size_t(streams), plan.per_slot_bytes);
  plan.conversation_cache_bytes = CheckedMulBytes(size_t(cache_mib), size_t(1u) << 20);

  const Glm5NextWorkspaceLayout workspace(cfg, Glm5NextWorkspaceRows(streams, max_prefill_rows), ctx,
                                          max_kda_rank, Glm5NextLogitRows(streams), exact);
  plan.workspace_bytes = workspace.total_bytes;
  if (opts.include_mtp && g.num_nextn_predict_layers > 0) {
    // VerifyStep grows from one rollback object to one per live slot.
    plan.rollback_bytes = CheckedMulBytes(size_t(streams), Glm5NextRollbackLayout(cfg).total_bytes);
  }

  if (cfg.has_vision) {
    const auto& v = cfg.vision;
    // Rectangles can exceed the configured square. Each merge tile needs one prompt token.
    const size_t unit = CheckedMulBytes(v.patch_size, v.spatial_merge_size);
    const size_t merged = std::min(size_t(ctx), kGlm5NextMaxImagePixels / unit / unit);
    plan.vision_workspace_bytes = Glm5NextVisionScratch(v, merged).total_bytes;
  }

  size_t total = CheckedAddBytes(plan.weights_bytes, plan.workspace_bytes);
  total = CheckedAddBytes(total, plan.head_q2_bytes);
  total = CheckedAddBytes(total, plan.rollback_bytes);
  total = CheckedAddBytes(total, plan.vision_workspace_bytes);
  total = CheckedAddBytes(total, plan.slots_total_bytes);
  total = CheckedAddBytes(total, plan.conversation_cache_bytes);
  total = CheckedAddBytes(total, plan.reserve_bytes);
  plan.total_need_bytes = total;
  return plan;
}

// EXL3 matrix byte size (trellis + suh + svh, 256-byte aligned). Mirrors Inkling 2 / engine/exl3.
inline size_t Exl3MatrixBytes(int in_dim, int out_dim, int k) {
  if (in_dim <= 0 || out_dim <= 0 || (in_dim % 128) != 0 || (out_dim % 128) != 0) {
    throw std::invalid_argument("glm5next: EXL3 dimensions must be positive multiples of 128");
  }
  if (!crucible::LoadableDecodeK(k)) {
    throw std::invalid_argument("glm5next: unsupported EXL3 K (expected 2..8)");
  }
  const size_t tiles_n = CheckedMulBytes(size_t(in_dim / 16), size_t(out_dim / 16));
  const size_t tile_bytes = CheckedMulBytes(size_t(8 * k), sizeof(uint32_t));
  const size_t trellis_b = Align256(CheckedMulBytes(tiles_n, tile_bytes));
  const size_t suh_b = Align256(CheckedMulBytes(size_t(in_dim), sizeof(uint16_t)));
  const size_t svh_b = Align256(CheckedMulBytes(size_t(out_dim), sizeof(uint16_t)));
  return CheckedAddBytes(trellis_b, CheckedAddBytes(suh_b, svh_b));
}

struct Glm5NextWeightArenaPlan {
  std::vector<size_t> arena0_ffn_layers;  // one contiguous allocation per layer (dense MLP or 288 MoE + shared)
  size_t arena1_attn_head = 0;            // KDA + MLA/DSA linears + lm_head
  size_t arena2_embed_vision_mtp = 0;     // embed_tokens + mHC/norms/indexer FP32/BF16 + vision + MTP

  size_t AllocationCount() const noexcept { return arena0_ffn_layers.size() + 2; }
  size_t TotalBytes() const {
    size_t total = CheckedAddBytes(arena1_attn_head, arena2_embed_vision_mtp);
    for (size_t b : arena0_ffn_layers) total = CheckedAddBytes(total, b);
    return total;
  }
};

// Estimates the 3-arena GPU weight allocation layout for Phase 1B EXL3 weight upload.
inline Glm5NextWeightArenaPlan PlanGlm5NextWeightArenas(const Glm5NextConfig& cfg, int moe_k = 3, int attn_k = 4,
                                                        int head_k = 6) {
  const auto& g = cfg.geom;
  if (!g.IsValid()) throw std::invalid_argument("glm5next: invalid geometry");
  if (cfg.layer_types.size() != size_t(g.num_hidden_layers) ||
      cfg.mlp_layer_types.size() != size_t(g.num_hidden_layers)) {
    throw std::invalid_argument("glm5next: layer_types and mlp_layer_types must match num_hidden_layers");
  }
  Glm5NextWeightArenaPlan plan;
  plan.arena0_ffn_layers.resize(size_t(g.num_hidden_layers), 0);

  auto lin_bytes = [&](size_t in_d, size_t out_d, int k) -> size_t {
    constexpr size_t kMaxInt = size_t(std::numeric_limits<int>::max());
    if (in_d > 0 && out_d > 0 && in_d <= kMaxInt && out_d <= kMaxInt &&
        (in_d % 128u) == 0 && (out_d % 128u) == 0 && crucible::LoadableDecodeK(k)) {
      return Exl3MatrixBytes(int(in_d), int(out_d), k);
    }
    return Align256(CheckedMul3(in_d, out_d, sizeof(uint16_t)));
  };

  for (int l = 0; l < g.num_hidden_layers; ++l) {
    if (cfg.mlp_layer_types[size_t(l)] == MlpKind::kDense) {
      const size_t gu = CheckedMulBytes(2u, lin_bytes(size_t(g.hidden_size), size_t(g.intermediate_size), attn_k));
      const size_t dn = lin_bytes(size_t(g.intermediate_size), size_t(g.hidden_size), attn_k);
      plan.arena0_ffn_layers[size_t(l)] = CheckedAddBytes(gu, dn);
    } else {
      const size_t one_exp = CheckedAddBytes(
          CheckedMulBytes(2u, lin_bytes(size_t(g.hidden_size), size_t(g.moe_intermediate_size), moe_k)),
          lin_bytes(size_t(g.moe_intermediate_size), size_t(g.hidden_size), moe_k));
      const size_t routed = CheckedMulBytes(size_t(g.n_routed_experts), one_exp);
      const size_t shared = CheckedMulBytes(
          size_t(g.n_shared_experts),
          CheckedAddBytes(CheckedMulBytes(2u, lin_bytes(size_t(g.hidden_size), size_t(g.moe_intermediate_size), attn_k)),
                          lin_bytes(size_t(g.moe_intermediate_size), size_t(g.hidden_size), attn_k)));
      const size_t gate = Align256(CheckedMul3(size_t(g.n_routed_experts), size_t(g.hidden_size), sizeof(float)));
      plan.arena0_ffn_layers[size_t(l)] = CheckedAddBytes(CheckedAddBytes(routed, shared), gate);
    }

    if (cfg.layer_types[size_t(l)] == LayerKind::kLinearKda) {
      const size_t kw = size_t(g.KdaProjWidth());
      size_t layer_attn = CheckedMulBytes(3u, lin_bytes(size_t(g.hidden_size), kw, attn_k));  // Q, K, V
      layer_attn = CheckedAddBytes(layer_attn, lin_bytes(kw, size_t(g.hidden_size), attn_k));  // O
      plan.arena1_attn_head = CheckedAddBytes(plan.arena1_attn_head, layer_attn);
    } else {
      const size_t mla_kv_out = CheckedAddBytes(size_t(g.MlaQWidth()), size_t(g.MlaVWidth()));
      size_t layer_attn = lin_bytes(size_t(g.hidden_size), size_t(g.q_lora_rank), attn_k);
      layer_attn = CheckedAddBytes(layer_attn, lin_bytes(size_t(g.q_lora_rank), size_t(g.MlaQWidth()), attn_k));
      layer_attn = CheckedAddBytes(layer_attn, lin_bytes(size_t(g.hidden_size), size_t(g.kv_lora_rank), attn_k));
      layer_attn = CheckedAddBytes(layer_attn, lin_bytes(size_t(g.kv_lora_rank), mla_kv_out, attn_k));
      layer_attn = CheckedAddBytes(layer_attn, lin_bytes(size_t(g.MlaVWidth()), size_t(g.hidden_size), attn_k));
      plan.arena1_attn_head = CheckedAddBytes(plan.arena1_attn_head, layer_attn);
    }
  }
  plan.arena1_attn_head = CheckedAddBytes(plan.arena1_attn_head,
                                          lin_bytes(size_t(g.hidden_size), size_t(g.vocab_size), head_k));

  // Arena 2: embeddings (BF16) + mHC/norms + vision tower + MTP block.
  size_t a2 = Align256(CheckedMul3(size_t(g.vocab_size), size_t(g.hidden_size), sizeof(uint16_t)));
  const size_t mhc_in = CheckedMulBytes(size_t(g.hc_mult), size_t(g.hidden_size));
  const size_t mhc_out = CheckedAddBytes(CheckedMulBytes(size_t(g.hc_mult), size_t(g.hc_mult)),
                                         CheckedMulBytes(2u, size_t(g.hc_mult)));
  const size_t mhc_per_layer = Align256(CheckedMul4(2u, mhc_in, mhc_out, sizeof(float)));
  a2 = CheckedAddBytes(a2, CheckedMulBytes(size_t(g.num_hidden_layers), mhc_per_layer));
  if (cfg.has_vision) {
    const auto& v = cfg.vision;
    const size_t v_qkv_out = CheckedMulBytes(3u, size_t(v.hidden_size));
    const size_t v_block = CheckedAddBytes(
        CheckedAddBytes(lin_bytes(size_t(v.hidden_size), v_qkv_out, 6),
                        lin_bytes(size_t(v.hidden_size), size_t(v.hidden_size), 6)),
        CheckedAddBytes(CheckedMulBytes(2u, lin_bytes(size_t(v.hidden_size), size_t(v.intermediate_size), 6)),
                        lin_bytes(size_t(v.intermediate_size), size_t(v.hidden_size), 6)));
    const size_t v_proj = CheckedAddBytes(
        CheckedMulBytes(2u, lin_bytes(size_t(v.out_hidden_size), size_t(v.projection_intermediate_size), 6)),
        lin_bytes(size_t(v.projection_intermediate_size), size_t(v.out_hidden_size), 6));
    a2 = CheckedAddBytes(a2, CheckedAddBytes(CheckedMulBytes(size_t(v.depth), v_block), v_proj));
  }
  plan.arena2_embed_vision_mtp = a2;
  return plan;
}

// Calibrated per-request adaptive MTP draft depth controller for GLM-5.3-Flash (k in 0..7):
//   - Stage A (ChooseDraftDepth): maximizes expected emitted tokens / relative step cost using per-position
//     survival probability EMA + periodic upward probe when acceptance recovers.
//   - Stage B (PruneByConfidence): trims low-probability tail drafts BEFORE the 45-layer trunk verify pass using
//     top-one probabilities for greedy drafts or measured survival for coupled draws.
//   - Always respects user's k_cap = min(req.spec, kMaxDepth) ceiling (and req.spec == 0 => pure AR).
struct Glm5NextAdaptiveDraftState {
  static constexpr int kMaxDepth = 7;
  static constexpr int kProbeInterval = 12;
  float survival[kMaxDepth] = {0.90f, 0.72f, 0.56f, 0.42f, 0.30f, 0.20f, 0.12f};
  int steps_since_probe = 0;
  int full_accept_streak = 0;

  // Box-measured effective speculation step cost relative to same-B AR decode on the live GLM-5.3-Flash
  // hybrid pack (gfx1151, 2026-12-26). Forced-k steady-state measurements (B=1 code/prose/math, B=2..4 mixed
  // streams, normalized to k=0) gave raw ratios B=1: 1.284/1.526/1.760/2.002/2.212/2.422/2.617 for k=1..7;
  // B=2: 1.373/1.720/2.032/2.327/2.602/2.856/3.125; B=3: 1.445/1.819/2.198/2.527; B=4: 1.470/1.864/2.239.
  // Drafts past the confidence prefix are pruned before verify, so raw k>=4 (B=1) and B>=2 ratios overcharge
  // the effective step when a deep k is chosen (live A/B regressed C=4 prose/math and C=2/3). B=1 takes the
  // measured k=1..3 costs and keeps the calibrated tail marginals 0.18/0.17/0.16/0.15; every row has
  // non-increasing marginal costs and is monotone in batch_size. Note B=4 k>3 and B=3 k>4 exceed the 16-row
  // workspace logit cap and are unused at runtime.
  static constexpr float StepCostRatio(int k, int batch_size) noexcept {
    if (k <= 0) return 1.0f;
    if (k > kMaxDepth) k = kMaxDepth;
    if (batch_size <= 1) {
      constexpr float kC1[kMaxDepth + 1] = {1.000f, 1.284f, 1.526f, 1.760f, 1.940f, 2.110f, 2.270f, 2.420f};
      return kC1[k];
    }
    if (batch_size == 2) {
      constexpr float kC2[kMaxDepth + 1] = {1.00f, 1.29f, 1.55f, 1.80f, 2.04f, 2.26f, 2.48f, 2.68f};
      return kC2[k];
    }
    if (batch_size == 3) {
      constexpr float kC3[kMaxDepth + 1] = {1.00f, 1.30f, 1.60f, 1.90f, 2.18f, 2.44f, 2.68f, 2.92f};
      return kC3[k];
    }
    constexpr float kC4[kMaxDepth + 1] = {1.00f, 1.32f, 1.64f, 1.96f, 2.26f, 2.54f, 2.80f, 3.06f};
    return kC4[k];
  }

  static constexpr float VerifyConfidenceFloor(int pos, int batch_size) noexcept {
    if (pos < 0) pos = 0;
    if (pos >= kMaxDepth) pos = kMaxDepth - 1;
    if (batch_size <= 1) {
      constexpr float kFloorC1[kMaxDepth] = {0.18f, 0.28f, 0.36f, 0.40f, 0.42f, 0.44f, 0.46f};
      return kFloorC1[pos];
    }
    constexpr float kFloorConc[kMaxDepth] = {0.26f, 0.36f, 0.46f, 0.50f, 0.52f, 0.54f, 0.56f};
    return kFloorConc[pos];
  }

  bool ProbeDue() const noexcept {
    return full_accept_streak >= 2 || steps_since_probe >= kProbeInterval;
  }

  int ChooseDraftDepth(int k_cap, int batch_size) const noexcept {
    if (k_cap <= 0) return 0;
    const int cap = (k_cap > kMaxDepth) ? kMaxDepth : k_cap;
    int best_k = 0;
    float best_rate = 1.0f;
    float expected_toks = 1.0f;
    for (int k = 1; k <= cap; ++k) {
      expected_toks += survival[k - 1];
      const float rate = expected_toks / StepCostRatio(k, batch_size);
      if (rate > best_rate) {
        best_rate = rate;
        best_k = k;
      }
    }
    if (best_k < cap && ProbeDue()) return best_k + 1;
    return best_k;
  }

  int PruneByConfidence(const float* draft_probs, int n_drafts, int batch_size) const noexcept {
    if (!draft_probs || n_drafts <= 0) return 0;
    const int n = (n_drafts > kMaxDepth) ? kMaxDepth : n_drafts;
    float cum_p = 1.0f;
    int keep = 0;
    for (int j = 0; j < n; ++j) {
      float p = draft_probs[j];
      if (!std::isfinite(p) || p <= 0.0f) break;
      if (p > 1.0f) p = 1.0f;
      cum_p *= p;
      // Coupled confidence comes from survival itself. Only a verified probe can correct a low estimate.
      if (!ProbeDue() && cum_p < VerifyConfidenceFloor(j, batch_size)) break;
      keep = j + 1;
    }
    return keep;
  }

  void Observe(int k_drafted, int k_verified, int n_accepted, const float* draft_probs, int k_cap) noexcept {
    constexpr float kAlpha = 0.25f;
    const int cap = (k_cap > kMaxDepth) ? kMaxDepth : std::max(0, k_cap);
    const int kd = std::clamp(k_drafted, 0, kMaxDepth);
    const int kv = std::clamp(k_verified, 0, kd);
    const int na = std::clamp(n_accepted, 0, kv);

    // A rejection resolves the entire prefix. An accepted but pruned prefix still needs a deeper probe.
    const bool resolved = kv == kd || na < kv;
    if (kd > 0 && (ProbeDue() || (kd >= cap && resolved))) {
      steps_since_probe = 0;
    } else {
      ++steps_since_probe;
    }
    if (kv > 0 && na == kv && kv == kd && kv < cap) {
      ++full_accept_streak;
    } else {
      full_accept_streak = 0;
    }

    for (int j = 0; j < kv; ++j) {
      const float obs = (j < na) ? 1.0f : 0.0f;
      survival[j] = (1.0f - kAlpha) * survival[j] + kAlpha * obs;
    }
    if (draft_probs && kv < kd) {
      float cum_p = 1.0f;
      for (int j = 0; j < kd; ++j) {
        float p = draft_probs[j];
        if (!std::isfinite(p) || p < 0.0f) p = 0.0f;
        if (p > 1.0f) p = 1.0f;
        cum_p *= p;
        if (j >= kv) {
          survival[j] = (1.0f - 0.5f * kAlpha) * survival[j] + (0.5f * kAlpha) * cum_p;
        }
      }
    }
    for (int j = 0; j < kMaxDepth; ++j) {
      survival[j] = std::clamp(survival[j], 0.02f, 0.99f);
      if (j > 0 && survival[j] > survival[j - 1]) survival[j] = survival[j - 1];
    }
  }
};

}  // namespace crucible::glm5next
