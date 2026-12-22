// Checked 128 GiB UMA slot, workspace, and total memory planner for deepseek_v41 (DeepseekV41ForCausalLM).
// Pure host C++20 with zero HIP dependency; mirrors rust/crucible-server/src/cli/memory_fit.rs byte-for-byte.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

#include "config.h"
#include "prefill_policy.h"

namespace crucible::deepseekv41 {

inline constexpr int kDsv41DefaultPrefillRows = 4096;
inline constexpr int kDsv41AttnStripMaxRows = 2048;
inline constexpr int kDsv41DsparkTapCapRows = 256;
inline constexpr int kDsv41ExactMoeCapRows = 256;

// Strix Halo LPDDR5X bank-camping cliff (hw-plumb-phase1 probe_bank_stride_tlb):
// every 4 KiB-multiple row stride below 4 MiB drops DRAM bandwidth by 14%..49% (120.6-204.4 vs 238.4 GB/s).
// Adding +256 B staggers channels and recovers 92%..94% of peak bandwidth (219.6-223.5 GB/s).
constexpr bool Dsv41Is4KBankCliffBytes(size_t row_bytes) noexcept {
  return row_bytes >= 4096u && row_bytes < (size_t(4) << 20) && (row_bytes % 4096u == 0u);
}

constexpr int Dsv41PadRowStrideElems(int cols, size_t elem_bytes) noexcept {
  if (cols <= 0 || elem_bytes == 0u) return cols;
  const size_t row_bytes = static_cast<size_t>(cols) * elem_bytes;
  if (!Dsv41Is4KBankCliffBytes(row_bytes)) return cols;
  const size_t pad_elems = (256u + elem_bytes - 1u) / elem_bytes;
  return cols + static_cast<int>(pad_elems);
}

enum class KvPrecisionTier : uint8_t {
  // Reference spec: FP4 E2M1 + group-16 E4M3 compressed KV (288 B), FP4 + group-32 E8M0 indexer K (68 B),
  // FP8 E4M3 + group-32 E8M0 sliding-window KV (528 B).
  kNativeFp4Fp8 = 0,
  // Middle tier: FP8 E4M3 + group-32 E8M0 everywhere (528 B KV, 132 B indexer K, 528 B window KV).
  kFp8 = 1,
  // Exact/unquantized tier: BF16 everywhere (1024 B KV, 256 B indexer K, 1024 B window KV).
  kBf16 = 2,
};

struct KvTierBytes {
  uint64_t window_pos_bytes = 0;
  uint64_t compress_pos_bytes = 0;
  uint64_t indexer_pos_bytes = 0;
};

constexpr KvTierBytes BytesForKvTier(KvPrecisionTier tier, int head_dim, int index_head_dim) noexcept {
  const uint64_t hd = head_dim > 0 ? static_cast<uint64_t>(head_dim) : 0;
  const uint64_t ihd = index_head_dim > 0 ? static_cast<uint64_t>(index_head_dim) : 0;
  switch (tier) {
    case KvPrecisionTier::kNativeFp4Fp8:
      return {
          hd + (hd / 32),            // FP8 E4M3 + 1 UE8M0 scale per 32
          (hd / 2) + (hd / 16),      // FP4 E2M1 + 1 E4M3 scale per 16
          (ihd / 2) + (ihd / 32),    // FP4 E2M1 + 1 UE8M0 scale per 32
      };
    case KvPrecisionTier::kFp8:
      return {
          hd + (hd / 32),
          hd + (hd / 32),
          ihd + (ihd / 32),
      };
    case KvPrecisionTier::kBf16:
      return {
          hd * 2,
          hd * 2,
          ihd * 2,
      };
  }
  return {hd * 2, hd * 2, ihd * 2};
}

inline uint64_t CheckedMul(uint64_t a, uint64_t b, const char* what) {
  if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) {
    throw std::overflow_error(std::string("deepseek_v41 arena_plan overflow: ") + what);
  }
  return a * b;
}

inline uint64_t CheckedAdd(uint64_t a, uint64_t b, const char* what) {
  if (b > std::numeric_limits<uint64_t>::max() - a) {
    throw std::overflow_error(std::string("deepseek_v41 arena_plan overflow: ") + what);
  }
  return a + b;
}

inline uint64_t AlignUp256(uint64_t n) {
  constexpr uint64_t kAlign = 256;
  return CheckedAdd(n, kAlign - 1, "align256") & ~(kAlign - 1);
}

// Weight codes and block scales are separate allocations, each with its own alignment.
inline uint64_t PlanDsv41Fp8Bytes(int in, int out) {
  if (in <= 0 || out <= 0 || in % 32 || out % 32)
    throw std::invalid_argument("deepseek_v41: FP8 dimensions must be positive multiples of 32");
  const uint64_t elements = CheckedMul(in, out, "fp8_elements");
  return CheckedAdd(AlignUp256(elements), AlignUp256(elements / 1024), "fp8_bytes");
}

struct DeepseekV41SlotPlan {
  uint64_t window_kv_bytes = 0;
  uint64_t mtp_window_kv_bytes = 0;
  uint64_t compress_kv_bytes = 0;
  uint64_t indexer_k_bytes = 0;
  uint64_t compressor_state_bytes = 0;
  uint64_t engram_history_bytes = 0;
  uint64_t total_bytes = 0;
};

inline DeepseekV41SlotPlan PlanDeepseekV41SlotBytes(const DeepseekV41Config& cfg, int ctx, bool include_mtp,
                                                    KvPrecisionTier tier = KvPrecisionTier::kNativeFp4Fp8) {
  if (ctx <= 0) throw std::invalid_argument("deepseek_v41 arena_plan: ctx must be positive");
  const DeepseekV41Geometry& g = cfg.geom;
  const KvTierBytes tb = BytesForKvTier(tier, g.head_dim, g.index_head_dim);
  DeepseekV41SlotPlan plan;

  const uint64_t win_cap = static_cast<uint64_t>(g.sliding_window);
  const uint64_t per_layer_win = AlignUp256(CheckedMul(win_cap, tb.window_pos_bytes, "window_kv_layer"));
  plan.window_kv_bytes = AlignUp256(CheckedMul(static_cast<uint64_t>(g.num_hidden_layers), per_layer_win, "window_kv"));

  if (include_mtp && g.num_nextn_predict_layers > 0) {
    plan.mtp_window_kv_bytes =
        AlignUp256(CheckedMul(static_cast<uint64_t>(g.num_nextn_predict_layers), per_layer_win, "mtp_window_kv"));
  }

  // Each source has a separate aligned allocation, including at odd context lengths.
  uint64_t pooled_layers = 0;
  for (int src : cfg.kv_source_layer_ids) {
    const int r = cfg.CompressRatio(src);
    if (r <= 0) continue;
    const uint64_t slots = static_cast<uint64_t>(std::max(1, ctx / r));
    plan.compress_kv_bytes = CheckedAdd(plan.compress_kv_bytes,
        AlignUp256(CheckedMul(slots, tb.compress_pos_bytes, "compress_kv")), "compress_slots");
    plan.indexer_k_bytes = CheckedAdd(plan.indexer_k_bytes,
        AlignUp256(CheckedMul(slots, tb.indexer_pos_bytes, "indexer_k")), "index_slots");
    if (r > 1) {
      // kv_state + score_state: 2 * r * head_dim * sizeof(float)
      const uint64_t one = CheckedMul(static_cast<uint64_t>(r),
          CheckedMul(static_cast<uint64_t>(g.head_dim), 4u, "comp_hd"), "comp_st");
      const uint64_t layer_state = CheckedMul(2u, AlignUp256(one), "state_pair");
      pooled_layers = CheckedAdd(pooled_layers, layer_state, "compressor_state");
    }
  }
  plan.compressor_state_bytes = AlignUp256(pooled_layers);

  // Rolling compressed-token history for Engram n-grams (int32 per position, only needs max_ngram_size on decode,
  // or ctx entries when retaining full slot history for snapshot/resume).
  plan.engram_history_bytes =
      !cfg.engram_layer_ids.empty() ? AlignUp256(CheckedMul(static_cast<uint64_t>(ctx), 4u, "engram_hist")) : 0;

  uint64_t total = plan.window_kv_bytes;
  total = CheckedAdd(total, plan.mtp_window_kv_bytes, "slot_total");
  total = CheckedAdd(total, plan.compress_kv_bytes, "slot_total");
  total = CheckedAdd(total, plan.indexer_k_bytes, "slot_total");
  total = CheckedAdd(total, plan.compressor_state_bytes, "slot_total");
  total = CheckedAdd(total, plan.engram_history_bytes, "slot_total");
  plan.total_bytes = total;
  return plan;
}

// A short verify needs only the overwritten window slots. A longer verify
// also logs writes so it can restore a prefix after a second wrap.
inline uint64_t PlanDeepseekV41RollbackBytes(const DeepseekV41Config& cfg, int steps, KvPrecisionTier tier) {
  if (steps <= 0) throw std::invalid_argument("deepseek_v41 arena_plan: steps must be positive");
  const auto& g = cfg.geom;
  const auto stride = BytesForKvTier(tier, g.head_dim, g.index_head_dim).window_pos_bytes;
  const auto saved = AlignUp256(CheckedMul(std::min(steps, g.sliding_window), stride, "delta"));
  const auto writes = steps > g.sliding_window ? AlignUp256(CheckedMul(steps, stride, "writes")) : 0;
  uint64_t total = CheckedMul(g.num_hidden_layers, CheckedAdd(saved, writes, "layer"), "rings");
  for (int src : cfg.kv_source_layer_ids) {
    const int r = cfg.CompressRatio(src);
    if (r <= 1) continue;
    const auto state = CheckedMul(r, CheckedMul(g.head_dim, sizeof(float), "state_row"), "state");
    const auto log = AlignUp256(CheckedMul(steps, state, "state_log"));
    const auto pair = CheckedMul(2, CheckedAdd(AlignUp256(state), log, "state_plus_log"), "state_pair");
    total = CheckedAdd(total, pair, "rollback");
  }
  return total;
}

// Grouped MoE WMMA bucket descriptor shared by workspace, kernels, and orchestrator.
struct Dsv41MoeWmmaBucket {
  int expert_id = -1;
  int start = 0;
  int count = 0;
};

// The small-row path reuses the inactive WMMA descriptors.
struct alignas(16) Dsv41MoeSmallBucket {
  int expert_id;
  int count;      // 1..8
  int slots[8];
};

// The same allocation holds prefill tasks or the deduplicated slots of one decode pass.
inline size_t Dsv41BucketCapacity(size_t slots) {
  static_assert(sizeof(Dsv41MoeSmallBucket) == 4 * sizeof(Dsv41MoeWmmaBucket));
  return std::max(slots, 4 * std::min<size_t>(slots, kDsv41GroupSlots));
}

// Byte span of one 256-byte-aligned buffer inside Dsv41DeviceWorkspace::arena.
struct Dsv41BufferSpan {
  uint64_t offset = 0;
  uint64_t bytes = 0;

  constexpr uint64_t End() const noexcept { return offset + bytes; }
  constexpr bool Overlaps(const Dsv41BufferSpan& other) const noexcept {
    return bytes > 0 && other.bytes > 0 && offset < other.End() && other.offset < End();
  }
};

// Single-source-of-truth live-range-aliased GPU workspace layout shared by PlanDeepseekV41WorkspaceBytes,
// Dsv41DeviceWorkspace::Init, and host interval-disjointness tests.
// Phases:
//   PERSIST:      cross-layer residuals, HC mixes, sub_in/out, attn_idxs, shared top-k, 32 MiB exl3_part_persist,
//                 chunked logits, capped dspark_taps (<= 256 rows), DSpark draft scratch.
//   PHASE_ENGRAM: engram_emb, engram_kv, exl3_xh_engram.
//   PHASE_ATTN:   qr, strip-chunked q & attn_o (<= 2048 rows), cur_win_kv, kv_bank, o_mid, compressor/indexer scratch,
//                 exl3_xh_attn, exl3_part_attn (280 MiB at T >= 2048 on Flash: 1M ByteIndex + 560K StagePrefillKeys).
//   PHASE_MOE:    routed MoE (BF16 grouped up to moe_slot_cap, FP32 exact/verify up to moe_exact_slot_cap),
//                 shared expert, exl3_xh_moe_a/b, exl3_part_b (capped at moe_exact_slot_cap).
//   PHASE_POST:   collapsed, normed, dspark_main_x, exl3_xh_post, cur_win_kv_post, followed by post_tail for
//                 batched single-pass lm_head/Markov scratch without overlapping collapsed/normed/dspark_main_x.
struct DeepseekV41WorkspaceLayout {
  int max_rows = 0;
  int max_seq_len = 0;
  int max_comp_len = 0;
  int max_topk_total = 0;
  int idx_score_rows = 0;
  int lm_head_max_rows = 0;
  int attn_strip_rows = 0;
  int dspark_tap_max_rows = 0;
  size_t moe_slot_cap = 0;
  size_t moe_exact_slot_cap = 0;
  size_t exl3_part_persist_cap = 0;
  size_t exl3_part_attn_cap = 0;
  size_t exl3_part_b_cap = 0;

  uint64_t persist_bytes = 0;
  uint64_t phase_engram_bytes = 0;
  uint64_t phase_attn_bytes = 0;
  uint64_t phase_moe_bytes = 0;
  uint64_t phase_post_bytes = 0;
  uint64_t phase_union_offset = 0;
  uint64_t phase_union_bytes = 0;
  uint64_t post_tail_offset = 0;
  uint64_t post_tail_bytes = 0;
  uint64_t total_bytes = 0;

  // PERSIST spans.
  Dsv41BufferSpan rope_slide_freqs, rope_comp_freqs;
  Dsv41BufferSpan d_token_ids, d_positions, d_comp_positions, d_comp_lens, d_image_mask, d_engram_mask;
  Dsv41BufferSpan h_a, h_b, pre_mix, attn_pre, attn_post, attn_comb, ffn_pre, ffn_post, ffn_comb;
  Dsv41BufferSpan hc_part, hc_inv_rms, sub_in, sub_out;
  Dsv41BufferSpan attn_idxs, shared_topk_raw, shared_cand_blocks, shared_cand_counts;
  Dsv41BufferSpan exl3_part_persist;
  Dsv41BufferSpan logits, dspark_taps, dspark_markov_bias, dspark_conf_in, dspark_conf_out, dspark_draft_ids;

  // PHASE_ENGRAM spans.
  Dsv41BufferSpan engram_emb, engram_kv, exl3_xh_engram;

  // PHASE_ATTN spans.
  Dsv41BufferSpan qr, q, cur_win_kv, kv_bank, attn_o, o_mid;
  Dsv41BufferSpan comp_kv_tmp, comp_sc_tmp, comp_latents;
  Dsv41BufferSpan idx_k_tmp, idx_q, idx_head_w, idx_scores, cand_bscores, cand_mask;
  Dsv41BufferSpan exl3_xh_attn, exl3_part_attn;

  // PHASE_MOE spans.
  Dsv41BufferSpan moe_logits, moe_topk_ids, moe_topk_w;
  Dsv41BufferSpan moe_gate, moe_up, moe_act, moe_exp_out;
  Dsv41BufferSpan moe_wmma_order, moe_wmma_buckets;
  Dsv41BufferSpan shared_gate, shared_up, shared_act, shared_out;
  Dsv41BufferSpan exl3_xh_moe_a, exl3_xh_moe_b, exl3_part_b;

  // PHASE_POST spans.
  Dsv41BufferSpan collapsed, normed, dspark_main_x, exl3_xh_post, cur_win_kv_post;
};

// The GPU aliases disjoint phases. Keep the allocation and admission test
// on this single calculation, including the score cap, strip cap, and bucket alignment.
inline DeepseekV41WorkspaceLayout PlanDeepseekV41WorkspaceLayout(
    const DeepseekV41Config& cfg, int max_batch_rows, int max_ctx_len,
    size_t idx_score_budget_bytes = (size_t(32) << 20)) {
  if (max_batch_rows <= 0 || max_batch_rows > 4096 || max_ctx_len <= 0 || !cfg.geom.IsValid()) {
    throw std::invalid_argument("deepseek_v41 arena_plan: invalid workspace shape");
  }
  const DeepseekV41Geometry& g = cfg.geom;
  const size_t blk_min_sz = static_cast<size_t>(std::max(0, g.dspark_block_size)) + 1u;
  const int blk_min = static_cast<int>(blk_min_sz);
  const int m_rows = std::max(max_batch_rows, blk_min);
  const int m_seq = std::max(max_ctx_len, m_rows + 1);
  const int m_comp = std::max(1, m_seq);
  const size_t idx_topk = static_cast<size_t>(std::max(0, g.index_topk));
  const size_t m_topk = static_cast<size_t>(g.sliding_window) + std::max(idx_topk, blk_min_sz);
  const size_t max_score_rows =
      std::max<size_t>(1u, idx_score_budget_bytes / (static_cast<size_t>(m_comp) * sizeof(float)));
  const int score_rows = static_cast<int>(std::min<size_t>(static_cast<size_t>(m_rows), max_score_rows));
  const int lm_rows = std::min(m_rows, std::max(blk_min, 16));
  const int strip_rows = std::min(m_rows, kDsv41AttnStripMaxRows);
  const int tap_rows = std::min(m_rows, std::max(kDsv41DsparkTapCapRows, blk_min));

  const size_t T = static_cast<size_t>(m_rows);
  const size_t T_s = static_cast<size_t>(strip_rows);
  const size_t T_lm = static_cast<size_t>(lm_rows);
  const size_t T_idx = static_cast<size_t>(score_rows);
  const size_t T_tap = static_cast<size_t>(tap_rows);
  const size_t H = static_cast<size_t>(g.hidden_size);
  const size_t HC = static_cast<size_t>(g.hc_mult);
  const size_t NH = static_cast<size_t>(g.num_attention_heads);
  const size_t HD = static_cast<size_t>(g.head_dim);
  const size_t RD_half = static_cast<size_t>(g.qk_rope_head_dim / 2);
  const size_t QL = static_cast<size_t>(g.q_lora_rank);
  const size_t OT = static_cast<size_t>(g.OTotalRank());
  const size_t IHD = static_cast<size_t>(std::max(1, g.index_head_dim));
  const size_t INH = static_cast<size_t>(std::max(1, g.index_n_heads));
  const size_t E_max = static_cast<size_t>(std::max(g.n_routed_experts, g.dspark_n_routed_experts));
  const size_t K_max = static_cast<size_t>(std::max(g.num_experts_per_tok, g.dspark_num_experts_per_tok));
  const size_t K_route_max = static_cast<size_t>(std::max(1, g.MaxRouteK()));
  const size_t I = static_cast<size_t>(g.moe_intermediate_size);
  const size_t SI = I * static_cast<size_t>(std::max(1, g.n_shared_experts));
  const size_t V = static_cast<size_t>(g.vocab_size);
  const size_t n_taps = static_cast<size_t>(std::max<size_t>(1u, cfg.dspark_target_layer_ids.size()));
  const size_t eng_cat = static_cast<size_t>(std::max(1, g.EngramConcatDim()));
  const size_t blk_sz = blk_min_sz;
  const size_t m_rank = static_cast<size_t>(std::max(0, g.dspark_markov_rank));
  const size_t cbs = static_cast<size_t>(std::max(1, g.candidate_block_size));
  const size_t max_cblocks = (static_cast<size_t>(m_comp) + cbs - 1u) / cbs;
  const size_t sub_in_elems = std::max(T * H, m_rank);
  const size_t kv_bank_rows = static_cast<size_t>(g.sliding_window) + T;

  // Size routed MoE for full grouped BF16 prefill (moe_slots) and capped FP32 exact/verify paths (exact_slots).
  const size_t moe_slots = std::max(T * K_max, blk_min_sz * K_route_max);
  const size_t exact_slots =
      std::min(moe_slots, std::max(static_cast<size_t>(kDsv41ExactMoeCapRows) * K_max, blk_min_sz * K_route_max));

  // Persistent EXL3 partial scratch (32 MiB on Flash at T >= 256): covers exact MoE, chunked lm_head,
  // 64-row batched head (31.56 MiB <= 32 MiB), and capped Engram/shared/DSpark fallbacks.
  const size_t part_persist_min_elems = std::max({
      exact_slots * std::max(H, I),
      T_lm * V,
      std::min<size_t>(T, static_cast<size_t>(kDsv41ExactMoeCapRows)) *
          std::max({H, SI, (HC + 1u) * H, E_max}),
  });
  const uint64_t part_persist_raw = CheckedMul(part_persist_min_elems, sizeof(float), "part_persist");
  const uint64_t part_persist_bytes =
      (part_persist_raw <= (32ULL << 20) && T >= 256u && H >= 4096u) ? (32ULL << 20) : AlignUp256(part_persist_raw);

  // Attention EXL3/indexer/staging scratch inside PHASE_ATTN: holds SplitAttention, 1M ByteIndex (132.53 MiB),
  // and hoisted StagePrefillKeys (280 MiB at T >= 2048 on Flash -> 560K tokens at 0 extra bytes over PHASE_MOE).
  const size_t max_attn_in = std::max({H, QL, OT, HD, IHD});
  const size_t max_attn_out = std::max({QL, NH * HD, OT, HD, IHD, INH * IHD});
  size_t part_attn_min_elems = std::min<size_t>(T, static_cast<size_t>(kDsv41ExactMoeCapRows)) * max_attn_out;
  const size_t split_tiles = (m_topk + 31u) / 32u;
  const size_t split_elems = split_tiles * (32u * 512u / 2u + NH * (32u + 16u + 1u)) + NH;
  part_attn_min_elems = std::max(part_attn_min_elems, split_elems);
  if (T >= 1024u && T_idx >= 8u && m_comp >= 128 && INH == 32u && IHD == 128u) {
    const size_t byte_idx_elems =
        (T_idx * 32u + static_cast<size_t>(m_comp)) * 33u + (static_cast<size_t>(m_comp) + 7u) / 8u + T_idx;
    part_attn_min_elems = std::max(part_attn_min_elems, byte_idx_elems);
  }
  uint64_t part_attn_bytes = AlignUp256(CheckedMul(part_attn_min_elems, sizeof(float), "part_attn"));
  if (H >= 4096u && NH >= 32u) {
    if (T >= 2048u) {
      part_attn_bytes = std::max<uint64_t>(part_attn_bytes, 280ULL << 20);
    } else if (T >= 1024u) {
      part_attn_bytes = std::max<uint64_t>(part_attn_bytes, 160ULL << 20);
    }
  }

  const size_t xh_moe_a_elems = std::max(T * std::max(H, SI), moe_slots * std::max(H, I));
  const size_t xh_moe_b_elems = moe_slots * H;
  const size_t xh_post_elems = std::max({
      T_lm * H,
      T_tap * n_taps * H,
      blk_sz * (H + m_rank),
      std::min<size_t>(T, 64u) * (H + m_rank),
  });

  DeepseekV41WorkspaceLayout L{};
  L.max_rows = m_rows;
  L.max_seq_len = m_seq;
  L.max_comp_len = m_comp;
  L.max_topk_total = static_cast<int>(m_topk);
  L.idx_score_rows = score_rows;
  L.lm_head_max_rows = lm_rows;
  L.attn_strip_rows = strip_rows;
  L.dspark_tap_max_rows = tap_rows;
  L.moe_slot_cap = moe_slots;
  L.moe_exact_slot_cap = exact_slots;
  L.exl3_part_persist_cap = static_cast<size_t>(part_persist_bytes / sizeof(float));
  L.exl3_part_attn_cap = static_cast<size_t>(part_attn_bytes / sizeof(float));
  L.exl3_part_b_cap = exact_slots * I;

  auto place = [](uint64_t& cursor, uint64_t raw_bytes, const char* what) -> Dsv41BufferSpan {
    const uint64_t aligned = AlignUp256(raw_bytes);
    const Dsv41BufferSpan sp{cursor, aligned};
    cursor = CheckedAdd(cursor, aligned, what);
    return sp;
  };

  // 1. PERSIST region.
  uint64_t cur = 0;
  L.rope_slide_freqs = place(cur, CheckedMul(RD_half, sizeof(double), "rope_s"), "ws_persist");
  L.rope_comp_freqs = place(cur, CheckedMul(RD_half, sizeof(double), "rope_c"), "ws_persist");
  L.d_token_ids = place(cur, CheckedMul(T, sizeof(int), "tok"), "ws_persist");
  L.d_positions = place(cur, CheckedMul(T, sizeof(int), "pos"), "ws_persist");
  L.d_comp_positions = place(cur, CheckedMul(T, sizeof(int), "cpos"), "ws_persist");
  L.d_comp_lens = place(cur, CheckedMul(T, sizeof(int), "clen"), "ws_persist");
  L.d_image_mask = place(cur, T, "ws_persist");
  L.d_engram_mask = place(cur, T, "ws_persist");
  L.h_a = place(cur, CheckedMul(CheckedMul(T, HC, "ha_th"), CheckedMul(H, sizeof(float), "ha_hf"), "ha"), "ws_persist");
  L.h_b = place(cur, CheckedMul(CheckedMul(T, HC, "hb_th"), CheckedMul(H, sizeof(float), "hb_hf"), "hb"), "ws_persist");
  L.pre_mix = place(cur, CheckedMul(T * HC, sizeof(float), "pm"), "ws_persist");
  L.attn_pre = place(cur, CheckedMul(T * HC, sizeof(float), "apre"), "ws_persist");
  L.attn_post = place(cur, CheckedMul(T * HC, sizeof(float), "apost"), "ws_persist");
  L.attn_comb = place(cur, CheckedMul(T * HC * HC, sizeof(float), "acomb"), "ws_persist");
  L.ffn_pre = place(cur, CheckedMul(T * HC, sizeof(float), "fpre"), "ws_persist");
  L.ffn_post = place(cur, CheckedMul(T * HC, sizeof(float), "fpost"), "ws_persist");
  L.ffn_comb = place(cur, CheckedMul(T * HC * HC, sizeof(float), "fcomb"), "ws_persist");
  L.hc_part = place(cur, CheckedMul(4u * T * static_cast<size_t>(g.MixHcDim()), sizeof(float), "hcp"), "ws_persist");
  L.hc_inv_rms = place(cur, CheckedMul(T, sizeof(float), "hcir"), "ws_persist");
  L.sub_in = place(cur, CheckedMul(sub_in_elems, sizeof(float), "sub_in"), "ws_persist");
  L.sub_out = place(cur, CheckedMul(T * H, sizeof(float), "sub_out"), "ws_persist");
  L.attn_idxs = place(cur, CheckedMul(T * m_topk, sizeof(int), "aidx"), "ws_persist");
  L.shared_topk_raw = place(cur, CheckedMul(T * std::max<size_t>(1u, idx_topk), sizeof(int), "topk"), "ws_persist");
  L.shared_cand_blocks =
      place(cur, CheckedMul(T * static_cast<size_t>(std::max(1, g.candidate_topk_blocks)), sizeof(int), "cblk"),
            "ws_persist");
  L.shared_cand_counts = place(cur, CheckedMul(T, sizeof(int), "ccnt"), "ws_persist");
  L.exl3_part_persist = place(cur, part_persist_bytes, "ws_persist");
  L.logits = place(cur, CheckedMul(T_lm * V, sizeof(float), "logits"), "ws_persist");
  L.dspark_taps = place(cur, CheckedMul(T_tap * n_taps * H, sizeof(float), "taps"), "ws_persist");
  L.dspark_markov_bias = place(cur, CheckedMul(V, sizeof(float), "mbias"), "ws_persist");
  L.dspark_conf_in = place(cur, CheckedMul(blk_sz * (H + m_rank), sizeof(float), "cin"), "ws_persist");
  L.dspark_conf_out = place(cur, CheckedMul(blk_sz, sizeof(float), "cout"), "ws_persist");
  L.dspark_draft_ids = place(cur, CheckedMul(blk_sz + 1u, sizeof(int), "dids"), "ws_persist");
  L.persist_bytes = cur;
  L.phase_union_offset = cur;

  // 2. PHASE_ENGRAM (disjoint from ATTN, MOE, POST).
  uint64_t p_eng = L.phase_union_offset;
  L.engram_emb = place(p_eng, CheckedMul(T * eng_cat, sizeof(float), "eemb"), "ws_engram");
  L.engram_kv = place(p_eng, CheckedMul(T * (HC + 1u) * H, sizeof(float), "ekv"), "ws_engram");
  L.exl3_xh_engram = place(p_eng, CheckedMul(T * eng_cat, sizeof(uint16_t), "exhe"), "ws_engram");
  L.phase_engram_bytes = p_eng - L.phase_union_offset;

  // 3. PHASE_ATTN (strip-chunked q & attn_o + 280 MiB exl3_part_attn; disjoint from ENGRAM, MOE, POST).
  uint64_t p_attn = L.phase_union_offset;
  L.qr = place(p_attn, CheckedMul(T * QL, sizeof(float), "qr"), "ws_attn");
  L.q = place(p_attn, CheckedMul(T_s * NH * HD, sizeof(float), "q"), "ws_attn");
  L.cur_win_kv = place(p_attn, CheckedMul(T * HD, sizeof(float), "wkv"), "ws_attn");
  L.kv_bank = place(p_attn, CheckedMul(kv_bank_rows * HD, sizeof(float), "kvb"), "ws_attn");
  L.attn_o = place(p_attn, CheckedMul(T_s * NH * HD, sizeof(float), "ao"), "ws_attn");
  L.o_mid = place(p_attn, CheckedMul(T * OT, sizeof(float), "omid"), "ws_attn");
  L.comp_kv_tmp = place(p_attn, CheckedMul(T * HD, sizeof(float), "ckv"), "ws_attn");
  L.comp_sc_tmp = place(p_attn, CheckedMul(T * HD, sizeof(float), "csc"), "ws_attn");
  L.comp_latents = place(p_attn, CheckedMul(T * HD, sizeof(float), "clat"), "ws_attn");
  L.idx_k_tmp = place(p_attn, CheckedMul(T * IHD, sizeof(float), "ik"), "ws_attn");
  L.idx_q = place(p_attn, CheckedMul(T * INH * IHD, sizeof(float), "iq"), "ws_attn");
  L.idx_head_w = place(p_attn, CheckedMul(T * INH, sizeof(float), "ihw"), "ws_attn");
  L.idx_scores = place(p_attn, CheckedMul(T_idx * static_cast<size_t>(m_comp), sizeof(float), "isc"), "ws_attn");
  L.cand_bscores = place(p_attn, CheckedMul(T_idx * max_cblocks, sizeof(float), "cbsc"), "ws_attn");
  L.cand_mask = place(p_attn, CheckedMul(T_idx, static_cast<size_t>(m_comp), "cmask"), "ws_attn");
  L.exl3_xh_attn = place(p_attn, CheckedMul(T * max_attn_in, sizeof(uint16_t), "exha"), "ws_attn");
  L.exl3_part_attn = place(p_attn, part_attn_bytes, "ws_attn");
  L.phase_attn_bytes = p_attn - L.phase_union_offset;

  // 4. PHASE_MOE (BF16 grouped + FP32 exact_slots; disjoint from ENGRAM, ATTN, POST).
  uint64_t p_moe = L.phase_union_offset;
  const uint64_t moe_gate_up_bytes = std::max(CheckedMul(moe_slots * I, sizeof(uint16_t), "mgu16"),
                                              CheckedMul(exact_slots * I, sizeof(float), "mgu32"));
  const uint64_t moe_exp_out_bytes = std::max(CheckedMul(moe_slots * H, sizeof(uint16_t), "meo16"),
                                              CheckedMul(exact_slots * H, sizeof(float), "meo32"));
  L.moe_logits = place(p_moe, CheckedMul(T * E_max, sizeof(float), "mlog"), "ws_moe");
  L.moe_topk_ids = place(p_moe, CheckedMul(moe_slots, sizeof(int), "mids"), "ws_moe");
  L.moe_topk_w = place(p_moe, CheckedMul(moe_slots, sizeof(float), "mw"), "ws_moe");
  L.moe_gate = place(p_moe, moe_gate_up_bytes, "ws_moe");
  L.moe_up = place(p_moe, moe_gate_up_bytes, "ws_moe");
  L.moe_act = place(p_moe, CheckedMul(exact_slots * I, sizeof(float), "mact"), "ws_moe");
  L.moe_exp_out = place(p_moe, moe_exp_out_bytes, "ws_moe");
  L.moe_wmma_order = place(p_moe, CheckedMul(moe_slots, sizeof(int), "mord"), "ws_moe");
  L.moe_wmma_buckets =
      place(p_moe, CheckedMul(Dsv41BucketCapacity(moe_slots), sizeof(Dsv41MoeWmmaBucket), "mbkt"), "ws_moe");
  L.shared_gate = place(p_moe, CheckedMul(T * SI, sizeof(float), "sg"), "ws_moe");
  L.shared_up = place(p_moe, CheckedMul(T * SI, sizeof(float), "su"), "ws_moe");
  L.shared_act = place(p_moe, CheckedMul(T * SI, sizeof(float), "sa"), "ws_moe");
  L.shared_out = place(p_moe, CheckedMul(T * H, sizeof(float), "so"), "ws_moe");
  L.exl3_xh_moe_a = place(p_moe, CheckedMul(xh_moe_a_elems, sizeof(uint16_t), "exma"), "ws_moe");
  L.exl3_xh_moe_b = place(p_moe, CheckedMul(xh_moe_b_elems, sizeof(uint16_t), "exmb"), "ws_moe");
  L.exl3_part_b = place(p_moe, CheckedMul(exact_slots * I, sizeof(float), "epb"), "ws_moe");
  L.phase_moe_bytes = p_moe - L.phase_union_offset;

  // 5. PHASE_POST (head collapse/norm + DSpark KV/Markov/conf scratch; disjoint from ENGRAM, ATTN, MOE).
  uint64_t p_post = L.phase_union_offset;
  L.collapsed = place(p_post, CheckedMul(T * H, sizeof(float), "col"), "ws_post");
  L.normed = place(p_post, CheckedMul(T * H, sizeof(float), "nrm"), "ws_post");
  L.dspark_main_x = place(p_post, CheckedMul(T * H, sizeof(float), "dmx"), "ws_post");
  L.exl3_xh_post = place(p_post, CheckedMul(xh_post_elems, sizeof(uint16_t), "exhp"), "ws_post");
  L.cur_win_kv_post = place(p_post, CheckedMul(T_tap * HD, sizeof(float), "wkvp"), "ws_post");
  L.phase_post_bytes = p_post - L.phase_union_offset;

  L.phase_union_bytes = std::max({L.phase_engram_bytes, L.phase_attn_bytes, L.phase_moe_bytes, L.phase_post_bytes});
  L.post_tail_offset = CheckedAdd(L.phase_union_offset, L.phase_post_bytes, "ws_post_tail");
  L.post_tail_bytes = L.phase_union_bytes - L.phase_post_bytes;
  L.total_bytes = CheckedAdd(L.persist_bytes, L.phase_union_bytes, "ws_total");
  return L;
}

inline uint64_t PlanDeepseekV41WorkspaceBytes(const DeepseekV41Config& cfg, int max_batch_rows, int max_ctx_len,
                                              size_t idx_score_budget_bytes = (size_t(32) << 20)) {
  return PlanDeepseekV41WorkspaceLayout(cfg, max_batch_rows, max_ctx_len, idx_score_budget_bytes).total_bytes;
}

inline uint64_t PlanDeepseekV41WorkspaceBytes(const DeepseekV41Config& cfg, int max_batch_rows) {
  return PlanDeepseekV41WorkspaceBytes(cfg, max_batch_rows, cfg.geom.max_position_embeddings);
}

// Vision encoder scratch workspace allocated only when --vision 1 is active.
// Holds one image up to vg.MaxVitPatches() patches through ViT layers (256-row chunked linear/MLP) and 3x3 aligner,
// aliasing disjoint phases (patch upload, attention, MLP, aligner) identically to Dsv41VisionGpuWorkspace.
inline uint64_t PlanDeepseekV41VisionWorkspaceBytes(const DeepseekV41Config& cfg) {
  if (!cfg.has_vision || !cfg.vision.IsValid()) return 0;
  const DeepseekV41VisionGeometry& vg = cfg.vision;
  const uint64_t N = static_cast<uint64_t>(vg.MaxVitPatches());
  const uint64_t H = static_cast<uint64_t>(vg.hidden_size);
  const uint64_t I = static_cast<uint64_t>(vg.intermediate_size);
  const uint64_t P = static_cast<uint64_t>(vg.PatchDim());
  const uint64_t A_in = static_cast<uint64_t>(vg.AlignerInDim());
  const uint64_t D_txt = static_cast<uint64_t>(cfg.geom.hidden_size);
  const uint64_t max_tok = static_cast<uint64_t>(vg.max_image_tokens);
  const uint64_t max_llm = static_cast<uint64_t>(std::max(1, vg.max_image_tokens - 2));
  const uint64_t tile_rows = std::min<uint64_t>(N, 256u);
  const uint64_t max_in = std::max({H, I, A_in, D_txt});
  const uint64_t max_out = std::max({3u * H, 2u * I, D_txt});

  auto al = [](uint64_t elems, uint64_t elem_bytes, const char* what) -> uint64_t {
    return AlignUp256(CheckedMul(elems, elem_bytes, what));
  };
  uint64_t persist = 0;
  auto add_p = [&](uint64_t b) { persist = CheckedAdd(persist, b, "vis_ws_persist"); };
  add_p(al(CheckedMul(N, H, "vis_x"), sizeof(float), "vis_x_b"));                        // ViT hidden x [N, H]
  add_p(al(CheckedMul(N, H, "vis_buf_h"), sizeof(float), "vis_buf_h_b"));                // norm / attn_o / wo_out [N, H]
  add_p(al(CheckedMul(max_tok, D_txt, "vis_span"), sizeof(float), "vis_span_b"));        // span / override embeds [M_tok, D_txt]
  add_p(al(max_tok, sizeof(int), "vis_ov_rows_b"));                                      // override row indices [M_tok]
  add_p(al(CheckedMul(tile_rows, max_in, "vis_exl3_xh"), sizeof(uint16_t), "vis_xh_b")); // EXL3/F16 packed input staging
  add_p(al(CheckedMul(tile_rows, max_out, "vis_exl3_part"), sizeof(float), "vis_pt_b")); // EXL3 GEMV/GEMM partial staging

  const uint64_t phase_patch = al(CheckedMul(N, P, "vis_rgb_u8"), sizeof(uint8_t), "vis_rgb_b");
  const uint64_t phase_attn = CheckedAdd(
      CheckedMul(3u, al(CheckedMul(N, H, "vis_qkv_sep"), sizeof(float), "vis_qkv_sep_b"), "vis_qkv3_b"),
      al(CheckedMul(tile_rows, 3u * H, "vis_qkv_chunk"), sizeof(float), "vis_qkv_chunk_b"), "vis_phase_attn");
  const uint64_t phase_mlp = CheckedAdd(
      al(CheckedMul(tile_rows, 2u * I, "vis_mlp_gu"), sizeof(float), "vis_mlp_gu_b"),
      al(CheckedMul(tile_rows, I, "vis_mlp_mid"), sizeof(float), "vis_mlp_mid_b"), "vis_phase_mlp");
  const uint64_t phase_aligner = CheckedAdd(
      al(CheckedMul(max_llm, A_in, "vis_unfold"), sizeof(float), "vis_unfold_b"),
      al(CheckedMul(max_llm, D_txt, "vis_al_mid"), sizeof(float), "vis_al_mid_b"), "vis_phase_aligner");

  return CheckedAdd(persist, std::max({phase_patch, phase_attn, phase_mlp, phase_aligner}), "vis_ws_total");
}

// Expected GPU weight bytes for the DeepSeek-V4.1 vision tower + aligner + delimiters (FP32 norms/biases/patch + 256 B align).
// Dense F16 (`1214` / `tekosML 1.60bpw`): 972,189,696 B (~927.15 MiB; raw BF16 safetensors payload is 970,536,960 B).
// Split EXL3 K=6 (`turboderp 1.68bpw`): 367,947,776 B (~350.90 MiB in arena_vision).
inline uint64_t PlanDeepseekV41VisionWeightBytes(const DeepseekV41Config& cfg, bool exl3_k6 = false) {
  if (!cfg.has_vision || !cfg.vision.IsValid()) return 0;
  const DeepseekV41VisionGeometry& vg = cfg.vision;
  const uint64_t L = static_cast<uint64_t>(vg.num_hidden_layers);
  const uint64_t H = static_cast<uint64_t>(vg.hidden_size);
  const uint64_t I = static_cast<uint64_t>(vg.intermediate_size);
  const uint64_t P = static_cast<uint64_t>(vg.PatchDim());
  const uint64_t A_in = static_cast<uint64_t>(vg.AlignerInDim());
  const uint64_t D_txt = static_cast<uint64_t>(cfg.geom.hidden_size);

  auto dense_f16 = [&](uint64_t r, uint64_t c) { return AlignUp256(CheckedMul(CheckedMul(r, c, "vw_d"), 2u, "vw_db")); };
  auto vec_f32 = [&](uint64_t n) { return AlignUp256(CheckedMul(n, 4u, "vw_f32")); };
  auto exl3_b = [&](uint64_t r, uint64_t c) {
    // K=6: 48 dwords (192 B) per 16x16 tile + F16 suh/svh scales.
    const uint64_t tiles = CheckedMul(r / 16u, c / 16u, "vw_tiles");
    return CheckedAdd(AlignUp256(CheckedMul(tiles, 192u, "vw_trel")),
                      CheckedAdd(AlignUp256(c * 2u), AlignUp256(r * 2u), "vw_sc"), "vw_exl3");
  };
  auto mat = [&](uint64_t r, uint64_t c) { return exl3_k6 ? exl3_b(r, c) : dense_f16(r, c); };

  uint64_t total = 0;
  auto add = [&](uint64_t b) { total = CheckedAdd(total, b, "vw_tot"); };
  // Patch embed (always dense FP32/F16) + final norm + 3 delimiter vectors.
  add(AlignUp256(CheckedMul(CheckedMul(H, P, "vw_pe"), 4u, "vw_pe4")));
  add(vec_f32(H));
  add(vec_f32(H));
  add(CheckedMul(3u, vec_f32(D_txt), "vw_delim"));

  // Per ViT block: norm1, norm2, QKV (+bias), wo (+bias), mlp_in, mlp_w2.
  uint64_t blk = 0;
  blk = CheckedAdd(blk, CheckedMul(2u, vec_f32(H), "vw_bn"), "vw_blk");
  blk = CheckedAdd(blk, exl3_k6 ? CheckedMul(3u, mat(H, H), "vw_qkv3") : mat(3u * H, H), "vw_blk");
  blk = CheckedAdd(blk, vec_f32(3u * H), "vw_blk");
  blk = CheckedAdd(blk, mat(H, H), "vw_blk");
  blk = CheckedAdd(blk, vec_f32(H), "vw_blk");
  blk = CheckedAdd(blk, exl3_k6 ? CheckedMul(2u, mat(I, H), "vw_mlp2") : mat(2u * I, H), "vw_blk");
  blk = CheckedAdd(blk, mat(H, I), "vw_blk");
  add(CheckedMul(L, blk, "vw_blocks"));

  // Aligner: w1 [D_txt, A_in] + b1, w2 [D_txt, D_txt] + b2.
  add(mat(D_txt, A_in));
  add(vec_f32(D_txt));
  add(mat(D_txt, D_txt));
  add(vec_f32(D_txt));
  return total;
}

struct DeepseekV41MemoryPlan {
  uint64_t weights_bytes = 0;
  uint64_t slots_bytes = 0;
  uint64_t rollback_bytes = 0;
  uint64_t engram_cache_bytes = 0;
  uint64_t pinned_bytes = 0;
  uint64_t head_screen_bytes = 0;
  uint64_t workspace_bytes = 0;
  uint64_t vision_workspace_bytes = 0;
  uint64_t host_reserve_bytes = 0;
  uint64_t total_bytes = 0;
  bool fits = false;
};

inline DeepseekV41MemoryPlan PlanDeepseekV41MemoryBytes(const DeepseekV41Config& cfg, uint64_t weights_bytes,
                                                        int streams, int ctx, int max_prefill_rows, bool include_mtp,
                                                        uint64_t host_reserve_bytes, uint64_t budget_bytes,
                                                        KvPrecisionTier tier = KvPrecisionTier::kNativeFp4Fp8,
                                                        bool include_vision = false) {
  if (streams <= 0) throw std::invalid_argument("deepseek_v41 arena_plan: streams must be positive");
  const DeepseekV41SlotPlan slot = PlanDeepseekV41SlotBytes(cfg, ctx, include_mtp, tier);
  DeepseekV41MemoryPlan out;
  out.weights_bytes = weights_bytes;
  out.slots_bytes = CheckedMul(static_cast<uint64_t>(streams), slot.total_bytes, "all_slots");
  if (include_mtp && cfg.geom.num_nextn_predict_layers > 0) {
    const auto rollback = PlanDeepseekV41RollbackBytes(cfg, std::max(1, cfg.geom.dspark_block_size) + 1, tier);
    out.rollback_bytes = CheckedMul(streams, rollback, "all_rollback");
  }
  if (!cfg.engram_layer_ids.empty()) out.engram_cache_bytes = 256u << 20;
  const auto& g = cfg.geom;
  const int rows = max_prefill_rows == 0 ? std::min(ctx, kDsv41DefaultPrefillRows) : max_prefill_rows;
  out.workspace_bytes = PlanDeepseekV41WorkspaceBytes(cfg, rows, ctx);
  if (include_vision && cfg.has_vision) {
    out.vision_workspace_bytes = PlanDeepseekV41VisionWorkspaceBytes(cfg);
  }
  const int pin_rows = std::max(rows, g.dspark_block_size + 1);
  out.pinned_bytes = CheckedMul(cfg.engram_layer_ids.size(),
      CheckedMul(pin_rows, uint64_t(g.EngramConcatDim()) * sizeof(float), "pin_rows"), "pins");
  // Reserve the optional head screen even when load falls back to the full head.
  if (g.hidden_size == 5120 && g.vocab_size == 129280) out.head_screen_bytes = 186250496;
  out.host_reserve_bytes = host_reserve_bytes;
  uint64_t total = CheckedAdd(out.weights_bytes, out.slots_bytes, "mem_total");
  total = CheckedAdd(total, out.rollback_bytes, "mem_total");
  total = CheckedAdd(total, out.engram_cache_bytes, "mem_total");
  total = CheckedAdd(total, out.workspace_bytes, "mem_total");
  total = CheckedAdd(total, out.vision_workspace_bytes, "mem_total");
  total = CheckedAdd(total, out.pinned_bytes, "mem_total");
  total = CheckedAdd(total, out.head_screen_bytes, "mem_total");
  total = CheckedAdd(total, out.host_reserve_bytes, "mem_total");
  out.total_bytes = total;
  out.fits = (budget_bytes == 0) || (total <= budget_bytes);
  return out;
}

}  // namespace crucible::deepseekv41
