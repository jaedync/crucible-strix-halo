// Checked 128 GiB UMA slot, workspace, and total memory planner for deepseek_v41 (DeepseekV41ForCausalLM).
// Pure host C++20 with zero HIP dependency; mirrors rust/crucible-server/src/cli/memory_fit.rs byte-for-byte.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

#include "config.h"

namespace crucible::deepseekv41 {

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

// The same allocation holds prefill tasks or at most 64 deduplicated decode slots.
inline size_t Dsv41BucketCapacity(size_t slots) {
  static_assert(sizeof(Dsv41MoeSmallBucket) == 4 * sizeof(Dsv41MoeWmmaBucket));
  return std::max(slots, 4 * std::min<size_t>(slots, 64));
}

// The GPU aliases disjoint phases. Keep the allocation and admission test
// on this calculation, including the score cap and bucket alignment.
inline uint64_t PlanDeepseekV41WorkspaceBytes(const DeepseekV41Config& cfg, int max_batch_rows, int max_ctx_len,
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

  const size_t T = static_cast<size_t>(m_rows);
  const size_t T_lm = static_cast<size_t>(lm_rows);
  const size_t T_idx = static_cast<size_t>(score_rows);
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
  const size_t max_exl3_in =
      std::max({H, QL, OT, I, SI, eng_cat, n_taps * H, m_rank, static_cast<size_t>(g.OGroupInDim())});
  const size_t non_vocab_out = std::max({H, QL, NH * HD, OT, I, SI, (HC + 1u) * H, INH * IHD, E_max});
  // Size MoE scratch for both native prefill (T * K_max) and full verify width at MaxRouteK() (blk_min * K_route_max).
  // At Flash prefill widths (>= 32 rows), T * 6 >= 6 * 32 = 192 adds 0 extra bytes; wider prefill chunks routed rows.
  const size_t moe_slots = std::max(T * K_max, blk_min_sz * K_route_max);
  const size_t exl3_xh_a_elems = std::max(T * max_exl3_in, moe_slots * std::max(H, I));
  const size_t exl3_xh_b_elems = moe_slots * H;
  const size_t exl3_part_a_elems = std::max({T * non_vocab_out, moe_slots * std::max(H, I), T_lm * V});
  const size_t exl3_part_b_elems = moe_slots * I;
  const size_t kv_bank_rows = static_cast<size_t>(g.sliding_window) + T;

  auto al = [](size_t n) -> uint64_t { return AlignUp256(n); };
  uint64_t persist = 0;
  auto add_p = [&](size_t bytes) { persist = CheckedAdd(persist, al(bytes), "ws_persist"); };
  add_p(RD_half * sizeof(double));
  add_p(RD_half * sizeof(double));
  add_p(T * sizeof(int));
  add_p(T * sizeof(int));
  add_p(T * sizeof(int));
  add_p(T * sizeof(int));
  add_p(T * sizeof(uint8_t));
  add_p(T * sizeof(uint8_t));
  add_p(T * HC * H * sizeof(float));
  add_p(T * HC * H * sizeof(float));
  add_p(T * HC * sizeof(float));
  add_p(T * HC * sizeof(float));
  add_p(T * HC * sizeof(float));
  add_p(T * HC * HC * sizeof(float));
  add_p(T * HC * sizeof(float));
  add_p(T * HC * sizeof(float));
  add_p(T * HC * HC * sizeof(float));
  add_p(4u * T * static_cast<size_t>(g.MixHcDim()) * sizeof(float));
  add_p(T * sizeof(float));
  add_p(sub_in_elems * sizeof(float));
  add_p(T * H * sizeof(float));
  add_p(T * m_topk * sizeof(int));  // attn_idxs (persists across DSpark layers)
  add_p(T * std::max<size_t>(1u, idx_topk) * sizeof(int));
  add_p(T * static_cast<size_t>(std::max(1, g.candidate_topk_blocks)) * sizeof(int));
  add_p(T * sizeof(int));
  add_p(exl3_xh_a_elems * sizeof(uint16_t));
  add_p(exl3_part_a_elems * sizeof(float));
  add_p(T * H * sizeof(float));
  add_p(T * H * sizeof(float));
  add_p(T_lm * V * sizeof(float));
  add_p(T * n_taps * H * sizeof(float));
  add_p(T * H * sizeof(float));
  add_p(V * sizeof(float));
  add_p(blk_sz * (H + m_rank) * sizeof(float));
  add_p(blk_sz * sizeof(float));
  add_p((blk_sz + 1u) * sizeof(int));

  // Disjoint sublayer phases aliased into one shared region (Engram vs Attention/Indexer vs MoE).
  uint64_t phase_engram = 0;
  phase_engram += al(T * eng_cat * sizeof(float));
  phase_engram += al(T * (HC + 1u) * H * sizeof(float));

  uint64_t phase_attn = 0;
  phase_attn += al(T * QL * sizeof(float));
  phase_attn += al(T * NH * HD * sizeof(float));
  phase_attn += al(T * HD * sizeof(float));
  phase_attn += al(kv_bank_rows * HD * sizeof(float));
  phase_attn += al(T * NH * HD * sizeof(float));
  phase_attn += al(T * OT * sizeof(float));
  phase_attn += al(T * HD * sizeof(float));
  phase_attn += al(T * HD * sizeof(float));
  phase_attn += al(T * HD * sizeof(float));
  phase_attn += al(T * IHD * sizeof(float));
  phase_attn += al(T * INH * IHD * sizeof(float));
  phase_attn += al(T * INH * sizeof(float));
  phase_attn += al(T_idx * static_cast<size_t>(m_comp) * sizeof(float));
  phase_attn += al(T_idx * max_cblocks * sizeof(float));
  phase_attn += al(T_idx * static_cast<size_t>(m_comp) * sizeof(uint8_t));

  uint64_t phase_moe = 0;
  phase_moe += al(T * E_max * sizeof(float));
  phase_moe += al(moe_slots * sizeof(int));
  phase_moe += al(moe_slots * sizeof(float));
  phase_moe += al(moe_slots * I * sizeof(float));
  phase_moe += al(moe_slots * I * sizeof(float));
  phase_moe += al(moe_slots * I * sizeof(float));
  phase_moe += al(moe_slots * H * sizeof(float));
  phase_moe += al(moe_slots * sizeof(int));
  phase_moe += al(Dsv41BucketCapacity(moe_slots) * sizeof(Dsv41MoeWmmaBucket));
  phase_moe += al(T * SI * sizeof(float));
  phase_moe += al(T * SI * sizeof(float));
  phase_moe += al(T * SI * sizeof(float));
  phase_moe += al(T * H * sizeof(float));
  phase_moe += al(exl3_xh_b_elems * sizeof(uint16_t));
  phase_moe += al(exl3_part_b_elems * sizeof(float));

  const uint64_t phase_union = std::max({phase_engram, phase_attn, phase_moe});
  return CheckedAdd(persist, phase_union, "ws_total");
}

inline uint64_t PlanDeepseekV41WorkspaceBytes(const DeepseekV41Config& cfg, int max_batch_rows) {
  return PlanDeepseekV41WorkspaceBytes(cfg, max_batch_rows, cfg.geom.max_position_embeddings);
}

struct DeepseekV41MemoryPlan {
  uint64_t weights_bytes = 0;
  uint64_t slots_bytes = 0;
  uint64_t rollback_bytes = 0;
  uint64_t engram_cache_bytes = 0;
  uint64_t pinned_bytes = 0;
  uint64_t head_screen_bytes = 0;
  uint64_t workspace_bytes = 0;
  uint64_t host_reserve_bytes = 0;
  uint64_t total_bytes = 0;
  bool fits = false;
};

inline DeepseekV41MemoryPlan PlanDeepseekV41MemoryBytes(const DeepseekV41Config& cfg, uint64_t weights_bytes,
                                                        int streams, int ctx, int max_prefill_rows, bool include_mtp,
                                                        uint64_t host_reserve_bytes, uint64_t budget_bytes,
                                                        KvPrecisionTier tier = KvPrecisionTier::kNativeFp4Fp8) {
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
  const int rows = max_prefill_rows == 0 ? std::min(ctx, 256) : max_prefill_rows;
  out.workspace_bytes = PlanDeepseekV41WorkspaceBytes(cfg, rows, ctx);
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
  total = CheckedAdd(total, out.pinned_bytes, "mem_total");
  total = CheckedAdd(total, out.head_screen_bytes, "mem_total");
  total = CheckedAdd(total, out.host_reserve_bytes, "mem_total");
  out.total_bytes = total;
  out.fits = (budget_bytes == 0) || (total <= budget_bytes);
  return out;
}

}  // namespace crucible::deepseekv41
