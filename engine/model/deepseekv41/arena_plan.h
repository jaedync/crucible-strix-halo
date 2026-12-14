// Checked 128 GiB UMA slot, workspace, and total memory planner for deepseek_v41 (DeepseekV41ForCausalLM).
// Pure host C++20 with zero HIP dependency; mirrors rust/crucible-server/src/cli/memory_fit.rs byte-for-byte.
#pragma once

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
  const uint64_t per_layer_win = CheckedMul(win_cap, tb.window_pos_bytes, "window_kv_layer");
  plan.window_kv_bytes = AlignUp256(CheckedMul(static_cast<uint64_t>(g.num_hidden_layers), per_layer_win, "window_kv"));

  if (include_mtp && g.num_nextn_predict_layers > 0) {
    plan.mtp_window_kv_bytes =
        AlignUp256(CheckedMul(static_cast<uint64_t>(g.num_nextn_predict_layers), per_layer_win, "mtp_window_kv"));
  }

  uint64_t total_comp_slots = 0;
  uint64_t pooled_layers = 0;
  for (int src : cfg.kv_source_layer_ids) {
    const int r = cfg.CompressRatio(src);
    if (r <= 0) continue;
    const uint64_t slots = static_cast<uint64_t>(ctx / r);
    total_comp_slots = CheckedAdd(total_comp_slots, slots, "compress_slots");
    if (r > 1) {
      // kv_state + score_state: 2 * r * head_dim * sizeof(float)
      const uint64_t layer_state = CheckedMul(static_cast<uint64_t>(2 * r),
                                              CheckedMul(static_cast<uint64_t>(g.head_dim), 4u, "comp_hd"), "comp_st");
      pooled_layers = CheckedAdd(pooled_layers, layer_state, "compressor_state");
    }
  }
  plan.compress_kv_bytes = AlignUp256(CheckedMul(total_comp_slots, tb.compress_pos_bytes, "compress_kv"));
  plan.indexer_k_bytes = AlignUp256(CheckedMul(total_comp_slots, tb.indexer_pos_bytes, "indexer_k"));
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

inline uint64_t PlanDeepseekV41WorkspaceBytes(const DeepseekV41Config& cfg, int max_prefill_rows) {
  if (max_prefill_rows <= 0) throw std::invalid_argument("deepseek_v41 arena_plan: max_prefill_rows must be positive");
  const DeepseekV41Geometry& g = cfg.geom;
  const uint64_t T = static_cast<uint64_t>(max_prefill_rows);
  // Activations: HC stream [T, hc_mult, H] * 2 (ping-pong, FP32) + Q [T, n_heads, head_dim] FP16
  // + attention output [T, n_heads, head_dim] FP16 + o_lora [T, o_groups * o_lora_rank] FP32
  // + MoE routed scratch [T * topk, moe_inter_dim] * 2 FP16 + logits [1, vocab_size] FP32.
  const uint64_t hc_flat = CheckedMul(static_cast<uint64_t>(g.hc_mult), static_cast<uint64_t>(g.hidden_size), "hc_flat");
  const uint64_t hc_bytes = CheckedMul(T, CheckedMul(hc_flat, 8u, "hc_ws"), "hc_ws");
  const uint64_t q_dim = CheckedMul(static_cast<uint64_t>(g.num_attention_heads), static_cast<uint64_t>(g.head_dim), "q_dim");
  const uint64_t q_o_bytes = CheckedMul(T, CheckedMul(q_dim, 4u, "qo_ws"), "qo_ws");
  const uint64_t o_total = CheckedMul(static_cast<uint64_t>(g.o_groups), static_cast<uint64_t>(g.o_lora_rank), "o_total");
  const uint64_t olora_bytes = CheckedMul(T, CheckedMul(o_total, 4u, "olora_ws"), "olora");
  const uint64_t moe_rows = CheckedMul(T, static_cast<uint64_t>(g.num_experts_per_tok), "moe_rows");
  const uint64_t moe_bytes =
      CheckedMul(moe_rows, CheckedMul(static_cast<uint64_t>(g.moe_intermediate_size), 4u, "moe_ws"), "moe_ws");
  const uint64_t logits_bytes = CheckedMul(static_cast<uint64_t>(g.vocab_size), 4u, "logits_ws");
  const uint64_t exl3_staging = 64u << 20;  // 64 MiB bounded EXL3 partial/staging cushion
  uint64_t total = AlignUp256(hc_bytes);
  total = CheckedAdd(total, AlignUp256(q_o_bytes), "ws_total");
  total = CheckedAdd(total, AlignUp256(olora_bytes), "ws_total");
  total = CheckedAdd(total, AlignUp256(moe_bytes), "ws_total");
  total = CheckedAdd(total, AlignUp256(logits_bytes), "ws_total");
  total = CheckedAdd(total, exl3_staging, "ws_total");
  return total;
}

struct DeepseekV41MemoryPlan {
  uint64_t weights_bytes = 0;
  uint64_t slots_bytes = 0;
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
  out.workspace_bytes = PlanDeepseekV41WorkspaceBytes(cfg, max_prefill_rows);
  out.host_reserve_bytes = host_reserve_bytes;
  uint64_t total = CheckedAdd(out.weights_bytes, out.slots_bytes, "mem_total");
  total = CheckedAdd(total, out.workspace_bytes, "mem_total");
  total = CheckedAdd(total, out.host_reserve_bytes, "mem_total");
  out.total_bytes = total;
  out.fits = (budget_bytes == 0) || (total <= budget_bytes);
  return out;
}

}  // namespace crucible::deepseekv41
