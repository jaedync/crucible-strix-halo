// Non-owning descriptors. All pointer fields refer to device memory. The host may
// keep a copy for dispatch, but kernels receive only the fields they consume.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

#include "../../exl3/decode_split.h"
#include "geometry.h"

namespace crucible::hy4flash {

enum class Hy4KvTier : uint32_t { kBf16, kFp8Latent, kQ8Latent };

// F16 and BF16 occupy 16 bits. Use storage bits here so every host TU sees the
// same ABI without HIP headers. out_dim is physical, logical_out excludes padding.
struct Hy4DeviceLinear {
  int32_t in_dim = 0, out_dim = 0, logical_out = 0;
  int32_t exl3_k = 0, front_s = 0;  // Zero K: one dense pointer. Zero S: engine order.
  const uint32_t* tiles = nullptr;
  const uint16_t *in_scale = nullptr, *out_scale = nullptr;
  const uint16_t *weight_f16 = nullptr, *weight_bf16 = nullptr;
  const float* weight_f32 = nullptr;
};

// Apply before repacking: the head screen reads front order with one split,
// even when the general decode planner would choose two splits.
inline Hy4DeviceLinear Hy4Exl3Shape(int in, int out, int k, int front_s = 0) {
  if (in <= 0 || in > kVocab || in % 128 || out <= 0 || out > kVocab ||
      !IsHy4Exl3K(k) || front_s < 0)
    throw std::invalid_argument("Hy4.1: invalid EXL3 projection");
  if (in == kHidden && out == kVocab) front_s = 1;
  const int padded = ((out + 127) / 128) * 128;
  if (front_s && !FrontFitsShape(in / 16, padded / 16, front_s))
    throw std::invalid_argument("Hy4.1: invalid front splits");
  return {in, padded, out, k, front_s};
}

struct Hy4DeviceIhc {
  const float *fn = nullptr, *base = nullptr, *scale = nullptr;
};

struct Hy4DeviceMlp {
  Hy4DeviceLinear gate, up, down;
};

// Skip unmatched launches only when every expert uses the same fast format.
inline int Hy4UniformExpertK(const std::array<Hy4DeviceMlp, kExperts>& bank,
                             Hy4DeviceLinear Hy4DeviceMlp::* projection) {
  const int k = (bank.front().*projection).exl3_k;
  if (k != 3 && k != 35 && k != 4 && k != 5) return 0;
  for (const auto& expert : bank) {
    const auto& w = expert.*projection;
    if (w.exl3_k != k || w.front_s) return 0;
  }
  return k;
}

struct Hy4DeviceMoe {
  Hy4DeviceLinear router, reduce, expand;
  const float* correction_bias = nullptr;
  Hy4DeviceMlp shared;
  const Hy4DeviceMlp* experts = nullptr;  // [kExperts], with independent K per projection
  std::array<int, 3> uniform_k{};  // gate, up, down. Zero retains per-expert dispatch.
};

struct Hy4DeviceIndexer {
  Hy4DeviceLinear query, token_key, head_weight, key_value, key_gate;
  const uint16_t* token_norm_bf16 = nullptr;
  const float *key_norm = nullptr, *intra_group_ape = nullptr;
};

// The official draft stores BF16 even where packed checkpoints use F32 or F16.
struct Hy4DeviceVector {
  const float* f32 = nullptr;
  const uint16_t *f16 = nullptr, *bf16 = nullptr;
};

struct Hy4DeviceAttention {
  Hy4DeviceLinear qa, qb, kva, kvb, gate, output;
  const uint16_t *q_norm_bf16 = nullptr, *kv_norm_bf16 = nullptr;
  const uint16_t *input_norm_bf16 = nullptr, *post_norm_bf16 = nullptr;
  Hy4DeviceVector sinks;
};

struct Hy4DeviceEngram {
  Hy4DeviceLinear key, value;
  const uint16_t *head_norm_f16 = nullptr, *key_bias_f16 = nullptr, *value_bias_f16 = nullptr;
  const uint16_t *norm_key_f16 = nullptr, *norm_query_f16 = nullptr, *branch_scales_f16 = nullptr;
  const uint16_t* gamma_bf16 = nullptr;
};

struct Hy4DeviceLayerWeights {
  Hy4DeviceIhc hc_attn, hc_mlp;
  Hy4DeviceAttention attention;
  Hy4DeviceIndexer indexer;
  Hy4DeviceMlp dense;
  Hy4DeviceMoe moe;
  const uint16_t *mlp_norm_bf16 = nullptr, *output_norm_bf16 = nullptr;
};

struct Hy4DeviceDflyLayer {
  Hy4DeviceAttention attention;
  Hy4DeviceMlp mlp;
  const uint16_t* mlp_norm_bf16 = nullptr;
};

struct Hy4DeviceDflyWeights {
  Hy4DeviceDflyLayer layers[kDflyLayers];
  const uint16_t *enorm_bf16 = nullptr, *hnorm_bf16 = nullptr, *final_norm_bf16 = nullptr;
  Hy4DeviceLinear eh_proj;
  Hy4DeviceVector fusion_gate[3];
  const uint16_t *embed_norm_bf16 = nullptr, *hidden_norm_bf16 = nullptr;
  Hy4DeviceMlp correction;
  Hy4DeviceLinear out_proj, confidence;
  Hy4DeviceVector slot_scale, confidence_bias;
};

struct Hy4DeviceAffine {
  Hy4DeviceLinear weight;
  const uint16_t* bias_f16 = nullptr;
};

struct Hy4DeviceVisionLayer {
  const uint16_t *input_norm_f16 = nullptr, *input_bias_f16 = nullptr;
  const uint16_t *mlp_norm_f16 = nullptr, *mlp_bias_f16 = nullptr;
  Hy4DeviceAffine q, k, v, o, up, down;
};

struct Hy4DeviceVisionWeights {
  // Convolution weights use flattened [out, in * kernel_h * kernel_w] storage.
  Hy4DeviceAffine patch, merge_2x2, merge_1x1;
  const uint16_t *position_bf16 = nullptr, *merge_norm_bf16 = nullptr, *newline_f16 = nullptr;
  Hy4DeviceVisionLayer layers[kVitLayers];
};

struct Hy4DeviceWeights {
  const uint16_t *embedding_bf16 = nullptr, *norm_bf16 = nullptr;
  Hy4DeviceIhc hc_head;
  Hy4DeviceLinear lm_head;
  Hy4DeviceLayerWeights layers[kLayers];
  Hy4DeviceEngram engram[kEngramLayerCount];
  const double *inv_freq_sparse = nullptr, *inv_freq_swa = nullptr;
};

using Hy4KvRow = uint16_t[kKvLora + kRope];
using Hy4GroupTail = float[kIdxGroup - 1][kIdxDim];
inline constexpr size_t kSwaRingBytes = kSwaLayers * kSwaWindow * sizeof(Hy4KvRow);
inline constexpr size_t kGroupTailBytes = kSparseLayers * sizeof(Hy4GroupTail);
inline constexpr size_t kDraftKvBytes = kDflyLayers * kDflyMaxDraft * sizeof(Hy4KvRow);
inline constexpr size_t kDraftIndexBytes = kDflyLayers * kIdxTokens * sizeof(int32_t);

// Snapshot only the ring rows about to be overwritten. steps[s][i] is the
// tail AFTER input i (anchor at i=0). The two Engram IDs remain on the host.
struct alignas(256) Hy4VerifyRollbackSpec {
  Hy4KvRow swa[kSwaLayers][kVerifyRows];
  Hy4GroupTail initial[kSparseLayers];
  Hy4GroupTail steps[kSparseLayers][kVerifyRows];
};
static_assert(sizeof(Hy4VerifyRollbackSpec) == 442368);

// A single layer scratch buffer cannot survive five source layers or a partial
// rejection. Keep group IDs until the accepted prefix is known, then expand
// only the last committed input's groups into the slot's draft_indices.
struct Hy4VerifySelections {
  int32_t groups[kDflyLayers][kVerifyRows][kGroups];

#if defined(__HIP__)
  __host__ __device__
#endif
  constexpr const int32_t* Committed(int layer, int committed_rows) const {
    if (layer < 0 || layer >= kDflyLayers || committed_rows <= 0 || committed_rows > kVerifyRows) return nullptr;
    return groups[layer][committed_rows - 1];
  }
};
static_assert(sizeof(Hy4VerifySelections) == 81920);

struct Hy4Axes {
  int32_t time, height, width;
  bool operator==(const Hy4Axes&) const = default;
};

// Restore from the committed image spans, not from the number of KV slots.
// A partial group can begin on a different image row in the previous pass.
struct Hy4RotaryState {
  Hy4Axes group_start;
  int32_t next_time;

#if defined(__HIP__)
  __host__ __device__
#endif
  constexpr Hy4Axes GroupStart(int first_pos, int row, const Hy4Axes* axes) const {
    const int local = row - (first_pos + row) % kIdxGroup;
    if (local < 0) return group_start;
    const int pos = next_time + local;
    return axes ? axes[local] : Hy4Axes{pos, pos, pos};
  }
};

struct Hy4EngramHistory {
  int32_t previous = kPad, older = kPad;
  constexpr void Advance(int32_t token) { older = previous; previous = token; }
};

struct Hy4FlashKvSegTables;
struct Hy4DeviceSlot {
  const Hy4FlashKvSegTables* tables = nullptr;
  const int32_t* page_ids = nullptr;
  Hy4KvRow* swa = nullptr;                  // [ring * kSwaWindow + (pos & 511)]
  Hy4GroupTail* tails = nullptr;           // [sparse source]
  Hy4KvRow* draft_kv = nullptr;            // [draft layer * kDflyMaxDraft + slot]
  int32_t* draft_indices = nullptr;        // [draft layer * kIdxTokens + index]
  Hy4VerifyRollbackSpec* rollback = nullptr;
  float* accepted_hidden = nullptr;       // physical slot, independent of the packed batch order
  const int32_t* pos_dev = nullptr;        // position of first input, updated before graph replay
  const Hy4RotaryState* rotary = nullptr;  // null only for an entirely textual prefix
};

// A byte-indexed kernel argument can issue an unaligned scalar load on gfx1151.
// All dynamically indexed entries here have 4- or 8-byte alignment.
struct Hy4BatchPlan {
  int32_t slots = 0, rows = 0;
  Hy4DeviceSlot slot[kMaxBatchSlots]{};
  int32_t row_off[kMaxBatchSlots]{}, row_count[kMaxBatchSlots]{};
  int32_t row_slot[kMaxBatchRows]{};

#if defined(__HIP__)
  __host__ __device__
#endif
  constexpr int CommittedRow(int packed_slot, int committed_rows) const {
    if (packed_slot < 0 || packed_slot >= slots || packed_slot >= kMaxBatchSlots || committed_rows <= 0 ||
        committed_rows > row_count[packed_slot]) return -1;
    return row_off[packed_slot] + committed_rows - 1;
  }
};
static_assert(sizeof(Hy4BatchPlan) <= 4096 && std::is_trivially_copyable_v<Hy4BatchPlan>);
static_assert(std::is_trivially_copyable_v<Hy4DeviceWeights>);

// Capture only a single slot. A multi-slot row partition is not part of this key.
constexpr bool Hy4CanCapture(const Hy4BatchPlan& b) {
  return b.slots == 1 && b.rows > 0 && b.rows <= kVerifyRows && b.row_off[0] == 0 && b.row_count[0] == b.rows;
}

struct Hy4DecodeGraphKey {
  uint64_t allocation_id = 0, workspace_id = 0, rollback_id = 0, weights_id = 0;
  const int32_t* pos_dev = nullptr;
  const Hy4RotaryState* rotary = nullptr;
  Hy4KvTier kv_tier = Hy4KvTier::kBf16;
  int32_t index_limit = 0, rows = 0, screen_blocks = 0;
  bool exact_mode = false, mrope = false, compact_index = false, full_logits = false, verify = false;
  bool operator==(const Hy4DecodeGraphKey&) const = default;
};

// Byte offsets are relative to one arena base. Only one phase may use an
// overlapping range at a time. Strides include any bank-conflict padding.
struct Hy4Region {
  uint64_t offset = 0, bytes = 0, stride_bytes = 0;
};

struct Hy4WorkspaceLayout {
  uint64_t total_bytes = 0;
  int rows = 0, output_rows = 0;
  Hy4Region streams, normalized, branch, post, linear_in, linear_partial, head_partial, logits;
  Hy4Region verify_groups, accepted_hidden, rotary;
  Hy4Region query, q_latent, kv, gate, absorbed, attention, split_partials, expanded;
  Hy4Region index_q, index_keys, index_groups, index_scores, index_merge, index_decode_scores, index_radix;
  Hy4Region moe_packed, router_scores, route_ids, route_weights, route_groups, moe_gate, moe_up, moe_down, latent, shared;
  Hy4Region dense_gate, dense_up, engram_input, engram_keys, engram_value;
  Hy4Region draft_hidden, draft_low, draft_mlp, vision;
  Hy4Region vision_pixels, vision_hidden, vision_qkv, vision_tile, vision_merge;
  Hy4Region vision_linear_in, vision_partial, vision_embeddings;
};

struct Hy4Workspace {
  uint8_t* base = nullptr;
  Hy4WorkspaceLayout layout;

  float* AcceptedHidden(int physical_slot) const {
    const auto& h = layout.accepted_hidden;
    if (!base || physical_slot < 0 || !h.stride_bytes || uint64_t(physical_slot) >= h.bytes / h.stride_bytes)
      return nullptr;
    return reinterpret_cast<float*>(base + h.offset + uint64_t(physical_slot) * h.stride_bytes);
  }
};

}  // namespace crucible::hy4flash
