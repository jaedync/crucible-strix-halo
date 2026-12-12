// A portable snapshot owns all occupied rows. A slot cut owns only the mutable regions.
#pragma once
#include "arena_plan.h"

#include <memory>

namespace crucible::glm5next {
struct Glm5NextKdaSlotState {
  float* conv_state = nullptr;            // [kda_short_conv_kernel - 1, 3 * KdaProjWidth()] FP32
  uint16_t* recurrent_state_bf16 = nullptr;  // [kda_num_heads, kda_head_dim, kda_head_dim] BF16
};

struct Glm5NextMlaSlotState {
  uint8_t* latent_kv_fp8 = nullptr;       // [max_ctx, kv_lora_rank] FP8 E4M3FN
  float* latent_kv_scale = nullptr;       // [max_ctx] FP32
  uint16_t* idx_kpool_bf16 = nullptr;     // [ceil(max_ctx / index_kpool), index_head_dim] BF16 (null on shared MTP)
  float* idx_tail_k = nullptr;            // [index_kpool, index_head_dim] FP32 rolling tail block
  float* idx_tail_gate = nullptr;         // [index_kpool, index_head_dim] FP32 rolling tail gate scores
};

struct PrefixSnapshot {
  int position, mtp_warmed;
  std::unique_ptr<uint8_t[]> data;

  template<class State, class Visit>
  static void Regions(const State& s, int position, int warmed, bool in_slot, Visit visit) {
    const auto& g = s.cfg.geom;
    const auto region = [&](auto* p, size_t count) {
      if (p && count) visit(static_cast<void*>(p), count * sizeof(*p));
    };
    for (const auto& layer : s.kda) {
      region(layer.conv_state, size_t(g.kda_short_conv_kernel - 1) * 3 * g.KdaProjWidth());
      region(layer.recurrent_state_bf16, size_t(g.kda_num_heads) * g.kda_head_dim * g.kda_head_dim);
    }
    const auto mla = [&](const auto& layers, int rows) {
      for (const auto& layer : layers) {
        if (!in_slot) {
          region(layer.latent_kv_fp8, size_t(position) * g.kv_lora_rank);
          region(layer.latent_kv_scale, size_t(position));
          region(layer.idx_kpool_bf16, CeilDiv(size_t(position), size_t(g.index_kpool)) * g.index_head_dim);
        } else if (layer.idx_kpool_bf16 && rows % g.index_kpool) {
          // Decode can rewrite the open block even on an exact retry. An independent draft index
          // trails the trunk by one row, so its open block can differ at a grid boundary.
          const size_t block = size_t(rows / g.index_kpool);
          region(layer.idx_kpool_bf16 + block * g.index_head_dim, g.index_head_dim);
        }
        region(layer.idx_tail_k, size_t(g.index_kpool) * g.index_head_dim);
        region(layer.idx_tail_gate, size_t(g.index_kpool) * g.index_head_dim);
      }
    };
    mla(s.mla, position);
    mla(s.mtp_mla, warmed);
    region(s.last_hidden, size_t(g.hidden_size));
  }

  static size_t Bytes(const auto& state, bool in_slot = false) {
    size_t bytes = 0;
    Regions(state, state.pos, state.mtp_warmed_pos, in_slot,
            [&](void*, size_t n) { bytes = CheckedAddBytes(bytes, n); });
    return bytes;
  }

  PrefixSnapshot(const auto& state, size_t bytes)
      : position(state.pos), mtp_warmed(state.mtp_warmed_pos), data(std::make_unique_for_overwrite<uint8_t[]>(bytes)) {
    SaveTo(state, data.get(), false);
  }

  static void SaveTo(const auto& state, uint8_t* dest, bool in_slot) {
    Regions(state, state.pos, state.mtp_warmed_pos, in_slot, [&](void* ptr, size_t n) {
      state.CopyToHost(dest, ptr, n);
      dest += n;
    });
  }

  static void RestoreFrom(auto& state, int position, int mtp_warmed, const uint8_t* source, bool in_slot) {
    Regions(state, position, mtp_warmed, in_slot, [&](void* ptr, size_t n) {
      state.CopyFromHost(ptr, source, n);
      source += n;
    });
    state.pos = position;
    state.mtp_warmed_pos = mtp_warmed;
  }

  void Restore(auto& state) const {
    RestoreFrom(state, position, mtp_warmed, data.get(), false);
  }
};
}  // namespace crucible::glm5next
