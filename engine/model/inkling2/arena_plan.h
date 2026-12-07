// Pure-host 3-arena byte planner and EXL3 tile repack helper for inkling2_loop.
// Arena 0: one contiguous 256-byte-aligned device allocation per physical layer for MoE experts.
// Arena 1: one contiguous allocation for all attention linears and unembed.
// Arena 2: one contiguous allocation for QuantEmbedding (or dense embed) and small dense/FP32 tensors.
#pragma once

#include "../../exl3/decode_support.h"
#include "../../exl3/embed_trellis.h"
#include "geometry.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

namespace crucible::inkling2 {

inline constexpr size_t kGpuWeightAlign = 256;

inline size_t CheckedAddBytes(size_t a, size_t b) {
  if (b > std::numeric_limits<size_t>::max() - a) {
    throw std::overflow_error("inkling2: device arena byte size overflow");
  }
  return a + b;
}

inline size_t CheckedMulBytes(size_t a, size_t b) {
  if (a != 0 && b > std::numeric_limits<size_t>::max() / a) {
    throw std::overflow_error("inkling2: device arena byte size overflow");
  }
  return a * b;
}

inline size_t Align256(size_t n) {
  return CheckedAddBytes(n, kGpuWeightAlign - 1) & ~(kGpuWeightAlign - 1);
}

inline size_t Exl3MatrixBytes(int in_dim, int out_dim, int k) {
  if (in_dim <= 0 || out_dim <= 0 || (in_dim % 16) != 0 || (out_dim % 16) != 0) {
    throw std::invalid_argument("inkling2: EXL3 dimensions must be positive multiples of 16");
  }
  if (!crucible::LoadableDecodeK(k)) {
    throw std::invalid_argument("inkling2: unsupported EXL3 K (expected 2..8)");
  }
  const size_t tiles_n = CheckedMulBytes(size_t(in_dim / 16), size_t(out_dim / 16));
  const size_t tile_bytes = CheckedMulBytes(size_t(8 * k), sizeof(uint32_t));
  const size_t trellis_b = Align256(CheckedMulBytes(tiles_n, tile_bytes));
  const size_t suh_b = Align256(CheckedMulBytes(size_t(in_dim), sizeof(uint16_t)));
  const size_t svh_b = Align256(CheckedMulBytes(size_t(out_dim), sizeof(uint16_t)));
  return CheckedAddBytes(trellis_b, CheckedAddBytes(suh_b, svh_b));
}

// Repacks row-major EXL3 safetensors trellis [A=I/16, B=O/16, 16*K] I16 into Crucible
// column-block-major order [B, A, 8*K] U32 consumed by engine/exl3/exl3.h.
inline void RepackExl3TrellisToCrucible(const uint8_t* src_bytes, int in_dim, int out_dim, int k,
                                        uint32_t* dst_tiles) {
  if (!src_bytes || !dst_tiles) {
    throw std::invalid_argument("inkling2: null pointer in RepackExl3TrellisToCrucible");
  }
  if (in_dim <= 0 || out_dim <= 0 || (in_dim % 16) != 0 || (out_dim % 16) != 0 ||
      !crucible::LoadableDecodeK(k)) {
    throw std::invalid_argument("inkling2: invalid EXL3 geometry for tile repack");
  }
  const int a_blocks = in_dim / 16;
  const int b_blocks = out_dim / 16;
  const size_t t_dwords = size_t(8 * k);
  const size_t t_bytes = t_dwords * sizeof(uint32_t);
  for (int b = 0; b < b_blocks; ++b) {
    for (int a = 0; a < a_blocks; ++a) {
      const size_t src_tile = size_t(a) * size_t(b_blocks) + size_t(b);
      const size_t dst_tile = size_t(b) * size_t(a_blocks) + size_t(a);
      std::memcpy(dst_tiles + dst_tile * t_dwords, src_bytes + src_tile * t_bytes, t_bytes);
    }
  }
}

struct Inkling2ArenaPlan {
  std::vector<size_t> arena0_moe_layers;  // one contiguous buffer per physical layer
  size_t arena1_attn_head = 0;            // all attention linears + unembed
  size_t arena2_small_embed = 0;          // QuantEmbedding (or dense embed) + small dense/FP32 tensors

  size_t AllocationCount() const noexcept { return arena0_moe_layers.size() + 2; }

  size_t TotalBytes() const {
    size_t total = CheckedAddBytes(arena1_attn_head, arena2_small_embed);
    for (size_t b : arena0_moe_layers) total = CheckedAddBytes(total, b);
    return total;
  }
};

inline size_t PlanSmallEmbedArenaBytes(const Inkling2Geometry& g, int embed_k) {
  if (!g.IsValid()) throw std::invalid_argument("inkling2: invalid geometry for Arena 2 plan");
  const size_t d = size_t(g.hidden);
  const size_t kv_dim = size_t(g.kv_heads) * size_t(g.head_dim);
  const size_t q_dim = size_t(g.q_heads) * size_t(g.head_dim);
  const size_t r_dim = size_t(g.q_heads) * size_t(g.d_rel);
  size_t b = 0;
  auto add_f32 = [&](size_t elems) { b = CheckedAddBytes(b, Align256(CheckedMulBytes(elems, sizeof(float)))); };

  if (embed_k > 0) {
    const int groups = crucible::EmbedTrellisGroups(g.hidden);
    if (groups <= 0 || embed_k > 8) throw std::invalid_argument("inkling2: invalid embed_k");
    const size_t row_bytes = CheckedMulBytes(size_t(crucible::EmbedTrellisRowWords(groups, embed_k)), sizeof(uint16_t));
    b = CheckedAddBytes(b, Align256(CheckedMulBytes(size_t(g.vocab), row_bytes)));
    add_f32(size_t(groups) * size_t(crucible::kEmbedGroupDim));
  } else {
    add_f32(CheckedMulBytes(size_t(g.vocab), d));
  }

  add_f32(d);  // embed_norm
  add_f32(d);  // final_norm
  add_f32(d);  // output_query
  if (g.loop_passes > 1) add_f32(CheckedMulBytes(size_t(g.LoopLen()) * 4, d));  // message_query

  for (int l = 0; l < g.layers; ++l) {
    const bool is_full = g.IsFullAttn(l);
    const int rel_ext = is_full ? g.rel_extent : g.sliding_window;
    add_f32(d);  // mlp_query
    if (l > 0) add_f32(is_full ? 3 * d : d);
    if (is_full) {
      add_f32(d);  // q_input_norm
      add_f32(d);  // k_input_norm
      add_f32(d);  // v_input_norm
      add_f32(size_t(g.sconv_kernel) * kv_dim);
      add_f32(size_t(g.kv_heads * g.sconv_kernel) * d);
      add_f32(size_t(g.sconv_kernel) * kv_dim);
      add_f32(size_t(g.kv_heads * g.sconv_kernel) * d);
    } else {
      add_f32(d);  // input_norm
      add_f32(kv_dim * size_t(g.sconv_kernel));
      add_f32(kv_dim * size_t(g.sconv_kernel));
    }
    add_f32(d);  // mlp_norm
    add_f32(size_t(g.q_heads) * d);  // sink_proj
    add_f32(q_dim);                  // q_clip_s
    add_f32(r_dim);                  // rel_clip_s
    add_f32(size_t(g.d_rel) * size_t(rel_ext));
    add_f32(d * size_t(g.sconv_kernel));  // post_attn_conv
    add_f32(d * size_t(g.sconv_kernel));  // post_mlp_conv
    add_f32(size_t(g.n_experts) * d);     // router_w
    add_f32(size_t(g.n_experts));         // router_bias
    if (g.IsLoopLayer(l)) {
      const size_t r = size_t(g.loop_gate_rank);
      for (int c = 0; c < 4; ++c) {
        add_f32(r * 2 * d);  // down
        add_f32(d * r);      // gain
        add_f32(d * r);      // forget
      }
    }
  }
  return b;
}

inline Inkling2ArenaPlan PlanInkling2DenseArenas(const Inkling2Geometry& g) {
  if (!g.IsValid()) throw std::invalid_argument("inkling2: invalid geometry");
  Inkling2ArenaPlan plan;
  const size_t d = size_t(g.hidden);
  const size_t q_dim = size_t(g.q_heads) * size_t(g.head_dim);
  const size_t kv_dim = size_t(g.kv_heads) * size_t(g.head_dim);
  const size_t r_dim = size_t(g.q_heads) * size_t(g.d_rel);

  const size_t per_layer_moe = CheckedAddBytes(
      Align256(CheckedMulBytes(size_t(g.n_experts) * size_t(2 * g.moe_inter), d * sizeof(float))),
      Align256(CheckedMulBytes(size_t(g.n_experts) * d, size_t(g.moe_inter) * sizeof(float))));
  plan.arena0_moe_layers.assign(size_t(g.layers), per_layer_moe);

  size_t a1 = 0;
  auto add_f32_a1 = [&](size_t elems) { a1 = CheckedAddBytes(a1, Align256(CheckedMulBytes(elems, sizeof(float)))); };
  for (int l = 0; l < g.layers; ++l) {
    add_f32_a1(q_dim * d);   // wq
    add_f32_a1(kv_dim * d);  // wk
    add_f32_a1(kv_dim * d);  // wv
    add_f32_a1(d * q_dim);   // wo
    add_f32_a1(q_dim * d);   // gate_attn
    add_f32_a1(r_dim * d);   // wr
  }
  add_f32_a1(size_t(g.unpadded_vocab) * d);  // unembed
  plan.arena1_attn_head = a1;
  plan.arena2_small_embed = PlanSmallEmbedArenaBytes(g, /*embed_k=*/0);
  return plan;
}

inline Inkling2ArenaPlan PlanInkling2Exl3Arenas(const Inkling2Geometry& g, int attn_k, int head_k, int moe_k,
                                                int embed_k, int unembed_padded_vocab = 0) {
  if (!g.IsValid()) throw std::invalid_argument("inkling2: invalid geometry");
  const int d = g.hidden;
  const int q_dim = g.q_heads * g.head_dim;
  const int kv_dim = g.kv_heads * g.head_dim;
  const int r_dim = g.q_heads * g.d_rel;
  const int unembed_rows = unembed_padded_vocab > 0 ? unembed_padded_vocab : ((g.unpadded_vocab + 127) / 128) * 128;

  const size_t one_expert = CheckedAddBytes(
      CheckedAddBytes(Exl3MatrixBytes(d, g.moe_inter, moe_k), Exl3MatrixBytes(d, g.moe_inter, moe_k)),
      Exl3MatrixBytes(g.moe_inter, d, moe_k));
  const size_t per_layer_moe = CheckedMulBytes(size_t(g.n_experts), one_expert);

  Inkling2ArenaPlan plan;
  plan.arena0_moe_layers.assign(size_t(g.layers), per_layer_moe);

  size_t a1 = 0;
  for (int l = 0; l < g.layers; ++l) {
    a1 = CheckedAddBytes(a1, Exl3MatrixBytes(d, q_dim, attn_k));
    a1 = CheckedAddBytes(a1, Exl3MatrixBytes(d, kv_dim, attn_k));
    a1 = CheckedAddBytes(a1, Exl3MatrixBytes(d, kv_dim, attn_k));
    a1 = CheckedAddBytes(a1, Exl3MatrixBytes(q_dim, d, attn_k));
    a1 = CheckedAddBytes(a1, Exl3MatrixBytes(d, q_dim, attn_k));
    a1 = CheckedAddBytes(a1, Exl3MatrixBytes(d, r_dim, attn_k));
  }
  a1 = CheckedAddBytes(a1, Exl3MatrixBytes(d, unembed_rows, head_k));
  plan.arena1_attn_head = a1;
  plan.arena2_small_embed = PlanSmallEmbedArenaBytes(g, embed_k);
  return plan;
}

}  // namespace crucible::inkling2
