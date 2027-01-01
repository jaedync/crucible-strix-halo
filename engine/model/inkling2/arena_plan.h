// Pure-host 3-arena byte planner, GPU state/workspace sizing, and EXL3 tile repack helper.
// Arena 0: one contiguous 256-byte-aligned device allocation per physical layer for MoE experts.
// Arena 1: one contiguous allocation for all attention linears and unembed.
// Arena 2: one contiguous allocation for QuantEmbedding (or dense embed) and small dense/FP32 tensors.
#pragma once

#include "../../exl3/decode_support.h"
#include "../../exl3/embed_trellis.h"
#include "geometry.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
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

inline size_t CheckedMul3(size_t a, size_t b, size_t c) {
  return CheckedMulBytes(CheckedMulBytes(a, b), c);
}

inline size_t CheckedMul4(size_t a, size_t b, size_t c, size_t d) {
  return CheckedMulBytes(CheckedMul3(a, b, c), d);
}

inline size_t CheckedAlignUp(size_t n, size_t align) {
  if (align == 0 || (align & (align - 1)) != 0) {
    throw std::invalid_argument("inkling2: alignment must be a power of two");
  }
  return CheckedAddBytes(n, align - 1) & ~(align - 1);
}

inline size_t Align256(size_t n) {
  return CheckedAlignUp(n, kGpuWeightAlign);
}

inline size_t CheckedDimProd(int a, int b) {
  if (a < 0 || b < 0) throw std::invalid_argument("inkling2: negative dimension");
  return CheckedMulBytes(size_t(a), size_t(b));
}

inline int CheckedIntSize(size_t n) {
  if (n > size_t(std::numeric_limits<int>::max())) {
    throw std::overflow_error("inkling2: dimension exceeds int32 range");
  }
  return int(n);
}

// EXL3 linear dimensions must be positive multiples of 128 to match LaunchInkling2Exl3Linear
// (128-wide Hadamard transform blocks and 8-column-block GEMV tiles).
inline size_t Exl3MatrixBytes(int in_dim, int out_dim, int k) {
  if (in_dim <= 0 || out_dim <= 0 || (in_dim % 128) != 0 || (out_dim % 128) != 0) {
    throw std::invalid_argument("inkling2: EXL3 dimensions must be positive multiples of 128");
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

// The helper follows logical visits. Physical addresses go backwards at both loop restarts.
inline constexpr unsigned kLookaheadMatrices = 6;
struct InklingLookaheadSpan {
  const uint32_t* tiles;
  unsigned first, bytes;  // Logical byte offset and length, including the two FP16 scales.
};

// Only the contiguous EXL3 representation in the attention arena is eligible. Do not
// prefetch other layouts, experts, or the head. Keep device offset arithmetic below 2 GiB.
template <class Layer>
inline std::vector<InklingLookaheadSpan> PlanInkling2Lookahead(
    const Inkling2Geometry& g, const std::vector<Layer>& layers, const uint8_t* base, size_t used) {
  if (!base || !g.IsValid() || layers.size() != size_t(g.layers) || g.LogicalApps() > kInkling2Mini.LogicalApps()) {
    return {};
  }
  const auto begin = reinterpret_cast<uintptr_t>(base);
  std::vector<InklingLookaheadSpan> spans;
  spans.reserve(size_t(g.LogicalApps()) * kLookaheadMatrices);
  unsigned first = 0;
  for (const auto& step : g.BuildSchedule()) {
    const auto& l = layers[size_t(step.phys)];
    for (const auto* m : {&l.wq, &l.wk, &l.wv, &l.wr, &l.gate_attn, &l.wo}) {
      if (!m->IsExl3()) return {};
      const size_t bytes = Exl3MatrixBytes(m->in_dim, m->out_dim, m->k);
      const auto p = reinterpret_cast<uintptr_t>(m->tiles);
      if (bytes > std::numeric_limits<int>::max() - first || p % 16 || p < begin || bytes > used ||
          p - begin > used - bytes || reinterpret_cast<uintptr_t>(m->svh) != p + bytes - 2u * m->out_dim ||
          reinterpret_cast<uintptr_t>(m->suh) != p + bytes - 2u * m->out_dim - 2u * m->in_dim) return {};
      spans.push_back({m->tiles, first, unsigned(bytes)});
      first += unsigned(bytes);
    }
  }
  return spans;
}

// Repacks row-major EXL3 safetensors trellis [A=I/16, B=O/16, 16*K] I16 into Crucible
// column-block-major order [B, A, 8*K] U32 consumed by engine/exl3/exl3.h.
inline void RepackExl3TrellisToCrucible(const uint8_t* src_bytes, int in_dim, int out_dim, int k,
                                        uint32_t* dst_tiles) {
  if (!src_bytes || !dst_tiles) {
    throw std::invalid_argument("inkling2: null pointer in RepackExl3TrellisToCrucible");
  }
  if (in_dim <= 0 || out_dim <= 0 || (in_dim % 128) != 0 || (out_dim % 128) != 0 ||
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

enum class PrepType { kF32, kBf16, kF16 };

inline PrepType PrepDtype(const std::string& dtype) {
  if (dtype == "F32") return PrepType::kF32;
  if (dtype == "BF16") return PrepType::kBf16;
  if (dtype == "F16") return PrepType::kF16;
  throw std::invalid_argument("inkling2: invalid controller or router dtype: " + dtype);
}

inline size_t PrepBytes(PrepType type) { return type == PrepType::kF32 ? 4 : 2; }

// Adjacent lanes read adjacent channels. Preserve the checkpoint bits, including signed zero.
inline std::vector<uint8_t> TransposePrep(const uint8_t* data, size_t d, size_t rank, size_t bytes) {
  std::vector<uint8_t> out(CheckedMul3(d, rank, bytes));
  for (size_t i = 0; i < d; ++i) {
    for (size_t r = 0; r < rank; ++r) {
      std::memcpy(out.data() + (r * d + i) * bytes, data + (i * rank + r) * bytes, bytes);
    }
  }
  return out;
}

// The fast gate reads float4 vectors. Round each row, not just the buffer base.
#if defined(__HIPCC__)
__host__ __device__
#endif
inline constexpr size_t GateRowStride(int hidden, int rank) {
  // The two positive int dimensions and two inverse norms fit in 64-bit size_t.
  return (size_t(hidden) + size_t(rank) + 2 + 3) & ~size_t(3);
}

inline size_t PrepScratchElements(const Inkling2Geometry& g, size_t rows) {
  if (g.hidden <= 0 || g.loop_gate_rank <= 0 || g.n_experts <= 0) {
    throw std::invalid_argument("inkling2: invalid gate scratch dimensions");
  }
  const size_t stride = GateRowStride(g.hidden, g.loop_gate_rank);
  return CheckedMulBytes(rows, std::max(size_t(g.n_experts), CheckedMulBytes(3, stride)));
}

template <typename Dtype>
inline size_t PlanSmallEmbedArenaBytes(const Inkling2Geometry& g, int embed_k, Dtype dtype) {
  if (!g.IsValid()) throw std::invalid_argument("inkling2: invalid geometry for Arena 2 plan");
  if (embed_k < 0 || embed_k > 8) {
    throw std::invalid_argument("inkling2: embed_k must be 0 (dense) or in [1, 8]");
  }
  const size_t d = size_t(g.hidden);
  const size_t kv_dim = CheckedDimProd(g.kv_heads, g.head_dim);
  const size_t q_dim = CheckedDimProd(g.q_heads, g.head_dim);
  const size_t r_dim = CheckedDimProd(g.q_heads, g.d_rel);
  const size_t sck = size_t(g.sconv_kernel);
  size_t b = 0;
  auto add_f32 = [&](size_t elems) { b = CheckedAddBytes(b, Align256(CheckedMulBytes(elems, sizeof(float)))); };

  if (embed_k > 0) {
    const int groups = crucible::EmbedTrellisGroups(g.hidden);
    if (groups <= 0) throw std::invalid_argument("inkling2: hidden exceeds trellis group limit");
    const size_t row_bytes = CheckedMulBytes(size_t(crucible::EmbedTrellisRowWords(groups, embed_k)), sizeof(uint16_t));
    b = CheckedAddBytes(b, Align256(CheckedMulBytes(size_t(g.vocab), row_bytes)));
    add_f32(CheckedMulBytes(size_t(groups), size_t(crucible::kEmbedGroupDim)));
  } else {
    add_f32(CheckedMulBytes(size_t(g.vocab), d));
  }

  add_f32(d);  // embed_norm
  add_f32(d);  // final_norm
  add_f32(d);  // output_query
  if (g.loop_passes > 1) add_f32(CheckedMul3(size_t(g.LoopLen()), 4, d));  // message_query

  for (int l = 0; l < g.layers; ++l) {
    const bool is_full = g.IsFullAttn(l);
    const size_t rel_ext = size_t(is_full ? g.rel_extent : g.sliding_window);
    add_f32(d);  // mlp_query
    if (l > 0) add_f32(is_full ? CheckedMulBytes(3, d) : d);
    if (is_full) {
      add_f32(d);  // q_input_norm
      add_f32(d);  // k_input_norm
      add_f32(d);  // v_input_norm
      add_f32(CheckedMulBytes(sck, kv_dim));
      add_f32(CheckedMul3(size_t(g.kv_heads), sck, d));
      add_f32(CheckedMulBytes(sck, kv_dim));
      add_f32(CheckedMul3(size_t(g.kv_heads), sck, d));
    } else {
      add_f32(d);  // input_norm
      add_f32(CheckedMulBytes(kv_dim, sck));
      add_f32(CheckedMulBytes(kv_dim, sck));
    }
    add_f32(d);                                   // mlp_norm
    add_f32(CheckedMulBytes(size_t(g.q_heads), d));  // sink_proj
    add_f32(q_dim);                               // q_clip_s
    add_f32(r_dim);                               // rel_clip_s
    add_f32(CheckedMulBytes(size_t(g.d_rel), rel_ext));
    add_f32(CheckedMulBytes(d, sck));             // post_attn_conv
    add_f32(CheckedMulBytes(d, sck));             // post_mlp_conv
    auto add_matrix = [&](const std::string& suffix, size_t n) {
      b = CheckedAddBytes(b, Align256(CheckedMulBytes(n, PrepBytes(dtype(l, suffix)))));
    };
    add_matrix("mlp.gate.weight", CheckedMulBytes(size_t(g.n_experts), d));
    add_f32(size_t(g.n_experts));                 // router_bias
    if (g.IsLoopLayer(l)) {
      const size_t r = size_t(g.loop_gate_rank);
      for (const auto* tag : {"attn", "k", "v", "mlp"}) {
        const std::string prefix = std::string("controllers.") + tag + ".";
        add_matrix(prefix + "down_weight", CheckedMul3(r, 2, d));
        add_matrix(prefix + "gain_weight", CheckedMulBytes(d, r));
        add_matrix(prefix + "forget_weight", CheckedMulBytes(d, r));
      }
    }
  }
  return b;
}

inline size_t PlanSmallEmbedArenaBytes(const Inkling2Geometry& g, int embed_k) {
  return PlanSmallEmbedArenaBytes(g, embed_k, [](int, const std::string&) { return PrepType::kF32; });
}

template <typename Dtype>
inline Inkling2ArenaPlan PlanInkling2DenseArenas(const Inkling2Geometry& g, Dtype dtype) {
  if (!g.IsValid()) throw std::invalid_argument("inkling2: invalid geometry");
  Inkling2ArenaPlan plan;
  const size_t d = size_t(g.hidden);
  const size_t q_dim = CheckedDimProd(g.q_heads, g.head_dim);
  const size_t kv_dim = CheckedDimProd(g.kv_heads, g.head_dim);
  const size_t r_dim = CheckedDimProd(g.q_heads, g.d_rel);
  const size_t two_inter = CheckedMulBytes(2, size_t(g.moe_inter));

  const size_t per_layer_moe = CheckedAddBytes(
      Align256(CheckedMul4(size_t(g.n_experts), two_inter, d, sizeof(float))),
      Align256(CheckedMul4(size_t(g.n_experts), d, size_t(g.moe_inter), sizeof(float))));
  plan.arena0_moe_layers.assign(size_t(g.layers), per_layer_moe);

  size_t a1 = 0;
  for (int l = 0; l < g.layers; ++l) {
    auto add = [&](const char* name, size_t width) {
      const size_t bytes = CheckedMul3(width, d, PrepBytes(dtype(l, name)));
      a1 = CheckedAddBytes(a1, Align256(bytes));
    };
    add("wq_du", q_dim);
    add("wk_dv", kv_dim);
    add("wv_dv", kv_dim);
    add("wo_ud", q_dim);
    add("gate_attn", q_dim);
    add("wr_du", r_dim);
  }
  a1 = CheckedAddBytes(a1, Align256(CheckedMul3(size_t(g.unpadded_vocab), d, sizeof(float))));
  plan.arena1_attn_head = a1;
  plan.arena2_small_embed = PlanSmallEmbedArenaBytes(g, /*embed_k=*/0);
  return plan;
}

inline Inkling2ArenaPlan PlanInkling2DenseArenas(const Inkling2Geometry& g) {
  return PlanInkling2DenseArenas(g, [](int, const char*) { return PrepType::kF32; });
}

inline Inkling2ArenaPlan PlanInkling2Exl3Arenas(const Inkling2Geometry& g, int attn_k, int head_k, int moe_k,
                                                int embed_k, int unembed_padded_vocab = 0) {
  if (!g.IsValid()) throw std::invalid_argument("inkling2: invalid geometry");
  if (embed_k < 0 || embed_k > 8) {
    throw std::invalid_argument("inkling2: embed_k must be 0 (dense) or in [1, 8]");
  }
  if (unembed_padded_vocab < 0 || (unembed_padded_vocab > 0 && unembed_padded_vocab < g.unpadded_vocab)) {
    throw std::invalid_argument("inkling2: unembed_padded_vocab must be 0 or >= unpadded_vocab");
  }
  const int d = g.hidden;
  const int q_dim = CheckedIntSize(CheckedDimProd(g.q_heads, g.head_dim));
  const int kv_dim = CheckedIntSize(CheckedDimProd(g.kv_heads, g.head_dim));
  const int r_dim = CheckedIntSize(CheckedDimProd(g.q_heads, g.d_rel));
  const int unembed_rows =
      unembed_padded_vocab > 0 ? unembed_padded_vocab : CheckedIntSize(CheckedAlignUp(size_t(g.unpadded_vocab), 128));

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

// Storage of the target K and V rows. With activation rounding every KV writer stores a BF16 value, so the low half
// of each FP32 word is zero. kBf16 keeps only the high half, and a 16-bit shift restores the exact FP32 word.
// Runs without activation rounding need kF32. The short-convolution rings are always FP32.
enum class KvFormat : uint8_t { kF32, kBf16 };

inline constexpr size_t KvElemBytes(KvFormat f) { return f == KvFormat::kBf16 ? sizeof(uint16_t) : sizeof(float); }

template <class Kv>
  requires(std::is_same_v<Kv, float> || std::is_same_v<Kv, uint16_t>)
inline constexpr KvFormat kKvFormatOf = std::is_same_v<Kv, uint16_t> ? KvFormat::kBf16 : KvFormat::kF32;

// Calls fn.operator()<Kv>() with the element type of the format.
template <class Fn>
inline decltype(auto) WithKvElement(KvFormat f, Fn&& fn) {
  return f == KvFormat::kBf16 ? fn.template operator()<uint16_t>() : fn.template operator()<float>();
}

template <class Kv>
struct KvPair {
  Kv* k;
  Kv* v;
};

// Graphs capture the table address, never a physical page. Each page holds
// [full visit in schedule order][K, V][64 rows][kv_dim elements].
struct KvPages {
  static constexpr int kRows = 64;
  uint8_t* const* table = nullptr;
  int visit = 0;

  template <class Kv>
#if defined(__HIPCC__)
  __host__ __device__
#endif
  KvPair<Kv> Row(Kv* k, Kv* v, size_t row, size_t width) const {
    if (!table) return {k + row * width, v + row * width};
    Kv* page = reinterpret_cast<Kv*>(table[row / kRows]);
    const size_t plane = kRows * width;
    Kv* key = page + 2 * size_t(visit) * plane + (row % kRows) * width;
    return {key, key + plane};
  }
};

// Pure-host checked byte sizing for GPU device state and activation workspace (testable on CPU).
struct Inkling2StateBytesPlan {
  size_t kv_pool_bytes = 0;
  size_t conv_pool_bytes = 0;
  size_t page_table_bytes = 0;
};

inline Inkling2StateBytesPlan PlanInkling2StateBytes(const Inkling2Geometry& g, int max_context,
                                                     KvFormat format = KvFormat::kF32, bool paged = false) {
  if (!g.IsValid() || max_context <= 0) {
    throw std::invalid_argument("inkling2: invalid GPU state geometry or max_ctx");
  }
  const size_t kv_dim = CheckedDimProd(g.kv_heads, g.head_dim);
  const size_t d = size_t(g.hidden);
  const size_t hist = g.sconv_kernel > 1 ? size_t(g.sconv_kernel - 1) : 0;
  size_t kv_elems = 0;
  size_t conv_elems = 0;
  for (const AppStep& s : g.BuildSchedule()) {
    const size_t cap = s.is_full ? (paged ? 0 : max_context) : std::min(max_context, g.sliding_window);
    const size_t slot_kv = CheckedMulBytes(cap, kv_dim);
    kv_elems = CheckedAddBytes(kv_elems, CheckedMulBytes(2, slot_kv));
    const size_t conv_kv = CheckedMulBytes(hist, kv_dim);
    const size_t conv_d = CheckedMulBytes(hist, d);
    conv_elems = CheckedAddBytes(conv_elems, CheckedMulBytes(2, conv_kv));
    conv_elems = CheckedAddBytes(conv_elems, CheckedMulBytes(2, conv_d));
  }
  // Reserve one extra entry for a speculative tail.
  const size_t entries = paged ? (size_t(max_context) + KvPages::kRows - 1) / KvPages::kRows + 1 : 0;
  return {CheckedMulBytes(kv_elems, KvElemBytes(format)), CheckedMulBytes(conv_elems, sizeof(float)),
          CheckedMulBytes(entries, sizeof(uint8_t*))};
}

// Keep half inputs within the multi-row LDS budget. The 9216-wide draft
// down projection fits two rows, while four need more than 64 KiB.
inline constexpr int kExl3Row8MaxK = 6;

inline constexpr int kSplitPartStride = 132;  // Peak, denominator, 128 channels and two alignment floats.
// Verification amortizes the reduction over multiple queries per KV load.
inline constexpr int kSplitStart = 64 * 1024;
inline constexpr int kSplitStartVerify = 4 * 1024;
inline constexpr int kMaxSplits = 64;

inline constexpr int kSplitVerifyMaxRows = 8;

#ifdef __HIPCC__
#define INKLING_ROWS_HD __host__ __device__
#else
#define INKLING_ROWS_HD
#endif

// Each byte holds an exclusive end. Bit r marks the final row of a slot.
// Counting ends strictly before r also works for r=63 without a shift by 64.
class PackedVerifyRows {
  static_assert(8 * kSplitVerifyMaxRows <= 64);

 public:
  explicit PackedVerifyRows(std::span<const int> widths) {
    if (widths.size() < 2 || widths.size() > 8) throw std::invalid_argument("inkling2: expected 2..8 slots");
    int end = 0;
    for (size_t b = 0; b < widths.size(); ++b) {
      if (widths[b] < 1 || widths[b] > kSplitVerifyMaxRows) {
        throw std::invalid_argument("inkling2: expected 1..8 verification rows per slot");
      }
      end += widths[b];
      ends_ |= uint64_t(end) << (8 * b);
      last_ |= uint64_t{1} << (end - 1);
    }
  }
  INKLING_ROWS_HD int Base(int b) const { return b ? int((ends_ >> (8 * (b - 1))) & 255) : 0; }
  INKLING_ROWS_HD int Width(int b) const { return Base(b + 1) - Base(b); }
  INKLING_ROWS_HD int Slot(int r) const { return __builtin_popcountll(last_ & ((uint64_t{1} << r) - 1)); }
  int Slots() const { return __builtin_popcountll(last_); }
  int Total() const { return Base(Slots()); }
  constexpr int WidthBound() const { return kSplitVerifyMaxRows; }
  bool ValidFor(int slots) const { return slots == Slots(); }

 private:
  uint64_t ends_ = 0, last_ = 0;
};

// Keep the scalar width specialization for rectangular launches.
struct UniformVerifyRows {
  int width;
  INKLING_ROWS_HD constexpr int Base(int b) const { return b * width; }
  INKLING_ROWS_HD int Width(int) const { return width; }
  INKLING_ROWS_HD int Slot(int r) const { return r / width; }
  constexpr int WidthBound() const { return width; }
  constexpr bool ValidFor(int slots) const {
    return slots >= 2 && slots <= 8 && width >= 2 && width <= std::numeric_limits<int>::max() / slots;
  }
};
INKLING_ROWS_HD inline constexpr UniformVerifyRows VerifyLayout(int width) { return {width}; }
INKLING_ROWS_HD inline PackedVerifyRows VerifyLayout(PackedVerifyRows rows) { return rows; }
#undef INKLING_ROWS_HD

// Finish a short verification pass before its first split row.
inline constexpr int SplitVerifyRows(int pos, int requested) {
  const int until_split = kSplitStartVerify - 1 - pos;
  return until_split > 0 ? std::min(requested, until_split) : requested;
}

inline constexpr bool Gqa3FlashShape(const Inkling2Geometry& g) {
  return g.head_dim == 128 && g.d_rel == 16 && g.kv_heads > 0 &&
         g.q_heads == 3LL * g.kv_heads && g.rel_extent >= g.d_rel;
}

inline constexpr int SplitParts(size_t floats, int rows, int heads) {
  const size_t per_split = size_t(rows) * heads * kSplitPartStride;
  const size_t fit = floats / per_split;
  return fit < 2 ? 0 : int(std::min(size_t(kMaxSplits), fit));
}

template <class Rows>
inline constexpr int VerifySlotSplits(const Inkling2Geometry& g, size_t gu_bytes, int slots, Rows rows, int max_pos) {
  const auto layout = VerifyLayout(rows);
  if (!layout.ValidFor(slots) || layout.WidthBound() > kSplitVerifyMaxRows ||
      max_pos < kSplitStartVerify || !Gqa3FlashShape(g)) return 0;
  // The private tail tiles share the last partial. Only live (slot, row, head) tuples need storage.
  return SplitParts(gu_bytes / sizeof(float), layout.Base(slots), g.q_heads);
}

inline constexpr int AttentionSplits(const Inkling2Geometry& g, int capacity, int n, int pos) {
  const int start = n == 1 ? kSplitStart : kSplitStartVerify;
  if (capacity <= 0 || g.top_k <= 0 || g.moe_inter <= 0 || n < 1 || n > kSplitVerifyMaxRows ||
      pos < start - 1 || !Gqa3FlashShape(g)) return 0;
  // Size every shape for the widest verification pass. Otherwise a small
  // workspace gives a single AR row more partial sums than a verified row.
  const size_t floats = size_t(capacity) * g.top_k * 2 * g.moe_inter;
  return SplitParts(floats, kSplitVerifyMaxRows, g.q_heads);
}
// During attention the gate/up buffer is idle. Each half can hold one pitched SWA plane.
// Widths and capacities count elements. The pad is 256 bytes for both KV formats.
inline constexpr size_t SwaChunkPitch(size_t width, size_t rows, size_t plane_capacity,
                                      size_t elem_bytes = sizeof(float)) {
  constexpr size_t page = 4096 / sizeof(float);
  constexpr size_t limit = (4u << 20) / sizeof(float);
  if (!rows || !width || width >= limit || width % page) return width;
  const size_t padded = width + 256 / elem_bytes;
  return padded <= plane_capacity / rows ? padded : width;
}

inline constexpr int Exl3ChunkRows(int input, int remaining, int capacity) {
  constexpr int kHalfElements = (48 * 1024) / sizeof(uint16_t);
  const int available = std::min(remaining, capacity);
  if (available >= 8 && input <= kHalfElements / 8) return 8;
  if (available >= 4 && input <= kHalfElements / 4) return 4;
  if (available >= 2 && input <= kHalfElements / 2) return 2;
  return 1;
}

// Each lane owns one channel. Ascending convolution writes consume older
// history before overwriting it. A long prefix can wrap a short KV ring.
template <class T>
#if defined(__HIPCC__)
__host__ __device__
#endif
inline void CommitVerifyChannel(T* live, const T* staged, size_t first_channel, int width,
                                int capacity, int stride, int pos, int keep, bool sliding, int c) {
  if (c >= width || !capacity) return;
  live += first_channel * capacity + c;
  staged += first_channel * stride + c;
  if (sliding) {
    for (int t = keep > capacity ? keep - capacity : 0; t < keep; ++t) {
      live[size_t((pos + t) % capacity) * width] = staged[size_t(t) * width];
    }
  } else {
    for (int i = 0; i < capacity; ++i) {
      const int t = keep - (capacity - i);
      live[size_t(i) * width] = t < 0 ? live[size_t(i + keep) * width] : staged[size_t(t) * width];
    }
  }
}

struct AttentionRun {
  int offset, keys;
  bool staged;
};

// A wave visits every eighth key. Stop at a page boundary, ring wrap or the first staged key.
#if defined(__HIPCC__)
__host__ __device__
#endif
inline AttentionRun AttentionSpan(int pk, int pos0, int end, int cap, bool full, bool staged, bool paged = false) {
  const bool chunk = staged && pk >= pos0;
  const int offset = chunk ? pk - pos0 : full ? pk : pk % cap;
  int left = (staged && !chunk ? pos0 : end) - pk;
  if (paged) {
    const int remaining = KvPages::kRows - pk % KvPages::kRows;
    if (left > remaining) left = remaining;
  }
  if (!full && !chunk && left > cap - offset) left = cap - offset;
  return {offset, 1 + (left - 1) / 8, chunk};
}

// Pack each group independently. The final group uses its actual row count
// as the fragment stride so its last store stays inside the FP16 workspace.
#if defined(__HIPCC__)
__host__ __device__
#endif
inline constexpr size_t WmmaPackedOffset(int row, int column, int rows) {
  return (size_t(column / 16) * rows + row) * 16 + column % 16;
}

#if defined(__HIPCC__)
__host__ __device__
#endif
inline constexpr int WmmaGroupRows(int rows) {
  return rows <= 32 ? 32 : rows <= 64 ? 64 : 128;
}

struct ExpertGroup {
  int expert, first, rows;
};

inline constexpr int kMaxGroupedSlots = 16384;

inline int Inkling2MaxPrefillRowsForTopK(int requested, int top_k) {
  const int cap = std::max(1, kMaxGroupedSlots / std::max(1, top_k));
  return requested > 0 ? std::min(requested, cap) : requested;
}

#if defined(__HIPCC__)
__host__ __device__
#endif
inline int ExpertGroupRows(int remaining, bool wide = false) {
  if (wide && remaining >= 8) return 8;
  return remaining >= 4 ? 4 : remaining >= 2 ? 2 : 1;
}

#if defined(__HIPCC__)
__host__ __device__
#endif
inline int ExpertGroupCount(int n, bool wide = false) {
  return (wide ? n / 8 + ((n >> 2) & 1) : n / 4) + ((n >> 1) & 1) + (n & 1);
}

// The most expensive remainder is 3 (two groups) or 7 (three groups).
inline int ExpertGroupBound(int slots, int experts, bool wide = false) {
  return std::min(slots, wide ? (slots + 17 * experts) / 8 : (slots + 5 * experts) / 4);
}

inline size_t ExpertPlanBytes(size_t slots) {
  return CheckedMulBytes(std::min(slots, size_t(kMaxGroupedSlots)), sizeof(ExpertGroup) + 2 * sizeof(int));
}

struct Inkling2WorkspacePlan {
  size_t max_vocab_pad = 0;
  size_t max_io = 0;
  size_t exl3_r = 0;
  size_t max_logit_rows = 0;
  size_t expert_slots = 0;
  size_t pool_bytes = 0;
};

inline Inkling2WorkspacePlan PlanInkling2WorkspaceBytes(
    const Inkling2Geometry& g, int max_r, int max_logit_r = 0) {
  if (!g.IsValid() || max_r <= 0) {
    throw std::invalid_argument("inkling2: invalid workspace geometry or max_tokens");
  }
  if (max_logit_r < 0 || max_logit_r > max_r) {
    throw std::invalid_argument("inkling2: invalid workspace max_logit_rows");
  }
  const size_t r = size_t(max_r);
  const size_t logit_r = size_t(max_logit_r > 0 ? max_logit_r : max_r);
  const size_t d = size_t(g.hidden);
  const size_t q_dim = CheckedDimProd(g.q_heads, g.head_dim);
  const size_t kv_dim = CheckedDimProd(g.kv_heads, g.head_dim);
  const size_t r_dim = CheckedDimProd(g.q_heads, g.d_rel);
  const size_t two_inter = CheckedMulBytes(2, size_t(g.moe_inter));
  const size_t max_rel_ext = size_t(std::max(g.rel_extent, g.sliding_window));
  const size_t max_blocks = size_t(std::max(1, g.MaxBlockStates()));
  const size_t pre_b = size_t(std::max(1, g.PreLoopBlocks()));
  const size_t prev_b = size_t(std::max(1, g.PrevPassBlocks()));
  const size_t max_vocab_pad = CheckedAlignUp(size_t(std::max(g.vocab, g.unpadded_vocab)), 128);
  const size_t max_io = std::max({d, q_dim, kv_dim, r_dim, size_t(g.moe_inter), max_vocab_pad});
  const size_t exl3_r = std::min(r, size_t(8));

  size_t off = 0;
  auto add = [&](size_t bytes) { off = CheckedAddBytes(off, Align256(bytes)); };

  add(CheckedMulBytes(r, sizeof(int)));
  add(CheckedMul3(r, d, sizeof(float)));          // h_cur
  add(CheckedMul3(r, d, sizeof(float)));          // h_next
  add(CheckedMul3(r, d, sizeof(float)));          // pre_h
  add(CheckedMul3(r, d, sizeof(float)));          // prev_h
  add(CheckedMul4(max_blocks, r, d, sizeof(float)));  // blocks
  add(CheckedMul4(pre_b, r, d, sizeof(float)));   // pre_blocks
  add(CheckedMul4(prev_b, r, d, sizeof(float)));  // prev_blocks
  add(CheckedMul3(r, d, sizeof(float)));          // msg_mlp
  add(CheckedMulBytes(PrepScratchElements(g, r), sizeof(float)));

  add(CheckedMul3(r, d, sizeof(float)));          // q_in
  add(CheckedMul3(r, d, sizeof(float)));          // k_in
  add(CheckedMul3(r, d, sizeof(float)));          // v_in
  add(CheckedMul3(r, q_dim, sizeof(float)));      // q_lin
  add(CheckedMul3(r, kv_dim, sizeof(float)));     // k_lin
  add(CheckedMul3(r, kv_dim, sizeof(float)));     // v_lin
  add(CheckedMul3(r, kv_dim, sizeof(float)));     // k_chunk (SWA multi-token staging)
  add(CheckedMul3(r, kv_dim, sizeof(float)));     // v_chunk (SWA multi-token staging)
  add(CheckedMul3(r, r_dim, sizeof(float)));      // rel_lin
  add(CheckedMul3(r, q_dim, sizeof(float)));      // gate_lin
  add(CheckedMul4(r, size_t(g.q_heads), max_rel_ext, sizeof(float)));  // bias_table
  add(CheckedMul3(r, size_t(g.q_heads), sizeof(float)));               // sinks
  add(CheckedMul3(r, q_dim, sizeof(float)));      // attn_gated
  add(CheckedMul3(r, d, sizeof(float)));          // o_lin
  add(CheckedMul3(r, d, sizeof(float)));          // residual

  add(CheckedMul3(r, d, sizeof(float)));                                // mlp_in
  // Keep the stock prefill grid, including its ungrouped fallback. Per-request overrides
  // split the prompt at kMaxGroupedSlots / k. Match cli/moe_fit.rs::inkling_pool.
  const size_t slots = std::max(CheckedMulBytes(r, g.top_k),
                                std::min(CheckedMulBytes(r, g.MaxRouteK()), size_t(kMaxGroupedSlots)));
  add(CheckedMulBytes(slots, sizeof(int)));                            // top_k_idx
  add(CheckedMulBytes(slots, sizeof(float)));                          // top_k_w
  add(ExpertPlanBytes(slots));
  add(CheckedMul3(slots, two_inter, sizeof(float)));                   // expert_gu
  add(CheckedMul3(slots, size_t(g.moe_inter), sizeof(float)));         // expert_act
  add(CheckedMul3(slots, d, sizeof(float)));                           // expert_out
  add(CheckedMul3(logit_r, max_vocab_pad, sizeof(float)));              // logits

  add(CheckedMul3(exl3_r, max_io, sizeof(uint16_t)));  // exl3_xh
  add(CheckedMul3(exl3_r, max_io, sizeof(float)));     // exl3_partial

  return {max_vocab_pad, max_io, exl3_r, logit_r, slots, off};
}

}  // namespace crucible::inkling2
