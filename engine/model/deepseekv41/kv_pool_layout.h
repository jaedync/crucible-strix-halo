// Pure-host geometry, segment addressing, and byte layout for the DeepSeek-V4.1 unified dynamic paged KV pool.
// Zero HIP dependency: shared by CPU tests, the FFI session manager, and gfx1151 GPU kernels.
//
// Only the O(context) state pages: the compressed latent rows and the indexer key rows of every KV source
// layer. The sliding-window rings, the DSpark window, the partial compressor groups, and the Engram rolling
// tail stay in a small fixed per-slot state and form the O(1) turn checkpoint.
#pragma once

#include "arena_plan.h"
#include "config.h"
#include "geometry.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace crucible::deepseekv41 {

inline constexpr uint32_t kDsv41KvPageTokens = 64;
inline constexpr uint32_t kDsv41KvPageShift = 6;
inline constexpr uint32_t kDsv41KvPageMask = kDsv41KvPageTokens - 1;

// Power-of-2 kernel bitshift addressing (zero udiv in HIP kernels). A page holds 64 tokens, so a segment of
// 8192 pages covers 512K tokens. Production defaults to 4096 pages (222.50 MiB, 256K tokens) per segment.
inline constexpr uint32_t kDsv41KvSegShift = 13;
inline constexpr uint32_t kDsv41KvSegMask = (1u << kDsv41KvSegShift) - 1u;  // 8191
inline constexpr uint32_t kDsv41KvMaxPagesPerSeg = 1u << kDsv41KvSegShift;  // 8192
inline constexpr uint32_t kDsv41KvDefaultPagesPerSegment = 4096;
inline constexpr uint32_t kDsv41KvDefaultMinSegments = 2;
inline constexpr uint32_t kDsv41KvMaxSegments = 256;
inline constexpr uint32_t kDsv41KvOverflowSeg = kDsv41KvMaxSegments;      // 256
inline constexpr uint32_t kDsv41KvTableSlots = kDsv41KvMaxSegments + 1u;  // 257
inline constexpr int kDsv41KvMaxSources = 8;

// Exact Flash constants (native FP4/FP8 tier): L2, L8, L14 with ratio 2 (32 rows per page) and L20 with
// ratio 1 (64 rows per page). Each row is a 288 B compressed latent plus a 68 B indexer key.
inline constexpr uint64_t kDsv41FlashRowsPerPage = 3 * 32 + 64;                                  // 160
inline constexpr uint64_t kDsv41FlashPagePayloadBytes = kDsv41FlashRowsPerPage * (288 + 68);     // 56,960 B
inline constexpr uint64_t kDsv41FlashDefaultSegmentBytes =
    uint64_t(kDsv41KvDefaultPagesPerSegment) * kDsv41FlashPagePayloadBytes;                     // 233,308,160 B
static_assert(kDsv41FlashPagePayloadBytes == 56960);
static_assert(kDsv41FlashDefaultSegmentBytes == 233308160ULL);

// Device-visible fixed pointer table for chunked dynamic GPU segments (slot 256 is the per-slot overflow).
// It lives at a fixed device address and is updated in place on expand and shrink.
struct Dsv41KvSegTables {
  uint8_t* comp[kDsv41KvMaxSources][kDsv41KvTableSlots];
  uint8_t* index[kDsv41KvMaxSources][kDsv41KvTableSlots];
};

struct Dsv41PagedKvGeometry {
  int num_sources = 0;
  std::array<int, kDsv41KvMaxSources> layer_id{};
  std::array<int, kDsv41KvMaxSources> ratio{};
  std::array<int, kDsv41KvMaxSources> rows_per_page{};  // 64 / ratio
  std::array<int, kDsv41KvMaxSources> rows_shift{};     // log2(rows_per_page)
  size_t comp_row_bytes = 0;
  size_t index_row_bytes = 0;

  // Flat serialized offsets within one packed page buffer: for each source, compressed rows then index rows.
  std::array<size_t, kDsv41KvMaxSources> flat_comp_off{};
  std::array<size_t, kDsv41KvMaxSources> flat_index_off{};
  size_t page_payload_bytes = 0;

  // O(1) fixed per-slot device state (window rings, DSpark window, compressor groups) and rollback buffer.
  size_t fixed_slot_bytes = 0;
  size_t rollback_bytes = 0;
  // Exact unpadded O(1) turn checkpoint payloads (full stack and encoder only).
  size_t checkpoint_bytes = 0;
  size_t encoder_checkpoint_bytes = 0;
  int engram_tail_tokens = 0;

  size_t CompPageBytes(int s) const noexcept { return size_t(rows_per_page[size_t(s)]) * comp_row_bytes; }
  size_t IndexPageBytes(int s) const noexcept { return size_t(rows_per_page[size_t(s)]) * index_row_bytes; }

  // Total 256-byte-aligned GPU allocation bytes for one segment holding seg_pages pages.
  size_t SegmentAllocBytes(size_t seg_pages) const {
    if (seg_pages == 0) return 0;
    uint64_t total = 0;
    for (int s = 0; s < num_sources; ++s) {
      total = CheckedAdd(total, AlignUp256(CheckedMul(seg_pages, CompPageBytes(s), "dsv41_seg_comp")), "dsv41_seg");
      total = CheckedAdd(total, AlignUp256(CheckedMul(seg_pages, IndexPageBytes(s), "dsv41_seg_idx")), "dsv41_seg");
    }
    return size_t(total);
  }

  // Number of complete compressed rows of source s inside the first rem tokens of a page.
  int TailRows(int s, int rem) const noexcept {
    if (rem <= 0 || rem >= int(kDsv41KvPageTokens)) return 0;
    return rem / ratio[size_t(s)];
  }

  // Exact partial tail bytes for an off-grid checkpoint with rem (1..63) tokens in its last page.
  size_t PartialTailBytes(int rem) const noexcept {
    size_t total = 0;
    for (int s = 0; s < num_sources; ++s) total += size_t(TailRows(s, rem)) * (comp_row_bytes + index_row_bytes);
    return total;
  }
};

inline int Dsv41Log2Exact(int v) noexcept {
  if (v <= 0 || (v & (v - 1)) != 0) return -1;
  int s = 0;
  while ((1 << s) < v) ++s;
  return s;
}

inline Dsv41PagedKvGeometry ComputeDsv41PagedKvGeometry(const DeepseekV41Config& cfg, bool include_mtp,
                                                        KvPrecisionTier tier = KvPrecisionTier::kNativeFp4Fp8) {
  const auto& g = cfg.geom;
  if (cfg.kv_source_layer_ids.empty()) throw std::invalid_argument("deepseekv41 paged kv: no KV source layers");
  if (cfg.kv_source_layer_ids.size() > size_t(kDsv41KvMaxSources)) {
    throw std::invalid_argument("deepseekv41 paged kv: KV source count exceeds segment table limit");
  }
  const KvTierBytes tb = BytesForKvTier(tier, g.head_dim, g.index_head_dim);
  Dsv41PagedKvGeometry out;
  out.num_sources = int(cfg.kv_source_layer_ids.size());
  out.comp_row_bytes = size_t(tb.compress_pos_bytes);
  out.index_row_bytes = size_t(tb.indexer_pos_bytes);
  size_t off = 0;
  uint64_t comp_state = 0;
  for (int s = 0; s < out.num_sources; ++s) {
    const int layer = cfg.kv_source_layer_ids[size_t(s)];
    const int r = cfg.CompressRatio(layer);
    // A compressed group must never straddle a page, so the ratio must be a power of two that divides 64.
    if (r <= 0 || r > int(kDsv41KvPageTokens) || Dsv41Log2Exact(r) < 0) {
      throw std::invalid_argument("deepseekv41 paged kv: compress ratio must be a power of two in [1, 64]");
    }
    const int rpp = int(kDsv41KvPageTokens) / r;
    out.layer_id[size_t(s)] = layer;
    out.ratio[size_t(s)] = r;
    out.rows_per_page[size_t(s)] = rpp;
    out.rows_shift[size_t(s)] = Dsv41Log2Exact(rpp);
    out.flat_comp_off[size_t(s)] = off;
    off = size_t(CheckedAdd(off, out.CompPageBytes(s), "dsv41_page"));
    out.flat_index_off[size_t(s)] = off;
    off = size_t(CheckedAdd(off, out.IndexPageBytes(s), "dsv41_page"));
    if (r > 1) comp_state = CheckedAdd(comp_state, 2ull * uint64_t(r) * uint64_t(g.head_dim) * 4ull, "dsv41_cs");
  }
  out.page_payload_bytes = off;

  const auto slot = PlanDeepseekV41SlotBytes(cfg, int(kDsv41KvPageTokens), include_mtp, tier);
  out.fixed_slot_bytes = size_t(slot.window_kv_bytes + slot.mtp_window_kv_bytes + slot.compressor_state_bytes);
  const bool mtp = include_mtp && g.num_nextn_predict_layers > 0;
  out.rollback_bytes =
      mtp ? size_t(PlanDeepseekV41RollbackBytes(cfg, std::max(1, g.dspark_block_size) + 1, tier)) : 0u;

  out.engram_tail_tokens = !cfg.engram_layer_ids.empty() ? std::max(0, g.engram_max_ngram_size - 1) : 0;
  const uint64_t win_layer = CheckedMul(uint64_t(g.sliding_window), tb.window_pos_bytes, "dsv41_ckpt_win");
  const uint64_t tail = uint64_t(out.engram_tail_tokens) * sizeof(int32_t);
  const uint64_t mtp_layers = mtp ? uint64_t(g.num_nextn_predict_layers) : 0u;
  out.checkpoint_bytes = size_t(CheckedAdd(
      CheckedAdd(CheckedMul(uint64_t(g.num_hidden_layers) + mtp_layers, win_layer, "dsv41_ckpt"), comp_state, "c"),
      tail, "dsv41_ckpt"));
  const uint64_t enc_layers = uint64_t(std::min(g.num_hidden_layers, Dsv41PrefillPlan::kDecoder));
  out.encoder_checkpoint_bytes =
      size_t(CheckedAdd(CheckedAdd(CheckedMul(enc_layers, win_layer, "dsv41_enc"), comp_state, "e"), tail, "e"));
  return out;
}

// Translates a dense KvPagePool page ID into the kernel bitshift-addressed ID (seg << 13) | local.
inline constexpr int32_t EncodeDsv41GpuPageId(int32_t pool_pid, uint32_t pages_per_segment) noexcept {
  if (pool_pid < 0 || pages_per_segment == 0) return -1;
  if (pages_per_segment == kDsv41KvMaxPagesPerSeg) return pool_pid;
  const uint32_t seg = uint32_t(pool_pid) / pages_per_segment;
  const uint32_t local = uint32_t(pool_pid) % pages_per_segment;
  return int32_t((seg << kDsv41KvSegShift) | local);
}

inline constexpr int32_t Dsv41OverflowGpuPageId(int slot_index) noexcept {
  return int32_t((kDsv41KvOverflowSeg << kDsv41KvSegShift) | uint32_t(slot_index));
}

inline constexpr bool IsValidDsv41PagesPerSegment(uint32_t v) noexcept {
  return v >= 1u && v <= kDsv41KvMaxPagesPerSeg && ((v & (v - 1u)) == 0u);
}

struct Dsv41PagedRowLoc {
  int page_idx = 0;
  int row_in_page = 0;
};

// Compressed row j of a source with rows_shift = log2(64 / ratio) lives in logical page j >> rows_shift.
inline constexpr Dsv41PagedRowLoc ResolveDsv41PagedRow(int row, int rows_shift) noexcept {
  if (row < 0) return {0, 0};
  return {row >> rows_shift, row & ((1 << rows_shift) - 1)};
}

}  // namespace crucible::deepseekv41
