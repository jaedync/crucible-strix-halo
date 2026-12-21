// Pure-host geometry, segment addressing, and byte layout for GLM-5.3-Flash unified dynamic paged KV pool.
// Zero HIP dependency: shared by CPU tests, FFI session manager, and gfx1151 GPU kernels.
#pragma once

#include "arena_plan.h"
#include "config.h"
#include "geometry.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

namespace crucible::glm5next {

inline constexpr uint32_t kGlm5NextKvPageTokens = 64;
inline constexpr uint32_t kGlm5NextKvPageShift = 6;
inline constexpr uint32_t kGlm5NextKvPageMask = kGlm5NextKvPageTokens - 1;

// Power-of-2 kernel bitshift addressing (zero udiv in HIP kernels).
// Supports any pages_per_segment in [1, 1024]; production defaults to 512 (~215.5 MiB / 32K tokens per segment).
inline constexpr uint32_t kGlm5NextKvSegShift = 10;
inline constexpr uint32_t kGlm5NextKvSegMask = (1u << kGlm5NextKvSegShift) - 1u;  // 1023
inline constexpr uint32_t kGlm5NextKvMaxPagesPerSeg = 1u << kGlm5NextKvSegShift;  // 1024
inline constexpr uint32_t kGlm5NextKvDefaultPagesPerSegment = 512;
inline constexpr uint32_t kGlm5NextKvDefaultMinSegments = 2;
inline constexpr uint32_t kGlm5NextKvMaxSegments = 256;
inline constexpr uint32_t kGlm5NextKvOverflowSeg = kGlm5NextKvMaxSegments;        // 256
inline constexpr uint32_t kGlm5NextKvTableSlots = kGlm5NextKvMaxSegments + 1u;    // 257

inline constexpr int kGlm5NextKvMaxMlaLayers = 32;
inline constexpr int kGlm5NextKvMaxMtpLayers = 4;

// Exact GLM-5.3-Flash (kGlm5NextFlash) compile-time constants (11 target MLA + 1 shared-index MTP).
inline constexpr uint64_t kGlm5NextFlashTargetMlaLayers = 11;
inline constexpr uint64_t kGlm5NextFlashMtpLayers = 1;
inline constexpr uint64_t kGlm5NextFlashKvRowBytes = 512 + 4;                     // 516 B/tok (FP8 latent + FP32 scale)
inline constexpr uint64_t kGlm5NextFlashIndexBytesPerTok = (128 * 2) / 4;         // 64 B/tok (BF16 kpool=4)
inline constexpr uint64_t kGlm5NextFlashTargetBytesPerTok =
    kGlm5NextFlashKvRowBytes + kGlm5NextFlashIndexBytesPerTok;                    // 580 B/tok
inline constexpr uint64_t kGlm5NextFlashBytesPerTok =
    kGlm5NextFlashTargetMlaLayers * kGlm5NextFlashTargetBytesPerTok +
    kGlm5NextFlashMtpLayers * kGlm5NextFlashKvRowBytes;                           // 6,896 B/tok
inline constexpr uint64_t kGlm5NextFlashPagePayloadBytes =
    kGlm5NextKvPageTokens * kGlm5NextFlashBytesPerTok;                            // 441,344 B/page
inline constexpr uint64_t kGlm5NextFlashDefaultSegmentPayloadBytes =
    uint64_t(kGlm5NextKvDefaultPagesPerSegment) * kGlm5NextFlashPagePayloadBytes; // 225,968,128 B (~215.50 MiB)

static_assert(kGlm5NextFlashBytesPerTok == 6896);
static_assert(kGlm5NextFlashPagePayloadBytes == 441344);
static_assert(kGlm5NextFlashDefaultSegmentPayloadBytes == 225968128ULL);

// A shifted MTP token can cross a page or segment boundary. Both payloads must use
// the same physical row. Flat callers already offset their pointers when necessary.
template <class Code, class Scale>
struct Glm5NextKvRow {
  Code* fp8;
  Scale* scale;
};

template <class Code, class Scale>
#if defined(__HIPCC__) || defined(__HIP__)
__host__ __device__ __forceinline__
#else
inline
#endif
Glm5NextKvRow<Code, Scale> Glm5NextResolveKvRow(
    Code* fp8, Scale* scales, uint8_t* const* fp8_segs, float* const* sc_segs,
    const int32_t* page_ids, int pos_shift, int tok, int rank) {
  if (!page_ids) return {fp8 + size_t(tok) * rank, scales + tok};
  const uint32_t pos = uint32_t(tok + pos_shift);
  const uint32_t pid = uint32_t(page_ids[pos >> kGlm5NextKvPageShift]);
  const uint32_t seg = pid >> kGlm5NextKvSegShift;
  const size_t row = ((pid & kGlm5NextKvSegMask) << kGlm5NextKvPageShift) | (pos & kGlm5NextKvPageMask);
  return {fp8_segs[seg] + row * rank, sc_segs[seg] + row};
}

// Device-visible fixed pointer table for chunked dynamic GPU segments (slot 256 is dedicated overflow).
// Stored at a fixed GPU address and updated in place on expand/shrink so hipGraph captures never invalidate.
struct Glm5NextKvSegTables {
  uint8_t* mla_fp8[kGlm5NextKvMaxMlaLayers][kGlm5NextKvTableSlots];
  float* mla_scale[kGlm5NextKvMaxMlaLayers][kGlm5NextKvTableSlots];
  uint16_t* mla_kpool[kGlm5NextKvMaxMlaLayers][kGlm5NextKvTableSlots];
  uint8_t* mtp_fp8[kGlm5NextKvMaxMtpLayers][kGlm5NextKvTableSlots];
  float* mtp_scale[kGlm5NextKvMaxMtpLayers][kGlm5NextKvTableSlots];
  uint16_t* mtp_kpool[kGlm5NextKvMaxMtpLayers][kGlm5NextKvTableSlots];
  int num_mla = 0;
  int num_mtp = 0;
  int kv_lora_rank = 0;
  int index_head_dim = 0;
  int index_kpool = 0;
  int blocks_per_page = 0;
  int share_mtp_idx = 1;
};

struct Glm5NextPagedKvGeometry {
  int num_mla = 0;
  int num_mtp = 0;
  int kv_lora_rank = 0;
  int index_head_dim = 0;
  int index_kpool = 0;
  int blocks_per_page = 0;
  bool share_mtp_idx = true;

  // Per-page packed payload sizes (used for flat SSD serialization and KvPagePool accounting).
  size_t mla_fp8_page_bytes = 0;     // 64 * kv_lora_rank
  size_t mla_scale_page_bytes = 0;   // 64 * 4
  size_t mla_kpool_page_bytes = 0;   // blocks_per_page * index_head_dim * 2
  size_t mla_layer_page_bytes = 0;   // fp8 + scale + kpool
  size_t mtp_layer_page_bytes = 0;   // fp8 + scale + (share_mtp_idx ? 0 : kpool)
  size_t page_payload_bytes = 0;     // num_mla * mla_layer_page_bytes + num_mtp * mtp_layer_page_bytes

  // Flat serialized offsets within one packed `page_payload_bytes` buffer:
  //   [0 .. num_mla) target MLA fp8
  //   [0 .. num_mla) target MLA scale
  //   [0 .. num_mla) target MLA kpool
  //   [0 .. num_mtp) MTP fp8
  //   [0 .. num_mtp) MTP scale
  //   [0 .. num_mtp) MTP kpool (only when !share_mtp_idx)
  size_t flat_mla_fp8_off = 0;
  size_t flat_mla_scale_off = 0;
  size_t flat_mla_kpool_off = 0;
  size_t flat_mtp_fp8_off = 0;
  size_t flat_mtp_scale_off = 0;
  size_t flat_mtp_kpool_off = 0;

  // O(1) fixed per-slot state (KDA conv + BF16 recurrent + MLA/unshared-MTP rolling idx_tail_k/gate + last_hidden).
  size_t fixed_slot_bytes = 0;
  size_t kda_checkpoint_bytes = 0;

  // Compute total 256-byte-aligned GPU allocation bytes for one segment holding `seg_pages` pages.
  size_t SegmentAllocBytes(size_t seg_pages) const {
    if (seg_pages == 0) return 0;
    size_t total = 0;
    auto add = [&](size_t b) { total = CheckedAddBytes(total, Align256(b)); };
    for (int i = 0; i < num_mla; ++i) {
      add(CheckedMulBytes(seg_pages, mla_fp8_page_bytes));
      add(CheckedMulBytes(seg_pages, mla_scale_page_bytes));
      add(CheckedMulBytes(seg_pages, mla_kpool_page_bytes));
    }
    for (int m = 0; m < num_mtp; ++m) {
      add(CheckedMulBytes(seg_pages, mla_fp8_page_bytes));
      add(CheckedMulBytes(seg_pages, mla_scale_page_bytes));
      if (!share_mtp_idx) add(CheckedMulBytes(seg_pages, mla_kpool_page_bytes));
    }
    return total;
  }

  // Exact partial tail bytes for an off-grid checkpoint at `rem` tokens (1..63) inside logical page `page_idx`.
  size_t PartialTailBytes(int page_idx, int rem, bool include_mtp) const {
    if (rem <= 0 || rem >= int(kGlm5NextKvPageTokens)) return 0;
    const size_t r = size_t(rem);
    const size_t blks = CeilDiv(r, size_t(index_kpool));
    const size_t mla_one = CheckedAddBytes(
        CheckedAddBytes(CheckedMulBytes(r, size_t(kv_lora_rank)), CheckedMulBytes(r, sizeof(float))),
        CheckedMul3(blks, size_t(index_head_dim), sizeof(uint16_t)));
    size_t total = CheckedMulBytes(size_t(num_mla), mla_one);
    if (include_mtp && num_mtp > 0) {
      // Shifted draft alignment: page 0 holds MTP rows [0..rem-2] at shifted slots [1..rem-1]
      // and kpool blocks [1..ceil((rem-1)/kpool)] (capped at blocks_per_page - 1);
      // page_idx >= 1 holds MTP rows at shifted slots [0..rem-1] and kpool blocks [0..min(bpp, 1+ceil((rem-1)/kpool))).
      const size_t mtp_rows = (page_idx == 0) ? (r > 0 ? r - 1u : 0u) : r;
      const size_t mtp_blks =
          share_mtp_idx
              ? 0u
              : (page_idx == 0
                     ? std::min(size_t(blocks_per_page > 0 ? blocks_per_page - 1 : 0),
                                CeilDiv(mtp_rows, size_t(index_kpool)))
                     : std::min(size_t(blocks_per_page),
                                size_t(1) + (r > 1u ? CeilDiv(r - 1u, size_t(index_kpool)) : 0u)));
      const size_t mtp_one = CheckedAddBytes(
          CheckedAddBytes(CheckedMulBytes(mtp_rows, size_t(kv_lora_rank)), CheckedMulBytes(mtp_rows, sizeof(float))),
          CheckedMul3(mtp_blks, size_t(index_head_dim), sizeof(uint16_t)));
      total = CheckedAddBytes(total, CheckedMulBytes(size_t(num_mtp), mtp_one));
    }
    return total;
  }
};

inline Glm5NextPagedKvGeometry ComputeGlm5NextPagedKvGeometry(const Glm5NextConfig& cfg) {
  const auto& g = cfg.geom;
  if (!g.IsValid()) throw std::invalid_argument("glm5next paged kv: invalid geometry");
  if (cfg.layer_types.size() != size_t(g.num_hidden_layers)) {
    throw std::invalid_argument("glm5next paged kv: layer_types length mismatch");
  }
  if (g.index_kpool <= 0 || (int(kGlm5NextKvPageTokens) % g.index_kpool) != 0) {
    throw std::invalid_argument("glm5next paged kv: index_kpool must divide 64");
  }
  const int n_mla = cfg.NumMlaLayers();
  const int n_mtp = g.num_nextn_predict_layers;
  if (n_mla > kGlm5NextKvMaxMlaLayers || n_mtp > kGlm5NextKvMaxMtpLayers) {
    throw std::invalid_argument("glm5next paged kv: MLA or MTP layer count exceeds segment table limit");
  }

  Glm5NextPagedKvGeometry out;
  out.num_mla = n_mla;
  out.num_mtp = n_mtp;
  out.kv_lora_rank = g.kv_lora_rank;
  out.index_head_dim = g.index_head_dim;
  out.index_kpool = g.index_kpool;
  out.blocks_per_page = int(kGlm5NextKvPageTokens) / g.index_kpool;
  out.share_mtp_idx = g.index_share_for_mtp_iteration && (n_mla > 0);

  out.mla_fp8_page_bytes = CheckedMulBytes(size_t(kGlm5NextKvPageTokens), size_t(g.kv_lora_rank));
  out.mla_scale_page_bytes = CheckedMulBytes(size_t(kGlm5NextKvPageTokens), sizeof(float));
  out.mla_kpool_page_bytes = CheckedMul3(size_t(out.blocks_per_page), size_t(g.index_head_dim), sizeof(uint16_t));
  out.mla_layer_page_bytes =
      CheckedAddBytes(CheckedAddBytes(out.mla_fp8_page_bytes, out.mla_scale_page_bytes), out.mla_kpool_page_bytes);
  out.mtp_layer_page_bytes = CheckedAddBytes(
      CheckedAddBytes(out.mla_fp8_page_bytes, out.mla_scale_page_bytes),
      out.share_mtp_idx ? size_t(0) : out.mla_kpool_page_bytes);

  size_t off = 0;
  out.flat_mla_fp8_off = off;
  off = CheckedAddBytes(off, CheckedMulBytes(size_t(n_mla), out.mla_fp8_page_bytes));
  out.flat_mla_scale_off = off;
  off = CheckedAddBytes(off, CheckedMulBytes(size_t(n_mla), out.mla_scale_page_bytes));
  out.flat_mla_kpool_off = off;
  off = CheckedAddBytes(off, CheckedMulBytes(size_t(n_mla), out.mla_kpool_page_bytes));
  out.flat_mtp_fp8_off = off;
  off = CheckedAddBytes(off, CheckedMulBytes(size_t(n_mtp), out.mla_fp8_page_bytes));
  out.flat_mtp_scale_off = off;
  off = CheckedAddBytes(off, CheckedMulBytes(size_t(n_mtp), out.mla_scale_page_bytes));
  out.flat_mtp_kpool_off = off;
  if (!out.share_mtp_idx) {
    off = CheckedAddBytes(off, CheckedMulBytes(size_t(n_mtp), out.mla_kpool_page_bytes));
  }
  out.page_payload_bytes = off;

  // O(1) fixed per-slot state (matches ComputeGlm5NextDeviceStateAllocBytes without KV/kpool slabs).
  const size_t conv_bytes = CheckedMul3(size_t(std::max(0, g.kda_short_conv_kernel - 1)),
                                        CheckedMulBytes(3u, size_t(g.KdaProjWidth())), sizeof(float));
  const size_t kda_s_bytes = CheckedMul4(size_t(g.kda_num_heads), size_t(g.kda_head_dim), size_t(g.kda_head_dim),
                                         sizeof(uint16_t));
  const size_t tail_f32_bytes = CheckedMul3(size_t(g.index_kpool), size_t(g.index_head_dim), sizeof(float));
  const size_t hidden_bytes = CheckedMulBytes(size_t(g.hidden_size), sizeof(float));

  size_t fixed = 0;
  auto bump = [&](size_t b) { fixed = CheckedAddBytes(fixed, Align256(b)); };
  for (size_t l = 0; l < size_t(g.num_hidden_layers); ++l) {
    if (cfg.layer_types[l] == LayerKind::kLinearKda) {
      bump(conv_bytes);
      bump(kda_s_bytes);
    } else {
      bump(tail_f32_bytes);
      bump(tail_f32_bytes);
    }
  }
  if (!out.share_mtp_idx) {
    for (int m = 0; m < n_mtp; ++m) {
      bump(tail_f32_bytes);
      bump(tail_f32_bytes);
    }
  }
  bump(hidden_bytes);
  out.fixed_slot_bytes = fixed;

  // Exact unpadded checkpoint payload for KDA conv + KDA BF16 recurrent + rolling tails + last_hidden.
  const size_t n_kda = size_t(cfg.NumKdaLayers());
  const size_t n_idx = size_t(n_mla) + (out.share_mtp_idx ? size_t(0) : size_t(n_mtp));
  out.kda_checkpoint_bytes = CheckedAddBytes(
      CheckedAddBytes(CheckedMulBytes(n_kda, CheckedAddBytes(conv_bytes, kda_s_bytes)),
                      CheckedMulBytes(n_idx, CheckedMulBytes(2u, tail_f32_bytes))),
      hidden_bytes);
  return out;
}

// Translates a dense KvPagePool page ID into the kernel bitshift-addressed ID `(seg << 10) | local`.
inline constexpr int32_t EncodeGlm5NextGpuPageId(int32_t pool_pid, uint32_t pages_per_segment) noexcept {
  if (pool_pid < 0) return -1;
  if (pages_per_segment == kGlm5NextKvMaxPagesPerSeg) return pool_pid;
  const uint32_t seg = uint32_t(pool_pid) / pages_per_segment;
  const uint32_t local = uint32_t(pool_pid) % pages_per_segment;
  return int32_t((seg << kGlm5NextKvSegShift) | local);
}

inline constexpr int32_t Glm5NextOverflowGpuPageId(int slot_index) noexcept {
  return int32_t((kGlm5NextKvOverflowSeg << kGlm5NextKvSegShift) | uint32_t(slot_index));
}

// The initial device table contains only this slot's overflow ID. Compare dense
// IDs before encoding so an unchanged commit needs neither division nor an upload.
struct Glm5NextPageSync {
  std::vector<int32_t> synced;
  bool valid = true;

  template <class Upload>
  void Bind(std::span<int32_t> host, std::span<const int32_t> pages, uint32_t pages_per_segment,
            int32_t overflow, Upload upload) {
    pages = pages.first(std::min(host.size(), pages.size()));
    size_t first = 0, end = host.size();
    if (valid) {
      const size_t common = std::min(synced.size(), pages.size());
      while (first < common && synced[first] == pages[first]) ++first;
      end = std::max(synced.size(), pages.size());
      if (first == end) return;
      // A CoW or compaction remap can replace an interior page without changing the length.
      if (synced.size() == pages.size()) {
        while (end > first && synced[end - 1] == pages[end - 1]) --end;
      }
    }
    for (size_t i = first; i < end; ++i) {
      host[i] = i < pages.size() ? EncodeGlm5NextGpuPageId(pages[i], pages_per_segment) : overflow;
    }
    // Retry the full table if the upload fails, even when the next request restores old IDs.
    valid = false;
    synced.assign(pages.begin(), pages.end());
    upload(first, end - first);
    valid = true;
  }
};

// Returns true iff `v` is a power of two in [1, kGlm5NextKvMaxPagesPerSeg].
inline constexpr bool IsValidGlm5NextPagesPerSegment(uint32_t v) noexcept {
  return v >= 1u && v <= kGlm5NextKvMaxPagesPerSeg && ((v & (v - 1u)) == 0u);
}

// Resolves a logical kpool block index `blk` with optional shift `blk_shift` (0 for target MLA,
// 1 for unshared MTP) into `(logical_page_idx, blk_in_page)` so shared immutable Page 0 is never mutated.
struct Glm5NextKpoolPageLoc {
  int page_idx = 0;
  int blk_in_page = 0;
};

inline constexpr Glm5NextKpoolPageLoc ResolveGlm5NextKpoolPageLoc(int blk, int blocks_per_page,
                                                                  int blk_shift) noexcept {
  if (blocks_per_page <= 0) return {0, 0};
  const int sb = blk + blk_shift;
  if (sb < 0) return {0, 0};
  return {sb / blocks_per_page, sb % blocks_per_page};
}

}  // namespace crucible::glm5next
