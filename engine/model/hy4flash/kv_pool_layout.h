// The pool uses dense CPU page IDs. Device page IDs reserve ten local bits
// even for smaller segments, so replay needs no division by the segment size.
#pragma once

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <stdexcept>

#include "device_layout.h"

namespace crucible::hy4flash {

inline constexpr int kHy4FlashKvMaxSources = kSparseLayers;
inline constexpr uint32_t kHy4FlashKvPageShift = 6, kHy4FlashKvIndexShift = 4;
inline constexpr uint32_t kHy4FlashKvPageTokens = 1u << kHy4FlashKvPageShift;
inline constexpr uint32_t kHy4FlashKvPageMask = kHy4FlashKvPageTokens - 1;
inline constexpr uint32_t kHy4FlashKvSegShift = 10;
inline constexpr uint32_t kHy4FlashKvMaxPagesPerSeg = 1u << kHy4FlashKvSegShift;
inline constexpr uint32_t kHy4FlashKvSegMask = kHy4FlashKvMaxPagesPerSeg - 1;
inline constexpr uint32_t kHy4FlashKvDefaultPagesPerSegment = 256;
inline constexpr uint32_t kHy4FlashKvMaxSegments = 256;
inline constexpr uint32_t kHy4FlashKvOverflowSeg = kHy4FlashKvMaxSegments;
inline constexpr uint32_t kHy4FlashKvTableSlots = kHy4FlashKvMaxSegments + 1;
static_assert(kHy4FlashKvPageTokens / kIdxGroup == 1u << kHy4FlashKvIndexShift);

struct Hy4FlashKvSegTables {
  uint8_t* kv[kHy4FlashKvMaxSources][kHy4FlashKvTableSlots];
  uint8_t* index[kHy4FlashKvMaxSources][kHy4FlashKvTableSlots];
};

constexpr bool IsValidHy4FlashPagesPerSegment(uint32_t pages) {
  return std::has_single_bit(pages) && pages <= kHy4FlashKvMaxPagesPerSeg;
}

constexpr int32_t EncodeHy4FlashGpuPageId(int32_t pool_pid, uint32_t pages_per_segment) {
  if (pool_pid < 0 || !IsValidHy4FlashPagesPerSegment(pages_per_segment)) return -1;
  const auto seg = uint32_t(pool_pid) >> std::countr_zero(pages_per_segment);
  if (seg >= kHy4FlashKvMaxSegments) return -1;
  return int32_t((seg << kHy4FlashKvSegShift) | (uint32_t(pool_pid) & (pages_per_segment - 1)));
}

constexpr int32_t Hy4FlashOverflowGpuPageId(int slot) {
  if (slot < 0 || slot >= kMaxBatchSlots) return -1;
  return int32_t((kHy4FlashKvOverflowSeg << kHy4FlashKvSegShift) | uint32_t(slot));
}

#if defined(__HIP__)
#define HY4FLASH_KV_HD __host__ __device__
#else
#define HY4FLASH_KV_HD
#endif

HY4FLASH_KV_HD constexpr uint32_t Hy4FlashGpuSegment(uint32_t id) { return id >> kHy4FlashKvSegShift; }
HY4FLASH_KV_HD constexpr uint32_t Hy4FlashLocalPage(uint32_t id) { return id & kHy4FlashKvSegMask; }

struct Hy4FlashPagedRowLoc { int page_idx, row_in_page; };
HY4FLASH_KV_HD constexpr Hy4FlashPagedRowLoc ResolveHy4FlashPagedRow(int row, int shift) {
  if (row < 0 || (shift != kHy4FlashKvPageShift && shift != kHy4FlashKvIndexShift)) return {-1, -1};
  return {row >> shift, row & ((1 << shift) - 1)};
}

constexpr size_t Hy4Align256(size_t n) { return (n + 255) & ~size_t{255}; }

// Each compact KV row holds 512 latent bytes, 16 group scales, then 64 FP16 rotary values.
// In each compact index page the 16 keys precede all 16 sets of four scales.
struct Hy4FlashKvPaging {
  static constexpr int kv_rows_shift = kHy4FlashKvPageShift;
  static constexpr int idx_rows_shift = kHy4FlashKvIndexShift;
  Hy4KvTier tier = Hy4KvTier::kBf16;
  bool compact_index = false;
  uint32_t kv_row_bytes = sizeof(Hy4KvRow), index_row_bytes = kIdxDim * sizeof(float);

  HY4FLASH_KV_HD constexpr size_t KvPageBytes() const { return kv_row_bytes << kv_rows_shift; }
  HY4FLASH_KV_HD constexpr size_t IndexPageBytes() const { return index_row_bytes << idx_rows_shift; }
  HY4FLASH_KV_HD constexpr size_t KvOffset(uint32_t local_page, uint32_t row) const {
    return ((local_page << kv_rows_shift) + row) * kv_row_bytes;
  }
  HY4FLASH_KV_HD constexpr size_t IndexKeyOffset(uint32_t local_page, uint32_t row) const {
    return local_page * IndexPageBytes() + row * (compact_index ? kIdxDim : index_row_bytes);
  }
  // Only compact pages have scales.
  HY4FLASH_KV_HD constexpr size_t IndexScaleOffset(uint32_t local_page, uint32_t row) const {
    return local_page * IndexPageBytes() + (kIdxDim << idx_rows_shift) + row * (kIdxDim / 32);
  }
};
#undef HY4FLASH_KV_HD

// Serialized pages interleave KV and index by source. A GPU segment instead
// stores all pages of each plane contiguously, aligned once per plane.
struct Hy4FlashPagedKvGeometry : Hy4FlashKvPaging {
  static constexpr int num_sources = kSparseLayers;
  static constexpr auto layer_id = kSparseLayerIds;
  std::array<size_t, num_sources> flat_kv_off{}, flat_index_off{};
  size_t page_payload_bytes = 0;
  static constexpr size_t checkpoint_bytes = kSwaRingBytes + kGroupTailBytes + sizeof(Hy4EngramHistory);

  constexpr size_t SegmentAllocBytes(size_t pages) const {
    if (pages > kHy4FlashKvMaxPagesPerSeg) throw std::invalid_argument("Hy4.1: segment exceeds page ID range");
    return num_sources * (Hy4Align256(pages * KvPageBytes()) + Hy4Align256(pages * IndexPageBytes()));
  }
  constexpr size_t SegmentKvOffset(int source, size_t pages) const {
    if (source < 0 || source >= num_sources) throw std::out_of_range("Hy4.1: KV source");
    return source * (SegmentAllocBytes(pages) / num_sources);
  }
  constexpr size_t SegmentIndexOffset(int source, size_t pages) const {
    return SegmentKvOffset(source, pages) + Hy4Align256(pages * KvPageBytes());
  }
  constexpr size_t PartialTailBytes(int rem) const {
    if (rem <= 0 || rem >= int(kHy4FlashKvPageTokens)) return 0;
    return num_sources * (size_t(rem) * kv_row_bytes + size_t(rem / kIdxGroup) * index_row_bytes);
  }
};

constexpr bool Hy4ValidTier(Hy4KvTier tier) {
  return tier == Hy4KvTier::kBf16 || tier == Hy4KvTier::kFp8Latent || tier == Hy4KvTier::kQ8Latent;
}

constexpr Hy4FlashPagedKvGeometry ComputeHy4FlashPagedKvGeometry(
    Hy4KvTier tier = Hy4KvTier::kBf16, std::optional<bool> compact_index = {}) {
  if (!Hy4ValidTier(tier)) throw std::invalid_argument("Hy4.1: invalid KV tier");
  Hy4FlashPagedKvGeometry g;
  g.tier = tier;
  g.compact_index = compact_index.value_or(tier != Hy4KvTier::kBf16);
  if (tier != Hy4KvTier::kBf16) g.kv_row_bytes = kKvLora + kKvLora / 32 + kRope * sizeof(uint16_t);
  if (g.compact_index) g.index_row_bytes = kIdxDim + kIdxDim / 32;
  for (int s = 0; s < g.num_sources; ++s) {
    g.flat_kv_off[s] = g.page_payload_bytes;
    g.flat_index_off[s] = g.flat_kv_off[s] + g.KvPageBytes();
    g.page_payload_bytes = g.flat_index_off[s] + g.IndexPageBytes();
  }
  return g;
}

static_assert(ComputeHy4FlashPagedKvGeometry().page_payload_bytes == 983040);
static_assert(ComputeHy4FlashPagedKvGeometry(Hy4KvTier::kFp8Latent).page_payload_bytes == 529152);

}  // namespace crucible::hy4flash
