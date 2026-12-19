// Leaf page-table addressing for the DeepSeek-V4.1 unified paged KV pool, shared by host code and HIP kernels.
// A compressed row j of a source with ratio r lives in logical page j >> rows_shift (rows_shift =
// log2(64 / r)). A GPU page ID packs (segment << 13) | local page. Each segment stores, per source and kind,
// its pages back to back, so row j sits at seg[pid >> 13] + (((pid & 8191) << rows_shift) | (j & mask)) * stride.
#pragma once
#include <cstddef>
#include <cstdint>

namespace crucible::deepseekv41 {

#if defined(__HIPCC__)
#define DSV41_PG_INLINE __host__ __device__ __forceinline__
#else
#define DSV41_PG_INLINE inline
#endif

inline constexpr uint32_t kDsv41PgSegShift = 13;
inline constexpr uint32_t kDsv41PgLocalMask = (1u << kDsv41PgSegShift) - 1u;

// Null page_ids selects the flat contiguous layout.
struct Dsv41KvPaging {
  const int32_t* page_ids = nullptr;
  uint8_t* const* seg = nullptr;  // 257 segment base pointers for one source and one kind
  int rows_shift = 0;

  DSV41_PG_INLINE bool Paged() const noexcept { return page_ids != nullptr; }
};

DSV41_PG_INLINE size_t Dsv41PagedSlot(int32_t pid, int row, int rows_shift) noexcept {
  const uint32_t local = uint32_t(pid) & kDsv41PgLocalMask;
  return size_t((local << rows_shift) | (uint32_t(row) & ((1u << rows_shift) - 1u)));
}

DSV41_PG_INLINE uint8_t* Dsv41RowPtr(uint8_t* flat, const Dsv41KvPaging& pg, int row, size_t stride) noexcept {
  if (!pg.page_ids) return flat + size_t(row) * stride;
  const int32_t pid = pg.page_ids[row >> pg.rows_shift];
  return pg.seg[uint32_t(pid) >> kDsv41PgSegShift] + Dsv41PagedSlot(pid, row, pg.rows_shift) * stride;
}

#undef DSV41_PG_INLINE
}  // namespace crucible::deepseekv41
