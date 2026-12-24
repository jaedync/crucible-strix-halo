// Paired QSA cache addressing for decode and per-row prefill.
#pragma once
#include "../gfx1151/limits.h"
#include "cache_storage.h"

#if defined(__HIPCC__) || defined(__HIP__)
#define QSA_KV_HD __host__ __device__
#else
#define QSA_KV_HD
#endif

namespace crucible {
// The selected indices, dense tiles and incomplete final block all start at multiples of four.
// Therefore none of the four rows can cross a 64-token page boundary.
QSA_KV_HD inline int QsaKvBlockPosition(const int* sel, int r, int index, int ns, int nb) {
  if (ns < 0) return index;
  return index < ns * 4 ? sel[r * kSelBlocks + index / 4] * 4 : nb * 4 + index - ns * 4;
}

// Head pointers at the first row. Deltas must stay within the same logical page.
template<int Layout>
struct alignas(16) QsaKvPair {
  static_assert(Layout == kQsaKvLayoutFp16 || Layout == kQsaKvLayoutQ8 || Layout == kQsaKvLayoutQ8Q4_1);
  static constexpr size_t kHeadBytes = Layout == kQsaKvLayoutFp16 ? kHeadDim * sizeof(uint16_t) : kQsaQ8HeadBytes;
  static constexpr size_t vHeadBytes = Layout == kQsaKvLayoutQ8Q4_1 ? kQsaQ4_1HeadBytes : kHeadBytes;
  const uint8_t *k, *v;
  QSA_KV_HD const uint8_t* K(int delta) const { return k + size_t(delta) * (kKvHeads * kHeadBytes); }
  QSA_KV_HD const uint8_t* V(int delta) const { return v + size_t(delta) * (kKvHeads * vHeadBytes); }
};

template<int Layout, class Cache>
QSA_KV_HD inline QsaKvPair<Layout> QsaResolveKv(const Cache& c, int pos, int group) {
  using Pair = QsaKvPair<Layout>;
  const uint8_t *k, *v;
  size_t row;
  if (c.page_ids) {
    const uint32_t pid = static_cast<uint32_t>(c.page_ids[pos >> 6]);
    const uint32_t seg = pid >> kQsaSegShift;
    k = c.paged_segs->k[seg];
    v = c.paged_segs->v[seg];
    row = size_t(pid & kQsaSegMask) * 64 + size_t(pos & 63);
  } else {
    k = reinterpret_cast<const uint8_t*>(c.k);
    v = reinterpret_cast<const uint8_t*>(c.v);
    row = size_t(pos);
  }
  const size_t head = row * kKvHeads + group;
  return {k + head * Pair::kHeadBytes, v + head * Pair::vHeadBytes};
}
}  // namespace crucible
#undef QSA_KV_HD
