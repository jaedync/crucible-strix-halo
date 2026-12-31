// The top-k passes emit ascending block IDs, including ties and chunk merges.
// Merge those runs instead of allocating a mask byte for every possible block.
#pragma once
#include "qsa_union_lds.h"

#ifdef __HIPCC__
#define QSA_MERGE_HD __host__ __device__ __forceinline__
#else
#define QSA_MERGE_HD inline
#endif

namespace crucible::prefill {
template<int Rows, int Selected>
struct QsaUnionMerge {
  static_assert(Rows == 4 || Rows == 8);
  static constexpr int threads = Rows * 32;
  static constexpr int pitch = Selected + 2;
  static constexpr int capacity = pitch * Rows;
  static constexpr unsigned empty = ~0u;
  unsigned sorted[capacity], scratch[capacity], base[16];

  // Block IDs occupy the high bits until emission. The tail is strictly
  // after all complete blocks. Missing rows and unused slots sort last.
  QSA_MERGE_HD void Load(int t, int pos0, int rows, const int* counts, const int* sel) {
    unsigned* input = Rows == 4 ? sorted : scratch;
    const int r = t / 32;
    const int n = r < rows ? counts[r] : 0;
    const int complete = (pos0 + r + 1) / 4;
    const int size = n < 0 ? complete : n;
    const bool tail = r < rows && (pos0 + r + 1) % 4 != 0;
    for (int i = t % 32; i < pitch; i += 32) {
      unsigned key = empty;
      if (i < size || (i == size && tail)) {
        const unsigned b = i == size ? complete : (n < 0 ? i : sel[r * Selected + i]);
        key = (b << 8) | (1u << r);
      }
      input[r * pitch + i] = key;
    }
  }

  // Merge path: partition the output diagonal, not the ID range. Each lane
  // merges 16 or 17 items even if all rows select the same 512 blocks.
  QSA_MERGE_HD void MergePairs(int t, int width) {
    const int n = width * pitch, pair_threads = 64 * width;
    const int offset = (t / pair_threads) * 2 * n, lane = t % pair_threads;
    const int begin = lane * pitch / 32, end = (lane + 1) * pitch / 32;
    // The penultimate pass writes scratch. The last pass always writes sorted.
    const bool penultimate = width == Rows / 4;
    const unsigned* a = (penultimate ? sorted : scratch) + offset;
    const unsigned* b = a + n;
    unsigned* out = (penultimate ? scratch : sorted) + offset;
    int lo = begin > n ? begin - n : 0, hi = begin < n ? begin : n;
    while (lo < hi) {
      const int mid = (lo + hi) / 2;
      if (a[mid] <= b[begin - mid - 1]) lo = mid + 1;
      else hi = mid;
    }
    int i = lo, j = begin - lo;
    for (int p = begin; p < end; ++p)
      out[p] = j == n || (i < n && a[i] <= b[j]) ? a[i++] : b[j++];
  }

  // Only the first lane position of a run emits. Look across lane boundaries
  // to preserve every row bit, including bit 7 of the eight-row builder.
  QSA_MERGE_HD unsigned Entry(int i) const {
    const unsigned key = sorted[i], block = key >> 8;
    if (key == empty || (i && (sorted[i - 1] >> 8) == block)) return 0;
    unsigned mask = key & 255u;
    for (++i; i < capacity && (sorted[i] >> 8) == block; ++i) mask |= sorted[i] & 255u;
    return block | (mask << 24);
  }

  // Cache each Entry(i) once in dead scratch[], then reuse dead sorted[] for bucket offsets.
  QSA_MERGE_HD void CacheEntries(int t) {
    for (int i = t * pitch / 32; i < (t + 1) * pitch / 32; ++i) scratch[i] = Entry(i);
  }
  // One padding word per nonempty bucket places the 15 simultaneous scans in distinct LDS banks.
  static_assert(15 * (threads + 1) <= capacity);
  QSA_MERGE_HD unsigned& Offset(int bucket, int t) {
    return sorted[(bucket - 1) * (threads + 1) + t];
  }
  QSA_MERGE_HD static int Bucket(unsigned entry) {
    const unsigned char mask = entry >> 24;
    return Rows == 4 ? mask : QsaUnion8TileMaskOf(mask);
  }
  QSA_MERGE_HD void Count(int t) {
    for (int m = 1; m < 16; ++m) Offset(m, t) = 0;
    for (int i = t * pitch / 32; i < (t + 1) * pitch / 32; ++i) {
      const unsigned e = scratch[i];
      if (e) ++Offset(Bucket(e), t);
    }
  }
  QSA_MERGE_HD void Scan(int m) {
    unsigned sum = 0;
    for (int t = 0; t < threads; ++t) {
      const unsigned n = Offset(m, t);
      Offset(m, t) = sum;
      sum += n;
    }
    base[m] = sum;
  }
  QSA_MERGE_HD int Bases() {
    unsigned sum = 0;
    for (int m = 15; m > 0; --m) {
      const unsigned n = base[m];
      base[m] = sum;
      sum += n;
    }
    return int(sum);
  }
  QSA_MERGE_HD void Emit(int t, int* list) {
    for (int i = t * pitch / 32; i < (t + 1) * pitch / 32; ++i) {
      const unsigned e = scratch[i];
      if (e) {
        const int m = Bucket(e);
        list[base[m] + Offset(m, t)++] = int(e);
      }
    }
  }
};
}  // namespace crucible::prefill
#undef QSA_MERGE_HD
