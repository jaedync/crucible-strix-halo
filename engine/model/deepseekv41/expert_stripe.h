// Each column keeps its original sequence of eight-tile packets. A short last
// group uses its actual width, so the device allocation has no padding.
#pragma once

#include <cstddef>

#if defined(__HIPCC__) || defined(__HIP__)
#define DSV41_COLUMN_HD __host__ __device__
#else
#define DSV41_COLUMN_HD
#endif

namespace crucible::deepseekv41 {

struct Dsv41ExpertColumn {
  static constexpr int kBlocks = 32;
  static constexpr int kTiles = 8;
  static constexpr bool Supports(int k) { return k == 1 || k == 15 || k == 2; }

  size_t base;
  int stride;
  int column_step;

  DSV41_COLUMN_HD constexpr Dsv41ExpertColumn(int b, int tiles, int blocks, bool striped)
      : base(size_t(b) * tiles), stride(1), column_step(tiles) {
    if (striped) {
      const int group = b / kBlocks * kBlocks;
      base = size_t(group) * tiles + (b - group) * kTiles;
      stride = blocks - group < kBlocks ? blocks - group : kBlocks;
      column_step = kTiles;
    }
  }

  DSV41_COLUMN_HD constexpr int Offset(int a) const {
    return a / kTiles * stride * kTiles + a % kTiles;
  }

  // Bound the descriptor at the last logical tile. The prefill loop reads
  // one packet ahead and relies on a zero result outside the descriptor.
  DSV41_COLUMN_HD constexpr int Extent(int tiles) const { return Offset(tiles - 1) + 1; }
};

}  // namespace crucible::deepseekv41
#undef DSV41_COLUMN_HD
