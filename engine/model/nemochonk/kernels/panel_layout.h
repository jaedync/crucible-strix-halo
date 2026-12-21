// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace crucible::nemochonk::kernels::g64 {
// Only transposed BF16 scratch has padding. Even a 256-row product
// needs just one final 128-row panel: its other descriptor can be empty.
inline constexpr int PanelRows(int rows) { return (rows + 127) / 128 * 128; }

struct ProductCoord { int cx, ry; };

// Keep weight reuse across complete 512-row strips. The last strip
// can have one, two or three row tiles, so enumerate it in row order.
template<int Rows, bool Partial>
#ifdef __HIPCC__
__host__ __device__ __attribute__((always_inline))
#endif
inline constexpr ProductCoord ProductTile(unsigned block, int columns, int rows) {
  static_assert(Rows == 128 || Rows == 256);
  constexpr int group = 512 / Rows;
  // Count a strip with a masked final tile as complete if all its
  // blocks launch. In particular 448, 511 and 512 use the same order.
  if constexpr (Partial) {
    const int full_strips = (rows + Rows - 1) / 512;
    if (int(block) >= full_strips * group * columns)
      return {int(block) % columns, int(block) / columns};
  }
  const int tile = block / group;
  return {tile % columns, int(tile / columns * group + block % group)};
}
}  // namespace crucible::nemochonk::kernels::g64
