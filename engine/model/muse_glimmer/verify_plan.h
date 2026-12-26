// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "geometry.h"

#include <cstddef>

namespace crucible::muse_glimmer {

// Two workgroups consume whole ranges of physical FrontTile splits. Reserve
// the full packed layout, as for smaller verify passes, even when a pair
// combines four or six physical splits. Zero selects the non-split WMMA.
inline constexpr int MuseVerifySplitCount(int rows, int blocks, int front_s,
                                          size_t partial_floats, size_t counters) noexcept {
  if (rows <= 32 || rows > 64 || blocks <= 0 || blocks > 68 || front_s < 2 || front_s % 2) return 0;
  const size_t needed = size_t(front_s) * rows * blocks * 128u;
  return counters >= size_t(blocks) && partial_floats >= needed ? 2 : 0;
}

inline constexpr bool UseMuseSpecGqa4(const MuseGlimmerGeometry& g, int slots, int rows_per_slot,
                                      bool exact) noexcept {
  if (exact || g.head_dim != 128 || slots < 4 || rows_per_slot < 2 || rows_per_slot > 32) return false;
  if (g.kv_heads <= 0 || g.q_heads % 4 || g.q_heads % g.kv_heads || (g.q_heads / g.kv_heads) % 4) return false;
  // Retain at least one workgroup per CU on the 8060S.
  const int q_tiles = (rows_per_slot + 15) / 16;
  return slots * (g.q_heads / 4) * q_tiles >= 40;
}

}  // namespace crucible::muse_glimmer
