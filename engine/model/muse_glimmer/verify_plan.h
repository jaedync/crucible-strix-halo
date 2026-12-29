// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "geometry.h"

#include <algorithm>
#include <cstddef>

namespace crucible::muse_glimmer {

// Count matching drafts only. The anchor and bonus token carry no evidence
// about how far the drafter predicted the target's continuation.
struct MuseDraftHistory {
  int prefix[4]{};
  int samples = 0;
  int narrow_steps = 0;

  void Observe(int accepted, bool narrow) noexcept {
    prefix[3] = prefix[2];
    prefix[2] = prefix[1];
    prefix[1] = prefix[0];
    prefix[0] = accepted;
    samples = std::min(samples + 1, 4);
    narrow_steps = narrow ? narrow_steps + 1 : 0;
  }
};

// One table per active batch size. Measure the entire pass, including the
// fixed-cost draft block, once at the actual padded verification width.
struct MuseDraftCosts {
  double seconds[kMaxSpecDrafts + 1]{};

  void Observe(int cap, double elapsed) noexcept {
    double& cost = seconds[cap];
    cost = cost == 0 ? elapsed : cost + (elapsed - cost) / 4;
  }
};

// Linear verification pads every slot to the widest proposal. Estimate
// committed tokens for each shared cap on the same recent anchors.
struct MuseDraftWidth {
  int slots = 0;
  int wide = 0;
  int tokens = 0, tokens7 = 0, tokens3 = 0;
  int sustained = 0;
  bool probe = false;

  void Include(const MuseDraftHistory& h, int limit) noexcept {
    ++slots;
    wide = std::max(wide, limit);
    probe |= h.samples < 4 || h.narrow_steps >= 8;
    for (int n : h.prefix) {
      tokens += 1 + n;
      tokens7 += 1 + std::min(n, 7);
      tokens3 += 1 + std::min(n, 3);
    }
    sustained += std::min(h.prefix[0], h.prefix[1]);
  }

  int Cap(const MuseDraftCosts& costs) const noexcept {
    if (!slots) return kMaxSpecDrafts;
    if (probe || !costs.seconds[wide]) return wide;

    // Try an unmeasured width once. Favor wide within 5% to tolerate timer
    // noise and the unknown continuation after a fully accepted short draft.
    int best = wide;
    double rate = 1.05 * tokens / costs.seconds[wide];
    for (int k : {7, 3}) {
      if (k >= wide || sustained >= k * slots) continue;
      if (!costs.seconds[k]) return k;
      const double candidate = (k == 7 ? tokens7 : tokens3) / costs.seconds[k];
      if (candidate > rate) {
        rate = candidate;
        best = k;
      }
    }
    return best;
  }
};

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
