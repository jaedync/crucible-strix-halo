// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "geometry.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <span>

namespace crucible::muse_glimmer {

// Count matching drafts only. The anchor and bonus token carry no evidence
// about how far the drafter predicted the target's continuation.
struct MuseDraftHistory {
  int prefix[4]{};
  int samples = 0;
  static constexpr int kProbeAfter = 8;
  int narrow_steps = 0;
  int last_narrow_cap = 0;

  bool ProbeDue() const noexcept { return samples < 4 || narrow_steps >= kProbeAfter; }

  void Observe(int accepted, int narrow_cap) noexcept {
    // If a wide probe exceeds the old cap, refill the window at full width.
    // A shorter pass could not have exposed that continuation.
    if (!narrow_cap && last_narrow_cap && accepted > last_narrow_cap) samples = 0;
    last_narrow_cap = narrow_cap;
    prefix[3] = prefix[2];
    prefix[2] = prefix[1];
    prefix[1] = prefix[0];
    prefix[0] = accepted;
    samples = std::min(samples + 1, 4);
    narrow_steps = narrow_cap ? std::min(narrow_steps + 1, kProbeAfter) : 0;
  }
};

// One table per active batch size. Measure the entire pass, including the
// fixed-cost draft block, once at the actual padded verification width.
struct MuseDraftCosts {
  double seconds[kMaxSpecDrafts + 1]{};
  int age[kMaxSpecDrafts + 1]{};

  void Observe(int cap, double elapsed) noexcept {
    if (cap < 0 || cap > kMaxSpecDrafts || !(elapsed > 0.0) || !std::isfinite(elapsed)) return;
    // Re-measure idle candidates after a context shift. Wide already gets
    // a periodic probe from each request's history.
    age[cap] = 0;
    for (int k : {7, 3}) {
      if (k != cap && seconds[k] && ++age[k] >= 64) seconds[k] = 0;
    }
    double& cost = seconds[cap];
    cost = cost == 0 ? elapsed : cost + (elapsed - cost) / 4;
  }
};

// Linear verification pads every slot to the widest proposal. Estimate
// committed tokens for each shared cap on the same recent anchors.
struct MuseDraftWidth {
  int wide = 0;
  int tokens = 0, tokens7 = 0, tokens3 = 0;
  int sustained = kMaxSpecDrafts;
  bool probe = false;

  void Include(const MuseDraftHistory& h, int limit) noexcept {
    limit = std::clamp(limit, 1, kMaxSpecDrafts);
    wide = std::max(wide, limit);
    probe |= h.ProbeDue();
    for (int n : h.prefix) {
      tokens += 1 + n;
      tokens7 += 1 + std::min(n, 7);
      tokens3 += 1 + std::min(n, 3);
    }
    // A slot already at its own limit cannot benefit from a wider cap.
    const int recent = std::min(h.prefix[0], h.prefix[1]);
    if (recent < limit) sustained = std::min(sustained, recent);
  }

  int Cap(const MuseDraftCosts& costs) const noexcept {
    if (wide == 0) return kMaxSpecDrafts;
    if (probe || !costs.seconds[wide]) return wide;

    // Try an unmeasured width. Favor wide within 10% to tolerate timer
    // noise and the unknown continuation after a fully accepted short draft.
    int best = wide;
    double rate = 1.10 * tokens / costs.seconds[wide];
    for (int k : {7, 3}) {
      if (k >= wide || sustained >= k) continue;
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

// Learn conditional matches per request. A mismatch censors all subsequent drafts.
struct MuseDraftCalibration {
  struct Bin { int hits = 0, trials = 0; };
  Bin bins[4]{};

  static int Bucket(float q) noexcept { return q >= .75f ? 3 : q >= .5f ? 2 : q >= .25f ? 1 : 0; }

  double Predict(float q) const noexcept {
    const auto& bin = bins[Bucket(q)];
    // Start with eight pseudo-observations, shrinking extreme selector scores.
    return (bin.hits + 1 + 6 * q) / (bin.trials + 8);
  }

  void Observe(std::span<const float> confidence, int accepted) noexcept {
    for (int i = 0; i < int(confidence.size()) && i <= accepted; ++i) {
      auto& bin = bins[Bucket(confidence[i])];
      ++bin.trials;
      bin.hits += i < accepted;
    }
  }
};

struct MusePackedPlan {
  using Widths = std::array<int, kMaxSlotBatch>;
  double prefix[kMaxSlotBatch][kMaxSpecDrafts + 1]{};

  void Include(int b, const MuseDraftCalibration& history, std::span<const float> confidence) {
    double p = 1;
    for (size_t i = 0; i < confidence.size(); ++i) {
      // An invalid selector score ends only this lane's eligible prefix.
      if (!(confidence[i] >= 0 && confidence[i] <= 1)) break;
      p *= history.Predict(confidence[i]);
      prefix[b][i] = p;
    }
  }

  Widths Choose(int batch) const {
    // Strix Halo EXL3 cycle prior in ms. C4 measured ~116/141/198 at 16/32/64 rows.
    // One correction per lane is guaranteed, even at zero draft width.
    auto cost = [batch](int rows) { return 70 + 5 * batch + 26 * ((rows + 15) / 16); };
    Widths widths{}, best{};
    double expected = batch, rate = expected / cost(batch);
    // Prefix probabilities decrease within a lane. Taking the largest next
    // marginal therefore maximizes expected output at every total row count.
    for (int rows = batch + 1;; ++rows) {
      int lane = 0;
      for (int b = 1; b < batch; ++b) {
        if (prefix[b][widths[b]] > prefix[lane][widths[lane]]) lane = b;
      }
      const double gain = prefix[lane][widths[lane]];
      if (!(gain > 0)) return best;
      ++widths[lane];
      expected += gain;
      if (expected / cost(rows) > rate) {
        rate = expected / cost(rows);
        best = widths;
      }
    }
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
