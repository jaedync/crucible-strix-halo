// Prior for a draft's acceptance from the MTP top-2 logit margin. Batched serve and the CLI
// generation loop both size a draft chain with it. A proposal choice only: verification commits tokens.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>

// P(MTP draft accepted | its top-2 logit margin), pooled over 8 prompts at
// depth 7 with the 32K adaptive head (09:50).
inline float DraftAcceptProb(float margin) {
  static constexpr float edges[] = {1, 2, 3, 4, 6, 8, 12};
  static constexpr float p[] = {0.35f, 0.43f, 0.51f, 0.75f, 0.87f, 0.94f, 0.99f, 0.99f};
  int b = 0;
  while (b < 7 && margin >= edges[b]) ++b;
  return p[b];
}
constexpr float kDraftNextPrior = 0.75f;  // typical acceptance of a draft not yet computed

namespace crucible {

// Calibrated default draft_q sentinel for --dflash (selects 16-slot Logistic Dinkelbach verify width;
// explicit --draft-q 0 disables trimming; explicit non-default --draft-q uses cumulative probability).
// Non-DFlash2 MTP stays at 0.30.
inline constexpr float kDFlashDefaultDraftQ = 0.15f;

inline int DFlashProposalCount(const int* tokens, int n) {
  int k = 0;
  while (k < n && tokens[k] >= 0) ++k;
  return k;
}

// Calibrated 16-slot Logistic Dinkelbach verify-width parameters for Qwen4-35B-A3B (4.08bpw HQ) on gfx1151:
// Per-slot survival p_j = sigmoid(w_margin * margin_j + b0 + b_slot * j);
// Choose verify depth k in 1..usable maximizing E(k) / (t_fixed_ms + verify_ms[k]),
// where E(k) = 1 + sum_{j=0..k-1} prod_{i=0..j} p_i and verify_ms[k] is the measured (k+1)-row target pass time.
struct DFlashLogisticDinkelbachParams {
  float w_margin = 0.65f;
  float b0 = -1.05f;
  float b_slot = -0.08f;
  float t_fixed_ms = 3.20f;  // Q4_64 DFlash2 body + 98K draft head + selector + commit
  // Measured solo verify_ms[k] on Qwen4-35B-A3B (4.08bpw HQ, gfx1151) for R = k + 1 target rows:
  // k=1..7 calibrated directly from Strix Halo silicon (18.5..28.5 ms total step with t_fixed_ms).
  std::array<float, 16> verify_ms = {
      14.00f,  // k=0 (R=1)
      15.30f,  // k=1 (R=2, total 18.5 ms)
      17.40f,  // k=2 (R=3, total 20.6 ms)
      19.50f,  // k=3 (R=4, total 22.7 ms)
      21.40f,  // k=4 (R=5, total 24.6 ms)
      23.00f,  // k=5 (R=6, total 26.2 ms)
      24.30f,  // k=6 (R=7, total 27.5 ms)
      25.30f,  // k=7 (R=8, total 28.5 ms)
      26.55f,  // k=8 (R=9)
      27.80f,  // k=9 (R=10)
      29.05f,  // k=10 (R=11)
      30.30f,  // k=11 (R=12)
      31.55f,  // k=12 (R=13)
      32.80f,  // k=13 (R=14)
      34.05f,  // k=14 (R=15)
      35.30f,  // k=15 (R=16)
  };
};

inline float DFlashLogisticSlotProb(float margin, int slot, const DFlashLogisticDinkelbachParams& p = {}) {
  if (!(margin >= 0.f)) return 0.f;  // NaN, -INFINITY, negative fail closed
  if (std::isinf(margin)) return 0.99f;
  const float z = std::clamp(p.w_margin * margin + p.b0 + p.b_slot * float(slot), -12.f, 12.f);
  return 1.f / (1.f + std::exp(-z));
}

inline int DFlashLogisticDinkelbachCount(const int* tokens, const float* margins, int n,
                                         const DFlashLogisticDinkelbachParams& p = {}) {
  const int usable = DFlashProposalCount(tokens, n);
  if (usable <= 0) return 0;
  if (!margins) return usable;
  const int cap = std::min(usable, 15);
  int best_k = 1;
  float best_rate = -1.f;
  float surv = 1.f;
  float expected = 1.f;
  for (int k = 1; k <= cap; ++k) {
    const float pj = DFlashLogisticSlotProb(margins[k - 1], k - 1, p);
    surv *= pj;
    expected += surv;
    const float step_ms = p.t_fixed_ms + p.verify_ms[size_t(k)];
    const float rate = expected / step_ms;
    if (rate > best_rate) {
      best_rate = rate;
      best_k = k;
    }
    if (pj == 0.f) break;  // NaN / negative margin fails closed immediately
  }
  return best_k;
}

// Burst-gated DFlash2 block-size hysteresis (solo requests only; multi-stream stays at B=8).
// Starts at B=8 (7 proposals). Promotes to burst_block (e.g. 13 -> 12 proposals, or up to 16)
// only after a full B=8 saturation (accepted >= 7), and demotes back to B=8 on any step with accepted < 7.
struct DFlashBurstState {
  bool in_burst = false;

  int BlockSize(int max_span_rows, bool solo) const {
    if (!solo || !in_burst || max_span_rows <= 8) return 8;
    return std::min(max_span_rows, 16);
  }
  void Observe(int drafted_block, int proposed, int accepted, bool solo) {
    if (!solo) {
      in_burst = false;
      return;
    }
    if (drafted_block <= 8) {
      in_burst = (proposed >= 7 && accepted >= 7);
    } else {
      in_burst = (accepted >= 7);
    }
  }
  void Reset() { in_burst = false; }
};

// Adaptive DFlash2 verify depth: trims low-confidence tail proposals using the selector's per-slot
// unary+bigram score margins before target Forward. Keeps at least 1 proposal whenever usable >= 1
// (draft block forward is already paid), and keeps all usable proposals when draft_q <= 0 && draft_margin <= 0.
// At default draft_q == kDFlashDefaultDraftQ (and draft_margin <= 0), uses the calibrated 16-slot Logistic
// Dinkelbach fractional optimizer. Explicit non-default draft_q or draft_margin keeps threshold trimming.
// Non-finite (NaN, -INFINITY) and negative margins fail closed to 0; single-candidate +INFINITY maps to 0.99f.
// Lossless for both greedy and sampled verification because target Forward verifies only the kept prefix.
inline int DFlashAdaptiveProposalCount(const int* tokens, const float* margins, int n,
                                       float draft_q, float draft_margin = 0.f) {
  const int usable = DFlashProposalCount(tokens, n);
  if (usable <= 0) return 0;
  if (!margins || (draft_q <= 0.f && draft_margin <= 0.f)) return usable;
  if (draft_margin <= 0.f && std::fabs(draft_q - kDFlashDefaultDraftQ) < 1e-6f) {
    return DFlashLogisticDinkelbachCount(tokens, margins, usable);
  }
  int keep = 0;
  float q = 1.f;
  for (int e = 0; e < usable; ++e) {
    const float m = margins[e];
    if (draft_margin > 0.f && e > 0 && !(m >= draft_margin)) break;
    if (draft_q > 0.f) {
      // NaN, -INFINITY, and negative margins fail closed to 0; single-candidate +INFINITY maps to 0.99f.
      q *= (m >= 0.f) ? ::DraftAcceptProb(m) : 0.f;
      if (e > 0 && q < draft_q) break;
    }
    ++keep;
  }
  return keep;
}

}  // namespace crucible
