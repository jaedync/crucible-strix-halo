// Prior for a draft's acceptance from the MTP top-2 logit margin. Batched serve and the CLI
// generation loop both size a draft chain with it. A proposal choice only: verification commits tokens.
#pragma once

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

// Calibrated default draft_q for --dflash (2026-12-09 silicon sweep: +8.0% code greedy, +26.3% prose greedy,
// +15.1%/+22.2% sampled at 100% parity; explicit --draft-q 0 disables trimming). Non-DFlash2 MTP stays at 0.30.
inline constexpr float kDFlashDefaultDraftQ = 0.15f;

inline int DFlashProposalCount(const int* tokens, int n) {
  int k = 0;
  while (k < n && tokens[k] >= 0) ++k;
  return k;
}

// Adaptive DFlash2 verify depth: trims low-confidence tail proposals using the selector's per-slot
// unary+bigram score margins before target Forward. Keeps at least 1 proposal whenever usable >= 1
// (draft block forward is already paid), and keeps all usable proposals when draft_q <= 0 && draft_margin <= 0.
// Non-finite (NaN, -INFINITY) and negative margins fail closed to 0; single-candidate +INFINITY maps to 0.99f.
// Lossless for both greedy and sampled verification because target Forward verifies only the kept prefix.
inline int DFlashAdaptiveProposalCount(const int* tokens, const float* margins, int n,
                                       float draft_q, float draft_margin = 0.f) {
  const int usable = DFlashProposalCount(tokens, n);
  if (usable <= 0) return 0;
  if (!margins || (draft_q <= 0.f && draft_margin <= 0.f)) return usable;
  int keep = 0;
  float q = 1.f;
  for (int e = 0; e < usable; ++e) {
    const float m = margins[e];
    if (draft_q > 0.f) {
      // NaN, -INFINITY, and negative margins fail closed to 0; single-candidate +INFINITY maps to 0.99f.
      q *= (m >= 0.f) ? ::DraftAcceptProb(m) : 0.f;
      if (e > 0 && q < draft_q) break;
    } else if (draft_margin > 0.f) {
      if (e > 0 && !(m >= draft_margin)) break;
    }
    ++keep;
  }
  return keep;
}

}  // namespace crucible
