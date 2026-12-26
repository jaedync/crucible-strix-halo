// SPDX-License-Identifier: Apache-2.0
// Pure-host compile-time phase-aliased workspace layout planner for NemoChonk Nano.
// Zero HIP dependency so host tests prove alignment, bounds, and 0-byte live-range overlap
// across all 11 execution phases for 4K, 8K, and 16K prompt pass sizes.
#pragma once

#include "schema.h"
#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace crucible::nemochonk::workspace_layout {

inline constexpr size_t kMiB = size_t(1) << 20;
inline constexpr size_t AlignMiB(size_t bytes) noexcept { return (bytes + kMiB - 1) & ~(kMiB - 1); }
inline constexpr size_t Align256(size_t bytes) noexcept { return (bytes + 255) & ~size_t(255); }

// Mirror kernel geometry constants without pulling HIP headers into pure-host code.
inline constexpr int kGdpInput = 18432;
inline constexpr int kGdpOutput = 1536;
inline constexpr int kGdpLogits = 96;
inline constexpr int kBatchRows = 32;
inline constexpr int kFusedRows = 16;
inline constexpr int kDsaTopK = 2048;
inline constexpr int kPanelWindow = 16384;
inline constexpr int kRetainedKeys = 4 * kPanelWindow;  // 65,536 Karatsuba keys (48.25 MiB) -> 180,224 FP16 keys
inline constexpr size_t kBankBytes = 31653888;          // kGdp * gdp_state_bytes()
inline constexpr size_t kPromptBankBytes = kBankBytes + size_t(kWidth) * sizeof(float);  // 31,666,176 B

// Tile-batched MoE W1/W2 intermediate: 256 tiles per batch <= 257 * 128 = 32,896 slots (padded to 33,024).
inline constexpr int kExpertTileStep = 256;
inline constexpr int kExpertMidSlots = 33024;
// native_activation::Bytes size: values (1 B/el) + scales (1 B per 32 el) = 33/32 B/el.
inline constexpr size_t kExpertMidBatchBytes = size_t(kExpertMidSlots) * size_t(kInner) * 33 / 32;  // 139,500,544 B
inline constexpr size_t kMoeExpertMidBudget = 136 * kMiB;
static_assert(kExpertMidBatchBytes <= kMoeExpertMidBudget);
// Dynamic routed MoE chunks fit strictly inside [0, kMoeExpertMidBudget).
inline constexpr int kRoutedSlots = int(kMoeExpertMidBudget / (sizeof(float) * size_t(kInner)));  // 8,704

// Exact upper bound on gpu::AttentionScratch at kRetainedKeys = 4 * kPanelWindow (123.0 MiB at 16K).
inline constexpr size_t kAttentionScratchBudget = 124 * kMiB;

struct Region {
  const char* name = "";
  size_t begin = 0;
  size_t end = 0;
};

constexpr bool RegionsOverlap(Region a, Region b) noexcept {
  return a.begin < b.end && b.begin < a.end;
}

template <size_t N>
constexpr bool AllDisjoint(const Region (&regions)[N], size_t arena_bytes) noexcept {
  for (size_t i = 0; i < N; ++i) {
    if (regions[i].begin > regions[i].end || regions[i].end > arena_bytes) return false;
    if ((regions[i].begin & 255u) != 0) return false;
    for (size_t j = i + 1; j < N; ++j) {
      if (RegionsOverlap(regions[i], regions[j])) return false;
    }
  }
  return true;
}

template <int Rows>
struct PhasePlan {
  static_assert(Rows == 4096 || Rows == 8192 || Rows == 16384);

  // Chunk limits for non-16K-panel paths so peak buffers stay bounded with zero 16K panel slowdown.
  static constexpr int kRecChunk = Rows < 8192 ? Rows : 8192;
  static constexpr int kRecFp32Chunk = kRecChunk / 2;
  static constexpr int kTeachChunk = Rows < 4096 ? Rows : 4096;
  static constexpr int kAttnFp32Chunk = Rows < 8192 ? Rows : 8192;
  static constexpr int kAttnFallbackChunk = Rows < 4096 ? Rows : 4096;
  static constexpr size_t kTileWords = size_t(kGdpInput) * size_t(kWidth);

  // Individual buffer byte capacities.
  static constexpr size_t kMidBytes =
      std::max(size_t(Rows) * size_t(kDenseWidth) * sizeof(uint16_t),
               size_t(kExactChunk) * size_t(kDenseWidth) * sizeof(float));
  static constexpr size_t kSharedMidBytes = size_t(Rows) * size_t(kInner) * sizeof(uint16_t);
  static constexpr size_t kExpertMidBytes =
      std::max(kMoeExpertMidBudget, size_t(kRecChunk) * size_t(kGdpInput) * sizeof(uint16_t));
  static constexpr size_t kQBytes = size_t(Rows) * 4096u * sizeof(float);
  static constexpr size_t kConcatBytes = size_t(kTeachChunk) * 2u * size_t(kWidth) * sizeof(float);
  static constexpr size_t kKBytes =
      std::max(size_t(kExactChunk) * 9216u, size_t(Rows) * 256u) * sizeof(float);
  static constexpr size_t kVBytes =
      std::max(size_t(kExactChunk) * 4608u, size_t(Rows) * 256u) * sizeof(float);
  static constexpr size_t kIqBytes = size_t(Rows) * 512u * sizeof(float);
  static constexpr size_t kIkBytes = size_t(Rows) * 128u * sizeof(float);
  static constexpr size_t kIwBytes = size_t(Rows) * 4u * sizeof(float);
  static constexpr size_t kGateBytes = size_t(kExactChunk) * 1536u * sizeof(float);
  static constexpr size_t kDecayBytes = size_t(kExactChunk) * 24u * sizeof(float);
  static constexpr size_t kBetaBytes = size_t(kExactChunk) * 72u * sizeof(float);
  static constexpr size_t kHeadsBytes =
      std::max(size_t(Rows) * 4096u * sizeof(uint16_t), size_t(kAttnFp32Chunk) * 4096u * sizeof(float));
  static constexpr size_t kRecHeadsBytes = size_t(kRecChunk) * size_t(kGdpOutput) * sizeof(float);
  static constexpr size_t kTempBytes = size_t(kAttnFp32Chunk) * size_t(kWidth) * sizeof(float);
  static constexpr size_t kExpertRowsBytes = AlignMiB(size_t(Rows) * size_t(kLatent) * sizeof(uint16_t));
  static constexpr size_t kExpertOutBytes = size_t(Rows) * size_t(kTop) * size_t(kLatent) * sizeof(uint16_t);
  static constexpr size_t kDownBytes = size_t(Rows) * size_t(kLatent) * sizeof(float);
  static constexpr size_t kRoutingBytes = size_t(Rows) * size_t(kExperts) * sizeof(float);
  static constexpr size_t kMixtureBytes = size_t(Rows) * size_t(kLatent) * sizeof(float);
  static constexpr size_t kRoutedBytes = size_t(Rows) * size_t(kWidth) * sizeof(float);
  static constexpr size_t kPreparedBytes =
      std::max(size_t(Rows) * size_t(kWidth) * sizeof(uint16_t),
               size_t(kTeachChunk) * 2u * size_t(kWidth) * sizeof(float));
  static constexpr size_t kExpandedBytes = size_t(9216) * size_t(kWidth) * sizeof(uint16_t);

  // C1: FP32 GDP scan inputs fit strictly inside expert_mid across 4K, 8K, and 16K pass sizes.
  static_assert(size_t(kRecFp32Chunk) * size_t(kGdpInput) * sizeof(float) <= kExpertMidBytes);
  static_assert(size_t(Rows) * size_t(kGdpOutput) * sizeof(uint16_t) +
                    size_t(kRecChunk) * size_t(kWidth) * sizeof(uint16_t) <=
                kPreparedBytes);

  // C2: Attention fallback chunks fit gpu.prepared, heads, and tiles_ (108 MiB) across all pass sizes.
  static_assert(size_t(kAttnFallbackChunk) * size_t(kWidth) * sizeof(float) <= kPreparedBytes);
  static_assert(size_t(kAttnFallbackChunk) * 4096u * sizeof(float) <= kPreparedBytes);
  static_assert(size_t(kAttnFallbackChunk) * 4096u * sizeof(float) <= kHeadsBytes);
  static_assert((size_t(4608) + size_t(kAttnFallbackChunk)) * size_t(kWidth) <= kTileWords);
  static_assert((size_t(4096) + size_t(kAttnFallbackChunk)) * size_t(kWidth) <= kTileWords);
  static_assert((size_t(kWidth) + size_t(kAttnFallbackChunk)) * 4096u <= kTileWords);
  static_assert(size_t(kAttnFp32Chunk) * size_t(kWidth) * sizeof(float) <= kPreparedBytes);
  static_assert(size_t(kAttnFp32Chunk) * 4096u * sizeof(uint16_t) <= kPreparedBytes);

  // Decode-only prompt save bank and layer-interleave stash live in [16 MiB, 136 MiB),
  // strictly past decode expert_mid (<= 16 MiB) and before MoE expert_rows (136 MiB).
  static constexpr size_t kOffPauseStash = 16 * kMiB;
  static constexpr size_t kPauseStashBytes = 88 * kMiB;
  static constexpr size_t kOffPromptBank = 104 * kMiB;
  static_assert(kOffPauseStash + kPauseStashBytes <= kOffPromptBank);
  static_assert(kOffPromptBank + kPromptBankBytes <= kMoeExpertMidBudget);

  // PhaseArena byte offsets (all >= 256-byte aligned).
  static constexpr size_t kOffMid = 0;
  static constexpr size_t kOffExpertMid = 0;
  static constexpr size_t kOffQ = 0;
  static constexpr size_t kOffConcat = 0;

  static constexpr size_t kOffExpertRows = kMoeExpertMidBudget;  // 136 MiB
  static constexpr size_t kOffGpuScratch = AlignMiB(kOffExpertRows + kExpertRowsBytes);  // 160 / 148 / 142 MiB
  static constexpr size_t kOffExpertOut = kOffGpuScratch;

  static constexpr size_t kOffK = std::max(kQBytes, kMoeExpertMidBudget);      // 256 / 136 / 136 MiB
  static constexpr size_t kOffV = kOffK + AlignMiB(kKBytes);                   // 272 / 145 / 145 MiB
  static constexpr size_t kOffIq = kOffV + AlignMiB(kVBytes);                  // 288 / 153 / 150 MiB
  static constexpr size_t kOffIk = kOffIq + kIqBytes;                          // 320 / 169 / 158 MiB
  static constexpr size_t kOffIw = kOffIk + kIkBytes;                          // 328 / 173 / 160 MiB
  static constexpr size_t kOffGate = AlignMiB(kOffIw + kIwBytes);              // 329 / 174 / 161 MiB
  static constexpr size_t kOffDecay = Align256(kOffGate + kGateBytes);
  static constexpr size_t kOffBeta = Align256(kOffDecay + kDecayBytes);
  static constexpr size_t kOffHeads =
      std::max(AlignMiB(kOffBeta + kBetaBytes), kExpertMidBytes);              // 331 / 288 / 163 MiB
  static constexpr size_t kOffTemp = kOffHeads;

  static constexpr size_t kOffDown = kOffExpertOut + kExpertOutBytes;          // 400 / 268 / 204 MiB
  static constexpr size_t kOffRouting =
      std::max(kOffDown + kDownBytes, AlignMiB(kOffHeads + kRecHeadsBytes));   // 448 / 336 / 216 MiB

  // Inside gpu::Scratch (offset relative to kOffGpuScratch).
  static constexpr size_t kOffAttention =
      AlignMiB(std::max(kOffHeads + kHeadsBytes, kOffRouting + kMiB));         // 459 / 416 / 227 MiB
  static constexpr size_t kOffPrepared =
      std::max({kMidBytes, kOffHeads + kHeadsBytes, kOffRouting + kRoutingBytes,
                AlignMiB(kOffK + kMiB) + kRoutedBytes});                       // 480 / 416 / 227 MiB
  static constexpr size_t kOffExpanded = kOffPrepared;
  static constexpr size_t kOffRouted = kOffPrepared - kRoutedBytes;            // 288 / 320 / 179 MiB
  static constexpr size_t kOffMixture =
      kOffPrepared + std::max(kMiB, kPreparedBytes - kMixtureBytes);           // 528 / 488 / 311 MiB

  static constexpr size_t kPhaseArenaBytes =
      AlignMiB(std::max({kOffMixture + kMixtureBytes, kOffAttention + kAttentionScratchBudget,
                         kOffPrepared + kPreparedBytes}));                     // 576 / 532 / 333 MiB
  static constexpr size_t kGpuUnionBytes = kPhaseArenaBytes - kOffGpuScratch;
  static constexpr size_t kGpuAttOffset = kOffAttention - kOffGpuScratch;
  static constexpr size_t kGpuPrepOffset = kOffPrepared - kOffGpuScratch;

  // Persistent stream union: BF16 packed_streams (288M at 16K), FP32 exact/decode streams (9M), FP32 residual (192M).
  static constexpr size_t kStreamsBytes = std::max({size_t(kExactChunk) * 3u * size_t(kWidth) * sizeof(float),
                                                    size_t(Rows) * 3u * size_t(kWidth) * sizeof(uint16_t),
                                                    size_t(Rows) * size_t(kWidth) * sizeof(float)});
  static constexpr size_t kShortcutBytes = size_t(Rows) * size_t(kWidth) * sizeof(float);
  static constexpr size_t kXBytes = size_t(Rows) * size_t(kWidth) * sizeof(float);
  static constexpr size_t kUpdateBytes = size_t(Rows) * size_t(kWidth) * sizeof(float);

  // Compile-time disjointness proofs across all 11 execution phases.
  static constexpr bool VerifyAllPhases() noexcept {
    // 1. Prefill Dense (-): mid + gpu.prepared.
    if (!AllDisjoint({{"mid", kOffMid, kOffMid + kMidBytes},
                      {"prepared", kOffPrepared, kOffPrepared + kPreparedBytes}},
                     kPhaseArenaBytes))
      return false;

    // 2. Prefill Recurrent (M, compact or FP32 chunked): expert_mid + heads + routing + prepared.
    if (!AllDisjoint({{"expert_mid", kOffExpertMid, kOffExpertMid + kExpertMidBytes},
                      {"heads_rec", kOffHeads, kOffHeads + kRecHeadsBytes},
                      {"routing", kOffRouting, kOffRouting + kRoutingBytes},
                      {"prepared", kOffPrepared, kOffPrepared + kPreparedBytes}},
                     kPhaseArenaBytes))
      return false;

    // 3. Exact Recurrent (M, m <= 256): q + k + v + gate + decay + beta + heads + expanded.
    constexpr size_t kExactQ = size_t(kExactChunk) * size_t(kWidth) * sizeof(float);
    if (!AllDisjoint({{"q_exact", kOffQ, kOffQ + kExactQ},
                      {"k_exact", kOffK, kOffK + kKBytes},
                      {"v_exact", kOffV, kOffV + kVBytes},
                      {"gate", kOffGate, kOffGate + kGateBytes},
                      {"decay", kOffDecay, kOffDecay + kDecayBytes},
                      {"beta", kOffBeta, kOffBeta + kBetaBytes},
                      {"heads_exact", kOffHeads, kOffHeads + size_t(kExactChunk) * size_t(kGdpOutput) * sizeof(float)},
                      {"expanded", kOffExpanded, kOffExpanded + kExpandedBytes}},
                     kPhaseArenaBytes))
      return false;

    // 4a. Prefill Attention (*) projections (before Attend): q + k + v + iq + ik + iw + temp + prepared.
    if (!AllDisjoint({{"q", kOffQ, kOffQ + kQBytes},
                      {"k", kOffK, kOffK + kKBytes},
                      {"v", kOffV, kOffV + kVBytes},
                      {"iq", kOffIq, kOffIq + kIqBytes},
                      {"ik", kOffIk, kOffIk + kIkBytes},
                      {"iw", kOffIw, kOffIw + kIwBytes},
                      {"temp", kOffTemp, kOffTemp + kTempBytes},
                      {"prepared", kOffPrepared, kOffPrepared + kPreparedBytes}},
                     kPhaseArenaBytes))
      return false;

    // 4b. Prefill Attention (*) Attend: q + k + v + iq + ik + iw + heads + gpu.attention.
    if (!AllDisjoint({{"q", kOffQ, kOffQ + kQBytes},
                      {"k", kOffK, kOffK + kKBytes},
                      {"v", kOffV, kOffV + kVBytes},
                      {"iq", kOffIq, kOffIq + kIqBytes},
                      {"ik", kOffIk, kOffIk + kIkBytes},
                      {"iw", kOffIw, kOffIw + kIwBytes},
                      {"heads", kOffHeads, kOffHeads + kHeadsBytes},
                      {"attention", kOffAttention, kOffAttention + kAttentionScratchBudget}},
                     kPhaseArenaBytes))
      return false;

    // 4c. Prefill Attention (*) wo (after Attend): heads + prepared.
    if (!AllDisjoint({{"heads", kOffHeads, kOffHeads + kHeadsBytes},
                      {"prepared", kOffPrepared, kOffPrepared + kPreparedBytes}},
                     kPhaseArenaBytes))
      return false;

    // 5a. Prefill MoE (E) routed experts + mix: expert_mid (batch) + expert_rows + expert_out + down + routing + mixture.
    if (!AllDisjoint({{"expert_mid_moe", kOffExpertMid, kOffExpertMid + kMoeExpertMidBudget},
                      {"expert_rows", kOffExpertRows, kOffExpertRows + kExpertRowsBytes},
                      {"expert_out", kOffExpertOut, kOffExpertOut + kExpertOutBytes},
                      {"down", kOffDown, kOffDown + kDownBytes},
                      {"routing", kOffRouting, kOffRouting + kRoutingBytes},
                      {"mixture", kOffMixture, kOffMixture + kMixtureBytes}},
                     kPhaseArenaBytes))
      return false;

    // 5b. Prefill MoE (E) up projection: mixture + routed.
    if (!AllDisjoint({{"mixture", kOffMixture, kOffMixture + kMixtureBytes},
                      {"routed", kOffRouted, kOffRouted + kRoutedBytes}},
                     kPhaseArenaBytes))
      return false;

    // 5c. Prefill MoE (E) shared dense (routed stays live!): shared_mid + routed + prepared.
    if (!AllDisjoint({{"shared_mid", kOffMid, kOffMid + kSharedMidBytes},
                      {"routed", kOffRouted, kOffRouted + kRoutedBytes},
                      {"prepared", kOffPrepared, kOffPrepared + kPreparedBytes}},
                     kPhaseArenaBytes))
      return false;

    // 6. Teach chunk (m <= 4096): concat + temp + k + v + ik + prepared.
    constexpr size_t kTeachKv = size_t(kTeachChunk) * 256u * sizeof(float);
    constexpr size_t kTeachIk = size_t(kTeachChunk) * 128u * sizeof(float);
    constexpr size_t kTeachTemp = size_t(kTeachChunk) * size_t(kWidth) * sizeof(float);
    if (!AllDisjoint({{"concat", kOffConcat, kOffConcat + kConcatBytes},
                      {"k_teach", kOffK, kOffK + kTeachKv},
                      {"v_teach", kOffV, kOffV + kTeachKv},
                      {"ik_teach", kOffIk, kOffIk + kTeachIk},
                      {"temp_teach", kOffTemp, kOffTemp + kTeachTemp},
                      {"prepared", kOffPrepared, kOffPrepared + kPreparedBytes}},
                     kPhaseArenaBytes))
      return false;

    // 7. Decode (m <= 32) with PromptBank (slots == 1) and LayerPause stash live simultaneously:
    // DecodeGdp + DecodeAttention + DecodeMixture + Batched Verify + DraftRows all live in small prefixes of their slots.
    constexpr size_t kDecExpertMid = std::max(
        size_t(kMaxSlots) * size_t(kVocab) * sizeof(float),                     // 16 MiB (DraftRows prior max)
        size_t(kBatchRows) * size_t(kMaxRouteK) * size_t(kInner) * sizeof(float));  // 16 MiB (32x32 routed W1)
    constexpr size_t kDecMid = size_t(kBatchRows) * size_t(kDenseWidth) * sizeof(float);  // 1.5 MiB (Dense batched)
    constexpr size_t kDecK = size_t(kFusedRows) * size_t(kInner) * sizeof(float);         // 256 KiB (DecodeMixture shared)
    constexpr size_t kDecV = size_t(kBatchRows) * 256u * sizeof(float);
    constexpr size_t kDecIq = size_t(kBatchRows) * 512u * sizeof(float);
    constexpr size_t kDecIk = size_t(kBatchRows) * 128u * sizeof(float);
    constexpr size_t kDecIw = size_t(kBatchRows) * 4u * sizeof(float);
    constexpr size_t kDecHeads = size_t(kBatchRows) * 4096u * sizeof(float);
    constexpr size_t kDecDown = size_t(kBatchRows) * size_t(kLatent) * sizeof(float);
    constexpr size_t kDecRouting = size_t(kBatchRows) * size_t(kExperts) * sizeof(float);
    constexpr size_t kDecMixture = size_t(kBatchRows) * size_t(kLatent) * sizeof(float);
    constexpr size_t kDecRouted = size_t(kBatchRows) * size_t(kWidth) * sizeof(float);
    constexpr size_t kDecExpertOut = size_t(kBatchRows) * size_t(kMaxRouteK) * size_t(kLatent) * sizeof(float);
    constexpr size_t kDecPrepared = size_t(kBatchRows) * size_t(kDenseWidth) * sizeof(float);
    if (kDecMid > kOffPauseStash) return false;
    if (!AllDisjoint({{"dec_expert_mid", kOffExpertMid, kOffExpertMid + kDecExpertMid},
                      {"pause_stash", kOffPauseStash, kOffPauseStash + kPauseStashBytes},
                      {"prompt_bank", kOffPromptBank, kOffPromptBank + kPromptBankBytes},
                      {"dec_expert_out", kOffExpertOut, kOffExpertOut + kDecExpertOut},
                      {"dec_k", kOffK, kOffK + kDecK},
                      {"dec_v", kOffV, kOffV + kDecV},
                      {"dec_iq", kOffIq, kOffIq + kDecIq},
                      {"dec_ik", kOffIk, kOffIk + kDecIk},
                      {"dec_iw", kOffIw, kOffIw + kDecIw},
                      {"dec_beta", kOffBeta, kOffBeta + kBetaBytes},
                      {"dec_heads", kOffHeads, kOffHeads + kDecHeads},
                      {"dec_down", kOffDown, kOffDown + kDecDown},
                      {"dec_routing", kOffRouting, kOffRouting + kDecRouting},
                      {"dec_attention", kOffAttention, kOffAttention + kAttentionScratchBudget}},
                     kPhaseArenaBytes))
      return false;

    // 7b. DecodeMixture / Batched Mixture (after Attention): expert_mid + expert_out + shared k + routed + mixture + prepared.
    if (!AllDisjoint({{"dec_expert_mid", kOffExpertMid, kOffExpertMid + kDecExpertMid},
                      {"pause_stash", kOffPauseStash, kOffPauseStash + kPauseStashBytes},
                      {"prompt_bank", kOffPromptBank, kOffPromptBank + kPromptBankBytes},
                      {"dec_expert_out", kOffExpertOut, kOffExpertOut + kDecExpertOut},
                      {"dec_k_shared", kOffK, kOffK + kDecK},
                      {"dec_routed", kOffRouted, kOffRouted + kDecRouted},
                      {"dec_mixture", kOffMixture, kOffMixture + kDecMixture},
                      {"dec_prepared", kOffPrepared, kOffPrepared + kDecPrepared}},
                     kPhaseArenaBytes))
      return false;

    // Verify RoutedMixture capacity fits expert_out and indices/weights.
    if (2 * size_t(kRoutedSlots) * size_t(kLatent) * sizeof(float) > kExpertOutBytes) return false;
    if (2 * size_t(kRoutedSlots) > size_t(Rows) * size_t(kTop)) return false;

    return true;
  }

  static_assert(VerifyAllPhases(), "NemoChonk phase-aliased workspace has an overlap or bounds violation");
};

using ActivePhasePlan = PhasePlan<kPromptRows>;

}  // namespace crucible::nemochonk::workspace_layout
