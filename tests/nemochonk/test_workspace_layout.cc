// SPDX-License-Identifier: Apache-2.0
// Pure-host verification of NemoChonk's phase-aliased Workspace layout across 4K, 8K, and 16K pass sizes.
#include "../../engine/model/nemochonk/workspace_layout.h"
#include <cassert>
#include <cstdio>

using namespace crucible::nemochonk;
using namespace crucible::nemochonk::workspace_layout;

template <int Rows>
static void VerifyPlan(const char* label, size_t max_phase_mib) {
  using P = PhasePlan<Rows>;
  static_assert(P::VerifyAllPhases());
  assert(P::kPhaseArenaBytes <= max_phase_mib * kMiB);
  assert(P::kOffGpuScratch <= P::kOffAttention);
  assert(P::kOffGpuScratch <= P::kOffPrepared);
  assert(P::kOffAttention + kAttentionScratchBudget <= P::kPhaseArenaBytes);
  assert(P::kOffPrepared + P::kPreparedBytes <= P::kPhaseArenaBytes);
  assert(P::kOffPrepared + P::kExpandedBytes <= P::kPhaseArenaBytes);
  assert(P::kOffHeads % 128 == 0);
  assert(P::kOffGpuScratch % 256 == 0);
  assert(P::kOffAttention % 256 == 0);
  assert(P::kOffPrepared % 256 == 0);
  assert(P::kOffExpertRows % 256 == 0);
  assert(P::kOffDown % 256 == 0);
  assert(P::kOffRouting % 256 == 0);
  assert(P::kOffMixture % 256 == 0);
  assert(P::kOffRouted % 256 == 0);

  // C1 regression: FP32 GDP chunk stays strictly within expert_mid at 4K (2048), 8K (4096), and 16K (4096).
  static_assert(P::kRecFp32Chunk == P::kRecChunk / 2);
  assert(size_t(P::kRecFp32Chunk) * size_t(kGdpInput) * sizeof(float) <= P::kExpertMidBytes);
  assert(size_t(Rows) * size_t(kGdpOutput) * sizeof(uint16_t) +
             size_t(P::kRecChunk) * size_t(kWidth) * sizeof(uint16_t) <=
         P::kPreparedBytes);

  // C2 regression: !use_mx8 attention Q/K/V and w.out fallback chunk fits prepared, heads, and tiles_ (108 MiB).
  assert(size_t(P::kAttnFallbackChunk) * size_t(kWidth) * sizeof(float) <= P::kPreparedBytes);
  assert(size_t(P::kAttnFallbackChunk) * 4096u * sizeof(float) <= P::kPreparedBytes);
  assert(size_t(P::kAttnFallbackChunk) * 4096u * sizeof(float) <= P::kHeadsBytes);
  assert((size_t(4608) + size_t(P::kAttnFallbackChunk)) * size_t(kWidth) <= P::kTileWords);
  assert((size_t(4096) + size_t(P::kAttnFallbackChunk)) * size_t(kWidth) <= P::kTileWords);
  assert((size_t(kWidth) + size_t(P::kAttnFallbackChunk)) * 4096u <= P::kTileWords);

  // M3 + Phase 7 batched verify regression: 32-row batched decode/verify fits strictly before pause_stash and prompt_bank.
  assert(size_t(kBatchRows) * size_t(kMaxRouteK) * size_t(kInner) * sizeof(float) <= P::kOffPauseStash);
  assert(size_t(kBatchRows) * size_t(kMaxRouteK) * size_t(kLatent) * sizeof(float) <= P::kExpertOutBytes);
  assert(P::kOffPromptBank + kPromptBankBytes <= kMoeExpertMidBudget);

  // Verify the negative case: overlapping regions are caught by AllDisjoint.
  assert(!AllDisjoint({{"a", 0, 1024}, {"b", 512, 2048}}, 4096));
  assert(!AllDisjoint({{"a", 0, 512}, {"b", 512, 4097}}, 4096));
  assert(!AllDisjoint({{"unaligned", 128, 512}}, 4096));

  std::printf("[workspace_layout] %s: persistent=%.1f MiB phase_arena=%.1f MiB total_est=%.1f MiB\n",
              label,
              double(P::kStreamsBytes + P::kShortcutBytes + P::kXBytes + P::kUpdateBytes) / double(kMiB),
              double(P::kPhaseArenaBytes) / double(kMiB),
              double(P::kStreamsBytes + P::kShortcutBytes + P::kXBytes + P::kUpdateBytes + P::kPhaseArenaBytes +
                     14 * kMiB) /
                  double(kMiB));
}

int main() {
  VerifyPlan<4096>("4K", 384);
  VerifyPlan<8192>("8K", 576);
  VerifyPlan<16384>("16K", 616);

  // Negative regression proofs for the exact unchunked overflows fixed in C1 and C2:
  // C1: 4096 FP32 GDP rows (288 MiB) exceed 4K expert_mid (144 MiB), so 4K requires kRecFp32Chunk = 2048.
  assert(size_t(4096) * size_t(kGdpInput) * sizeof(float) > PhasePlan<4096>::kExpertMidBytes);
  assert(PhasePlan<4096>::kRecFp32Chunk == 2048);
  // C2: 16384 FP32 attention rows exceed gpu.prepared (96 MiB) and packed tiles_ tail (108 MiB).
  assert(size_t(16384) * size_t(kWidth) * sizeof(float) > PhasePlan<16384>::kPreparedBytes);
  assert((size_t(4608) + size_t(16384)) * size_t(kWidth) > PhasePlan<16384>::kTileWords);
  assert(PhasePlan<16384>::kAttnFallbackChunk == 4096);

  std::printf("nemochonk_workspace_layout_test PASSED\n");
  return 0;
}
