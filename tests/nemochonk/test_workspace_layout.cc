// SPDX-License-Identifier: Apache-2.0
// Pure-host verification of NemoChonk's phase-aliased Workspace layout across 4K, 8K, and 16K pass sizes.
#include "engine/model/nemochonk/workspace_layout.h"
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
  std::printf("nemochonk_workspace_layout_test PASSED\n");
  return 0;
}
