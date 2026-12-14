// Standalone wide decode MoE (R=6, group B pairs 4..7) kernel translation unit for modular CMake + Ninja builds.
#define MODULAR_BUILD 1
#define MODULAR_DECODE_MOE_WIDE_R6_B_TU 1
#define MODULAR_SKIP_SHARED_GLOBALS 1

#include "moe_rows.h"

namespace crucible {
void LaunchMoeFusedWideR6BModular(const MoeFusedLaunchArgs& a) {
  LaunchMoeFusedWideRange<6, kWideMoeGroupASize, kWideMoeWidths.size()>(a);
}
}  // namespace crucible
