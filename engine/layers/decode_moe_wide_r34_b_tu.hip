// Standalone wide decode MoE (R=3..4, group B pairs 4..7) kernel translation unit for modular CMake + Ninja builds.
#define MODULAR_BUILD 1
#define MODULAR_DECODE_MOE_WIDE_R34_B_TU 1
#define MODULAR_SKIP_SHARED_GLOBALS 1

#include "moe_rows.h"

namespace crucible {
void LaunchMoeFusedWideR34BModular(int R, const MoeFusedLaunchArgs& a) {
  if (R == 3) LaunchMoeFusedWideRange<3, kWideMoeGroupASize, kWideMoeWidths.size()>(a);
  else LaunchMoeFusedWideRange<4, kWideMoeGroupASize, kWideMoeWidths.size()>(a);
}
}  // namespace crucible
