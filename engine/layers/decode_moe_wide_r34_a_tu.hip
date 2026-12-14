// Standalone wide decode MoE (R=3..4, group A pairs 0..3) kernel translation unit for modular CMake + Ninja builds.
#define MODULAR_BUILD 1
#define MODULAR_DECODE_MOE_WIDE_R34_A_TU 1
#define MODULAR_SKIP_SHARED_GLOBALS 1

#include "moe_rows.h"

namespace crucible {
void LaunchMoeFusedWideR34AModular(int R, const MoeFusedLaunchArgs& a) {
  if (R == 3) LaunchMoeFusedWideRange<3, 0, kWideMoeGroupASize>(a);
  else LaunchMoeFusedWideRange<4, 0, kWideMoeGroupASize>(a);
}
}  // namespace crucible
