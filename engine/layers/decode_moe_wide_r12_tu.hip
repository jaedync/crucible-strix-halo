// Standalone wide decode MoE (R=1..2, all width pairs) kernel translation unit for modular CMake + Ninja builds.
#define MODULAR_BUILD 1
#define MODULAR_DECODE_MOE_WIDE_R12_TU 1
#define MODULAR_SKIP_SHARED_GLOBALS 1

#include "moe_rows.h"

namespace crucible {
void LaunchMoeFusedWideR12Modular(int R, const MoeFusedLaunchArgs& a) {
  if (R == 1) LaunchMoeFusedWideRange<1, 0, kWideMoeWidths.size()>(a);
  else LaunchMoeFusedWideRange<2, 0, kWideMoeWidths.size()>(a);
}
}  // namespace crucible
