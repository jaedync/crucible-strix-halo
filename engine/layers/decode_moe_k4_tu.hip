// Standalone narrow decode MoE KR=4 (R=1..8) kernel translation unit for modular CMake + Ninja builds (zero -fgpu-rdc).
#define MODULAR_BUILD 1
#define MODULAR_DECODE_MOE_K4_TU 1
#define MODULAR_SKIP_SHARED_GLOBALS 1

#include "moe_rows.h"

namespace crucible {
void LaunchMoeFusedK4Modular(int R, const MoeFusedLaunchArgs& a) {
  switch (R) {
    case 1: LaunchMoeFusedNarrowExact<1, 4>(a); break;
    case 2: LaunchMoeFusedNarrowExact<2, 4>(a); break;
    case 3: LaunchMoeFusedNarrowExact<3, 4>(a); break;
    case 4: LaunchMoeFusedNarrowExact<4, 4>(a); break;
    case 5: LaunchMoeFusedNarrowExact<5, 4>(a); break;
    case 6: LaunchMoeFusedNarrowExact<6, 4>(a); break;
    case 7: LaunchMoeFusedNarrowExact<7, 4>(a); break;
    default: LaunchMoeFusedNarrowExact<8, 4>(a); break;
  }
}
}  // namespace crucible
