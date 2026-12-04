// Standalone narrow decode MoE KR=3 (R=6..8) kernel translation unit for modular CMake + Ninja builds (zero -fgpu-rdc).
#define MODULAR_BUILD 1
#define MODULAR_DECODE_MOE_K3_HI_TU 1
#define MODULAR_SKIP_SHARED_GLOBALS 1

#include "moe_rows.h"

namespace crucible {
void LaunchMoeFusedK3HiModular(int R, const MoeFusedLaunchArgs& a) {
  switch (R) {
    case 6: LaunchMoeFusedNarrowExact<6, 3>(a); break;
    case 7: LaunchMoeFusedNarrowExact<7, 3>(a); break;
    default: LaunchMoeFusedNarrowExact<8, 3>(a); break;
  }
}
}  // namespace crucible
