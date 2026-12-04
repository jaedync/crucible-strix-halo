// Standalone narrow decode MoE KR=3 (R=1..5) kernel translation unit for modular CMake + Ninja builds (zero -fgpu-rdc).
#define MODULAR_BUILD 1
#define MODULAR_DECODE_MOE_K3_LO_TU 1
#define MODULAR_SKIP_SHARED_GLOBALS 1

#include "moe_rows.h"

namespace crucible {
void LaunchMoeFusedK3LoModular(int R, const MoeFusedLaunchArgs& a) {
  switch (R) {
    case 1: LaunchMoeFusedNarrowExact<1, 3>(a); break;
    case 2: LaunchMoeFusedNarrowExact<2, 3>(a); break;
    case 3: LaunchMoeFusedNarrowExact<3, 3>(a); break;
    case 4: LaunchMoeFusedNarrowExact<4, 3>(a); break;
    default: LaunchMoeFusedNarrowExact<5, 3>(a); break;
  }
}
}  // namespace crucible
