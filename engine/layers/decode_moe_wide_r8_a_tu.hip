// Standalone wide decode MoE (R=8, group A pairs 0..3) kernel translation unit for modular CMake + Ninja builds.
#define MODULAR_BUILD 1
#define MODULAR_DECODE_MOE_WIDE_R8_A_TU 1
#define MODULAR_SKIP_SHARED_GLOBALS 1

#include "moe_rows.h"

namespace crucible {
void LaunchMoeFusedWideR8AModular(const MoeFusedLaunchArgs& a) { LaunchMoeFusedWideRange<8, 0, kWideMoeGroupASize>(a); }
}  // namespace crucible
