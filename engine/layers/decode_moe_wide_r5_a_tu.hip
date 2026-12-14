// Standalone wide decode MoE (R=5, group A pairs 0..3) kernel translation unit for modular CMake + Ninja builds.
#define MODULAR_BUILD 1
#define MODULAR_DECODE_MOE_WIDE_R5_A_TU 1
#define MODULAR_SKIP_SHARED_GLOBALS 1

#include "moe_rows.h"

namespace crucible {
void LaunchMoeFusedWideR5AModular(const MoeFusedLaunchArgs& a) { LaunchMoeFusedWideRange<5, 0, kWideMoeGroupASize>(a); }
}  // namespace crucible
