// Standalone stream-grid decode MoE kernel translation unit for modular CMake + Ninja builds (zero -fgpu-rdc).
// Owns MoeSgKernel (R=1..8, modes 3 and 12), MoeSgCheckGrids, LaunchMoeSgModeModular, and
// DecodeMoeSgLookaheadInit (TU-local g_lookahead for LookaheadHold).
#define MODULAR_BUILD 1
#define MODULAR_DECODE_MOE_SG_TU 1
#define MODULAR_SKIP_SHARED_GLOBALS 1

#include "moe_sg.h"

namespace crucible {
namespace {
__global__ void DecodeMoeSgLookaheadInitKernel(LookaheadState* s) { g_lookahead = s; }
}  // namespace

void DecodeMoeSgLookaheadInit(LookaheadState* s) { DecodeMoeSgLookaheadInitKernel<<<1, 1>>>(s); }

void LaunchMoeSgModeModular(int R, int mode, const LinJob* gu, const LinJob* dn, unsigned* ctl, int pass_rows) {
  switch (R) {
    case 1: MoeSgModeLaunch<1>(mode, gu, dn, ctl, pass_rows); break;
    case 2: MoeSgModeLaunch<2>(mode, gu, dn, ctl, pass_rows); break;
    case 3: MoeSgModeLaunch<3>(mode, gu, dn, ctl, pass_rows); break;
    case 4: MoeSgModeLaunch<4>(mode, gu, dn, ctl, pass_rows); break;
    case 5: MoeSgModeLaunch<5>(mode, gu, dn, ctl, pass_rows); break;
    case 6: MoeSgModeLaunch<6>(mode, gu, dn, ctl, pass_rows); break;
    case 7: MoeSgModeLaunch<7>(mode, gu, dn, ctl, pass_rows); break;
    default: MoeSgModeLaunch<8>(mode, gu, dn, ctl, pass_rows); break;
  }
}
}  // namespace crucible
