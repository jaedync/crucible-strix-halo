// Standalone stream-grid decode MoE kernel translation unit for modular CMake + Ninja builds (zero -fgpu-rdc).
// Owns (4, 6) MoeSgKernel (R=2..8, modes 3, 12 and 13) and MoeSgStageKernel (R=1..kMoeSgStageMaxR, mode 13), top-level
// dispatch to K8/K7 stream-grid TUs, MoeSgCheckGrids, MoeSgStageCheckGrids, and DecodeMoeSgLookaheadInit.
#define MODULAR_BUILD 1
#define MODULAR_DECODE_MOE_SG_TU 1
#define MODULAR_SKIP_SHARED_GLOBALS 1

#include "moe_sg.h"
#include "moe_sg_stage.h"

namespace crucible {
void DecodeMoeSgK8LookaheadInit(LookaheadState* s);
void DecodeMoeSgK7LookaheadInit(LookaheadState* s);
void MoeSgCheckGridsK8(int mode);
void MoeSgCheckGridsK7(int mode);
void MoeSgStageCheckGridsK8();
void MoeSgStageCheckGridsK7();
void LaunchMoeSgModeK8Modular(int R, int mode, int kr, const LinJob* gu, const LinJob* dn, unsigned* ctl,
                              int pass_rows, int top_k);
void LaunchMoeSgModeK7Modular(int R, int mode, int kr, const LinJob* gu, const LinJob* dn, unsigned* ctl,
                              int pass_rows, int top_k);
void LaunchMoeSgStageModeK8Modular(int R, int mode, int kr, const MoeSgStageArgs& a);
void LaunchMoeSgStageModeK7Modular(int R, int mode, int kr, const MoeSgStageArgs& a);

namespace {
__global__ void DecodeMoeSgLookaheadInitKernel(LookaheadState* s) { g_lookahead = s; }
}  // namespace

void DecodeMoeSgLookaheadInit(LookaheadState* s) {
  DecodeMoeSgLookaheadInitKernel<<<1, 1>>>(s);
  DecodeMoeSgK8LookaheadInit(s);
  DecodeMoeSgK7LookaheadInit(s);
}

void MoeSgCheckGrids(int mode) {
  MoeSgCheckGridsPairOf<4, 6>(mode, std::make_integer_sequence<int, kMaxRows - MoeSgFirstR + 1>());
  if (mode == kMoeB128Hold || mode == kMoeB128Stage) {
    MoeSgCheckGridsK8(mode);
    MoeSgCheckGridsK7(mode);
  }
}

void MoeSgStageCheckGrids() {
  MoeSgStageCheckGridsPairOf<4, 6>(std::make_integer_sequence<int, kMoeSgStageMaxR>());
  MoeSgStageCheckGridsK8();
  MoeSgStageCheckGridsK7();
}

void LaunchMoeSgModeModular(int R, int mode, int kr, int ks, const LinJob* gu, const LinJob* dn, unsigned* ctl,
                            int pass_rows, int top_k) {
  if (ks == 8) {
    LaunchMoeSgModeK8Modular(R, mode, kr, gu, dn, ctl, pass_rows, top_k);
    return;
  }
  if (ks == 7) {
    LaunchMoeSgModeK7Modular(R, mode, kr, gu, dn, ctl, pass_rows, top_k);
    return;
  }
  if (kr != 4 || ks != 6) {
    std::fprintf(stderr, "internal error: MoeSg unsupported widths kr=%d ks=%d\n", kr, ks);
    std::abort();
  }
  if (R < MoeSgFirstR) {
    std::fprintf(stderr, "internal error: MoeSg requires R >= %d (got %d)\n", MoeSgFirstR, R);
    std::abort();
  }
  switch (R) {
    case 2: MoeSgModeLaunch<2, 0, 4, 6>(mode, gu, dn, ctl, pass_rows, 0, top_k); break;
    case 3: MoeSgModeLaunch<3, 0, 4, 6>(mode, gu, dn, ctl, pass_rows, 0, top_k); break;
    case 4: MoeSgModeLaunch<4, 0, 4, 6>(mode, gu, dn, ctl, pass_rows, 0, top_k); break;
    case 5: MoeSgModeLaunch<5, 0, 4, 6>(mode, gu, dn, ctl, pass_rows, 0, top_k); break;
    case 6: MoeSgModeLaunch<6, 0, 4, 6>(mode, gu, dn, ctl, pass_rows, 0, top_k); break;
    case 7: MoeSgModeLaunch<7, 0, 4, 6>(mode, gu, dn, ctl, pass_rows, 0, top_k); break;
    default: MoeSgModeLaunch<8, 0, 4, 6>(mode, gu, dn, ctl, pass_rows, 0, top_k); break;
  }
}

void LaunchMoeSgStageModeModular(int R, int mode, int kr, int ks, const MoeSgStageArgs& a) {
  if (ks == 8) {
    LaunchMoeSgStageModeK8Modular(R, mode, kr, a);
    return;
  }
  if (ks == 7) {
    LaunchMoeSgStageModeK7Modular(R, mode, kr, a);
    return;
  }
  if (kr != 4 || ks != 6) {
    std::fprintf(stderr, "internal error: MoeSgStage unsupported widths kr=%d ks=%d\n", kr, ks);
    std::abort();
  }
  switch (R) {
    case 1:
      if (a.top_k != kTopK) MoeSgStageModeLaunch<1, 0, 4, 6, true>(mode, a);
      else MoeSgStageModeLaunch<1, 0, 4, 6, false>(mode, a);
      break;
    case 2: MoeSgStageModeLaunch<2, 0, 4, 6>(mode, a); break;
    case 3: MoeSgStageModeLaunch<3, 0, 4, 6>(mode, a); break;
    case 4: MoeSgStageModeLaunch<4, 0, 4, 6>(mode, a); break;
#ifdef QWEN4_MODEL_TARGET
    static_assert(kMoeSgStageMaxR == 4);
#else
    static_assert(kMoeSgStageMaxR == 5);
    case 5: MoeSgStageModeLaunch<5, 0, 4, 6>(mode, a); break;
#endif
    default:
      std::fprintf(stderr, "internal error: MoeSgStage invalid R=%d (max %d)\n", R, kMoeSgStageMaxR);
      std::abort();
  }
}
}  // namespace crucible
