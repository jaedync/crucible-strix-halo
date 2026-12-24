// Standalone stream-grid decode MoE kernel TU for K7 shared-expert packs: (3, 7), (35, 7), (4, 7).
#define MODULAR_BUILD 1
#define MODULAR_DECODE_MOE_SG_K7_TU 1
#define MODULAR_SKIP_SHARED_GLOBALS 1

#include "moe_sg.h"
#include "moe_sg_stage.h"

namespace crucible {
namespace {
__global__ void DecodeMoeSgK7LookaheadInitKernel(LookaheadState* s) { g_lookahead = s; }

template <int R>
void LaunchK7Sg(int mode, int kr, const LinJob* gu, const LinJob* dn, unsigned* ctl, int pass_rows, int top_k) {
  if (kr == 3) MoeSgModeLaunch<R, 0, 3, 7>(mode, gu, dn, ctl, pass_rows, 0, top_k);
  else if (kr == 35) MoeSgModeLaunch<R, 0, 35, 7>(mode, gu, dn, ctl, pass_rows, 0, top_k);
  else if (kr == 4) MoeSgModeLaunch<R, 0, 4, 7>(mode, gu, dn, ctl, pass_rows, 0, top_k);
  else {
    std::fprintf(stderr, "internal error: MoeSg K7 unsupported kr=%d\n", kr);
    std::abort();
  }
}

template <int R, bool DynK = false>
void LaunchK7Stage(int mode, int kr, const MoeSgStageArgs& a) {
  if (kr == 3) MoeSgStageModeLaunch<R, 0, 3, 7, DynK>(mode, a);
  else if (kr == 35) MoeSgStageModeLaunch<R, 0, 35, 7, DynK>(mode, a);
  else if (kr == 4) MoeSgStageModeLaunch<R, 0, 4, 7, DynK>(mode, a);
  else {
    std::fprintf(stderr, "internal error: MoeSgStage K7 unsupported kr=%d\n", kr);
    std::abort();
  }
}
}  // namespace

void DecodeMoeSgK7LookaheadInit(LookaheadState* s) { DecodeMoeSgK7LookaheadInitKernel<<<1, 1>>>(s); }

void MoeSgCheckGridsK7(int mode) {
  const auto seq = std::make_integer_sequence<int, kMaxRows - MoeSgFirstR + 1>();
  MoeSgCheckGridsPairOf<3, 7>(mode, seq);
  MoeSgCheckGridsPairOf<35, 7>(mode, seq);
  MoeSgCheckGridsPairOf<4, 7>(mode, seq);
}

void MoeSgStageCheckGridsK7() {
  const auto seq = std::make_integer_sequence<int, kMoeSgStageMaxR>();
  MoeSgStageCheckGridsPairOf<3, 7>(seq);
  MoeSgStageCheckGridsPairOf<35, 7>(seq);
  MoeSgStageCheckGridsPairOf<4, 7>(seq);
}

void LaunchMoeSgModeK7Modular(int R, int mode, int kr, const LinJob* gu, const LinJob* dn, unsigned* ctl,
                              int pass_rows, int top_k) {
  if (R < MoeSgFirstR) {
    std::fprintf(stderr, "internal error: MoeSg K7 requires R >= %d (got %d)\n", MoeSgFirstR, R);
    std::abort();
  }
  switch (R) {
    case 2: LaunchK7Sg<2>(mode, kr, gu, dn, ctl, pass_rows, top_k); break;
    case 3: LaunchK7Sg<3>(mode, kr, gu, dn, ctl, pass_rows, top_k); break;
    case 4: LaunchK7Sg<4>(mode, kr, gu, dn, ctl, pass_rows, top_k); break;
    case 5: LaunchK7Sg<5>(mode, kr, gu, dn, ctl, pass_rows, top_k); break;
    case 6: LaunchK7Sg<6>(mode, kr, gu, dn, ctl, pass_rows, top_k); break;
    case 7: LaunchK7Sg<7>(mode, kr, gu, dn, ctl, pass_rows, top_k); break;
    default: LaunchK7Sg<8>(mode, kr, gu, dn, ctl, pass_rows, top_k); break;
  }
}

void LaunchMoeSgStageModeK7Modular(int R, int mode, int kr, const MoeSgStageArgs& a) {
  switch (R) {
    case 1:
      if (a.top_k != kTopK) LaunchK7Stage<1, true>(mode, kr, a);
      else LaunchK7Stage<1, false>(mode, kr, a);
      break;
    case 2: LaunchK7Stage<2>(mode, kr, a); break;
    case 3: LaunchK7Stage<3>(mode, kr, a); break;
    case 4: LaunchK7Stage<4>(mode, kr, a); break;
#ifdef QWEN4_MODEL_TARGET
    static_assert(kMoeSgStageMaxR == 4);
#else
    static_assert(kMoeSgStageMaxR == 5);
    case 5: LaunchK7Stage<5>(mode, kr, a); break;
#endif
    default:
      std::fprintf(stderr, "internal error: MoeSgStage K7 invalid R=%d (max %d)\n", R, kMoeSgStageMaxR);
      std::abort();
  }
}
}  // namespace crucible
