// Standalone stream-grid decode MoE kernel TU for K8 shared-expert packs: (4, 8), (5, 8), (6, 8).
#define MODULAR_BUILD 1
#define MODULAR_DECODE_MOE_SG_K8_TU 1
#define MODULAR_SKIP_SHARED_GLOBALS 1

#include "moe_sg.h"
#include "moe_sg_stage.h"

namespace crucible {
namespace {
__global__ void DecodeMoeSgK8LookaheadInitKernel(LookaheadState* s) { g_lookahead = s; }

template <int R>
void LaunchK8Sg(int mode, int kr, const LinJob* gu, const LinJob* dn, unsigned* ctl, int pass_rows, int top_k) {
  if (kr == 4) MoeSgModeLaunch<R, 0, 4, 8>(mode, gu, dn, ctl, pass_rows, 0, top_k);
  else if (kr == 5) MoeSgModeLaunch<R, 0, 5, 8>(mode, gu, dn, ctl, pass_rows, 0, top_k);
  else if (kr == 6) MoeSgModeLaunch<R, 0, 6, 8>(mode, gu, dn, ctl, pass_rows, 0, top_k);
  else {
    std::fprintf(stderr, "internal error: MoeSg K8 unsupported kr=%d\n", kr);
    std::abort();
  }
}

template <int R, bool DynK = false>
void LaunchK8Stage(int mode, int kr, const MoeSgStageArgs& a) {
  if (kr == 4) MoeSgStageModeLaunch<R, 0, 4, 8, DynK>(mode, a);
  else if (kr == 5) MoeSgStageModeLaunch<R, 0, 5, 8, DynK>(mode, a);
  else if (kr == 6) MoeSgStageModeLaunch<R, 0, 6, 8, DynK>(mode, a);
  else {
    std::fprintf(stderr, "internal error: MoeSgStage K8 unsupported kr=%d\n", kr);
    std::abort();
  }
}
}  // namespace

void DecodeMoeSgK8LookaheadInit(LookaheadState* s) { DecodeMoeSgK8LookaheadInitKernel<<<1, 1>>>(s); }

void MoeSgCheckGridsK8(int mode) {
  const auto seq = std::make_integer_sequence<int, kMaxRows - MoeSgFirstR + 1>();
  MoeSgCheckGridsPairOf<4, 8>(mode, seq);
  MoeSgCheckGridsPairOf<5, 8>(mode, seq);
  MoeSgCheckGridsPairOf<6, 8>(mode, seq);
}

void MoeSgStageCheckGridsK8() {
  const auto seq = std::make_integer_sequence<int, kMoeSgStageMaxR>();
  MoeSgStageCheckGridsPairOf<4, 8>(seq);
  MoeSgStageCheckGridsPairOf<5, 8>(seq);
  MoeSgStageCheckGridsPairOf<6, 8>(seq);
}

void LaunchMoeSgModeK8Modular(int R, int mode, int kr, const LinJob* gu, const LinJob* dn, unsigned* ctl,
                              int pass_rows, int top_k) {
  if (R < MoeSgFirstR) {
    std::fprintf(stderr, "internal error: MoeSg K8 requires R >= %d (got %d)\n", MoeSgFirstR, R);
    std::abort();
  }
  switch (R) {
    case 2: LaunchK8Sg<2>(mode, kr, gu, dn, ctl, pass_rows, top_k); break;
    case 3: LaunchK8Sg<3>(mode, kr, gu, dn, ctl, pass_rows, top_k); break;
    case 4: LaunchK8Sg<4>(mode, kr, gu, dn, ctl, pass_rows, top_k); break;
    case 5: LaunchK8Sg<5>(mode, kr, gu, dn, ctl, pass_rows, top_k); break;
    case 6: LaunchK8Sg<6>(mode, kr, gu, dn, ctl, pass_rows, top_k); break;
    case 7: LaunchK8Sg<7>(mode, kr, gu, dn, ctl, pass_rows, top_k); break;
    default: LaunchK8Sg<8>(mode, kr, gu, dn, ctl, pass_rows, top_k); break;
  }
}

void LaunchMoeSgStageModeK8Modular(int R, int mode, int kr, const MoeSgStageArgs& a) {
  switch (R) {
    case 1:
      if (a.top_k != kTopK) LaunchK8Stage<1, true>(mode, kr, a);
      else LaunchK8Stage<1, false>(mode, kr, a);
      break;
    case 2: LaunchK8Stage<2>(mode, kr, a); break;
    case 3: LaunchK8Stage<3>(mode, kr, a); break;
    case 4: LaunchK8Stage<4>(mode, kr, a); break;
#ifdef QWEN4_MODEL_TARGET
    static_assert(kMoeSgStageMaxR == 4);
#else
    static_assert(kMoeSgStageMaxR == 5);
    case 5: LaunchK8Stage<5>(mode, kr, a); break;
#endif
    default:
      std::fprintf(stderr, "internal error: MoeSgStage K8 invalid R=%d (max %d)\n", R, kMoeSgStageMaxR);
      std::abort();
  }
}
}  // namespace crucible
