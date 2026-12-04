// Standalone prefill MoE f32 GEMM, dispatch, route, plan, input, mid, and combine kernel translation unit
// for modular CMake + Ninja builds (zero -fgpu-rdc).
#define MODULAR_BUILD 1
#define MODULAR_PREFILL_MOE_GEMM_F32_TU 1
#define MODULAR_SKIP_SHARED_GLOBALS 1

#include "prefill_moe.h"

#if CRUCIBLE_DEBUG_NONFINITE & 1
namespace crucible {
unsigned PrefillMoeTakeNonfiniteSites() { return TakeLocalNonfiniteSites(); }
}  // namespace crucible
#endif
