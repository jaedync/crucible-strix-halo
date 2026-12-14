// Standalone HC kernel translation unit for modular CMake + Ninja builds (zero -fgpu-rdc).
// Exports host launch wrappers for bulk prefill HC (dots, mid, mix, dense, frag reorder) and decode HC WMMA2.
#define MODULAR_BUILD 1
#define MODULAR_HC_TU 1
#define MODULAR_SKIP_SHARED_GLOBALS 1

#include "prefill_hc.h"
#include "prefill_hc_hi.h"
#include "hc_wmma2.h"
#include "hc_wmma_hilo.h"

namespace crucible {
namespace {
__global__ void HcLookaheadInitKernel(LookaheadState* s) { g_lookahead = s; }
}  // namespace

void HcLookaheadInit(LookaheadState* s) { HcLookaheadInitKernel<<<1, 1>>>(s); }
}  // namespace crucible
