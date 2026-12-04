// Standalone decode EXL3 LinPolicyKernel (R=5..8) translation unit for modular CMake + Ninja builds (zero -fgpu-rdc).
// Exports LaunchLinPolicyHiModular and DecodePolicyHiLookaheadInit (TU-local g_lookahead).
#define MODULAR_BUILD 1
#define MODULAR_DECODE_POLICY_HI_TU 1
#define MODULAR_SKIP_SHARED_GLOBALS 1

#include "exl3.h"

namespace crucible {
namespace {
__global__ void DecodePolicyHiLookaheadInitKernel(LookaheadState* s) { g_lookahead = s; }

template <int R>
void LaunchLinPolicyR(bool wide, bool has_k6, bool front, const LinJob* jobs, const GemvItem* items, int nitems,
                      size_t lds, bool in, bool out) {
  if (wide) {
    if (front) LinPolicyKernel<R, kMaxWideDecodeK, true><<<nitems, 256, lds>>>(jobs, items, nitems, in, out);
    else LinPolicyKernel<R, kMaxWideDecodeK><<<nitems, 256, lds>>>(jobs, items, nitems, in, out);
    return;
  }
  if (front) {
    if (has_k6) LinPolicyKernel<R, 6, true><<<nitems, 256, lds>>>(jobs, items, nitems, in, out);
    else LinPolicyKernel<R, 5, true><<<nitems, 256, lds>>>(jobs, items, nitems, in, out);
  } else if (has_k6) {
    LinPolicyKernel<R><<<nitems, 256, lds>>>(jobs, items, nitems, in, out);
  } else {
    LinPolicyKernel<R, 5><<<nitems, 256, lds>>>(jobs, items, nitems, in, out);
  }
}
}  // namespace

void DecodePolicyHiLookaheadInit(LookaheadState* s) { DecodePolicyHiLookaheadInitKernel<<<1, 1>>>(s); }

void LaunchLinPolicyHiModular(int R, bool wide, bool has_k6, bool front, const LinJob* jobs, const GemvItem* items,
                              int nitems, size_t lds, bool in, bool out) {
  switch (R) {
    case 5: LaunchLinPolicyR<5>(wide, has_k6, front, jobs, items, nitems, lds, in, out); break;
    case 6: LaunchLinPolicyR<6>(wide, has_k6, front, jobs, items, nitems, lds, in, out); break;
    case 7: LaunchLinPolicyR<7>(wide, has_k6, front, jobs, items, nitems, lds, in, out); break;
    default: LaunchLinPolicyR<8>(wide, has_k6, front, jobs, items, nitems, lds, in, out); break;
  }
}
}  // namespace crucible
