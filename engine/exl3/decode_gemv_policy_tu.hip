// Standalone decode EXL3 LinPolicyKernel (R=1..4) translation unit for modular CMake + Ninja builds (zero -fgpu-rdc).
// Exports LaunchLinPolicyModular (dispatching R=5..8 to LaunchLinPolicyHiModular) and DecodePolicyLookaheadInit.
#define MODULAR_BUILD 1
#define MODULAR_DECODE_POLICY_TU 1
#define MODULAR_SKIP_SHARED_GLOBALS 1

#include "exl3.h"

namespace crucible {
void LaunchLinPolicyHiModular(int R, bool wide, bool has_k6, bool front, const LinJob* jobs, const GemvItem* items,
                              int nitems, size_t lds, bool in, bool out);

namespace {
__global__ void DecodePolicyLookaheadInitKernel(LookaheadState* s) { g_lookahead = s; }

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

void DecodePolicyLookaheadInit(LookaheadState* s) { DecodePolicyLookaheadInitKernel<<<1, 1>>>(s); }

void LaunchLinPolicyModular(int R, bool wide, bool has_k6, bool front, const LinJob* jobs, const GemvItem* items,
                            int nitems, size_t lds, bool in, bool out) {
  switch (R) {
    case 1: LaunchLinPolicyR<1>(wide, has_k6, front, jobs, items, nitems, lds, in, out); break;
    case 2: LaunchLinPolicyR<2>(wide, has_k6, front, jobs, items, nitems, lds, in, out); break;
    case 3: LaunchLinPolicyR<3>(wide, has_k6, front, jobs, items, nitems, lds, in, out); break;
    case 4: LaunchLinPolicyR<4>(wide, has_k6, front, jobs, items, nitems, lds, in, out); break;
    default: LaunchLinPolicyHiModular(R, wide, has_k6, front, jobs, items, nitems, lds, in, out); break;
  }
}
}  // namespace crucible
