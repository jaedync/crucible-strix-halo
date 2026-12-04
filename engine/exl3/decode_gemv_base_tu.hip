// Standalone decode EXL3 LinGemvKernel translation unit for modular CMake + Ninja builds (zero -fgpu-rdc).
// Exports LaunchLinGemvModular and DecodeBaseLookaheadInit (TU-local g_lookahead).
#define MODULAR_BUILD 1
#define MODULAR_DECODE_BASE_TU 1
#define MODULAR_SKIP_SHARED_GLOBALS 1

#include "exl3.h"

namespace crucible {
namespace {
__global__ void DecodeBaseLookaheadInitKernel(LookaheadState* s) { g_lookahead = s; }

template <int R>
void LaunchLinGemvR(bool wide, bool has_k6, bool front, const LinJob* jobs, const GemvItem* items, int nitems,
                    size_t lds, hipStream_t stream) {
  if (wide) {
    if (front) LinGemvKernel<R, kMaxWideDecodeK, true><<<nitems, 256, lds, stream>>>(jobs, items, nitems);
    else LinGemvKernel<R, kMaxWideDecodeK><<<nitems, 256, lds, stream>>>(jobs, items, nitems);
    return;
  }
  if (front) {
    if (has_k6) LinGemvKernel<R, 6, true><<<nitems, 256, lds, stream>>>(jobs, items, nitems);
    else LinGemvKernel<R, 5, true><<<nitems, 256, lds, stream>>>(jobs, items, nitems);
  } else if (has_k6) {
    LinGemvKernel<R><<<nitems, 256, lds, stream>>>(jobs, items, nitems);
  } else {
    LinGemvKernel<R, 5><<<nitems, 256, lds, stream>>>(jobs, items, nitems);
  }
}
}  // namespace

void DecodeBaseLookaheadInit(LookaheadState* s) { DecodeBaseLookaheadInitKernel<<<1, 1>>>(s); }

void LaunchLinGemvModular(int R, bool wide, bool has_k6, bool front, const LinJob* jobs, const GemvItem* items,
                          int nitems, size_t lds, hipStream_t stream) {
  switch (R) {
    case 1: LaunchLinGemvR<1>(wide, has_k6, front, jobs, items, nitems, lds, stream); break;
    case 2: LaunchLinGemvR<2>(wide, has_k6, front, jobs, items, nitems, lds, stream); break;
    case 3: LaunchLinGemvR<3>(wide, has_k6, front, jobs, items, nitems, lds, stream); break;
    case 4: LaunchLinGemvR<4>(wide, has_k6, front, jobs, items, nitems, lds, stream); break;
    case 5: LaunchLinGemvR<5>(wide, has_k6, front, jobs, items, nitems, lds, stream); break;
    case 6: LaunchLinGemvR<6>(wide, has_k6, front, jobs, items, nitems, lds, stream); break;
    case 7: LaunchLinGemvR<7>(wide, has_k6, front, jobs, items, nitems, lds, stream); break;
    default: LaunchLinGemvR<8>(wide, has_k6, front, jobs, items, nitems, lds, stream); break;
  }
}
}  // namespace crucible
