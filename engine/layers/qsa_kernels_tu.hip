// Standalone QSA prefill kernel translation unit for modular CMake + Ninja builds (zero -fgpu-rdc).
// Exports host launch wrappers for QSA prefill cache/prep/select/flash/union/gate and raw tail retention.
#define MODULAR_BUILD 1
#define MODULAR_QSA_TU 1
#define MODULAR_SKIP_SHARED_GLOBALS 1

#include "kernels/prefill_qsa_union.h"

#if CRUCIBLE_DEBUG_NONFINITE & 1
namespace crucible {
unsigned QsaTakeNonfiniteSites() { return TakeLocalNonfiniteSites(); }
}  // namespace crucible
#endif
