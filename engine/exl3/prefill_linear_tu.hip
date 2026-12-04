// Standalone EXL3 prefill linear kernel translation unit for modular CMake + Ninja builds (zero -fgpu-rdc).
// Exports host launch wrappers for prefill input transforms, Exl3Gemm, GemmDecodeCopy, HalfGemmOut (no epilogue),
// and PrefillGemmOut/Wide (no epilogue).
#define MODULAR_BUILD 1
#define MODULAR_PREFILL_LINEAR_TU 1
#define MODULAR_SKIP_SHARED_GLOBALS 1

#include "prefill_linear.h"
