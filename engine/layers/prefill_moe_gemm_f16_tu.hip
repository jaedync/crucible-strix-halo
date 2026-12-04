// Standalone prefill MoE fp16-output GEMM kernel translation unit for modular CMake + Ninja builds (zero -fgpu-rdc).
#define MODULAR_BUILD 1
#define MODULAR_PREFILL_MOE_GEMM_F16_TU 1
#define MODULAR_SKIP_SHARED_GLOBALS 1

#include "prefill_moe.h"
