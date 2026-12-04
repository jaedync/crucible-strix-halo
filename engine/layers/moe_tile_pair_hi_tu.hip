// Standalone prefill MoE tile pair (KMAX 8, K6Low, K7Half) kernel translation unit for modular CMake + Ninja builds
// (zero -fgpu-rdc). Splits the 192-row tile pair kernels so single-TU compile time stays under 30 s.
#define MODULAR_BUILD 1
#define MODULAR_MOE_TILE_PAIR_HI_TU 1
#define MODULAR_SKIP_SHARED_GLOBALS 1

#include "prefill_moe_tile.h"
