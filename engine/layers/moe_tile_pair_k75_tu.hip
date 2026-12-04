// Standalone prefill MoE tile pair (KMAX 75 / K7Half) kernel translation unit for modular CMake + Ninja builds
// (zero -fgpu-rdc).
#define MODULAR_BUILD 1
#define MODULAR_MOE_TILE_PAIR_K75_TU 1
#define MODULAR_SKIP_SHARED_GLOBALS 1

#include "prefill_moe_tile.h"
