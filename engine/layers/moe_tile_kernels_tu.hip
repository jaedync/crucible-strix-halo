// Standalone prefill MoE tile and producer/consumer kernel translation unit for modular CMake + Ninja builds
// (zero -fgpu-rdc). Exports host launch wrappers for PrefillMoeTilePair, PrefillMoeTileDown, and PrefillMoePcFatPair.
#define MODULAR_BUILD 1
#define MODULAR_MOE_TILE_TU 1
#define MODULAR_SKIP_SHARED_GLOBALS 1

#include "prefill_moe_tile.h"
