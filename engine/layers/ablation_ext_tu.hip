// Standalone extended-ablation kernel translation unit for the modular CMake + Ninja Qwen4 build (zero -fgpu-rdc).
// Exports the launchers of ablation_ext_device.h (abl_attn_in, abl_routed, abl_shexp; format crucible.ablate.2).
#define MODULAR_BUILD 1
#define MODULAR_ABLATE_EXT_TU 1
#define MODULAR_SKIP_SHARED_GLOBALS 1
#ifndef QWEN4_MODEL_TARGET
#error "ablation_ext_tu.hip is a Qwen4 TU: configure with -DQWEN4_MODEL_TARGET=ON"
#endif

#include "ablation_ext_device.h"
