// Standalone layers kernel translation unit for modular CMake + Ninja builds (zero -fgpu-rdc).
// Exports host launch wrappers for prefill PLE and per-request ablation.
#define MODULAR_BUILD 1
#define MODULAR_LAYERS_TU 1
#define MODULAR_SKIP_SHARED_GLOBALS 1

#include "prefill_ple.h"
#include "ablation_device.h"
#include "lm_head_lora_device.h"
#include "peft_lora_device.h"
