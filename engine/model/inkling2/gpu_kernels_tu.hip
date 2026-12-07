// Standalone gfx1151 translation unit for inkling2_loop fused kernels and EXL3 mul1 K=2..8 dispatch.
// Follows Crucible's MODULAR_BUILD + MODULAR_SKIP_SHARED_GLOBALS contract so it links cleanly
// alongside engine/engine.hip with zero duplicate symbols and zero -fgpu-rdc.
#ifndef MODULAR_BUILD
#define MODULAR_BUILD 1
#endif
#ifndef MODULAR_SKIP_SHARED_GLOBALS
#define MODULAR_SKIP_SHARED_GLOBALS 1
#endif

#include "gpu_forward.h"

namespace crucible::inkling2 {

// Explicit host entry point so the linker keeps every inkling2_loop kernel in the code object.
std::vector<float> RunInkling2ForwardTu(
    const Inkling2DeviceWeights& dw, const std::vector<int>& tokens,
    Inkling2DeviceState& st, Inkling2DeviceWorkspace& ws,
    bool bf16_act_rounding, hipStream_t stream) {
  return ForwardTokensGpu(dw, tokens, st, ws, bf16_act_rounding, nullptr, stream);
}

}  // namespace crucible::inkling2
