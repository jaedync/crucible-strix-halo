// Standalone gfx1151 translation unit for inkling2_loop fused kernels and EXL3 mul1 K=2..8 dispatch.
// Compiles independently of engine/engine.hip (zero -fgpu-rdc, zero impact on Qwen4/FlashNext ISA).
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
