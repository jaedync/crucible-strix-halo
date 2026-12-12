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
#include "gpu_mtp_kernels.h"

namespace crucible::inkling2 {

// Explicit host entry points so the linker keeps every inkling2_loop and DSpark MTP kernel in the code object.
std::vector<float> RunInkling2ForwardTu(
    const Inkling2DeviceWeights& dw, const std::vector<int>& tokens,
    Inkling2DeviceState& st, Inkling2DeviceWorkspace& ws,
    bool bf16_act_rounding, hipStream_t stream,
    ForwardLogitsMode logits_mode, Inkling2MtpDeviceWorkspace* taps, Inkling2VerifyStaging* verify) {
  return ForwardTokensGpu(dw, tokens, st, ws, bf16_act_rounding, nullptr, stream, logits_mode, 0, taps, verify);
}

void CommitInkling2PrefixTu(Inkling2DeviceState& st, Inkling2VerifyStaging& stage, int keep, hipStream_t stream) {
  CommitVerifyPrefix(st, stage, keep, stream);
}

void RunInkling2MtpWarmTu(
    const Inkling2MtpDeviceWeights& dw, int n_tokens,
    Inkling2MtpDeviceState& st, Inkling2MtpDeviceWorkspace& ws,
    Inkling2DeviceWorkspace* exl3_ws, hipStream_t stream) {
  WarmMtpContextGpu(dw, ws.taps, n_tokens, st, ws, exl3_ws, stream);
}

MtpProposal RunInkling2MtpProposeTu(
    const Inkling2MtpDeviceWeights& dw, const Inkling2MtpDeviceState& st, int anchor_token_id,
    const Inkling2DeviceWeights& target,
    Inkling2MtpDeviceWorkspace& ws, Inkling2DeviceWorkspace* exl3_ws,
    bool capture_step_logits, hipStream_t stream, int max_drafts) {
  const auto* anchor = DraftAnchor(target, anchor_token_id, ws, stream);
  return ProposeMtpBlockGpu(dw, st, anchor_token_id, anchor, target.unembed, target.geom.final_logit_softcap,
                            ws, exl3_ws, capture_step_logits, stream, max_drafts);
}

}  // namespace crucible::inkling2
