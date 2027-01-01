// Standalone gfx1151 translation unit for inkling2_loop fused kernels and EXL3 mul1 K=2..8 dispatch.
// Follows Crucible's MODULAR_BUILD + MODULAR_SKIP_SHARED_GLOBALS contract so it links cleanly
// alongside engine/engine.hip with zero duplicate symbols and zero -fgpu-rdc.
#ifndef MODULAR_BUILD
#define MODULAR_BUILD 1
#endif
#ifndef MODULAR_SKIP_SHARED_GLOBALS
#define MODULAR_SKIP_SHARED_GLOBALS 1
#endif

#define MODULAR_ABLATION_INPLACE_DEFINE 1
#include "gpu_forward.h"
#include "gpu_forward_graph.h"
#include "gpu_mtp_kernels.h"
#include "gpu_dflash_runtime.h"
#include "gpu_slot_batch.h"
#include "gpu_tree.h"

namespace crucible::inkling2 {

void RunInkling2TreeTu(const Inkling2DeviceWeights& dw, const dflash::Tree& tree,
                       const dflash::TreePaths& paths, Inkling2DeviceState& st,
                       Inkling2DeviceWorkspace& ws, Inkling2VerifyStaging& stage,
                       DFlashTapBuffer taps, hipStream_t stream) {
  EnqueueTreeGpu(dw, tree, paths, st, ws, stage, taps, stream);
}

void CommitInkling2TreeTu(Inkling2DeviceState& st, Inkling2VerifyStaging& stage, DFlashTapBuffer taps,
                          const dflash::TreePaths& paths, int last, hipStream_t stream) {
  CompactTreeGpu(st, stage, taps, paths, last, stream);
  CommitVerifyPrefix(st, stage, paths.depth[last] + 1, stream);
}

// CopyLogits exposes the entire target row even after a sparse draw. Reuse the normalized input saved by Score.
void RestoreInkling2LogitsTu(const Inkling2DeviceWeights& dw, Inkling2DeviceWorkspace& ws, int row, hipStream_t stream) {
  const float* input = ws.screen->scratch.x_saved + size_t(row) * dw.geom.hidden;
  ProjectInkling2Head(dw, input, 1, ws.logits + size_t(row) * dw.unembed.out_dim, ws, stream);
  HIP_OK(hipStreamSynchronize(stream));
}

// Explicit host entry points so the linker keeps every inkling2_loop and DSpark MTP kernel in the code object.
std::vector<float> RunInkling2ForwardTu(
    const Inkling2DeviceWeights& dw, const std::vector<int>& tokens,
    Inkling2DeviceState& st, Inkling2DeviceWorkspace& ws,
    bool bf16_act_rounding, hipStream_t stream,
    ForwardLogitsMode logits_mode, Inkling2MtpDeviceWorkspace* taps, Inkling2VerifyStaging* verify,
    DFlashTapBuffer capture, crucible::FamilyAblationPass abl) {
  return ForwardTokensGpu(dw, tokens, st, ws, bf16_act_rounding, nullptr, stream, logits_mode, 0, taps, verify, capture,
                          abl);
}

std::shared_ptr<Inkling2ForwardGraphs> CreateInkling2Graphs(const Inkling2DeviceWeights& dw) {
  return std::make_shared<Inkling2ForwardGraphs>(dw);
}

// Graph capture and replay of the same forward for 1..8 tokens (AR and verify).
std::vector<float> RunInkling2ForwardGraphTu(
    Inkling2ForwardGraphs& graphs, const Inkling2DeviceWeights& dw, const std::vector<int>& tokens,
    Inkling2DeviceState& st, Inkling2DeviceWorkspace& ws, bool bf16_act_rounding, hipStream_t stream,
    ForwardLogitsMode logits_mode, Inkling2MtpDeviceWorkspace* taps, Inkling2VerifyStaging* verify,
    DFlashTapBuffer capture, crucible::FamilyAblationPass abl) {
  return graphs.Forward(dw, tokens, st, ws, bf16_act_rounding, stream, logits_mode, taps, verify, capture, abl);
}

std::vector<float> RunInkling2SlotBatchTu(
    Inkling2ForwardGraphs& graphs,
    const Inkling2DeviceWeights& dw, const std::vector<int>& tokens,
    const std::vector<Inkling2DeviceState*>& slots, Inkling2DeviceWorkspace& ws,
    bool bf16_act_rounding, hipStream_t stream, DFlashTapBuffer capture, crucible::FamilyAblationPass abl) {
  return graphs.ForwardSlots(dw, tokens, slots, ws, bf16_act_rounding, stream, ForwardLogitsMode::kAllRows, capture,
                             abl);
}

void RunInkling2ForwardOnDeviceTu(
    Inkling2ForwardGraphs& graphs, const Inkling2DeviceWeights& dw, const std::vector<int>& tokens,
    Inkling2DeviceState& st, Inkling2DeviceWorkspace& ws, bool bf16_act_rounding, hipStream_t stream,
    ForwardLogitsMode logits_mode, Inkling2MtpDeviceWorkspace* taps, Inkling2VerifyStaging* verify,
    DFlashTapBuffer capture, crucible::FamilyAblationPass abl) {
  graphs.ForwardOnDevice(dw, tokens, st, ws, bf16_act_rounding, stream, logits_mode, taps, verify, capture, abl);
}

void RunInkling2SlotBatchOnDeviceTu(
    Inkling2ForwardGraphs& graphs,
    const Inkling2DeviceWeights& dw, const std::vector<int>& tokens,
    const std::vector<Inkling2DeviceState*>& slots, Inkling2DeviceWorkspace& ws,
    bool bf16_act_rounding, hipStream_t stream, DFlashTapBuffer capture, crucible::FamilyAblationPass abl) {
  graphs.ForwardSlotsOnDevice(dw, tokens, slots, ws, bf16_act_rounding, stream, ForwardLogitsMode::kAllRows, capture,
                              abl);
}

void RunInkling2VerifySlotBatchOnDeviceTu(
    const Inkling2DeviceWeights& dw, const std::vector<int>& tokens,
    const std::vector<Inkling2DeviceState*>& slots,
    const std::vector<Inkling2VerifyStaging*>& stagings, int kv_rows, const PackedVerifyRows* packed,
    Inkling2DeviceWorkspace& ws, bool bf16_act_rounding, hipStream_t stream,
    DFlashTapBuffer capture, crucible::FamilyAblationPass abl) {
  auto forward = [&](auto rows) {
    ForwardVerifySlotBatchOnDevice(dw, tokens, slots, stagings, rows, ws, bf16_act_rounding, stream, capture, abl);
  };
  if (packed) forward(*packed);
  else forward(kv_rows);
}

std::vector<int> SampleInkling2LogitsGpuTu(
    Inkling2DeviceWorkspace& ws, int n_rows, int vocab, int stride,
    const uint64_t* seeds, const uint64_t* positions, const float* temps, bool any_sampled,
    hipStream_t stream) {
  return SampleLogitsOnGpu(ws, n_rows, vocab, stride, seeds, positions, temps, any_sampled, stream);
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

// DFlash 2 drafter entry points (declared in dflash_device_state.h).
void CommitDFlashContextTu(const Inkling2DFlashDeviceWeights& w, const float* d_taps, int n, int pos0,
                           Inkling2DFlashDeviceState& st, Inkling2DFlashDeviceWorkspace& ws, hipStream_t stream) {
  CommitDFlashContextGpu(w, d_taps, n, pos0, st, ws, stream);
}

void ScatterDFlashTapsSlotsTu(const float* d_src_taps, const std::vector<float*>& dst_rows, int feat_width,
                              hipStream_t stream) {
  ScatterDFlashTapsSlotsGpu(d_src_taps, dst_rows, feat_width, stream);
}

std::vector<int> ProposeDFlashBlockTu(const Inkling2DFlashDeviceWeights& w, const DFlashTargetHead& head,
                                      Inkling2DeviceWorkspace* target_ws, const Inkling2DFlashDeviceState& st,
                                      Inkling2DFlashDeviceWorkspace& ws, int anchor_token, int pos,
                                      const DFlashProposeOptions& opt, hipStream_t stream) {
  return ProposeDFlashBlockGpu(w, head, target_ws, st, ws, anchor_token, pos, opt, stream);
}

std::vector<std::vector<int>> ProposeDFlashBatchTu(
    const Inkling2DFlashDeviceWeights& w, const DFlashTargetHead& head,
    Inkling2DeviceWorkspace* target_ws, const std::vector<DFlashBatchSlotReq>& reqs,
    Inkling2DFlashDeviceWorkspace& ws, hipStream_t stream, DFlashConfidence* confidence) {
  return ProposeDFlashBatchGpu(w, head, target_ws, reqs, ws, stream, confidence);
}

void CommitDFlashContextBatchTu(const Inkling2DFlashDeviceWeights& w, const float* d_taps,
                                const std::vector<DFlashBatchCommitReq>& reqs,
                                Inkling2DFlashDeviceWorkspace& ws, hipStream_t stream) {
  CommitDFlashContextBatchGpu(w, d_taps, reqs, ws, stream);
}

}  // namespace crucible::inkling2
