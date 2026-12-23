// SPDX-License-Identifier: Apache-2.0
// Standalone gfx1151 translation unit for Meta Muse-Glimmer-1.5-30B target and DFlash2 kernels.
// Compiles cleanly under MODULAR_BUILD + MODULAR_SKIP_SHARED_GLOBALS without -fgpu-rdc.
#ifndef MODULAR_BUILD
#define MODULAR_BUILD 1
#endif
#ifndef MODULAR_SKIP_SHARED_GLOBALS
#define MODULAR_SKIP_SHARED_GLOBALS 1
#endif

#include "gpu_forward.h"

namespace crucible::muse_glimmer {

std::vector<float> RunMuseForwardTu(
    const MuseDeviceWeights& dw, std::span<const int> tokens, MuseDeviceState& st, MuseDeviceWorkspace& ws,
    bool bf16_act, hipStream_t stream, ForwardLogitsMode logits_mode,
    MuseVerifyStaging* stage, MuseDFlashTapBuffer taps, const dflash::TreePaths* tree, bool force_exact) {
  return ForwardTokensGpu(dw, tokens, st, ws, bf16_act, stream, logits_mode, stage, taps, tree, force_exact);
}

void RunMuseForwardOnDeviceTu(
    const MuseDeviceWeights& dw, std::span<const int> tokens, MuseDeviceState& st, MuseDeviceWorkspace& ws,
    bool bf16_act, hipStream_t stream, ForwardLogitsMode logits_mode,
    MuseVerifyStaging* stage, MuseDFlashTapBuffer taps, const dflash::TreePaths* tree, bool force_exact) {
  EnqueueMuseForwardSingle(dw, tokens, st, ws, bf16_act, stream, logits_mode, stage, taps, tree, force_exact);
}

void RunMuseForwardSlotsOnDeviceTu(
    const MuseDeviceWeights& dw, std::span<const int> tokens,
    const std::vector<MuseDeviceState*>& slots, const std::vector<MuseVerifyStaging*>& stagings,
    int rows_per_slot, MuseDeviceWorkspace& ws, bool bf16_act, hipStream_t stream,
    MuseDFlashTapBuffer taps, const std::vector<dflash::TreePaths>* trees, bool force_exact) {
  EnqueueMuseForwardSlots(dw, tokens, slots, stagings, rows_per_slot, ws, bf16_act, stream, taps, trees, force_exact);
}

void CompactMuseTreeTu(MuseDeviceState& st, MuseVerifyStaging& stage, MuseDFlashTapBuffer taps,
                       int tap_row_base, const dflash::TreePaths& paths, int last, hipStream_t stream) {
  CompactTreeGpu(st, stage, taps, tap_row_base, paths, last, stream);
}

void CommitMuseVerifyPrefixTu(MuseDeviceState& st, MuseVerifyStaging& stage, int keep, hipStream_t stream) {
  CommitVerifyPrefixGpu(st, stage, keep, stream);
}

std::vector<int> SampleMuseLogitsGpuTu(
    MuseDeviceWorkspace& ws, int n_rows, int vocab, int stride,
    const uint64_t* seeds, const uint64_t* positions, const float* temps, bool any_sampled,
    hipStream_t stream) {
  return SampleMuseLogitsGpu(ws, n_rows, vocab, stride, seeds, positions, temps, any_sampled, stream);
}

void CommitMuseDFlashContextTu(const MuseDFlashDeviceWeights& w, const float* d_taps, int n, int pos0,
                               MuseDFlashDeviceState& st, MuseDFlashDeviceWorkspace& ws, hipStream_t stream) {
  CommitDFlashContextGpu(w, d_taps, n, pos0, st, ws, stream);
}

void ScatterMuseDFlashTapsSlotsTu(const float* d_src_taps, const std::vector<float*>& dst_rows,
                                  int feat_width, hipStream_t stream) {
  ScatterDFlashTapsSlotsGpu(d_src_taps, dst_rows, feat_width, stream);
}

void CommitMuseDFlashContextBatchTu(const MuseDFlashDeviceWeights& w, const float* d_taps,
                                    const std::vector<DFlashBatchCommitReq>& reqs,
                                    MuseDFlashDeviceWorkspace& ws, hipStream_t stream) {
  CommitDFlashContextBatchGpu(w, d_taps, reqs, ws, stream);
}

std::vector<int> ProposeMuseDFlashBlockTu(
    const MuseDFlashDeviceWeights& w, const MuseDeviceWeights& target, MuseDeviceWorkspace* target_ws,
    const MuseDFlashDeviceState& st, MuseDFlashDeviceWorkspace& ws, int anchor_token, int pos,
    const DFlashProposeOptions& opt, hipStream_t stream) {
  return ProposeDFlashBlockGpu(w, target, target_ws, st, ws, anchor_token, pos, opt, stream);
}

std::vector<std::vector<int>> ProposeMuseDFlashBatchTu(
    const MuseDFlashDeviceWeights& w, const MuseDeviceWeights& target, MuseDeviceWorkspace* target_ws,
    const std::vector<DFlashBatchSlotReq>& reqs, MuseDFlashDeviceWorkspace& ws, hipStream_t stream,
    std::vector<std::vector<int>>* out_cand_ids, std::vector<std::vector<float>>* out_q_rows) {
  return ProposeDFlashBatchGpu(w, target, target_ws, reqs, ws, stream, out_cand_ids, out_q_rows);
}

}  // namespace crucible::muse_glimmer
