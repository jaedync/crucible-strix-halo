// Standalone gfx1151 translation unit for GLM-5.3-Flash (glm5_next) Wave32 HIP kernels.
// Follows Crucible's MODULAR_BUILD + MODULAR_SKIP_SHARED_GLOBALS contract: zero -fgpu-rdc, zero engine.hip include.
#ifndef MODULAR_BUILD
#define MODULAR_BUILD 1
#endif
#ifndef MODULAR_SKIP_SHARED_GLOBALS
#define MODULAR_SKIP_SHARED_GLOBALS 1
#endif

#define MODULAR_ABLATION_INPLACE_DEFINE 1
#include "gpu_model.h"

namespace crucible::glm5next {

void LaunchGlm5NextMhcDynamicCoeffs(
    const float* streams, const float* hc_fn, const float* hc_scale, const float* hc_base,
    int T, int m, int d, int sinkhorn_iters, float hc_eps, float rms_eps,
    float* out_h_pre, float* out_h_post, float* out_h_res, hipStream_t stream) {
  if (T <= 0) return;
  hipLaunchKernelGGL(Glm5NextMhcDynamicCoeffsKernel, dim3(static_cast<unsigned>(T)), dim3(256), 0, stream,
                     streams, hc_fn, hc_scale, hc_base, T, m, d, sinkhorn_iters, hc_eps, rms_eps,
                     out_h_pre, out_h_post, out_h_res);
}

void LaunchGlm5NextSinkhorn(const float* logits, int B, int m, int iters, float eps, float* out, hipStream_t stream) {
  if (B <= 0) return;
  hipLaunchKernelGGL(Glm5NextSinkhornKernel, dim3(static_cast<unsigned>(B)), dim3(32), 0, stream,
                     logits, B, m, iters, eps, out);
}

void LaunchGlm5NextMhcPreMix(const float* streams, const float* h_pre, int T, int m, int d, float* out,
                             hipStream_t stream) {
  if (T <= 0) return;
  hipLaunchKernelGGL(Glm5NextMhcPreMixKernel, dim3(static_cast<unsigned>(T)), dim3(256), 0, stream,
                     streams, h_pre, T, m, d, out);
}

void LaunchGlm5NextMhcPostResUpdate(const float* streams, const float* sublayer, const float* h_res,
                                    const float* h_post, int T, int m, int d, float* out_streams,
                                    hipStream_t stream) {
  if (T <= 0 || m <= 0) return;
  hipLaunchKernelGGL(Glm5NextMhcPostResUpdateKernel, dim3(static_cast<unsigned>(T * m)), dim3(256), 0, stream,
                     streams, sublayer, h_res, h_post, T, m, d, out_streams);
}

void LaunchGlm5NextKdaShortConvStep(const float* x, const float* conv_w, const float* conv_b,
                                    int channels, int kernel_size, bool apply_silu,
                                    float* conv_state, float* out, hipStream_t stream) {
  if (channels <= 0) return;
  const unsigned grid = static_cast<unsigned>((channels + 255) / 256);
  hipLaunchKernelGGL(Glm5NextKdaShortConvStepKernel, dim3(grid), dim3(256), 0, stream,
                     x, conv_w, conv_b, channels, kernel_size, apply_silu ? 1 : 0, conv_state, out);
}

void LaunchGlm5NextKdaLogDecay(const float* f, const float* a_log, const float* dt_bias,
                               int T, int n_heads, int head_dim, bool dt_bias_per_head,
                               float gate_lower_bound, float* out_log_decay, hipStream_t stream) {
  if (T <= 0 || n_heads <= 0 || head_dim <= 0) return;
  const size_t total = static_cast<size_t>(T) * static_cast<size_t>(n_heads) * static_cast<size_t>(head_dim);
  const unsigned grid = static_cast<unsigned>((total + 255u) / 256u);
  hipLaunchKernelGGL(Glm5NextKdaLogDecayKernel, dim3(grid), dim3(256), 0, stream,
                     f, a_log, dt_bias, T, n_heads, head_dim, dt_bias_per_head ? 1 : 0, gate_lower_bound,
                     out_log_decay);
}

void LaunchGlm5NextKdaDecodeStep(const float* q, const float* k, const float* v, const float* log_decay,
                                 const float* beta, int n_heads, int head_dim, float scale,
                                 float* state, float* out, hipStream_t stream) {
  if (n_heads <= 0) return;
  hipLaunchKernelGGL(Glm5NextKdaDecodeStepKernel, dim3(static_cast<unsigned>(n_heads)), dim3(128), 0, stream,
                     q, k, v, log_decay, beta, n_heads, head_dim, scale, state, out);
}

void LaunchGlm5NextKdaPrefill(const float* q, const float* k, const float* v, const float* log_decay,
                              const float* beta, int T, int n_heads, int head_dim, float scale,
                              float* state, float* out, hipStream_t stream) {
  if (n_heads <= 0 || T <= 0) return;
  hipLaunchKernelGGL(Glm5NextKdaPrefillKernel, dim3(static_cast<unsigned>(n_heads)), dim3(128), 0, stream,
                     q, k, v, log_decay, beta, T, n_heads, head_dim, scale, state, out);
}

void LaunchGlm5NextFp8LatentQuant(const float* c_kv, int T, int rank, uint8_t* out_codes, float* out_scales,
                                  hipStream_t stream) {
  if (T <= 0) return;
  hipLaunchKernelGGL(Glm5NextFp8LatentQuantKernel, dim3(static_cast<unsigned>(T)), dim3(256), 0, stream,
                     c_kv, T, rank, out_codes, out_scales);
}

void LaunchGlm5NextFp8LatentDequant(const uint8_t* codes, const float* scales, int T, int rank, float* out_c_kv,
                                    hipStream_t stream) {
  if (T <= 0) return;
  hipLaunchKernelGGL(Glm5NextFp8LatentDequantKernel, dim3(static_cast<unsigned>(T)), dim3(256), 0, stream,
                     codes, scales, T, rank, out_c_kv);
}

void LaunchGlm5NextMlaAbsorbedDecode(const float* q, const float* c_kv_f32, const uint8_t* c_kv_fp8,
                                     const float* c_kv_scales, const float* w_uk, const float* w_uv,
                                     const int* selected_indices, int n_sel,
                                     int n_heads, int qk_dim, int v_dim, int kv_lora_rank,
                                     float* out, hipStream_t stream) {
  if (n_heads <= 0 || n_sel <= 0) return;
  hipLaunchKernelGGL(Glm5NextMlaAbsorbedDecodeKernel, dim3(static_cast<unsigned>(n_heads)), dim3(256), 0, stream,
                     q, c_kv_f32, c_kv_fp8, c_kv_scales, w_uk, w_uv, selected_indices, n_sel,
                     n_heads, qk_dim, v_dim, kv_lora_rank, out);
}

void LaunchGlm5NextMlaDecompressed(const float* q, const float* c_kv_f32, const float* w_uk, const float* w_uv,
                                   const int* selected_indices, int n_sel,
                                   int n_heads, int qk_dim, int v_dim, int kv_lora_rank,
                                   float* out, hipStream_t stream) {
  if (n_heads <= 0 || n_sel <= 0) return;
  hipLaunchKernelGGL(Glm5NextMlaDecompressedKernel, dim3(static_cast<unsigned>(n_heads)), dim3(256), 0, stream,
                     q, c_kv_f32, w_uk, w_uv, selected_indices, n_sel, n_heads, qk_dim, v_dim, kv_lora_rank, out);
}

void LaunchGlm5NextDsaInterleavedRope(float* x, const int* positions, int B, int dim, float theta,
                                      hipStream_t stream) {
  if (B <= 0) return;
  hipLaunchKernelGGL(Glm5NextDsaInterleavedRopeKernel, dim3(static_cast<unsigned>(B)), dim3(128), 0, stream,
                     x, positions, B, dim, theta);
}

void LaunchGlm5NextDsaCompressBlocks(const float* k, const float* gate_scores, const float* ape,
                                     int seq_len, int kpool, int dim, float* out_pool, hipStream_t stream) {
  if (seq_len <= 0 || kpool <= 0 || dim <= 0) return;
  const int n_blocks = (seq_len + kpool - 1) / kpool;
  hipLaunchKernelGGL(Glm5NextDsaCompressBlocksKernel, dim3(static_cast<unsigned>(n_blocks)), dim3(128), 0, stream,
                     k, gate_scores, ape, seq_len, kpool, dim, out_pool);
}

void LaunchGlm5NextDsaScoreBlocks(const float* q_idx, const float* weights_proj, const float* k_pool,
                                  int n_blocks, int n_heads, int dim, float* out_scores, hipStream_t stream) {
  if (n_blocks <= 0) return;
  hipLaunchKernelGGL(Glm5NextDsaScoreBlocksKernel, dim3(static_cast<unsigned>(n_blocks)), dim3(256), 0, stream,
                     q_idx, weights_proj, k_pool, n_blocks, n_heads, dim, out_scores);
}

void LaunchGlm5NextDsaTopKSelect(const float* block_scores, int seq_len, int kpool, int index_topk,
                                 bool always_select_tail, Glm5NextDsaRadixScratch* scratch, int* out_sel_indices,
                                 int* out_n_sel, hipStream_t stream) {
  LaunchGlm5NextDsaTopKSelectImpl(block_scores, seq_len, kpool, index_topk, always_select_tail, scratch,
                                  out_sel_indices, out_n_sel, stream);
}

void LaunchGlm5NextRmsNorm(const float* x, const float* w, int T, int dim, float eps, float* out, hipStream_t stream) {
  if (T <= 0) return;
  hipLaunchKernelGGL(Glm5NextRmsNormKernel, dim3(static_cast<unsigned>(T)), dim3(256), 0, stream,
                     x, w, T, dim, eps, out);
}

void LaunchGlm5NextLinearBias(const float* w, const float* bias, const float* x,
                              int T, int out_dim, int in_dim, float* out, hipStream_t stream) {
  if (T <= 0 || out_dim <= 0) return;
  const dim3 grid(static_cast<unsigned>((out_dim + 7) / 8), static_cast<unsigned>(T));
  hipLaunchKernelGGL(Glm5NextLinearBiasKernel, grid, dim3(256), 0, stream, w, bias, x, T, out_dim, in_dim, out);
}

void LaunchGlm5NextClampedSwiGlu(const float* gate, const float* up, size_t n, float limit, float* out,
                                 hipStream_t stream) {
  if (n == 0) return;
  const unsigned grid = static_cast<unsigned>((n + 255u) / 256u);
  hipLaunchKernelGGL(Glm5NextClampedSwiGluKernel, dim3(grid), dim3(256), 0, stream, gate, up, n, limit, out);
}

void LaunchGlm5NextMoeRouterNoAuxTc(const float* logits, const float* correction_bias,
                                    int T, int n_experts, int top_k, int n_group, int topk_group,
                                    bool norm_topk_prob, float routed_scaling_factor,
                                    int* out_ids, float* out_weights, hipStream_t stream) {
  if (T <= 0) return;
  hipLaunchKernelGGL(Glm5NextMoeRouterNoAuxTcKernel, dim3(static_cast<unsigned>(T)), dim3(256), 0, stream,
                     logits, correction_bias, T, n_experts, top_k, n_group, topk_group,
                     norm_topk_prob ? 1 : 0, routed_scaling_factor, out_ids, out_weights);
}

void LaunchGlm5NextMoeCombine(const float* routed_out, const float* weights, const float* shared_out,
                              int T, int top_k, int hidden, float* out, hipStream_t stream) {
  if (T <= 0) return;
  hipLaunchKernelGGL(Glm5NextMoeCombineKernel, dim3(static_cast<unsigned>(T)), dim3(256), 0, stream,
                     routed_out, weights, shared_out, T, top_k, hidden, out);
}

void LaunchGlm5NextMtpConcatNorm(const float* e_next, const float* enorm, const float* h_prev, const float* hnorm,
                                 int T, int hidden, float eps, float* out_cat, hipStream_t stream) {
  if (T <= 0) return;
  hipLaunchKernelGGL(Glm5NextMtpConcatNormKernel, dim3(static_cast<unsigned>(T)), dim3(256), 0, stream,
                     e_next, enorm, h_prev, hnorm, T, hidden, eps, out_cat);
}

void LaunchGlm5NextVisionPatchEmbed3D(const float* pixels, const float* weight, const float* bias,
                                      int in_channels, int temporal_patch, int patch_size,
                                      int grid_h, int grid_w, int hidden, float* out, hipStream_t stream) {
  const int n_patches = grid_h * grid_w;
  if (n_patches <= 0 || hidden <= 0) return;
  const dim3 grid(static_cast<unsigned>((hidden + 7) / 8), static_cast<unsigned>(n_patches));
  hipLaunchKernelGGL(Glm5NextVisionPatchEmbed3DKernel, grid, dim3(256), 0, stream,
                     pixels, weight, bias, in_channels, temporal_patch, patch_size, grid_h, grid_w, hidden, out);
}

void LaunchGlm5NextVisionQkvNorm2DRope(const float* qkv, const float* q_norm, const float* k_norm,
                                       int grid_h, int grid_w, int num_heads, int head_dim,
                                       float rms_eps, float rope_theta,
                                       float* out_q, float* out_k, float* out_v, hipStream_t stream) {
  const int blocks = grid_h * grid_w * num_heads;
  if (blocks <= 0) return;
  hipLaunchKernelGGL(Glm5NextVisionQkvNorm2DRopeKernel, dim3(static_cast<unsigned>(blocks)), dim3(64), 0, stream,
                     qkv, q_norm, k_norm, grid_h, grid_w, num_heads, head_dim, rms_eps, rope_theta,
                     out_q, out_k, out_v);
}

void LaunchGlm5NextVisionBidirectionalAttn(const float* q, const float* k, const float* v,
                                           int N, int num_heads, int head_dim, float* out, hipStream_t stream) {
  const int blocks = N * num_heads;
  if (blocks <= 0) return;
  hipLaunchKernelGGL(Glm5NextVisionBidirectionalAttnKernel, dim3(static_cast<unsigned>(blocks)), dim3(128), 0, stream,
                     q, k, v, N, num_heads, head_dim, out);
}

void LaunchGlm5NextVisionSpatialGather(const float* normed, int grid_h, int grid_w, int merge_size, int hidden,
                                       float* out_merged, hipStream_t stream) {
  const int blocks = (grid_h / merge_size) * (grid_w / merge_size);
  if (blocks <= 0) return;
  hipLaunchKernelGGL(Glm5NextVisionSpatialGatherKernel, dim3(static_cast<unsigned>(blocks)), dim3(256), 0, stream,
                     normed, grid_h, grid_w, merge_size, hidden, out_merged);
}

void LaunchGlm5NextLayerNorm(const float* x, const float* w, const float* b,
                             int T, int dim, float eps, float* out, hipStream_t stream) {
  if (T <= 0) return;
  hipLaunchKernelGGL(Glm5NextLayerNormKernel, dim3(static_cast<unsigned>(T)), dim3(256), 0, stream,
                     x, w, b, T, dim, eps, out);
}

void LaunchGlm5NextAddInplace(float* dst, const float* src, size_t n, hipStream_t stream) {
  if (n == 0) return;
  const unsigned grid = static_cast<unsigned>((n + 255u) / 256u);
  hipLaunchKernelGGL(Glm5NextAddInplaceKernel, dim3(grid), dim3(256), 0, stream, dst, src, n);
}

std::vector<float> RunGlm5NextForwardTu(const Glm5NextDeviceWeights& dw, const std::vector<int>& tokens,
                                        const std::vector<float>* image_embeds, const std::vector<int>* image_slot_map,
                                        Glm5NextDeviceState& st, Glm5NextDeviceWorkspace& ws, bool last_row_only,
                                        bool warm_mtp, hipStream_t stream,
                                        const Glm5NextKdaRollbackBuffer* verify_snap,
                                        crucible::FamilyAblationPass abl) {
  return Glm5NextForwardTokensGpu(dw, tokens, image_embeds, image_slot_map, st, ws, last_row_only, warm_mtp, stream,
                                  verify_snap, abl);
}

std::vector<int> RunGlm5NextForwardArgmaxTu(const Glm5NextDeviceWeights& dw, const std::vector<int>& tokens,
                                            const std::vector<float>* image_embeds,
                                            const std::vector<int>* image_slot_map, Glm5NextDeviceState& st,
                                            Glm5NextDeviceWorkspace& ws, bool last_row_only, bool warm_mtp,
                                            hipStream_t stream, const Glm5NextKdaRollbackBuffer* verify_snap,
                                            crucible::FamilyAblationPass abl) {
  return Glm5NextForwardTokensArgmaxGpu(dw, tokens, image_embeds, image_slot_map, st, ws, last_row_only, warm_mtp,
                                        stream, verify_snap, abl);
}

std::vector<float> RunGlm5NextBatchedDecodeTu(const Glm5NextDeviceWeights& dw,
                                              const std::vector<Glm5NextDeviceState*>& states,
                                              const std::vector<int>& tokens, Glm5NextDeviceWorkspace& ws,
                                              bool warm_mtp, hipStream_t stream, crucible::FamilyAblationPass abl) {
  return Glm5NextForwardBatchedDecodeGpu(dw, states, tokens, ws, warm_mtp, stream, abl);
}

std::vector<int> RunGlm5NextBatchedDecodeArgmaxTu(const Glm5NextDeviceWeights& dw,
                                                  const std::vector<Glm5NextDeviceState*>& states,
                                                  const std::vector<int>& tokens, Glm5NextDeviceWorkspace& ws,
                                                  bool warm_mtp, hipStream_t stream,
                                                  crucible::FamilyAblationPass abl) {
  return Glm5NextForwardBatchedDecodeArgmaxGpu(dw, states, tokens, ws, warm_mtp, stream, abl);
}

std::vector<float> RunGlm5NextBatchedVerifyTu(
    const Glm5NextDeviceWeights& dw, const std::vector<Glm5NextDeviceState*>& states,
    const std::vector<std::vector<int>>& tokens_per_slot,
    const std::vector<const Glm5NextKdaRollbackBuffer*>& verify_snaps, Glm5NextDeviceWorkspace& ws,
    hipStream_t stream, crucible::FamilyAblationPass abl) {
  return Glm5NextForwardBatchedVerifyGpu(dw, states, tokens_per_slot, verify_snaps, ws, stream, abl);
}

std::vector<int> RunGlm5NextBatchedVerifyArgmaxTu(
    const Glm5NextDeviceWeights& dw, const std::vector<Glm5NextDeviceState*>& states,
    const std::vector<std::vector<int>>& tokens_per_slot,
    const std::vector<const Glm5NextKdaRollbackBuffer*>& verify_snaps, Glm5NextDeviceWorkspace& ws,
    hipStream_t stream, crucible::FamilyAblationPass abl) {
  return Glm5NextForwardBatchedVerifyArgmaxGpu(dw, states, tokens_per_slot, verify_snaps, ws, stream, abl);
}

std::vector<float> RunGlm5NextVisionTu(const Glm5NextDeviceWeights& dw, const float* h_pixels_cthw, int grid_h,
                                       int grid_w, Glm5NextDeviceWorkspace& ws, hipStream_t stream) {
  return Glm5NextEncodeVisionGpu(dw, h_pixels_cthw, grid_h, grid_w, ws, stream);
}

Glm5NextMtpDraftResult RunGlm5NextMtpDraftTu(const Glm5NextDeviceWeights& dw, Glm5NextDeviceState& st,
                                            int anchor_token, Glm5NextDeviceWorkspace& ws, hipStream_t stream) {
  return Glm5NextProposeMtpDraftGpu(dw, st, anchor_token, ws, stream);
}

std::vector<int> RunGlm5NextMtpDraftChainTu(const Glm5NextDeviceWeights& dw, Glm5NextDeviceState& st,
                                            int anchor_token, int max_drafts, Glm5NextDeviceWorkspace& ws,
                                            hipStream_t stream) {
  return Glm5NextProposeMtpDraftChainGpu(dw, st, anchor_token, max_drafts, ws, stream);
}

Glm5NextMtpDraftChainResult RunGlm5NextMtpDraftChainProbsTu(const Glm5NextDeviceWeights& dw, Glm5NextDeviceState& st,
                                                            int anchor_token, int max_drafts,
                                                            Glm5NextDeviceWorkspace& ws, bool compute_probs,
                                                            hipStream_t stream, DraftSelector* selector,
                                                            const float* early_stop_floors) {
  return Glm5NextProposeMtpDraftChainWithProbsGpu(dw, st, anchor_token, max_drafts, ws, compute_probs, stream, selector,
                                                  early_stop_floors);
}

std::vector<std::vector<int>> RunGlm5NextMtpDraftBatchChainTu(
    const Glm5NextDeviceWeights& dw, const std::vector<Glm5NextDeviceState*>& states,
    const std::vector<int>& anchor_tokens, int max_drafts, Glm5NextDeviceWorkspace& ws, hipStream_t stream) {
  return Glm5NextProposeMtpDraftBatchChainGpu(dw, states, anchor_tokens, max_drafts, ws, stream);
}

Glm5NextMtpDraftBatchChainResult RunGlm5NextMtpDraftBatchChainProbsTu(
    const Glm5NextDeviceWeights& dw, const std::vector<Glm5NextDeviceState*>& states,
    const std::vector<int>& anchor_tokens, int max_drafts, Glm5NextDeviceWorkspace& ws, bool compute_probs,
    hipStream_t stream, DraftSelectors selectors) {
  return Glm5NextProposeMtpDraftBatchChainWithProbsGpu(dw, states, anchor_tokens, max_drafts, ws, compute_probs,
                                                       stream, selectors);
}

void RunGlm5NextWarmAcceptedMtpTu(const Glm5NextDeviceWeights& dw, Glm5NextDeviceState& st, int accepted_tok,
                                  int mtp_pos, Glm5NextDeviceWorkspace& ws, hipStream_t stream) {
  Glm5NextWarmAcceptedMtpGpu(dw, st, accepted_tok, mtp_pos, ws, stream);
}

void RunGlm5NextWarmAcceptedMtpBatchTu(const Glm5NextDeviceWeights& dw, Glm5NextDeviceState& st,
                                       const int* accepted_toks, int count, int mtp_pos0,
                                       Glm5NextDeviceWorkspace& ws, hipStream_t stream, int anchor_tok,
                                       int trunk_row_offset) {
  Glm5NextWarmAcceptedMtpBatchGpu(dw, st, accepted_toks, count, mtp_pos0, ws, stream, anchor_tok, trunk_row_offset);
}

void RunGlm5NextWarmAcceptedMtpMultiSlotTu(const Glm5NextDeviceWeights& dw,
                                           const std::vector<Glm5NextMtpWarmSlot>& slots, Glm5NextDeviceWorkspace& ws,
                                           hipStream_t stream, bool sync_stream) {
  Glm5NextWarmAcceptedMtpMultiSlotGpu(dw, slots, ws, stream, sync_stream);
}

void RunGlm5NextWarmMtpFromLastHiddenTu(const Glm5NextDeviceWeights& dw, Glm5NextDeviceState& st, int next_tok,
                                       int mtp_pos, Glm5NextDeviceWorkspace& ws, hipStream_t stream) {
  Glm5NextWarmMtpFromLastHiddenGpu(dw, st, next_tok, mtp_pos, ws, stream);
}

void RunGlm5NextRestoreVerifyStepTu(const Glm5NextKdaRollbackBuffer& rb, int step_idx, Glm5NextDeviceState& st,
                                   const float* trunk_h_at_step, hipStream_t stream) {
  Glm5NextRestoreVerifyStepGpu(rb, step_idx, st, trunk_h_at_step, stream);
}

void RunGlm5NextInitDraftHeadQ2Tu(Glm5NextDeviceWeights& dw, size_t host_free, hipStream_t stream) {
  InitGlm5NextDraftHeadQ2Gpu(dw, host_free, stream);
}

void RunGlm5NextCopyKvPageRowsTu(const Glm5NextUnifiedKvSlab& slab, int32_t dst_pid, int dst_slot,
                                 int32_t src_pid, int src_slot, int row_count, bool include_mtp,
                                 hipStream_t stream) {
  Glm5NextCopyKvPageRowsGpu(slab, dst_pid, dst_slot, src_pid, src_slot, row_count, include_mtp, stream);
}

void RunGlm5NextSerializeKvPageTu(const Glm5NextUnifiedKvSlab& slab, int32_t gpu_pid, uint8_t* flat_dev_buf,
                                  bool load_from_flat, hipStream_t stream) {
  Glm5NextSerializeKvPageGpu(slab, gpu_pid, flat_dev_buf, load_from_flat, stream);
}

// Kernel-table anchor referenced by glm5next_ffi.hip so the linker retains every glm5next gfx1151 kernel
// inside libcrucible_glm5next.so for kernel_regs.py zero-spill verification and runtime dispatch.
const void* Glm5NextKernelTableAnchor() noexcept {
  static const void* const kTable[] = {
      reinterpret_cast<const void*>(&LaunchGlm5NextMhcDynamicCoeffs),
      reinterpret_cast<const void*>(&LaunchGlm5NextSinkhorn),
      reinterpret_cast<const void*>(&LaunchGlm5NextMhcPreMix),
      reinterpret_cast<const void*>(&LaunchGlm5NextMhcPostResUpdate),
      reinterpret_cast<const void*>(&LaunchGlm5NextKdaShortConvStep),
      reinterpret_cast<const void*>(&LaunchGlm5NextKdaLogDecay),
      reinterpret_cast<const void*>(&LaunchGlm5NextKdaDecodeStep),
      reinterpret_cast<const void*>(&LaunchGlm5NextKdaPrefill),
      reinterpret_cast<const void*>(&LaunchGlm5NextFp8LatentQuant),
      reinterpret_cast<const void*>(&LaunchGlm5NextFp8LatentDequant),
      reinterpret_cast<const void*>(&LaunchGlm5NextMlaAbsorbedDecode),
      reinterpret_cast<const void*>(&LaunchGlm5NextMlaDecompressed),
      reinterpret_cast<const void*>(&LaunchGlm5NextDsaInterleavedRope),
      reinterpret_cast<const void*>(&LaunchGlm5NextDsaCompressBlocks),
      reinterpret_cast<const void*>(&LaunchGlm5NextDsaScoreBlocks),
      reinterpret_cast<const void*>(&LaunchGlm5NextDsaTopKSelect),
      reinterpret_cast<const void*>(&LaunchGlm5NextRmsNorm),
      reinterpret_cast<const void*>(&LaunchGlm5NextLinearBias),
      reinterpret_cast<const void*>(&LaunchGlm5NextClampedSwiGlu),
      reinterpret_cast<const void*>(&LaunchGlm5NextMoeRouterNoAuxTc),
      reinterpret_cast<const void*>(&LaunchGlm5NextMoeCombine),
      reinterpret_cast<const void*>(&LaunchGlm5NextMtpConcatNorm),
      reinterpret_cast<const void*>(&LaunchGlm5NextVisionPatchEmbed3D),
      reinterpret_cast<const void*>(&LaunchGlm5NextVisionQkvNorm2DRope),
      reinterpret_cast<const void*>(&LaunchGlm5NextVisionBidirectionalAttn),
      reinterpret_cast<const void*>(&LaunchGlm5NextVisionSpatialGather),
      reinterpret_cast<const void*>(&LaunchGlm5NextLayerNorm),
      reinterpret_cast<const void*>(&LaunchGlm5NextAddInplace),
      reinterpret_cast<const void*>(&RunGlm5NextForwardTu),
      reinterpret_cast<const void*>(&RunGlm5NextForwardArgmaxTu),
      reinterpret_cast<const void*>(&RunGlm5NextBatchedDecodeTu),
      reinterpret_cast<const void*>(&RunGlm5NextBatchedDecodeArgmaxTu),
      reinterpret_cast<const void*>(&RunGlm5NextBatchedVerifyTu),
      reinterpret_cast<const void*>(&RunGlm5NextBatchedVerifyArgmaxTu),
      reinterpret_cast<const void*>(&RunGlm5NextVisionTu),
      reinterpret_cast<const void*>(&RunGlm5NextMtpDraftTu),
      reinterpret_cast<const void*>(&RunGlm5NextMtpDraftChainTu),
      reinterpret_cast<const void*>(&RunGlm5NextMtpDraftChainProbsTu),
      reinterpret_cast<const void*>(&RunGlm5NextMtpDraftBatchChainTu),
      reinterpret_cast<const void*>(&RunGlm5NextMtpDraftBatchChainProbsTu),
      reinterpret_cast<const void*>(&RunGlm5NextWarmAcceptedMtpTu),
      reinterpret_cast<const void*>(&RunGlm5NextWarmAcceptedMtpBatchTu),
      reinterpret_cast<const void*>(&RunGlm5NextWarmAcceptedMtpMultiSlotTu),
      reinterpret_cast<const void*>(&RunGlm5NextWarmMtpFromLastHiddenTu),
      reinterpret_cast<const void*>(&RunGlm5NextRestoreVerifyStepTu),
      reinterpret_cast<const void*>(&RunGlm5NextInitDraftHeadQ2Tu),
      reinterpret_cast<const void*>(&RunGlm5NextCopyKvPageRowsTu),
      reinterpret_cast<const void*>(&RunGlm5NextSerializeKvPageTu),
  };
  return kTable;
}

}  // namespace crucible::glm5next
