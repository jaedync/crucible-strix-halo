// Standalone gfx1151 translation unit for DeepSeek-V4.1-Flash (deepseek_v41) Wave32 HIP kernels
// and full GPU model orchestrator. Zero -fgpu-rdc, zero engine.hip include.
#ifndef MODULAR_BUILD
#define MODULAR_BUILD 1
#endif
#ifndef MODULAR_SKIP_SHARED_GLOBALS
#define MODULAR_SKIP_SHARED_GLOBALS 1
#endif

#include "gpu_model.h"

#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace crucible::deepseekv41 {

namespace {
inline void CheckHipLaunch(const char* op) {
  const hipError_t err = hipGetLastError();
  if (err != hipSuccess) {
    throw std::runtime_error(std::string("deepseek_v41 hip launch failed (") + op + "): " + hipGetErrorString(err));
  }
}
}  // namespace

void LaunchDsv41RmsNorm(const float* x, const float* w, int rows, int dim, float eps, float* out, hipStream_t stream) {
  if (rows <= 0 || dim <= 0) return;
  hipLaunchKernelGGL(Dsv41RmsNormKernel, dim3(static_cast<unsigned>(rows)), dim3(256), 0, stream,
                     x, w, rows, dim, eps, 0, out);
  CheckHipLaunch("RmsNorm");
}

void LaunchDsv41HcMixesSinkhorn(const float* streams, const float* hc_fn, const float* hc_scale, const float* hc_base,
                                int rows, int hc, int dim, int sinkhorn_iters, float hc_eps, float norm_eps,
                                float* out_pre, float* out_post, float* out_comb, hipStream_t stream) {
  if (rows <= 0) return;
  if (hc <= 0 || hc > 4 || dim <= 0 || sinkhorn_iters <= 0) {
    throw std::invalid_argument("deepseek_v41 gpu: invalid HC dimensions for HcMixesSinkhorn");
  }
  hipLaunchKernelGGL(Dsv41HcMixesSinkhornKernel, dim3(static_cast<unsigned>(rows)), dim3(256), 0, stream,
                     streams, hc_fn, hc_scale, hc_base, rows, hc, dim, sinkhorn_iters, hc_eps, norm_eps, out_pre,
                     out_post, out_comb);
  CheckHipLaunch("HcMixesSinkhorn");
}

void LaunchDsv41HcPreMix(const float* streams, const float* pre_mix, int rows, int hc, int dim, float* out,
                         hipStream_t stream) {
  if (rows <= 0) return;
  if (hc <= 0 || dim <= 0) throw std::invalid_argument("deepseek_v41 gpu: invalid HcPreMix dims");
  hipLaunchKernelGGL(Dsv41HcPreMixKernel, dim3(static_cast<unsigned>(rows)), dim3(256), 0, stream,
                     streams, pre_mix, rows, hc, dim, 0, out);
  CheckHipLaunch("HcPreMix");
}

void LaunchDsv41HcPostRes(const float* sublayer, const float* residual, const float* post, const float* comb, int rows,
                          int hc, int dim, float* out_streams, hipStream_t stream) {
  if (rows <= 0 || hc <= 0) return;
  if (dim <= 0) throw std::invalid_argument("deepseek_v41 gpu: invalid HcPostRes dim");
  hipLaunchKernelGGL(Dsv41HcPostResKernel, dim3(static_cast<unsigned>(rows * hc)), dim3(256), 0, stream,
                     sublayer, residual, post, comb, rows, hc, dim, 0, out_streams);
  CheckHipLaunch("HcPostRes");
}

void LaunchDsv41RopeAdjacent(float* x, const double* freqs, const int* positions, int rows, int n_heads, int head_dim,
                             int rope_dim, bool inverse, hipStream_t stream) {
  if (rows <= 0 || n_heads <= 0) return;
  if (head_dim <= 0 || rope_dim <= 0 || rope_dim > head_dim || (rope_dim % 2) != 0) {
    throw std::invalid_argument("deepseek_v41 gpu: invalid RopeAdjacent dims");
  }
  hipLaunchKernelGGL(Dsv41RopeAdjacentKernel, dim3(static_cast<unsigned>(rows * n_heads)), dim3(128), 0, stream,
                     x, freqs, positions, rows, n_heads, head_dim, rope_dim, inverse ? 1 : 0, 0);
  CheckHipLaunch("RopeAdjacent");
}

void LaunchDsv41CompressorPool(const float* kv_in, const float* score_in, const float* norm_w, int n_groups, int ratio,
                               int head_dim, float eps, float* out, hipStream_t stream) {
  if (n_groups <= 0) return;
  if (ratio <= 0 || head_dim <= 0) throw std::invalid_argument("deepseek_v41 gpu: invalid CompressorPool dims");
  hipLaunchKernelGGL(Dsv41CompressorPoolKernel, dim3(static_cast<unsigned>(n_groups)), dim3(256), 0, stream,
                     kv_in, score_in, norm_w, n_groups, ratio, head_dim, eps, 0, out);
  CheckHipLaunch("CompressorPool");
}

void LaunchDsv41SparseAttn(const float* q, const float* kv_bank, const float* attn_sink, const int* topk_idxs, int rows,
                           int n_heads, int head_dim, int n_topk, float scale, float* out, hipStream_t stream) {
  if (rows <= 0 || n_heads <= 0) return;
  if (head_dim <= 0 || head_dim > 512 || n_topk < 0) {
    throw std::invalid_argument("deepseek_v41 gpu: invalid SparseAttn dims (head_dim must be in 1..512)");
  }
  hipLaunchKernelGGL(Dsv41SparseAttnKernel, dim3(static_cast<unsigned>(rows * n_heads)), dim3(256), 0, stream,
                     q, kv_bank, attn_sink, topk_idxs, rows, n_heads, head_dim, n_topk, scale, out);
  CheckHipLaunch("SparseAttn");
}

void LaunchDsv41IndexerScore(const float* q_idx, const float* head_w, const uint16_t* k_cache, const int* comp_lens,
                             const uint8_t* cand_mask, int rows, int end_comp, int n_heads, int head_dim,
                             float* out_scores, hipStream_t stream) {
  if (rows <= 0 || end_comp <= 0) return;
  if (n_heads <= 0 || head_dim <= 0) throw std::invalid_argument("deepseek_v41 gpu: invalid IndexerScore dims");
  hipLaunchKernelGGL(Dsv41IndexerScoreKernel, dim3(static_cast<unsigned>(end_comp), static_cast<unsigned>(rows)),
                     dim3(256), 0, stream, q_idx, head_w, k_cache, comp_lens, cand_mask, rows, end_comp, n_heads,
                     head_dim, 1.0f, out_scores);
  CheckHipLaunch("IndexerScore");
}

void LaunchDsv41CandidateBlockMax(const float* scores, const int* comp_lens, int rows, int end_comp, int block_size,
                                  float* out_bscores, hipStream_t stream) {
  if (rows <= 0 || end_comp <= 0 || block_size <= 0) return;
  const int num_blocks = (end_comp + block_size - 1) / block_size;
  const unsigned gx = static_cast<unsigned>((num_blocks + 255) / 256);
  hipLaunchKernelGGL(Dsv41CandidateBlockMaxKernel, dim3(gx, static_cast<unsigned>(rows)), dim3(256), 0, stream,
                     scores, comp_lens, rows, end_comp, block_size, out_bscores);
  CheckHipLaunch("CandidateBlockMax");
}

void LaunchDsv41EngramGate(float* streams, const float* key, const float* value, const float* q_weight,
                           const float* k_weight, const uint8_t* token_mask, int rows, int hc, int dim, float eps,
                           hipStream_t stream) {
  if (rows <= 0 || hc <= 0) return;
  if (dim <= 0) throw std::invalid_argument("deepseek_v41 gpu: invalid EngramGate dim");
  hipLaunchKernelGGL(Dsv41EngramGateKernel, dim3(static_cast<unsigned>(rows * hc)), dim3(256), 0, stream,
                     streams, key, value, q_weight, k_weight, token_mask, rows, hc, dim, eps, 0);
  CheckHipLaunch("EngramGate");
}

void LaunchDsv41MoeGate(const float* logits, const float* bias, const float* bias_vl, const uint8_t* image_mask,
                        int rows, int n_experts, int topk, float gate_temp, float route_scale, bool norm_topk_prob,
                        int* out_indices, float* out_weights, hipStream_t stream) {
  if (rows <= 0) return;
  if (n_experts <= 0 || n_experts > 512 || topk <= 0 || topk > n_experts || !(gate_temp > 0.0f)) {
    throw std::invalid_argument("deepseek_v41 gpu: invalid MoeGate parameters");
  }
  hipLaunchKernelGGL(Dsv41MoeGateKernel, dim3(static_cast<unsigned>(rows)), dim3(256), 0, stream,
                     logits, bias, bias_vl, image_mask, rows, n_experts, topk, topk, gate_temp, route_scale,
                     (norm_topk_prob && topk > 1) ? 1 : 0, /*scoring_mode=*/0, out_indices, out_weights);
  CheckHipLaunch("MoeGate");
}

void LaunchDsv41SwigluClamped(const float* gate, const float* up, const float* route_w, int rows, int inter_dim,
                              float limit, float* out, hipStream_t stream) {
  if (rows <= 0 || inter_dim <= 0) return;
  const unsigned gx = static_cast<unsigned>((inter_dim + 255) / 256);
  const unsigned gy = ClampGridDimY(static_cast<size_t>(rows));
  hipLaunchKernelGGL(Dsv41SwigluClampedKernel, dim3(gx, gy), dim3(256), 0, stream,
                     gate, up, route_w, rows, inter_dim, limit, 0, out);
  CheckHipLaunch("SwigluClamped");
}

void LaunchDsv41Exl3Linear(const uint32_t* tiles, const __half* in_scale, const __half* out_scale, const float* src,
                           __half* xh_scratch, float* partial_scratch, int rows, int in_dim, int out_dim, int k,
                           float* dst, hipStream_t stream) {
  if (rows <= 0) return;
  if (in_dim <= 0 || out_dim <= 0 || (in_dim % 128) != 0 || (out_dim % 128) != 0) {
    throw std::invalid_argument("deepseek_v41 gpu: EXL3 in_dim and out_dim must be positive multiples of 128");
  }
  Dsv41DeviceLinear lin;
  lin.in_dim = in_dim;
  lin.out_dim = out_dim;
  lin.exl3_k = k;
  lin.tiles = tiles;
  lin.in_scale = in_scale;
  lin.out_scale = out_scale;
  gpu_detail::RunDeviceLinear(lin, src, rows, /*round_bf16=*/false, /*exact_mode=*/false, xh_scratch, partial_scratch,
                              dst, stream);
}

// ---------------------------------------------------------------------------
// Opaque/typed TU wrappers called by engine/ffi/deepseekv41_ffi.hip
// (single .kd definition per kernel across libcrucible_deepseekv41.so)
// ---------------------------------------------------------------------------

DeepseekV41GpuModel* CreateDsv41GpuModelTu(const Dsv41DeviceWeights* weights, int max_batch_rows, int max_seq_len,
                                           bool simulate_act_quant) {
  return new DeepseekV41GpuModel(weights, max_batch_rows, max_seq_len, simulate_act_quant);
}

void DestroyDsv41GpuModelTu(DeepseekV41GpuModel* model) noexcept { delete model; }

void RunDsv41DeviceLinearTu(const Dsv41DeviceLinear& lin, const float* src, int rows, bool round_bf16, bool exact_mode,
                            __half* xh_scratch, float* part_scratch, float* dst, hipStream_t stream, size_t part_cap) {
  gpu_detail::RunDeviceLinear(lin, src, rows, round_bf16, exact_mode, xh_scratch, part_scratch, dst, stream, part_cap);
}

std::vector<float> RunDsv41ForwardTu(DeepseekV41GpuModel& model, const std::vector<int>& input_ids,
                                     Dsv41DeviceState& st, bool full_logits, bool exact_mode, hipStream_t stream,
                                     const std::vector<uint8_t>* image_mask, bool capture_dspark_taps,
                                     Dsv41VerifyRollback* rb, bool compute_logits, HeadScreenHint hint,
                                     int prompt_tokens, Dsv41MoeRoute moe_route,
                                     Dsv41VisionGpuWorkspace* vision_ws,
                                     const std::vector<int>* override_rows,
                                     const std::vector<float>* override_embeds) {
  return model.Forward(input_ids, st, full_logits, exact_mode, stream, image_mask, capture_dspark_taps, rb,
                       compute_logits, hint, prompt_tokens, moe_route, vision_ws, override_rows, override_embeds);
}

Dsv41VerifyReadout RunDsv41VerifyTu(DeepseekV41GpuModel& model, const std::vector<int>& ids, Dsv41DeviceState& st,
                                     bool exact, hipStream_t stream, Dsv41VerifyRollback& rollback, HeadScreenHint hint,
                                     Dsv41MoeRoute route, double temperature) {
  Dsv41VerifyReadout readout;
  readout.temperature = temperature;
  readout.host = model.Forward(ids, st, true, exact, stream, nullptr, true, &rollback, true, hint, 0, route,
                               nullptr, nullptr, nullptr, &readout);
  return readout;
}

void RunDsv41RestoreVerifyStepTu(const DeepseekV41GpuModel& model, Dsv41DeviceState& st, const Dsv41VerifyRollback& rb,
                                 int keep_steps, hipStream_t stream) {
  model.RestoreVerifyStep(st, rb, keep_steps, stream);
}

void RunDsv41UpdateDsparkKvTu(DeepseekV41GpuModel& model, Dsv41DeviceState& st, int n_rows, bool exact_mode,
                              hipStream_t stream) {
  model.UpdateDsparkKvFromTaps(st, n_rows, exact_mode, stream);
}

DsparkProposal RunDsv41ProposeDsparkTu(DeepseekV41GpuModel& model, int seed_token, const Dsv41DeviceState& st,
                                       int max_drafts, float conf_threshold, bool exact_mode, hipStream_t stream,
                                       HeadScreenHint hint) {
  return model.ProposeDsparkBlock(seed_token, st, max_drafts, conf_threshold, exact_mode, stream, hint);
}

std::vector<std::vector<float>> RunDsv41BatchedForwardTu(DeepseekV41GpuModel& model,
                                                         const std::vector<Dsv41GpuBatchSlot>& slots, bool full_logits,
                                                         bool exact_mode, hipStream_t stream, HeadScreenHint hint) {
  return model.BatchedForward(slots, full_logits, exact_mode, stream, hint);
}

void RunDsv41UpdateDsparkKvBatchedTu(DeepseekV41GpuModel& model, const std::vector<Dsv41GpuDsparkUpdateSlot>& slots,
                                     bool exact_mode, hipStream_t stream) {
  model.UpdateDsparkKvBatched(slots, exact_mode, stream);
}

std::vector<DsparkProposal> RunDsv41ProposeDsparkBatchTu(DeepseekV41GpuModel& model,
                                                         const std::vector<int>& seed_tokens,
                                                         const std::vector<const Dsv41DeviceState*>& states,
                                                         const std::vector<int>& max_drafts, float conf_threshold,
                                                         bool exact_mode, hipStream_t stream, HeadScreenHint hint) {
  return model.ProposeDsparkBatch(seed_tokens, states, max_drafts, conf_threshold, exact_mode, stream, hint);
}

const void* Dsv41KernelTableAnchor() noexcept {
  static const void* const kTable[] = {
      reinterpret_cast<const void*>(&LaunchDsv41RmsNorm),
      reinterpret_cast<const void*>(&LaunchDsv41HcMixesSinkhorn),
      reinterpret_cast<const void*>(&LaunchDsv41HcPreMix),
      reinterpret_cast<const void*>(&LaunchDsv41HcPostRes),
      reinterpret_cast<const void*>(&LaunchDsv41RopeAdjacent),
      reinterpret_cast<const void*>(&LaunchDsv41CompressorPool),
      reinterpret_cast<const void*>(&LaunchDsv41SparseAttn),
      reinterpret_cast<const void*>(&LaunchDsv41IndexerScore),
      reinterpret_cast<const void*>(&LaunchDsv41CandidateBlockMax),
      reinterpret_cast<const void*>(&LaunchDsv41EngramGate),
      reinterpret_cast<const void*>(&LaunchDsv41MoeGate),
      reinterpret_cast<const void*>(&LaunchDsv41SwigluClamped),
      reinterpret_cast<const void*>(&LaunchDsv41Exl3Linear),
      reinterpret_cast<const void*>(&CreateDsv41GpuModelTu),
      reinterpret_cast<const void*>(&DestroyDsv41GpuModelTu),
      reinterpret_cast<const void*>(&RunDsv41DeviceLinearTu),
      reinterpret_cast<const void*>(&RunDsv41ForwardTu),
      reinterpret_cast<const void*>(&RunDsv41RestoreVerifyStepTu),
      reinterpret_cast<const void*>(&RunDsv41UpdateDsparkKvTu),
      reinterpret_cast<const void*>(&RunDsv41ProposeDsparkTu),
      reinterpret_cast<const void*>(&RunDsv41BatchedForwardTu),
      reinterpret_cast<const void*>(&RunDsv41UpdateDsparkKvBatchedTu),
      reinterpret_cast<const void*>(&RunDsv41ProposeDsparkBatchTu),
  };
  return static_cast<const void*>(kTable);
}

}  // namespace crucible::deepseekv41
