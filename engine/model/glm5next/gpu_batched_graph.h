// SPDX-License-Identifier: Apache-2.0
// Device-position batched MLA/DSA helpers and HIP graph capture/replay for GLM-5.3 C=2..8 decode.
#pragma once

#include "../../gfx1151/graph.h"
#include "gpu_dsa_dispatch.h"
#include "gpu_kda_kernels.h"
#include "gpu_mla_dsa_kernels.h"
#include "gpu_state.h"
#include "gpu_weights.h"

#include <hip/hip_runtime.h>

#include <cstdint>
#include <vector>

namespace crucible::glm5next::detail {

inline bool AllMoeExl3Capable(const Glm5NextDeviceWeights& dw, const Glm5NextGeometry& g) noexcept {
  const int H = g.hidden_size;
  for (int l = 0; l < g.num_hidden_layers; ++l) {
    const auto& lw = dw.layers[static_cast<size_t>(l)];
    if (lw.mlp_kind != MlpKind::kDense &&
        (!lw.moe.all_experts_exl3 || !lw.moe.d_experts || (H % 128) != 0 ||
         (g.moe_intermediate_size % 128) != 0)) {
      return false;
    }
  }
  return true;
}

template <typename EmitFn>
inline void CaptureOrReplayBatchedGraph(Glm5NextDeviceWorkspace& ws,
                                        const Glm5NextDeviceWorkspace::BatchedDecodeGraphKey& key,
                                        hipStream_t exec_stream, EmitFn&& emit) {
  hipGraphExec_t exec = ws.FindBatchedDecodeGraph(key);
  if (!exec) {
    HIP_OK(hipStreamBeginCapture(exec_stream, hipStreamCaptureModeThreadLocal));
    hipGraph_t graph = nullptr;
    try {
      emit(exec_stream);
    } catch (...) {
      if (hipStreamEndCapture(exec_stream, &graph) == hipSuccess && graph) {
        const hipError_t destroy_err = hipGraphDestroy(graph);
        (void)destroy_err;
      }
      throw;
    }
    HIP_OK(hipStreamEndCapture(exec_stream, &graph));
    const hipError_t inst_err = crucible::InstantiateGraph(&exec, graph);
    const hipError_t destroy_err = hipGraphDestroy(graph);
    HIP_OK(inst_err);
    HIP_OK(destroy_err);
    ws.StoreBatchedDecodeGraph(key, exec);
  }
  HIP_OK(hipGraphLaunch(exec, exec_stream));
}

inline void SelectDsaRowDevPos(const Glm5NextGeometry& g, const Glm5NextMlaSlotState& st_mla, int row,
                               bool sampled, const int* pos_dev, Glm5NextDeviceWorkspace& ws,
                               int* sel_dst, int* nsel_dst, hipStream_t stream) {
  const int idx_h = g.index_n_heads, idx_d = g.index_head_dim, kpool = g.index_kpool;
  const int k_blocks_dev = std::min(g.index_topk / kpool, kDsaMaxSelectedBlocks);
  const size_t scratch_tail_cap =
      (kGlm5NextDsaScoreBatch > 1) ? (static_cast<size_t>(kGlm5NextDsaScoreBatch - 1) * ws.dsa_score_stride) : 0u;
  constexpr size_t kSampleScratchFloats =
      static_cast<size_t>(kDsaSampleBlocks) + 2u * static_cast<size_t>(kDsaFilterMaxSurvivors);
  const float* q_ptr = ws.dsa_q_idx + static_cast<size_t>(row) * static_cast<size_t>(g.IndexerQWidth());
  const float* w_ptr = ws.dsa_weights + static_cast<size_t>(row) * static_cast<size_t>(idx_h);
  if (sampled && idx_h == 32 && idx_d == 128 && k_blocks_dev > 0 &&
      ws.dsa_score_stride >= static_cast<size_t>(kDsaSampleMinBlocks) &&
      scratch_tail_cap >= kSampleScratchFloats) {
    LaunchDsaSampledDecodeRow(q_ptr, w_ptr, st_mla.idx_kpool_bf16, st_mla.idx_kpool_bf16_segs, st_mla.page_ids,
                              st_mla.pos_shift, 0, kpool, k_blocks_dev, 0, g.index_kpool_always_select_tail, ws,
                              sel_dst, nsel_dst, pos_dev, stream);
    return;
  }
  LaunchDsaScoreBatchPersistent(q_ptr, w_ptr, st_mla.idx_kpool_bf16, 1, 0, kpool, 0, ws.dsa_score_stride, idx_h,
                                idx_d, ws.dsa_block_scores, pos_dev, st_mla.idx_kpool_bf16_segs, st_mla.page_ids,
                                st_mla.pos_shift, stream);
  hipLaunchKernelGGL(Glm5NextDsaTopKSelectBatchKernel, dim3(1u), dim3(256), 0, stream, ws.dsa_block_scores,
                     ws.dsa_score_stride, 1, 0, kpool, g.index_topk, g.index_kpool_always_select_tail ? 1 : 0,
                     ws.dsa_sel_stride, sel_dst, nsel_dst, pos_dev);
}

// Scores each sparse row of a one-token batch, then selects for all rows with one launch.
inline void SelectDsaRowsDevPos(const Glm5NextGeometry& g, int layer, const std::vector<Glm5NextDeviceState*>& states,
                                uint16_t sparse_row_mask, Glm5NextDeviceWorkspace& ws, hipStream_t stream) {
  Glm5NextDsaRowLens lens{};
  const int B = static_cast<int>(states.size());
  for (int b = 0; b < B; ++b) {
    if (!(sparse_row_mask & (1u << b))) continue;
    const auto& st = states[static_cast<size_t>(b)]->mla[static_cast<size_t>(layer)];
    const size_t row = static_cast<size_t>(b);
    lens.seq_len[b] = 1;
    LaunchDsaScoreBatchPersistent(ws.dsa_q_idx + row * g.IndexerQWidth(), ws.dsa_weights + row * g.index_n_heads,
                                  st.idx_kpool_bf16, 1, 0, g.index_kpool, 0, ws.dsa_score_stride, g.index_n_heads,
                                  g.index_head_dim, ws.dsa_block_scores + row * ws.dsa_score_stride,
                                  ws.d_positions + b, st.idx_kpool_bf16_segs, st.page_ids, st.pos_shift, stream);
  }
  hipLaunchKernelGGL(Glm5NextDsaTopKSelectRowsKernel, dim3(static_cast<unsigned>(B)), dim3(256), 0, stream,
                     ws.dsa_block_scores, ws.dsa_score_stride, lens, g.index_kpool, g.index_topk,
                     g.index_kpool_always_select_tail ? 1 : 0, ws.dsa_sel_stride, ws.dsa_sel_indices_batch,
                     ws.dsa_n_sel_batch, ws.d_positions);
}

inline void RunBatchedMlaDevPosSlots(const Glm5NextGeometry& g, const Glm5NextDeviceMlaWeights& mla, int layer,
                                     const std::vector<Glm5NextDeviceState*>& states, uint16_t sparse_row_mask,
                                     uint16_t sampled_row_mask, Glm5NextDeviceWorkspace& ws,
                                     Glm5NextMlaDecodeBatchArgs& bargs, hipStream_t stream) {
  const int B = static_cast<int>(states.size());
  const int R = g.kv_lora_rank, idx_d = g.index_head_dim, kpool = g.index_kpool;
  // The sampled filter uses the score rows as scratch, so it selects row by row.
  const bool select_rows = sampled_row_mask == 0u && B > 1 && B <= kGlm5NextDsaSelectRows;
  bargs = {};
  for (int b = 0; b < B; ++b) {
    auto& st = *states[static_cast<size_t>(b)];
    auto& st_mla = st.mla[static_cast<size_t>(layer)];
    hipLaunchKernelGGL(Glm5NextFp8LatentQuantAtPosKernel, dim3(1u), dim3(256), 0, stream,
                       ws.mla_c_kv + static_cast<size_t>(b) * static_cast<size_t>(R), ws.d_positions + b, 1, R,
                       st_mla.latent_kv_fp8, st_mla.latent_kv_scale, st_mla.latent_kv_fp8_segs,
                       st_mla.latent_kv_scale_segs, st_mla.page_ids, st_mla.pos_shift);
    hipLaunchKernelGGL(Glm5NextDsaCompressAndSnapAtPosBf16Kernel, dim3(1u), dim3(128), 0, stream,
                       ws.d_positions + b, 1, kpool, idx_d, st.max_ctx,
                       ws.dsa_k_tmp + static_cast<size_t>(b) * static_cast<size_t>(idx_d),
                       ws.dsa_gate_tmp + static_cast<size_t>(b) * static_cast<size_t>(idx_d), mla.idx_compress_ape,
                       st_mla.idx_tail_k, st_mla.idx_tail_gate, st_mla.idx_kpool_bf16, nullptr, 0u, 0u, 0u, 0,
                       st_mla.idx_kpool_bf16_segs, st_mla.page_ids, st_mla.pos_shift);
    bargs.kv_fp8[b] = st_mla.latent_kv_fp8;
    bargs.kv_scale[b] = st_mla.latent_kv_scale;
    bargs.kv_fp8_segs[b] = st_mla.latent_kv_fp8_segs;
    bargs.kv_scale_segs[b] = st_mla.latent_kv_scale_segs;
    bargs.page_ids[b] = st_mla.page_ids;
    bargs.pos_shift[b] = st_mla.pos_shift;
    if (sparse_row_mask & (1u << b)) {
      int* sel_dst = ws.dsa_sel_indices_batch + static_cast<size_t>(b) * ws.dsa_sel_stride;
      int* nsel_dst = ws.dsa_n_sel_batch + b;
      if (!select_rows) {
        SelectDsaRowDevPos(g, st_mla, b, (sampled_row_mask & (1u << b)) != 0u, ws.d_positions + b, ws, sel_dst,
                           nsel_dst, stream);
      }
      bargs.sel[b] = sel_dst;
      bargs.n_sel_dev[b] = nsel_dst;
      bargs.fixed_n_sel[b] = 0;
    } else {
      bargs.sel[b] = nullptr;
      bargs.n_sel_dev[b] = ws.dsa_n_sel_batch + b;
      bargs.fixed_n_sel[b] = 0;
    }
  }
  if (select_rows && sparse_row_mask != 0u) SelectDsaRowsDevPos(g, layer, states, sparse_row_mask, ws, stream);
}

}  // namespace crucible::glm5next::detail

namespace crucible::glm5next {

__global__ void __launch_bounds__(128) Glm5NextKdaGateNormKernel(
    float* __restrict__ y_txhxd, const float* __restrict__ g_txhxd, const float* __restrict__ o_norm_w,
    int T, int num_heads, int head_dim, int norm_per_head, float eps);

inline void LaunchGlm5NextKdaShortConvBatched(const Glm5NextDeviceKdaWeights& kda, const Glm5NextGeometry& g,
                                              int layer, const std::vector<Glm5NextDeviceState*>& states,
                                              const std::vector<const Glm5NextKdaRollbackBuffer*>& verify_snaps,
                                              const int* slot_off, const int* slot_cnt, Glm5NextDeviceWorkspace& ws,
                                              hipStream_t stream, Glm5NextKdaBatchSlotArgs& kargs) {
  const int B = static_cast<int>(states.size()), kw = g.KdaProjWidth();
  const unsigned gx = static_cast<unsigned>((3 * kw + 255) / 256);
  kargs = {};
  if (B <= kGlm5NextKdaMaxBatchSlots) {
    for (int b = 0; b < B; ++b) {
      auto& st = states[static_cast<size_t>(b)]->kda[static_cast<size_t>(layer)];
      const auto* vs = verify_snaps.empty() ? nullptr : verify_snaps[static_cast<size_t>(b)];
      const int tc = slot_cnt ? slot_cnt[b] : 1;
      const size_t ul = static_cast<size_t>(layer);
      kargs.conv_state[b] = st.conv_state;
      kargs.conv_snap0[b] = (tc > 1 && vs) ? vs->VerifyKdaConvPtr(0, ul) : nullptr;
      kargs.raw_qkv_base[b] = (tc > 1 && vs) ? vs->VerifyKdaRawQkvBasePtr(ul) : nullptr;
      kargs.raw_qkv_stride_f[b] = (tc > 1 && vs) ? (vs->kda_raw_qkv_stride / sizeof(float)) : 0u;
      kargs.state_bf16[b] = st.recurrent_state_bf16;
      kargs.snap0[b] = vs ? vs->VerifyKdaStatePtr(0, ul) : nullptr;
      kargs.replay_base[b] = vs ? vs->VerifyKdaReplayBasePtr(ul) : nullptr;
      kargs.replay_step_stride[b] = vs ? vs->kda_replay_step_stride : 0u;
      kargs.vec_stride[b] = vs ? vs->kda_vec_stride : 0u;
      kargs.off[b] = slot_off ? slot_off[b] : b;
      kargs.tc[b] = tc;
    }
    hipLaunchKernelGGL(Glm5NextKdaShortConvStepBatchKernel, dim3(gx, static_cast<unsigned>(B)), dim3(256), 0, stream,
                       ws.kda_qkv, kda.conv1d, nullptr, kargs, B, 3 * kw, g.kda_short_conv_kernel, 1, ws.kda_qkv_conv);
    return;
  }
  for (int b = 0; b < B; ++b) {
    auto& st = states[static_cast<size_t>(b)]->kda[static_cast<size_t>(layer)];
    const int off_b = slot_off ? slot_off[b] : b, tc = slot_cnt ? slot_cnt[b] : 1;
    const auto* vs = (tc > 1 && !verify_snaps.empty()) ? verify_snaps[static_cast<size_t>(b)] : nullptr;
    const size_t row_off = static_cast<size_t>(off_b) * (3u * static_cast<size_t>(kw)), ul = static_cast<size_t>(layer);
    hipLaunchKernelGGL(Glm5NextKdaShortConvPrefillKernel, dim3(gx), dim3(256), 0, stream, ws.kda_qkv + row_off,
                       kda.conv1d, nullptr, tc, 3 * kw, g.kda_short_conv_kernel, 1, st.conv_state,
                       ws.kda_qkv_conv + row_off, vs ? vs->VerifyKdaConvPtr(0, ul) : nullptr,
                       vs ? vs->VerifyKdaRawQkvBasePtr(ul) : nullptr, vs ? (vs->kda_raw_qkv_stride / sizeof(float)) : 0u);
  }
}

inline void LaunchGlm5NextKdaRecurrenceBatched(const Glm5NextDeviceKdaWeights& kda, const Glm5NextGeometry& g,
                                               int layer, const std::vector<Glm5NextDeviceState*>& states,
                                               const std::vector<const Glm5NextKdaRollbackBuffer*>& verify_snaps,
                                               const int* slot_off, const int* slot_cnt, int T_tot, const float* d_q,
                                               const float* d_k, const float* d_v, const Glm5NextKdaBatchSlotArgs& kargs,
                                               Glm5NextDeviceWorkspace& ws, hipStream_t stream) {
  const int B = static_cast<int>(states.size()), kw = g.KdaProjWidth(), nh = g.kda_num_heads, hd = g.kda_head_dim;
  const int onh = kda.o_norm_per_head ? 1 : 0;
  const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
  if (hd == 128 && B <= kGlm5NextKdaMaxBatchSlots) {
    auto launch_split = [&](auto stream_tag) {
      hipLaunchKernelGGL((Glm5NextKdaDecodeSplitHalfBatchBf16Kernel<decltype(stream_tag)::value>),
                         dim3(static_cast<unsigned>(2 * nh), static_cast<unsigned>(B)), dim3(64), 0, stream, d_q, d_k,
                         d_v, ws.kda_log_decay, ws.kda_beta, kargs, B, nh, scale, ws.kda_attn_out);
    };
    if (B >= 2) launch_split(std::true_type{}); else launch_split(std::false_type{});
    hipLaunchKernelGGL(Glm5NextKdaGateNormKernel, dim3(static_cast<unsigned>(T_tot * nh)), dim3(128), 0, stream,
                       ws.kda_attn_out, ws.kda_g, kda.o_norm, T_tot, nh, hd, onh, g.rms_norm_eps);
  } else if (hd < 128 && B <= kGlm5NextKdaMaxBatchSlots) {
    hipLaunchKernelGGL(Glm5NextKdaDecodeGateNormBatchBf16Kernel,
                       dim3(static_cast<unsigned>(nh), static_cast<unsigned>(B)), dim3(128), 0, stream, d_q, d_k, d_v,
                       ws.kda_log_decay, ws.kda_beta, ws.kda_g, kda.o_norm, kargs, B, nh, hd, onh, scale,
                       g.rms_norm_eps, ws.kda_attn_out);
  } else {
    for (int b = 0; b < B; ++b) {
      auto& st = states[static_cast<size_t>(b)]->kda[static_cast<size_t>(layer)];
      const int off_b = slot_off ? slot_off[b] : b, tc = slot_cnt ? slot_cnt[b] : 1;
      const auto* vs = verify_snaps.empty() ? nullptr : verify_snaps[static_cast<size_t>(b)];
      const size_t ul = static_cast<size_t>(layer), qoff = static_cast<size_t>(off_b) * kw;
      uint16_t* ss0 = vs ? vs->VerifyKdaStatePtr(0, ul) : nullptr;
      uint8_t* rbase = vs ? vs->VerifyKdaReplayBasePtr(ul) : nullptr;
      const size_t rstep = vs ? vs->kda_replay_step_stride : 0u, vstride = vs ? vs->kda_vec_stride : 0u;
      if (hd <= 128) {
        hipLaunchKernelGGL(Glm5NextKdaDecodeGateNormBf16Kernel, dim3(static_cast<unsigned>(nh)), dim3(128), 0, stream,
                           d_q + qoff, d_k + qoff, d_v + qoff, ws.kda_log_decay + qoff,
                           ws.kda_beta + static_cast<size_t>(off_b) * nh, ws.kda_g + qoff, kda.o_norm, tc, nh, hd, onh,
                           scale, g.rms_norm_eps, st.recurrent_state_bf16, ws.kda_attn_out + qoff, ss0, rbase, rstep,
                           vstride);
      } else {
        hipLaunchKernelGGL(Glm5NextKdaPrefillBf16Kernel, dim3(static_cast<unsigned>(nh)), dim3(128), 0, stream,
                           d_q + qoff, d_k + qoff, d_v + qoff, ws.kda_log_decay + qoff,
                           ws.kda_beta + static_cast<size_t>(off_b) * nh, tc, nh, hd, scale, st.recurrent_state_bf16,
                           ws.kda_attn_out + qoff, ss0, rbase, rstep, vstride);
        hipLaunchKernelGGL(Glm5NextKdaGateNormKernel, dim3(static_cast<unsigned>(tc * nh)), dim3(128), 0, stream,
                           ws.kda_attn_out + qoff, ws.kda_g + qoff, kda.o_norm, tc, nh, hd, onh, g.rms_norm_eps);
      }
    }
  }
}

}  // namespace crucible::glm5next
