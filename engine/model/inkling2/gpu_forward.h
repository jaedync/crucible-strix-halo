// GPU forward pass orchestrator for inkling2_loop (gfx1151).
// Supports prefill (R > 1), chunked decode, and cached single-token decode (R = 1),
// dispatching each linear through EXL3 mul1 K=2..8 or dense FP32.
#pragma once

#include "gpu_arena.h"
#include "gpu_kernels.h"
#include "gpu_moe_kernels.h"
#include "gpu_state.h"

#include <algorithm>
#include <functional>
#include <stdexcept>
#include <vector>

namespace crucible::inkling2 {

inline constexpr size_t kMaxDeviceLdsBytes = 65536;
inline constexpr size_t kPrepStaticLdsMargin = 2048;  // covers InklingMlpPrepRouterKernel static LDS (1236B)

inline void RunInkling2Linear(
    const Inkling2LinearRef& lin, const float* d_src, int n_tokens, int out_stride,
    float* d_dst, Inkling2DeviceWorkspace& ws, hipStream_t stream = nullptr) {
  if (lin.IsExl3()) {
    LaunchInkling2Exl3Linear(lin, d_src, n_tokens, out_stride, d_dst, ws, stream);
    return;
  }
  if (!lin.dense_w || lin.in_dim <= 0 || lin.out_dim <= 0 || out_stride < lin.out_dim) {
    throw std::invalid_argument("inkling2: invalid dense linear descriptor");
  }
  const dim3 grid((lin.out_dim + 7) / 8, n_tokens);
  InklingDenseLinearKernel<<<grid, 256, 0, stream>>>(
      d_src, lin.dense_w, n_tokens, lin.in_dim, lin.out_dim, out_stride, d_dst);
  HIP_OK(hipGetLastError());
}

// Runs a sequence of tokens through the full looped inkling2_loop trunk on GPU.
// Returns flattened logits according to `logits_mode` after final_logit_softcap.
// Optional `on_app` callback receives (app_idx, [tokens.size() * hidden]) after each logical app.
inline std::vector<float> ForwardTokensGpu(
    const Inkling2DeviceWeights& dw, const std::vector<int>& tokens,
    Inkling2DeviceState& st, Inkling2DeviceWorkspace& ws,
    bool bf16_act_rounding = false,
    const std::function<void(int, const std::vector<float>&)>& on_app = nullptr,
    hipStream_t stream = nullptr,
    ForwardLogitsMode logits_mode = ForwardLogitsMode::kAllRows,
    uint64_t on_app_mask = ~0ULL) {
  const auto& g = dw.geom;
  if (!g.IsValid()) throw std::invalid_argument("inkling2: invalid GPU weights geometry");
  if (g.MaxBlockStates() >= kMaxAttnResBlocks || g.n_experts > kMaxMoeExperts ||
      g.head_dim > kMaxHeadDim || g.sconv_kernel > kMaxSconvK || g.d_rel > 32) {
    throw std::invalid_argument("inkling2: geometry exceeds GPU kernel static LDS limits");
  }
  if (!(st.geom == g) || !(ws.geom == g)) throw std::invalid_argument("inkling2: GPU state/workspace mismatch");
  if (dw.layers.size() != size_t(g.layers)) throw std::invalid_argument("inkling2: device layers count mismatch");
  if (!dw.embed_norm || !dw.final_norm || !dw.output_query) {
    throw std::invalid_argument("inkling2: missing global device weights");
  }
  if (g.loop_passes > 1 && !dw.message_query) {
    throw std::invalid_argument("inkling2: missing message_query for multi-pass loop");
  }
  if (dw.quant_embed) {
    if (dw.embed_k < 1 || dw.embed_k > 8 || dw.embed_groups != crucible::EmbedTrellisGroups(g.hidden) ||
        !dw.embed_trellis || !dw.embed_signs) {
      throw std::invalid_argument("inkling2: invalid quant_embed device weights");
    }
  } else if (!dw.dense_embed) {
    throw std::invalid_argument("inkling2: missing dense_embed device weights");
  }
  if (dw.unembed.in_dim != g.hidden || dw.unembed.out_dim < g.unpadded_vocab ||
      size_t(dw.unembed.out_dim) > ws.max_vocab_pad) {
    throw std::invalid_argument("inkling2: invalid unembed device dimensions");
  }
  for (int l = 0; l < g.layers; ++l) {
    const DeviceLayerWeights& lw = dw.layers[size_t(l)];
    if (lw.is_full != g.IsFullAttn(l) || lw.is_loop != g.IsLoopLayer(l)) {
      throw std::invalid_argument("inkling2: device layer flags mismatch geometry");
    }
    if (!lw.exl3_experts.empty()) {
      if (lw.exl3_experts.size() != size_t(g.n_experts)) {
        throw std::invalid_argument("inkling2: EXL3 experts count mismatch");
      }
    } else if (!lw.dense_gate_up || !lw.dense_down) {
      throw std::invalid_argument("inkling2: missing MoE expert weights");
    }
  }

  const size_t prep_smem = CheckedMulBytes(CheckedAddBytes(CheckedMulBytes(2, size_t(g.hidden)),
                                                           size_t(g.loop_gate_rank)),
                                           sizeof(float));
  const size_t final_smem = CheckedMulBytes(size_t(g.hidden), sizeof(float));
  if (CheckedAddBytes(prep_smem, kPrepStaticLdsMargin) > kMaxDeviceLdsBytes) {
    throw std::invalid_argument("inkling2: dynamic LDS budget exceeds 64 KiB for gfx1151");
  }

  const int n_tokens = int(tokens.size());
  if (n_tokens == 0) return {};
  if (n_tokens > ws.max_tokens) throw std::out_of_range("inkling2: token batch exceeds workspace max_tokens");
  if (logits_mode == ForwardLogitsMode::kAllRows && n_tokens > ws.max_logit_rows) {
    throw std::out_of_range("inkling2: kAllRows token batch exceeds workspace max_logit_rows");
  }
  if (logits_mode == ForwardLogitsMode::kLastRowOnly && ws.max_logit_rows < 1) {
    throw std::out_of_range("inkling2: workspace max_logit_rows must be positive");
  }
  if (st.pos < 0 || st.pos > st.max_ctx || n_tokens > st.max_ctx - st.pos) {
    throw std::out_of_range("inkling2: sequence exceeds GPU state max_ctx");
  }
  for (int tok : tokens) {
    if (tok < 0 || tok >= g.vocab) throw std::out_of_range("inkling2: token_id out of vocab");
  }

  const int d = g.hidden;
  const int q_dim = g.q_heads * g.head_dim;
  const int kv_dim = g.kv_heads * g.head_dim;
  const int r_dim = g.q_heads * g.d_rel;
  const int pos0 = st.pos;
  const size_t tok_vec_bytes = CheckedMul3(size_t(n_tokens), size_t(d), sizeof(float));

  HIP_OK(hipMemcpyAsync(ws.tokens, tokens.data(), size_t(n_tokens) * sizeof(int), hipMemcpyHostToDevice, stream));

  // 1. Embedding + embed_norm RMSNorm.
  if (dw.quant_embed) {
    InklingQuantEmbedNormKernel<<<n_tokens, 256, 0, stream>>>(
        dw.embed_trellis, dw.embed_signs, dw.embed_norm, ws.tokens,
        n_tokens, d, dw.embed_groups, dw.embed_k, g.rms_norm_eps, bf16_act_rounding, ws.h_cur);
  } else {
    InklingDenseEmbedNormKernel<<<n_tokens, 256, 0, stream>>>(
        dw.dense_embed, dw.embed_norm, ws.tokens,
        n_tokens, d, g.rms_norm_eps, bf16_act_rounding, ws.h_cur);
  }
  HIP_OK(hipGetLastError());

  const auto sched = g.BuildSchedule();
  int n_blocks = 0;
  int n_pre_blocks = 0;
  int n_prev_blocks = 0;
  const int hist_len = g.sconv_kernel > 1 ? (g.sconv_kernel - 1) : 0;

  for (const AppStep& step : sched) {
    if (step.phys == g.loop_start && step.pass == 0) {
      HIP_OK(hipMemcpyAsync(ws.pre_h, ws.h_cur, tok_vec_bytes, hipMemcpyDeviceToDevice, stream));
      n_pre_blocks = n_blocks;
      if (n_pre_blocks > 0) {
        HIP_OK(hipMemcpyAsync(ws.pre_blocks, ws.blocks, size_t(n_pre_blocks) * tok_vec_bytes,
                              hipMemcpyDeviceToDevice, stream));
      }
    } else if (step.is_restart) {
      n_prev_blocks = n_blocks - (n_pre_blocks + 1);
      if (n_prev_blocks > 0) {
        HIP_OK(hipMemcpyAsync(ws.prev_blocks,
                              ws.blocks + size_t(n_pre_blocks + 1) * size_t(n_tokens) * size_t(d),
                              size_t(n_prev_blocks) * tok_vec_bytes, hipMemcpyDeviceToDevice, stream));
      }
      HIP_OK(hipMemcpyAsync(ws.prev_h, ws.h_cur, tok_vec_bytes, hipMemcpyDeviceToDevice, stream));
      HIP_OK(hipMemcpyAsync(ws.h_cur, ws.pre_h, tok_vec_bytes, hipMemcpyDeviceToDevice, stream));
      n_blocks = n_pre_blocks;
      if (n_blocks > 0) {
        HIP_OK(hipMemcpyAsync(ws.blocks, ws.pre_blocks, size_t(n_blocks) * tok_vec_bytes,
                              hipMemcpyDeviceToDevice, stream));
      }
    }

    const DeviceLayerWeights& lw = dw.layers[size_t(step.phys)];
    const int slot = step.cache_slot;
    const float* msg_q_ptr =
        step.has_msg ? (dw.message_query + size_t(step.loop_idx) * 4 * size_t(d)) : nullptr;
    float* block_write_dst =
        step.is_boundary ? (ws.blocks + size_t(n_blocks) * size_t(n_tokens) * size_t(d)) : nullptr;

    // 2. AttnPrep: AttnRes + MessageGate + Input RMSNorm + boundary save.
    InklingAttnPrepParams& prep = ws.h_prep_slots[size_t(step.app)];
    prep = {};
    prep.h_in = ws.h_cur;
    prep.blocks = ws.blocks;
    prep.prev_blocks = ws.prev_blocks;
    prep.prev_h = ws.prev_h;
    prep.attn_query = lw.attn_query;
    prep.msg_queries = msg_q_ptr;
    prep.ctrl[0] = lw.ctrl_q;
    prep.ctrl[1] = lw.ctrl_k;
    prep.ctrl[2] = lw.ctrl_v;
    prep.norm[0] = lw.is_full ? lw.q_input_norm : lw.input_norm;
    prep.norm[1] = lw.is_full ? lw.k_input_norm : lw.input_norm;
    prep.norm[2] = lw.is_full ? lw.v_input_norm : lw.input_norm;
    prep.block_write_dst = block_write_dst;
    prep.msg_mlp_out = ws.msg_mlp;
    prep.out[0] = ws.q_in;
    prep.out[1] = ws.k_in;
    prep.out[2] = ws.v_in;
    prep.n_blocks = n_blocks;
    prep.n_prev_blocks = n_prev_blocks;
    prep.n_tokens = n_tokens;
    prep.hidden = d;
    prep.rank = g.loop_gate_rank;
    prep.phys = step.phys;
    prep.eps = g.rms_norm_eps;
    prep.is_full = lw.is_full ? 1 : 0;
    prep.is_boundary = step.is_boundary ? 1 : 0;
    prep.has_msg = step.has_msg ? 1 : 0;
    prep.bf16_act = bf16_act_rounding ? 1 : 0;
    InklingAttnPrepParams* d_prep = ws.attn_prep_params + size_t(step.app);
    HIP_OK(hipMemcpyAsync(d_prep, &prep, sizeof(prep), hipMemcpyHostToDevice, stream));
    InklingAttnPrepKernel<<<n_tokens, 256, prep_smem, stream>>>(d_prep);
    HIP_OK(hipGetLastError());

    // 3. Attention projections (EXL3 mul1 K=2..8 or dense FP32).
    RunInkling2Linear(lw.wq, ws.q_in, n_tokens, q_dim, ws.q_lin, ws, stream);
    RunInkling2Linear(lw.wk, ws.k_in, n_tokens, kv_dim, ws.k_lin, ws, stream);
    RunInkling2Linear(lw.wv, ws.v_in, n_tokens, kv_dim, ws.v_lin, ws, stream);
    RunInkling2Linear(lw.wr, ws.q_in, n_tokens, r_dim, ws.rel_lin, ws, stream);
    RunInkling2Linear(lw.gate_attn, ws.q_in, n_tokens, q_dim, ws.gate_lin, ws, stream);

    // 4. K/V ShortConv + K L2Clip + V UnweightedRMSNorm + KV write (staged for multi-token SWA).
    const DeviceKvSlot& kv_slot = st.kv[size_t(slot)];
    const DeviceConvSlot& conv_slot = st.conv[size_t(slot)];
    const bool stage_swa = !lw.is_full && n_tokens > 1;
    InklingKvConvClipKernel<<<dim3(g.kv_heads, n_tokens), 256, 0, stream>>>(
        ws.k_lin, ws.v_lin, ws.k_in, ws.v_in,
        lw.k_sconv_w, lw.k_sconv_dyn, lw.v_sconv_w, lw.v_sconv_dyn,
        conv_slot.k, conv_slot.v,
        stage_swa ? ws.k_chunk : kv_slot.k, stage_swa ? ws.v_chunk : kv_slot.v,
        n_tokens, pos0, g.kv_heads, g.head_dim, d, g.sconv_kernel,
        kv_slot.capacity, lw.is_full, stage_swa, g.qk_l2_clip, g.rms_norm_eps, bf16_act_rounding);
    if (n_tokens > 1 && hist_len > 0) {
      const int ch_blocks = (kv_dim + 255) / 256;
      InklingUpdateConvRingKernel<<<ch_blocks, 256, 0, stream>>>(ws.k_lin, conv_slot.k, n_tokens, kv_dim, hist_len);
      InklingUpdateConvRingKernel<<<ch_blocks, 256, 0, stream>>>(ws.v_lin, conv_slot.v, n_tokens, kv_dim, hist_len);
    }
    HIP_OK(hipGetLastError());

    // 5. Q + Rel clip + log-scale + rel_proj + sink_proj.
    const int rel_ext = lw.is_full ? g.rel_extent : g.sliding_window;
    InklingQRelClipKernel<<<dim3(g.q_heads, n_tokens), 256, 0, stream>>>(
        ws.q_lin, ws.rel_lin, ws.q_in, lw.q_clip_s, lw.rel_clip_s, lw.rel_proj, lw.sink_proj,
        n_tokens, pos0, g.q_heads, g.head_dim, g.d_rel, rel_ext, d,
        lw.is_full, g.qk_l2_clip, g.rel_l2_clip, g.log_scale_n_floor, g.log_scale_alpha, bf16_act_rounding,
        ws.bias_table, ws.sinks);

    // 6. GQA SWA/FullAttn + rel bias + per-token sink + gated o_proj input.
    InklingAttnGatedKernel<<<dim3(g.q_heads, n_tokens), 256, 0, stream>>>(
        ws.q_lin, kv_slot.k, kv_slot.v,
        stage_swa ? ws.k_chunk : nullptr, stage_swa ? ws.v_chunk : nullptr,
        ws.bias_table, ws.sinks, ws.gate_lin,
        n_tokens, pos0, g.q_heads, g.kv_heads, g.head_dim, rel_ext,
        g.sliding_window, kv_slot.capacity, lw.is_full, bf16_act_rounding, ws.attn_gated);
    if (stage_swa) {
      const int keep = std::min(n_tokens, kv_slot.capacity);
      const int start_t = n_tokens - keep;
      InklingCommitSwaChunkKernel<<<dim3((kv_dim + 255) / 256, keep), 256, 0, stream>>>(
          ws.k_chunk, ws.v_chunk, kv_slot.k, kv_slot.v, pos0, start_t, keep, kv_dim, kv_slot.capacity);
    }
    HIP_OK(hipGetLastError());

    // 7. o_proj + post-attn ShortConv + boundary residual update.
    RunInkling2Linear(lw.wo, ws.attn_gated, n_tokens, d, ws.o_lin, ws, stream);
    const int d_blocks = (d + 255) / 256;
    InklingPostAttnConvResidualKernel<<<dim3(d_blocks, n_tokens), 256, 0, stream>>>(
        ws.o_lin, lw.post_attn_conv, conv_slot.attn, ws.h_cur,
        n_tokens, d, g.sconv_kernel, step.is_boundary, ws.residual);
    if (n_tokens > 1 && hist_len > 0) {
      InklingUpdateConvRingKernel<<<d_blocks, 256, 0, stream>>>(ws.o_lin, conv_slot.attn, n_tokens, d, hist_len);
    }
    HIP_OK(hipGetLastError());
    if (step.is_boundary) ++n_blocks;

    // 8. MLP Prep (AttnRes + ctrl_mlp + mlp_norm) + FP32 Top-K Router (n_shared_experts = 0).
    InklingMlpPrepRouterKernel<<<n_tokens, 256, prep_smem, stream>>>(
        ws.residual, ws.blocks, n_blocks, lw.mlp_query, ws.msg_mlp, lw.ctrl_mlp, lw.mlp_norm,
        lw.router_w, lw.router_bias, n_tokens, d, g.loop_gate_rank, g.n_experts, g.top_k,
        step.has_msg, g.route_scale, g.rms_norm_eps, bf16_act_rounding,
        ws.mlp_in, ws.top_k_idx, ws.top_k_w);
    HIP_OK(hipGetLastError());

    // 9. Routed MoE: gate_up -> softcapped SwiGLU -> down -> FP32 sum -> post-MLP ShortConv + residual.
    const size_t total_act = CheckedMul3(size_t(n_tokens), size_t(g.top_k), size_t(g.moe_inter));
    const unsigned act_blocks = static_cast<unsigned>((total_act + 255u) / 256u);
    if (!lw.exl3_experts.empty()) {
      std::vector<int> h_idx(size_t(n_tokens) * size_t(g.top_k));
      HIP_OK(hipMemcpyAsync(h_idx.data(), ws.top_k_idx, h_idx.size() * sizeof(int), hipMemcpyDeviceToHost, stream));
      HIP_OK(hipStreamSynchronize(stream));
      for (int e : h_idx) {
        if (e < 0 || e >= g.n_experts) throw std::out_of_range("inkling2: routed expert index out of range");
      }
      for (int t = 0; t < n_tokens; ++t) {
        const float* x_t = ws.mlp_in + size_t(t) * size_t(d);
        for (int k = 0; k < g.top_k; ++k) {
          const int slot_k = t * g.top_k + k;
          const int e = h_idx[size_t(slot_k)];
          float* gu_dst = ws.expert_gu + size_t(slot_k) * size_t(2 * g.moe_inter);
          LaunchInkling2Exl3Linear(lw.exl3_experts[size_t(e)].gate, x_t, 1, g.moe_inter, gu_dst, ws, stream);
          LaunchInkling2Exl3Linear(lw.exl3_experts[size_t(e)].up, x_t, 1, g.moe_inter, gu_dst + g.moe_inter, ws, stream);
        }
      }
      InklingMoeSoftcapActKernel<<<act_blocks, 256, 0, stream>>>(
          ws.expert_gu, n_tokens, g.top_k, g.moe_inter,
          g.mlp_gate_softcap, g.mlp_up_softcap, bf16_act_rounding, ws.expert_act);
      HIP_OK(hipGetLastError());
      for (int t = 0; t < n_tokens; ++t) {
        for (int k = 0; k < g.top_k; ++k) {
          const int slot_k = t * g.top_k + k;
          const int e = h_idx[size_t(slot_k)];
          LaunchInkling2Exl3Linear(lw.exl3_experts[size_t(e)].down,
                                   ws.expert_act + size_t(slot_k) * size_t(g.moe_inter),
                                   1, d, ws.expert_out + size_t(slot_k) * size_t(d), ws, stream);
        }
      }
    } else {
      InklingDenseMoeLinearKernel<<<dim3((2 * g.moe_inter + 7) / 8, n_tokens * g.top_k), 256, 0, stream>>>(
          ws.mlp_in, lw.dense_gate_up, ws.top_k_idx, n_tokens, g.top_k, d, 2 * g.moe_inter, false, ws.expert_gu);
      InklingMoeSoftcapActKernel<<<act_blocks, 256, 0, stream>>>(
          ws.expert_gu, n_tokens, g.top_k, g.moe_inter,
          g.mlp_gate_softcap, g.mlp_up_softcap, bf16_act_rounding, ws.expert_act);
      InklingDenseMoeLinearKernel<<<dim3((d + 7) / 8, n_tokens * g.top_k), 256, 0, stream>>>(
          ws.expert_act, lw.dense_down, ws.top_k_idx, n_tokens, g.top_k, g.moe_inter, d, true, ws.expert_out);
      HIP_OK(hipGetLastError());
    }

    InklingMoeWeightedSumKernel<<<dim3(d_blocks, n_tokens), 256, 0, stream>>>(
        ws.expert_out, ws.top_k_w, n_tokens, g.top_k, d, bf16_act_rounding, ws.o_lin);
    InklingPostMlpConvResidualKernel<<<dim3(d_blocks, n_tokens), 256, 0, stream>>>(
        ws.o_lin, lw.post_mlp_conv, conv_slot.mlp, ws.residual,
        n_tokens, d, g.sconv_kernel, bf16_act_rounding, ws.h_next);
    if (n_tokens > 1 && hist_len > 0) {
      InklingUpdateConvRingKernel<<<d_blocks, 256, 0, stream>>>(ws.o_lin, conv_slot.mlp, n_tokens, d, hist_len);
    }
    HIP_OK(hipGetLastError());

    std::swap(ws.h_cur, ws.h_next);
    if (on_app && (step.app >= 64 || ((on_app_mask >> step.app) & 1ULL))) {
      std::vector<float> h_host(size_t(n_tokens) * size_t(d));
      HIP_OK(hipMemcpyAsync(h_host.data(), ws.h_cur, tok_vec_bytes, hipMemcpyDeviceToHost, stream));
      HIP_OK(hipStreamSynchronize(stream));
      on_app(step.app, h_host);
    }
  }

  // 10. Final AttnRes + final_norm + unembed + logit softcap 30.0.
  if (logits_mode == ForwardLogitsMode::kSkipLogits) {
    // Synchronize before returning so the caller's `tokens` host buffer is safe after async H2D copy.
    HIP_OK(hipStreamSynchronize(stream));
    st.pos = pos0 + n_tokens;
    return {};
  }

  const int logit_rows = (logits_mode == ForwardLogitsMode::kLastRowOnly) ? 1 : n_tokens;
  const int row_offset = (logits_mode == ForwardLogitsMode::kLastRowOnly) ? (n_tokens - 1) : 0;

  InklingFinalAttnResNormKernel<<<logit_rows, 256, final_smem, stream>>>(
      ws.h_cur, ws.blocks, n_blocks, dw.output_query, dw.final_norm,
      n_tokens, d, g.rms_norm_eps, bf16_act_rounding, ws.h_next, row_offset);
  HIP_OK(hipGetLastError());

  const int unembed_stride = dw.unembed.IsExl3() ? dw.unembed.out_dim : g.unpadded_vocab;
  RunInkling2Linear(dw.unembed, ws.h_next, logit_rows, unembed_stride, ws.logits, ws, stream);
  InklingLogitSoftcapKernel<<<dim3((g.unpadded_vocab + 255) / 256, logit_rows), 256, 0, stream>>>(
      ws.logits, logit_rows, g.unpadded_vocab, unembed_stride, g.final_logit_softcap);
  HIP_OK(hipGetLastError());

  std::vector<float> out_logits(size_t(logit_rows) * size_t(g.unpadded_vocab));
  if (unembed_stride == g.unpadded_vocab) {
    HIP_OK(hipMemcpyAsync(out_logits.data(), ws.logits, out_logits.size() * sizeof(float),
                          hipMemcpyDeviceToHost, stream));
    HIP_OK(hipStreamSynchronize(stream));
  } else {
    std::vector<float> padded(size_t(logit_rows) * size_t(unembed_stride));
    HIP_OK(hipMemcpyAsync(padded.data(), ws.logits, padded.size() * sizeof(float),
                          hipMemcpyDeviceToHost, stream));
    HIP_OK(hipStreamSynchronize(stream));
    for (int t = 0; t < logit_rows; ++t) {
      std::copy_n(padded.data() + size_t(t) * size_t(unembed_stride), size_t(g.unpadded_vocab),
                  out_logits.data() + size_t(t) * size_t(g.unpadded_vocab));
    }
  }
  st.pos = pos0 + n_tokens;
  return out_logits;
}

}  // namespace crucible::inkling2
