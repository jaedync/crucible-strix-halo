// GPU forward pass orchestrator for inkling2_loop (gfx1151).
// Supports prefill (R > 1), chunked decode, and cached single-token decode (R = 1),
// dispatching each linear through EXL3 mul1 K=2..8 or dense FP32.
#pragma once

#include "../../layers/ablation_inplace_device.h"
#include "dflash_geometry.h"
#include "gpu_arena.h"
#include "gpu_attention_flash.h"
#include "gpu_kernels.h"
#include "gpu_moe_kernels.h"
#include "gpu_mtp_state.h"
#include "gpu_prefill_wmma.h"
#include "gpu_state.h"

#include <algorithm>
#include <functional>
#include <stdexcept>
#include <vector>

namespace crucible::inkling2 {

inline constexpr size_t kMaxDeviceLdsBytes = 65536;
inline constexpr size_t kPrepStaticLdsMargin = 2048;  // Covers static reductions and attention weights.

inline void RunInkling2Linear(
    const Inkling2LinearRef& lin, const float* d_src, int n_tokens, int out_stride,
    float* d_dst, Inkling2DeviceWorkspace& ws, hipStream_t stream = nullptr) {
  if (lin.IsExl3()) {
    LaunchInkling2Exl3Linear(lin, d_src, n_tokens, out_stride, d_dst, ws, stream);
    return;
  }
  if (lin.in_dim <= 0 || lin.out_dim <= 0 || out_stride < lin.out_dim) {
    throw std::invalid_argument("inkling2: invalid dense linear descriptor");
  }
  LaunchInklingDense(lin, d_src, n_tokens, out_stride, d_dst, stream);
}

// Unselected tokens must have zero sampling mass. Softcapping a masked logit would turn it into -30.
__global__ void __launch_bounds__(128) ScatterScreenLogits(
    const float* rescored, const int* chosen, int vocab, int stride, float cap, float* logits) {
  const int slot = blockIdx.y * gridDim.x + blockIdx.x;
  const int token = chosen[slot] * 128 + int(threadIdx.x);
  if (token >= 0 && token < vocab) {
    logits[blockIdx.y * stride + token] = DevSoftcap(rescored[slot * 128 + threadIdx.x], cap);
  }
}

inline void ProjectInkling2Head(const Inkling2DeviceWeights& dw, const float* input, int rows, float* output,
                                Inkling2DeviceWorkspace& ws, hipStream_t stream, int blocks = 0) {
  const auto& g = dw.geom;
  const int stride = dw.unembed.IsExl3() ? dw.unembed.out_dim : g.unpadded_vocab;
  if (blocks) {
    auto& screen = *ws.screen;
    auto& scratch = screen.scratch;
    screen.weights.Score(input, ws.exl3_xh, rows, blocks, nullptr, scratch, stream);
    HIP_OK(hipMemsetD32Async(reinterpret_cast<hipDeviceptr_t>(output), 0xff800000u, size_t(rows) * stride, stream));
    ScatterScreenLogits<<<dim3(blocks, rows), 128, 0, stream>>>(
        scratch.rescored, scratch.chosen, g.unpadded_vocab, stride, g.final_logit_softcap, output);
  } else {
    RunInkling2Linear(dw.unembed, input, rows, stride, output, ws, stream);
    InklingLogitSoftcapKernel<<<dim3((g.unpadded_vocab + 255) / 256, rows), 256, 0, stream>>>(
        output, rows, g.unpadded_vocab, stride, g.final_logit_softcap);
  }
  HIP_OK(hipGetLastError());
}

// Match the physical order of Inkling2DeviceState: K, V, attention and
// MLP histories per visit, then a separate pool with the sliding K/V pairs.
template <class Kv>
__global__ void InklingCommitVerifyKernel(float* conv, const float* next_conv, Kv* swa, const Kv* next_swa,
                                          int apps, int kv, int d, int hist, int cap, int stride, int pos, int keep) {
  const int c = blockIdx.x * 256 + threadIdx.x;
  const int matrix = blockIdx.y;
  if (matrix >= 4 * apps) {
    const size_t first = size_t(matrix - 4 * apps) * kv;
    CommitVerifyChannel(swa, next_swa, first, kv, cap, stride, pos, keep, true, c);
  } else {
    const int group = matrix % 4;
    const size_t first = size_t(matrix / 4) * 2 * (size_t(kv) + d) +
                         (group < 2 ? size_t(group) * kv : 2 * size_t(kv) + (group - 2) * size_t(d));
    CommitVerifyChannel(conv, next_conv, first, group < 2 ? kv : d, hist, stride, pos, keep, false, c);
  }
}

inline void CommitVerifyPrefix(Inkling2DeviceState& st, Inkling2VerifyStaging& stage, int keep, hipStream_t stream) {
  if (stage.source != &st || stage.pos != st.pos || keep < 1 || keep > stage.rows || stage.kv_format != st.kv_format) {
    throw std::logic_error("inkling2: invalid or stale verification prefix");
  }
  stage.source = nullptr;
  const auto& g = st.geom;
  const int kv = g.kv_heads * g.head_dim;
  const dim3 grid((std::max(kv, g.hidden) + 255) / 256, 4 * g.LogicalApps() + 2 * g.TotalSlidingApps());
  WithKvElement(st.kv_format, [&]<class Kv>() {
    InklingCommitVerifyKernel<Kv><<<grid, 256, 0, stream>>>(
        reinterpret_cast<float*>(st.conv_arena.base), reinterpret_cast<float*>(stage.conv.base),
        reinterpret_cast<Kv*>(st.kv_arena.base), reinterpret_cast<Kv*>(stage.swa.base),
        g.LogicalApps(), kv, g.hidden, g.sconv_kernel - 1, std::min(g.sliding_window, st.max_ctx),
        stage.max_rows, st.pos, keep);
  });
  HIP_OK(hipGetLastError());
  st.pos += keep;
}

// Fail-closed host checks shared by the eager and the graph entry points.
inline void ValidateForwardTokensGpu(
    const Inkling2DeviceWeights& dw, std::span<const int> tokens,
    const Inkling2DeviceState& st, const Inkling2DeviceWorkspace& ws, bool bf16_act_rounding,
    ForwardLogitsMode logits_mode, const Inkling2MtpDeviceWorkspace* tap_ws,
    const Inkling2VerifyStaging* verify, DFlashTapBuffer capture = {}) {
  const auto& g = dw.geom;
  if (!g.IsValid()) throw std::invalid_argument("inkling2: invalid GPU weights geometry");
  if (g.MaxBlockStates() >= kMaxAttnResBlocks || g.n_experts > kMaxMoeExperts ||
      g.head_dim > kMaxHeadDim || g.sconv_kernel > kMaxSconvK || g.d_rel > 32) {
    throw std::invalid_argument("inkling2: geometry exceeds GPU kernel static LDS limits");
  }
  if (!(st.geom == g) || !(ws.geom == g)) throw std::invalid_argument("inkling2: GPU state/workspace mismatch");
  // Check the formats before a device copy, a capture or a replay. The graph key does not hold the staging format.
  RequireKvFormat(st, bf16_act_rounding, verify);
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
    if (!lw.exl3_experts && (!lw.block_gu.values || !lw.block_down.values) &&
        (!lw.dense_gate_up || !lw.dense_down)) {
      throw std::invalid_argument("inkling2: missing MoE expert weights");
    }
  }

  const size_t prep_smem = CheckedMulBytes(CheckedAddBytes(CheckedMulBytes(2, size_t(g.hidden)),
                                                           size_t(g.loop_gate_rank)),
                                           sizeof(float));
  if (CheckedAddBytes(prep_smem, kPrepStaticLdsMargin) > kMaxDeviceLdsBytes) {
    throw std::invalid_argument("inkling2: dynamic LDS budget exceeds 64 KiB for gfx1151");
  }

  const int n_tokens = int(tokens.size());
  const bool screen = ScreenBlocks(logits_mode) != 0;
  if (screen && (!ws.screen || n_tokens > kHeadScreenMaxRows || NumericsExact())) {
    throw std::invalid_argument("inkling2: invalid head screening mode");
  }
  const bool all_rows = screen || logits_mode == ForwardLogitsMode::kAllRows;
  if (verify && (verify->geom != g || n_tokens < 2 || n_tokens > verify->max_rows || !all_rows || verify->source)) {
    throw std::invalid_argument("inkling2: invalid verification batch or pending prefix");
  }
  if (n_tokens == 0) return;
  if (capture.geom && (tap_ws || !capture.rows || capture.capacity < n_tokens ||
                       !ValidateDFlashAgainstTarget(*capture.geom, g))) {
    throw std::invalid_argument("inkling2: incompatible DFlash tap buffer");
  }
  if (tap_ws && (!ValidateMtpAgainstTarget(tap_ws->geom, g) || n_tokens > tap_ws->max_warm_tokens)) {
    throw std::invalid_argument("inkling2: incompatible MTP tap workspace");
  }
  if (n_tokens > ws.max_tokens) throw std::out_of_range("inkling2: token batch exceeds workspace max_tokens");
  ws.ValidateRoute(st.route, tokens.size());
  if (all_rows && n_tokens > ws.max_logit_rows) {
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
}

// Enqueues every device operation of one forward, from the embedding to the
// logit softcap. It has no host synchronization and no host-memory copies
// unless `on_app` is set, so a stream capture can record it. With `pos_dev`
// set, every position-dependent kernel reads the position from device memory.
// ws.tokens must already hold the `n_tokens` token IDs.
template<class Rows = SerialRows>
inline void EnqueueForwardBody(
    const Inkling2DeviceWeights& dw, int n_tokens, int pos0, const int* pos_dev,
    Inkling2DeviceState& st, Inkling2DeviceWorkspace& ws, bool bf16_act_rounding,
    const std::function<void(int, const std::vector<float>&)>& on_app, hipStream_t stream,
    ForwardLogitsMode logits_mode, uint64_t on_app_mask, Inkling2MtpDeviceWorkspace* tap_ws,
    Inkling2VerifyStaging* verify, DFlashTapBuffer capture = {}, crucible::FamilyAblationPass abl = {},
    Rows rows = {}) {
  constexpr bool tree = std::is_same_v<Rows, BranchRows>;
  const auto g = dw.geom.WithRoute(st.route);
  const size_t final_smem = CheckedMulBytes(size_t(g.hidden), sizeof(float));
  const int d = g.hidden;
  const int q_dim = g.q_heads * g.head_dim;
  const int kv_dim = g.kv_heads * g.head_dim;
  const int r_dim = g.q_heads * g.d_rel;
  const size_t tok_vec_bytes = CheckedMul3(size_t(n_tokens), size_t(d), sizeof(float));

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

  if (capture.geom && DFlashTapForEmbedding(*capture.geom) == 0) {
    const size_t bytes = size_t(d) * sizeof(float);
    HIP_OK(hipMemcpy2DAsync(capture.rows, bytes * capture.geom->num_taps, ws.h_cur, bytes, bytes,
                            n_tokens, hipMemcpyDeviceToDevice, stream));
  }
  const auto sched = g.BuildSchedule();
  int n_blocks = 0;
  int n_pre_blocks = 0;
  int n_prev_blocks = 0;
  const int hist_len = g.sconv_kernel > 1 ? (g.sconv_kernel - 1) : 0;

  // With history length equal to batch length this kernel stores every
  // convolution input, including the rows a rejection would otherwise lose.
  auto update_conv = [&](const float* input, float* ring, int channels) {
    float* dest = verify ? verify->ConvRows(st, ring) : ring;
    InklingUpdateConvRingKernel<<<(channels + 255) / 256, 256, 0, stream>>>(
        input, dest, n_tokens, channels, verify ? n_tokens : hist_len);
  };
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
    if (pos_dev && !crucible::NumericsExact() && n_tokens >= 16) {
      throw std::logic_error("inkling2: prefill needs a host position");
    }
    const float* msg_q_ptr =
        step.has_msg ? (dw.message_query + size_t(step.loop_idx) * 4 * size_t(d)) : nullptr;
    float* block_write_dst =
        step.is_boundary ? (ws.blocks + size_t(n_blocks) * size_t(n_tokens) * size_t(d)) : nullptr;

    // 2. AttnPrep: AttnRes + MessageGate + Input RMSNorm + boundary save.
    InklingAttnPrepParams prep{};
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
    prep.scratch = ws.prep_scratch;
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
    LaunchInklingAttnPrep(prep, stream);

    // 3. Attention projections (EXL3 mul1 K=2..8 or dense FP32).
    if (lw.wq.IsExl3()) {
      Exl3ProjectionBatch batch;
      batch.Add(lw.wq, ws.q_in, ws.q_lin, d, q_dim);
      batch.Add(lw.wk, ws.k_in, ws.k_lin, d, kv_dim);
      batch.Add(lw.wv, ws.v_in, ws.v_lin, d, kv_dim);
      batch.Add(lw.wr, ws.q_in, ws.rel_lin, d, r_dim);
      batch.Add(lw.gate_attn, ws.q_in, ws.gate_lin, d, q_dim);
      const size_t partial_cap = size_t(ws.exl3_r) * size_t(ws.max_io);
      const size_t gu_bytes = CheckedMul4(size_t(ws.max_tokens), size_t(ws.geom.top_k),
                                          size_t(2 * g.moe_inter), sizeof(float));
      const size_t xh_need = CheckedMul3(size_t(batch.count), size_t(n_tokens), size_t(d) * sizeof(__half));
      if (!crucible::NumericsExact() && n_tokens >= 64 && xh_need <= gu_bytes) {
        // ws.expert_gu is dead throughout the attention block; reuse it for pre-transformed FP16 WHT-128 inputs.
        if (n_tokens == 64) {
          LaunchExl3Wmma64Projections(batch, n_tokens, reinterpret_cast<__half*>(ws.expert_gu), stream);
        } else {
          LaunchExl3Wmma128Projections(batch, n_tokens, reinterpret_cast<__half*>(ws.expert_gu), stream);
        }
      } else if (!crucible::NumericsExact() && n_tokens >= 16) {
        LaunchExl3Wmma32Projections(batch, n_tokens, stream);
      } else if (crucible::NumericsExact() || n_tokens != 8 ||
                 !LaunchExl3ProjectionsSplit8(batch, ws.exl3_partial, partial_cap, 2, stream)) {
        LaunchExl3Projections(batch, n_tokens, stream);
      }
    } else {
      RunInkling2Linear(lw.wq, ws.q_in, n_tokens, q_dim, ws.q_lin, ws, stream);
      RunInkling2Linear(lw.wk, ws.k_in, n_tokens, kv_dim, ws.k_lin, ws, stream);
      RunInkling2Linear(lw.wv, ws.v_in, n_tokens, kv_dim, ws.v_lin, ws, stream);
      RunInkling2Linear(lw.wr, ws.q_in, n_tokens, r_dim, ws.rel_lin, ws, stream);
      RunInkling2Linear(lw.gate_attn, ws.q_in, n_tokens, q_dim, ws.gate_lin, ws, stream);
    }

    // 4. K/V ShortConv + K L2Clip + V UnweightedRMSNorm + KV write (staged for multi-token SWA).
    const TargetKvSlot& kv_slot = st.kv[size_t(slot)];
    const DeviceConvSlot& conv_slot = st.conv[size_t(slot)];
    const bool exact = crucible::NumericsExact();
    auto attention = [&]<class Kv>() {
      Kv* const kv_k = kv_slot.K<Kv>();
      Kv* const kv_v = kv_slot.V<Kv>();
      const bool stage_swa = !lw.is_full && n_tokens > 1;
      Kv* chunk_k = stage_swa && verify ? verify->KvRows(st, kv_k) : reinterpret_cast<Kv*>(ws.k_chunk);
      Kv* chunk_v = stage_swa && verify ? verify->KvRows(st, kv_v) : reinterpret_cast<Kv*>(ws.v_chunk);
      // The SWA commit precedes MoE on this stream. Verification uses dense rollback rows.
      const bool tiled = !tree && !exact && g.head_dim == 128 && n_tokens >= 16;
      const int pitch = stage_swa && !verify && tiled
                            ? int(SwaChunkPitch(kv_dim, n_tokens, ws.expert_slots * g.moe_inter, sizeof(Kv))) : kv_dim;
      if (pitch != kv_dim) {
        chunk_k = reinterpret_cast<Kv*>(ws.expert_gu);
        chunk_v = chunk_k + size_t(n_tokens) * pitch;
      }
      InklingKvConvClipKernel<Kv><<<dim3(g.kv_heads, n_tokens), 256, 0, stream>>>(
          ws.k_lin, ws.v_lin, ws.k_in, ws.v_in,
          lw.k_sconv_w, lw.k_sconv_dyn, lw.v_sconv_w, lw.v_sconv_dyn,
          conv_slot.k, conv_slot.v,
          stage_swa ? chunk_k : kv_k, stage_swa ? chunk_v : kv_v,
          n_tokens, pos0, pos_dev, g.kv_heads, g.head_dim, d, g.sconv_kernel,
          kv_slot.capacity, lw.is_full, stage_swa, g.qk_l2_clip, g.rms_norm_eps, bf16_act_rounding,
          (verify && hist_len > 0) ? verify->ConvRows(st, conv_slot.k) : nullptr,
          (verify && hist_len > 0) ? verify->ConvRows(st, conv_slot.v) : nullptr, pitch, rows, kv_slot.pages);
      if (!verify && n_tokens > 1 && hist_len > 0) {
        update_conv(ws.k_lin, conv_slot.k, kv_dim);
        update_conv(ws.v_lin, conv_slot.v, kv_dim);
      }
      HIP_OK(hipGetLastError());

      // 5. Q + Rel clip + log-scale + rel_proj + sink_proj.
      const int rel_ext = lw.is_full ? g.rel_extent : g.sliding_window;
      const int splits = !tree && !exact && lw.is_full ? SplitCount(ws, n_tokens, pos0, verify != nullptr) : 0;
      // Zero-materialization GQA-shared flash attention skips the [R, q_heads, rel_ext]
      // bias table and shares each KV tile across all 3 query heads. Require >=64 tokens
      // on SWA / within-rel chunks so the 8-KV-head grid saturates all 40 CUs.
      const bool flash = !tree && !exact && bf16_act_rounding && lw.exl3_experts &&
                         ((lw.is_full && pos0 >= rel_ext) || n_tokens >= 64) &&
                         rel_ext >= g.d_rel &&
                         FlashAttentionEligible(g.head_dim, g.q_heads, g.kv_heads, g.d_rel, n_tokens);
      if (n_tokens >= 32) {
        InklingQRelClipKernel<Rows, false><<<dim3(g.q_heads, n_tokens), 256, 0, stream>>>(
            ws.q_lin, ws.rel_lin, ws.q_in, lw.q_clip_s, lw.rel_clip_s, lw.rel_proj, lw.sink_proj,
            n_tokens, pos0, pos_dev, g.q_heads, g.head_dim, g.d_rel, rel_ext, d,
            lw.is_full, g.qk_l2_clip, g.rel_l2_clip, g.log_scale_n_floor, g.log_scale_alpha, bf16_act_rounding,
            ws.bias_table, ws.sinks, (flash || splits) ? ws.bias_table : nullptr, rows);
        LaunchInklingSinkProj(ws.q_in, lw.sink_proj, n_tokens, g.q_heads, d, ws.sinks, stream);
      } else {
        InklingQRelClipKernel<Rows, true><<<dim3(g.q_heads, n_tokens), 256, 0, stream>>>(
            ws.q_lin, ws.rel_lin, ws.q_in, lw.q_clip_s, lw.rel_clip_s, lw.rel_proj, lw.sink_proj,
            n_tokens, pos0, pos_dev, g.q_heads, g.head_dim, g.d_rel, rel_ext, d,
            lw.is_full, g.qk_l2_clip, g.rel_l2_clip, g.log_scale_n_floor, g.log_scale_alpha, bf16_act_rounding,
            ws.bias_table, ws.sinks, (flash || splits) ? ws.bias_table : nullptr, rows);
      }

      // 6. GQA SWA/FullAttn + rel bias + per-token sink + gated o_proj input.
      auto attend = [&]<bool Mini>() {
        InklingAttnGatedKernel<Mini, Kv><<<dim3(g.q_heads, n_tokens), 256, 0, stream>>>(
            ws.q_lin, kv_k, kv_v,
            stage_swa ? chunk_k : nullptr, stage_swa ? chunk_v : nullptr,
            ws.bias_table, ws.sinks, ws.gate_lin,
            n_tokens, pos0, pos_dev, g.q_heads, g.kv_heads, g.head_dim, rel_ext,
            g.sliding_window, kv_slot.capacity, lw.is_full, bf16_act_rounding, ws.attn_gated, rows, kv_slot.pages);
      };
      if (splits) {
        LaunchSplitFlash(ws.q_lin, kv_k, kv_v, ws.bias_table, lw.rel_proj, ws.sinks, ws.gate_lin,
                         n_tokens, pos0, pos_dev, g.q_heads, g.kv_heads, rel_ext, kv_slot.capacity, splits,
                         bf16_act_rounding, ws.expert_gu, ws.attn_gated, stream, kv_slot.pages);
      } else if (flash) {
        LaunchInklingAttnFlashT<kFlashRounded>(
            ws.q_lin, kv_k, kv_v, stage_swa ? chunk_k : nullptr, stage_swa ? chunk_v : nullptr,
            ws.bias_table, lw.rel_proj, ws.sinks, ws.gate_lin, n_tokens, pos0, g.q_heads, g.kv_heads, rel_ext,
            g.sliding_window, kv_slot.capacity, lw.is_full, bf16_act_rounding, ws.attn_gated, stream, pitch,
            kv_slot.pages);
      } else if (tiled) {
        InklingAttnPrefillWmmaKernel<Kv><<<dim3(g.q_heads, (n_tokens + 15) / 16), 128, 0, stream>>>(
            ws.q_lin, kv_k, kv_v,
            stage_swa ? chunk_k : nullptr, stage_swa ? chunk_v : nullptr,
            ws.bias_table, ws.sinks, ws.gate_lin,
            n_tokens, pos0, g.q_heads, g.kv_heads, rel_ext,
            g.sliding_window, kv_slot.capacity, lw.is_full, bf16_act_rounding, ws.attn_gated, pitch, kv_slot.pages);
      } else if (g.head_dim == 128) attend.template operator()<true>();
      else attend.template operator()<false>();
      if (stage_swa && !verify) {
        const int keep = std::min(n_tokens, kv_slot.capacity);
        const int start_t = n_tokens - keep;
        InklingCommitSwaChunkKernel<Kv><<<dim3((kv_dim + 255) / 256, keep), 256, 0, stream>>>(
            chunk_k, chunk_v, kv_k, kv_v, pos0, pos_dev, start_t, keep, kv_dim, kv_slot.capacity, pitch);
      }
    };
    WithKvElement(st.kv_format, attention);
    HIP_OK(hipGetLastError());

    // 7. o_proj + post-attn ShortConv + boundary residual update.
    const size_t gu_bytes_o = CheckedMul4(size_t(ws.max_tokens), size_t(ws.geom.top_k),
                                          size_t(2 * g.moe_inter), sizeof(float));
    const size_t xh_need_o = CheckedMul3(size_t(n_tokens), size_t(q_dim), sizeof(__half));
    if (!crucible::NumericsExact() && n_tokens >= 64 && lw.wo.IsExl3() && (q_dim % 128) == 0 && (d % 128) == 0 &&
        xh_need_o <= gu_bytes_o) {
      Exl3ProjectionBatch obatch;
      obatch.Add(lw.wo, ws.attn_gated, ws.o_lin, q_dim, d);
      LaunchExl3Wmma128Projections(obatch, n_tokens, reinterpret_cast<__half*>(ws.expert_gu), stream);
    } else if (!crucible::NumericsExact() && n_tokens >= 16 && lw.wo.IsExl3() && (q_dim % 128) == 0 && (d % 128) == 0) {
      Exl3ProjectionBatch obatch;
      obatch.Add(lw.wo, ws.attn_gated, ws.o_lin, q_dim, d);
      LaunchExl3Wmma32Projections(obatch, n_tokens, stream);
    } else if (!crucible::NumericsExact() && n_tokens == 8 && lw.wo.IsExl3() && (q_dim % 128) == 0 && (d % 128) == 0 &&
               d / 128 < 32) {
      Exl3ProjectionBatch obatch;
      obatch.Add(lw.wo, ws.attn_gated, ws.o_lin, q_dim, d);
      const size_t partial_cap = size_t(ws.exl3_r) * ws.max_io;
      if (!LaunchExl3ProjectionsSplit8(obatch, ws.exl3_partial, partial_cap, 4, stream)) {
        RunInkling2Linear(lw.wo, ws.attn_gated, n_tokens, d, ws.o_lin, ws, stream);
      }
    } else if (!crucible::NumericsExact() && n_tokens == 1 && lw.wo.IsExl3() && (q_dim % 128) == 0 && (d % 128) == 0 &&
               d / 128 < 32) {
      Exl3ProjectionBatch obatch;
      obatch.Add(lw.wo, ws.attn_gated, ws.o_lin, q_dim, d);
      const size_t partial_cap = size_t(ws.exl3_r) * ws.max_io;
      if (!LaunchExl3ProjectionsSplit1(obatch, ws.exl3_partial, partial_cap, 4, stream)) {
        RunInkling2Linear(lw.wo, ws.attn_gated, n_tokens, d, ws.o_lin, ws, stream);
      }
    } else {
      RunInkling2Linear(lw.wo, ws.attn_gated, n_tokens, d, ws.o_lin, ws, stream);
    }
    abl.ApplyAttnAt(step.phys, step.app, n_tokens, ws.o_lin, stream);
    const bool post_attn = abl.HasPostAttn(step.phys, step.app);
    const int d_blocks = (d + 255) / 256;
    InklingPostAttnConvResidualKernel<<<dim3(d_blocks, n_tokens), 256, 0, stream>>>(
        ws.o_lin, lw.post_attn_conv, conv_slot.attn, ws.h_cur,
        n_tokens, d, g.sconv_kernel, step.is_boundary || post_attn, ws.residual,
        (verify && hist_len > 0) ? verify->ConvRows(st, conv_slot.attn) : nullptr, rows);
    if (post_attn) {
      abl.ApplyPostAttn(step.phys, step.app, n_tokens, ws.residual,
                        step.is_boundary ? nullptr : ws.h_cur, stream);
    }
    if (!verify && n_tokens > 1 && hist_len > 0) {
      update_conv(ws.o_lin, conv_slot.attn, d);
    }
    HIP_OK(hipGetLastError());
    if (step.is_boundary) ++n_blocks;

    // 8. MLP Prep (AttnRes + ctrl_mlp + mlp_norm) + FP32 Top-K Router (n_shared_experts = 0).
    InklingAttnPrepParams mlp{};
    mlp.mlp = true;
    mlp.h_in = ws.residual;
    mlp.blocks = ws.blocks;
    mlp.n_blocks = n_blocks;
    mlp.attn_query = lw.mlp_query;
    mlp.msg_mlp_out = ws.msg_mlp;
    mlp.ctrl[0] = lw.ctrl_mlp;
    mlp.norm[0] = lw.mlp_norm;
    mlp.out[0] = ws.mlp_in;
    mlp.scratch = ws.prep_scratch;
    mlp.n_tokens = n_tokens;
    mlp.hidden = d;
    mlp.rank = g.loop_gate_rank;
    mlp.eps = g.rms_norm_eps;
    mlp.has_msg = step.has_msg;
    mlp.bf16_act = bf16_act_rounding;
    LaunchInklingAttnPrep(mlp, stream);
    LaunchInklingRouter(mlp, lw, g, ws.top_k_idx, ws.top_k_w, stream);

    // 9. Routed MoE: gate_up -> softcapped SwiGLU -> down -> FP32 sum -> post-MLP ShortConv + residual.
    const size_t total_act = CheckedMul3(size_t(n_tokens), size_t(g.top_k), size_t(g.moe_inter));
    const unsigned act_blocks = static_cast<unsigned>((total_act + 255u) / 256u);
    const int slots = n_tokens * g.top_k;
    const bool packed_tiles = lw.block_gu.values && lw.block_down.values && d % 128 == 0 && g.moe_inter % 128 == 0;
    constexpr int kExl3LdsTileMaxDim = (48 * 1024) / (4 * static_cast<int>(sizeof(uint16_t)));  // 4 rows in 48 KiB LDS.
    constexpr int kExl3LdsWideMaxDim = (48 * 1024) / (8 * static_cast<int>(sizeof(uint16_t)));  // 8 rows in 48 KiB LDS.
    const bool exl3_tiles = lw.exl3_experts && std::max(d, g.moe_inter) <= kExl3LdsTileMaxDim;
    const bool exl3_wide = lw.exl3_experts && std::max(d, g.moe_inter) <= kExl3LdsWideMaxDim &&
                           lw.exl3_moe_max_k <= kExl3Row8MaxK;
    // Pre-transform scratch reuses ws.expert_act during gate/up and ws.expert_gu during down (0 extra VRAM).
    const bool exl3_wmma_ok = !crucible::NumericsExact() && n_tokens >= 16 && lw.exl3_experts &&
                              slots <= kMaxGroupedSlots && (d % 128) == 0 && (g.moe_inter % 128) == 0;
    const bool exl3_wmma128 = exl3_wmma_ok && n_tokens >= 64 &&
                              size_t(d) * sizeof(__half) <= size_t(g.moe_inter) * sizeof(float);
    const bool exl3_wmma32 = exl3_wmma_ok && !exl3_wmma128;
    const bool grouped = exl3_wmma_ok || (n_tokens > 1 && slots <= kMaxGroupedSlots && (packed_tiles || exl3_tiles));
    if (!grouped && slots > 65535) {
      throw std::invalid_argument("inkling2 MoE ungrouped slots (" + std::to_string(slots) +
                                  ") exceed HIP gridDim.y limit 65535");
    }
    const bool wide_groups = !lw.exl3_experts || exl3_wide;
    const bool k4_uniform = !exact && lw.exl3_experts && lw.exl3_moe_min_k == 4 && lw.exl3_moe_max_k == 4 &&
                            (d % 128) == 0 && (g.moe_inter % 128) == 0;
    const bool k4_grouped = k4_uniform && !exl3_wmma_ok && grouped && exl3_wide && n_tokens <= 8 &&
                            d >= 1152 && g.moe_inter >= 1152 &&
                            (d % 1152) == 0 && (g.moe_inter % 1152) == 0;
    const bool k4_row1 = k4_uniform && !grouped && n_tokens == 1 &&
                         d >= 256 && g.moe_inter >= 256 &&
                         size_t(std::max(d, g.moe_inter)) * sizeof(__half) <= 49152u &&
                         ((d >> 4) % crucible::kPrefetch) == 0 &&
                         ((g.moe_inter >> 4) % crucible::kPrefetch) == 0;
    const int bound = exl3_wmma_ok
                          ? GroupExpertInputsWmma(ws, g, slots, exl3_wmma128 ? 128 : 32, stream)
                          : (grouped ? GroupExpertInputs(ws, g, slots, wide_groups, stream, exl3_wide && n_tokens <= 8)
                                     : 0);
    const bool fuse_act_k4 = k4_grouped || k4_row1;
    auto project = [&](bool down) {
      const float* x = down ? (fuse_act_k4 ? ws.expert_gu : ws.expert_act) : (grouped ? ws.expert_out : ws.mlp_in);
      float* y = down ? ws.expert_out : ws.expert_gu;
      const int in = down ? g.moe_inter : d;
      const int out = down ? d : 2 * g.moe_inter;
      const auto packed = down ? lw.block_down : lw.block_gu;
      if (exl3_wmma128) {
        __half* xh_scratch = reinterpret_cast<__half*>(down ? ws.expert_gu : ws.expert_act);
        LaunchExl3Wmma128Routed(lw.exl3_experts, down ? x : ws.mlp_in, y, xh_scratch, slots, in, down ? d : g.moe_inter,
                                down, ws.groups, bound, stream, down ? nullptr : ws.sorted_slots, g.top_k);
      } else if (exl3_wmma32) {
        LaunchExl3Wmma32Routed(lw.exl3_experts, x, y, slots, in, down ? d : g.moe_inter, down, ws.groups, bound,
                               stream);
      } else if (k4_grouped) {
        LaunchRoutedExl3K4Grouped(lw.exl3_experts, x, y, slots, in, down ? d : g.moe_inter, down,
                                  ws.groups, bound, down && fuse_act_k4, g.mlp_gate_softcap, g.mlp_up_softcap,
                                  bf16_act_rounding, stream);
      } else if (k4_row1) {
        if (!LaunchRoutedExl3K4Row1(lw.exl3_experts, ws.top_k_idx, x, y, slots, in, down ? d : g.moe_inter,
                                    down, down && fuse_act_k4, g.mlp_gate_softcap, g.mlp_up_softcap,
                                    bf16_act_rounding, stream)) {
          throw std::logic_error("inkling2: LaunchRoutedExl3K4Row1 precondition mismatch");
        }
      } else if (lw.exl3_experts) {
        LaunchRoutedExl3(lw.exl3_experts, ws.top_k_idx, x, y, slots, g.top_k, in,
                          down ? d : g.moe_inter, down, stream, grouped ? ws.groups : nullptr, bound, exl3_wide);
      } else if (grouped) {
        LaunchGroupedBlockFp(packed, x, ws.groups, bound, in, out, down, y, stream);
      } else if (packed.values) {
        LaunchBlockFp(packed, x, ws.top_k_idx, slots, g.top_k, in, out, down, y, stream);
      } else {
        InklingDenseMoeLinearKernel<<<dim3((out + 7) / 8, slots), 256, 0, stream>>>(
            x, down ? lw.dense_down : lw.dense_gate_up, ws.top_k_idx, n_tokens, g.top_k, in, out, down, y);
        HIP_OK(hipGetLastError());
      }
    };
    project(false);
    if (!fuse_act_k4) {
      InklingMoeSoftcapActKernel<<<act_blocks, 256, 0, stream>>>(
          ws.expert_gu, n_tokens, g.top_k, g.moe_inter,
          g.mlp_gate_softcap, g.mlp_up_softcap, bf16_act_rounding, ws.expert_act, grouped && lw.exl3_experts);
      HIP_OK(hipGetLastError());
    }
    project(true);

    // A tap refers to a logical visit, not a physical layer. Write it as
    // [token, tap, hidden] while the final residual is still in registers.
    float* tap = nullptr;
    const int num_taps = capture.geom ? capture.geom->num_taps : tap_ws ? tap_ws->geom.num_taps : 0;
    if (capture.geom) {
      const int k = DFlashTapAfterApp(*capture.geom, g, step.app);
      if (k >= 0) tap = capture.rows + size_t(k) * d;
    }
    for (int k = 0; tap_ws && k < num_taps; ++k) {
      if (tap_ws->geom.target_layer_ids[k] == step.app + 1) tap = tap_ws->taps + size_t(k) * d;
    }
    const bool pre_mlp = abl.HasMlp(step.phys, step.app);
    const bool post_mlp = abl.HasPostMlp(step.phys, step.app);
    if (!verify && n_tokens == 1 && !pre_mlp && !post_mlp) {
      InklingMoeWeightedSumPostConv1Kernel<<<dim3(d_blocks), 256, 0, stream>>>(
          ws.expert_out, ws.top_k_w, grouped ? ws.packed_rows : nullptr, lw.post_mlp_conv,
          conv_slot.mlp, ws.residual, g.top_k, d, g.sconv_kernel, bf16_act_rounding, ws.h_next, tap);
    } else {
      InklingMoeWeightedSumKernel<<<dim3(d_blocks, n_tokens), 256, 0, stream>>>(
          ws.expert_out, ws.top_k_w, n_tokens, g.top_k, d, bf16_act_rounding, ws.o_lin,
          grouped ? ws.packed_rows : nullptr);
      if (pre_mlp) abl.ApplyMlpAt(step.phys, step.app, n_tokens, ws.o_lin, stream);
      if (post_mlp) {
        InklingPostMlpConvResidualKernel<Rows, false><<<dim3(d_blocks, n_tokens), 256, 0, stream>>>(
            ws.o_lin, lw.post_mlp_conv, conv_slot.mlp, ws.residual,
            n_tokens, d, g.sconv_kernel, bf16_act_rounding, ws.h_next, nullptr, 0,
            (verify && hist_len > 0) ? verify->ConvRows(st, conv_slot.mlp) : nullptr, rows);
        abl.ApplyPostMlp(step.phys, step.app, n_tokens, ws.h_next, ws.residual, tap, num_taps, bf16_act_rounding,
                         stream);
      } else {
        InklingPostMlpConvResidualKernel<Rows, true><<<dim3(d_blocks, n_tokens), 256, 0, stream>>>(
            ws.o_lin, lw.post_mlp_conv, conv_slot.mlp, ws.residual,
            n_tokens, d, g.sconv_kernel, bf16_act_rounding, ws.h_next, tap, num_taps,
            (verify && hist_len > 0) ? verify->ConvRows(st, conv_slot.mlp) : nullptr, rows);
      }
      if (!verify && n_tokens > 1 && hist_len > 0) {
        update_conv(ws.o_lin, conv_slot.mlp, d);
      }
    }
    HIP_OK(hipGetLastError());

    std::swap(ws.h_cur, ws.h_next);
    if (on_app && (step.app >= 64 || ((on_app_mask >> step.app) & 1ULL))) {
      std::vector<float> h_host(size_t(n_tokens) * size_t(d));
      const crucible::runtime::PassWait<crucible::runtime::StreamEvent>::Pause wait_pause(ws.pass_wait, stream);
      HIP_OK(hipMemcpyAsync(h_host.data(), ws.h_cur, tok_vec_bytes, hipMemcpyDeviceToHost, stream));
      HIP_OK(hipStreamSynchronize(stream));
      on_app(step.app, h_host);
    }
  }

  // 10. Final AttnRes + final_norm + unembed + logit softcap 30.0.
  const int logit_rows = (logits_mode == ForwardLogitsMode::kLastRowOnly) ? 1 : n_tokens;
  const int row_offset = n_tokens - logit_rows;
  // The last DFlash feature is the normalized output, not the last residual.
  // Even prompt chunks without logits contribute context to the draft.
  if (capture.geom || logits_mode != ForwardLogitsMode::kSkipLogits) {
    const int norm_rows = capture.geom ? n_tokens : logit_rows;
    float* last = capture.geom ? capture.rows + size_t(DFlashFinalNormTap(*capture.geom)) * d : nullptr;
    InklingFinalAttnResNormKernel<<<norm_rows, 256, final_smem, stream>>>(
        ws.h_cur, ws.blocks, n_blocks, dw.output_query, dw.final_norm, n_tokens, d, g.rms_norm_eps,
        bf16_act_rounding, ws.h_next, n_tokens - norm_rows, last, capture.geom ? capture.geom->num_taps : 0);
    HIP_OK(hipGetLastError());
  }
  if (logits_mode == ForwardLogitsMode::kSkipLogits) return;

  const float* head_input = ws.h_next + (capture.geom ? size_t(row_offset) * d : 0);
  ProjectInkling2Head(dw, head_input, logit_rows, ws.logits, ws, stream, ScreenBlocks(logits_mode));
}

// Copies the logits to the host, waits for the stream and advances the
// position (or records the pending verification prefix).
inline std::vector<float> FinishForwardTokensGpu(
    const Inkling2DeviceWeights& dw, int n_tokens, int pos0, Inkling2DeviceState& st,
    Inkling2DeviceWorkspace& ws, hipStream_t stream, ForwardLogitsMode logits_mode,
    Inkling2VerifyStaging* verify) {
  const auto& g = dw.geom;
  // Sleep before sync or pageable D2H copy on long prompt passes so the CPU yields package power to the GPU.
  ws.pass_wait.Sleep(stream);
  if (logits_mode == ForwardLogitsMode::kSkipLogits) {
    // Synchronize before returning so the caller's `tokens` host buffer is safe after async H2D copy.
    HIP_OK(hipStreamSynchronize(stream));
    st.pos = pos0 + n_tokens;
    return {};
  }
  const int logit_rows = (logits_mode == ForwardLogitsMode::kLastRowOnly) ? 1 : n_tokens;
  const int unembed_stride = dw.unembed.IsExl3() ? dw.unembed.out_dim : g.unpadded_vocab;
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
  if (verify) {
    verify->source = &st;
    verify->pos = pos0;
    verify->rows = n_tokens;
  } else {
    st.pos = pos0 + n_tokens;
  }
  return out_logits;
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
    uint64_t on_app_mask = ~0ULL, Inkling2MtpDeviceWorkspace* tap_ws = nullptr,
    Inkling2VerifyStaging* verify = nullptr, DFlashTapBuffer capture = {}, crucible::FamilyAblationPass abl = {}) {
  ValidateForwardTokensGpu(dw, tokens, st, ws, bf16_act_rounding, logits_mode, tap_ws, verify, capture);
  const int n_tokens = int(tokens.size());
  if (n_tokens == 0) return {};
  ws.pass_wait.Begin(n_tokens >= crucible::runtime::kLongPassMinRows);
  const int pos0 = st.pos;
  HIP_OK(hipMemcpyAsync(ws.tokens, tokens.data(), size_t(n_tokens) * sizeof(int), hipMemcpyHostToDevice, stream));
  EnqueueForwardBody(dw, n_tokens, pos0, nullptr, st, ws, bf16_act_rounding, on_app, stream, logits_mode,
                     on_app_mask, tap_ws, verify, capture, abl);
  return FinishForwardTokensGpu(dw, n_tokens, pos0, st, ws, stream, logits_mode, verify);
}

}  // namespace crucible::inkling2
