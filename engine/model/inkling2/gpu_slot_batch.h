// Concurrent multi-slot AR decode for inkling2_loop (gfx1151).
// One step decodes one token for each of B independent sequences (B = 1..8).
// Row b of every shared workspace buffer belongs to slots[b].
//
// - Shared launches: embedding, AttnRes prep, message gates, EXL3 or dense
//   projections, router, grouped MoE and the output head see n_tokens = B.
//   These kernels are row-independent: each row keeps the FP32 order of a
//   one-row launch (tests/inkling2/test_inkling2_exl3_gpu.hip checks
//   bulk == serial bytes). Grouped MoE reads each expert once for the batch.
// - Per-slot launches: K/V short conv, Q/rel clip, attention and the two
//   residual short convs read the slot's own conv rings, KV cache and
//   position. GQA-3 shares each KV load across three sibling query heads.
#pragma once

#include "gpu_forward_graph.h"
#include "gpu_slot_attention.h"

#include <algorithm>
#include <stdexcept>
#include <vector>

namespace crucible::inkling2 {

inline constexpr int kInkling2MaxDecodeSlots = 8;

// Synchronizes stream if an exception leaves after async H2D copies from host stack buffers.
struct SlotStreamSyncGuard {
  hipStream_t stream = nullptr;
  bool active = true;
  ~SlotStreamSyncGuard() {
    if (active) (void)hipStreamSynchronize(stream);
  }
};

inline void ValidateSlotBatchWeights(const Inkling2DeviceWeights& dw, const Inkling2DeviceWorkspace& ws) {
  const auto& g = dw.geom;
  if (!g.IsValid()) throw std::invalid_argument("inkling2: invalid GPU weights geometry");
  if (g.MaxBlockStates() >= kMaxAttnResBlocks || g.n_experts > kMaxMoeExperts ||
      g.head_dim > kMaxHeadDim || g.sconv_kernel > kMaxSconvK || g.d_rel > 32) {
    throw std::invalid_argument("inkling2: geometry exceeds GPU kernel static LDS limits");
  }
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
}

// Validate everything before the first launch so that a rejected batch
// changes no slot. Returns B.
inline int ValidateSlotBatch(const Inkling2DeviceWeights& dw, const std::vector<int>& tokens,
                             const std::vector<Inkling2DeviceState*>& slots, const Inkling2DeviceWorkspace& ws,
                             bool bf16_act_rounding, ForwardLogitsMode logits_mode, DFlashTapBuffer capture = {}) {
  ValidateSlotBatchWeights(dw, ws);
  const auto& g = dw.geom;
  const int b = int(tokens.size());
  if (b < 1 || b > kInkling2MaxDecodeSlots || slots.size() != tokens.size()) {
    throw std::invalid_argument("inkling2: slot batch needs 1..8 tokens and one state per token");
  }
  if (logits_mode != ForwardLogitsMode::kAllRows && logits_mode != ForwardLogitsMode::kSkipLogits) {
    throw std::invalid_argument("inkling2: slot batch needs all logits or no logits");
  }
  if (!(ws.geom == g)) throw std::invalid_argument("inkling2: slot batch workspace mismatch");
  if (b > ws.max_tokens) throw std::out_of_range("inkling2: slot batch exceeds workspace max_tokens");
  if (logits_mode == ForwardLogitsMode::kAllRows && b > ws.max_logit_rows) {
    throw std::out_of_range("inkling2: slot batch exceeds workspace max_logit_rows");
  }
  if (capture.geom && (!capture.rows || capture.capacity < b || !ValidateDFlashAgainstTarget(*capture.geom, g))) {
    throw std::invalid_argument("inkling2: invalid DFlashTapBuffer for slot batch");
  }
  for (int i = 0; i < b; ++i) {
    const Inkling2DeviceState* st = slots[size_t(i)];
    if (!st) throw std::invalid_argument("inkling2: null slot state");
    // Two rows on one state would race on its conv rings and KV rows.
    if (std::find(slots.begin(), slots.begin() + i, st) != slots.begin() + i) {
      throw std::invalid_argument("inkling2: duplicate slot state in batch");
    }
    if (!(st->geom == g)) throw std::invalid_argument("inkling2: slot state geometry mismatch");
    if (st->route != slots.front()->route) throw std::invalid_argument("inkling2: mixed routes in slot batch");
    if (st->kv_format != slots.front()->kv_format) {
      throw std::invalid_argument("inkling2: mixed KV formats in slot batch");
    }
    RequireKvFormat(*st, bf16_act_rounding);
    if (st->pos < 0 || st->pos >= st->max_ctx) throw std::out_of_range("inkling2: slot state is full");
    if (st->kv.size() != size_t(g.LogicalApps()) || st->conv.size() != size_t(g.LogicalApps())) {
      throw std::invalid_argument("inkling2: slot state has wrong cache slot count");
    }
    if (tokens[size_t(i)] < 0 || tokens[size_t(i)] >= g.vocab) {
      throw std::out_of_range("inkling2: token_id out of vocab");
    }
  }
  ws.ValidateRoute(slots.front()->route, tokens.size());
  return b;
}

inline void EnqueueSlotBatch(const Inkling2DeviceWeights& dw, const std::vector<Inkling2DeviceState*>& slots,
                             Inkling2DeviceWorkspace& ws, bool bf16_act_rounding, hipStream_t stream,
                             ForwardLogitsMode logits_mode, const int* positions, DFlashTapBuffer capture = {},
                             crucible::FamilyAblationPass abl = {}) {
  ValidateSlotBatchWeights(dw, ws);
  const int n = int(slots.size());
  if (n < 1 || n > kMaxSlotBatch) {
    throw std::invalid_argument("inkling2: EnqueueSlotBatch expects 1..kMaxSlotBatch slots");
  }
  const auto g = dw.geom.WithRoute(slots.front()->route);
  if (capture.geom && (!capture.rows || capture.capacity < n || !ValidateDFlashAgainstTarget(*capture.geom, g))) {
    throw std::invalid_argument("inkling2: invalid DFlashTapBuffer for EnqueueSlotBatch");
  }
  const int d = g.hidden;
  const int q_dim = g.q_heads * g.head_dim;
  const int kv_dim = g.kv_heads * g.head_dim;
  const int r_dim = g.q_heads * g.d_rel;
  const size_t tok_vec_bytes = CheckedMul3(size_t(n), size_t(d), sizeof(float));
  const size_t final_smem = CheckedMulBytes(size_t(d), sizeof(float));
  if (dw.quant_embed) {
    InklingQuantEmbedNormKernel<<<n, 256, 0, stream>>>(
        dw.embed_trellis, dw.embed_signs, dw.embed_norm, ws.tokens,
        n, d, dw.embed_groups, dw.embed_k, g.rms_norm_eps, bf16_act_rounding, ws.h_cur);
  } else {
    InklingDenseEmbedNormKernel<<<n, 256, 0, stream>>>(
        dw.dense_embed, dw.embed_norm, ws.tokens, n, d, g.rms_norm_eps, bf16_act_rounding, ws.h_cur);
  }
  HIP_OK(hipGetLastError());

  if (capture.geom && DFlashTapForEmbedding(*capture.geom) == 0) {
    const size_t bytes = size_t(d) * sizeof(float);
    HIP_OK(hipMemcpy2DAsync(capture.rows, bytes * capture.geom->num_taps, ws.h_cur, bytes, bytes,
                            n, hipMemcpyDeviceToDevice, stream));
  }

  const auto sched = g.BuildSchedule();
  int n_blocks = 0, n_pre_blocks = 0, n_prev_blocks = 0;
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
        HIP_OK(hipMemcpyAsync(ws.prev_blocks, ws.blocks + size_t(n_pre_blocks + 1) * size_t(n) * size_t(d),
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
    const int cache = step.cache_slot;

    // AttnRes + message gate + input norms (shared rows).
    InklingAttnPrepParams prep{};
    prep.h_in = ws.h_cur;
    prep.blocks = ws.blocks;
    prep.prev_blocks = ws.prev_blocks;
    prep.prev_h = ws.prev_h;
    prep.attn_query = lw.attn_query;
    prep.msg_queries = step.has_msg ? (dw.message_query + size_t(step.loop_idx) * 4 * size_t(d)) : nullptr;
    prep.ctrl[0] = lw.ctrl_q;
    prep.ctrl[1] = lw.ctrl_k;
    prep.ctrl[2] = lw.ctrl_v;
    prep.norm[0] = lw.is_full ? lw.q_input_norm : lw.input_norm;
    prep.norm[1] = lw.is_full ? lw.k_input_norm : lw.input_norm;
    prep.norm[2] = lw.is_full ? lw.v_input_norm : lw.input_norm;
    prep.block_write_dst = step.is_boundary ? (ws.blocks + size_t(n_blocks) * size_t(n) * size_t(d)) : nullptr;
    prep.msg_mlp_out = ws.msg_mlp;
    prep.scratch = ws.prep_scratch;
    prep.out[0] = ws.q_in;
    prep.out[1] = ws.k_in;
    prep.out[2] = ws.v_in;
    prep.n_blocks = n_blocks;
    prep.n_prev_blocks = n_prev_blocks;
    prep.n_tokens = n;
    prep.hidden = d;
    prep.rank = g.loop_gate_rank;
    prep.phys = step.phys;
    prep.eps = g.rms_norm_eps;
    prep.is_full = lw.is_full ? 1 : 0;
    prep.is_boundary = step.is_boundary ? 1 : 0;
    prep.has_msg = step.has_msg ? 1 : 0;
    prep.bf16_act = bf16_act_rounding ? 1 : 0;
    LaunchInklingAttnPrep(prep, stream);

    // Attention projections (shared rows; B < 16 keeps the non-WMMA kernels).
    if (lw.wq.IsExl3()) {
      Exl3ProjectionBatch batch;
      batch.Add(lw.wq, ws.q_in, ws.q_lin, d, q_dim);
      batch.Add(lw.wk, ws.k_in, ws.k_lin, d, kv_dim);
      batch.Add(lw.wv, ws.v_in, ws.v_lin, d, kv_dim);
      batch.Add(lw.wr, ws.q_in, ws.rel_lin, d, r_dim);
      batch.Add(lw.gate_attn, ws.q_in, ws.gate_lin, d, q_dim);
      const size_t partial_cap = size_t(ws.exl3_r) * size_t(ws.max_io);
      const bool ran_split8 =
          n == 8 && !crucible::NumericsExact() &&
          LaunchExl3ProjectionsSplit8(batch, ws.exl3_partial, partial_cap, 2, stream);
      if (!ran_split8) LaunchExl3Projections(batch, n, stream);
    } else {
      RunInkling2Linear(lw.wq, ws.q_in, n, q_dim, ws.q_lin, ws, stream);
      RunInkling2Linear(lw.wk, ws.k_in, n, kv_dim, ws.k_lin, ws, stream);
      RunInkling2Linear(lw.wv, ws.v_in, n, kv_dim, ws.v_lin, ws, stream);
      RunInkling2Linear(lw.wr, ws.q_in, n, r_dim, ws.rel_lin, ws, stream);
      RunInkling2Linear(lw.gate_attn, ws.q_in, n, q_dim, ws.gate_lin, ws, stream);
    }

    // Per-slot K/V conv, Q/rel clip and attention fused across all B slots
    // (bit-exact to B = 1 decode; per-slot fallback only when split-flash is active).
    static_assert(kInkling2MaxDecodeSlots <= kMaxSlotBatch);
    const int rel_ext = lw.is_full ? g.rel_extent : g.sliding_window;
    SlotBatchPtrs8 conv_k_ptrs{}, conv_v_ptrs{}, conv_attn_ptrs{}, conv_mlp_ptrs{};
    SlotBatchMeta8 slot_meta{};
    bool any_split = false;
    for (int b = 0; b < n; ++b) {
      Inkling2DeviceState& st = *slots[size_t(b)];
      const TargetKvSlot& kv_slot = st.kv[size_t(cache)];
      const DeviceConvSlot& conv_slot = st.conv[size_t(cache)];
      conv_k_ptrs.ptr[b] = conv_slot.k;
      conv_v_ptrs.ptr[b] = conv_slot.v;
      conv_attn_ptrs.ptr[b] = conv_slot.attn;
      conv_mlp_ptrs.ptr[b] = conv_slot.mlp;
      slot_meta.pos[b] = st.pos;
      slot_meta.kv_cap[b] = kv_slot.capacity;
      slot_meta.pages[b] = kv_slot.pages;
      if (lw.is_full && !crucible::NumericsExact() && SplitCount(ws, 1, st.pos) > 0) any_split = true;
    }
    auto attention = [&]<class Kv>() {
      SlotPointers<Kv> kv_k_ptrs{}, kv_v_ptrs{};
      for (int b = 0; b < n; ++b) {
        kv_k_ptrs.ptr[b] = slots[size_t(b)]->kv[size_t(cache)].template K<Kv>();
        kv_v_ptrs.ptr[b] = slots[size_t(b)]->kv[size_t(cache)].template V<Kv>();
      }
      InklingKvConvClipSlotsKernel<Kv><<<dim3(g.kv_heads, n), 256, 0, stream>>>(
          ws.k_lin, ws.v_lin, ws.k_in, ws.v_in,
          lw.k_sconv_w, lw.k_sconv_dyn, lw.v_sconv_w, lw.v_sconv_dyn,
          conv_k_ptrs, conv_v_ptrs, kv_k_ptrs, kv_v_ptrs,
          slot_meta, positions, n, g.kv_heads, g.head_dim, d, g.sconv_kernel,
          lw.is_full, g.qk_l2_clip, g.rms_norm_eps, bf16_act_rounding);
      if (!any_split) {
        InklingQRelClipSlotsKernel<<<dim3(g.q_heads, n), 256, 0, stream>>>(
            ws.q_lin, ws.rel_lin, ws.q_in,
            lw.q_clip_s, lw.rel_clip_s, lw.rel_proj, lw.sink_proj,
            slot_meta, positions, n, g.q_heads, g.head_dim, g.d_rel, rel_ext, d,
            lw.is_full, g.qk_l2_clip, g.rel_l2_clip, g.log_scale_n_floor, g.log_scale_alpha, bf16_act_rounding,
            ws.bias_table, ws.sinks);
        if constexpr (std::is_same_v<Kv, uint16_t>) {
          if (n > 1 && !crucible::NumericsExact() && Gqa3FlashShape(g)) {
            LaunchGatedSlotsGqa3(ws.q_lin, kv_k_ptrs, kv_v_ptrs, ws.bias_table, ws.sinks, ws.gate_lin,
                                 slot_meta, positions, n, g.kv_heads, rel_ext, g.sliding_window,
                                 lw.is_full, ws.attn_gated, stream);
            return;
          }
        }
        if (g.head_dim == 128) {
          InklingAttnGatedSlotsKernel<true, Kv><<<dim3(g.q_heads, n), 256, 0, stream>>>(
              ws.q_lin, kv_k_ptrs, kv_v_ptrs, ws.bias_table, ws.sinks, ws.gate_lin,
              slot_meta, positions, n, g.q_heads, g.kv_heads, g.head_dim, rel_ext,
              g.sliding_window, lw.is_full, bf16_act_rounding, ws.attn_gated);
        } else {
          InklingAttnGatedSlotsKernel<false, Kv><<<dim3(g.q_heads, n), 256, 0, stream>>>(
              ws.q_lin, kv_k_ptrs, kv_v_ptrs, ws.bias_table, ws.sinks, ws.gate_lin,
              slot_meta, positions, n, g.q_heads, g.kv_heads, g.head_dim, rel_ext,
              g.sliding_window, lw.is_full, bf16_act_rounding, ws.attn_gated);
        }
      } else {
        for (int b = 0; b < n; ++b) {
          Inkling2DeviceState& st = *slots[size_t(b)];
          const TargetKvSlot& kv_slot = st.kv[size_t(cache)];
          const size_t rb = size_t(b);
          const int* device_pos = positions ? positions + rb : nullptr;
          float* bias = ws.bias_table + rb * size_t(g.q_heads) * size_t(rel_ext);
          float* sinks = ws.sinks + rb * size_t(g.q_heads);
          const int splits = lw.is_full && !crucible::NumericsExact() ? SplitCount(ws, 1, st.pos) : 0;
          float* split_rel = splits ? ws.bias_table : nullptr;
          InklingQRelClipKernel<<<dim3(g.q_heads, 1), 256, 0, stream>>>(
              ws.q_lin + rb * q_dim, ws.rel_lin + rb * r_dim, ws.q_in + rb * d,
              lw.q_clip_s, lw.rel_clip_s, lw.rel_proj, lw.sink_proj,
              1, st.pos, device_pos, g.q_heads, g.head_dim, g.d_rel, rel_ext, d,
              lw.is_full, g.qk_l2_clip, g.rel_l2_clip, g.log_scale_n_floor, g.log_scale_alpha, bf16_act_rounding,
              bias, sinks, split_rel);
          if (splits) {
            LaunchSplitFlash(ws.q_lin + rb * q_dim, kv_k_ptrs.ptr[b], kv_v_ptrs.ptr[b], split_rel, lw.rel_proj, sinks,
                             ws.gate_lin + rb * q_dim, 1, st.pos, device_pos, g.q_heads, g.kv_heads, rel_ext,
                             kv_slot.capacity, splits, bf16_act_rounding, ws.expert_gu, ws.attn_gated + rb * q_dim,
                             stream, kv_slot.pages);
            continue;
          }
          auto attend = [&]<bool Mini>() {
            InklingAttnGatedKernel<Mini, Kv><<<dim3(g.q_heads, 1), 256, 0, stream>>>(
                ws.q_lin + rb * q_dim, kv_k_ptrs.ptr[b], kv_v_ptrs.ptr[b], nullptr, nullptr, bias, sinks, ws.gate_lin + rb * q_dim,
                1, st.pos, device_pos, g.q_heads, g.kv_heads, g.head_dim, rel_ext,
                g.sliding_window, kv_slot.capacity, lw.is_full, bf16_act_rounding, ws.attn_gated + rb * q_dim,
                SerialRows{}, kv_slot.pages);
          };
          if (g.head_dim == 128) attend.template operator()<true>();
          else attend.template operator()<false>();
        }
      }
    };
    WithKvElement(slots.front()->kv_format, attention);
    HIP_OK(hipGetLastError());

    // o_proj (shared rows) + multi-slot post-attention short conv.
    if (!crucible::NumericsExact() && n == 8 && lw.wo.IsExl3() && (q_dim % 128) == 0 && (d % 128) == 0 &&
        d / 128 < 32) {
      Exl3ProjectionBatch obatch;
      obatch.Add(lw.wo, ws.attn_gated, ws.o_lin, q_dim, d);
      const size_t partial_cap = size_t(ws.exl3_r) * size_t(ws.max_io);
      if (!LaunchExl3ProjectionsSplit8(obatch, ws.exl3_partial, partial_cap, 4, stream)) {
        RunInkling2Linear(lw.wo, ws.attn_gated, n, d, ws.o_lin, ws, stream);
      }
    } else {
      RunInkling2Linear(lw.wo, ws.attn_gated, n, d, ws.o_lin, ws, stream);
    }
    abl.ApplyAttnAt(step.phys, step.app, n, ws.o_lin, stream);
    const bool post_attn = abl.HasPostAttn(step.phys, step.app);
    const int d_blocks = (d + 255) / 256;
    InklingPostAttnConvResidualSlotsKernel<<<dim3(d_blocks, n), 256, 0, stream>>>(
        ws.o_lin, lw.post_attn_conv, conv_attn_ptrs, ws.h_cur,
        n, d, g.sconv_kernel, step.is_boundary || post_attn, ws.residual);
    if (post_attn) {
      abl.ApplyPostAttn(step.phys, step.app, n, ws.residual, step.is_boundary ? nullptr : ws.h_cur, stream);
    }
    HIP_OK(hipGetLastError());
    if (step.is_boundary) ++n_blocks;

    // MLP prep + router (shared rows).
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
    mlp.n_tokens = n;
    mlp.hidden = d;
    mlp.rank = g.loop_gate_rank;
    mlp.eps = g.rms_norm_eps;
    mlp.has_msg = step.has_msg;
    mlp.bf16_act = bf16_act_rounding;
    LaunchInklingAttnPrep(mlp, stream);
    LaunchInklingRouter(mlp, lw, g, ws.top_k_idx, ws.top_k_w, stream);

    // Routed MoE over B * top_k rows. Grouping reads each selected expert once
    // for every slot that routes to it (same dispatch as a B-row chunk).
    const size_t total_act = CheckedMul3(size_t(n), size_t(g.top_k), size_t(g.moe_inter));
    const unsigned act_blocks = static_cast<unsigned>((total_act + 255u) / 256u);
    const int rows = n * g.top_k;
    const bool packed_tiles = lw.block_gu.values && lw.block_down.values && d % 128 == 0 && g.moe_inter % 128 == 0;
    constexpr int kExl3LdsTileMaxDim = (48 * 1024) / (4 * static_cast<int>(sizeof(uint16_t)));
    constexpr int kExl3LdsWideMaxDim = (48 * 1024) / (8 * static_cast<int>(sizeof(uint16_t)));
    const bool exl3_tiles = lw.exl3_experts && std::max(d, g.moe_inter) <= kExl3LdsTileMaxDim;
    const bool exl3_wide = lw.exl3_experts && std::max(d, g.moe_inter) <= kExl3LdsWideMaxDim &&
                           lw.exl3_moe_max_k <= kExl3Row8MaxK;
    const bool grouped = rows <= kMaxGroupedSlots && (packed_tiles || exl3_tiles);
    const bool wide_groups = !lw.exl3_experts || exl3_wide;
    const bool k4_grouped = !crucible::NumericsExact() && grouped && exl3_wide && lw.exl3_experts &&
                            lw.exl3_moe_min_k == 4 && lw.exl3_moe_max_k == 4 &&
                            d >= 1152 && g.moe_inter >= 1152 && (d % 1152) == 0 && (g.moe_inter % 1152) == 0;
    const int bound = grouped ? GroupExpertInputs(ws, g, rows, wide_groups, stream, exl3_wide) : 0;
    auto project = [&](bool down) {
      const float* x = down ? (k4_grouped ? ws.expert_gu : ws.expert_act) : (grouped ? ws.expert_out : ws.mlp_in);
      float* y = down ? ws.expert_out : ws.expert_gu;
      const int in = down ? g.moe_inter : d;
      const int out = down ? d : 2 * g.moe_inter;
      const auto packed = down ? lw.block_down : lw.block_gu;
      if (k4_grouped) {
        LaunchRoutedExl3K4Grouped(lw.exl3_experts, x, y, rows, in, down ? d : g.moe_inter, down,
                                  ws.groups, bound, down, g.mlp_gate_softcap, g.mlp_up_softcap,
                                  bf16_act_rounding, stream);
      } else if (lw.exl3_experts) {
        LaunchRoutedExl3(lw.exl3_experts, ws.top_k_idx, x, y, rows, g.top_k, in, down ? d : g.moe_inter, down,
                         stream, grouped ? ws.groups : nullptr, bound, exl3_wide);
      } else if (grouped) {
        LaunchGroupedBlockFp(packed, x, ws.groups, bound, in, out, down, y, stream);
      } else if (packed.values) {
        LaunchBlockFp(packed, x, ws.top_k_idx, rows, g.top_k, in, out, down, y, stream);
      } else {
        InklingDenseMoeLinearKernel<<<dim3((out + 7) / 8, rows), 256, 0, stream>>>(
            x, down ? lw.dense_down : lw.dense_gate_up, ws.top_k_idx, n, g.top_k, in, out, down, y);
        HIP_OK(hipGetLastError());
      }
    };
    project(false);
    if (!k4_grouped) {
      InklingMoeSoftcapActKernel<<<act_blocks, 256, 0, stream>>>(
          ws.expert_gu, n, g.top_k, g.moe_inter, g.mlp_gate_softcap, g.mlp_up_softcap, bf16_act_rounding,
          ws.expert_act, grouped && lw.exl3_experts);
      HIP_OK(hipGetLastError());
    }
    project(true);
    float* tap = nullptr;
    const int num_taps = capture.geom ? capture.geom->num_taps : 0;
    if (capture.geom) {
      const int k = DFlashTapAfterApp(*capture.geom, g, step.app);
      if (k >= 0) tap = capture.rows + size_t(k) * d;
    }
    // Fused MoE weighted sum + multi-slot post-MLP short conv + residual + optional DFlash tap capture.
    const bool pre_mlp = abl.HasMlp(step.phys, step.app);
    const bool post_mlp = abl.HasPostMlp(step.phys, step.app);
    if (!pre_mlp && !post_mlp) {
      InklingMoeWeightedSumPostConvSlotsKernel<<<dim3(d_blocks, n), 256, 0, stream>>>(
          ws.expert_out, ws.top_k_w, grouped ? ws.packed_rows : nullptr, lw.post_mlp_conv, conv_mlp_ptrs,
          ws.residual, n, g.top_k, d, g.sconv_kernel, bf16_act_rounding, ws.h_next, tap, num_taps);
    } else {
      InklingMoeWeightedSumKernel<<<dim3(d_blocks, n), 256, 0, stream>>>(
          ws.expert_out, ws.top_k_w, n, g.top_k, d, bf16_act_rounding, ws.o_lin,
          grouped ? ws.packed_rows : nullptr);
      if (pre_mlp) abl.ApplyMlpAt(step.phys, step.app, n, ws.o_lin, stream);
      if (post_mlp) {
        InklingPostMlpConvResidualSlotsKernel<false><<<dim3(d_blocks, n), 256, 0, stream>>>(
            ws.o_lin, lw.post_mlp_conv, conv_mlp_ptrs, ws.residual, n, d, g.sconv_kernel, bf16_act_rounding,
            ws.h_next, nullptr, 0);
        abl.ApplyPostMlp(step.phys, step.app, n, ws.h_next, ws.residual, tap, num_taps, bf16_act_rounding, stream);
      } else {
        InklingPostMlpConvResidualSlotsKernel<true><<<dim3(d_blocks, n), 256, 0, stream>>>(
            ws.o_lin, lw.post_mlp_conv, conv_mlp_ptrs, ws.residual, n, d, g.sconv_kernel, bf16_act_rounding,
            ws.h_next, tap, num_taps);
      }
    }
    HIP_OK(hipGetLastError());
    std::swap(ws.h_cur, ws.h_next);
  }

  if (capture.geom || logits_mode != ForwardLogitsMode::kSkipLogits) {
    float* last = capture.geom ? capture.rows + size_t(DFlashFinalNormTap(*capture.geom)) * d : nullptr;
    InklingFinalAttnResNormKernel<<<n, 256, final_smem, stream>>>(
        ws.h_cur, ws.blocks, n_blocks, dw.output_query, dw.final_norm, n, d, g.rms_norm_eps, bf16_act_rounding,
        ws.h_next, 0, last, capture.geom ? capture.geom->num_taps : 0);
    HIP_OK(hipGetLastError());
  }
  if (logits_mode == ForwardLogitsMode::kSkipLogits) return;
  const int unembed_stride = dw.unembed.IsExl3() ? dw.unembed.out_dim : g.unpadded_vocab;
  RunInkling2Linear(dw.unembed, ws.h_next, n, unembed_stride, ws.logits, ws, stream);
  InklingLogitSoftcapKernel<<<dim3((g.unpadded_vocab + 255) / 256, n), 256, 0, stream>>>(
      ws.logits, n, g.unpadded_vocab, unembed_stride, g.final_logit_softcap);
  HIP_OK(hipGetLastError());

}

inline std::vector<float> FinishSlotBatch(const Inkling2DeviceWeights& dw,
                                          const std::vector<Inkling2DeviceState*>& slots, Inkling2DeviceWorkspace& ws,
                                          hipStream_t stream, ForwardLogitsMode logits_mode) {
  const auto& g = dw.geom;
  const int n = int(slots.size());
  auto advance = [&] {
    for (Inkling2DeviceState* st : slots) ++st->pos;
  };
  if (logits_mode == ForwardLogitsMode::kSkipLogits) {
    HIP_OK(hipStreamSynchronize(stream));
    advance();
    return {};
  }

  const int unembed_stride = dw.unembed.IsExl3() ? dw.unembed.out_dim : g.unpadded_vocab;
  std::vector<float> out_logits(size_t(n) * size_t(g.unpadded_vocab));
  HIP_OK(hipMemcpy2DAsync(out_logits.data(), size_t(g.unpadded_vocab) * sizeof(float), ws.logits,
                          size_t(unembed_stride) * sizeof(float), size_t(g.unpadded_vocab) * sizeof(float),
                          size_t(n), hipMemcpyDeviceToHost, stream));
  HIP_OK(hipStreamSynchronize(stream));
  advance();
  return out_logits;
}

// Decode one token per slot. tokens[b] advances slots[b] by one position.
// Returns [B, unpadded_vocab] logits for kAllRows, or nothing for kSkipLogits.
// The caller owns the states and the workspace and must not use them on
// another stream during the call. On a HIP error after the first launch
// the slot contents are undefined (positions are unchanged): poison them.
inline std::vector<float> ForwardSlotBatchGpu(
    const Inkling2DeviceWeights& dw, const std::vector<int>& tokens,
    const std::vector<Inkling2DeviceState*>& slots, Inkling2DeviceWorkspace& ws,
    bool bf16_act_rounding = false, hipStream_t stream = nullptr,
    ForwardLogitsMode logits_mode = ForwardLogitsMode::kAllRows, DFlashTapBuffer capture = {},
    crucible::FamilyAblationPass abl = {}) {
  const int n_slots = ValidateSlotBatch(dw, tokens, slots, ws, bf16_act_rounding, logits_mode, capture);
  ws.pass_wait.Begin(false);
  if (n_slots == 1) {
    // A one-slot batch is a plain decode step.
    return ForwardTokensGpu(dw, tokens, *slots[0], ws, bf16_act_rounding, nullptr, stream, logits_mode, 0, nullptr,
                            nullptr, capture, abl);
  }
  SlotStreamSyncGuard guard{stream};
  HIP_OK(hipMemcpyAsync(ws.tokens, tokens.data(), tokens.size() * sizeof(int), hipMemcpyHostToDevice, stream));
  EnqueueSlotBatch(dw, slots, ws, bf16_act_rounding, stream, logits_mode, nullptr, capture, abl);
  auto out = FinishSlotBatch(dw, slots, ws, stream, logits_mode);
  guard.active = false;
  return out;
}

inline std::vector<float> Inkling2ForwardGraphs::ForwardSlots(
    const Inkling2DeviceWeights& dw, const std::vector<int>& tokens,
    const std::vector<Inkling2DeviceState*>& slots, Inkling2DeviceWorkspace& ws,
    bool bf16, hipStream_t stream, ForwardLogitsMode mode, DFlashTapBuffer capture,
    crucible::FamilyAblationPass abl) {
  if (&dw != dw_ || !stream) throw std::invalid_argument("inkling2: invalid slot graph owner or stream");
  static_assert(kInkling2MaxDecodeSlots <= kMaxGraphForwardTokens);
  const int n = ValidateSlotBatch(dw, tokens, slots, ws, bf16, mode, capture);
  if (n == 1) return Forward(dw, tokens, *slots.front(), ws, bf16, stream, mode, nullptr, nullptr, capture, abl);
  ws.pass_wait.Begin(false);
  auto key = MakeKey(n, mode, bf16, *slots.front(), ws, nullptr, nullptr, capture, abl);
  std::array<int, kInkling2MaxDecodeSlots> positions{};
  for (int i = 0; i < n; ++i) {
    key.slot_kv[i] = reinterpret_cast<uintptr_t>(slots[i]->kv_arena.base);
    key.slot_page_table[i] = reinterpret_cast<uintptr_t>(slots[i]->page_table);
    key.slot_conv[i] = reinterpret_cast<uintptr_t>(slots[i]->conv_arena.base);
    key.slot_ctx[i] = slots[i]->max_ctx;
    key.slot_splits[i] = key.numerics_exact ? 0 : SplitCount(ws, 1, slots[i]->pos);
    positions[i] = slots[i]->pos;
  }
  auto* entry = cache_.Find(key);
  if (!entry) entry = &Capture(key, ws, stream, [&] {
    EnqueueSlotBatch(dw, slots, ws, bf16, stream, mode, pos_dev_, capture, abl);
  });
  // Guard declared after positions so unwind drains async H2D copies before positions leaves scope.
  SlotStreamSyncGuard guard{stream};
  HIP_OK(hipMemcpyAsync(ws.tokens, tokens.data(), n * sizeof(int), hipMemcpyHostToDevice, stream));
  HIP_OK(hipMemcpyAsync(pos_dev_, positions.data(), n * sizeof(int), hipMemcpyHostToDevice, stream));
  HIP_OK(hipGraphLaunch(entry->handle, stream));
  ws.h_cur = entry->extra.h_cur;
  ws.h_next = entry->extra.h_next;
  auto out = FinishSlotBatch(dw, slots, ws, stream, mode);
  guard.active = false;
  return out;
}

inline void Inkling2ForwardGraphs::ForwardSlotsOnDevice(
    const Inkling2DeviceWeights& dw, const std::vector<int>& tokens,
    const std::vector<Inkling2DeviceState*>& slots, Inkling2DeviceWorkspace& ws,
    bool bf16, hipStream_t stream, ForwardLogitsMode mode, DFlashTapBuffer capture,
    crucible::FamilyAblationPass abl) {
  if (&dw != dw_ || !stream) throw std::invalid_argument("inkling2: invalid slot graph owner or stream");
  static_assert(kInkling2MaxDecodeSlots <= kMaxGraphForwardTokens);
  const int n = ValidateSlotBatch(dw, tokens, slots, ws, bf16, mode, capture);
  if (n == 1) {
    ForwardOnDevice(dw, tokens, *slots.front(), ws, bf16, stream, mode, nullptr, nullptr, capture, abl);
    return;
  }
  ws.pass_wait.Begin(false);
  auto key = MakeKey(n, mode, bf16, *slots.front(), ws, nullptr, nullptr, capture, abl);
  for (int i = 0; i < n; ++i) {
    key.slot_kv[i] = reinterpret_cast<uintptr_t>(slots[i]->kv_arena.base);
    key.slot_page_table[i] = reinterpret_cast<uintptr_t>(slots[i]->page_table);
    key.slot_conv[i] = reinterpret_cast<uintptr_t>(slots[i]->conv_arena.base);
    key.slot_ctx[i] = slots[i]->max_ctx;
    key.slot_splits[i] = key.numerics_exact ? 0 : SplitCount(ws, 1, slots[i]->pos);
    host_tokens_[size_t(i)] = tokens[size_t(i)];
    host_positions_[size_t(i)] = slots[i]->pos;
  }
  auto* entry = cache_.Find(key);
  if (!entry) entry = &Capture(key, ws, stream, [&] {
    EnqueueSlotBatch(dw, slots, ws, bf16, stream, mode, pos_dev_, capture, abl);
  });
  HIP_OK(hipMemcpyAsync(ws.tokens, host_tokens_.data(), size_t(n) * sizeof(int), hipMemcpyHostToDevice, stream));
  HIP_OK(hipMemcpyAsync(pos_dev_, host_positions_.data(), size_t(n) * sizeof(int), hipMemcpyHostToDevice, stream));
  HIP_OK(hipGraphLaunch(entry->handle, stream));
  ws.h_cur = entry->extra.h_cur;
  ws.h_next = entry->extra.h_next;
  for (Inkling2DeviceState* st : slots) ++st->pos;
}

// ---------------------------------------------------------------------------
// Batched Multi-Stream Causal Verification (B = 2..8 slots x kv_rows = 2..8)
// ---------------------------------------------------------------------------
// Executes B * kv_rows tokens in one trunk pass so EXL3 attention projections,
// routed MoE experts, and unembed are read ONCE across all B speculative streams.
// Each slot's SWA KV and 4 short-conv histories stage into stagings[b]; caller
// samples logits on device and commits accepted prefixes via CommitVerifyPrefix.
inline void ValidateVerifySlotBatch(
    const Inkling2DeviceWeights& dw, const std::vector<int>& tokens,
    const std::vector<Inkling2DeviceState*>& slots,
    const std::vector<Inkling2VerifyStaging*>& stagings, int kv_rows,
    const Inkling2DeviceWorkspace& ws, DFlashTapBuffer capture) {
  ValidateSlotBatchWeights(dw, ws);
  const auto& g = dw.geom;
  const int b = int(slots.size());
  if (b < 2 || b > kInkling2MaxDecodeSlots || stagings.size() != slots.size() || kv_rows < 2 ||
      tokens.size() != size_t(b) * size_t(kv_rows)) {
    throw std::invalid_argument("inkling2: verify slot batch needs 2..8 slots, matching stagings, and B*kv_rows tokens");
  }
  const int n_total = b * kv_rows;
  if (!(ws.geom == g)) throw std::invalid_argument("inkling2: verify slot batch workspace mismatch");
  if (n_total > ws.max_tokens || n_total > ws.max_logit_rows) {
    throw std::out_of_range("inkling2: verify slot batch exceeds workspace token or logit capacity");
  }
  if (capture.geom && (!capture.rows || capture.capacity < n_total || !ValidateDFlashAgainstTarget(*capture.geom, g))) {
    throw std::invalid_argument("inkling2: invalid DFlashTapBuffer for verify slot batch");
  }
  for (int i = 0; i < b; ++i) {
    const Inkling2DeviceState* st = slots[size_t(i)];
    const Inkling2VerifyStaging* stg = stagings[size_t(i)];
    if (!st || !stg) throw std::invalid_argument("inkling2: null slot state or verify staging");
    if (std::find(slots.begin(), slots.begin() + i, st) != slots.begin() + i) {
      throw std::invalid_argument("inkling2: duplicate slot state in verify batch");
    }
    if (std::find(stagings.begin(), stagings.begin() + i, stg) != stagings.begin() + i) {
      throw std::invalid_argument("inkling2: duplicate verify staging in verify batch");
    }
    if (!(st->geom == g) || !(stg->geom == g)) throw std::invalid_argument("inkling2: verify slot geometry mismatch");
    if (st->route != slots.front()->route) throw std::invalid_argument("inkling2: mixed routes in verify batch");
    if (st->kv_format != slots.front()->kv_format || stg->kv_format != st->kv_format) {
      throw std::invalid_argument("inkling2: mixed KV formats in verify batch");
    }
    if (st->pos < 0 || kv_rows > st->max_ctx - st->pos) {
      throw std::out_of_range("inkling2: verify slot batch exceeds slot max_ctx");
    }
    if (kv_rows > stg->max_rows || stg->source != nullptr) {
      throw std::invalid_argument("inkling2: verify staging busy or too small");
    }
    if (st->kv.size() != size_t(g.LogicalApps()) || st->conv.size() != size_t(g.LogicalApps())) {
      throw std::invalid_argument("inkling2: verify slot cache count mismatch");
    }
  }
  ws.ValidateRoute(slots.front()->route, tokens.size());
  for (int tok : tokens) {
    if (tok < 0 || tok >= g.vocab) throw std::out_of_range("inkling2: verify token_id out of vocab");
  }
}

inline void ForwardVerifySlotBatchOnDevice(
    const Inkling2DeviceWeights& dw, const std::vector<int>& tokens,
    const std::vector<Inkling2DeviceState*>& slots,
    const std::vector<Inkling2VerifyStaging*>& stagings, int kv_rows,
    Inkling2DeviceWorkspace& ws, bool bf16_act_rounding, hipStream_t stream,
    DFlashTapBuffer capture = {}, crucible::FamilyAblationPass abl = {}) {
  ValidateVerifySlotBatch(dw, tokens, slots, stagings, kv_rows, ws, capture);
  RequireKvFormat(*slots.front(), bf16_act_rounding);
  ws.pass_wait.Begin(false);
  const auto g = dw.geom.WithRoute(slots.front()->route);
  const int n_slots = int(slots.size());
  const int n = n_slots * kv_rows;
  const int d = g.hidden;
  const int q_dim = g.q_heads * g.head_dim;
  const int kv_dim = g.kv_heads * g.head_dim;
  const int r_dim = g.q_heads * g.d_rel;
  const int hist_len = g.sconv_kernel > 1 ? (g.sconv_kernel - 1) : 0;
  const bool exact = crucible::NumericsExact();
  const size_t tok_vec_bytes = CheckedMul3(size_t(n), size_t(d), sizeof(float));
  const size_t final_smem = CheckedMulBytes(size_t(d), sizeof(float));
  const size_t gu_bytes = CheckedMul3(ws.expert_slots, size_t(2 * g.moe_inter), sizeof(float));
  const bool slot_flash = !exact && bf16_act_rounding && Gqa3FlashShape(g) && kv_rows <= kSplitVerifyMaxRows;
  int max_pos = 0;
  for (const auto* slot : slots) max_pos = std::max(max_pos, slot->pos);
  const int full_splits = slot_flash ? VerifySlotSplits(g, gu_bytes, n_slots, kv_rows, max_pos) : 0;

  HIP_OK(hipMemcpyAsync(ws.tokens, tokens.data(), size_t(n) * sizeof(int), hipMemcpyHostToDevice, stream));
  if (dw.quant_embed) {
    InklingQuantEmbedNormKernel<<<n, 256, 0, stream>>>(
        dw.embed_trellis, dw.embed_signs, dw.embed_norm, ws.tokens,
        n, d, dw.embed_groups, dw.embed_k, g.rms_norm_eps, bf16_act_rounding, ws.h_cur);
  } else {
    InklingDenseEmbedNormKernel<<<n, 256, 0, stream>>>(
        dw.dense_embed, dw.embed_norm, ws.tokens, n, d, g.rms_norm_eps, bf16_act_rounding, ws.h_cur);
  }
  HIP_OK(hipGetLastError());

  if (capture.geom && DFlashTapForEmbedding(*capture.geom) == 0) {
    const size_t bytes = size_t(d) * sizeof(float);
    HIP_OK(hipMemcpy2DAsync(capture.rows, bytes * capture.geom->num_taps, ws.h_cur, bytes, bytes,
                            n, hipMemcpyDeviceToDevice, stream));
  }

  const auto sched = g.BuildSchedule();
  int n_blocks = 0, n_pre_blocks = 0, n_prev_blocks = 0;
  const int d_blocks = (d + 255) / 256;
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
        HIP_OK(hipMemcpyAsync(ws.prev_blocks, ws.blocks + size_t(n_pre_blocks + 1) * size_t(n) * size_t(d),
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
    const int cache = step.cache_slot;

    // AttnPrep (N shared rows).
    InklingAttnPrepParams prep{};
    prep.h_in = ws.h_cur;
    prep.blocks = ws.blocks;
    prep.prev_blocks = ws.prev_blocks;
    prep.prev_h = ws.prev_h;
    prep.attn_query = lw.attn_query;
    prep.msg_queries = step.has_msg ? (dw.message_query + size_t(step.loop_idx) * 4 * size_t(d)) : nullptr;
    prep.ctrl[0] = lw.ctrl_q;
    prep.ctrl[1] = lw.ctrl_k;
    prep.ctrl[2] = lw.ctrl_v;
    prep.norm[0] = lw.is_full ? lw.q_input_norm : lw.input_norm;
    prep.norm[1] = lw.is_full ? lw.k_input_norm : lw.input_norm;
    prep.norm[2] = lw.is_full ? lw.v_input_norm : lw.input_norm;
    prep.block_write_dst = step.is_boundary ? (ws.blocks + size_t(n_blocks) * size_t(n) * size_t(d)) : nullptr;
    prep.msg_mlp_out = ws.msg_mlp;
    prep.scratch = ws.prep_scratch;
    prep.out[0] = ws.q_in;
    prep.out[1] = ws.k_in;
    prep.out[2] = ws.v_in;
    prep.n_blocks = n_blocks;
    prep.n_prev_blocks = n_prev_blocks;
    prep.n_tokens = n;
    prep.hidden = d;
    prep.rank = g.loop_gate_rank;
    prep.phys = step.phys;
    prep.eps = g.rms_norm_eps;
    prep.is_full = lw.is_full ? 1 : 0;
    prep.is_boundary = step.is_boundary ? 1 : 0;
    prep.has_msg = step.has_msg ? 1 : 0;
    prep.bf16_act = bf16_act_rounding ? 1 : 0;
    LaunchInklingAttnPrep(prep, stream);

    // Attention projections (N rows: Wmma128 reads weights ONCE for N > 32, Wmma32 for 16..32).
    if (lw.wq.IsExl3()) {
      Exl3ProjectionBatch batch;
      batch.Add(lw.wq, ws.q_in, ws.q_lin, d, q_dim);
      batch.Add(lw.wk, ws.k_in, ws.k_lin, d, kv_dim);
      batch.Add(lw.wv, ws.v_in, ws.v_lin, d, kv_dim);
      batch.Add(lw.wr, ws.q_in, ws.rel_lin, d, r_dim);
      batch.Add(lw.gate_attn, ws.q_in, ws.gate_lin, d, q_dim);
      const size_t xh_need = CheckedMul3(size_t(batch.count), size_t(n), size_t(d) * sizeof(__half));
      if (!exact && n > 32 && n <= 64 && xh_need <= gu_bytes) {
        LaunchExl3Wmma64Projections(batch, n, reinterpret_cast<__half*>(ws.expert_gu), stream);
      } else if (!exact && n > 64 && xh_need <= gu_bytes) {
        LaunchExl3Wmma128Projections(batch, n, reinterpret_cast<__half*>(ws.expert_gu), stream);
      } else if (!exact && n >= 16) {
        LaunchExl3Wmma32Projections(batch, n, stream);
      } else {
        LaunchExl3Projections(batch, n, stream);
      }
    } else {
      RunInkling2Linear(lw.wq, ws.q_in, n, q_dim, ws.q_lin, ws, stream);
      RunInkling2Linear(lw.wk, ws.k_in, n, kv_dim, ws.k_lin, ws, stream);
      RunInkling2Linear(lw.wv, ws.v_in, n, kv_dim, ws.v_lin, ws, stream);
      RunInkling2Linear(lw.wr, ws.q_in, n, r_dim, ws.rel_lin, ws, stream);
      RunInkling2Linear(lw.gate_attn, ws.q_in, n, q_dim, ws.gate_lin, ws, stream);
    }

    // Per-slot causal KV conv + staging + Q/Rel clip + attention across B * kv_rows.
    const int rel_ext = lw.is_full ? g.rel_extent : g.sliding_window;
    SlotBatchPtrs8 conv_k_ptrs{}, conv_v_ptrs{};
    SlotBatchPtrs8 stage_conv_k{}, stage_conv_v{}, conv_attn_ptrs{}, stage_conv_attn{};
    SlotBatchPtrs8 conv_mlp_ptrs{}, stage_conv_mlp{};
    SlotBatchMeta8 slot_meta{};
    for (int b = 0; b < n_slots; ++b) {
      const Inkling2DeviceState& st = *slots[size_t(b)];
      const Inkling2VerifyStaging& stg = *stagings[size_t(b)];
      const TargetKvSlot& kv_slot = st.kv[size_t(cache)];
      const DeviceConvSlot& conv_slot = st.conv[size_t(cache)];
      conv_k_ptrs.ptr[b] = conv_slot.k;
      conv_v_ptrs.ptr[b] = conv_slot.v;
      if (hist_len > 0) {
        stage_conv_k.ptr[b] = stg.ConvRows(st, conv_slot.k);
        stage_conv_v.ptr[b] = stg.ConvRows(st, conv_slot.v);
        stage_conv_attn.ptr[b] = stg.ConvRows(st, conv_slot.attn);
        stage_conv_mlp.ptr[b] = stg.ConvRows(st, conv_slot.mlp);
      }
      conv_attn_ptrs.ptr[b] = conv_slot.attn;
      conv_mlp_ptrs.ptr[b] = conv_slot.mlp;
      slot_meta.pos[b] = st.pos;
      slot_meta.kv_cap[b] = kv_slot.capacity;
      slot_meta.pages[b] = kv_slot.pages;
    }
    auto attention = [&]<class Kv>() {
      SlotPointers<Kv> kv_k_ptrs{}, kv_v_ptrs{}, kv_k_dsts{}, kv_v_dsts{}, stage_swa_k{}, stage_swa_v{};
      for (int b = 0; b < n_slots; ++b) {
        const Inkling2DeviceState& st = *slots[size_t(b)];
        kv_k_ptrs.ptr[b] = st.kv[size_t(cache)].template K<Kv>();
        kv_v_ptrs.ptr[b] = st.kv[size_t(cache)].template V<Kv>();
        if (!lw.is_full) {
          stage_swa_k.ptr[b] = stagings[size_t(b)]->KvRows(st, kv_k_ptrs.ptr[b]);
          stage_swa_v.ptr[b] = stagings[size_t(b)]->KvRows(st, kv_v_ptrs.ptr[b]);
        }
        kv_k_dsts.ptr[b] = lw.is_full ? kv_k_ptrs.ptr[b] : stage_swa_k.ptr[b];
        kv_v_dsts.ptr[b] = lw.is_full ? kv_v_ptrs.ptr[b] : stage_swa_v.ptr[b];
      }
      InklingKvConvClipVerifySlotsKernel<Kv><<<dim3(g.kv_heads, n), 256, 0, stream>>>(
          ws.k_lin, ws.v_lin, ws.k_in, ws.v_in,
          lw.k_sconv_w, lw.k_sconv_dyn, lw.v_sconv_w, lw.v_sconv_dyn,
          conv_k_ptrs, conv_v_ptrs, kv_k_dsts, kv_v_dsts, stage_conv_k, stage_conv_v,
          slot_meta, n_slots, kv_rows, g.kv_heads, g.head_dim, d, g.sconv_kernel,
          lw.is_full, g.qk_l2_clip, g.rms_norm_eps, bf16_act_rounding);
      const bool flash = slot_flash && rel_ext >= g.d_rel;
      InklingQRelClipVerifySlotsKernel<<<dim3(g.q_heads, n), 256, 0, stream>>>(
          ws.q_lin, ws.rel_lin, ws.q_in,
          lw.q_clip_s, lw.rel_clip_s, lw.rel_proj, lw.sink_proj,
          slot_meta, n_slots, kv_rows, g.q_heads, g.head_dim, g.d_rel, rel_ext, d,
          lw.is_full, g.qk_l2_clip, g.rel_l2_clip, g.log_scale_n_floor, g.log_scale_alpha, bf16_act_rounding,
          ws.bias_table, ws.sinks, flash);
      if (flash) {
        LaunchVerifySlotsFlash(ws.q_lin, kv_k_ptrs, kv_v_ptrs, stage_swa_k, stage_swa_v,
                               ws.bias_table, lw.rel_proj, ws.sinks, ws.gate_lin, slot_meta, n_slots,
                               kv_rows, g.kv_heads, rel_ext, g.sliding_window, lw.is_full,
                               lw.is_full ? full_splits : 0, ws.expert_gu, ws.attn_gated, stream);
      } else if (!exact && g.head_dim == 128 && kv_rows <= 16) {
        InklingAttnVerifySlotsWmmaKernel<Kv><<<dim3(g.q_heads, n_slots), 128, 0, stream>>>(
            ws.q_lin, kv_k_ptrs, kv_v_ptrs, stage_swa_k, stage_swa_v,
            ws.bias_table, ws.sinks, ws.gate_lin, slot_meta, n_slots, kv_rows,
            g.q_heads, g.kv_heads, rel_ext, g.sliding_window,
            lw.is_full, bf16_act_rounding, ws.attn_gated);
      } else if (g.head_dim == 128) {
        InklingAttnGatedVerifySlotsKernel<true, Kv><<<dim3(g.q_heads, n_slots * kv_rows), 256, 0, stream>>>(
            ws.q_lin, kv_k_ptrs, kv_v_ptrs, stage_swa_k, stage_swa_v,
            ws.bias_table, ws.sinks, ws.gate_lin, slot_meta, n_slots, kv_rows,
            g.q_heads, g.kv_heads, g.head_dim, rel_ext, g.sliding_window,
            lw.is_full, bf16_act_rounding, ws.attn_gated);
      } else {
        InklingAttnGatedVerifySlotsKernel<false, Kv><<<dim3(g.q_heads, n_slots * kv_rows), 256, 0, stream>>>(
            ws.q_lin, kv_k_ptrs, kv_v_ptrs, stage_swa_k, stage_swa_v,
            ws.bias_table, ws.sinks, ws.gate_lin, slot_meta, n_slots, kv_rows,
            g.q_heads, g.kv_heads, g.head_dim, rel_ext, g.sliding_window,
            lw.is_full, bf16_act_rounding, ws.attn_gated);
      }
    };
    WithKvElement(slots.front()->kv_format, attention);
    HIP_OK(hipGetLastError());

    // o_proj (N rows): Wmma32 launches 36 WGs for wo (18 blocks x 2 y-tiles) across 40 CUs for N <= 64.
    const size_t xh_need_o = CheckedMul3(size_t(n), size_t(q_dim), sizeof(__half));
    if (!exact && n > 64 && lw.wo.IsExl3() && (q_dim % 128) == 0 && (d % 128) == 0 && xh_need_o <= gu_bytes) {
      Exl3ProjectionBatch obatch;
      obatch.Add(lw.wo, ws.attn_gated, ws.o_lin, q_dim, d);
      LaunchExl3Wmma128Projections(obatch, n, reinterpret_cast<__half*>(ws.expert_gu), stream);
    } else if (!exact && n >= 16 && lw.wo.IsExl3() && (q_dim % 128) == 0 && (d % 128) == 0) {
      Exl3ProjectionBatch obatch;
      obatch.Add(lw.wo, ws.attn_gated, ws.o_lin, q_dim, d);
      LaunchExl3Wmma32Projections(obatch, n, stream);
    } else {
      RunInkling2Linear(lw.wo, ws.attn_gated, n, d, ws.o_lin, ws, stream);
    }
    abl.ApplyAttnAt(step.phys, step.app, n, ws.o_lin, stream);
    const bool post_attn = abl.HasPostAttn(step.phys, step.app);
    InklingPostAttnConvResidualVerifySlotsKernel<<<dim3(d_blocks, n), 256, 0, stream>>>(
        ws.o_lin, lw.post_attn_conv, conv_attn_ptrs, stage_conv_attn, ws.h_cur,
        n_slots, kv_rows, d, g.sconv_kernel, step.is_boundary || post_attn, ws.residual);
    if (post_attn) {
      abl.ApplyPostAttn(step.phys, step.app, n, ws.residual, step.is_boundary ? nullptr : ws.h_cur, stream);
    }
    HIP_OK(hipGetLastError());
    if (step.is_boundary) ++n_blocks;

    // MLP Prep + Router (N shared rows).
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
    mlp.n_tokens = n;
    mlp.hidden = d;
    mlp.rank = g.loop_gate_rank;
    mlp.eps = g.rms_norm_eps;
    mlp.has_msg = step.has_msg;
    mlp.bf16_act = bf16_act_rounding;
    LaunchInklingAttnPrep(mlp, stream);
    LaunchInklingRouter(mlp, lw, g, ws.top_k_idx, ws.top_k_w, stream);

    // Routed MoE over N * top_k rows (Wmma32Routed reads every active expert ONCE for N >= 16).
    const size_t total_act = CheckedMul3(size_t(n), size_t(g.top_k), size_t(g.moe_inter));
    const unsigned act_blocks = static_cast<unsigned>((total_act + 255u) / 256u);
    const int rows = n * g.top_k;
    const bool packed_tiles = lw.block_gu.values && lw.block_down.values && d % 128 == 0 && g.moe_inter % 128 == 0;
    constexpr int kExl3LdsTileMaxDim = (48 * 1024) / (4 * static_cast<int>(sizeof(uint16_t)));
    constexpr int kExl3LdsWideMaxDim = (48 * 1024) / (8 * static_cast<int>(sizeof(uint16_t)));
    const bool exl3_tiles = lw.exl3_experts && std::max(d, g.moe_inter) <= kExl3LdsTileMaxDim;
    const bool exl3_wide = lw.exl3_experts && std::max(d, g.moe_inter) <= kExl3LdsWideMaxDim &&
                           lw.exl3_moe_max_k <= kExl3Row8MaxK;
    const bool exl3_wmma32 = !exact && n >= 16 && lw.exl3_experts && rows <= kMaxGroupedSlots &&
                             (d % 128) == 0 && (g.moe_inter % 128) == 0;
    const bool grouped = exl3_wmma32 || (rows <= kMaxGroupedSlots && (packed_tiles || exl3_tiles));
    const bool wide_groups = !lw.exl3_experts || exl3_wide;
    const int bound = exl3_wmma32 ? GroupExpertInputsWmma(ws, g, rows, 32, stream)
                                  : (grouped ? GroupExpertInputs(ws, g, rows, wide_groups, stream, exl3_wide) : 0);
    auto project = [&](bool down) {
      const float* x = down ? ws.expert_act : (grouped ? ws.expert_out : ws.mlp_in);
      float* y = down ? ws.expert_out : ws.expert_gu;
      const int in = down ? g.moe_inter : d;
      const int out = down ? d : 2 * g.moe_inter;
      const auto packed = down ? lw.block_down : lw.block_gu;
      if (exl3_wmma32) {
        LaunchExl3Wmma32Routed(lw.exl3_experts, x, y, rows, in, down ? d : g.moe_inter, down, ws.groups, bound, stream);
      } else if (lw.exl3_experts) {
        LaunchRoutedExl3(lw.exl3_experts, ws.top_k_idx, x, y, rows, g.top_k, in, down ? d : g.moe_inter, down,
                         stream, grouped ? ws.groups : nullptr, bound, exl3_wide);
      } else if (grouped) {
        LaunchGroupedBlockFp(packed, x, ws.groups, bound, in, out, down, y, stream);
      } else if (packed.values) {
        LaunchBlockFp(packed, x, ws.top_k_idx, rows, g.top_k, in, out, down, y, stream);
      } else {
        InklingDenseMoeLinearKernel<<<dim3((out + 7) / 8, rows), 256, 0, stream>>>(
            x, down ? lw.dense_down : lw.dense_gate_up, ws.top_k_idx, n, g.top_k, in, out, down, y);
        HIP_OK(hipGetLastError());
      }
    };
    project(false);
    InklingMoeSoftcapActKernel<<<act_blocks, 256, 0, stream>>>(
        ws.expert_gu, n, g.top_k, g.moe_inter, g.mlp_gate_softcap, g.mlp_up_softcap, bf16_act_rounding,
        ws.expert_act, grouped && lw.exl3_experts);
    HIP_OK(hipGetLastError());
    project(true);

    float* tap = nullptr;
    const int num_taps = capture.geom ? capture.geom->num_taps : 0;
    if (capture.geom) {
      const int k = DFlashTapAfterApp(*capture.geom, g, step.app);
      if (k >= 0) tap = capture.rows + size_t(k) * d;
    }
    InklingMoeWeightedSumKernel<<<dim3(d_blocks, n), 256, 0, stream>>>(
        ws.expert_out, ws.top_k_w, n, g.top_k, d, bf16_act_rounding, ws.o_lin,
        grouped ? ws.packed_rows : nullptr);
    const bool pre_mlp = abl.HasMlp(step.phys, step.app);
    const bool post_mlp = abl.HasPostMlp(step.phys, step.app);
    if (pre_mlp) abl.ApplyMlpAt(step.phys, step.app, n, ws.o_lin, stream);
    if (post_mlp) {
      InklingPostMlpConvResidualVerifySlotsKernel<false><<<dim3(d_blocks, n), 256, 0, stream>>>(
          ws.o_lin, lw.post_mlp_conv, conv_mlp_ptrs, stage_conv_mlp, ws.residual,
          n_slots, kv_rows, d, g.sconv_kernel, bf16_act_rounding, ws.h_next, nullptr, 0);
      abl.ApplyPostMlp(step.phys, step.app, n, ws.h_next, ws.residual, tap, num_taps, bf16_act_rounding, stream);
    } else {
      InklingPostMlpConvResidualVerifySlotsKernel<true><<<dim3(d_blocks, n), 256, 0, stream>>>(
          ws.o_lin, lw.post_mlp_conv, conv_mlp_ptrs, stage_conv_mlp, ws.residual,
          n_slots, kv_rows, d, g.sconv_kernel, bf16_act_rounding, ws.h_next, tap, num_taps);
    }
    HIP_OK(hipGetLastError());
    std::swap(ws.h_cur, ws.h_next);
  }

  float* last = capture.geom ? capture.rows + size_t(DFlashFinalNormTap(*capture.geom)) * d : nullptr;
  InklingFinalAttnResNormKernel<<<n, 256, final_smem, stream>>>(
      ws.h_cur, ws.blocks, n_blocks, dw.output_query, dw.final_norm, n, d, g.rms_norm_eps, bf16_act_rounding,
      ws.h_next, 0, last, capture.geom ? capture.geom->num_taps : 0);
  HIP_OK(hipGetLastError());

  const int unembed_stride = dw.unembed.IsExl3() ? dw.unembed.out_dim : g.unpadded_vocab;
  const size_t xh_need_u = CheckedMul3(size_t(n), size_t(d), sizeof(__half));
  if (!exact && n > 32 && n <= 64 && dw.unembed.IsExl3() && (d % 128) == 0 && (unembed_stride % 128) == 0 &&
      xh_need_u <= gu_bytes) {
    Exl3ProjectionBatch ubatch;
    ubatch.Add(dw.unembed, ws.h_next, ws.logits, d, unembed_stride);
    LaunchExl3Wmma64Projections(ubatch, n, reinterpret_cast<__half*>(ws.expert_gu), stream);
  } else if (!exact && n > 64 && dw.unembed.IsExl3() && (d % 128) == 0 && (unembed_stride % 128) == 0 &&
             xh_need_u <= gu_bytes) {
    Exl3ProjectionBatch ubatch;
    ubatch.Add(dw.unembed, ws.h_next, ws.logits, d, unembed_stride);
    LaunchExl3Wmma128Projections(ubatch, n, reinterpret_cast<__half*>(ws.expert_gu), stream);
  } else if (!exact && n >= 16 && dw.unembed.IsExl3() && (d % 128) == 0 && (unembed_stride % 128) == 0) {
    Exl3ProjectionBatch ubatch;
    ubatch.Add(dw.unembed, ws.h_next, ws.logits, d, unembed_stride);
    LaunchExl3Wmma32Projections(ubatch, n, stream);
  } else {
    RunInkling2Linear(dw.unembed, ws.h_next, n, unembed_stride, ws.logits, ws, stream);
  }
  InklingLogitSoftcapKernel<<<dim3((g.unpadded_vocab + 255) / 256, n), 256, 0, stream>>>(
      ws.logits, n, g.unpadded_vocab, unembed_stride, g.final_logit_softcap);
  HIP_OK(hipGetLastError());

  for (int b = 0; b < n_slots; ++b) {
    stagings[size_t(b)]->source = slots[size_t(b)];
    stagings[size_t(b)]->pos = slots[size_t(b)]->pos;
    stagings[size_t(b)]->rows = kv_rows;
  }
}

}  // namespace crucible::inkling2
