// SPDX-License-Identifier: Apache-2.0
// GPU forward pass, speculative linear/tree verification, multi-slot batching (C=1..8),
// and DFlash 2 drafter orchestration for Meta Muse-Glimmer-1.5-30B (gfx1151).
#pragma once

#include "gpu_exl3.h"
#include "gpu_kernels.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

namespace crucible::muse_glimmer {

enum class ForwardLogitsMode : int {
  kSkipLogits = 0,
  kLastRowOnly = 1,
  kAllRows = 2,
};

struct MuseDFlashTapBuffer {
  const MuseGlimmerDFlashGeometry* geom = nullptr;
  float* rows = nullptr;
  int capacity = 0;
};

inline int FindTapSlot(const MuseDFlashTapBuffer& taps, int layer_id) noexcept {
  if (!taps.geom || !taps.rows) return -1;
  for (int i = 0; i < taps.geom->num_taps; ++i) {
    if (taps.geom->target_layer_ids[size_t(i)] == layer_id) return i;
  }
  return -1;
}

template <class Fn>
inline void WithKvType(KvFormat fmt, Fn&& fn) {
  if (fmt == KvFormat::kBf16) fn.template operator()<uint16_t>();
  else fn.template operator()<float>();
}

inline void LaunchLayerQkvGate(const MuseDeviceLayer& dl, const float* h, int rows,
                               MuseDeviceWorkspace& ws, hipStream_t stream, bool force_exact = false) {
  if (dl.q_proj.IsExl3() && dl.k_proj.IsExl3() && dl.v_proj.IsExl3() && dl.gate_proj.IsExl3()) {
    MuseExl3Batch batch;
    batch.Add(dl.q_proj, h, ws.q);
    batch.Add(dl.k_proj, h, ws.k);
    batch.Add(dl.v_proj, h, ws.v);
    batch.Add(dl.gate_proj, h, ws.gate);
    LaunchMuseExl3Batch<false>(batch, rows, ws.exl3_xh, ws.exl3_xh_cap_halves,
                               ws.exl3_partial, ws.exl3_partial_cap_floats, stream, force_exact);
    return;
  }
  LaunchMuseLinear<false>(dl.q_proj, h, rows, ws.q, 0, ws.exl3_xh, ws.exl3_xh_cap_halves,
                          ws.exl3_partial, ws.exl3_partial_cap_floats, stream, force_exact);
  LaunchMuseLinear<false>(dl.k_proj, h, rows, ws.k, 0, ws.exl3_xh, ws.exl3_xh_cap_halves,
                          ws.exl3_partial, ws.exl3_partial_cap_floats, stream, force_exact);
  LaunchMuseLinear<false>(dl.v_proj, h, rows, ws.v, 0, ws.exl3_xh, ws.exl3_xh_cap_halves,
                          ws.exl3_partial, ws.exl3_partial_cap_floats, stream, force_exact);
  LaunchMuseLinear<false>(dl.gate_proj, h, rows, ws.gate, 0, ws.exl3_xh, ws.exl3_xh_cap_halves,
                          ws.exl3_partial, ws.exl3_partial_cap_floats, stream, force_exact);
}

inline void LaunchLayerMlpGateUp(const MuseDeviceLayer& dl, const float* h, int rows,
                                 MuseDeviceWorkspace& ws, hipStream_t stream, bool force_exact = false) {
  if (dl.mlp_gate.IsExl3() && dl.mlp_up.IsExl3()) {
    MuseExl3Batch batch;
    batch.Add(dl.mlp_gate, h, ws.mlp_g);
    batch.Add(dl.mlp_up, h, ws.mlp_u);
    LaunchMuseExl3Batch<false>(batch, rows, ws.exl3_xh, ws.exl3_xh_cap_halves,
                               ws.exl3_partial, ws.exl3_partial_cap_floats, stream, force_exact);
    return;
  }
  LaunchMuseLinear<false>(dl.mlp_gate, h, rows, ws.mlp_g, 0, ws.exl3_xh, ws.exl3_xh_cap_halves,
                          ws.exl3_partial, ws.exl3_partial_cap_floats, stream, force_exact);
  LaunchMuseLinear<false>(dl.mlp_up, h, rows, ws.mlp_u, 0, ws.exl3_xh, ws.exl3_xh_cap_halves,
                          ws.exl3_partial, ws.exl3_partial_cap_floats, stream, force_exact);
}

// ---- Single-Slot Forward (Prefill, AR Decode, Linear Verify, 31-Node Tree Verify) -------------

inline void EnqueueMuseForwardSingle(
    const MuseDeviceWeights& dw, std::span<const int> tokens, MuseDeviceState& st, MuseDeviceWorkspace& ws,
    bool bf16_act, hipStream_t stream, ForwardLogitsMode logits_mode,
    MuseVerifyStaging* stage = nullptr, MuseDFlashTapBuffer taps = {},
    const dflash::TreePaths* tree = nullptr, bool force_exact = false) {
  const auto& g = dw.geom;
  const int R = int(tokens.size());
  if (R <= 0 || R > ws.max_tokens) throw std::invalid_argument("muse_glimmer: token count exceeds workspace");
  if (logits_mode == ForwardLogitsMode::kAllRows && R > ws.max_logit_rows) {
    throw std::invalid_argument("muse_glimmer: logit row count exceeds workspace");
  }
  if (!(st.geom == g)) throw std::invalid_argument("muse_glimmer: state geometry mismatch");
  if (stage) {
    if (!(stage->geom == g) || stage->kv_format != st.kv_format || R > stage->max_rows) {
      throw std::invalid_argument("muse_glimmer: verify staging mismatch or overflow");
    }
  }
  if (tree && (!stage || R > dflash::kTreeRows)) {
    throw std::invalid_argument("muse_glimmer: tree verify requires staging and rows <= kTreeRows");
  }
  if ((taps.geom != nullptr) != (taps.rows != nullptr)) {
    throw std::invalid_argument("muse_glimmer: half-initialized DFlash tap buffer");
  }
  if (taps.rows && R > taps.capacity) {
    throw std::out_of_range("muse_glimmer: DFlash tap buffer capacity exceeded");
  }
  const int pos0 = st.pos;
  int max_depth = R - 1;
  if (tree) {
    max_depth = 0;
    for (int r = 0; r < R; ++r) max_depth = std::max(max_depth, int(tree->depth[r]));
  }
  if (pos0 + max_depth >= st.max_ctx || (stage && pos0 + R > st.max_ctx)) {
    throw std::out_of_range("muse_glimmer: sequence exceeds max_ctx");
  }

  const bool exact = force_exact || crucible::NumericsExact();
  const float attn_scale = g.qk_scale_factor / std::sqrt(float(g.head_dim));
  const int feat_w = taps.geom ? taps.geom->FeatureWidth() : 0;

  HIP_OK(hipMemcpyAsync(ws.tokens, tokens.data(), size_t(R) * sizeof(int), hipMemcpyHostToDevice, stream));
  const dflash::TreePaths* d_tree = nullptr;
  if (tree) {
    HIP_OK(hipMemcpyAsync(ws.tree_paths, tree, sizeof(dflash::TreePaths), hipMemcpyHostToDevice, stream));
    d_tree = ws.tree_paths;
  }

  MuseEmbedKernel<<<R, 256, 0, stream>>>(
      ws.tokens, dw.embed_tokens, g.hidden, g.rms_norm_eps, /*apply_embed_norm=*/true, bf16_act, ws.residual);
  MuseRmsNormKernel<<<R, 256, 0, stream>>>(
      ws.residual, dw.layers[0].input_norm, g.hidden, g.rms_norm_eps, /*centered=*/true, bf16_act, ws.h);
  HIP_OK(hipGetLastError());

  for (int l = 0; l < g.layers; ++l) {
    const auto& dl = dw.layers[size_t(l)];
    LaunchLayerQkvGate(dl, ws.h, R, ws, stream, force_exact);

    WithKvType(st.kv_format, [&]<class Kv>() {
      Kv* kv_k = dl.is_full ? st.FullK<Kv>(l) : st.SwaK<Kv>(l);
      Kv* kv_v = dl.is_full ? st.FullV<Kv>(l) : st.SwaV<Kv>(l);
      Kv* st_k = (!dl.is_full && stage) ? stage->SwaK<Kv>(l) : nullptr;
      Kv* st_v = (!dl.is_full && stage) ? stage->SwaV<Kv>(l) : nullptr;
      // Avoid overwriting older SWA ring entries during multi-row chunked prefill.
      const bool write_to_kv = dl.is_full || (stage != nullptr) || (R == 1);

      MuseQkNormRopeKernel<Kv><<<dim3(g.q_heads + g.kv_heads, R), 64, 0, stream>>>(
          ws.q, ws.k, ws.v, kv_k, kv_v, st_k, st_v,
          g.q_heads, g.kv_heads, g.head_dim, g.rms_norm_eps, dl.use_rope, g.rope_theta,
          pos0, st.swa_cap, dl.is_full, write_to_kv, bf16_act, d_tree);
      HIP_OK(hipGetLastError());

      if (!exact && R == 1 && !stage) {
        const int k_min = dl.is_full ? 0 : std::max(0, pos0 - g.sliding_window + 1);
        const int k_len = pos0 + 1 - k_min;
        if (k_len >= 1024) {
          const int splits = std::min(kSplitKvMaxSplits, std::max(2, k_len / 256));
          MuseAttnSplitKvKernel<Kv><<<dim3(g.q_heads, splits), 32, 0, stream>>>(
              ws.q, kv_k, kv_v, g.q_heads, g.kv_heads, g.head_dim, attn_scale,
              k_min, pos0 + 1, st.swa_cap, dl.is_full, splits,
              ws.split_kv_out, ws.split_kv_m, ws.split_kv_l);
          MuseAttnSplitKvReduceKernel<<<g.q_heads, 32, 0, stream>>>(
              ws.split_kv_out, ws.split_kv_m, ws.split_kv_l, ws.gate, g.head_dim, splits, bf16_act, ws.attn);
        } else {
          MuseAttnExactKernel<Kv><<<dim3(g.q_heads, 1), 32, 0, stream>>>(
              ws.q, ws.gate, kv_k, kv_v, nullptr, nullptr, nullptr, nullptr,
              g.q_heads, g.kv_heads, g.head_dim, attn_scale,
              pos0, st.swa_cap, g.sliding_window, dl.is_full, bf16_act, ws.attn, nullptr);
        }
      } else if (!exact && stage != nullptr && g.head_dim == 128) {
        SlotKvPtrs8<Kv> ks{}, vs{}, sks{}, svs{};
        SlotMeta8 meta{};
        ks.ptr[0] = kv_k;
        vs.ptr[0] = kv_v;
        sks.ptr[0] = st_k;
        svs.ptr[0] = st_v;
        meta.pos[0] = pos0;
        meta.swa_cap[0] = st.swa_cap;
        meta.max_ctx[0] = st.max_ctx;
        MuseAttnSpecSlotsWmmaKernel<Kv><<<dim3(g.q_heads, 1, (R + 15) / 16), 128, 0, stream>>>(
            ws.q, ws.gate, ks, vs, sks, svs, meta, R, g.q_heads, g.kv_heads, attn_scale,
            g.sliding_window, dl.is_full, bf16_act, ws.attn, d_tree);
      } else if (!exact && R >= 2 && stage == nullptr && g.head_dim == 128) {
        MuseAttnPrefillWmmaKernel<Kv><<<dim3(g.q_heads, (R + 15) / 16), 128, 0, stream>>>(
            ws.q, ws.gate, kv_k, kv_v, write_to_kv ? nullptr : ws.k, write_to_kv ? nullptr : ws.v,
            R, pos0, g.q_heads, g.kv_heads, attn_scale, g.sliding_window, st.swa_cap, dl.is_full, bf16_act, ws.attn);
      } else {
        MuseAttnExactKernel<Kv><<<dim3(g.q_heads, R), 32, 0, stream>>>(
            ws.q, ws.gate, kv_k, kv_v, st_k, st_v,
            write_to_kv ? nullptr : ws.k, write_to_kv ? nullptr : ws.v,
            g.q_heads, g.kv_heads, g.head_dim, attn_scale,
            pos0, st.swa_cap, g.sliding_window, dl.is_full, bf16_act, ws.attn, d_tree);
      }
      HIP_OK(hipGetLastError());

      if (!write_to_kv) {
        const int copy_rows = std::min(R, st.swa_cap);
        MuseCommitSwaChunkKernel<Kv><<<dim3((g.KvDim() + 255) / 256, copy_rows), 256, 0, stream>>>(
            ws.k, ws.v, kv_k, kv_v, R, pos0, st.swa_cap, g.KvDim());
        HIP_OK(hipGetLastError());
      }
    });

    LaunchMuseLinear<false>(dl.o_proj, ws.attn, R, ws.o, 0, ws.exl3_xh, ws.exl3_xh_cap_halves,
                            ws.exl3_partial, ws.exl3_partial_cap_floats, stream, force_exact);
    MusePostNormAddAndNextKernel<<<R, 256, 0, stream>>>(
        ws.o, dl.post_attn_norm, ws.residual, g.hidden, g.post_norm_eps, bf16_act,
        nullptr, 0, 0, dl.pre_ffn_norm, g.rms_norm_eps, /*next_centered=*/true, ws.h);
    HIP_OK(hipGetLastError());

    LaunchLayerMlpGateUp(dl, ws.h, R, ws, stream, force_exact);
    MuseSiluMulKernel<<<(R * g.intermediate + 255) / 256, 256, 0, stream>>>(
        ws.mlp_g, ws.mlp_u, R * g.intermediate, bf16_act);
    LaunchMuseLinear<false>(dl.mlp_down, ws.mlp_g, R, ws.o, 0, ws.exl3_xh, ws.exl3_xh_cap_halves,
                            ws.exl3_partial, ws.exl3_partial_cap_floats, stream, force_exact);

    const int tap_slot = FindTapSlot(taps, l);
    const bool has_next_layer = (l + 1 < g.layers);
    const bool fuse_final = (!has_next_layer && logits_mode == ForwardLogitsMode::kAllRows);
    const float* next_w = has_next_layer ? dw.layers[size_t(l + 1)].input_norm : (fuse_final ? dw.final_norm : nullptr);
    float* next_h = (has_next_layer || fuse_final) ? ws.h : nullptr;
    MusePostNormAddAndNextKernel<<<R, 256, 0, stream>>>(
        ws.o, dl.post_ffn_norm, ws.residual, g.hidden, g.post_norm_eps, bf16_act,
        (tap_slot >= 0) ? taps.rows : nullptr, tap_slot, feat_w,
        next_w, g.rms_norm_eps, /*next_centered=*/has_next_layer, next_h);
    HIP_OK(hipGetLastError());
  }

  if (stage) {
    stage->source = &st;
    stage->pos = pos0;
    stage->rows = R;
  } else {
    st.pos += R;
  }

  if (logits_mode == ForwardLogitsMode::kSkipLogits) return;
  const int out_rows = (logits_mode == ForwardLogitsMode::kAllRows) ? R : 1;
  if (logits_mode == ForwardLogitsMode::kLastRowOnly) {
    MuseRmsNormKernel<<<1, 256, 0, stream>>>(
        ws.residual + size_t(R - 1) * size_t(g.hidden), dw.final_norm, g.hidden, g.rms_norm_eps,
        /*centered=*/false, bf16_act, ws.h);
    HIP_OK(hipGetLastError());
  }
  LaunchMuseLinear<false>(dw.lm_head, ws.h, out_rows, ws.logits, ws.vocab_stride,
                          ws.exl3_xh, ws.exl3_xh_cap_halves, ws.exl3_partial, ws.exl3_partial_cap_floats,
                          stream, force_exact);
  MuseLogitSoftcapKernel<<<dim3((g.vocab + 255) / 256, out_rows), 256, 0, stream>>>(
      ws.logits, out_rows, g.vocab, ws.vocab_stride, g.output_multiplier, g.final_logit_softcap);
  HIP_OK(hipGetLastError());
}

inline std::vector<float> ForwardTokensGpu(
    const MuseDeviceWeights& dw, std::span<const int> tokens, MuseDeviceState& st, MuseDeviceWorkspace& ws,
    bool bf16_act, hipStream_t stream, ForwardLogitsMode logits_mode = ForwardLogitsMode::kLastRowOnly,
    MuseVerifyStaging* stage = nullptr, MuseDFlashTapBuffer taps = {},
    const dflash::TreePaths* tree = nullptr, bool force_exact = false) {
  EnqueueMuseForwardSingle(dw, tokens, st, ws, bf16_act, stream, logits_mode, stage, taps, tree, force_exact);
  if (logits_mode == ForwardLogitsMode::kSkipLogits) {
    HIP_OK(hipStreamSynchronize(stream));
    return {};
  }
  const int out_rows = (logits_mode == ForwardLogitsMode::kAllRows) ? int(tokens.size()) : 1;
  const int vocab = dw.geom.vocab;
  std::vector<float> out(size_t(out_rows) * size_t(vocab));
  if (ws.vocab_stride == vocab) {
    HIP_OK(hipMemcpyAsync(out.data(), ws.logits, out.size() * sizeof(float), hipMemcpyDeviceToHost, stream));
  } else {
    for (int r = 0; r < out_rows; ++r) {
      HIP_OK(hipMemcpyAsync(out.data() + size_t(r) * vocab, ws.logits + size_t(r) * ws.vocab_stride,
                            size_t(vocab) * sizeof(float), hipMemcpyDeviceToHost, stream));
    }
  }
  HIP_OK(hipStreamSynchronize(stream));
  return out;
}

// ---- Multi-Slot Batched Forward (AR C=1..8, Linear Verify C=1..8, 31-Node Tree Verify C=1..8) -

inline void EnqueueMuseForwardSlots(
    const MuseDeviceWeights& dw, std::span<const int> tokens,
    const std::vector<MuseDeviceState*>& slots, const std::vector<MuseVerifyStaging*>& stagings,
    int rows_per_slot, MuseDeviceWorkspace& ws, bool bf16_act, hipStream_t stream,
    MuseDFlashTapBuffer taps = {}, const std::vector<dflash::TreePaths>* trees = nullptr, bool force_exact = false) {
  const auto& g = dw.geom;
  const int B = int(slots.size());
  const int R = B * rows_per_slot;
  if (B <= 0 || B > kMaxSlotBatch || rows_per_slot <= 0 || int(tokens.size()) != R) {
    throw std::invalid_argument("muse_glimmer: invalid multi-slot batch dimensions");
  }
  if (R > ws.max_tokens || R > ws.max_logit_rows) {
    throw std::invalid_argument("muse_glimmer: multi-slot batch exceeds workspace capacity");
  }
  const bool staged = !stagings.empty();
  if (staged && int(stagings.size()) != B) {
    throw std::invalid_argument("muse_glimmer: staging vector size mismatch");
  }
  if (!staged && rows_per_slot != 1) {
    throw std::invalid_argument("muse_glimmer: non-staged slot batch requires rows_per_slot == 1");
  }
  if (trees && (int(trees->size()) != B || !staged || rows_per_slot > dflash::kTreeRows)) {
    throw std::invalid_argument("muse_glimmer: invalid batched tree verify parameters");
  }
  if ((taps.geom != nullptr) != (taps.rows != nullptr)) {
    throw std::invalid_argument("muse_glimmer: half-initialized DFlash tap buffer");
  }
  if (taps.rows && R > taps.capacity) {
    throw std::out_of_range("muse_glimmer: DFlash tap buffer capacity exceeded");
  }
  const KvFormat fmt = slots[0]->kv_format;
  SlotMeta8 meta{};
  for (int b = 0; b < B; ++b) {
    if (!slots[size_t(b)] || !(slots[size_t(b)]->geom == g) || slots[size_t(b)]->kv_format != fmt) {
      throw std::invalid_argument("muse_glimmer: slot geometry or kv_format mismatch");
    }
    if (slots[size_t(b)]->pos + rows_per_slot > slots[size_t(b)]->max_ctx) {
      throw std::out_of_range("muse_glimmer: slot context overflow");
    }
    if (staged) {
      auto* stg = stagings[size_t(b)];
      if (!stg || !(stg->geom == g) || stg->kv_format != fmt || rows_per_slot > stg->max_rows) {
        throw std::invalid_argument("muse_glimmer: slot verify staging mismatch");
      }
    }
    meta.pos[b] = slots[size_t(b)]->pos;
    meta.swa_cap[b] = slots[size_t(b)]->swa_cap;
    meta.max_ctx[b] = slots[size_t(b)]->max_ctx;
  }

  const bool exact = force_exact || crucible::NumericsExact();
  const float attn_scale = g.qk_scale_factor / std::sqrt(float(g.head_dim));
  const int feat_w = taps.geom ? taps.geom->FeatureWidth() : 0;

  HIP_OK(hipMemcpyAsync(ws.tokens, tokens.data(), size_t(R) * sizeof(int), hipMemcpyHostToDevice, stream));
  const dflash::TreePaths* d_trees = nullptr;
  if (trees) {
    HIP_OK(hipMemcpyAsync(ws.tree_paths, trees->data(), size_t(B) * sizeof(dflash::TreePaths),
                          hipMemcpyHostToDevice, stream));
    d_trees = ws.tree_paths;
  }

  MuseEmbedKernel<<<R, 256, 0, stream>>>(
      ws.tokens, dw.embed_tokens, g.hidden, g.rms_norm_eps, /*apply_embed_norm=*/true, bf16_act, ws.residual);
  MuseRmsNormKernel<<<R, 256, 0, stream>>>(
      ws.residual, dw.layers[0].input_norm, g.hidden, g.rms_norm_eps, /*centered=*/true, bf16_act, ws.h);
  HIP_OK(hipGetLastError());

  for (int l = 0; l < g.layers; ++l) {
    const auto& dl = dw.layers[size_t(l)];
    LaunchLayerQkvGate(dl, ws.h, R, ws, stream, force_exact);

    WithKvType(fmt, [&]<class Kv>() {
      SlotKvPtrs8<Kv> ks{}, vs{}, sks{}, svs{};
      for (int b = 0; b < B; ++b) {
        ks.ptr[b] = dl.is_full ? slots[size_t(b)]->FullK<Kv>(l) : slots[size_t(b)]->SwaK<Kv>(l);
        vs.ptr[b] = dl.is_full ? slots[size_t(b)]->FullV<Kv>(l) : slots[size_t(b)]->SwaV<Kv>(l);
        if (!dl.is_full && staged) {
          sks.ptr[b] = stagings[size_t(b)]->SwaK<Kv>(l);
          svs.ptr[b] = stagings[size_t(b)]->SwaV<Kv>(l);
        }
      }
      MuseQkNormRopeSlotsKernel<Kv><<<dim3(g.q_heads + g.kv_heads, R), 64, 0, stream>>>(
          ws.q, ws.k, ws.v, ks, vs, sks, svs, meta, rows_per_slot,
          g.q_heads, g.kv_heads, g.head_dim, g.rms_norm_eps, dl.use_rope, g.rope_theta,
          dl.is_full, bf16_act, d_trees);
      if (!exact && staged && rows_per_slot >= 2 && g.head_dim == 128) {
        MuseAttnSpecSlotsWmmaKernel<Kv><<<dim3(g.q_heads, B, (rows_per_slot + 15) / 16), 128, 0, stream>>>(
            ws.q, ws.gate, ks, vs, sks, svs, meta, rows_per_slot, g.q_heads, g.kv_heads, attn_scale,
            g.sliding_window, dl.is_full, bf16_act, ws.attn, d_trees);
      } else {
        MuseAttnSlotsExactKernel<Kv><<<dim3(g.q_heads, R), 32, 0, stream>>>(
            ws.q, ws.gate, ks, vs, sks, svs, meta, rows_per_slot, g.q_heads, g.kv_heads, g.head_dim,
            attn_scale, g.sliding_window, dl.is_full, bf16_act, ws.attn, d_trees);
      }
      HIP_OK(hipGetLastError());
    });

    LaunchMuseLinear<false>(dl.o_proj, ws.attn, R, ws.o, 0, ws.exl3_xh, ws.exl3_xh_cap_halves,
                            ws.exl3_partial, ws.exl3_partial_cap_floats, stream, force_exact);
    MusePostNormAddAndNextKernel<<<R, 256, 0, stream>>>(
        ws.o, dl.post_attn_norm, ws.residual, g.hidden, g.post_norm_eps, bf16_act,
        nullptr, 0, 0, dl.pre_ffn_norm, g.rms_norm_eps, /*next_centered=*/true, ws.h);
    HIP_OK(hipGetLastError());

    LaunchLayerMlpGateUp(dl, ws.h, R, ws, stream, force_exact);
    MuseSiluMulKernel<<<(R * g.intermediate + 255) / 256, 256, 0, stream>>>(
        ws.mlp_g, ws.mlp_u, R * g.intermediate, bf16_act);
    LaunchMuseLinear<false>(dl.mlp_down, ws.mlp_g, R, ws.o, 0, ws.exl3_xh, ws.exl3_xh_cap_halves,
                            ws.exl3_partial, ws.exl3_partial_cap_floats, stream, force_exact);

    const int tap_slot = FindTapSlot(taps, l);
    const bool has_next_layer = (l + 1 < g.layers);
    const float* next_w = has_next_layer ? dw.layers[size_t(l + 1)].input_norm : dw.final_norm;
    MusePostNormAddAndNextKernel<<<R, 256, 0, stream>>>(
        ws.o, dl.post_ffn_norm, ws.residual, g.hidden, g.post_norm_eps, bf16_act,
        (tap_slot >= 0) ? taps.rows : nullptr, tap_slot, feat_w,
        next_w, g.rms_norm_eps, /*next_centered=*/has_next_layer, ws.h);
    HIP_OK(hipGetLastError());
  }

  for (int b = 0; b < B; ++b) {
    if (staged) {
      stagings[size_t(b)]->source = slots[size_t(b)];
      stagings[size_t(b)]->pos = meta.pos[b];
      stagings[size_t(b)]->rows = rows_per_slot;
    } else {
      slots[size_t(b)]->pos += 1;
    }
  }

  LaunchMuseLinear<false>(dw.lm_head, ws.h, R, ws.logits, ws.vocab_stride,
                          ws.exl3_xh, ws.exl3_xh_cap_halves, ws.exl3_partial, ws.exl3_partial_cap_floats,
                          stream, force_exact);
  MuseLogitSoftcapKernel<<<dim3((g.vocab + 255) / 256, R), 256, 0, stream>>>(
      ws.logits, R, g.vocab, ws.vocab_stride, g.output_multiplier, g.final_logit_softcap);
  HIP_OK(hipGetLastError());
}

// ---- Tree Compaction, Prefix Commit, and GPU Argmax / Keyed-Noise Sampler ---------------------

inline void CompactTreeGpu(MuseDeviceState& st, MuseVerifyStaging& stage, MuseDFlashTapBuffer taps,
                           int tap_row_base, const dflash::TreePaths& paths, int last, hipStream_t stream) {
  if ((taps.rows != nullptr) != (taps.geom != nullptr)) {
    throw std::invalid_argument("muse_glimmer: half-initialized DFlash tap buffer");
  }
  const auto& g = st.geom;
  const int kv = g.KvDim();
  const int n_swa = g.TotalSlidingLayers();
  const int n_full = g.TotalFullLayers();
  const dim3 grid((kv + 255) / 256, 2 * g.layers);
  paths.Compact(last, [&](int dst, int src) {
    WithKvType(st.kv_format, [&]<class Kv>() {
      MuseCompactTreeKernel<Kv><<<grid, 256, 0, stream>>>(
          reinterpret_cast<Kv*>(stage.swa_k), reinterpret_cast<Kv*>(stage.swa_v),
          reinterpret_cast<Kv*>(st.full_k), reinterpret_cast<Kv*>(st.full_v),
          n_swa, n_full, kv, stage.max_rows, st.max_ctx, st.pos, dst, src);
    });
    HIP_OK(hipGetLastError());
    if (taps.rows) {
      if (tap_row_base + dst >= taps.capacity || tap_row_base + src >= taps.capacity) {
        throw std::out_of_range("muse_glimmer: DFlash tap buffer too small for tree compaction");
      }
      const size_t w = size_t(taps.geom->FeatureWidth());
      HIP_OK(hipMemcpyAsync(taps.rows + size_t(tap_row_base + dst) * w,
                            taps.rows + size_t(tap_row_base + src) * w,
                            w * sizeof(float), hipMemcpyDeviceToDevice, stream));
    }
  });
}

inline void CommitVerifyPrefixGpu(MuseDeviceState& st, MuseVerifyStaging& stage, int keep, hipStream_t stream) {
  if (stage.source != &st || stage.pos != st.pos || keep < 1 || keep > stage.rows || st.pos + keep > st.max_ctx) {
    throw std::invalid_argument("muse_glimmer: invalid CommitVerifyPrefixGpu call");
  }
  const auto& g = st.geom;
  const int kv = g.KvDim();
  const int n_swa = g.TotalSlidingLayers();
  if (n_swa > 0) {
    WithKvType(st.kv_format, [&]<class Kv>() {
      MuseCommitVerifyPrefixKernel<Kv><<<dim3((kv + 255) / 256, 2 * n_swa, keep), 256, 0, stream>>>(
          reinterpret_cast<const Kv*>(stage.swa_k), reinterpret_cast<const Kv*>(stage.swa_v),
          reinterpret_cast<Kv*>(st.swa_k), reinterpret_cast<Kv*>(st.swa_v),
          n_swa, kv, stage.max_rows, st.swa_cap, st.pos);
    });
    HIP_OK(hipGetLastError());
  }
  st.pos += keep;
  stage.source = nullptr;
}

inline std::vector<int> SampleMuseLogitsGpu(
    MuseDeviceWorkspace& ws, int n_rows, int vocab, int stride,
    const uint64_t* seeds, const uint64_t* positions, const float* temps, bool any_sampled,
    hipStream_t stream) {
  if (n_rows <= 0 || n_rows > kSampleMaxRows || vocab <= 0 || stride < vocab) {
    throw std::invalid_argument("muse_glimmer: invalid GPU sampling dimensions");
  }
  struct SyncGuard {
    hipStream_t s;
    bool active = true;
    ~SyncGuard() { if (active) (void)hipStreamSynchronize(s); }
  } guard{stream};

  MuseLogitMaxChunkKernel<<<dim3(kSampleChunks, n_rows), 256, 0, stream>>>(
      ws.logits, stride, vocab, ws.sample_chunk_ids, ws.sample_chunk_vals);
  MuseLogitMaxMergeKernel<<<n_rows, 32, 0, stream>>>(
      ws.sample_chunk_ids, ws.sample_chunk_vals, ws.sample_out_ids);
  if (any_sampled) {
    HIP_OK(hipMemcpyAsync(ws.sample_seeds, seeds, size_t(n_rows) * sizeof(uint64_t), hipMemcpyHostToDevice, stream));
    HIP_OK(hipMemcpyAsync(ws.sample_positions, positions, size_t(n_rows) * sizeof(uint64_t), hipMemcpyHostToDevice, stream));
    HIP_OK(hipMemcpyAsync(ws.sample_temps, temps, size_t(n_rows) * sizeof(float), hipMemcpyHostToDevice, stream));
    MuseLogitKeyedChunkKernel<<<dim3(kSampleChunks, n_rows), 256, 0, stream>>>(
        ws.logits, stride, vocab, ws.sample_out_ids, ws.sample_chunk_vals,
        ws.sample_seeds, ws.sample_positions, ws.sample_temps,
        ws.sample_chunk_ids, ws.sample_chunk_rates);
    MuseLogitKeyedMergeKernel<<<n_rows, 32, 0, stream>>>(
        ws.sample_chunk_ids, ws.sample_chunk_rates, ws.sample_temps, ws.sample_out_ids);
  }
  HIP_OK(hipGetLastError());
  std::vector<int> out(static_cast<size_t>(n_rows));
  HIP_OK(hipMemcpyAsync(out.data(), ws.sample_out_ids, size_t(n_rows) * sizeof(int), hipMemcpyDeviceToHost, stream));
  HIP_OK(hipStreamSynchronize(stream));
  guard.active = false;
  return out;
}

// ---- DFlash 2 Drafter GPU Orchestrators (supports EXL3 mul1 + dense BF16, B = 1..8) -----------

inline void LaunchDFlashProj(const MuseLinearRef& lin, const float* x, int rows, float* y,
                             MuseDFlashDeviceWorkspace& ws, hipStream_t stream, bool force_exact = false) {
  LaunchMuseLinear<true>(lin, x, rows, y, lin.out_dim, ws.exl3_xh, ws.exl3_xh_cap_halves,
                         nullptr, 0, stream, force_exact);
}

inline void LaunchDFlashPair(const MuseLinearRef& a, const MuseLinearRef& b, const float* x, int rows,
                             float* ya, float* yb, MuseDFlashDeviceWorkspace& ws, hipStream_t stream,
                             bool force_exact = false) {
  if (a.IsExl3() && b.IsExl3()) {
    MuseExl3Batch batch;
    batch.Add(a, x, ya);
    batch.Add(b, x, yb);
    LaunchMuseExl3Batch<true>(batch, rows, ws.exl3_xh, ws.exl3_xh_cap_halves, nullptr, 0, stream, force_exact);
    return;
  }
  LaunchDFlashProj(a, x, rows, ya, ws, stream, force_exact);
  LaunchDFlashProj(b, x, rows, yb, ws, stream, force_exact);
}

inline void LaunchDFlashQkv(const MuseDFlashDeviceLayer& L, const float* x, int rows,
                            MuseDFlashDeviceWorkspace& ws, hipStream_t stream, bool force_exact = false) {
  if (L.q_proj.IsExl3() && L.k_proj.IsExl3() && L.v_proj.IsExl3()) {
    MuseExl3Batch batch;
    batch.Add(L.q_proj, x, ws.q);
    batch.Add(L.k_proj, x, ws.kb);
    batch.Add(L.v_proj, x, ws.vb);
    LaunchMuseExl3Batch<true>(batch, rows, ws.exl3_xh, ws.exl3_xh_cap_halves, nullptr, 0, stream, force_exact);
    return;
  }
  LaunchDFlashProj(L.q_proj, x, rows, ws.q, ws, stream, force_exact);
  LaunchDFlashProj(L.k_proj, x, rows, ws.kb, ws, stream, force_exact);
  LaunchDFlashProj(L.v_proj, x, rows, ws.vb, ws, stream, force_exact);
}

inline void CommitDFlashContextGpu(const MuseDFlashDeviceWeights& w, const float* d_taps, int n, int pos0,
                                   MuseDFlashDeviceState& st, MuseDFlashDeviceWorkspace& ws, hipStream_t stream,
                                   bool force_exact = false) {
  const auto& g = w.geom;
  if (n <= 0) return;
  if (!d_taps || pos0 < 0 || pos0 > g.max_context - n) {
    throw std::out_of_range("muse_glimmer dflash: invalid GPU context commit range");
  }
  // If n exceeds the sliding window, only the last sliding_window rows survive in the ring.
  const int skip = (n > g.sliding_window) ? (n - g.sliding_window) : 0;
  const int feat_w = g.FeatureWidth();
  for (int off = skip; off < n; off += ws.max_commit_rows) {
    const int chunk = std::min(ws.max_commit_rows, n - off);
    const float* src = d_taps + size_t(off) * size_t(feat_w);
    LaunchDFlashProj(w.fc, src, chunk, ws.ctx_proj, ws, stream, force_exact);
    MuseDFlashRmsNormKernel<<<chunk, 256, 0, stream>>>(ws.ctx_proj, w.hidden_norm, g.hidden, g.rms_norm_eps,
                                                       ws.ctx_hidden);
    for (int l = 0; l < g.layers; ++l) {
      const auto& L = w.layers[size_t(l)];
      LaunchDFlashPair(L.k_proj, L.v_proj, ws.ctx_hidden, chunk, ws.ctx_k, ws.ctx_v, ws, stream, force_exact);
      MuseDFlashCtxKvWriteKernel<<<dim3(g.kv_heads, chunk), 64, 0, stream>>>(
          ws.ctx_k, ws.ctx_v, L.k_norm, g.kv_heads, g.head_dim, g.rms_norm_eps, g.rope_theta,
          g.sliding_window, pos0 + off, st.KRing(l), st.VRing(l));
    }
    HIP_OK(hipGetLastError());
  }
  st.Commit(pos0, n);
}

inline void ScatterDFlashTapsSlotsGpu(const float* d_src_taps, const std::vector<float*>& dst_rows,
                                      int feat_width, hipStream_t stream) {
  const int n = int(dst_rows.size());
  if (n <= 0 || n > kMaxSlotBatch) throw std::invalid_argument("muse_glimmer dflash: invalid scatter batch size");
  MuseDFlashTapDsts8 dsts{};
  for (int i = 0; i < n; ++i) dsts.dst[i] = dst_rows[size_t(i)];
  MuseDFlashScatterTapsSlotsKernel<<<n, 256, 0, stream>>>(d_src_taps, dsts, n, feat_width);
  HIP_OK(hipGetLastError());
}

inline void CommitDFlashContextBatchGpu(const MuseDFlashDeviceWeights& w, const float* d_taps,
                                        const std::vector<DFlashBatchCommitReq>& reqs,
                                        MuseDFlashDeviceWorkspace& ws, hipStream_t stream) {
  const int B = int(reqs.size());
  if (B <= 0) return;
  if (B == 1) {
    const auto& r = reqs[0];
    CommitDFlashContextGpu(w, d_taps + size_t(r.src_row0) * size_t(w.geom.FeatureWidth()),
                           r.count, r.pos0, *r.state, ws, stream);
    return;
  }
  if (B > kMaxSlotBatch) throw std::invalid_argument("muse_glimmer dflash: commit batch exceeds kMaxSlotBatch");
  const auto& g = w.geom;
  const int feat_w = g.FeatureWidth();
  const int batch_cap = std::min(ws.max_commit_rows, kDFlashMaxBlock * kMaxSlotBatch);
  int total_rows = 0, max_c = 0;
  MuseDFlashCommitMeta8 cmeta{};
  for (int b = 0; b < B; ++b) {
    const auto& r = reqs[size_t(b)];
    if (!r.state || r.count <= 0 || r.pos0 < 0 || r.pos0 > g.max_context - r.count) {
      throw std::invalid_argument("muse_glimmer dflash: invalid batch commit request");
    }
    cmeta.pos0[b] = r.pos0;
    cmeta.row0[b] = total_rows;
    cmeta.count[b] = r.count;
    total_rows += r.count;
    max_c = std::max(max_c, r.count);
  }
  if (total_rows > batch_cap) {
    // Fall back safely per slot before copying into ws.ctx_taps if combined rows exceed buffer capacity.
    for (const auto& r : reqs) {
      CommitDFlashContextGpu(w, d_taps + size_t(r.src_row0) * feat_w, r.count, r.pos0, *r.state, ws, stream);
    }
    return;
  }
  for (int b = 0; b < B; ++b) {
    const auto& r = reqs[size_t(b)];
    HIP_OK(hipMemcpyAsync(ws.ctx_taps + size_t(cmeta.row0[b]) * feat_w,
                          d_taps + size_t(r.src_row0) * feat_w,
                          size_t(r.count) * feat_w * sizeof(float), hipMemcpyDeviceToDevice, stream));
  }
  LaunchDFlashProj(w.fc, ws.ctx_taps, total_rows, ws.ctx_proj, ws, stream);
  MuseDFlashRmsNormKernel<<<total_rows, 256, 0, stream>>>(ws.ctx_proj, w.hidden_norm, g.hidden, g.rms_norm_eps,
                                                          ws.ctx_hidden);
  for (int l = 0; l < g.layers; ++l) {
    const auto& L = w.layers[size_t(l)];
    LaunchDFlashPair(L.k_proj, L.v_proj, ws.ctx_hidden, total_rows, ws.ctx_k, ws.ctx_v, ws, stream);
    MuseDFlashBatchWriteRings8 rings{};
    for (int b = 0; b < B; ++b) {
      rings.k[b] = reqs[size_t(b)].state->KRing(l);
      rings.v[b] = reqs[size_t(b)].state->VRing(l);
    }
    MuseDFlashCtxKvWriteBatchKernel<<<dim3(g.kv_heads, max_c, B), 64, 0, stream>>>(
        ws.ctx_k, ws.ctx_v, L.k_norm, g.kv_heads, g.head_dim, g.rms_norm_eps, g.rope_theta,
        g.sliding_window, cmeta, rings);
  }
  HIP_OK(hipGetLastError());
  for (const auto& r : reqs) r.state->Commit(r.pos0, r.count);
}

inline std::vector<std::vector<int>> ProposeDFlashBatchGpu(
    const MuseDFlashDeviceWeights& w, const MuseDeviceWeights& target, MuseDeviceWorkspace* target_ws,
    const std::vector<DFlashBatchSlotReq>& reqs, MuseDFlashDeviceWorkspace& ws, hipStream_t stream,
    std::vector<std::vector<int>>* out_cand_ids = nullptr,
    std::vector<std::vector<float>>* out_q_rows = nullptr,
    bool force_exact = false) {
  const int B = int(reqs.size());
  if (B <= 0 || B > ws.max_batch || B > kMaxSlotBatch || !target_ws) {
    throw std::invalid_argument("muse_glimmer dflash: invalid batch proposal parameters");
  }
  const auto& g = w.geom;
  const int Bk = g.block_size;
  const int P = g.Proposals();
  const int K = g.selector_top_k;
  const int total_bk = B * Bk;
  const int total_p = B * P;

  MuseDFlashBatchMeta8 meta{};
  for (int b = 0; b < B; ++b) {
    const auto& rq = reqs[size_t(b)];
    if (!rq.state || rq.anchor_token < 0 || rq.anchor_token >= g.vocab) {
      throw std::invalid_argument("muse_glimmer dflash: invalid slot request");
    }
    meta.pos[b] = rq.pos;
    meta.ctx_rows[b] = rq.state->RowsAt(rq.pos);
    meta.anchor[b] = rq.anchor_token;
    meta.temperature[b] = rq.temperature;
    meta.seed[b] = rq.seed;
    ws.host_tokens[size_t(b * Bk)] = rq.anchor_token;
    for (int t = 1; t < Bk; ++t) ws.host_tokens[size_t(b * Bk + t)] = g.mask_token_id;
  }

  HIP_OK(hipMemcpyAsync(ws.tokens, ws.host_tokens.data(), size_t(total_bk) * sizeof(int),
                        hipMemcpyHostToDevice, stream));
  // CRITICAL: DFlash2 uses RAW target embed_tokens WITHOUT target embed_norm!
  MuseEmbedKernel<<<total_bk, 256, 0, stream>>>(
      ws.tokens, target.embed_tokens, g.hidden, g.rms_norm_eps, /*apply_embed_norm=*/false, false, ws.res);
  MuseDFlashRmsNormKernel<<<total_bk, 256, 0, stream>>>(
      ws.res, w.layers[0].input_norm, g.hidden, g.rms_norm_eps, ws.h);
  HIP_OK(hipGetLastError());

  const int conv_out = g.ConvProjOut();
  for (int l = 0; l < g.layers; ++l) {
    const auto& L = w.layers[size_t(l)];
    MuseLinearRef acp{};
    acp.in_dim = g.hidden;
    acp.out_dim = conv_out;
    acp.bf16_w = L.attn_conv_proj;
    LaunchMuseDenseLinear<true>(acp, ws.h, total_bk, ws.cp, conv_out, stream, force_exact);
    MuseDFlashConvKernel<<<dim3((g.hidden + 255) / 256, total_bk), 256, 0, stream>>>(
        ws.h, ws.cp, L.attn_conv_base, /*side=*/0, g.hidden, g.conv_taps, g.conv_group_size, Bk, ws.y);
    LaunchDFlashQkv(L, ws.y, total_bk, ws, stream, force_exact);
    MuseDFlashBlockQkNormRopeKernel<<<dim3(g.q_heads + g.kv_heads, total_bk), 64, 0, stream>>>(
        ws.q, ws.kb, L.q_norm, L.k_norm, g.q_heads, g.kv_heads, g.head_dim, g.rms_norm_eps, g.rope_theta, Bk, meta);

    MuseDFlashBatchRings8 rings{};
    for (int b = 0; b < B; ++b) {
      rings.k[b] = reqs[size_t(b)].state->KRing(l);
      rings.v[b] = reqs[size_t(b)].state->VRing(l);
    }
    MuseDFlashBlockAttnKernel<<<dim3(g.q_heads, total_bk), 32, 0, stream>>>(
        ws.q, rings, ws.kb, ws.vb, g.q_heads, g.kv_heads, g.head_dim, Bk, g.sliding_window, meta, ws.att);
    LaunchDFlashProj(L.o_proj, ws.att, total_bk, ws.m, ws, stream, force_exact);
    MuseDFlashConvFinishAddNormKernel<<<total_bk, 256, 0, stream>>>(
        ws.m, ws.cp, L.attn_conv_base, ws.res, L.post_attn_norm,
        g.hidden, g.conv_taps, g.conv_group_size, g.rms_norm_eps, Bk, /*row_begin=*/0, ws.h);

    MuseLinearRef mcp{};
    mcp.in_dim = g.hidden;
    mcp.out_dim = conv_out;
    mcp.bf16_w = L.mlp_conv_proj;
    LaunchMuseDenseLinear<true>(mcp, ws.h, total_bk, ws.mp, conv_out, stream, force_exact);
    MuseDFlashConvKernel<<<dim3((g.hidden + 255) / 256, total_bk), 256, 0, stream>>>(
        ws.h, ws.mp, L.mlp_conv_base, /*side=*/0, g.hidden, g.conv_taps, g.conv_group_size, Bk, ws.y);
    LaunchDFlashPair(L.gate_proj, L.up_proj, ws.y, total_bk, ws.gate, ws.up, ws, stream, force_exact);
    MuseDFlashSiluMulKernel<<<(total_bk * g.intermediate + 255) / 256, 256, 0, stream>>>(
        ws.gate, ws.up, total_bk * g.intermediate);
    LaunchDFlashProj(L.down_proj, ws.gate, total_bk, ws.m, ws, stream, force_exact);

    const bool last_layer = (l + 1 == g.layers);
    const uint16_t* next_nw = last_layer ? w.norm : w.layers[size_t(l + 1)].input_norm;
    float* next_out = last_layer ? ws.hid : ws.h;
    const int row_begin = last_layer ? 1 : 0;
    MuseDFlashConvFinishAddNormKernel<<<last_layer ? total_p : total_bk, 256, 0, stream>>>(
        ws.m, ws.mp, L.mlp_conv_base, ws.res, next_nw,
        g.hidden, g.conv_taps, g.conv_group_size, g.rms_norm_eps, Bk, row_begin, next_out);
    HIP_OK(hipGetLastError());
  }

  // Candidate selector: target lm_head over [0, vocab) with drafter output_multiplier / softcap if configured.
  const int stride = target.lm_head.out_dim;
  if (stride > ws.logits_stride_cap) throw std::invalid_argument("muse_glimmer dflash: lm_head stride exceeds workspace");
  LaunchMuseLinear<false>(target.lm_head, ws.hid, total_p, ws.logits, stride,
                          target_ws->exl3_xh, target_ws->exl3_xh_cap_halves,
                          target_ws->exl3_partial, target_ws->exl3_partial_cap_floats, stream, force_exact);
  if (g.output_multiplier != 1.0f || g.final_logit_softcap > 0.0f) {
    MuseLogitSoftcapKernel<<<dim3((g.vocab + 255) / 256, total_p), 256, 0, stream>>>(
        ws.logits, total_p, g.vocab, stride, g.output_multiplier, g.final_logit_softcap);
  }
  MuseDFlashTopKChunkKernel<<<dim3(kDFlashTopKChunks, total_p), 256, 0, stream>>>(
      ws.logits, stride, g.vocab, K, ws.tmp_ids, ws.tmp_vals);
  MuseDFlashTopKMergeKernel<<<total_p, 256, 0, stream>>>(ws.tmp_ids, ws.tmp_vals, K, ws.cand, ws.unary);

  MuseLinearRef hp{};
  hp.in_dim = g.hidden;
  hp.out_dim = g.selector_rank;
  hp.bf16_w = w.sel_hidden_proj;
  LaunchMuseDenseLinear<true>(hp, ws.hid, total_p, ws.hproj, g.selector_rank, stream, force_exact);
  MuseDFlashLatticeKernel<<<dim3(K, total_p), 256, 0, stream>>>(
      w.sel_pred, w.sel_succ, ws.hproj, ws.cand, ws.unary, P, K, g.selector_rank,
      /*cap=*/0.0f, meta, ws.lattice);
  MuseDFlashWalkKernel<<<B, 32, 0, stream>>>(ws.lattice, ws.cand, P, K, meta, ws.path, ws.out_tokens, ws.qrows);
  HIP_OK(hipGetLastError());

  std::vector<int> flat_toks(static_cast<size_t>(total_p));
  HIP_OK(hipMemcpyAsync(flat_toks.data(), ws.out_tokens, flat_toks.size() * sizeof(int), hipMemcpyDeviceToHost, stream));
  std::vector<int> flat_cands;
  if (out_cand_ids) {
    flat_cands.resize(size_t(total_p) * size_t(K));
    HIP_OK(hipMemcpyAsync(flat_cands.data(), ws.cand, flat_cands.size() * sizeof(int), hipMemcpyDeviceToHost, stream));
  }
  std::vector<float> flat_q;
  if (out_q_rows) {
    flat_q.resize(size_t(total_p) * size_t(K));
    HIP_OK(hipMemcpyAsync(flat_q.data(), ws.qrows, flat_q.size() * sizeof(float), hipMemcpyDeviceToHost, stream));
  }
  HIP_OK(hipStreamSynchronize(stream));

  std::vector<std::vector<int>> res(static_cast<size_t>(B));
  if (out_cand_ids) out_cand_ids->assign(static_cast<size_t>(B), {});
  if (out_q_rows) out_q_rows->assign(static_cast<size_t>(B), {});
  for (int b = 0; b < B; ++b) {
    const int lim = std::min(P, std::max(0, reqs[size_t(b)].max_tokens));
    res[size_t(b)].assign(flat_toks.begin() + b * P, flat_toks.begin() + b * P + lim);
    if (out_cand_ids) {
      (*out_cand_ids)[size_t(b)].assign(flat_cands.begin() + size_t(b * P) * K,
                                        flat_cands.begin() + size_t(b * P + lim) * K);
    }
    if (out_q_rows) {
      (*out_q_rows)[size_t(b)].assign(flat_q.begin() + size_t(b * P) * K,
                                      flat_q.begin() + size_t(b * P + lim) * K);
    }
  }
  return res;
}

inline std::vector<int> ProposeDFlashBlockGpu(
    const MuseDFlashDeviceWeights& w, const MuseDeviceWeights& target, MuseDeviceWorkspace* target_ws,
    const MuseDFlashDeviceState& st, MuseDFlashDeviceWorkspace& ws, int anchor_token, int pos,
    const DFlashProposeOptions& opt, hipStream_t stream, bool force_exact = false) {
  DFlashBatchSlotReq req{};
  req.state = &st;
  req.anchor_token = anchor_token;
  req.pos = pos;
  req.max_tokens = opt.max_tokens;
  req.temperature = opt.temperature;
  req.seed = opt.seed;
  std::vector<std::vector<int>> cands;
  std::vector<std::vector<float>> qrows;
  auto res = ProposeDFlashBatchGpu(w, target, target_ws, {req}, ws, stream,
                                   opt.cand_ids ? &cands : nullptr, opt.q_rows ? &qrows : nullptr, force_exact);
  if (opt.cand_ids) *opt.cand_ids = std::move(cands[0]);
  if (opt.q_rows) *opt.q_rows = std::move(qrows[0]);
  return std::move(res[0]);
}

}  // namespace crucible::muse_glimmer
