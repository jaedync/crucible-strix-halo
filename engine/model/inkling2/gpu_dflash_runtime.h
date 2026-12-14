// Inline GPU orchestrators for the Inkling 2 Mini DFlash 2 drafter (gfx1151). Include this header in exactly one
// HIP translation unit (engine/model/inkling2/gpu_kernels_tu.hip) or in a standalone test executable: it pulls in
// gpu_dflash_kernels.h and gpu_forward.h, whose __global__ kernels have external linkage.
//
// CommitDFlashContextGpu: device FP32 target taps [n, num_taps, D] (tap order = config target_layer_ids; the last
//   tap is the post-final-norm row) -> fc -> hidden_norm -> per layer k/v proj -> k_norm + RoPE -> BF16 ring.
//   Only the last sliding_window rows can stay in the ring, so earlier rows are skipped. Stream-ordered, no sync.
// ProposeDFlashBlockGpu: [anchor, MASK x (B-1)] through the target embed_norm(embed) kernels, the 5-layer block,
//   the raw target unembed over [0, unpadded_vocab), two-stage top-K, the after-correction lattice, and the walk.
//   One stream synchronization at the end. Returns up to max_tokens draft ids.
#pragma once

#include "dflash_device_state.h"
#include "gpu_dflash_kernels.h"
#include "gpu_forward.h"

#include <algorithm>
#include <stdexcept>
#include <vector>

namespace crucible::inkling2 {

static_assert(kDFlashRtMaxBlock == kDFlashLinRows);
static_assert(kDFlashRtMaxHidden == kDFlashMaxHidden);
static_assert(kDFlashRtTopKChunks == kDFlashTopKChunks);
static_assert(kDFlashRtMaxRank == kDFlashMaxRank);

inline void CommitDFlashContextGpu(const Inkling2DFlashDeviceWeights& w, const float* d_taps, int n, int pos0,
                                   Inkling2DFlashDeviceState& st, Inkling2DFlashDeviceWorkspace& ws,
                                   hipStream_t stream) {
  const auto& g = w.geom;
  if (!(st.geom == g) || !(ws.geom == g)) throw std::invalid_argument("inkling2 dflash: geometry mismatch");
  if (n < 0 || pos0 < 0 || pos0 > g.max_context - n) throw std::out_of_range("inkling2 dflash: context out of range");
  if (n == 0) return;
  if (!d_taps) throw std::invalid_argument("inkling2 dflash: null taps");
  const int D = g.hidden, F = g.FeatureWidth(), KV = g.KvDim();
  const int skip = std::max(0, n - g.sliding_window);
  const bool exact = crucible::NumericsExact();
  for (int r0 = skip; r0 < n; r0 += ws.max_commit_rows) {
    const int rows = std::min(ws.max_commit_rows, n - r0);
    LaunchDFlashLinear(d_taps + size_t(r0) * F, rows, w.fc, D, F, ws.ctx_proj, stream, false, exact);
    DFlashRmsNormKernel<<<rows, 256, 0, stream>>>(ws.ctx_proj, w.hidden_norm, D, g.rms_norm_eps, ws.ctx_hidden);
    HIP_OK(hipGetLastError());
    for (int l = 0; l < g.layers; ++l) {
      const auto& L = w.layers[size_t(l)];
      LaunchDFlashLinear(ws.ctx_hidden, rows, L.k_proj, KV, D, ws.ctx_k, stream, true, exact);
      LaunchDFlashLinear(ws.ctx_hidden, rows, L.v_proj, KV, D, ws.ctx_v, stream, true, exact);
      DFlashCtxKvWriteKernel<<<dim3(g.kv_heads, rows), 64, 0, stream>>>(
          ws.ctx_k, ws.ctx_v, L.k_norm, g.kv_heads, g.head_dim, g.rms_norm_eps, g.rope_theta, g.sliding_window,
          pos0 + r0, st.KRing(l), st.VRing(l));
      HIP_OK(hipGetLastError());
    }
  }
  st.Commit(pos0, n);
}

inline void ScatterDFlashTapsSlotsGpu(const float* d_src_taps, const std::vector<float*>& dst_rows, int feat_width,
                                      hipStream_t stream) {
  const int n = int(dst_rows.size());
  if (n == 0 || feat_width <= 0) return;
  if (n > kDFlashMaxSlotBatch) throw std::invalid_argument("inkling2 dflash: tap scatter exceeds slot limit");
  if (!d_src_taps) throw std::invalid_argument("inkling2 dflash: null source taps");
  DFlashTapDsts8 dsts{};
  bool any = false;
  for (int i = 0; i < n; ++i) {
    dsts.dst[i] = dst_rows[size_t(i)];
    if (dsts.dst[i]) any = true;
  }
  if (!any) return;
  DFlashScatterTapsSlotsKernel<<<n, 256, 0, stream>>>(d_src_taps, dsts, n, feat_width);
  HIP_OK(hipGetLastError());
}

inline void ValidateDFlashTargetHead(const Inkling2DFlashGeometry& g, const DFlashTargetHead& head) {
  if (!head.embed_norm || !(head.eps > 0.0f)) throw std::invalid_argument("inkling2 dflash: target embed_norm missing");
  if (head.quant_embed ? (!head.embed_trellis || !head.embed_signs || head.embed_k < 1 || head.embed_groups < 1)
                       : !head.dense_embed) {
    throw std::invalid_argument("inkling2 dflash: target embedding missing");
  }
  const auto& u = head.unembed;
  if (u.in_dim != g.hidden || u.out_dim < g.unpadded_vocab) throw std::invalid_argument("inkling2 dflash: bad unembed");
  if (!u.IsExl3() && !u.dense_w && !u.bf16_w && !u.f16_w) throw std::invalid_argument("inkling2 dflash: empty unembed");
}

inline std::vector<int> ProposeDFlashBlockGpu(const Inkling2DFlashDeviceWeights& w, const DFlashTargetHead& head,
                                              Inkling2DeviceWorkspace* target_ws, const Inkling2DFlashDeviceState& st,
                                              Inkling2DFlashDeviceWorkspace& ws, int anchor_token, int pos,
                                              const DFlashProposeOptions& opt, hipStream_t stream) {
  const auto& g = w.geom;
  if (!(st.geom == g) || !(ws.geom == g)) throw std::invalid_argument("inkling2 dflash: geometry mismatch");
  ValidateDFlashTargetHead(g, head);
  const int Bk = g.block_size, P = g.Proposals(), D = g.hidden, Q = g.QDim(), KV = g.KvDim(), I = g.intermediate;
  const int NC = g.ConvProjOut(), K = g.selector_top_k, R = g.selector_rank, HD = g.head_dim;
  if (anchor_token < 0 || anchor_token >= g.unpadded_vocab) throw std::out_of_range("inkling2 dflash: anchor out of vocab");
  if (pos < 0 || pos > g.max_context - Bk) throw std::out_of_range("inkling2 dflash: block position out of range");
  const bool sample = opt.temperature > 0.0f;
  const int max_tokens = std::clamp(opt.max_tokens, 0, P);
  if (max_tokens == 0 && !opt.q_rows && !opt.cand_ids && !opt.hidden) return {};
  const int stride = head.unembed.out_dim;
  if (stride > ws.logits_stride_cap) throw std::invalid_argument("inkling2 dflash: unembed stride exceeds workspace");
  if (head.unembed.IsExl3() && !target_ws) throw std::invalid_argument("inkling2 dflash: EXL3 unembed needs target_ws");

  // 1. Block rows through the target embedding + embed_norm, BF16-rounded like the target's BF16 embed output.
  ws.host_tokens.fill(g.mask_token_id);
  ws.host_tokens[0] = anchor_token;
  HIP_OK(hipMemcpyAsync(ws.tokens, ws.host_tokens.data(), sizeof(int) * size_t(Bk), hipMemcpyHostToDevice, stream));
  if (head.quant_embed) {
    InklingQuantEmbedNormKernel<<<Bk, 256, 0, stream>>>(head.embed_trellis, head.embed_signs, head.embed_norm,
                                                        ws.tokens, Bk, D, head.embed_groups, head.embed_k, head.eps,
                                                        true, ws.res);
  } else {
    InklingDenseEmbedNormKernel<<<Bk, 256, 0, stream>>>(head.dense_embed, head.embed_norm, ws.tokens, Bk, D, head.eps,
                                                        true, ws.res);
  }
  HIP_OK(hipGetLastError());

  // 2. Draft layers.
  const dim3 conv_grid((D + 255) / 256, Bk);
  DFlashRmsNormKernel<<<Bk, 256, 0, stream>>>(ws.res, w.layers[0].input_norm, D, g.rms_norm_eps, ws.h);
  for (int l = 0; l < g.layers; ++l) {
    const auto& L = w.layers[size_t(l)];
    if (l > 0) {
      DFlashConvFinishAddNormKernel<<<Bk, 256, 0, stream>>>(ws.m, ws.mp, w.layers[size_t(l - 1)].mlp_conv_base,
                                                            ws.res, L.input_norm, D, g.conv_taps, g.conv_group_size,
                                                            g.rms_norm_eps, 0, ws.h);
    }
    LaunchDFlashLinear(ws.h, Bk, L.attn_conv_proj, NC, D, ws.cp, stream);
    DFlashConvKernel<<<conv_grid, 256, 0, stream>>>(ws.h, ws.cp, L.attn_conv_base, 0, D, g.conv_taps,
                                                    g.conv_group_size, ws.y);
    LaunchDFlashLinear(ws.y, Bk, L.q_proj, Q, D, ws.q, stream);
    LaunchDFlashLinear(ws.y, Bk, L.k_proj, KV, D, ws.kb, stream);
    LaunchDFlashLinear(ws.y, Bk, L.v_proj, KV, D, ws.vb, stream);
    DFlashBlockQkNormRopeKernel<<<dim3(g.q_heads + g.kv_heads, Bk), 64, 0, stream>>>(
        ws.q, ws.kb, L.q_norm, L.k_norm, g.q_heads, g.kv_heads, HD, g.rms_norm_eps, g.rope_theta, pos);
    DFlashBlockAttnKernel<<<dim3(g.q_heads, Bk), 32, 0, stream>>>(ws.q, st.KRing(l), st.VRing(l), ws.kb, ws.vb,
                                                                  g.q_heads, g.kv_heads, HD, Bk, g.sliding_window,
                                                                  pos, st.RowsAt(pos), ws.att);
    LaunchDFlashLinear(ws.att, Bk, L.o_proj, D, Q, ws.m, stream);
    DFlashConvFinishAddNormKernel<<<Bk, 256, 0, stream>>>(ws.m, ws.cp, L.attn_conv_base, ws.res, L.post_attn_norm, D,
                                                          g.conv_taps, g.conv_group_size, g.rms_norm_eps, 0, ws.h);
    LaunchDFlashLinear(ws.h, Bk, L.mlp_conv_proj, NC, D, ws.mp, stream);
    DFlashConvKernel<<<conv_grid, 256, 0, stream>>>(ws.h, ws.mp, L.mlp_conv_base, 0, D, g.conv_taps,
                                                    g.conv_group_size, ws.y);
    LaunchDFlashLinear(ws.y, Bk, L.gate_proj, I, D, ws.gate, stream);
    LaunchDFlashLinear(ws.y, Bk, L.up_proj, I, D, ws.up, stream);
    DFlashSiluMulKernel<<<(Bk * I + 255) / 256, 256, 0, stream>>>(ws.gate, ws.up, Bk * I);
    LaunchDFlashLinear(ws.gate, Bk, L.down_proj, D, I, ws.m, stream);
  }
  DFlashConvFinishAddNormKernel<<<P, 256, 0, stream>>>(ws.m, ws.mp, w.layers[size_t(g.layers - 1)].mlp_conv_base,
                                                       ws.res, w.norm, D, g.conv_taps, g.conv_group_size,
                                                       g.rms_norm_eps, 1, ws.hid);
  HIP_OK(hipGetLastError());

  // 3. Raw target logits (no softcap: after_correction mode), top-K over the valid vocabulary.
  if (head.unembed.IsExl3()) {
    // The seven proposals fit one live 16-row fragment. Only the draft uses this reduction.
    Exl3ProjectionBatch batch;
    batch.Add(head.unembed, ws.hid, ws.logits, D, stride);
    LaunchExl3Wmma32Projections(batch, P, stream);
  } else {
    LaunchInklingDense(head.unembed, ws.hid, P, stride, ws.logits, stream);
  }
  DFlashTopKChunkKernel<<<dim3(kDFlashTopKChunks, P), 256, 0, stream>>>(ws.logits, stride, g.unpadded_vocab, K,
                                                                         ws.tmp_ids, ws.tmp_vals);
  DFlashTopKMergeKernel<<<P, 256, 0, stream>>>(ws.tmp_ids, ws.tmp_vals, K, ws.cand, ws.unary);
  HIP_OK(hipGetLastError());

  // 4. Selector lattice and path walk.
  LaunchDFlashLinear(ws.hid, P, w.sel_hidden_proj, R, D, ws.hproj, stream);
  DFlashLatticeKernel<<<dim3(K, P), 256, 0, stream>>>(w.sel_pred, w.sel_succ, ws.hproj, ws.cand, ws.unary,
                                                      anchor_token, K, R, g.final_logit_softcap, ws.lattice);
  DFlashWalkKernel<<<1, 32, 0, stream>>>(ws.lattice, ws.cand, P, K, nullptr, sample ? opt.temperature : 0.0f,
                                         ws.path, ws.out_tokens, ws.qrows, opt.seed, uint64_t(pos) + 1);
  HIP_OK(hipGetLastError());

  std::vector<int> tokens(static_cast<size_t>(P));
  if (opt.q_rows) opt.q_rows->resize(size_t(P) * K);
  if (opt.cand_ids) opt.cand_ids->resize(size_t(P) * K);
  if (opt.hidden) opt.hidden->resize(size_t(P) * D);
  struct StreamSyncGuard {
    hipStream_t s;
    bool armed = true;
    ~StreamSyncGuard() {
      if (armed) (void)hipStreamSynchronize(s);
    }
  } sync_guard{stream};
  HIP_OK(hipMemcpyAsync(tokens.data(), ws.out_tokens, sizeof(int) * size_t(P), hipMemcpyDeviceToHost, stream));
  if (opt.q_rows) {
    HIP_OK(hipMemcpyAsync(opt.q_rows->data(), ws.qrows, sizeof(float) * opt.q_rows->size(), hipMemcpyDeviceToHost,
                          stream));
  }
  if (opt.cand_ids) {
    HIP_OK(hipMemcpyAsync(opt.cand_ids->data(), ws.cand, sizeof(int) * opt.cand_ids->size(), hipMemcpyDeviceToHost,
                          stream));
  }
  if (opt.hidden) {
    HIP_OK(hipMemcpyAsync(opt.hidden->data(), ws.hid, sizeof(float) * opt.hidden->size(), hipMemcpyDeviceToHost,
                          stream));
  }
  HIP_OK(hipStreamSynchronize(stream));
  sync_guard.armed = false;
  tokens.resize(size_t(max_tokens));
  return tokens;
}

inline std::vector<std::vector<int>> ProposeDFlashBatchGpu(
    const Inkling2DFlashDeviceWeights& w, const DFlashTargetHead& head,
    Inkling2DeviceWorkspace* target_ws, const std::vector<DFlashBatchSlotReq>& reqs,
    Inkling2DFlashDeviceWorkspace& ws, hipStream_t stream) {
  const auto& g = w.geom;
  const int B = int(reqs.size());
  if (B == 0) return {};
  if (B == 1) {
    DFlashProposeOptions opt;
    opt.temperature = reqs[0].temperature;
    opt.seed = reqs[0].seed;
    opt.max_tokens = reqs[0].max_tokens;
    return {ProposeDFlashBlockGpu(w, head, target_ws, *reqs[0].state, ws, reqs[0].anchor_token, reqs[0].pos, opt, stream)};
  }
  if (B > ws.max_batch || B > kDFlashMaxSlotBatch) {
    throw std::invalid_argument("inkling2 dflash: batch size exceeds workspace max_batch");
  }
  if (!(ws.geom == g)) throw std::invalid_argument("inkling2 dflash: geometry mismatch");
  ValidateDFlashTargetHead(g, head);
  const int Bk = g.block_size, P = g.Proposals(), D = g.hidden, Q = g.QDim(), KV = g.KvDim(), I = g.intermediate;
  const int NC = g.ConvProjOut(), K = g.selector_top_k, R = g.selector_rank, HD = g.head_dim;
  const int stride = head.unembed.out_dim;
  if (stride > ws.logits_stride_cap) throw std::invalid_argument("inkling2 dflash: unembed stride exceeds workspace");
  if (head.unembed.IsExl3() && !target_ws) throw std::invalid_argument("inkling2 dflash: EXL3 unembed needs target_ws");

  DFlashBatchMeta8 meta{};
  for (int b = 0; b < B; ++b) {
    const auto& rq = reqs[size_t(b)];
    if (!rq.state || !(rq.state->geom == g)) throw std::invalid_argument("inkling2 dflash: invalid batch slot state");
    if (rq.anchor_token < 0 || rq.anchor_token >= g.unpadded_vocab) {
      throw std::out_of_range("inkling2 dflash: anchor out of vocab");
    }
    if (rq.pos < 0 || rq.pos > g.max_context - Bk) {
      throw std::out_of_range("inkling2 dflash: block position out of range");
    }
    meta.pos[b] = rq.pos;
    meta.ctx_rows[b] = rq.state->RowsAt(rq.pos);
    meta.anchor[b] = rq.anchor_token;
    meta.temperature[b] = rq.temperature > 0.0f ? rq.temperature : 0.0f;
    meta.seed[b] = rq.seed;
    ws.host_tokens[size_t(b * Bk)] = rq.anchor_token;
    for (int t = 1; t < Bk; ++t) ws.host_tokens[size_t(b * Bk + t)] = g.mask_token_id;
  }

  const int N_blk = B * Bk;
  const int N_prop = B * P;
  HIP_OK(hipMemcpyAsync(ws.tokens, ws.host_tokens.data(), sizeof(int) * size_t(N_blk), hipMemcpyHostToDevice, stream));
  if (head.quant_embed) {
    InklingQuantEmbedNormKernel<<<N_blk, 256, 0, stream>>>(head.embed_trellis, head.embed_signs, head.embed_norm,
                                                           ws.tokens, N_blk, D, head.embed_groups, head.embed_k,
                                                           head.eps, true, ws.res);
  } else {
    InklingDenseEmbedNormKernel<<<N_blk, 256, 0, stream>>>(head.dense_embed, head.embed_norm, ws.tokens, N_blk, D,
                                                           head.eps, true, ws.res);
  }
  HIP_OK(hipGetLastError());

  const dim3 conv_grid((D + 255) / 256, N_blk);
  DFlashRmsNormKernel<<<N_blk, 256, 0, stream>>>(ws.res, w.layers[0].input_norm, D, g.rms_norm_eps, ws.h);
  for (int l = 0; l < g.layers; ++l) {
    const auto& L = w.layers[size_t(l)];
    if (l > 0) {
      DFlashConvFinishAddNormBatchKernel<<<N_blk, 256, 0, stream>>>(
          ws.m, ws.mp, w.layers[size_t(l - 1)].mlp_conv_base, ws.res, L.input_norm, D, g.conv_taps, g.conv_group_size,
          g.rms_norm_eps, Bk, 0, ws.h);
    }
    LaunchDFlashLinear(ws.h, N_blk, L.attn_conv_proj, NC, D, ws.cp, stream);
    DFlashConvBatchKernel<<<conv_grid, 256, 0, stream>>>(ws.h, ws.cp, L.attn_conv_base, 0, D, g.conv_taps,
                                                         g.conv_group_size, Bk, ws.y);
    LaunchDFlashLinear(ws.y, N_blk, L.q_proj, Q, D, ws.q, stream);
    LaunchDFlashLinear(ws.y, N_blk, L.k_proj, KV, D, ws.kb, stream);
    LaunchDFlashLinear(ws.y, N_blk, L.v_proj, KV, D, ws.vb, stream);
    DFlashBlockQkNormRopeBatchKernel<<<dim3(g.q_heads + g.kv_heads, N_blk), 64, 0, stream>>>(
        ws.q, ws.kb, L.q_norm, L.k_norm, g.q_heads, g.kv_heads, HD, g.rms_norm_eps, g.rope_theta, Bk, meta);
    DFlashBatchRings8 rings{};
    for (int b = 0; b < B; ++b) {
      rings.k[b] = reqs[size_t(b)].state->KRing(l);
      rings.v[b] = reqs[size_t(b)].state->VRing(l);
    }
    DFlashBlockAttnBatchKernel<<<dim3(g.q_heads, N_blk), 32, 0, stream>>>(
        ws.q, rings, ws.kb, ws.vb, g.q_heads, g.kv_heads, HD, Bk, g.sliding_window, meta, ws.att);
    LaunchDFlashLinear(ws.att, N_blk, L.o_proj, D, Q, ws.m, stream);
    DFlashConvFinishAddNormBatchKernel<<<N_blk, 256, 0, stream>>>(
        ws.m, ws.cp, L.attn_conv_base, ws.res, L.post_attn_norm, D, g.conv_taps, g.conv_group_size,
        g.rms_norm_eps, Bk, 0, ws.h);
    LaunchDFlashLinear(ws.h, N_blk, L.mlp_conv_proj, NC, D, ws.mp, stream);
    DFlashConvBatchKernel<<<conv_grid, 256, 0, stream>>>(ws.h, ws.mp, L.mlp_conv_base, 0, D, g.conv_taps,
                                                         g.conv_group_size, Bk, ws.y);
    LaunchDFlashLinear(ws.y, N_blk, L.gate_proj, I, D, ws.gate, stream);
    LaunchDFlashLinear(ws.y, N_blk, L.up_proj, I, D, ws.up, stream);
    DFlashSiluMulKernel<<<(N_blk * I + 255) / 256, 256, 0, stream>>>(ws.gate, ws.up, N_blk * I);
    LaunchDFlashLinear(ws.gate, N_blk, L.down_proj, D, I, ws.m, stream);
  }
  DFlashConvFinishAddNormBatchKernel<<<N_prop, 256, 0, stream>>>(
      ws.m, ws.mp, w.layers[size_t(g.layers - 1)].mlp_conv_base, ws.res, w.norm, D, g.conv_taps, g.conv_group_size,
      g.rms_norm_eps, Bk, 1, ws.hid);
  HIP_OK(hipGetLastError());

  if (head.unembed.IsExl3()) {
    Exl3ProjectionBatch batch;
    batch.Add(head.unembed, ws.hid, ws.logits, D, stride);
    const size_t gu_bytes = CheckedMul4(size_t(target_ws->max_tokens), size_t(target_ws->geom.top_k),
                                        size_t(2 * target_ws->geom.moe_inter), sizeof(float));
    const size_t xh_need = CheckedMul3(size_t(N_prop), size_t(D), sizeof(__half));
    if (N_prop > 32 && N_prop <= 64 && xh_need <= gu_bytes) {
      LaunchExl3Wmma64Projections(batch, N_prop, reinterpret_cast<__half*>(target_ws->expert_gu), stream);
    } else if (N_prop > 64 && xh_need <= gu_bytes) {
      LaunchExl3Wmma128Projections(batch, N_prop, reinterpret_cast<__half*>(target_ws->expert_gu), stream);
    } else {
      LaunchExl3Wmma32Projections(batch, N_prop, stream);
    }
  } else {
    LaunchInklingDense(head.unembed, ws.hid, N_prop, stride, ws.logits, stream);
  }
  DFlashTopKChunkKernel<<<dim3(kDFlashTopKChunks, N_prop), 256, 0, stream>>>(ws.logits, stride, g.unpadded_vocab, K,
                                                                            ws.tmp_ids, ws.tmp_vals);
  DFlashTopKMergeKernel<<<N_prop, 256, 0, stream>>>(ws.tmp_ids, ws.tmp_vals, K, ws.cand, ws.unary);
  LaunchDFlashLinear(ws.hid, N_prop, w.sel_hidden_proj, R, D, ws.hproj, stream);
  DFlashLatticeBatchKernel<<<dim3(K, N_prop), 256, 0, stream>>>(
      w.sel_pred, w.sel_succ, ws.hproj, ws.cand, ws.unary, meta, P, K, R, g.final_logit_softcap, ws.lattice);
  DFlashWalkBatchKernel<<<B, 32, 0, stream>>>(ws.lattice, ws.cand, P, K, meta, ws.path, ws.out_tokens, ws.qrows);
  HIP_OK(hipGetLastError());

  std::vector<int> flat(static_cast<size_t>(N_prop));
  struct SyncGuard {
    hipStream_t s;
    bool armed = true;
    ~SyncGuard() {
      if (armed) (void)hipStreamSynchronize(s);
    }
  } guard{stream};
  HIP_OK(hipMemcpyAsync(flat.data(), ws.out_tokens, sizeof(int) * size_t(N_prop), hipMemcpyDeviceToHost, stream));
  HIP_OK(hipStreamSynchronize(stream));
  guard.armed = false;

  std::vector<std::vector<int>> out(static_cast<size_t>(B));
  for (int b = 0; b < B; ++b) {
    const int mt = std::clamp(reqs[size_t(b)].max_tokens, 0, P);
    out[size_t(b)].assign(flat.begin() + std::ptrdiff_t(b * P), flat.begin() + std::ptrdiff_t(b * P + mt));
  }
  return out;
}

inline void CommitDFlashContextBatchGpu(
    const Inkling2DFlashDeviceWeights& w, const float* d_src_taps,
    const std::vector<DFlashBatchCommitReq>& reqs,
    Inkling2DFlashDeviceWorkspace& ws, hipStream_t stream) {
  const auto& g = w.geom;
  if (!(ws.geom == g)) throw std::invalid_argument("inkling2 dflash: geometry mismatch");
  if (!d_src_taps) throw std::invalid_argument("inkling2 dflash: null batch taps");
  const int B = int(reqs.size());
  if (B == 0) return;
  if (B > kDFlashMaxSlotBatch) throw std::invalid_argument("inkling2 dflash: batch commit exceeds slot limit");
  constexpr int kMaxRows = kDFlashRtMaxBlock * kDFlashMaxSlotBatch;
  int total = 0;
  for (int b = 0; b < B; ++b) {
    const auto& rq = reqs[size_t(b)];
    if (!rq.state || rq.count <= 0) continue;
    if (!(rq.state->geom == g)) throw std::invalid_argument("inkling2 dflash: slot geometry mismatch");
    if (rq.pos0 < 0 || rq.pos0 > g.max_context - rq.count) {
      throw std::out_of_range("inkling2 dflash: batch commit context out of range");
    }
    if (total + rq.count > kMaxRows || total + rq.count > ws.max_commit_rows) {
      throw std::invalid_argument("inkling2 dflash: batch commit row count exceeds capacity");
    }
    for (int i = 0; i < rq.count; ++i) {
      ws.host_commit_src[size_t(total)] = rq.src_row0 + i;
      ws.host_commit_slot[size_t(total)] = b;
      ws.host_commit_pos[size_t(total)] = rq.pos0 + i;
      ++total;
    }
  }
  if (total == 0) return;
  const int D = g.hidden, F = g.FeatureWidth(), KV = g.KvDim();
  const bool exact = crucible::NumericsExact();
  HIP_OK(hipMemcpyAsync(ws.commit_src_row, ws.host_commit_src.data(), sizeof(int) * size_t(total), hipMemcpyHostToDevice, stream));
  HIP_OK(hipMemcpyAsync(ws.commit_dst_slot, ws.host_commit_slot.data(), sizeof(int) * size_t(total), hipMemcpyHostToDevice, stream));
  HIP_OK(hipMemcpyAsync(ws.commit_dst_pos, ws.host_commit_pos.data(), sizeof(int) * size_t(total), hipMemcpyHostToDevice, stream));
  DFlashGatherTapsBatchKernel<<<total, 256, 0, stream>>>(d_src_taps, ws.commit_src_row, F, ws.ctx_taps);
  LaunchDFlashLinear(ws.ctx_taps, total, w.fc, D, F, ws.ctx_proj, stream, false, exact);
  DFlashRmsNormKernel<<<total, 256, 0, stream>>>(ws.ctx_proj, w.hidden_norm, D, g.rms_norm_eps, ws.ctx_hidden);
  for (int l = 0; l < g.layers; ++l) {
    const auto& L = w.layers[size_t(l)];
    LaunchDFlashLinear(ws.ctx_hidden, total, L.k_proj, KV, D, ws.ctx_k, stream, true, exact);
    LaunchDFlashLinear(ws.ctx_hidden, total, L.v_proj, KV, D, ws.ctx_v, stream, true, exact);
    DFlashBatchWriteRings8 rings{};
    for (int b = 0; b < B; ++b) {
      if (reqs[size_t(b)].state) {
        rings.k[b] = reqs[size_t(b)].state->KRing(l);
        rings.v[b] = reqs[size_t(b)].state->VRing(l);
      }
    }
    DFlashCtxKvWriteBatchKernel<<<dim3(g.kv_heads, total), 64, 0, stream>>>(
        ws.ctx_k, ws.ctx_v, L.k_norm, g.kv_heads, g.head_dim, g.rms_norm_eps, g.rope_theta, g.sliding_window,
        ws.commit_dst_slot, ws.commit_dst_pos, rings);
  }
  HIP_OK(hipGetLastError());
  for (const auto& rq : reqs) {
    if (rq.state && rq.count > 0) rq.state->Commit(rq.pos0, rq.count);
  }
}

}  // namespace crucible::inkling2
