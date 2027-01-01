// SPDX-License-Identifier: Apache-2.0
// GPU forward pass, speculative linear/tree verification, multi-slot batching (C=1..8),
// bounded HIP Graph caches, and DFlash 2 drafter orchestration for Meta Muse-Glimmer-1.5-30B (gfx1151).
#pragma once

#include "forward_graph_cache.h"
#include "../../gfx1151/graph.h"
#include "../../gfx1151/hip_checks.h"
#include "gpu_exl3.h"
#include "gpu_kernels.h"
#include "gpu_decode_gqa16.h"
#include "gpu_prefill_gqa8.h"
#include "gpu_spec_attn_gqa4.h"
#include "gpu_vision_attention.h"
#include "gpu_vision_norm.h"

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

struct MuseForwardGraphs {
  MuseBoundedGraphCache<MuseForwardGraphKey, hipGraphExec_t> cache{
      kDefaultMaxForwardGraphs, [](hipGraphExec_t exec) {
        if (exec) HIP_OK_CLEANUP(hipGraphExecDestroy(exec));
      }};
  SlotMeta8 host_meta{};

  auto& InsertOnStream(const MuseForwardGraphKey& key, hipGraphExec_t exec, hipStream_t stream) {
    if (cache.size() >= cache.capacity() && stream) {
      HIP_OK(hipStreamSynchronize(stream));
    }
    return cache.Insert(key, exec);
  }

  void EvictKvArena(const void* kv_base) {
    const uintptr_t addr = uintptr_t(kv_base);
    if (addr == 0) return;
    cache.EvictIf([addr](const MuseForwardGraphKey& k) {
      for (int i = 0; i < k.n_slots && i < kMaxGraphSlots; ++i) {
        if (k.slot_kv[size_t(i)] == addr) return true;
      }
      return false;
    });
  }
};

struct MuseDFlashGraphs {
  MuseBoundedGraphCache<MuseDFlashGraphKey, hipGraphExec_t> cache{
      kDefaultMaxDFlashGraphs, [](hipGraphExec_t exec) {
        if (exec) HIP_OK_CLEANUP(hipGraphExecDestroy(exec));
      }};
  MuseDFlashBatchMeta8 host_meta{};

  auto& InsertOnStream(const MuseDFlashGraphKey& key, hipGraphExec_t exec, hipStream_t stream) {
    if (cache.size() >= cache.capacity() && stream) {
      HIP_OK(hipStreamSynchronize(stream));
    }
    return cache.Insert(key, exec);
  }

  void EvictRingArena(const void* ring_base) {
    const uintptr_t addr = uintptr_t(ring_base);
    if (addr == 0) return;
    cache.EvictIf([addr](const MuseDFlashGraphKey& k) {
      for (int i = 0; i < k.batch && i < kMaxGraphSlots; ++i) {
        if (k.ring_arena[size_t(i)] == addr) return true;
      }
      return false;
    });
  }
};

struct HipCaptureGuard {
  hipStream_t stream = nullptr;
  bool active = false;
  ~HipCaptureGuard() {
    if (active && stream) {
      hipGraph_t junk = nullptr;
      HIP_OK_CLEANUP(hipStreamEndCapture(stream, &junk));
      if (junk) HIP_OK_CLEANUP(hipGraphDestroy(junk));
    }
  }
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

inline uint16_t* MaybeEnsureFp16Tile(MuseDeviceWorkspace& ws, const MuseExl3Batch& batch, int rows, bool exact,
                                     hipStream_t stream) {
  if (exact || rows < 192 || !batch.AllUniformFrontK() || !batch.AllSameInput()) return nullptr;
  size_t max_elems = 0;
  for (int i = 0; i < batch.count; ++i) {
    max_elems = std::max(max_elems, size_t(batch.in_dim) * size_t(batch.jobs[i].out_dim));
  }
  if (max_elems == 0 || max_elems > kMaxFp16ExpandHalves) return nullptr;
  // Pre-size once to the largest layer matrix so QKV -> MLP prefill never reallocates mid-stream.
  const size_t target = std::max(max_elems, std::min(kMaxFp16ExpandHalves, MaxLayerFp16Halves(ws.geom)));
  return ws.EnsureExl3Fp16Tile(target, stream);
}

inline void LaunchLayerQkvGate(const MuseDeviceLayer& dl, const float* h, int rows,
                               MuseDeviceWorkspace& ws, hipStream_t stream, bool force_exact = false) {
  const bool exact = force_exact || crucible::NumericsExact();
  if (dl.q_proj.IsExl3() && dl.k_proj.IsExl3() && dl.v_proj.IsExl3() && dl.gate_proj.IsExl3()) {
    MuseExl3Batch batch;
    batch.Add(dl.q_proj, h, ws.q);
    batch.Add(dl.k_proj, h, ws.k);
    batch.Add(dl.v_proj, h, ws.v);
    batch.Add(dl.gate_proj, h, ws.gate);
    uint16_t* fp16_tile = MaybeEnsureFp16Tile(ws, batch, rows, exact, stream);
    LaunchMuseExl3Batch<false>(batch, rows, ws.exl3_xh, ws.exl3_xh_cap_halves,
                               ws.exl3_partial, ws.exl3_partial_cap_floats, stream, force_exact,
                               ws.exl3_done, ws.exl3_done_cap, fp16_tile);
    return;
  }
  auto run_one = [&](const MuseLinearRef& lin, float* dst) {
    uint16_t* fp16_tile = MaybeEnsureFp16TileSingle(ws, lin, rows, exact, stream);
    LaunchMuseLinear<false>(lin, h, rows, dst, 0, ws.exl3_xh, ws.exl3_xh_cap_halves,
                            ws.exl3_partial, ws.exl3_partial_cap_floats, stream, force_exact,
                            ws.exl3_done, ws.exl3_done_cap, fp16_tile);
  };
  run_one(dl.q_proj, ws.q);
  run_one(dl.k_proj, ws.k);
  run_one(dl.v_proj, ws.v);
  run_one(dl.gate_proj, ws.gate);
}

inline void LaunchLayerMlpGateUp(const MuseDeviceLayer& dl, const float* h, int rows,
                                 MuseDeviceWorkspace& ws, hipStream_t stream, bool force_exact = false) {
  const bool exact = force_exact || crucible::NumericsExact();
  if (dl.mlp_gate.IsExl3() && dl.mlp_up.IsExl3()) {
    MuseExl3Batch batch;
    batch.Add(dl.mlp_gate, h, ws.mlp_g);
    batch.Add(dl.mlp_up, h, ws.mlp_u);
    uint16_t* fp16_tile = MaybeEnsureFp16Tile(ws, batch, rows, exact, stream);
    LaunchMuseExl3Batch<false>(batch, rows, ws.exl3_xh, ws.exl3_xh_cap_halves,
                               ws.exl3_partial, ws.exl3_partial_cap_floats, stream, force_exact,
                               ws.exl3_done, ws.exl3_done_cap, fp16_tile);
    return;
  }
  auto run_one = [&](const MuseLinearRef& lin, float* dst) {
    uint16_t* fp16_tile = MaybeEnsureFp16TileSingle(ws, lin, rows, exact, stream);
    LaunchMuseLinear<false>(lin, h, rows, dst, 0, ws.exl3_xh, ws.exl3_xh_cap_halves,
                            ws.exl3_partial, ws.exl3_partial_cap_floats, stream, force_exact,
                            ws.exl3_done, ws.exl3_done_cap, fp16_tile);
  };
  run_one(dl.mlp_gate, ws.mlp_g);
  run_one(dl.mlp_up, ws.mlp_u);
}

// ---- Single-Slot Forward Body & Graph-Cached Entrypoint ---------------------------------------

inline void EnqueueMuseForwardSingleBody(
    const MuseDeviceWeights& dw, int R, int pos0, MuseDeviceState& st, MuseDeviceWorkspace& ws,
    bool bf16_act, hipStream_t stream, ForwardLogitsMode logits_mode,
    MuseVerifyStaging* stage, MuseDFlashTapBuffer taps,
    const dflash::TreePaths* d_tree, bool force_exact,
    const int* pos_dev, const SlotMeta8* meta_dev, int graph_kv_splits, std::span<const VisionSpan> images = {}) {
  const auto& g = dw.geom;
  const bool exact = force_exact || crucible::NumericsExact();
  const float attn_scale = g.qk_scale_factor / std::sqrt(float(g.head_dim));
  const int feat_w = taps.geom ? taps.geom->FeatureWidth() : 0;

  MuseEmbedKernel<<<R, 256, 0, stream>>>(
      ws.tokens, dw.embed_tokens, g.hidden, g.rms_norm_eps, /*apply_embed_norm=*/true, bf16_act, ws.residual);
  for (const auto& image : images) {
    HIP_OK(hipMemcpyAsync(ws.residual + image.offset * g.hidden, image.rows.data(), image.rows.size_bytes(),
                          hipMemcpyHostToDevice, stream));
  }
  MuseRmsNormKernel<<<R, 256, 0, stream>>>(
      ws.residual, dw.layers[0].input_norm, g.hidden, g.rms_norm_eps, /*centered=*/true, bf16_act, ws.h);
  HIP_OK(hipGetLastError());

  for (int l = 0; l < g.layers; ++l) {
    const auto& dl = dw.layers[size_t(l)];
    LaunchLayerQkvGate(dl, ws.h, R, ws, stream, force_exact);

    WithKvType(st.kv_format, [&]<class Kv>() {
      const auto cache = st.LayerKv<Kv>(l);
      MuseKvView<Kv> staging{};
      if (!dl.is_full && stage) staging = {stage->SwaK<Kv>(l), stage->SwaV<Kv>(l)};
      const bool write_to_kv = dl.is_full || (stage != nullptr) || (R == 1);

      MuseQkNormRopeKernel<Kv><<<dim3(g.q_heads + g.kv_heads, R), 64, 0, stream>>>(
          ws.q, ws.k, ws.v, cache, staging,
          g.q_heads, g.kv_heads, g.head_dim, g.rms_norm_eps, dl.use_rope, g.rope_theta,
          pos0, st.swa_cap, dl.is_full, write_to_kv, bf16_act, d_tree, pos_dev);
      HIP_OK(hipGetLastError());

      const bool gqa16_decode = (g.head_dim == 128 && (g.q_heads % 16) == 0 && (g.GqaRatio() % 16) == 0);
      if (!exact && R == 1 && !stage) {
        const int k_min = dl.is_full ? 0 : std::max(0, pos0 - g.sliding_window + 1);
        const int k_len = pos0 + 1 - k_min;
        const int splits = (graph_kv_splits >= 0)
            ? (dl.is_full ? graph_kv_splits : std::min(graph_kv_splits, MuseGraphKvSplitBucket(g.sliding_window)))
            : MuseGraphKvSplitBucket(k_len);
        if (splits > 0) {
          if (gqa16_decode) {
            MuseAttnSplitKvGqa16Kernel<Kv><<<dim3(g.q_heads / 16, splits), 512, 0, stream>>>(
                ws.q, cache, g.q_heads, g.kv_heads, attn_scale,
                k_min, pos0 + 1, st.swa_cap, dl.is_full, splits,
                ws.split_kv_out, ws.split_kv_m, ws.split_kv_l, pos_dev, g.sliding_window);
          } else {
            MuseAttnSplitKvKernel<Kv><<<dim3(g.q_heads, splits), 32, 0, stream>>>(
                ws.q, cache, g.q_heads, g.kv_heads, g.head_dim, attn_scale,
                k_min, pos0 + 1, st.swa_cap, dl.is_full, splits,
                ws.split_kv_out, ws.split_kv_m, ws.split_kv_l, pos_dev, g.sliding_window);
          }
          MuseAttnSplitKvReduceKernel<<<g.q_heads, 32, 0, stream>>>(
              ws.split_kv_out, ws.split_kv_m, ws.split_kv_l, ws.gate, g.head_dim, splits, bf16_act, ws.attn);
        } else if (gqa16_decode) {
          MuseAttnDecode1Gqa16Kernel<Kv, false><<<g.q_heads / 16, 512, 0, stream>>>(
              ws.q, ws.gate, cache, g.q_heads, g.kv_heads, attn_scale,
              pos0, st.swa_cap, g.sliding_window, dl.is_full, bf16_act, ws.attn, pos_dev);
        } else if (g.head_dim == 128) {
          MuseAttnDecode1Kernel<Kv><<<g.q_heads, 32, 0, stream>>>(
              ws.q, ws.gate, cache, g.q_heads, g.kv_heads, attn_scale,
              pos0, st.swa_cap, g.sliding_window, dl.is_full, bf16_act, ws.attn, pos_dev);
        } else {
          MuseAttnExactKernel<Kv><<<dim3(g.q_heads, 1), 32, 0, stream>>>(
              ws.q, ws.gate, cache, {}, nullptr, nullptr,
              g.q_heads, g.kv_heads, g.head_dim, attn_scale,
              pos0, st.swa_cap, g.sliding_window, dl.is_full, bf16_act, ws.attn, nullptr, pos_dev);
        }
      } else if (!exact && stage != nullptr && g.head_dim == 128) {
        SlotKvViews8<Kv> caches{{cache}}, stages{{staging}};
        SlotMeta8 meta{};
        meta.pos[0] = pos0;
        meta.swa_cap[0] = st.swa_cap;
        MuseAttnSpecSlotsWmmaKernel<Kv><<<dim3(g.q_heads, 1, (R + 15) / 16), 128, 0, stream>>>(
            ws.q, ws.gate, caches, stages, meta, R, g.q_heads, g.kv_heads, attn_scale,
            g.sliding_window, dl.is_full, bf16_act, ws.attn, d_tree, meta_dev);
      } else if (!exact && R >= 2 && stage == nullptr && g.head_dim == 128) {
        if (R >= 160 && (g.q_heads % 8) == 0 && (g.GqaRatio() % 8) == 0) {
          MuseAttnPrefillGqa8Kernel<Kv><<<dim3((R + 15) / 16, g.q_heads / 8), 256, 0, stream>>>(
              ws.q, ws.gate, cache, write_to_kv ? nullptr : ws.k, write_to_kv ? nullptr : ws.v,
              R, pos0, g.q_heads, g.kv_heads, attn_scale, g.sliding_window, st.swa_cap, dl.is_full, bf16_act, ws.attn);
        } else if ((g.q_heads % 4) == 0 && (g.GqaRatio() % 4) == 0) {
          MuseAttnPrefillGqa4Kernel<Kv><<<dim3((R + 15) / 16, g.q_heads / 4), 128, 0, stream>>>(
              ws.q, ws.gate, cache, write_to_kv ? nullptr : ws.k, write_to_kv ? nullptr : ws.v,
              R, pos0, g.q_heads, g.kv_heads, attn_scale, g.sliding_window, st.swa_cap, dl.is_full, bf16_act, ws.attn);
        } else {
          MuseAttnPrefillWmmaKernel<Kv><<<dim3((R + 15) / 16, g.q_heads), 128, 0, stream>>>(
              ws.q, ws.gate, cache, write_to_kv ? nullptr : ws.k, write_to_kv ? nullptr : ws.v,
              R, pos0, g.q_heads, g.kv_heads, attn_scale, g.sliding_window, st.swa_cap, dl.is_full, bf16_act, ws.attn);
        }
      } else if (gqa16_decode && R == 1 && !stage && !d_tree) {
        MuseAttnDecode1Gqa16Kernel<Kv, true><<<g.q_heads / 16, 512, 0, stream>>>(
            ws.q, ws.gate, cache, g.q_heads, g.kv_heads, attn_scale,
            pos0, st.swa_cap, g.sliding_window, dl.is_full, bf16_act, ws.attn, pos_dev);
      } else {
        MuseAttnExactKernel<Kv><<<dim3(g.q_heads, R), 32, 0, stream>>>(
            ws.q, ws.gate, cache, staging,
            write_to_kv ? nullptr : ws.k, write_to_kv ? nullptr : ws.v,
            g.q_heads, g.kv_heads, g.head_dim, attn_scale,
            pos0, st.swa_cap, g.sliding_window, dl.is_full, bf16_act, ws.attn, d_tree, pos_dev);
      }
      HIP_OK(hipGetLastError());

      if (!write_to_kv) {
        const int copy_rows = std::min(R, st.swa_cap);
        MuseCommitSwaChunkKernel<Kv><<<dim3((g.KvDim() + 255) / 256, copy_rows), 256, 0, stream>>>(
            ws.k, ws.v, cache.k, cache.v, R, pos0, st.swa_cap, g.KvDim());
        HIP_OK(hipGetLastError());
      }
    });

    uint16_t* o_tile = MaybeEnsureFp16TileSingle(ws, dl.o_proj, R, exact, stream);
    LaunchMuseLinear<false>(dl.o_proj, ws.attn, R, ws.o, 0, ws.exl3_xh, ws.exl3_xh_cap_halves,
                            ws.exl3_partial, ws.exl3_partial_cap_floats, stream, force_exact,
                            ws.exl3_done, ws.exl3_done_cap, o_tile);
    MusePostNormAddAndNextKernel<<<R, 256, 0, stream>>>(
        ws.o, dl.post_attn_norm, ws.residual, g.hidden, g.post_norm_eps, bf16_act,
        nullptr, 0, 0, dl.pre_ffn_norm, g.rms_norm_eps, /*next_centered=*/true, ws.h, exact);
    HIP_OK(hipGetLastError());

    uint16_t* down_tile = MaybeEnsureFp16TileSingle(ws, dl.mlp_down, R, exact, stream);
    const size_t down_panel_halves = size_t(MusePanelRows(R)) * size_t(dl.mlp_down.in_dim);
    const bool fp16_mlp_pipe =
        down_tile && (down_panel_halves <= ws.exl3_xh_cap_halves) &&
        dl.mlp_gate.IsExl3() && dl.mlp_up.IsExl3() &&
        dl.mlp_gate.front_s >= 1 && dl.mlp_up.front_s >= 1 &&
        dl.mlp_gate.k == dl.mlp_up.k && IsMuseFrontExl3K(dl.mlp_gate.k) &&
        size_t(2) * size_t(MusePanelRows(R)) * size_t(dl.mlp_gate.in_dim) <= ws.exl3_xh_cap_halves;

    if (fp16_mlp_pipe) {
      // Prefill FP16 MLP pipeline: mlp_gate/mlp_up store FP16 into ws.mlp_g/ws.mlp_u (halving DRAM traffic),
      // then fused SwiGLU+WHT-128 reads FP16 directly into the mlp_down input panel.
      const int panel_r = MusePanelRows(R);
      MusePanelInScales4 scales{};
      scales.count = 2;
      scales.in_scales[0] = dl.mlp_gate.suh;
      scales.in_scales[1] = dl.mlp_up.suh;
      MusePackPanelBatchKernel<<<dim3(dl.mlp_gate.in_dim / 128, panel_r / 16), 256, 0, stream>>>(
          ws.h, scales, reinterpret_cast<crucible::U32x4*>(ws.exl3_xh), dl.mlp_gate.in_dim, R);
      HIP_OK(hipGetLastError());
      const size_t job_halves = size_t(panel_r) * size_t(dl.mlp_gate.in_dim);
      uint16_t* gu_tile = MaybeEnsureFp16TileSingle(ws, dl.mlp_gate, R, exact, stream);
      LaunchMuseExpandTileProduct<false, /*HalfOut=*/true>(
          dl.mlp_gate.tiles, dl.mlp_gate.svh, dl.mlp_gate.k, dl.mlp_gate.front_s,
          dl.mlp_gate.in_dim, dl.mlp_gate.out_dim, dl.mlp_gate.out_dim, R,
          reinterpret_cast<const uint16_t*>(ws.exl3_xh), gu_tile, ws.mlp_g, stream);
      const bool silu_panel_fits = down_panel_halves <= size_t(ws.max_tokens) * size_t(dl.mlp_down.in_dim) * 2u;
      if (silu_panel_fits) {
        // Fuse SwiGLU + WHT-128 down-panel pack into mlp_up epilogue, writing into ws.mlp_u (disjoint from exl3_xh).
        auto* down_panel = reinterpret_cast<uint16_t*>(ws.mlp_u);
        LaunchMuseExpandSiluPanel(
            dl.mlp_up.tiles, dl.mlp_up.svh, dl.mlp_up.k, dl.mlp_up.front_s,
            dl.mlp_up.in_dim, dl.mlp_up.out_dim, R,
            reinterpret_cast<const uint16_t*>(ws.exl3_xh + job_halves), gu_tile,
            reinterpret_cast<const __half*>(ws.mlp_g), dl.mlp_down.suh, bf16_act, down_panel, stream);
        LaunchMuseExpandTileProduct<false, /*HalfOut=*/false>(
            dl.mlp_down.tiles, dl.mlp_down.svh, dl.mlp_down.k, dl.mlp_down.front_s,
            dl.mlp_down.in_dim, dl.mlp_down.out_dim, dl.mlp_down.out_dim, R,
            down_panel, down_tile, ws.o, stream);
      } else {
        LaunchMuseExpandTileProduct<false, /*HalfOut=*/true>(
            dl.mlp_up.tiles, dl.mlp_up.svh, dl.mlp_up.k, dl.mlp_up.front_s,
            dl.mlp_up.in_dim, dl.mlp_up.out_dim, dl.mlp_up.out_dim, R,
            reinterpret_cast<const uint16_t*>(ws.exl3_xh + job_halves), gu_tile, ws.mlp_u, stream);
        MuseSiluMulHalfPackPanelKernel<<<dim3(dl.mlp_down.in_dim / 128, panel_r / 16), 256, 0, stream>>>(
            reinterpret_cast<const __half*>(ws.mlp_g), reinterpret_cast<const __half*>(ws.mlp_u),
            dl.mlp_down.suh, reinterpret_cast<crucible::U32x4*>(ws.exl3_xh), dl.mlp_down.in_dim, R, bf16_act);
        HIP_OK(hipGetLastError());
        LaunchMuseExpandTileProduct<false, /*HalfOut=*/false>(
            dl.mlp_down.tiles, dl.mlp_down.svh, dl.mlp_down.k, dl.mlp_down.front_s,
            dl.mlp_down.in_dim, dl.mlp_down.out_dim, dl.mlp_down.out_dim, R,
            reinterpret_cast<const uint16_t*>(ws.exl3_xh), down_tile, ws.o, stream);
      }
    } else {
      LaunchLayerMlpGateUp(dl, ws.h, R, ws, stream, force_exact);
      if (down_tile && down_panel_halves <= ws.exl3_xh_cap_halves) {
        MuseSiluMulPackPanelKernel<<<dim3(dl.mlp_down.in_dim / 128, MusePanelRows(R) / 16), 256, 0, stream>>>(
            ws.mlp_g, ws.mlp_u, dl.mlp_down.suh, reinterpret_cast<crucible::U32x4*>(ws.exl3_xh),
            dl.mlp_down.in_dim, R, bf16_act);
        HIP_OK(hipGetLastError());
        LaunchMuseExpandTileProduct<false>(
            dl.mlp_down.tiles, dl.mlp_down.svh, dl.mlp_down.k, dl.mlp_down.front_s,
            dl.mlp_down.in_dim, dl.mlp_down.out_dim, dl.mlp_down.out_dim, R,
            reinterpret_cast<const uint16_t*>(ws.exl3_xh), down_tile, ws.o, stream);
      } else {
        MuseSiluMulKernel<<<(R * g.intermediate + 255) / 256, 256, 0, stream>>>(
            ws.mlp_g, ws.mlp_u, R * g.intermediate, bf16_act);
        LaunchMuseLinear<false>(dl.mlp_down, ws.mlp_g, R, ws.o, 0, ws.exl3_xh, ws.exl3_xh_cap_halves,
                                ws.exl3_partial, ws.exl3_partial_cap_floats, stream, force_exact,
                                ws.exl3_done, ws.exl3_done_cap, down_tile);
      }
    }

    const int tap_slot = FindTapSlot(taps, l);
    const bool has_next_layer = (l + 1 < g.layers);
    const bool fuse_final = (!has_next_layer && logits_mode == ForwardLogitsMode::kAllRows);
    const float* next_w = has_next_layer ? dw.layers[size_t(l + 1)].input_norm : (fuse_final ? dw.final_norm : nullptr);
    float* next_h = (has_next_layer || fuse_final) ? ws.h : nullptr;
    MusePostNormAddAndNextKernel<<<R, 256, 0, stream>>>(
        ws.o, dl.post_ffn_norm, ws.residual, g.hidden, g.post_norm_eps, bf16_act,
        (tap_slot >= 0) ? taps.rows : nullptr, tap_slot, feat_w,
        next_w, g.rms_norm_eps, /*next_centered=*/has_next_layer, next_h, exact);
    HIP_OK(hipGetLastError());
  }

  if (logits_mode == ForwardLogitsMode::kSkipLogits) return;
  const int out_rows = (logits_mode == ForwardLogitsMode::kAllRows) ? R : 1;
  if (logits_mode == ForwardLogitsMode::kLastRowOnly) {
    MuseRmsNormKernel<<<1, 256, 0, stream>>>(
        ws.residual + size_t(R - 1) * size_t(g.hidden), dw.final_norm, g.hidden, g.rms_norm_eps,
        /*centered=*/false, bf16_act, ws.h);
    HIP_OK(hipGetLastError());
  }
  uint16_t* head_tile = MaybeEnsureFp16TileSingle(ws, dw.lm_head, out_rows, exact, stream);
  LaunchMuseLinear<false>(dw.lm_head, ws.h, out_rows, ws.logits, ws.vocab_stride,
                          ws.exl3_xh, ws.exl3_xh_cap_halves, ws.exl3_partial, ws.exl3_partial_cap_floats,
                          stream, force_exact, ws.exl3_done, ws.exl3_done_cap, head_tile);
  MuseLogitSoftcapKernel<<<dim3((g.vocab + 255) / 256, out_rows), 256, 0, stream>>>(
      ws.logits, out_rows, g.vocab, ws.vocab_stride, g.output_multiplier, g.final_logit_softcap);
  HIP_OK(hipGetLastError());
}

// Keep the original IDs for the prefix, penalties and raw DFlash2 anchors. Mask only the
// target lookup buffer, before graph replay. Prefill spans replace those rows directly.
inline void UploadTargetTokens(MuseDeviceWorkspace& ws, std::span<const int> tokens, hipStream_t stream,
                               bool has_images = false) {
  HIP_OK(hipMemcpyAsync(ws.tokens, tokens.data(), tokens.size_bytes(), hipMemcpyHostToDevice, stream));
  if (!ws.vision || has_images) return;
  for (size_t i = 0; i < tokens.size(); ++i) {
    if (ws.vision->TargetToken(tokens[i]) != tokens[i]) HIP_OK(hipMemsetD32Async(ws.tokens + i, 0, 1, stream));
  }
}

inline void EnqueueMuseForwardSingle(
    const MuseDeviceWeights& dw, std::span<const int> tokens, MuseDeviceState& st, MuseDeviceWorkspace& ws,
    bool bf16_act, hipStream_t stream, ForwardLogitsMode logits_mode,
    MuseVerifyStaging* stage = nullptr, MuseDFlashTapBuffer taps = {},
    const dflash::TreePaths* tree = nullptr, bool force_exact = false,
    MuseForwardGraphs* graphs = nullptr, std::span<const VisionSpan> images = {}) {
  const auto& g = dw.geom;
  CheckVisionSpans(images, tokens, g.hidden);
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
  ws.pass_wait.Begin(R >= crucible::runtime::kLongPassMinRows);

  const bool exact = force_exact || crucible::NumericsExact();

  UploadTargetTokens(ws, tokens, stream, !images.empty());
  const dflash::TreePaths* d_tree = nullptr;
  if (tree) {
    HIP_OK(hipMemcpyAsync(ws.tree_paths, tree, sizeof(dflash::TreePaths), hipMemcpyHostToDevice, stream));
    d_tree = ws.tree_paths;
  }

  // A captured host copy would outlive this request, even for a one-row image chunk.
  if (images.empty() && graphs && !exact && R <= kMaxGraphRowsPerSlot && (stage != nullptr || R == 1)) {
    HIP_OK(hipMemsetD32Async(ws.pos_dev, uint32_t(pos0), 1, stream));
    const SlotMeta8* meta_dev = nullptr;
    if (stage != nullptr) {
      graphs->host_meta = {};
      graphs->host_meta.pos[0] = pos0;
      graphs->host_meta.swa_cap[0] = st.swa_cap;
      HIP_OK(hipMemcpyAsync(ws.meta_dev, &graphs->host_meta, sizeof(SlotMeta8), hipMemcpyHostToDevice, stream));
      meta_dev = ws.meta_dev;
    }
    const int kv_splits = (R == 1 && !stage) ? MuseGraphKvSplitBucket(pos0 + 1) : 0;
    MuseForwardGraphKey key{};
    key.is_slots = false;
    key.n_slots = 1;
    key.rows_per_slot = R;
    key.logits_mode = int(logits_mode);
    key.bf16_act = bf16_act;
    key.kv_elem_bytes = int(KvElementBytes(st.kv_format));
    key.numerics_exact = exact;
    key.kv_splits = kv_splits;
    key.has_stage = (stage != nullptr);
    key.has_tree = (tree != nullptr);
    key.weights = uintptr_t(&dw);
    key.ws_base = uintptr_t(ws.arena.base);
    key.ws_max_tokens = ws.max_tokens;
    key.ws_max_logit_rows = ws.max_logit_rows;
    key.taps_rows = uintptr_t(taps.rows);
    key.draft_num_taps = taps.geom ? taps.geom->num_taps : 0;
    if (taps.geom) {
      for (int i = 0; i < taps.geom->num_taps && i < kDFlashMaxTaps; ++i) {
        key.draft_tap_ids[size_t(i)] = taps.geom->target_layer_ids[size_t(i)];
      }
    }
    key.pos_dev = uintptr_t(ws.pos_dev);
    key.meta_dev = uintptr_t(meta_dev);
    key.slot_kv[0] = uintptr_t(st.kv_arena.base);
    key.slot_page_table[0] = uintptr_t(st.page_table);
    key.slot_stage[0] = stage ? uintptr_t(stage->swa_arena.base) : 0u;
    key.slot_max_ctx[0] = st.max_ctx;
    key.slot_swa_cap[0] = st.swa_cap;
    key.slot_stage_max_rows[0] = stage ? stage->max_rows : 0;

    auto* entry = graphs->cache.Find(key);
    if (!entry) {
      HIP_OK(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));
      HipCaptureGuard guard{stream, true};
      EnqueueMuseForwardSingleBody(dw, R, pos0, st, ws, bf16_act, stream, logits_mode, stage, taps,
                                   d_tree, force_exact, ws.pos_dev, meta_dev, kv_splits);
      hipGraph_t graph = nullptr;
      guard.active = false;
      const hipError_t end_err = hipStreamEndCapture(stream, &graph);
      if (end_err != hipSuccess) {
        if (graph) HIP_OK_CLEANUP(hipGraphDestroy(graph));
        HIP_OK(end_err);
      }
      hipGraphExec_t exec = nullptr;
      const hipError_t inst_err = crucible::InstantiateGraph(&exec, graph);
      HIP_OK_CLEANUP(hipGraphDestroy(graph));
      HIP_OK(inst_err);
      entry = &graphs->InsertOnStream(key, exec, stream);
    }
    HIP_OK(hipGraphLaunch(entry->handle, stream));
  } else {
    EnqueueMuseForwardSingleBody(dw, R, pos0, st, ws, bf16_act, stream, logits_mode, stage, taps,
                                 d_tree, force_exact, nullptr, nullptr, -1, images);
  }

  if (stage) {
    stage->source = &st;
    stage->pos = pos0;
    stage->rows = R;
  } else {
    st.pos += R;
  }
}

inline std::vector<float> ForwardTokensGpu(
    const MuseDeviceWeights& dw, std::span<const int> tokens, MuseDeviceState& st, MuseDeviceWorkspace& ws,
    bool bf16_act, hipStream_t stream, ForwardLogitsMode logits_mode = ForwardLogitsMode::kLastRowOnly,
    MuseVerifyStaging* stage = nullptr, MuseDFlashTapBuffer taps = {},
    const dflash::TreePaths* tree = nullptr, bool force_exact = false,
    MuseForwardGraphs* graphs = nullptr, std::span<const VisionSpan> images = {}) {
  EnqueueMuseForwardSingle(dw, tokens, st, ws, bf16_act, stream, logits_mode, stage, taps, tree, force_exact, graphs, images);
  // Sleep before sync or pageable D2H copy on long prompt passes so the CPU yields package power to the GPU.
  ws.pass_wait.Sleep(stream);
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

inline void EnqueueMuseForwardSlotsBody(
    const MuseDeviceWeights& dw, const std::vector<MuseDeviceState*>& slots,
    const std::vector<MuseVerifyStaging*>& stagings, const SlotMeta8& meta, int rows_per_slot,
    MuseDeviceWorkspace& ws, bool bf16_act, hipStream_t stream,
    MuseDFlashTapBuffer taps, const dflash::TreePaths* d_trees, bool force_exact,
    const SlotMeta8* meta_dev) {
  const auto& g = dw.geom;
  const int B = int(slots.size());
  const int R = meta.offset[B];
  // All linear prefixes fit one query tile, independent of the replay's partition.
  const int tile_rows = rows_per_slot ? rows_per_slot : kMaxSpecDrafts + 1;
  const bool staged = !stagings.empty();
  const KvFormat fmt = slots[0]->kv_format;
  const bool exact = force_exact || crucible::NumericsExact();
  const float attn_scale = g.qk_scale_factor / std::sqrt(float(g.head_dim));
  const int feat_w = taps.geom ? taps.geom->FeatureWidth() : 0;

  MuseEmbedKernel<<<R, 256, 0, stream>>>(
      ws.tokens, dw.embed_tokens, g.hidden, g.rms_norm_eps, /*apply_embed_norm=*/true, bf16_act, ws.residual);
  MuseRmsNormKernel<<<R, 256, 0, stream>>>(
      ws.residual, dw.layers[0].input_norm, g.hidden, g.rms_norm_eps, /*centered=*/true, bf16_act, ws.h);
  HIP_OK(hipGetLastError());

  for (int l = 0; l < g.layers; ++l) {
    const auto& dl = dw.layers[size_t(l)];
    LaunchLayerQkvGate(dl, ws.h, R, ws, stream, force_exact);

    WithKvType(fmt, [&]<class Kv>() {
      SlotKvViews8<Kv> caches{}, stages{};
      for (int b = 0; b < B; ++b) {
        caches.slot[b] = slots[size_t(b)]->LayerKv<Kv>(l);
        if (!dl.is_full && staged) {
          const auto& stage = *stagings[size_t(b)];
          stages.slot[b] = {stage.SwaK<Kv>(l), stage.SwaV<Kv>(l)};
        }
      }
      MuseQkNormRopeSlotsKernel<Kv><<<dim3(g.q_heads + g.kv_heads, R), 64, 0, stream>>>(
          ws.q, ws.k, ws.v, caches, stages, meta, rows_per_slot,
          g.q_heads, g.kv_heads, g.head_dim, g.rms_norm_eps, dl.use_rope, g.rope_theta,
          dl.is_full, bf16_act, d_trees, meta_dev);
      if (staged && UseMuseSpecGqa4(g, B, tile_rows, exact)) {
        MuseAttnSpecSlotsGqa4Kernel<Kv><<<dim3(g.q_heads / 4, B, (tile_rows + 15) / 16), 128, 0, stream>>>(
            ws.q, ws.gate, caches, stages, meta, rows_per_slot, g.q_heads, g.kv_heads, attn_scale,
            g.sliding_window, dl.is_full, bf16_act, ws.attn, d_trees, meta_dev);
      } else if (!exact && staged && tile_rows >= 2 && g.head_dim == 128) {
        MuseAttnSpecSlotsWmmaKernel<Kv><<<dim3(g.q_heads, B, (tile_rows + 15) / 16), 128, 0, stream>>>(
            ws.q, ws.gate, caches, stages, meta, rows_per_slot, g.q_heads, g.kv_heads, attn_scale,
            g.sliding_window, dl.is_full, bf16_act, ws.attn, d_trees, meta_dev);
      } else if (!staged && rows_per_slot == 1 && !d_trees && g.head_dim == 128 &&
                 (g.q_heads % 16) == 0 && (g.GqaRatio() % 16) == 0) {
        MuseAttnSlotsExactGqa16Kernel<Kv><<<dim3(g.q_heads / 16, B), 512, 0, stream>>>(
            ws.q, ws.gate, caches, meta, g.q_heads, g.kv_heads,
            attn_scale, g.sliding_window, dl.is_full, bf16_act, ws.attn, meta_dev);
      } else {
        MuseAttnSlotsExactKernel<Kv><<<dim3(g.q_heads, R), 32, 0, stream>>>(
            ws.q, ws.gate, caches, stages, meta, rows_per_slot, g.q_heads, g.kv_heads, g.head_dim,
            attn_scale, g.sliding_window, dl.is_full, bf16_act, ws.attn, d_trees, meta_dev);
      }
      HIP_OK(hipGetLastError());
    });

    LaunchMuseLinear<false>(dl.o_proj, ws.attn, R, ws.o, 0, ws.exl3_xh, ws.exl3_xh_cap_halves,
                            ws.exl3_partial, ws.exl3_partial_cap_floats, stream, force_exact,
                            ws.exl3_done, ws.exl3_done_cap);
    MusePostNormAddAndNextKernel<<<R, 256, 0, stream>>>(
        ws.o, dl.post_attn_norm, ws.residual, g.hidden, g.post_norm_eps, bf16_act,
        nullptr, 0, 0, dl.pre_ffn_norm, g.rms_norm_eps, /*next_centered=*/true, ws.h, exact);
    HIP_OK(hipGetLastError());

    LaunchLayerMlpGateUp(dl, ws.h, R, ws, stream, force_exact);
    MuseSiluMulKernel<<<(R * g.intermediate + 255) / 256, 256, 0, stream>>>(
        ws.mlp_g, ws.mlp_u, R * g.intermediate, bf16_act);
    LaunchMuseLinear<false>(dl.mlp_down, ws.mlp_g, R, ws.o, 0, ws.exl3_xh, ws.exl3_xh_cap_halves,
                            ws.exl3_partial, ws.exl3_partial_cap_floats, stream, force_exact,
                            ws.exl3_done, ws.exl3_done_cap);

    const int tap_slot = FindTapSlot(taps, l);
    const bool has_next_layer = (l + 1 < g.layers);
    const float* next_w = has_next_layer ? dw.layers[size_t(l + 1)].input_norm : dw.final_norm;
    MusePostNormAddAndNextKernel<<<R, 256, 0, stream>>>(
        ws.o, dl.post_ffn_norm, ws.residual, g.hidden, g.post_norm_eps, bf16_act,
        (tap_slot >= 0) ? taps.rows : nullptr, tap_slot, feat_w,
        next_w, g.rms_norm_eps, /*next_centered=*/has_next_layer, ws.h, exact);
    HIP_OK(hipGetLastError());
  }

  LaunchMuseLinear<false>(dw.lm_head, ws.h, R, ws.logits, ws.vocab_stride,
                          ws.exl3_xh, ws.exl3_xh_cap_halves, ws.exl3_partial, ws.exl3_partial_cap_floats,
                          stream, force_exact, ws.exl3_done, ws.exl3_done_cap);
  MuseLogitSoftcapKernel<<<dim3((g.vocab + 255) / 256, R), 256, 0, stream>>>(
      ws.logits, R, g.vocab, ws.vocab_stride, g.output_multiplier, g.final_logit_softcap);
  HIP_OK(hipGetLastError());
}

inline void EnqueueMuseForwardSlots(
    const MuseDeviceWeights& dw, std::span<const int> tokens,
    const std::vector<MuseDeviceState*>& slots, const std::vector<MuseVerifyStaging*>& stagings,
    int rows_per_slot, MuseDeviceWorkspace& ws, bool bf16_act, hipStream_t stream,
    MuseDFlashTapBuffer taps = {}, const std::vector<dflash::TreePaths>* trees = nullptr,
    bool force_exact = false, MuseForwardGraphs* graphs = nullptr, std::span<const int> offsets = {}) {
  const auto& g = dw.geom;
  const int B = int(slots.size());
  const int R = int(tokens.size());
  const bool packed = !offsets.empty();
  if (B <= 0 || B > kMaxSlotBatch ||
      (packed ? (rows_per_slot != 0 || trees || int(offsets.size()) != B + 1 || offsets.front() || offsets.back() != R)
              : (rows_per_slot <= 0 || R != B * rows_per_slot))) {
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
    meta.offset[b + 1] = packed ? offsets[b + 1] : (b + 1) * rows_per_slot;
    if (packed && (offsets[b + 1] <= offsets[b] || offsets[b + 1] > offsets[b] + kMaxSpecDrafts + 1)) {
      throw std::invalid_argument("muse_glimmer: invalid packed verify width");
    }
    const int rows = meta.offset[b + 1] - meta.offset[b];
    if (slots[size_t(b)]->pos + rows > slots[size_t(b)]->max_ctx) {
      throw std::out_of_range("muse_glimmer: slot context overflow");
    }
    if (staged) {
      auto* stg = stagings[size_t(b)];
      if (!stg || !(stg->geom == g) || stg->kv_format != fmt || rows > stg->max_rows) {
        throw std::invalid_argument("muse_glimmer: slot verify staging mismatch");
      }
    }
    meta.pos[b] = slots[size_t(b)]->pos;
    meta.swa_cap[b] = slots[size_t(b)]->swa_cap;
  }
  ws.pass_wait.Begin(false);

  const bool exact = force_exact || crucible::NumericsExact();

  UploadTargetTokens(ws, tokens, stream);
  const dflash::TreePaths* d_trees = nullptr;
  if (trees) {
    HIP_OK(hipMemcpyAsync(ws.tree_paths, trees->data(), size_t(B) * sizeof(dflash::TreePaths),
                          hipMemcpyHostToDevice, stream));
    d_trees = ws.tree_paths;
  }

  // Keep R < 192 inside graphs so EnsureExl3Fp16Tile never runs during graph capture.
  if (graphs && !exact && B <= kMaxGraphSlots && rows_per_slot <= kMaxGraphRowsPerSlot && R < 192) {
    graphs->host_meta = meta;
    HIP_OK(hipMemcpyAsync(ws.meta_dev, &graphs->host_meta, sizeof(SlotMeta8), hipMemcpyHostToDevice, stream));
    MuseForwardGraphKey key{};
    key.is_slots = true;
    key.n_slots = B;
    key.rows_per_slot = rows_per_slot;
    key.packed_rows = packed ? R : 0;
    key.logits_mode = int(ForwardLogitsMode::kAllRows);
    key.bf16_act = bf16_act;
    key.kv_elem_bytes = int(KvElementBytes(fmt));
    key.numerics_exact = exact;
    key.kv_splits = 0;
    key.has_stage = staged;
    key.has_tree = (trees != nullptr);
    key.weights = uintptr_t(&dw);
    key.ws_base = uintptr_t(ws.arena.base);
    key.ws_max_tokens = ws.max_tokens;
    key.ws_max_logit_rows = ws.max_logit_rows;
    key.taps_rows = uintptr_t(taps.rows);
    key.draft_num_taps = taps.geom ? taps.geom->num_taps : 0;
    if (taps.geom) {
      for (int i = 0; i < taps.geom->num_taps && i < kDFlashMaxTaps; ++i) {
        key.draft_tap_ids[size_t(i)] = taps.geom->target_layer_ids[size_t(i)];
      }
    }
    key.meta_dev = uintptr_t(ws.meta_dev);
    for (int b = 0; b < B; ++b) {
      key.slot_kv[size_t(b)] = uintptr_t(slots[size_t(b)]->kv_arena.base);
      key.slot_page_table[size_t(b)] = uintptr_t(slots[size_t(b)]->page_table);
      key.slot_stage[size_t(b)] = staged ? uintptr_t(stagings[size_t(b)]->swa_arena.base) : 0u;
      key.slot_max_ctx[size_t(b)] = slots[size_t(b)]->max_ctx;
      key.slot_swa_cap[size_t(b)] = slots[size_t(b)]->swa_cap;
      key.slot_stage_max_rows[size_t(b)] = staged ? stagings[size_t(b)]->max_rows : 0;
    }

    auto* entry = graphs->cache.Find(key);
    if (!entry) {
      HIP_OK(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));
      HipCaptureGuard guard{stream, true};
      EnqueueMuseForwardSlotsBody(dw, slots, stagings, meta, rows_per_slot, ws, bf16_act, stream,
                                  taps, d_trees, force_exact, ws.meta_dev);
      hipGraph_t graph = nullptr;
      guard.active = false;
      const hipError_t end_err = hipStreamEndCapture(stream, &graph);
      if (end_err != hipSuccess) {
        if (graph) HIP_OK_CLEANUP(hipGraphDestroy(graph));
        HIP_OK(end_err);
      }
      hipGraphExec_t exec = nullptr;
      const hipError_t inst_err = crucible::InstantiateGraph(&exec, graph);
      HIP_OK_CLEANUP(hipGraphDestroy(graph));
      HIP_OK(inst_err);
      entry = &graphs->InsertOnStream(key, exec, stream);
    }
    HIP_OK(hipGraphLaunch(entry->handle, stream));
  } else {
    EnqueueMuseForwardSlotsBody(dw, slots, stagings, meta, rows_per_slot, ws, bf16_act, stream,
                                taps, d_trees, force_exact, nullptr);
  }

  for (int b = 0; b < B; ++b) {
    if (staged) {
      stagings[size_t(b)]->source = slots[size_t(b)];
      stagings[size_t(b)]->pos = meta.pos[b];
      stagings[size_t(b)]->rows = meta.offset[b + 1] - meta.offset[b];
    } else {
      slots[size_t(b)]->pos += 1;
    }
  }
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
  const dim3 grid((kv + 255) / 256, g.layers);
  paths.Compact(last, [&](int dst, int src) {
    WithKvType(st.kv_format, [&]<class Kv>() {
      MuseCompactTreeKernel<Kv><<<grid, 256, 0, stream>>>(
          reinterpret_cast<Kv*>(stage.swa_k), reinterpret_cast<Kv*>(stage.swa_v),
          reinterpret_cast<Kv*>(st.full_k), reinterpret_cast<Kv*>(st.full_v),
          st.page_table, n_swa, kv, stage.max_rows, st.max_ctx, st.pos, dst, src);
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
  std::vector<int> out;
  HipStreamSyncGuard guard{stream};
  out.resize(static_cast<size_t>(n_rows));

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
  HIP_OK(hipMemcpyAsync(out.data(), ws.sample_out_ids, size_t(n_rows) * sizeof(int), hipMemcpyDeviceToHost, stream));
  HIP_OK(hipStreamSynchronize(stream));
  guard.Dismiss();
  return out;
}

// ---- DFlash 2 Drafter GPU Orchestrators (supports EXL3 mul1 + dense BF16, B = 1..8) -----------

inline void LaunchDFlashProj(const MuseLinearRef& lin, const float* x, int rows, float* y,
                             MuseDFlashDeviceWorkspace& ws, hipStream_t stream, bool force_exact = false) {
  LaunchMuseLinear<true>(lin, x, rows, y, lin.out_dim, ws.exl3_xh, ws.exl3_xh_cap_halves,
                         ws.exl3_partial, ws.exl3_partial_cap_floats, stream, force_exact,
                         ws.exl3_done, ws.exl3_done_cap);
}

inline void LaunchDFlashPair(const MuseLinearRef& a, const MuseLinearRef& b, const float* x, int rows,
                             float* ya, float* yb, MuseDFlashDeviceWorkspace& ws, hipStream_t stream,
                             bool force_exact = false) {
  if (a.IsExl3() && b.IsExl3()) {
    MuseExl3Batch batch;
    batch.Add(a, x, ya);
    batch.Add(b, x, yb);
    LaunchMuseExl3Batch<true>(batch, rows, ws.exl3_xh, ws.exl3_xh_cap_halves,
                              ws.exl3_partial, ws.exl3_partial_cap_floats, stream, force_exact,
                              ws.exl3_done, ws.exl3_done_cap);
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
    LaunchMuseExl3Batch<true>(batch, rows, ws.exl3_xh, ws.exl3_xh_cap_halves,
                              ws.exl3_partial, ws.exl3_partial_cap_floats, stream, force_exact,
                              ws.exl3_done, ws.exl3_done_cap);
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

inline void ProposeDFlashBatchBody(
    const MuseDFlashDeviceWeights& w, const MuseDeviceWeights& target, MuseDeviceWorkspace* target_ws,
    const std::vector<DFlashBatchSlotReq>& reqs, const MuseDFlashBatchMeta8& meta,
    MuseDFlashDeviceWorkspace& ws, hipStream_t stream, bool force_exact,
    const MuseDFlashBatchMeta8* meta_dev) {
  const auto& g = w.geom;
  const int B = int(reqs.size());
  const int Bk = g.block_size;
  const int P = g.Proposals();
  const int K = g.selector_top_k;
  const int total_bk = B * Bk;
  const int total_p = B * P;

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
        ws.q, ws.kb, L.q_norm, L.k_norm, g.q_heads, g.kv_heads, g.head_dim, g.rms_norm_eps, g.rope_theta,
        Bk, meta, meta_dev);

    MuseDFlashBatchRings8 rings{};
    for (int b = 0; b < B; ++b) {
      rings.k[b] = reqs[size_t(b)].state->KRing(l);
      rings.v[b] = reqs[size_t(b)].state->VRing(l);
    }
    if (g.head_dim == 128 && g.q_heads % 4 == 0 && g.GqaRatio() % 4 == 0) {
      MuseDFlashBlockAttnGqa4Kernel<<<dim3(g.q_heads / 4, B * ((Bk + 3) / 4)), 512, 0, stream>>>(
          ws.q, rings, ws.kb, ws.vb, g.q_heads, g.kv_heads, Bk, g.sliding_window, meta, ws.att, meta_dev);
    } else {
      MuseDFlashBlockAttnKernel<<<dim3(g.q_heads, total_bk), 32, 0, stream>>>(
          ws.q, rings, ws.kb, ws.vb, g.q_heads, g.kv_heads, g.head_dim, Bk, g.sliding_window,
          meta, ws.att, meta_dev);
    }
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

  const int stride = target.lm_head.out_dim;
  LaunchMuseLinear<false>(target.lm_head, ws.hid, total_p, ws.logits, stride,
                          target_ws->exl3_xh, target_ws->exl3_xh_cap_halves,
                          target_ws->exl3_partial, target_ws->exl3_partial_cap_floats, stream, force_exact,
                          target_ws->exl3_done, target_ws->exl3_done_cap);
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
      /*cap=*/0.0f, meta, ws.lattice, meta_dev);
  // Unary logits are dead after lattice construction. Reuse that scratch for selected probabilities.
  MuseDFlashWalkKernel<<<B, 32, 0, stream>>>(
      ws.lattice, ws.cand, P, K, meta, ws.path, ws.out_tokens, ws.qrows, ws.unary, meta_dev);
  HIP_OK(hipGetLastError());
}

inline std::vector<std::vector<int>> ProposeDFlashBatchGpu(
    const MuseDFlashDeviceWeights& w, const MuseDeviceWeights& target, MuseDeviceWorkspace* target_ws,
    const std::vector<DFlashBatchSlotReq>& reqs, MuseDFlashDeviceWorkspace& ws, hipStream_t stream,
    std::vector<std::vector<int>>* out_cand_ids = nullptr,
    std::vector<std::vector<float>>* out_q_rows = nullptr,
    bool force_exact = false, MuseDFlashGraphs* graphs = nullptr, std::vector<float>* confidence = nullptr) {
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
  if (target.lm_head.out_dim > ws.logits_stride_cap) {
    throw std::invalid_argument("muse_glimmer dflash: lm_head stride exceeds workspace");
  }

  MuseDFlashBatchMeta8 meta{};
  meta.confidence = confidence != nullptr;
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

  const bool exact = force_exact || crucible::NumericsExact();
  HIP_OK(hipMemcpyAsync(ws.tokens, ws.host_tokens.data(), size_t(total_bk) * sizeof(int),
                        hipMemcpyHostToDevice, stream));

  if (graphs && !exact && B <= kMaxGraphSlots) {
    graphs->host_meta = meta;
    HIP_OK(hipMemcpyAsync(ws.meta_dev, &graphs->host_meta, sizeof(MuseDFlashBatchMeta8),
                          hipMemcpyHostToDevice, stream));
    MuseDFlashGraphKey key{};
    key.batch = B;
    key.block_size = Bk;
    key.numerics_exact = exact;
    key.draft_weights = uintptr_t(&w);
    key.target_weights = uintptr_t(&target);
    key.draft_ws_base = uintptr_t(ws.arena.base);
    key.target_ws_base = uintptr_t(target_ws->arena.base);
    key.meta_dev = uintptr_t(ws.meta_dev);
    for (int b = 0; b < B; ++b) {
      key.ring_arena[size_t(b)] = uintptr_t(reqs[size_t(b)].state->arena.base);
    }

    auto* entry = graphs->cache.Find(key);
    if (!entry) {
      HIP_OK(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));
      HipCaptureGuard guard{stream, true};
      ProposeDFlashBatchBody(w, target, target_ws, reqs, meta, ws, stream, force_exact, ws.meta_dev);
      hipGraph_t graph = nullptr;
      guard.active = false;
      const hipError_t end_err = hipStreamEndCapture(stream, &graph);
      if (end_err != hipSuccess) {
        if (graph) HIP_OK_CLEANUP(hipGraphDestroy(graph));
        HIP_OK(end_err);
      }
      hipGraphExec_t exec = nullptr;
      const hipError_t inst_err = crucible::InstantiateGraph(&exec, graph);
      HIP_OK_CLEANUP(hipGraphDestroy(graph));
      HIP_OK(inst_err);
      entry = &graphs->InsertOnStream(key, exec, stream);
    }
    HIP_OK(hipGraphLaunch(entry->handle, stream));
  } else {
    ProposeDFlashBatchBody(w, target, target_ws, reqs, meta, ws, stream, force_exact, nullptr);
  }

  std::vector<int> flat_toks(static_cast<size_t>(total_p));
  HIP_OK(hipMemcpyAsync(flat_toks.data(), ws.out_tokens, flat_toks.size() * sizeof(int), hipMemcpyDeviceToHost, stream));
  if (confidence) {
    confidence->resize(total_p);
    HIP_OK(hipMemcpyAsync(confidence->data(), ws.unary, total_p * sizeof(float), hipMemcpyDeviceToHost, stream));
  }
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
    const DFlashProposeOptions& opt, hipStream_t stream, bool force_exact = false,
    MuseDFlashGraphs* graphs = nullptr) {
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
                                   opt.cand_ids ? &cands : nullptr, opt.q_rows ? &qrows : nullptr,
                                   force_exact, graphs);
  if (opt.cand_ids) *opt.cand_ids = std::move(cands[0]);
  if (opt.q_rows) *opt.q_rows = std::move(qrows[0]);
  return std::move(res[0]);
}

// ---- Image encoder ---------------------------------------------------------------------------

__global__ void __launch_bounds__(256) VisionPatchKernel(const uint8_t* rgb, const VisionPatch* order,
                                                          int cols, float* patches) {
  constexpr int p = VisionGeometry::patch, plane = VisionGeometry::patch_dim / 2;
  const int row = int(blockIdx.x), r = order[row].raster;
  const int start = (r / cols * cols * p + r % cols) * p;
  for (int i = int(threadIdx.x); i < plane; i += 256) {
    const int px = start + (i / p % p) * cols * p + i % p;
    const float value = (float(rgb[3 * px + i / (p * p)]) * (1.0f / 255.0f) - 0.5f) * 2.0f;
    patches[row * plane * 2 + i] = value;
    patches[row * plane * 2 + plane + i] = value;
  }
}

__global__ void __launch_bounds__(256) VisionPositionKernel(float* x, const float* table, int d,
                                                             const VisionPatch* order) {
  const auto& p = order[blockIdx.x];
  for (int j = int(threadIdx.x); j < d; j += 256) {
    float pos = 0;
#pragma unroll
    for (int t = 0; t < 4; ++t) pos = fmaf(p.weight[t], table[p.position[t] * d + j], pos);
    x[blockIdx.x * d + j] += pos;
  }
}

__global__ void __launch_bounds__(256) VisionQkvKernel(float* q, float* k, float* v, const float* qb,
    const float* kb, const float* vb, const VisionPatch* order, int cols, int d, int dim) {
  const int row = int(blockIdx.x), half = dim / 2;
  const int raster = order[row].raster;
  for (int j = int(threadIdx.x); j < d / 2; j += 256) {
    const int i = j % half, col = j / half * dim + i, a = row * d + col, b = a + half;
    const int pos = 1 + (i < dim / 4 ? raster % cols : raster / cols);
    const float angle = float(pos) / powf(VisionGeometry::theta, float(i % (dim / 4)) / (dim / 4));
    float c, s;
    sincosf(angle, &s, &c);
    const float qa = q[a] + qb[col], qz = q[b] + qb[col + half];
    const float ka = k[a] + kb[col], kz = k[b] + kb[col + half];
    q[a] = qa * c - qz * s;
    q[b] = qz * c + qa * s;
    k[a] = ka * c - kz * s;
    k[b] = kz * c + ka * s;
    v[a] += vb[col];
    v[b] += vb[col + half];
  }
}

// One wave owns a query and a head. Online softmax avoids a quadratic score allocation.
template<int Parts>
__global__ void __launch_bounds__(128) VisionAttentionKernel(const float* q, const float* k, const float* values,
    const VisionPatch* order, int patches, int heads, bool full, float* output) {
  constexpr int dim = Parts * 32;
  const int wave = int(blockIdx.x) * 4 + int(threadIdx.x) / 32, lane = int(threadIdx.x) & 31;
  const int row = wave / heads, col = wave % heads * dim + lane;
  if (row >= patches) return;
  const int first = full ? 0 : order[row].begin, last = full ? patches : order[row].end;
  const float scale = rsqrtf(float(dim));
  float query[Parts], acc[Parts] = {};
#pragma unroll
  for (int t = 0; t < Parts; ++t) query[t] = q[wave * dim + t * 32 + lane];
  float peak = -INFINITY, sum = 0;
  for (int j = first; j < last; ++j) {
    const int base = j * heads * dim + col;
    float dot = 0;
#pragma unroll
    for (int t = 0; t < Parts; ++t) dot = fmaf(query[t], k[base + t * 32], dot);
    const float score = MuseWaveSum(dot) * scale;
    const float next = fmaxf(peak, score);
    const float keep = __expf(peak - next), weight = __expf(score - next);
    peak = next;
    sum = fmaf(sum, keep, weight);
#pragma unroll
    for (int t = 0; t < Parts; ++t) acc[t] = fmaf(values[base + t * 32], weight, keep * acc[t]);
  }
#pragma unroll
  for (int t = 0; t < Parts; ++t) output[wave * dim + t * 32 + lane] = acc[t] / sum;
}

__global__ void __launch_bounds__(256) VisionEpilogueKernel(float* x, const float* bias, int d, int n, float* residual) {
  const int i = int(blockIdx.x) * 256 + int(threadIdx.x);
  if (i >= n) return;
  const float val = x[i] + (bias ? bias[i % d] : 0.0f);
  if (residual) residual[i] += val;
  else x[i] = val * (0.5f * (1.0f + erff(val * 0.7071067811865475f)));
}

__global__ void __launch_bounds__(256) VisionShuffleKernel(const float* x, const VisionPatch* order,
                                                            int cols, int d, float* y) {
  const int i = int(blockIdx.x), raster = order[i].raster;
  const int row = raster / cols, c = raster % cols;
  const int token = row / 2 * (cols / 2) + c / 2;
  const int start = token * 4 * d + (row % 2) * 2 + c % 2;
  for (int j = int(threadIdx.x); j < d; j += 256) y[start + j * 4] = x[i * d + j];
}

// Fuse the vision MLP when the target has room for the up input and either weight matrix.
// The down panel fits in the MLP buffer: rounding 192 or more rows to 128 needs less than twice the rows.
inline void LaunchVisionGeluPanel(const MuseLinearRef& up, const float* x, int rows, const float* bias,
                                  const __half* down_scale, __half* scratch, uint16_t* tile,
                                  uint16_t* panel, hipStream_t stream) {
  MusePanelInScales4 scales{};
  scales.count = 1;
  scales.in_scales[0] = up.suh;
  MusePackPanelBatchKernel<<<dim3(up.in_dim / 128, MusePanelRows(rows) / 16), 256, 0, stream>>>(
      x, scales, reinterpret_cast<crucible::U32x4*>(scratch), up.in_dim, rows);
  HIP_OK(hipGetLastError());
  LaunchMuseExpand(up.tiles, up.k, up.front_s, up.in_dim, up.out_dim, tile, stream);
  const int blocks = ((rows + 255) / 256) * (up.out_dim / 128);
  VisionGeluPanelKernel<<<blocks, 256, 0, stream>>>(reinterpret_cast<const uint16_t*>(scratch), tile, up.svh,
      panel, up.out_dim, up.in_dim, rows, bias, down_scale);
  HIP_OK(hipGetLastError());
}

inline bool TryVisionMlpPanel(const GpuVisionWeights::Layer& l, VisionWorkspace& buf, MuseDeviceWorkspace& ws,
                              int rows, bool exact, hipStream_t stream) {
  if (exact || rows < 192 || crucible::NumericsExact()) return false;
  auto fits = [&](const MuseLinearRef& p) {
    return p.IsExl3() && IsMuseFrontExl3K(p.k) && p.front_s > 0 &&
           size_t(p.in_dim) * p.out_dim * sizeof(uint16_t) <= ws.exl3_fp16_arena.capacity;
  };
  const auto& down = l.down;
  if (!fits(l.up) || !fits(down) || size_t(MusePanelRows(rows)) * l.up.in_dim > ws.exl3_xh_cap_halves) {
    return false;
  }
  auto* tile = reinterpret_cast<uint16_t*>(ws.exl3_fp16_arena.base);
  auto* panel = reinterpret_cast<uint16_t*>(buf.tmp);
  LaunchVisionGeluPanel(l.up, buf.norm, rows, l.ub, down.suh, ws.exl3_xh, tile, panel, stream);
  LaunchMuseExpandTileProduct(down.tiles, down.svh, down.k, down.front_s, down.in_dim, down.out_dim,
                              down.out_dim, rows, panel, tile, buf.norm, stream);
  return true;
}

inline std::vector<float> EncodeVisionGpu(const VisionDeviceWeights& device, VisionWorkspace& buf,
    MuseDeviceWorkspace& ws, int height, int width, std::span<const uint8_t> rgb, hipStream_t stream,
    bool exact = false) {
  const auto& w = device.tower;
  const auto& v = w.geom;
  const VisionGrid grid(height, width);
  const int n = grid.patches, d = v.hidden, rows = grid.tokens;
  if (v != buf.geom || n > buf.patches || rgb.size() != grid.Bytes()) {
    throw std::invalid_argument("muse_glimmer: invalid image or vision workspace");
  }
  const auto order = VisionWindows(grid, v);
  std::vector<float> result(size_t(rows) * v.text);
  HIP_OK(hipMemcpyAsync(buf.rgb, rgb.data(), rgb.size(), hipMemcpyHostToDevice, stream));
  HIP_OK(hipMemcpyAsync(buf.order, order.data(), order.size() * sizeof(VisionPatch), hipMemcpyHostToDevice, stream));
  auto linear = [&](const MuseLinearRef& lin, const float* x, int count, float* y) {
    // Reuse the target's reserved tile only when it fits. Never resize an arena used by a captured graph.
    auto* tile = size_t(lin.in_dim) * lin.out_dim * sizeof(uint16_t) <= ws.exl3_fp16_arena.capacity
                     ? reinterpret_cast<uint16_t*>(ws.exl3_fp16_arena.base) : nullptr;
    LaunchMuseLinear(lin, x, count, y, 0, ws.exl3_xh, ws.exl3_xh_cap_halves, ws.exl3_partial,
                     ws.exl3_partial_cap_floats, stream, exact, ws.exl3_done, ws.exl3_done_cap, tile);
  };
  auto norm = [&](const GpuVisionWeights::Norm& ln, float* y) {
    VisionNormKernel<<<n, 256, 0, stream>>>(buf.x, ln.weight, ln.bias, d, y);
    HIP_OK(hipGetLastError());
  };
  auto finish = [&](float* x, const float* bias, int count, int cols, float* residual = nullptr) {
    const int elems = count * cols;
    VisionEpilogueKernel<<<(elems + 255) / 256, 256, 0, stream>>>(x, bias, cols, elems, residual);
    HIP_OK(hipGetLastError());
  };
  auto residual_norm = [&](const float* delta, const float* delta_bias, const GpuVisionWeights::Norm& ln, float* y) {
    VisionResidualNormKernel<<<n, 256, 0, stream>>>(delta, delta_bias, buf.x, ln.weight, ln.bias, d, y);
    HIP_OK(hipGetLastError());
  };
  VisionPatchKernel<<<n, 256, 0, stream>>>(buf.rgb, buf.order, grid.cols, buf.tmp);
  HIP_OK(hipGetLastError());
  if (w.patch.dense_w && d % 32 == 0) {
    VisionPatchLinearKernel<<<dim3(d / 32, (n + 7) / 8), 256, 0, stream>>>(buf.tmp, w.patch.dense_w, n, d, buf.x);
    HIP_OK(hipGetLastError());
  } else {
    linear(w.patch, buf.tmp, n, buf.x);
  }
  VisionPositionKernel<<<n, 256, 0, stream>>>(buf.x, w.positions, d, buf.order);
  HIP_OK(hipGetLastError());
  norm(w.pre, buf.x);
  if (v.layers > 0) norm(w.layers[0].norm1, buf.norm);
  float* q = buf.tmp;
  float* k = q + n * d;
  float* values = k + n * d;
  for (int i = 0; i < v.layers; ++i) {
    const auto& l = w.layers[i];
    linear(l.q, buf.norm, n, q);
    linear(l.k, buf.norm, n, k);
    linear(l.v, buf.norm, n, values);
    VisionQkvKernel<<<n, 256, 0, stream>>>(q, k, values, l.qb, l.kb, l.vb, buf.order, grid.cols, d, v.HeadDim());
    HIP_OK(hipGetLastError());
    if (v.HeadDim() == vision::kDim) {
      // QKV stay live until attention finishes. Reuse the unused tail of the MLP buffer for packed KV.
      const size_t used = size_t(3) * n * d;
      vision::LaunchAttention(q, k, values, buf.order, n, v.q_heads, v.Full(i), buf.tmp + used,
                              buf.tmp_bytes - used * sizeof(float), buf.norm, exact, stream);
    } else {
      VisionAttentionKernel<1><<<(n * v.q_heads + 3) / 4, 128, 0, stream>>>(
          q, k, values, buf.order, n, v.q_heads, v.Full(i), buf.norm);
      HIP_OK(hipGetLastError());
    }
    linear(l.output, buf.norm, n, buf.tmp);
    residual_norm(buf.tmp, l.ob, l.norm2, buf.norm);
    if (!TryVisionMlpPanel(l, buf, ws, n, exact, stream)) {
      linear(l.up, buf.norm, n, buf.tmp);
      finish(buf.tmp, l.ub, n, v.intermediate);
      linear(l.down, buf.tmp, n, buf.norm);
    }
    const auto& next_ln = (i + 1 < v.layers) ? w.layers[i + 1].norm1 : w.post;
    residual_norm(buf.norm, l.db, next_ln, buf.norm);
  }
  if (v.layers == 0) norm(w.post, buf.norm);
  VisionShuffleKernel<<<n, 256, 0, stream>>>(buf.norm, buf.order, grid.cols, d, buf.tmp);
  HIP_OK(hipGetLastError());
  linear(w.fc1, buf.tmp, rows, buf.x);
  finish(buf.x, nullptr, rows, v.projector);
  linear(w.fc2, buf.x, rows, buf.tmp);
  finish(buf.tmp, nullptr, rows, v.projector);
  linear(w.projection, buf.tmp, rows, buf.x);
  VisionNormKernel<<<rows, 256, 0, stream>>>(buf.x, nullptr, nullptr, v.text, buf.x);
  HIP_OK(hipGetLastError());
  HIP_OK(hipMemcpyAsync(result.data(), buf.x, result.size() * sizeof(float), hipMemcpyDeviceToHost, stream));
  HIP_OK(hipStreamSynchronize(stream));
  if (std::ranges::any_of(result, [](float x) { return !std::isfinite(x); })) {
    throw std::runtime_error("muse_glimmer: nonfinite image embeddings");
  }
  return result;
}

}  // namespace crucible::muse_glimmer
