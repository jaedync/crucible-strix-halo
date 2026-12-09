// Full GPU forward orchestrator for GLM-5.3-Flash (glm5_next):
//   - BF16 token embedding + validated multimodal vision embedding splice (image_slot_map)
//   - 4-stream mHC expansion/collapse across hybrid 34 BF16-KDA + 11 NoPE FP8-MLA / BF16-DSA layers
//   - Lockstep incremental kpool=4 DSA compression (O(1) per decode token, zero causal leak)
//   - 3 dense MLP + 42 sparse MoE (sigmoid noaux_tc + ungated shared expert + clamped SwiGLU)
//   - 1-layer MTP speculative draft proposal + committed-token Layer-45 KV/indexer warming (layers.45.*)
//   - Standalone glm5_next_vision encoder (split EXL3 q/k/v_proj or dense qkv fallback)
#pragma once

#include "cpu_ref.h"
#include "gpu_exl3_kernels.h"
#include "gpu_kda_kernels.h"
#include "gpu_mhc_kernels.h"
#include "gpu_mla_dsa_kernels.h"
#include "gpu_moe_kernels.h"
#include "gpu_state.h"
#include "gpu_vision_kernels.h"
#include "gpu_weights.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace crucible::glm5next {

// ---------------------------------------------------------------------------
// Auxiliary Wave32 runtime kernels (all SCRATCH=0)
// ---------------------------------------------------------------------------

// BF16 token embedding lookup + validated multimodal image-slot splice + mHC stream broadcast [T, m, H].
// Grid: T blocks, Block: 256 threads.
__global__ void __launch_bounds__(256) Glm5NextEmbedBroadcastKernel(
    const uint16_t* __restrict__ embed_bf16_vxh, const int* __restrict__ tokens_t,
    const float* __restrict__ image_embeds_ixh, const int* __restrict__ image_slot_of_tok_t,
    int T, int vocab_size, int m, int hidden, float* __restrict__ out_streams_txmxd) {
  const int t = static_cast<int>(blockIdx.x);
  if (t >= T || m <= 0 || hidden <= 0) return;
  const int img_slot = image_slot_of_tok_t ? image_slot_of_tok_t[t] : -1;
  const float* img_src = (img_slot >= 0 && image_embeds_ixh)
                             ? (image_embeds_ixh + static_cast<size_t>(img_slot) * static_cast<size_t>(hidden))
                             : nullptr;
  int tok = tokens_t[t];
  if (tok < 0 || tok >= vocab_size) tok = 0;
  const uint16_t* tok_src = embed_bf16_vxh + static_cast<size_t>(tok) * static_cast<size_t>(hidden);

  float* dst_t = out_streams_txmxd + static_cast<size_t>(t) * static_cast<size_t>(m) * static_cast<size_t>(hidden);
  for (int i = static_cast<int>(threadIdx.x); i < hidden; i += 256) {
    const float v = img_src ? img_src[i] : __uint_as_float(static_cast<uint32_t>(tok_src[i]) << 16);
    for (int s = 0; s < m; ++s) {
      dst_t[static_cast<size_t>(s) * static_cast<size_t>(hidden) + static_cast<size_t>(i)] = v;
    }
  }
}

// L2-normalizes Q and K heads [T, n_heads, head_dim] in-place after KDA conv1d+SiLU, and applies sigmoid to beta.
// Grid: (T * n_heads) blocks, Block: 128 threads.
__global__ void __launch_bounds__(128) Glm5NextKdaL2NormBetaKernel(
    const float* __restrict__ qkv_conv_tx3kw, const float* __restrict__ beta_raw_txh,
    int T, int n_heads, int head_dim, float eps,
    float* __restrict__ out_q_txhxd, float* __restrict__ out_k_txhxd,
    float* __restrict__ out_v_txhxd, float* __restrict__ out_beta_txh) {
  const int blk = static_cast<int>(blockIdx.x);
  const int t = blk / n_heads;
  const int h = blk % n_heads;
  if (t >= T || head_dim <= 0) return;

  const size_t kw = static_cast<size_t>(n_heads) * static_cast<size_t>(head_dim);
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const float* base = qkv_conv_tx3kw + static_cast<size_t>(t) * (3u * kw);
  const float* sq = base + static_cast<size_t>(h) * static_cast<size_t>(head_dim);
  const float* sk = base + kw + static_cast<size_t>(h) * static_cast<size_t>(head_dim);
  const float* sv = base + 2u * kw + static_cast<size_t>(h) * static_cast<size_t>(head_dim);

  __shared__ double s_rq[4];
  __shared__ double s_rk[4];
  double acc_q = 0.0;
  double acc_k = 0.0;
  for (int d = tid; d < head_dim; d += 128) {
    const double qv = static_cast<double>(sq[d]);
    const double kv = static_cast<double>(sk[d]);
    acc_q += qv * qv;
    acc_k += kv * kv;
  }
  for (int off = 16; off > 0; off >>= 1) {
    acc_q += __shfl_xor(acc_q, off, 32);
    acc_k += __shfl_xor(acc_k, off, 32);
  }
  if (lane == 0) {
    s_rq[warp] = acc_q;
    s_rk[warp] = acc_k;
  }
  __syncthreads();
  if (tid == 0) {
    const double tq = s_rq[0] + s_rq[1] + s_rq[2] + s_rq[3];
    const double tk = s_rk[0] + s_rk[1] + s_rk[2] + s_rk[3];
    s_rq[0] = 1.0 / sqrt(tq + static_cast<double>(eps));
    s_rk[0] = 1.0 / sqrt(tk + static_cast<double>(eps));
    const size_t bh = static_cast<size_t>(t) * static_cast<size_t>(n_heads) + static_cast<size_t>(h);
    out_beta_txh[bh] = 1.0f / (1.0f + expf(-beta_raw_txh[bh]));
  }
  __syncthreads();
  const double iq = s_rq[0];
  const double ik = s_rk[0];
  const size_t dst = (static_cast<size_t>(t) * static_cast<size_t>(n_heads) + static_cast<size_t>(h)) *
                     static_cast<size_t>(head_dim);
  for (int d = tid; d < head_dim; d += 128) {
    out_q_txhxd[dst + d] = static_cast<float>(static_cast<double>(sq[d]) * iq);
    out_k_txhxd[dst + d] = static_cast<float>(static_cast<double>(sk[d]) * ik);
    out_v_txhxd[dst + d] = sv[d];
  }
}

// KDA output norm (per-head RMSNorm) + SiLU output gate g:
//   out[t, h, d] = RMSNorm_d(attn_out[t, h], o_norm) * silu(g[t, h, d]).
// Grid: (T * n_heads) blocks, Block: 128 threads.
__global__ void __launch_bounds__(128) Glm5NextKdaGateNormKernel(
    float* __restrict__ attn_txhxd, const float* __restrict__ g_txhxd, const float* __restrict__ o_norm,
    int T, int n_heads, int head_dim, int o_norm_per_head, float eps) {
  const int blk = static_cast<int>(blockIdx.x);
  const int t = blk / n_heads;
  const int h = blk % n_heads;
  if (t >= T || head_dim <= 0) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const size_t off = (static_cast<size_t>(t) * static_cast<size_t>(n_heads) + static_cast<size_t>(h)) *
                     static_cast<size_t>(head_dim);
  float* row = attn_txhxd + off;
  const float* grow = g_txhxd + off;

  __shared__ double s_red[4];
  double sq = 0.0;
  for (int d = tid; d < head_dim; d += 128) {
    const double v = static_cast<double>(row[d]);
    sq += v * v;
  }
  for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor(sq, o, 32);
  if (lane == 0) s_red[warp] = sq;
  __syncthreads();
  if (tid == 0) {
    const double tot = s_red[0] + s_red[1] + s_red[2] + s_red[3];
    s_red[0] = 1.0 / sqrt(tot / static_cast<double>(head_dim) + static_cast<double>(eps));
  }
  __syncthreads();
  const double inv = s_red[0];
  for (int d = tid; d < head_dim; d += 128) {
    const float w = o_norm ? (o_norm_per_head ? o_norm[d] : o_norm[static_cast<size_t>(h) * head_dim + d]) : 1.0f;
    const float gv = grow[d];
    const float sig = gv / (1.0f + expf(-gv));
    row[d] = static_cast<float>(static_cast<double>(row[d]) * inv * static_cast<double>(w)) * sig;
  }
}

// Concatenates split vision Q, K, V [N, H] buffers into fused [N, 3*H].
// Grid: N blocks, Block: 256 threads.
__global__ void __launch_bounds__(256) Glm5NextVisionConcatQkvKernel(
    const float* __restrict__ q_nxh, const float* __restrict__ k_nxh, const float* __restrict__ v_nxh,
    int N, int H, float* __restrict__ out_nx3h) {
  const int t = static_cast<int>(blockIdx.x);
  if (t >= N || H <= 0) return;
  const size_t src_off = static_cast<size_t>(t) * static_cast<size_t>(H);
  float* dst = out_nx3h + static_cast<size_t>(t) * (3u * static_cast<size_t>(H));
  for (int i = static_cast<int>(threadIdx.x); i < H; i += 256) {
    dst[i] = q_nxh[src_off + i];
    dst[static_cast<size_t>(H) + i] = k_nxh[src_off + i];
    dst[2u * static_cast<size_t>(H) + i] = v_nxh[src_off + i];
  }
}

// ---------------------------------------------------------------------------
// Orchestrator helpers (text trunk + MLA/DSA + MoE + MTP + Vision)
// ---------------------------------------------------------------------------

namespace detail {

// Stream-safe H2D copy for short-lived host stack buffers (eliminates dangling stack pointers on async streams).
template <class T>
inline void CopyHostToDeviceSync(T* dst, const T* src, size_t count, hipStream_t stream) {
  if (count == 0) return;
  HIP_OK(hipMemcpyAsync(dst, src, count * sizeof(T), hipMemcpyHostToDevice, stream));
  HIP_OK(hipStreamSynchronize(stream));
}

inline void RunMoeSublayerGpu(const Glm5NextGeometry& g, const Glm5NextDeviceMoeWeights& moe, const float* d_in_txh,
                              int T, float* d_out_txh, Glm5NextDeviceWorkspace& ws, hipStream_t stream) {
  const int H = g.hidden_size;
  const int I = g.moe_intermediate_size;
  const int E = g.n_routed_experts;
  const int K = g.num_experts_per_tok;

  hipLaunchKernelGGL(Glm5NextLinearBiasKernel, dim3(static_cast<unsigned>((E + 7) / 8), static_cast<unsigned>(T)),
                     dim3(256), 0, stream, moe.router_w, nullptr, d_in_txh, T, E, H, ws.router_logits);
  hipLaunchKernelGGL(Glm5NextMoeRouterNoAuxTcKernel, dim3(static_cast<unsigned>(T)), dim3(256), 0, stream,
                     ws.router_logits, moe.correction_bias, T, E, K, g.n_group, g.topk_group,
                     g.norm_topk_prob ? 1 : 0, g.routed_scaling_factor, ws.topk_ids, ws.topk_weights);
  HIP_OK(hipGetLastError());

  std::vector<int> h_ids(static_cast<size_t>(T) * static_cast<size_t>(K));
  HIP_OK(hipMemcpyAsync(h_ids.data(), ws.topk_ids, h_ids.size() * sizeof(int), hipMemcpyDeviceToHost, stream));
  HIP_OK(hipStreamSynchronize(stream));

  for (int t = 0; t < T; ++t) {
    const float* xt = d_in_txh + static_cast<size_t>(t) * static_cast<size_t>(H);
    for (int k = 0; k < K; ++k) {
      const int e = h_ids[static_cast<size_t>(t) * static_cast<size_t>(K) + static_cast<size_t>(k)];
      const auto& ex = moe.experts[static_cast<size_t>(e)];
      LaunchGlm5NextLinear(ex.gate, xt, 1, I, ws.mlp_g, ws.exl3, stream);
      LaunchGlm5NextLinear(ex.up, xt, 1, I, ws.mlp_u, ws.exl3, stream);
      hipLaunchKernelGGL(Glm5NextClampedSwiGluKernel, dim3(static_cast<unsigned>((I + 255) / 256)), dim3(256), 0, stream,
                         ws.mlp_g, ws.mlp_u, static_cast<size_t>(I), g.swiglu_limit, ws.mlp_mid);
      float* dst = ws.moe_routed_out +
                   (static_cast<size_t>(t) * static_cast<size_t>(K) + static_cast<size_t>(k)) * static_cast<size_t>(H);
      LaunchGlm5NextLinear(ex.down, ws.mlp_mid, 1, H, dst, ws.exl3, stream);
    }
  }

  const float* shared_ptr = nullptr;
  if (moe.has_shared) {
    const int sw = g.n_shared_experts * I;
    LaunchGlm5NextLinear(moe.shared.gate, d_in_txh, T, sw, ws.mlp_g, ws.exl3, stream);
    LaunchGlm5NextLinear(moe.shared.up, d_in_txh, T, sw, ws.mlp_u, ws.exl3, stream);
    const size_t total_sw = static_cast<size_t>(T) * static_cast<size_t>(sw);
    hipLaunchKernelGGL(Glm5NextClampedSwiGluKernel, dim3(static_cast<unsigned>((total_sw + 255u) / 256u)), dim3(256), 0,
                       stream, ws.mlp_g, ws.mlp_u, total_sw, g.swiglu_limit, ws.mlp_mid);
    LaunchGlm5NextLinear(moe.shared.down, ws.mlp_mid, T, H, ws.moe_shared_out, ws.exl3, stream);
    shared_ptr = ws.moe_shared_out;
  }

  hipLaunchKernelGGL(Glm5NextMoeCombineKernel, dim3(static_cast<unsigned>(T)), dim3(256), 0, stream,
                     ws.moe_routed_out, ws.topk_weights, shared_ptr, T, K, H, d_out_txh);
  HIP_OK(hipGetLastError());
}

// Runs NoPE MLA + lockstep incremental BF16 kpool=4 DSA Lightning Indexer (zero causal leak, O(1) decode update).
// When shared_idx_slot != nullptr (MTP with index_share_for_mtp_iteration=true), reads compressed kpool from the
// shared trunk MLA layer without mutating it.
inline void RunMlaDsaSublayerGpu(const Glm5NextGeometry& g, const Glm5NextDeviceMlaWeights& mla,
                                 Glm5NextMlaSlotState& slot, const Glm5NextMlaSlotState* shared_idx_slot, int pos0,
                                 const float* d_in_txh, int T, float* d_out_txh, Glm5NextDeviceWorkspace& ws,
                                 hipStream_t stream) {
  const int H = g.hidden_size;
  const int R = g.kv_lora_rank;
  const int Qr = g.q_lora_rank;
  const int nh = g.num_attention_heads;
  const int Dq = g.qk_nope_head_dim;
  const int Dv = g.v_head_dim;
  const int idx_h = g.index_n_heads;
  const int idx_d = g.index_head_dim;
  const int kpool = g.index_kpool;

  // 1. Q LoRA + RMSNorm + Q_b, KV LoRA + RMSNorm -> FP8 E4M3FN latent KV append at [pos0..pos0+T-1].
  LaunchGlm5NextLinear(mla.q_a_proj, d_in_txh, T, Qr, ws.mla_q_lora, ws.exl3, stream);
  hipLaunchKernelGGL(Glm5NextRmsNormKernel, dim3(static_cast<unsigned>(T)), dim3(256), 0, stream,
                     ws.mla_q_lora, mla.q_a_norm, T, Qr, g.rms_norm_eps, ws.mla_q_lora);
  LaunchGlm5NextLinear(mla.q_b_proj, ws.mla_q_lora, T, g.MlaQWidth(), ws.mla_q, ws.exl3, stream);

  LaunchGlm5NextLinear(mla.kv_a_proj, d_in_txh, T, R, ws.mla_c_kv, ws.exl3, stream);
  hipLaunchKernelGGL(Glm5NextRmsNormKernel, dim3(static_cast<unsigned>(T)), dim3(256), 0, stream,
                     ws.mla_c_kv, mla.kv_a_norm, T, R, g.rms_norm_eps, ws.mla_c_kv);
  hipLaunchKernelGGL(Glm5NextFp8LatentQuantKernel, dim3(static_cast<unsigned>(T)), dim3(256), 0, stream,
                     ws.mla_c_kv, T, R, slot.latent_kv_fp8 + static_cast<size_t>(pos0) * static_cast<size_t>(R),
                     slot.latent_kv_scale + pos0);

  // 2. DSA Lightning Indexer query & key projections + interleaved RoPE.
  LaunchGlm5NextLinear(mla.idx_wq_b, ws.mla_q_lora, T, g.IndexerQWidth(), ws.dsa_q_idx, ws.exl3, stream);
  hipLaunchKernelGGL(Glm5NextLinearBiasKernel, dim3(static_cast<unsigned>((idx_h + 7) / 8), static_cast<unsigned>(T)),
                     dim3(256), 0, stream, mla.idx_weights_proj, nullptr, d_in_txh, T, idx_h, H, ws.dsa_weights);

  if (!shared_idx_slot) {
    hipLaunchKernelGGL(Glm5NextLinearBiasKernel, dim3(static_cast<unsigned>((idx_d + 7) / 8), static_cast<unsigned>(T)),
                       dim3(256), 0, stream, mla.idx_wk, nullptr, d_in_txh, T, idx_d, H, ws.dsa_k_tmp);
    hipLaunchKernelGGL(Glm5NextLayerNormKernel, dim3(static_cast<unsigned>(T)), dim3(256), 0, stream,
                       ws.dsa_k_tmp, mla.idx_k_norm_w, mla.idx_k_norm_b, T, idx_d, g.rms_norm_eps, ws.dsa_k_tmp);

    std::vector<int> h_pos(static_cast<size_t>(T));
    for (int t = 0; t < T; ++t) h_pos[static_cast<size_t>(t)] = pos0 + t;
    CopyHostToDeviceSync(ws.d_positions, h_pos.data(), h_pos.size(), stream);
    hipLaunchKernelGGL(Glm5NextDsaInterleavedRopeKernel, dim3(static_cast<unsigned>(T)), dim3(128), 0, stream,
                       ws.dsa_k_tmp, ws.d_positions, T, idx_d, g.indexer_rope_theta);

    // Project hidden_states @ index_kpool_compress_gate^T -> ws.dsa_gate_tmp [T, idx_d].
    hipLaunchKernelGGL(Glm5NextLinearBiasKernel, dim3(static_cast<unsigned>((idx_d + 7) / 8), static_cast<unsigned>(T)),
                       dim3(256), 0, stream, mla.idx_compress_gate, nullptr, d_in_txh, T, idx_d, H, ws.dsa_gate_tmp);
  }

  // Apply interleaved RoPE to each indexer query head (synchronized H2D per token).
  std::vector<int> qpos(static_cast<size_t>(idx_h));
  for (int t = 0; t < T; ++t) {
    std::fill(qpos.begin(), qpos.end(), pos0 + t);
    CopyHostToDeviceSync(ws.dsa_sel_indices, qpos.data(), qpos.size(), stream);
    hipLaunchKernelGGL(Glm5NextDsaInterleavedRopeKernel, dim3(static_cast<unsigned>(idx_h)), dim3(128), 0, stream,
                       ws.dsa_q_idx + static_cast<size_t>(t) * static_cast<size_t>(g.IndexerQWidth()),
                       ws.dsa_sel_indices, idx_h, idx_d, g.indexer_rope_theta);
  }

  const uint16_t* active_kpool = shared_idx_slot ? shared_idx_slot->idx_kpool_bf16 : slot.idx_kpool_bf16;

  // 3. Lockstep per-token incremental kpool compression (1 block, causal!) + DSA top-K + absorbed FP8 NoPE MLA.
  for (int t = 0; t < T; ++t) {
    const int qpos_t = pos0 + t;
    const int seq_len = qpos_t + 1;

    if (!shared_idx_slot) {
      const int lane_in_blk = qpos_t % kpool;
      const int blk_idx = qpos_t / kpool;
      const size_t row_bytes = static_cast<size_t>(idx_d) * sizeof(float);
      HIP_OK(hipMemcpyAsync(slot.idx_tail_k + static_cast<size_t>(lane_in_blk) * static_cast<size_t>(idx_d),
                            ws.dsa_k_tmp + static_cast<size_t>(t) * static_cast<size_t>(idx_d), row_bytes,
                            hipMemcpyDeviceToDevice, stream));
      HIP_OK(hipMemcpyAsync(slot.idx_tail_gate + static_cast<size_t>(lane_in_blk) * static_cast<size_t>(idx_d),
                            ws.dsa_gate_tmp + static_cast<size_t>(t) * static_cast<size_t>(idx_d), row_bytes,
                            hipMemcpyDeviceToDevice, stream));
      hipLaunchKernelGGL(Glm5NextDsaCompressOneBlockBf16Kernel, dim3(1), dim3(128), 0, stream, slot.idx_tail_k,
                         slot.idx_tail_gate, mla.idx_compress_ape, lane_in_blk + 1, kpool, idx_d,
                         slot.idx_kpool_bf16 + static_cast<size_t>(blk_idx) * static_cast<size_t>(idx_d), nullptr);
    }

    std::vector<int> sel;
    if (seq_len <= g.index_topk) {
      sel.resize(static_cast<size_t>(seq_len));
      std::iota(sel.begin(), sel.end(), 0);
    } else {
      const int n_blocks = (seq_len + kpool - 1) / kpool;
      hipLaunchKernelGGL(Glm5NextDsaScoreBlocksBf16Kernel, dim3(static_cast<unsigned>(n_blocks)), dim3(256), 0, stream,
                         ws.dsa_q_idx + static_cast<size_t>(t) * static_cast<size_t>(g.IndexerQWidth()),
                         ws.dsa_weights + static_cast<size_t>(t) * static_cast<size_t>(idx_h), active_kpool, nullptr,
                         -1, n_blocks, idx_h, idx_d, ws.dsa_block_scores);
      std::vector<float> h_scores(static_cast<size_t>(n_blocks));
      HIP_OK(hipMemcpyAsync(h_scores.data(), ws.dsa_block_scores, h_scores.size() * sizeof(float),
                            hipMemcpyDeviceToHost, stream));
      HIP_OK(hipStreamSynchronize(stream));

      struct BS { int b; float s; };
      std::vector<BS> bs;
      bs.reserve(static_cast<size_t>(n_blocks));
      for (int b = 0; b < n_blocks; ++b) bs.push_back({b, h_scores[static_cast<size_t>(b)]});
      const int tail = n_blocks - 1;
      auto append_b = [&](int b) {
        const int t0 = b * kpool;
        const int t1 = std::min(seq_len, t0 + kpool);
        for (int idx = t0; idx < t1 && static_cast<int>(sel.size()) < g.index_topk; ++idx) sel.push_back(idx);
      };
      if (g.index_kpool_always_select_tail) {
        append_b(tail);
        bs.erase(bs.begin() + tail);
      }
      const int k_blocks = std::min(n_blocks, (g.index_topk + kpool - 1) / kpool);
      const int rem = std::max(0, k_blocks - (g.index_kpool_always_select_tail ? 1 : 0));
      if (rem > 0 && !bs.empty()) {
        const int take = std::min(rem, static_cast<int>(bs.size()));
        std::partial_sort(bs.begin(), bs.begin() + take, bs.end(), [](const BS& a, const BS& b) {
          return a.s != b.s ? a.s > b.s : a.b < b.b;
        });
        for (int i = 0; i < take && static_cast<int>(sel.size()) < g.index_topk; ++i) {
          append_b(bs[static_cast<size_t>(i)].b);
        }
      }
      std::sort(sel.begin(), sel.end());
    }

    CopyHostToDeviceSync(ws.dsa_sel_indices, sel.data(), sel.size(), stream);
    hipLaunchKernelGGL(Glm5NextMlaAbsorbedDecodeKernel, dim3(static_cast<unsigned>(nh)), dim3(256), 0, stream,
                       ws.mla_q + static_cast<size_t>(t) * static_cast<size_t>(g.MlaQWidth()), nullptr,
                       slot.latent_kv_fp8, slot.latent_kv_scale, mla.w_uk, mla.w_uv, ws.dsa_sel_indices,
                       static_cast<int>(sel.size()), nh, Dq, Dv, R,
                       ws.mla_attn_out + static_cast<size_t>(t) * static_cast<size_t>(g.MlaVWidth()));
    HIP_OK(hipGetLastError());
  }

  // 4. Output projection.
  LaunchGlm5NextLinear(mla.o_proj, ws.mla_attn_out, T, H, d_out_txh, ws.exl3, stream);
}

inline void RunKdaSublayerGpu(const Glm5NextGeometry& g, const Glm5NextDeviceKdaWeights& kda, Glm5NextKdaSlotState& slot,
                              const float* d_in_txh, int T, float* d_out_txh, Glm5NextDeviceWorkspace& ws,
                              hipStream_t stream) {
  const int H = g.hidden_size;
  const int kw = g.KdaProjWidth();
  const int nh = g.kda_num_heads;
  const int hd = g.kda_head_dim;

  LaunchGlm5NextLinear(kda.qkv_proj, d_in_txh, T, 3 * kw, ws.kda_qkv, ws.exl3, stream);
  for (int t = 0; t < T; ++t) {
    hipLaunchKernelGGL(Glm5NextKdaShortConvStepKernel, dim3(static_cast<unsigned>((3 * kw + 255) / 256)), dim3(256), 0,
                       stream, ws.kda_qkv + static_cast<size_t>(t) * (3u * static_cast<size_t>(kw)), kda.conv1d, nullptr,
                       3 * kw, g.kda_short_conv_kernel, 1, slot.conv_state,
                       ws.kda_qkv_conv + static_cast<size_t>(t) * (3u * static_cast<size_t>(kw)));
  }
  hipLaunchKernelGGL(Glm5NextLinearBiasKernel, dim3(static_cast<unsigned>((nh + 7) / 8), static_cast<unsigned>(T)),
                     dim3(256), 0, stream, kda.b_proj, nullptr, d_in_txh, T, nh, H, ws.kda_beta);

  float* d_q = ws.kda_qkv;
  float* d_k = ws.kda_qkv + static_cast<size_t>(T) * static_cast<size_t>(kw);
  float* d_v = ws.kda_qkv + 2u * static_cast<size_t>(T) * static_cast<size_t>(kw);
  hipLaunchKernelGGL(Glm5NextKdaL2NormBetaKernel, dim3(static_cast<unsigned>(T * nh)), dim3(128), 0, stream,
                     ws.kda_qkv_conv, ws.kda_beta, T, nh, hd, 1e-6f, d_q, d_k, d_v, ws.kda_beta);

  hipLaunchKernelGGL(Glm5NextLinearBiasKernel, dim3(static_cast<unsigned>((kda.f_rank + 7) / 8), static_cast<unsigned>(T)),
                     dim3(256), 0, stream, kda.f_a_w, nullptr, d_in_txh, T, kda.f_rank, H, ws.kda_fa);
  hipLaunchKernelGGL(Glm5NextLinearBiasKernel, dim3(static_cast<unsigned>((kw + 7) / 8), static_cast<unsigned>(T)),
                     dim3(256), 0, stream, kda.f_b_w, nullptr, ws.kda_fa, T, kw, kda.f_rank, ws.kda_f);
  const size_t t_kw = static_cast<size_t>(T) * static_cast<size_t>(kw);
  hipLaunchKernelGGL(Glm5NextKdaLogDecayKernel, dim3(static_cast<unsigned>((t_kw + 255u) / 256u)), dim3(256), 0, stream,
                     ws.kda_f, kda.a_log, kda.dt_bias, T, nh, hd, kda.dt_bias_per_head ? 1 : 0, g.kda_gate_lower_bound,
                     ws.kda_log_decay);

  hipLaunchKernelGGL(Glm5NextLinearBiasKernel, dim3(static_cast<unsigned>((kda.g_rank + 7) / 8), static_cast<unsigned>(T)),
                     dim3(256), 0, stream, kda.g_a_w, nullptr, d_in_txh, T, kda.g_rank, H, ws.kda_ga);
  hipLaunchKernelGGL(Glm5NextLinearBiasKernel, dim3(static_cast<unsigned>((kw + 7) / 8), static_cast<unsigned>(T)),
                     dim3(256), 0, stream, kda.g_b_w, nullptr, ws.kda_ga, T, kw, kda.g_rank, ws.kda_g);

  // BF16 recurrent state update (matches arena_plan.h 68 MiB/slot budget).
  const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
  if (T == 1) {
    hipLaunchKernelGGL(Glm5NextKdaDecodeStepBf16Kernel, dim3(static_cast<unsigned>(nh)), dim3(128), 0, stream,
                       d_q, d_k, d_v, ws.kda_log_decay, ws.kda_beta, nh, hd, scale, slot.recurrent_state_bf16,
                       ws.kda_attn_out);
  } else {
    hipLaunchKernelGGL(Glm5NextKdaPrefillBf16Kernel, dim3(static_cast<unsigned>(nh)), dim3(128), 0, stream,
                       d_q, d_k, d_v, ws.kda_log_decay, ws.kda_beta, T, nh, hd, scale, slot.recurrent_state_bf16,
                       ws.kda_attn_out);
  }

  hipLaunchKernelGGL(Glm5NextKdaGateNormKernel, dim3(static_cast<unsigned>(T * nh)), dim3(128), 0, stream,
                     ws.kda_attn_out, ws.kda_g, kda.o_norm, T, nh, hd, kda.o_norm_per_head ? 1 : 0, g.rms_norm_eps);
  LaunchGlm5NextLinear(kda.o_proj, ws.kda_attn_out, T, H, d_out_txh, ws.exl3, stream);
}

// Runs one MTP Layer-45 block step on (d_h_prev, next_tok) at mtp_pos, updating st.mtp_mla[0].
// If compute_logits is true, runs shared_head_norm + lm_head into ws.logits.
inline void RunMtpStepCoreGpu(const Glm5NextDeviceWeights& dw, Glm5NextDeviceState& st, const float* d_h_prev,
                              int next_tok, int mtp_pos, bool compute_logits, Glm5NextDeviceWorkspace& ws,
                              hipStream_t stream) {
  const auto& g = dw.cfg.geom;
  const int H = g.hidden_size;
  const auto& mtp = dw.mtp_layers[0];
  const Glm5NextMlaSlotState* shared_idx =
      (g.index_share_for_mtp_iteration && st.last_mla_layer >= 0) ? &st.mla[static_cast<size_t>(st.last_mla_layer)]
                                                                  : nullptr;

  CopyHostToDeviceSync(ws.d_tokens, &next_tok, 1, stream);
  hipLaunchKernelGGL(Glm5NextEmbedBroadcastKernel, dim3(1), dim3(256), 0, stream, dw.embed_tokens_bf16, ws.d_tokens,
                     nullptr, nullptr, 1, g.vocab_size, 1, H, ws.sub_in);
  hipLaunchKernelGGL(Glm5NextMtpConcatNormKernel, dim3(1), dim3(256), 0, stream, ws.sub_in, mtp.enorm, d_h_prev,
                     mtp.hnorm, 1, H, g.rms_norm_eps, ws.mtp_cat);
  LaunchGlm5NextLinear(mtp.eh_proj, ws.mtp_cat, 1, H, ws.sub_in, ws.exl3, stream);

  hipLaunchKernelGGL(Glm5NextRmsNormKernel, dim3(1), dim3(256), 0, stream, ws.sub_in, mtp.input_norm, 1, H,
                     g.rms_norm_eps, ws.sub_norm);
  RunMlaDsaSublayerGpu(g, mtp.mla, st.mtp_mla[0], shared_idx, mtp_pos, ws.sub_norm, 1, ws.sub_out, ws, stream);
  hipLaunchKernelGGL(Glm5NextAddInplaceKernel, dim3(static_cast<unsigned>((H + 255) / 256)), dim3(256), 0, stream,
                     ws.sub_in, ws.sub_out, static_cast<size_t>(H));

  if (compute_logits) {
    hipLaunchKernelGGL(Glm5NextRmsNormKernel, dim3(1), dim3(256), 0, stream, ws.sub_in, mtp.post_attn_norm, 1, H,
                       g.rms_norm_eps, ws.sub_norm);
    RunMoeSublayerGpu(g, mtp.moe, ws.sub_norm, 1, ws.sub_out, ws, stream);
    hipLaunchKernelGGL(Glm5NextAddInplaceKernel, dim3(static_cast<unsigned>((H + 255) / 256)), dim3(256), 0, stream,
                       ws.sub_in, ws.sub_out, static_cast<size_t>(H));
    hipLaunchKernelGGL(Glm5NextRmsNormKernel, dim3(1), dim3(256), 0, stream, ws.sub_in, mtp.shared_head_norm, 1, H,
                       g.rms_norm_eps, ws.sub_norm);
    LaunchGlm5NextLinear(dw.lm_head, ws.sub_norm, 1, g.vocab_size, ws.logits, ws.exl3, stream);
  }
}

}  // namespace detail

// Runs glm5_next_vision tower on GPU: pixels_cthw [C, T_p, H_px, W_px] -> visual embeddings [n_merged, out_hidden].
// RAII-safe device buffer guard and 64-bit size_t element counts (H2).
inline std::vector<float> Glm5NextEncodeVisionGpu(const Glm5NextDeviceWeights& dw, const float* h_pixels_cthw,
                                                  int grid_h, int grid_w, Glm5NextDeviceWorkspace& ws,
                                                  hipStream_t stream = nullptr) {
  if (!dw.vision.loaded || !dw.cfg.has_vision || !h_pixels_cthw) {
    throw std::invalid_argument("glm5_next vision gpu: vision tower not loaded or null pixels");
  }
  const auto& v = dw.cfg.vision;
  if (grid_h <= 0 || grid_w <= 0 || (grid_h % v.spatial_merge_size) != 0 || (grid_w % v.spatial_merge_size) != 0) {
    throw std::invalid_argument("glm5_next vision gpu: invalid patch grid dimensions");
  }
  const int N = grid_h * grid_w;
  const int H = v.hidden_size;
  const int I = v.intermediate_size;
  const int D_out = v.out_hidden_size;
  const int Ds_out = dw.vision.downsample_out_dim;
  const int P_inter = v.projection_intermediate_size;
  const int n_merged = (grid_h / v.spatial_merge_size) * (grid_w / v.spatial_merge_size);
  const int merged_w = v.MergedWidth();

  const size_t N_u = static_cast<size_t>(N);
  const size_t H_u = static_cast<size_t>(H);
  const size_t I_u = static_cast<size_t>(I);
  const size_t D_u = static_cast<size_t>(D_out);
  const size_t Ds_u = static_cast<size_t>(Ds_out);
  const size_t Pi_u = static_cast<size_t>(P_inter);
  const size_t Nm_u = static_cast<size_t>(n_merged);
  const size_t Mw_u = static_cast<size_t>(merged_w);
  const size_t pix_elems = static_cast<size_t>(v.in_channels) * static_cast<size_t>(v.temporal_patch_size) *
                           static_cast<size_t>(grid_h * v.patch_size) * static_cast<size_t>(grid_w * v.patch_size);

  struct VisionBufGuard {
    float* p[17]{};
    ~VisionBufGuard() {
      for (float* x : p) {
        if (x) (void)hipFree(x);
      }
    }
    float* Alloc(int slot, size_t elems) {
      HIP_OK(hipMalloc(&p[slot], CheckedMulBytes(elems, sizeof(float))));
      return p[slot];
    }
  } buf;

  const size_t max_mlp = std::max(CheckedMulBytes(N_u, I_u), CheckedMulBytes(Nm_u, Pi_u));
  float* d_pix = buf.Alloc(0, pix_elems);
  float* d_x = buf.Alloc(1, CheckedMulBytes(N_u, H_u));
  float* d_norm = buf.Alloc(2, CheckedMulBytes(N_u, H_u));
  float* d_qkv = buf.Alloc(3, CheckedMul3(N_u, 3u, H_u));
  float* d_q = buf.Alloc(4, CheckedMulBytes(N_u, H_u));
  float* d_k = buf.Alloc(5, CheckedMulBytes(N_u, H_u));
  float* d_vv = buf.Alloc(6, CheckedMulBytes(N_u, H_u));
  float* d_attn = buf.Alloc(7, CheckedMulBytes(N_u, H_u));
  float* d_proj = buf.Alloc(8, CheckedMulBytes(N_u, H_u));
  float* d_g = buf.Alloc(9, max_mlp);
  float* d_u = buf.Alloc(10, max_mlp);
  float* d_mid = buf.Alloc(11, max_mlp);
  float* d_merged = buf.Alloc(12, CheckedMulBytes(Nm_u, Mw_u));
  float* d_ds = buf.Alloc(13, CheckedMulBytes(Nm_u, Ds_u));
  float* d_mp = buf.Alloc(14, CheckedMulBytes(Nm_u, D_u));
  float* d_pn = buf.Alloc(15, CheckedMulBytes(Nm_u, D_u));
  float* d_out = buf.Alloc(16, CheckedMulBytes(Nm_u, D_u));

  HIP_OK(hipMemcpyAsync(d_pix, h_pixels_cthw, CheckedMulBytes(pix_elems, sizeof(float)), hipMemcpyHostToDevice, stream));
  hipLaunchKernelGGL(Glm5NextVisionPatchEmbed3DKernel,
                     dim3(static_cast<unsigned>((H + 7) / 8), static_cast<unsigned>(N)), dim3(256), 0, stream, d_pix,
                     dw.vision.patch_embed_w, dw.vision.patch_embed_b, v.in_channels, v.temporal_patch_size,
                     v.patch_size, grid_h, grid_w, H, d_x);

  const size_t nh_elems = CheckedMulBytes(N_u, H_u);
  const size_t ni_elems = CheckedMulBytes(N_u, I_u);
  for (int l = 0; l < v.depth; ++l) {
    const auto& blk = dw.vision.blocks[static_cast<size_t>(l)];
    hipLaunchKernelGGL(Glm5NextRmsNormKernel, dim3(static_cast<unsigned>(N)), dim3(256), 0, stream, d_x, blk.norm1, N,
                       H, v.rms_norm_eps, d_norm);
    if (blk.split_qkv) {
      LaunchGlm5NextLinear(blk.q_proj, d_norm, N, H, d_q, ws.exl3, stream);
      LaunchGlm5NextLinear(blk.k_proj, d_norm, N, H, d_k, ws.exl3, stream);
      LaunchGlm5NextLinear(blk.v_proj, d_norm, N, H, d_vv, ws.exl3, stream);
      hipLaunchKernelGGL(Glm5NextVisionConcatQkvKernel, dim3(static_cast<unsigned>(N)), dim3(256), 0, stream, d_q, d_k,
                         d_vv, N, H, d_qkv);
    } else {
      LaunchGlm5NextLinear(blk.qkv_fused, d_norm, N, 3 * H, d_qkv, ws.exl3, stream);
    }
    hipLaunchKernelGGL(Glm5NextVisionQkvNorm2DRopeKernel, dim3(static_cast<unsigned>(N * v.num_heads)), dim3(64), 0,
                       stream, d_qkv, blk.q_norm, blk.k_norm, grid_h, grid_w, v.num_heads, v.HeadDim(), v.rms_norm_eps,
                       10000.0f, d_q, d_k, d_vv, blk.q_norm_per_head ? 1 : 0, blk.k_norm_per_head ? 1 : 0);
    hipLaunchKernelGGL(Glm5NextVisionBidirectionalAttnKernel, dim3(static_cast<unsigned>(N * v.num_heads)), dim3(128),
                       0, stream, d_q, d_k, d_vv, N, v.num_heads, v.HeadDim(), d_attn);
    LaunchGlm5NextLinear(blk.proj, d_attn, N, H, d_proj, ws.exl3, stream);
    hipLaunchKernelGGL(Glm5NextAddInplaceKernel, dim3(static_cast<unsigned>((nh_elems + 255u) / 256u)), dim3(256), 0,
                       stream, d_x, d_proj, nh_elems);

    hipLaunchKernelGGL(Glm5NextRmsNormKernel, dim3(static_cast<unsigned>(N)), dim3(256), 0, stream, d_x, blk.norm2, N,
                       H, v.rms_norm_eps, d_norm);
    LaunchGlm5NextLinear(blk.mlp_gate, d_norm, N, I, d_g, ws.exl3, stream);
    LaunchGlm5NextLinear(blk.mlp_up, d_norm, N, I, d_u, ws.exl3, stream);
    hipLaunchKernelGGL(Glm5NextClampedSwiGluKernel, dim3(static_cast<unsigned>((ni_elems + 255u) / 256u)), dim3(256), 0,
                       stream, d_g, d_u, ni_elems, v.swiglu_limit, d_mid);
    LaunchGlm5NextLinear(blk.mlp_down, d_mid, N, H, d_proj, ws.exl3, stream);
    hipLaunchKernelGGL(Glm5NextAddInplaceKernel, dim3(static_cast<unsigned>((nh_elems + 255u) / 256u)), dim3(256), 0,
                       stream, d_x, d_proj, nh_elems);
  }

  hipLaunchKernelGGL(Glm5NextRmsNormKernel, dim3(static_cast<unsigned>(N)), dim3(256), 0, stream, d_x,
                     dw.vision.post_layernorm, N, H, v.rms_norm_eps, d_norm);
  hipLaunchKernelGGL(Glm5NextVisionSpatialGatherKernel, dim3(static_cast<unsigned>(n_merged)), dim3(256), 0, stream,
                     d_norm, grid_h, grid_w, v.spatial_merge_size, H, d_merged);
  hipLaunchKernelGGL(Glm5NextLinearBiasKernel,
                     dim3(static_cast<unsigned>((Ds_out + 7) / 8), static_cast<unsigned>(n_merged)), dim3(256), 0,
                     stream, dw.vision.downsample_w, dw.vision.downsample_b, d_merged, n_merged, Ds_out, merged_w, d_ds);
  LaunchGlm5NextLinear(dw.vision.merger_proj, d_ds, n_merged, D_out, d_mp, ws.exl3, stream);
  hipLaunchKernelGGL(Glm5NextLayerNormKernel, dim3(static_cast<unsigned>(n_merged)), dim3(256), 0, stream, d_mp,
                     dw.vision.merger_post_norm_w, dw.vision.merger_post_norm_b, n_merged, D_out, v.rms_norm_eps, d_pn);
  LaunchGlm5NextLinear(dw.vision.merger_gate, d_pn, n_merged, P_inter, d_g, ws.exl3, stream);
  LaunchGlm5NextLinear(dw.vision.merger_up, d_pn, n_merged, P_inter, d_u, ws.exl3, stream);
  const size_t nm_pi = CheckedMulBytes(Nm_u, Pi_u);
  hipLaunchKernelGGL(Glm5NextClampedSwiGluKernel, dim3(static_cast<unsigned>((nm_pi + 255u) / 256u)), dim3(256), 0,
                     stream, d_g, d_u, nm_pi, v.swiglu_limit, d_mid);
  LaunchGlm5NextLinear(dw.vision.merger_down, d_mid, n_merged, D_out, d_out, ws.exl3, stream);

  std::vector<float> host_out(CheckedMulBytes(Nm_u, D_u));
  HIP_OK(hipMemcpyAsync(host_out.data(), d_out, CheckedMulBytes(host_out.size(), sizeof(float)), hipMemcpyDeviceToHost,
                        stream));
  HIP_OK(hipStreamSynchronize(stream));
  return host_out;
}

// Runs T tokens through the full GLM-5.3-Flash text trunk.
// image_slot_map (optional, length T): -1 for text tokens, >=0 index into image_embeds at validated image spans (M3).
// When warm_mtp is true, warms st.mtp_mla[0] for all newly committed (h_{p-1}, tok_p) pairs (H3).
inline std::vector<float> Glm5NextForwardTokensGpu(const Glm5NextDeviceWeights& dw, const std::vector<int>& tokens,
                                                   const std::vector<float>* image_embeds,
                                                   const std::vector<int>* image_slot_map, Glm5NextDeviceState& st,
                                                   Glm5NextDeviceWorkspace& ws, bool last_row_only = true,
                                                   bool warm_mtp = true, hipStream_t stream = nullptr) {
  const auto& g = dw.cfg.geom;
  const int T = static_cast<int>(tokens.size());
  if (T <= 0 || T > ws.max_r) throw std::invalid_argument("glm5_next gpu: token batch exceeds workspace max_r");
  if (!last_row_only && T > ws.max_logit_rows) {
    throw std::invalid_argument("glm5_next gpu: all-rows logits exceed workspace max_logit_rows");
  }
  if (st.pos + T > st.max_ctx) throw std::runtime_error("glm5_next gpu: context limit exceeded");
  if (image_slot_map && static_cast<int>(image_slot_map->size()) != T) {
    throw std::invalid_argument("glm5_next gpu: image_slot_map length must match tokens");
  }

  const int H = g.hidden_size;
  const int M = g.mhc ? g.hc_mult : 1;
  const int pos0 = st.pos;

  // Save prior st.last_hidden for MTP warming of (h_{pos0-1}, tokens[0]).
  if (warm_mtp && pos0 > 0 && !dw.mtp_layers.empty() && !st.mtp_mla.empty()) {
    HIP_OK(hipMemcpyAsync(ws.prev_last_hidden, st.last_hidden, static_cast<size_t>(H) * sizeof(float),
                          hipMemcpyDeviceToDevice, stream));
  }

  struct ImgGuard {
    float* embeds = nullptr;
    int* slots = nullptr;
    ~ImgGuard() {
      if (embeds) (void)hipFree(embeds);
      if (slots) (void)hipFree(slots);
    }
  } img_g;

  if (image_embeds && !image_embeds->empty() && image_slot_map) {
    HIP_OK(hipMalloc(&img_g.embeds, CheckedMulBytes(image_embeds->size(), sizeof(float))));
    detail::CopyHostToDeviceSync(img_g.embeds, image_embeds->data(), image_embeds->size(), stream);
    HIP_OK(hipMalloc(&img_g.slots, CheckedMulBytes(image_slot_map->size(), sizeof(int))));
    detail::CopyHostToDeviceSync(img_g.slots, image_slot_map->data(), image_slot_map->size(), stream);
  }

  detail::CopyHostToDeviceSync(ws.d_tokens, tokens.data(), tokens.size(), stream);
  hipLaunchKernelGGL(Glm5NextEmbedBroadcastKernel, dim3(static_cast<unsigned>(T)), dim3(256), 0, stream,
                     dw.embed_tokens_bf16, ws.d_tokens, img_g.embeds, img_g.slots, T, g.vocab_size, M, H, ws.streams_a);

  float* cur_streams = ws.streams_a;
  float* nxt_streams = ws.streams_b;
  const size_t t_h = static_cast<size_t>(T) * static_cast<size_t>(H);

  for (int l = 0; l < g.num_hidden_layers; ++l) {
    const auto& lw = dw.layers[static_cast<size_t>(l)];

    if (g.mhc) {
      hipLaunchKernelGGL(Glm5NextMhcDynamicCoeffsKernel, dim3(static_cast<unsigned>(T)), dim3(256), 0, stream,
                         cur_streams, lw.hc_attn.fn, lw.hc_attn.scale, lw.hc_attn.base, T, M, H, g.hc_sinkhorn_iters,
                         g.hc_eps, g.rms_norm_eps, ws.h_pre, ws.h_post, ws.h_res);
      hipLaunchKernelGGL(Glm5NextMhcPreMixKernel, dim3(static_cast<unsigned>(T)), dim3(256), 0, stream, cur_streams,
                         ws.h_pre, T, M, H, ws.sub_in);
    } else {
      HIP_OK(hipMemcpyAsync(ws.sub_in, cur_streams, t_h * sizeof(float), hipMemcpyDeviceToDevice, stream));
    }
    hipLaunchKernelGGL(Glm5NextRmsNormKernel, dim3(static_cast<unsigned>(T)), dim3(256), 0, stream, ws.sub_in,
                       lw.input_norm, T, H, g.rms_norm_eps, ws.sub_norm);

    if (lw.attn_kind == LayerKind::kLinearKda) {
      detail::RunKdaSublayerGpu(g, lw.kda, st.kda[static_cast<size_t>(l)], ws.sub_norm, T, ws.sub_out, ws, stream);
    } else {
      detail::RunMlaDsaSublayerGpu(g, lw.mla, st.mla[static_cast<size_t>(l)], nullptr, pos0, ws.sub_norm, T, ws.sub_out,
                                   ws, stream);
    }

    if (g.mhc) {
      hipLaunchKernelGGL(Glm5NextMhcPostResUpdateKernel, dim3(static_cast<unsigned>(T * M)), dim3(256), 0, stream,
                         cur_streams, ws.sub_out, ws.h_res, ws.h_post, T, M, H, nxt_streams);
      std::swap(cur_streams, nxt_streams);
    } else {
      hipLaunchKernelGGL(Glm5NextAddInplaceKernel, dim3(static_cast<unsigned>((t_h + 255u) / 256u)), dim3(256), 0,
                         stream, cur_streams, ws.sub_out, t_h);
    }

    if (g.mhc) {
      hipLaunchKernelGGL(Glm5NextMhcDynamicCoeffsKernel, dim3(static_cast<unsigned>(T)), dim3(256), 0, stream,
                         cur_streams, lw.hc_ffn.fn, lw.hc_ffn.scale, lw.hc_ffn.base, T, M, H, g.hc_sinkhorn_iters,
                         g.hc_eps, g.rms_norm_eps, ws.h_pre, ws.h_post, ws.h_res);
      hipLaunchKernelGGL(Glm5NextMhcPreMixKernel, dim3(static_cast<unsigned>(T)), dim3(256), 0, stream, cur_streams,
                         ws.h_pre, T, M, H, ws.sub_in);
    } else {
      HIP_OK(hipMemcpyAsync(ws.sub_in, cur_streams, t_h * sizeof(float), hipMemcpyDeviceToDevice, stream));
    }
    hipLaunchKernelGGL(Glm5NextRmsNormKernel, dim3(static_cast<unsigned>(T)), dim3(256), 0, stream, ws.sub_in,
                       lw.post_attn_norm, T, H, g.rms_norm_eps, ws.sub_norm);

    if (lw.mlp_kind == MlpKind::kDense) {
      const int I = g.intermediate_size;
      const size_t t_i = static_cast<size_t>(T) * static_cast<size_t>(I);
      LaunchGlm5NextLinear(lw.dense_mlp.gate, ws.sub_norm, T, I, ws.mlp_g, ws.exl3, stream);
      LaunchGlm5NextLinear(lw.dense_mlp.up, ws.sub_norm, T, I, ws.mlp_u, ws.exl3, stream);
      hipLaunchKernelGGL(Glm5NextClampedSwiGluKernel, dim3(static_cast<unsigned>((t_i + 255u) / 256u)), dim3(256), 0,
                         stream, ws.mlp_g, ws.mlp_u, t_i, g.swiglu_limit, ws.mlp_mid);
      LaunchGlm5NextLinear(lw.dense_mlp.down, ws.mlp_mid, T, H, ws.sub_out, ws.exl3, stream);
    } else {
      detail::RunMoeSublayerGpu(g, lw.moe, ws.sub_norm, T, ws.sub_out, ws, stream);
    }

    if (g.mhc) {
      hipLaunchKernelGGL(Glm5NextMhcPostResUpdateKernel, dim3(static_cast<unsigned>(T * M)), dim3(256), 0, stream,
                         cur_streams, ws.sub_out, ws.h_res, ws.h_post, T, M, H, nxt_streams);
      std::swap(cur_streams, nxt_streams);
    } else {
      hipLaunchKernelGGL(Glm5NextAddInplaceKernel, dim3(static_cast<unsigned>((t_h + 255u) / 256u)), dim3(256), 0,
                         stream, cur_streams, ws.sub_out, t_h);
    }
  }

  // Collapse mHC streams -> ws.mtp_trunk_h [T, H], save st.last_hidden, compute final logits.
  if (g.mhc) {
    for (int t = 0; t < T; ++t) {
      HIP_OK(hipMemcpyAsync(ws.h_pre + static_cast<size_t>(t) * static_cast<size_t>(M), ws.collapse_w,
                            static_cast<size_t>(M) * sizeof(float), hipMemcpyDeviceToDevice, stream));
    }
    hipLaunchKernelGGL(Glm5NextMhcPreMixKernel, dim3(static_cast<unsigned>(T)), dim3(256), 0, stream, cur_streams,
                       ws.h_pre, T, M, H, ws.mtp_trunk_h);
  } else {
    HIP_OK(hipMemcpyAsync(ws.mtp_trunk_h, cur_streams, t_h * sizeof(float), hipMemcpyDeviceToDevice, stream));
  }

  HIP_OK(hipMemcpyAsync(st.last_hidden, ws.mtp_trunk_h + static_cast<size_t>(T - 1) * static_cast<size_t>(H),
                        static_cast<size_t>(H) * sizeof(float), hipMemcpyDeviceToDevice, stream));

  const int logit_rows = last_row_only ? 1 : T;
  const float* norm_src =
      last_row_only ? (ws.mtp_trunk_h + static_cast<size_t>(T - 1) * static_cast<size_t>(H)) : ws.mtp_trunk_h;
  hipLaunchKernelGGL(Glm5NextRmsNormKernel, dim3(static_cast<unsigned>(logit_rows)), dim3(256), 0, stream, norm_src,
                     dw.final_norm, logit_rows, H, g.rms_norm_eps, ws.sub_norm);
  LaunchGlm5NextLinear(dw.lm_head, ws.sub_norm, logit_rows, g.vocab_size, ws.logits, ws.exl3, stream);

  std::vector<float> host_logits(CheckedMulBytes(static_cast<size_t>(logit_rows), static_cast<size_t>(g.vocab_size)));
  HIP_OK(hipMemcpyAsync(host_logits.data(), ws.logits, host_logits.size() * sizeof(float), hipMemcpyDeviceToHost,
                        stream));

  // Warm MTP Layer-45 KV + indexer state on committed pairs (h_{p-1}, tok_p) (H3).
  if (warm_mtp && !dw.mtp_layers.empty() && !st.mtp_mla.empty()) {
    if (pos0 > 0 && st.mtp_warmed_pos <= pos0 - 1) {
      detail::RunMtpStepCoreGpu(dw, st, ws.prev_last_hidden, tokens[0], pos0 - 1, /*compute_logits=*/false, ws, stream);
      st.mtp_warmed_pos = pos0;
    }
    for (int t = 1; t < T; ++t) {
      const int mp = pos0 + t - 1;
      if (st.mtp_warmed_pos <= mp) {
        detail::RunMtpStepCoreGpu(dw, st, ws.mtp_trunk_h + static_cast<size_t>(t - 1) * static_cast<size_t>(H),
                                  tokens[static_cast<size_t>(t)], mp, /*compute_logits=*/false, ws, stream);
        st.mtp_warmed_pos = mp + 1;
      }
    }
  }

  HIP_OK(hipStreamSynchronize(stream));
  st.pos += T;
  return host_logits;
}

struct Glm5NextMtpDraftResult {
  int draft_token = 0;
  std::vector<float> logits;
};

// Warms MTP Layer-45 at mtp_pos = st.pos - 2 using ws.mtp_trunk_h[0] (used after accepted 2-token SpecStep).
inline void Glm5NextWarmAcceptedMtpGpu(const Glm5NextDeviceWeights& dw, Glm5NextDeviceState& st, int accepted_tok,
                                       int mtp_pos, Glm5NextDeviceWorkspace& ws, hipStream_t stream = nullptr) {
  if (dw.mtp_layers.empty() || st.mtp_mla.empty() || mtp_pos < 0 || mtp_pos >= st.max_ctx) return;
  if (st.mtp_warmed_pos <= mtp_pos) {
    detail::RunMtpStepCoreGpu(dw, st, ws.mtp_trunk_h, accepted_tok, mtp_pos, /*compute_logits=*/false, ws, stream);
    HIP_OK(hipStreamSynchronize(stream));
    st.mtp_warmed_pos = mtp_pos + 1;
  }
}

// Proposes 1 speculative next token from MTP Layer 45 using st.last_hidden and anchor_token at mtp_pos = st.pos - 1.
inline Glm5NextMtpDraftResult Glm5NextProposeMtpDraftGpu(const Glm5NextDeviceWeights& dw, Glm5NextDeviceState& st,
                                                         int anchor_token, Glm5NextDeviceWorkspace& ws,
                                                         hipStream_t stream = nullptr) {
  const auto& g = dw.cfg.geom;
  if (dw.mtp_layers.empty() || st.mtp_mla.empty()) {
    throw std::runtime_error("glm5_next mtp gpu: checkpoint has no MTP layer");
  }
  const int mtp_pos = std::min(std::max(0, st.pos - 1), st.max_ctx - 1);
  detail::RunMtpStepCoreGpu(dw, st, st.last_hidden, anchor_token, mtp_pos, /*compute_logits=*/true, ws, stream);
  st.mtp_warmed_pos = std::max(st.mtp_warmed_pos, mtp_pos + 1);

  Glm5NextMtpDraftResult res;
  res.logits.resize(static_cast<size_t>(g.vocab_size));
  HIP_OK(hipMemcpyAsync(res.logits.data(), ws.logits, res.logits.size() * sizeof(float), hipMemcpyDeviceToHost, stream));
  HIP_OK(hipStreamSynchronize(stream));

  int best = 0;
  float best_v = res.logits[0];
  for (int i = 1; i < g.vocab_size; ++i) {
    if (res.logits[static_cast<size_t>(i)] > best_v) {
      best_v = res.logits[static_cast<size_t>(i)];
      best = i;
    }
  }
  res.draft_token = best;
  return res;
}

}  // namespace crucible::glm5next
