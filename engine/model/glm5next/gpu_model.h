// Production-speed zero-sync GPU forward orchestrator for GLM-5.3-Flash (glm5_next):
//   - BF16 token embedding + validated multimodal vision embedding splice (image_slot_map)
//   - 4-stream mHC expansion/collapse across hybrid 34 BF16-KDA + 11 NoPE FP8-MLA / BF16-DSA layers
//   - Device-side DSA top-K block selection + lockstep incremental kpool=4 compression (ZERO mid-layer host sync!)
//   - Device-routed fused Top-K MoE EXL3 dispatch (gate+up+SwiGLU+down_in + down+combine, ZERO router D2H sync!)
//   - Native Wave32 WMMA prefill GEMM (T >= 8) + batched multi-slot concurrent decode (shared 101.3 GiB weight reads!)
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
#include <cstdio>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace crucible::glm5next {

static_assert(sizeof(Glm5NextDsaRadixScratch) <= 4096u, "Glm5NextDsaRadixScratch exceeds workspace reservation");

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

// Fills contiguous DSA RoPE position vectors on device (eliminates H2D position copies/syncs in MLA layers).
// Grid: ceil((T * idx_h) / 256), Block: 256 threads.
__global__ void __launch_bounds__(256) Glm5NextFillDsaPositionsKernel(
    int pos0, int T, int idx_h, int* __restrict__ out_kpos_t, int* __restrict__ out_qpos_txh) {
  const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (idx < T && out_kpos_t) out_kpos_t[idx] = pos0 + idx;
  if (idx < T * idx_h && out_qpos_txh) out_qpos_txh[idx] = pos0 + (idx / idx_h);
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

  __shared__ float s_rq[4];
  __shared__ float s_rk[4];
  float acc_q = 0.0f;
  float acc_k = 0.0f;
  for (int d = tid; d < head_dim; d += 128) {
    const float qv = sq[d];
    const float kv = sk[d];
    acc_q = fmaf(qv, qv, acc_q);
    acc_k = fmaf(kv, kv, acc_k);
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
    const float tq = s_rq[0] + s_rq[1] + s_rq[2] + s_rq[3];
    const float tk = s_rk[0] + s_rk[1] + s_rk[2] + s_rk[3];
    s_rq[0] = rsqrtf(tq + eps);
    s_rk[0] = rsqrtf(tk + eps);
    const size_t bh = static_cast<size_t>(t) * static_cast<size_t>(n_heads) + static_cast<size_t>(h);
    out_beta_txh[bh] = 1.0f / (1.0f + expf(-beta_raw_txh[bh]));
  }
  __syncthreads();
  const float iq = s_rq[0];
  const float ik = s_rk[0];
  const size_t dst = (static_cast<size_t>(t) * static_cast<size_t>(n_heads) + static_cast<size_t>(h)) *
                     static_cast<size_t>(head_dim);
  for (int d = tid; d < head_dim; d += 128) {
    out_q_txhxd[dst + d] = sq[d] * iq;
    out_k_txhxd[dst + d] = sk[d] * ik;
    out_v_txhxd[dst + d] = sv[d];
  }
}

// KDA output norm (per-head RMSNorm) + sigmoid output gate g (modeling_glm5_next.py:379, 391):
//   out[t, h, d] = RMSNorm_d(attn_out[t, h], o_norm) * sigmoid(g[t, h, d]).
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

  __shared__ float s_red[4];
  float sq = 0.0f;
  for (int d = tid; d < head_dim; d += 128) {
    const float v = row[d];
    sq = fmaf(v, v, sq);
  }
  for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor(sq, o, 32);
  if (lane == 0) s_red[warp] = sq;
  __syncthreads();
  if (tid == 0) {
    const float tot = s_red[0] + s_red[1] + s_red[2] + s_red[3];
    s_red[0] = rsqrtf(tot / static_cast<float>(head_dim) + eps);
  }
  __syncthreads();
  const float inv = s_red[0];
  for (int d = tid; d < head_dim; d += 128) {
    const float w = o_norm ? (o_norm_per_head ? o_norm[d] : o_norm[static_cast<size_t>(h) * head_dim + d]) : 1.0f;
    const float sig = 1.0f / (1.0f + expf(-grow[d]));
    row[d] = (row[d] * inv * w) * sig;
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
// Orchestrator helpers (text trunk + MLA/DSA + fused MoE + MTP + Vision)
// ---------------------------------------------------------------------------

namespace detail {

template <class T>
inline void CopyHostToDeviceSync(T* dst, const T* src, size_t count, hipStream_t stream) {
  if (count == 0) return;
  HIP_OK(hipMemcpyAsync(dst, src, count * sizeof(T), hipMemcpyHostToDevice, stream));
  HIP_OK(hipStreamSynchronize(stream));
}

// Opt-in hipEvent profiler enabled ONLY when compiled with -DGLM5NEXT_HIP_PROFILE=1 (zero overhead & zero env switches).
struct Glm5NextStepProfiler {
#ifdef GLM5NEXT_HIP_PROFILE
  static constexpr bool on = true;
#else
  static constexpr bool on = false;
#endif
  hipStream_t stream = nullptr;
  hipEvent_t e0 = nullptr;
  hipEvent_t e1 = nullptr;
  double mhc_ms = 0.0;
  double mhc_dyn_ms = 0.0;
  double mhc_sink_ms = 0.0;
  double mhc_post_ms = 0.0;
  double kda_ms = 0.0;
  double kda_qkv_ms = 0.0;
  double kda_conv_ms = 0.0;
  double kda_fga_ms = 0.0;
  double kda_l2_ms = 0.0;
  double kda_fbgb_ms = 0.0;
  double kda_rec_ms = 0.0;
  double kda_o_ms = 0.0;
  double mla_ms = 0.0;
  double mla_proj_ms = 0.0;
  double mla_idx_ms = 0.0;
  double mla_abs_ms = 0.0;
  double mla_attn_ms = 0.0;
  double mla_unabs_ms = 0.0;
  double mla_o_ms = 0.0;
  double dense_ms = 0.0;
  double moe_ms = 0.0;
  double moe_router_ms = 0.0;
  double moe_shared_ms = 0.0;
  double moe_in_ms = 0.0;
  double moe_gu_ms = 0.0;
  double moe_mid_ms = 0.0;
  double moe_dn_ms = 0.0;
  double moe_comb_ms = 0.0;
  double head_ms = 0.0;
  double mtp_ms = 0.0;

  explicit Glm5NextStepProfiler(hipStream_t s) : stream(s) {
    if constexpr (on) {
      (void)hipEventCreate(&e0);
      (void)hipEventCreate(&e1);
    }
  }
  ~Glm5NextStepProfiler() {
    if constexpr (on) {
      if (e0) (void)hipEventDestroy(e0);
      if (e1) (void)hipEventDestroy(e1);
    }
  }
  void Start() {
    if constexpr (on) (void)hipEventRecord(e0, stream);
  }
  void Stop(double& bucket) {
    if constexpr (on) {
      (void)hipEventRecord(e1, stream);
      (void)hipEventSynchronize(e1);
      float ms = 0.0f;
      (void)hipEventElapsedTime(&ms, e0, e1);
      bucket += static_cast<double>(ms);
    } else {
      (void)bucket;
    }
  }
  void Print(const char* tag, int T, int pos0) const {
    if constexpr (on) {
      const double tot = mhc_ms + kda_ms + mla_ms + dense_ms + moe_ms + head_ms + mtp_ms;
      std::fprintf(stderr,
                   "[glm5next-prof] %s T=%d pos=%d total=%.2fms | mHC=%.2f KDA=%.2f MLA=%.2f Dense=%.2f MoE=%.2f Head=%.2f MTP=%.2f\n",
                   tag, T, pos0, tot, mhc_ms, kda_ms, mla_ms, dense_ms, moe_ms, head_ms, mtp_ms);
      std::fprintf(stderr,
                   "  mHC(dyn=%.2f sink=%.2f post=%.2f) | MoE(rtr=%.2f sh=%.2f in=%.2f gu=%.2f mid=%.2f dn=%.2f cmb=%.2f)\n",
                   mhc_dyn_ms, mhc_sink_ms, mhc_post_ms, moe_router_ms, moe_shared_ms, moe_in_ms, moe_gu_ms, moe_mid_ms,
                   moe_dn_ms, moe_comb_ms);
      std::fprintf(stderr,
                   "  KDA(qkv=%.2f conv=%.2f fga=%.2f l2=%.2f fbgb=%.2f rec=%.2f o=%.2f) | MLA(proj=%.2f idx=%.2f abs=%.2f attn=%.2f unabs=%.2f o=%.2f)\n",
                   kda_qkv_ms, kda_conv_ms, kda_fga_ms, kda_l2_ms, kda_fbgb_ms, kda_rec_ms, kda_o_ms, mla_proj_ms,
                   mla_idx_ms, mla_abs_ms, mla_attn_ms, mla_unabs_ms, mla_o_ms);
    } else {
      (void)tag;
      (void)T;
      (void)pos0;
    }
  }
};

// Multi-CU F16 mHC dynamic coefficients + fused PreMix + RmsNorm (2 launches instead of 4; zero sub_in DRAM trip!).
// Uses IDENTICAL S = 2 for exact_decode (AR, MTP1/MTP3, and concurrent batched verify up to B=4, spec=3 -> T_tot=16)
// and T <= 15 (M*H >= 4096) so decode/verify stays 100% bit-exact!
// For T >= 16 prefill (!exact_decode), uses 8-token-tiled single-pass F16 kernel.
inline void LaunchMhcPreMixNormFast(const float* streams, const Glm5NextDeviceMhcWeights& hc, const float* norm_w,
                                    int T, int M, int H, int sinkhorn_iters, float hc_eps, float rms_eps,
                                    Glm5NextDeviceWorkspace& ws, hipStream_t stream, bool exact_decode = false,
                                    Glm5NextStepProfiler* prof = nullptr) {
  const int out_d = 2 * M + M * M;
  if (exact_decode || T <= 15) {
    const int S = (M * H >= 4096) ? 2 : 1;
    const dim3 pgrid(static_cast<unsigned>(out_d + 1), static_cast<unsigned>((T + 3) / 4), static_cast<unsigned>(S));
    if (prof) prof->Start();
    hipLaunchKernelGGL(Glm5NextMhcProjectDotF16Kernel, pgrid, dim3(256), 0, stream, streams, hc.fn_f16, T, M, H, S,
                       rms_eps, ws.mhc_raw_part, ws.mhc_inv_rms);
    if (prof) prof->Stop(prof->mhc_dyn_ms);
    if (prof) prof->Start();
    hipLaunchKernelGGL(Glm5NextMhcSinkhornPreMixNormKernel, dim3(static_cast<unsigned>(T)), dim3(256), 0, stream,
                       streams, ws.mhc_raw_part, ws.mhc_inv_rms, hc.scale, hc.base, norm_w, T, M, H, S, sinkhorn_iters,
                       hc_eps, rms_eps, ws.h_pre, ws.h_post, ws.h_res, ws.sub_norm);
    if (prof) prof->Stop(prof->mhc_sink_ms);
  } else if (out_d <= 24) {
    // 8-token-tiled single-pass prefill mHC: reads streams ONCE + hc_fn_f16 ONCE per 8 tokens (faster than WMMA at 2K!).
    if (prof) prof->Start();
    hipLaunchKernelGGL(Glm5NextMhcDynamicCoeffsF16SinglePassKernel, dim3(static_cast<unsigned>((T + 7) / 8)), dim3(256),
                       0, stream, streams, hc.fn_f16, T, M, H, rms_eps, ws.mhc_raw_part, ws.mhc_inv_rms);
    if (prof) prof->Stop(prof->mhc_dyn_ms);
    if (prof) prof->Start();
    hipLaunchKernelGGL(Glm5NextMhcSinkhornPreMixNormKernel, dim3(static_cast<unsigned>(T)), dim3(256), 0, stream,
                       streams, ws.mhc_raw_part, ws.mhc_inv_rms, hc.scale, hc.base, norm_w, T, M, H, 1, sinkhorn_iters,
                       hc_eps, rms_eps, ws.h_pre, ws.h_post, ws.h_res, ws.sub_norm);
    if (prof) prof->Stop(prof->mhc_sink_ms);
  } else {
    const dim3 pgrid(static_cast<unsigned>(out_d + 1), static_cast<unsigned>((T + 15) / 16));
    if (prof) prof->Start();
    hipLaunchKernelGGL(Glm5NextMhcProjectDotF16PrefillKernel, pgrid, dim3(256), 0, stream, streams, hc.fn_f16, T, M, H,
                       rms_eps, ws.mhc_raw_part, ws.mhc_inv_rms);
    if (prof) prof->Stop(prof->mhc_dyn_ms);
    if (prof) prof->Start();
    hipLaunchKernelGGL(Glm5NextMhcSinkhornPreMixNormKernel, dim3(static_cast<unsigned>(T)), dim3(256), 0, stream,
                       streams, ws.mhc_raw_part, ws.mhc_inv_rms, hc.scale, hc.base, norm_w, T, M, H, 1, sinkhorn_iters,
                       hc_eps, rms_eps, ws.h_pre, ws.h_post, ws.h_res, ws.sub_norm);
    if (prof) prof->Stop(prof->mhc_sink_ms);
  }
}

inline void LaunchMhcPostResUpdateFast(const float* cur_streams, const float* sub_out, const float* h_res,
                                       const float* h_post, int T, int M, int H, float* nxt_streams,
                                       hipStream_t stream) {
  hipLaunchKernelGGL(Glm5NextMhcPostResUpdateKernel, dim3(static_cast<unsigned>(T * M)), dim3(256), 0, stream,
                     cur_streams, sub_out, h_res, h_post, T, M, H, nxt_streams);
}

inline void LaunchLinearF16Fast(const __half* w_f16, const float* x_txi, int T, int out_dim, int in_dim,
                                float* out_txo, hipStream_t stream) {
  if (T >= 32 && (in_dim & 15) == 0) {
    const dim3 grid(static_cast<unsigned>((out_dim + 127) / 128), static_cast<unsigned>((T + 63) / 64));
    hipLaunchKernelGGL(Glm5NextLinearF16WmmaKernel, grid, dim3(256), 0, stream, w_f16, x_txi, T, out_dim, in_dim,
                       out_txo);
  } else {
    hipLaunchKernelGGL(Glm5NextLinearBiasF16Kernel,
                       dim3(static_cast<unsigned>((out_dim + 7) / 8), static_cast<unsigned>((T + 3) / 4)),
                       dim3(256), 0, stream, w_f16, nullptr, x_txi, T, out_dim, in_dim, out_txo);
  }
}

// Zero-sync device-routed fused MoE sublayer (handles K=2.5, K=3.5, K=2..8 EXL3 + Token-Grouped WMMA prefill + dense fallback).
inline void RunMoeSublayerGpu(const Glm5NextGeometry& g, const Glm5NextDeviceMoeWeights& moe, const float* d_in_txh,
                              int T, float* d_out_txh, Glm5NextDeviceWorkspace& ws, hipStream_t stream,
                              bool exact_decode = false, Glm5NextStepProfiler* prof = nullptr) {
  const int H = g.hidden_size;
  const int I = g.moe_intermediate_size;
  const int E = g.n_routed_experts;
  const int K = g.num_experts_per_tok;

  // 1. Router logits + sigmoid noaux_tc top-K selection (64x128 WMMA for T >= 32 prefill, 4-tok F16 for decode!).
  if (prof) prof->Start();
  if (!exact_decode && T >= 32 && (H & 15) == 0) {
    LaunchLinearF16Fast(moe.router_w_f16, d_in_txh, T, E, H, ws.router_logits, stream);
  } else if (!exact_decode && T >= 16) {
    hipLaunchKernelGGL(Glm5NextLinearBiasF16PrefillKernel,
                       dim3(static_cast<unsigned>((E + 7) / 8), static_cast<unsigned>((T + 15) / 16)),
                       dim3(256), 0, stream, moe.router_w_f16, nullptr, d_in_txh, T, E, H, ws.router_logits);
  } else {
    hipLaunchKernelGGL(Glm5NextLinearBiasF16Kernel,
                       dim3(static_cast<unsigned>((E + 7) / 8), static_cast<unsigned>((T + 3) / 4)),
                       dim3(256), 0, stream, moe.router_w_f16, nullptr, d_in_txh, T, E, H, ws.router_logits);
  }
  hipLaunchKernelGGL(Glm5NextMoeRouterNoAuxTcKernel, dim3(static_cast<unsigned>(T)), dim3(256), 0, stream,
                     ws.router_logits, moe.correction_bias, T, E, K, g.n_group, g.topk_group,
                     g.norm_topk_prob ? 1 : 0, g.routed_scaling_factor, ws.topk_ids, ws.topk_weights);
  if (prof) prof->Stop(prof->moe_router_ms);

  // 2. Ungated shared expert (fused 128-block gate+up single launch for T in {1, 2, 4} decode/verify, WMMA for prefill).
  const float* shared_ptr = nullptr;
  if (moe.has_shared) {
    if (prof) prof->Start();
    const int sw = g.n_shared_experts * I;
    const int sw_groups = sw / 128;
    const int a_blks = H / 16;
    const int split_s = (sw_groups <= 32 && (a_blks % 4) == 0 && ((a_blks / 4) % 8) == 0) ? 4 : 1;
    const size_t part_need = CheckedMulBytes(static_cast<size_t>(split_s) * static_cast<size_t>(T), static_cast<size_t>(sw));
    const size_t part_cap = std::max(
        (static_cast<size_t>(ws.moe_chunk_tokens) * static_cast<size_t>(std::max(1, K)) * static_cast<size_t>(I)) / 2u,
        static_cast<size_t>(std::min(ws.max_r, 16)) * static_cast<size_t>(std::max(1, K)) * 2u * static_cast<size_t>(I));
    const size_t lds_sh = CheckedMulBytes(static_cast<size_t>(T) * static_cast<size_t>(a_blks / split_s) * 8u, sizeof(uint32_t));
    const bool fused_sh_gu =
        ((T == 1 || T == 2 || T == 4) && moe.shared.gate.IsExl3() && moe.shared.up.IsExl3() &&
         !crucible::HalfDecodeK(moe.shared.gate.k) && !crucible::HalfDecodeK(moe.shared.up.k) &&
         !moe.shared.gate.bias && !moe.shared.up.bias && (H % 128) == 0 && (sw % 128) == 0 &&
         (((a_blks / split_s) & 7) == 0) && ws.exl3.done != nullptr &&
         static_cast<size_t>(2 * sw_groups) <= (ws.exl3.max_io / 128u) && part_need <= part_cap && lds_sh <= 49152u);
    if (fused_sh_gu) {
      const dim3 sh_grid(static_cast<unsigned>(sw_groups), static_cast<unsigned>(split_s), 2u);
      if (T == 4) {
        hipLaunchKernelGGL(Glm5NextSharedGateUpFusedGemvKernel<4>, sh_grid, dim3(256), lds_sh, stream,
                           moe.shared.gate.tiles, moe.shared.gate.suh, moe.shared.gate.svh, moe.shared.up.tiles,
                           moe.shared.up.suh, moe.shared.up.svh, d_in_txh, ws.moe_part_g, ws.moe_part_u, ws.exl3.done,
                           ws.mlp_g, ws.mlp_u, H, sw, moe.shared.gate.k, moe.shared.up.k, split_s);
      } else if (T == 2) {
        hipLaunchKernelGGL(Glm5NextSharedGateUpFusedGemvKernel<2>, sh_grid, dim3(256), lds_sh, stream,
                           moe.shared.gate.tiles, moe.shared.gate.suh, moe.shared.gate.svh, moe.shared.up.tiles,
                           moe.shared.up.suh, moe.shared.up.svh, d_in_txh, ws.moe_part_g, ws.moe_part_u, ws.exl3.done,
                           ws.mlp_g, ws.mlp_u, H, sw, moe.shared.gate.k, moe.shared.up.k, split_s);
      } else {
        hipLaunchKernelGGL(Glm5NextSharedGateUpFusedGemvKernel<1>, sh_grid, dim3(256), lds_sh, stream,
                           moe.shared.gate.tiles, moe.shared.gate.suh, moe.shared.gate.svh, moe.shared.up.tiles,
                           moe.shared.up.suh, moe.shared.up.svh, d_in_txh, ws.moe_part_g, ws.moe_part_u, ws.exl3.done,
                           ws.mlp_g, ws.mlp_u, H, sw, moe.shared.gate.k, moe.shared.up.k, split_s);
      }
    } else {
      LaunchGlm5NextLinear(moe.shared.gate, d_in_txh, T, sw, ws.mlp_g, ws.exl3, stream, exact_decode);
      LaunchGlm5NextLinear(moe.shared.up, d_in_txh, T, sw, ws.mlp_u, ws.exl3, stream, exact_decode);
    }
    const size_t total_sw = static_cast<size_t>(T) * static_cast<size_t>(sw);
    hipLaunchKernelGGL(Glm5NextClampedSwiGluKernel, dim3(static_cast<unsigned>((total_sw + 255u) / 256u)), dim3(256), 0,
                       stream, ws.mlp_g, ws.mlp_u, total_sw, g.swiglu_limit, ws.mlp_mid);
    LaunchGlm5NextLinear(moe.shared.down, ws.mlp_mid, T, H, ws.moe_shared_out, ws.exl3, stream, exact_decode);
    shared_ptr = ws.moe_shared_out;
    if (prof) prof->Stop(prof->moe_shared_ms);
  }

  // 3a. Zero-Sync Token-Grouped WMMA MoE Prefill (!exact_decode && T >= 16, T_chunk = 2048, RM = 8 (128 rows), FP16 partials!):
  //     Buckets tokens by expert ON DEVICE (ZERO D2H/H2D syncs across all 42 MoE layers!) and reads almost EVERY active
  //     expert's EXL3 matrix ONCE per 2048-token chunk via RDNA3.5 Wave32 WMMA tensor cores!
  auto wmma_ok_k = [](int k) noexcept { return (k >= 3 && k <= 8) || k == 25 || k == 35; };
  if (!exact_decode && T >= 16 && moe.all_experts_exl3 && moe.d_experts && (H % 128) == 0 && (I % 128) == 0) {
    bool all_wmma = true;
    for (int e = 0; e < E; ++e) {
      const auto& ex = moe.experts[static_cast<size_t>(e)];
      if (!wmma_ok_k(ex.gate.k) || !wmma_ok_k(ex.up.k) || !wmma_ok_k(ex.down.k)) {
        all_wmma = false;
        break;
      }
    }
    if (all_wmma) {
      const int chunk_cap = std::max(1, ws.moe_chunk_tokens);
      const int cap = kGlm5NextMaxMoeTasksPerBucket;
      for (int t0 = 0; t0 < T; t0 += chunk_cap) {
        const int tc = std::min(chunk_cap, T - t0);
        const int tk = tc * K;
        const int max_m_tiles = std::min(E, tk) + tk / 128;
        const int max_gu_tasks = max_m_tiles * (I / 128);
        const int max_dn_tasks = max_m_tiles * (H / 128);
        if (max_gu_tasks > cap || max_dn_tasks > cap) {
          throw std::runtime_error("glm5_next moe: grouped WMMA task bound exceeds workspace capacity");
        }
        const float* x_c = d_in_txh + static_cast<size_t>(t0) * static_cast<size_t>(H);
        const int* ids_c = ws.topk_ids + static_cast<size_t>(t0) * static_cast<size_t>(K);
        const float* wt_c = ws.topk_weights + static_cast<size_t>(t0) * static_cast<size_t>(K);
        const float* sh_c = shared_ptr ? (shared_ptr + static_cast<size_t>(t0) * static_cast<size_t>(H)) : nullptr;
        float* out_c = d_out_txh + static_cast<size_t>(t0) * static_cast<size_t>(H);

        // 1-block device task builder (ZERO host syncs!).
        if (prof) prof->Start();
        hipLaunchKernelGGL(Glm5NextMoeBuildGroupedTasksKernel, dim3(1), dim3(256), 0, stream, ids_c, moe.d_experts,
                           tc, K, E, H, I, cap, ws.moe_tok_of_row, ws.moe_exp_of_row, ws.moe_row_of_tk, ws.moe_tasks,
                           ws.moe_task_counts);

        const int* d_exp_starts = ws.moe_task_counts + 4;
        const int* d_exp_counts = ws.moe_task_counts + 4 + kMoeMaxExperts;

        // Direct packed WHT128+suh input for BOTH gate and up (zero PackExperts launches!).
        const int in_w = tk * (H / 128);
        hipLaunchKernelGGL(Glm5NextMoeGroupedInKernel, dim3(static_cast<unsigned>((in_w + 7) / 8)), dim3(256), 0,
                           stream, x_c, moe.d_experts, ws.moe_tok_of_row, ws.moe_exp_of_row, d_exp_starts, d_exp_counts,
                           tk, H, ws.moe_xh_g, ws.moe_xh_u);
        if (prof) prof->Stop(prof->moe_in_ms);

        // 8-wave RM=8 (128x128 tile!) live-windowed PACKED_X WMMA (CACHE=4 + PF=2) -> FP16 moe_part_g_h/u_h!
        if (prof) prof->Start();
        if (moe.has_half_experts) {
          hipLaunchKernelGGL(Glm5NextMoeGroupedWmmaHalfKernel, dim3(static_cast<unsigned>(max_gu_tasks)), dim3(256), 0,
                             stream, moe.d_experts, ws.moe_tasks, ws.moe_task_counts, ws.moe_xh_g, ws.moe_part_g_h, H,
                             I, 0);
        }
        if (moe.has_int_experts) {
          hipLaunchKernelGGL(Glm5NextMoeGroupedWmmaIntKernel, dim3(static_cast<unsigned>(max_gu_tasks)), dim3(128), 0,
                             stream, moe.d_experts, ws.moe_tasks + static_cast<size_t>(cap), ws.moe_task_counts + 1,
                             ws.moe_xh_g, ws.moe_part_g_h, H, I, 0);
        }

        if (moe.has_half_experts) {
          hipLaunchKernelGGL(Glm5NextMoeGroupedWmmaHalfKernel, dim3(static_cast<unsigned>(max_gu_tasks)), dim3(256), 0,
                             stream, moe.d_experts, ws.moe_tasks, ws.moe_task_counts, ws.moe_xh_u, ws.moe_part_u_h, H,
                             I, 1);
        }
        if (moe.has_int_experts) {
          hipLaunchKernelGGL(Glm5NextMoeGroupedWmmaIntKernel, dim3(static_cast<unsigned>(max_gu_tasks)), dim3(128), 0,
                             stream, moe.d_experts, ws.moe_tasks + static_cast<size_t>(cap), ws.moe_task_counts + 1,
                             ws.moe_xh_u, ws.moe_part_u_h, H, I, 1);
        }
        if (prof) prof->Stop(prof->moe_gu_ms);

        // Direct packed ClampedSwiGlu + down_in (zero PackExperts launch!).
        if (prof) prof->Start();
        const int mid_w = tk * (I / 128);
        hipLaunchKernelGGL(Glm5NextMoeGroupedMidKernel, dim3(static_cast<unsigned>((mid_w + 7) / 8)), dim3(256), 0,
                           stream, moe.d_experts, ws.moe_exp_of_row, d_exp_starts, d_exp_counts, ws.moe_part_g_h,
                           ws.moe_part_u_h, tk, I, g.swiglu_limit, ws.moe_xh_d);
        if (prof) prof->Stop(prof->moe_mid_ms);

        // 8-wave RM=8 live-windowed PACKED_X WMMA (CACHE=4 + PF=2) -> FP16 moe_part_d_h!
        if (prof) prof->Start();
        if (moe.has_half_experts) {
          hipLaunchKernelGGL(Glm5NextMoeGroupedWmmaHalfKernel, dim3(static_cast<unsigned>(max_dn_tasks)), dim3(256), 0,
                             stream, moe.d_experts, ws.moe_tasks + 2u * static_cast<size_t>(cap),
                             ws.moe_task_counts + 2, ws.moe_xh_d, ws.moe_part_d_h, I, H, 2);
        }
        if (moe.has_int_experts) {
          hipLaunchKernelGGL(Glm5NextMoeGroupedWmmaIntKernel, dim3(static_cast<unsigned>(max_dn_tasks)), dim3(128), 0,
                             stream, moe.d_experts, ws.moe_tasks + 3u * static_cast<size_t>(cap),
                             ws.moe_task_counts + 3, ws.moe_xh_d, ws.moe_part_d_h, I, H, 2);
        }
        if (prof) prof->Stop(prof->moe_dn_ms);

        if (prof) prof->Start();
        const int out_w = tc * (H / 128);
        hipLaunchKernelGGL(Glm5NextMoeGroupedCombineKernel, dim3(static_cast<unsigned>((out_w + 7) / 8)), dim3(256), 0,
                           stream, moe.d_experts, ids_c, wt_c, ws.moe_row_of_tk, ws.moe_part_d_h, sh_c, tc, K, H,
                           out_c);
        if (prof) prof->Stop(prof->moe_comb_ms);
      }
      HIP_OK(hipGetLastError());
      return;
    }
  }

  // 3b. High-occupancy device-routed EXL3 GEMV dispatch (decode/verify + fallback for non-WMMA experts like k==2):
  //     ZERO D2H router sync, 68 VGPRs, 0 B static LDS, bounded strictly by ws.moe_fp32_part_tk_cap!
  if (moe.all_experts_exl3 && moe.d_experts && (H % 128) == 0 && (I % 128) == 0) {
    auto pick_moe_split = [&](int in_d, int tc_cur) -> int {
      const int a_blks = in_d / 16;
      const int tc_ref = std::max(tc_cur, 4);
      const size_t lds_s1_4 = CheckedMulBytes(static_cast<size_t>(4) * static_cast<size_t>(a_blks) * 8u, sizeof(uint32_t));
      // Prefer S=1 whenever 4 rows fit in 32 KiB (0 B static LDS -> 2 WGs/CU, zero partial doubling, 100% bit-exact!).
      if (lds_s1_4 <= 32768u) return 1;
      if (ws.moe_chunk_tokens >= tc_ref * 2 && (a_blks % 2) == 0 && ((a_blks / 2) % 8) == 0) return 2;
      return 1;
    };
    const int s_max = std::max(pick_moe_split(H, 1), pick_moe_split(I, 1));
    const size_t fp32_cap = ws.moe_fp32_part_tk_cap;
    const int fp32_max_tokens = std::max(
        1, static_cast<int>(fp32_cap / std::max<size_t>(1u, static_cast<size_t>(K) * static_cast<size_t>(s_max))));
    int chunk_cap = std::min(std::max(1, ws.moe_chunk_tokens), fp32_max_tokens);
    if (exact_decode && T > kGlm5NextMoeDedupMaxTokens && kGlm5NextMoeDedupMaxTokens <= chunk_cap) {
      chunk_cap = kGlm5NextMoeDedupMaxTokens;
    }
    for (int t0 = 0; t0 < T; t0 += chunk_cap) {
      const int tc = std::min(chunk_cap, T - t0);
      const int tk = tc * K;
      const int s_gu = pick_moe_split(H, tc);
      const int s_dn = pick_moe_split(I, tc);
      if (static_cast<size_t>(tk) * static_cast<size_t>(std::max(s_gu, s_dn)) > fp32_cap) {
        throw std::runtime_error("glm5_next moe: FP32 partial rows exceed workspace capacity");
      }
      const size_t lds_h = CheckedMulBytes(static_cast<size_t>((H / 16) / s_gu) * 8u, sizeof(uint32_t));
      const size_t lds_i = CheckedMulBytes(static_cast<size_t>((I / 16) / s_dn) * 8u, sizeof(uint32_t));
      if (lds_h > 49152u || lds_i > 49152u) {
        throw std::invalid_argument("glm5_next moe: EXL3 GEMV input LDS exceeds 48 KiB");
      }
      const float* x_c = d_in_txh + static_cast<size_t>(t0) * static_cast<size_t>(H);
      const int* ids_c = ws.topk_ids + static_cast<size_t>(t0) * static_cast<size_t>(K);
      const float* wt_c = ws.topk_weights + static_cast<size_t>(t0) * static_cast<size_t>(K);
      const float* sh_c = shared_ptr ? (shared_ptr + static_cast<size_t>(t0) * static_cast<size_t>(H)) : nullptr;
      float* out_c = d_out_txh + static_cast<size_t>(t0) * static_cast<size_t>(H);

      // Stage 1a: Fused gate+up input WHT128+suh.
      if (prof) prof->Start();
      const int in_w = tk * (H / 128);
      hipLaunchKernelGGL(Glm5NextMoeExl3InKernel, dim3(static_cast<unsigned>((in_w + 7) / 8)), dim3(256), 0, stream,
                         x_c, moe.d_experts, ids_c, tc, K, H, ws.moe_xh_g, ws.moe_xh_u);

      // Device-side expert deduplication for T in 2..16 (MTP1, MTP3, CONC_2, CONC_4, CONC_4+MTP3):
      // uses identical K-split s_gu/s_dn as T=1 -> 100% bit-exact AR == M1 == M3.
      // Glm5NextMoeDedupHalfGemvKernel reserves 22,528 B static LDS (s_wt + s_xs), leaving <= 43,008 B dynamic LDS
      // when (span & 15) != 0 (0 B dynamic LDS when (span & 15) == 0); cap dynamic LDS at 40 KiB for half experts.
      const int max_r_dedup = (tc >= 3) ? 4 : tc;
      const size_t lds_h_dedup =
          CheckedMulBytes(static_cast<size_t>(max_r_dedup) * static_cast<size_t>((H / 16) / s_gu) * 8u, sizeof(uint32_t));
      const size_t lds_i_dedup =
          CheckedMulBytes(static_cast<size_t>(max_r_dedup) * static_cast<size_t>((I / 16) / s_dn) * 8u, sizeof(uint32_t));
      const size_t lds_h_dedup_half = ((((H / 16) / s_gu) & 15) == 0) ? 0u : lds_h_dedup;
      const size_t lds_i_dedup_half = ((((I / 16) / s_dn) & 15) == 0) ? 0u : lds_i_dedup;
      const bool use_dedup =
          (tc >= 2 && tc <= kGlm5NextMoeDedupMaxTokens && tk <= kGlm5NextMoeDedupMaxBuckets &&
           (!moe.has_int_experts || (lds_h_dedup <= 49152u && lds_i_dedup <= 49152u)) &&
           (!moe.has_half_experts || (lds_h_dedup_half <= 40960u && lds_i_dedup_half <= 40960u)));

      if (use_dedup) {
        hipLaunchKernelGGL(Glm5NextMoeDedupSmallBatchKernel, dim3(1), dim3(64), 0, stream, ids_c, tk,
                           ws.moe_dedup_buckets, ws.moe_dedup_count);
        if (prof) prof->Stop(prof->moe_in_ms);
        if (prof) prof->Start();
        const dim3 gu_grid(static_cast<unsigned>(I / 128), static_cast<unsigned>(tk * s_gu), 2u);
        if (moe.has_half_experts) {
          hipLaunchKernelGGL(Glm5NextMoeDedupHalfGemvKernel, gu_grid, dim3(256), lds_h_dedup_half, stream, moe.d_experts,
                             ws.moe_dedup_buckets, ws.moe_dedup_count, ws.moe_xh_g, ws.moe_xh_u, ws.moe_part_g,
                             ws.moe_part_u, H, I, 0, s_gu);
        }
        if (moe.has_int_experts) {
          hipLaunchKernelGGL(Glm5NextMoeDedupIntGemvKernel, gu_grid, dim3(256), lds_h_dedup, stream, moe.d_experts,
                             ws.moe_dedup_buckets, ws.moe_dedup_count, ws.moe_xh_g, ws.moe_xh_u, ws.moe_part_g,
                             ws.moe_part_u, H, I, 0, s_gu);
        }
        if (prof) prof->Stop(prof->moe_gu_ms);
      } else {
        if (prof) prof->Stop(prof->moe_in_ms);
        if (prof) prof->Start();
        // Stage 1b: Fused gate (z=0) + up (z=1) EXL3 GEMV across all active experts with K-split s_gu.
        const dim3 gu_grid(static_cast<unsigned>(I / 128), static_cast<unsigned>(tk * s_gu), 2u);
        if (moe.has_half_experts) {
          hipLaunchKernelGGL(Glm5NextMoeExl3HalfGemvKernel, gu_grid, dim3(256), lds_h, stream, moe.d_experts, ids_c,
                             ws.moe_xh_g, ws.moe_xh_u, ws.moe_part_g, ws.moe_part_u, H, I, 0, s_gu);
        }
        if (moe.has_int_experts) {
          hipLaunchKernelGGL(Glm5NextMoeExl3IntGemvKernel, gu_grid, dim3(256), lds_h, stream, moe.d_experts, ids_c,
                             ws.moe_xh_g, ws.moe_xh_u, ws.moe_part_g, ws.moe_part_u, H, I, 0, s_gu);
        }
        if (prof) prof->Stop(prof->moe_gu_ms);
      }

      // Stage 1c: Fused gate_out + up_out (K-split s_gu) + ClampedSwiGlu + down_in (no intermediate DRAM store!).
      if (prof) prof->Start();
      const int mid_w = tk * (I / 128);
      hipLaunchKernelGGL(Glm5NextMoeOutSwiGluDownInKernel, dim3(static_cast<unsigned>((mid_w + 7) / 8)), dim3(256), 0,
                         stream, moe.d_experts, ids_c, ws.moe_part_g, ws.moe_part_u, tc, K, I, g.swiglu_limit,
                         ws.moe_xh_d, s_gu);
      if (prof) prof->Stop(prof->moe_mid_ms);

      // Stage 2a: Routed down_proj EXL3 GEMV across all active experts with K-split s_dn.
      if (prof) prof->Start();
      const dim3 dn_grid(static_cast<unsigned>(H / 128), static_cast<unsigned>(tk * s_dn), 1u);
      if (use_dedup) {
        if (moe.has_half_experts) {
          hipLaunchKernelGGL(Glm5NextMoeDedupHalfGemvKernel, dn_grid, dim3(256), lds_i_dedup_half, stream, moe.d_experts,
                             ws.moe_dedup_buckets, ws.moe_dedup_count, ws.moe_xh_d, ws.moe_xh_d, ws.moe_part_d,
                             ws.moe_part_d, I, H, 1, s_dn);
        }
        if (moe.has_int_experts) {
          hipLaunchKernelGGL(Glm5NextMoeDedupIntGemvKernel, dn_grid, dim3(256), lds_i_dedup, stream, moe.d_experts,
                             ws.moe_dedup_buckets, ws.moe_dedup_count, ws.moe_xh_d, ws.moe_xh_d, ws.moe_part_d,
                             ws.moe_part_d, I, H, 1, s_dn);
        }
      } else {
        if (moe.has_half_experts) {
          hipLaunchKernelGGL(Glm5NextMoeExl3HalfGemvKernel, dn_grid, dim3(256), lds_i, stream, moe.d_experts, ids_c,
                             ws.moe_xh_d, ws.moe_xh_d, ws.moe_part_d, ws.moe_part_d, I, H, 1, s_dn);
        }
        if (moe.has_int_experts) {
          hipLaunchKernelGGL(Glm5NextMoeExl3IntGemvKernel, dn_grid, dim3(256), lds_i, stream, moe.d_experts, ids_c,
                             ws.moe_xh_d, ws.moe_xh_d, ws.moe_part_d, ws.moe_part_d, I, H, 1, s_dn);
        }
      }
      if (prof) prof->Stop(prof->moe_dn_ms);

      // Stage 2b: Fused down_out (K-split s_dn) + weighted accumulate + shared_out -> out_c.
      if (prof) prof->Start();
      const int out_w = tc * (H / 128);
      hipLaunchKernelGGL(Glm5NextMoeDownOutCombineKernel, dim3(static_cast<unsigned>((out_w + 7) / 8)), dim3(256), 0,
                         stream, moe.d_experts, ids_c, wt_c, ws.moe_part_d, sh_c, tc, K, H, out_c, s_dn);
      if (prof) prof->Stop(prof->moe_comb_ms);
    }
    HIP_OK(hipGetLastError());
    return;
  }

  // Dense FP32 fallback (for non-EXL3 synthetic tests).
  std::vector<int> h_ids(static_cast<size_t>(T) * static_cast<size_t>(K));
  HIP_OK(hipMemcpyAsync(h_ids.data(), ws.topk_ids, h_ids.size() * sizeof(int), hipMemcpyDeviceToHost, stream));
  HIP_OK(hipStreamSynchronize(stream));
  float* d_routed = nullptr;
  HIP_OK(hipMalloc(&d_routed, CheckedMul3(static_cast<size_t>(T), static_cast<size_t>(K), static_cast<size_t>(H)) *
                                  sizeof(float)));
  struct Guard {
    float* p;
    ~Guard() {
      if (p) (void)hipFree(p);
    }
  } guard{d_routed};
  for (int t = 0; t < T; ++t) {
    const float* xt = d_in_txh + static_cast<size_t>(t) * static_cast<size_t>(H);
    for (int k = 0; k < K; ++k) {
      const int e = h_ids[static_cast<size_t>(t) * static_cast<size_t>(K) + static_cast<size_t>(k)];
      const auto& ex = moe.experts[static_cast<size_t>(e)];
      LaunchGlm5NextLinear(ex.gate, xt, 1, I, ws.mlp_g, ws.exl3, stream);
      LaunchGlm5NextLinear(ex.up, xt, 1, I, ws.mlp_u, ws.exl3, stream);
      hipLaunchKernelGGL(Glm5NextClampedSwiGluKernel, dim3(static_cast<unsigned>((I + 255) / 256)), dim3(256), 0, stream,
                         ws.mlp_g, ws.mlp_u, static_cast<size_t>(I), g.swiglu_limit, ws.mlp_mid);
      float* dst = d_routed +
                   (static_cast<size_t>(t) * static_cast<size_t>(K) + static_cast<size_t>(k)) * static_cast<size_t>(H);
      LaunchGlm5NextLinear(ex.down, ws.mlp_mid, 1, H, dst, ws.exl3, stream);
    }
  }
  hipLaunchKernelGGL(Glm5NextMoeCombineKernel, dim3(static_cast<unsigned>(T)), dim3(256), 0, stream, d_routed,
                     ws.topk_weights, shared_ptr, T, K, H, d_out_txh);
  HIP_OK(hipStreamSynchronize(stream));
}

// Runs NoPE MLA + lockstep incremental BF16 kpool=4 DSA Lightning Indexer with DEVICE-SIDE top-K selection.
// ZERO host syncs, ZERO D2H/H2D round-trips!
inline void RunMlaDsaSublayerGpu(const Glm5NextGeometry& g, const Glm5NextDeviceMlaWeights& mla,
                                 Glm5NextMlaSlotState& slot, const Glm5NextMlaSlotState* shared_idx_slot, int pos0,
                                 const float* d_in_txh, int T, float* d_out_txh, Glm5NextDeviceWorkspace& ws,
                                 hipStream_t stream, const Glm5NextKdaRollbackBuffer* verify_snap = nullptr,
                                 size_t layer_idx = 0, bool use_dev_pos = false, int slot_max_ctx = 0,
                                 Glm5NextStepProfiler* prof = nullptr) {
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
  if (prof) prof->Start();
  LaunchGlm5NextLinear(mla.q_a_proj, d_in_txh, T, Qr, ws.mla_q_lora, ws.exl3, stream);
  hipLaunchKernelGGL(Glm5NextRmsNormKernel, dim3(static_cast<unsigned>(T)), dim3(256), 0, stream,
                     ws.mla_q_lora, mla.q_a_norm, T, Qr, g.rms_norm_eps, ws.mla_q_lora);
  LaunchGlm5NextLinear(mla.q_b_proj, ws.mla_q_lora, T, g.MlaQWidth(), ws.mla_q, ws.exl3, stream);

  LaunchGlm5NextLinear(mla.kv_a_proj, d_in_txh, T, R, ws.mla_c_kv, ws.exl3, stream);
  hipLaunchKernelGGL(Glm5NextRmsNormKernel, dim3(static_cast<unsigned>(T)), dim3(256), 0, stream,
                     ws.mla_c_kv, mla.kv_a_norm, T, R, g.rms_norm_eps, ws.mla_c_kv);
  if (use_dev_pos) {
    hipLaunchKernelGGL(Glm5NextFp8LatentQuantAtPosKernel, dim3(static_cast<unsigned>(T)), dim3(256), 0, stream,
                       ws.mla_c_kv, ws.d_positions, T, R, slot.latent_kv_fp8, slot.latent_kv_scale);
  } else {
    hipLaunchKernelGGL(Glm5NextFp8LatentQuantKernel, dim3(static_cast<unsigned>(T)), dim3(256), 0, stream,
                       ws.mla_c_kv, T, R, slot.latent_kv_fp8 + static_cast<size_t>(pos0) * static_cast<size_t>(R),
                       slot.latent_kv_scale + pos0);
  }
  if (prof) prof->Stop(prof->mla_proj_ms);

  // 2. DSA Lightning Indexer projections (NoPE per modeling_glm5_next.py:378-380: NO RoPE when qk_rope_head_dim == 0).
  if (prof) prof->Start();
  LaunchGlm5NextLinear(mla.idx_wq_b, ws.mla_q_lora, T, g.IndexerQWidth(), ws.dsa_q_idx, ws.exl3, stream);
  LaunchLinearF16Fast(mla.idx_weights_proj_f16, d_in_txh, T, idx_h, H, ws.dsa_weights, stream);

  if (!shared_idx_slot) {
    LaunchLinearF16Fast(mla.idx_wk_f16, d_in_txh, T, idx_d, H, ws.dsa_k_tmp, stream);
    hipLaunchKernelGGL(Glm5NextLayerNormKernel, dim3(static_cast<unsigned>(T)), dim3(256), 0, stream,
                       ws.dsa_k_tmp, mla.idx_k_norm_w, mla.idx_k_norm_b, T, idx_d, 1e-6f, ws.dsa_k_tmp);
    LaunchLinearF16Fast(mla.idx_compress_gate_f16, d_in_txh, T, idx_d, H, ws.dsa_gate_tmp, stream);
  }
  if (g.qk_rope_head_dim > 0) {
    const int total_q_heads = T * idx_h;
    hipLaunchKernelGGL(Glm5NextFillDsaPositionsKernel,
                       dim3(static_cast<unsigned>((std::max(T, total_q_heads) + 255) / 256)), dim3(256), 0, stream,
                       pos0, T, idx_h, ws.d_positions, ws.d_qpos);
    if (!shared_idx_slot) {
      hipLaunchKernelGGL(Glm5NextDsaInterleavedRopeKernel, dim3(static_cast<unsigned>(T)), dim3(128), 0, stream,
                         ws.dsa_k_tmp, ws.d_positions, T, idx_d, g.indexer_rope_theta);
    }
    hipLaunchKernelGGL(Glm5NextDsaInterleavedRopeKernel, dim3(static_cast<unsigned>(total_q_heads)), dim3(128), 0,
                       stream, ws.dsa_q_idx, ws.d_qpos, total_q_heads, idx_d, g.indexer_rope_theta);
  }
  if (prof) prof->Stop(prof->mla_idx_ms);

  const uint16_t* active_kpool = shared_idx_slot ? shared_idx_slot->idx_kpool_bf16 : slot.idx_kpool_bf16;

  // 3. Batched chunked MLA/DSA prefill (T >= 8, matching WMMA threshold so spec=3 T=4 verify uses exact decode kernel!).
  const bool can_batch_mla =
      (T >= 8 && (pos0 + T <= g.index_topk || g.index_kpool_always_select_tail || shared_idx_slot != nullptr));
  if (can_batch_mla) {
    if (!shared_idx_slot) {
      const int first_blk = pos0 / kpool;
      const int last_blk = (pos0 + T - 1) / kpool;
      const int n_blks = last_blk - first_blk + 1;
      hipLaunchKernelGGL(Glm5NextDsaUpdateKpoolBatchKernel, dim3(static_cast<unsigned>(n_blks)), dim3(128), 0, stream,
                         ws.dsa_k_tmp, ws.dsa_gate_tmp, mla.idx_compress_ape, pos0, T, kpool, idx_d, slot.idx_tail_k,
                         slot.idx_tail_gate, slot.idx_kpool_bf16);
      hipLaunchKernelGGL(Glm5NextDsaSaveTailKernel, dim3(1), dim3(128), 0, stream, ws.dsa_k_tmp, ws.dsa_gate_tmp, pos0,
                         T, kpool, idx_d, slot.idx_tail_k, slot.idx_tail_gate);
    }

    const int chunk_cap = std::max(1, ws.mla_prefill_chunk);
    for (int c0 = 0; c0 < T; c0 += chunk_cap) {
      const int tc = std::min(chunk_cap, T - c0);
      const float* q_c = ws.mla_q + static_cast<size_t>(c0) * static_cast<size_t>(g.MlaQWidth());
      float* out_c = ws.mla_attn_out + static_cast<size_t>(c0) * static_cast<size_t>(g.MlaVWidth());

      // Step 3a + 3b: 64-head Shared-KV FlashMLA (4x fewer FP8 KV decodes across 2K/8K/16K + direct BF16 q_abs + FP16 o_lat!)
      const bool use_64h_flash = (nh == 64 && R == 512 && (Dq % 16) == 0);
      const bool use_f16_olat = (use_64h_flash && (R % 16) == 0 && (Dv % 128) == 0);
      if (use_64h_flash) {
        uint16_t* qabs_bf16 = reinterpret_cast<uint16_t*>(ws.mla_q_abs);
        __half* olat_f16 = reinterpret_cast<__half*>(ws.mla_o_lat);
        if (prof) prof->Start();
        const dim3 abs_grid(static_cast<unsigned>(R / 128), static_cast<unsigned>((tc + 63) / 64),
                            static_cast<unsigned>(nh));
        hipLaunchKernelGGL(Glm5NextMlaAbsorbQWmmaBf16Kernel, abs_grid, dim3(256), 0, stream, q_c, mla.w_uk_f16, tc, nh,
                           Dq, R, qabs_bf16);
        if (prof) prof->Stop(prof->mla_abs_ms);
        if (prof) prof->Start();
        const size_t nh_r = static_cast<size_t>(nh) * static_cast<size_t>(R);
        if (pos0 + c0 + tc <= g.index_topk) {
          if (use_f16_olat) {
            hipLaunchKernelGGL(Glm5NextMlaFlash64HeadWmmaF16Kernel, dim3(static_cast<unsigned>(tc)), dim3(512), 0, stream,
                               qabs_bf16, slot.latent_kv_fp8, slot.latent_kv_scale, nullptr, nullptr, pos0 + c0, tc, 0,
                               Dq, olat_f16);
          } else {
            hipLaunchKernelGGL(Glm5NextMlaFlash64HeadWmmaKernel, dim3(static_cast<unsigned>(tc)), dim3(512), 0, stream,
                               qabs_bf16, slot.latent_kv_fp8, slot.latent_kv_scale, nullptr, nullptr, pos0 + c0, tc, 0,
                               Dq, ws.mla_o_lat);
          }
        } else {
          for (int q0 = 0; q0 < tc; q0 += kGlm5NextDsaScoreBatch) {
            const int qb = std::min(kGlm5NextDsaScoreBatch, tc - q0);
            const int bpos0 = pos0 + c0 + q0;
            if (bpos0 + qb <= g.index_topk) {
              if (use_f16_olat) {
                hipLaunchKernelGGL(Glm5NextMlaFlash64HeadWmmaF16Kernel, dim3(static_cast<unsigned>(qb)), dim3(512), 0,
                                   stream, qabs_bf16 + static_cast<size_t>(q0) * nh_r, slot.latent_kv_fp8,
                                   slot.latent_kv_scale, nullptr, nullptr, bpos0, qb, 0, Dq,
                                   olat_f16 + static_cast<size_t>(q0) * nh_r);
              } else {
                hipLaunchKernelGGL(Glm5NextMlaFlash64HeadWmmaKernel, dim3(static_cast<unsigned>(qb)), dim3(512), 0,
                                   stream, qabs_bf16 + static_cast<size_t>(q0) * nh_r, slot.latent_kv_fp8,
                                   slot.latent_kv_scale, nullptr, nullptr, bpos0, qb, 0, Dq,
                                   ws.mla_o_lat + static_cast<size_t>(q0) * nh_r);
              }
              continue;
            }
            const int max_seq = bpos0 + qb;
            const int max_n_blocks = (max_seq + kpool - 1) / kpool;
            if (idx_h == 32 && idx_d == 128) {
              const dim3 sc_grid(static_cast<unsigned>((max_n_blocks + 63) / 64), static_cast<unsigned>(qb));
              hipLaunchKernelGGL(Glm5NextDsaScoreBlocksWmmaBf16Kernel, sc_grid, dim3(256), 0, stream,
                                 ws.dsa_q_idx + static_cast<size_t>(c0 + q0) * static_cast<size_t>(g.IndexerQWidth()),
                                 ws.dsa_weights + static_cast<size_t>(c0 + q0) * static_cast<size_t>(idx_h), active_kpool,
                                 qb, bpos0, kpool, max_n_blocks, ws.dsa_score_stride, ws.dsa_block_scores);
            } else {
              hipLaunchKernelGGL(Glm5NextDsaScoreBlocksBatchBf16Kernel, dim3(static_cast<unsigned>(max_n_blocks)),
                                 dim3(256), 0, stream,
                                 ws.dsa_q_idx + static_cast<size_t>(c0 + q0) * static_cast<size_t>(g.IndexerQWidth()),
                                 ws.dsa_weights + static_cast<size_t>(c0 + q0) * static_cast<size_t>(idx_h), active_kpool,
                                 qb, bpos0, kpool, max_n_blocks, ws.dsa_score_stride, idx_h, idx_d,
                                 ws.dsa_block_scores);
            }
            hipLaunchKernelGGL(Glm5NextDsaTopKSelectBatchKernel, dim3(static_cast<unsigned>(qb)), dim3(256), 0, stream,
                               ws.dsa_block_scores, ws.dsa_score_stride, qb, bpos0, kpool, g.index_topk,
                               g.index_kpool_always_select_tail ? 1 : 0, ws.dsa_sel_indices_batch, ws.dsa_n_sel_batch);
            if (use_f16_olat) {
              hipLaunchKernelGGL(Glm5NextMlaFlash64HeadWmmaF16Kernel, dim3(static_cast<unsigned>(qb)), dim3(512), 0,
                                 stream, qabs_bf16 + static_cast<size_t>(q0) * nh_r, slot.latent_kv_fp8,
                                 slot.latent_kv_scale, ws.dsa_sel_indices_batch, ws.dsa_n_sel_batch, bpos0, qb,
                                 g.index_topk, Dq, olat_f16 + static_cast<size_t>(q0) * nh_r);
            } else {
              hipLaunchKernelGGL(Glm5NextMlaFlash64HeadWmmaKernel, dim3(static_cast<unsigned>(qb)), dim3(512), 0, stream,
                                 qabs_bf16 + static_cast<size_t>(q0) * nh_r, slot.latent_kv_fp8, slot.latent_kv_scale,
                                 ws.dsa_sel_indices_batch, ws.dsa_n_sel_batch, bpos0, qb, g.index_topk, Dq,
                                 ws.mla_o_lat + static_cast<size_t>(q0) * nh_r);
            }
          }
        }
        if (prof) prof->Stop(prof->mla_attn_ms);
      } else {
        // Step 3a: Wave32 FP16 WMMA W_uk absorb -> ws.mla_q_abs [tc, nh, R] (fallback to F16 tiled on odd dims).
        if ((Dq % 16) == 0 && (R % 64) == 0) {
          const dim3 abs_grid(static_cast<unsigned>(R / 64), static_cast<unsigned>((tc + 31) / 32),
                              static_cast<unsigned>(nh));
          hipLaunchKernelGGL(Glm5NextMlaAbsorbQWmmaKernel, abs_grid, dim3(128), 0, stream, q_c, mla.w_uk_f16, tc, nh,
                             Dq, R, ws.mla_q_abs);
        } else {
          const dim3 abs_grid(static_cast<unsigned>((R + 127) / 128), static_cast<unsigned>((tc + 15) / 16),
                              static_cast<unsigned>(nh));
          hipLaunchKernelGGL(Glm5NextMlaAbsorbQBatchF16Kernel, abs_grid, dim3(128), 0, stream, q_c, mla.w_uk_f16, tc, nh,
                             Dq, R, ws.mla_q_abs);
        }

        // Step 3b: FlashMLA BF16 WMMA causal attention (<= index_topk) OR batched DSA + FlashMLA sparse (> index_topk)!
        const size_t nh_r = static_cast<size_t>(nh) * static_cast<size_t>(R);
        if (pos0 + c0 + tc <= g.index_topk) {
          if (R == 512) {
            hipLaunchKernelGGL(Glm5NextMlaFlashCausalWmmaKernel,
                               dim3(static_cast<unsigned>(nh), static_cast<unsigned>((tc + 15) / 16)), dim3(256), 0,
                               stream, ws.mla_q_abs, slot.latent_kv_fp8, slot.latent_kv_scale, pos0 + c0, tc, nh, Dq,
                               ws.mla_o_lat);
          } else {
            hipLaunchKernelGGL(Glm5NextMlaPrefillCausalLatentKernel,
                               dim3(static_cast<unsigned>(nh), static_cast<unsigned>(tc)), dim3(256), 0, stream,
                               ws.mla_q_abs, slot.latent_kv_fp8, slot.latent_kv_scale, pos0 + c0, tc, nh, Dq, R,
                               ws.mla_o_lat);
          }
        } else {
          for (int q0 = 0; q0 < tc; q0 += kGlm5NextDsaScoreBatch) {
            const int qb = std::min(kGlm5NextDsaScoreBatch, tc - q0);
            const int bpos0 = pos0 + c0 + q0;
            if (bpos0 + qb <= g.index_topk) {
              if (R == 512) {
                hipLaunchKernelGGL(Glm5NextMlaFlashCausalWmmaKernel,
                                   dim3(static_cast<unsigned>(nh), static_cast<unsigned>((qb + 15) / 16)), dim3(256), 0,
                                   stream, ws.mla_q_abs + static_cast<size_t>(q0) * nh_r, slot.latent_kv_fp8,
                                   slot.latent_kv_scale, bpos0, qb, nh, Dq, ws.mla_o_lat + static_cast<size_t>(q0) * nh_r);
              } else {
                hipLaunchKernelGGL(Glm5NextMlaPrefillCausalLatentKernel,
                                   dim3(static_cast<unsigned>(nh), static_cast<unsigned>(qb)), dim3(256), 0, stream,
                                   ws.mla_q_abs + static_cast<size_t>(q0) * nh_r, slot.latent_kv_fp8,
                                   slot.latent_kv_scale, bpos0, qb, nh, Dq, R,
                                   ws.mla_o_lat + static_cast<size_t>(q0) * nh_r);
              }
              continue;
            }
            const int max_seq = bpos0 + qb;
            const int max_n_blocks = (max_seq + kpool - 1) / kpool;
            hipLaunchKernelGGL(Glm5NextDsaScoreBlocksBatchBf16Kernel, dim3(static_cast<unsigned>(max_n_blocks)),
                               dim3(256), 0, stream,
                               ws.dsa_q_idx + static_cast<size_t>(c0 + q0) * static_cast<size_t>(g.IndexerQWidth()),
                               ws.dsa_weights + static_cast<size_t>(c0 + q0) * static_cast<size_t>(idx_h), active_kpool,
                               qb, bpos0, kpool, max_n_blocks, ws.dsa_score_stride, idx_h, idx_d, ws.dsa_block_scores);
            hipLaunchKernelGGL(Glm5NextDsaTopKSelectBatchKernel, dim3(static_cast<unsigned>(qb)), dim3(256), 0, stream,
                               ws.dsa_block_scores, ws.dsa_score_stride, qb, bpos0, kpool, g.index_topk,
                               g.index_kpool_always_select_tail ? 1 : 0, ws.dsa_sel_indices_batch, ws.dsa_n_sel_batch);
            if (R == 512 && (nh % 16) == 0) {
              hipLaunchKernelGGL(Glm5NextMlaFlashSparseWmmaKernel,
                                 dim3(static_cast<unsigned>(nh / 16), static_cast<unsigned>(qb)), dim3(256), 0, stream,
                                 ws.mla_q_abs + static_cast<size_t>(q0) * nh_r, slot.latent_kv_fp8, slot.latent_kv_scale,
                                 ws.dsa_sel_indices_batch, ws.dsa_n_sel_batch, qb, nh, Dq, g.index_topk,
                                 ws.mla_o_lat + static_cast<size_t>(q0) * nh_r);
            } else {
              for (int lq = 0; lq < qb; ++lq) {
                hipLaunchKernelGGL(Glm5NextMlaSparseLatentOneKernel, dim3(static_cast<unsigned>(nh)), dim3(256), 0,
                                   stream, ws.mla_q_abs + static_cast<size_t>(q0 + lq) * nh_r, slot.latent_kv_fp8,
                                   slot.latent_kv_scale,
                                   ws.dsa_sel_indices_batch + static_cast<size_t>(lq) * static_cast<size_t>(g.index_topk),
                                   ws.dsa_n_sel_batch + lq, nh, Dq, R, ws.mla_o_lat + static_cast<size_t>(q0 + lq) * nh_r);
              }
            }
          }
        }
      }

      // Step 3c: Wave32 FP16 WMMA W_uv unabsorb (direct FP16 64x128 tile = 4x less o_lat traffic -> out_c [tc, nh, Dv]).
      if (prof) prof->Start();
      if (use_f16_olat) {
        const dim3 unabs_grid(static_cast<unsigned>(Dv / 128), static_cast<unsigned>((tc + 63) / 64),
                              static_cast<unsigned>(nh));
        hipLaunchKernelGGL(Glm5NextMlaUnabsorbVWmmaF16Kernel, unabs_grid, dim3(256), 0, stream,
                           reinterpret_cast<const __half*>(ws.mla_o_lat), mla.w_uv_f16, tc, nh, Dv, R, out_c);
      } else if ((R % 16) == 0 && (Dv % 64) == 0) {
        const dim3 unabs_grid(static_cast<unsigned>(Dv / 64), static_cast<unsigned>((tc + 63) / 64),
                              static_cast<unsigned>(nh));
        hipLaunchKernelGGL(Glm5NextMlaUnabsorbVWmmaKernel, unabs_grid, dim3(128), 0, stream, ws.mla_o_lat,
                           mla.w_uv_f16, tc, nh, Dv, R, out_c);
      } else {
        const dim3 unabs_grid(static_cast<unsigned>((Dv + 7) / 8), static_cast<unsigned>((tc + 7) / 8),
                              static_cast<unsigned>(nh));
        hipLaunchKernelGGL(Glm5NextMlaUnabsorbVBatchF16Kernel, unabs_grid, dim3(256), 0, stream, ws.mla_o_lat,
                           mla.w_uv_f16, tc, nh, Dv, R, out_c);
      }
      if (prof) prof->Stop(prof->mla_unabs_ms);
    }
    HIP_OK(hipGetLastError());
    if (prof) prof->Start();
    LaunchGlm5NextLinear(mla.o_proj, ws.mla_attn_out, T, H, d_out_txh, ws.exl3, stream);
    if (prof) prof->Stop(prof->mla_o_ms);
    return;
  }

  // 3b. High-bandwidth 8-warp zero-barrier batched FP8 MLA decode (T in 1..4: reads W_uk & W_uv ONCE across all T tokens!).
  const bool can_fast_mla_batch =
      (T >= 1 && T <= 4 && R == 512 && (Dq & 3) == 0 &&
       (T == 1 || pos0 + T <= g.index_topk || g.index_kpool_always_select_tail || shared_idx_slot != nullptr));
  if (can_fast_mla_batch) {
    if (!shared_idx_slot) {
      if (use_dev_pos) {
        uint8_t* snap_base = verify_snap ? verify_snap->VerifyMlaBasePtr(layer_idx) : nullptr;
        const size_t snap_stride = verify_snap ? verify_snap->verify_step_stride : 0u;
        const size_t a_tail = verify_snap ? Align256(verify_snap->tail_bytes) : 0u;
        const size_t a_pool = verify_snap ? Align256(verify_snap->pool_row_bytes) : 0u;
        const int n_sb = verify_snap ? verify_snap->n_saved_blocks : 0;
        const int m_dc = verify_snap ? verify_snap->max_drafts_cap : 0;
        const int slot_max_blocks = (slot_max_ctx > 0) ? std::max(1, (slot_max_ctx + kpool - 1) / kpool)
                                                       : static_cast<int>(ws.dsa_score_stride);
        hipLaunchKernelGGL(Glm5NextDsaCompressAndSnapAtPosBf16Kernel, dim3(1), dim3(128), 0, stream,
                           ws.d_positions, T, kpool, idx_d, slot_max_blocks, ws.dsa_k_tmp,
                           ws.dsa_gate_tmp, mla.idx_compress_ape, slot.idx_tail_k, slot.idx_tail_gate,
                           slot.idx_kpool_bf16, snap_base, snap_stride, a_tail, a_pool, n_sb, m_dc);
      } else {
        for (int t = 0; t < T; ++t) {
          const int qpos_t = pos0 + t;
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
          if (verify_snap && t < verify_snap->max_drafts_cap && t + 1 < T) {
            verify_snap->CaptureVerifyMlaStep(t, layer_idx, slot, stream);
          }
        }
      }
    }

    Glm5NextMlaDecodeBatchArgs bargs{};
    const bool any_sparse = !use_dev_pos && (pos0 + T > g.index_topk);
    if (any_sparse) {
      if (T == 1) {
        const int seq_len = pos0 + 1;
        const int n_blocks = (seq_len + kpool - 1) / kpool;
        hipLaunchKernelGGL(Glm5NextDsaScoreBlocksBf16Kernel, dim3(static_cast<unsigned>(n_blocks)), dim3(256), 0,
                           stream, ws.dsa_q_idx, ws.dsa_weights, active_kpool, nullptr, -1, n_blocks, idx_h, idx_d,
                           ws.dsa_block_scores);
        LaunchGlm5NextDsaTopKSelectImpl(ws.dsa_block_scores, seq_len, kpool, g.index_topk,
                                        g.index_kpool_always_select_tail, ws.dsa_radix, ws.dsa_sel_indices,
                                        ws.dsa_n_sel, stream);
        bargs.kv_fp8[0] = slot.latent_kv_fp8;
        bargs.kv_scale[0] = slot.latent_kv_scale;
        bargs.sel[0] = ws.dsa_sel_indices;
        bargs.n_sel_dev[0] = ws.dsa_n_sel;
        bargs.fixed_n_sel[0] = 0;
      } else {
        const int max_n_blocks = (pos0 + T + kpool - 1) / kpool;
        hipLaunchKernelGGL(Glm5NextDsaScoreBlocksBatchBf16Kernel, dim3(static_cast<unsigned>(max_n_blocks)), dim3(256),
                           0, stream, ws.dsa_q_idx, ws.dsa_weights, active_kpool, T, pos0, kpool, max_n_blocks,
                           ws.dsa_score_stride, idx_h, idx_d, ws.dsa_block_scores);
        hipLaunchKernelGGL(Glm5NextDsaTopKSelectBatchKernel, dim3(static_cast<unsigned>(T)), dim3(256), 0, stream,
                           ws.dsa_block_scores, ws.dsa_score_stride, T, pos0, kpool, g.index_topk,
                           g.index_kpool_always_select_tail ? 1 : 0, ws.dsa_sel_indices_batch, ws.dsa_n_sel_batch);
        for (int t = 0; t < T; ++t) {
          bargs.kv_fp8[t] = slot.latent_kv_fp8;
          bargs.kv_scale[t] = slot.latent_kv_scale;
          bargs.sel[t] = ws.dsa_sel_indices_batch + static_cast<size_t>(t) * static_cast<size_t>(g.index_topk);
          bargs.n_sel_dev[t] = ws.dsa_n_sel_batch + t;
          bargs.fixed_n_sel[t] = 0;
        }
      }
    } else if (use_dev_pos) {
      hipLaunchKernelGGL(Glm5NextSetSeqLenFromPosKernel, dim3(1), dim3(32), 0, stream, ws.d_positions, T,
                         ws.dsa_n_sel_batch);
      for (int t = 0; t < T; ++t) {
        bargs.kv_fp8[t] = slot.latent_kv_fp8;
        bargs.kv_scale[t] = slot.latent_kv_scale;
        bargs.sel[t] = nullptr;
        bargs.n_sel_dev[t] = ws.dsa_n_sel_batch + t;
        bargs.fixed_n_sel[t] = 0;
      }
    } else {
      for (int t = 0; t < T; ++t) {
        bargs.kv_fp8[t] = slot.latent_kv_fp8;
        bargs.kv_scale[t] = slot.latent_kv_scale;
        bargs.sel[t] = nullptr;
        bargs.n_sel_dev[t] = nullptr;
        bargs.fixed_n_sel[t] = pos0 + t + 1;
      }
    }

    if (prof) prof->Start();
    if (T == 1) {
      hipLaunchKernelGGL(Glm5NextMlaAbsorbedDecodeFastKernel<1>, dim3(static_cast<unsigned>(nh)), dim3(256), 0, stream,
                         ws.mla_q, mla.w_uk_f16, mla.w_uv_f16, bargs, nh, Dq, Dv, ws.mla_attn_out);
    } else if (T == 2) {
      hipLaunchKernelGGL(Glm5NextMlaAbsorbedDecodeFastKernel<2>, dim3(static_cast<unsigned>(nh)), dim3(256), 0, stream,
                         ws.mla_q, mla.w_uk_f16, mla.w_uv_f16, bargs, nh, Dq, Dv, ws.mla_attn_out);
    } else if (T == 3) {
      hipLaunchKernelGGL(Glm5NextMlaAbsorbedDecodeFastKernel<3>, dim3(static_cast<unsigned>(nh)), dim3(256), 0, stream,
                         ws.mla_q, mla.w_uk_f16, mla.w_uv_f16, bargs, nh, Dq, Dv, ws.mla_attn_out);
    } else {
      hipLaunchKernelGGL(Glm5NextMlaAbsorbedDecodeFastKernel<4>, dim3(static_cast<unsigned>(nh)), dim3(256), 0, stream,
                         ws.mla_q, mla.w_uk_f16, mla.w_uv_f16, bargs, nh, Dq, Dv, ws.mla_attn_out);
    }
    if (prof) prof->Stop(prof->mla_attn_ms);
    HIP_OK(hipGetLastError());
    if (prof) prof->Start();
    LaunchGlm5NextLinear(mla.o_proj, ws.mla_attn_out, T, H, d_out_txh, ws.exl3, stream);
    if (prof) prof->Stop(prof->mla_o_ms);
    return;
  }

  // 3c. General lockstep fallback (non-512 kv_lora_rank or T in 5..7).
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
      if (verify_snap && t < Glm5NextKdaRollbackBuffer::kMaxDraftTokens && t + 1 < T) {
        verify_snap->CaptureVerifyMlaStep(t, layer_idx, slot, stream);
      }
    }

    if (seq_len > g.index_topk) {
      const int n_blocks = (seq_len + kpool - 1) / kpool;
      hipLaunchKernelGGL(Glm5NextDsaScoreBlocksBf16Kernel, dim3(static_cast<unsigned>(n_blocks)), dim3(256), 0, stream,
                         ws.dsa_q_idx + static_cast<size_t>(t) * static_cast<size_t>(g.IndexerQWidth()),
                         ws.dsa_weights + static_cast<size_t>(t) * static_cast<size_t>(idx_h), active_kpool, nullptr,
                         -1, n_blocks, idx_h, idx_d, ws.dsa_block_scores);
    }
    LaunchGlm5NextDsaTopKSelectImpl(ws.dsa_block_scores, seq_len, kpool, g.index_topk,
                                    g.index_kpool_always_select_tail, ws.dsa_radix, ws.dsa_sel_indices, ws.dsa_n_sel,
                                    stream);
    hipLaunchKernelGGL(Glm5NextMlaAbsorbedDecodeF16Kernel, dim3(static_cast<unsigned>(nh)), dim3(256), 0, stream,
                       ws.mla_q + static_cast<size_t>(t) * static_cast<size_t>(g.MlaQWidth()), nullptr,
                       slot.latent_kv_fp8, slot.latent_kv_scale, mla.w_uk_f16, mla.w_uv_f16, ws.dsa_sel_indices, 0, nh,
                       Dq, Dv, R, ws.mla_attn_out + static_cast<size_t>(t) * static_cast<size_t>(g.MlaVWidth()),
                       ws.dsa_n_sel);
  }
  HIP_OK(hipGetLastError());

  // 4. Output projection (zero sync).
  LaunchGlm5NextLinear(mla.o_proj, ws.mla_attn_out, T, H, d_out_txh, ws.exl3, stream);
}

inline void RunKdaSublayerGpu(const Glm5NextGeometry& g, const Glm5NextDeviceKdaWeights& kda, Glm5NextKdaSlotState& slot,
                              const float* d_in_txh, int T, float* d_out_txh, Glm5NextDeviceWorkspace& ws,
                              hipStream_t stream, const Glm5NextKdaRollbackBuffer* verify_snap = nullptr,
                              size_t layer_idx = 0, Glm5NextStepProfiler* prof = nullptr) {
  const int H = g.hidden_size;
  const int kw = g.KdaProjWidth();
  const int nh = g.kda_num_heads;
  const int hd = g.kda_head_dim;

  if (prof) prof->Start();
  LaunchGlm5NextLinear(kda.qkv_proj, d_in_txh, T, 3 * kw, ws.kda_qkv, ws.exl3, stream);
  if (prof) prof->Stop(prof->kda_qkv_ms);

  // Fused b_proj + f_a + g_a (4-tok decode) OR Wave32 FP16 WMMA (prefill T >= 32: 8x fewer F16 weight reads!).
  if (prof) prof->Start();
  if (T >= 32 && (H & 15) == 0) {
    LaunchLinearF16Fast(kda.b_proj_f16, d_in_txh, T, nh, H, ws.kda_beta, stream);
    LaunchLinearF16Fast(kda.f_a_w_f16, d_in_txh, T, kda.f_rank, H, ws.kda_fa, stream);
    LaunchLinearF16Fast(kda.g_a_w_f16, d_in_txh, T, kda.g_rank, H, ws.kda_ga, stream);
  } else {
    const int fgab_o = nh + kda.f_rank + kda.g_rank;
    hipLaunchKernelGGL(Glm5NextKdaFgaBProjF16Kernel,
                       dim3(static_cast<unsigned>((fgab_o + 7) / 8), static_cast<unsigned>((T + 3) / 4)),
                       dim3(256), 0, stream, kda.b_proj_f16, kda.f_a_w_f16, kda.g_a_w_f16, d_in_txh, T, H, nh,
                       kda.f_rank, kda.g_rank, ws.kda_beta, ws.kda_fa, ws.kda_ga);
  }
  if (prof) prof->Stop(prof->kda_fga_ms);

  float* d_q = ws.kda_qkv;
  float* d_k = ws.kda_qkv + static_cast<size_t>(T) * static_cast<size_t>(kw);
  float* d_v = ws.kda_qkv + 2u * static_cast<size_t>(T) * static_cast<size_t>(kw);
  if (T >= 16 && g.kda_short_conv_kernel == 4 && verify_snap == nullptr) {
    // Parallel 2D fused 4-tok tiled ShortConv4 + SiLU + L2Norm + sigmoid(beta) directly into ws.kda_qkv_conv.
    if (prof) prof->Start();
    d_q = ws.kda_qkv_conv;
    d_k = ws.kda_qkv_conv + static_cast<size_t>(T) * static_cast<size_t>(kw);
    d_v = ws.kda_qkv_conv + 2u * static_cast<size_t>(T) * static_cast<size_t>(kw);
    hipLaunchKernelGGL(Glm5NextKdaShortConv4L2NormBetaPrefillKernel,
                       dim3(static_cast<unsigned>(nh), static_cast<unsigned>((T + 3) / 4)), dim3(128), 0, stream,
                       ws.kda_qkv, kda.conv1d, slot.conv_state, ws.kda_beta, T, nh, hd, 1e-6f, d_q, d_k, d_v,
                       ws.kda_beta);
    hipLaunchKernelGGL(Glm5NextKdaShortConv4SaveStateKernel, dim3(static_cast<unsigned>((3 * kw + 255) / 256)),
                       dim3(256), 0, stream, ws.kda_qkv, T, 3 * kw, slot.conv_state);
    if (prof) prof->Stop(prof->kda_conv_ms);
  } else {
    if (prof) prof->Start();
    if (T == 1) {
      hipLaunchKernelGGL(Glm5NextKdaShortConvStepKernel, dim3(static_cast<unsigned>((3 * kw + 255) / 256)), dim3(256),
                         0, stream, ws.kda_qkv, kda.conv1d, nullptr, 3 * kw, g.kda_short_conv_kernel, 1,
                         slot.conv_state, ws.kda_qkv_conv);
    } else {
      float* sc0 = verify_snap ? verify_snap->VerifyKdaConvPtr(0, layer_idx) : nullptr;
      float* sc1 = verify_snap ? verify_snap->VerifyKdaConvPtr(1, layer_idx) : nullptr;
      float* sc2 = verify_snap ? verify_snap->VerifyKdaConvPtr(2, layer_idx) : nullptr;
      hipLaunchKernelGGL(Glm5NextKdaShortConvPrefillKernel, dim3(static_cast<unsigned>((3 * kw + 255) / 256)),
                         dim3(256), 0, stream, ws.kda_qkv, kda.conv1d, nullptr, T, 3 * kw, g.kda_short_conv_kernel, 1,
                         slot.conv_state, ws.kda_qkv_conv, sc0, sc1, sc2);
    }
    if (prof) prof->Stop(prof->kda_conv_ms);

    if (prof) prof->Start();
    hipLaunchKernelGGL(Glm5NextKdaL2NormBetaKernel, dim3(static_cast<unsigned>(T * nh)), dim3(128), 0, stream,
                       ws.kda_qkv_conv, ws.kda_beta, T, nh, hd, 1e-6f, d_q, d_k, d_v, ws.kda_beta);
    if (prof) prof->Stop(prof->kda_l2_ms);
  }

  if (prof) prof->Start();
  if (T >= 32 && (kda.f_rank & 15) == 0) {
    const dim3 fb_grid(static_cast<unsigned>((kw + 127) / 128), static_cast<unsigned>((T + 63) / 64));
    hipLaunchKernelGGL(Glm5NextKdaFbLogDecayWmmaKernel, fb_grid, dim3(256), 0, stream, kda.f_b_w_f16, ws.kda_fa,
                       kda.a_log, kda.dt_bias, T, kda.f_rank, nh, hd, kda.dt_bias_per_head ? 1 : 0,
                       g.kda_gate_lower_bound, ws.kda_log_decay);
    LaunchLinearF16Fast(kda.g_b_w_f16, ws.kda_ga, T, kw, kda.g_rank, ws.kda_g, stream);
  } else if (T >= 5) {
    hipLaunchKernelGGL(Glm5NextKdaFbGbLogDecayF16Batch16Kernel,
                       dim3(static_cast<unsigned>((2 * kw + 7) / 8), static_cast<unsigned>((T + 15) / 16)),
                       dim3(256), 0, stream, kda.f_b_w_f16, ws.kda_fa, kda.g_b_w_f16, ws.kda_ga, kda.a_log,
                       kda.dt_bias, T, kda.f_rank, kda.g_rank, nh, hd, kda.dt_bias_per_head ? 1 : 0,
                       g.kda_gate_lower_bound, ws.kda_log_decay, ws.kda_g);
  } else {
    // Fused f_b + KdaLogDecay + g_b in ONE launch (eliminates 68 launches/token!).
    hipLaunchKernelGGL(Glm5NextKdaFbGbLogDecayF16Kernel,
                       dim3(static_cast<unsigned>((2 * kw + 7) / 8), static_cast<unsigned>((T + 3) / 4)),
                       dim3(256), 0, stream, kda.f_b_w_f16, ws.kda_fa, kda.g_b_w_f16, ws.kda_ga, kda.a_log,
                       kda.dt_bias, T, kda.f_rank, kda.g_rank, nh, hd, kda.dt_bias_per_head ? 1 : 0,
                       g.kda_gate_lower_bound, ws.kda_log_decay, ws.kda_g);
  }
  if (prof) prof->Stop(prof->kda_fbgb_ms);

  if (prof) prof->Start();
  const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
  if (T >= 32 && hd == 128 && verify_snap == nullptr && g.kda_gate_lower_bound < 0.0f &&
      g.kda_gate_lower_bound >= -10.0f) {
    // Chunkwise WY BF16 WMMA KDA prefill (BT=32, D=128) with fused per-head o_norm RMSNorm + sigmoid(g) gating!
    hipLaunchKernelGGL(Glm5NextKdaPrefillWyWmmaBf16Kernel, dim3(static_cast<unsigned>(nh)), dim3(256), 0, stream,
                       d_q, d_k, d_v, ws.kda_log_decay, ws.kda_beta, T, nh, scale, ws.kda_f, slot.recurrent_state_bf16,
                       ws.kda_attn_out, ws.kda_g, kda.o_norm, kda.o_norm_per_head ? 1 : 0, g.rms_norm_eps);
  } else if (hd <= 128) {
    // Single-pass LDS-resident BF16 KDA recurrence + fused o_norm RMSNorm + sigmoid(g) gating!
    // Cuts T=1 S reads in half (-68 MB/tok), eliminates 34 GateNorm launches/tok, 100% bit-exact T=1 == T=2..4!
    uint16_t* ss0 = verify_snap ? verify_snap->VerifyKdaStatePtr(0, layer_idx) : nullptr;
    uint16_t* ss1 = verify_snap ? verify_snap->VerifyKdaStatePtr(1, layer_idx) : nullptr;
    uint16_t* ss2 = verify_snap ? verify_snap->VerifyKdaStatePtr(2, layer_idx) : nullptr;
    hipLaunchKernelGGL(Glm5NextKdaDecodeGateNormBf16Kernel, dim3(static_cast<unsigned>(nh)), dim3(128), 0, stream,
                       d_q, d_k, d_v, ws.kda_log_decay, ws.kda_beta, ws.kda_g, kda.o_norm, T, nh, hd,
                       kda.o_norm_per_head ? 1 : 0, scale, g.rms_norm_eps, slot.recurrent_state_bf16, ws.kda_attn_out,
                       ss0, ss1, ss2);
  } else {
    uint16_t* ss0 = verify_snap ? verify_snap->VerifyKdaStatePtr(0, layer_idx) : nullptr;
    uint16_t* ss1 = verify_snap ? verify_snap->VerifyKdaStatePtr(1, layer_idx) : nullptr;
    uint16_t* ss2 = verify_snap ? verify_snap->VerifyKdaStatePtr(2, layer_idx) : nullptr;
    hipLaunchKernelGGL(Glm5NextKdaPrefillBf16Kernel, dim3(static_cast<unsigned>(nh)), dim3(128), 0, stream,
                       d_q, d_k, d_v, ws.kda_log_decay, ws.kda_beta, T, nh, hd, scale, slot.recurrent_state_bf16,
                       ws.kda_attn_out, ss0, ss1, ss2);
    hipLaunchKernelGGL(Glm5NextKdaGateNormKernel, dim3(static_cast<unsigned>(T * nh)), dim3(128), 0, stream,
                       ws.kda_attn_out, ws.kda_g, kda.o_norm, T, nh, hd, kda.o_norm_per_head ? 1 : 0, g.rms_norm_eps);
  }
  if (prof) prof->Stop(prof->kda_rec_ms);
  if (prof) prof->Start();
  LaunchGlm5NextLinear(kda.o_proj, ws.kda_attn_out, T, H, d_out_txh, ws.exl3, stream);
  if (prof) prof->Stop(prof->kda_o_ms);
}

// Fast batched MTP Layer-45 KV/indexer warming (ONLY computes kv_a + FP8 quant + optional indexer; skips unused Q/attn/o/MoE!).
inline void RunMtpWarmBatchGpu(const Glm5NextDeviceWeights& dw, Glm5NextDeviceState& st, const float* d_h_prev_txh,
                               const int* h_next_tokens, int T_w, int mtp_pos0, Glm5NextDeviceWorkspace& ws,
                               hipStream_t stream) {
  if (T_w <= 0) return;
  const auto& g = dw.cfg.geom;
  const int H = g.hidden_size;
  const int R = g.kv_lora_rank;
  const auto& mtp = dw.mtp_layers[0];
  const bool share_idx = (g.index_share_for_mtp_iteration && st.last_mla_layer >= 0);

  CopyHostToDeviceSync(ws.d_tokens, h_next_tokens, static_cast<size_t>(T_w), stream);
  hipLaunchKernelGGL(Glm5NextEmbedBroadcastKernel, dim3(static_cast<unsigned>(T_w)), dim3(256), 0, stream,
                     dw.embed_tokens_bf16, ws.d_tokens, nullptr, nullptr, T_w, g.vocab_size, 1, H, ws.sub_in);
  hipLaunchKernelGGL(Glm5NextMtpConcatNormKernel, dim3(static_cast<unsigned>(T_w)), dim3(256), 0, stream, ws.sub_in,
                     mtp.enorm, d_h_prev_txh, mtp.hnorm, T_w, H, g.rms_norm_eps, ws.mtp_cat);
  LaunchGlm5NextLinear(mtp.eh_proj, ws.mtp_cat, T_w, H, ws.sub_in, ws.exl3, stream);
  hipLaunchKernelGGL(Glm5NextRmsNormKernel, dim3(static_cast<unsigned>(T_w)), dim3(256), 0, stream, ws.sub_in,
                     mtp.input_norm, T_w, H, g.rms_norm_eps, ws.sub_norm);

  // Only KV latent + (if unshared) DSA indexer keys are stored in st.mtp_mla[0]!
  auto& slot = st.mtp_mla[0];
  LaunchGlm5NextLinear(mtp.mla.kv_a_proj, ws.sub_norm, T_w, R, ws.mla_c_kv, ws.exl3, stream);
  hipLaunchKernelGGL(Glm5NextRmsNormKernel, dim3(static_cast<unsigned>(T_w)), dim3(256), 0, stream, ws.mla_c_kv,
                     mtp.mla.kv_a_norm, T_w, R, g.rms_norm_eps, ws.mla_c_kv);
  hipLaunchKernelGGL(Glm5NextFp8LatentQuantKernel, dim3(static_cast<unsigned>(T_w)), dim3(256), 0, stream, ws.mla_c_kv,
                     T_w, R, slot.latent_kv_fp8 + static_cast<size_t>(mtp_pos0) * static_cast<size_t>(R),
                     slot.latent_kv_scale + mtp_pos0);

  if (!share_idx) {
    const int idx_d = g.index_head_dim;
    const int kpool = g.index_kpool;
    hipLaunchKernelGGL(Glm5NextLinearBiasF16Kernel,
                       dim3(static_cast<unsigned>((idx_d + 7) / 8), static_cast<unsigned>((T_w + 3) / 4)), dim3(256), 0,
                       stream, mtp.mla.idx_wk_f16, nullptr, ws.sub_norm, T_w, idx_d, H, ws.dsa_k_tmp);
    hipLaunchKernelGGL(Glm5NextLayerNormKernel, dim3(static_cast<unsigned>(T_w)), dim3(256), 0, stream, ws.dsa_k_tmp,
                       mtp.mla.idx_k_norm_w, mtp.mla.idx_k_norm_b, T_w, idx_d, 1e-6f, ws.dsa_k_tmp);
    hipLaunchKernelGGL(Glm5NextLinearBiasF16Kernel,
                       dim3(static_cast<unsigned>((idx_d + 7) / 8), static_cast<unsigned>((T_w + 3) / 4)), dim3(256), 0,
                       stream, mtp.mla.idx_compress_gate_f16, nullptr, ws.sub_norm, T_w, idx_d, H, ws.dsa_gate_tmp);
    if (g.qk_rope_head_dim > 0) {
      hipLaunchKernelGGL(Glm5NextFillDsaPositionsKernel, dim3(static_cast<unsigned>((T_w + 255) / 256)), dim3(256), 0,
                         stream, mtp_pos0, T_w, 1, ws.d_positions, nullptr);
      hipLaunchKernelGGL(Glm5NextDsaInterleavedRopeKernel, dim3(static_cast<unsigned>(T_w)), dim3(128), 0, stream,
                         ws.dsa_k_tmp, ws.d_positions, T_w, idx_d, g.indexer_rope_theta);
    }
    const int first_blk = mtp_pos0 / kpool;
    const int last_blk = (mtp_pos0 + T_w - 1) / kpool;
    hipLaunchKernelGGL(Glm5NextDsaUpdateKpoolBatchKernel, dim3(static_cast<unsigned>(last_blk - first_blk + 1)),
                       dim3(128), 0, stream, ws.dsa_k_tmp, ws.dsa_gate_tmp, mtp.mla.idx_compress_ape, mtp_pos0, T_w,
                       kpool, idx_d, slot.idx_tail_k, slot.idx_tail_gate, slot.idx_kpool_bf16);
    hipLaunchKernelGGL(Glm5NextDsaSaveTailKernel, dim3(1), dim3(128), 0, stream, ws.dsa_k_tmp, ws.dsa_gate_tmp,
                       mtp_pos0, T_w, kpool, idx_d, slot.idx_tail_k, slot.idx_tail_gate);
  }
}

inline void RunMtpStepCoreGpu(const Glm5NextDeviceWeights& dw, Glm5NextDeviceState& st, const float* d_h_prev,
                              int next_tok, int mtp_pos, bool compute_logits, Glm5NextDeviceWorkspace& ws,
                              hipStream_t stream) {
  if (!compute_logits) {
    RunMtpWarmBatchGpu(dw, st, d_h_prev, &next_tok, 1, mtp_pos, ws, stream);
    return;
  }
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

  hipLaunchKernelGGL(Glm5NextRmsNormKernel, dim3(1), dim3(256), 0, stream, ws.sub_in, mtp.post_attn_norm, 1, H,
                     g.rms_norm_eps, ws.sub_norm);
  RunMoeSublayerGpu(g, mtp.moe, ws.sub_norm, 1, ws.sub_out, ws, stream);
  hipLaunchKernelGGL(Glm5NextAddInplaceKernel, dim3(static_cast<unsigned>((H + 255) / 256)), dim3(256), 0, stream,
                     ws.sub_in, ws.sub_out, static_cast<size_t>(H));
  hipLaunchKernelGGL(Glm5NextRmsNormKernel, dim3(1), dim3(256), 0, stream, ws.sub_in, mtp.shared_head_norm, 1, H,
                     g.rms_norm_eps, ws.sub_norm);
  LaunchGlm5NextLinear(dw.lm_head, ws.sub_norm, 1, g.vocab_size, ws.logits, ws.exl3, stream);
}

}  // namespace detail

// Runs glm5_next_vision tower on GPU: pixels_cthw [C, T_p, H_px, W_px] -> visual embeddings [n_merged, out_hidden].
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
  const size_t nm_d = CheckedMulBytes(Nm_u, D_u);
  hipLaunchKernelGGL(Glm5NextGeluInplaceKernel, dim3(static_cast<unsigned>((nm_d + 255u) / 256u)), dim3(256), 0, stream,
                     d_pn, nm_d);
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

// Runs T tokens through the full GLM-5.3-Flash text trunk (ZERO mid-layer host syncs!).
inline std::vector<float> Glm5NextForwardTokensGpu(const Glm5NextDeviceWeights& dw, const std::vector<int>& tokens,
                                                   const std::vector<float>* image_embeds,
                                                   const std::vector<int>* image_slot_map, Glm5NextDeviceState& st,
                                                   Glm5NextDeviceWorkspace& ws, bool last_row_only = true,
                                                   bool warm_mtp = true, hipStream_t stream = nullptr,
                                                   const Glm5NextKdaRollbackBuffer* verify_snap = nullptr) {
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
  const size_t t_h = static_cast<size_t>(T) * static_cast<size_t>(H);
  const bool need_all_norm = !last_row_only || (warm_mtp && !dw.mtp_layers.empty());

  bool all_moe_exl3 = true;
  if (T >= 1 && T <= 4 && !image_embeds && !image_slot_map) {
    for (int l = 0; l < g.num_hidden_layers; ++l) {
      const auto& lw = dw.layers[static_cast<size_t>(l)];
      if (lw.mlp_kind != MlpKind::kDense && (!lw.moe.all_experts_exl3 || !lw.moe.d_experts || (H % 128) != 0 ||
                                             (g.moe_intermediate_size % 128) != 0)) {
        all_moe_exl3 = false;
        break;
      }
    }
  }
  const bool use_dev_pos =
      (T >= 1 && T <= 4 && !image_embeds && !image_slot_map && pos0 + T <= g.index_topk &&
       g.kv_lora_rank == 512 && (g.qk_nope_head_dim & 3) == 0 && g.qk_rope_head_dim == 0);
#ifdef GLM5NEXT_HIP_PROFILE
  const bool can_use_graph = false;
#else
  const bool can_use_graph = (use_dev_pos && all_moe_exl3);
#endif
  hipStream_t exec_stream = can_use_graph ? (stream ? stream : ws.EnsureGraphStream()) : stream;

  if (warm_mtp && pos0 > 0 && !dw.mtp_layers.empty() && !st.mtp_mla.empty()) {
    HIP_OK(hipMemcpyAsync(ws.prev_last_hidden, st.last_hidden, static_cast<size_t>(H) * sizeof(float),
                          hipMemcpyDeviceToDevice, exec_stream));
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
    detail::CopyHostToDeviceSync(img_g.embeds, image_embeds->data(), image_embeds->size(), exec_stream);
    HIP_OK(hipMalloc(&img_g.slots, CheckedMulBytes(image_slot_map->size(), sizeof(int))));
    detail::CopyHostToDeviceSync(img_g.slots, image_slot_map->data(), image_slot_map->size(), exec_stream);
  }

  detail::CopyHostToDeviceSync(ws.d_tokens, tokens.data(), tokens.size(), exec_stream);
  if (use_dev_pos) {
    int h_pos[4];
    for (int t = 0; t < T; ++t) h_pos[t] = pos0 + t;
    detail::CopyHostToDeviceSync(ws.d_positions, h_pos, static_cast<size_t>(T), exec_stream);
  }

  detail::Glm5NextStepProfiler prof(exec_stream);

  auto emit_trunk = [&](hipStream_t s) {
    hipLaunchKernelGGL(Glm5NextEmbedBroadcastKernel, dim3(static_cast<unsigned>(T)), dim3(256), 0, s,
                       dw.embed_tokens_bf16, ws.d_tokens, img_g.embeds, img_g.slots, T, g.vocab_size, M, H,
                       ws.streams_a);

    float* cur_streams = ws.streams_a;
    float* nxt_streams = ws.streams_b;

    for (int l = 0; l < g.num_hidden_layers; ++l) {
      const auto& lw = dw.layers[static_cast<size_t>(l)];

      if (g.mhc) {
        detail::LaunchMhcPreMixNormFast(cur_streams, lw.hc_attn, lw.input_norm, T, M, H, g.hc_sinkhorn_iters,
                                        g.hc_eps, g.rms_norm_eps, ws, s, false, &prof);
      } else {
        prof.Start();
        hipLaunchKernelGGL(Glm5NextRmsNormKernel, dim3(static_cast<unsigned>(T)), dim3(256), 0, s, cur_streams,
                           lw.input_norm, T, H, g.rms_norm_eps, ws.sub_norm);
        prof.Stop(prof.mhc_sink_ms);
      }

      if (lw.attn_kind == LayerKind::kLinearKda) {
        detail::RunKdaSublayerGpu(g, lw.kda, st.kda[static_cast<size_t>(l)], ws.sub_norm, T, ws.sub_out, ws, s,
                                  verify_snap, static_cast<size_t>(l), &prof);
      } else {
        detail::RunMlaDsaSublayerGpu(g, lw.mla, st.mla[static_cast<size_t>(l)], nullptr, pos0, ws.sub_norm, T,
                                     ws.sub_out, ws, s, verify_snap, static_cast<size_t>(l), use_dev_pos, st.max_ctx,
                                     &prof);
      }

      prof.Start();
      if (g.mhc) {
        detail::LaunchMhcPostResUpdateFast(cur_streams, ws.sub_out, ws.h_res, ws.h_post, T, M, H, nxt_streams, s);
        std::swap(cur_streams, nxt_streams);
      } else {
        hipLaunchKernelGGL(Glm5NextAddInplaceKernel, dim3(static_cast<unsigned>((t_h + 255u) / 256u)), dim3(256), 0, s,
                           cur_streams, ws.sub_out, t_h);
      }
      prof.Stop(prof.mhc_post_ms);

      if (g.mhc) {
        detail::LaunchMhcPreMixNormFast(cur_streams, lw.hc_ffn, lw.post_attn_norm, T, M, H, g.hc_sinkhorn_iters,
                                        g.hc_eps, g.rms_norm_eps, ws, s, false, &prof);
      } else {
        prof.Start();
        hipLaunchKernelGGL(Glm5NextRmsNormKernel, dim3(static_cast<unsigned>(T)), dim3(256), 0, s, cur_streams,
                           lw.post_attn_norm, T, H, g.rms_norm_eps, ws.sub_norm);
        prof.Stop(prof.mhc_sink_ms);
      }

      if (lw.mlp_kind == MlpKind::kDense) {
        prof.Start();
        const int I = g.intermediate_size;
        const size_t t_i = static_cast<size_t>(T) * static_cast<size_t>(I);
        LaunchGlm5NextLinear(lw.dense_mlp.gate, ws.sub_norm, T, I, ws.mlp_g, ws.exl3, s);
        LaunchGlm5NextLinear(lw.dense_mlp.up, ws.sub_norm, T, I, ws.mlp_u, ws.exl3, s);
        hipLaunchKernelGGL(Glm5NextClampedSwiGluKernel, dim3(static_cast<unsigned>((t_i + 255u) / 256u)), dim3(256), 0,
                           s, ws.mlp_g, ws.mlp_u, t_i, g.swiglu_limit, ws.mlp_mid);
        LaunchGlm5NextLinear(lw.dense_mlp.down, ws.mlp_mid, T, H, ws.sub_out, ws.exl3, s);
        prof.Stop(prof.dense_ms);
      } else {
        detail::RunMoeSublayerGpu(g, lw.moe, ws.sub_norm, T, ws.sub_out, ws, s, false, &prof);
      }

      prof.Start();
      if (g.mhc) {
        detail::LaunchMhcPostResUpdateFast(cur_streams, ws.sub_out, ws.h_res, ws.h_post, T, M, H, nxt_streams, s);
        std::swap(cur_streams, nxt_streams);
      } else {
        hipLaunchKernelGGL(Glm5NextAddInplaceKernel, dim3(static_cast<unsigned>((t_h + 255u) / 256u)), dim3(256), 0, s,
                           cur_streams, ws.sub_out, t_h);
      }
      prof.Stop(prof.mhc_post_ms);
    }
    if constexpr (detail::Glm5NextStepProfiler::on) {
      prof.mhc_ms = prof.mhc_dyn_ms + prof.mhc_sink_ms + prof.mhc_post_ms;
      prof.kda_ms = prof.kda_qkv_ms + prof.kda_conv_ms + prof.kda_fga_ms + prof.kda_l2_ms + prof.kda_fbgb_ms +
                    prof.kda_rec_ms + prof.kda_o_ms;
      prof.mla_ms = prof.mla_proj_ms + prof.mla_idx_ms + prof.mla_abs_ms + prof.mla_attn_ms + prof.mla_unabs_ms +
                    prof.mla_o_ms;
      prof.moe_ms = prof.moe_router_ms + prof.moe_shared_ms + prof.moe_in_ms + prof.moe_gu_ms + prof.moe_mid_ms +
                    prof.moe_dn_ms + prof.moe_comb_ms;
    }

    prof.Start();
    if (g.mhc) {
      hipLaunchKernelGGL(Glm5NextMhcCollapseMeanKernel, dim3(static_cast<unsigned>(T)), dim3(256), 0, s, cur_streams,
                         T, M, H, ws.mtp_trunk_h);
    } else {
      HIP_OK(hipMemcpyAsync(ws.mtp_trunk_h, cur_streams, t_h * sizeof(float), hipMemcpyDeviceToDevice, s));
    }

    // Apply final RMSNorm (model.norm) to collapsed trunk hidden states; both lm_head AND MTP hnorm consume
    // the post-final-norm hidden state (matching glm5_next_mtp.py:194).
    if (need_all_norm) {
      hipLaunchKernelGGL(Glm5NextRmsNormKernel, dim3(static_cast<unsigned>(T)), dim3(256), 0, s, ws.mtp_trunk_h,
                         dw.final_norm, T, H, g.rms_norm_eps, ws.mtp_trunk_h);
      HIP_OK(hipMemcpyAsync(st.last_hidden, ws.mtp_trunk_h + static_cast<size_t>(T - 1) * static_cast<size_t>(H),
                            static_cast<size_t>(H) * sizeof(float), hipMemcpyDeviceToDevice, s));
      const int logit_rows = last_row_only ? 1 : T;
      const float* lm_src =
          last_row_only ? (ws.mtp_trunk_h + static_cast<size_t>(T - 1) * static_cast<size_t>(H)) : ws.mtp_trunk_h;
      LaunchGlm5NextLinear(dw.lm_head, lm_src, logit_rows, g.vocab_size, ws.logits, ws.exl3, s);
    } else {
      hipLaunchKernelGGL(Glm5NextRmsNormKernel, dim3(1), dim3(256), 0, s,
                         ws.mtp_trunk_h + static_cast<size_t>(T - 1) * static_cast<size_t>(H), dw.final_norm, 1, H,
                         g.rms_norm_eps, ws.sub_norm);
      HIP_OK(hipMemcpyAsync(st.last_hidden, ws.sub_norm, static_cast<size_t>(H) * sizeof(float),
                            hipMemcpyDeviceToDevice, s));
      LaunchGlm5NextLinear(dw.lm_head, ws.sub_norm, 1, g.vocab_size, ws.logits, ws.exl3, s);
    }
    prof.Stop(prof.head_ms);
  };

  if (can_use_graph) {
    const int gkey_t = T | (need_all_norm ? 0x100 : 0);
    hipGraphExec_t exec = ws.FindDecodeGraph(st.state_uid, &dw, verify_snap, gkey_t, last_row_only);
    if (!exec) {
      HIP_OK(hipStreamBeginCapture(exec_stream, hipStreamCaptureModeThreadLocal));
      hipGraph_t graph = nullptr;
      try {
        emit_trunk(exec_stream);
      } catch (...) {
        (void)hipStreamEndCapture(exec_stream, &graph);
        if (graph) (void)hipGraphDestroy(graph);
        throw;
      }
      HIP_OK(hipStreamEndCapture(exec_stream, &graph));
      const hipError_t inst_err = hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
      (void)hipGraphDestroy(graph);
      HIP_OK(inst_err);
      ws.StoreDecodeGraph(st.state_uid, &dw, verify_snap, gkey_t, last_row_only, exec);
    }
    HIP_OK(hipGraphLaunch(exec, exec_stream));
  } else {
    emit_trunk(exec_stream);
  }

  const int logit_rows = last_row_only ? 1 : T;
  std::vector<float> host_logits(CheckedMulBytes(static_cast<size_t>(logit_rows), static_cast<size_t>(g.vocab_size)));
  HIP_OK(hipMemcpyAsync(host_logits.data(), ws.logits, host_logits.size() * sizeof(float), hipMemcpyDeviceToHost,
                        exec_stream));

  if (warm_mtp && !dw.mtp_layers.empty() && !st.mtp_mla.empty()) {
    prof.Start();
    if (pos0 > 0 && st.mtp_warmed_pos <= pos0 - 1) {
      detail::RunMtpWarmBatchGpu(dw, st, ws.prev_last_hidden, &tokens[0], 1, pos0 - 1, ws, exec_stream);
      st.mtp_warmed_pos = pos0;
    }
    if (T > 1) {
      const int start_t = std::max(1, st.mtp_warmed_pos - pos0 + 1);
      if (start_t < T) {
        const int n_warm = T - start_t;
        detail::RunMtpWarmBatchGpu(dw, st,
                                   ws.mtp_trunk_h + static_cast<size_t>(start_t - 1) * static_cast<size_t>(H),
                                   tokens.data() + start_t, n_warm, pos0 + start_t - 1, ws, exec_stream);
        st.mtp_warmed_pos = pos0 + T - 1;
      }
    }
    prof.Stop(prof.mtp_ms);
  }

  HIP_OK(hipStreamSynchronize(exec_stream));
  prof.Print("Forward", T, pos0);
  st.pos += T;
  return host_logits;
}

// Batched multi-slot concurrent decode (C = 2..8 streams): shares ALL EXL3 weight reads (attention, dense MLP, MoE,
// lm_head) across active slots in a single T=B pass while updating each slot's KDA and MLA/DSA states independently!
inline std::vector<float> Glm5NextForwardBatchedDecodeGpu(const Glm5NextDeviceWeights& dw,
                                                          const std::vector<Glm5NextDeviceState*>& states,
                                                          const std::vector<int>& tokens, Glm5NextDeviceWorkspace& ws,
                                                          bool warm_mtp = true, hipStream_t stream = nullptr) {
  const int B = static_cast<int>(tokens.size());
  if (B <= 0 || B != static_cast<int>(states.size())) {
    throw std::invalid_argument("glm5_next batched decode: mismatched states and tokens");
  }
  if (B == 1) {
    return Glm5NextForwardTokensGpu(dw, tokens, nullptr, nullptr, *states[0], ws, /*last_row_only=*/true, warm_mtp,
                                    stream);
  }
  if (B > ws.max_r || B > ws.max_logit_rows) {
    throw std::invalid_argument("glm5_next batched decode: batch size exceeds workspace limits");
  }
  const auto& g = dw.cfg.geom;
  for (int b = 0; b < B; ++b) {
    if (!states[static_cast<size_t>(b)] || states[static_cast<size_t>(b)]->pos + 1 > states[static_cast<size_t>(b)]->max_ctx) {
      throw std::runtime_error("glm5_next batched decode: invalid slot or context limit exceeded");
    }
    for (int prev = 0; prev < b; ++prev) {
      if (states[static_cast<size_t>(prev)] == states[static_cast<size_t>(b)]) {
        throw std::invalid_argument("glm5_next batched decode: duplicate slot state pointer");
      }
    }
  }

  const int H = g.hidden_size;
  const int M = g.mhc ? g.hc_mult : 1;
  const size_t b_h = static_cast<size_t>(B) * static_cast<size_t>(H);

  // Save each slot's prior last_hidden into pre-allocated ws.prev_last_hidden [B, H] (ZERO per-step hipMalloc!).
  if (warm_mtp && !dw.mtp_layers.empty()) {
    for (int b = 0; b < B; ++b) {
      HIP_OK(hipMemcpyAsync(ws.prev_last_hidden + static_cast<size_t>(b) * static_cast<size_t>(H),
                            states[static_cast<size_t>(b)]->last_hidden,
                            static_cast<size_t>(H) * sizeof(float), hipMemcpyDeviceToDevice, stream));
    }
  }

  detail::CopyHostToDeviceSync(ws.d_tokens, tokens.data(), tokens.size(), stream);
  hipLaunchKernelGGL(Glm5NextEmbedBroadcastKernel, dim3(static_cast<unsigned>(B)), dim3(256), 0, stream,
                     dw.embed_tokens_bf16, ws.d_tokens, nullptr, nullptr, B, g.vocab_size, M, H, ws.streams_a);

  float* cur_streams = ws.streams_a;
  float* nxt_streams = ws.streams_b;

  for (int l = 0; l < g.num_hidden_layers; ++l) {
    const auto& lw = dw.layers[static_cast<size_t>(l)];

    // Shared mHC pre-mix + input RMSNorm across all B slots (2 launches instead of 4!).
    if (g.mhc) {
      detail::LaunchMhcPreMixNormFast(cur_streams, lw.hc_attn, lw.input_norm, B, M, H, g.hc_sinkhorn_iters, g.hc_eps,
                                      g.rms_norm_eps, ws, stream);
    } else {
      hipLaunchKernelGGL(Glm5NextRmsNormKernel, dim3(static_cast<unsigned>(B)), dim3(256), 0, stream, cur_streams,
                         lw.input_norm, B, H, g.rms_norm_eps, ws.sub_norm);
    }

    if (lw.attn_kind == LayerKind::kLinearKda) {
      // Batched EXL3 qkv_proj + fused F16 f/g/b projections across all B slots, per-slot conv + BF16 recurrence!
      const auto& kda = lw.kda;
      const int kw = g.KdaProjWidth(), nh = g.kda_num_heads, hd = g.kda_head_dim;
      LaunchGlm5NextLinear(kda.qkv_proj, ws.sub_norm, B, 3 * kw, ws.kda_qkv, ws.exl3, stream);
      for (int b = 0; b < B; ++b) {
        auto& st_kda = states[static_cast<size_t>(b)]->kda[static_cast<size_t>(l)];
        hipLaunchKernelGGL(Glm5NextKdaShortConvStepKernel, dim3(static_cast<unsigned>((3 * kw + 255) / 256)), dim3(256),
                           0, stream, ws.kda_qkv + static_cast<size_t>(b) * (3u * static_cast<size_t>(kw)), kda.conv1d,
                           nullptr, 3 * kw, g.kda_short_conv_kernel, 1, st_kda.conv_state,
                           ws.kda_qkv_conv + static_cast<size_t>(b) * (3u * static_cast<size_t>(kw)));
      }
      const int fgab_o = nh + kda.f_rank + kda.g_rank;
      hipLaunchKernelGGL(Glm5NextKdaFgaBProjF16Kernel,
                         dim3(static_cast<unsigned>((fgab_o + 7) / 8), static_cast<unsigned>((B + 3) / 4)),
                         dim3(256), 0, stream, kda.b_proj_f16, kda.f_a_w_f16, kda.g_a_w_f16, ws.sub_norm, B, H, nh,
                         kda.f_rank, kda.g_rank, ws.kda_beta, ws.kda_fa, ws.kda_ga);
      float* d_q = ws.kda_qkv;
      float* d_k = ws.kda_qkv + static_cast<size_t>(B) * static_cast<size_t>(kw);
      float* d_v = ws.kda_qkv + 2u * static_cast<size_t>(B) * static_cast<size_t>(kw);
      hipLaunchKernelGGL(Glm5NextKdaL2NormBetaKernel, dim3(static_cast<unsigned>(B * nh)), dim3(128), 0, stream,
                         ws.kda_qkv_conv, ws.kda_beta, B, nh, hd, 1e-6f, d_q, d_k, d_v, ws.kda_beta);

      hipLaunchKernelGGL(Glm5NextKdaFbGbLogDecayF16Kernel,
                         dim3(static_cast<unsigned>((2 * kw + 7) / 8), static_cast<unsigned>((B + 3) / 4)),
                         dim3(256), 0, stream, kda.f_b_w_f16, ws.kda_fa, kda.g_b_w_f16, ws.kda_ga, kda.a_log,
                         kda.dt_bias, B, kda.f_rank, kda.g_rank, nh, hd, kda.dt_bias_per_head ? 1 : 0,
                         g.kda_gate_lower_bound, ws.kda_log_decay, ws.kda_g);

      const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
      if (hd <= 128) {
        for (int b = 0; b < B; ++b) {
          auto& st_kda = states[static_cast<size_t>(b)]->kda[static_cast<size_t>(l)];
          hipLaunchKernelGGL(Glm5NextKdaDecodeGateNormBf16Kernel, dim3(static_cast<unsigned>(nh)), dim3(128), 0, stream,
                             d_q + static_cast<size_t>(b) * kw, d_k + static_cast<size_t>(b) * kw,
                             d_v + static_cast<size_t>(b) * kw, ws.kda_log_decay + static_cast<size_t>(b) * kw,
                             ws.kda_beta + static_cast<size_t>(b) * nh, ws.kda_g + static_cast<size_t>(b) * kw,
                             kda.o_norm, 1, nh, hd, kda.o_norm_per_head ? 1 : 0, scale, g.rms_norm_eps,
                             st_kda.recurrent_state_bf16, ws.kda_attn_out + static_cast<size_t>(b) * kw);
        }
      } else {
        for (int b = 0; b < B; ++b) {
          auto& st_kda = states[static_cast<size_t>(b)]->kda[static_cast<size_t>(l)];
          hipLaunchKernelGGL(Glm5NextKdaDecodeStepBf16Kernel, dim3(static_cast<unsigned>(nh)), dim3(128), 0, stream,
                             d_q + static_cast<size_t>(b) * kw, d_k + static_cast<size_t>(b) * kw,
                             d_v + static_cast<size_t>(b) * kw, ws.kda_log_decay + static_cast<size_t>(b) * kw,
                             ws.kda_beta + static_cast<size_t>(b) * nh, nh, hd, scale, st_kda.recurrent_state_bf16,
                             ws.kda_attn_out + static_cast<size_t>(b) * kw);
        }
        hipLaunchKernelGGL(Glm5NextKdaGateNormKernel, dim3(static_cast<unsigned>(B * nh)), dim3(128), 0, stream,
                           ws.kda_attn_out, ws.kda_g, kda.o_norm, B, nh, hd, kda.o_norm_per_head ? 1 : 0,
                           g.rms_norm_eps);
      }
      LaunchGlm5NextLinear(kda.o_proj, ws.kda_attn_out, B, H, ws.sub_out, ws.exl3, stream);
    } else {
      // Batched EXL3 q_a, q_b, kv_a, idx_wq_b, idx_wk, idx_weights, idx_compress_gate + o_proj across all B slots!
      const auto& mla = lw.mla;
      const int R = g.kv_lora_rank, Qr = g.q_lora_rank, nh = g.num_attention_heads;
      const int Dq = g.qk_nope_head_dim, Dv = g.v_head_dim, idx_h = g.index_n_heads, idx_d = g.index_head_dim;
      const int kpool = g.index_kpool;

      LaunchGlm5NextLinear(mla.q_a_proj, ws.sub_norm, B, Qr, ws.mla_q_lora, ws.exl3, stream);
      hipLaunchKernelGGL(Glm5NextRmsNormKernel, dim3(static_cast<unsigned>(B)), dim3(256), 0, stream, ws.mla_q_lora,
                         mla.q_a_norm, B, Qr, g.rms_norm_eps, ws.mla_q_lora);
      LaunchGlm5NextLinear(mla.q_b_proj, ws.mla_q_lora, B, g.MlaQWidth(), ws.mla_q, ws.exl3, stream);
      LaunchGlm5NextLinear(mla.kv_a_proj, ws.sub_norm, B, R, ws.mla_c_kv, ws.exl3, stream);
      hipLaunchKernelGGL(Glm5NextRmsNormKernel, dim3(static_cast<unsigned>(B)), dim3(256), 0, stream, ws.mla_c_kv,
                         mla.kv_a_norm, B, R, g.rms_norm_eps, ws.mla_c_kv);
      LaunchGlm5NextLinear(mla.idx_wq_b, ws.mla_q_lora, B, g.IndexerQWidth(), ws.dsa_q_idx, ws.exl3, stream);
      hipLaunchKernelGGL(Glm5NextLinearBiasF16Kernel,
                         dim3(static_cast<unsigned>((idx_h + 7) / 8), static_cast<unsigned>((B + 3) / 4)),
                         dim3(256), 0, stream, mla.idx_weights_proj_f16, nullptr, ws.sub_norm, B, idx_h, H,
                         ws.dsa_weights);
      hipLaunchKernelGGL(Glm5NextLinearBiasF16Kernel,
                         dim3(static_cast<unsigned>((idx_d + 7) / 8), static_cast<unsigned>((B + 3) / 4)),
                         dim3(256), 0, stream, mla.idx_wk_f16, nullptr, ws.sub_norm, B, idx_d, H, ws.dsa_k_tmp);
      hipLaunchKernelGGL(Glm5NextLayerNormKernel, dim3(static_cast<unsigned>(B)), dim3(256), 0, stream, ws.dsa_k_tmp,
                         mla.idx_k_norm_w, mla.idx_k_norm_b, B, idx_d, 1e-6f, ws.dsa_k_tmp);
      hipLaunchKernelGGL(Glm5NextLinearBiasF16Kernel,
                         dim3(static_cast<unsigned>((idx_d + 7) / 8), static_cast<unsigned>((B + 3) / 4)),
                         dim3(256), 0, stream, mla.idx_compress_gate_f16, nullptr, ws.sub_norm, B, idx_d, H,
                         ws.dsa_gate_tmp);

      // Per-slot FP8 KV append + incremental kpool + batched shared-W_uk/W_uv absorbed MLA across all B concurrent slots!
      const bool use_fast_conc_mla = (B >= 1 && B <= 4 && R == 512 && (Dq & 3) == 0);
      Glm5NextMlaDecodeBatchArgs cargs{};
      for (int b = 0; b < B; ++b) {
        const int qpos_b = states[static_cast<size_t>(b)]->pos;
        const int seq_len = qpos_b + 1;
        auto& st_mla = states[static_cast<size_t>(b)]->mla[static_cast<size_t>(l)];

        hipLaunchKernelGGL(Glm5NextFp8LatentQuantKernel, dim3(1), dim3(256), 0, stream,
                           ws.mla_c_kv + static_cast<size_t>(b) * R, 1, R,
                           st_mla.latent_kv_fp8 + static_cast<size_t>(qpos_b) * R, st_mla.latent_kv_scale + qpos_b);
        if (g.qk_rope_head_dim > 0) {
          hipLaunchKernelGGL(Glm5NextFillDsaPositionsKernel, dim3(static_cast<unsigned>((idx_h + 255) / 256)), dim3(256),
                             0, stream, qpos_b, 1, idx_h, ws.d_positions, ws.d_qpos);
          hipLaunchKernelGGL(Glm5NextDsaInterleavedRopeKernel, dim3(1), dim3(128), 0, stream,
                             ws.dsa_k_tmp + static_cast<size_t>(b) * idx_d, ws.d_positions, 1, idx_d,
                             g.indexer_rope_theta);
          hipLaunchKernelGGL(Glm5NextDsaInterleavedRopeKernel, dim3(static_cast<unsigned>(idx_h)), dim3(128), 0, stream,
                             ws.dsa_q_idx + static_cast<size_t>(b) * static_cast<size_t>(g.IndexerQWidth()), ws.d_qpos,
                             idx_h, idx_d, g.indexer_rope_theta);
        }

        const int lane_in_blk = qpos_b % kpool;
        const int blk_idx = qpos_b / kpool;
        HIP_OK(hipMemcpyAsync(st_mla.idx_tail_k + static_cast<size_t>(lane_in_blk) * idx_d,
                              ws.dsa_k_tmp + static_cast<size_t>(b) * idx_d, static_cast<size_t>(idx_d) * sizeof(float),
                              hipMemcpyDeviceToDevice, stream));
        HIP_OK(hipMemcpyAsync(st_mla.idx_tail_gate + static_cast<size_t>(lane_in_blk) * idx_d,
                              ws.dsa_gate_tmp + static_cast<size_t>(b) * idx_d,
                              static_cast<size_t>(idx_d) * sizeof(float), hipMemcpyDeviceToDevice, stream));
        hipLaunchKernelGGL(Glm5NextDsaCompressOneBlockBf16Kernel, dim3(1), dim3(128), 0, stream, st_mla.idx_tail_k,
                           st_mla.idx_tail_gate, mla.idx_compress_ape, lane_in_blk + 1, kpool, idx_d,
                           st_mla.idx_kpool_bf16 + static_cast<size_t>(blk_idx) * idx_d, nullptr);

        if (use_fast_conc_mla) {
          cargs.kv_fp8[b] = st_mla.latent_kv_fp8;
          cargs.kv_scale[b] = st_mla.latent_kv_scale;
          if (seq_len > g.index_topk) {
            const int n_blocks = (seq_len + kpool - 1) / kpool;
            int* sel_b = ws.dsa_sel_indices_batch + static_cast<size_t>(b) * static_cast<size_t>(g.index_topk);
            int* nsel_b = ws.dsa_n_sel_batch + b;
            hipLaunchKernelGGL(Glm5NextDsaScoreBlocksBf16Kernel, dim3(static_cast<unsigned>(n_blocks)), dim3(256), 0,
                               stream, ws.dsa_q_idx + static_cast<size_t>(b) * static_cast<size_t>(g.IndexerQWidth()),
                               ws.dsa_weights + static_cast<size_t>(b) * idx_h, st_mla.idx_kpool_bf16, nullptr, -1,
                               n_blocks, idx_h, idx_d, ws.dsa_block_scores);
            LaunchGlm5NextDsaTopKSelectImpl(ws.dsa_block_scores, seq_len, kpool, g.index_topk,
                                            g.index_kpool_always_select_tail, ws.dsa_radix, sel_b, nsel_b, stream);
            cargs.sel[b] = sel_b;
            cargs.n_sel_dev[b] = nsel_b;
            cargs.fixed_n_sel[b] = 0;
          } else {
            cargs.sel[b] = nullptr;
            cargs.n_sel_dev[b] = nullptr;
            cargs.fixed_n_sel[b] = seq_len;
          }
        } else {
          if (seq_len > g.index_topk) {
            const int n_blocks = (seq_len + kpool - 1) / kpool;
            hipLaunchKernelGGL(Glm5NextDsaScoreBlocksBf16Kernel, dim3(static_cast<unsigned>(n_blocks)), dim3(256), 0,
                               stream, ws.dsa_q_idx + static_cast<size_t>(b) * static_cast<size_t>(g.IndexerQWidth()),
                               ws.dsa_weights + static_cast<size_t>(b) * idx_h, st_mla.idx_kpool_bf16, nullptr, -1,
                               n_blocks, idx_h, idx_d, ws.dsa_block_scores);
          }
          LaunchGlm5NextDsaTopKSelectImpl(ws.dsa_block_scores, seq_len, kpool, g.index_topk,
                                          g.index_kpool_always_select_tail, ws.dsa_radix, ws.dsa_sel_indices,
                                          ws.dsa_n_sel, stream);
          hipLaunchKernelGGL(Glm5NextMlaAbsorbedDecodeF16Kernel, dim3(static_cast<unsigned>(nh)), dim3(256), 0, stream,
                             ws.mla_q + static_cast<size_t>(b) * static_cast<size_t>(g.MlaQWidth()), nullptr,
                             st_mla.latent_kv_fp8, st_mla.latent_kv_scale, mla.w_uk_f16, mla.w_uv_f16,
                             ws.dsa_sel_indices, 0, nh, Dq, Dv, R,
                             ws.mla_attn_out + static_cast<size_t>(b) * static_cast<size_t>(g.MlaVWidth()),
                             ws.dsa_n_sel);
        }
      }
      if (use_fast_conc_mla) {
        if (B == 1) {
          hipLaunchKernelGGL(Glm5NextMlaAbsorbedDecodeFastKernel<1>, dim3(static_cast<unsigned>(nh)), dim3(256), 0,
                             stream, ws.mla_q, mla.w_uk_f16, mla.w_uv_f16, cargs, nh, Dq, Dv, ws.mla_attn_out);
        } else if (B == 2) {
          hipLaunchKernelGGL(Glm5NextMlaAbsorbedDecodeFastKernel<2>, dim3(static_cast<unsigned>(nh)), dim3(256), 0,
                             stream, ws.mla_q, mla.w_uk_f16, mla.w_uv_f16, cargs, nh, Dq, Dv, ws.mla_attn_out);
        } else if (B == 3) {
          hipLaunchKernelGGL(Glm5NextMlaAbsorbedDecodeFastKernel<3>, dim3(static_cast<unsigned>(nh)), dim3(256), 0,
                             stream, ws.mla_q, mla.w_uk_f16, mla.w_uv_f16, cargs, nh, Dq, Dv, ws.mla_attn_out);
        } else {
          hipLaunchKernelGGL(Glm5NextMlaAbsorbedDecodeFastKernel<4>, dim3(static_cast<unsigned>(nh)), dim3(256), 0,
                             stream, ws.mla_q, mla.w_uk_f16, mla.w_uv_f16, cargs, nh, Dq, Dv, ws.mla_attn_out);
        }
      }
      LaunchGlm5NextLinear(mla.o_proj, ws.mla_attn_out, B, H, ws.sub_out, ws.exl3, stream);
    }

    if (g.mhc) {
      detail::LaunchMhcPostResUpdateFast(cur_streams, ws.sub_out, ws.h_res, ws.h_post, B, M, H, nxt_streams, stream);
      std::swap(cur_streams, nxt_streams);
    } else {
      hipLaunchKernelGGL(Glm5NextAddInplaceKernel, dim3(static_cast<unsigned>((b_h + 255u) / 256u)), dim3(256), 0,
                         stream, cur_streams, ws.sub_out, b_h);
    }

    // Shared mHC FFN pre-mix + post-attn RMSNorm + batched Dense MLP or fused MoE across all B slots!
    if (g.mhc) {
      detail::LaunchMhcPreMixNormFast(cur_streams, lw.hc_ffn, lw.post_attn_norm, B, M, H, g.hc_sinkhorn_iters, g.hc_eps,
                                      g.rms_norm_eps, ws, stream);
    } else {
      hipLaunchKernelGGL(Glm5NextRmsNormKernel, dim3(static_cast<unsigned>(B)), dim3(256), 0, stream, cur_streams,
                         lw.post_attn_norm, B, H, g.rms_norm_eps, ws.sub_norm);
    }

    if (lw.mlp_kind == MlpKind::kDense) {
      const int I = g.intermediate_size;
      const size_t b_i = static_cast<size_t>(B) * static_cast<size_t>(I);
      LaunchGlm5NextLinear(lw.dense_mlp.gate, ws.sub_norm, B, I, ws.mlp_g, ws.exl3, stream);
      LaunchGlm5NextLinear(lw.dense_mlp.up, ws.sub_norm, B, I, ws.mlp_u, ws.exl3, stream);
      hipLaunchKernelGGL(Glm5NextClampedSwiGluKernel, dim3(static_cast<unsigned>((b_i + 255u) / 256u)), dim3(256), 0,
                         stream, ws.mlp_g, ws.mlp_u, b_i, g.swiglu_limit, ws.mlp_mid);
      LaunchGlm5NextLinear(lw.dense_mlp.down, ws.mlp_mid, B, H, ws.sub_out, ws.exl3, stream);
    } else {
      detail::RunMoeSublayerGpu(g, lw.moe, ws.sub_norm, B, ws.sub_out, ws, stream);
    }

    if (g.mhc) {
      detail::LaunchMhcPostResUpdateFast(cur_streams, ws.sub_out, ws.h_res, ws.h_post, B, M, H, nxt_streams, stream);
      std::swap(cur_streams, nxt_streams);
    } else {
      hipLaunchKernelGGL(Glm5NextAddInplaceKernel, dim3(static_cast<unsigned>((b_h + 255u) / 256u)), dim3(256), 0,
                         stream, cur_streams, ws.sub_out, b_h);
    }
  }

  // Collapse mHC streams -> save per-slot last_hidden -> batched final RMSNorm + 6-bit lm_head.
  if (g.mhc) {
    hipLaunchKernelGGL(Glm5NextMhcCollapseMeanKernel, dim3(static_cast<unsigned>(B)), dim3(256), 0, stream, cur_streams,
                       B, M, H, ws.mtp_trunk_h);
  } else {
    HIP_OK(hipMemcpyAsync(ws.mtp_trunk_h, cur_streams, b_h * sizeof(float), hipMemcpyDeviceToDevice, stream));
  }
  // Post-final-norm hidden state feeds both lm_head AND per-slot last_hidden (consumed by MTP hnorm).
  hipLaunchKernelGGL(Glm5NextRmsNormKernel, dim3(static_cast<unsigned>(B)), dim3(256), 0, stream, ws.mtp_trunk_h,
                     dw.final_norm, B, H, g.rms_norm_eps, ws.mtp_trunk_h);
  for (int b = 0; b < B; ++b) {
    HIP_OK(hipMemcpyAsync(states[static_cast<size_t>(b)]->last_hidden,
                          ws.mtp_trunk_h + static_cast<size_t>(b) * static_cast<size_t>(H),
                          static_cast<size_t>(H) * sizeof(float), hipMemcpyDeviceToDevice, stream));
  }
  LaunchGlm5NextLinear(dw.lm_head, ws.mtp_trunk_h, B, g.vocab_size, ws.logits, ws.exl3, stream);

  std::vector<float> host_logits(CheckedMulBytes(static_cast<size_t>(B), static_cast<size_t>(g.vocab_size)));
  HIP_OK(hipMemcpyAsync(host_logits.data(), ws.logits, host_logits.size() * sizeof(float), hipMemcpyDeviceToHost,
                        stream));

  if (warm_mtp && !dw.mtp_layers.empty()) {
    for (int b = 0; b < B; ++b) {
      auto& st = *states[static_cast<size_t>(b)];
      if (!st.mtp_mla.empty() && st.pos > 0 && st.mtp_warmed_pos <= st.pos - 1) {
        detail::RunMtpWarmBatchGpu(dw, st, ws.prev_last_hidden + static_cast<size_t>(b) * static_cast<size_t>(H),
                                   &tokens[static_cast<size_t>(b)], 1, st.pos - 1, ws, stream);
        st.mtp_warmed_pos = st.pos;
      }
    }
  }

  HIP_OK(hipStreamSynchronize(stream));
  for (int b = 0; b < B; ++b) states[static_cast<size_t>(b)]->pos += 1;
  return host_logits;
}

// Batched multi-slot concurrent speculative verify (C = 2..8 streams, each verifying 1 + k_b tokens in ONE trunk pass!):
// Shares ALL EXL3 weight reads (KDA qkv/o, MLA q_a/q_b/kv_a/o, W_uk/W_uv, Dense MLP, MoE experts, lm_head) across
// every stream's verify tokens while updating each slot's KDA + MLA/DSA state + optional zero-replay verify snapshots!
// Leaves exact post-final-norm trunk hidden states in ws.mtp_trunk_h[0..T_tot-1] for per-slot MTP warming/rollback.
inline std::vector<float> Glm5NextForwardBatchedVerifyGpu(
    const Glm5NextDeviceWeights& dw, const std::vector<Glm5NextDeviceState*>& states,
    const std::vector<std::vector<int>>& tokens_per_slot,
    const std::vector<const Glm5NextKdaRollbackBuffer*>& verify_snaps, Glm5NextDeviceWorkspace& ws,
    hipStream_t stream = nullptr) {
  const int B = static_cast<int>(states.size());
  if (B <= 0 || B != static_cast<int>(tokens_per_slot.size()) ||
      (!verify_snaps.empty() && static_cast<int>(verify_snaps.size()) != B)) {
    throw std::invalid_argument("glm5_next batched verify: mismatched inputs");
  }
  const auto& g = dw.cfg.geom;
  std::vector<int> slot_off(static_cast<size_t>(B), 0);
  std::vector<int> slot_cnt(static_cast<size_t>(B), 0);
  std::vector<int> flat_toks;
  for (int b = 0; b < B; ++b) {
    const int tc = static_cast<int>(tokens_per_slot[static_cast<size_t>(b)].size());
    if (!states[static_cast<size_t>(b)] || tc <= 0 ||
        states[static_cast<size_t>(b)]->pos + tc > states[static_cast<size_t>(b)]->max_ctx) {
      throw std::runtime_error("glm5_next batched verify: invalid slot or context limit exceeded");
    }
    for (int prev = 0; prev < b; ++prev) {
      if (states[static_cast<size_t>(prev)] == states[static_cast<size_t>(b)]) {
        throw std::invalid_argument("glm5_next batched verify: duplicate slot state pointer");
      }
    }
    slot_off[static_cast<size_t>(b)] = static_cast<int>(flat_toks.size());
    slot_cnt[static_cast<size_t>(b)] = tc;
    flat_toks.insert(flat_toks.end(), tokens_per_slot[static_cast<size_t>(b)].begin(),
                     tokens_per_slot[static_cast<size_t>(b)].end());
  }
  const int T_tot = static_cast<int>(flat_toks.size());
  if (T_tot > ws.max_r || T_tot > ws.max_logit_rows) {
    throw std::invalid_argument("glm5_next batched verify: total rows exceed workspace limits");
  }

  const int H = g.hidden_size;
  const int M = g.mhc ? g.hc_mult : 1;
  const size_t t_h = static_cast<size_t>(T_tot) * static_cast<size_t>(H);

  detail::CopyHostToDeviceSync(ws.d_tokens, flat_toks.data(), flat_toks.size(), stream);
  hipLaunchKernelGGL(Glm5NextEmbedBroadcastKernel, dim3(static_cast<unsigned>(T_tot)), dim3(256), 0, stream,
                     dw.embed_tokens_bf16, ws.d_tokens, nullptr, nullptr, T_tot, g.vocab_size, M, H, ws.streams_a);

  float* cur_streams = ws.streams_a;
  float* nxt_streams = ws.streams_b;

  detail::Glm5NextStepProfiler prof(stream);

  for (int l = 0; l < g.num_hidden_layers; ++l) {
    const auto& lw = dw.layers[static_cast<size_t>(l)];

    if (g.mhc) {
      detail::LaunchMhcPreMixNormFast(cur_streams, lw.hc_attn, lw.input_norm, T_tot, M, H, g.hc_sinkhorn_iters,
                                      g.hc_eps, g.rms_norm_eps, ws, stream, /*exact_decode=*/true, &prof);
    } else {
      prof.Start();
      hipLaunchKernelGGL(Glm5NextRmsNormKernel, dim3(static_cast<unsigned>(T_tot)), dim3(256), 0, stream, cur_streams,
                         lw.input_norm, T_tot, H, g.rms_norm_eps, ws.sub_norm);
      prof.Stop(prof.mhc_sink_ms);
    }

    if (lw.attn_kind == LayerKind::kLinearKda) {
      const auto& kda = lw.kda;
      const int kw = g.KdaProjWidth(), nh = g.kda_num_heads, hd = g.kda_head_dim;
      prof.Start();
      LaunchGlm5NextLinear(kda.qkv_proj, ws.sub_norm, T_tot, 3 * kw, ws.kda_qkv, ws.exl3, stream, /*exact_decode=*/true);
      prof.Stop(prof.kda_qkv_ms);
      prof.Start();
      for (int b = 0; b < B; ++b) {
        auto& st_kda = states[static_cast<size_t>(b)]->kda[static_cast<size_t>(l)];
        const int off_b = slot_off[static_cast<size_t>(b)];
        const int tc = slot_cnt[static_cast<size_t>(b)];
        const auto* vs = verify_snaps.empty() ? nullptr : verify_snaps[static_cast<size_t>(b)];
        if (tc == 1) {
          hipLaunchKernelGGL(Glm5NextKdaShortConvStepKernel, dim3(static_cast<unsigned>((3 * kw + 255) / 256)),
                             dim3(256), 0, stream, ws.kda_qkv + static_cast<size_t>(off_b) * (3u * kw), kda.conv1d,
                             nullptr, 3 * kw, g.kda_short_conv_kernel, 1, st_kda.conv_state,
                             ws.kda_qkv_conv + static_cast<size_t>(off_b) * (3u * kw));
        } else {
          float* sc0 = vs ? vs->VerifyKdaConvPtr(0, static_cast<size_t>(l)) : nullptr;
          float* sc1 = vs ? vs->VerifyKdaConvPtr(1, static_cast<size_t>(l)) : nullptr;
          float* sc2 = vs ? vs->VerifyKdaConvPtr(2, static_cast<size_t>(l)) : nullptr;
          hipLaunchKernelGGL(Glm5NextKdaShortConvPrefillKernel, dim3(static_cast<unsigned>((3 * kw + 255) / 256)),
                             dim3(256), 0, stream, ws.kda_qkv + static_cast<size_t>(off_b) * (3u * kw), kda.conv1d,
                             nullptr, tc, 3 * kw, g.kda_short_conv_kernel, 1, st_kda.conv_state,
                             ws.kda_qkv_conv + static_cast<size_t>(off_b) * (3u * kw), sc0, sc1, sc2);
        }
      }
      prof.Stop(prof.kda_conv_ms);
      prof.Start();
      const int fgab_o = nh + kda.f_rank + kda.g_rank;
      hipLaunchKernelGGL(Glm5NextKdaFgaBProjF16Kernel,
                         dim3(static_cast<unsigned>((fgab_o + 7) / 8), static_cast<unsigned>((T_tot + 3) / 4)),
                         dim3(256), 0, stream, kda.b_proj_f16, kda.f_a_w_f16, kda.g_a_w_f16, ws.sub_norm, T_tot, H, nh,
                         kda.f_rank, kda.g_rank, ws.kda_beta, ws.kda_fa, ws.kda_ga);
      prof.Stop(prof.kda_fga_ms);
      prof.Start();
      float* d_q = ws.kda_qkv;
      float* d_k = ws.kda_qkv + static_cast<size_t>(T_tot) * static_cast<size_t>(kw);
      float* d_v = ws.kda_qkv + 2u * static_cast<size_t>(T_tot) * static_cast<size_t>(kw);
      hipLaunchKernelGGL(Glm5NextKdaL2NormBetaKernel, dim3(static_cast<unsigned>(T_tot * nh)), dim3(128), 0, stream,
                         ws.kda_qkv_conv, ws.kda_beta, T_tot, nh, hd, 1e-6f, d_q, d_k, d_v, ws.kda_beta);
      prof.Stop(prof.kda_l2_ms);
      prof.Start();
      if (T_tot >= 5) {
        hipLaunchKernelGGL(Glm5NextKdaFbGbLogDecayF16Batch16Kernel,
                           dim3(static_cast<unsigned>((2 * kw + 7) / 8), static_cast<unsigned>((T_tot + 15) / 16)),
                           dim3(256), 0, stream, kda.f_b_w_f16, ws.kda_fa, kda.g_b_w_f16, ws.kda_ga, kda.a_log,
                           kda.dt_bias, T_tot, kda.f_rank, kda.g_rank, nh, hd, kda.dt_bias_per_head ? 1 : 0,
                           g.kda_gate_lower_bound, ws.kda_log_decay, ws.kda_g);
      } else {
        hipLaunchKernelGGL(Glm5NextKdaFbGbLogDecayF16Kernel,
                           dim3(static_cast<unsigned>((2 * kw + 7) / 8), static_cast<unsigned>((T_tot + 3) / 4)),
                           dim3(256), 0, stream, kda.f_b_w_f16, ws.kda_fa, kda.g_b_w_f16, ws.kda_ga, kda.a_log,
                           kda.dt_bias, T_tot, kda.f_rank, kda.g_rank, nh, hd, kda.dt_bias_per_head ? 1 : 0,
                           g.kda_gate_lower_bound, ws.kda_log_decay, ws.kda_g);
      }
      prof.Stop(prof.kda_fbgb_ms);

      prof.Start();
      const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
      if (hd <= 128 && B <= kGlm5NextKdaMaxBatchSlots) {
        Glm5NextKdaBatchSlotArgs kargs{};
        for (int b = 0; b < B; ++b) {
          auto& st_kda = states[static_cast<size_t>(b)]->kda[static_cast<size_t>(l)];
          const auto* vs = verify_snaps.empty() ? nullptr : verify_snaps[static_cast<size_t>(b)];
          kargs.state_bf16[b] = st_kda.recurrent_state_bf16;
          kargs.snap0[b] = vs ? vs->VerifyKdaStatePtr(0, static_cast<size_t>(l)) : nullptr;
          kargs.snap1[b] = vs ? vs->VerifyKdaStatePtr(1, static_cast<size_t>(l)) : nullptr;
          kargs.snap2[b] = vs ? vs->VerifyKdaStatePtr(2, static_cast<size_t>(l)) : nullptr;
          kargs.off[b] = slot_off[static_cast<size_t>(b)];
          kargs.tc[b] = slot_cnt[static_cast<size_t>(b)];
        }
        hipLaunchKernelGGL(Glm5NextKdaDecodeGateNormBatchBf16Kernel,
                           dim3(static_cast<unsigned>(nh), static_cast<unsigned>(B)), dim3(128), 0, stream, d_q, d_k,
                           d_v, ws.kda_log_decay, ws.kda_beta, ws.kda_g, kda.o_norm, kargs, B, nh, hd,
                           kda.o_norm_per_head ? 1 : 0, scale, g.rms_norm_eps, ws.kda_attn_out);
      } else {
        for (int b = 0; b < B; ++b) {
          auto& st_kda = states[static_cast<size_t>(b)]->kda[static_cast<size_t>(l)];
          const int off_b = slot_off[static_cast<size_t>(b)];
          const int tc = slot_cnt[static_cast<size_t>(b)];
          const auto* vs = verify_snaps.empty() ? nullptr : verify_snaps[static_cast<size_t>(b)];
          uint16_t* ss0 = vs ? vs->VerifyKdaStatePtr(0, static_cast<size_t>(l)) : nullptr;
          uint16_t* ss1 = vs ? vs->VerifyKdaStatePtr(1, static_cast<size_t>(l)) : nullptr;
          uint16_t* ss2 = vs ? vs->VerifyKdaStatePtr(2, static_cast<size_t>(l)) : nullptr;
          if (hd <= 128) {
            hipLaunchKernelGGL(Glm5NextKdaDecodeGateNormBf16Kernel, dim3(static_cast<unsigned>(nh)), dim3(128), 0, stream,
                               d_q + static_cast<size_t>(off_b) * kw, d_k + static_cast<size_t>(off_b) * kw,
                               d_v + static_cast<size_t>(off_b) * kw, ws.kda_log_decay + static_cast<size_t>(off_b) * kw,
                               ws.kda_beta + static_cast<size_t>(off_b) * nh, ws.kda_g + static_cast<size_t>(off_b) * kw,
                               kda.o_norm, tc, nh, hd, kda.o_norm_per_head ? 1 : 0, scale, g.rms_norm_eps,
                               st_kda.recurrent_state_bf16, ws.kda_attn_out + static_cast<size_t>(off_b) * kw, ss0, ss1,
                               ss2);
          } else {
            hipLaunchKernelGGL(Glm5NextKdaPrefillBf16Kernel, dim3(static_cast<unsigned>(nh)), dim3(128), 0, stream,
                               d_q + static_cast<size_t>(off_b) * kw, d_k + static_cast<size_t>(off_b) * kw,
                               d_v + static_cast<size_t>(off_b) * kw, ws.kda_log_decay + static_cast<size_t>(off_b) * kw,
                               ws.kda_beta + static_cast<size_t>(off_b) * nh, tc, nh, hd, scale,
                               st_kda.recurrent_state_bf16, ws.kda_attn_out + static_cast<size_t>(off_b) * kw, ss0, ss1,
                               ss2);
            hipLaunchKernelGGL(Glm5NextKdaGateNormKernel, dim3(static_cast<unsigned>(tc * nh)), dim3(128), 0, stream,
                               ws.kda_attn_out + static_cast<size_t>(off_b) * kw,
                               ws.kda_g + static_cast<size_t>(off_b) * kw, kda.o_norm, tc, nh, hd,
                               kda.o_norm_per_head ? 1 : 0, g.rms_norm_eps);
          }
        }
      }
      prof.Stop(prof.kda_rec_ms);
      prof.Start();
      LaunchGlm5NextLinear(kda.o_proj, ws.kda_attn_out, T_tot, H, ws.sub_out, ws.exl3, stream, /*exact_decode=*/true);
      prof.Stop(prof.kda_o_ms);
    } else {
      const auto& mla = lw.mla;
      const int R = g.kv_lora_rank, Qr = g.q_lora_rank, nh = g.num_attention_heads;
      const int Dq = g.qk_nope_head_dim, Dv = g.v_head_dim;
      const int idx_h = g.index_n_heads, idx_d = g.index_head_dim, kpool = g.index_kpool;

      prof.Start();
      LaunchGlm5NextLinear(mla.q_a_proj, ws.sub_norm, T_tot, Qr, ws.mla_q_lora, ws.exl3, stream, /*exact_decode=*/true);
      hipLaunchKernelGGL(Glm5NextRmsNormKernel, dim3(static_cast<unsigned>(T_tot)), dim3(256), 0, stream,
                         ws.mla_q_lora, mla.q_a_norm, T_tot, Qr, g.rms_norm_eps, ws.mla_q_lora);
      LaunchGlm5NextLinear(mla.q_b_proj, ws.mla_q_lora, T_tot, g.MlaQWidth(), ws.mla_q, ws.exl3, stream,
                           /*exact_decode=*/true);
      LaunchGlm5NextLinear(mla.kv_a_proj, ws.sub_norm, T_tot, R, ws.mla_c_kv, ws.exl3, stream, /*exact_decode=*/true);
      hipLaunchKernelGGL(Glm5NextRmsNormKernel, dim3(static_cast<unsigned>(T_tot)), dim3(256), 0, stream, ws.mla_c_kv,
                         mla.kv_a_norm, T_tot, R, g.rms_norm_eps, ws.mla_c_kv);
      prof.Stop(prof.mla_proj_ms);

      prof.Start();
      LaunchGlm5NextLinear(mla.idx_wq_b, ws.mla_q_lora, T_tot, g.IndexerQWidth(), ws.dsa_q_idx, ws.exl3, stream,
                           /*exact_decode=*/true);
      detail::LaunchLinearF16Fast(mla.idx_weights_proj_f16, ws.sub_norm, T_tot, idx_h, H, ws.dsa_weights, stream);
      detail::LaunchLinearF16Fast(mla.idx_wk_f16, ws.sub_norm, T_tot, idx_d, H, ws.dsa_k_tmp, stream);
      hipLaunchKernelGGL(Glm5NextLayerNormKernel, dim3(static_cast<unsigned>(T_tot)), dim3(256), 0, stream,
                         ws.dsa_k_tmp, mla.idx_k_norm_w, mla.idx_k_norm_b, T_tot, idx_d, 1e-6f, ws.dsa_k_tmp);
      detail::LaunchLinearF16Fast(mla.idx_compress_gate_f16, ws.sub_norm, T_tot, idx_d, H, ws.dsa_gate_tmp, stream);
      prof.Stop(prof.mla_idx_ms);

      if (g.qk_rope_head_dim > 0) {
        for (int b = 0; b < B; ++b) {
          const int off_b = slot_off[static_cast<size_t>(b)];
          const int tc = slot_cnt[static_cast<size_t>(b)];
          const int pos0_b = states[static_cast<size_t>(b)]->pos;
          const int total_q_heads = tc * idx_h;
          hipLaunchKernelGGL(Glm5NextFillDsaPositionsKernel,
                             dim3(static_cast<unsigned>((std::max(tc, total_q_heads) + 255) / 256)), dim3(256), 0,
                             stream, pos0_b, tc, idx_h, ws.d_positions, ws.d_qpos);
          hipLaunchKernelGGL(Glm5NextDsaInterleavedRopeKernel, dim3(static_cast<unsigned>(tc)), dim3(128), 0, stream,
                             ws.dsa_k_tmp + static_cast<size_t>(off_b) * idx_d, ws.d_positions, tc, idx_d,
                             g.indexer_rope_theta);
          hipLaunchKernelGGL(Glm5NextDsaInterleavedRopeKernel, dim3(static_cast<unsigned>(total_q_heads)), dim3(128), 0,
                             stream, ws.dsa_q_idx + static_cast<size_t>(off_b) * g.IndexerQWidth(), ws.d_qpos,
                             total_q_heads, idx_d, g.indexer_rope_theta);
        }
      }

      bool need_causal_per_tok = false;
      if (!g.index_kpool_always_select_tail) {
        for (int b = 0; b < B; ++b) {
          if (slot_cnt[static_cast<size_t>(b)] > 1 &&
              states[static_cast<size_t>(b)]->pos + slot_cnt[static_cast<size_t>(b)] > g.index_topk) {
            need_causal_per_tok = true;
            break;
          }
        }
      }

      prof.Start();
      if (need_causal_per_tok) {
        // Causal step-by-step per slot when !index_kpool_always_select_tail so future tokens never leak into kpool!
        for (int b = 0; b < B; ++b) {
          auto& st = *states[static_cast<size_t>(b)];
          auto& st_mla = st.mla[static_cast<size_t>(l)];
          const int off_b = slot_off[static_cast<size_t>(b)];
          const int tc = slot_cnt[static_cast<size_t>(b)];
          const int pos0_b = st.pos;
          const auto* vs = verify_snaps.empty() ? nullptr : verify_snaps[static_cast<size_t>(b)];
          hipLaunchKernelGGL(Glm5NextFp8LatentQuantKernel, dim3(static_cast<unsigned>(tc)), dim3(256), 0, stream,
                             ws.mla_c_kv + static_cast<size_t>(off_b) * R, tc, R,
                             st_mla.latent_kv_fp8 + static_cast<size_t>(pos0_b) * R, st_mla.latent_kv_scale + pos0_b);
          for (int t = 0; t < tc; ++t) {
            const int r = off_b + t;
            const int qpos_t = pos0_b + t;
            const int seq_len = qpos_t + 1;
            const int lane_in_blk = qpos_t % kpool;
            const int blk_idx = qpos_t / kpool;
            const size_t row_bytes = static_cast<size_t>(idx_d) * sizeof(float);
            HIP_OK(hipMemcpyAsync(st_mla.idx_tail_k + static_cast<size_t>(lane_in_blk) * idx_d,
                                  ws.dsa_k_tmp + static_cast<size_t>(r) * idx_d, row_bytes,
                                  hipMemcpyDeviceToDevice, stream));
            HIP_OK(hipMemcpyAsync(st_mla.idx_tail_gate + static_cast<size_t>(lane_in_blk) * idx_d,
                                  ws.dsa_gate_tmp + static_cast<size_t>(r) * idx_d, row_bytes,
                                  hipMemcpyDeviceToDevice, stream));
            hipLaunchKernelGGL(Glm5NextDsaCompressOneBlockBf16Kernel, dim3(1), dim3(128), 0, stream, st_mla.idx_tail_k,
                               st_mla.idx_tail_gate, mla.idx_compress_ape, lane_in_blk + 1, kpool, idx_d,
                               st_mla.idx_kpool_bf16 + static_cast<size_t>(blk_idx) * idx_d, nullptr);
            if (vs && t < vs->max_drafts_cap && t + 1 < tc) {
              vs->CaptureVerifyMlaStep(t, static_cast<size_t>(l), st_mla, stream);
            }
            if (seq_len > g.index_topk) {
              const int n_blocks = (seq_len + kpool - 1) / kpool;
              hipLaunchKernelGGL(Glm5NextDsaScoreBlocksBf16Kernel, dim3(static_cast<unsigned>(n_blocks)), dim3(256), 0,
                                 stream, ws.dsa_q_idx + static_cast<size_t>(r) * g.IndexerQWidth(),
                                 ws.dsa_weights + static_cast<size_t>(r) * idx_h, st_mla.idx_kpool_bf16, nullptr, -1,
                                 n_blocks, idx_h, idx_d, ws.dsa_block_scores);
            }
            LaunchGlm5NextDsaTopKSelectImpl(ws.dsa_block_scores, seq_len, kpool, g.index_topk,
                                            g.index_kpool_always_select_tail, ws.dsa_radix, ws.dsa_sel_indices,
                                            ws.dsa_n_sel, stream);
            hipLaunchKernelGGL(Glm5NextMlaAbsorbedDecodeF16Kernel, dim3(static_cast<unsigned>(nh)), dim3(256), 0,
                               stream, ws.mla_q + static_cast<size_t>(r) * g.MlaQWidth(), nullptr, st_mla.latent_kv_fp8,
                               st_mla.latent_kv_scale, mla.w_uk_f16, mla.w_uv_f16, ws.dsa_sel_indices, 0, nh, Dq, Dv, R,
                               ws.mla_attn_out + static_cast<size_t>(r) * g.MlaVWidth(), ws.dsa_n_sel);
          }
        }
      } else {
        // Update per-slot FP8 latent KV + DSA kpool + optional verify snapshots!
        for (int b = 0; b < B; ++b) {
          auto& st = *states[static_cast<size_t>(b)];
          auto& st_mla = st.mla[static_cast<size_t>(l)];
          const int off_b = slot_off[static_cast<size_t>(b)];
          const int tc = slot_cnt[static_cast<size_t>(b)];
          const int pos0_b = st.pos;
          const auto* vs = verify_snaps.empty() ? nullptr : verify_snaps[static_cast<size_t>(b)];

          hipLaunchKernelGGL(Glm5NextFp8LatentQuantKernel, dim3(static_cast<unsigned>(tc)), dim3(256), 0, stream,
                             ws.mla_c_kv + static_cast<size_t>(off_b) * R, tc, R,
                             st_mla.latent_kv_fp8 + static_cast<size_t>(pos0_b) * R, st_mla.latent_kv_scale + pos0_b);
          for (int t = 0; t < tc; ++t) {
            const int qpos_t = pos0_b + t;
            const int lane_in_blk = qpos_t % kpool;
            const int blk_idx = qpos_t / kpool;
            const size_t row_bytes = static_cast<size_t>(idx_d) * sizeof(float);
            HIP_OK(hipMemcpyAsync(st_mla.idx_tail_k + static_cast<size_t>(lane_in_blk) * idx_d,
                                  ws.dsa_k_tmp + static_cast<size_t>(off_b + t) * idx_d, row_bytes,
                                  hipMemcpyDeviceToDevice, stream));
            HIP_OK(hipMemcpyAsync(st_mla.idx_tail_gate + static_cast<size_t>(lane_in_blk) * idx_d,
                                  ws.dsa_gate_tmp + static_cast<size_t>(off_b + t) * idx_d, row_bytes,
                                  hipMemcpyDeviceToDevice, stream));
            hipLaunchKernelGGL(Glm5NextDsaCompressOneBlockBf16Kernel, dim3(1), dim3(128), 0, stream, st_mla.idx_tail_k,
                               st_mla.idx_tail_gate, mla.idx_compress_ape, lane_in_blk + 1, kpool, idx_d,
                               st_mla.idx_kpool_bf16 + static_cast<size_t>(blk_idx) * idx_d, nullptr);
            if (vs && t < vs->max_drafts_cap && t + 1 < tc) {
              vs->CaptureVerifyMlaStep(t, static_cast<size_t>(l), st_mla, stream);
            }
          }
        }

        // Run 8-warp shared-W_uk/W_uv fast MLA decode in groups of up to 4 rows (2 WGs/CU, 100% bit-exact!).
        std::vector<int> row_slot(static_cast<size_t>(T_tot), 0);
        std::vector<int> row_qpos(static_cast<size_t>(T_tot), 0);
        for (int b = 0; b < B; ++b) {
          const int off_b = slot_off[static_cast<size_t>(b)];
          const int tc = slot_cnt[static_cast<size_t>(b)];
          for (int t = 0; t < tc; ++t) {
            row_slot[static_cast<size_t>(off_b + t)] = b;
            row_qpos[static_cast<size_t>(off_b + t)] = states[static_cast<size_t>(b)]->pos + t;
          }
        }
        const bool can_fast_v = (R == 512 && (Dq & 3) == 0 && g.qk_rope_head_dim == 0);
        for (int r0 = 0; r0 < T_tot;) {
          const int chunk = can_fast_v ? std::min(4, T_tot - r0) : 1;
          if (can_fast_v) {
            Glm5NextMlaDecodeBatchArgs bargs{};
            for (int i = 0; i < chunk; ++i) {
              const int r = r0 + i;
              const int b = row_slot[static_cast<size_t>(r)];
              const int seq_len = row_qpos[static_cast<size_t>(r)] + 1;
              auto& st_mla = states[static_cast<size_t>(b)]->mla[static_cast<size_t>(l)];
              bargs.kv_fp8[i] = st_mla.latent_kv_fp8;
              bargs.kv_scale[i] = st_mla.latent_kv_scale;
              if (seq_len > g.index_topk) {
                const int n_blocks = (seq_len + kpool - 1) / kpool;
                hipLaunchKernelGGL(Glm5NextDsaScoreBlocksBf16Kernel, dim3(static_cast<unsigned>(n_blocks)), dim3(256),
                                   0, stream, ws.dsa_q_idx + static_cast<size_t>(r) * g.IndexerQWidth(),
                                   ws.dsa_weights + static_cast<size_t>(r) * idx_h, st_mla.idx_kpool_bf16, nullptr, -1,
                                   n_blocks, idx_h, idx_d, ws.dsa_block_scores);
                int* sel_dst = ws.dsa_sel_indices_batch + static_cast<size_t>(i) * static_cast<size_t>(g.index_topk);
                LaunchGlm5NextDsaTopKSelectImpl(ws.dsa_block_scores, seq_len, kpool, g.index_topk,
                                                g.index_kpool_always_select_tail, ws.dsa_radix, sel_dst,
                                                ws.dsa_n_sel_batch + i, stream);
                bargs.sel[i] = sel_dst;
                bargs.n_sel_dev[i] = ws.dsa_n_sel_batch + i;
                bargs.fixed_n_sel[i] = 0;
              } else {
                bargs.sel[i] = nullptr;
                bargs.n_sel_dev[i] = nullptr;
                bargs.fixed_n_sel[i] = seq_len;
              }
            }
            const float* q_ptr = ws.mla_q + static_cast<size_t>(r0) * g.MlaQWidth();
            float* o_ptr = ws.mla_attn_out + static_cast<size_t>(r0) * g.MlaVWidth();
            if (chunk == 1) {
              hipLaunchKernelGGL(Glm5NextMlaAbsorbedDecodeFastKernel<1>, dim3(static_cast<unsigned>(nh)), dim3(256), 0,
                                 stream, q_ptr, mla.w_uk_f16, mla.w_uv_f16, bargs, nh, Dq, Dv, o_ptr);
            } else if (chunk == 2) {
              hipLaunchKernelGGL(Glm5NextMlaAbsorbedDecodeFastKernel<2>, dim3(static_cast<unsigned>(nh)), dim3(256), 0,
                                 stream, q_ptr, mla.w_uk_f16, mla.w_uv_f16, bargs, nh, Dq, Dv, o_ptr);
            } else if (chunk == 3) {
              hipLaunchKernelGGL(Glm5NextMlaAbsorbedDecodeFastKernel<3>, dim3(static_cast<unsigned>(nh)), dim3(256), 0,
                                 stream, q_ptr, mla.w_uk_f16, mla.w_uv_f16, bargs, nh, Dq, Dv, o_ptr);
            } else {
              hipLaunchKernelGGL(Glm5NextMlaAbsorbedDecodeFastKernel<4>, dim3(static_cast<unsigned>(nh)), dim3(256), 0,
                                 stream, q_ptr, mla.w_uk_f16, mla.w_uv_f16, bargs, nh, Dq, Dv, o_ptr);
            }
          } else {
            const int b = row_slot[static_cast<size_t>(r0)];
            const int seq_len = row_qpos[static_cast<size_t>(r0)] + 1;
            auto& st_mla = states[static_cast<size_t>(b)]->mla[static_cast<size_t>(l)];
            if (seq_len > g.index_topk) {
              const int n_blocks = (seq_len + kpool - 1) / kpool;
              hipLaunchKernelGGL(Glm5NextDsaScoreBlocksBf16Kernel, dim3(static_cast<unsigned>(n_blocks)), dim3(256), 0,
                                 stream, ws.dsa_q_idx + static_cast<size_t>(r0) * g.IndexerQWidth(),
                                 ws.dsa_weights + static_cast<size_t>(r0) * idx_h, st_mla.idx_kpool_bf16, nullptr, -1,
                                 n_blocks, idx_h, idx_d, ws.dsa_block_scores);
            }
            LaunchGlm5NextDsaTopKSelectImpl(ws.dsa_block_scores, seq_len, kpool, g.index_topk,
                                            g.index_kpool_always_select_tail, ws.dsa_radix, ws.dsa_sel_indices,
                                            ws.dsa_n_sel, stream);
            hipLaunchKernelGGL(Glm5NextMlaAbsorbedDecodeF16Kernel, dim3(static_cast<unsigned>(nh)), dim3(256), 0,
                               stream, ws.mla_q + static_cast<size_t>(r0) * g.MlaQWidth(), nullptr,
                               st_mla.latent_kv_fp8, st_mla.latent_kv_scale, mla.w_uk_f16, mla.w_uv_f16,
                               ws.dsa_sel_indices, 0, nh, Dq, Dv, R,
                               ws.mla_attn_out + static_cast<size_t>(r0) * g.MlaVWidth(), ws.dsa_n_sel);
          }
          r0 += chunk;
        }
      }
      prof.Stop(prof.mla_attn_ms);
      prof.Start();
      LaunchGlm5NextLinear(mla.o_proj, ws.mla_attn_out, T_tot, H, ws.sub_out, ws.exl3, stream, /*exact_decode=*/true);
      prof.Stop(prof.mla_o_ms);
    }

    prof.Start();
    if (g.mhc) {
      detail::LaunchMhcPostResUpdateFast(cur_streams, ws.sub_out, ws.h_res, ws.h_post, T_tot, M, H, nxt_streams, stream);
      std::swap(cur_streams, nxt_streams);
    } else {
      hipLaunchKernelGGL(Glm5NextAddInplaceKernel, dim3(static_cast<unsigned>((t_h + 255u) / 256u)), dim3(256), 0,
                         stream, cur_streams, ws.sub_out, t_h);
    }
    prof.Stop(prof.mhc_post_ms);

    if (g.mhc) {
      detail::LaunchMhcPreMixNormFast(cur_streams, lw.hc_ffn, lw.post_attn_norm, T_tot, M, H, g.hc_sinkhorn_iters,
                                      g.hc_eps, g.rms_norm_eps, ws, stream, /*exact_decode=*/true, &prof);
    } else {
      prof.Start();
      hipLaunchKernelGGL(Glm5NextRmsNormKernel, dim3(static_cast<unsigned>(T_tot)), dim3(256), 0, stream, cur_streams,
                         lw.post_attn_norm, T_tot, H, g.rms_norm_eps, ws.sub_norm);
      prof.Stop(prof.mhc_sink_ms);
    }

    if (lw.mlp_kind == MlpKind::kDense) {
      prof.Start();
      const int I = g.intermediate_size;
      const size_t t_i = static_cast<size_t>(T_tot) * static_cast<size_t>(I);
      LaunchGlm5NextLinear(lw.dense_mlp.gate, ws.sub_norm, T_tot, I, ws.mlp_g, ws.exl3, stream, /*exact_decode=*/true);
      LaunchGlm5NextLinear(lw.dense_mlp.up, ws.sub_norm, T_tot, I, ws.mlp_u, ws.exl3, stream, /*exact_decode=*/true);
      hipLaunchKernelGGL(Glm5NextClampedSwiGluKernel, dim3(static_cast<unsigned>((t_i + 255u) / 256u)), dim3(256), 0,
                         stream, ws.mlp_g, ws.mlp_u, t_i, g.swiglu_limit, ws.mlp_mid);
      LaunchGlm5NextLinear(lw.dense_mlp.down, ws.mlp_mid, T_tot, H, ws.sub_out, ws.exl3, stream, /*exact_decode=*/true);
      prof.Stop(prof.dense_ms);
    } else {
      detail::RunMoeSublayerGpu(g, lw.moe, ws.sub_norm, T_tot, ws.sub_out, ws, stream, /*exact_decode=*/true, &prof);
    }

    prof.Start();
    if (g.mhc) {
      detail::LaunchMhcPostResUpdateFast(cur_streams, ws.sub_out, ws.h_res, ws.h_post, T_tot, M, H, nxt_streams, stream);
      std::swap(cur_streams, nxt_streams);
    } else {
      hipLaunchKernelGGL(Glm5NextAddInplaceKernel, dim3(static_cast<unsigned>((t_h + 255u) / 256u)), dim3(256), 0,
                         stream, cur_streams, ws.sub_out, t_h);
    }
    prof.Stop(prof.mhc_post_ms);
  }
  if constexpr (detail::Glm5NextStepProfiler::on) {
    prof.mhc_ms = prof.mhc_dyn_ms + prof.mhc_sink_ms + prof.mhc_post_ms;
    prof.kda_ms = prof.kda_qkv_ms + prof.kda_conv_ms + prof.kda_fga_ms + prof.kda_l2_ms + prof.kda_fbgb_ms +
                  prof.kda_rec_ms + prof.kda_o_ms;
    prof.mla_ms = prof.mla_proj_ms + prof.mla_idx_ms + prof.mla_abs_ms + prof.mla_attn_ms + prof.mla_unabs_ms +
                  prof.mla_o_ms;
    prof.moe_ms = prof.moe_router_ms + prof.moe_shared_ms + prof.moe_in_ms + prof.moe_gu_ms + prof.moe_mid_ms +
                  prof.moe_dn_ms + prof.moe_comb_ms;
  }

  prof.Start();
  if (g.mhc) {
    hipLaunchKernelGGL(Glm5NextMhcCollapseMeanKernel, dim3(static_cast<unsigned>(T_tot)), dim3(256), 0, stream,
                       cur_streams, T_tot, M, H, ws.mtp_trunk_h);
  } else {
    HIP_OK(hipMemcpyAsync(ws.mtp_trunk_h, cur_streams, t_h * sizeof(float), hipMemcpyDeviceToDevice, stream));
  }
  hipLaunchKernelGGL(Glm5NextRmsNormKernel, dim3(static_cast<unsigned>(T_tot)), dim3(256), 0, stream, ws.mtp_trunk_h,
                     dw.final_norm, T_tot, H, g.rms_norm_eps, ws.mtp_trunk_h);
  for (int b = 0; b < B; ++b) {
    const int tail_row = slot_off[static_cast<size_t>(b)] + slot_cnt[static_cast<size_t>(b)] - 1;
    HIP_OK(hipMemcpyAsync(states[static_cast<size_t>(b)]->last_hidden,
                          ws.mtp_trunk_h + static_cast<size_t>(tail_row) * static_cast<size_t>(H),
                          static_cast<size_t>(H) * sizeof(float), hipMemcpyDeviceToDevice, stream));
  }
  LaunchGlm5NextLinear(dw.lm_head, ws.mtp_trunk_h, T_tot, g.vocab_size, ws.logits, ws.exl3, stream,
                       /*exact_decode=*/true);
  prof.Stop(prof.head_ms);

  std::vector<float> host_logits(CheckedMulBytes(static_cast<size_t>(T_tot), static_cast<size_t>(g.vocab_size)));
  HIP_OK(hipMemcpyAsync(host_logits.data(), ws.logits, host_logits.size() * sizeof(float), hipMemcpyDeviceToHost,
                        stream));
  HIP_OK(hipStreamSynchronize(stream));
  prof.Print("BatchedVerify", T_tot, states[0]->pos);
  for (int b = 0; b < B; ++b) states[static_cast<size_t>(b)]->pos += slot_cnt[static_cast<size_t>(b)];
  return host_logits;
}

struct Glm5NextMtpDraftResult {
  int draft_token = 0;
  std::vector<float> logits;
};

inline void Glm5NextWarmAcceptedMtpGpu(const Glm5NextDeviceWeights& dw, Glm5NextDeviceState& st, int accepted_tok,
                                       int mtp_pos, Glm5NextDeviceWorkspace& ws, hipStream_t stream = nullptr) {
  if (dw.mtp_layers.empty() || st.mtp_mla.empty() || mtp_pos < 0 || mtp_pos >= st.max_ctx) return;
  if (st.mtp_warmed_pos <= mtp_pos) {
    detail::RunMtpWarmBatchGpu(dw, st, ws.mtp_trunk_h, &accepted_tok, 1, mtp_pos, ws, stream);
    HIP_OK(hipStreamSynchronize(stream));
    st.mtp_warmed_pos = mtp_pos + 1;
  }
}

// Overwrites st.mtp_mla[0] at [mtp_pos0 .. mtp_pos0 + count - 1] with exact trunk hidden states ws.mtp_trunk_h[0..count-1]
// paired with accepted tokens (used after multi-step spec=2..3 all-accepted verify to keep Layer-45 KV 100% bit-exact!).
// When anchor_tok >= 0 && mtp_pos0 > 0 (unshared MTP indexer rebuild), first rebuilds mtp_pos0 - 1 from ws.prev_last_hidden.
inline void Glm5NextWarmAcceptedMtpBatchGpu(const Glm5NextDeviceWeights& dw, Glm5NextDeviceState& st,
                                            const int* accepted_toks, int count, int mtp_pos0,
                                            Glm5NextDeviceWorkspace& ws, hipStream_t stream = nullptr,
                                            int anchor_tok = -1, int trunk_row_offset = 0) {
  if (dw.mtp_layers.empty() || st.mtp_mla.empty() || count < 0 || mtp_pos0 < 0 ||
      mtp_pos0 + count > st.max_ctx) {
    return;
  }
  const int H = dw.cfg.geom.hidden_size;
  if (anchor_tok >= 0 && mtp_pos0 > 0) {
    detail::RunMtpWarmBatchGpu(dw, st, ws.prev_last_hidden, &anchor_tok, 1, mtp_pos0 - 1, ws, stream);
  }
  if (count > 0 && accepted_toks) {
    detail::RunMtpWarmBatchGpu(dw, st,
                               ws.mtp_trunk_h + static_cast<size_t>(trunk_row_offset) * static_cast<size_t>(H),
                               accepted_toks, count, mtp_pos0, ws, stream);
  }
  HIP_OK(hipStreamSynchronize(stream));
  // Set exact watermark (never std::max) so EOS-truncated or partially-rejected spec=3 chains stay exact!
  st.mtp_warmed_pos = mtp_pos0 + count;
}

inline void Glm5NextWarmMtpFromLastHiddenGpu(const Glm5NextDeviceWeights& dw, Glm5NextDeviceState& st, int next_tok,
                                             int mtp_pos, Glm5NextDeviceWorkspace& ws, hipStream_t stream = nullptr) {
  if (dw.mtp_layers.empty() || st.mtp_mla.empty() || mtp_pos < 0 || mtp_pos >= st.max_ctx) return;
  if (st.mtp_warmed_pos <= mtp_pos) {
    detail::RunMtpWarmBatchGpu(dw, st, st.last_hidden, &next_tok, 1, mtp_pos, ws, stream);
    HIP_OK(hipStreamSynchronize(stream));
    st.mtp_warmed_pos = mtp_pos + 1;
  }
}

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

// GPU argmax across B logit rows [B, vocab] -> writes B token IDs to out_ids (saves 620 KB/row D2H + CPU scan!).
// Grid: B blocks, Block: 256 threads. SCRATCH=0.
__global__ void __launch_bounds__(256) Glm5NextArgmaxRowsKernel(
    const float* __restrict__ logits_bxv, int B, int vocab, int* __restrict__ out_ids) {
  const int b = static_cast<int>(blockIdx.x);
  if (b >= B || vocab <= 0) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const float* row = logits_bxv + static_cast<size_t>(b) * static_cast<size_t>(vocab);

  float best_v = -INFINITY;
  int best_i = 0;
  for (int i = tid; i < vocab; i += 256) {
    const float v = row[i];
    if (v > best_v) {
      best_v = v;
      best_i = i;
    }
  }
  for (int o = 16; o > 0; o >>= 1) {
    const float ov = __shfl_xor(best_v, o, 32);
    const int oi = __shfl_xor(best_i, o, 32);
    if (ov > best_v || (ov == best_v && oi < best_i)) {
      best_v = ov;
      best_i = oi;
    }
  }
  __shared__ float s_v[8];
  __shared__ int s_i[8];
  if (lane == 0) {
    s_v[warp] = best_v;
    s_i[warp] = best_i;
  }
  __syncthreads();
  if (tid == 0) {
    float bv = s_v[0];
    int bi = s_i[0];
    for (int w = 1; w < 8; ++w) {
      if (s_v[w] > bv || (s_v[w] == bv && s_i[w] < bi)) {
        bv = s_v[w];
        bi = s_i[w];
      }
    }
    out_ids[b] = bi;
  }
}

// Multi-step MTP draft chain (spec = 1..3): chains Layer-45 post-shared_head_norm hidden state across steps j=0..k-1
// using GPU argmax (4 B D2H instead of 620 KB/step!). Caller verifies with ONE batched T=k+1 trunk pass.
inline std::vector<int> Glm5NextProposeMtpDraftChainGpu(const Glm5NextDeviceWeights& dw, Glm5NextDeviceState& st,
                                                        int anchor_token, int max_drafts, Glm5NextDeviceWorkspace& ws,
                                                        hipStream_t stream = nullptr) {
  const auto& g = dw.cfg.geom;
  if (dw.mtp_layers.empty() || st.mtp_mla.empty()) {
    throw std::runtime_error("glm5_next mtp gpu: checkpoint has no MTP layer");
  }
  const int steps = std::min(std::max(1, max_drafts), 3);
  const int H = g.hidden_size;
  std::vector<int> drafts;
  drafts.reserve(static_cast<size_t>(steps));

  int cur_tok = anchor_token;
  const float* cur_h = st.last_hidden;
  const int base_mtp_pos = std::max(0, st.pos - 1);

  for (int j = 0; j < steps; ++j) {
    const int mtp_pos = base_mtp_pos + j;
    if (mtp_pos >= st.max_ctx) break;
    detail::RunMtpStepCoreGpu(dw, st, cur_h, cur_tok, mtp_pos, /*compute_logits=*/true, ws, stream);
    if (j + 1 < steps) {
      HIP_OK(hipMemcpyAsync(ws.mtp_draft_h, ws.sub_norm, static_cast<size_t>(H) * sizeof(float),
                            hipMemcpyDeviceToDevice, stream));
    }
    hipLaunchKernelGGL(Glm5NextArgmaxRowsKernel, dim3(1), dim3(256), 0, stream, ws.logits, 1, g.vocab_size,
                       ws.d_tokens);
    int best = 0;
    HIP_OK(hipMemcpyAsync(&best, ws.d_tokens, sizeof(int), hipMemcpyDeviceToHost, stream));
    HIP_OK(hipStreamSynchronize(stream));
    st.mtp_warmed_pos = std::max(st.mtp_warmed_pos, mtp_pos + 1);

    drafts.push_back(best);
    cur_tok = best;
    cur_h = ws.mtp_draft_h;
  }
  return drafts;
}

// Batched concurrent MTP draft chain across B = 2..4 streams: reads Layer-45 weights + 475 MB lm_head ONCE per draft
// step across ALL B streams (4x faster concurrent draft!) with GPU argmax!
inline std::vector<std::vector<int>> Glm5NextProposeMtpDraftBatchChainGpu(
    const Glm5NextDeviceWeights& dw, const std::vector<Glm5NextDeviceState*>& states,
    const std::vector<int>& anchor_tokens, int max_drafts, Glm5NextDeviceWorkspace& ws,
    hipStream_t stream = nullptr) {
  const int B = static_cast<int>(states.size());
  const auto& g = dw.cfg.geom;
  if (B <= 0 || B != static_cast<int>(anchor_tokens.size()) || dw.mtp_layers.empty() ||
      B > ws.max_r || B > ws.max_logit_rows || B > kGlm5NextDsaScoreBatch) {
    throw std::invalid_argument("glm5_next batched mtp draft: invalid inputs or exceeds workspace limits");
  }
  const int steps = std::min(std::max(1, max_drafts), 3);
  const int H = g.hidden_size;
  const int R = g.kv_lora_rank;
  const int Qr = g.q_lora_rank;
  const int nh = g.num_attention_heads;
  const int Dq = g.qk_nope_head_dim;
  const int Dv = g.v_head_dim;
  const int idx_h = g.index_n_heads;
  const int idx_d = g.index_head_dim;
  const int kpool = g.index_kpool;
  const auto& mtp = dw.mtp_layers[0];
  const bool can_fast = (B <= 4 && R == 512 && (Dq & 3) == 0 && g.qk_rope_head_dim == 0);

  std::vector<std::vector<int>> out(static_cast<size_t>(B));
  std::vector<int> cur_tok = anchor_tokens;
  std::vector<int> base_pos(static_cast<size_t>(B), 0);
  for (int b = 0; b < B; ++b) {
    base_pos[static_cast<size_t>(b)] = std::max(0, states[static_cast<size_t>(b)]->pos - 1);
    HIP_OK(hipMemcpyAsync(ws.prev_last_hidden + static_cast<size_t>(b) * static_cast<size_t>(H),
                          states[static_cast<size_t>(b)]->last_hidden, static_cast<size_t>(H) * sizeof(float),
                          hipMemcpyDeviceToDevice, stream));
  }

  for (int j = 0; j < steps; ++j) {
    bool any_oob = false;
    for (int b = 0; b < B; ++b) {
      if (base_pos[static_cast<size_t>(b)] + j >= states[static_cast<size_t>(b)]->max_ctx) any_oob = true;
    }
    if (any_oob) break;

    detail::CopyHostToDeviceSync(ws.d_tokens, cur_tok.data(), cur_tok.size(), stream);
    hipLaunchKernelGGL(Glm5NextEmbedBroadcastKernel, dim3(static_cast<unsigned>(B)), dim3(256), 0, stream,
                       dw.embed_tokens_bf16, ws.d_tokens, nullptr, nullptr, B, g.vocab_size, 1, H, ws.sub_in);
    hipLaunchKernelGGL(Glm5NextMtpConcatNormKernel, dim3(static_cast<unsigned>(B)), dim3(256), 0, stream, ws.sub_in,
                       mtp.enorm, ws.prev_last_hidden, mtp.hnorm, B, H, g.rms_norm_eps, ws.mtp_cat);
    LaunchGlm5NextLinear(mtp.eh_proj, ws.mtp_cat, B, H, ws.sub_in, ws.exl3, stream);
    hipLaunchKernelGGL(Glm5NextRmsNormKernel, dim3(static_cast<unsigned>(B)), dim3(256), 0, stream, ws.sub_in,
                       mtp.input_norm, B, H, g.rms_norm_eps, ws.sub_norm);

    // Batched MTP Layer-45 MLA projections across all B slots!
    LaunchGlm5NextLinear(mtp.mla.q_a_proj, ws.sub_norm, B, Qr, ws.mla_q_lora, ws.exl3, stream);
    hipLaunchKernelGGL(Glm5NextRmsNormKernel, dim3(static_cast<unsigned>(B)), dim3(256), 0, stream, ws.mla_q_lora,
                       mtp.mla.q_a_norm, B, Qr, g.rms_norm_eps, ws.mla_q_lora);
    LaunchGlm5NextLinear(mtp.mla.q_b_proj, ws.mla_q_lora, B, g.MlaQWidth(), ws.mla_q, ws.exl3, stream);
    LaunchGlm5NextLinear(mtp.mla.kv_a_proj, ws.sub_norm, B, R, ws.mla_c_kv, ws.exl3, stream);
    hipLaunchKernelGGL(Glm5NextRmsNormKernel, dim3(static_cast<unsigned>(B)), dim3(256), 0, stream, ws.mla_c_kv,
                       mtp.mla.kv_a_norm, B, R, g.rms_norm_eps, ws.mla_c_kv);

    const bool share_idx = (g.index_share_for_mtp_iteration && states[0]->last_mla_layer >= 0);
    bool any_sparse = false;
    for (int b = 0; b < B; ++b) {
      if (base_pos[static_cast<size_t>(b)] + j + 1 > g.index_topk) any_sparse = true;
    }
    if (any_sparse || !share_idx) {
      LaunchGlm5NextLinear(mtp.mla.idx_wq_b, ws.mla_q_lora, B, g.IndexerQWidth(), ws.dsa_q_idx, ws.exl3, stream);
      detail::LaunchLinearF16Fast(mtp.mla.idx_weights_proj_f16, ws.sub_norm, B, idx_h, H, ws.dsa_weights, stream);
    }
    if (!share_idx) {
      detail::LaunchLinearF16Fast(mtp.mla.idx_wk_f16, ws.sub_norm, B, idx_d, H, ws.dsa_k_tmp, stream);
      hipLaunchKernelGGL(Glm5NextLayerNormKernel, dim3(static_cast<unsigned>(B)), dim3(256), 0, stream, ws.dsa_k_tmp,
                         mtp.mla.idx_k_norm_w, mtp.mla.idx_k_norm_b, B, idx_d, 1e-6f, ws.dsa_k_tmp);
      detail::LaunchLinearF16Fast(mtp.mla.idx_compress_gate_f16, ws.sub_norm, B, idx_d, H, ws.dsa_gate_tmp, stream);
    }

    Glm5NextMlaDecodeBatchArgs bargs{};
    for (int b = 0; b < B; ++b) {
      auto& st = *states[static_cast<size_t>(b)];
      auto& mslot = st.mtp_mla[0];
      const int mpos = base_pos[static_cast<size_t>(b)] + j;
      hipLaunchKernelGGL(Glm5NextFp8LatentQuantKernel, dim3(1), dim3(256), 0, stream,
                         ws.mla_c_kv + static_cast<size_t>(b) * R, 1, R,
                         mslot.latent_kv_fp8 + static_cast<size_t>(mpos) * R, mslot.latent_kv_scale + mpos);
      if (g.qk_rope_head_dim > 0 && (any_sparse || !share_idx)) {
        hipLaunchKernelGGL(Glm5NextFillDsaPositionsKernel, dim3(static_cast<unsigned>((idx_h + 255) / 256)), dim3(256),
                           0, stream, mpos, 1, idx_h, ws.d_positions, ws.d_qpos);
        if (!share_idx) {
          hipLaunchKernelGGL(Glm5NextDsaInterleavedRopeKernel, dim3(1), dim3(128), 0, stream,
                             ws.dsa_k_tmp + static_cast<size_t>(b) * idx_d, ws.d_positions, 1, idx_d,
                             g.indexer_rope_theta);
        }
        hipLaunchKernelGGL(Glm5NextDsaInterleavedRopeKernel, dim3(static_cast<unsigned>(idx_h)), dim3(128), 0, stream,
                           ws.dsa_q_idx + static_cast<size_t>(b) * g.IndexerQWidth(), ws.d_qpos, idx_h, idx_d,
                           g.indexer_rope_theta);
      }
      if (!share_idx) {
        const int lane_in_blk = mpos % kpool;
        const int blk_idx = mpos / kpool;
        HIP_OK(hipMemcpyAsync(mslot.idx_tail_k + static_cast<size_t>(lane_in_blk) * idx_d,
                              ws.dsa_k_tmp + static_cast<size_t>(b) * idx_d, static_cast<size_t>(idx_d) * sizeof(float),
                              hipMemcpyDeviceToDevice, stream));
        HIP_OK(hipMemcpyAsync(mslot.idx_tail_gate + static_cast<size_t>(lane_in_blk) * idx_d,
                              ws.dsa_gate_tmp + static_cast<size_t>(b) * idx_d,
                              static_cast<size_t>(idx_d) * sizeof(float), hipMemcpyDeviceToDevice, stream));
        hipLaunchKernelGGL(Glm5NextDsaCompressOneBlockBf16Kernel, dim3(1), dim3(128), 0, stream, mslot.idx_tail_k,
                           mslot.idx_tail_gate, mtp.mla.idx_compress_ape, lane_in_blk + 1, kpool, idx_d,
                           mslot.idx_kpool_bf16 + static_cast<size_t>(blk_idx) * idx_d, nullptr);
      }
      if (can_fast) {
        const int seq_len = mpos + 1;
        bargs.kv_fp8[b] = mslot.latent_kv_fp8;
        bargs.kv_scale[b] = mslot.latent_kv_scale;
        if (seq_len > g.index_topk) {
          const uint16_t* kpool_ptr = share_idx ? st.mla[static_cast<size_t>(st.last_mla_layer)].idx_kpool_bf16
                                                : mslot.idx_kpool_bf16;
          const int n_blocks = (seq_len + kpool - 1) / kpool;
          hipLaunchKernelGGL(Glm5NextDsaScoreBlocksBf16Kernel, dim3(static_cast<unsigned>(n_blocks)), dim3(256), 0,
                             stream, ws.dsa_q_idx + static_cast<size_t>(b) * g.IndexerQWidth(),
                             ws.dsa_weights + static_cast<size_t>(b) * idx_h, kpool_ptr, nullptr, -1, n_blocks, idx_h,
                             idx_d, ws.dsa_block_scores);
          int* sel_dst = ws.dsa_sel_indices_batch + static_cast<size_t>(b) * static_cast<size_t>(g.index_topk);
          LaunchGlm5NextDsaTopKSelectImpl(ws.dsa_block_scores, seq_len, kpool, g.index_topk,
                                          g.index_kpool_always_select_tail, ws.dsa_radix, sel_dst,
                                          ws.dsa_n_sel_batch + b, stream);
          bargs.sel[b] = sel_dst;
          bargs.n_sel_dev[b] = ws.dsa_n_sel_batch + b;
          bargs.fixed_n_sel[b] = 0;
        } else {
          bargs.sel[b] = nullptr;
          bargs.n_sel_dev[b] = nullptr;
          bargs.fixed_n_sel[b] = seq_len;
        }
      }
    }
    if (can_fast) {
      if (B == 1) {
        hipLaunchKernelGGL(Glm5NextMlaAbsorbedDecodeFastKernel<1>, dim3(static_cast<unsigned>(nh)), dim3(256), 0,
                           stream, ws.mla_q, mtp.mla.w_uk_f16, mtp.mla.w_uv_f16, bargs, nh, Dq, Dv, ws.mla_attn_out);
      } else if (B == 2) {
        hipLaunchKernelGGL(Glm5NextMlaAbsorbedDecodeFastKernel<2>, dim3(static_cast<unsigned>(nh)), dim3(256), 0,
                           stream, ws.mla_q, mtp.mla.w_uk_f16, mtp.mla.w_uv_f16, bargs, nh, Dq, Dv, ws.mla_attn_out);
      } else if (B == 3) {
        hipLaunchKernelGGL(Glm5NextMlaAbsorbedDecodeFastKernel<3>, dim3(static_cast<unsigned>(nh)), dim3(256), 0,
                           stream, ws.mla_q, mtp.mla.w_uk_f16, mtp.mla.w_uv_f16, bargs, nh, Dq, Dv, ws.mla_attn_out);
      } else {
        hipLaunchKernelGGL(Glm5NextMlaAbsorbedDecodeFastKernel<4>, dim3(static_cast<unsigned>(nh)), dim3(256), 0,
                           stream, ws.mla_q, mtp.mla.w_uk_f16, mtp.mla.w_uv_f16, bargs, nh, Dq, Dv, ws.mla_attn_out);
      }
    } else {
      for (int b = 0; b < B; ++b) {
        auto& st = *states[static_cast<size_t>(b)];
        auto& mslot = st.mtp_mla[0];
        const int seq_len = base_pos[static_cast<size_t>(b)] + j + 1;
        if (seq_len > g.index_topk) {
          const uint16_t* kpool_ptr = share_idx ? st.mla[static_cast<size_t>(st.last_mla_layer)].idx_kpool_bf16
                                                : mslot.idx_kpool_bf16;
          const int n_blocks = (seq_len + kpool - 1) / kpool;
          hipLaunchKernelGGL(Glm5NextDsaScoreBlocksBf16Kernel, dim3(static_cast<unsigned>(n_blocks)), dim3(256), 0,
                             stream, ws.dsa_q_idx + static_cast<size_t>(b) * g.IndexerQWidth(),
                             ws.dsa_weights + static_cast<size_t>(b) * idx_h, kpool_ptr, nullptr, -1, n_blocks, idx_h,
                             idx_d, ws.dsa_block_scores);
        }
        LaunchGlm5NextDsaTopKSelectImpl(ws.dsa_block_scores, seq_len, kpool, g.index_topk,
                                        g.index_kpool_always_select_tail, ws.dsa_radix, ws.dsa_sel_indices,
                                        ws.dsa_n_sel, stream);
        hipLaunchKernelGGL(Glm5NextMlaAbsorbedDecodeF16Kernel, dim3(static_cast<unsigned>(nh)), dim3(256), 0, stream,
                           ws.mla_q + static_cast<size_t>(b) * g.MlaQWidth(), nullptr, mslot.latent_kv_fp8,
                           mslot.latent_kv_scale, mtp.mla.w_uk_f16, mtp.mla.w_uv_f16, ws.dsa_sel_indices, 0, nh, Dq, Dv,
                           R, ws.mla_attn_out + static_cast<size_t>(b) * g.MlaVWidth(), ws.dsa_n_sel);
      }
    }
    LaunchGlm5NextLinear(mtp.mla.o_proj, ws.mla_attn_out, B, H, ws.sub_out, ws.exl3, stream);

    const size_t b_h = static_cast<size_t>(B) * static_cast<size_t>(H);
    hipLaunchKernelGGL(Glm5NextAddInplaceKernel, dim3(static_cast<unsigned>((b_h + 255u) / 256u)), dim3(256), 0, stream,
                       ws.sub_in, ws.sub_out, b_h);
    hipLaunchKernelGGL(Glm5NextRmsNormKernel, dim3(static_cast<unsigned>(B)), dim3(256), 0, stream, ws.sub_in,
                       mtp.post_attn_norm, B, H, g.rms_norm_eps, ws.sub_norm);
    detail::RunMoeSublayerGpu(g, mtp.moe, ws.sub_norm, B, ws.sub_out, ws, stream);
    hipLaunchKernelGGL(Glm5NextAddInplaceKernel, dim3(static_cast<unsigned>((b_h + 255u) / 256u)), dim3(256), 0, stream,
                       ws.sub_in, ws.sub_out, b_h);
    hipLaunchKernelGGL(Glm5NextRmsNormKernel, dim3(static_cast<unsigned>(B)), dim3(256), 0, stream, ws.sub_in,
                       mtp.shared_head_norm, B, H, g.rms_norm_eps, ws.prev_last_hidden);
    LaunchGlm5NextLinear(dw.lm_head, ws.prev_last_hidden, B, g.vocab_size, ws.logits, ws.exl3, stream);
    hipLaunchKernelGGL(Glm5NextArgmaxRowsKernel, dim3(static_cast<unsigned>(B)), dim3(256), 0, stream, ws.logits, B,
                       g.vocab_size, ws.d_tokens);

    std::vector<int> next_tok(static_cast<size_t>(B), 0);
    HIP_OK(hipMemcpyAsync(next_tok.data(), ws.d_tokens, next_tok.size() * sizeof(int), hipMemcpyDeviceToHost, stream));
    HIP_OK(hipStreamSynchronize(stream));
    for (int b = 0; b < B; ++b) {
      const int mpos = base_pos[static_cast<size_t>(b)] + j;
      states[static_cast<size_t>(b)]->mtp_warmed_pos = std::max(states[static_cast<size_t>(b)]->mtp_warmed_pos, mpos + 1);
      out[static_cast<size_t>(b)].push_back(next_tok[static_cast<size_t>(b)]);
    }
    cur_tok = std::move(next_tok);
  }
  return out;
}

}  // namespace crucible::glm5next
