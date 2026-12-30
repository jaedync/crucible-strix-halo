// Production-speed zero-sync GPU forward orchestrator for GLM-5.3-Flash (glm5_next):
//   - BF16 token embedding + validated multimodal vision embedding splice (image_slot_map)
//   - 4-stream mHC expansion/collapse across hybrid 34 BF16-KDA + 11 NoPE FP8-MLA / BF16-DSA layers
//   - Device-side DSA top-K block selection + lockstep incremental kpool=4 compression (ZERO mid-layer host sync!)
//   - Device-routed fused Top-K MoE EXL3 dispatch (gate+up+SwiGLU+down_in + down+combine, ZERO router D2H sync!)
//   - Native Wave32 WMMA prefill GEMM (T >= 8) + batched multi-slot concurrent decode (shared 101.3 GiB weight reads!)
//   - 1-layer MTP speculative draft proposal + committed-token Layer-45 KV/indexer warming (layers.45.*)
//   - Standalone glm5_next_vision encoder (split EXL3 q/k/v_proj or dense qkv fallback)
#pragma once

#include "scratch_plan.h"

#include <cstddef>
#include <cstdint>
#include <optional>

namespace crucible::glm5next {

struct Glm5NextMlaSplitKScratchPlan {
  size_t olat_offset = 0, m_offset = 0, l_offset = 0;
};

inline std::optional<Glm5NextMlaSplitKScratchPlan> PlanGlm5NextMlaSplitKScratch(
    int chunk, int s_k, int nh, int kv_lora_rank, int mla_prefill_chunk, bool half_io) noexcept {
  if (chunk <= 0 || s_k <= 0 || nh != 64 || kv_lora_rank != 512 || mla_prefill_chunk <= 0) return std::nullopt;
  auto add_align = [](size_t a, size_t b, size_t& out) noexcept {
    size_t s = 0, s2 = 0;
    if (__builtin_add_overflow(a, b, &s) || __builtin_add_overflow(s, kGpuWeightAlign - 1, &s2)) return false;
    out = s2 & ~(kGpuWeightAlign - 1);
    return true;
  };
  size_t qabs_sz = 0, olat_off = 0, m_off = 0, ml_sz = 0, l_off = 0, qabs_need = 0, cs = 0, olat_need = 0, molat_cap = 0;
  const size_t nh_r = size_t(nh) * size_t(kv_lora_rank);
  if (__builtin_mul_overflow(size_t(chunk), nh_r * sizeof(uint16_t), &qabs_sz) || !add_align(0, qabs_sz, olat_off) ||
      !add_align(olat_off, qabs_sz, m_off) || __builtin_mul_overflow(size_t(chunk), size_t(s_k), &cs) ||
      __builtin_mul_overflow(cs, size_t(nh) * sizeof(float), &ml_sz) || !add_align(m_off, ml_sz, l_off) ||
      !add_align(l_off, ml_sz, qabs_need) || __builtin_mul_overflow(cs, nh_r * sizeof(float), &olat_need) ||
      __builtin_mul_overflow(size_t(mla_prefill_chunk), nh_r * (half_io ? sizeof(uint16_t) : sizeof(float)), &molat_cap)) {
    return std::nullopt;
  }
  const size_t mqabs_cap = half_io ? std::max(molat_cap, size_t(32) * nh_r * sizeof(float)) : molat_cap;
  if (qabs_need > mqabs_cap || olat_need > molat_cap) return std::nullopt;
  return Glm5NextMlaSplitKScratchPlan{olat_off, m_off, l_off};
}

}  // namespace crucible::glm5next

#ifndef GLM5NEXT_SPLITK_SCRATCH_ONLY
#include "../../gfx1151/graph.h"
#include "../../layers/ablation_inplace_device.h"
#include "../../layers/numerics.h"
#include "cpu_ref.h"
#include "draft_chain.h"
#include "gpu_exl3_kernels.h"
#include "gpu_head_screen.h"
#include "gpu_kda_kernels.h"
#include "gpu_kda_wy.h"
#include "gpu_mhc_kernels.h"
#include "gpu_mla_dsa_kernels.h"
#include "gpu_moe_kernels.h"
#include "gpu_moe_rows.h"
#include "gpu_prefill_projection.h"
#include "gpu_state.h"
#include "gpu_vision_attention.h"
#include "gpu_vision_kernels.h"
#include "gpu_weights.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <climits>
#include <cmath>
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

// Clamped IEEE-754 RNE FP16-stream variant of Glm5NextEmbedBroadcastKernel (off under CRUCIBLE_EXACT=1!).
// Grid: T blocks, Block: 256 threads. SCRATCH=0.
__global__ void __launch_bounds__(256) Glm5NextEmbedBroadcastStreamsF16Kernel(
    const uint16_t* __restrict__ embed_bf16_vxh, const int* __restrict__ tokens_t,
    const float* __restrict__ image_embeds_ixh, const int* __restrict__ image_slot_of_tok_t,
    int T, int vocab_size, int m, int hidden, __half* __restrict__ out_streams_f16_txmxd) {
  const int t = static_cast<int>(blockIdx.x);
  if (t >= T || m <= 0 || hidden <= 0) return;
  const int img_slot = image_slot_of_tok_t ? image_slot_of_tok_t[t] : -1;
  const float* img_src = (img_slot >= 0 && image_embeds_ixh)
                             ? (image_embeds_ixh + static_cast<size_t>(img_slot) * static_cast<size_t>(hidden))
                             : nullptr;
  int tok = tokens_t[t];
  if (tok < 0 || tok >= vocab_size) tok = 0;
  const uint16_t* tok_src = embed_bf16_vxh + static_cast<size_t>(tok) * static_cast<size_t>(hidden);

  __half* dst_t = out_streams_f16_txmxd + static_cast<size_t>(t) * static_cast<size_t>(m) * static_cast<size_t>(hidden);
  for (int i = static_cast<int>(threadIdx.x); i < hidden; i += 256) {
    const float v = img_src ? img_src[i] : __uint_as_float(static_cast<uint32_t>(tok_src[i]) << 16);
    const __half vh = __float2half_rn(crucible::ClampFp16Range(v));
    for (int s = 0; s < m; ++s) {
      dst_t[static_cast<size_t>(s) * static_cast<size_t>(hidden) + static_cast<size_t>(i)] = vh;
    }
  }
}

// Async zero-sync small token array writer (up to 32 ints passed by value in kernarg; zero H2D sync!).
// Grid: 1 block, Block: 32 threads. SCRATCH=0.
struct Glm5NextSmallIntVec32 {
  int v[32];
};

__global__ void __launch_bounds__(32) Glm5NextWriteTokensKernel(
    Glm5NextSmallIntVec32 toks, int n, int* __restrict__ out) {
  const int tid = static_cast<int>(threadIdx.x);
  if (tid < n) out[tid] = toks.v[tid];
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

inline void WriteTokensAsync(int* dst, const int* h_src, int count, hipStream_t stream) {
  if (count <= 0) return;
  if (count <= 32) {
    Glm5NextSmallIntVec32 vec{};
    for (int i = 0; i < count; ++i) vec.v[i] = h_src[i];
    hipLaunchKernelGGL(Glm5NextWriteTokensKernel, dim3(1), dim3(32), 0, stream, vec, count, dst);
    return;
  }
  CopyHostToDeviceSync(dst, h_src, static_cast<size_t>(count), stream);
}

inline void LaunchMlaFastDispatch(const float* q_ptr, const __half* w_uk_f16, const __half* w_uv_f16,
                                  const Glm5NextMlaDecodeBatchArgs& args, int chunk, int nh, int Dq, int Dv,
                                  float* scratch_qabs, float* o_ptr, hipStream_t stream) {
  if (chunk == 1) {
    hipLaunchKernelGGL(Glm5NextMlaAbsorbedDecodeFastKernel<1>, dim3(static_cast<unsigned>(nh)), dim3(256), 0, stream,
                       q_ptr, w_uk_f16, w_uv_f16, args, nh, Dq, Dv, o_ptr);
  } else if (chunk == 2) {
    hipLaunchKernelGGL(Glm5NextMlaAbsorbedDecodeFastKernel<2>, dim3(static_cast<unsigned>(nh)), dim3(256), 0, stream,
                       q_ptr, w_uk_f16, w_uv_f16, args, nh, Dq, Dv, o_ptr);
  } else if (chunk == 3) {
    hipLaunchKernelGGL(Glm5NextMlaAbsorbedDecodeFastKernel<3>, dim3(static_cast<unsigned>(nh)), dim3(256), 0, stream,
                       q_ptr, w_uk_f16, w_uv_f16, args, nh, Dq, Dv, o_ptr);
  } else if (chunk == 4) {
    hipLaunchKernelGGL(Glm5NextMlaAbsorbedDecodeFastKernel<4>, dim3(static_cast<unsigned>(nh)), dim3(256), 0, stream,
                       q_ptr, w_uk_f16, w_uv_f16, args, nh, Dq, Dv, o_ptr);
  } else if (chunk <= 8) {
    hipLaunchKernelGGL(Glm5NextMlaAbsorbedDecodeFastBatchKernel<8>, dim3(static_cast<unsigned>(nh)), dim3(256), 0,
                       stream, q_ptr, w_uk_f16, w_uv_f16, args, chunk, nh, Dq, Dv, scratch_qabs, o_ptr);
  } else {
    hipLaunchKernelGGL(Glm5NextMlaAbsorbedDecodeFastBatchKernel<16>, dim3(static_cast<unsigned>(nh)), dim3(256), 0,
                       stream, q_ptr, w_uk_f16, w_uv_f16, args, chunk, nh, Dq, Dv, scratch_qabs, o_ptr);
  }
}

// Shared-KV Split-K 64-Head BF16 WMMA decode/verify MLA (loads FP8 KV ONCE for all 64 heads -> 64x less KV traffic!).
// Gated off under CRUCIBLE_EXACT=1; requires nh == 64, R == 512, Dq <= kMlaMaxHeadDim, 1 <= chunk <= 16,
// and ws.mla_prefill_chunk >= 64 (guarantees >= 4 MiB in ws.mla_q_abs and ws.mla_o_lat).
inline bool LaunchMlaSplitKSparseWmma(const float* q_ptr, const __half* w_uk_f16, const __half* w_uv_f16,
                                      const Glm5NextMlaDecodeBatchArgs& args, int chunk, int nh, int Dq, int Dv,
                                      Glm5NextDeviceWorkspace& ws, float* o_ptr, hipStream_t stream) {
  if (crucible::NumericsExact() || nh != 64 || ws.cfg.geom.kv_lora_rank != 512 || Dq <= 0 || Dq > kMlaMaxHeadDim ||
      Dv <= 0 || chunk < 1 || chunk > 16 || ws.mla_prefill_chunk < 64) {
    return false;
  }
  const int s_k = (chunk <= 2) ? 16 : ((chunk <= 4) ? 8 : ((chunk <= 8) ? 4 : 2));
  const bool half_io = (nh == 64 && ws.cfg.geom.kv_lora_rank == 512 && (Dq % 16) == 0 && (Dv % 128) == 0);
  const auto sp = PlanGlm5NextMlaSplitKScratch(chunk, s_k, nh, ws.cfg.geom.kv_lora_rank, ws.mla_prefill_chunk, half_io);
  if (!sp.has_value()) return false;
  uint8_t* qabs_bytes = reinterpret_cast<uint8_t*>(ws.mla_q_abs);
  uint16_t* qabs_bf16 = reinterpret_cast<uint16_t*>(qabs_bytes);
  __half* olat_f16 = reinterpret_cast<__half*>(qabs_bytes + sp->olat_offset);
  float* m_part = reinterpret_cast<float*>(qabs_bytes + sp->m_offset);
  float* l_part = reinterpret_cast<float*>(qabs_bytes + sp->l_offset);
  float* o_part = ws.mla_o_lat;

  const dim3 abs_grid(static_cast<unsigned>(nh), 2u);
  if (chunk == 1) {
    hipLaunchKernelGGL(Glm5NextMlaAbsorbQDecodeBf16Kernel<1>, abs_grid, dim3(256), 0, stream, q_ptr, w_uk_f16, chunk,
                       nh, Dq, qabs_bf16);
  } else if (chunk <= 4) {
    hipLaunchKernelGGL(Glm5NextMlaAbsorbQDecodeBf16Kernel<4>, abs_grid, dim3(256), 0, stream, q_ptr, w_uk_f16, chunk,
                       nh, Dq, qabs_bf16);
  } else if (chunk <= 8) {
    hipLaunchKernelGGL(Glm5NextMlaAbsorbQDecodeBf16Kernel<8>, abs_grid, dim3(256), 0, stream, q_ptr, w_uk_f16, chunk,
                       nh, Dq, qabs_bf16);
  } else {
    hipLaunchKernelGGL(Glm5NextMlaAbsorbQDecodeBf16Kernel<16>, abs_grid, dim3(256), 0, stream, q_ptr, w_uk_f16, chunk,
                       nh, Dq, qabs_bf16);
  }

  hipLaunchKernelGGL(Glm5NextMlaFlash64HeadSplitKWmmaKernel,
                     dim3(static_cast<unsigned>(s_k), static_cast<unsigned>(chunk)), dim3(512), 0, stream, qabs_bf16,
                     args, chunk, Dq, o_part, m_part, l_part);
  hipLaunchKernelGGL(Glm5NextMlaSplitKMergeKernel, dim3(64u, static_cast<unsigned>(chunk)), dim3(256), 0, stream,
                     o_part, m_part, l_part, chunk, s_k, olat_f16);

  if (chunk == 1) {
    hipLaunchKernelGGL(Glm5NextMlaUnabsorbVDecodeF16Kernel<1>, abs_grid, dim3(256), 0, stream, olat_f16, w_uv_f16,
                       chunk, nh, Dv, o_ptr);
  } else if (chunk <= 4) {
    hipLaunchKernelGGL(Glm5NextMlaUnabsorbVDecodeF16Kernel<4>, abs_grid, dim3(256), 0, stream, olat_f16, w_uv_f16,
                       chunk, nh, Dv, o_ptr);
  } else if (chunk <= 8) {
    hipLaunchKernelGGL(Glm5NextMlaUnabsorbVDecodeF16Kernel<8>, abs_grid, dim3(256), 0, stream, olat_f16, w_uv_f16,
                       chunk, nh, Dv, o_ptr);
  } else {
    hipLaunchKernelGGL(Glm5NextMlaUnabsorbVDecodeF16Kernel<16>, abs_grid, dim3(256), 0, stream, olat_f16, w_uv_f16,
                       chunk, nh, Dv, o_ptr);
  }
  return true;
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
  const int flat_d = M * H;
  // High-bandwidth 4-row-per-block LDS mHC projection with fixed S = 8 (48 blocks -> saturates 40 CUs,
  // 4x less streams traffic, 0-ULP bit-exact across T = 1..16!). Constant max_r guard ensures T=1 and T=2..16
  // always take the identical S = 8 path on a given workspace.
  constexpr int kFastS = 8;
  const size_t fast_need = static_cast<size_t>(kFastS) * static_cast<size_t>(std::max({16, ws.max_logit_rows, T})) * 25u;
  const size_t part_cap = 2u * static_cast<size_t>(ws.max_r) * static_cast<size_t>(out_d);
  const bool use_fast_lds =
      (M == 4 && out_d == 24 && (flat_d & 255) == 0 && (exact_decode || T <= 31) && fast_need <= part_cap);
  if (use_fast_lds) {
    float* sq_part = ws.mhc_raw_part + static_cast<size_t>(kFastS) * static_cast<size_t>(T) * 24u;
    if (prof) prof->Start();
    if (T == 1) {
      hipLaunchKernelGGL(Glm5NextMhcProjectDotF16FastKernel<1>, dim3(6u, static_cast<unsigned>(kFastS), 1u), dim3(128),
                         0, stream, streams, hc.fn_f16, T, flat_d, kFastS, ws.mhc_raw_part, sq_part);
    } else if (T <= 4) {
      hipLaunchKernelGGL(Glm5NextMhcProjectDotF16FastKernel<4>, dim3(6u, static_cast<unsigned>(kFastS), 1u), dim3(128),
                         0, stream, streams, hc.fn_f16, T, flat_d, kFastS, ws.mhc_raw_part, sq_part);
    } else if (T <= 8) {
      hipLaunchKernelGGL(Glm5NextMhcProjectDotF16FastKernel<8>, dim3(6u, static_cast<unsigned>(kFastS), 1u), dim3(128),
                         0, stream, streams, hc.fn_f16, T, flat_d, kFastS, ws.mhc_raw_part, sq_part);
    } else {
      hipLaunchKernelGGL(Glm5NextMhcProjectDotF16FastKernel<16>,
                         dim3(6u, static_cast<unsigned>(kFastS), static_cast<unsigned>((T + 15) / 16)), dim3(128), 0,
                         stream, streams, hc.fn_f16, T, flat_d, kFastS, ws.mhc_raw_part, sq_part);
    }
    if (prof) prof->Stop(prof->mhc_dyn_ms);
    if (prof) prof->Start();
    hipLaunchKernelGGL(Glm5NextMhcSinkhornPreMixNormKernel, dim3(static_cast<unsigned>(T)), dim3(256), 0, stream,
                       streams, ws.mhc_raw_part, ws.mhc_inv_rms, hc.scale, hc.base, norm_w, T, M, H, kFastS,
                       sinkhorn_iters, hc_eps, rms_eps, ws.h_pre, ws.h_post, ws.h_res, ws.sub_norm, sq_part);
    if (prof) prof->Stop(prof->mhc_sink_ms);
  } else if (exact_decode || T <= 15) {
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

inline void LaunchMhcPreMixNormFastF16Streams(const __half* streams_f16, const Glm5NextDeviceMhcWeights& hc,
                                              const float* norm_w, int T, int M, int H, int sinkhorn_iters,
                                              float hc_eps, float rms_eps, Glm5NextDeviceWorkspace& ws,
                                              hipStream_t stream, Glm5NextStepProfiler* prof = nullptr) {
  if (prof) prof->Start();
  hipLaunchKernelGGL(Glm5NextMhcDynamicCoeffsF16SinglePassStreamsF16Kernel, dim3(static_cast<unsigned>((T + 15) / 16)),
                     dim3(256), 0, stream, streams_f16, hc.fn_f16, T, M, H, rms_eps, ws.mhc_raw_part, ws.mhc_inv_rms);
  if (prof) prof->Stop(prof->mhc_dyn_ms);
  if (prof) prof->Start();
  hipLaunchKernelGGL(Glm5NextMhcSinkhornPreMixNormStreamsF16Kernel, dim3(static_cast<unsigned>(T)), dim3(256), 0,
                     stream, streams_f16, ws.mhc_raw_part, ws.mhc_inv_rms, hc.scale, hc.base, norm_w, T, H,
                     sinkhorn_iters, hc_eps, rms_eps, ws.h_pre, ws.h_post, ws.h_res, ws.sub_norm);
  if (prof) prof->Stop(prof->mhc_sink_ms);
}

inline void LaunchMhcPostResUpdateFast(const float* cur_streams, const float* sub_out, const float* h_res,
                                       const float* h_post, int T, int M, int H, float* nxt_streams,
                                       hipStream_t stream) {
  if (M == 4 && (H & 3) == 0 && T <= 8 && H >= 1024) {
    const unsigned gx = static_cast<unsigned>(((H >> 2) + 127) / 128);
    hipLaunchKernelGGL(Glm5NextMhcPostResUpdateFusedSplitKernel, dim3(gx, static_cast<unsigned>(T)), dim3(128), 0,
                       stream, cur_streams, sub_out, h_res, h_post, T, H, nxt_streams);
  } else if (M == 4 && (H & 3) == 0) {
    hipLaunchKernelGGL(Glm5NextMhcPostResUpdateFusedKernel, dim3(static_cast<unsigned>(T)), dim3(256), 0, stream,
                       cur_streams, sub_out, h_res, h_post, T, H, nxt_streams);
  } else {
    hipLaunchKernelGGL(Glm5NextMhcPostResUpdateKernel, dim3(static_cast<unsigned>(T * M)), dim3(256), 0, stream,
                       cur_streams, sub_out, h_res, h_post, T, M, H, nxt_streams);
  }
}

inline void LaunchMhcPostResUpdateFastF16Streams(const __half* cur_streams, const float* sub_out, const float* h_res,
                                                 const float* h_post, int T, int H, __half* nxt_streams,
                                                 hipStream_t stream) {
  hipLaunchKernelGGL(Glm5NextMhcPostResUpdateFusedStreamsF16Kernel, dim3(static_cast<unsigned>(T)), dim3(256), 0,
                     stream, cur_streams, sub_out, h_res, h_post, T, H, nxt_streams);
}

inline void LaunchLinearF16Fast(const __half* w_f16, const float* x_txi, int T, int out_dim, int in_dim,
                                float* out_txo, hipStream_t stream, bool exact_decode = false) {
  LaunchGlm5NextLinearF16Impl(w_f16, nullptr, x_txi, T, out_dim, in_dim, out_txo, stream, exact_decode);
}

struct MoePostF16 {
  const __half* current = nullptr;
  __half* next = nullptr;
};

__global__ void __launch_bounds__(256) Glm5NextMoeGroupedPostF16Kernel(
    const float* __restrict__ weights, const int* __restrict__ rows, const __half* __restrict__ down,
    const float* __restrict__ shared, int tokens, int top_k, int width, const float* __restrict__ res,
    const float* __restrict__ post, const __half* __restrict__ current, __half* __restrict__ next) {
  auto load = [=](int t, int i) {
    return Glm5NextMoeGroupedCombine4(weights, rows, down, shared, t, top_k, width, i * 4);
  };
  Glm5NextMhcPostResUpdateF16Body(current, load, res, post, tokens, width, next);
}

inline void LaunchMoeGroupedPostF16(const float* weights, const int* rows, const __half* down, const float* shared,
                                    int tokens, int top_k, int width, size_t start, const float* res, const float* post,
                                    MoePostF16 streams, hipStream_t stream) {
  // Routing indices are local to the MoE chunk. Only the four residual streams and their coefficients span chunks.
  const size_t offset = start * 4 * width;
  if (tokens >= 512 && top_k == 8 && width % 8 == 0) {
    hipLaunchKernelGGL(Glm5NextMoeGroupedPostTile8Kernel, dim3((width + 2047) / 2048, tokens), dim3(256), 0, stream,
                       weights, rows, down, shared, tokens, width, res + start * 16, post + start * 4,
                       streams.current + offset, streams.next + offset);
    return;
  }
  hipLaunchKernelGGL(Glm5NextMoeGroupedPostF16Kernel, dim3(static_cast<unsigned>(tokens)), dim3(256), 0, stream,
                     weights, rows, down, shared, tokens, top_k, width, res + start * 16, post + start * 4,
                     streams.current + offset, streams.next + offset);
}

// True only when grouped prefill wrote the next mHC streams instead of the FP32 sublayer output.
inline bool RunMoeSublayerGpu(const Glm5NextGeometry& g, const Glm5NextDeviceMoeWeights& moe, const float* d_in_txh,
                              int T, float* d_out_txh, Glm5NextDeviceWorkspace& ws, hipStream_t stream,
                              bool exact_decode = false, Glm5NextStepProfiler* prof = nullptr, MoePostF16 streams = {}) {
  const int H = g.hidden_size;
  const int I = g.moe_intermediate_size;
  const int E = g.n_routed_experts;
  const int K = ws.moe_route.top_k;
  const int moe_chunk_tokens = ws.moe_route.ChunkTokens(ws.max_r);
  const size_t fp32_cap = ws.moe_route.Fp32PartTk(ws.max_r);
  if (K < 1 || K > ws.moe_top_k_cap || T > ws.max_r || fp32_cap > ws.moe_fp32_part_tk_cap) {
    throw std::invalid_argument("glm5_next moe: route exceeds workspace capacity");
  }

  // 1. Router logits + sigmoid noaux_tc top-K selection (64x128 WMMA for T >= 32 prefill, 72-block LDS F16 for decode!).
  if (prof) prof->Start();
  if (!exact_decode && H == 4096 && E == 288 && Glm5NextFullProjectionRows(T)) {
    LaunchRouterFull(d_in_txh, moe.router_w_f16, T, ws.router_logits, stream);
  } else if (!exact_decode && H == 4096 && E == 288 && T >= 32 && T <= 4096) {
    LaunchRouterRows(d_in_txh, moe.router_w_f16, T, ws.router_logits, stream);
  } else if (!exact_decode && T >= 32 && (H & 15) == 0) {
    LaunchLinearF16Fast(moe.router_w_f16, d_in_txh, T, E, H, ws.router_logits, stream, false);
  } else {
    LaunchLinearF16Fast(moe.router_w_f16, d_in_txh, T, E, H, ws.router_logits, stream, /*exact_decode=*/true);
  }
  hipLaunchKernelGGL(Glm5NextMoeRouterNoAuxTcKernel, dim3(static_cast<unsigned>(T)), dim3(256), 0, stream,
                     ws.router_logits, moe.correction_bias, T, E, K, g.n_group, g.topk_group,
                     g.norm_topk_prob ? 1 : 0, g.routed_scaling_factor, ws.topk_ids, ws.topk_weights,
                     g.NativeTopK(), ws.moe_route.alpha_norm ? 1 : 0);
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
    const size_t part_cap = fp32_cap * size_t(I);
    const size_t lds_sh = CheckedMulBytes(static_cast<size_t>(T) * static_cast<size_t>(a_blks / split_s) * 8u, sizeof(uint32_t));
    const bool fused_sh_gu =
        ((T >= 1 && T <= 4) && moe.shared.gate.IsExl3() && moe.shared.up.IsExl3() &&
         !crucible::HalfDecodeK(moe.shared.gate.k) && !crucible::HalfDecodeK(moe.shared.up.k) &&
         !moe.shared.gate.bias && !moe.shared.up.bias && (H % 128) == 0 && (sw % 128) == 0 &&
         (((a_blks / split_s) & 7) == 0) && ws.exl3.done != nullptr &&
         static_cast<size_t>(2 * sw_groups) <= (ws.exl3.max_io / 128u) && part_need <= part_cap && lds_sh <= 49152u);
    const size_t lds_sh_stag = CheckedMulBytes(static_cast<size_t>(T) * static_cast<size_t>(a_blks) * 8u, sizeof(uint32_t));
    const bool fast_sh_gu_k6 =
        (!crucible::NumericsExact() && (T >= 1 && T <= 4) && moe.shared.gate.IsExl3() && moe.shared.up.IsExl3() &&
         moe.shared.gate.k == 6 && moe.shared.up.k == 6 && !moe.shared.gate.bias && !moe.shared.up.bias &&
         (H % 128) == 0 && (sw % 128) == 0 && ((a_blks & 7) == 0) && lds_sh_stag <= 32768u);
    if (fast_sh_gu_k6) {
      const dim3 sh_grid(static_cast<unsigned>(std::min(40, 2 * sw_groups)));
      if (T == 4) {
        hipLaunchKernelGGL(Glm5NextSharedGateUpStagB128K6Kernel<4>, sh_grid, dim3(256), lds_sh_stag, stream,
                           moe.shared.gate.tiles, moe.shared.gate.suh, moe.shared.gate.svh, moe.shared.up.tiles,
                           moe.shared.up.suh, moe.shared.up.svh, d_in_txh, ws.mlp_g, ws.mlp_u, H, sw);
      } else if (T == 3) {
        hipLaunchKernelGGL(Glm5NextSharedGateUpStagB128K6Kernel<3>, sh_grid, dim3(256), lds_sh_stag, stream,
                           moe.shared.gate.tiles, moe.shared.gate.suh, moe.shared.gate.svh, moe.shared.up.tiles,
                           moe.shared.up.suh, moe.shared.up.svh, d_in_txh, ws.mlp_g, ws.mlp_u, H, sw);
      } else if (T == 2) {
        hipLaunchKernelGGL(Glm5NextSharedGateUpStagB128K6Kernel<2>, sh_grid, dim3(256), lds_sh_stag, stream,
                           moe.shared.gate.tiles, moe.shared.gate.suh, moe.shared.gate.svh, moe.shared.up.tiles,
                           moe.shared.up.suh, moe.shared.up.svh, d_in_txh, ws.mlp_g, ws.mlp_u, H, sw);
      } else {
        hipLaunchKernelGGL(Glm5NextSharedGateUpStagB128K6Kernel<1>, sh_grid, dim3(256), lds_sh_stag, stream,
                           moe.shared.gate.tiles, moe.shared.gate.suh, moe.shared.gate.svh, moe.shared.up.tiles,
                           moe.shared.up.suh, moe.shared.up.svh, d_in_txh, ws.mlp_g, ws.mlp_u, H, sw);
      }
    } else if (fused_sh_gu) {
      const dim3 sh_grid(static_cast<unsigned>(sw_groups), static_cast<unsigned>(split_s), 2u);
      if (T == 4) {
        hipLaunchKernelGGL(Glm5NextSharedGateUpFusedGemvKernel<4>, sh_grid, dim3(256), lds_sh, stream,
                           moe.shared.gate.tiles, moe.shared.gate.suh, moe.shared.gate.svh, moe.shared.up.tiles,
                           moe.shared.up.suh, moe.shared.up.svh, d_in_txh, ws.moe_part_g, ws.moe_part_u, ws.exl3.done,
                           ws.mlp_g, ws.mlp_u, H, sw, moe.shared.gate.k, moe.shared.up.k, split_s);
      } else if (T == 3) {
        hipLaunchKernelGGL(Glm5NextSharedGateUpFusedGemvKernel<3>, sh_grid, dim3(256), lds_sh, stream,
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

  // Inspect per-projection expert bit widths so mixed-K layers dispatch fast kernels per present width.
  auto wmma_ok_k = [](int k) noexcept { return (k >= 2 && k <= 8) || k == 25 || k == 35; };
  uint32_t int_mask_g = 0u, int_mask_u = 0u, int_mask_d = 0u;
  bool has_k25_g = false, has_k35_g = false;
  bool has_k25_u = false, has_k35_u = false;
  bool has_k25_d = false, has_k35_d = false;
  bool all_wmma = moe.all_experts_exl3 && moe.d_experts && (moe.experts.size() == static_cast<size_t>(E));
  if (moe.all_experts_exl3 && moe.d_experts) {
    if (moe.experts.size() == static_cast<size_t>(E)) {
      for (int e = 0; e < E; ++e) {
        const auto& ex = moe.experts[static_cast<size_t>(e)];
        if (!wmma_ok_k(ex.gate.k) || !wmma_ok_k(ex.up.k) || !wmma_ok_k(ex.down.k)) {
          all_wmma = false;
        }
        if (ex.gate.k >= 2 && ex.gate.k <= 8) int_mask_g |= (1u << ex.gate.k);
        if (ex.up.k >= 2 && ex.up.k <= 8) int_mask_u |= (1u << ex.up.k);
        if (ex.down.k >= 2 && ex.down.k <= 8) int_mask_d |= (1u << ex.down.k);
        if (ex.gate.k == 25) has_k25_g = true;
        if (ex.gate.k == 35) has_k35_g = true;
        if (ex.up.k == 25) has_k25_u = true;
        if (ex.up.k == 35) has_k35_u = true;
        if (ex.down.k == 25) has_k25_d = true;
        if (ex.down.k == 35) has_k35_d = true;
      }
    } else {
      all_wmma = false;
      if (moe.has_int_experts) int_mask_g = int_mask_u = int_mask_d = 0x1fcu;
      if (moe.has_half_experts) {
        has_k25_g = has_k25_u = has_k25_d = true;
        has_k35_g = has_k35_u = has_k35_d = !moe.all_k25;
      }
    }
  }
  constexpr uint32_t kFastIntMask = (1u << 2) | (1u << 3) | (1u << 4);
  constexpr uint32_t kSlowIntMask = (1u << 5) | (1u << 6) | (1u << 7) | (1u << 8);
  const uint32_t int_mask_gu = int_mask_g | int_mask_u;
  const bool has_k25_gu = has_k25_g || has_k25_u;
  const bool has_k35_gu = has_k35_g || has_k35_u;
  const bool has_half_g = has_k25_g || has_k35_g;
  const bool has_half_u = has_k25_u || has_k35_u;
  const bool has_half_d = has_k25_d || has_k35_d;

  // 3a. Zero-Sync Token-Grouped WMMA MoE Prefill (!exact_decode && T >= 16, T_chunk = 4096, RM = 8 (128 rows), FP16 partials!):
  //     Buckets tokens by expert ON DEVICE (ZERO D2H/H2D syncs across all 42 MoE layers!) and reads almost EVERY active
  //     expert's EXL3 matrix ONCE per chunk via RDNA3.5 Wave32 WMMA tensor cores (K=2..8, K=25, K=35)!
  if (!exact_decode && T >= 17 && all_wmma && (H % 128) == 0 && (I % 128) == 0) {
    const int chunk_cap = moe_chunk_tokens;
      const int cap = kGlm5NextMaxMoeTasksPerBucket;
      auto launch_int_wmma = [&](uint32_t k_mask, int max_tasks, int max_lo, int max_hi,
                                 const Glm5NextMoeWmmaTask* tasks_lo, const int* cnt_lo,
                                 const Glm5NextMoeWmmaTask* tasks_hi, const int* cnt_hi,
                                 const Glm5NextMoeWmmaTask* tasks_int, const int* cnt_int,
                                 const __half* xh_ptr, __half* out_ptr, int in_d, int out_d, int z_mode) {
        if (k_mask == 0u || max_tasks <= 0) return;
        auto launch_fast_k = [&](auto k_tag) {
          constexpr int kVal = decltype(k_tag)::value;
          if ((k_mask & (1u << kVal)) == 0u) return;
          if (max_lo > 0) {
            hipLaunchKernelGGL(Glm5NextMoeGroupedWmmaInt4W64Kernel<kVal>, dim3(static_cast<unsigned>(max_lo)),
                               dim3(128), 0, stream, moe.d_experts, tasks_lo, cnt_lo, xh_ptr, out_ptr,
                               in_d, out_d, z_mode);
          }
          if (max_hi > 0) {
            hipLaunchKernelGGL(Glm5NextMoeGroupedWmmaInt8W128Kernel<kVal>, dim3(static_cast<unsigned>(max_hi)),
                               dim3(256), 0, stream, moe.d_experts, tasks_hi, cnt_hi, xh_ptr, out_ptr,
                               in_d, out_d, z_mode);
          }
        };
        launch_fast_k(std::integral_constant<int, 2>{});
        launch_fast_k(std::integral_constant<int, 3>{});
        launch_fast_k(std::integral_constant<int, 4>{});
        if ((k_mask & kSlowIntMask) != 0u) {
          hipLaunchKernelGGL(Glm5NextMoeGroupedWmmaIntKernel, dim3(static_cast<unsigned>(max_tasks)), dim3(128), 0,
                             stream, moe.d_experts, tasks_int, cnt_int, xh_ptr, out_ptr, in_d, out_d, z_mode, 5);
        }
      };
      for (int t0 = 0; t0 < T; t0 += chunk_cap) {
        const int tc = std::min(chunk_cap, T - t0);
        const int tk = tc * K;
        const auto bounds = Glm5NextMoeTileBounds(E, tk);
        const int max_gu_lo = bounds.low * (I / 128);
        const int max_gu_hi = bounds.high * (I / 128);
        const int max_gu_int = bounds.all * (I / 128);
        const int max_dn_lo = bounds.low * (H / 128);
        const int max_dn_hi = bounds.high * (H / 128);
        const int max_dn_int = bounds.all * (H / 128);
        if (max_gu_int > cap || max_dn_int > cap) {
          throw std::runtime_error("glm5_next moe: grouped WMMA task bound exceeds workspace capacity");
        }
        const float* x_c = d_in_txh + static_cast<size_t>(t0) * static_cast<size_t>(H);
        const int* ids_c = ws.topk_ids + static_cast<size_t>(t0) * static_cast<size_t>(K);
        const float* wt_c = ws.topk_weights + static_cast<size_t>(t0) * static_cast<size_t>(K);
        const float* sh_c = shared_ptr ? (shared_ptr + static_cast<size_t>(t0) * static_cast<size_t>(H)) : nullptr;
        float* out_c = d_out_txh + static_cast<size_t>(t0) * static_cast<size_t>(H);

        // 1-block device task builder (ZERO host syncs, 256-row tasks split into low-VGPR <=64 & high-M 65..256!).
        if (prof) prof->Start();
        hipLaunchKernelGGL(Glm5NextMoeBuildGroupedTasksKernel, dim3(1), dim3(256), 0, stream, ids_c, moe.d_experts,
                           tc, K, E, H, I, cap, ws.moe_tok_of_row, ws.moe_exp_of_row, ws.moe_row_of_tk, ws.moe_tasks,
                           ws.moe_task_counts);

        const int* d_exp_starts = ws.moe_task_counts + kGlm5NextMoeTaskBuckets;
        const int* d_exp_counts = ws.moe_task_counts + kGlm5NextMoeTaskBuckets + kMoeMaxExperts;

        // Shared projections have finished on this stream. Reuse their packed input until both gathers finish.
        if (tc >= 512 && K == 8 && H == 4096 && ws.exl3.xh_packed &&
            size_t(tc) * H <= ws.exl3.xh_packed_elems && !crucible::NumericsExact()) {
          hipLaunchKernelGGL(Glm5NextMoeStageInputKernel, dim3(H / 128, (tc + 7) / 8), dim3(256), 0, stream,
                             x_c, ws.exl3.xh_packed, tc, H);
          hipLaunchKernelGGL(Glm5NextMoeGroupedTileInKernel, dim3((tk + 7) / 8, H / 128), dim3(256), 0, stream,
                             ws.exl3.xh_packed, moe.d_experts, ws.moe_tok_of_row, ws.moe_exp_of_row,
                             d_exp_starts, d_exp_counts, tk, H, ws.moe_xh_g, ws.moe_xh_u, tc);
        } else {
          hipLaunchKernelGGL(Glm5NextMoeGroupedInKernel, dim3(H / 128, (tk + 7) / 8), dim3(256), 0, stream,
                             x_c, moe.d_experts, ws.moe_tok_of_row, ws.moe_exp_of_row, d_exp_starts, d_exp_counts,
                             tk, H, ws.moe_xh_g, ws.moe_xh_u);
        }
        if (prof) prof->Stop(prof->moe_in_ms);

        // Short groups reuse inputs across two column tiles. Long groups pipeline the next K step.
        if (prof) prof->Start();
        const size_t cap_u = static_cast<size_t>(cap);
        if (has_half_g) {
          if (max_gu_lo > 0) {
            hipLaunchKernelGGL(Glm5NextMoeGroupedWmmaHalf4W64Kernel, dim3(static_cast<unsigned>(max_gu_lo)), dim3(128),
                               0, stream, moe.d_experts, ws.moe_tasks, ws.moe_task_counts, ws.moe_xh_g, ws.moe_part_g_h,
                               H, I, 0);
          }
          if (max_gu_hi > 0) {
            hipLaunchKernelGGL(Glm5NextMoeGroupedWmmaHalf8W128Kernel, dim3(static_cast<unsigned>(max_gu_hi)), dim3(256),
                               0, stream, moe.d_experts, ws.moe_tasks + cap_u, ws.moe_task_counts + 1, ws.moe_xh_g,
                               ws.moe_part_g_h, H, I, 0);
          }
        }
        launch_int_wmma(int_mask_g, max_gu_int, max_gu_lo, max_gu_hi, ws.moe_tasks, ws.moe_task_counts,
                        ws.moe_tasks + cap_u, ws.moe_task_counts + 1, ws.moe_tasks + 2u * cap_u,
                        ws.moe_task_counts + 2, ws.moe_xh_g, ws.moe_part_g_h, H, I, 0);
        if (has_half_u) {
          if (max_gu_lo > 0) {
            hipLaunchKernelGGL(Glm5NextMoeGroupedWmmaHalf4W64Kernel, dim3(static_cast<unsigned>(max_gu_lo)), dim3(128),
                               0, stream, moe.d_experts, ws.moe_tasks, ws.moe_task_counts, ws.moe_xh_u, ws.moe_part_u_h,
                               H, I, 1);
          }
          if (max_gu_hi > 0) {
            hipLaunchKernelGGL(Glm5NextMoeGroupedWmmaHalf8W128Kernel, dim3(static_cast<unsigned>(max_gu_hi)), dim3(256),
                               0, stream, moe.d_experts, ws.moe_tasks + cap_u, ws.moe_task_counts + 1, ws.moe_xh_u,
                               ws.moe_part_u_h, H, I, 1);
          }
        }
        launch_int_wmma(int_mask_u, max_gu_int, max_gu_lo, max_gu_hi, ws.moe_tasks, ws.moe_task_counts,
                        ws.moe_tasks + cap_u, ws.moe_task_counts + 1, ws.moe_tasks + 2u * cap_u,
                        ws.moe_task_counts + 2, ws.moe_xh_u, ws.moe_part_u_h, H, I, 1);
        if (prof) prof->Stop(prof->moe_gu_ms);

        // Coalesced 8-row LDS-transposed ClampedSwiGLU + WHT128+down.suh -> packed [I/16][cnt][16] moe_xh_d.
        if (prof) prof->Start();
        hipLaunchKernelGGL(Glm5NextMoeGroupedMidKernel,
                           dim3(static_cast<unsigned>(I / 128), static_cast<unsigned>((tk + 7) / 8)), dim3(256), 0,
                           stream, moe.d_experts, ws.moe_exp_of_row, d_exp_starts, d_exp_counts, ws.moe_part_g_h,
                           ws.moe_part_u_h, tk, I, g.swiglu_limit, ws.moe_xh_d);
        if (prof) prof->Stop(prof->moe_mid_ms);

        // The down projection uses the same row split as gate and up.
        if (prof) prof->Start();
        if (has_half_d) {
          if (max_dn_lo > 0) {
            hipLaunchKernelGGL(Glm5NextMoeGroupedWmmaHalf4W64Kernel, dim3(static_cast<unsigned>(max_dn_lo)), dim3(128),
                               0, stream, moe.d_experts, ws.moe_tasks + 3u * cap_u, ws.moe_task_counts + 3, ws.moe_xh_d,
                               ws.moe_part_d_h, I, H, 2);
          }
          if (max_dn_hi > 0) {
            hipLaunchKernelGGL(Glm5NextMoeGroupedWmmaHalf8W128Kernel, dim3(static_cast<unsigned>(max_dn_hi)), dim3(256),
                               0, stream, moe.d_experts, ws.moe_tasks + 4u * cap_u, ws.moe_task_counts + 4, ws.moe_xh_d,
                               ws.moe_part_d_h, I, H, 2);
          }
        }
        launch_int_wmma(int_mask_d, max_dn_int, max_dn_lo, max_dn_hi, ws.moe_tasks + 3u * cap_u,
                        ws.moe_task_counts + 3, ws.moe_tasks + 4u * cap_u, ws.moe_task_counts + 4,
                        ws.moe_tasks + 5u * cap_u, ws.moe_task_counts + 5, ws.moe_xh_d, ws.moe_part_d_h, I, H, 2);
        if (prof) prof->Stop(prof->moe_dn_ms);

        if (prof) prof->Start();
        if (streams.next) {
          LaunchMoeGroupedPostF16(wt_c, ws.moe_row_of_tk, ws.moe_part_d_h, sh_c, tc, K, H, t0, ws.h_res, ws.h_post,
                                  streams, stream);
        } else {
          const int out_w = tc * (H / 128);
          hipLaunchKernelGGL(Glm5NextMoeGroupedCombineKernel, dim3(static_cast<unsigned>((out_w + 7) / 8)), dim3(256), 0,
                             stream, moe.d_experts, ids_c, wt_c, ws.moe_row_of_tk, ws.moe_part_d_h, sh_c, tc, K, H,
                             out_c);
        }
        if (prof) prof->Stop(prof->moe_comb_ms);
      }
      HIP_OK(hipGetLastError());
      return streams.next != nullptr;
  }

  // 3b. High-occupancy device-routed EXL3 GEMV dispatch (decode/verify + fallback when grouped WMMA is off):
  //     ZERO D2H router sync, 68 VGPRs, 0 B static LDS, bounded strictly by ws.moe_fp32_part_tk_cap!
  if (moe.all_experts_exl3 && moe.d_experts && (H % 128) == 0 && (I % 128) == 0) {
    auto pick_moe_split = [&](int in_d, int tc_cur) -> int {
      const int a_blks = in_d / 16;
      const int tc_ref = std::max(tc_cur, 4);
      const size_t lds_s1_4 = CheckedMulBytes(static_cast<size_t>(4) * static_cast<size_t>(a_blks) * 8u, sizeof(uint32_t));
      // Prefer S=1 whenever 4 rows fit in 32 KiB (0 B static LDS -> 2 WGs/CU, zero partial doubling, 100% bit-exact!).
      if (lds_s1_4 <= 32768u) return 1;
      if (moe_chunk_tokens >= tc_ref * 2 && (a_blks % 2) == 0 && ((a_blks / 2) % 8) == 0) return 2;
      return 1;
    };
    const int s_max = std::max(pick_moe_split(H, 1), pick_moe_split(I, 1));
    const int fp32_max_tokens = std::max(1, static_cast<int>(fp32_cap / (size_t(K) * s_max)));
    int chunk_cap = std::min(moe_chunk_tokens, fp32_max_tokens);
    // Glm5NextMoeRowsKernel reads each expert once for up to 32 rows. The other bit widths keep passes of 16 rows.
    auto rows_mask = [&](uint32_t mask, int in_d) {
      const bool rows_ok = !crucible::NumericsExact() && pick_moe_split(in_d, 1) == 1 && (in_d % 256) == 0;
      return rows_ok ? (mask & kFastIntMask) : 0u;
    };
    const uint32_t rows_gu = rows_mask(int_mask_gu, H), rows_d = rows_mask(int_mask_d, I);
    const uint32_t rest_gu = int_mask_gu & ~rows_gu, rest_d = int_mask_d & ~rows_d;
    const bool any_rest = rest_gu != 0u || rest_d != 0u || has_k25_gu || has_k35_gu || has_half_d;
    const int reuse_cap = any_rest ? kGlm5NextMoeDedupMaxTokens : kGlm5NextMoeRowsMaxTokens;
    if (exact_decode && T > reuse_cap && reuse_cap <= chunk_cap) chunk_cap = reuse_cap;
    // The prefill task list is free during a decode pass.
    static_assert(sizeof(Glm5NextMoeRowGroups) <= kGlm5NextMaxMoeTasks * sizeof(Glm5NextMoeWmmaTask));
    auto* row_groups = reinterpret_cast<Glm5NextMoeRowGroups*>(ws.moe_tasks);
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
      const bool any_int = (rest_gu != 0u || rest_d != 0u);
      const bool any_half = (has_k25_gu || has_k35_gu || has_half_d);
      const bool use_dedup =
          (tc >= 2 && tc <= reuse_cap && tk <= (any_rest ? kGlm5NextMoeDedupMaxBuckets : kGlm5NextMoeRowsMaxSlots) &&
           (!any_int || (lds_h_dedup <= 49152u && lds_i_dedup <= 49152u)) &&
           (!any_half || (lds_h_dedup_half <= 40960u && lds_i_dedup_half <= 40960u)));

      const bool use_rows = tc >= kGlm5NextMoeRowsMinTokens && (rows_gu != 0u || rows_d != 0u);
      auto launch_fast = [&](uint32_t mask, const __half* xa, const __half* xb, float* pa, float* pb, int in, int out, bool down) {
        if (use_rows) {
          LaunchGlm5NextMoeRows(mask, moe.d_experts, row_groups, tk, xa, xb, pa, pb, in, out, down, stream);
        } else {
          LaunchGlm5NextMoeFewRows(mask, moe.d_experts, ws.moe_dedup_buckets, ws.moe_dedup_count, xa, xb, pa, pb, in, out,
                                   down, stream);
        }
      };

      if (use_dedup) {
        if (any_rest || !use_rows) {
          hipLaunchKernelGGL(Glm5NextMoeDedupSmallBatchKernel, dim3(1), dim3(256), 0, stream, ids_c, tk,
                             ws.moe_dedup_buckets, ws.moe_dedup_count);
        }
        if (use_rows) {
          hipLaunchKernelGGL(Glm5NextMoeRowGroupsKernel, dim3(1), dim3(256), 0, stream, ids_c, tk, row_groups);
        }
        if (prof) prof->Stop(prof->moe_in_ms);
        if (prof) prof->Start();
        const dim3 gu_grid(static_cast<unsigned>(2 * (I / 128)), static_cast<unsigned>(tk * s_gu), 1u);
        if (has_k25_gu || has_k35_gu) {
          if (!crucible::NumericsExact() && has_k25_gu && !has_k35_gu && s_gu == 1 && (H % 256) == 0) {
            hipLaunchKernelGGL(Glm5NextMoeK25DedupFastKernel, dim3(40u), dim3(256), 0, stream,
                               moe.d_experts, ws.moe_dedup_buckets, ws.moe_dedup_count, ws.moe_xh_g, ws.moe_xh_u,
                               ws.moe_part_g, ws.moe_part_u, H, I, 0);
          } else if (has_k25_gu && !has_k35_gu && tc <= 4) {
            hipLaunchKernelGGL((Glm5NextMoeDedupHalfGemvKernel<4, true>), gu_grid, dim3(256), lds_h_dedup_half,
                               stream, moe.d_experts, ws.moe_dedup_buckets, ws.moe_dedup_count, ws.moe_xh_g, ws.moe_xh_u,
                               ws.moe_part_g, ws.moe_part_u, H, I, 0, s_gu);
          } else if (tc <= 4) {
            hipLaunchKernelGGL(Glm5NextMoeDedupHalfGemvKernel<4>, gu_grid, dim3(256), lds_h_dedup_half, stream,
                               moe.d_experts, ws.moe_dedup_buckets, ws.moe_dedup_count, ws.moe_xh_g, ws.moe_xh_u,
                               ws.moe_part_g, ws.moe_part_u, H, I, 0, s_gu);
          } else if (has_k25_gu && !has_k35_gu) {
            hipLaunchKernelGGL((Glm5NextMoeDedupHalfGemvKernel<8, true>), gu_grid, dim3(256), lds_h_dedup_half,
                               stream, moe.d_experts, ws.moe_dedup_buckets, ws.moe_dedup_count, ws.moe_xh_g, ws.moe_xh_u,
                               ws.moe_part_g, ws.moe_part_u, H, I, 0, s_gu);
          } else {
            hipLaunchKernelGGL(Glm5NextMoeDedupHalfGemvKernel<8>, gu_grid, dim3(256), lds_h_dedup_half, stream,
                               moe.d_experts, ws.moe_dedup_buckets, ws.moe_dedup_count, ws.moe_xh_g, ws.moe_xh_u,
                               ws.moe_part_g, ws.moe_part_u, H, I, 0, s_gu);
          }
        }
        launch_fast(rows_gu, ws.moe_xh_g, ws.moe_xh_u, ws.moe_part_g, ws.moe_part_u, H, I, false);
        if (rest_gu != 0u) {
          hipLaunchKernelGGL(Glm5NextMoeDedupIntGemvKernel, gu_grid, dim3(256), lds_h_dedup, stream, moe.d_experts,
                             ws.moe_dedup_buckets, ws.moe_dedup_count, ws.moe_xh_g, ws.moe_xh_u, ws.moe_part_g,
                             ws.moe_part_u, H, I, 0, s_gu, rows_gu != 0u ? 5 : 2);
        }
        if (prof) prof->Stop(prof->moe_gu_ms);
      } else {
        if (prof) prof->Stop(prof->moe_in_ms);
        if (prof) prof->Start();
        // Stage 1b: Fused gate (z=0) + up (z=1) EXL3 GEMV across all active experts with K-split s_gu.
        const dim3 gu_grid(static_cast<unsigned>(I / 128), static_cast<unsigned>(tk * s_gu), 2u);
        if (has_k25_gu || has_k35_gu) {
          if (!crucible::NumericsExact() && has_k25_gu && !has_k35_gu && s_gu == 1 && (H % 256) == 0) {
            const unsigned ar_g = static_cast<unsigned>(std::min(80, tk * 2 * (I / 128)));
            hipLaunchKernelGGL(Glm5NextMoeK25ArFastKernel, dim3(ar_g), dim3(256), 0, stream,
                               moe.d_experts, ids_c, tk, ws.moe_xh_g, ws.moe_xh_u,
                               ws.moe_part_g, ws.moe_part_u, H, I, 0, T == 1);
          } else {
            hipLaunchKernelGGL(Glm5NextMoeExl3HalfGemvKernel, gu_grid, dim3(256), lds_h, stream, moe.d_experts,
                               ids_c, ws.moe_xh_g, ws.moe_xh_u, ws.moe_part_g, ws.moe_part_u, H, I, 0, s_gu);
          }
        }
        if (int_mask_gu != 0u) {
          if (!crucible::NumericsExact() && s_gu == 1 && (H % 256) == 0 && (int_mask_gu & kFastIntMask) != 0u) {
            const unsigned ar_g = static_cast<unsigned>(std::min(40, tk * 2 * (I / 128)));
            if (int_mask_gu & (1u << 2)) {
              hipLaunchKernelGGL(Glm5NextMoeIntArFastKernel<2>, dim3(ar_g), dim3(256), 0, stream,
                                 moe.d_experts, ids_c, tk, ws.moe_xh_g, ws.moe_xh_u,
                                 ws.moe_part_g, ws.moe_part_u, H, I, 0, T == 1);
            }
            if (int_mask_gu & (1u << 3)) {
              hipLaunchKernelGGL(Glm5NextMoeIntArFastKernel<3>, dim3(ar_g), dim3(256), 0, stream,
                                 moe.d_experts, ids_c, tk, ws.moe_xh_g, ws.moe_xh_u,
                                 ws.moe_part_g, ws.moe_part_u, H, I, 0, T == 1);
            }
            if (int_mask_gu & (1u << 4)) {
              hipLaunchKernelGGL(Glm5NextMoeIntArFastKernel<4>, dim3(ar_g), dim3(256), 0, stream,
                                 moe.d_experts, ids_c, tk, ws.moe_xh_g, ws.moe_xh_u,
                                 ws.moe_part_g, ws.moe_part_u, H, I, 0, T == 1);
            }
            if ((int_mask_gu & kSlowIntMask) != 0u) {
              hipLaunchKernelGGL(Glm5NextMoeExl3IntGemvKernel, gu_grid, dim3(256), lds_h, stream, moe.d_experts, ids_c,
                                 ws.moe_xh_g, ws.moe_xh_u, ws.moe_part_g, ws.moe_part_u, H, I, 0, s_gu, 5);
            }
          } else {
            hipLaunchKernelGGL(Glm5NextMoeExl3IntGemvKernel, gu_grid, dim3(256), lds_h, stream, moe.d_experts, ids_c,
                               ws.moe_xh_g, ws.moe_xh_u, ws.moe_part_g, ws.moe_part_u, H, I, 0, s_gu, 2);
          }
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
        if (has_half_d) {
          if (!crucible::NumericsExact() && has_k25_d && !has_k35_d && s_dn == 1 && (I % 256) == 0) {
            hipLaunchKernelGGL(Glm5NextMoeK25DedupFastKernel, dim3(40u), dim3(256), 0, stream,
                               moe.d_experts, ws.moe_dedup_buckets, ws.moe_dedup_count, ws.moe_xh_d, ws.moe_xh_d,
                               ws.moe_part_d, ws.moe_part_d, I, H, 1);
          } else if (has_k25_d && !has_k35_d && tc <= 4) {
            hipLaunchKernelGGL((Glm5NextMoeDedupHalfGemvKernel<4, true>), dn_grid, dim3(256), lds_i_dedup_half,
                               stream, moe.d_experts, ws.moe_dedup_buckets, ws.moe_dedup_count, ws.moe_xh_d, ws.moe_xh_d,
                               ws.moe_part_d, ws.moe_part_d, I, H, 1, s_dn);
          } else if (has_k25_d && !has_k35_d) {
            hipLaunchKernelGGL((Glm5NextMoeDedupHalfGemvKernel<8, true>), dn_grid, dim3(256), lds_i_dedup_half,
                               stream, moe.d_experts, ws.moe_dedup_buckets, ws.moe_dedup_count, ws.moe_xh_d, ws.moe_xh_d,
                               ws.moe_part_d, ws.moe_part_d, I, H, 1, s_dn);
          } else if (tc <= 4) {
            hipLaunchKernelGGL(Glm5NextMoeDedupHalfGemvKernel<4>, dn_grid, dim3(256), lds_i_dedup_half, stream,
                               moe.d_experts, ws.moe_dedup_buckets, ws.moe_dedup_count, ws.moe_xh_d, ws.moe_xh_d,
                               ws.moe_part_d, ws.moe_part_d, I, H, 1, s_dn);
          } else {
            hipLaunchKernelGGL(Glm5NextMoeDedupHalfGemvKernel<8>, dn_grid, dim3(256), lds_i_dedup_half, stream,
                               moe.d_experts, ws.moe_dedup_buckets, ws.moe_dedup_count, ws.moe_xh_d, ws.moe_xh_d,
                               ws.moe_part_d, ws.moe_part_d, I, H, 1, s_dn);
          }
        }
        launch_fast(rows_d, ws.moe_xh_d, ws.moe_xh_d, ws.moe_part_d, ws.moe_part_d, I, H, true);
        if (rest_d != 0u) {
          hipLaunchKernelGGL(Glm5NextMoeDedupIntGemvKernel, dn_grid, dim3(256), lds_i_dedup, stream, moe.d_experts,
                             ws.moe_dedup_buckets, ws.moe_dedup_count, ws.moe_xh_d, ws.moe_xh_d, ws.moe_part_d,
                             ws.moe_part_d, I, H, 1, s_dn, rows_d != 0u ? 5 : 2);
        }
      } else {
        if (has_half_d) {
          if (!crucible::NumericsExact() && has_k25_d && !has_k35_d && s_dn == 1 && (I % 256) == 0) {
            const unsigned ar_d = static_cast<unsigned>(std::min(40, tk * (H / 128)));
            hipLaunchKernelGGL(Glm5NextMoeK25ArFastKernel, dim3(ar_d), dim3(256), 0, stream,
                               moe.d_experts, ids_c, tk, ws.moe_xh_d, ws.moe_xh_d,
                               ws.moe_part_d, ws.moe_part_d, I, H, 1, T == 1);
          } else {
            hipLaunchKernelGGL(Glm5NextMoeExl3HalfGemvKernel, dn_grid, dim3(256), lds_i, stream, moe.d_experts,
                               ids_c, ws.moe_xh_d, ws.moe_xh_d, ws.moe_part_d, ws.moe_part_d, I, H, 1, s_dn);
          }
        }
        if (int_mask_d != 0u) {
          if (!crucible::NumericsExact() && s_dn == 1 && (I % 256) == 0 && (int_mask_d & kFastIntMask) != 0u) {
            const unsigned ar_d = static_cast<unsigned>(std::min(40, tk * (H / 128)));
            if (int_mask_d & (1u << 2)) {
              hipLaunchKernelGGL(Glm5NextMoeIntArFastKernel<2>, dim3(ar_d), dim3(256), 0, stream,
                                 moe.d_experts, ids_c, tk, ws.moe_xh_d, ws.moe_xh_d,
                                 ws.moe_part_d, ws.moe_part_d, I, H, 1, T == 1);
            }
            if (int_mask_d & (1u << 3)) {
              hipLaunchKernelGGL(Glm5NextMoeIntArFastKernel<3>, dim3(ar_d), dim3(256), 0, stream,
                                 moe.d_experts, ids_c, tk, ws.moe_xh_d, ws.moe_xh_d,
                                 ws.moe_part_d, ws.moe_part_d, I, H, 1, T == 1);
            }
            if (int_mask_d & (1u << 4)) {
              hipLaunchKernelGGL(Glm5NextMoeIntArFastKernel<4>, dim3(ar_d), dim3(256), 0, stream,
                                 moe.d_experts, ids_c, tk, ws.moe_xh_d, ws.moe_xh_d,
                                 ws.moe_part_d, ws.moe_part_d, I, H, 1, T == 1);
            }
            if ((int_mask_d & kSlowIntMask) != 0u) {
              hipLaunchKernelGGL(Glm5NextMoeExl3IntGemvKernel, dn_grid, dim3(256), lds_i, stream, moe.d_experts, ids_c,
                                 ws.moe_xh_d, ws.moe_xh_d, ws.moe_part_d, ws.moe_part_d, I, H, 1, s_dn, 5);
            }
          } else {
            hipLaunchKernelGGL(Glm5NextMoeExl3IntGemvKernel, dn_grid, dim3(256), lds_i, stream, moe.d_experts, ids_c,
                               ws.moe_xh_d, ws.moe_xh_d, ws.moe_part_d, ws.moe_part_d, I, H, 1, s_dn, 2);
          }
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
    return false;
  }

  // Dense FP32 fallback (for non-EXL3 synthetic tests).
  std::vector<int> h_ids(static_cast<size_t>(T) * static_cast<size_t>(K));
  { const crucible::runtime::PassWait<crucible::runtime::StreamEvent>::Pause wait_pause(ws.pass_wait, stream);
    HIP_OK(hipMemcpyAsync(h_ids.data(), ws.topk_ids, h_ids.size() * sizeof(int), hipMemcpyDeviceToHost, stream));
    HIP_OK(hipStreamSynchronize(stream)); }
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
  return false;
}

struct SparsePrefillBuffers {
  int batch;
  size_t stride;
  int sel_stride;
  float* scores;
  int* ids;
  int* counts;
  uint16_t* expanded;
};

inline SparsePrefillBuffers SparseBuffers(const Glm5NextGeometry& g, Glm5NextDeviceWorkspace& ws,
                                         int rows, int keys, bool fast_flash) {
  // The persistent pool and the Rust fit estimate use the unpadded context capacity.
  // Only change the pitch of temporary scores, never the logical number of keys.
  const auto plan = PlanDsaPrefill(g, ws.max_r, rows, keys, fast_flash);
  if (plan.batch == kGlm5NextDsaScoreBatch) {
    const size_t cap = static_cast<size_t>(kGlm5NextDsaScoreBatch) * ws.dsa_score_stride;
    const size_t stride = (plan.stride > 0u && plan.stride <= cap) ? plan.stride : ws.dsa_score_stride;
    const int batch = std::max(1, std::min(plan.batch, static_cast<int>(cap / std::max<size_t>(1u, stride))));
    return {batch, stride, ws.dsa_sel_stride,
            ws.dsa_block_scores, ws.dsa_sel_indices_batch, ws.dsa_n_sel_batch, nullptr};
  }
  int* ids = reinterpret_cast<int*>(ws.kda_qkv_conv + plan.batch * plan.stride);
  return {plan.batch, plan.stride, ws.dsa_sel_stride, ws.kda_qkv_conv, ids, ids + plan.batch * ws.dsa_sel_stride,
          plan.expand ? reinterpret_cast<uint16_t*>(ws.kda_qkv) : nullptr};
}

// Project index weights, keys and compression gates. A zero width skips a dead query or a shared key/gate pair.
inline void LaunchDsaIndexProjections(const float* x, int T, int H, const Glm5NextProjectionMatrices& b,
                                      hipStream_t stream, bool exact_decode) {
  const int heads = b.width[0], dim = b.width[1];
  const bool can_fuse_keys = dim > 0 && b.width[2] == dim;
  const bool wmma = Glm5NextIndexerWmma(T, H, exact_decode);
  if (can_fuse_keys && T < 32) {
    LaunchGlm5NextTripleF16Lds(heads ? b.w[0] : nullptr, b.w[1], b.w[2], x, T, H, heads, dim, dim,
                               b.out[0], b.out[1], b.out[2], stream);
  } else if (wmma && heads && can_fuse_keys && heads + 2 * dim <= 384) {
    if (H == 4096 && heads == 32 && dim == 128 && T >= 32 && T <= 4096) {
      LaunchTripleRows(x, b.w[0], b.w[1], b.w[2], T, heads, b.out[0], b.out[1], b.out[2], stream);
    } else {
      hipLaunchKernelGGL(Glm5NextKdaFgaBProjWmmaF16Kernel, dim3(static_cast<unsigned>((T + 31) / 32)), dim3(256), 0,
                         stream, b.w[0], b.w[1], b.w[2], x, T, H, heads, dim, dim, b.out[0], b.out[1], b.out[2]);
    }
  } else {
    for (int i = 0; i < 3; ++i) {
      if (b.width[i]) LaunchLinearF16Fast(b.w[i], x, T, b.width[i], H, b.out[i], stream, !wmma);
    }
  }
}

// Persistent batched DSA scorer with query register caching for qb <= 8 (W2-21 + W5-31).
inline void LaunchDsaScoreBatchPersistent(const float* q_idx, const float* weights, const uint16_t* kpool_ptr,
                                          int qb, int pos0, int kpool, int max_n_blocks, size_t score_stride,
                                          int idx_h, int idx_d, float* out_scores, const int* pos0_dev,
                                          uint16_t* const* kpool_segs, const int32_t* page_ids, int blk_shift,
                                          hipStream_t stream) {
  const unsigned grid_x = pos0_dev ? 80u : static_cast<unsigned>(std::max(1, std::min(max_n_blocks, 80)));
  if (idx_h == 32 && idx_d == 128 && qb >= 1 && qb <= 8) {
    if (qb == 1) {
      hipLaunchKernelGGL(Glm5NextDsaScoreBlocksBatchRegBf16Kernel<1>, dim3(grid_x), dim3(256), 0, stream, q_idx,
                         weights, kpool_ptr, qb, pos0, kpool, max_n_blocks, score_stride, out_scores, pos0_dev,
                         kpool_segs, page_ids, blk_shift);
    } else if (qb <= 4) {
      hipLaunchKernelGGL(Glm5NextDsaScoreBlocksBatchRegBf16Kernel<4>, dim3(grid_x), dim3(256), 0, stream, q_idx,
                         weights, kpool_ptr, qb, pos0, kpool, max_n_blocks, score_stride, out_scores, pos0_dev,
                         kpool_segs, page_ids, blk_shift);
    } else {
      hipLaunchKernelGGL(Glm5NextDsaScoreBlocksBatchRegBf16Kernel<8>, dim3(grid_x), dim3(256), 0, stream, q_idx,
                         weights, kpool_ptr, qb, pos0, kpool, max_n_blocks, score_stride, out_scores, pos0_dev,
                         kpool_segs, page_ids, blk_shift);
    }
    return;
  }
  hipLaunchKernelGGL(Glm5NextDsaScoreBlocksBatchBf16Kernel, dim3(grid_x), dim3(256), 0, stream, q_idx, weights,
                     kpool_ptr, qb, pos0, kpool, max_n_blocks, score_stride, idx_h, idx_d, out_scores, pos0_dev,
                     kpool_segs, page_ids, blk_shift);
}

// Compute 4 KiB bank-cliff-free score pitch inside ws.dsa_block_scores capacity (W5-40).
inline size_t PaddedDsaBatchScoreStride(size_t base_blocks, int qb, size_t ws_stride) {
  const size_t cap = static_cast<size_t>(kGlm5NextDsaScoreBatch) * ws_stride;
  const size_t pitch = DsaScorePitch(base_blocks);
  if (qb > 0 && pitch > 0u && static_cast<size_t>(qb) * pitch <= cap) return pitch;
  return ws_stride;
}

// Exact sampled-threshold persistent decode scorer + filter (abs-7 Rank 1 + W2-21 + W5-31).
// Uses rows 1+ of ws.dsa_block_scores for scratch (disjoint from row 0 dense fallback scores).
inline void LaunchDsaSampledDecodeRow(const float* q_idx, const float* weights, const uint16_t* kpool_ptr,
                                      uint16_t* const* kpool_segs, const int32_t* page_ids, int blk_shift,
                                      int n_blocks, int kpool, int k_blocks, int tail, bool always_select_tail,
                                      Glm5NextDeviceWorkspace& ws, int* ids, int* count, const int* pos0_dev,
                                      hipStream_t stream) {
  float* sample_scores = ws.dsa_block_scores + ws.dsa_score_stride;
  auto* cand_keys = reinterpret_cast<uint32_t*>(sample_scores + kDsaSampleBlocks);
  auto* cand_ids = reinterpret_cast<int*>(cand_keys + kDsaFilterMaxSurvivors);
  hipLaunchKernelGGL(Glm5NextDsaSampleScoreBf16Kernel, dim3(64u), dim3(256), 0, stream, q_idx, weights, kpool_ptr,
                     n_blocks, kpool, sample_scores, kpool_segs, page_ids, blk_shift, pos0_dev);
  hipLaunchKernelGGL(Glm5NextDsaSampleThreshKernel, dim3(1u), dim3(256), 0, stream, sample_scores, n_blocks, kpool,
                     k_blocks, ws.dsa_radix, pos0_dev);
  hipLaunchKernelGGL(Glm5NextDsaScoreFilterPersistentBf16Kernel, dim3(80u), dim3(256), 0, stream, q_idx, weights,
                     kpool_ptr, n_blocks, kpool, ws.dsa_radix, cand_keys, cand_ids, kpool_segs, page_ids, blk_shift,
                     pos0_dev);
  hipLaunchKernelGGL(Glm5NextDsaFilteredTopKKernel, dim3(1u), dim3(256), 0, stream, cand_keys, cand_ids, n_blocks,
                     kpool, k_blocks, tail, always_select_tail ? 1 : 0, ws.dsa_radix, ids, count, pos0_dev);
  // Zero-sync gated dense fallback: returns immediately when scratch->sample_overflow == 0.
  hipLaunchKernelGGL(Glm5NextDsaScoreBlocksBf16Kernel, dim3(80u), dim3(256), 0, stream, q_idx, weights, kpool_ptr,
                     nullptr, -1, n_blocks, 32, 128, ws.dsa_block_scores, kpool_segs, page_ids, kpool, blk_shift,
                     &ws.dsa_radix->sample_overflow, pos0_dev);
  hipLaunchKernelGGL(Glm5NextDsaTopKOverflowFallbackKernel, dim3(1u), dim3(256), 0, stream, ws.dsa_block_scores,
                     n_blocks, kpool, k_blocks, tail, always_select_tail ? 1 : 0, ws.dsa_radix, ids, count, pos0_dev);
}

// Decode uses one score row at a time. Uses sampled-threshold filtering at >= 4096 blocks (abs-7 Rank 1)
// and persistent 80-block register-cached scoring everywhere else (W2-21 + W5-31).
inline void SelectDsaDecodeRow(const Glm5NextGeometry& g, const Glm5NextMlaSlotState& idx, int visible, int indexed,
                               int row, Glm5NextDeviceWorkspace& ws, int* ids, int* count, hipStream_t stream) {
  const auto plan = PlanDsaPools(visible, indexed, g.index_kpool, g.index_topk, g.index_kpool_always_select_tail);
  if (!plan.Fits()) throw std::invalid_argument("glm5next: mandatory draft pools exceed the selection budget");
  const int k_blocks = std::min(plan.ranked, kDsaMaxSelectedBlocks);
  const float* q_ptr = ws.dsa_q_idx + size_t(row) * g.IndexerQWidth();
  const float* w_ptr = ws.dsa_weights + size_t(row) * g.index_n_heads;
  const size_t scratch_tail_cap =
      (kGlm5NextDsaScoreBatch > 1) ? (static_cast<size_t>(kGlm5NextDsaScoreBatch - 1) * ws.dsa_score_stride) : 0u;
  constexpr size_t kSampleScratchFloats =
      static_cast<size_t>(kDsaSampleBlocks) + 2u * static_cast<size_t>(kDsaFilterMaxSurvivors);
  if (plan.complete >= kDsaSampleMinBlocks && k_blocks > 0 && plan.complete > k_blocks &&
      g.index_n_heads == 32 && g.index_head_dim == 128 &&
      ws.dsa_score_stride >= static_cast<size_t>(plan.complete) && scratch_tail_cap >= kSampleScratchFloats) {
    LaunchDsaSampledDecodeRow(q_ptr, w_ptr, idx.idx_kpool_bf16, idx.idx_kpool_bf16_segs, idx.page_ids, idx.pos_shift,
                              plan.complete, g.index_kpool, k_blocks, plan.tail, g.index_kpool_always_select_tail,
                              ws, ids, count, nullptr, stream);
    return;
  }
  if (plan.ranked > 0 && plan.complete > k_blocks) {
    const unsigned grid_x = static_cast<unsigned>(std::min(plan.complete, 80));
    hipLaunchKernelGGL(Glm5NextDsaScoreBlocksBf16Kernel, dim3(grid_x), dim3(256), 0, stream,
                       q_ptr, w_ptr, idx.idx_kpool_bf16, nullptr, -1, plan.complete, g.index_n_heads, g.index_head_dim,
                       ws.dsa_block_scores, idx.idx_kpool_bf16_segs, idx.page_ids, g.index_kpool, idx.pos_shift);
  }
  LaunchGlm5NextDsaTopKSelectImpl(ws.dsa_block_scores, plan, g.index_kpool, ws.dsa_radix, ids, count, stream);
}

inline void RunMlaDsaSublayerGpu(const Glm5NextGeometry& g, const Glm5NextDeviceMlaWeights& mla,
                                 Glm5NextMlaSlotState& slot, const Glm5NextMlaSlotState* shared_idx_slot, int indexed,
                                 int pos0, const float* d_in_txh, int T, float* d_out_txh, Glm5NextDeviceWorkspace& ws,
                                 hipStream_t stream, const Glm5NextKdaRollbackBuffer* verify_snap = nullptr,
                                 size_t layer_idx = 0, bool use_dev_pos = false, int slot_max_ctx = 0,
                                 Glm5NextStepProfiler* prof = nullptr, bool dev_pos_sparse = false,
                                 const Glm5NextDeviceState* owner_st = nullptr) {
  // Batched scoring assumes the shared index covers every input row.
  if (shared_idx_slot && T > 1 && indexed < int64_t(pos0) + T) {
    throw std::invalid_argument("glm5_next: shared index does not cover the MLA batch");
  }
  const int H = g.hidden_size;
  const int R = g.kv_lora_rank;
  const int Qr = g.q_lora_rank;
  const int nh = g.num_attention_heads;
  const int Dq = g.qk_nope_head_dim;
  const int Dv = g.v_head_dim;
  const int idx_h = g.index_n_heads;
  const int idx_d = g.index_head_dim;
  const int kpool = g.index_kpool;

  // The dense causal prefill kernels include partial pools; keep verify (T <= 16) on the exact decode/verify path.
  const bool can_batch_mla = (T >= 8 && g.index_kpool_always_select_tail && verify_snap == nullptr && !use_dev_pos);
  const bool use_64h_flash_elig = (can_batch_mla && nh == 64 && R == 512 && (Dq % 16) == 0);
  const bool use_f16_mla_q =
      (!crucible::NumericsExact() && use_64h_flash_elig && T >= 32 && mla.q_b_proj.IsExl3() && mla.q_b_proj.k == 6 &&
       !mla.q_b_proj.bias && ws.exl3.xh_packed != nullptr && ws.exl3.exl3_r >= 16);

  // 1. Q LoRA + RMSNorm + Q_b (FP16 ws.mla_q in default prefill!), KV LoRA + RMSNorm -> FP8 latent KV append.
  const bool exact_decode = (verify_snap != nullptr || use_dev_pos);
  if (prof) prof->Start();
  LaunchGlm5NextLinear(mla.q_a_proj, d_in_txh, T, Qr, ws.mla_q_lora, ws.exl3, stream, exact_decode);
  hipLaunchKernelGGL(Glm5NextRmsNormKernel, dim3(static_cast<unsigned>(T)), dim3(256), 0, stream,
                     ws.mla_q_lora, mla.q_a_norm, T, Qr, g.rms_norm_eps, ws.mla_q_lora);
  if (use_f16_mla_q) {
    LaunchGlm5NextLinearEx(mla.q_b_proj, ws.mla_q_lora, T, g.MlaQWidth(), ws.mla_q, ws.exl3, stream, false, false,
                           /*dst_is_f16=*/true);
  } else {
    LaunchGlm5NextLinear(mla.q_b_proj, ws.mla_q_lora, T, g.MlaQWidth(), ws.mla_q, ws.exl3, stream, exact_decode);
  }

  LaunchGlm5NextLinear(mla.kv_a_proj, d_in_txh, T, R, ws.mla_c_kv, ws.exl3, stream, exact_decode);
  hipLaunchKernelGGL(Glm5NextRmsNormKernel, dim3(static_cast<unsigned>(T)), dim3(256), 0, stream,
                     ws.mla_c_kv, mla.kv_a_norm, T, R, g.rms_norm_eps, ws.mla_c_kv);
  if (use_dev_pos) {
    hipLaunchKernelGGL(Glm5NextFp8LatentQuantAtPosKernel, dim3(static_cast<unsigned>(T)), dim3(256), 0, stream,
                       ws.mla_c_kv, ws.d_positions, T, R, slot.latent_kv_fp8, slot.latent_kv_scale,
                       slot.latent_kv_fp8_segs, slot.latent_kv_scale_segs, slot.page_ids, slot.pos_shift);
  } else {
    uint8_t* flat_fp8 =
        slot.latent_kv_fp8 ? (slot.latent_kv_fp8 + static_cast<size_t>(pos0) * static_cast<size_t>(R)) : nullptr;
    float* flat_sc = slot.latent_kv_scale ? (slot.latent_kv_scale + pos0) : nullptr;
    hipLaunchKernelGGL(Glm5NextFp8LatentQuantKernel, dim3(static_cast<unsigned>(T)), dim3(256), 0, stream,
                       ws.mla_c_kv, T, R, flat_fp8, flat_sc, slot.latent_kv_fp8_segs, slot.latent_kv_scale_segs,
                       slot.page_ids, pos0, slot.pos_shift);
  }
  if (prof) prof->Stop(prof->mla_proj_ms);

  // 2. DSA Lightning Indexer projections: skip dead query-only idx_wq_b / idx_weights_proj when pos + T <= index_topk!
  const bool need_idx_q = dev_pos_sparse || (!use_dev_pos && (pos0 + T > g.index_topk));
  if (prof) prof->Start();
  if (need_idx_q) {
    LaunchGlm5NextLinear(mla.idx_wq_b, ws.mla_q_lora, T, g.IndexerQWidth(), ws.dsa_q_idx, ws.exl3, stream,
                         exact_decode);
  }
  const int key_width = shared_idx_slot ? 0 : idx_d;
  const Glm5NextProjectionMatrices idx{{mla.idx_weights_proj_f16, mla.idx_wk_f16, mla.idx_compress_gate_f16},
                                       {ws.dsa_weights, ws.dsa_k_tmp, ws.dsa_gate_tmp},
                                       {need_idx_q ? idx_h : 0, key_width, key_width}};
  LaunchDsaIndexProjections(d_in_txh, T, H, idx, stream, exact_decode);
  if (!shared_idx_slot) {
    hipLaunchKernelGGL(Glm5NextLayerNormKernel, dim3(static_cast<unsigned>(T)), dim3(256), 0, stream,
                       ws.dsa_k_tmp, mla.idx_k_norm_w, mla.idx_k_norm_b, T, idx_d, 1e-6f, ws.dsa_k_tmp);
  }
  if (g.qk_rope_head_dim > 0 && (!shared_idx_slot || need_idx_q)) {
    const int total_q_heads = need_idx_q ? (T * idx_h) : 0;
    hipLaunchKernelGGL(Glm5NextFillDsaPositionsKernel,
                       dim3(static_cast<unsigned>((std::max(T, total_q_heads) + 255) / 256)), dim3(256), 0, stream,
                       pos0, T, need_idx_q ? idx_h : 1, ws.d_positions, need_idx_q ? ws.d_qpos : nullptr);
    if (!shared_idx_slot) {
      hipLaunchKernelGGL(Glm5NextDsaInterleavedRopeKernel, dim3(static_cast<unsigned>(T)), dim3(128), 0, stream,
                         ws.dsa_k_tmp, ws.d_positions, T, idx_d, g.indexer_rope_theta);
    }
    if (need_idx_q) {
      hipLaunchKernelGGL(Glm5NextDsaInterleavedRopeKernel, dim3(static_cast<unsigned>(total_q_heads)), dim3(128), 0,
                         stream, ws.dsa_q_idx, ws.d_qpos, total_q_heads, idx_d, g.indexer_rope_theta);
    }
  }
  if (prof) prof->Stop(prof->mla_idx_ms);

  const Glm5NextMlaSlotState& idx_slot = shared_idx_slot ? *shared_idx_slot : slot;
  const uint16_t* active_kpool = idx_slot.idx_kpool_bf16;
  uint16_t* const* active_kpool_segs = idx_slot.idx_kpool_bf16_segs;
  const int32_t* active_kpool_pages = idx_slot.page_ids;
  const int active_kpool_blk_shift = idx_slot.pos_shift;

  // 3. Batched chunked MLA/DSA prefill (T >= 8, matching WMMA threshold so spec=3 T=4 verify uses exact decode kernel!).
  if (can_batch_mla) {
    if (!shared_idx_slot) {
      const int first_blk = pos0 / kpool;
      const int last_blk = (pos0 + T - 1) / kpool;
      const int n_blks = last_blk - first_blk + 1;
      hipLaunchKernelGGL(Glm5NextDsaUpdateKpoolBatchKernel, dim3(static_cast<unsigned>(n_blks)), dim3(128), 0, stream,
                         ws.dsa_k_tmp, ws.dsa_gate_tmp, mla.idx_compress_ape, pos0, T, kpool, idx_d, slot.idx_tail_k,
                         slot.idx_tail_gate, slot.idx_kpool_bf16, slot.idx_kpool_bf16_segs, slot.page_ids,
                         slot.pos_shift);
      hipLaunchKernelGGL(Glm5NextDsaSaveTailKernel, dim3(1), dim3(128), 0, stream, ws.dsa_k_tmp, ws.dsa_gate_tmp, pos0,
                         T, kpool, idx_d, slot.idx_tail_k, slot.idx_tail_gate);
    }

    const bool fast_sparse = use_64h_flash_elig && (Dv % 128) == 0 && !crucible::NumericsExact();
    const auto sparse = SparseBuffers(g, ws, T, pos0 + T, fast_sparse);
    if (sparse.expanded) {
      if (prof) prof->Start();
      hipLaunchKernelGGL(Glm5NextMlaExpandKvKernel, dim3(static_cast<unsigned>(pos0 + T)), dim3(256), 0, stream,
                         slot.latent_kv_fp8, slot.latent_kv_scale, pos0 + T, sparse.expanded, slot.latent_kv_fp8_segs,
                         slot.latent_kv_scale_segs, slot.page_ids, slot.pos_shift);
      if (prof) prof->Stop(prof->mla_attn_ms);
    }
    const int chunk_cap = std::max(1, ws.mla_prefill_chunk);
    for (int c0 = 0; c0 < T; c0 += chunk_cap) {
      const int tc = std::min(chunk_cap, T - c0);
      const float* q_c = ws.mla_q + static_cast<size_t>(c0) * static_cast<size_t>(g.MlaQWidth());
      float* out_c = ws.mla_attn_out + static_cast<size_t>(c0) * static_cast<size_t>(g.MlaVWidth());

      // Step 3a + 3b: 64-head Shared-KV FlashMLA (chunk=1024, bank-free AbsorbQ, BQ=2 causal + reg-Q sparse!).
      const bool use_64h_flash = (nh == 64 && R == 512 && (Dq % 16) == 0);
      const bool use_f16_olat = (use_64h_flash && (R % 16) == 0 && (Dv % 128) == 0);
      if (use_64h_flash) {
        uint16_t* qabs_bf16 = reinterpret_cast<uint16_t*>(ws.mla_q_abs);
        __half* olat_f16 = reinterpret_cast<__half*>(ws.mla_o_lat);
        if (prof) prof->Start();
        const dim3 abs_grid(static_cast<unsigned>(R / 128), static_cast<unsigned>((tc + 63) / 64),
                            static_cast<unsigned>(nh));
        if (use_f16_mla_q) {
          const __half* q_c_h =
              reinterpret_cast<const __half*>(ws.mla_q) + static_cast<size_t>(c0) * static_cast<size_t>(g.MlaQWidth());
          LaunchMlaAbsorbF16Prefill(q_c_h, mla.w_uk_f16, tc, nh, Dq, qabs_bf16,
                                    reinterpret_cast<__half*>(ws.mla_o_lat), ws.mla_prefill_chunk, stream);
        } else {
          hipLaunchKernelGGL(Glm5NextMlaAbsorbQWmmaBf16Kernel<false>, abs_grid, dim3(256), 0, stream, q_c,
                             mla.w_uk_f16, tc, nh, Dq, R, qabs_bf16);
        }
        if (prof) prof->Stop(prof->mla_abs_ms);
        if (prof) prof->Start();
        const size_t nh_r = static_cast<size_t>(nh) * static_cast<size_t>(R);
        const bool fast_q2_flash = (use_f16_olat && !crucible::NumericsExact());
        auto launch_64h_flash = [&](int nq, int q_off, int p0, const int* sel_ptr, const int* nsel_ptr, int s_stride) {
          const uint16_t* qp = qabs_bf16 + static_cast<size_t>(q_off) * nh_r;
          if (fast_q2_flash && sel_ptr == nullptr && nq >= 2) {
            hipLaunchKernelGGL(Glm5NextMlaFlash64HeadWmmaF16FastBq2Kernel, dim3(static_cast<unsigned>((nq + 1) / 2)),
                               dim3(1024), 0, stream, qp, slot.latent_kv_fp8, slot.latent_kv_scale, p0, nq, Dq,
                               olat_f16 + static_cast<size_t>(q_off) * nh_r, slot.latent_kv_fp8_segs,
                               slot.latent_kv_scale_segs, slot.page_ids, slot.pos_shift);
          } else if (sparse.expanded && sel_ptr) {
            hipLaunchKernelGGL(Glm5NextMlaFlashExpandedKernel, dim3(static_cast<unsigned>(nq)), dim3(512), 0, stream,
                               qp, sparse.expanded, sel_ptr, nsel_ptr, nq, s_stride, Dq,
                               olat_f16 + static_cast<size_t>(q_off) * nh_r);
          } else if (fast_q2_flash) {
            hipLaunchKernelGGL(Glm5NextMlaFlash64HeadWmmaF16FastKernel, dim3(static_cast<unsigned>(nq)), dim3(512), 0,
                               stream, qp, slot.latent_kv_fp8, slot.latent_kv_scale, sel_ptr, nsel_ptr, p0, nq,
                               s_stride, Dq, olat_f16 + static_cast<size_t>(q_off) * nh_r, slot.latent_kv_fp8_segs,
                               slot.latent_kv_scale_segs, slot.page_ids, slot.pos_shift);
          } else if (use_f16_olat) {
            hipLaunchKernelGGL(Glm5NextMlaFlash64HeadWmmaF16Kernel, dim3(static_cast<unsigned>(nq)), dim3(512), 0,
                               stream, qp, slot.latent_kv_fp8, slot.latent_kv_scale, sel_ptr, nsel_ptr, p0, nq,
                               s_stride, Dq, olat_f16 + static_cast<size_t>(q_off) * nh_r, slot.latent_kv_fp8_segs,
                               slot.latent_kv_scale_segs, slot.page_ids, slot.pos_shift);
          } else {
            hipLaunchKernelGGL(Glm5NextMlaFlash64HeadWmmaKernel, dim3(static_cast<unsigned>(nq)), dim3(512), 0, stream,
                               qp, slot.latent_kv_fp8, slot.latent_kv_scale, sel_ptr, nsel_ptr, p0, nq, s_stride, Dq,
                               ws.mla_o_lat + static_cast<size_t>(q_off) * nh_r, slot.latent_kv_fp8_segs,
                               slot.latent_kv_scale_segs, slot.page_ids, slot.pos_shift);
          }
        };
        if (pos0 + c0 + tc <= g.index_topk) {
          launch_64h_flash(tc, 0, pos0 + c0, nullptr, nullptr, 0);
        } else {
          for (int q0 = 0; q0 < tc; q0 += sparse.batch) {
            const int qb = std::min(sparse.batch, tc - q0);
            const int bpos0 = pos0 + c0 + q0;
            if (bpos0 + qb <= g.index_topk) {
              launch_64h_flash(qb, q0, bpos0, nullptr, nullptr, 0);
              continue;
            }
            const int max_seq = bpos0 + qb;
            const int max_n_blocks = (max_seq + kpool - 1) / kpool;
            if (idx_h == 32 && idx_d == 128) {
              const dim3 sc_grid(static_cast<unsigned>((max_n_blocks + 63) / 64), static_cast<unsigned>((qb + 7) / 8));
              hipLaunchKernelGGL(Glm5NextDsaScoreBlocksWmmaBf16BatchedKernel<8>, sc_grid, dim3(256), 0, stream,
                                 ws.dsa_q_idx + static_cast<size_t>(c0 + q0) * static_cast<size_t>(g.IndexerQWidth()),
                                 ws.dsa_weights + static_cast<size_t>(c0 + q0) * static_cast<size_t>(idx_h), active_kpool,
                                 qb, bpos0, kpool, max_n_blocks, sparse.stride, sparse.scores, active_kpool_segs,
                                 active_kpool_pages, active_kpool_blk_shift);
            } else {
              LaunchDsaScoreBatchPersistent(
                  ws.dsa_q_idx + static_cast<size_t>(c0 + q0) * static_cast<size_t>(g.IndexerQWidth()),
                  ws.dsa_weights + static_cast<size_t>(c0 + q0) * static_cast<size_t>(idx_h), active_kpool,
                  qb, bpos0, kpool, max_n_blocks, sparse.stride, idx_h, idx_d, sparse.scores, nullptr,
                  active_kpool_segs, active_kpool_pages, active_kpool_blk_shift, stream);
            }
            LaunchGlm5NextDsaPrefillSelect(sparse.scores, sparse.stride, qb, bpos0, kpool, g.index_topk,
                                          g.index_kpool_always_select_tail, sparse.sel_stride, sparse.ids,
                                          sparse.counts, stream);
            launch_64h_flash(qb, q0, bpos0, sparse.ids, sparse.counts, sparse.sel_stride);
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
                               ws.mla_o_lat, slot.latent_kv_fp8_segs, slot.latent_kv_scale_segs, slot.page_ids,
                               slot.pos_shift);
          } else {
            hipLaunchKernelGGL(Glm5NextMlaPrefillCausalLatentKernel,
                               dim3(static_cast<unsigned>(nh), static_cast<unsigned>(tc)), dim3(256), 0, stream,
                               ws.mla_q_abs, slot.latent_kv_fp8, slot.latent_kv_scale, pos0 + c0, tc, nh, Dq, R,
                               ws.mla_o_lat, slot.latent_kv_fp8_segs, slot.latent_kv_scale_segs, slot.page_ids,
                               slot.pos_shift);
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
                                   slot.latent_kv_scale, bpos0, qb, nh, Dq, ws.mla_o_lat + static_cast<size_t>(q0) * nh_r,
                                   slot.latent_kv_fp8_segs, slot.latent_kv_scale_segs, slot.page_ids, slot.pos_shift);
              } else {
                hipLaunchKernelGGL(Glm5NextMlaPrefillCausalLatentKernel,
                                   dim3(static_cast<unsigned>(nh), static_cast<unsigned>(qb)), dim3(256), 0, stream,
                                   ws.mla_q_abs + static_cast<size_t>(q0) * nh_r, slot.latent_kv_fp8,
                                   slot.latent_kv_scale, bpos0, qb, nh, Dq, R,
                                   ws.mla_o_lat + static_cast<size_t>(q0) * nh_r, slot.latent_kv_fp8_segs,
                                   slot.latent_kv_scale_segs, slot.page_ids, slot.pos_shift);
              }
              continue;
            }
            const int max_seq = bpos0 + qb;
            const int max_n_blocks = (max_seq + kpool - 1) / kpool;
            const size_t sc_stride = PaddedDsaBatchScoreStride(static_cast<size_t>(max_n_blocks), qb, ws.dsa_score_stride);
            LaunchDsaScoreBatchPersistent(
                ws.dsa_q_idx + static_cast<size_t>(c0 + q0) * static_cast<size_t>(g.IndexerQWidth()),
                ws.dsa_weights + static_cast<size_t>(c0 + q0) * static_cast<size_t>(idx_h), active_kpool,
                qb, bpos0, kpool, max_n_blocks, sc_stride, idx_h, idx_d, ws.dsa_block_scores, nullptr,
                active_kpool_segs, active_kpool_pages, active_kpool_blk_shift, stream);
            hipLaunchKernelGGL(Glm5NextDsaTopKSelectBatchKernel, dim3(static_cast<unsigned>(qb)), dim3(256), 0, stream,
                               ws.dsa_block_scores, sc_stride, qb, bpos0, kpool, g.index_topk,
                               g.index_kpool_always_select_tail ? 1 : 0, ws.dsa_sel_stride, ws.dsa_sel_indices_batch,
                               ws.dsa_n_sel_batch);
            if (R == 512 && (nh % 16) == 0) {
              hipLaunchKernelGGL(Glm5NextMlaFlashSparseWmmaKernel,
                                 dim3(static_cast<unsigned>(nh / 16), static_cast<unsigned>(qb)), dim3(256), 0, stream,
                                 ws.mla_q_abs + static_cast<size_t>(q0) * nh_r, slot.latent_kv_fp8, slot.latent_kv_scale,
                                 ws.dsa_sel_indices_batch, ws.dsa_n_sel_batch, qb, nh, Dq, ws.dsa_sel_stride,
                                 ws.mla_o_lat + static_cast<size_t>(q0) * nh_r, slot.latent_kv_fp8_segs,
                                 slot.latent_kv_scale_segs, slot.page_ids, slot.pos_shift);
            } else {
              for (int lq = 0; lq < qb; ++lq) {
                hipLaunchKernelGGL(Glm5NextMlaSparseLatentOneKernel, dim3(static_cast<unsigned>(nh)), dim3(256), 0,
                                   stream, ws.mla_q_abs + static_cast<size_t>(q0 + lq) * nh_r, slot.latent_kv_fp8,
                                   slot.latent_kv_scale,
                                   ws.dsa_sel_indices_batch + static_cast<size_t>(lq) * ws.dsa_sel_stride,
                                   ws.dsa_n_sel_batch + lq, nh, Dq, R, ws.mla_o_lat + static_cast<size_t>(q0 + lq) * nh_r,
                                   slot.latent_kv_fp8_segs, slot.latent_kv_scale_segs, slot.page_ids, slot.pos_shift);
              }
            }
          }
        }
      }

      // Step 3c: Wave32 FP16 WMMA W_uv unabsorb (direct FP16 64x128 tile = 4x less o_lat traffic -> out_c [tc, nh, Dv]).
      if (prof) prof->Start();
      if (use_f16_olat) {
        LaunchMlaValueF16Prefill(reinterpret_cast<const __half*>(ws.mla_o_lat), mla.w_uv_f16, tc, nh, Dv, out_c,
                                 reinterpret_cast<__half*>(ws.mla_q_abs), ws.mla_prefill_chunk, stream);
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
    LaunchGlm5NextLinear(mla.o_proj, ws.mla_attn_out, T, H, d_out_txh, ws.exl3, stream, exact_decode);
    if (prof) prof->Stop(prof->mla_o_ms);
    return;
  }

  // 3b. High-bandwidth batched FP8 MLA decode/verify (T in 1..16: reads W_uk & W_uv ONCE across all T tokens,
  //     plus Shared-KV Split-K 64-Head BF16 WMMA at pos >= 512 / sparse > 2048!).
  const int fast_max_s = (ws.mla_prefill_chunk >= 16) ? 16 : ((ws.mla_prefill_chunk >= 8) ? 8 : 4);
  const bool can_fast_mla_batch =
      (T >= 1 && T <= fast_max_s && R == 512 && (Dq & 3) == 0 &&
       (T == 1 || dev_pos_sparse || pos0 + T <= g.index_topk || g.index_kpool_always_select_tail ||
        shared_idx_slot != nullptr));
  if (can_fast_mla_batch) {
    if (!shared_idx_slot) {
      if (use_dev_pos) {
        uint8_t* snap_base = verify_snap ? verify_snap->VerifyMlaBasePtr(layer_idx) : nullptr;
        const size_t snap_stride = verify_snap ? verify_snap->verify_mla_step_stride : 0u;
        const size_t a_tail = verify_snap ? Align256(verify_snap->tail_bytes) : 0u;
        const size_t a_pool = verify_snap ? Align256(verify_snap->pool_row_bytes) : 0u;
        const int m_dc = verify_snap ? verify_snap->max_drafts_cap : 0;
        hipLaunchKernelGGL(Glm5NextDsaCompressAndSnapAtPosBf16Kernel, dim3(1), dim3(128), 0, stream,
                           ws.d_positions, T, kpool, idx_d, slot_max_ctx, ws.dsa_k_tmp,
                           ws.dsa_gate_tmp, mla.idx_compress_ape, slot.idx_tail_k, slot.idx_tail_gate,
                           slot.idx_kpool_bf16, snap_base, snap_stride, a_tail, a_pool, m_dc,
                           slot.idx_kpool_bf16_segs, slot.page_ids, slot.pos_shift);
      } else if (T > 1 && kpool <= kDsaMaxKpool) {
        Glm5NextDsaSnapBatchArgs sargs{};
        sargs.tail_k[0] = slot.idx_tail_k;
        sargs.tail_gate[0] = slot.idx_tail_gate;
        sargs.kpool_bf16[0] = slot.idx_kpool_bf16;
        sargs.kpool_segs[0] = slot.idx_kpool_bf16_segs;
        sargs.page_ids[0] = slot.page_ids;
        sargs.snap_mla_base[0] = verify_snap ? verify_snap->VerifyMlaBasePtr(layer_idx) : nullptr;
        sargs.off[0] = 0;
        sargs.tc[0] = T;
        sargs.pos0[0] = pos0;
        if (verify_snap) sargs.blocks[0] = verify_snap->saved_mla_blocks;
        sargs.max_drafts_cap[0] = verify_snap ? verify_snap->max_drafts_cap : 0;
        sargs.blk_shift[0] = slot.pos_shift;
        const size_t snap_stride = verify_snap ? verify_snap->verify_mla_step_stride : 0u;
        const size_t a_tail = verify_snap ? Align256(verify_snap->tail_bytes) : 0u;
        const size_t a_pool = verify_snap ? Align256(verify_snap->pool_row_bytes) : 0u;
        hipLaunchKernelGGL(Glm5NextDsaCompressAndSnapBatchBf16Kernel, dim3(1), dim3(128), 0, stream, sargs, 1, kpool,
                           idx_d, ws.dsa_k_tmp, ws.dsa_gate_tmp, mla.idx_compress_ape, snap_stride, a_tail, a_pool);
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
          uint16_t* flat_kp =
              slot.idx_kpool_bf16 ? (slot.idx_kpool_bf16 + static_cast<size_t>(blk_idx) * static_cast<size_t>(idx_d))
                                  : nullptr;
          hipLaunchKernelGGL(Glm5NextDsaCompressOneBlockBf16Kernel, dim3(1), dim3(128), 0, stream, slot.idx_tail_k,
                             slot.idx_tail_gate, mla.idx_compress_ape, lane_in_blk + 1, kpool, idx_d, flat_kp, nullptr,
                             slot.idx_kpool_bf16_segs, slot.page_ids, blk_idx, slot.pos_shift);
          if (verify_snap && owner_st && t < verify_snap->max_drafts_cap && t + 1 < T) {
            verify_snap->CaptureVerifyMlaStep(t, layer_idx, *owner_st, stream);
          }
        }
      }
    }

    Glm5NextMlaDecodeBatchArgs bargs{};
    const bool any_sparse = dev_pos_sparse || (!use_dev_pos && (pos0 + T > g.index_topk));
    if (dev_pos_sparse) {
      const int k_blocks_dev = std::min(g.index_topk / kpool, kDsaMaxSelectedBlocks);
      const size_t scratch_tail_cap =
          (kGlm5NextDsaScoreBatch > 1) ? (static_cast<size_t>(kGlm5NextDsaScoreBatch - 1) * ws.dsa_score_stride) : 0u;
      constexpr size_t kSampleScratchFloats =
          static_cast<size_t>(kDsaSampleBlocks) + 2u * static_cast<size_t>(kDsaFilterMaxSurvivors);
      if (T == 1 && idx_h == 32 && idx_d == 128 && k_blocks_dev > 0 &&
          ws.dsa_score_stride >= static_cast<size_t>(kDsaSampleMinBlocks) &&
          scratch_tail_cap >= kSampleScratchFloats) {
        LaunchDsaSampledDecodeRow(ws.dsa_q_idx, ws.dsa_weights, active_kpool, active_kpool_segs, active_kpool_pages,
                                  active_kpool_blk_shift, 0, kpool, k_blocks_dev, 0,
                                  g.index_kpool_always_select_tail, ws, ws.dsa_sel_indices_batch,
                                  ws.dsa_n_sel_batch, ws.d_positions, stream);
      } else {
        const size_t sc_stride = PaddedDsaBatchScoreStride(ws.dsa_score_stride, T, ws.dsa_score_stride);
        LaunchDsaScoreBatchPersistent(ws.dsa_q_idx, ws.dsa_weights, active_kpool, T, 0, kpool, 0, sc_stride,
                                      idx_h, idx_d, ws.dsa_block_scores, ws.d_positions, active_kpool_segs,
                                      active_kpool_pages, active_kpool_blk_shift, stream);
        hipLaunchKernelGGL(Glm5NextDsaTopKSelectBatchKernel, dim3(static_cast<unsigned>(T)), dim3(256), 0, stream,
                           ws.dsa_block_scores, sc_stride, T, 0, kpool, g.index_topk,
                           g.index_kpool_always_select_tail ? 1 : 0, ws.dsa_sel_stride, ws.dsa_sel_indices_batch,
                           ws.dsa_n_sel_batch, ws.d_positions);
      }
      for (int t = 0; t < T; ++t) {
        bargs.kv_fp8[t] = slot.latent_kv_fp8;
        bargs.kv_scale[t] = slot.latent_kv_scale;
        bargs.kv_fp8_segs[t] = slot.latent_kv_fp8_segs;
        bargs.kv_scale_segs[t] = slot.latent_kv_scale_segs;
        bargs.page_ids[t] = slot.page_ids;
        bargs.pos_shift[t] = slot.pos_shift;
        bargs.sel[t] = ws.dsa_sel_indices_batch + static_cast<size_t>(t) * ws.dsa_sel_stride;
        bargs.n_sel_dev[t] = ws.dsa_n_sel_batch + t;
        bargs.fixed_n_sel[t] = 0;
      }
    } else if (any_sparse) {
      if (T == 1) {
        SelectDsaDecodeRow(g, idx_slot, pos0 + 1, shared_idx_slot ? indexed : pos0 + 1, 0, ws,
                           ws.dsa_sel_indices, ws.dsa_n_sel, stream);
        bargs.kv_fp8[0] = slot.latent_kv_fp8;
        bargs.kv_scale[0] = slot.latent_kv_scale;
        bargs.kv_fp8_segs[0] = slot.latent_kv_fp8_segs;
        bargs.kv_scale_segs[0] = slot.latent_kv_scale_segs;
        bargs.page_ids[0] = slot.page_ids;
        bargs.pos_shift[0] = slot.pos_shift;
        bargs.sel[0] = ws.dsa_sel_indices;
        bargs.n_sel_dev[0] = ws.dsa_n_sel;
        bargs.fixed_n_sel[0] = 0;
      } else {
        const int max_n_blocks = (pos0 + T + kpool - 1) / kpool;
        const size_t sc_stride = PaddedDsaBatchScoreStride(static_cast<size_t>(max_n_blocks), T, ws.dsa_score_stride);
        LaunchDsaScoreBatchPersistent(ws.dsa_q_idx, ws.dsa_weights, active_kpool, T, pos0, kpool, max_n_blocks,
                                      sc_stride, idx_h, idx_d, ws.dsa_block_scores, nullptr, active_kpool_segs,
                                      active_kpool_pages, active_kpool_blk_shift, stream);
        hipLaunchKernelGGL(Glm5NextDsaTopKSelectBatchKernel, dim3(static_cast<unsigned>(T)), dim3(256), 0, stream,
                           ws.dsa_block_scores, sc_stride, T, pos0, kpool, g.index_topk,
                           g.index_kpool_always_select_tail ? 1 : 0, ws.dsa_sel_stride, ws.dsa_sel_indices_batch,
                           ws.dsa_n_sel_batch);
        for (int t = 0; t < T; ++t) {
          bargs.kv_fp8[t] = slot.latent_kv_fp8;
          bargs.kv_scale[t] = slot.latent_kv_scale;
          bargs.kv_fp8_segs[t] = slot.latent_kv_fp8_segs;
          bargs.kv_scale_segs[t] = slot.latent_kv_scale_segs;
          bargs.page_ids[t] = slot.page_ids;
          bargs.pos_shift[t] = slot.pos_shift;
          bargs.sel[t] = ws.dsa_sel_indices_batch + static_cast<size_t>(t) * ws.dsa_sel_stride;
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
        bargs.kv_fp8_segs[t] = slot.latent_kv_fp8_segs;
        bargs.kv_scale_segs[t] = slot.latent_kv_scale_segs;
        bargs.page_ids[t] = slot.page_ids;
        bargs.pos_shift[t] = slot.pos_shift;
        bargs.sel[t] = nullptr;
        bargs.n_sel_dev[t] = ws.dsa_n_sel_batch + t;
        bargs.fixed_n_sel[t] = 0;
      }
    } else {
      for (int t = 0; t < T; ++t) {
        bargs.kv_fp8[t] = slot.latent_kv_fp8;
        bargs.kv_scale[t] = slot.latent_kv_scale;
        bargs.kv_fp8_segs[t] = slot.latent_kv_fp8_segs;
        bargs.kv_scale_segs[t] = slot.latent_kv_scale_segs;
        bargs.page_ids[t] = slot.page_ids;
        bargs.pos_shift[t] = slot.pos_shift;
        bargs.sel[t] = nullptr;
        bargs.n_sel_dev[t] = nullptr;
        bargs.fixed_n_sel[t] = g.DsaDenseKeys(pos0 + t + 1);
      }
    }

    if (prof) prof->Start();
    const bool want_splitk = !crucible::NumericsExact() && (any_sparse || (pos0 + T >= 512));
    if (!want_splitk ||
        !LaunchMlaSplitKSparseWmma(ws.mla_q, mla.w_uk_f16, mla.w_uv_f16, bargs, T, nh, Dq, Dv, ws, ws.mla_attn_out,
                                   stream)) {
      LaunchMlaFastDispatch(ws.mla_q, mla.w_uk_f16, mla.w_uv_f16, bargs, T, nh, Dq, Dv, ws.mla_q_abs, ws.mla_attn_out,
                            stream);
    }
    if (prof) prof->Stop(prof->mla_attn_ms);
    HIP_OK(hipGetLastError());
    if (prof) prof->Start();
    LaunchGlm5NextLinear(mla.o_proj, ws.mla_attn_out, T, H, d_out_txh, ws.exl3, stream, exact_decode);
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
      uint16_t* flat_kp =
          slot.idx_kpool_bf16 ? (slot.idx_kpool_bf16 + static_cast<size_t>(blk_idx) * static_cast<size_t>(idx_d))
                              : nullptr;
      hipLaunchKernelGGL(Glm5NextDsaCompressOneBlockBf16Kernel, dim3(1), dim3(128), 0, stream, slot.idx_tail_k,
                         slot.idx_tail_gate, mla.idx_compress_ape, lane_in_blk + 1, kpool, idx_d, flat_kp, nullptr,
                         slot.idx_kpool_bf16_segs, slot.page_ids, blk_idx, slot.pos_shift);
      if (verify_snap && owner_st && t < Glm5NextKdaRollbackBuffer::kMaxDraftTokens && t + 1 < T) {
        verify_snap->CaptureVerifyMlaStep(t, layer_idx, *owner_st, stream);
      }
    }

    SelectDsaDecodeRow(g, idx_slot, seq_len, shared_idx_slot ? indexed : seq_len, t, ws,
                       ws.dsa_sel_indices, ws.dsa_n_sel, stream);
    hipLaunchKernelGGL(Glm5NextMlaAbsorbedDecodeF16Kernel, dim3(static_cast<unsigned>(nh)), dim3(256), 0, stream,
                       ws.mla_q + static_cast<size_t>(t) * static_cast<size_t>(g.MlaQWidth()), nullptr,
                       slot.latent_kv_fp8, slot.latent_kv_scale, mla.w_uk_f16, mla.w_uv_f16, ws.dsa_sel_indices, 0, nh,
                       Dq, Dv, R, ws.mla_attn_out + static_cast<size_t>(t) * static_cast<size_t>(g.MlaVWidth()),
                       ws.dsa_n_sel, slot.latent_kv_fp8_segs, slot.latent_kv_scale_segs, slot.page_ids, slot.pos_shift);
  }
  HIP_OK(hipGetLastError());

  // 4. Output projection (zero sync).
  LaunchGlm5NextLinear(mla.o_proj, ws.mla_attn_out, T, H, d_out_txh, ws.exl3, stream, exact_decode);
}

inline void RunKdaSublayerGpu(const Glm5NextGeometry& g, const Glm5NextDeviceKdaWeights& kda, Glm5NextKdaSlotState& slot,
                              const float* d_in_txh, int T, float* d_out_txh, Glm5NextDeviceWorkspace& ws,
                              hipStream_t stream, const Glm5NextKdaRollbackBuffer* verify_snap = nullptr,
                              size_t layer_idx = 0, Glm5NextStepProfiler* prof = nullptr) {
  const int H = g.hidden_size;
  const int kw = g.KdaProjWidth();
  const int nh = g.kda_num_heads;
  const int hd = g.kda_head_dim;

  const bool use_lowp_kda =
      (!crucible::NumericsExact() && T >= 32 && hd == 128 && verify_snap == nullptr && g.kda_short_conv_kernel == 4 &&
       g.kda_gate_lower_bound < 0.0f && g.kda_gate_lower_bound >= -10.0f && (kda.f_rank & 15) == 0 &&
       (kda.g_rank & 15) == 0);
  const bool use_f16_kda_qkv =
      (use_lowp_kda && kda.qkv_proj.IsExl3() && kda.qkv_proj.k == 6 && !kda.qkv_proj.bias &&
       ws.exl3.xh_packed != nullptr && ws.exl3.exl3_r >= 16);
  const bool use_f16_kda_out =
      (use_lowp_kda && kda.o_proj.IsExl3() && kda.o_proj.k == 6 && ws.exl3.xh_packed != nullptr &&
       ws.exl3.exl3_r >= 16);

  const bool exact_decode = (verify_snap != nullptr);
  if (prof) prof->Start();
  if (use_f16_kda_qkv) {
    LaunchGlm5NextLinearEx(kda.qkv_proj, d_in_txh, T, 3 * kw, ws.kda_qkv, ws.exl3, stream, false, false,
                           /*dst_is_f16=*/true);
  } else {
    LaunchGlm5NextLinear(kda.qkv_proj, d_in_txh, T, 3 * kw, ws.kda_qkv, ws.exl3, stream, exact_decode);
  }
  if (prof) prof->Stop(prof->kda_qkv_ms);

  // Fused b_proj + f_a + g_a: 1-pass Wave32 FP16 WMMA (prefill T >= 32: reads d_in_txh ONCE instead of 3x!) or 4-tok decode.
  if (prof) prof->Start();
  if (H == 4096 && nh == 64 && kda.f_rank == 128 && kda.g_rank == 128 && T >= 32 && T <= 4096) {
    LaunchTripleRows(d_in_txh, kda.b_proj_f16, kda.f_a_w_f16, kda.g_a_w_f16, T, nh,
                     ws.kda_beta, ws.kda_fa, ws.kda_ga, stream);
  } else if (T >= 32 && (H & 15) == 0 && (nh + kda.f_rank + kda.g_rank) <= 384) {
    hipLaunchKernelGGL(Glm5NextKdaFgaBProjWmmaF16Kernel, dim3(static_cast<unsigned>((T + 31) / 32)), dim3(256), 0,
                       stream, kda.b_proj_f16, kda.f_a_w_f16, kda.g_a_w_f16, d_in_txh, T, H, nh, kda.f_rank,
                       kda.g_rank, ws.kda_beta, ws.kda_fa, ws.kda_ga);
  } else if (T >= 32 && (H & 15) == 0) {
    LaunchLinearF16Fast(kda.b_proj_f16, d_in_txh, T, nh, H, ws.kda_beta, stream);
    LaunchLinearF16Fast(kda.f_a_w_f16, d_in_txh, T, kda.f_rank, H, ws.kda_fa, stream);
    LaunchLinearF16Fast(kda.g_a_w_f16, d_in_txh, T, kda.g_rank, H, ws.kda_ga, stream);
  } else {
    LaunchGlm5NextTripleF16Lds(kda.b_proj_f16, kda.f_a_w_f16, kda.g_a_w_f16, d_in_txh, T, H, nh, kda.f_rank,
                               kda.g_rank, ws.kda_beta, ws.kda_fa, ws.kda_ga, stream);
  }
  if (prof) prof->Stop(prof->kda_fga_ms);

  float* d_q = ws.kda_qkv;
  float* d_k = ws.kda_qkv + static_cast<size_t>(T) * static_cast<size_t>(kw);
  float* d_v = ws.kda_qkv + 2u * static_cast<size_t>(T) * static_cast<size_t>(kw);
  uint16_t* d_q_b = reinterpret_cast<uint16_t*>(ws.kda_qkv_conv);
  uint16_t* d_k_b = d_q_b + static_cast<size_t>(T) * static_cast<size_t>(kw);
  uint16_t* d_v_b = d_q_b + 2u * static_cast<size_t>(T) * static_cast<size_t>(kw);
  if (use_lowp_kda) {
    if (prof) prof->Start();
    if (use_f16_kda_qkv) {
      hipLaunchKernelGGL(Glm5NextKdaShortConv4L2NormBetaPrefillBf16Kernel<true>,
                         dim3(static_cast<unsigned>(nh), static_cast<unsigned>((T + 15) / 16)), dim3(128), 0, stream,
                         ws.kda_qkv, kda.conv1d, slot.conv_state, ws.kda_beta, T, nh, hd, 1e-6f, d_q_b, d_k_b, d_v_b,
                         ws.kda_beta);
      hipLaunchKernelGGL(Glm5NextKdaShortConv4SaveStateKernel<true>, dim3(static_cast<unsigned>((3 * kw + 255) / 256)),
                         dim3(256), 0, stream, ws.kda_qkv, T, 3 * kw, slot.conv_state);
    } else {
      hipLaunchKernelGGL(Glm5NextKdaShortConv4L2NormBetaPrefillBf16Kernel<false>,
                         dim3(static_cast<unsigned>(nh), static_cast<unsigned>((T + 15) / 16)), dim3(128), 0, stream,
                         ws.kda_qkv, kda.conv1d, slot.conv_state, ws.kda_beta, T, nh, hd, 1e-6f, d_q_b, d_k_b, d_v_b,
                         ws.kda_beta);
      hipLaunchKernelGGL(Glm5NextKdaShortConv4SaveStateKernel<false>, dim3(static_cast<unsigned>((3 * kw + 255) / 256)),
                         dim3(256), 0, stream, ws.kda_qkv, T, 3 * kw, slot.conv_state);
    }
    if (prof) prof->Stop(prof->kda_conv_ms);
  } else if (T >= 16 && g.kda_short_conv_kernel == 4 && verify_snap == nullptr) {
    // Parallel 2D fused 16-tok tiled ShortConv4 + SiLU + L2Norm + sigmoid(beta) directly into ws.kda_qkv_conv.
    if (prof) prof->Start();
    d_q = ws.kda_qkv_conv;
    d_k = ws.kda_qkv_conv + static_cast<size_t>(T) * static_cast<size_t>(kw);
    d_v = ws.kda_qkv_conv + 2u * static_cast<size_t>(T) * static_cast<size_t>(kw);
    hipLaunchKernelGGL(Glm5NextKdaShortConv4L2NormBetaPrefillKernel,
                       dim3(static_cast<unsigned>(nh), static_cast<unsigned>((T + 15) / 16)), dim3(128), 0, stream,
                       ws.kda_qkv, kda.conv1d, slot.conv_state, ws.kda_beta, T, nh, hd, 1e-6f, d_q, d_k, d_v,
                       ws.kda_beta);
    hipLaunchKernelGGL(Glm5NextKdaShortConv4SaveStateKernel<false>, dim3(static_cast<unsigned>((3 * kw + 255) / 256)),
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
      float* rq = verify_snap ? verify_snap->VerifyKdaRawQkvBasePtr(layer_idx) : nullptr;
      const size_t rq_stride_f = verify_snap ? (verify_snap->kda_raw_qkv_stride / sizeof(float)) : 0u;
      hipLaunchKernelGGL(Glm5NextKdaShortConvPrefillKernel, dim3(static_cast<unsigned>((3 * kw + 255) / 256)),
                         dim3(256), 0, stream, ws.kda_qkv, kda.conv1d, nullptr, T, 3 * kw, g.kda_short_conv_kernel, 1,
                         slot.conv_state, ws.kda_qkv_conv, sc0, rq, rq_stride_f);
    }
    if (prof) prof->Stop(prof->kda_conv_ms);

    if (prof) prof->Start();
    hipLaunchKernelGGL(Glm5NextKdaL2NormBetaKernel, dim3(static_cast<unsigned>(T * nh)), dim3(128), 0, stream,
                       ws.kda_qkv_conv, ws.kda_beta, T, nh, hd, 1e-6f, d_q, d_k, d_v, ws.kda_beta);
    if (prof) prof->Stop(prof->kda_l2_ms);
  }

  if (prof) prof->Start();
  if (use_lowp_kda) {
    const dim3 fb_grid(static_cast<unsigned>((kw + 127) / 128), static_cast<unsigned>((T + 63) / 64));
    hipLaunchKernelGGL(Glm5NextKdaFbLogDecayWmmaKernel, fb_grid, dim3(256), 0, stream, kda.f_b_w_f16, ws.kda_fa,
                       kda.a_log, kda.dt_bias, T, kda.f_rank, nh, hd, kda.dt_bias_per_head ? 1 : 0,
                       g.kda_gate_lower_bound, ws.kda_log_decay);
    const dim3 gb_grid(static_cast<unsigned>((kw + 127) / 128), static_cast<unsigned>((T + 63) / 64));
    hipLaunchKernelGGL(Glm5NextLinearF16WmmaOutF16Kernel, gb_grid, dim3(256), 0, stream, kda.g_b_w_f16, ws.kda_ga, T,
                       kw, kda.g_rank, reinterpret_cast<__half*>(ws.kda_g));
  } else if (T >= 32 && (kda.f_rank & 15) == 0) {
    const dim3 fb_grid(static_cast<unsigned>((kw + 127) / 128), static_cast<unsigned>((T + 63) / 64));
    hipLaunchKernelGGL(Glm5NextKdaFbLogDecayWmmaKernel, fb_grid, dim3(256), 0, stream, kda.f_b_w_f16, ws.kda_fa,
                       kda.a_log, kda.dt_bias, T, kda.f_rank, nh, hd, kda.dt_bias_per_head ? 1 : 0,
                       g.kda_gate_lower_bound, ws.kda_log_decay);
    LaunchLinearF16Fast(kda.g_b_w_f16, ws.kda_ga, T, kw, kda.g_rank, ws.kda_g, stream);
  } else {
    LaunchGlm5NextKdaFbGbFast(kda.f_b_w_f16, ws.kda_fa, kda.g_b_w_f16, ws.kda_ga, kda.a_log, kda.dt_bias, T,
                              kda.f_rank, kda.g_rank, nh, hd, kda.dt_bias_per_head ? 1 : 0, g.kda_gate_lower_bound,
                              ws.kda_log_decay, ws.kda_g, stream);
  }
  if (prof) prof->Stop(prof->kda_fbgb_ms);

  if (prof) prof->Start();
  const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
  Glm5NextGatePack gate_pack{};
  if (use_lowp_kda) {
    __half* wy_y_f16 = reinterpret_cast<__half*>(use_f16_kda_out ? ws.kda_attn_out : ws.kda_f);
    LaunchKdaWyTiles<256, true>(d_q_b, d_k_b, d_v_b, ws.kda_log_decay, ws.kda_beta, T, nh, scale,
                                slot.recurrent_state_bf16, wy_y_f16, stream);
    if (use_f16_kda_out && T >= 512 && kda.o_proj.in_dim == kw && kda.o_proj.suh &&
        size_t(T) * kw <= ws.exl3.xh_packed_elems) {
      gate_pack = {reinterpret_cast<const __half*>(ws.kda_g), kda.o_norm, g.rms_norm_eps, kda.o_norm_per_head};
    } else if (use_f16_kda_out) {
      hipLaunchKernelGGL(Glm5NextKdaGateNormF16Kernel<true>,
                         dim3(static_cast<unsigned>(nh), static_cast<unsigned>((T + 3) / 4)), dim3(128), 0, stream,
                         wy_y_f16, reinterpret_cast<const __half*>(ws.kda_g), kda.o_norm, T, nh,
                         kda.o_norm_per_head ? 1 : 0, g.rms_norm_eps, ws.kda_attn_out);
    } else {
      hipLaunchKernelGGL(Glm5NextKdaGateNormF16Kernel<false>,
                         dim3(static_cast<unsigned>(nh), static_cast<unsigned>((T + 3) / 4)), dim3(128), 0, stream,
                         wy_y_f16, reinterpret_cast<const __half*>(ws.kda_g), kda.o_norm, T, nh,
                         kda.o_norm_per_head ? 1 : 0, g.rms_norm_eps, ws.kda_attn_out);
    }
  } else if (T >= 32 && hd == 128 && verify_snap == nullptr && g.kda_gate_lower_bound < 0.0f &&
             g.kda_gate_lower_bound >= -10.0f) {
    // Chunkwise WY BF16 WMMA KDA prefill (BT=32, D=128) with fused per-head o_norm RMSNorm + sigmoid(g) gating!
    hipLaunchKernelGGL(Glm5NextKdaPrefillWyWmmaBf16Kernel, dim3(static_cast<unsigned>(nh)), dim3(256), 0, stream,
                       d_q, d_k, d_v, ws.kda_log_decay, ws.kda_beta, T, nh, scale, ws.kda_f, slot.recurrent_state_bf16,
                       ws.kda_attn_out, ws.kda_g, kda.o_norm, kda.o_norm_per_head ? 1 : 0, g.rms_norm_eps);
  } else if (hd == 128) {
    // Split-head (2 x 64-col blocks/head, 17.5 KiB LDS -> 3 WGs/CU, 128 blocks = full wave on 40 CUs!)
    // Writes ONLY S_after_0 + lightweight KDA replay inputs (cuts verify DRAM writes 2.7x-8x, supports k <= 15!).
    uint16_t* ss0 = verify_snap ? verify_snap->VerifyKdaStatePtr(0, layer_idx) : nullptr;
    uint8_t* rbase = verify_snap ? verify_snap->VerifyKdaReplayBasePtr(layer_idx) : nullptr;
    const size_t rstep = verify_snap ? verify_snap->kda_replay_step_stride : 0u;
    const size_t vstride = verify_snap ? verify_snap->kda_vec_stride : 0u;
    hipLaunchKernelGGL(Glm5NextKdaDecodeSplitHalfBf16Kernel, dim3(static_cast<unsigned>(2 * nh)), dim3(64), 0, stream,
                       d_q, d_k, d_v, ws.kda_log_decay, ws.kda_beta, T, nh, scale, slot.recurrent_state_bf16,
                       ws.kda_attn_out, ss0, rbase, rstep, vstride);
    hipLaunchKernelGGL(Glm5NextKdaGateNormKernel, dim3(static_cast<unsigned>(T * nh)), dim3(128), 0, stream,
                       ws.kda_attn_out, ws.kda_g, kda.o_norm, T, nh, hd, kda.o_norm_per_head ? 1 : 0, g.rms_norm_eps);
  } else if (hd < 128) {
    uint16_t* ss0 = verify_snap ? verify_snap->VerifyKdaStatePtr(0, layer_idx) : nullptr;
    uint8_t* rbase = verify_snap ? verify_snap->VerifyKdaReplayBasePtr(layer_idx) : nullptr;
    const size_t rstep = verify_snap ? verify_snap->kda_replay_step_stride : 0u;
    const size_t vstride = verify_snap ? verify_snap->kda_vec_stride : 0u;
    hipLaunchKernelGGL(Glm5NextKdaDecodeGateNormBf16Kernel, dim3(static_cast<unsigned>(nh)), dim3(128), 0, stream,
                       d_q, d_k, d_v, ws.kda_log_decay, ws.kda_beta, ws.kda_g, kda.o_norm, T, nh, hd,
                       kda.o_norm_per_head ? 1 : 0, scale, g.rms_norm_eps, slot.recurrent_state_bf16, ws.kda_attn_out,
                       ss0, rbase, rstep, vstride);
  } else {
    uint16_t* ss0 = verify_snap ? verify_snap->VerifyKdaStatePtr(0, layer_idx) : nullptr;
    uint8_t* rbase = verify_snap ? verify_snap->VerifyKdaReplayBasePtr(layer_idx) : nullptr;
    const size_t rstep = verify_snap ? verify_snap->kda_replay_step_stride : 0u;
    const size_t vstride = verify_snap ? verify_snap->kda_vec_stride : 0u;
    hipLaunchKernelGGL(Glm5NextKdaPrefillBf16Kernel, dim3(static_cast<unsigned>(nh)), dim3(128), 0, stream,
                       d_q, d_k, d_v, ws.kda_log_decay, ws.kda_beta, T, nh, hd, scale, slot.recurrent_state_bf16,
                       ws.kda_attn_out, ss0, rbase, rstep, vstride);
    hipLaunchKernelGGL(Glm5NextKdaGateNormKernel, dim3(static_cast<unsigned>(T * nh)), dim3(128), 0, stream,
                       ws.kda_attn_out, ws.kda_g, kda.o_norm, T, nh, hd, kda.o_norm_per_head ? 1 : 0, g.rms_norm_eps);
  }
  if (prof) prof->Stop(prof->kda_rec_ms);
  if (prof) prof->Start();
  if (use_f16_kda_out) {
    LaunchGlm5NextLinearEx(kda.o_proj, ws.kda_attn_out, T, H, d_out_txh, ws.exl3, stream, false,
                           /*src_is_f16=*/true, false, gate_pack);
  } else {
    LaunchGlm5NextLinear(kda.o_proj, ws.kda_attn_out, T, H, d_out_txh, ws.exl3, stream, exact_decode);
  }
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

  WriteTokensAsync(ws.d_tokens, h_next_tokens, T_w, stream);
  hipLaunchKernelGGL(Glm5NextEmbedBroadcastKernel, dim3(static_cast<unsigned>(T_w)), dim3(256), 0, stream,
                     dw.embed_tokens_bf16, ws.d_tokens, nullptr, nullptr, T_w, g.vocab_size, 1, H, ws.sub_in);
  hipLaunchKernelGGL(Glm5NextMtpConcatNormKernel, dim3(static_cast<unsigned>(T_w)), dim3(256), 0, stream, ws.sub_in,
                     mtp.enorm, d_h_prev_txh, mtp.hnorm, T_w, H, g.rms_norm_eps, ws.mtp_cat);
  LaunchGlm5NextLinear(mtp.eh_proj, ws.mtp_cat, T_w, H, ws.sub_in, ws.exl3, stream, crucible::NumericsExact());
  hipLaunchKernelGGL(Glm5NextRmsNormKernel, dim3(static_cast<unsigned>(T_w)), dim3(256), 0, stream, ws.sub_in,
                     mtp.input_norm, T_w, H, g.rms_norm_eps, ws.sub_norm);

  // Only KV latent + (if unshared) DSA indexer keys are stored in st.mtp_mla[0]!
  auto& slot = st.mtp_mla[0];
  LaunchGlm5NextLinear(mtp.mla.kv_a_proj, ws.sub_norm, T_w, R, ws.mla_c_kv, ws.exl3, stream, crucible::NumericsExact());
  hipLaunchKernelGGL(Glm5NextRmsNormKernel, dim3(static_cast<unsigned>(T_w)), dim3(256), 0, stream, ws.mla_c_kv,
                     mtp.mla.kv_a_norm, T_w, R, g.rms_norm_eps, ws.mla_c_kv);
  uint8_t* flat_fp8 =
      slot.latent_kv_fp8 ? (slot.latent_kv_fp8 + static_cast<size_t>(mtp_pos0) * static_cast<size_t>(R)) : nullptr;
  float* flat_sc = slot.latent_kv_scale ? (slot.latent_kv_scale + mtp_pos0) : nullptr;
  hipLaunchKernelGGL(Glm5NextFp8LatentQuantKernel, dim3(static_cast<unsigned>(T_w)), dim3(256), 0, stream, ws.mla_c_kv,
                     T_w, R, flat_fp8, flat_sc, slot.latent_kv_fp8_segs, slot.latent_kv_scale_segs, slot.page_ids,
                     mtp_pos0, slot.pos_shift);

  if (!share_idx) {
    const int idx_d = g.index_head_dim;
    const int kpool = g.index_kpool;
    LaunchGlm5NextTripleF16Lds(nullptr, mtp.mla.idx_wk_f16, mtp.mla.idx_compress_gate_f16, ws.sub_norm, T_w, H, 0,
                               idx_d, idx_d, nullptr, ws.dsa_k_tmp, ws.dsa_gate_tmp, stream);
    hipLaunchKernelGGL(Glm5NextLayerNormKernel, dim3(static_cast<unsigned>(T_w)), dim3(256), 0, stream, ws.dsa_k_tmp,
                       mtp.mla.idx_k_norm_w, mtp.mla.idx_k_norm_b, T_w, idx_d, 1e-6f, ws.dsa_k_tmp);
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
                       kpool, idx_d, slot.idx_tail_k, slot.idx_tail_gate, slot.idx_kpool_bf16,
                       slot.idx_kpool_bf16_segs, slot.page_ids, slot.pos_shift);
    hipLaunchKernelGGL(Glm5NextDsaSaveTailKernel, dim3(1), dim3(128), 0, stream, ws.dsa_k_tmp, ws.dsa_gate_tmp,
                       mtp_pos0, T_w, kpool, idx_d, slot.idx_tail_k, slot.idx_tail_gate);
  }
}

inline bool LaunchGlm5NextDraftHeadQ2(const Glm5NextDeviceWeights& dw, const float* input, int rows, int vocab,
                                      float* logits, Glm5NextExl3Scratch& sc, hipStream_t stream) {
  return LaunchGlm5NextHeadQ2(dw, input, rows, vocab, logits, sc, stream, kGlm5DraftQ2TopBlocks);
}

inline bool RunMtpStepCoreGpu(const Glm5NextDeviceWeights& dw, Glm5NextDeviceState& st, const float* d_h_prev,
                              int next_tok, int mtp_pos, bool compute_logits, Glm5NextDeviceWorkspace& ws,
                              hipStream_t stream, const int* d_tok_ptr = nullptr) {
  if (!compute_logits) {
    RunMtpWarmBatchGpu(dw, st, d_h_prev, &next_tok, 1, mtp_pos, ws, stream);
    return false;
  }
  const auto& g = dw.cfg.geom;
  const int H = g.hidden_size;
  const auto& mtp = dw.mtp_layers[0];
  const Glm5NextMlaSlotState* shared_idx =
      (g.index_share_for_mtp_iteration && st.last_mla_layer >= 0) ? &st.mla[static_cast<size_t>(st.last_mla_layer)]
                                                                  : nullptr;

  const int* tok_dev = d_tok_ptr;
  if (!tok_dev) {
    WriteTokensAsync(ws.d_tokens, &next_tok, 1, stream);
    tok_dev = ws.d_tokens;
  }
  hipLaunchKernelGGL(Glm5NextEmbedBroadcastKernel, dim3(1), dim3(256), 0, stream, dw.embed_tokens_bf16, tok_dev,
                     nullptr, nullptr, 1, g.vocab_size, 1, H, ws.sub_in);
  hipLaunchKernelGGL(Glm5NextMtpConcatNormKernel, dim3(1), dim3(256), 0, stream, ws.sub_in, mtp.enorm, d_h_prev,
                     mtp.hnorm, 1, H, g.rms_norm_eps, ws.mtp_cat);
  LaunchGlm5NextLinear(mtp.eh_proj, ws.mtp_cat, 1, H, ws.sub_in, ws.exl3, stream);

  hipLaunchKernelGGL(Glm5NextRmsNormKernel, dim3(1), dim3(256), 0, stream, ws.sub_in, mtp.input_norm, 1, H,
                     g.rms_norm_eps, ws.sub_norm);
  RunMlaDsaSublayerGpu(g, mtp.mla, st.mtp_mla[0], shared_idx, st.pos, mtp_pos, ws.sub_norm, 1, ws.sub_out, ws, stream);
  hipLaunchKernelGGL(Glm5NextAddInplaceKernel, dim3(static_cast<unsigned>((H + 255) / 256)), dim3(256), 0, stream,
                     ws.sub_in, ws.sub_out, static_cast<size_t>(H));

  hipLaunchKernelGGL(Glm5NextRmsNormKernel, dim3(1), dim3(256), 0, stream, ws.sub_in, mtp.post_attn_norm, 1, H,
                     g.rms_norm_eps, ws.sub_norm);
  RunMoeSublayerGpu(g, mtp.moe, ws.sub_norm, 1, ws.sub_out, ws, stream);
  hipLaunchKernelGGL(Glm5NextAddInplaceKernel, dim3(static_cast<unsigned>((H + 255) / 256)), dim3(256), 0, stream,
                     ws.sub_in, ws.sub_out, static_cast<size_t>(H));
  hipLaunchKernelGGL(Glm5NextRmsNormKernel, dim3(1), dim3(256), 0, stream, ws.sub_in, mtp.shared_head_norm, 1, H,
                     g.rms_norm_eps, ws.sub_norm);
  const bool used_q2 = LaunchGlm5NextDraftHeadQ2(dw, ws.sub_norm, 1, g.vocab_size, ws.logits, ws.exl3, stream);
  if (!used_q2) {
    LaunchGlm5NextLinear(dw.lm_head, ws.sub_norm, 1, g.vocab_size, ws.logits, ws.exl3, stream);
  }
  return used_q2;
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
  if (!v.IsValid() || v.HeadDim() > kVisionMaxHeadDim || grid_h <= 0 || grid_w <= 0 ||
      grid_h % v.spatial_merge_size || grid_w % v.spatial_merge_size ||
      size_t(grid_h) * grid_w > kGlm5NextMaxImagePixels / v.patch_size / v.patch_size) {
    throw std::invalid_argument("glm5_next vision gpu: invalid patch grid dimensions");
  }
  const int N = grid_h * grid_w;
  const int H = v.hidden_size, I = v.intermediate_size;
  const int D_out = v.out_hidden_size, Ds_out = dw.vision.downsample_out_dim;
  const int P_inter = v.projection_intermediate_size;
  const int n_merged = (grid_h / v.spatial_merge_size) * (grid_w / v.spatial_merge_size);
  const int merged_w = v.MergedWidth();
  const size_t N_u = N, H_u = H, I_u = I, D_u = D_out, Pi_u = P_inter, Nm_u = n_merged;
  const int patch = v.in_channels * v.temporal_patch_size * v.patch_size * v.patch_size;
  const size_t pix_bytes = CheckedMul3(N_u, patch, sizeof(float));
  if (H > INT_MAX / 3 || N_u * v.num_heads > INT_MAX || (Ds_out != D_out && Ds_out != merged_w) ||
      dw.vision.blocks.size() != size_t(v.depth)) {
    throw std::invalid_argument("glm5_next vision gpu: invalid tower dimensions");
  }
  const Glm5NextVisionScratch layout(v, Nm_u);
  Glm5NextDeviceArena arena(layout.total_bytes);
  float* d_x = reinterpret_cast<float*>(arena.AllocBytes(layout.residual_bytes));
  float* a = reinterpret_cast<float*>(arena.AllocBytes(layout.panel_bytes));
  float* b = reinterpret_cast<float*>(arena.AllocBytes(layout.panel_bytes));
  float* c = reinterpret_cast<float*>(arena.AllocBytes(layout.panel_bytes));
  ws.pass_wait.Begin(N >= crucible::runtime::kLongPassMinRows);
  HIP_OK(hipMemcpyAsync(a, h_pixels_cthw, pix_bytes, hipMemcpyHostToDevice, stream));
  Glm5NextVisionUnfoldKernel<<<N, 256, 0, stream>>>(a, grid_h, grid_w, v.patch_size, patch, b);
  LaunchGlm5NextVisionDense(dw.vision.patch_embed_w, dw.vision.patch_embed_b, b, N, H, patch, d_x, stream);

  // Each stage finishes on this stream before the next one reuses its panels.
  float* d_norm = a;
  float* d_qkv = b;
  float* d_q = c;
  float* d_k = c + N_u * H_u;
  float* d_vv = d_k + N_u * H_u;
  float* d_attn = a;
  float* d_proj = b;
  float* d_g = b;
  float* d_u = c;
  float* d_mid = a;
  auto linear = [&](const Glm5NextLinearRef& w, const float* x, int rows, int cols, float* y, bool force_fp32 = false) {
    if (w.dense_w && !w.IsExl3() && !w.IsDenseF16()) {
      // B holds every full-width result except the up projection and split Q/K/V.
      // Those use C, so only the unused tail of the A input is safe to overwrite.
      const size_t used = y == b ? 0 : CheckedMul3(rows, w.in_dim, sizeof(float));
      float* temp = y == b ? (x == c ? a : c) : a + used / sizeof(float);
      LaunchGlm5NextVisionDense(w.dense_w, w.bias, x, rows, cols, w.in_dim, y, stream,
                                force_fp32 ? nullptr : temp, layout.panel_bytes - used);
    } else {
      LaunchGlm5NextLinear(w, x, rows, cols, y, ws.exl3, stream);
    }
  };

  const size_t nh_elems = CheckedMulBytes(N_u, H_u);
  const size_t ni_elems = CheckedMulBytes(N_u, I_u);
  for (int l = 0; l < v.depth; ++l) {
    const auto& blk = dw.vision.blocks[static_cast<size_t>(l)];
    hipLaunchKernelGGL(Glm5NextRmsNormKernel, dim3(static_cast<unsigned>(N)), dim3(256), 0, stream, d_x, blk.norm1, N,
                       H, v.rms_norm_eps, d_norm);
    if (blk.split_qkv) {
      linear(blk.q_proj, d_norm, N, H, d_q);
      linear(blk.k_proj, d_norm, N, H, d_k);
      linear(blk.v_proj, d_norm, N, H, d_vv);
      hipLaunchKernelGGL(Glm5NextVisionConcatQkvKernel, dim3(static_cast<unsigned>(N)), dim3(256), 0, stream, d_q, d_k,
                         d_vv, N, H, d_qkv);
    } else {
      linear(blk.qkv_fused, d_norm, N, 3 * H, d_qkv);
    }
    hipLaunchKernelGGL(Glm5NextVisionQkvNorm2DRopeKernel, dim3(static_cast<unsigned>(N * v.num_heads)), dim3(64), 0,
                       stream, d_qkv, blk.q_norm, blk.k_norm, grid_h, grid_w, v.num_heads, v.HeadDim(), v.rms_norm_eps,
                       10000.0f, d_q, d_k, d_vv, blk.q_norm_per_head ? 1 : 0, blk.k_norm_per_head ? 1 : 0);
    LaunchGlm5NextVisionAttention(d_q, d_k, d_vv, N, v.num_heads, v.HeadDim(), d_qkv, d_attn, stream);
    linear(blk.proj, d_attn, N, H, d_proj);
    hipLaunchKernelGGL(Glm5NextAddInplaceKernel, dim3(static_cast<unsigned>((nh_elems + 255u) / 256u)), dim3(256), 0,
                       stream, d_x, d_proj, nh_elems);

    hipLaunchKernelGGL(Glm5NextRmsNormKernel, dim3(static_cast<unsigned>(N)), dim3(256), 0, stream, d_x, blk.norm2, N,
                       H, v.rms_norm_eps, d_norm);
    linear(blk.mlp_gate, d_norm, N, I, d_g);
    linear(blk.mlp_up, d_norm, N, I, d_u);
    hipLaunchKernelGGL(Glm5NextClampedSwiGluKernel, dim3(static_cast<unsigned>((ni_elems + 255u) / 256u)), dim3(256), 0,
                       stream, d_g, d_u, ni_elems, v.swiglu_limit, d_mid);
    linear(blk.mlp_down, d_mid, N, H, d_proj);
    hipLaunchKernelGGL(Glm5NextAddInplaceKernel, dim3(static_cast<unsigned>((nh_elems + 255u) / 256u)), dim3(256), 0,
                       stream, d_x, d_proj, nh_elems);
  }

  hipLaunchKernelGGL(Glm5NextRmsNormKernel, dim3(static_cast<unsigned>(N)), dim3(256), 0, stream, d_x,
                     dw.vision.post_layernorm, N, H, v.rms_norm_eps, d_norm);
  float* d_merged = b;
  float* d_ds = c;
  float* d_mp = b;
  float* d_pn = a;
  float* d_out = b;
  hipLaunchKernelGGL(Glm5NextVisionSpatialGatherKernel, dim3(static_cast<unsigned>(n_merged)), dim3(256), 0, stream,
                     d_norm, grid_h, grid_w, v.spatial_merge_size, H, d_merged);
  LaunchGlm5NextVisionDense(dw.vision.downsample_w, dw.vision.downsample_b, d_merged, n_merged, Ds_out,
                            merged_w, d_ds, stream);
  // Half rounding before normalization can erase small channel differences entirely.
  linear(dw.vision.merger_proj, d_ds, n_merged, D_out, d_mp, /*force_fp32=*/true);
  hipLaunchKernelGGL(Glm5NextLayerNormKernel, dim3(static_cast<unsigned>(n_merged)), dim3(256), 0, stream, d_mp,
                     dw.vision.merger_post_norm_w, dw.vision.merger_post_norm_b, n_merged, D_out, v.rms_norm_eps, d_pn);
  const size_t nm_d = CheckedMulBytes(Nm_u, D_u);
  hipLaunchKernelGGL(Glm5NextGeluInplaceKernel, dim3(static_cast<unsigned>((nm_d + 255u) / 256u)), dim3(256), 0, stream,
                     d_pn, nm_d);
  linear(dw.vision.merger_gate, d_pn, n_merged, P_inter, d_g);
  linear(dw.vision.merger_up, d_pn, n_merged, P_inter, d_u);
  const size_t nm_pi = CheckedMulBytes(Nm_u, Pi_u);
  hipLaunchKernelGGL(Glm5NextClampedSwiGluKernel, dim3(static_cast<unsigned>((nm_pi + 255u) / 256u)), dim3(256), 0,
                     stream, d_g, d_u, nm_pi, v.swiglu_limit, d_mid);
  linear(dw.vision.merger_down, d_mid, n_merged, D_out, d_out);

  std::vector<float> host_out(CheckedMulBytes(Nm_u, D_u));
  ws.pass_wait.Sleep(stream);
  HIP_OK(hipMemcpyAsync(host_out.data(), d_out, CheckedMulBytes(host_out.size(), sizeof(float)), hipMemcpyDeviceToHost,
                        stream));
  HIP_OK(hipStreamSynchronize(stream));
  return host_out;
}

// GPU argmax across B logit rows [B, vocab] -> writes B token IDs to out_ids (saves 620 KB/row D2H + CPU scan!).
// Validates finite logits matching SampleGlm5NextToken (writes -1 if NaN, +Inf, or no finite value).
// When out_prob != nullptr, also computes exact top-1 softmax probability in an L2-resident 2nd pass!
// Grid: B blocks, Block: 256 threads. SCRATCH=0.
__global__ void __launch_bounds__(256) Glm5NextArgmaxRowsKernel(
    const float* __restrict__ logits_bxv, int B, int vocab, int* __restrict__ out_ids,
    float* __restrict__ out_prob = nullptr) {
  const int b = static_cast<int>(blockIdx.x);
  if (b >= B || vocab <= 0) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const float* row = logits_bxv + static_cast<size_t>(b) * static_cast<size_t>(vocab);

  float best_v = -INFINITY;
  int best_i = 0;
  int found = 0;
  int bad = 0;
  for (int i = tid; i < vocab; i += 256) {
    const float v = row[i];
    if (isnan(v) || v == INFINITY) {
      bad = 1;
    } else if (isfinite(v)) {
      if (!found || v > best_v) {
        found = 1;
        best_v = v;
        best_i = i;
      }
    }
  }
  for (int o = 16; o > 0; o >>= 1) {
    const float ov = __shfl_xor(best_v, o, 32);
    const int oi = __shfl_xor(best_i, o, 32);
    const int of = __shfl_xor(found, o, 32);
    const int ob = __shfl_xor(bad, o, 32);
    bad |= ob;
    if (of && (!found || ov > best_v || (ov == best_v && oi < best_i))) {
      found = 1;
      best_v = ov;
      best_i = oi;
    }
  }
  __shared__ float s_v[8];
  __shared__ int s_i[8];
  __shared__ int s_f[8];
  __shared__ int s_bad[8];
  if (lane == 0) {
    s_v[warp] = best_v;
    s_i[warp] = best_i;
    s_f[warp] = found;
    s_bad[warp] = bad;
  }
  __syncthreads();
  if (tid == 0) {
    int any_bad = 0;
    int any_found = 0;
    float bv = -INFINITY;
    int bi = 0;
    for (int w = 0; w < 8; ++w) {
      any_bad |= s_bad[w];
      if (s_f[w] && (!any_found || s_v[w] > bv || (s_v[w] == bv && s_i[w] < bi))) {
        any_found = 1;
        bv = s_v[w];
        bi = s_i[w];
      }
    }
    s_v[0] = bv;
    s_bad[0] = (any_bad || !any_found) ? 1 : 0;
    out_ids[b] = (any_bad || !any_found) ? -1 : bi;
  }
  if (!out_prob) return;
  __syncthreads();
  if (s_bad[0]) {
    if (tid == 0) out_prob[b] = 0.0f;
    return;
  }
  const float max_v = s_v[0];
  float sum_e = 0.0f;
  for (int i = tid; i < vocab; i += 256) {
    const float v = row[i];
    if (isfinite(v)) sum_e += expf(v - max_v);
  }
  for (int o = 16; o > 0; o >>= 1) sum_e += __shfl_xor(sum_e, o, 32);
  if (lane == 0) s_v[warp] = sum_e;
  __syncthreads();
  if (tid == 0) {
    float tot = 0.0f;
    for (int w = 0; w < 8; ++w) tot += s_v[w];
    out_prob[b] = (tot > 0.0f && isfinite(tot)) ? (1.0f / tot) : 0.0f;
  }
}

struct Glm5NextMtpWarmSlot {
  Glm5NextDeviceState* state = nullptr;
  const float* d_prev_hidden = nullptr;   // [H] optional anchor rebuild hidden (at mtp_pos0 - 1)
  const float* d_trunk_hidden = nullptr;  // [tokens.size(), H] contiguous trunk hidden states
  std::vector<int> tokens;
  int anchor_token = -1;
  int mtp_pos0 = 0;
  bool set_exact_watermark = true;
};

// Batched multi-slot MTP Layer-45 KV/indexer warming across all active slots in ONE shared-weight GPU pass!
// Eliminates B-1 redundant eh_proj (25 MB) + kv_a_proj reads AND B host syncs per concurrent step!
inline void Glm5NextWarmAcceptedMtpMultiSlotGpu(const Glm5NextDeviceWeights& dw,
                                                const std::vector<Glm5NextMtpWarmSlot>& slots,
                                                Glm5NextDeviceWorkspace& ws, hipStream_t stream = nullptr,
                                                bool sync_stream = false) {
  if (dw.mtp_layers.empty() || slots.empty()) return;
  const auto& g = dw.cfg.geom;
  const int H = g.hidden_size;
  const int R = g.kv_lora_rank;
  const auto& mtp = dw.mtp_layers[0];
  const bool exact_decode = true;

  struct ActiveSeg {
    Glm5NextDeviceState* st = nullptr;
    int row_off = 0;
    int n_rows = 0;
    int pos_start = 0;
    int end_watermark = 0;
    bool set_exact = true;
  };
  std::vector<ActiveSeg> segs;
  segs.reserve(slots.size());
  std::vector<int> flat_toks;
  int total_rows = 0;

  for (const auto& s : slots) {
    if (!s.state || s.state->mtp_mla.empty()) continue;
    const bool has_anchor = (s.anchor_token >= 0 && s.mtp_pos0 > 0 && s.d_prev_hidden != nullptr);
    const int n_acc = s.d_trunk_hidden ? static_cast<int>(s.tokens.size()) : 0;
    if (s.mtp_pos0 < 0 || s.mtp_pos0 + n_acc > s.state->max_ctx) continue;
    const int n_rows = (has_anchor ? 1 : 0) + n_acc;
    if (n_rows <= 0) {
      if (s.set_exact_watermark) s.state->mtp_warmed_pos = s.mtp_pos0;
      continue;
    }
    ActiveSeg seg;
    seg.st = s.state;
    seg.row_off = total_rows;
    seg.n_rows = n_rows;
    seg.pos_start = has_anchor ? (s.mtp_pos0 - 1) : s.mtp_pos0;
    seg.end_watermark = s.mtp_pos0 + n_acc;
    seg.set_exact = s.set_exact_watermark;
    segs.push_back(seg);
    if (has_anchor) flat_toks.push_back(s.anchor_token);
    if (n_acc > 0) flat_toks.insert(flat_toks.end(), s.tokens.begin(), s.tokens.end());
    total_rows += n_rows;
  }
  if (total_rows == 0) {
    if (sync_stream) HIP_OK(hipStreamSynchronize(stream));
    return;
  }

  // Fallback to per-slot warming if total_rows exceeds workspace max_r (tiny synthetic workspaces).
  if (total_rows > ws.max_r) {
    for (const auto& s : slots) {
      if (!s.state || s.state->mtp_mla.empty()) continue;
      if (s.anchor_token >= 0 && s.mtp_pos0 > 0 && s.d_prev_hidden) {
        detail::RunMtpWarmBatchGpu(dw, *s.state, s.d_prev_hidden, &s.anchor_token, 1, s.mtp_pos0 - 1, ws, stream);
      }
      if (!s.tokens.empty() && s.d_trunk_hidden) {
        detail::RunMtpWarmBatchGpu(dw, *s.state, s.d_trunk_hidden, s.tokens.data(), static_cast<int>(s.tokens.size()),
                                   s.mtp_pos0, ws, stream);
      }
      const int end_wm = s.mtp_pos0 + static_cast<int>(s.tokens.size());
      s.state->mtp_warmed_pos = s.set_exact_watermark ? end_wm : std::max(s.state->mtp_warmed_pos, end_wm);
    }
    if (sync_stream) HIP_OK(hipStreamSynchronize(stream));
    return;
  }

  // Gather per-slot h_prev rows into ws.streams_a (unused during MTP warming, capacity >= max_r * M * H).
  int dst_r = 0;
  for (const auto& s : slots) {
    if (!s.state || s.state->mtp_mla.empty()) continue;
    const bool has_anchor = (s.anchor_token >= 0 && s.mtp_pos0 > 0 && s.d_prev_hidden != nullptr);
    const int n_acc = static_cast<int>(s.tokens.size());
    if (s.mtp_pos0 < 0 || s.mtp_pos0 + n_acc > s.state->max_ctx) continue;
    if (has_anchor) {
      HIP_OK(hipMemcpyAsync(ws.streams_a + static_cast<size_t>(dst_r) * static_cast<size_t>(H), s.d_prev_hidden,
                            static_cast<size_t>(H) * sizeof(float), hipMemcpyDeviceToDevice, stream));
      ++dst_r;
    }
    if (n_acc > 0 && s.d_trunk_hidden) {
      HIP_OK(hipMemcpyAsync(ws.streams_a + static_cast<size_t>(dst_r) * static_cast<size_t>(H), s.d_trunk_hidden,
                            static_cast<size_t>(n_acc) * static_cast<size_t>(H) * sizeof(float),
                            hipMemcpyDeviceToDevice, stream));
      dst_r += n_acc;
    }
  }

  detail::WriteTokensAsync(ws.d_tokens, flat_toks.data(), total_rows, stream);
  hipLaunchKernelGGL(Glm5NextEmbedBroadcastKernel, dim3(static_cast<unsigned>(total_rows)), dim3(256), 0, stream,
                     dw.embed_tokens_bf16, ws.d_tokens, nullptr, nullptr, total_rows, g.vocab_size, 1, H, ws.sub_in);
  hipLaunchKernelGGL(Glm5NextMtpConcatNormKernel, dim3(static_cast<unsigned>(total_rows)), dim3(256), 0, stream,
                     ws.sub_in, mtp.enorm, ws.streams_a, mtp.hnorm, total_rows, H, g.rms_norm_eps, ws.mtp_cat);
  LaunchGlm5NextLinear(mtp.eh_proj, ws.mtp_cat, total_rows, H, ws.sub_in, ws.exl3, stream, exact_decode);
  hipLaunchKernelGGL(Glm5NextRmsNormKernel, dim3(static_cast<unsigned>(total_rows)), dim3(256), 0, stream, ws.sub_in,
                     mtp.input_norm, total_rows, H, g.rms_norm_eps, ws.sub_norm);
  LaunchGlm5NextLinear(mtp.mla.kv_a_proj, ws.sub_norm, total_rows, R, ws.mla_c_kv, ws.exl3, stream, exact_decode);
  hipLaunchKernelGGL(Glm5NextRmsNormKernel, dim3(static_cast<unsigned>(total_rows)), dim3(256), 0, stream, ws.mla_c_kv,
                     mtp.mla.kv_a_norm, total_rows, R, g.rms_norm_eps, ws.mla_c_kv);

  bool any_unshared = false;
  for (const auto& seg : segs) {
    auto& slot = seg.st->mtp_mla[0];
    uint8_t* flat_fp8 =
        slot.latent_kv_fp8 ? (slot.latent_kv_fp8 + static_cast<size_t>(seg.pos_start) * static_cast<size_t>(R))
                           : nullptr;
    float* flat_sc = slot.latent_kv_scale ? (slot.latent_kv_scale + seg.pos_start) : nullptr;
    hipLaunchKernelGGL(Glm5NextFp8LatentQuantKernel, dim3(static_cast<unsigned>(seg.n_rows)), dim3(256), 0, stream,
                       ws.mla_c_kv + static_cast<size_t>(seg.row_off) * static_cast<size_t>(R), seg.n_rows, R,
                       flat_fp8, flat_sc, slot.latent_kv_fp8_segs, slot.latent_kv_scale_segs, slot.page_ids,
                       seg.pos_start, slot.pos_shift);
    if (!(g.index_share_for_mtp_iteration && seg.st->last_mla_layer >= 0)) any_unshared = true;
  }

  if (any_unshared) {
    const int idx_d = g.index_head_dim;
    const int kpool = g.index_kpool;
    LaunchGlm5NextTripleF16Lds(nullptr, mtp.mla.idx_wk_f16, mtp.mla.idx_compress_gate_f16, ws.sub_norm, total_rows, H, 0,
                               idx_d, idx_d, nullptr, ws.dsa_k_tmp, ws.dsa_gate_tmp, stream);
    hipLaunchKernelGGL(Glm5NextLayerNormKernel, dim3(static_cast<unsigned>(total_rows)), dim3(256), 0, stream,
                       ws.dsa_k_tmp, mtp.mla.idx_k_norm_w, mtp.mla.idx_k_norm_b, total_rows, idx_d, 1e-6f,
                       ws.dsa_k_tmp);
    for (const auto& seg : segs) {
      if (g.index_share_for_mtp_iteration && seg.st->last_mla_layer >= 0) continue;
      auto& slot = seg.st->mtp_mla[0];
      float* k_seg = ws.dsa_k_tmp + static_cast<size_t>(seg.row_off) * static_cast<size_t>(idx_d);
      float* g_seg = ws.dsa_gate_tmp + static_cast<size_t>(seg.row_off) * static_cast<size_t>(idx_d);
      if (g.qk_rope_head_dim > 0) {
        hipLaunchKernelGGL(Glm5NextFillDsaPositionsKernel, dim3(static_cast<unsigned>((seg.n_rows + 255) / 256)),
                           dim3(256), 0, stream, seg.pos_start, seg.n_rows, 1, ws.d_positions, nullptr);
        hipLaunchKernelGGL(Glm5NextDsaInterleavedRopeKernel, dim3(static_cast<unsigned>(seg.n_rows)), dim3(128), 0,
                           stream, k_seg, ws.d_positions, seg.n_rows, idx_d, g.indexer_rope_theta);
      }
      const int first_blk = seg.pos_start / kpool;
      const int last_blk = (seg.pos_start + seg.n_rows - 1) / kpool;
      hipLaunchKernelGGL(Glm5NextDsaUpdateKpoolBatchKernel, dim3(static_cast<unsigned>(last_blk - first_blk + 1)),
                         dim3(128), 0, stream, k_seg, g_seg, mtp.mla.idx_compress_ape, seg.pos_start, seg.n_rows, kpool,
                         idx_d, slot.idx_tail_k, slot.idx_tail_gate, slot.idx_kpool_bf16, slot.idx_kpool_bf16_segs,
                         slot.page_ids, slot.pos_shift);
      hipLaunchKernelGGL(Glm5NextDsaSaveTailKernel, dim3(1), dim3(128), 0, stream, k_seg, g_seg, seg.pos_start,
                         seg.n_rows, kpool, idx_d, slot.idx_tail_k, slot.idx_tail_gate);
    }
  }

  for (const auto& seg : segs) {
    seg.st->mtp_warmed_pos =
        seg.set_exact ? seg.end_watermark : std::max(seg.st->mtp_warmed_pos, seg.end_watermark);
  }
  if (sync_stream) HIP_OK(hipStreamSynchronize(stream));
}

// Runs T tokens through the full GLM-5.3-Flash text trunk (ZERO mid-layer host syncs!).
// When out_argmax != nullptr, runs GPU Glm5NextArgmaxRowsKernel and copies only logit_rows ints D2H (saves 620 KB/row!).
inline void Glm5NextForwardTokensCoreGpu(const Glm5NextDeviceWeights& dw, const std::vector<int>& tokens,
                                         const std::vector<float>* image_embeds,
                                         const std::vector<int>* image_slot_map, Glm5NextDeviceState& st,
                                         Glm5NextDeviceWorkspace& ws, bool last_row_only, bool warm_mtp,
                                         hipStream_t stream, const Glm5NextKdaRollbackBuffer* verify_snap,
                                         std::vector<float>* out_logits, std::vector<int>* out_argmax,
                                         crucible::FamilyAblationPass abl = {}) {
  const auto& g = dw.cfg.geom;
  const int T = static_cast<int>(tokens.size());
  if (T <= 0 || T > ws.max_r) throw std::invalid_argument("glm5_next gpu: token batch exceeds workspace max_r");
  if (!last_row_only && T > ws.max_logit_rows) {
    throw std::invalid_argument("glm5_next gpu: all-rows logits exceed workspace max_logit_rows");
  }
  if (st.pos + T > st.max_ctx) throw std::runtime_error("glm5_next gpu: context limit exceeded");
  if (verify_snap && T - 1 > verify_snap->max_drafts_cap) {
    throw std::invalid_argument("glm5_next gpu: verify batch exceeds rollback max_drafts_cap");
  }
  if (image_slot_map && static_cast<int>(image_slot_map->size()) != T) {
    throw std::invalid_argument("glm5_next gpu: image_slot_map length must match tokens");
  }

  const int H = g.hidden_size;
  const int M = g.mhc ? g.hc_mult : 1;
  const int pos0 = st.pos;
  const size_t t_h = static_cast<size_t>(T) * static_cast<size_t>(H);
  const bool need_all_norm = !last_row_only || (warm_mtp && !dw.mtp_layers.empty());

  bool all_moe_exl3 = true;
  if (T >= 1 && T <= 16 && !image_embeds && !image_slot_map) {
    for (int l = 0; l < g.num_hidden_layers; ++l) {
      const auto& lw = dw.layers[static_cast<size_t>(l)];
      if (lw.mlp_kind != MlpKind::kDense && (!lw.moe.all_experts_exl3 || !lw.moe.d_experts || (H % 128) != 0 ||
                                             (g.moe_intermediate_size % 128) != 0)) {
        all_moe_exl3 = false;
        break;
      }
    }
  }
  const int fast_graph_cap = (ws.mla_prefill_chunk >= 16) ? 16 : ((ws.mla_prefill_chunk >= 8) ? 8 : 4);
  const bool dev_pos_base =
      (T >= 1 && T <= fast_graph_cap && !image_embeds && !image_slot_map && g.index_kpool_always_select_tail &&
       g.kv_lora_rank == 512 && (g.qk_nope_head_dim & 3) == 0 && g.qk_rope_head_dim == 0);
  const bool dev_pos_dense = dev_pos_base && (pos0 + T <= g.index_topk);
  const bool dev_pos_sparse = dev_pos_base && (pos0 + T > g.index_topk);
  const bool use_dev_pos = dev_pos_dense || dev_pos_sparse;
#ifdef GLM5NEXT_HIP_PROFILE
  const bool can_use_graph = false;
#else
  const bool can_use_graph = (use_dev_pos && all_moe_exl3 && (!abl.Active() || abl.stock_mask == 0));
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

  detail::WriteTokensAsync(ws.d_tokens, tokens.data(), T, exec_stream);
  if (use_dev_pos) {
    int h_pos[16];
    for (int t = 0; t < T; ++t) h_pos[t] = pos0 + t;
    detail::WriteTokensAsync(ws.d_positions, h_pos, T, exec_stream);
  }

  detail::Glm5NextStepProfiler prof(exec_stream);

  const bool use_fp16_streams =
      (!crucible::NumericsExact() && g.mhc && M == 4 && (H & 3) == 0 && T >= 17 && verify_snap == nullptr);
  const bool exact_decode_pass = (verify_snap != nullptr || use_dev_pos);
  if (!use_fp16_streams && T > ws.streams_f32_rows) {
    throw std::runtime_error("glm5_next gpu: FP32 stream rows exceed workspace capacity (set CRUCIBLE_EXACT=1 before init)");
  }
  ws.pass_wait.Begin(T >= crucible::runtime::kLongPassMinRows);

  auto emit_trunk = [&](hipStream_t s) {
    if (use_fp16_streams) {
      hipLaunchKernelGGL(Glm5NextEmbedBroadcastStreamsF16Kernel, dim3(static_cast<unsigned>(T)), dim3(256), 0, s,
                         dw.embed_tokens_bf16, ws.d_tokens, img_g.embeds, img_g.slots, T, g.vocab_size, M, H,
                         reinterpret_cast<__half*>(ws.streams_a));
    } else {
      hipLaunchKernelGGL(Glm5NextEmbedBroadcastKernel, dim3(static_cast<unsigned>(T)), dim3(256), 0, s,
                         dw.embed_tokens_bf16, ws.d_tokens, img_g.embeds, img_g.slots, T, g.vocab_size, M, H,
                         ws.streams_a);
    }

    float* cur_streams = ws.streams_a;
    float* nxt_streams = ws.streams_b;
    __half* cur_streams_h = reinterpret_cast<__half*>(ws.streams_a);
    __half* nxt_streams_h = reinterpret_cast<__half*>(ws.streams_b);

    for (int l = 0; l < g.num_hidden_layers; ++l) {
      const auto& lw = dw.layers[static_cast<size_t>(l)];

      if (use_fp16_streams) {
        detail::LaunchMhcPreMixNormFastF16Streams(cur_streams_h, lw.hc_attn, lw.input_norm, T, M, H,
                                                  g.hc_sinkhorn_iters, g.hc_eps, g.rms_norm_eps, ws, s, &prof);
      } else if (g.mhc) {
        detail::LaunchMhcPreMixNormFast(cur_streams, lw.hc_attn, lw.input_norm, T, M, H, g.hc_sinkhorn_iters,
                                        g.hc_eps, g.rms_norm_eps, ws, s, exact_decode_pass, &prof);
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
        detail::RunMlaDsaSublayerGpu(g, lw.mla, st.mla[static_cast<size_t>(l)], nullptr, 0, pos0, ws.sub_norm, T,
                                     ws.sub_out, ws, s, verify_snap, static_cast<size_t>(l), use_dev_pos, st.max_ctx,
                                     &prof, dev_pos_sparse, &st);
      }

      abl.ApplyAttn(l, T, ws.sub_out, s);

      prof.Start();
      if (use_fp16_streams) {
        detail::LaunchMhcPostResUpdateFastF16Streams(cur_streams_h, ws.sub_out, ws.h_res, ws.h_post, T, H,
                                                     nxt_streams_h, s);
        std::swap(cur_streams_h, nxt_streams_h);
      } else if (g.mhc) {
        detail::LaunchMhcPostResUpdateFast(cur_streams, ws.sub_out, ws.h_res, ws.h_post, T, M, H, nxt_streams, s);
        std::swap(cur_streams, nxt_streams);
      } else {
        hipLaunchKernelGGL(Glm5NextAddInplaceKernel, dim3(static_cast<unsigned>((t_h + 255u) / 256u)), dim3(256), 0, s,
                           cur_streams, ws.sub_out, t_h);
      }
      prof.Stop(prof.mhc_post_ms);

      if (use_fp16_streams) {
        detail::LaunchMhcPreMixNormFastF16Streams(cur_streams_h, lw.hc_ffn, lw.post_attn_norm, T, M, H,
                                                  g.hc_sinkhorn_iters, g.hc_eps, g.rms_norm_eps, ws, s, &prof);
      } else if (g.mhc) {
        detail::LaunchMhcPreMixNormFast(cur_streams, lw.hc_ffn, lw.post_attn_norm, T, M, H, g.hc_sinkhorn_iters,
                                        g.hc_eps, g.rms_norm_eps, ws, s, exact_decode_pass, &prof);
      } else {
        prof.Start();
        hipLaunchKernelGGL(Glm5NextRmsNormKernel, dim3(static_cast<unsigned>(T)), dim3(256), 0, s, cur_streams,
                           lw.post_attn_norm, T, H, g.rms_norm_eps, ws.sub_norm);
        prof.Stop(prof.mhc_sink_ms);
      }

      bool wrote_streams = false;
      if (lw.mlp_kind == MlpKind::kDense) {
        prof.Start();
        const int I = g.intermediate_size;
        const size_t t_i = static_cast<size_t>(T) * static_cast<size_t>(I);
        LaunchGlm5NextLinear(lw.dense_mlp.gate, ws.sub_norm, T, I, ws.mlp_g, ws.exl3, s, exact_decode_pass);
        LaunchGlm5NextLinear(lw.dense_mlp.up, ws.sub_norm, T, I, ws.mlp_u, ws.exl3, s, exact_decode_pass);
        hipLaunchKernelGGL(Glm5NextClampedSwiGluKernel, dim3(static_cast<unsigned>((t_i + 255u) / 256u)), dim3(256), 0,
                           s, ws.mlp_g, ws.mlp_u, t_i, g.swiglu_limit, ws.mlp_mid);
        LaunchGlm5NextLinear(lw.dense_mlp.down, ws.mlp_mid, T, H, ws.sub_out, ws.exl3, s, exact_decode_pass);
        prof.Stop(prof.dense_ms);
      } else {
        const auto streams =
            (use_fp16_streams && !abl.HasMlp(l)) ? detail::MoePostF16{cur_streams_h, nxt_streams_h} : detail::MoePostF16{};
        wrote_streams =
            detail::RunMoeSublayerGpu(g, lw.moe, ws.sub_norm, T, ws.sub_out, ws, s, exact_decode_pass, &prof, streams);
      }

      if (!wrote_streams) abl.ApplyMlp(l, T, ws.sub_out, s);

      prof.Start();
      if (use_fp16_streams) {
        if (!wrote_streams) {
          detail::LaunchMhcPostResUpdateFastF16Streams(cur_streams_h, ws.sub_out, ws.h_res, ws.h_post, T, H,
                                                       nxt_streams_h, s);
        }
        std::swap(cur_streams_h, nxt_streams_h);
      } else if (g.mhc) {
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
    if (use_fp16_streams) {
      hipLaunchKernelGGL(Glm5NextMhcCollapseMeanStreamsF16Kernel, dim3(static_cast<unsigned>(T)), dim3(256), 0, s,
                         cur_streams_h, T, H, ws.mtp_trunk_h);
    } else if (g.mhc) {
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
      detail::LaunchTargetHead(dw, lm_src, logit_rows, ws, s, exact_decode_pass);
    } else {
      hipLaunchKernelGGL(Glm5NextRmsNormKernel, dim3(1), dim3(256), 0, s,
                         ws.mtp_trunk_h + static_cast<size_t>(T - 1) * static_cast<size_t>(H), dw.final_norm, 1, H,
                         g.rms_norm_eps, ws.sub_norm);
      HIP_OK(hipMemcpyAsync(st.last_hidden, ws.sub_norm, static_cast<size_t>(H) * sizeof(float),
                            hipMemcpyDeviceToDevice, s));
      detail::LaunchTargetHead(dw, ws.sub_norm, 1, ws, s, exact_decode_pass);
    }
    prof.Stop(prof.head_ms);
  };

  if (can_use_graph) {
    const bool use_splitk_graph = (!crucible::NumericsExact() && (dev_pos_sparse || (pos0 + T >= 512)));
    const int gkey_t = T | (need_all_norm ? 0x100 : 0) | (dev_pos_sparse ? 0x200 : 0) |
                       (use_splitk_graph ? 0x400 : 0) | (static_cast<int>(ws.head_screen_hint) << 11);
    const void* abl_key = abl.Active() ? static_cast<const void*>(abl.abl) : nullptr;
    hipGraphExec_t exec = ws.FindDecodeGraph(st.state_uid, &dw, verify_snap, gkey_t, last_row_only, abl_key);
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
      const hipError_t inst_err = crucible::InstantiateGraph(&exec, graph);
      (void)hipGraphDestroy(graph);
      HIP_OK(inst_err);
      ws.StoreDecodeGraph(st.state_uid, &dw, verify_snap, gkey_t, last_row_only, exec, abl_key);
    }
    HIP_OK(hipGraphLaunch(exec, exec_stream));
  } else {
    emit_trunk(exec_stream);
  }

  const int logit_rows = last_row_only ? 1 : T;
  if (out_argmax) {
    out_argmax->resize(static_cast<size_t>(logit_rows));
    hipLaunchKernelGGL(Glm5NextArgmaxRowsKernel, dim3(static_cast<unsigned>(logit_rows)), dim3(256), 0, exec_stream,
                       ws.logits, logit_rows, g.vocab_size, ws.d_argmax, nullptr);
  }
  // Sleep before pageable D2H copies or warm_mtp host syncs so ROCr does not spin-wait on the long pass.
  if (out_argmax || out_logits || (warm_mtp && !dw.mtp_layers.empty() && !st.mtp_mla.empty()))
    ws.pass_wait.Sleep(exec_stream);
  if (out_argmax) {
    HIP_OK(hipMemcpyAsync(out_argmax->data(), ws.d_argmax, out_argmax->size() * sizeof(int), hipMemcpyDeviceToHost,
                          exec_stream));
  }
  if (out_logits) {
    out_logits->resize(CheckedMulBytes(static_cast<size_t>(logit_rows), static_cast<size_t>(g.vocab_size)));
    HIP_OK(hipMemcpyAsync(out_logits->data(), ws.logits, out_logits->size() * sizeof(float), hipMemcpyDeviceToHost,
                          exec_stream));
  }

  if (warm_mtp && !dw.mtp_layers.empty() && !st.mtp_mla.empty()) {
    prof.Start();
    int warmed_rows = 0;
    if (pos0 > 0 && st.mtp_warmed_pos <= pos0 - 1) {
      detail::RunMtpWarmBatchGpu(dw, st, ws.prev_last_hidden, &tokens[0], 1, pos0 - 1, ws, exec_stream);
      st.mtp_warmed_pos = pos0;
      warmed_rows += 1;
    }
    if (T > 1) {
      const int start_t = std::max(1, st.mtp_warmed_pos - pos0 + 1);
      if (start_t < T) {
        const int n_warm = T - start_t;
        detail::RunMtpWarmBatchGpu(dw, st,
                                   ws.mtp_trunk_h + static_cast<size_t>(start_t - 1) * static_cast<size_t>(H),
                                   tokens.data() + start_t, n_warm, pos0 + start_t - 1, ws, exec_stream);
        st.mtp_warmed_pos = pos0 + T - 1;
        warmed_rows += n_warm;
      }
    }
    if (warmed_rows >= crucible::runtime::kLongPassMinRows) ws.pass_wait.Begin(true);
    prof.Stop(prof.mtp_ms);
  }

  ws.pass_wait.Sleep(exec_stream);
  HIP_OK(hipStreamSynchronize(exec_stream));
  prof.Print("Forward", T, pos0);
  st.pos += T;
}

inline std::vector<float> Glm5NextForwardTokensGpu(const Glm5NextDeviceWeights& dw, const std::vector<int>& tokens,
                                                   const std::vector<float>* image_embeds,
                                                   const std::vector<int>* image_slot_map, Glm5NextDeviceState& st,
                                                   Glm5NextDeviceWorkspace& ws, bool last_row_only = true,
                                                   bool warm_mtp = true, hipStream_t stream = nullptr,
                                                   const Glm5NextKdaRollbackBuffer* verify_snap = nullptr,
                                                   crucible::FamilyAblationPass abl = {}) {
  std::vector<float> host_logits;
  Glm5NextForwardTokensCoreGpu(dw, tokens, image_embeds, image_slot_map, st, ws, last_row_only, warm_mtp, stream,
                               verify_snap, &host_logits, nullptr, abl);
  return host_logits;
}

inline std::vector<int> Glm5NextForwardTokensArgmaxGpu(const Glm5NextDeviceWeights& dw, const std::vector<int>& tokens,
                                                       const std::vector<float>* image_embeds,
                                                       const std::vector<int>* image_slot_map, Glm5NextDeviceState& st,
                                                       Glm5NextDeviceWorkspace& ws, bool last_row_only = true,
                                                       bool warm_mtp = true, hipStream_t stream = nullptr,
                                                       const Glm5NextKdaRollbackBuffer* verify_snap = nullptr,
                                                       crucible::FamilyAblationPass abl = {}) {
  std::vector<int> host_argmax;
  Glm5NextForwardTokensCoreGpu(dw, tokens, image_embeds, image_slot_map, st, ws, last_row_only, warm_mtp, stream,
                               verify_snap, nullptr, &host_argmax, abl);
  return host_argmax;
}

// Shared batched KDA short-conv + recurrence helpers for multi-slot decode and verify passes.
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

// Batched multi-slot concurrent decode (C = 2..8 streams): shares ALL EXL3 weight reads (attention, dense MLP, MoE,
// lm_head) across active slots in a single T=B pass while updating each slot's KDA and MLA/DSA states independently!
inline void Glm5NextForwardBatchedDecodeCoreGpu(const Glm5NextDeviceWeights& dw,
                                                const std::vector<Glm5NextDeviceState*>& states,
                                                const std::vector<int>& tokens, Glm5NextDeviceWorkspace& ws,
                                                std::span<const uint8_t> warm_mask, hipStream_t stream,
                                                std::vector<float>* out_logits, std::vector<int>* out_argmax,
                                                crucible::FamilyAblationPass abl = {}) {
  const int B = static_cast<int>(tokens.size());
  if (B <= 0 || B != static_cast<int>(states.size()) ||
      (!warm_mask.empty() && static_cast<int>(warm_mask.size()) != B)) {
    throw std::invalid_argument("glm5_next batched decode: mismatched states, tokens, or warm_mask");
  }
  auto slot_warm = [&](int b) noexcept -> bool {
    return !warm_mask.empty() && warm_mask[static_cast<size_t>(b)] != 0u;
  };
  if (B == 1) {
    Glm5NextForwardTokensCoreGpu(dw, tokens, nullptr, nullptr, *states[0], ws, /*last_row_only=*/true, slot_warm(0),
                                 stream, nullptr, out_logits, out_argmax, abl);
    return;
  }
  if (B > ws.max_r || B > ws.max_logit_rows || B > ws.streams_f32_rows) {
    throw std::invalid_argument("glm5_next batched decode: batch size exceeds workspace limits");
  }
  ws.pass_wait.Begin(false);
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
  const bool exact_decode = true;

  // Save prior last_hidden ONLY for slots enabled in warm_mask (non-MTP slots never pollute MTP warm staging).
  if (!dw.mtp_layers.empty()) {
    for (int b = 0; b < B; ++b) {
      if (!slot_warm(b)) continue;
      HIP_OK(hipMemcpyAsync(ws.prev_last_hidden + static_cast<size_t>(b) * static_cast<size_t>(H),
                            states[static_cast<size_t>(b)]->last_hidden,
                            static_cast<size_t>(H) * sizeof(float), hipMemcpyDeviceToDevice, stream));
    }
  }

  detail::WriteTokensAsync(ws.d_tokens, tokens.data(), B, stream);
  hipLaunchKernelGGL(Glm5NextEmbedBroadcastKernel, dim3(static_cast<unsigned>(B)), dim3(256), 0, stream,
                     dw.embed_tokens_bf16, ws.d_tokens, nullptr, nullptr, B, g.vocab_size, M, H, ws.streams_a);

  float* cur_streams = ws.streams_a;
  float* nxt_streams = ws.streams_b;

  for (int l = 0; l < g.num_hidden_layers; ++l) {
    const auto& lw = dw.layers[static_cast<size_t>(l)];

    // Shared mHC pre-mix + input RMSNorm across all B slots (2 launches instead of 4!).
    if (g.mhc) {
      detail::LaunchMhcPreMixNormFast(cur_streams, lw.hc_attn, lw.input_norm, B, M, H, g.hc_sinkhorn_iters, g.hc_eps,
                                      g.rms_norm_eps, ws, stream, exact_decode);
    } else {
      hipLaunchKernelGGL(Glm5NextRmsNormKernel, dim3(static_cast<unsigned>(B)), dim3(256), 0, stream, cur_streams,
                         lw.input_norm, B, H, g.rms_norm_eps, ws.sub_norm);
    }

    if (lw.attn_kind == LayerKind::kLinearKda) {
      // Batched EXL3 qkv_proj + batched short conv + fused F16 f/g/b + BF16 recurrence across all B slots!
      const auto& kda = lw.kda;
      const int kw = g.KdaProjWidth(), nh = g.kda_num_heads, hd = g.kda_head_dim;
      LaunchGlm5NextLinear(kda.qkv_proj, ws.sub_norm, B, 3 * kw, ws.kda_qkv, ws.exl3, stream, exact_decode);
      Glm5NextKdaBatchSlotArgs kargs{};
      LaunchGlm5NextKdaShortConvBatched(kda, g, l, states, {}, nullptr, nullptr, ws, stream, kargs);
      LaunchGlm5NextTripleF16Lds(kda.b_proj_f16, kda.f_a_w_f16, kda.g_a_w_f16, ws.sub_norm, B, H, nh, kda.f_rank,
                                 kda.g_rank, ws.kda_beta, ws.kda_fa, ws.kda_ga, stream);
      float* d_q = ws.kda_qkv;
      float* d_k = ws.kda_qkv + static_cast<size_t>(B) * static_cast<size_t>(kw);
      float* d_v = ws.kda_qkv + 2u * static_cast<size_t>(B) * static_cast<size_t>(kw);
      hipLaunchKernelGGL(Glm5NextKdaL2NormBetaKernel, dim3(static_cast<unsigned>(B * nh)), dim3(128), 0, stream,
                         ws.kda_qkv_conv, ws.kda_beta, B, nh, hd, 1e-6f, d_q, d_k, d_v, ws.kda_beta);

      LaunchGlm5NextKdaFbGbFast(kda.f_b_w_f16, ws.kda_fa, kda.g_b_w_f16, ws.kda_ga, kda.a_log, kda.dt_bias, B,
                                kda.f_rank, kda.g_rank, nh, hd, kda.dt_bias_per_head ? 1 : 0, g.kda_gate_lower_bound,
                                ws.kda_log_decay, ws.kda_g, stream);

      LaunchGlm5NextKdaRecurrenceBatched(kda, g, l, states, {}, nullptr, nullptr, B, d_q, d_k, d_v, kargs, ws, stream);
      LaunchGlm5NextLinear(kda.o_proj, ws.kda_attn_out, B, H, ws.sub_out, ws.exl3, stream, exact_decode);
    } else {
      // Batched EXL3 q_a, q_b, kv_a, idx_wq_b, idx_wk, idx_weights, idx_compress_gate + o_proj across all B slots!
      const auto& mla = lw.mla;
      const int R = g.kv_lora_rank, Qr = g.q_lora_rank, nh = g.num_attention_heads;
      const int Dq = g.qk_nope_head_dim, Dv = g.v_head_dim, idx_h = g.index_n_heads, idx_d = g.index_head_dim;
      const int kpool = g.index_kpool;

      LaunchGlm5NextLinear(mla.q_a_proj, ws.sub_norm, B, Qr, ws.mla_q_lora, ws.exl3, stream, exact_decode);
      hipLaunchKernelGGL(Glm5NextRmsNormKernel, dim3(static_cast<unsigned>(B)), dim3(256), 0, stream, ws.mla_q_lora,
                         mla.q_a_norm, B, Qr, g.rms_norm_eps, ws.mla_q_lora);
      LaunchGlm5NextLinear(mla.q_b_proj, ws.mla_q_lora, B, g.MlaQWidth(), ws.mla_q, ws.exl3, stream, exact_decode);
      LaunchGlm5NextLinear(mla.kv_a_proj, ws.sub_norm, B, R, ws.mla_c_kv, ws.exl3, stream, exact_decode);
      hipLaunchKernelGGL(Glm5NextRmsNormKernel, dim3(static_cast<unsigned>(B)), dim3(256), 0, stream, ws.mla_c_kv,
                         mla.kv_a_norm, B, R, g.rms_norm_eps, ws.mla_c_kv);
      bool any_sparse_dec = false;
      int max_seq_dec = 0;
      for (int b = 0; b < B; ++b) {
        const int sl = states[static_cast<size_t>(b)]->pos + 1;
        if (sl > g.index_topk) any_sparse_dec = true;
        if (sl > max_seq_dec) max_seq_dec = sl;
      }
      if (any_sparse_dec) {
        LaunchGlm5NextLinear(mla.idx_wq_b, ws.mla_q_lora, B, g.IndexerQWidth(), ws.dsa_q_idx, ws.exl3, stream,
                             exact_decode);
      }
      LaunchGlm5NextTripleF16Lds(any_sparse_dec ? mla.idx_weights_proj_f16 : nullptr, mla.idx_wk_f16,
                                 mla.idx_compress_gate_f16, ws.sub_norm, B, H, any_sparse_dec ? idx_h : 0, idx_d,
                                 idx_d, ws.dsa_weights, ws.dsa_k_tmp, ws.dsa_gate_tmp, stream);
      hipLaunchKernelGGL(Glm5NextLayerNormKernel, dim3(static_cast<unsigned>(B)), dim3(256), 0, stream, ws.dsa_k_tmp,
                         mla.idx_k_norm_w, mla.idx_k_norm_b, B, idx_d, 1e-6f, ws.dsa_k_tmp);

      // Per-slot FP8 KV append + incremental kpool + batched shared-W_uk/W_uv absorbed MLA across all B concurrent slots!
      const int fast_max_dec = (ws.mla_prefill_chunk >= 16) ? 16 : ((ws.mla_prefill_chunk >= 8) ? 8 : 4);
      const bool use_fast_conc_mla = (B >= 1 && B <= fast_max_dec && R == 512 && (Dq & 3) == 0);
      Glm5NextMlaDecodeBatchArgs cargs{};
      for (int b = 0; b < B; ++b) {
        const int qpos_b = states[static_cast<size_t>(b)]->pos;
        const int seq_len = qpos_b + 1;
        auto& st_mla = states[static_cast<size_t>(b)]->mla[static_cast<size_t>(l)];

        uint8_t* flat_fp8 =
            st_mla.latent_kv_fp8 ? (st_mla.latent_kv_fp8 + static_cast<size_t>(qpos_b) * R) : nullptr;
        float* flat_sc = st_mla.latent_kv_scale ? (st_mla.latent_kv_scale + qpos_b) : nullptr;
        hipLaunchKernelGGL(Glm5NextFp8LatentQuantKernel, dim3(1), dim3(256), 0, stream,
                           ws.mla_c_kv + static_cast<size_t>(b) * R, 1, R, flat_fp8, flat_sc,
                           st_mla.latent_kv_fp8_segs, st_mla.latent_kv_scale_segs, st_mla.page_ids, qpos_b,
                           st_mla.pos_shift);
        if (g.qk_rope_head_dim > 0) {
          const bool sparse_b = (seq_len > g.index_topk);
          hipLaunchKernelGGL(Glm5NextFillDsaPositionsKernel,
                             dim3(static_cast<unsigned>((std::max(1, sparse_b ? idx_h : 1) + 255) / 256)), dim3(256),
                             0, stream, qpos_b, 1, sparse_b ? idx_h : 1, ws.d_positions,
                             sparse_b ? ws.d_qpos : nullptr);
          hipLaunchKernelGGL(Glm5NextDsaInterleavedRopeKernel, dim3(1), dim3(128), 0, stream,
                             ws.dsa_k_tmp + static_cast<size_t>(b) * idx_d, ws.d_positions, 1, idx_d,
                             g.indexer_rope_theta);
          if (sparse_b) {
            hipLaunchKernelGGL(Glm5NextDsaInterleavedRopeKernel, dim3(static_cast<unsigned>(idx_h)), dim3(128), 0,
                               stream, ws.dsa_q_idx + static_cast<size_t>(b) * static_cast<size_t>(g.IndexerQWidth()),
                               ws.d_qpos, idx_h, idx_d, g.indexer_rope_theta);
          }
        }

        const int lane_in_blk = qpos_b % kpool;
        const int blk_idx = qpos_b / kpool;
        HIP_OK(hipMemcpyAsync(st_mla.idx_tail_k + static_cast<size_t>(lane_in_blk) * idx_d,
                              ws.dsa_k_tmp + static_cast<size_t>(b) * idx_d, static_cast<size_t>(idx_d) * sizeof(float),
                              hipMemcpyDeviceToDevice, stream));
        HIP_OK(hipMemcpyAsync(st_mla.idx_tail_gate + static_cast<size_t>(lane_in_blk) * idx_d,
                              ws.dsa_gate_tmp + static_cast<size_t>(b) * idx_d,
                              static_cast<size_t>(idx_d) * sizeof(float), hipMemcpyDeviceToDevice, stream));
        uint16_t* flat_kp =
            st_mla.idx_kpool_bf16 ? (st_mla.idx_kpool_bf16 + static_cast<size_t>(blk_idx) * idx_d) : nullptr;
        hipLaunchKernelGGL(Glm5NextDsaCompressOneBlockBf16Kernel, dim3(1), dim3(128), 0, stream, st_mla.idx_tail_k,
                           st_mla.idx_tail_gate, mla.idx_compress_ape, lane_in_blk + 1, kpool, idx_d, flat_kp, nullptr,
                           st_mla.idx_kpool_bf16_segs, st_mla.page_ids, blk_idx);

        if (use_fast_conc_mla) {
          cargs.kv_fp8[b] = st_mla.latent_kv_fp8;
          cargs.kv_scale[b] = st_mla.latent_kv_scale;
          cargs.kv_fp8_segs[b] = st_mla.latent_kv_fp8_segs;
          cargs.kv_scale_segs[b] = st_mla.latent_kv_scale_segs;
          cargs.page_ids[b] = st_mla.page_ids;
          cargs.pos_shift[b] = st_mla.pos_shift;
          if (seq_len > g.index_topk) {
            int* sel_b = ws.dsa_sel_indices_batch + static_cast<size_t>(b) * ws.dsa_sel_stride;
            int* nsel_b = ws.dsa_n_sel_batch + b;
            detail::SelectDsaDecodeRow(g, st_mla, seq_len, seq_len, b, ws, sel_b, nsel_b, stream);
            cargs.sel[b] = sel_b;
            cargs.n_sel_dev[b] = nsel_b;
            cargs.fixed_n_sel[b] = 0;
          } else {
            cargs.sel[b] = nullptr;
            cargs.n_sel_dev[b] = nullptr;
            cargs.fixed_n_sel[b] = g.DsaDenseKeys(seq_len);
          }
        } else {
          detail::SelectDsaDecodeRow(g, st_mla, seq_len, seq_len, b, ws, ws.dsa_sel_indices, ws.dsa_n_sel, stream);
          hipLaunchKernelGGL(Glm5NextMlaAbsorbedDecodeF16Kernel, dim3(static_cast<unsigned>(nh)), dim3(256), 0, stream,
                             ws.mla_q + static_cast<size_t>(b) * static_cast<size_t>(g.MlaQWidth()), nullptr,
                             st_mla.latent_kv_fp8, st_mla.latent_kv_scale, mla.w_uk_f16, mla.w_uv_f16,
                             ws.dsa_sel_indices, 0, nh, Dq, Dv, R,
                             ws.mla_attn_out + static_cast<size_t>(b) * static_cast<size_t>(g.MlaVWidth()),
                             ws.dsa_n_sel, st_mla.latent_kv_fp8_segs, st_mla.latent_kv_scale_segs, st_mla.page_ids,
                             st_mla.pos_shift);
        }
      }
      if (use_fast_conc_mla) {
        const bool want_splitk_dec = !crucible::NumericsExact() && (any_sparse_dec || max_seq_dec >= 512);
        if (!want_splitk_dec ||
            !detail::LaunchMlaSplitKSparseWmma(ws.mla_q, mla.w_uk_f16, mla.w_uv_f16, cargs, B, nh, Dq, Dv, ws,
                                               ws.mla_attn_out, stream)) {
          detail::LaunchMlaFastDispatch(ws.mla_q, mla.w_uk_f16, mla.w_uv_f16, cargs, B, nh, Dq, Dv, ws.mla_q_abs,
                                        ws.mla_attn_out, stream);
        }
      }
      LaunchGlm5NextLinear(mla.o_proj, ws.mla_attn_out, B, H, ws.sub_out, ws.exl3, stream, exact_decode);
    }

    abl.ApplyAttn(l, B, ws.sub_out, stream);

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
                                      g.rms_norm_eps, ws, stream, exact_decode);
    } else {
      hipLaunchKernelGGL(Glm5NextRmsNormKernel, dim3(static_cast<unsigned>(B)), dim3(256), 0, stream, cur_streams,
                         lw.post_attn_norm, B, H, g.rms_norm_eps, ws.sub_norm);
    }

    if (lw.mlp_kind == MlpKind::kDense) {
      const int I = g.intermediate_size;
      const size_t b_i = static_cast<size_t>(B) * static_cast<size_t>(I);
      LaunchGlm5NextLinear(lw.dense_mlp.gate, ws.sub_norm, B, I, ws.mlp_g, ws.exl3, stream, exact_decode);
      LaunchGlm5NextLinear(lw.dense_mlp.up, ws.sub_norm, B, I, ws.mlp_u, ws.exl3, stream, exact_decode);
      hipLaunchKernelGGL(Glm5NextClampedSwiGluKernel, dim3(static_cast<unsigned>((b_i + 255u) / 256u)), dim3(256), 0,
                         stream, ws.mlp_g, ws.mlp_u, b_i, g.swiglu_limit, ws.mlp_mid);
      LaunchGlm5NextLinear(lw.dense_mlp.down, ws.mlp_mid, B, H, ws.sub_out, ws.exl3, stream, exact_decode);
    } else {
      detail::RunMoeSublayerGpu(g, lw.moe, ws.sub_norm, B, ws.sub_out, ws, stream, exact_decode);
    }

    abl.ApplyMlp(l, B, ws.sub_out, stream);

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
  detail::LaunchTargetHead(dw, ws.mtp_trunk_h, B, ws, stream, exact_decode);

  if (out_argmax) {
    out_argmax->resize(static_cast<size_t>(B));
    hipLaunchKernelGGL(Glm5NextArgmaxRowsKernel, dim3(static_cast<unsigned>(B)), dim3(256), 0, stream, ws.logits, B,
                       g.vocab_size, ws.d_argmax, nullptr);
    HIP_OK(hipMemcpyAsync(out_argmax->data(), ws.d_argmax, out_argmax->size() * sizeof(int), hipMemcpyDeviceToHost,
                          stream));
  }
  if (out_logits) {
    out_logits->resize(CheckedMulBytes(static_cast<size_t>(B), static_cast<size_t>(g.vocab_size)));
    HIP_OK(hipMemcpyAsync(out_logits->data(), ws.logits, out_logits->size() * sizeof(float), hipMemcpyDeviceToHost,
                          stream));
  }

  if (!dw.mtp_layers.empty()) {
    std::vector<Glm5NextMtpWarmSlot> warm_slots;
    warm_slots.reserve(static_cast<size_t>(B));
    for (int b = 0; b < B; ++b) {
      if (!slot_warm(b)) continue;
      auto& st = *states[static_cast<size_t>(b)];
      if (!st.mtp_mla.empty() && st.pos > 0 && st.mtp_warmed_pos <= st.pos - 1) {
        Glm5NextMtpWarmSlot ws_slot;
        ws_slot.state = &st;
        ws_slot.d_trunk_hidden = ws.prev_last_hidden + static_cast<size_t>(b) * static_cast<size_t>(H);
        ws_slot.tokens = {tokens[static_cast<size_t>(b)]};
        ws_slot.mtp_pos0 = st.pos - 1;
        ws_slot.set_exact_watermark = false;
        warm_slots.push_back(std::move(ws_slot));
      }
    }
    if (!warm_slots.empty()) {
      Glm5NextWarmAcceptedMtpMultiSlotGpu(dw, warm_slots, ws, stream, /*sync_stream=*/false);
    }
  }

  HIP_OK(hipStreamSynchronize(stream));
  for (int b = 0; b < B; ++b) states[static_cast<size_t>(b)]->pos += 1;
}

inline std::vector<float> Glm5NextForwardBatchedDecodeGpu(
    const Glm5NextDeviceWeights& dw, const std::vector<Glm5NextDeviceState*>& states, const std::vector<int>& tokens,
    Glm5NextDeviceWorkspace& ws, std::span<const uint8_t> warm_mask, hipStream_t stream = nullptr,
    crucible::FamilyAblationPass abl = {}) {
  std::vector<float> host_logits;
  Glm5NextForwardBatchedDecodeCoreGpu(dw, states, tokens, ws, warm_mask, stream, &host_logits, nullptr, abl);
  return host_logits;
}
inline std::vector<float> Glm5NextForwardBatchedDecodeGpu(
    const Glm5NextDeviceWeights& dw, const std::vector<Glm5NextDeviceState*>& states, const std::vector<int>& tokens,
    Glm5NextDeviceWorkspace& ws, bool warm_mtp = true, hipStream_t stream = nullptr,
    crucible::FamilyAblationPass abl = {}) {
  const std::vector<uint8_t> mask(states.size(), warm_mtp ? uint8_t(1) : uint8_t(0));
  return Glm5NextForwardBatchedDecodeGpu(dw, states, tokens, ws, std::span<const uint8_t>(mask), stream, abl);
}
inline std::vector<int> Glm5NextForwardBatchedDecodeArgmaxGpu(
    const Glm5NextDeviceWeights& dw, const std::vector<Glm5NextDeviceState*>& states, const std::vector<int>& tokens,
    Glm5NextDeviceWorkspace& ws, std::span<const uint8_t> warm_mask, hipStream_t stream = nullptr,
    crucible::FamilyAblationPass abl = {}) {
  std::vector<int> host_argmax;
  Glm5NextForwardBatchedDecodeCoreGpu(dw, states, tokens, ws, warm_mask, stream, nullptr, &host_argmax, abl);
  return host_argmax;
}
inline std::vector<int> Glm5NextForwardBatchedDecodeArgmaxGpu(
    const Glm5NextDeviceWeights& dw, const std::vector<Glm5NextDeviceState*>& states, const std::vector<int>& tokens,
    Glm5NextDeviceWorkspace& ws, bool warm_mtp = true, hipStream_t stream = nullptr,
    crucible::FamilyAblationPass abl = {}) {
  const std::vector<uint8_t> mask(states.size(), warm_mtp ? uint8_t(1) : uint8_t(0));
  return Glm5NextForwardBatchedDecodeArgmaxGpu(dw, states, tokens, ws, std::span<const uint8_t>(mask), stream, abl);
}

// Batched multi-slot concurrent speculative verify (C = 2..8 streams, each verifying 1 + k_b tokens in ONE trunk pass!):
// Shares ALL EXL3 weight reads (KDA qkv/o, MLA q_a/q_b/kv_a/o, W_uk/W_uv, Dense MLP, MoE experts, lm_head) across
// every stream's verify tokens while updating each slot's KDA + MLA/DSA state + optional zero-replay verify snapshots!
// Leaves exact post-final-norm trunk hidden states in ws.mtp_trunk_h[0..T_tot-1] for per-slot MTP warming/rollback.
inline void Glm5NextForwardBatchedVerifyCoreGpu(
    const Glm5NextDeviceWeights& dw, const std::vector<Glm5NextDeviceState*>& states,
    const std::vector<std::vector<int>>& tokens_per_slot,
    const std::vector<const Glm5NextKdaRollbackBuffer*>& verify_snaps, Glm5NextDeviceWorkspace& ws,
    hipStream_t stream, std::vector<float>* out_logits, std::vector<int>* out_argmax,
    crucible::FamilyAblationPass abl = {}) {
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
    if (!verify_snaps.empty() && verify_snaps[static_cast<size_t>(b)] &&
        tc - 1 > verify_snaps[static_cast<size_t>(b)]->max_drafts_cap) {
      throw std::invalid_argument("glm5_next batched verify: slot token count exceeds rollback max_drafts_cap");
    }
    slot_off[static_cast<size_t>(b)] = static_cast<int>(flat_toks.size());
    slot_cnt[static_cast<size_t>(b)] = tc;
    flat_toks.insert(flat_toks.end(), tokens_per_slot[static_cast<size_t>(b)].begin(),
                     tokens_per_slot[static_cast<size_t>(b)].end());
  }
  const int T_tot = static_cast<int>(flat_toks.size());
  if (T_tot > ws.max_r || T_tot > ws.max_logit_rows || T_tot > ws.streams_f32_rows) {
    throw std::invalid_argument("glm5_next batched verify: total rows exceed workspace limits");
  }
  ws.pass_wait.Begin(T_tot >= crucible::runtime::kLongPassMinRows);

  const int H = g.hidden_size;
  const int M = g.mhc ? g.hc_mult : 1;
  const size_t t_h = static_cast<size_t>(T_tot) * static_cast<size_t>(H);
  // Keep batched verify bit-exact with single-stream decode (0.000000 KL & 0 greedy mismatches) using our
  // zero-barrier L0-cached EXL3 StreamGemv<8/12/16> and deduplicated MoE kernels!
  const bool exact_decode = true;

  detail::WriteTokensAsync(ws.d_tokens, flat_toks.data(), T_tot, stream);
  hipLaunchKernelGGL(Glm5NextEmbedBroadcastKernel, dim3(static_cast<unsigned>(T_tot)), dim3(256), 0, stream,
                     dw.embed_tokens_bf16, ws.d_tokens, nullptr, nullptr, T_tot, g.vocab_size, M, H, ws.streams_a);

  float* cur_streams = ws.streams_a;
  float* nxt_streams = ws.streams_b;

  detail::Glm5NextStepProfiler prof(stream);

  for (int l = 0; l < g.num_hidden_layers; ++l) {
    const auto& lw = dw.layers[static_cast<size_t>(l)];

    if (g.mhc) {
      detail::LaunchMhcPreMixNormFast(cur_streams, lw.hc_attn, lw.input_norm, T_tot, M, H, g.hc_sinkhorn_iters,
                                      g.hc_eps, g.rms_norm_eps, ws, stream, exact_decode, &prof);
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
      LaunchGlm5NextLinear(kda.qkv_proj, ws.sub_norm, T_tot, 3 * kw, ws.kda_qkv, ws.exl3, stream, exact_decode);
      prof.Stop(prof.kda_qkv_ms);
      prof.Start();
      Glm5NextKdaBatchSlotArgs kargs{};
      LaunchGlm5NextKdaShortConvBatched(kda, g, l, states, verify_snaps, slot_off.data(), slot_cnt.data(), ws, stream,
                                        kargs);
      prof.Stop(prof.kda_conv_ms);
      prof.Start();
      LaunchGlm5NextTripleF16Lds(kda.b_proj_f16, kda.f_a_w_f16, kda.g_a_w_f16, ws.sub_norm, T_tot, H, nh, kda.f_rank,
                                 kda.g_rank, ws.kda_beta, ws.kda_fa, ws.kda_ga, stream);
      prof.Stop(prof.kda_fga_ms);
      prof.Start();
      float* d_q = ws.kda_qkv;
      float* d_k = ws.kda_qkv + static_cast<size_t>(T_tot) * static_cast<size_t>(kw);
      float* d_v = ws.kda_qkv + 2u * static_cast<size_t>(T_tot) * static_cast<size_t>(kw);
      hipLaunchKernelGGL(Glm5NextKdaL2NormBetaKernel, dim3(static_cast<unsigned>(T_tot * nh)), dim3(128), 0, stream,
                         ws.kda_qkv_conv, ws.kda_beta, T_tot, nh, hd, 1e-6f, d_q, d_k, d_v, ws.kda_beta);
      prof.Stop(prof.kda_l2_ms);
      prof.Start();
      LaunchGlm5NextKdaFbGbFast(kda.f_b_w_f16, ws.kda_fa, kda.g_b_w_f16, ws.kda_ga, kda.a_log, kda.dt_bias, T_tot,
                                kda.f_rank, kda.g_rank, nh, hd, kda.dt_bias_per_head ? 1 : 0, g.kda_gate_lower_bound,
                                ws.kda_log_decay, ws.kda_g, stream);
      prof.Stop(prof.kda_fbgb_ms);

      prof.Start();
      LaunchGlm5NextKdaRecurrenceBatched(kda, g, l, states, verify_snaps, slot_off.data(), slot_cnt.data(), T_tot, d_q,
                                         d_k, d_v, kargs, ws, stream);
      prof.Stop(prof.kda_rec_ms);
      prof.Start();
      LaunchGlm5NextLinear(kda.o_proj, ws.kda_attn_out, T_tot, H, ws.sub_out, ws.exl3, stream, exact_decode);
      prof.Stop(prof.kda_o_ms);
    } else {
      const auto& mla = lw.mla;
      const int R = g.kv_lora_rank, Qr = g.q_lora_rank, nh = g.num_attention_heads;
      const int Dq = g.qk_nope_head_dim, Dv = g.v_head_dim;
      const int idx_h = g.index_n_heads, idx_d = g.index_head_dim, kpool = g.index_kpool;

      prof.Start();
      LaunchGlm5NextLinear(mla.q_a_proj, ws.sub_norm, T_tot, Qr, ws.mla_q_lora, ws.exl3, stream, exact_decode);
      hipLaunchKernelGGL(Glm5NextRmsNormKernel, dim3(static_cast<unsigned>(T_tot)), dim3(256), 0, stream,
                         ws.mla_q_lora, mla.q_a_norm, T_tot, Qr, g.rms_norm_eps, ws.mla_q_lora);
      LaunchGlm5NextLinear(mla.q_b_proj, ws.mla_q_lora, T_tot, g.MlaQWidth(), ws.mla_q, ws.exl3, stream, exact_decode);
      LaunchGlm5NextLinear(mla.kv_a_proj, ws.sub_norm, T_tot, R, ws.mla_c_kv, ws.exl3, stream, exact_decode);
      hipLaunchKernelGGL(Glm5NextRmsNormKernel, dim3(static_cast<unsigned>(T_tot)), dim3(256), 0, stream, ws.mla_c_kv,
                         mla.kv_a_norm, T_tot, R, g.rms_norm_eps, ws.mla_c_kv);
      prof.Stop(prof.mla_proj_ms);

      bool any_sparse_ver = false;
      for (int b = 0; b < B; ++b) {
        if (states[static_cast<size_t>(b)]->pos + slot_cnt[static_cast<size_t>(b)] > g.index_topk) {
          any_sparse_ver = true;
          break;
        }
      }
      prof.Start();
      if (any_sparse_ver) {
        LaunchGlm5NextLinear(mla.idx_wq_b, ws.mla_q_lora, T_tot, g.IndexerQWidth(), ws.dsa_q_idx, ws.exl3, stream,
                             exact_decode);
      }
      LaunchGlm5NextTripleF16Lds(any_sparse_ver ? mla.idx_weights_proj_f16 : nullptr, mla.idx_wk_f16,
                                 mla.idx_compress_gate_f16, ws.sub_norm, T_tot, H, any_sparse_ver ? idx_h : 0, idx_d,
                                 idx_d, ws.dsa_weights, ws.dsa_k_tmp, ws.dsa_gate_tmp, stream);
      hipLaunchKernelGGL(Glm5NextLayerNormKernel, dim3(static_cast<unsigned>(T_tot)), dim3(256), 0, stream,
                         ws.dsa_k_tmp, mla.idx_k_norm_w, mla.idx_k_norm_b, T_tot, idx_d, 1e-6f, ws.dsa_k_tmp);
      prof.Stop(prof.mla_idx_ms);

      if (g.qk_rope_head_dim > 0) {
        for (int b = 0; b < B; ++b) {
          const int off_b = slot_off[static_cast<size_t>(b)];
          const int tc = slot_cnt[static_cast<size_t>(b)];
          const int pos0_b = states[static_cast<size_t>(b)]->pos;
          const bool sparse_b = (pos0_b + tc > g.index_topk);
          const int total_q_heads = sparse_b ? (tc * idx_h) : 0;
          hipLaunchKernelGGL(Glm5NextFillDsaPositionsKernel,
                             dim3(static_cast<unsigned>((std::max(tc, total_q_heads) + 255) / 256)), dim3(256), 0,
                             stream, pos0_b, tc, sparse_b ? idx_h : 1, ws.d_positions,
                             sparse_b ? ws.d_qpos : nullptr);
          hipLaunchKernelGGL(Glm5NextDsaInterleavedRopeKernel, dim3(static_cast<unsigned>(tc)), dim3(128), 0, stream,
                             ws.dsa_k_tmp + static_cast<size_t>(off_b) * idx_d, ws.d_positions, tc, idx_d,
                             g.indexer_rope_theta);
          if (sparse_b) {
            hipLaunchKernelGGL(Glm5NextDsaInterleavedRopeKernel, dim3(static_cast<unsigned>(total_q_heads)), dim3(128),
                               0, stream, ws.dsa_q_idx + static_cast<size_t>(off_b) * g.IndexerQWidth(), ws.d_qpos,
                               total_q_heads, idx_d, g.indexer_rope_theta);
          }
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
          uint8_t* flat_fp8 =
              st_mla.latent_kv_fp8 ? (st_mla.latent_kv_fp8 + static_cast<size_t>(pos0_b) * R) : nullptr;
          float* flat_sc = st_mla.latent_kv_scale ? (st_mla.latent_kv_scale + pos0_b) : nullptr;
          hipLaunchKernelGGL(Glm5NextFp8LatentQuantKernel, dim3(static_cast<unsigned>(tc)), dim3(256), 0, stream,
                             ws.mla_c_kv + static_cast<size_t>(off_b) * R, tc, R, flat_fp8, flat_sc,
                             st_mla.latent_kv_fp8_segs, st_mla.latent_kv_scale_segs, st_mla.page_ids, pos0_b,
                             st_mla.pos_shift);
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
            uint16_t* flat_kp =
                st_mla.idx_kpool_bf16 ? (st_mla.idx_kpool_bf16 + static_cast<size_t>(blk_idx) * idx_d) : nullptr;
            hipLaunchKernelGGL(Glm5NextDsaCompressOneBlockBf16Kernel, dim3(1), dim3(128), 0, stream, st_mla.idx_tail_k,
                               st_mla.idx_tail_gate, mla.idx_compress_ape, lane_in_blk + 1, kpool, idx_d, flat_kp,
                               nullptr, st_mla.idx_kpool_bf16_segs, st_mla.page_ids, blk_idx);
            if (vs && t < vs->max_drafts_cap && t + 1 < tc) {
              vs->CaptureVerifyMlaStep(t, static_cast<size_t>(l), st, stream);
            }
            detail::SelectDsaDecodeRow(g, st_mla, seq_len, seq_len, r, ws, ws.dsa_sel_indices, ws.dsa_n_sel, stream);
            hipLaunchKernelGGL(Glm5NextMlaAbsorbedDecodeF16Kernel, dim3(static_cast<unsigned>(nh)), dim3(256), 0,
                               stream, ws.mla_q + static_cast<size_t>(r) * g.MlaQWidth(), nullptr, st_mla.latent_kv_fp8,
                               st_mla.latent_kv_scale, mla.w_uk_f16, mla.w_uv_f16, ws.dsa_sel_indices, 0, nh, Dq, Dv, R,
                               ws.mla_attn_out + static_cast<size_t>(r) * g.MlaVWidth(), ws.dsa_n_sel,
                               st_mla.latent_kv_fp8_segs, st_mla.latent_kv_scale_segs, st_mla.page_ids,
                               st_mla.pos_shift);
          }
        }
      } else {
        // Update per-slot FP8 latent KV + fused batched DSA kpool compress & verify snapshot (1 launch vs ~80 memcpys!).
        Glm5NextDsaSnapBatchArgs sargs{};
        size_t snap_step_stride = 0u, aligned_tail_b = 0u, aligned_pool_b = 0u;
        bool can_batch_snap = (B <= Glm5NextDsaSnapBatchArgs::kMaxSnapSlots && kpool <= kDsaMaxKpool);
        if (can_batch_snap && !verify_snaps.empty()) {
          bool have_snap_layout = false;
          for (int b = 0; b < B; ++b) {
            const auto* vs = verify_snaps[static_cast<size_t>(b)];
            if (!vs) continue;
            const size_t at = Align256(vs->tail_bytes);
            const size_t ap = Align256(vs->pool_row_bytes);
            if (!have_snap_layout) {
              snap_step_stride = vs->verify_mla_step_stride;
              aligned_tail_b = at;
              aligned_pool_b = ap;
              have_snap_layout = true;
            } else if (vs->verify_mla_step_stride != snap_step_stride || at != aligned_tail_b || ap != aligned_pool_b) {
              can_batch_snap = false;
              break;
            }
          }
        }
        for (int b = 0; b < B; ++b) {
          auto& st = *states[static_cast<size_t>(b)];
          auto& st_mla = st.mla[static_cast<size_t>(l)];
          const int off_b = slot_off[static_cast<size_t>(b)];
          const int tc = slot_cnt[static_cast<size_t>(b)];
          const int pos0_b = st.pos;
          const auto* vs = verify_snaps.empty() ? nullptr : verify_snaps[static_cast<size_t>(b)];

          uint8_t* flat_fp8 =
              st_mla.latent_kv_fp8 ? (st_mla.latent_kv_fp8 + static_cast<size_t>(pos0_b) * R) : nullptr;
          float* flat_sc = st_mla.latent_kv_scale ? (st_mla.latent_kv_scale + pos0_b) : nullptr;
          hipLaunchKernelGGL(Glm5NextFp8LatentQuantKernel, dim3(static_cast<unsigned>(tc)), dim3(256), 0, stream,
                             ws.mla_c_kv + static_cast<size_t>(off_b) * R, tc, R, flat_fp8, flat_sc,
                             st_mla.latent_kv_fp8_segs, st_mla.latent_kv_scale_segs, st_mla.page_ids, pos0_b,
                             st_mla.pos_shift);
          if (can_batch_snap) {
            sargs.tail_k[b] = st_mla.idx_tail_k;
            sargs.tail_gate[b] = st_mla.idx_tail_gate;
            sargs.kpool_bf16[b] = st_mla.idx_kpool_bf16;
            sargs.kpool_segs[b] = st_mla.idx_kpool_bf16_segs;
            sargs.page_ids[b] = st_mla.page_ids;
            sargs.snap_mla_base[b] = vs ? vs->VerifyMlaBasePtr(static_cast<size_t>(l)) : nullptr;
            sargs.off[b] = off_b;
            sargs.tc[b] = tc;
            sargs.pos0[b] = pos0_b;
            sargs.max_drafts_cap[b] = vs ? vs->max_drafts_cap : 0;
            sargs.blk_shift[b] = st_mla.pos_shift;
            if (vs) {
              snap_step_stride = vs->verify_mla_step_stride;
              aligned_tail_b = Align256(vs->tail_bytes);
              aligned_pool_b = Align256(vs->pool_row_bytes);
              sargs.blocks[b] = vs->saved_mla_blocks;
            }
          } else {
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
              uint16_t* flat_kp =
                  st_mla.idx_kpool_bf16 ? (st_mla.idx_kpool_bf16 + static_cast<size_t>(blk_idx) * idx_d) : nullptr;
              hipLaunchKernelGGL(Glm5NextDsaCompressOneBlockBf16Kernel, dim3(1), dim3(128), 0, stream, st_mla.idx_tail_k,
                                 st_mla.idx_tail_gate, mla.idx_compress_ape, lane_in_blk + 1, kpool, idx_d, flat_kp,
                                 nullptr, st_mla.idx_kpool_bf16_segs, st_mla.page_ids, blk_idx);
              if (vs && t < vs->max_drafts_cap && t + 1 < tc) {
                vs->CaptureVerifyMlaStep(t, static_cast<size_t>(l), st, stream);
              }
            }
          }
        }
        if (can_batch_snap) {
          hipLaunchKernelGGL(Glm5NextDsaCompressAndSnapBatchBf16Kernel, dim3(static_cast<unsigned>(B)), dim3(128), 0,
                             stream, sargs, B, kpool, idx_d, ws.dsa_k_tmp, ws.dsa_gate_tmp, mla.idx_compress_ape,
                             snap_step_stride, aligned_tail_b, aligned_pool_b);
        }

        // Run 8-warp shared-W_uk/W_uv fast MLA decode in groups of up to 16 rows (17.1 KiB LDS -> 2+ WGs/CU, bit-exact!).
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
        const int fast_max_v = (ws.mla_prefill_chunk >= 16) ? 16 : ((ws.mla_prefill_chunk >= 8) ? 8 : 4);
        const bool can_fast_v = (R == 512 && (Dq & 3) == 0 && g.qk_rope_head_dim == 0);
        for (int r0 = 0; r0 < T_tot;) {
          const int chunk = can_fast_v ? std::min(fast_max_v, T_tot - r0) : 1;
          if (can_fast_v) {
            Glm5NextMlaDecodeBatchArgs bargs{};
            bool chunk_sparse = false;
            int chunk_max_seq = 0;
            for (int i = 0; i < chunk; ++i) {
              const int r = r0 + i;
              const int b = row_slot[static_cast<size_t>(r)];
              const int seq_len = row_qpos[static_cast<size_t>(r)] + 1;
              if (seq_len > chunk_max_seq) chunk_max_seq = seq_len;
              auto& st_mla = states[static_cast<size_t>(b)]->mla[static_cast<size_t>(l)];
              bargs.kv_fp8[i] = st_mla.latent_kv_fp8;
              bargs.kv_scale[i] = st_mla.latent_kv_scale;
              bargs.kv_fp8_segs[i] = st_mla.latent_kv_fp8_segs;
              bargs.kv_scale_segs[i] = st_mla.latent_kv_scale_segs;
              bargs.page_ids[i] = st_mla.page_ids;
              bargs.pos_shift[i] = st_mla.pos_shift;
              if (seq_len > g.index_topk) {
                chunk_sparse = true;
                int* sel_dst = ws.dsa_sel_indices_batch + static_cast<size_t>(i) * ws.dsa_sel_stride;
                detail::SelectDsaDecodeRow(g, st_mla, seq_len, seq_len, r, ws, sel_dst, ws.dsa_n_sel_batch + i, stream);
                bargs.sel[i] = sel_dst;
                bargs.n_sel_dev[i] = ws.dsa_n_sel_batch + i;
                bargs.fixed_n_sel[i] = 0;
              } else {
                bargs.sel[i] = nullptr;
                bargs.n_sel_dev[i] = nullptr;
                bargs.fixed_n_sel[i] = g.DsaDenseKeys(seq_len);
              }
            }
            const float* q_ptr = ws.mla_q + static_cast<size_t>(r0) * g.MlaQWidth();
            float* o_ptr = ws.mla_attn_out + static_cast<size_t>(r0) * g.MlaVWidth();
            const bool want_splitk_v = !crucible::NumericsExact() && (chunk_sparse || chunk_max_seq >= 512);
            if (!want_splitk_v ||
                !detail::LaunchMlaSplitKSparseWmma(q_ptr, mla.w_uk_f16, mla.w_uv_f16, bargs, chunk, nh, Dq, Dv, ws,
                                                   o_ptr, stream)) {
              detail::LaunchMlaFastDispatch(q_ptr, mla.w_uk_f16, mla.w_uv_f16, bargs, chunk, nh, Dq, Dv, ws.mla_q_abs,
                                            o_ptr, stream);
            }
          } else {
            const int b = row_slot[static_cast<size_t>(r0)];
            const int seq_len = row_qpos[static_cast<size_t>(r0)] + 1;
            auto& st_mla = states[static_cast<size_t>(b)]->mla[static_cast<size_t>(l)];
            detail::SelectDsaDecodeRow(g, st_mla, seq_len, seq_len, r0, ws, ws.dsa_sel_indices, ws.dsa_n_sel, stream);
            hipLaunchKernelGGL(Glm5NextMlaAbsorbedDecodeF16Kernel, dim3(static_cast<unsigned>(nh)), dim3(256), 0,
                               stream, ws.mla_q + static_cast<size_t>(r0) * g.MlaQWidth(), nullptr,
                               st_mla.latent_kv_fp8, st_mla.latent_kv_scale, mla.w_uk_f16, mla.w_uv_f16,
                               ws.dsa_sel_indices, 0, nh, Dq, Dv, R,
                               ws.mla_attn_out + static_cast<size_t>(r0) * g.MlaVWidth(), ws.dsa_n_sel,
                               st_mla.latent_kv_fp8_segs, st_mla.latent_kv_scale_segs, st_mla.page_ids,
                               st_mla.pos_shift);
          }
          r0 += chunk;
        }
      }
      prof.Stop(prof.mla_attn_ms);
      prof.Start();
      LaunchGlm5NextLinear(mla.o_proj, ws.mla_attn_out, T_tot, H, ws.sub_out, ws.exl3, stream, exact_decode);
      prof.Stop(prof.mla_o_ms);
    }

    abl.ApplyAttn(l, T_tot, ws.sub_out, stream);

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
                                      g.hc_eps, g.rms_norm_eps, ws, stream, exact_decode, &prof);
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
      LaunchGlm5NextLinear(lw.dense_mlp.gate, ws.sub_norm, T_tot, I, ws.mlp_g, ws.exl3, stream, exact_decode);
      LaunchGlm5NextLinear(lw.dense_mlp.up, ws.sub_norm, T_tot, I, ws.mlp_u, ws.exl3, stream, exact_decode);
      hipLaunchKernelGGL(Glm5NextClampedSwiGluKernel, dim3(static_cast<unsigned>((t_i + 255u) / 256u)), dim3(256), 0,
                         stream, ws.mlp_g, ws.mlp_u, t_i, g.swiglu_limit, ws.mlp_mid);
      LaunchGlm5NextLinear(lw.dense_mlp.down, ws.mlp_mid, T_tot, H, ws.sub_out, ws.exl3, stream, exact_decode);
      prof.Stop(prof.dense_ms);
    } else {
      detail::RunMoeSublayerGpu(g, lw.moe, ws.sub_norm, T_tot, ws.sub_out, ws, stream, exact_decode, &prof);
    }

    abl.ApplyMlp(l, T_tot, ws.sub_out, stream);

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
  detail::LaunchTargetHead(dw, ws.mtp_trunk_h, T_tot, ws, stream, exact_decode);
  prof.Stop(prof.head_ms);

  if (out_argmax) {
    out_argmax->resize(static_cast<size_t>(T_tot));
    hipLaunchKernelGGL(Glm5NextArgmaxRowsKernel, dim3(static_cast<unsigned>(T_tot)), dim3(256), 0, stream, ws.logits,
                       T_tot, g.vocab_size, ws.d_argmax, nullptr);
  }
  ws.pass_wait.Sleep(stream);
  if (out_argmax) {
    HIP_OK(hipMemcpyAsync(out_argmax->data(), ws.d_argmax, out_argmax->size() * sizeof(int), hipMemcpyDeviceToHost,
                          stream));
  }
  if (out_logits) {
    out_logits->resize(CheckedMulBytes(static_cast<size_t>(T_tot), static_cast<size_t>(g.vocab_size)));
    HIP_OK(hipMemcpyAsync(out_logits->data(), ws.logits, out_logits->size() * sizeof(float), hipMemcpyDeviceToHost,
                          stream));
  }
  HIP_OK(hipStreamSynchronize(stream));
  prof.Print("BatchedVerify", T_tot, states[0]->pos);
  for (int b = 0; b < B; ++b) states[static_cast<size_t>(b)]->pos += slot_cnt[static_cast<size_t>(b)];
}

inline std::vector<float> Glm5NextForwardBatchedVerifyGpu(
    const Glm5NextDeviceWeights& dw, const std::vector<Glm5NextDeviceState*>& states,
    const std::vector<std::vector<int>>& tokens_per_slot,
    const std::vector<const Glm5NextKdaRollbackBuffer*>& verify_snaps, Glm5NextDeviceWorkspace& ws,
    hipStream_t stream = nullptr, crucible::FamilyAblationPass abl = {}) {
  std::vector<float> host_logits;
  Glm5NextForwardBatchedVerifyCoreGpu(dw, states, tokens_per_slot, verify_snaps, ws, stream, &host_logits, nullptr, abl);
  return host_logits;
}

inline std::vector<int> Glm5NextForwardBatchedVerifyArgmaxGpu(
    const Glm5NextDeviceWeights& dw, const std::vector<Glm5NextDeviceState*>& states,
    const std::vector<std::vector<int>>& tokens_per_slot,
    const std::vector<const Glm5NextKdaRollbackBuffer*>& verify_snaps, Glm5NextDeviceWorkspace& ws,
    hipStream_t stream = nullptr, crucible::FamilyAblationPass abl = {}) {
  std::vector<int> host_argmax;
  Glm5NextForwardBatchedVerifyCoreGpu(dw, states, tokens_per_slot, verify_snaps, ws, stream, nullptr, &host_argmax, abl);
  return host_argmax;
}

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

namespace detail {
// A small synthetic top-k can run out of complete pools before the maximum draft depth.
// Stop before that step rather than dropping part of the causal suffix.
inline bool DraftStepFits(const Glm5NextGeometry& g, const Glm5NextDeviceState& st, int pos) {
  if (pos >= st.max_ctx) return false;
  return !g.index_share_for_mtp_iteration || st.last_mla_layer < 0 ||
         PlanDsaPools(pos + 1, st.pos, g.index_kpool, g.index_topk, g.index_kpool_always_select_tail).Fits();
}

// Keep greedy chains entirely on device. Sampled chains must feed the selected token to the next
// MTP step, not replace the final readback after later hidden states already used argmax.
inline void ApplyDraftSelectors(DraftSelectors selectors, size_t step, int vocab, const float* logits,
                                int* next, const float* probs, std::vector<float>& scratch, hipStream_t stream) {
  if (std::none_of(selectors.begin(), selectors.end(), [step](auto* s) { return s && s->Active(step); })) return;
  int tokens[kGlm5NextDsaScoreBatch];
  float confidence[kGlm5NextDsaScoreBatch];
  const size_t n = selectors.size();
  HIP_OK(hipMemcpyAsync(tokens, next, n * sizeof(int), hipMemcpyDeviceToHost, stream));
  HIP_OK(hipMemcpyAsync(confidence, probs, n * sizeof(float), hipMemcpyDeviceToHost, stream));
  HIP_OK(hipStreamSynchronize(stream));
  const auto copy = [&](size_t slot, std::span<float> dest) {
    HIP_OK(hipMemcpyAsync(dest.data(), logits + slot * size_t(vocab), dest.size_bytes(), hipMemcpyDeviceToHost, stream));
  };
  const auto sync = [&] { HIP_OK(hipStreamSynchronize(stream)); };
  if (SelectDraftRows(selectors, step, {tokens, n}, {confidence, n}, vocab, scratch, copy, sync))
    WriteTokensAsync(next, tokens, int(n), stream);
}
}  // namespace detail

// Greedy chains need only the final readback (or early-stop confidence checks when early_stop_floors != nullptr).
inline Glm5NextMtpDraftChainResult Glm5NextProposeMtpDraftChainWithProbsGpu(
    const Glm5NextDeviceWeights& dw, Glm5NextDeviceState& st, int anchor_token, int max_drafts,
    Glm5NextDeviceWorkspace& ws, bool compute_probs = true, hipStream_t stream = nullptr,
    DraftSelector* selector = nullptr, const float* early_stop_floors = nullptr) {
  const DraftSelectors selectors = selector ? DraftSelectors(&selector, 1) : DraftSelectors{};
  compute_probs |= selector != nullptr;
  std::vector<float> draft_logits;
  const auto& g = dw.cfg.geom;
  if (dw.mtp_layers.empty() || st.mtp_mla.empty()) {
    throw std::runtime_error("glm5_next mtp gpu: checkpoint has no MTP layer");
  }
  const int steps = std::min(std::max(1, max_drafts), Glm5NextAdaptiveDraftState::kMaxDepth);
  const int H = g.hidden_size;
  const int base_mtp_pos = std::max(0, st.pos - 1);
  Glm5NextMtpDraftChainResult res;

  int actual_steps = 0;
  for (int j = 0; j < steps; ++j) {
    if (!detail::DraftStepFits(g, st, base_mtp_pos + j)) break;
    ++actual_steps;
  }
  if (actual_steps == 0) return res;

  const bool use_early_stop = (early_stop_floors != nullptr && compute_probs && !selector && actual_steps > 1);
  if (use_early_stop) {
    res.tokens.reserve(static_cast<size_t>(actual_steps));
    res.probs.reserve(static_cast<size_t>(actual_steps));
  }
  float cum_p = 1.0f;

  detail::WriteTokensAsync(ws.d_tokens, &anchor_token, 1, stream);
  const float* cur_h = st.last_hidden;
  for (int j = 0; j < actual_steps; ++j) {
    const int mtp_pos = base_mtp_pos + j;
    const bool used_q2 =
        detail::RunMtpStepCoreGpu(dw, st, cur_h, 0, mtp_pos, /*compute_logits=*/true, ws, stream, ws.d_tokens + j);
    if (j + 1 < actual_steps) {
      HIP_OK(hipMemcpyAsync(ws.mtp_draft_h, ws.sub_norm, static_cast<size_t>(H) * sizeof(float),
                            hipMemcpyDeviceToDevice, stream));
    }
    if (used_q2) {
      hipLaunchKernelGGL(Glm5NextDraftQ2ArgmaxKernel, dim3(1), dim3(256), 0, stream, ws.logits,
                         detail::HeadQ2Chosen(ws.exl3, 1), 1, g.vocab_size, ws.d_tokens + (j + 1),
                         compute_probs ? (ws.d_argmax_prob + j) : nullptr);
    } else {
      hipLaunchKernelGGL(Glm5NextArgmaxRowsKernel, dim3(1), dim3(256), 0, stream, ws.logits, 1, g.vocab_size,
                         ws.d_tokens + (j + 1), compute_probs ? (ws.d_argmax_prob + j) : nullptr);
    }
    detail::ApplyDraftSelectors(selectors, size_t(j), g.vocab_size, ws.logits, ws.d_tokens + (j + 1),
                                ws.d_argmax_prob + j, draft_logits, stream);
    st.mtp_warmed_pos = std::max(st.mtp_warmed_pos, mtp_pos + 1);
    cur_h = ws.mtp_draft_h;

    if (use_early_stop) {
      int tok_j = -1;
      float prob_j = 0.0f;
      HIP_OK(hipMemcpyAsync(&tok_j, ws.d_tokens + (j + 1), sizeof(int), hipMemcpyDeviceToHost, stream));
      HIP_OK(hipMemcpyAsync(&prob_j, ws.d_argmax_prob + j, sizeof(float), hipMemcpyDeviceToHost, stream));
      HIP_OK(hipStreamSynchronize(stream));
      res.tokens.push_back(tok_j);
      res.probs.push_back(prob_j);
      if (j + 1 < actual_steps) {
        const float p_clamped = (std::isfinite(prob_j) && prob_j > 0.0f) ? std::min(prob_j, 1.0f) : 0.0f;
        cum_p *= p_clamped;
        if (tok_j < 0 || !std::isfinite(prob_j) || prob_j <= 0.0f || cum_p < early_stop_floors[j]) {
          break;
        }
      }
    }
  }

  if (!use_early_stop) {
    res.tokens.resize(static_cast<size_t>(actual_steps), 0);
    HIP_OK(hipMemcpyAsync(res.tokens.data(), ws.d_tokens + 1, res.tokens.size() * sizeof(int), hipMemcpyDeviceToHost,
                          stream));
    if (compute_probs) {
      res.probs.resize(static_cast<size_t>(actual_steps), 0.0f);
      HIP_OK(hipMemcpyAsync(res.probs.data(), ws.d_argmax_prob, res.probs.size() * sizeof(float), hipMemcpyDeviceToHost,
                            stream));
    }
    HIP_OK(hipStreamSynchronize(stream));
  }
  return res;
}

inline std::vector<int> Glm5NextProposeMtpDraftChainGpu(const Glm5NextDeviceWeights& dw, Glm5NextDeviceState& st,
                                                        int anchor_token, int max_drafts, Glm5NextDeviceWorkspace& ws,
                                                        hipStream_t stream = nullptr) {
  return Glm5NextProposeMtpDraftChainWithProbsGpu(dw, st, anchor_token, max_drafts, ws, /*compute_probs=*/false, stream)
      .tokens;
}

// Both greedy and sampled chains share one Layer-45 and lm_head pass per draft step.
inline Glm5NextMtpDraftBatchChainResult Glm5NextProposeMtpDraftBatchChainWithProbsGpu(
    const Glm5NextDeviceWeights& dw, const std::vector<Glm5NextDeviceState*>& states,
    const std::vector<int>& anchor_tokens, int max_drafts, Glm5NextDeviceWorkspace& ws, bool compute_probs = true,
    hipStream_t stream = nullptr, DraftSelectors selectors = {}) {
  if (!selectors.empty() && selectors.size() != states.size())
    throw std::invalid_argument("glm5next: draft selector count differs from the batch size");
  compute_probs |= !selectors.empty();
  std::vector<float> draft_logits;
  const int B = static_cast<int>(states.size());
  const auto& g = dw.cfg.geom;
  if (B <= 0 || B != static_cast<int>(anchor_tokens.size()) || dw.mtp_layers.empty() ||
      B > ws.max_r || B > ws.max_logit_rows || B > kGlm5NextDsaScoreBatch) {
    throw std::invalid_argument("glm5_next batched mtp draft: invalid inputs or exceeds workspace limits");
  }
  const int steps = std::min(std::max(1, max_drafts), Glm5NextAdaptiveDraftState::kMaxDepth);
  if ((steps + 1) * B > ws.d_tokens_cap) {
    throw std::invalid_argument("glm5_next batched mtp draft: chain token buffer exceeds workspace capacity");
  }
  if (compute_probs && steps * B > ws.d_argmax_prob_cap) {
    throw std::invalid_argument("glm5_next batched mtp draft: argmax prob buffer exceeds workspace capacity");
  }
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
  const int fast_max = (ws.mla_prefill_chunk >= 16) ? 16 : ((ws.mla_prefill_chunk >= 8) ? 8 : 4);
  const bool can_fast = (B <= fast_max && R == 512 && (Dq & 3) == 0 && g.qk_rope_head_dim == 0);
  const bool exact_decode = true;

  Glm5NextMtpDraftBatchChainResult res;
  res.tokens.resize(static_cast<size_t>(B));
  if (compute_probs) res.probs.resize(static_cast<size_t>(B));
  std::vector<int> base_pos(static_cast<size_t>(B), 0);
  for (int b = 0; b < B; ++b) {
    base_pos[static_cast<size_t>(b)] = std::max(0, states[static_cast<size_t>(b)]->pos - 1);
    HIP_OK(hipMemcpyAsync(ws.prev_last_hidden + static_cast<size_t>(b) * static_cast<size_t>(H),
                          states[static_cast<size_t>(b)]->last_hidden, static_cast<size_t>(H) * sizeof(float),
                          hipMemcpyDeviceToDevice, stream));
  }

  int actual_steps = 0;
  for (int j = 0; j < steps; ++j) {
    bool any_oob = false;
    for (int b = 0; b < B; ++b) {
      if (!detail::DraftStepFits(g, *states[b], base_pos[b] + j)) any_oob = true;
    }
    if (any_oob) break;
    ++actual_steps;
  }
  if (actual_steps == 0) return res;

  detail::WriteTokensAsync(ws.d_tokens, anchor_tokens.data(), B, stream);

  for (int j = 0; j < actual_steps; ++j) {
    const int* d_cur_tok = ws.d_tokens + j * B;
    int* d_nxt_tok = ws.d_tokens + (j + 1) * B;
    float* d_nxt_prob = compute_probs ? (ws.d_argmax_prob + j * B) : nullptr;

    hipLaunchKernelGGL(Glm5NextEmbedBroadcastKernel, dim3(static_cast<unsigned>(B)), dim3(256), 0, stream,
                       dw.embed_tokens_bf16, d_cur_tok, nullptr, nullptr, B, g.vocab_size, 1, H, ws.sub_in);
    hipLaunchKernelGGL(Glm5NextMtpConcatNormKernel, dim3(static_cast<unsigned>(B)), dim3(256), 0, stream, ws.sub_in,
                       mtp.enorm, ws.prev_last_hidden, mtp.hnorm, B, H, g.rms_norm_eps, ws.mtp_cat);
    LaunchGlm5NextLinear(mtp.eh_proj, ws.mtp_cat, B, H, ws.sub_in, ws.exl3, stream, exact_decode);
    hipLaunchKernelGGL(Glm5NextRmsNormKernel, dim3(static_cast<unsigned>(B)), dim3(256), 0, stream, ws.sub_in,
                       mtp.input_norm, B, H, g.rms_norm_eps, ws.sub_norm);

    // Batched MTP Layer-45 MLA projections across all B slots!
    LaunchGlm5NextLinear(mtp.mla.q_a_proj, ws.sub_norm, B, Qr, ws.mla_q_lora, ws.exl3, stream, exact_decode);
    hipLaunchKernelGGL(Glm5NextRmsNormKernel, dim3(static_cast<unsigned>(B)), dim3(256), 0, stream, ws.mla_q_lora,
                       mtp.mla.q_a_norm, B, Qr, g.rms_norm_eps, ws.mla_q_lora);
    LaunchGlm5NextLinear(mtp.mla.q_b_proj, ws.mla_q_lora, B, g.MlaQWidth(), ws.mla_q, ws.exl3, stream, exact_decode);
    LaunchGlm5NextLinear(mtp.mla.kv_a_proj, ws.sub_norm, B, R, ws.mla_c_kv, ws.exl3, stream, exact_decode);
    hipLaunchKernelGGL(Glm5NextRmsNormKernel, dim3(static_cast<unsigned>(B)), dim3(256), 0, stream, ws.mla_c_kv,
                       mtp.mla.kv_a_norm, B, R, g.rms_norm_eps, ws.mla_c_kv);

    const bool share_idx = (g.index_share_for_mtp_iteration && states[0]->last_mla_layer >= 0);
    bool any_sparse = false;
    int max_seq_mtp = 0;
    for (int b = 0; b < B; ++b) {
      const int sl = base_pos[static_cast<size_t>(b)] + j + 1;
      if (sl > g.index_topk) any_sparse = true;
      if (sl > max_seq_mtp) max_seq_mtp = sl;
    }
    if (any_sparse) {
      LaunchGlm5NextLinear(mtp.mla.idx_wq_b, ws.mla_q_lora, B, g.IndexerQWidth(), ws.dsa_q_idx, ws.exl3, stream,
                           exact_decode);
    }
    if (!share_idx) {
      LaunchGlm5NextTripleF16Lds(any_sparse ? mtp.mla.idx_weights_proj_f16 : nullptr, mtp.mla.idx_wk_f16,
                                 mtp.mla.idx_compress_gate_f16, ws.sub_norm, B, H, any_sparse ? idx_h : 0, idx_d,
                                 idx_d, ws.dsa_weights, ws.dsa_k_tmp, ws.dsa_gate_tmp, stream);
      hipLaunchKernelGGL(Glm5NextLayerNormKernel, dim3(static_cast<unsigned>(B)), dim3(256), 0, stream, ws.dsa_k_tmp,
                         mtp.mla.idx_k_norm_w, mtp.mla.idx_k_norm_b, B, idx_d, 1e-6f, ws.dsa_k_tmp);
    } else if (any_sparse) {
      detail::LaunchLinearF16Fast(mtp.mla.idx_weights_proj_f16, ws.sub_norm, B, idx_h, H, ws.dsa_weights, stream,
                                  exact_decode);
    }

    Glm5NextMlaDecodeBatchArgs bargs{};
    for (int b = 0; b < B; ++b) {
      auto& st = *states[static_cast<size_t>(b)];
      auto& mslot = st.mtp_mla[0];
      const int mpos = base_pos[static_cast<size_t>(b)] + j;
      uint8_t* flat_fp8 =
          mslot.latent_kv_fp8 ? (mslot.latent_kv_fp8 + static_cast<size_t>(mpos) * R) : nullptr;
      float* flat_sc = mslot.latent_kv_scale ? (mslot.latent_kv_scale + mpos) : nullptr;
      hipLaunchKernelGGL(Glm5NextFp8LatentQuantKernel, dim3(1), dim3(256), 0, stream,
                         ws.mla_c_kv + static_cast<size_t>(b) * R, 1, R, flat_fp8, flat_sc,
                         mslot.latent_kv_fp8_segs, mslot.latent_kv_scale_segs, mslot.page_ids, mpos, mslot.pos_shift);
      if (g.qk_rope_head_dim > 0 && (any_sparse || !share_idx)) {
        const bool sparse_b = (mpos + 1 > g.index_topk);
        hipLaunchKernelGGL(Glm5NextFillDsaPositionsKernel,
                           dim3(static_cast<unsigned>((std::max(1, sparse_b ? idx_h : 1) + 255) / 256)), dim3(256), 0,
                           stream, mpos, 1, sparse_b ? idx_h : 1, ws.d_positions, sparse_b ? ws.d_qpos : nullptr);
        if (!share_idx) {
          hipLaunchKernelGGL(Glm5NextDsaInterleavedRopeKernel, dim3(1), dim3(128), 0, stream,
                             ws.dsa_k_tmp + static_cast<size_t>(b) * idx_d, ws.d_positions, 1, idx_d,
                             g.indexer_rope_theta);
        }
        if (sparse_b) {
          hipLaunchKernelGGL(Glm5NextDsaInterleavedRopeKernel, dim3(static_cast<unsigned>(idx_h)), dim3(128), 0, stream,
                             ws.dsa_q_idx + static_cast<size_t>(b) * g.IndexerQWidth(), ws.d_qpos, idx_h, idx_d,
                             g.indexer_rope_theta);
        }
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
        uint16_t* flat_kp =
            mslot.idx_kpool_bf16 ? (mslot.idx_kpool_bf16 + static_cast<size_t>(blk_idx) * idx_d) : nullptr;
        hipLaunchKernelGGL(Glm5NextDsaCompressOneBlockBf16Kernel, dim3(1), dim3(128), 0, stream, mslot.idx_tail_k,
                           mslot.idx_tail_gate, mtp.mla.idx_compress_ape, lane_in_blk + 1, kpool, idx_d, flat_kp,
                           nullptr, mslot.idx_kpool_bf16_segs, mslot.page_ids, blk_idx, mslot.pos_shift);
      }
      if (can_fast) {
        const int seq_len = mpos + 1;
        bargs.kv_fp8[b] = mslot.latent_kv_fp8;
        bargs.kv_scale[b] = mslot.latent_kv_scale;
        bargs.kv_fp8_segs[b] = mslot.latent_kv_fp8_segs;
        bargs.kv_scale_segs[b] = mslot.latent_kv_scale_segs;
        bargs.page_ids[b] = mslot.page_ids;
        bargs.pos_shift[b] = mslot.pos_shift;
        if (seq_len > g.index_topk) {
          const auto& idx_s = share_idx ? st.mla[static_cast<size_t>(st.last_mla_layer)] : mslot;
          int* sel_dst = ws.dsa_sel_indices_batch + size_t(b) * ws.dsa_sel_stride;
          detail::SelectDsaDecodeRow(g, idx_s, seq_len, share_idx ? st.pos : seq_len, b, ws, sel_dst,
                                     ws.dsa_n_sel_batch + b, stream);
          bargs.sel[b] = sel_dst;
          bargs.n_sel_dev[b] = ws.dsa_n_sel_batch + b;
          bargs.fixed_n_sel[b] = 0;
        } else {
          bargs.sel[b] = nullptr;
          bargs.n_sel_dev[b] = nullptr;
          bargs.fixed_n_sel[b] = g.DsaDenseKeys(seq_len);
        }
      }
    }
    if (can_fast) {
      const bool want_splitk_mtp = !crucible::NumericsExact() && (any_sparse || max_seq_mtp >= 512);
      if (!want_splitk_mtp ||
          !detail::LaunchMlaSplitKSparseWmma(ws.mla_q, mtp.mla.w_uk_f16, mtp.mla.w_uv_f16, bargs, B, nh, Dq, Dv, ws,
                                             ws.mla_attn_out, stream)) {
        detail::LaunchMlaFastDispatch(ws.mla_q, mtp.mla.w_uk_f16, mtp.mla.w_uv_f16, bargs, B, nh, Dq, Dv, ws.mla_q_abs,
                                      ws.mla_attn_out, stream);
      }
    } else {
      for (int b = 0; b < B; ++b) {
        auto& st = *states[static_cast<size_t>(b)];
        auto& mslot = st.mtp_mla[0];
        const int seq_len = base_pos[static_cast<size_t>(b)] + j + 1;
        const auto& idx_s = share_idx ? st.mla[static_cast<size_t>(st.last_mla_layer)] : mslot;
        detail::SelectDsaDecodeRow(g, idx_s, seq_len, share_idx ? st.pos : seq_len, b, ws, ws.dsa_sel_indices,
                                   ws.dsa_n_sel, stream);
        hipLaunchKernelGGL(Glm5NextMlaAbsorbedDecodeF16Kernel, dim3(static_cast<unsigned>(nh)), dim3(256), 0, stream,
                           ws.mla_q + static_cast<size_t>(b) * g.MlaQWidth(), nullptr, mslot.latent_kv_fp8,
                           mslot.latent_kv_scale, mtp.mla.w_uk_f16, mtp.mla.w_uv_f16, ws.dsa_sel_indices, 0, nh, Dq, Dv,
                           R, ws.mla_attn_out + static_cast<size_t>(b) * g.MlaVWidth(), ws.dsa_n_sel,
                           mslot.latent_kv_fp8_segs, mslot.latent_kv_scale_segs, mslot.page_ids, mslot.pos_shift);
      }
    }
    LaunchGlm5NextLinear(mtp.mla.o_proj, ws.mla_attn_out, B, H, ws.sub_out, ws.exl3, stream, exact_decode);

    const size_t b_h = static_cast<size_t>(B) * static_cast<size_t>(H);
    hipLaunchKernelGGL(Glm5NextAddInplaceKernel, dim3(static_cast<unsigned>((b_h + 255u) / 256u)), dim3(256), 0, stream,
                       ws.sub_in, ws.sub_out, b_h);
    hipLaunchKernelGGL(Glm5NextRmsNormKernel, dim3(static_cast<unsigned>(B)), dim3(256), 0, stream, ws.sub_in,
                       mtp.post_attn_norm, B, H, g.rms_norm_eps, ws.sub_norm);
    detail::RunMoeSublayerGpu(g, mtp.moe, ws.sub_norm, B, ws.sub_out, ws, stream, exact_decode);
    hipLaunchKernelGGL(Glm5NextAddInplaceKernel, dim3(static_cast<unsigned>((b_h + 255u) / 256u)), dim3(256), 0, stream,
                       ws.sub_in, ws.sub_out, b_h);
    hipLaunchKernelGGL(Glm5NextRmsNormKernel, dim3(static_cast<unsigned>(B)), dim3(256), 0, stream, ws.sub_in,
                       mtp.shared_head_norm, B, H, g.rms_norm_eps, ws.prev_last_hidden);
    const bool used_q2 =
        detail::LaunchGlm5NextDraftHeadQ2(dw, ws.prev_last_hidden, B, g.vocab_size, ws.logits, ws.exl3, stream);
    if (!used_q2) {
      LaunchGlm5NextLinear(dw.lm_head, ws.prev_last_hidden, B, g.vocab_size, ws.logits, ws.exl3, stream, exact_decode);
      hipLaunchKernelGGL(Glm5NextArgmaxRowsKernel, dim3(static_cast<unsigned>(B)), dim3(256), 0, stream, ws.logits, B,
                         g.vocab_size, d_nxt_tok, d_nxt_prob);
    } else {
      hipLaunchKernelGGL(Glm5NextDraftQ2ArgmaxKernel, dim3(static_cast<unsigned>(B)), dim3(256), 0, stream, ws.logits,
                         detail::HeadQ2Chosen(ws.exl3, B), B, g.vocab_size, d_nxt_tok, d_nxt_prob);
    }
    detail::ApplyDraftSelectors(selectors, size_t(j), g.vocab_size, ws.logits, d_nxt_tok, d_nxt_prob,
                                draft_logits, stream);

    for (int b = 0; b < B; ++b) {
      const int mpos = base_pos[static_cast<size_t>(b)] + j;
      states[static_cast<size_t>(b)]->mtp_warmed_pos = std::max(states[static_cast<size_t>(b)]->mtp_warmed_pos, mpos + 1);
    }
  }

  std::vector<int> flat_toks(static_cast<size_t>(actual_steps * B), 0);
  HIP_OK(hipMemcpyAsync(flat_toks.data(), ws.d_tokens + B, flat_toks.size() * sizeof(int), hipMemcpyDeviceToHost,
                        stream));
  std::vector<float> flat_probs;
  if (compute_probs) {
    flat_probs.resize(static_cast<size_t>(actual_steps * B), 0.0f);
    HIP_OK(hipMemcpyAsync(flat_probs.data(), ws.d_argmax_prob, flat_probs.size() * sizeof(float), hipMemcpyDeviceToHost,
                          stream));
  }
  HIP_OK(hipStreamSynchronize(stream));
  for (int b = 0; b < B; ++b) {
    res.tokens[static_cast<size_t>(b)].reserve(static_cast<size_t>(actual_steps));
    if (compute_probs) res.probs[static_cast<size_t>(b)].reserve(static_cast<size_t>(actual_steps));
    for (int j = 0; j < actual_steps; ++j) {
      res.tokens[static_cast<size_t>(b)].push_back(flat_toks[static_cast<size_t>(j * B + b)]);
      if (compute_probs) res.probs[static_cast<size_t>(b)].push_back(flat_probs[static_cast<size_t>(j * B + b)]);
    }
  }
  return res;
}

inline void InitGlm5NextDraftHeadQ2Gpu(Glm5NextDeviceWeights& dw, size_t host_free, hipStream_t stream) {
  const auto& lm = dw.lm_head;
  if (dw.draft_head_q2_vocab || !lm.IsExl3() || lm.k != 6 || lm.bias || !lm.suh || !lm.svh) return;
  const size_t bytes = Glm5NextHeadQ2Bytes(lm.in_dim, lm.out_dim, NumericsExact());
  if (!bytes) return;
  size_t free_b = 0, total = 0;
  HIP_OK(hipMemGetInfo(&free_b, &total));
  if (!Glm5NextHeadFits(free_b, host_free, bytes)) return;
  // UMA availability can change between the check and the allocation. Only OOM is a safe fallback.
  Glm5NextDeviceArena table;
  const auto status = hipMalloc(&table.base, bytes);
  if (status == hipErrorOutOfMemory) {
    const auto pending = hipGetLastError();
    if (pending != hipErrorOutOfMemory) HIP_OK(pending);
    return;
  }
  HIP_OK(status);
  table.capacity = bytes;
  const size_t groups = static_cast<size_t>(lm.out_dim) * (lm.in_dim / kHeadScreenGroupSize);
  auto* words = reinterpret_cast<uint4*>(table.AllocBytes(groups * sizeof(uint4)));
  auto* scales = reinterpret_cast<__half*>(table.AllocBytes(groups * sizeof(__half)));
  hipLaunchKernelGGL(Glm5NextBuildDraftHeadQ2Kernel, dim3(lm.out_dim / 128), dim3(256), 0, stream,
                     lm.tiles, lm.svh, lm.out_dim, words, scales, dw.FrontQ2());
  HIP_OK(hipGetLastError());
  HIP_OK(hipStreamSynchronize(stream));
  dw.arena_draft_q2 = std::move(table);
  dw.draft_head_q2_words = words;
  dw.draft_head_q2_scales = scales;
  dw.draft_head_q2_vocab = lm.out_dim;
  std::fprintf(stderr, "glm5next Q2 head: %d tokens, %.2f MB, target screen %s\n", lm.out_dim,
               static_cast<double>(bytes) / 1e6, dw.FrontQ2() ? "on" : "off");
}

// Zero-trunk-replay RestoreVerifyStep for k in 1..15 (0-ULP bit-exact!):
// - step_idx == 0: single-launch copy of KDA S_after_0 + conv_after_0 + MLA[0] + last_hidden.
// - step_idx >= 1: single-launch copy of MLA[step_idx] + last_hidden, followed by fused GPU KDA conv + BF16 state
//   replay from S_after_0 across steps 1..step_idx (eliminating 14x KDA state snapshot writes during verify!).
inline void Glm5NextRestoreVerifyStepGpu(const Glm5NextKdaRollbackBuffer& rb, int step_idx, Glm5NextDeviceState& st,
                                         const float* trunk_h_at_step, hipStream_t stream = nullptr) {
  if (step_idx < 0 || step_idx >= rb.max_drafts_cap) {
    throw std::invalid_argument("glm5_next rollback: verify step_idx out of range");
  }
  Glm5NextRestoreVerifyArgs args{};
  args.n_ops = 0;
  auto push_op = [&](void* dst, size_t src_abs_off, size_t nbytes) -> bool {
    if (nbytes == 0u) return true;
    if (!dst || (reinterpret_cast<uintptr_t>(dst) & 15u) != 0u || (src_abs_off & 15u) != 0u ||
        args.n_ops >= Glm5NextRestoreVerifyArgs::kMaxOps || src_abs_off > UINT32_MAX || nbytes > UINT32_MAX) {
      return false;
    }
    args.ops[args.n_ops++] = {reinterpret_cast<uint8_t*>(dst), static_cast<uint32_t>(src_abs_off),
                              static_cast<uint32_t>(nbytes)};
    return true;
  };
  bool fits = (rb.base != nullptr) && ((reinterpret_cast<uintptr_t>(rb.base) & 15u) == 0u);
  if (trunk_h_at_step && rb.hidden_bytes > 0u) {
    fits &= (st.last_hidden != nullptr) && ((reinterpret_cast<uintptr_t>(trunk_h_at_step) & 15u) == 0u) &&
            ((reinterpret_cast<uintptr_t>(st.last_hidden) & 15u) == 0u);
  }
  if (step_idx == 0) {
    size_t koff = rb.verify_snap_offset;
    for (size_t l : rb.kda_layers) {
      if (rb.conv_bytes > 0u) fits &= push_op(st.kda[l].conv_state, koff, rb.conv_bytes);
      koff += Align256(rb.conv_bytes);
      fits &= push_op(st.kda[l].recurrent_state_bf16, koff, rb.state_bytes);
      koff += Align256(rb.state_bytes);
    }
  }
  size_t moff = rb.verify_mla_offset + static_cast<size_t>(step_idx) * rb.verify_mla_step_stride;
  for (size_t l : rb.mla_layers) {
    rb.VisitMlaRegions(st, l, moff, [&](void* dst, size_t offset, size_t bytes) {
      fits &= push_op(dst, offset, bytes);
    });
    moff += rb.per_mla_bytes;
  }

  if (step_idx == 0 && (!fits || !rb.base)) {
    rb.RestoreVerifyStep(0, st, trunk_h_at_step, stream);
    return;
  }
  if (!rb.base) {
    throw std::logic_error("glm5_next restore: rollback buffer is unallocated");
  }

  if (fits) {
    hipLaunchKernelGGL(Glm5NextRestoreVerifyKernel, dim3(160), dim3(256), 0, stream, rb.base, args, trunk_h_at_step,
                       st.last_hidden, static_cast<uint32_t>(trunk_h_at_step ? rb.hidden_bytes : 0u));
  } else {
    rb.RestoreVerifyMla(step_idx, st, stream);
    if (trunk_h_at_step && rb.hidden_bytes > 0u) {
      HIP_OK(hipMemcpyAsync(st.last_hidden, trunk_h_at_step, rb.hidden_bytes, hipMemcpyDeviceToDevice, stream));
    }
  }

  if (step_idx >= 1 && !rb.kda_layers.empty()) {
    const auto& g = st.cfg.geom;
    const int kw = g.KdaProjWidth();
    const int nh = g.kda_num_heads;
    const int hd = g.kda_head_dim;
    const int channels = 3 * kw;
    const int conv_hist = std::max(0, g.kda_short_conv_kernel - 1);
    const size_t rq_stride_f = rb.kda_raw_qkv_stride / sizeof(float);
    const size_t n_kda = rb.kda_layers.size();
    for (size_t c0 = 0; c0 < n_kda; c0 += static_cast<size_t>(kGlm5NextMaxKdaReplayLayers)) {
      const int chunk_n = static_cast<int>(std::min<size_t>(kGlm5NextMaxKdaReplayLayers, n_kda - c0));
      Glm5NextKdaReplayArgs rargs{};
      rargs.n_layers = chunk_n;
      for (int i = 0; i < chunk_n; ++i) {
        const size_t l = rb.kda_layers[c0 + static_cast<size_t>(i)];
        rargs.dst_conv[i] = st.kda[l].conv_state;
        rargs.dst_state[i] = st.kda[l].recurrent_state_bf16;
        rargs.src_conv0[i] = rb.VerifyKdaConvPtr(0, l);
        rargs.src_state0[i] = rb.VerifyKdaStatePtr(0, l);
        rargs.raw_qkv_base[i] = rb.VerifyKdaRawQkvBasePtr(l);
        rargs.replay_base[i] = rb.VerifyKdaReplayBasePtr(l);
      }
      if (rb.conv_bytes > 0u && conv_hist > 0) {
        hipLaunchKernelGGL(Glm5NextRestoreKdaConvReplayKernel,
                           dim3(static_cast<unsigned>((channels + 255) / 256), static_cast<unsigned>(chunk_n)),
                           dim3(256), 0, stream, rargs, step_idx, channels, conv_hist, rq_stride_f);
      }
      if (hd == 128) {
        hipLaunchKernelGGL(Glm5NextRestoreKdaStateReplaySplitHalfKernel,
                           dim3(static_cast<unsigned>(2 * nh), static_cast<unsigned>(chunk_n)), dim3(64), 0, stream,
                           rargs, step_idx, nh, rb.kda_replay_step_stride, rb.kda_vec_stride);
      } else {
        hipLaunchKernelGGL(Glm5NextRestoreKdaStateReplayGeneralKernel,
                           dim3(static_cast<unsigned>(nh), static_cast<unsigned>(chunk_n)), dim3(128), 0, stream, rargs,
                           step_idx, nh, hd, rb.kda_replay_step_stride, rb.kda_vec_stride);
      }
    }
  }
  st.pos = rb.saved_pos + step_idx + 1;
  HIP_OK(hipGetLastError());
}

inline std::vector<std::vector<int>> Glm5NextProposeMtpDraftBatchChainGpu(
    const Glm5NextDeviceWeights& dw, const std::vector<Glm5NextDeviceState*>& states,
    const std::vector<int>& anchor_tokens, int max_drafts, Glm5NextDeviceWorkspace& ws,
    hipStream_t stream = nullptr) {
  return Glm5NextProposeMtpDraftBatchChainWithProbsGpu(dw, states, anchor_tokens, max_drafts, ws,
                                                       /*compute_probs=*/false, stream)
      .tokens;
}

inline void Glm5NextCopyKvPageRowsGpu(const Glm5NextUnifiedKvSlab& slab, int32_t dst_pid, int dst_slot,
                                      int32_t src_pid, int src_slot, int row_count, bool include_mtp,
                                      hipStream_t stream = nullptr) {
  const int layers = slab.num_mla + (include_mtp ? slab.num_mtp : 0);
  if (layers <= 0 || row_count <= 0 || !slab.dev_tables) return;
  const auto& g = slab.cfg.geom;
  hipLaunchKernelGGL(Glm5NextCopyKvPageRowsKernel, dim3(static_cast<unsigned>(layers)), dim3(256), 0, stream,
                     slab.dev_tables, slab.num_mla, slab.num_mtp, slab.has_mtp_kpool, g.kv_lora_rank,
                     g.index_head_dim, g.index_kpool, dst_pid, dst_slot, src_pid, src_slot, row_count, include_mtp);
  HIP_OK(hipGetLastError());
}

inline void Glm5NextSerializeKvPageGpu(const Glm5NextUnifiedKvSlab& slab, int32_t gpu_pid, uint8_t* flat_dev_buf,
                                       bool load_from_flat, hipStream_t stream = nullptr) {
  const int layers = slab.num_mla + slab.num_mtp;
  if (layers <= 0 || !flat_dev_buf || !slab.dev_tables) return;
  const auto& g = slab.cfg.geom;
  hipLaunchKernelGGL(Glm5NextSerializeKvPageKernel, dim3(static_cast<unsigned>(layers)), dim3(256), 0, stream,
                     slab.dev_tables, slab.num_mla, slab.num_mtp, slab.has_mtp_kpool, g.kv_lora_rank,
                     g.index_head_dim, g.index_kpool, gpu_pid, flat_dev_buf, load_from_flat);
  HIP_OK(hipGetLastError());
}

}  // namespace crucible::glm5next
#endif  // GLM5NEXT_SPLITK_SCRATCH_ONLY
