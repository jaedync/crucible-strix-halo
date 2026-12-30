// Wave32 gfx1151 HIP kernels for GLM-5.3-Flash NoPE MLA + FP8 E4M3FN latent KV + DSA pooled Lightning Indexer.
// Engineered for SCRATCH=0: all latent accumulators and reductions live in LDS.
#pragma once

#include "kv_pool_layout.h"
#include "scratch_plan.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace crucible::glm5next {

inline constexpr int kMlaMaxLoraRank = 512;
inline constexpr int kMlaMaxHeadDim = 256;
inline constexpr int kDsaMaxKpool = 16;
inline constexpr int kDsaMaxSelectedBlocks = 512;  // 512 * kpool=4 => index_topk up to 2048

// Zero-udiv dynamic paged segment row resolvers (64-token pages, 1024-entry bitshift segment stride).
__device__ __forceinline__ const uint16_t* Glm5NextResolveKpool(
    const uint16_t* flat, uint16_t* const* segs, const int32_t* page_ids, int blk, int kpool, int dim,
    int blk_shift = 0) {
  if (!page_ids) return flat + static_cast<size_t>(blk) * static_cast<size_t>(dim);
  // Zero-udiv bitshift path for power-of-2 kpool (kpool=4 => shift=2, blocks_per_page=16 => bpp_shift=4).
  const uint32_t kp_shift = static_cast<uint32_t>(__ffs(kpool) - 1);
  const uint32_t bpp_shift = kGlm5NextKvPageShift - kp_shift;
  const uint32_t bpp_mask = (1u << bpp_shift) - 1u;
  const uint32_t b = static_cast<uint32_t>(blk + blk_shift);
  const uint32_t pid = static_cast<uint32_t>(page_ids[b >> bpp_shift]);
  const uint32_t seg = pid >> kGlm5NextKvSegShift;
  const uint32_t loc = pid & kGlm5NextKvSegMask;
  const size_t seg_blk = (static_cast<size_t>(loc) << bpp_shift) | static_cast<size_t>(b & bpp_mask);
  return segs[seg] + seg_blk * static_cast<size_t>(dim);
}

__device__ __forceinline__ uint16_t* Glm5NextResolveKpoolMut(
    uint16_t* flat, uint16_t* const* segs, const int32_t* page_ids, int blk, int kpool, int dim,
    int blk_shift = 0) {
  if (!page_ids) return flat + static_cast<size_t>(blk) * static_cast<size_t>(dim);
  const uint32_t kp_shift = static_cast<uint32_t>(__ffs(kpool) - 1);
  const uint32_t bpp_shift = kGlm5NextKvPageShift - kp_shift;
  const uint32_t bpp_mask = (1u << bpp_shift) - 1u;
  const uint32_t b = static_cast<uint32_t>(blk + blk_shift);
  const uint32_t pid = static_cast<uint32_t>(page_ids[b >> bpp_shift]);
  const uint32_t seg = pid >> kGlm5NextKvSegShift;
  const uint32_t loc = pid & kGlm5NextKvSegMask;
  const size_t seg_blk = (static_cast<size_t>(loc) << bpp_shift) | static_cast<size_t>(b & bpp_mask);
  return segs[seg] + seg_blk * static_cast<size_t>(dim);
}

__device__ __forceinline__ float MlaWarpReduceSumF(float v) {
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_xor(v, offset, 32);
  }
  return v;
}

__device__ __forceinline__ double MlaWarpReduceSumD(double v) {
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_xor(v, offset, 32);
  }
  return v;
}

__device__ __forceinline__ float MlaWarpReduceMaxF(float v) {
  for (int offset = 16; offset > 0; offset >>= 1) {
    const float o = __shfl_xor(v, offset, 32);
    if (o > v) v = o;
  }
  return v;
}

// Exact IEEE-style FP8 E4M3FN decode matching cpu_ref.h::E4m3FnToF32.
__device__ __forceinline__ float DevE4m3FnToF32(uint8_t b) {
  const float sign = (b & 0x80u) ? -1.0f : 1.0f;
  const int exp = (b >> 3) & 0x0Fu;
  const int mant = b & 0x07u;
  if (exp == 0) return sign * ldexpf(static_cast<float>(mant), -9);
  if (exp == 15 && mant == 7) return nanf("");
  return sign * ldexpf(1.0f + static_cast<float>(mant) * 0.125f, exp - 7);
}

// Exact IEEE-style FP8 E4M3FN RNE encode matching cpu_ref.h::F32ToE4m3Fn.
__device__ __forceinline__ uint8_t DevF32ToE4m3Fn(float x) {
  if (isnan(x)) return 0x7Fu;
  const uint8_t sign = (signbit(x) ? 0x80u : 0x00u);
  float ax = fabsf(x);
  if (ax > 448.0f) ax = 448.0f;
  if (ax == 0.0f) return sign;
  const float min_normal = ldexpf(1.0f, -6);
  if (ax < min_normal) {
    const float scaled = ax * 512.0f;
    int q = static_cast<int>(nearbyintf(scaled));
    if (q < 0) q = 0;
    if (q >= 8) return static_cast<uint8_t>(sign | 0x08u);
    return static_cast<uint8_t>(sign | static_cast<uint8_t>(q));
  }
  int exp = 0;
  float m = frexpf(ax, &exp);
  m *= 2.0f;
  exp -= 1;
  const float frac = (m - 1.0f) * 8.0f;
  int qm = static_cast<int>(nearbyintf(frac));
  if (qm >= 8) {
    qm = 0;
    ++exp;
    if (exp > 8) return static_cast<uint8_t>(sign | 0x7Eu);
  }
  const int biased = exp + 7;
  if (biased >= 15 && qm >= 7) return static_cast<uint8_t>(sign | 0x7Eu);
  if (biased <= 0) return static_cast<uint8_t>(sign | 0x08u);
  return static_cast<uint8_t>(sign | (static_cast<uint8_t>(biased) << 3) | static_cast<uint8_t>(qm));
}

// Quantizes [T, rank] FP32 latent KV vectors to FP8 E4M3FN codes + per-token FP32 scale.
// Grid: T blocks, Block: 256 threads.
__global__ void __launch_bounds__(256) Glm5NextFp8LatentQuantKernel(
    const float* __restrict__ c_kv_txr, int T, int rank,
    uint8_t* __restrict__ out_codes_txr, float* __restrict__ out_scales_t,
    uint8_t* const* __restrict__ fp8_segs = nullptr, float* const* __restrict__ sc_segs = nullptr,
    const int32_t* __restrict__ page_ids = nullptr, int pos0 = 0, int pos_shift = 0) {
  const int t = static_cast<int>(blockIdx.x);
  if (t >= T || rank <= 0) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const float* row = c_kv_txr + static_cast<size_t>(t) * static_cast<size_t>(rank);

  __shared__ float s_max[8];
  float amax = 0.0f;
  for (int i = tid; i < rank; i += 256) {
    const float a = fabsf(row[i]);
    if (a > amax) amax = a;
  }
  amax = MlaWarpReduceMaxF(amax);
  if (lane == 0) s_max[warp] = amax;
  __syncthreads();
  const int tok = page_ids ? (pos0 + t) : t;
  const auto kv_row = Glm5NextResolveKvRow(out_codes_txr, out_scales_t, fp8_segs, sc_segs, page_ids, pos_shift, tok, rank);
  if (tid == 0) {
    float m = 0.0f;
    for (int w = 0; w < 8; ++w) {
      if (s_max[w] > m) m = s_max[w];
    }
    const float sc = fmaxf(m / 448.0f, 1e-12f);
    s_max[0] = sc;
    *kv_row.scale = sc;
  }
  __syncthreads();
  const float inv = 1.0f / s_max[0];
  uint8_t* dst = kv_row.fp8;
  for (int i = tid; i < rank; i += 256) {
    dst[i] = DevF32ToE4m3Fn(row[i] * inv);
  }
}

// Device-position FP8 E4M3FN latent KV quantizer (reads pos = d_pos[t] for hipGraph decode/verify capture!).
// Grid: T blocks, Block: 256 threads. SCRATCH=0.
__global__ void __launch_bounds__(256) Glm5NextFp8LatentQuantAtPosKernel(
    const float* __restrict__ c_kv_txr, const int* __restrict__ d_pos, int T, int rank,
    uint8_t* __restrict__ base_codes, float* __restrict__ base_scales,
    uint8_t* const* __restrict__ fp8_segs = nullptr, float* const* __restrict__ sc_segs = nullptr,
    const int32_t* __restrict__ page_ids = nullptr, int pos_shift = 0) {
  const int t = static_cast<int>(blockIdx.x);
  if (t >= T || rank <= 0) return;
  const int pos = d_pos[t];
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const float* row = c_kv_txr + static_cast<size_t>(t) * static_cast<size_t>(rank);

  __shared__ float s_max[8];
  float amax = 0.0f;
  for (int i = tid; i < rank; i += 256) {
    const float a = fabsf(row[i]);
    if (a > amax) amax = a;
  }
  amax = MlaWarpReduceMaxF(amax);
  if (lane == 0) s_max[warp] = amax;
  __syncthreads();
  const auto kv_row = Glm5NextResolveKvRow(base_codes, base_scales, fp8_segs, sc_segs, page_ids, pos_shift, pos, rank);
  if (tid == 0) {
    float m = 0.0f;
    for (int w = 0; w < 8; ++w) {
      if (s_max[w] > m) m = s_max[w];
    }
    const float sc = fmaxf(m / 448.0f, 1e-12f);
    s_max[0] = sc;
    *kv_row.scale = sc;
  }
  __syncthreads();
  const float inv = 1.0f / s_max[0];
  uint8_t* dst = kv_row.fp8;
  for (int i = tid; i < rank; i += 256) {
    dst[i] = DevF32ToE4m3Fn(row[i] * inv);
  }
}

// Sets dense causal sequence lengths n_sel[t] = d_pos[t] + 1 on device (enables hipGraph decode/verify capture!).
// Grid: 1 block, Block: 32 threads. SCRATCH=0.
__global__ void __launch_bounds__(32) Glm5NextSetSeqLenFromPosKernel(
    const int* __restrict__ d_pos, int T, int* __restrict__ out_n_sel) {
  const int t = static_cast<int>(threadIdx.x);
  if (t < T) out_n_sel[t] = d_pos[t] + 1;
}

// Dequantizes [T, rank] FP8 E4M3FN latent KV cache back to FP32.
// Grid: T blocks, Block: 256 threads.
__global__ void __launch_bounds__(256) Glm5NextFp8LatentDequantKernel(
    const uint8_t* __restrict__ codes_txr, const float* __restrict__ scales_t,
    int T, int rank, float* __restrict__ out_c_kv_txr) {
  const int t = static_cast<int>(blockIdx.x);
  if (t >= T || rank <= 0) return;
  const float sc = scales_t[t];
  const uint8_t* src = codes_txr + static_cast<size_t>(t) * static_cast<size_t>(rank);
  float* dst = out_c_kv_txr + static_cast<size_t>(t) * static_cast<size_t>(rank);
  for (int i = static_cast<int>(threadIdx.x); i < rank; i += 256) {
    dst[i] = DevE4m3FnToF32(src[i]) * sc;
  }
}

// Absorbed NoPE MLA decode kernel (FP32 W_uk/W_uv, float ALU + coalesced 1-warp-per-dv Step 3, SCRATCH=0):
//   q_abs[r] = sum_d q[h, d] * W_uk[h, d, r]
//   o_lat[r] = sum_{s in sel} softmax_s(dot(q_abs, c_kv[sel[s]]) / sqrt(qk_dim)) * c_kv[sel[s], r]
//   out[h, dv] = sum_r o_lat[r] * W_uv[h, dv, r]
// Grid: n_heads blocks, Block: 256 threads.
__global__ void __launch_bounds__(256) Glm5NextMlaAbsorbedDecodeKernel(
    const float* __restrict__ q_hxd, const float* __restrict__ c_kv_f32,
    const uint8_t* __restrict__ c_kv_fp8, const float* __restrict__ c_kv_scales,
    const float* __restrict__ w_uk_hxDxR, const float* __restrict__ w_uv_hxVxR,
    const int* __restrict__ selected_indices, int n_sel_scalar,
    int n_heads, int qk_dim, int v_dim, int kv_lora_rank,
    float* __restrict__ out_hxv, const int* __restrict__ d_n_sel = nullptr,
    uint8_t* const* __restrict__ fp8_segs = nullptr, float* const* __restrict__ sc_segs = nullptr,
    const int32_t* __restrict__ page_ids = nullptr, int pos_shift = 0) {
  const int h = static_cast<int>(blockIdx.x);
  const int n_sel = d_n_sel ? *d_n_sel : n_sel_scalar;
  if (h >= n_heads || n_sel <= 0 || qk_dim <= 0 || qk_dim > kMlaMaxHeadDim || v_dim <= 0 ||
      kv_lora_rank <= 0 || kv_lora_rank > kMlaMaxLoraRank) {
    return;
  }

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const float scale = rsqrtf(static_cast<float>(qk_dim));

  __shared__ float s_q[kMlaMaxHeadDim];
  __shared__ float s_olat[kMlaMaxLoraRank];
  __shared__ float s_red[8];
  __shared__ float s_m_prev;
  __shared__ float s_l_prev;
  __shared__ float s_alpha;
  __shared__ float s_prob;

  const float* qh = q_hxd + static_cast<size_t>(h) * static_cast<size_t>(qk_dim);
  const float* wuk = w_uk_hxDxR + static_cast<size_t>(h) * static_cast<size_t>(qk_dim) * static_cast<size_t>(kv_lora_rank);
  const float* wuv = w_uv_hxVxR + static_cast<size_t>(h) * static_cast<size_t>(v_dim) * static_cast<size_t>(kv_lora_rank);

  if (tid < qk_dim) s_q[tid] = qh[tid];
  if (tid == 0) {
    s_m_prev = -1e30f;
    s_l_prev = 0.0f;
  }
  __syncthreads();

  // 1. Absorb W_uk into query (2 elements/thread in registers for kv_lora_rank <= 512).
  const bool has0 = (tid < kv_lora_rank);
  const bool has1 = ((tid + 256) < kv_lora_rank);
  float qa0 = 0.0f, qa1 = 0.0f;
  if (has0) {
    for (int d = 0; d < qk_dim; ++d) {
      const size_t row = static_cast<size_t>(d) * static_cast<size_t>(kv_lora_rank);
      const float qv = s_q[d];
      qa0 = fmaf(qv, wuk[row + tid], qa0);
      if (has1) qa1 = fmaf(qv, wuk[row + tid + 256], qa1);
    }
  }

  // 2. Online numerically stable softmax over selected latent KV indices (register-resident olat, single FP8 load/s!).
  float ol0 = 0.0f, ol1 = 0.0f;
  for (int s = 0; s < n_sel; ++s) {
    const int tok = selected_indices[s];
    const size_t base = static_cast<size_t>(tok) * static_cast<size_t>(kv_lora_rank);
    const auto kv_row = c_kv_f32 ? Glm5NextKvRow<const uint8_t, const float>{}
                                 : Glm5NextResolveKvRow(c_kv_fp8, c_kv_scales, fp8_segs, sc_segs,
                                                       page_ids, pos_shift, tok, kv_lora_rank);
    const float sc = c_kv_f32 ? 1.0f : *kv_row.scale;
    const uint8_t* row_fp8 = kv_row.fp8;
    float cv0 = 0.0f, cv1 = 0.0f;
    float dot = 0.0f;
    if (has0) {
      cv0 = c_kv_f32 ? c_kv_f32[base + tid] : (DevE4m3FnToF32(row_fp8[tid]) * sc);
      dot = fmaf(qa0, cv0, dot);
    }
    if (has1) {
      cv1 = c_kv_f32 ? c_kv_f32[base + tid + 256] : (DevE4m3FnToF32(row_fp8[tid + 256]) * sc);
      dot = fmaf(qa1, cv1, dot);
    }
    dot = MlaWarpReduceSumF(dot);
    if (lane == 0) s_red[warp] = dot;
    __syncthreads();

    if (tid == 0) {
      float sum = 0.0f;
      for (int w = 0; w < 8; ++w) sum += s_red[w];
      const float score = sum * scale;
      const float m_new = fmaxf(score, s_m_prev);
      const float alpha = (s_l_prev > 0.0f) ? expf(s_m_prev - m_new) : 0.0f;
      const float p = expf(score - m_new);
      s_alpha = alpha;
      s_prob = p;
      s_m_prev = m_new;
      s_l_prev = fmaf(s_l_prev, alpha, p);
    }
    __syncthreads();

    const float alpha = s_alpha;
    const float p = s_prob;
    if (has0) ol0 = fmaf(p, cv0, ol0 * alpha);
    if (has1) ol1 = fmaf(p, cv1, ol1 * alpha);
  }

  const float inv_l = 1.0f / s_l_prev;
  if (has0) s_olat[tid] = ol0 * inv_l;
  if (has1) s_olat[tid + 256] = ol1 * inv_l;
  __syncthreads();

  // 3. Coalesced 1-warp-per-dv projection through W_uv: out[h, dv] = sum_r o_lat[r] * wuv[dv, r].
  float* oh = out_hxv + static_cast<size_t>(h) * static_cast<size_t>(v_dim);
  for (int dv = warp; dv < v_dim; dv += 8) {
    const float* row = wuv + static_cast<size_t>(dv) * static_cast<size_t>(kv_lora_rank);
    float acc = 0.0f;
    for (int r = lane; r < kv_lora_rank; r += 32) {
      acc = fmaf(s_olat[r], row[r], acc);
    }
    acc = MlaWarpReduceSumF(acc);
    if (lane == 0) oh[dv] = acc;
  }
}

// Per-token / per-slot metadata passed by value to Glm5NextMlaAbsorbedDecodeFastKernel / FastBatchKernel (zero hipMalloc/hipMemcpy!).
inline constexpr int kGlm5NextMlaFastMaxBatch = 16;

struct Glm5NextMlaDecodeBatchArgs {
  const uint8_t* kv_fp8[kGlm5NextMlaFastMaxBatch];
  const float* kv_scale[kGlm5NextMlaFastMaxBatch];
  const int* sel[kGlm5NextMlaFastMaxBatch];        // nullptr => contiguous causal [0..fixed_n_sel[b]-1]
  const int* n_sel_dev[kGlm5NextMlaFastMaxBatch];  // optional device count pointer; if null uses fixed_n_sel[b]
  int fixed_n_sel[kGlm5NextMlaFastMaxBatch];
  // Optional dynamic paged segment tables (nullptr page_ids => contiguous flat kv_fp8/kv_scale).
  uint8_t* const* kv_fp8_segs[kGlm5NextMlaFastMaxBatch];
  float* const* kv_scale_segs[kGlm5NextMlaFastMaxBatch];
  const int32_t* page_ids[kGlm5NextMlaFastMaxBatch];
  int pos_shift[kGlm5NextMlaFastMaxBatch];
};

// High-bandwidth 8-warp Wave32 zero-barrier FP8 MLA absorbed decode kernel for B in {1, 2, 3, 4} tokens/slots.
// - Reads F16 W_uk (16.8 MB) and W_uv (16.8 MB) ONCE across all B tokens (4x less DRAM on MTP3 verify & CONC_4!).
// - Replaces branchy ldexpf FP8 decode with a 256-entry 1 KiB LDS LUT (100% bit-exact with DevE4m3FnToF32!).
// - Replaces 1,024..4,096 per-token __syncthreads() barriers with 8-warp Wave32 register online softmax + 1 merge barrier!
// - Reads each 512B FP8 KV row with a single coalesced 128-bit uint4 load per lane!
// - Uses identical 8-warp reduction order for B=1..16 so AR, MTP1, MTP3, and CONC_4 stay 100% bit-exact!
// Requires kv_lora_rank == 512 and (qk_dim % 4) == 0. Grid: n_heads blocks, Block: 256 threads. SCRATCH=0.
template <int B>
__global__ void __launch_bounds__(256) Glm5NextMlaAbsorbedDecodeFastKernel(
    const float* __restrict__ q_bxnhxd, const __half* __restrict__ w_uk_hxDxR,
    const __half* __restrict__ w_uv_hxVxR, Glm5NextMlaDecodeBatchArgs args,
    int n_heads, int qk_dim, int v_dim, float* __restrict__ out_bxnhxv) {
  static_assert(B >= 1 && B <= 4);
  constexpr int R = 512;
  const int h = static_cast<int>(blockIdx.x);
  if (h >= n_heads || qk_dim <= 0 || qk_dim > kMlaMaxHeadDim || v_dim <= 0) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const float scale = rsqrtf(static_cast<float>(qk_dim));

  // Total LDS = 16 KiB (shared union) + B * 2 KiB + 1 KiB FP8 LUT (<= 25.1 KiB for B=4 -> 2 WGs/CU!).
  alignas(16) __shared__ union {
    float q[B * kMlaMaxHeadDim];
    float wol[8 * R];
  } s_tmp;
  alignas(16) __shared__ float s_buf[B * R];  // holds s_qa[b] after Step 1, overwritten in-place by s_olat[b] in Step 2!
  __shared__ float s_fp8_lut[256];
  __shared__ float s_wm[8];
  __shared__ float s_wl[8];

  const __half* wuk = w_uk_hxDxR + static_cast<size_t>(h) * static_cast<size_t>(qk_dim) * static_cast<size_t>(R);
  const __half* wuv = w_uv_hxVxR + static_cast<size_t>(h) * static_cast<size_t>(v_dim) * static_cast<size_t>(R);
  const size_t q_row_stride = static_cast<size_t>(n_heads) * static_cast<size_t>(qk_dim);
  const size_t o_row_stride = static_cast<size_t>(n_heads) * static_cast<size_t>(v_dim);

  // Populate 256-entry E4M3FN LUT in parallel (1 entry/thread, bit-exact with DevE4m3FnToF32).
  s_fp8_lut[tid] = DevE4m3FnToF32(static_cast<uint8_t>(tid));

  // Load all B query vectors for head h into s_tmp.q.
#pragma unroll
  for (int b = 0; b < B; ++b) {
    if (tid < qk_dim) {
      s_tmp.q[b * kMlaMaxHeadDim + tid] =
          q_bxnhxd[static_cast<size_t>(b) * q_row_stride + static_cast<size_t>(h) * static_cast<size_t>(qk_dim) + tid];
    }
  }
  __syncthreads();

  // 1. Coalesced __half2 W_uk absorb across all B tokens simultaneously (reads W_uk ONCE!).
  float qa0[B], qa1[B];
#pragma unroll
  for (int b = 0; b < B; ++b) qa0[b] = qa1[b] = 0.0f;
  const uint32_t* wuk2 = reinterpret_cast<const uint32_t*>(wuk);
  for (int d = 0; d < qk_dim; ++d) {
    const uint32_t rw = wuk2[static_cast<size_t>(d) * 256u + static_cast<size_t>(tid)];
    const float2 wf = __half22float2(*reinterpret_cast<const __half2*>(&rw));
#pragma unroll
    for (int b = 0; b < B; ++b) {
      const float qv = s_tmp.q[b * kMlaMaxHeadDim + d];
      qa0[b] = fmaf(qv, wf.x, qa0[b]);
      qa1[b] = fmaf(qv, wf.y, qa1[b]);
    }
  }
#pragma unroll
  for (int b = 0; b < B; ++b) {
    s_buf[b * R + 2 * tid] = qa0[b];
    s_buf[b * R + 2 * tid + 1] = qa1[b];
  }
  __syncthreads();

  // 2. 8-warp Wave32 zero-barrier online FP8 softmax (1 uint4 load/lane = 512B KV row, 1 KiB LDS LUT, 1 merge barrier/tok!).
#pragma unroll
  for (int b = 0; b < B; ++b) {
    const int n_sel = args.n_sel_dev[b] ? *args.n_sel_dev[b] : args.fixed_n_sel[b];
    const uint8_t* kv_fp8 = args.kv_fp8[b];
    const float* kv_sc = args.kv_scale[b];
    uint8_t* const* kv_fp8_segs = args.kv_fp8_segs[b];
    float* const* kv_sc_segs = args.kv_scale_segs[b];
    const int32_t* page_ids = args.page_ids[b];
    const int pos_shift = args.pos_shift[b];
    const int* sel = args.sel[b];
    const int base_r = lane * 16;

    float qa_r[16];
    float ol_r[16];
    const float4* q4 = reinterpret_cast<const float4*>(s_buf + b * R + base_r);
    const float4 qv0 = q4[0], qv1 = q4[1], qv2 = q4[2], qv3 = q4[3];
    qa_r[0] = qv0.x;  qa_r[1] = qv0.y;  qa_r[2] = qv0.z;  qa_r[3] = qv0.w;
    qa_r[4] = qv1.x;  qa_r[5] = qv1.y;  qa_r[6] = qv1.z;  qa_r[7] = qv1.w;
    qa_r[8] = qv2.x;  qa_r[9] = qv2.y;  qa_r[10] = qv2.z; qa_r[11] = qv2.w;
    qa_r[12] = qv3.x; qa_r[13] = qv3.y; qa_r[14] = qv3.z; qa_r[15] = qv3.w;
#pragma unroll
    for (int u = 0; u < 16; ++u) ol_r[u] = 0.0f;

    float m_w = -1e30f;
    float l_w = 0.0f;

    for (int s = warp; s < n_sel; s += 8) {
      const int tok = sel ? sel[s] : s;
      const auto kv_row = Glm5NextResolveKvRow(kv_fp8, kv_sc, kv_fp8_segs, kv_sc_segs, page_ids, pos_shift, tok, R);
      const float sc = *kv_row.scale;
      const uint4 packed = reinterpret_cast<const uint4*>(kv_row.fp8)[lane];
      const uint32_t w0 = packed.x, w1 = packed.y, w2 = packed.z, w3 = packed.w;
      float cv[16];
      cv[0] = s_fp8_lut[w0 & 0xFFu] * sc;
      cv[1] = s_fp8_lut[(w0 >> 8) & 0xFFu] * sc;
      cv[2] = s_fp8_lut[(w0 >> 16) & 0xFFu] * sc;
      cv[3] = s_fp8_lut[(w0 >> 24) & 0xFFu] * sc;
      cv[4] = s_fp8_lut[w1 & 0xFFu] * sc;
      cv[5] = s_fp8_lut[(w1 >> 8) & 0xFFu] * sc;
      cv[6] = s_fp8_lut[(w1 >> 16) & 0xFFu] * sc;
      cv[7] = s_fp8_lut[(w1 >> 24) & 0xFFu] * sc;
      cv[8] = s_fp8_lut[w2 & 0xFFu] * sc;
      cv[9] = s_fp8_lut[(w2 >> 8) & 0xFFu] * sc;
      cv[10] = s_fp8_lut[(w2 >> 16) & 0xFFu] * sc;
      cv[11] = s_fp8_lut[(w2 >> 24) & 0xFFu] * sc;
      cv[12] = s_fp8_lut[w3 & 0xFFu] * sc;
      cv[13] = s_fp8_lut[(w3 >> 8) & 0xFFu] * sc;
      cv[14] = s_fp8_lut[(w3 >> 16) & 0xFFu] * sc;
      cv[15] = s_fp8_lut[(w3 >> 24) & 0xFFu] * sc;

      float dot = 0.0f;
#pragma unroll
      for (int u = 0; u < 16; ++u) dot = fmaf(qa_r[u], cv[u], dot);
      dot = MlaWarpReduceSumF(dot) * scale;
      const float score = __shfl(dot, 0, 32);

      const float m_new = fmaxf(score, m_w);
      const float alpha = (l_w > 0.0f) ? expf(m_w - m_new) : 0.0f;
      const float p = expf(score - m_new);
      m_w = m_new;
      l_w = fmaf(l_w, alpha, p);
#pragma unroll
      for (int u = 0; u < 16; ++u) ol_r[u] = fmaf(p, cv[u], ol_r[u] * alpha);
    }

    if (lane == 0) {
      s_wm[warp] = m_w;
      s_wl[warp] = l_w;
    }
    float4* dst_w = reinterpret_cast<float4*>(s_tmp.wol + warp * R + base_r);
    dst_w[0] = make_float4(ol_r[0], ol_r[1], ol_r[2], ol_r[3]);
    dst_w[1] = make_float4(ol_r[4], ol_r[5], ol_r[6], ol_r[7]);
    dst_w[2] = make_float4(ol_r[8], ol_r[9], ol_r[10], ol_r[11]);
    dst_w[3] = make_float4(ol_r[12], ol_r[13], ol_r[14], ol_r[15]);
    __syncthreads();

    // Merge all 8 warps' online softmax accumulators in parallel across all 256 threads (2 cols/thread).
    float m_tot = -1e30f;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      if (s_wl[w] > 0.0f && s_wm[w] > m_tot) m_tot = s_wm[w];
    }
    float l_tot = 0.0f;
    float o0 = 0.0f, o1 = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      if (s_wl[w] > 0.0f) {
        const float sc_w = expf(s_wm[w] - m_tot);
        l_tot = fmaf(s_wl[w], sc_w, l_tot);
        o0 = fmaf(sc_w, s_tmp.wol[w * R + tid], o0);
        o1 = fmaf(sc_w, s_tmp.wol[w * R + tid + 256], o1);
      }
    }
    const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    s_buf[b * R + tid] = o0 * inv_l;
    s_buf[b * R + tid + 256] = o1 * inv_l;
    __syncthreads();
  }

  // 3. Coalesced 1-warp-per-dv F16 W_uv unabsorb across all B tokens simultaneously (reads W_uv ONCE!).
  constexpr int kN4 = R / 4;
  for (int dv = warp; dv < v_dim; dv += 8) {
    const uint2* r4 = reinterpret_cast<const uint2*>(wuv + static_cast<size_t>(dv) * static_cast<size_t>(R));
    float acc[B];
#pragma unroll
    for (int b = 0; b < B; ++b) acc[b] = 0.0f;
    for (int k = lane; k < kN4; k += 32) {
      const uint2 rw = r4[k];
      const float2 w01 = __half22float2(*reinterpret_cast<const __half2*>(&rw.x));
      const float2 w23 = __half22float2(*reinterpret_cast<const __half2*>(&rw.y));
#pragma unroll
      for (int b = 0; b < B; ++b) {
        const float4 ov = reinterpret_cast<const float4*>(s_buf + b * R)[k];
        acc[b] = fmaf(ov.x, w01.x, acc[b]);
        acc[b] = fmaf(ov.y, w01.y, acc[b]);
        acc[b] = fmaf(ov.z, w23.x, acc[b]);
        acc[b] = fmaf(ov.w, w23.y, acc[b]);
      }
    }
#pragma unroll
    for (int b = 0; b < B; ++b) {
      acc[b] = MlaWarpReduceSumF(acc[b]);
      if (lane == 0) {
        out_bxnhxv[static_cast<size_t>(b) * o_row_stride + static_cast<size_t>(h) * static_cast<size_t>(v_dim) + dv] =
            acc[b];
      }
    }
  }
}

// High-bandwidth 8-warp Wave32 FP8 MLA absorbed decode kernel for B_act in 5..16 (B_CAP in {8, 16}):
// - Reads F16 W_uk (16.8 MB) and W_uv (16.8 MB) ONCE across ALL B_act tokens (eliminates 1.11 GB redundant DRAM at T=16!).
// - Stages per-head qa[B_act, 512] and olat[B_act, 512] in L2-resident scratch_h (ws.mla_q_abs, 2 MiB total) so static
//   LDS stays 17.1 KiB -> 2+ WGs/CU across all 64 heads in ONE wave!
// - Uses 256-entry 1 KiB FP8 LDS LUT + identical 8-warp reduction order -> 100% BIT-EXACT vs B=1!
// Requires kv_lora_rank == 512, (qk_dim % 4) == 0, 1 <= B_act <= B_CAP, scratch_buf >= n_heads * B_CAP * 512 floats.
// Grid: n_heads blocks, Block: 256 threads. SCRATCH=0.
template <int B_CAP>
__global__ void __launch_bounds__(256) Glm5NextMlaAbsorbedDecodeFastBatchKernel(
    const float* __restrict__ q_bxnhxd, const __half* __restrict__ w_uk_hxDxR,
    const __half* __restrict__ w_uv_hxVxR, Glm5NextMlaDecodeBatchArgs args,
    int B_act, int n_heads, int qk_dim, int v_dim,
    float* __restrict__ scratch_buf, float* __restrict__ out_bxnhxv) {
  static_assert(B_CAP == 8 || B_CAP == 16);
  constexpr int R = 512;
  const int h = static_cast<int>(blockIdx.x);
  if (h >= n_heads || B_act <= 0 || B_act > B_CAP || qk_dim <= 0 || qk_dim > kMlaMaxHeadDim || v_dim <= 0) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const float scale = rsqrtf(static_cast<float>(qk_dim));

  // Total LDS = 16 KiB (shared union) + 1 KiB FP8 LUT + 64 B = 17.1 KiB -> 2+ WGs/CU!
  alignas(16) __shared__ union {
    float q[B_CAP * kMlaMaxHeadDim];
    float wol[8 * R];
  } s_tmp;
  __shared__ float s_fp8_lut[256];
  __shared__ float s_wm[8];
  __shared__ float s_wl[8];

  const __half* wuk = w_uk_hxDxR + static_cast<size_t>(h) * static_cast<size_t>(qk_dim) * static_cast<size_t>(R);
  const __half* wuv = w_uv_hxVxR + static_cast<size_t>(h) * static_cast<size_t>(v_dim) * static_cast<size_t>(R);
  float* scratch_h = scratch_buf + static_cast<size_t>(h) * static_cast<size_t>(B_CAP) * static_cast<size_t>(R);
  const size_t q_row_stride = static_cast<size_t>(n_heads) * static_cast<size_t>(qk_dim);
  const size_t o_row_stride = static_cast<size_t>(n_heads) * static_cast<size_t>(v_dim);

  s_fp8_lut[tid] = DevE4m3FnToF32(static_cast<uint8_t>(tid));
#pragma unroll
  for (int b = 0; b < B_CAP; ++b) {
    if (tid < qk_dim) {
      s_tmp.q[b * kMlaMaxHeadDim + tid] =
          (b < B_act) ? q_bxnhxd[static_cast<size_t>(b) * q_row_stride + static_cast<size_t>(h) * static_cast<size_t>(qk_dim) + tid]
                      : 0.0f;
    }
  }
  __syncthreads();

  // 1. Coalesced __half2 W_uk absorb across all B_act tokens simultaneously (reads W_uk ONCE!).
  float qa0[B_CAP], qa1[B_CAP];
#pragma unroll
  for (int b = 0; b < B_CAP; ++b) qa0[b] = qa1[b] = 0.0f;
  const uint32_t* wuk2 = reinterpret_cast<const uint32_t*>(wuk);
  for (int d = 0; d < qk_dim; ++d) {
    const uint32_t rw = wuk2[static_cast<size_t>(d) * 256u + static_cast<size_t>(tid)];
    const float2 wf = __half22float2(*reinterpret_cast<const __half2*>(&rw));
#pragma unroll
    for (int b = 0; b < B_CAP; ++b) {
      const float qv = s_tmp.q[b * kMlaMaxHeadDim + d];
      qa0[b] = fmaf(qv, wf.x, qa0[b]);
      qa1[b] = fmaf(qv, wf.y, qa1[b]);
    }
  }
#pragma unroll
  for (int b = 0; b < B_CAP; ++b) {
    if (b < B_act) {
      scratch_h[b * R + 2 * tid] = qa0[b];
      scratch_h[b * R + 2 * tid + 1] = qa1[b];
    }
  }
  __threadfence_block();
  __syncthreads();

  // 2. 8-warp Wave32 zero-barrier online FP8 softmax over L2-resident scratch_h (1 KiB FP8 LDS LUT).
  for (int b = 0; b < B_act; ++b) {
    const int n_sel = args.n_sel_dev[b] ? *args.n_sel_dev[b] : args.fixed_n_sel[b];
    const uint8_t* kv_fp8 = args.kv_fp8[b];
    const float* kv_sc = args.kv_scale[b];
    uint8_t* const* kv_fp8_segs = args.kv_fp8_segs[b];
    float* const* kv_sc_segs = args.kv_scale_segs[b];
    const int32_t* page_ids = args.page_ids[b];
    const int pos_shift = args.pos_shift[b];
    const int* sel = args.sel[b];
    const int base_r = lane * 16;

    float qa_r[16];
    float ol_r[16];
    const float4* q4 = reinterpret_cast<const float4*>(scratch_h + b * R + base_r);
    const float4 qv0 = q4[0], qv1 = q4[1], qv2 = q4[2], qv3 = q4[3];
    qa_r[0] = qv0.x;  qa_r[1] = qv0.y;  qa_r[2] = qv0.z;  qa_r[3] = qv0.w;
    qa_r[4] = qv1.x;  qa_r[5] = qv1.y;  qa_r[6] = qv1.z;  qa_r[7] = qv1.w;
    qa_r[8] = qv2.x;  qa_r[9] = qv2.y;  qa_r[10] = qv2.z; qa_r[11] = qv2.w;
    qa_r[12] = qv3.x; qa_r[13] = qv3.y; qa_r[14] = qv3.z; qa_r[15] = qv3.w;
#pragma unroll
    for (int u = 0; u < 16; ++u) ol_r[u] = 0.0f;

    float m_w = -1e30f;
    float l_w = 0.0f;

    for (int s = warp; s < n_sel; s += 8) {
      const int tok = sel ? sel[s] : s;
      const auto kv_row = Glm5NextResolveKvRow(kv_fp8, kv_sc, kv_fp8_segs, kv_sc_segs, page_ids, pos_shift, tok, R);
      const float sc = *kv_row.scale;
      const uint4 packed = reinterpret_cast<const uint4*>(kv_row.fp8)[lane];
      const uint32_t w0 = packed.x, w1 = packed.y, w2 = packed.z, w3 = packed.w;
      float cv[16];
      cv[0] = s_fp8_lut[w0 & 0xFFu] * sc;
      cv[1] = s_fp8_lut[(w0 >> 8) & 0xFFu] * sc;
      cv[2] = s_fp8_lut[(w0 >> 16) & 0xFFu] * sc;
      cv[3] = s_fp8_lut[(w0 >> 24) & 0xFFu] * sc;
      cv[4] = s_fp8_lut[w1 & 0xFFu] * sc;
      cv[5] = s_fp8_lut[(w1 >> 8) & 0xFFu] * sc;
      cv[6] = s_fp8_lut[(w1 >> 16) & 0xFFu] * sc;
      cv[7] = s_fp8_lut[(w1 >> 24) & 0xFFu] * sc;
      cv[8] = s_fp8_lut[w2 & 0xFFu] * sc;
      cv[9] = s_fp8_lut[(w2 >> 8) & 0xFFu] * sc;
      cv[10] = s_fp8_lut[(w2 >> 16) & 0xFFu] * sc;
      cv[11] = s_fp8_lut[(w2 >> 24) & 0xFFu] * sc;
      cv[12] = s_fp8_lut[w3 & 0xFFu] * sc;
      cv[13] = s_fp8_lut[(w3 >> 8) & 0xFFu] * sc;
      cv[14] = s_fp8_lut[(w3 >> 16) & 0xFFu] * sc;
      cv[15] = s_fp8_lut[(w3 >> 24) & 0xFFu] * sc;

      float dot = 0.0f;
#pragma unroll
      for (int u = 0; u < 16; ++u) dot = fmaf(qa_r[u], cv[u], dot);
      dot = MlaWarpReduceSumF(dot) * scale;
      const float score = __shfl(dot, 0, 32);

      const float m_new = fmaxf(score, m_w);
      const float alpha = (l_w > 0.0f) ? expf(m_w - m_new) : 0.0f;
      const float p = expf(score - m_new);
      m_w = m_new;
      l_w = fmaf(l_w, alpha, p);
#pragma unroll
      for (int u = 0; u < 16; ++u) ol_r[u] = fmaf(p, cv[u], ol_r[u] * alpha);
    }

    if (lane == 0) {
      s_wm[warp] = m_w;
      s_wl[warp] = l_w;
    }
    float4* dst_w = reinterpret_cast<float4*>(s_tmp.wol + warp * R + base_r);
    dst_w[0] = make_float4(ol_r[0], ol_r[1], ol_r[2], ol_r[3]);
    dst_w[1] = make_float4(ol_r[4], ol_r[5], ol_r[6], ol_r[7]);
    dst_w[2] = make_float4(ol_r[8], ol_r[9], ol_r[10], ol_r[11]);
    dst_w[3] = make_float4(ol_r[12], ol_r[13], ol_r[14], ol_r[15]);
    __syncthreads();

    float m_tot = -1e30f;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      if (s_wl[w] > 0.0f && s_wm[w] > m_tot) m_tot = s_wm[w];
    }
    float l_tot = 0.0f;
    float o0 = 0.0f, o1 = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      if (s_wl[w] > 0.0f) {
        const float sc_w = expf(s_wm[w] - m_tot);
        l_tot = fmaf(s_wl[w], sc_w, l_tot);
        o0 = fmaf(sc_w, s_tmp.wol[w * R + tid], o0);
        o1 = fmaf(sc_w, s_tmp.wol[w * R + tid + 256], o1);
      }
    }
    const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    scratch_h[b * R + tid] = o0 * inv_l;
    scratch_h[b * R + tid + 256] = o1 * inv_l;
    __syncthreads();
  }
  __threadfence_block();
  __syncthreads();

  // 3. Coalesced 1-warp-per-dv F16 W_uv unabsorb across all B_act tokens simultaneously (reads W_uv ONCE!).
  constexpr int kN4 = R / 4;
  for (int dv = warp; dv < v_dim; dv += 8) {
    const uint2* r4 = reinterpret_cast<const uint2*>(wuv + static_cast<size_t>(dv) * static_cast<size_t>(R));
    float acc[B_CAP];
#pragma unroll
    for (int b = 0; b < B_CAP; ++b) acc[b] = 0.0f;
    for (int k = lane; k < kN4; k += 32) {
      const uint2 rw = r4[k];
      const float2 w01 = __half22float2(*reinterpret_cast<const __half2*>(&rw.x));
      const float2 w23 = __half22float2(*reinterpret_cast<const __half2*>(&rw.y));
#pragma unroll
      for (int b = 0; b < B_CAP; ++b) {
        const int br = (b < B_act) ? b : 0;
        const float4 ov = reinterpret_cast<const float4*>(scratch_h + br * R)[k];
        acc[b] = fmaf(ov.x, w01.x, acc[b]);
        acc[b] = fmaf(ov.y, w01.y, acc[b]);
        acc[b] = fmaf(ov.z, w23.x, acc[b]);
        acc[b] = fmaf(ov.w, w23.y, acc[b]);
      }
    }
#pragma unroll
    for (int b = 0; b < B_CAP; ++b) {
      acc[b] = MlaWarpReduceSumF(acc[b]);
      if (lane == 0 && b < B_act) {
        out_bxnhxv[static_cast<size_t>(b) * o_row_stride + static_cast<size_t>(h) * static_cast<size_t>(v_dim) + dv] =
            acc[b];
      }
    }
  }
}

// Fast FP16-weight Absorbed NoPE MLA decode kernel (native F16 W_uk/W_uv, coalesced __half2 Step 3, SCRATCH=0).
// Grid: n_heads blocks, Block: 256 threads.
__global__ void __launch_bounds__(256) Glm5NextMlaAbsorbedDecodeF16Kernel(
    const float* __restrict__ q_hxd, const float* __restrict__ c_kv_f32,
    const uint8_t* __restrict__ c_kv_fp8, const float* __restrict__ c_kv_scales,
    const __half* __restrict__ w_uk_hxDxR, const __half* __restrict__ w_uv_hxVxR,
    const int* __restrict__ selected_indices, int n_sel_scalar,
    int n_heads, int qk_dim, int v_dim, int kv_lora_rank,
    float* __restrict__ out_hxv, const int* __restrict__ d_n_sel = nullptr,
    uint8_t* const* __restrict__ fp8_segs = nullptr, float* const* __restrict__ sc_segs = nullptr,
    const int32_t* __restrict__ page_ids = nullptr, int pos_shift = 0) {
  const int h = static_cast<int>(blockIdx.x);
  const int n_sel = d_n_sel ? *d_n_sel : n_sel_scalar;
  if (h >= n_heads || qk_dim <= 0 || qk_dim > kMlaMaxHeadDim || v_dim <= 0 ||
      kv_lora_rank <= 0 || kv_lora_rank > kMlaMaxLoraRank) {
    return;
  }

  const int tid = static_cast<int>(threadIdx.x);
  if (n_sel <= 0) {
    // No complete pool yet and the model drops incomplete tails.
    for (int dv = tid; dv < v_dim; dv += 256) out_hxv[static_cast<size_t>(h) * v_dim + dv] = 0.0f;
    return;
  }
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const float scale = rsqrtf(static_cast<float>(qk_dim));

  __shared__ float s_q[kMlaMaxHeadDim];
  __shared__ float s_olat[kMlaMaxLoraRank];
  __shared__ float s_red[8];
  __shared__ float s_m_prev;
  __shared__ float s_l_prev;
  __shared__ float s_alpha;
  __shared__ float s_prob;

  const float* qh = q_hxd + static_cast<size_t>(h) * static_cast<size_t>(qk_dim);
  const __half* wuk = w_uk_hxDxR + static_cast<size_t>(h) * static_cast<size_t>(qk_dim) * static_cast<size_t>(kv_lora_rank);
  const __half* wuv = w_uv_hxVxR + static_cast<size_t>(h) * static_cast<size_t>(v_dim) * static_cast<size_t>(kv_lora_rank);

  if (tid < qk_dim) s_q[tid] = qh[tid];
  if (tid == 0) {
    s_m_prev = -1e30f;
    s_l_prev = 0.0f;
  }
  __syncthreads();

  // 1. Absorb F16 W_uk into query (coalesced across tid).
  const bool has0 = (tid < kv_lora_rank);
  const bool has1 = ((tid + 256) < kv_lora_rank);
  float qa0 = 0.0f, qa1 = 0.0f;
  if (has0) {
    for (int d = 0; d < qk_dim; ++d) {
      const size_t row = static_cast<size_t>(d) * static_cast<size_t>(kv_lora_rank);
      const float qv = s_q[d];
      qa0 = fmaf(qv, __half2float(wuk[row + tid]), qa0);
      if (has1) qa1 = fmaf(qv, __half2float(wuk[row + tid + 256]), qa1);
    }
  }

  // 2. Online numerically stable softmax in float (register-resident olat, single FP8 load per token).
  float ol0 = 0.0f, ol1 = 0.0f;
  for (int s = 0; s < n_sel; ++s) {
    const int tok = selected_indices[s];
    const size_t base = static_cast<size_t>(tok) * static_cast<size_t>(kv_lora_rank);
    const auto kv_row = c_kv_f32 ? Glm5NextKvRow<const uint8_t, const float>{}
                                 : Glm5NextResolveKvRow(c_kv_fp8, c_kv_scales, fp8_segs, sc_segs,
                                                       page_ids, pos_shift, tok, kv_lora_rank);
    const float sc = c_kv_f32 ? 1.0f : *kv_row.scale;
    const uint8_t* row_fp8 = kv_row.fp8;
    float cv0 = 0.0f, cv1 = 0.0f;
    float dot = 0.0f;
    if (has0) {
      cv0 = c_kv_f32 ? c_kv_f32[base + tid] : (DevE4m3FnToF32(row_fp8[tid]) * sc);
      dot = fmaf(qa0, cv0, dot);
    }
    if (has1) {
      cv1 = c_kv_f32 ? c_kv_f32[base + tid + 256] : (DevE4m3FnToF32(row_fp8[tid + 256]) * sc);
      dot = fmaf(qa1, cv1, dot);
    }
    dot = MlaWarpReduceSumF(dot);
    if (lane == 0) s_red[warp] = dot;
    __syncthreads();

    if (tid == 0) {
      float sum = 0.0f;
      for (int w = 0; w < 8; ++w) sum += s_red[w];
      const float score = sum * scale;
      const float m_new = fmaxf(score, s_m_prev);
      const float alpha = (s_l_prev > 0.0f) ? expf(s_m_prev - m_new) : 0.0f;
      const float p = expf(score - m_new);
      s_alpha = alpha;
      s_prob = p;
      s_m_prev = m_new;
      s_l_prev = fmaf(s_l_prev, alpha, p);
    }
    __syncthreads();

    const float alpha = s_alpha;
    const float p = s_prob;
    if (has0) ol0 = fmaf(p, cv0, ol0 * alpha);
    if (has1) ol1 = fmaf(p, cv1, ol1 * alpha);
  }

  const float inv_l = 1.0f / s_l_prev;
  if (has0) s_olat[tid] = ol0 * inv_l;
  if (has1) s_olat[tid + 256] = ol1 * inv_l;
  __syncthreads();

  // 3. Coalesced 1-warp-per-dv projection through F16 W_uv using uint2 (4 halfs/load) when R % 4 == 0.
  float* oh = out_hxv + static_cast<size_t>(h) * static_cast<size_t>(v_dim);
  if ((kv_lora_rank & 3) == 0) {
    const int n4 = kv_lora_rank >> 2;
    const float4* o4 = reinterpret_cast<const float4*>(s_olat);
    for (int dv = warp; dv < v_dim; dv += 8) {
      const uint2* r4 = reinterpret_cast<const uint2*>(wuv + static_cast<size_t>(dv) * static_cast<size_t>(kv_lora_rank));
      float acc = 0.0f;
      for (int k = lane; k < n4; k += 32) {
        const uint2 rw = r4[k];
        const float2 w01 = __half22float2(*reinterpret_cast<const __half2*>(&rw.x));
        const float2 w23 = __half22float2(*reinterpret_cast<const __half2*>(&rw.y));
        const float4 ov = o4[k];
        acc = fmaf(ov.x, w01.x, acc);
        acc = fmaf(ov.y, w01.y, acc);
        acc = fmaf(ov.z, w23.x, acc);
        acc = fmaf(ov.w, w23.y, acc);
      }
      acc = MlaWarpReduceSumF(acc);
      if (lane == 0) oh[dv] = acc;
    }
  } else {
    for (int dv = warp; dv < v_dim; dv += 8) {
      const __half* row = wuv + static_cast<size_t>(dv) * static_cast<size_t>(kv_lora_rank);
      float acc = 0.0f;
      for (int r = lane; r < kv_lora_rank; r += 32) {
        acc = fmaf(s_olat[r], __half2float(row[r]), acc);
      }
      acc = MlaWarpReduceSumF(acc);
      if (lane == 0) oh[dv] = acc;
    }
  }
}

// Decompressed NoPE MLA attention kernel for prefill / absorbed parity verification (SCRATCH=0).
// Grid: n_heads blocks, Block: 256 threads.
__global__ void __launch_bounds__(256) Glm5NextMlaDecompressedKernel(
    const float* __restrict__ q_hxd, const float* __restrict__ c_kv_f32,
    const float* __restrict__ w_uk_hxDxR, const float* __restrict__ w_uv_hxVxR,
    const int* __restrict__ selected_indices, int n_sel,
    int n_heads, int qk_dim, int v_dim, int kv_lora_rank,
    float* __restrict__ out_hxv) {
  const int h = static_cast<int>(blockIdx.x);
  if (h >= n_heads || n_sel <= 0 || qk_dim <= 0 || v_dim <= 0 || kv_lora_rank <= 0 ||
      qk_dim > kMlaMaxHeadDim || v_dim > kMlaMaxHeadDim) {
    return;
  }

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const double scale = 1.0 / sqrt(static_cast<double>(qk_dim));

  __shared__ float s_acc[kMlaMaxHeadDim];
  __shared__ double s_red[8];
  __shared__ double s_m_prev;
  __shared__ double s_l_prev;
  __shared__ double s_alpha;
  __shared__ double s_prob;

  const float* qh = q_hxd + static_cast<size_t>(h) * static_cast<size_t>(qk_dim);
  const float* wuk = w_uk_hxDxR + static_cast<size_t>(h) * static_cast<size_t>(qk_dim) * static_cast<size_t>(kv_lora_rank);
  const float* wuv = w_uv_hxVxR + static_cast<size_t>(h) * static_cast<size_t>(v_dim) * static_cast<size_t>(kv_lora_rank);

  for (int dv = tid; dv < v_dim; dv += 256) s_acc[dv] = 0.0f;
  if (tid == 0) {
    s_m_prev = -1e300;
    s_l_prev = 0.0;
  }
  __syncthreads();

  for (int s = 0; s < n_sel; ++s) {
    const int tok = selected_indices[s];
    const float* ct = c_kv_f32 + static_cast<size_t>(tok) * static_cast<size_t>(kv_lora_rank);

    double dot = 0.0;
    for (int d = tid; d < qk_dim; d += 256) {
      const float* row = wuk + static_cast<size_t>(d) * static_cast<size_t>(kv_lora_rank);
      double kd = 0.0;
      for (int r = 0; r < kv_lora_rank; ++r) kd += static_cast<double>(row[r]) * static_cast<double>(ct[r]);
      dot += static_cast<double>(qh[d]) * kd;
    }
    dot = MlaWarpReduceSumD(dot);
    if (lane == 0) s_red[warp] = dot;
    __syncthreads();

    if (tid == 0) {
      double sum = 0.0;
      for (int w = 0; w < 8; ++w) sum += s_red[w];
      const double score = sum * scale;
      const double m_new = (score > s_m_prev) ? score : s_m_prev;
      const double alpha = (s_l_prev > 0.0) ? exp(s_m_prev - m_new) : 0.0;
      const double p = exp(score - m_new);
      s_alpha = alpha;
      s_prob = p;
      s_m_prev = m_new;
      s_l_prev = s_l_prev * alpha + p;
    }
    __syncthreads();

    const double alpha = s_alpha;
    const double p = s_prob;
    for (int dv = tid; dv < v_dim; dv += 256) {
      const float* row = wuv + static_cast<size_t>(dv) * static_cast<size_t>(kv_lora_rank);
      double vd = 0.0;
      for (int r = 0; r < kv_lora_rank; ++r) vd += static_cast<double>(row[r]) * static_cast<double>(ct[r]);
      s_acc[dv] = static_cast<float>(static_cast<double>(s_acc[dv]) * alpha + p * vd);
    }
    __syncthreads();
  }

  const double inv_l = 1.0 / s_l_prev;
  float* oh = out_hxv + static_cast<size_t>(h) * static_cast<size_t>(v_dim);
  for (int dv = tid; dv < v_dim; dv += 256) {
    oh[dv] = static_cast<float>(static_cast<double>(s_acc[dv]) * inv_l);
  }
}

// DSA interleaved RoPE (indexer_rope_interleave=true): rotates adjacent (2i, 2i+1) pairs for [B, dim].
// Grid: B blocks, Block: 128 threads.
__global__ void __launch_bounds__(128) Glm5NextDsaInterleavedRopeKernel(
    float* __restrict__ x_bxd, const int* __restrict__ positions_b,
    int B, int dim, float theta) {
  const int b = static_cast<int>(blockIdx.x);
  if (b >= B || (dim & 1) != 0) return;
  const int pos = positions_b[b];
  float* x = x_bxd + static_cast<size_t>(b) * static_cast<size_t>(dim);
  const int half = dim >> 1;
  for (int pair = static_cast<int>(threadIdx.x); pair < half; pair += 128) {
    const int i = pair << 1;
    const double freq = 1.0 / pow(static_cast<double>(theta), static_cast<double>(i) / static_cast<double>(dim));
    const double angle = static_cast<double>(pos) * freq;
    const double c = cos(angle);
    const double s = sin(angle);
    const double x0 = static_cast<double>(x[i]);
    const double x1 = static_cast<double>(x[i + 1]);
    x[i] = static_cast<float>(x0 * c - x1 * s);
    x[i + 1] = static_cast<float>(x0 * s + x1 * c);
  }
}

// DSA kpool=4 block compression matching real sc_2.60bpw index_kpool_compress_gate [dim, hidden]
// (pre-projected to gate_scores[seq_len, dim] = hidden @ gate^T) and ape[kpool, dim]:
//   logits[p, d] = (k[t0+p, d] * gate_scores[t0+p, d] + ape[p, d]) * (dim ** -0.5)
//   probs[:, d]  = nan_to_num(softmax_over_p(logits[:, d]))
//   out_pool[b, d] = sum_p probs[p, d] * k[t0+p, d]
// Grid: n_blocks blocks, Block: 128 threads (zero register arrays, SCRATCH=0).
__global__ void __launch_bounds__(128) Glm5NextDsaCompressBlocksKernel(
    const float* __restrict__ k_lxd, const float* __restrict__ gate_scores_lxd,
    const float* __restrict__ ape_pxd, int seq_len, int kpool, int dim,
    float* __restrict__ out_pool_bxd) {
  if (seq_len <= 0 || dim <= 0 || kpool <= 0 || kpool > kDsaMaxKpool) return;
  const int b = static_cast<int>(blockIdx.x);
  const int n_blocks = (seq_len + kpool - 1) / kpool;
  if (b >= n_blocks) return;

  const int t0 = b * kpool;
  const int count = ((t0 + kpool) <= seq_len) ? kpool : (seq_len - t0);
  const int tid = static_cast<int>(threadIdx.x);
  float* dst = out_pool_bxd + static_cast<size_t>(b) * static_cast<size_t>(dim);

  // Exact Glm5NextTextIndexer (modeling_glm5_next.py:388-389): weights = softmax(gates + ape, dim=kpool).
  for (int d = tid; d < dim; d += 128) {
    double max_l = -1e300;
    for (int p = 0; p < count; ++p) {
      const size_t idx = static_cast<size_t>(t0 + p) * static_cast<size_t>(dim) + static_cast<size_t>(d);
      const double gv = gate_scores_lxd ? static_cast<double>(gate_scores_lxd[idx]) : 0.0;
      const double av = ape_pxd ? static_cast<double>(ape_pxd[static_cast<size_t>(p) * dim + d]) : 0.0;
      const double lg = gv + av;
      if (lg > max_l) max_l = lg;
    }
    double sum_e = 0.0;
    for (int p = 0; p < count; ++p) {
      const size_t idx = static_cast<size_t>(t0 + p) * static_cast<size_t>(dim) + static_cast<size_t>(d);
      const double gv = gate_scores_lxd ? static_cast<double>(gate_scores_lxd[idx]) : 0.0;
      const double av = ape_pxd ? static_cast<double>(ape_pxd[static_cast<size_t>(p) * dim + d]) : 0.0;
      const double e = exp((gv + av) - max_l);
      if (isfinite(e)) sum_e += e;
    }
    double acc = 0.0;
    if (sum_e > 0.0 && isfinite(sum_e)) {
      const double inv_sum = 1.0 / sum_e;
      for (int p = 0; p < count; ++p) {
        const size_t idx = static_cast<size_t>(t0 + p) * static_cast<size_t>(dim) + static_cast<size_t>(d);
        const double kv = static_cast<double>(k_lxd[idx]);
        const double gv = gate_scores_lxd ? static_cast<double>(gate_scores_lxd[idx]) : 0.0;
        const double av = ape_pxd ? static_cast<double>(ape_pxd[static_cast<size_t>(p) * dim + d]) : 0.0;
        const double prob = exp((gv + av) - max_l) * inv_sum;
        if (isfinite(prob)) acc += prob * kv;
      }
    }
    dst[d] = static_cast<float>(acc);
  }
}

// DSA Lightning Indexer block scoring matching modeling_glm5_next.py:397-402:
//   score[b] = sum_h (weights_proj[h] * n_heads^-0.5) * ReLU(dot(q_idx[h], k_pool[b]) * dim^-0.5).
// All 8 warps compute heads in parallel with zero inner barriers (SCRATCH=0).
// Grid: n_blocks blocks, Block: 256 threads.
__global__ void __launch_bounds__(256) Glm5NextDsaScoreBlocksKernel(
    const float* __restrict__ q_idx_hxd, const float* __restrict__ weights_proj_h,
    const float* __restrict__ k_pool_bxd, int n_blocks, int n_heads, int dim,
    float* __restrict__ out_scores_b) {
  const int b = static_cast<int>(blockIdx.x);
  if (b >= n_blocks || dim <= 0 || dim > kMlaMaxHeadDim) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const float* kb = k_pool_bxd + static_cast<size_t>(b) * static_cast<size_t>(dim);
  const float inv_sqrt_d = rsqrtf(static_cast<float>(dim));
  const float inv_sqrt_h = rsqrtf(static_cast<float>(n_heads));

  __shared__ float s_k[kMlaMaxHeadDim];
  __shared__ float s_red[8];
  for (int d = tid; d < dim; d += 256) s_k[d] = kb[d];
  __syncthreads();

  float warp_sum = 0.0f;
  for (int h = warp; h < n_heads; h += 8) {
    const float* qh = q_idx_hxd + static_cast<size_t>(h) * static_cast<size_t>(dim);
    float dot = 0.0f;
    for (int d = lane; d < dim; d += 32) {
      dot = fmaf(qh[d], s_k[d], dot);
    }
    dot = MlaWarpReduceSumF(dot);
    if (lane == 0) {
      const float scaled = dot * inv_sqrt_d;
      if (scaled > 0.0f) warp_sum = fmaf(weights_proj_h[h] * inv_sqrt_h, scaled, warp_sum);
    }
  }
  if (lane == 0) s_red[warp] = warp_sum;
  __syncthreads();
  if (tid == 0) {
    float total = 0.0f;
    for (int w = 0; w < 8; ++w) total += s_red[w];
    out_scores_b[b] = total;
  }
}

__device__ __forceinline__ float DsaBf16ToF32(uint16_t b) {
  const uint32_t u = static_cast<uint32_t>(b) << 16;
  return __uint_as_float(u);
}

__device__ __forceinline__ uint16_t DsaF32ToBf16(float f) {
  const uint32_t u = __float_as_uint(f);
  if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
  const uint32_t rounded = u + 0x7FFFu + ((u >> 16) & 1u);
  return static_cast<uint16_t>(rounded >> 16);
}

// Incremental single-block DSA kpool compression into BF16 (or optional FP32 override row for causal partial blocks).
// Compresses count (1..kpool) rows from k_cxd + gate_cxd -> out_bf16_d and/or out_f32_d.
// Grid: 1 block, Block: 128 threads (SCRATCH=0).
__global__ void __launch_bounds__(128) Glm5NextDsaCompressOneBlockBf16Kernel(
    const float* __restrict__ k_cxd, const float* __restrict__ gate_cxd,
    const float* __restrict__ ape_pxd, int count, int kpool, int dim,
    uint16_t* __restrict__ out_bf16_d, float* __restrict__ out_f32_d,
    uint16_t* const* __restrict__ kpool_segs = nullptr, const int32_t* __restrict__ page_ids = nullptr,
    int blk_idx = 0, int blk_shift = 0) {
  if (count <= 0 || dim <= 0 || kpool <= 0 || kpool > kDsaMaxKpool || count > kpool) return;
  const int tid = static_cast<int>(threadIdx.x);
  uint16_t* dst_bf16 = page_ids
                           ? Glm5NextResolveKpoolMut(out_bf16_d, kpool_segs, page_ids, blk_idx, kpool, dim, blk_shift)
                           : out_bf16_d;

  for (int d = tid; d < dim; d += 128) {
    float max_l = -1e30f;
    for (int p = 0; p < count; ++p) {
      const size_t idx = static_cast<size_t>(p) * static_cast<size_t>(dim) + static_cast<size_t>(d);
      const float gv = gate_cxd ? gate_cxd[idx] : 0.0f;
      const float av = ape_pxd ? ape_pxd[idx] : 0.0f;
      const float lg = gv + av;
      if (lg > max_l) max_l = lg;
    }
    float sum_e = 0.0f;
    for (int p = 0; p < count; ++p) {
      const size_t idx = static_cast<size_t>(p) * static_cast<size_t>(dim) + static_cast<size_t>(d);
      const float gv = gate_cxd ? gate_cxd[idx] : 0.0f;
      const float av = ape_pxd ? ape_pxd[idx] : 0.0f;
      const float e = expf((gv + av) - max_l);
      if (isfinite(e)) sum_e += e;
    }
    float acc = 0.0f;
    if (sum_e > 0.0f && isfinite(sum_e)) {
      const float inv_sum = 1.0f / sum_e;
      for (int p = 0; p < count; ++p) {
        const size_t idx = static_cast<size_t>(p) * static_cast<size_t>(dim) + static_cast<size_t>(d);
        const float kv = k_cxd[idx];
        const float gv = gate_cxd ? gate_cxd[idx] : 0.0f;
        const float av = ape_pxd ? ape_pxd[idx] : 0.0f;
        const float prob = expf((gv + av) - max_l) * inv_sum;
        if (isfinite(prob)) acc = fmaf(prob, kv, acc);
      }
    }
    if (dst_bf16) dst_bf16[d] = DsaF32ToBf16(acc);
    if (out_f32_d) out_f32_d[d] = acc;
  }
}

// Device-position DSA kpool tail update + BF16 compression + optional verify snapshot in ONE single-block kernel!
// Replaces up to 198 D2D memcpys + launches per T=4 verify AND makes MLA decode/verify 100% hipGraph-capturable!
// Grid: 1 block, Block: 128 threads. SCRATCH=0.
__global__ void __launch_bounds__(128) Glm5NextDsaCompressAndSnapAtPosBf16Kernel(
    const int* __restrict__ d_pos, int T, int kpool, int dim, int max_ctx,
    const float* __restrict__ dsa_k_txd, const float* __restrict__ dsa_gate_txd,
    const float* __restrict__ ape_pxd, float* __restrict__ tail_k_pxd, float* __restrict__ tail_gate_pxd,
    uint16_t* __restrict__ kpool_bf16_bxd, uint8_t* __restrict__ snap_mla_base, size_t snap_step_stride,
    size_t aligned_tail_bytes, size_t aligned_pool_row_bytes, int max_drafts_cap,
    uint16_t* const* __restrict__ kpool_segs = nullptr, const int32_t* __restrict__ page_ids = nullptr,
    int blk_shift = 0) {
  if (T <= 0 || dim <= 0 || kpool <= 0 || kpool > kDsaMaxKpool) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int pos0 = d_pos[0];
  // Graph replay can change d_pos without recapturing the kernel arguments.
  const auto blocks = DsaRollbackRange(pos0, max_ctx, kpool, max_drafts_cap);

  for (int t = 0; t < T; ++t) {
    const int qpos = pos0 + t;
    const int lane_in_blk = qpos % kpool;
    const int blk_idx = qpos / kpool;
    const int count = lane_in_blk + 1;
    for (int d = tid; d < dim; d += 128) {
      const size_t src_off = static_cast<size_t>(t) * static_cast<size_t>(dim) + static_cast<size_t>(d);
      const size_t tail_off = static_cast<size_t>(lane_in_blk) * static_cast<size_t>(dim) + static_cast<size_t>(d);
      tail_k_pxd[tail_off] = dsa_k_txd[src_off];
      tail_gate_pxd[tail_off] = dsa_gate_txd[src_off];

      float max_l = -1e30f;
      for (int p = 0; p < count; ++p) {
        const size_t idx = static_cast<size_t>(p) * static_cast<size_t>(dim) + static_cast<size_t>(d);
        const float gv = tail_gate_pxd[idx];
        const float av = ape_pxd ? ape_pxd[idx] : 0.0f;
        const float lg = gv + av;
        if (lg > max_l) max_l = lg;
      }
      float sum_e = 0.0f;
      for (int p = 0; p < count; ++p) {
        const size_t idx = static_cast<size_t>(p) * static_cast<size_t>(dim) + static_cast<size_t>(d);
        const float gv = tail_gate_pxd[idx];
        const float av = ape_pxd ? ape_pxd[idx] : 0.0f;
        const float e = expf((gv + av) - max_l);
        if (isfinite(e)) sum_e += e;
      }
      float acc = 0.0f;
      if (sum_e > 0.0f && isfinite(sum_e)) {
        const float inv_sum = 1.0f / sum_e;
        for (int p = 0; p < count; ++p) {
          const size_t idx = static_cast<size_t>(p) * static_cast<size_t>(dim) + static_cast<size_t>(d);
          const float kv = tail_k_pxd[idx];
          const float gv = tail_gate_pxd[idx];
          const float av = ape_pxd ? ape_pxd[idx] : 0.0f;
          const float prob = expf((gv + av) - max_l) * inv_sum;
          if (isfinite(prob)) acc = fmaf(prob, kv, acc);
        }
      }
      Glm5NextResolveKpoolMut(kpool_bf16_bxd, kpool_segs, page_ids, blk_idx, kpool, dim, blk_shift)[d] =
          DsaF32ToBf16(acc);

      if (snap_mla_base && t < max_drafts_cap && t + 1 < T) {
        uint8_t* dst = snap_mla_base + static_cast<size_t>(t) * snap_step_stride;
        float* dst_tk = reinterpret_cast<float*>(dst);
        float* dst_tg = reinterpret_cast<float*>(dst + aligned_tail_bytes);
        for (int p = 0; p < kpool; ++p) {
          const size_t idx = static_cast<size_t>(p) * static_cast<size_t>(dim) + static_cast<size_t>(d);
          dst_tk[idx] = tail_k_pxd[idx];
          dst_tg[idx] = tail_gate_pxd[idx];
        }
        uint8_t* dst_p = dst + 2u * aligned_tail_bytes;
        for (int bi = 0; bi < blocks.count; ++bi) {
          const int sb = blocks.first + bi;
          uint16_t* row_dst = reinterpret_cast<uint16_t*>(dst_p + static_cast<size_t>(bi) * aligned_pool_row_bytes);
          row_dst[d] = Glm5NextResolveKpool(kpool_bf16_bxd, kpool_segs, page_ids, sb, kpool, dim, blk_shift)[d];
        }
      }
    }
    __syncthreads();
  }
}

// Batched per-slot DSA kpool tail update + BF16 compression + verify snapshot in ONE kernel launch per MLA layer!
// Replaces up to 80 D2D hipMemcpyAsync + 16 single-block CompressOneBlock launches per MLA layer in C=4 verify.
// Grid: B blocks (<= kGlm5NextDsaScoreBatch), Block: 128 threads. SCRATCH=0.
struct Glm5NextDsaSnapBatchArgs {
  static constexpr int kMaxSnapSlots = 16;
  float* tail_k[kMaxSnapSlots];
  float* tail_gate[kMaxSnapSlots];
  uint16_t* kpool_bf16[kMaxSnapSlots];
  uint16_t* const* kpool_segs[kMaxSnapSlots];
  const int32_t* page_ids[kMaxSnapSlots];
  uint8_t* snap_mla_base[kMaxSnapSlots];
  int off[kMaxSnapSlots];
  int tc[kMaxSnapSlots];
  int pos0[kMaxSnapSlots];
  DsaRollbackBlocks blocks[kMaxSnapSlots];
  int max_drafts_cap[kMaxSnapSlots];
  int blk_shift[kMaxSnapSlots];
};

__global__ void __launch_bounds__(128) Glm5NextDsaCompressAndSnapBatchBf16Kernel(
    Glm5NextDsaSnapBatchArgs args, int B, int kpool, int dim,
    const float* __restrict__ dsa_k_txd, const float* __restrict__ dsa_gate_txd,
    const float* __restrict__ ape_pxd, size_t snap_step_stride,
    size_t aligned_tail_bytes, size_t aligned_pool_row_bytes) {
  const int b = static_cast<int>(blockIdx.x);
  if (b >= B || dim <= 0 || kpool <= 0 || kpool > kDsaMaxKpool) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int tc = args.tc[b];
  const int off_b = args.off[b];
  const int pos0 = args.pos0[b];
  const auto blocks = args.blocks[b];
  const int max_drafts_cap = args.max_drafts_cap[b];
  const int blk_shift = args.blk_shift[b];
  float* tail_k_pxd = args.tail_k[b];
  float* tail_gate_pxd = args.tail_gate[b];
  uint16_t* kpool_bf16_bxd = args.kpool_bf16[b];
  uint16_t* const* kpool_segs = args.kpool_segs[b];
  const int32_t* page_ids = args.page_ids[b];
  uint8_t* snap_mla_base = args.snap_mla_base[b];

  for (int t = 0; t < tc; ++t) {
    const int qpos = pos0 + t;
    const int lane_in_blk = qpos % kpool;
    const int blk_idx = qpos / kpool;
    const int count = lane_in_blk + 1;
    for (int d = tid; d < dim; d += 128) {
      const size_t src_off = static_cast<size_t>(off_b + t) * static_cast<size_t>(dim) + static_cast<size_t>(d);
      const size_t tail_off = static_cast<size_t>(lane_in_blk) * static_cast<size_t>(dim) + static_cast<size_t>(d);
      tail_k_pxd[tail_off] = dsa_k_txd[src_off];
      tail_gate_pxd[tail_off] = dsa_gate_txd[src_off];

      float max_l = -1e30f;
      for (int p = 0; p < count; ++p) {
        const size_t idx = static_cast<size_t>(p) * static_cast<size_t>(dim) + static_cast<size_t>(d);
        const float gv = tail_gate_pxd[idx];
        const float av = ape_pxd ? ape_pxd[idx] : 0.0f;
        const float lg = gv + av;
        if (lg > max_l) max_l = lg;
      }
      float sum_e = 0.0f;
      for (int p = 0; p < count; ++p) {
        const size_t idx = static_cast<size_t>(p) * static_cast<size_t>(dim) + static_cast<size_t>(d);
        const float gv = tail_gate_pxd[idx];
        const float av = ape_pxd ? ape_pxd[idx] : 0.0f;
        const float e = expf((gv + av) - max_l);
        if (isfinite(e)) sum_e += e;
      }
      float acc = 0.0f;
      if (sum_e > 0.0f && isfinite(sum_e)) {
        const float inv_sum = 1.0f / sum_e;
        for (int p = 0; p < count; ++p) {
          const size_t idx = static_cast<size_t>(p) * static_cast<size_t>(dim) + static_cast<size_t>(d);
          const float kv = tail_k_pxd[idx];
          const float gv = tail_gate_pxd[idx];
          const float av = ape_pxd ? ape_pxd[idx] : 0.0f;
          const float prob = expf((gv + av) - max_l) * inv_sum;
          if (isfinite(prob)) acc = fmaf(prob, kv, acc);
        }
      }
      Glm5NextResolveKpoolMut(kpool_bf16_bxd, kpool_segs, page_ids, blk_idx, kpool, dim, blk_shift)[d] =
          DsaF32ToBf16(acc);

      if (snap_mla_base && t < max_drafts_cap && t + 1 < tc) {
        uint8_t* dst = snap_mla_base + static_cast<size_t>(t) * snap_step_stride;
        float* dst_tk = reinterpret_cast<float*>(dst);
        float* dst_tg = reinterpret_cast<float*>(dst + aligned_tail_bytes);
        for (int p = 0; p < kpool; ++p) {
          const size_t idx = static_cast<size_t>(p) * static_cast<size_t>(dim) + static_cast<size_t>(d);
          dst_tk[idx] = tail_k_pxd[idx];
          dst_tg[idx] = tail_gate_pxd[idx];
        }
        uint8_t* dst_p = dst + 2u * aligned_tail_bytes;
        for (int bi = 0; bi < blocks.count; ++bi) {
          const int sb = blocks.first + bi;
          uint16_t* row_dst = reinterpret_cast<uint16_t*>(dst_p + static_cast<size_t>(bi) * aligned_pool_row_bytes);
          row_dst[d] = Glm5NextResolveKpool(kpool_bf16_bxd, kpool_segs, page_ids, sb, kpool, dim, blk_shift)[d];
        }
      }
    }
    __syncthreads();
  }
}

// Single-launch vectorized D2D copy batch for Glm5NextKdaRollbackBuffer::RestoreVerifyStep!
// Replaces ~113 separate hipMemcpyAsync calls per rejecting slot (~450/step at C=4) with 1 launch.
// Grid: 160 blocks, Block: 256 threads. SCRATCH=0.
struct Glm5NextRestoreCopyOp {
  uint8_t* dst;
  uint32_t src_off;
  uint32_t bytes;
};

struct Glm5NextRestoreVerifyArgs {
  static constexpr int kMaxOps = 192;
  Glm5NextRestoreCopyOp ops[kMaxOps];
  int n_ops;
};

__global__ void __launch_bounds__(256) Glm5NextRestoreVerifyKernel(
    const uint8_t* __restrict__ rb_base, Glm5NextRestoreVerifyArgs args,
    const float* __restrict__ trunk_h_src, float* __restrict__ last_hidden_dst, uint32_t hidden_bytes) {
  const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
  const uint32_t bid = static_cast<uint32_t>(blockIdx.x);
  const uint32_t gdim = static_cast<uint32_t>(gridDim.x);
  constexpr uint32_t kChunkBytes = 65536u;

  uint32_t chunk_cursor = 0u;
  for (int i = 0; i < args.n_ops; ++i) {
    const uint32_t nbytes = args.ops[i].bytes;
    if (nbytes == 0u) continue;
    const uint32_t nchunks = (nbytes + kChunkBytes - 1u) / kChunkBytes;
    const uint32_t c_end = chunk_cursor + nchunks;
    // Stride across chunks belonging to this workgroup
    if (bid < c_end) {
      const uint32_t first = (bid >= chunk_cursor) ? bid : (chunk_cursor + ((bid + gdim - (chunk_cursor % gdim)) % gdim));
      for (uint32_t c = first; c < c_end; c += gdim) {
        const uint32_t off = (c - chunk_cursor) * kChunkBytes;
        const uint32_t len = (off + kChunkBytes <= nbytes) ? kChunkBytes : (nbytes - off);
        uint8_t* d = args.ops[i].dst + off;
        const uint8_t* s = rb_base + static_cast<size_t>(args.ops[i].src_off) + off;
        const uint32_t vecs = len >> 4;
        uint4* d4 = reinterpret_cast<uint4*>(d);
        const uint4* s4 = reinterpret_cast<const uint4*>(s);
        for (uint32_t v = tid; v < vecs; v += 256u) d4[v] = s4[v];
        const uint32_t tail_off = vecs << 4;
        for (uint32_t j = tail_off + tid; j < len; j += 256u) d[j] = s[j];
      }
    }
    chunk_cursor = c_end;
  }
  if (bid == 0u && trunk_h_src && last_hidden_dst && hidden_bytes > 0u) {
    const uint32_t vecs = hidden_bytes >> 4;
    uint4* d4 = reinterpret_cast<uint4*>(last_hidden_dst);
    const uint4* s4 = reinterpret_cast<const uint4*>(trunk_h_src);
    for (uint32_t v = tid; v < vecs; v += 256u) d4[v] = s4[v];
    const uint32_t tail_off = vecs << 4;
    uint8_t* db = reinterpret_cast<uint8_t*>(last_hidden_dst);
    const uint8_t* sb = reinterpret_cast<const uint8_t*>(trunk_h_src);
    for (uint32_t j = tail_off + tid; j < hidden_bytes; j += 256u) db[j] = sb[j];
  }
}

// BF16 DSA Lightning Indexer block scoring with persistent grid-stride loop (W2-21) and
// register-cached query vectors across all kpool blocks when n_heads == 32 && dim == 128 (W5-31).
// Supports optional causal partial-tail override row, gated overflow flag, and dev pos0 (SCRATCH=0).
// Grid: min(n_blocks, 80) or n_blocks, Block: 256 threads. 0-ULP bitwise exact.
__global__ void __launch_bounds__(256) Glm5NextDsaScoreBlocksBf16Kernel(
    const float* __restrict__ q_idx_hxd, const float* __restrict__ weights_proj_h,
    const uint16_t* __restrict__ k_pool_bf16_bxd, const float* __restrict__ tail_override_f32_d,
    int tail_block_idx, int n_blocks, int n_heads, int dim, float* __restrict__ out_scores_b,
    uint16_t* const* __restrict__ kpool_segs = nullptr, const int32_t* __restrict__ page_ids = nullptr,
    int kpool = 4, int blk_shift = 0, const int* __restrict__ only_if_flag = nullptr,
    const int* __restrict__ pos0_dev = nullptr) {
  if (only_if_flag != nullptr && *only_if_flag == 0) return;
  const int eff_blocks = (pos0_dev != nullptr) ? ((*pos0_dev + 1) / kpool) : n_blocks;
  if (eff_blocks <= 0 || dim <= 0 || dim > kMlaMaxHeadDim) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const float inv_sqrt_d = rsqrtf(static_cast<float>(dim));
  const float inv_sqrt_h = rsqrtf(static_cast<float>(n_heads));

  __shared__ float s_k[kMlaMaxHeadDim];
  __shared__ float s_red[8];

  if (n_heads == 32 && dim == 128) {
    float qr[4][4];
    float wr[4];
#pragma unroll
    for (int ih = 0; ih < 4; ++ih) {
      const int h = warp + ih * 8;
      const float* qh = q_idx_hxd + static_cast<size_t>(h) * 128u;
#pragma unroll
      for (int id = 0; id < 4; ++id) qr[ih][id] = qh[id * 32 + lane];
      wr[ih] = weights_proj_h[h] * inv_sqrt_h;
    }
    for (int b = static_cast<int>(blockIdx.x); b < eff_blocks; b += static_cast<int>(gridDim.x)) {
      const bool use_override = (tail_override_f32_d != nullptr && b == tail_block_idx);
      const uint16_t* kb = Glm5NextResolveKpool(k_pool_bf16_bxd, kpool_segs, page_ids, b, kpool, 128, blk_shift);
      if (tid < 128) {
        s_k[tid] = use_override ? tail_override_f32_d[tid] : DsaBf16ToF32(kb[tid]);
      }
      __syncthreads();
      float warp_sum = 0.0f;
#pragma unroll
      for (int ih = 0; ih < 4; ++ih) {
        float dot = 0.0f;
#pragma unroll
        for (int id = 0; id < 4; ++id) dot = fmaf(qr[ih][id], s_k[id * 32 + lane], dot);
        dot = MlaWarpReduceSumF(dot);
        if (lane == 0) {
          const float scaled = dot * inv_sqrt_d;
          if (scaled > 0.0f) warp_sum = fmaf(wr[ih], scaled, warp_sum);
        }
      }
      if (lane == 0) s_red[warp] = warp_sum;
      __syncthreads();
      if (tid == 0) {
        float total = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) total += s_red[w];
        out_scores_b[b] = total;
      }
      __syncthreads();
    }
    return;
  }

  for (int b = static_cast<int>(blockIdx.x); b < eff_blocks; b += static_cast<int>(gridDim.x)) {
    const bool use_override = (tail_override_f32_d != nullptr && b == tail_block_idx);
    const uint16_t* kb = Glm5NextResolveKpool(k_pool_bf16_bxd, kpool_segs, page_ids, b, kpool, dim, blk_shift);
    for (int d = tid; d < dim; d += 256) {
      s_k[d] = use_override ? tail_override_f32_d[d] : DsaBf16ToF32(kb[d]);
    }
    __syncthreads();

    float warp_sum = 0.0f;
    for (int h = warp; h < n_heads; h += 8) {
      const float* qh = q_idx_hxd + static_cast<size_t>(h) * static_cast<size_t>(dim);
      float dot = 0.0f;
      for (int d = lane; d < dim; d += 32) {
        dot = fmaf(qh[d], s_k[d], dot);
      }
      dot = MlaWarpReduceSumF(dot);
      if (lane == 0) {
        const float scaled = dot * inv_sqrt_d;
        if (scaled > 0.0f) warp_sum = fmaf(weights_proj_h[h] * inv_sqrt_h, scaled, warp_sum);
      }
    }
    if (lane == 0) s_red[warp] = warp_sum;
    __syncthreads();
    if (tid == 0) {
      float total = 0.0f;
      for (int w = 0; w < 8; ++w) total += s_red[w];
      out_scores_b[b] = total;
    }
    __syncthreads();
  }
}

// Persistent device scratch for O(N) multi-CU 4-pass radix & exact sampled-threshold DSA top-K: 3,100 B (4 KiB reserved).
// Callers must zero-initialize scratch->hist[256] once before the first call; Glm5NextDsaRadixStepKernel
// clears hist[256] after every pass so subsequent calls need no host memset.
struct Glm5NextDsaRadixScratch {
  uint32_t hist[256];
  uint32_t prefix_key;
  int rem_k;
  int gt_count;
  int eq_needed;
  int cand_blocks[kDsaMaxSelectedBlocks];
  uint32_t sample_thresh;
  int sample_cand_count;
  int sample_overflow;
};
static_assert(sizeof(Glm5NextDsaRadixScratch) <= 4096u);

// Multi-CU pass A: accumulates the radix histogram over complete pools matching the prefix.
// Grid: min(64, ceil(n_blocks / 256)) blocks, Block: 256 threads (SCRATCH=0).
__global__ void __launch_bounds__(256) Glm5NextDsaRadixHistKernel(
    const float* __restrict__ block_scores_b, int n_blocks, int shift, uint32_t prefix_mask,
    Glm5NextDsaRadixScratch* __restrict__ scratch) {
  __shared__ uint32_t s_hist[256];
  const int tid = static_cast<int>(threadIdx.x);
  s_hist[tid] = 0u;
  __syncthreads();

  const uint32_t prefix = (prefix_mask == 0u) ? 0u : scratch->prefix_key;
  const int stride = static_cast<int>(gridDim.x) * 256;
  for (int b = static_cast<int>(blockIdx.x) * 256 + tid; b < n_blocks; b += stride) {
    const uint32_t key = DsaFloatToOrderKey(block_scores_b[b]);
    if ((key & prefix_mask) == prefix) {
      atomicAdd(&s_hist[(key >> shift) & 0xFFu], 1u);
    }
  }
  __syncthreads();
  const uint32_t cnt = s_hist[tid];
  if (cnt > 0u) atomicAdd(&scratch->hist[tid], cnt);
}

// Single-block pass B: walks 256-bin histogram descending to narrow prefix_key and rem_k, then clears hist.
// Grid: 1 block, Block: 256 threads (SCRATCH=0).
__global__ void __launch_bounds__(256) Glm5NextDsaRadixStepKernel(
    int shift, int init_rem_k, Glm5NextDsaRadixScratch* __restrict__ scratch) {
  const int tid = static_cast<int>(threadIdx.x);
  if (tid == 0) {
    if (shift == 24) {
      scratch->prefix_key = 0u;
      scratch->rem_k = init_rem_k;
      scratch->gt_count = 0;
      scratch->eq_needed = 0;
    }
    int rem = scratch->rem_k;
    uint32_t chosen_bin = 0u;
    for (int bin = 255; bin >= 0; --bin) {
      const int c = static_cast<int>(scratch->hist[bin]);
      if (rem <= c) {
        chosen_bin = static_cast<uint32_t>(bin);
        break;
      }
      rem -= c;
    }
    scratch->prefix_key |= (chosen_bin << shift);
    scratch->rem_k = rem;
    if (shift == 0) scratch->eq_needed = rem;
  }
  __syncthreads();
  scratch->hist[tid] = 0u;
}

// Multi-CU pass C: gathers all blocks with key > threshold_key into scratch->cand_blocks (guaranteed <= rem_blocks).
// Grid: min(64, ceil(n_blocks / 256)) blocks, Block: 256 threads (SCRATCH=0).
__global__ void __launch_bounds__(256) Glm5NextDsaRadixGatherGtKernel(
    const float* __restrict__ block_scores_b, int n_blocks, int max_cand,
    Glm5NextDsaRadixScratch* __restrict__ scratch) {
  const uint32_t thresh = scratch->prefix_key;
  const int stride = static_cast<int>(gridDim.x) * 256;
  for (int b = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x); b < n_blocks; b += stride) {
    if (DsaFloatToOrderKey(block_scores_b[b]) > thresh) {
      const int pos = atomicAdd(&scratch->gt_count, 1);
      if (pos < max_cand) scratch->cand_blocks[pos] = b;
    }
  }
}

// The single-query and batched selectors both rank complete pools only. Resolve
// ties by pool ID, sort the winners and append the mandatory suffix in position order.
__device__ __forceinline__ void DsaExpandTopK(const float* scores, int n_blocks, int k_blocks, int kpool,
                                              int tail, uint32_t thresh, int gt_count, int* blocks,
                                              int* dst, int* count) {
  const int tid = static_cast<int>(threadIdx.x);
  __shared__ int hits[256];
  __shared__ int selected;
  if (tid == 0) selected = gt_count;
  __syncthreads();
  for (int base = 0; base < n_blocks && selected < k_blocks; base += 256) {
    const int b = base + tid;
    hits[tid] = b < n_blocks && DsaFloatToOrderKey(scores[b]) == thresh;
    __syncthreads();
    if (tid == 0) {
      for (int i = 0; i < 256 && selected < k_blocks; ++i) {
        if (hits[i]) blocks[selected++] = base + i;
      }
    }
    __syncthreads();
  }

  // Bitonic sort. Each selected pool contributes exactly kpool consecutive IDs.
  for (int i = selected + tid; i < kDsaMaxSelectedBlocks; i += 256) blocks[i] = 0x7fffffff;
  __syncthreads();
  for (int k = 2; k <= kDsaMaxSelectedBlocks; k <<= 1) {
    for (int j = k >> 1; j > 0; j >>= 1) {
      for (int i = tid; i < kDsaMaxSelectedBlocks; i += 256) {
        const int other = i ^ j;
        if (other > i) {
          const int a = blocks[i], b = blocks[other];
          if ((i & k) == 0 ? a > b : a < b) {
            blocks[i] = b;
            blocks[other] = a;
          }
        }
      }
      __syncthreads();
    }
  }
  for (int i = tid; i < selected; i += 256) {
    const int first = blocks[i] * kpool;
    int* out = dst + i * kpool;
    if (kpool == 4 && (reinterpret_cast<uintptr_t>(out) & 15u) == 0u) {
      *reinterpret_cast<int4*>(out) = make_int4(first, first + 1, first + 2, first + 3);
    } else {
      for (int p = 0; p < kpool; ++p) out[p] = first + p;
    }
  }
  for (int p = tid; p < tail; p += 256) dst[selected * kpool + p] = n_blocks * kpool + p;
  if (tid == 0 && count) *count = selected * kpool + tail;
}

// Single-block pass D: expand the winners or emit a contiguous selection when all pools fit.
__global__ void __launch_bounds__(256) Glm5NextDsaRadixFinalizeKernel(
    const float* __restrict__ block_scores_b, int n_blocks, int kpool, int k_blocks, int tail,
    Glm5NextDsaRadixScratch* __restrict__ scratch, int* __restrict__ out_sel_indices, int* __restrict__ out_n_sel) {
  const int tid = static_cast<int>(threadIdx.x);
  if (n_blocks <= k_blocks || k_blocks == 0) {
    const int start = k_blocks == 0 ? n_blocks * kpool : 0;
    const int count = n_blocks * kpool + tail - start;
    for (int i = tid; i < count; i += 256) out_sel_indices[i] = start + i;
    if (tid == 0 && out_n_sel) *out_n_sel = count;
    return;
  }
  __shared__ int blocks[kDsaMaxSelectedBlocks];
  const int gt_count = min(scratch->gt_count, k_blocks);
  for (int i = tid; i < gt_count; i += 256) blocks[i] = scratch->cand_blocks[i];
  DsaExpandTopK(block_scores_b, n_blocks, k_blocks, kpool, tail, scratch->prefix_key, gt_count, blocks,
                out_sel_indices, out_n_sel);
}

// Host helper launching the O(N) multi-CU radix DSA top-K pipeline (zero host syncs!).
inline void LaunchGlm5NextDsaTopKSelectImpl(const float* block_scores_b, DsaPools plan, int kpool,
                                            Glm5NextDsaRadixScratch* scratch, int* out_sel_indices, int* out_n_sel,
                                            hipStream_t stream) {
  if (!plan.Fits()) throw std::invalid_argument("glm5next: mandatory draft pools exceed the selection budget");
  const auto [n_blocks, ranked, tail] = plan;
  const int k_blocks = std::min(ranked, kDsaMaxSelectedBlocks);
  if (n_blocks > k_blocks && k_blocks > 0) {
    const unsigned grid = static_cast<unsigned>(std::min(64, (n_blocks + 255) / 256));
    const uint32_t masks[4] = {0x00000000u, 0xFF000000u, 0xFFFF0000u, 0xFFFFFF00u};
    const int shifts[4] = {24, 16, 8, 0};
    for (int pass = 0; pass < 4; ++pass) {
      hipLaunchKernelGGL(Glm5NextDsaRadixHistKernel, dim3(grid), dim3(256), 0, stream, block_scores_b, n_blocks,
                         shifts[pass], masks[pass], scratch);
      hipLaunchKernelGGL(Glm5NextDsaRadixStepKernel, dim3(1), dim3(256), 0, stream, shifts[pass], k_blocks, scratch);
    }
    hipLaunchKernelGGL(Glm5NextDsaRadixGatherGtKernel, dim3(grid), dim3(256), 0, stream, block_scores_b, n_blocks,
                       k_blocks, scratch);
  }
  hipLaunchKernelGGL(Glm5NextDsaRadixFinalizeKernel, dim3(1), dim3(256), 0, stream, block_scores_b, n_blocks, kpool,
                     k_blocks, tail, scratch, out_sel_indices, out_n_sel);
}

inline void LaunchGlm5NextDsaTopKSelectImpl(const float* scores, int len, int pool, int topk, bool partial,
                                            Glm5NextDsaRadixScratch* scratch, int* ids, int* count, hipStream_t stream) {
  if (len <= 0 || pool <= 0 || topk <= 0) return;
  LaunchGlm5NextDsaTopKSelectImpl(scores, PlanDsaPools(len, len, pool, topk, partial), pool, scratch, ids, count, stream);
}

// ---------------------------------------------------------------------------
// Exact sampled-threshold persistent DSA decode scoring + filtering (abs-7 Rank 1 + W2-21 + W5-31)
// ---------------------------------------------------------------------------
inline constexpr int kDsaSampleBlocks = 2048;
inline constexpr int kDsaFilterMaxSurvivors = 32768;
inline constexpr int kDsaSampleMinBlocks = 8192;

__device__ __forceinline__ int Glm5NextDsaSampleBlockId(int s_idx, int n_blocks) {
  if (s_idx < 128) return s_idx;
  if (s_idx >= 1536) return (n_blocks - 512) + (s_idx - 1536);
  const int b = s_idx - 128;
  const int64_t span = static_cast<int64_t>(n_blocks - 640);
  const int lo = 128 + static_cast<int>((static_cast<int64_t>(b) * span) / 1408);
  const int hi = 128 + static_cast<int>((static_cast<int64_t>(b + 1) * span) / 1408);
  const int width = max(1, hi - lo);
  const uint32_t h = (static_cast<uint32_t>(b) * 2654435761u) ^ (static_cast<uint32_t>(n_blocks) * 2246822519u);
  return lo + static_cast<int>(h % static_cast<uint32_t>(width));
}

// Step 1a: score 2048 strictly distinct causally valid blocks (sinks + interior buckets + recent locals)
// using exact 0-ULP register-cached arithmetic. Grid: (64), Block: 256.
__global__ void __launch_bounds__(256) Glm5NextDsaSampleScoreBf16Kernel(
    const float* __restrict__ q_idx_hxd, const float* __restrict__ weights_proj_h,
    const uint16_t* __restrict__ k_pool_bf16_bxd, int n_blocks, int kpool,
    float* __restrict__ sample_scores, uint16_t* const* __restrict__ kpool_segs = nullptr,
    const int32_t* __restrict__ page_ids = nullptr, int blk_shift = 0,
    const int* __restrict__ pos0_dev = nullptr) {
  const int eff_blocks = (pos0_dev != nullptr) ? ((*pos0_dev + 1) / kpool) : n_blocks;
  if (eff_blocks < kDsaSampleMinBlocks) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const float inv_sqrt_d = rsqrtf(128.0f);
  const float inv_sqrt_h = rsqrtf(32.0f);
  __shared__ float s_k[128];
  __shared__ float s_red[8];

  float qr[4][4];
  float wr[4];
#pragma unroll
  for (int ih = 0; ih < 4; ++ih) {
    const int h = warp + ih * 8;
    const float* qh = q_idx_hxd + static_cast<size_t>(h) * 128u;
#pragma unroll
    for (int id = 0; id < 4; ++id) qr[ih][id] = qh[id * 32 + lane];
    wr[ih] = weights_proj_h[h] * inv_sqrt_h;
  }

  for (int si = static_cast<int>(blockIdx.x); si < kDsaSampleBlocks; si += static_cast<int>(gridDim.x)) {
    const int b = Glm5NextDsaSampleBlockId(si, eff_blocks);
    const uint16_t* kb = Glm5NextResolveKpool(k_pool_bf16_bxd, kpool_segs, page_ids, b, kpool, 128, blk_shift);
    if (tid < 128) s_k[tid] = DsaBf16ToF32(kb[tid]);
    __syncthreads();
    float warp_sum = 0.0f;
#pragma unroll
    for (int ih = 0; ih < 4; ++ih) {
      float dot = 0.0f;
#pragma unroll
      for (int id = 0; id < 4; ++id) dot = fmaf(qr[ih][id], s_k[id * 32 + lane], dot);
      dot = MlaWarpReduceSumF(dot);
      if (lane == 0) {
        const float scaled = dot * inv_sqrt_d;
        if (scaled > 0.0f) warp_sum = fmaf(wr[ih], scaled, warp_sum);
      }
    }
    if (lane == 0) s_red[warp] = warp_sum;
    __syncthreads();
    if (tid == 0) {
      float total = 0.0f;
#pragma unroll
      for (int w = 0; w < 8; ++w) total += s_red[w];
      sample_scores[si] = total;
    }
    __syncthreads();
  }
}

// Step 1b: find exact k_blocks-th largest OrderKey among the 2048 distinct sampled scores in LDS.
// Grid: (1), Block: 256.
__global__ void __launch_bounds__(256) Glm5NextDsaSampleThreshKernel(
    const float* __restrict__ sample_scores, int n_blocks, int kpool, int k_blocks,
    Glm5NextDsaRadixScratch* __restrict__ scratch, const int* __restrict__ pos0_dev = nullptr) {
  const int tid = static_cast<int>(threadIdx.x);
  const int eff_blocks = (pos0_dev != nullptr) ? ((*pos0_dev + 1) / kpool) : n_blocks;
  if (eff_blocks < kDsaSampleMinBlocks || k_blocks <= 0 || k_blocks > kDsaMaxSelectedBlocks) {
    if (tid == 0) {
      scratch->sample_thresh = 0xFFFFFFFFu;
      scratch->sample_cand_count = 0;
      scratch->sample_overflow = 1;
    }
    return;
  }

  __shared__ unsigned s_hist[256];
  __shared__ uint32_t s_prefix;
  __shared__ int s_rem_k;
  if (tid == 0) {
    s_prefix = 0u;
    s_rem_k = k_blocks;
    scratch->sample_cand_count = 0;
    scratch->sample_overflow = 0;
  }
  __syncthreads();

  const uint32_t masks[4] = {0x00000000u, 0xFF000000u, 0xFFFF0000u, 0xFFFFFF00u};
  const int shifts[4] = {24, 16, 8, 0};
  for (int pass = 0; pass < 4; ++pass) {
    s_hist[tid] = 0u;
    __syncthreads();
    const uint32_t pfx = s_prefix;
    const uint32_t mask = masks[pass];
    const int shift = shifts[pass];
    for (int i = tid; i < kDsaSampleBlocks; i += 256) {
      const uint32_t key = DsaFloatToOrderKey(sample_scores[i]);
      if ((key & mask) == pfx) atomicAdd(&s_hist[(key >> shift) & 0xFFu], 1u);
    }
    __syncthreads();
    if (tid == 0) {
      int rem = s_rem_k;
      uint32_t chosen = 0u;
      for (int bin = 255; bin >= 0; --bin) {
        const int c = static_cast<int>(s_hist[bin]);
        if (rem <= c) {
          chosen = static_cast<uint32_t>(bin);
          break;
        }
        rem -= c;
      }
      s_prefix |= (chosen << shift);
      s_rem_k = rem;
    }
    __syncthreads();
  }
  if (tid == 0) scratch->sample_thresh = s_prefix;
}

// Step 2: persistent 80-block register-cached sweep over all n_blocks emitting ONLY survivors >= sample_thresh.
// Grid: (80), Block: 256. 0-ULP identical score math, ~95%+ less score DRAM traffic.
__global__ void __launch_bounds__(256) Glm5NextDsaScoreFilterPersistentBf16Kernel(
    const float* __restrict__ q_idx_hxd, const float* __restrict__ weights_proj_h,
    const uint16_t* __restrict__ k_pool_bf16_bxd, int n_blocks, int kpool,
    Glm5NextDsaRadixScratch* __restrict__ scratch, uint32_t* __restrict__ cand_keys, int* __restrict__ cand_ids,
    uint16_t* const* __restrict__ kpool_segs = nullptr, const int32_t* __restrict__ page_ids = nullptr,
    int blk_shift = 0, const int* __restrict__ pos0_dev = nullptr) {
  if (scratch->sample_overflow != 0) return;
  const int eff_blocks = (pos0_dev != nullptr) ? ((*pos0_dev + 1) / kpool) : n_blocks;
  if (eff_blocks < kDsaSampleMinBlocks) return;

  const uint32_t thresh = scratch->sample_thresh;
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const float inv_sqrt_d = rsqrtf(128.0f);
  const float inv_sqrt_h = rsqrtf(32.0f);
  __shared__ float s_k[128];
  __shared__ float s_red[8];

  float qr[4][4];
  float wr[4];
#pragma unroll
  for (int ih = 0; ih < 4; ++ih) {
    const int h = warp + ih * 8;
    const float* qh = q_idx_hxd + static_cast<size_t>(h) * 128u;
#pragma unroll
    for (int id = 0; id < 4; ++id) qr[ih][id] = qh[id * 32 + lane];
    wr[ih] = weights_proj_h[h] * inv_sqrt_h;
  }

  for (int b = static_cast<int>(blockIdx.x); b < eff_blocks; b += static_cast<int>(gridDim.x)) {
    const uint16_t* kb = Glm5NextResolveKpool(k_pool_bf16_bxd, kpool_segs, page_ids, b, kpool, 128, blk_shift);
    if (tid < 128) s_k[tid] = DsaBf16ToF32(kb[tid]);
    __syncthreads();
    float warp_sum = 0.0f;
#pragma unroll
    for (int ih = 0; ih < 4; ++ih) {
      float dot = 0.0f;
#pragma unroll
      for (int id = 0; id < 4; ++id) dot = fmaf(qr[ih][id], s_k[id * 32 + lane], dot);
      dot = MlaWarpReduceSumF(dot);
      if (lane == 0) {
        const float scaled = dot * inv_sqrt_d;
        if (scaled > 0.0f) warp_sum = fmaf(wr[ih], scaled, warp_sum);
      }
    }
    if (lane == 0) s_red[warp] = warp_sum;
    __syncthreads();
    if (tid == 0) {
      float total = 0.0f;
#pragma unroll
      for (int w = 0; w < 8; ++w) total += s_red[w];
      const uint32_t key = DsaFloatToOrderKey(total);
      if (key >= thresh) {
        const int pos = atomicAdd(&scratch->sample_cand_count, 1);
        if (pos < kDsaFilterMaxSurvivors) {
          cand_keys[pos] = key;
          cand_ids[pos] = b;
        } else {
          scratch->sample_overflow = 1;
        }
      }
    }
    __syncthreads();
  }
}

// Step 3: single-block exact top-K over compact survivors (with ascending tie-break on unique cand_ids).
// Grid: (1), Block: 256. 0-ULP identical to LaunchGlm5NextDsaTopKSelectImpl.
__global__ void __launch_bounds__(256) Glm5NextDsaFilteredTopKKernel(
    const uint32_t* __restrict__ cand_keys, const int* __restrict__ cand_ids, int n_blocks, int kpool,
    int k_blocks, int tail, int always_select_tail, Glm5NextDsaRadixScratch* __restrict__ scratch,
    int* __restrict__ out_sel_indices, int* __restrict__ out_n_sel, const int* __restrict__ pos0_dev = nullptr) {
  if (scratch->sample_overflow != 0) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int eff_blocks = (pos0_dev != nullptr) ? ((*pos0_dev + 1) / kpool) : n_blocks;
  const int eff_tail = (pos0_dev != nullptr) ? (always_select_tail ? ((*pos0_dev + 1) % kpool) : 0) : tail;
  const int n = scratch->sample_cand_count;
  if (n < k_blocks || n > kDsaFilterMaxSurvivors) {
    if (tid == 0) scratch->sample_overflow = 1;
    return;
  }

  __shared__ unsigned s_hist[256];
  __shared__ int s_blocks[kDsaMaxSelectedBlocks];
  __shared__ uint32_t s_prefix;
  __shared__ int s_rem_k;
  __shared__ int s_gt_count;
  if (tid == 0) {
    s_prefix = 0u;
    s_rem_k = k_blocks;
    s_gt_count = 0;
  }
  __syncthreads();

  const uint32_t masks[4] = {0x00000000u, 0xFF000000u, 0xFFFF0000u, 0xFFFFFF00u};
  const int shifts[4] = {24, 16, 8, 0};
  for (int pass = 0; pass < 4; ++pass) {
    s_hist[tid] = 0u;
    __syncthreads();
    const uint32_t pfx = s_prefix;
    const uint32_t mask = masks[pass];
    const int shift = shifts[pass];
    for (int i = tid; i < n; i += 256) {
      const uint32_t key = cand_keys[i];
      if ((key & mask) == pfx) atomicAdd(&s_hist[(key >> shift) & 0xFFu], 1u);
    }
    __syncthreads();
    if (tid == 0) {
      int rem = s_rem_k;
      uint32_t chosen = 0u;
      for (int bin = 255; bin >= 0; --bin) {
        const int c = static_cast<int>(s_hist[bin]);
        if (rem <= c) {
          chosen = static_cast<uint32_t>(bin);
          break;
        }
        rem -= c;
      }
      s_prefix |= (chosen << shift);
      s_rem_k = rem;
    }
    __syncthreads();
  }

  const uint32_t thresh = s_prefix;
  const int eq_needed = s_rem_k;
  for (int i = tid; i < n; i += 256) {
    if (cand_keys[i] > thresh) {
      const int pos = atomicAdd(&s_gt_count, 1);
      if (pos < k_blocks) s_blocks[pos] = cand_ids[i];
    }
  }
  __syncthreads();

  if (eq_needed > 0) {
    // Ascending 4-pass radix select on unique pool IDs tied at thresh.
    if (tid == 0) {
      s_prefix = 0u;
      s_rem_k = eq_needed;
    }
    __syncthreads();
    for (int pass = 0; pass < 4; ++pass) {
      s_hist[tid] = 0u;
      __syncthreads();
      const uint32_t pfx = s_prefix;
      const uint32_t mask = masks[pass];
      const int shift = shifts[pass];
      for (int i = tid; i < n; i += 256) {
        if (cand_keys[i] == thresh) {
          const uint32_t idu = static_cast<uint32_t>(cand_ids[i]);
          if ((idu & mask) == pfx) atomicAdd(&s_hist[(idu >> shift) & 0xFFu], 1u);
        }
      }
      __syncthreads();
      if (tid == 0) {
        int rem = s_rem_k;
        uint32_t chosen = 0u;
        for (int bin = 0; bin < 256; ++bin) {
          const int c = static_cast<int>(s_hist[bin]);
          if (rem <= c) {
            chosen = static_cast<uint32_t>(bin);
            break;
          }
          rem -= c;
        }
        s_prefix |= (chosen << shift);
        s_rem_k = rem;
      }
      __syncthreads();
    }
    const uint32_t id_cut = s_prefix;
    for (int i = tid; i < n; i += 256) {
      if (cand_keys[i] == thresh && static_cast<uint32_t>(cand_ids[i]) <= id_cut) {
        const int pos = atomicAdd(&s_gt_count, 1);
        if (pos < k_blocks) s_blocks[pos] = cand_ids[i];
      }
    }
    __syncthreads();
  }

  for (int i = k_blocks + tid; i < kDsaMaxSelectedBlocks; i += 256) s_blocks[i] = 0x7fffffff;
  __syncthreads();
  for (int k = 2; k <= kDsaMaxSelectedBlocks; k <<= 1) {
    for (int j = k >> 1; j > 0; j >>= 1) {
      for (int i = tid; i < kDsaMaxSelectedBlocks; i += 256) {
        const int other = i ^ j;
        if (other > i) {
          const int a = s_blocks[i], b = s_blocks[other];
          if ((i & k) == 0 ? a > b : a < b) {
            s_blocks[i] = b;
            s_blocks[other] = a;
          }
        }
      }
      __syncthreads();
    }
  }
  for (int i = tid; i < k_blocks; i += 256) {
    const int first = s_blocks[i] * kpool;
    int* out = out_sel_indices + i * kpool;
    if (kpool == 4 && (reinterpret_cast<uintptr_t>(out) & 15u) == 0u) {
      *reinterpret_cast<int4*>(out) = make_int4(first, first + 1, first + 2, first + 3);
    } else {
      for (int p = 0; p < kpool; ++p) out[p] = first + p;
    }
  }
  for (int p = tid; p < eff_tail; p += 256) out_sel_indices[k_blocks * kpool + p] = eff_blocks * kpool + p;
  if (tid == 0 && out_n_sel) *out_n_sel = k_blocks * kpool + eff_tail;
}

// Step 4b (gated dense overflow fallback): runs exact single-block 4-pass radix + DsaExpandTopK ONLY when
// scratch->sample_overflow != 0. Returns immediately in normal runs. Grid: (1), Block: 256.
__global__ void __launch_bounds__(256) Glm5NextDsaTopKOverflowFallbackKernel(
    const float* __restrict__ block_scores_b, int n_blocks, int kpool, int k_blocks, int tail,
    int always_select_tail, Glm5NextDsaRadixScratch* __restrict__ scratch,
    int* __restrict__ out_sel_indices, int* __restrict__ out_n_sel, const int* __restrict__ pos0_dev = nullptr) {
  if (scratch->sample_overflow == 0) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int eff_blocks = (pos0_dev != nullptr) ? ((*pos0_dev + 1) / kpool) : n_blocks;
  const int eff_tail = (pos0_dev != nullptr) ? (always_select_tail ? ((*pos0_dev + 1) % kpool) : 0) : tail;
  if (eff_blocks <= k_blocks || k_blocks == 0) {
    const int start = k_blocks == 0 ? eff_blocks * kpool : 0;
    const int count = eff_blocks * kpool + eff_tail - start;
    for (int i = tid; i < count; i += 256) out_sel_indices[i] = start + i;
    if (tid == 0 && out_n_sel) *out_n_sel = count;
    return;
  }

  __shared__ unsigned s_hist[256];
  __shared__ int s_blocks[kDsaMaxSelectedBlocks];
  __shared__ uint32_t s_prefix;
  __shared__ int s_rem_k;
  __shared__ int s_gt_count;
  if (tid == 0) {
    s_prefix = 0u;
    s_rem_k = k_blocks;
    s_gt_count = 0;
  }
  __syncthreads();

  const uint32_t masks[4] = {0x00000000u, 0xFF000000u, 0xFFFF0000u, 0xFFFFFF00u};
  const int shifts[4] = {24, 16, 8, 0};
  for (int pass = 0; pass < 4; ++pass) {
    s_hist[tid] = 0u;
    __syncthreads();
    const uint32_t pfx = s_prefix;
    const uint32_t mask = masks[pass];
    const int shift = shifts[pass];
    for (int b = tid; b < eff_blocks; b += 256) {
      const uint32_t key = DsaFloatToOrderKey(block_scores_b[b]);
      if ((key & mask) == pfx) atomicAdd(&s_hist[(key >> shift) & 0xFFu], 1u);
    }
    __syncthreads();
    if (tid == 0) {
      int rem = s_rem_k;
      uint32_t chosen = 0u;
      for (int bin = 255; bin >= 0; --bin) {
        const int c = static_cast<int>(s_hist[bin]);
        if (rem <= c) {
          chosen = static_cast<uint32_t>(bin);
          break;
        }
        rem -= c;
      }
      s_prefix |= (chosen << shift);
      s_rem_k = rem;
    }
    __syncthreads();
  }
  const uint32_t thresh = s_prefix;
  for (int b = tid; b < eff_blocks; b += 256) {
    if (DsaFloatToOrderKey(block_scores_b[b]) > thresh) {
      const int pos = atomicAdd(&s_gt_count, 1);
      if (pos < k_blocks) s_blocks[pos] = b;
    }
  }
  __syncthreads();
  DsaExpandTopK(block_scores_b, eff_blocks, k_blocks, kpool, eff_tail, thresh, min(s_gt_count, k_blocks), s_blocks,
                out_sel_indices, out_n_sel);
}

// ---------------------------------------------------------------------------
// Batched MLA/DSA prefill kernels (read W_uk/W_uv 16x fewer times, 1-launch kpool + causal attention, SCRATCH=0)
// ---------------------------------------------------------------------------

// Batched incremental kpool=4 block compression across all touched blocks [pos0/kpool .. (pos0+T-1)/kpool] in 1 launch!
// Updates slot.idx_kpool_bf16[blk] for every touched block and writes the final block's raw rows into idx_tail_k/gate.
// Grid: (last_blk - first_blk + 1) blocks, Block: 128 threads.
__global__ void __launch_bounds__(128) Glm5NextDsaUpdateKpoolBatchKernel(
    const float* __restrict__ new_k_txd, const float* __restrict__ new_gate_txd,
    const float* __restrict__ ape_pxd, int pos0, int T, int kpool, int dim,
    float* __restrict__ tail_k_pxd, float* __restrict__ tail_gate_pxd,
    uint16_t* __restrict__ kpool_bf16_bxd,
    uint16_t* const* __restrict__ kpool_segs = nullptr, const int32_t* __restrict__ page_ids = nullptr,
    int blk_shift = 0) {
  if (T <= 0 || dim <= 0 || kpool <= 0 || kpool > kDsaMaxKpool) return;
  const int first_blk = pos0 / kpool;
  const int last_pos = pos0 + T - 1;
  const int last_blk = last_pos / kpool;
  const int blk = first_blk + static_cast<int>(blockIdx.x);
  if (blk > last_blk) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int blk_start = blk * kpool;
  const int blk_end = ((blk_start + kpool) <= (pos0 + T)) ? (blk_start + kpool) : (pos0 + T);
  const int count = blk_end - blk_start;
  uint16_t* dst = Glm5NextResolveKpoolMut(kpool_bf16_bxd, kpool_segs, page_ids, blk, kpool, dim, blk_shift);

  for (int d = tid; d < dim; d += 128) {
    float max_l = -1e30f;
    for (int p = 0; p < count; ++p) {
      const int pos = blk_start + p;
      const float gv = (pos < pos0) ? tail_gate_pxd[static_cast<size_t>(p) * dim + d]
                                    : new_gate_txd[static_cast<size_t>(pos - pos0) * dim + d];
      const float av = ape_pxd ? ape_pxd[static_cast<size_t>(p) * dim + d] : 0.0f;
      const float lg = gv + av;
      if (lg > max_l) max_l = lg;
    }
    float sum_e = 0.0f;
    for (int p = 0; p < count; ++p) {
      const int pos = blk_start + p;
      const float gv = (pos < pos0) ? tail_gate_pxd[static_cast<size_t>(p) * dim + d]
                                    : new_gate_txd[static_cast<size_t>(pos - pos0) * dim + d];
      const float av = ape_pxd ? ape_pxd[static_cast<size_t>(p) * dim + d] : 0.0f;
      const float e = expf((gv + av) - max_l);
      if (isfinite(e)) sum_e += e;
    }
    float acc = 0.0f;
    if (sum_e > 0.0f && isfinite(sum_e)) {
      const float inv_sum = 1.0f / sum_e;
      for (int p = 0; p < count; ++p) {
        const int pos = blk_start + p;
        const float kv = (pos < pos0) ? tail_k_pxd[static_cast<size_t>(p) * dim + d]
                                      : new_k_txd[static_cast<size_t>(pos - pos0) * dim + d];
        const float gv = (pos < pos0) ? tail_gate_pxd[static_cast<size_t>(p) * dim + d]
                                      : new_gate_txd[static_cast<size_t>(pos - pos0) * dim + d];
        const float av = ape_pxd ? ape_pxd[static_cast<size_t>(p) * dim + d] : 0.0f;
        const float prob = expf((gv + av) - max_l) * inv_sum;
        if (isfinite(prob)) acc = fmaf(prob, kv, acc);
      }
    }
    dst[d] = DsaF32ToBf16(acc);
  }
}

// Updates rolling tail_k/tail_gate for the final block after Glm5NextDsaUpdateKpoolBatchKernel.
// Grid: 1 block, Block: 128 threads.
__global__ void __launch_bounds__(128) Glm5NextDsaSaveTailKernel(
    const float* __restrict__ new_k_txd, const float* __restrict__ new_gate_txd,
    int pos0, int T, int kpool, int dim,
    float* __restrict__ tail_k_pxd, float* __restrict__ tail_gate_pxd) {
  if (T <= 0 || dim <= 0 || kpool <= 0 || kpool > kDsaMaxKpool) return;
  const int last_pos = pos0 + T - 1;
  const int last_blk = last_pos / kpool;
  const int blk_start = last_blk * kpool;
  const int count = last_pos - blk_start + 1;
  const int tid = static_cast<int>(threadIdx.x);
  for (int p = 0; p < count; ++p) {
    const int pos = blk_start + p;
    if (pos >= pos0) {
      const size_t src_off = static_cast<size_t>(pos - pos0) * static_cast<size_t>(dim);
      const size_t dst_off = static_cast<size_t>(p) * static_cast<size_t>(dim);
      for (int d = tid; d < dim; d += 128) {
        tail_k_pxd[dst_off + d] = new_k_txd[src_off + d];
        tail_gate_pxd[dst_off + d] = new_gate_txd[src_off + d];
      }
    }
  }
}

// 16-token register-tiled batched F16 W_uk absorb: q_abs[T, nh, R] = q[T, nh, Dq] @ W_uk[nh, Dq, R].
// Reads each W_uk element ONCE per 16 tokens (16x less DRAM bandwidth than per-token decode; SCRATCH=0).
// Grid: (ceil(R / 128), ceil(T / 16), nh), Block: 128 threads.
__global__ void __launch_bounds__(128) Glm5NextMlaAbsorbQBatchF16Kernel(
    const float* __restrict__ q_txnhxd, const __half* __restrict__ w_uk_nhxdxr,
    int T, int n_heads, int qk_dim, int kv_lora_rank, float* __restrict__ out_qabs_txnhxr) {
  const int r = static_cast<int>(blockIdx.x) * 128 + static_cast<int>(threadIdx.x);
  const int t0 = static_cast<int>(blockIdx.y) * 16;
  const int h = static_cast<int>(blockIdx.z);
  if (t0 >= T || h >= n_heads || qk_dim <= 0 || qk_dim > kMlaMaxHeadDim) return;

  const int nt = ((t0 + 16) <= T) ? 16 : (T - t0);
  __shared__ float s_q[16 * kMlaMaxHeadDim];
  const int tid = static_cast<int>(threadIdx.x);
  for (int i = tid; i < nt * qk_dim; i += 128) {
    const int lt = i / qk_dim;
    const int d = i - lt * qk_dim;
    const size_t q_off =
        (static_cast<size_t>(t0 + lt) * static_cast<size_t>(n_heads) + static_cast<size_t>(h)) *
            static_cast<size_t>(qk_dim) +
        static_cast<size_t>(d);
    s_q[lt * qk_dim + d] = q_txnhxd[q_off];
  }
  __syncthreads();

  if (r >= kv_lora_rank) return;
  const __half* wuk =
      w_uk_nhxdxr + static_cast<size_t>(h) * static_cast<size_t>(qk_dim) * static_cast<size_t>(kv_lora_rank);
  float acc[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) acc[i] = 0.0f;

  for (int d = 0; d < qk_dim; ++d) {
    const float w = __half2float(wuk[static_cast<size_t>(d) * static_cast<size_t>(kv_lora_rank) + static_cast<size_t>(r)]);
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      if (i < nt) acc[i] = fmaf(s_q[i * qk_dim + d], w, acc[i]);
    }
  }
  for (int i = 0; i < nt; ++i) {
    const size_t dst_off =
        (static_cast<size_t>(t0 + i) * static_cast<size_t>(n_heads) + static_cast<size_t>(h)) *
            static_cast<size_t>(kv_lora_rank) +
        static_cast<size_t>(r);
    out_qabs_txnhxr[dst_off] = acc[i];
  }
}

// Batched causal latent MLA attention (when pos0 + T <= index_topk): attends over [0..pos0+t] in 1 launch!
// Grid: (nh, T), Block: 256 threads (register-resident qa0/qa1 + ol0/ol1, SCRATCH=0).
__global__ void __launch_bounds__(256) Glm5NextMlaPrefillCausalLatentKernel(
    const float* __restrict__ qabs_txnhxr, const uint8_t* __restrict__ c_kv_fp8,
    const float* __restrict__ c_kv_scales, int pos0, int T, int n_heads, int qk_dim, int kv_lora_rank,
    float* __restrict__ out_olat_txnhxr,
    uint8_t* const* __restrict__ fp8_segs = nullptr, float* const* __restrict__ sc_segs = nullptr,
    const int32_t* __restrict__ page_ids = nullptr, int pos_shift = 0) {
  const int h = static_cast<int>(blockIdx.x);
  const int t = static_cast<int>(blockIdx.y);
  if (h >= n_heads || t >= T || kv_lora_rank <= 0 || kv_lora_rank > kMlaMaxLoraRank) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const float scale = rsqrtf(static_cast<float>(qk_dim));
  const int seq_len = pos0 + t + 1;

  __shared__ float s_red[8];
  __shared__ float s_m_prev;
  __shared__ float s_l_prev;
  __shared__ float s_alpha;
  __shared__ float s_prob;

  const size_t row_off =
      (static_cast<size_t>(t) * static_cast<size_t>(n_heads) + static_cast<size_t>(h)) * static_cast<size_t>(kv_lora_rank);
  const bool has0 = (tid < kv_lora_rank);
  const bool has1 = ((tid + 256) < kv_lora_rank);
  const float qa0 = has0 ? qabs_txnhxr[row_off + tid] : 0.0f;
  const float qa1 = has1 ? qabs_txnhxr[row_off + tid + 256] : 0.0f;

  if (tid == 0) {
    s_m_prev = -1e30f;
    s_l_prev = 0.0f;
  }
  __syncthreads();

  float ol0 = 0.0f, ol1 = 0.0f;
  for (int tok = 0; tok < seq_len; ++tok) {
    const auto kv_row = Glm5NextResolveKvRow(c_kv_fp8, c_kv_scales, fp8_segs, sc_segs,
                                            page_ids, pos_shift, tok, kv_lora_rank);
    const float sc = *kv_row.scale;
    const uint8_t* row_fp8 = kv_row.fp8;
    float cv0 = 0.0f, cv1 = 0.0f;
    float dot = 0.0f;
    if (has0) {
      cv0 = DevE4m3FnToF32(row_fp8[tid]) * sc;
      dot = fmaf(qa0, cv0, dot);
    }
    if (has1) {
      cv1 = DevE4m3FnToF32(row_fp8[tid + 256]) * sc;
      dot = fmaf(qa1, cv1, dot);
    }
    dot = MlaWarpReduceSumF(dot);
    if (lane == 0) s_red[warp] = dot;
    __syncthreads();

    if (tid == 0) {
      float sum = 0.0f;
      for (int w = 0; w < 8; ++w) sum += s_red[w];
      const float score = sum * scale;
      const float m_new = fmaxf(score, s_m_prev);
      const float alpha = (s_l_prev > 0.0f) ? expf(s_m_prev - m_new) : 0.0f;
      const float p = expf(score - m_new);
      s_alpha = alpha;
      s_prob = p;
      s_m_prev = m_new;
      s_l_prev = fmaf(s_l_prev, alpha, p);
    }
    __syncthreads();

    const float alpha = s_alpha;
    const float p = s_prob;
    if (has0) ol0 = fmaf(p, cv0, ol0 * alpha);
    if (has1) ol1 = fmaf(p, cv1, ol1 * alpha);
  }

  const float inv_l = 1.0f / s_l_prev;
  if (has0) out_olat_txnhxr[row_off + tid] = ol0 * inv_l;
  if (has1) out_olat_txnhxr[row_off + tid + 256] = ol1 * inv_l;
}

// Sparse latent MLA attention for one token t using pre-absorbed q_abs[h, R] (used during prefill past index_topk).
// Grid: nh blocks, Block: 256 threads (SCRATCH=0).
__global__ void __launch_bounds__(256) Glm5NextMlaSparseLatentOneKernel(
    const float* __restrict__ qabs_nhxr, const uint8_t* __restrict__ c_kv_fp8,
    const float* __restrict__ c_kv_scales, const int* __restrict__ selected_indices, const int* __restrict__ d_n_sel,
    int n_heads, int qk_dim, int kv_lora_rank, float* __restrict__ out_olat_nhxr,
    uint8_t* const* __restrict__ fp8_segs = nullptr, float* const* __restrict__ sc_segs = nullptr,
    const int32_t* __restrict__ page_ids = nullptr, int pos_shift = 0) {
  const int h = static_cast<int>(blockIdx.x);
  const int n_sel = *d_n_sel;
  if (h >= n_heads || n_sel <= 0 || kv_lora_rank <= 0 || kv_lora_rank > kMlaMaxLoraRank) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const float scale = rsqrtf(static_cast<float>(qk_dim));

  __shared__ float s_red[8];
  __shared__ float s_m_prev;
  __shared__ float s_l_prev;
  __shared__ float s_alpha;
  __shared__ float s_prob;

  const size_t row_off = static_cast<size_t>(h) * static_cast<size_t>(kv_lora_rank);
  const bool has0 = (tid < kv_lora_rank);
  const bool has1 = ((tid + 256) < kv_lora_rank);
  const float qa0 = has0 ? qabs_nhxr[row_off + tid] : 0.0f;
  const float qa1 = has1 ? qabs_nhxr[row_off + tid + 256] : 0.0f;

  if (tid == 0) {
    s_m_prev = -1e30f;
    s_l_prev = 0.0f;
  }
  __syncthreads();

  float ol0 = 0.0f, ol1 = 0.0f;
  for (int s = 0; s < n_sel; ++s) {
    const int tok = selected_indices[s];
    const auto kv_row = Glm5NextResolveKvRow(c_kv_fp8, c_kv_scales, fp8_segs, sc_segs,
                                            page_ids, pos_shift, tok, kv_lora_rank);
    const float sc = *kv_row.scale;
    const uint8_t* row_fp8 = kv_row.fp8;
    float cv0 = 0.0f, cv1 = 0.0f;
    float dot = 0.0f;
    if (has0) {
      cv0 = DevE4m3FnToF32(row_fp8[tid]) * sc;
      dot = fmaf(qa0, cv0, dot);
    }
    if (has1) {
      cv1 = DevE4m3FnToF32(row_fp8[tid + 256]) * sc;
      dot = fmaf(qa1, cv1, dot);
    }
    dot = MlaWarpReduceSumF(dot);
    if (lane == 0) s_red[warp] = dot;
    __syncthreads();

    if (tid == 0) {
      float sum = 0.0f;
      for (int w = 0; w < 8; ++w) sum += s_red[w];
      const float score = sum * scale;
      const float m_new = fmaxf(score, s_m_prev);
      const float alpha = (s_l_prev > 0.0f) ? expf(s_m_prev - m_new) : 0.0f;
      const float p = expf(score - m_new);
      s_alpha = alpha;
      s_prob = p;
      s_m_prev = m_new;
      s_l_prev = fmaf(s_l_prev, alpha, p);
    }
    __syncthreads();

    const float alpha = s_alpha;
    const float p = s_prob;
    if (has0) ol0 = fmaf(p, cv0, ol0 * alpha);
    if (has1) ol1 = fmaf(p, cv1, ol1 * alpha);
  }

  const float inv_l = 1.0f / s_l_prev;
  if (has0) out_olat_nhxr[row_off + tid] = ol0 * inv_l;
  if (has1) out_olat_nhxr[row_off + tid + 256] = ol1 * inv_l;
}

// 8-token register-tiled batched F16 W_uv unabsorb: out[T, nh, Dv] = o_lat[T, nh, R] @ W_uv[nh, Dv, R]^T.
// Stages o_lat[nt, R] in full FP32 (alignas(16), 16 KiB LDS -> zero FP16 truncation & coalesced float4 loads, SCRATCH=0).
// Grid: (ceil(Dv / 8), ceil(T / 8), nh), Block: 256 threads (8 warps).
__global__ void __launch_bounds__(256) Glm5NextMlaUnabsorbVBatchF16Kernel(
    const float* __restrict__ olat_txnhxr, const __half* __restrict__ w_uv_nhxdvxr,
    int T, int n_heads, int v_dim, int kv_lora_rank, float* __restrict__ out_txnhxdv) {
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int dv = static_cast<int>(blockIdx.x) * 8 + warp;
  const int t0 = static_cast<int>(blockIdx.y) * 8;
  const int h = static_cast<int>(blockIdx.z);
  if (t0 >= T || h >= n_heads || kv_lora_rank <= 0 || kv_lora_rank > kMlaMaxLoraRank) return;

  const int nt = ((t0 + 8) <= T) ? 8 : (T - t0);
  alignas(16) __shared__ float s_o[8 * kMlaMaxLoraRank];
  const int tid = static_cast<int>(threadIdx.x);
  for (int i = tid; i < nt * kv_lora_rank; i += 256) {
    const int lt = i / kv_lora_rank;
    const int r = i - lt * kv_lora_rank;
    const size_t src_off =
        (static_cast<size_t>(t0 + lt) * static_cast<size_t>(n_heads) + static_cast<size_t>(h)) *
            static_cast<size_t>(kv_lora_rank) +
        static_cast<size_t>(r);
    s_o[lt * kv_lora_rank + r] = olat_txnhxr[src_off];
  }
  __syncthreads();

  if (dv >= v_dim) return;
  const __half* wrow = w_uv_nhxdvxr +
                       (static_cast<size_t>(h) * static_cast<size_t>(v_dim) + static_cast<size_t>(dv)) *
                           static_cast<size_t>(kv_lora_rank);
  float acc[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) acc[i] = 0.0f;

  if ((kv_lora_rank & 3) == 0) {
    const int n4 = kv_lora_rank >> 2;
    const uint2* wr4 = reinterpret_cast<const uint2*>(wrow);
    for (int k = lane; k < n4; k += 32) {
      const uint2 rw = wr4[k];
      const float2 w01 = __half22float2(*reinterpret_cast<const __half2*>(&rw.x));
      const float2 w23 = __half22float2(*reinterpret_cast<const __half2*>(&rw.y));
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        if (i < nt) {
          const float4 ov = reinterpret_cast<const float4*>(s_o + i * kv_lora_rank)[k];
          acc[i] = fmaf(ov.x, w01.x, fmaf(ov.y, w01.y, fmaf(ov.z, w23.x, fmaf(ov.w, w23.y, acc[i]))));
        }
      }
    }
  } else {
    for (int r = lane; r < kv_lora_rank; r += 32) {
      const float wv = __half2float(wrow[r]);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        if (i < nt) acc[i] = fmaf(s_o[i * kv_lora_rank + r], wv, acc[i]);
      }
    }
  }

  for (int i = 0; i < nt; ++i) {
    const float sum = MlaWarpReduceSumF(acc[i]);
    if (lane == 0) {
      const size_t dst_off =
          (static_cast<size_t>(t0 + i) * static_cast<size_t>(n_heads) + static_cast<size_t>(h)) *
              static_cast<size_t>(v_dim) +
          static_cast<size_t>(dv);
      out_txnhxdv[dst_off] = sum;
    }
  }
}

// ---------------------------------------------------------------------------
// Wave32 WMMA MLA/DSA prefill turbo kernels (FlashMLA + WMMA absorb/unabsorb + batched DSA scoring/top-K!)
// ---------------------------------------------------------------------------

// Wave32 FP16 WMMA W_uk absorb: q_abs[T, nh, R] = q[T, nh, Dq] @ W_uk[nh, Dq, R] (requires Dq % 16 == 0, R % 64 == 0).
// Grid: (R / 64, ceil(T / 32), nh), Block: 128 threads (4 waves, each wave owns 32x16 output tile). SCRATCH=0.
__global__ void __launch_bounds__(128) Glm5NextMlaAbsorbQWmmaKernel(
    const float* __restrict__ q_txnhxd, const __half* __restrict__ w_uk_nhxdxr,
    int T, int n_heads, int qk_dim, int kv_lora_rank, float* __restrict__ out_qabs_txnhxr) {
#if defined(__HIP_DEVICE_COMPILE__)
  using F16x16 = _Float16 __attribute__((ext_vector_type(16)));
  using F32x8 = float __attribute__((ext_vector_type(8)));

  const int r0 = static_cast<int>(blockIdx.x) * 64;
  const int t0 = static_cast<int>(blockIdx.y) * 32;
  const int h = static_cast<int>(blockIdx.z);
  if (r0 >= kv_lora_rank || t0 >= T || h >= n_heads) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int row0 = lane >> 4;
  const int col16 = lane & 15;
  const int nt = ((t0 + 32) <= T) ? 32 : (T - t0);

  __shared__ _Float16 s_q[32 * 16];   // 1 KiB
  __shared__ _Float16 s_w[16 * 64];   // 2 KiB

  const __half* wuk =
      w_uk_nhxdxr + static_cast<size_t>(h) * static_cast<size_t>(qk_dim) * static_cast<size_t>(kv_lora_rank);
  F32x8 acc0 = {}, acc1 = {};

  for (int k0 = 0; k0 < qk_dim; k0 += 16) {
    for (int i = tid; i < 32 * 16; i += 128) {
      const int lt = i >> 4;
      const int lk = i & 15;
      if (lt < nt) {
        const size_t q_off =
            (static_cast<size_t>(t0 + lt) * static_cast<size_t>(n_heads) + static_cast<size_t>(h)) *
                static_cast<size_t>(qk_dim) +
            static_cast<size_t>(k0 + lk);
        s_q[i] = static_cast<_Float16>(q_txnhxd[q_off]);
      } else {
        s_q[i] = static_cast<_Float16>(0.0f);
      }
    }
    for (int i = tid; i < 16 * 64; i += 128) {
      const int lk = i >> 6;
      const int lr = i & 63;
      const __half hv = wuk[static_cast<size_t>(k0 + lk) * static_cast<size_t>(kv_lora_rank) + static_cast<size_t>(r0 + lr)];
      s_w[i] = *reinterpret_cast<const _Float16*>(&hv);
    }
    __syncthreads();

    F16x16 a0, a1, b;
    const int wr = warp * 16 + col16;
#pragma unroll
    for (int k = 0; k < 16; ++k) {
      a0[k] = s_q[col16 * 16 + k];
      a1[k] = s_q[(16 + col16) * 16 + k];
      b[k] = s_w[k * 64 + wr];
    }
    acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b, acc0);
    acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b, acc1);
    __syncthreads();
  }

  const int r = r0 + warp * 16 + col16;
#pragma unroll
  for (int z = 0; z < 8; ++z) {
    const int lt0 = row0 + 2 * z;
    const int lt1 = 16 + lt0;
    if (lt0 < nt) {
      const size_t dst =
          (static_cast<size_t>(t0 + lt0) * static_cast<size_t>(n_heads) + static_cast<size_t>(h)) *
              static_cast<size_t>(kv_lora_rank) +
          static_cast<size_t>(r);
      out_qabs_txnhxr[dst] = acc0[z];
    }
    if (lt1 < nt) {
      const size_t dst =
          (static_cast<size_t>(t0 + lt1) * static_cast<size_t>(n_heads) + static_cast<size_t>(h)) *
              static_cast<size_t>(kv_lora_rank) +
          static_cast<size_t>(r);
      out_qabs_txnhxr[dst] = acc1[z];
    }
  }
#endif
}

// Wave32 FP16 WMMA W_uv unabsorb (64x64 tile, float4/uint4 vectorized loads -> 2x fewer w_uv reads & 8x fewer load ops!):
// out[T, nh, Dv] = o_lat[T, nh, R] @ W_uv[nh, Dv, R]^T (requires R%16==0, Dv%64==0).
// Grid: (Dv / 64, ceil(T / 64), nh), Block: 128 threads (4 waves, each wave owns 64x16 output tile). SCRATCH=0.
__global__ void __launch_bounds__(128) Glm5NextMlaUnabsorbVWmmaKernel(
    const float* __restrict__ olat_txnhxr, const __half* __restrict__ w_uv_nhxdvxr,
    int T, int n_heads, int v_dim, int kv_lora_rank, float* __restrict__ out_txnhxdv) {
#if defined(__HIP_DEVICE_COMPILE__)
  using F16x16 = _Float16 __attribute__((ext_vector_type(16)));
  using F32x8 = float __attribute__((ext_vector_type(8)));

  const int dv0 = static_cast<int>(blockIdx.x) * 64;
  const int t0 = static_cast<int>(blockIdx.y) * 64;
  const int h = static_cast<int>(blockIdx.z);
  if (dv0 >= v_dim || t0 >= T || h >= n_heads) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int row0 = lane >> 4;
  const int col16 = lane & 15;
  const int nt = ((t0 + 64) <= T) ? 64 : (T - t0);

  alignas(16) __shared__ _Float16 s_o[64 * 16];  // 2 KiB
  alignas(16) __shared__ _Float16 s_w[64 * 16];  // 2 KiB

  const __half* wuv =
      w_uv_nhxdvxr + static_cast<size_t>(h) * static_cast<size_t>(v_dim) * static_cast<size_t>(kv_lora_rank);
  F32x8 acc[4] = {};

#pragma nounroll
  for (int k0 = 0; k0 < kv_lora_rank; k0 += 16) {
#pragma unroll
    for (int i = tid; i < 64 * 4; i += 128) {
      const int lt = i >> 2;
      const int lk4 = (i & 3) << 2;
      if (lt < nt) {
        const size_t o_off =
            (static_cast<size_t>(t0 + lt) * static_cast<size_t>(n_heads) + static_cast<size_t>(h)) *
                static_cast<size_t>(kv_lora_rank) +
            static_cast<size_t>(k0 + lk4);
        const float4 ov = *reinterpret_cast<const float4*>(olat_txnhxr + o_off);
        const __half2 h01 = __floats2half2_rn(ov.x, ov.y);
        const __half2 h23 = __floats2half2_rn(ov.z, ov.w);
        *reinterpret_cast<uint2*>(&s_o[lt * 16 + lk4]) = make_uint2(*reinterpret_cast<const uint32_t*>(&h01),
                                                                    *reinterpret_cast<const uint32_t*>(&h23));
      } else {
        *reinterpret_cast<uint2*>(&s_o[lt * 16 + lk4]) = make_uint2(0u, 0u);
      }
    }
    {
      const int ldv = tid >> 1;
      const int lk8 = (tid & 1) << 3;
      *reinterpret_cast<uint4*>(&s_w[ldv * 16 + lk8]) = *reinterpret_cast<const uint4*>(
          wuv + static_cast<size_t>(dv0 + ldv) * static_cast<size_t>(kv_lora_rank) + static_cast<size_t>(k0 + lk8));
    }
    __syncthreads();

    F16x16 b;
    const int wdv = warp * 16 + col16;
    {
      uint4* bp = reinterpret_cast<uint4*>(&b);
      const uint4* sw4 = reinterpret_cast<const uint4*>(&s_w[wdv * 16]);
      bp[0] = sw4[0];
      bp[1] = sw4[1];
    }
#pragma unroll
    for (int rm = 0; rm < 4; ++rm) {
      F16x16 a;
      uint4* ap = reinterpret_cast<uint4*>(&a);
      const uint4* so4 = reinterpret_cast<const uint4*>(&s_o[(rm * 16 + col16) * 16]);
      ap[0] = so4[0];
      ap[1] = so4[1];
      acc[rm] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, acc[rm]);
    }
    __syncthreads();
  }

  const int dv = dv0 + warp * 16 + col16;
#pragma unroll
  for (int rm = 0; rm < 4; ++rm) {
#pragma unroll
    for (int z = 0; z < 8; ++z) {
      const int lt = rm * 16 + row0 + 2 * z;
      if (lt < nt) {
        const size_t dst =
            (static_cast<size_t>(t0 + lt) * static_cast<size_t>(n_heads) + static_cast<size_t>(h)) *
                static_cast<size_t>(v_dim) +
            static_cast<size_t>(dv);
        out_txnhxdv[dst] = acc[rm][z];
      }
    }
  }
#endif
}

// FlashMLA Wave32 BF16 WMMA causal latent prefill (Br=16 x Bc=32, bank-conflict-free stride 520, uint4 LDS/FP8
// loads, and 256-thread half-warp parallel exp2f softmax -> ~75 VGPRs, ZERO bank conflicts, SCRATCH=0!).
// Requires kv_lora_rank == 512. Grid: (nh, ceil(T / 16)), Block: 256 threads (8 waves).
__global__ void __launch_bounds__(256) Glm5NextMlaFlashCausalWmmaKernel(
    const float* __restrict__ qabs_txnhxr, const uint8_t* __restrict__ c_kv_fp8,
    const float* __restrict__ c_kv_scales, int pos0, int T, int n_heads, int qk_dim,
    float* __restrict__ out_olat_txnhxr,
    uint8_t* const* __restrict__ fp8_segs = nullptr, float* const* __restrict__ sc_segs = nullptr,
    const int32_t* __restrict__ page_ids = nullptr, int pos_shift = 0) {
#if defined(__HIP_DEVICE_COMPILE__)
  using Bf16x16 = short __attribute__((ext_vector_type(16)));
  using F32x8 = float __attribute__((ext_vector_type(8)));

  constexpr int R = 512;
  constexpr int kStride = R + 8;  // 520: 16-byte aligned (uint4) & zero 16-way LDS bank conflicts!
  constexpr int BR = 16;
  constexpr int BC = 32;
  constexpr float kLog2E = 1.4426950408889634f;
  const int h = static_cast<int>(blockIdx.x);
  const int t0 = static_cast<int>(blockIdx.y) * BR;
  if (h >= n_heads || t0 >= T) return;

  const int nt = ((t0 + BR) <= T) ? BR : (T - t0);
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int row0 = lane >> 4;
  const int col16 = lane & 15;
  const float scale = rsqrtf(static_cast<float>(qk_dim));

  alignas(16) __shared__ uint16_t s_q[BR * kStride];   // 16.64 KiB
  alignas(16) __shared__ uint16_t s_kv[BC * kStride];  // 33.28 KiB
  alignas(16) __shared__ float s_S_part[4 * BR * BC];  //  8.19 KiB
  alignas(16) __shared__ uint16_t s_P[BR * BC];        //  1.02 KiB
  __shared__ float s_m[BR];
  __shared__ float s_l[BR];
  __shared__ float s_alpha[BR];

  // Stage Br=16 query rows into padded s_q ONCE (4 floats -> 4 BF16 per thread).
  for (int i = tid; i < BR * (R / 4); i += 256) {
    const int lt = i >> 7;
    const int r = (i & 127) << 2;
    uint2* dst2 = reinterpret_cast<uint2*>(&s_q[lt * kStride + r]);
    if (lt < nt) {
      const size_t qoff =
          (static_cast<size_t>(t0 + lt) * static_cast<size_t>(n_heads) + static_cast<size_t>(h)) * static_cast<size_t>(R) +
          static_cast<size_t>(r);
      const float4 qv = *reinterpret_cast<const float4*>(qabs_txnhxr + qoff);
      const uint32_t b01 = static_cast<uint32_t>(DsaF32ToBf16(qv.x)) | (static_cast<uint32_t>(DsaF32ToBf16(qv.y)) << 16);
      const uint32_t b23 = static_cast<uint32_t>(DsaF32ToBf16(qv.z)) | (static_cast<uint32_t>(DsaF32ToBf16(qv.w)) << 16);
      *dst2 = make_uint2(b01, b23);
    } else {
      *dst2 = make_uint2(0u, 0u);
    }
  }
  if (tid < BR) {
    s_m[tid] = -1e30f;
    s_l[tid] = 0.0f;
    s_alpha[tid] = 1.0f;
  }
  __syncthreads();

  F32x8 acc_o[4] = {};
  const int max_key = pos0 + t0 + nt - 1;
  const int wn = warp & 1;
  const int wk = warp >> 1;

  for (int k0 = 0; k0 <= max_key; k0 += BC) {
    const int nk = ((k0 + BC) <= (max_key + 1)) ? BC : (max_key + 1 - k0);
    // Coalesced 8-byte (uint2 = 8 FP8) decode -> uint4 (8 BF16) LDS store into bank-conflict-free s_kv!
    for (int i = tid; i < BC * (R / 8); i += 256) {
      const int c = i >> 6;
      const int r = (i & 63) << 3;
      uint4* dst4 = reinterpret_cast<uint4*>(&s_kv[c * kStride + r]);
      if (c < nk) {
        const int tok = k0 + c;
        const auto kv_row = Glm5NextResolveKvRow(c_kv_fp8, c_kv_scales, fp8_segs, sc_segs,
                                                page_ids, pos_shift, tok, R);
        const float sc = *kv_row.scale;
        const uint2 raw = *reinterpret_cast<const uint2*>(kv_row.fp8 + r);
        const uint32_t lo = raw.x, hi = raw.y;
        const uint32_t p0 = static_cast<uint32_t>(DsaF32ToBf16(DevE4m3FnToF32(lo & 0xFFu) * sc)) |
                            (static_cast<uint32_t>(DsaF32ToBf16(DevE4m3FnToF32((lo >> 8) & 0xFFu) * sc)) << 16);
        const uint32_t p1 = static_cast<uint32_t>(DsaF32ToBf16(DevE4m3FnToF32((lo >> 16) & 0xFFu) * sc)) |
                            (static_cast<uint32_t>(DsaF32ToBf16(DevE4m3FnToF32(lo >> 24) * sc)) << 16);
        const uint32_t p2 = static_cast<uint32_t>(DsaF32ToBf16(DevE4m3FnToF32(hi & 0xFFu) * sc)) |
                            (static_cast<uint32_t>(DsaF32ToBf16(DevE4m3FnToF32((hi >> 8) & 0xFFu) * sc)) << 16);
        const uint32_t p3 = static_cast<uint32_t>(DsaF32ToBf16(DevE4m3FnToF32((hi >> 16) & 0xFFu) * sc)) |
                            (static_cast<uint32_t>(DsaF32ToBf16(DevE4m3FnToF32(hi >> 24) * sc)) << 16);
        *dst4 = make_uint4(p0, p1, p2, p3);
      } else {
        *dst4 = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    __syncthreads();

    // 1. S[16, 32] = Q[16, 512] @ K[32, 512]^T using 2x uint4 (ds_load_b128) zero-bank-conflict loads!
    F32x8 s_acc = {};
    const int k_begin = wk * 128;
    const int c_off = wn * 16 + col16;
    for (int kb = k_begin; kb < k_begin + 128; kb += 16) {
      Bf16x16 a, b;
      uint4* ap = reinterpret_cast<uint4*>(&a);
      uint4* bp = reinterpret_cast<uint4*>(&b);
      const uint4* sq4 = reinterpret_cast<const uint4*>(&s_q[col16 * kStride + kb]);
      const uint4* sk4 = reinterpret_cast<const uint4*>(&s_kv[c_off * kStride + kb]);
      ap[0] = sq4[0];
      ap[1] = sq4[1];
      bp[0] = sk4[0];
      bp[1] = sk4[1];
      s_acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, s_acc);
    }
#pragma unroll
    for (int z = 0; z < 8; ++z) {
      const int rr = row0 + 2 * z;
      s_S_part[(wk * BR + rr) * BC + c_off] = s_acc[z];
    }
    __syncthreads();

    // 2. 256-thread parallel online causal softmax (16 threads/row x 2 cols/thread, 1-cycle exp2f, zero row_s[32]!).
    {
      const int r = tid >> 4;
      const int c0 = tid & 15;
      const int c1 = c0 + 16;
      const int qpos = pos0 + t0 + r;
      float v0 = -1e30f;
      float v1 = -1e30f;
      if (r < nt && c0 < nk && (k0 + c0) <= qpos) {
        v0 = (s_S_part[(0 * BR + r) * BC + c0] + s_S_part[(1 * BR + r) * BC + c0] +
              s_S_part[(2 * BR + r) * BC + c0] + s_S_part[(3 * BR + r) * BC + c0]) *
             scale;
      }
      if (r < nt && c1 < nk && (k0 + c1) <= qpos) {
        v1 = (s_S_part[(0 * BR + r) * BC + c1] + s_S_part[(1 * BR + r) * BC + c1] +
              s_S_part[(2 * BR + r) * BC + c1] + s_S_part[(3 * BR + r) * BC + c1]) *
             scale;
      }
      float mx = fmaxf(v0, v1);
      mx = fmaxf(mx, __shfl_xor(mx, 8, 16));
      mx = fmaxf(mx, __shfl_xor(mx, 4, 16));
      mx = fmaxf(mx, __shfl_xor(mx, 2, 16));
      mx = fmaxf(mx, __shfl_xor(mx, 1, 16));

      if (r < nt && mx > -1e29f) {
        const float m_prev = s_m[r];
        const float m_new = fmaxf(m_prev, mx);
        const float alpha = (s_l[r] > 0.0f) ? exp2f((m_prev - m_new) * kLog2E) : 0.0f;
        const float p0 = (v0 > -1e29f) ? exp2f((v0 - m_new) * kLog2E) : 0.0f;
        const float p1 = (v1 > -1e29f) ? exp2f((v1 - m_new) * kLog2E) : 0.0f;
        s_P[r * BC + c0] = DsaF32ToBf16(p0);
        s_P[r * BC + c1] = DsaF32ToBf16(p1);
        float ps = p0 + p1;
        ps += __shfl_xor(ps, 8, 16);
        ps += __shfl_xor(ps, 4, 16);
        ps += __shfl_xor(ps, 2, 16);
        ps += __shfl_xor(ps, 1, 16);
        if (c0 == 0) {
          s_alpha[r] = alpha;
          s_m[r] = m_new;
          s_l[r] = fmaf(s_l[r], alpha, ps);
        }
      } else {
        s_P[r * BC + c0] = 0u;
        s_P[r * BC + c1] = 0u;
        if (c0 == 0) s_alpha[r] = 1.0f;
      }
    }
    __syncthreads();

    // 3. Rescale O by alpha and accumulate O[16, 512] += P[16, 32] @ V[32, 512] (uint4 P loads, conflict-free V!).
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
#pragma unroll
      for (int z = 0; z < 8; ++z) acc_o[ni][z] *= s_alpha[row0 + 2 * z];
    }
    for (int kb = 0; kb < BC; kb += 16) {
      Bf16x16 a;
      uint4* ap = reinterpret_cast<uint4*>(&a);
      const uint4* sp4 = reinterpret_cast<const uint4*>(&s_P[col16 * BC + kb]);
      ap[0] = sp4[0];
      ap[1] = sp4[1];
      // Four adjacent V columns share two 64-bit LDS loads + v_perm per key pair (abs-5 Rank 1, 0-ULP exact).
      const int col_base = warp * 64 + 4 * col16;
      Bf16x16 b[4];
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const auto* ptr = reinterpret_cast<const uint2*>(&s_kv[(kb + 2 * k) * kStride + col_base]);
        const uint2 ev = ptr[0], od = ptr[kStride / 4];
        reinterpret_cast<unsigned*>(&b[0])[k] = __builtin_amdgcn_perm(od.x, ev.x, 0x05040100u);
        reinterpret_cast<unsigned*>(&b[1])[k] = __builtin_amdgcn_perm(od.x, ev.x, 0x07060302u);
        reinterpret_cast<unsigned*>(&b[2])[k] = __builtin_amdgcn_perm(od.y, ev.y, 0x05040100u);
        reinterpret_cast<unsigned*>(&b[3])[k] = __builtin_amdgcn_perm(od.y, ev.y, 0x07060302u);
      }
#pragma unroll
      for (int ni = 0; ni < 4; ++ni) {
        acc_o[ni] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b[ni], acc_o[ni]);
      }
    }
    __syncthreads();
  }

  // Final normalize by 1 / l and write out_olat_txnhxr.
#pragma unroll
  for (int ni = 0; ni < 4; ++ni) {
    const int col_r = warp * 64 + 4 * col16 + ni;
#pragma unroll
    for (int z = 0; z < 8; ++z) {
      const int lt = row0 + 2 * z;
      if (lt < nt) {
        const float inv_l = (s_l[lt] > 0.0f) ? (1.0f / s_l[lt]) : 0.0f;
        const size_t dst =
            (static_cast<size_t>(t0 + lt) * static_cast<size_t>(n_heads) + static_cast<size_t>(h)) *
                static_cast<size_t>(R) +
            static_cast<size_t>(col_r);
        out_olat_txnhxr[dst] = acc_o[ni][z] * inv_l;
      }
    }
  }
#endif
}

// Batched-query (BQ=8) BF16 WMMA DSA Lightning Indexer scorer (index_n_heads == 32 && index_head_dim == 128):
// Loads each 64-block k_pool tile ONCE into register-resident Bf16x16 bk[8] and scores up to 8 consecutive queries
// (8x fewer k_pool DRAM reads at 8K-64K, 17.5 KiB LDS = 3 WGs/CU).
// Grid: (ceil(max_n_blocks / 64), ceil(qb / 8)), Block: 256 threads (8 waves). SCRATCH=0.
template <int BQ = 8>
__global__ void __launch_bounds__(256) Glm5NextDsaScoreBlocksWmmaBf16BatchedKernel(
    const float* __restrict__ q_idx_qxhxd, const float* __restrict__ weights_qxh,
    const uint16_t* __restrict__ k_pool_bf16_bxd, int qb, int pos0, int kpool,
    int max_n_blocks, size_t score_stride, float* __restrict__ out_scores_qxb,
    uint16_t* const* __restrict__ kpool_segs = nullptr, const int32_t* __restrict__ page_ids = nullptr,
    int blk_shift = 0) {
#if defined(__HIP_DEVICE_COMPILE__)
  static_assert(BQ >= 1 && BQ <= 16);
  using Bf16x16 = short __attribute__((ext_vector_type(16)));
  using F32x8 = float __attribute__((ext_vector_type(8)));

  constexpr int NH = 32;
  constexpr int D = 128;
  constexpr int kStride = D + 8;  // 136: 16B aligned & bank-conflict-free
  const int b0 = static_cast<int>(blockIdx.x) * 64;
  const int q0 = static_cast<int>(blockIdx.y) * BQ;
  if (q0 >= qb || b0 >= max_n_blocks) return;

  const int nq = ((q0 + BQ) <= qb) ? BQ : (qb - q0);
  const int max_seq_grp = pos0 + (q0 + nq - 1) + 1;
  const int max_blocks_grp = (max_seq_grp + kpool - 1) / kpool;
  if (b0 >= max_blocks_grp) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int row0 = lane >> 4;
  const int col16 = lane & 15;
  const int wh = warp >> 2;
  const int wb = warp & 3;
  const float inv_sqrt_d = rsqrtf(static_cast<float>(D));
  const float inv_sqrt_h = rsqrtf(static_cast<float>(NH));

  union SharedDsaScoreBuf {
    alignas(16) uint16_t k[64 * kStride];  // 17.41 KiB -> 3 WGs/CU!
    struct {
      alignas(16) uint16_t q[NH * kStride];  //  8.70 KiB
      alignas(16) float w[NH];               //  0.13 KiB
      alignas(16) float part[4 * 64];        //  1.02 KiB
    } qr;
  };
  alignas(16) __shared__ SharedDsaScoreBuf s_buf;

  // 1. Load 64-block k_pool tile ONCE into s_buf.k and hoist into register-resident Bf16x16 bk[8] (zero k LDS reads in Q loop!).
  for (int i = tid; i < 64 * (D / 8); i += 256) {
    const int lb = i >> 4;
    const int d8 = (i & 15) << 3;
    const int bg = b0 + lb;
    if (bg < max_blocks_grp) {
      *reinterpret_cast<uint4*>(&s_buf.k[lb * kStride + d8]) = *reinterpret_cast<const uint4*>(
          Glm5NextResolveKpool(k_pool_bf16_bxd, kpool_segs, page_ids, bg, kpool, D, blk_shift) + d8);
    } else {
      *reinterpret_cast<uint4*>(&s_buf.k[lb * kStride + d8]) = make_uint4(0u, 0u, 0u, 0u);
    }
  }
  __syncthreads();

  Bf16x16 bk[8];
#pragma unroll
  for (int kb = 0; kb < 8; ++kb) {
    uint4* bp = reinterpret_cast<uint4*>(&bk[kb]);
    const uint4* sk4 = reinterpret_cast<const uint4*>(&s_buf.k[(wb * 16 + col16) * kStride + kb * 16]);
    bp[0] = sk4[0];
    bp[1] = sk4[1];
  }
  __syncthreads();

  // 2. Score up to BQ queries reusing register-resident bk[8] and 9.85 KiB s_buf.qr!
  for (int iq = 0; iq < nq; ++iq) {
    const int q = q0 + iq;
    const int seq_len = pos0 + q + 1;
    const int n_blocks_q = (seq_len + kpool - 1) / kpool;
    if (b0 >= n_blocks_q) continue;

    const float* qq = q_idx_qxhxd + static_cast<size_t>(q) * static_cast<size_t>(NH * D);
    for (int i = tid; i < NH * (D / 4); i += 256) {
      const int h = i >> 5;
      const int d4 = (i & 31) << 2;
      const float4 qv = *reinterpret_cast<const float4*>(qq + h * D + d4);
      const uint32_t b01 = static_cast<uint32_t>(DsaF32ToBf16(qv.x)) | (static_cast<uint32_t>(DsaF32ToBf16(qv.y)) << 16);
      const uint32_t b23 = static_cast<uint32_t>(DsaF32ToBf16(qv.z)) | (static_cast<uint32_t>(DsaF32ToBf16(qv.w)) << 16);
      *reinterpret_cast<uint2*>(&s_buf.qr.q[h * kStride + d4]) = make_uint2(b01, b23);
    }
    if (tid < NH) {
      s_buf.qr.w[tid] = weights_qxh[static_cast<size_t>(q) * static_cast<size_t>(NH) + tid] * inv_sqrt_h;
    }
    __syncthreads();

    F32x8 dot = {};
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
      Bf16x16 a;
      uint4* ap = reinterpret_cast<uint4*>(&a);
      const uint4* sq4 = reinterpret_cast<const uint4*>(&s_buf.qr.q[(wh * 16 + col16) * kStride + kb * 16]);
      ap[0] = sq4[0];
      ap[1] = sq4[1];
      dot = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, bk[kb], dot);
    }

    float sum = 0.0f;
#pragma unroll
    for (int z = 0; z < 8; ++z) {
      const float sc = dot[z] * inv_sqrt_d;
      if (sc > 0.0f) sum = fmaf(s_buf.qr.w[wh * 16 + row0 + 2 * z], sc, sum);
    }
    s_buf.qr.part[(wh * 2 + row0) * 64 + wb * 16 + col16] = sum;
    __syncthreads();

    if (tid < 64 && (b0 + tid) < n_blocks_q) {
      const float total =
          s_buf.qr.part[tid] + s_buf.qr.part[64 + tid] + s_buf.qr.part[128 + tid] + s_buf.qr.part[192 + tid];
      out_scores_qxb[static_cast<size_t>(q) * score_stride + static_cast<size_t>(b0 + tid)] = total;
    }
    if (iq + 1 < nq) __syncthreads();
  }
#endif
}

// Register-cached persistent DSA verify scorer for qb <= MaxQ (W5-31, index_n_heads == 32 && index_head_dim == 128).
// Caches all qb query vectors in registers and head weights in LDS once, eliminating per-block query reloads.
// Grid: min(n_blks, 80) (or 80 for pos0_dev), Block: 256. 0-ULP bitwise identical to Glm5NextDsaScoreBlocksBatchBf16Kernel.
template <int MaxQ>
__global__ void __launch_bounds__(256) Glm5NextDsaScoreBlocksBatchRegBf16Kernel(
    const float* __restrict__ q_idx_qxhxd, const float* __restrict__ weights_qxh,
    const uint16_t* __restrict__ k_pool_bf16_bxd, int qb, int pos0, int kpool,
    int max_n_blocks, size_t score_stride, float* __restrict__ out_scores_qxb,
    const int* __restrict__ pos0_dev = nullptr, uint16_t* const* __restrict__ kpool_segs = nullptr,
    const int32_t* __restrict__ page_ids = nullptr, int blk_shift = 0) {
  static_assert(MaxQ >= 1 && MaxQ <= 8);
  const int p0 = pos0_dev ? *pos0_dev : pos0;
  const int n_blks = pos0_dev ? ((p0 + qb + kpool - 1) / kpool) : max_n_blocks;
  if (qb <= 0 || qb > MaxQ || n_blks <= 0) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const float inv_sqrt_d = rsqrtf(128.0f);
  const float inv_sqrt_h = rsqrtf(32.0f);
  __shared__ float s_k[128];
  __shared__ float s_w[MaxQ][32];
  __shared__ float s_red[8];

  for (int idx = tid; idx < qb * 32; idx += 256) {
    const int q = idx >> 5;
    const int h = idx & 31;
    s_w[q][h] = weights_qxh[static_cast<size_t>(q) * 32u + static_cast<size_t>(h)] * inv_sqrt_h;
  }
  __syncthreads();

  float qr[MaxQ][4][4];
#pragma unroll
  for (int q = 0; q < MaxQ; ++q) {
    if (q < qb) {
      const float* qq = q_idx_qxhxd + static_cast<size_t>(q) * (32u * 128u);
#pragma unroll
      for (int ih = 0; ih < 4; ++ih) {
        const float* qh = qq + static_cast<size_t>(warp + ih * 8) * 128u;
#pragma unroll
        for (int id = 0; id < 4; ++id) qr[q][ih][id] = qh[id * 32 + lane];
      }
    }
  }

  for (int b = static_cast<int>(blockIdx.x); b < n_blks; b += static_cast<int>(gridDim.x)) {
    const uint16_t* kp = Glm5NextResolveKpool(k_pool_bf16_bxd, kpool_segs, page_ids, b, kpool, 128, blk_shift);
    if (tid < 128) s_k[tid] = DsaBf16ToF32(kp[tid]);
    __syncthreads();
#pragma unroll
    for (int q = 0; q < MaxQ; ++q) {
      if (q >= qb) break;
      const int seq_len = p0 + q + 1;
      const int n_blocks_q = (seq_len + kpool - 1) / kpool;
      if (b >= n_blocks_q) continue;
      float warp_sum = 0.0f;
#pragma unroll
      for (int ih = 0; ih < 4; ++ih) {
        float dot = 0.0f;
#pragma unroll
        for (int id = 0; id < 4; ++id) dot = fmaf(qr[q][ih][id], s_k[id * 32 + lane], dot);
        dot = MlaWarpReduceSumF(dot);
        if (lane == 0) {
          const float scaled = dot * inv_sqrt_d;
          if (scaled > 0.0f) warp_sum = fmaf(s_w[q][warp + ih * 8], scaled, warp_sum);
        }
      }
      if (lane == 0) s_red[warp] = warp_sum;
      __syncthreads();
      if (tid == 0) {
        float total = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) total += s_red[w];
        out_scores_qxb[static_cast<size_t>(q) * score_stride + static_cast<size_t>(b)] = total;
      }
      __syncthreads();
    }
  }
}

// Batched DSA Lightning Indexer block scoring for qb queries (supports both fixed pos0 and HIP-graph dev-pos!).
// Persistent block loop over max_n_blocks when pos0_dev != nullptr so one HIP graph covers pos in (2048..256K]!
// Grid: min(max_n_blocks, 80+) or max_n_blocks, Block: 256 threads (8 warps). SCRATCH=0.
__global__ void __launch_bounds__(256) Glm5NextDsaScoreBlocksBatchBf16Kernel(
    const float* __restrict__ q_idx_qxhxd, const float* __restrict__ weights_qxh,
    const uint16_t* __restrict__ k_pool_bf16_bxd, int qb, int pos0, int kpool,
    int max_n_blocks, size_t score_stride, int index_n_heads, int index_head_dim,
    float* __restrict__ out_scores_qxb, const int* __restrict__ pos0_dev = nullptr,
    uint16_t* const* __restrict__ kpool_segs = nullptr, const int32_t* __restrict__ page_ids = nullptr,
    int blk_shift = 0) {
  const int p0 = pos0_dev ? *pos0_dev : pos0;
  const int n_blks = pos0_dev ? ((p0 + qb + kpool - 1) / kpool) : max_n_blocks;
  if (qb <= 0 || index_head_dim <= 0 || index_head_dim > kMlaMaxHeadDim) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  __shared__ float s_k[kMlaMaxHeadDim];
  __shared__ float s_red[8];

  const float inv_sqrt_d = rsqrtf(static_cast<float>(index_head_dim));
  const float inv_sqrt_h = rsqrtf(static_cast<float>(index_n_heads));
  const size_t q_stride = static_cast<size_t>(index_n_heads) * static_cast<size_t>(index_head_dim);

  for (int b = static_cast<int>(blockIdx.x); b < n_blks; b += static_cast<int>(gridDim.x)) {
    const uint16_t* kp =
        Glm5NextResolveKpool(k_pool_bf16_bxd, kpool_segs, page_ids, b, kpool, index_head_dim, blk_shift);
    for (int d = tid; d < index_head_dim; d += 256) s_k[d] = DsaBf16ToF32(kp[d]);
    __syncthreads();

    if (qb <= 16) {
      // Cooperate across all 8 warps per query so T = 1..16 decode/verify gets 100% warp utilization
      // AND produces 0-ULP identical scores to Glm5NextDsaScoreBlocksBf16Kernel.
      for (int q = 0; q < qb; ++q) {
        const int seq_len = p0 + q + 1;
        const int n_blocks_q = (seq_len + kpool - 1) / kpool;
        if (b >= n_blocks_q) continue;
        const float* qq = q_idx_qxhxd + static_cast<size_t>(q) * q_stride;
        const float* ww = weights_qxh + static_cast<size_t>(q) * static_cast<size_t>(index_n_heads);
        float warp_sum = 0.0f;
        for (int h = warp; h < index_n_heads; h += 8) {
          const float* qh = qq + static_cast<size_t>(h) * static_cast<size_t>(index_head_dim);
          float dot = 0.0f;
          for (int d = lane; d < index_head_dim; d += 32) dot = fmaf(qh[d], s_k[d], dot);
          dot = MlaWarpReduceSumF(dot);
          if (lane == 0) {
            const float scaled = dot * inv_sqrt_d;
            if (scaled > 0.0f) warp_sum = fmaf(ww[h] * inv_sqrt_h, scaled, warp_sum);
          }
        }
        if (lane == 0) s_red[warp] = warp_sum;
        __syncthreads();
        if (tid == 0) {
          float total = 0.0f;
          for (int w = 0; w < 8; ++w) total += s_red[w];
          out_scores_qxb[static_cast<size_t>(q) * score_stride + static_cast<size_t>(b)] = total;
        }
        __syncthreads();
      }
    } else {
      for (int q = warp; q < qb; q += 8) {
        const int seq_len = p0 + q + 1;
        const int n_blocks_q = (seq_len + kpool - 1) / kpool;
        if (b >= n_blocks_q) continue;
        const float* qq = q_idx_qxhxd + static_cast<size_t>(q) * q_stride;
        const float* ww = weights_qxh + static_cast<size_t>(q) * static_cast<size_t>(index_n_heads);
        float total = 0.0f;
        for (int h = 0; h < index_n_heads; ++h) {
          const float* qh = qq + static_cast<size_t>(h) * static_cast<size_t>(index_head_dim);
          float dot = 0.0f;
          for (int d = lane; d < index_head_dim; d += 32) dot = fmaf(qh[d], s_k[d], dot);
          dot = MlaWarpReduceSumF(dot);
          if (lane == 0) {
            const float scaled = dot * inv_sqrt_d;
            if (scaled > 0.0f) total = fmaf(ww[h] * inv_sqrt_h, scaled, total);
          }
        }
        if (lane == 0) out_scores_qxb[static_cast<size_t>(q) * score_stride + static_cast<size_t>(b)] = total;
      }
      __syncthreads();
    }
  }
}

// Single-launch batched 4-pass 8-bit LDS radix top-K for qb queries in parallel (eliminates 10*qb launches!).
// 100% bit-exact with DsaIndexerSelectTopK for all seq_len, kpool, index_topk, partial tail, and ties!
// Grid: qb blocks, Block: 256 threads. SCRATCH=0.
__global__ void __launch_bounds__(256) Glm5NextDsaTopKSelectBatchKernel(
    const float* __restrict__ block_scores_qxb, size_t score_stride, int qb, int pos0, int kpool,
    int index_topk, int always_select_tail, int sel_stride,
    int* __restrict__ out_sel_qxtk, int* __restrict__ out_n_sel_q, const int* __restrict__ pos0_dev = nullptr) {
  const int q = static_cast<int>(blockIdx.x);
  if (q >= qb || kpool <= 0 || index_topk <= 0) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int p0 = pos0_dev ? *pos0_dev : pos0;
  const int seq_len = p0 + q + 1;
  int* dst_sel = out_sel_qxtk + static_cast<size_t>(q) * static_cast<size_t>(sel_stride);
  const int n_blocks = seq_len / kpool;
  const int tail = always_select_tail ? seq_len % kpool : 0;
  const int k_blocks = min(index_topk / kpool, kDsaMaxSelectedBlocks);
  if (n_blocks <= k_blocks || k_blocks == 0) {
    const int start = k_blocks == 0 ? n_blocks * kpool : 0;
    const int count = n_blocks * kpool + tail - start;
    for (int i = tid; i < count; i += 256) dst_sel[i] = start + i;
    if (tid == 0) out_n_sel_q[q] = count;
    return;
  }

  const float* scores = block_scores_qxb + static_cast<size_t>(q) * score_stride;
  __shared__ unsigned s_hist[256];
  __shared__ int s_blocks[kDsaMaxSelectedBlocks];
  __shared__ uint32_t s_prefix;
  __shared__ int s_rem_k;
  __shared__ int s_gt_count;

  if (tid == 0) {
    s_prefix = 0u;
    s_rem_k = k_blocks;
    s_gt_count = 0;
  }
  __syncthreads();

  {
    const uint32_t masks[4] = {0x00000000u, 0xFF000000u, 0xFFFF0000u, 0xFFFFFF00u};
    const int shifts[4] = {24, 16, 8, 0};
    for (int pass = 0; pass < 4; ++pass) {
      s_hist[tid] = 0u;
      __syncthreads();
      const uint32_t pfx = s_prefix;
      const uint32_t mask = masks[pass];
      const int shift = shifts[pass];
      for (int b = tid; b < n_blocks; b += 256) {
        const uint32_t key = DsaFloatToOrderKey(scores[b]);
        if ((key & mask) == pfx) atomicAdd(&s_hist[(key >> shift) & 0xFFu], 1u);
      }
      __syncthreads();
      if (tid == 0) {
        int rem = s_rem_k;
        uint32_t chosen = 0u;
        for (int bin = 255; bin >= 0; --bin) {
          const int c = static_cast<int>(s_hist[bin]);
          if (rem <= c) {
            chosen = static_cast<uint32_t>(bin);
            break;
          }
          rem -= c;
        }
        s_prefix |= (chosen << shift);
        s_rem_k = rem;
      }
      __syncthreads();
    }

    const uint32_t thresh = s_prefix;
    for (int b = tid; b < n_blocks; b += 256) {
      if (DsaFloatToOrderKey(scores[b]) > thresh) {
        const int pos = atomicAdd(&s_gt_count, 1);
        if (pos < k_blocks) s_blocks[pos] = b;
      }
    }
    __syncthreads();
  }

  DsaExpandTopK(scores, n_blocks, k_blocks, kpool, tail, s_prefix, min(s_gt_count, k_blocks), s_blocks,
                dst_sel, out_n_sel_q + q);
}

// FlashMLA Wave32 BF16 WMMA sparse DSA attention (16 heads x Bc=32, bank-conflict-free stride 520, uint4 LDS/FP8
// loads, and 256-thread half-warp parallel exp2f softmax -> ~75 VGPRs, ZERO bank conflicts, SCRATCH=0!).
// Requires kv_lora_rank == 512 and n_heads % 16 == 0. Grid: (nh / 16, qb), Block: 256 threads (8 waves).
__global__ void __launch_bounds__(256) Glm5NextMlaFlashSparseWmmaKernel(
    const float* __restrict__ qabs_qxnhxr, const uint8_t* __restrict__ c_kv_fp8,
    const float* __restrict__ c_kv_scales, const int* __restrict__ sel_qxtk, const int* __restrict__ n_sel_q,
    int qb, int n_heads, int qk_dim, int sel_stride, float* __restrict__ out_olat_qxnhxr,
    uint8_t* const* __restrict__ fp8_segs = nullptr, float* const* __restrict__ sc_segs = nullptr,
    const int32_t* __restrict__ page_ids = nullptr, int pos_shift = 0) {
#if defined(__HIP_DEVICE_COMPILE__)
  using Bf16x16 = short __attribute__((ext_vector_type(16)));
  using F32x8 = float __attribute__((ext_vector_type(8)));

  constexpr int R = 512;
  constexpr int kStride = R + 8;  // 520: 16-byte aligned & zero 16-way LDS bank conflicts!
  constexpr int BH = 16;
  constexpr int BC = 32;
  constexpr float kLog2E = 1.4426950408889634f;
  const int h0 = static_cast<int>(blockIdx.x) * BH;
  const int q = static_cast<int>(blockIdx.y);
  if (h0 >= n_heads || q >= qb) return;

  const int n_sel = n_sel_q[q];
  if (n_sel <= 0) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int row0 = lane >> 4;
  const int col16 = lane & 15;
  const float scale = rsqrtf(static_cast<float>(qk_dim));
  const int* sel = sel_qxtk + static_cast<size_t>(q) * static_cast<size_t>(sel_stride);

  alignas(16) __shared__ uint16_t s_q[BH * kStride];   // 16.64 KiB
  alignas(16) __shared__ uint16_t s_kv[BC * kStride];  // 33.28 KiB
  alignas(16) __shared__ float s_S_part[4 * BH * BC];  //  8.19 KiB
  alignas(16) __shared__ uint16_t s_P[BH * BC];        //  1.02 KiB
  __shared__ int s_tok[BC];
  __shared__ float s_m[BH];
  __shared__ float s_l[BH];
  __shared__ float s_alpha[BH];

  for (int i = tid; i < BH * (R / 4); i += 256) {
    const int lh = i >> 7;
    const int r = (i & 127) << 2;
    const size_t qoff =
        (static_cast<size_t>(q) * static_cast<size_t>(n_heads) + static_cast<size_t>(h0 + lh)) * static_cast<size_t>(R) +
        static_cast<size_t>(r);
    const float4 qv = *reinterpret_cast<const float4*>(qabs_qxnhxr + qoff);
    const uint32_t b01 = static_cast<uint32_t>(DsaF32ToBf16(qv.x)) | (static_cast<uint32_t>(DsaF32ToBf16(qv.y)) << 16);
    const uint32_t b23 = static_cast<uint32_t>(DsaF32ToBf16(qv.z)) | (static_cast<uint32_t>(DsaF32ToBf16(qv.w)) << 16);
    *reinterpret_cast<uint2*>(&s_q[lh * kStride + r]) = make_uint2(b01, b23);
  }
  if (tid < BH) {
    s_m[tid] = -1e30f;
    s_l[tid] = 0.0f;
    s_alpha[tid] = 1.0f;
  }
  __syncthreads();

  F32x8 acc_o[4] = {};
  const int wn = warp & 1;
  const int wk = warp >> 1;

  for (int s0 = 0; s0 < n_sel; s0 += BC) {
    const int nk = ((s0 + BC) <= n_sel) ? BC : (n_sel - s0);
    if (tid < BC) s_tok[tid] = (tid < nk) ? sel[s0 + tid] : 0;
    __syncthreads();

    for (int i = tid; i < BC * (R / 8); i += 256) {
      const int c = i >> 6;
      const int r = (i & 63) << 3;
      uint4* dst4 = reinterpret_cast<uint4*>(&s_kv[c * kStride + r]);
      if (c < nk) {
        const int tok = s_tok[c];
        const auto kv_row = Glm5NextResolveKvRow(c_kv_fp8, c_kv_scales, fp8_segs, sc_segs,
                                                page_ids, pos_shift, tok, R);
        const float sc = *kv_row.scale;
        const uint2 raw = *reinterpret_cast<const uint2*>(kv_row.fp8 + r);
        const uint32_t lo = raw.x, hi = raw.y;
        const uint32_t p0 = static_cast<uint32_t>(DsaF32ToBf16(DevE4m3FnToF32(lo & 0xFFu) * sc)) |
                            (static_cast<uint32_t>(DsaF32ToBf16(DevE4m3FnToF32((lo >> 8) & 0xFFu) * sc)) << 16);
        const uint32_t p1 = static_cast<uint32_t>(DsaF32ToBf16(DevE4m3FnToF32((lo >> 16) & 0xFFu) * sc)) |
                            (static_cast<uint32_t>(DsaF32ToBf16(DevE4m3FnToF32(lo >> 24) * sc)) << 16);
        const uint32_t p2 = static_cast<uint32_t>(DsaF32ToBf16(DevE4m3FnToF32(hi & 0xFFu) * sc)) |
                            (static_cast<uint32_t>(DsaF32ToBf16(DevE4m3FnToF32((hi >> 8) & 0xFFu) * sc)) << 16);
        const uint32_t p3 = static_cast<uint32_t>(DsaF32ToBf16(DevE4m3FnToF32((hi >> 16) & 0xFFu) * sc)) |
                            (static_cast<uint32_t>(DsaF32ToBf16(DevE4m3FnToF32(hi >> 24) * sc)) << 16);
        *dst4 = make_uint4(p0, p1, p2, p3);
      } else {
        *dst4 = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    __syncthreads();

    // 1. S[16, 32] = Q[16, 512] @ K[32, 512]^T with zero-bank-conflict uint4 loads!
    F32x8 s_acc = {};
    const int k_begin = wk * 128;
    const int c_off = wn * 16 + col16;
    for (int kb = k_begin; kb < k_begin + 128; kb += 16) {
      Bf16x16 a, b;
      uint4* ap = reinterpret_cast<uint4*>(&a);
      uint4* bp = reinterpret_cast<uint4*>(&b);
      const uint4* sq4 = reinterpret_cast<const uint4*>(&s_q[col16 * kStride + kb]);
      const uint4* sk4 = reinterpret_cast<const uint4*>(&s_kv[c_off * kStride + kb]);
      ap[0] = sq4[0];
      ap[1] = sq4[1];
      bp[0] = sk4[0];
      bp[1] = sk4[1];
      s_acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, s_acc);
    }
#pragma unroll
    for (int z = 0; z < 8; ++z) {
      const int rr = row0 + 2 * z;
      s_S_part[(wk * BH + rr) * BC + c_off] = s_acc[z];
    }
    __syncthreads();

    // 2. 256-thread parallel online softmax (16 threads/head x 2 cols/thread, 1-cycle exp2f, zero row_s[32]!).
    {
      const int lh = tid >> 4;
      const int c0 = tid & 15;
      const int c1 = c0 + 16;
      const float v0 = (c0 < nk) ? ((s_S_part[(0 * BH + lh) * BC + c0] + s_S_part[(1 * BH + lh) * BC + c0] +
                                     s_S_part[(2 * BH + lh) * BC + c0] + s_S_part[(3 * BH + lh) * BC + c0]) *
                                    scale)
                                 : -1e30f;
      const float v1 = (c1 < nk) ? ((s_S_part[(0 * BH + lh) * BC + c1] + s_S_part[(1 * BH + lh) * BC + c1] +
                                     s_S_part[(2 * BH + lh) * BC + c1] + s_S_part[(3 * BH + lh) * BC + c1]) *
                                    scale)
                                 : -1e30f;
      float mx = fmaxf(v0, v1);
      mx = fmaxf(mx, __shfl_xor(mx, 8, 16));
      mx = fmaxf(mx, __shfl_xor(mx, 4, 16));
      mx = fmaxf(mx, __shfl_xor(mx, 2, 16));
      mx = fmaxf(mx, __shfl_xor(mx, 1, 16));

      const float m_prev = s_m[lh];
      const float m_new = fmaxf(m_prev, mx);
      const float alpha = (s_l[lh] > 0.0f) ? exp2f((m_prev - m_new) * kLog2E) : 0.0f;
      const float p0 = (c0 < nk) ? exp2f((v0 - m_new) * kLog2E) : 0.0f;
      const float p1 = (c1 < nk) ? exp2f((v1 - m_new) * kLog2E) : 0.0f;
      s_P[lh * BC + c0] = DsaF32ToBf16(p0);
      s_P[lh * BC + c1] = DsaF32ToBf16(p1);
      float ps = p0 + p1;
      ps += __shfl_xor(ps, 8, 16);
      ps += __shfl_xor(ps, 4, 16);
      ps += __shfl_xor(ps, 2, 16);
      ps += __shfl_xor(ps, 1, 16);
      if (c0 == 0) {
        s_alpha[lh] = alpha;
        s_m[lh] = m_new;
        s_l[lh] = fmaf(s_l[lh], alpha, ps);
      }
    }
    __syncthreads();

    // 3. Rescale O by alpha and accumulate O[16, 512] += P[16, 32] @ V[32, 512].
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
#pragma unroll
      for (int z = 0; z < 8; ++z) acc_o[ni][z] *= s_alpha[row0 + 2 * z];
    }
    for (int kb = 0; kb < BC; kb += 16) {
      Bf16x16 a;
      uint4* ap = reinterpret_cast<uint4*>(&a);
      const uint4* sp4 = reinterpret_cast<const uint4*>(&s_P[col16 * BC + kb]);
      ap[0] = sp4[0];
      ap[1] = sp4[1];
      // Four adjacent V columns share two 64-bit LDS loads + v_perm per key pair (abs-5 Rank 1, 0-ULP exact).
      const int col_base = warp * 64 + 4 * col16;
      Bf16x16 b[4];
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const auto* ptr = reinterpret_cast<const uint2*>(&s_kv[(kb + 2 * k) * kStride + col_base]);
        const uint2 ev = ptr[0], od = ptr[kStride / 4];
        reinterpret_cast<unsigned*>(&b[0])[k] = __builtin_amdgcn_perm(od.x, ev.x, 0x05040100u);
        reinterpret_cast<unsigned*>(&b[1])[k] = __builtin_amdgcn_perm(od.x, ev.x, 0x07060302u);
        reinterpret_cast<unsigned*>(&b[2])[k] = __builtin_amdgcn_perm(od.y, ev.y, 0x05040100u);
        reinterpret_cast<unsigned*>(&b[3])[k] = __builtin_amdgcn_perm(od.y, ev.y, 0x07060302u);
      }
#pragma unroll
      for (int ni = 0; ni < 4; ++ni) {
        acc_o[ni] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b[ni], acc_o[ni]);
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int ni = 0; ni < 4; ++ni) {
    const int col_r = warp * 64 + 4 * col16 + ni;
#pragma unroll
    for (int z = 0; z < 8; ++z) {
      const int lh = row0 + 2 * z;
      const float inv_l = (s_l[lh] > 0.0f) ? (1.0f / s_l[lh]) : 0.0f;
      const size_t dst =
          (static_cast<size_t>(q) * static_cast<size_t>(n_heads) + static_cast<size_t>(h0 + lh)) *
              static_cast<size_t>(R) +
          static_cast<size_t>(col_r);
      out_olat_qxnhxr[dst] = acc_o[ni][z] * inv_l;
    }
  }
#endif
}

// Direct BF16-output 8-wave Wave32 FP16 WMMA W_uk absorb (64x128 tile, bank-conflict-free s_q[64][24] + s_w[16][136]!).
// Q_F16=false reads FP32 q (100% bit-exact under CRUCIBLE_EXACT=1); Q_F16=true reads FP16 ws.mla_q via uint4 (halves DRAM!).
// q_abs_bf16[T, nh, R] = q[T, nh, Dq] @ W_uk[nh, Dq, R]. Requires (R % 128) == 0.
// Grid: (R / 128, ceil(T / 64), nh), Block: 256 threads (8 waves). SCRATCH=0.
template <bool Q_F16 = false>
__global__ void __launch_bounds__(256) Glm5NextMlaAbsorbQWmmaBf16Kernel(
    const void* __restrict__ q_txnhxd_v, const __half* __restrict__ w_uk_nhxdxr,
    int T, int n_heads, int qk_dim, int kv_lora_rank, uint16_t* __restrict__ out_qabs_bf16_txnhxr) {
#if defined(__HIP_DEVICE_COMPILE__)
  using F16x16 = _Float16 __attribute__((ext_vector_type(16)));
  using F32x8 = float __attribute__((ext_vector_type(8)));

  constexpr int kQStride = 24;   // 48 B/row: 16B aligned & zero bank conflicts on uint4 loads!
  constexpr int kWStride = 136;  // 272 B/row: 16B aligned & eliminates 16-way LDS bank conflicts!

  const int r0 = static_cast<int>(blockIdx.x) * 128;
  const int t0 = static_cast<int>(blockIdx.y) * 64;
  const int h = static_cast<int>(blockIdx.z);
  if (r0 >= kv_lora_rank || t0 >= T || h >= n_heads) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int row0 = lane >> 4;
  const int col16 = lane & 15;
  const int nt = ((t0 + 64) <= T) ? 64 : (T - t0);

  alignas(16) __shared__ _Float16 s_q[64 * kQStride];   // 3.00 KiB
  alignas(16) __shared__ _Float16 s_w[16 * kWStride];   // 4.25 KiB (total 7.25 KiB -> full occupancy!)

  const __half* wuk =
      w_uk_nhxdxr + static_cast<size_t>(h) * static_cast<size_t>(qk_dim) * static_cast<size_t>(kv_lora_rank);
  F32x8 acc[4] = {};

#pragma nounroll
  for (int k0 = 0; k0 < qk_dim; k0 += 16) {
    if constexpr (Q_F16) {
      // 128 direct uint4 loads (8 FP16s/thread, zero float->half conversion -> 2x lower mla_q bandwidth!).
      if (tid < 128) {
        const int lt = tid >> 1;
        const int lk8 = (tid & 1) << 3;
        if (lt < nt) {
          const size_t q_off =
              (static_cast<size_t>(t0 + lt) * static_cast<size_t>(n_heads) + static_cast<size_t>(h)) *
                  static_cast<size_t>(qk_dim) +
              static_cast<size_t>(k0 + lk8);
          *reinterpret_cast<uint4*>(&s_q[lt * kQStride + lk8]) =
              *reinterpret_cast<const uint4*>(reinterpret_cast<const __half*>(q_txnhxd_v) + q_off);
        } else {
          *reinterpret_cast<uint4*>(&s_q[lt * kQStride + lk8]) = make_uint4(0u, 0u, 0u, 0u);
        }
      }
    } else {
      // 256 float4 loads (1 per thread!) -> 64x16 FP16 s_q.
      const int lt = tid >> 2;
      const int lk4 = (tid & 3) << 2;
      if (lt < nt) {
        const size_t q_off =
            (static_cast<size_t>(t0 + lt) * static_cast<size_t>(n_heads) + static_cast<size_t>(h)) *
                static_cast<size_t>(qk_dim) +
            static_cast<size_t>(k0 + lk4);
        const float4 qv = *reinterpret_cast<const float4*>(reinterpret_cast<const float*>(q_txnhxd_v) + q_off);
        const __half2 h01 = __floats2half2_rn(qv.x, qv.y);
        const __half2 h23 = __floats2half2_rn(qv.z, qv.w);
        *reinterpret_cast<uint2*>(&s_q[lt * kQStride + lk4]) = make_uint2(*reinterpret_cast<const uint32_t*>(&h01),
                                                                          *reinterpret_cast<const uint32_t*>(&h23));
      } else {
        *reinterpret_cast<uint2*>(&s_q[lt * kQStride + lk4]) = make_uint2(0u, 0u);
      }
    }
    // 256 uint4 loads (1 per thread!) -> bank-conflict-free 16x136 FP16 s_w.
    {
      const int lk = tid >> 4;
      const int lr8 = (tid & 15) << 3;
      *reinterpret_cast<uint4*>(&s_w[lk * kWStride + lr8]) = *reinterpret_cast<const uint4*>(
          wuk + static_cast<size_t>(k0 + lk) * static_cast<size_t>(kv_lora_rank) + static_cast<size_t>(r0 + lr8));
    }
    __syncthreads();

    F16x16 b;
    const int wr = warp * 16 + col16;
#pragma unroll
    for (int k = 0; k < 16; ++k) b[k] = s_w[k * kWStride + wr];
#pragma unroll
    for (int rm = 0; rm < 4; ++rm) {
      F16x16 a;
      uint4* ap = reinterpret_cast<uint4*>(&a);
      const uint4* sq4 = reinterpret_cast<const uint4*>(&s_q[(rm * 16 + col16) * kQStride]);
      ap[0] = sq4[0];
      ap[1] = sq4[1];
      acc[rm] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, acc[rm]);
    }
    __syncthreads();
  }

  const int r = r0 + warp * 16 + col16;
#pragma unroll
  for (int rm = 0; rm < 4; ++rm) {
#pragma unroll
    for (int z = 0; z < 8; ++z) {
      const int lt = rm * 16 + row0 + 2 * z;
      if (lt < nt) {
        const size_t dst =
            (static_cast<size_t>(t0 + lt) * static_cast<size_t>(n_heads) + static_cast<size_t>(h)) *
                static_cast<size_t>(kv_lora_rank) +
            static_cast<size_t>(r);
        out_qabs_bf16_txnhxr[dst] = DsaF32ToBf16(acc[rm][z]);
      }
    }
  }
#endif
}

// 8-wave FP16-input Wave32 FP16 WMMA W_uv unabsorb (64x128 tile, zero FP32->FP16 conversion -> 4x less o_lat DRAM reads!):
// out[T, nh, Dv] = o_lat_f16[T, nh, R] @ W_uv[nh, Dv, R]^T. Requires (R % 16) == 0 && (Dv % 128) == 0.
// Grid: (Dv / 128, ceil(T / 64), nh), Block: 256 threads (8 waves). SCRATCH=0.
__global__ void __launch_bounds__(256) Glm5NextMlaUnabsorbVWmmaF16Kernel(
    const __half* __restrict__ olat_f16_txnhxr, const __half* __restrict__ w_uv_nhxdvxr,
    int T, int n_heads, int v_dim, int kv_lora_rank, float* __restrict__ out_txnhxdv) {
#if defined(__HIP_DEVICE_COMPILE__)
  using F16x16 = _Float16 __attribute__((ext_vector_type(16)));
  using F32x8 = float __attribute__((ext_vector_type(8)));

  const int dv0 = static_cast<int>(blockIdx.x) * 128;
  const int t0 = static_cast<int>(blockIdx.y) * 64;
  const int h = static_cast<int>(blockIdx.z);
  if (dv0 >= v_dim || t0 >= T || h >= n_heads) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int row0 = lane >> 4;
  const int col16 = lane & 15;
  const int nt = ((t0 + 64) <= T) ? 64 : (T - t0);

  alignas(16) __shared__ _Float16 s_o[64 * 16];   // 2 KiB
  alignas(16) __shared__ _Float16 s_w[128 * 16];  // 4 KiB

  const __half* wuv =
      w_uv_nhxdvxr + static_cast<size_t>(h) * static_cast<size_t>(v_dim) * static_cast<size_t>(kv_lora_rank);
  F32x8 acc[4] = {};

#pragma nounroll
  for (int k0 = 0; k0 < kv_lora_rank; k0 += 16) {
    // 128 uint4 loads (direct FP16 -> LDS, zero conversion!) -> 64x16 FP16 s_o.
    if (tid < 128) {
      const int lt = tid >> 1;
      const int lk8 = (tid & 1) << 3;
      if (lt < nt) {
        const size_t o_off =
            (static_cast<size_t>(t0 + lt) * static_cast<size_t>(n_heads) + static_cast<size_t>(h)) *
                static_cast<size_t>(kv_lora_rank) +
            static_cast<size_t>(k0 + lk8);
        *reinterpret_cast<uint4*>(&s_o[lt * 16 + lk8]) = *reinterpret_cast<const uint4*>(olat_f16_txnhxr + o_off);
      } else {
        *reinterpret_cast<uint4*>(&s_o[lt * 16 + lk8]) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    // 256 uint4 loads (1 per thread!) -> 128x16 FP16 s_w.
    {
      const int ldv = tid >> 1;
      const int lk8 = (tid & 1) << 3;
      *reinterpret_cast<uint4*>(&s_w[ldv * 16 + lk8]) = *reinterpret_cast<const uint4*>(
          wuv + static_cast<size_t>(dv0 + ldv) * static_cast<size_t>(kv_lora_rank) + static_cast<size_t>(k0 + lk8));
    }
    __syncthreads();

    F16x16 b;
    const int wdv = warp * 16 + col16;
    {
      uint4* bp = reinterpret_cast<uint4*>(&b);
      const uint4* sw4 = reinterpret_cast<const uint4*>(&s_w[wdv * 16]);
      bp[0] = sw4[0];
      bp[1] = sw4[1];
    }
#pragma unroll
    for (int rm = 0; rm < 4; ++rm) {
      F16x16 a;
      uint4* ap = reinterpret_cast<uint4*>(&a);
      const uint4* so4 = reinterpret_cast<const uint4*>(&s_o[(rm * 16 + col16) * 16]);
      ap[0] = so4[0];
      ap[1] = so4[1];
      acc[rm] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, acc[rm]);
    }
    __syncthreads();
  }

  const int dv = dv0 + warp * 16 + col16;
#pragma unroll
  for (int rm = 0; rm < 4; ++rm) {
#pragma unroll
    for (int z = 0; z < 8; ++z) {
      const int lt = rm * 16 + row0 + 2 * z;
      if (lt < nt) {
        const size_t dst =
            (static_cast<size_t>(t0 + lt) * static_cast<size_t>(n_heads) + static_cast<size_t>(h)) *
                static_cast<size_t>(v_dim) +
            static_cast<size_t>(dv);
        out_txnhxdv[dst] = acc[rm][z];
      }
    }
  }
#endif
}

// Each wave owns a contiguous register tile in pool-ID order. Like QsaTopRegKernel,
// the largest launch shares 16 histograms across 32 waves. No score reload or sort.
template <int Threads = 256, int PT = 32>
__global__ void __launch_bounds__(Threads) Glm5NextDsaSelectPools4Kernel(
    const float* __restrict__ scores, size_t stride, int qb, int pos0, int topk, int sel_stride,
    int* __restrict__ ids, int* __restrict__ lengths) {
  constexpr int Waves = Threads / 32, Hist = Waves < 16 ? Waves : 16;
  static_assert(Threads >= 256 && Threads % 32 == 0 && Waves <= 32);
  __shared__ unsigned hist[Hist][256], prefix_gt[Waves], prefix_eq[Waves];
  __shared__ DsaRadixCut cutoff;
  const int r = blockIdx.x, j = threadIdx.x, wave = j / 32, lane = j & 31;
  if (r >= qb) return;
  const int tokens = pos0 + r + 1;
  int* selected = ids + size_t(r) * size_t(sel_stride);
  const int nb = tokens / 4;
  const int tail = tokens - 4 * nb;
  const unsigned wanted = static_cast<unsigned>(topk / 4);
  if (nb <= static_cast<int>(wanted)) {
    for (int i = j; i < tokens; i += Threads) selected[i] = i;
    if (j == 0) lengths[r] = tokens;
    return;
  }
  if (j < tail) selected[4 * wanted + j] = 4 * nb + j;
  if (j == 0) lengths[r] = static_cast<int>(4 * wanted) + tail;
  if (!wanted) return;
  const DsaWaveTile tile(nb, Threads, wave);
  const int begin = tile.begin, end = tile.end, cnt = tile.Count(lane);
  const float* sc = scores + size_t(r) * stride;
  unsigned u[PT];
#pragma unroll
  for (int i = 0; i < PT; ++i) u[i] = i < cnt ? DsaFloatToOrderKey(sc[begin + lane + 32 * i]) : 0u;
  if (j == 0) cutoff = {0, wanted};
  unsigned mask = 0;
  for (int shift = 24; shift >= 0; shift -= 8) {
    for (int i = j; i < Hist * 256; i += Threads) hist[i / 256][i % 256] = 0;
    __syncthreads();
    DsaRadixCut next = cutoff;
    unsigned last = 0, count = 0;
#pragma unroll
    for (int i = 0; i < PT; ++i) {
      if (i >= cnt || (u[i] & mask) != next.key) continue;
      const unsigned bin = (u[i] >> shift) & 255;
      if (count && bin != last) { atomicAdd(&hist[wave % Hist][last], count); count = 0; }
      last = bin; ++count;
    }
    if (count) atomicAdd(&hist[wave % Hist][last], count);
    __syncthreads();
    // Eight waves scan all 256 descending bins. Every wave must reach both barriers.
    unsigned count_bin = 0, inclusive = 0;
    if (j < 256) {
      for (int w = 0; w < Hist; ++w) count_bin += hist[w][255 - j];
      inclusive = count_bin;
#pragma unroll
      for (int step = 1; step < 32; step *= 2) {
        const unsigned v = __shfl_up(inclusive, step);
        if (lane >= step) inclusive += v;
      }
      if (lane == 31) prefix_gt[wave] = inclusive;
    }
    __syncthreads();
    if (j < 256) {
      for (int w = 0; w < wave; ++w) inclusive += prefix_gt[w];
      if (next.Advance(255 - j, shift, inclusive, count_bin)) cutoff = next;
    }
    __syncthreads();
    mask |= 255u << shift;
  }
  const unsigned thr = cutoff.key;
  unsigned gt = 0, eq = 0;
#pragma unroll
  for (int i = 0; i < PT; ++i) if (i < cnt) { gt += u[i] > thr; eq += u[i] == thr; }
#pragma unroll
  for (int step = 1; step < 32; step *= 2) { gt += __shfl_xor(gt, step); eq += __shfl_xor(eq, step); }
  if (lane == 0) { prefix_gt[wave] = gt; prefix_eq[wave] = eq; }
  __syncthreads();
  if (j < 32) {
    unsigned g = j < Waves ? prefix_gt[j] : 0, e = j < Waves ? prefix_eq[j] : 0;
#pragma unroll
    for (int step = 1; step < 32; step *= 2) {
      const unsigned pg = __shfl_up(g, step), pe = __shfl_up(e, step);
      if (j >= step) { g += pg; e += pe; }
    }
    if (j < Waves) { prefix_gt[j] = g; prefix_eq[j] = e; }
  }
  __syncthreads();
  // Use only the first need equal keys, including ties across waves.
  const unsigned need = cutoff.remaining;
  unsigned tie = prefix_eq[wave] - eq;
  unsigned out = prefix_gt[wave] - gt + min(tie, need);
  const unsigned lower = (1u << lane) - 1;
#pragma unroll
  for (int i = 0; i < PT; ++i) {
    if (begin + 32 * i >= end) break;  // wave uniform
    const bool valid = i < cnt;
    const unsigned eqmask = (unsigned)__ballot(valid && u[i] == thr);
    const bool keep = valid && (u[i] > thr || (u[i] == thr && tie + __popc(eqmask & lower) < need));
    const unsigned chosen = (unsigned)__ballot(keep);
    if (keep) {
      const int first = 4 * (begin + 32 * i + lane);
      const unsigned slot = out + __popc(chosen & lower);
      reinterpret_cast<int4*>(selected)[slot] = make_int4(first, first + 1, first + 2, first + 3);
    }
    tie += __popc(eqmask); out += __popc(chosen);
  }
}

inline void LaunchGlm5NextDsaPrefillSelect(const float* scores, size_t stride, int qb, int pos0, int kpool,
                                         int topk, bool tail, int sel_stride, int* ids, int* counts,
                                         hipStream_t stream) {
  const auto shape = DsaPoolShape(pos0 + qb);
  const dim3 grid(static_cast<unsigned>(qb));
  if (kpool != 4 || topk != 2048 || !tail || !shape.threads) {
    hipLaunchKernelGGL(Glm5NextDsaTopKSelectBatchKernel, grid, dim3(256), 0, stream, scores, stride, qb,
                       pos0, kpool, topk, int(tail), sel_stride, ids, counts);
    return;
  }
  auto launch = [&]<int Threads, int Items>() {
    hipLaunchKernelGGL((Glm5NextDsaSelectPools4Kernel<Threads, Items>), grid, dim3(Threads), 0, stream,
                       scores, stride, qb, pos0, topk, sel_stride, ids, counts);
  };
  if (shape.threads == 256) launch.template operator()<256, 32>();
  else if (shape.threads == 512) launch.template operator()<512, 32>();
  else if (shape.items == 32) launch.template operator()<1024, 32>();
  else launch.template operator()<1024, 64>();
}

__global__ void __launch_bounds__(256) Glm5NextMlaExpandKvKernel(
    const uint8_t* kv, const float* scale, int n, uint16_t* expanded,
    uint8_t* const* __restrict__ fp8_segs = nullptr, float* const* __restrict__ sc_segs = nullptr,
    const int32_t* __restrict__ page_ids = nullptr, int pos_shift = 0) {
  const int t = blockIdx.x;
  if (t >= n) return;
  const int col = 2 * static_cast<int>(threadIdx.x);
  const auto kv_row = Glm5NextResolveKvRow(kv, scale, fp8_segs, sc_segs, page_ids, pos_shift, t, 512);
  const float s = *kv_row.scale;
  const uchar2 v = *reinterpret_cast<const uchar2*>(kv_row.fp8 + col);
  *reinterpret_cast<ushort2*>(expanded + static_cast<size_t>(t) * 512u + static_cast<size_t>(col)) =
      make_ushort2(DsaF32ToBf16(DevE4m3FnToF32(v.x) * s), DsaF32ToBf16(DevE4m3FnToF32(v.y) * s));
}

template <bool F16_OUT, bool FAST_Q2 = false, bool EXPANDED = false>
__device__ __forceinline__ void Glm5NextMlaFlash64HeadWmmaBody(
    const uint16_t* __restrict__ qabs_bf16_qx64x512, const uint8_t* __restrict__ c_kv_fp8,
    const float* __restrict__ c_kv_scales, const int* __restrict__ sel_qxk, const int* __restrict__ n_sel_q,
    int pos0, int qb, int sel_stride, int qk_dim, void* __restrict__ out_olat_v,
    const uint16_t* __restrict__ expanded = nullptr,
    uint8_t* const* __restrict__ fp8_segs = nullptr, float* const* __restrict__ sc_segs = nullptr,
    const int32_t* __restrict__ page_ids = nullptr, int pos_shift = 0) {
#if defined(__HIP_DEVICE_COMPILE__)
  using Bf16x16 = short __attribute__((ext_vector_type(16)));
  using F32x8 = float __attribute__((ext_vector_type(8)));

  constexpr int NH = 64;
  constexpr int R = 512;
  constexpr int kStride = R + 8;    // 520: 16B aligned & zero LDS bank conflicts for Q@K^T
  constexpr int BC = 32;
  // Four heads share a softmax wave. Offset their score rows by eight banks instead of zero.
  constexpr int kScoreStride = EXPANDED ? BC + 8 : BC;
  constexpr int kVTStride = BC + 8;  // 40: 16B aligned & bank-conflict-free uint4 loads for P@V!
  constexpr float kLog2E = 1.4426950408889634f;

  const int q = static_cast<int>(blockIdx.x);
  if (q >= qb) return;
  const int n_keys = sel_qxk ? n_sel_q[q] : (pos0 + q + 1);
  if (n_keys <= 0) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;  // 0..15
  const int row0 = lane >> 4;
  const int col16 = lane & 15;
  const float scale = rsqrtf(static_cast<float>(qk_dim));

  // The transpose reuses the key and score storage after softmax.
  union SharedMla64Buf {
    struct {
      alignas(16) uint16_t kv[BC * kStride];
      alignas(16) float s_part[2 * NH][kScoreStride];
    } qk;
    alignas(16) uint16_t v_t[R * kVTStride];
  };
  alignas(16) __shared__ SharedMla64Buf s_shared;
  alignas(16) __shared__ uint16_t s_P[NH][kScoreStride];
  __shared__ float s_fp8_lut[256];               //  1.02 KiB (bit-exact E4M3FN LUT, replaces branchy ldexpf!)
  __shared__ float s_m[NH];
  __shared__ float s_l[NH];
  __shared__ float s_alpha[NH];

  if constexpr (!EXPANDED) {
    if (tid < 256) s_fp8_lut[tid] = DevE4m3FnToF32(static_cast<uint8_t>(tid));
  }
  if (tid < NH) {
    s_m[tid] = -1e30f;
    s_l[tid] = 0.0f;
    s_alpha[tid] = 1.0f;
  }
  __syncthreads();

  const uint16_t* q_tok = qabs_bf16_qx64x512 + static_cast<size_t>(q) * static_cast<size_t>(NH * R);
  const int* sel_q = sel_qxk ? (sel_qxk + static_cast<size_t>(q) * static_cast<size_t>(sel_stride)) : nullptr;

  // Wave decomposition:
  //   Step 1 (Q@K^T): hg = warp>>2 (0..3 -> 16 heads), kn = (warp>>1)&1 (0..1 -> 16 keys), wk = warp&1 (0..1 -> 256 cols)
  //   Step 3 (P@V):   hg = warp>>2 (0..3 -> 16 heads), r_blk = warp&3 (0..3 -> 128 cols = 8x16 tiles in acc_o[8])
  const int hg = warp >> 2;
  const int kn = (warp >> 1) & 1;
  const int wk = warp & 1;
  const int r_blk = warp & 3;
  const int q_head = hg * 16 + col16;
  const uint16_t* q_row = q_tok + static_cast<size_t>(q_head) * static_cast<size_t>(R);
  // The four-column step hits just two bank groups on transposed stores. Rotate the four
  // eight-key strips within each column without changing the source or destination pair.
  const int strip = EXPANDED ? ((tid >> 1) & 3) : 0;
  const int tr_rb = ((tid >> 7) ^ strip) * 8;
  const int tr_cb = (tid & 127) * 4;

  F32x8 acc_o[8] = {};

  // Half-wave-split register cache of q_row[wk4*128 .. +127] (only 32 VGPRs/thread -> zero global q_abs re-reads!).
  // Lanes 0..15 hold kb = 0,16,32,48; lanes 16..31 hold kb = 64,80,96,112 (exact same q_head = hg*16+col16!).
  Bf16x16 q_reg[EXPANDED ? 8 : (FAST_Q2 ? 4 : 1)];
  if constexpr (FAST_Q2) {
    const int k_begin = (warp & 3) * 128;
    // Sparse queries reuse both halves across all key tiles. Keep them
    // together to remove the 32 cross-lane exchanges per tile.
    const int half_off = EXPANDED ? 0 : row0 * 64;
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      uint4* qp = reinterpret_cast<uint4*>(&q_reg[t]);
      const uint4* q4 = reinterpret_cast<const uint4*>(q_row + k_begin + half_off + t * 16);
      qp[0] = q4[0];
      qp[1] = q4[1];
      if constexpr (EXPANDED) {
        auto* upper = reinterpret_cast<uint4*>(&q_reg[t + 4]);
        upper[0] = q4[8];
        upper[1] = q4[9];
      }
    }
  }

  // Clamp the gather before reading the selected ID. Mask the partial tile
  // when publishing it to LDS so the global reads stay on one control path.
  uint4 tile[4];
  auto fetch = [&](int k) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int c = (tid >> 6) + j * 8;
      const int r = (tid & 63) * 8;
      const int tok = sel_q[min(n_keys - 1, k + c)];
      tile[j] = *reinterpret_cast<const uint4*>(expanded + size_t(tok) * R + r);
    }
  };
  if constexpr (EXPANDED) fetch(0);
  for (int k0 = 0; k0 < n_keys; k0 += BC) {
    const int nk = ((k0 + BC) <= n_keys) ? BC : (n_keys - k0);
    if constexpr (EXPANDED) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int c = (tid >> 6) + j * 8;
        *reinterpret_cast<uint4*>(s_shared.qk.kv + c * kStride + (tid & 63) * 8) =
            c < nk ? tile[j] : make_uint4(0, 0, 0, 0);
      }
    } else {
      for (int i = tid; i < BC * (R / 8); i += 512) {
        const int c = i >> 6;
        const int r = (i & 63) << 3;
        uint4* dst4 = reinterpret_cast<uint4*>(&s_shared.qk.kv[c * kStride + r]);
        if (c < nk) {
          const int tok = sel_q ? sel_q[k0 + c] : (k0 + c);
          const auto kv_row = Glm5NextResolveKvRow(c_kv_fp8, c_kv_scales, fp8_segs, sc_segs,
                                                  page_ids, pos_shift, tok, R);
          const float sc = *kv_row.scale;
          const uint2 raw = *reinterpret_cast<const uint2*>(kv_row.fp8 + r);
          const uint32_t lo = raw.x, hi = raw.y;
          const uint32_t p0 = static_cast<uint32_t>(DsaF32ToBf16(s_fp8_lut[lo & 0xFFu] * sc)) |
                              (static_cast<uint32_t>(DsaF32ToBf16(s_fp8_lut[(lo >> 8) & 0xFFu] * sc)) << 16);
          const uint32_t p1 = static_cast<uint32_t>(DsaF32ToBf16(s_fp8_lut[(lo >> 16) & 0xFFu] * sc)) |
                              (static_cast<uint32_t>(DsaF32ToBf16(s_fp8_lut[lo >> 24] * sc)) << 16);
          const uint32_t p2 = static_cast<uint32_t>(DsaF32ToBf16(s_fp8_lut[hi & 0xFFu] * sc)) |
                              (static_cast<uint32_t>(DsaF32ToBf16(s_fp8_lut[(hi >> 8) & 0xFFu] * sc)) << 16);
          const uint32_t p3 = static_cast<uint32_t>(DsaF32ToBf16(s_fp8_lut[(hi >> 16) & 0xFFu] * sc)) |
                              (static_cast<uint32_t>(DsaF32ToBf16(s_fp8_lut[hi >> 24] * sc)) << 16);
          *dst4 = make_uint4(p0, p1, p2, p3);
        } else {
          *dst4 = make_uint4(0u, 0u, 0u, 0u);
        }
      }
    }
    __syncthreads();

    if constexpr (EXPANDED) {
      fetch(k0 + BC);
      __builtin_amdgcn_sched_barrier(0);
    }

    // 1. S[64, 32] = Q[64, 512] @ K[32, 512]^T:
    //    - FAST_Q2 (default mode, !CRUCIBLE_EXACT): register-cached Q + 2x Q-reuse (zero q_abs re-reads!).
    //    - !FAST_Q2 (CRUCIBLE_EXACT=1): exact wk=0..1 2-split order matching baseline bit-for-bit!
    if constexpr (FAST_Q2) {
      F32x8 s_acc0 = {};
      F32x8 s_acc1 = {};
      const int wk4 = warp & 3;
      const int k_begin = wk4 * 128;
#pragma unroll
      for (int t = 0; t < 4; ++t) {
        const uint32_t* my = reinterpret_cast<const uint32_t*>(&q_reg[t]);
        uint32_t pt[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          if constexpr (EXPANDED) pt[j] = reinterpret_cast<const uint32_t*>(&q_reg[t + 4])[j];
          else pt[j] = __shfl_xor(my[j], 16, 32);
        }

        // First half: kb = k_begin + t * 16 (from half_w == 0).
        {
          const int kb = k_begin + t * 16;
          Bf16x16 a, b0, b1;
          uint32_t* au = reinterpret_cast<uint32_t*>(&a);
#pragma unroll
          for (int j = 0; j < 8; ++j) au[j] = (!EXPANDED && row0) ? pt[j] : my[j];
          uint4* bp0 = reinterpret_cast<uint4*>(&b0);
          uint4* bp1 = reinterpret_cast<uint4*>(&b1);
          const uint4* sk0 = reinterpret_cast<const uint4*>(&s_shared.qk.kv[col16 * kStride + kb]);
          const uint4* sk1 = reinterpret_cast<const uint4*>(&s_shared.qk.kv[(16 + col16) * kStride + kb]);
          bp0[0] = sk0[0]; bp0[1] = sk0[1];
          bp1[0] = sk1[0]; bp1[1] = sk1[1];
          s_acc0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b0, s_acc0);
          s_acc1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b1, s_acc1);
        }
        // Second half: kb = k_begin + 64 + t * 16 (from half_w == 1).
        {
          const int kb = k_begin + 64 + t * 16;
          Bf16x16 a, b0, b1;
          uint32_t* au = reinterpret_cast<uint32_t*>(&a);
#pragma unroll
          for (int j = 0; j < 8; ++j) au[j] = (!EXPANDED && row0) ? my[j] : pt[j];
          uint4* bp0 = reinterpret_cast<uint4*>(&b0);
          uint4* bp1 = reinterpret_cast<uint4*>(&b1);
          const uint4* sk0 = reinterpret_cast<const uint4*>(&s_shared.qk.kv[col16 * kStride + kb]);
          const uint4* sk1 = reinterpret_cast<const uint4*>(&s_shared.qk.kv[(16 + col16) * kStride + kb]);
          bp0[0] = sk0[0]; bp0[1] = sk0[1];
          bp1[0] = sk1[0]; bp1[1] = sk1[1];
          s_acc0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b0, s_acc0);
          s_acc1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b1, s_acc1);
        }
      }
      if (wk4 < 2) {
#pragma unroll
        for (int z = 0; z < 8; ++z) {
          const int h_idx = hg * 16 + row0 + 2 * z;
          s_shared.qk.s_part[wk4 * NH + h_idx][col16] = s_acc0[z];
          s_shared.qk.s_part[wk4 * NH + h_idx][16 + col16] = s_acc1[z];
        }
      }
      __syncthreads();
      if (wk4 >= 2) {
        const int slot = wk4 - 2;
#pragma unroll
        for (int z = 0; z < 8; ++z) {
          const int h_idx = hg * 16 + row0 + 2 * z;
          s_shared.qk.s_part[slot * NH + h_idx][col16] += s_acc0[z];
          s_shared.qk.s_part[slot * NH + h_idx][16 + col16] += s_acc1[z];
        }
      }
      __syncthreads();
    } else {
      F32x8 s_acc = {};
      const int k_begin = wk * 256;
      const int c_off = kn * 16 + col16;
      for (int kb = k_begin; kb < k_begin + 256; kb += 16) {
        Bf16x16 a, b;
        uint4* ap = reinterpret_cast<uint4*>(&a);
        uint4* bp = reinterpret_cast<uint4*>(&b);
        const uint4* q4 = reinterpret_cast<const uint4*>(q_row + kb);
        const uint4* sk4 = reinterpret_cast<const uint4*>(&s_shared.qk.kv[c_off * kStride + kb]);
        ap[0] = q4[0];
        ap[1] = q4[1];
        bp[0] = sk4[0];
        bp[1] = sk4[1];
        s_acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, s_acc);
      }
#pragma unroll
      for (int z = 0; z < 8; ++z) {
        const int h_idx = hg * 16 + row0 + 2 * z;
        s_shared.qk.s_part[wk * NH + h_idx][c_off] = s_acc[z];
      }
      __syncthreads();
    }

    // 2. 512-thread parallel online softmax across ALL 64 heads (8 threads/head x 4 cols/thread, 1-cycle exp2f!).
    {
      const int h = tid >> 3;
      const int c0 = tid & 7;
      const int c1 = c0 + 8;
      const int c2 = c0 + 16;
      const int c3 = c0 + 24;
      const float v0 =
          (c0 < nk) ? ((s_shared.qk.s_part[h][c0] + s_shared.qk.s_part[NH + h][c0]) * scale) : -1e30f;
      const float v1 =
          (c1 < nk) ? ((s_shared.qk.s_part[h][c1] + s_shared.qk.s_part[NH + h][c1]) * scale) : -1e30f;
      const float v2 =
          (c2 < nk) ? ((s_shared.qk.s_part[h][c2] + s_shared.qk.s_part[NH + h][c2]) * scale) : -1e30f;
      const float v3 =
          (c3 < nk) ? ((s_shared.qk.s_part[h][c3] + s_shared.qk.s_part[NH + h][c3]) * scale) : -1e30f;
      float mx = fmaxf(fmaxf(v0, v1), fmaxf(v2, v3));
      mx = fmaxf(mx, __shfl_xor(mx, 4, 8));
      mx = fmaxf(mx, __shfl_xor(mx, 2, 8));
      mx = fmaxf(mx, __shfl_xor(mx, 1, 8));

      const float m_prev = s_m[h];
      const float m_new = fmaxf(m_prev, mx);
      const float alpha = (s_l[h] > 0.0f) ? exp2f((m_prev - m_new) * kLog2E) : 0.0f;
      const float p0 = (c0 < nk) ? exp2f((v0 - m_new) * kLog2E) : 0.0f;
      const float p1 = (c1 < nk) ? exp2f((v1 - m_new) * kLog2E) : 0.0f;
      const float p2 = (c2 < nk) ? exp2f((v2 - m_new) * kLog2E) : 0.0f;
      const float p3 = (c3 < nk) ? exp2f((v3 - m_new) * kLog2E) : 0.0f;
      s_P[h][c0] = DsaF32ToBf16(p0);
      s_P[h][c1] = DsaF32ToBf16(p1);
      s_P[h][c2] = DsaF32ToBf16(p2);
      s_P[h][c3] = DsaF32ToBf16(p3);
      float ps = (p0 + p1) + (p2 + p3);
      ps += __shfl_xor(ps, 4, 8);
      ps += __shfl_xor(ps, 2, 8);
      ps += __shfl_xor(ps, 1, 8);
      if (c0 == 0) {
        s_alpha[h] = alpha;
        s_m[h] = m_new;
        s_l[h] = fmaf(s_l[h], alpha, ps);
      }
    }
    __syncthreads();

    // 2.5. In-place 512-thread register transpose s_kv[32, 520] -> s_v_T[512, 40] (replaces 256 scalar u16 loads with 32 uint4!).
    {
      uint32_t t_col[4][4];
#pragma unroll
      for (int pr = 0; pr < 4; ++pr) {
        const uint2 r0 = *reinterpret_cast<const uint2*>(&s_shared.qk.kv[(tr_rb + 2 * pr) * kStride + tr_cb]);
        const uint2 r1 = *reinterpret_cast<const uint2*>(&s_shared.qk.kv[(tr_rb + 2 * pr + 1) * kStride + tr_cb]);
        t_col[0][pr] = (r0.x & 0xFFFFu) | ((r1.x & 0xFFFFu) << 16);
        t_col[1][pr] = (r0.x >> 16) | (r1.x & 0xFFFF0000u);
        t_col[2][pr] = (r0.y & 0xFFFFu) | ((r1.y & 0xFFFFu) << 16);
        t_col[3][pr] = (r0.y >> 16) | (r1.y & 0xFFFF0000u);
      }
      __syncthreads();
#pragma unroll
      for (int dc = 0; dc < 4; ++dc) {
        *reinterpret_cast<uint4*>(&s_shared.v_t[(tr_cb + dc) * kVTStride + tr_rb]) =
            make_uint4(t_col[dc][0], t_col[dc][1], t_col[dc][2], t_col[dc][3]);
      }
      __syncthreads();
    }

    // 3. Rescale O by alpha and accumulate O[64, 512] += P[64, 32] @ V[32, 512] via bank-conflict-free uint4 LDS loads!
#pragma unroll
    for (int z = 0; z < 8; ++z) {
      const float al = s_alpha[hg * 16 + row0 + 2 * z];
#pragma unroll
      for (int ni = 0; ni < 8; ++ni) acc_o[ni][z] *= al;
    }
    for (int kb = 0; kb < BC; kb += 16) {
      Bf16x16 a;
      uint4* ap = reinterpret_cast<uint4*>(&a);
      const uint4* sp4 = reinterpret_cast<const uint4*>(&s_P[q_head][kb]);
      ap[0] = sp4[0];
      ap[1] = sp4[1];
#pragma unroll
      for (int ni = 0; ni < 8; ++ni) {
        const int col_r = (r_blk * 8 + ni) * 16 + col16;
        Bf16x16 b;
        uint4* bp = reinterpret_cast<uint4*>(&b);
        const uint4* sv4 = reinterpret_cast<const uint4*>(&s_shared.v_t[col_r * kVTStride + kb]);
        bp[0] = sv4[0];
        bp[1] = sv4[1];
        acc_o[ni] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, acc_o[ni]);
      }
    }
    __syncthreads();
  }

  // Final normalize by 1 / l and write out_olat (FP32 or direct FP16 for 4x lower UnabsorbV DRAM bandwidth!).
#pragma unroll
  for (int z = 0; z < 8; ++z) {
    const int h_idx = hg * 16 + row0 + 2 * z;
    const float inv_l = (s_l[h_idx] > 0.0f) ? (1.0f / s_l[h_idx]) : 0.0f;
    const size_t row_dst =
        (static_cast<size_t>(q) * static_cast<size_t>(NH) + static_cast<size_t>(h_idx)) * static_cast<size_t>(R);
#pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
      const int col_r = (r_blk * 8 + ni) * 16 + col16;
      const float val = acc_o[ni][z] * inv_l;
      if constexpr (F16_OUT) {
        reinterpret_cast<__half*>(out_olat_v)[row_dst + static_cast<size_t>(col_r)] = __float2half(val);
      } else {
        reinterpret_cast<float*>(out_olat_v)[row_dst + static_cast<size_t>(col_r)] = val;
      }
    }
  }
#endif
}

// ---------------------------------------------------------------------------
// High-bandwidth Shared-KV Split-K 64-Head WMMA Sparse MLA Decode/Verify (T=1..16, !CRUCIBLE_EXACT)
// Eliminates 64x redundant per-head FP8 KV reads & scalar FMA at pos > 2048 (9.7 ms -> ~2.5 ms at T=4!).
// ---------------------------------------------------------------------------

// Stage 1: 128-block (2 half-R blocks per head -> zero wave tail on 40 CUs!) F16 W_uk absorb -> BF16 q_abs[B, nh, 512].
// Reads W_uk ONCE across all B_act tokens. Grid: (nh, 2), Block: 256 threads. SCRATCH=0.
template <int B_CAP>
__global__ void __launch_bounds__(256) Glm5NextMlaAbsorbQDecodeBf16Kernel(
    const float* __restrict__ q_bxnhxd, const __half* __restrict__ w_uk_hxDxR,
    int B_act, int n_heads, int qk_dim, uint16_t* __restrict__ out_qabs_bf16_bxnhx512) {
  static_assert(B_CAP == 1 || B_CAP == 4 || B_CAP == 8 || B_CAP == 16);
  constexpr int R = 512;
  const int h = static_cast<int>(blockIdx.x);
  const int half_r = static_cast<int>(blockIdx.y);  // 0 -> cols 0..255, 1 -> cols 256..511
  if (h >= n_heads || half_r >= 2 || B_act <= 0 || qk_dim <= 0 || qk_dim > kMlaMaxHeadDim) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int col = half_r * 256 + tid;
  const size_t q_row_stride = static_cast<size_t>(n_heads) * static_cast<size_t>(qk_dim);

  alignas(16) __shared__ float s_q[B_CAP * kMlaMaxHeadDim];  // <= 16 KiB at B_CAP=16 -> 3 WGs/CU!
  for (int b = 0; b < B_act; ++b) {
    if (tid < qk_dim) {
      s_q[b * kMlaMaxHeadDim + tid] =
          q_bxnhxd[static_cast<size_t>(b) * q_row_stride + static_cast<size_t>(h) * static_cast<size_t>(qk_dim) + tid];
    }
  }
  __syncthreads();

  const __half* wuk = w_uk_hxDxR + static_cast<size_t>(h) * static_cast<size_t>(qk_dim) * static_cast<size_t>(R) + col;
  float acc[B_CAP];
#pragma unroll
  for (int b = 0; b < B_CAP; ++b) acc[b] = 0.0f;

  for (int d = 0; d < qk_dim; ++d) {
    const float wv = __half2float(wuk[static_cast<size_t>(d) * static_cast<size_t>(R)]);
#pragma unroll
    for (int b = 0; b < B_CAP; ++b) {
      if (b < B_act) acc[b] = fmaf(s_q[b * kMlaMaxHeadDim + d], wv, acc[b]);
    }
  }

#pragma unroll
  for (int b = 0; b < B_CAP; ++b) {
    if (b < B_act) {
      out_qabs_bf16_bxnhx512[(static_cast<size_t>(b) * static_cast<size_t>(n_heads) + static_cast<size_t>(h)) * R +
                             static_cast<size_t>(col)] = DsaF32ToBf16(acc[b]);
    }
  }
}

// Stage 2a: Split-K Shared-KV 64-Head BF16 WMMA online softmax across Glm5NextMlaDecodeBatchArgs (T=1..16).
// Loads each FP8 KV row ONCE for ALL 64 heads (64x less KV traffic!) and splits 2048 keys across S_k blocks
// so 16..32 blocks saturate the 40-CU GPU! Grid: (S_k, B_act), Block: 512 threads. SCRATCH=0.
__global__ void __launch_bounds__(512) Glm5NextMlaFlash64HeadSplitKWmmaKernel(
    const uint16_t* __restrict__ qabs_bf16_bx64x512, Glm5NextMlaDecodeBatchArgs args,
    int B_act, int qk_dim, float* __restrict__ out_o_part_bxsx64x512,
    float* __restrict__ out_m_part_bxsx64, float* __restrict__ out_l_part_bxsx64) {
#if defined(__HIP_DEVICE_COMPILE__)
  using Bf16x16 = short __attribute__((ext_vector_type(16)));
  using F32x8 = float __attribute__((ext_vector_type(8)));

  constexpr int NH = 64;
  constexpr int R = 512;
  constexpr int kStride = R + 8;
  constexpr int BC = 32;
  constexpr int kVTStride = BC + 8;
  constexpr float kLog2E = 1.4426950408889634f;

  const int s_idx = static_cast<int>(blockIdx.x);
  const int n_splits = static_cast<int>(gridDim.x);
  const int q = static_cast<int>(blockIdx.y);
  if (q >= B_act || s_idx >= n_splits) return;

  const int n_keys = args.n_sel_dev[q] ? *args.n_sel_dev[q] : args.fixed_n_sel[q];
  const uint8_t* c_kv_fp8 = args.kv_fp8[q];
  const float* c_kv_scales = args.kv_scale[q];
  uint8_t* const* fp8_segs = args.kv_fp8_segs[q];
  float* const* sc_segs = args.kv_scale_segs[q];
  const int32_t* page_ids = args.page_ids[q];
  const int pos_shift = args.pos_shift[q];
  const int* sel_q = args.sel[q];

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int row0 = lane >> 4;
  const int col16 = lane & 15;
  const float scale = rsqrtf(static_cast<float>(qk_dim));

  const int slot_id = q * n_splits + s_idx;
  const int total_tiles = (n_keys + BC - 1) / BC;
  const int tile_begin = (total_tiles * s_idx) / n_splits;
  const int tile_end = (total_tiles * (s_idx + 1)) / n_splits;
  if (tile_begin >= tile_end) {
    if (tid < NH) {
      out_m_part_bxsx64[static_cast<size_t>(slot_id) * NH + tid] = -1e30f;
      out_l_part_bxsx64[static_cast<size_t>(slot_id) * NH + tid] = 0.0f;
    }
    return;
  }

  union SharedMla64Buf {
    struct {
      alignas(16) uint16_t kv[BC * kStride];
      alignas(16) float s_part[2 * NH][BC];
    } qk;
    alignas(16) uint16_t v_t[R * kVTStride];
  };
  alignas(16) __shared__ SharedMla64Buf s_shared;
  alignas(16) __shared__ uint16_t s_P[NH][BC];
  __shared__ float s_fp8_lut[256];
  __shared__ float s_m[NH];
  __shared__ float s_l[NH];
  __shared__ float s_alpha[NH];

  if (tid < 256) s_fp8_lut[tid] = DevE4m3FnToF32(static_cast<uint8_t>(tid));
  if (tid < NH) {
    s_m[tid] = -1e30f;
    s_l[tid] = 0.0f;
    s_alpha[tid] = 1.0f;
  }
  __syncthreads();

  const uint16_t* q_tok = qabs_bf16_bx64x512 + static_cast<size_t>(q) * static_cast<size_t>(NH * R);
  const int hg = warp >> 2;
  const int r_blk = warp & 3;
  const int q_head = hg * 16 + col16;
  const uint16_t* q_row = q_tok + static_cast<size_t>(q_head) * static_cast<size_t>(R);
  const int tr_rb = (tid >> 7) * 8;
  const int tr_cb = (tid & 127) * 4;

  F32x8 acc_o[8] = {};
  Bf16x16 q_reg[4];
  {
    const int k_begin = (warp & 3) * 128;
    const int half_off = row0 * 64;
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      uint4* qp = reinterpret_cast<uint4*>(&q_reg[t]);
      const uint4* q4 = reinterpret_cast<const uint4*>(q_row + k_begin + half_off + t * 16);
      qp[0] = q4[0];
      qp[1] = q4[1];
    }
  }

  for (int tile_i = tile_begin; tile_i < tile_end; ++tile_i) {
    const int k0 = tile_i * BC;
    const int nk = ((k0 + BC) <= n_keys) ? BC : (n_keys - k0);
    for (int i = tid; i < BC * (R / 8); i += 512) {
      const int c = i >> 6;
      const int r = (i & 63) << 3;
      uint4* dst4 = reinterpret_cast<uint4*>(&s_shared.qk.kv[c * kStride + r]);
      if (c < nk) {
        const int tok = sel_q ? sel_q[k0 + c] : (k0 + c);
        const auto kv_row = Glm5NextResolveKvRow(c_kv_fp8, c_kv_scales, fp8_segs, sc_segs,
                                                page_ids, pos_shift, tok, R);
        const float sc = *kv_row.scale;
        const uint2 raw = *reinterpret_cast<const uint2*>(kv_row.fp8 + r);
        const uint32_t lo = raw.x, hi = raw.y;
        const uint32_t p0 = static_cast<uint32_t>(DsaF32ToBf16(s_fp8_lut[lo & 0xFFu] * sc)) |
                            (static_cast<uint32_t>(DsaF32ToBf16(s_fp8_lut[(lo >> 8) & 0xFFu] * sc)) << 16);
        const uint32_t p1 = static_cast<uint32_t>(DsaF32ToBf16(s_fp8_lut[(lo >> 16) & 0xFFu] * sc)) |
                            (static_cast<uint32_t>(DsaF32ToBf16(s_fp8_lut[lo >> 24] * sc)) << 16);
        const uint32_t p2 = static_cast<uint32_t>(DsaF32ToBf16(s_fp8_lut[hi & 0xFFu] * sc)) |
                            (static_cast<uint32_t>(DsaF32ToBf16(s_fp8_lut[(hi >> 8) & 0xFFu] * sc)) << 16);
        const uint32_t p3 = static_cast<uint32_t>(DsaF32ToBf16(s_fp8_lut[(hi >> 16) & 0xFFu] * sc)) |
                            (static_cast<uint32_t>(DsaF32ToBf16(s_fp8_lut[hi >> 24] * sc)) << 16);
        *dst4 = make_uint4(p0, p1, p2, p3);
      } else {
        *dst4 = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    __syncthreads();

    {
      F32x8 s_acc0 = {};
      F32x8 s_acc1 = {};
      const int wk4 = warp & 3;
      const int k_begin = wk4 * 128;
#pragma unroll
      for (int t = 0; t < 4; ++t) {
        const uint32_t* my = reinterpret_cast<const uint32_t*>(&q_reg[t]);
        uint32_t pt[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) pt[j] = __shfl_xor(my[j], 16, 32);
        {
          const int kb = k_begin + t * 16;
          Bf16x16 a, b0, b1;
          uint32_t* au = reinterpret_cast<uint32_t*>(&a);
#pragma unroll
          for (int j = 0; j < 8; ++j) au[j] = row0 ? pt[j] : my[j];
          uint4* bp0 = reinterpret_cast<uint4*>(&b0);
          uint4* bp1 = reinterpret_cast<uint4*>(&b1);
          const uint4* sk0 = reinterpret_cast<const uint4*>(&s_shared.qk.kv[col16 * kStride + kb]);
          const uint4* sk1 = reinterpret_cast<const uint4*>(&s_shared.qk.kv[(16 + col16) * kStride + kb]);
          bp0[0] = sk0[0]; bp0[1] = sk0[1];
          bp1[0] = sk1[0]; bp1[1] = sk1[1];
          s_acc0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b0, s_acc0);
          s_acc1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b1, s_acc1);
        }
        {
          const int kb = k_begin + 64 + t * 16;
          Bf16x16 a, b0, b1;
          uint32_t* au = reinterpret_cast<uint32_t*>(&a);
#pragma unroll
          for (int j = 0; j < 8; ++j) au[j] = row0 ? my[j] : pt[j];
          uint4* bp0 = reinterpret_cast<uint4*>(&b0);
          uint4* bp1 = reinterpret_cast<uint4*>(&b1);
          const uint4* sk0 = reinterpret_cast<const uint4*>(&s_shared.qk.kv[col16 * kStride + kb]);
          const uint4* sk1 = reinterpret_cast<const uint4*>(&s_shared.qk.kv[(16 + col16) * kStride + kb]);
          bp0[0] = sk0[0]; bp0[1] = sk0[1];
          bp1[0] = sk1[0]; bp1[1] = sk1[1];
          s_acc0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b0, s_acc0);
          s_acc1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b1, s_acc1);
        }
      }
      if (wk4 < 2) {
#pragma unroll
        for (int z = 0; z < 8; ++z) {
          const int h_idx = hg * 16 + row0 + 2 * z;
          s_shared.qk.s_part[wk4 * NH + h_idx][col16] = s_acc0[z];
          s_shared.qk.s_part[wk4 * NH + h_idx][16 + col16] = s_acc1[z];
        }
      }
      __syncthreads();
      if (wk4 >= 2) {
        const int slot = wk4 - 2;
#pragma unroll
        for (int z = 0; z < 8; ++z) {
          const int h_idx = hg * 16 + row0 + 2 * z;
          s_shared.qk.s_part[slot * NH + h_idx][col16] += s_acc0[z];
          s_shared.qk.s_part[slot * NH + h_idx][16 + col16] += s_acc1[z];
        }
      }
      __syncthreads();
    }

    {
      const int h = tid >> 3;
      const int c0 = tid & 7;
      const int c1 = c0 + 8;
      const int c2 = c0 + 16;
      const int c3 = c0 + 24;
      const float v0 = (c0 < nk) ? ((s_shared.qk.s_part[h][c0] + s_shared.qk.s_part[NH + h][c0]) * scale) : -1e30f;
      const float v1 = (c1 < nk) ? ((s_shared.qk.s_part[h][c1] + s_shared.qk.s_part[NH + h][c1]) * scale) : -1e30f;
      const float v2 = (c2 < nk) ? ((s_shared.qk.s_part[h][c2] + s_shared.qk.s_part[NH + h][c2]) * scale) : -1e30f;
      const float v3 = (c3 < nk) ? ((s_shared.qk.s_part[h][c3] + s_shared.qk.s_part[NH + h][c3]) * scale) : -1e30f;
      float mx = fmaxf(fmaxf(v0, v1), fmaxf(v2, v3));
      mx = fmaxf(mx, __shfl_xor(mx, 4, 8));
      mx = fmaxf(mx, __shfl_xor(mx, 2, 8));
      mx = fmaxf(mx, __shfl_xor(mx, 1, 8));

      const float m_prev = s_m[h];
      const float m_new = fmaxf(m_prev, mx);
      const float alpha = (s_l[h] > 0.0f) ? exp2f((m_prev - m_new) * kLog2E) : 0.0f;
      const float p0 = (c0 < nk) ? exp2f((v0 - m_new) * kLog2E) : 0.0f;
      const float p1 = (c1 < nk) ? exp2f((v1 - m_new) * kLog2E) : 0.0f;
      const float p2 = (c2 < nk) ? exp2f((v2 - m_new) * kLog2E) : 0.0f;
      const float p3 = (c3 < nk) ? exp2f((v3 - m_new) * kLog2E) : 0.0f;
      s_P[h][c0] = DsaF32ToBf16(p0);
      s_P[h][c1] = DsaF32ToBf16(p1);
      s_P[h][c2] = DsaF32ToBf16(p2);
      s_P[h][c3] = DsaF32ToBf16(p3);
      float ps = (p0 + p1) + (p2 + p3);
      ps += __shfl_xor(ps, 4, 8);
      ps += __shfl_xor(ps, 2, 8);
      ps += __shfl_xor(ps, 1, 8);
      if (c0 == 0) {
        s_alpha[h] = alpha;
        s_m[h] = m_new;
        s_l[h] = fmaf(s_l[h], alpha, ps);
      }
    }
    __syncthreads();

    {
      uint32_t t_col[4][4];
#pragma unroll
      for (int pr = 0; pr < 4; ++pr) {
        const uint2 r0 = *reinterpret_cast<const uint2*>(&s_shared.qk.kv[(tr_rb + 2 * pr) * kStride + tr_cb]);
        const uint2 r1 = *reinterpret_cast<const uint2*>(&s_shared.qk.kv[(tr_rb + 2 * pr + 1) * kStride + tr_cb]);
        t_col[0][pr] = (r0.x & 0xFFFFu) | ((r1.x & 0xFFFFu) << 16);
        t_col[1][pr] = (r0.x >> 16) | (r1.x & 0xFFFF0000u);
        t_col[2][pr] = (r0.y & 0xFFFFu) | ((r1.y & 0xFFFFu) << 16);
        t_col[3][pr] = (r0.y >> 16) | (r1.y & 0xFFFF0000u);
      }
      __syncthreads();
#pragma unroll
      for (int dc = 0; dc < 4; ++dc) {
        *reinterpret_cast<uint4*>(&s_shared.v_t[(tr_cb + dc) * kVTStride + tr_rb]) =
            make_uint4(t_col[dc][0], t_col[dc][1], t_col[dc][2], t_col[dc][3]);
      }
      __syncthreads();
    }

#pragma unroll
    for (int z = 0; z < 8; ++z) {
      const float al = s_alpha[hg * 16 + row0 + 2 * z];
#pragma unroll
      for (int ni = 0; ni < 8; ++ni) acc_o[ni][z] *= al;
    }
    for (int kb = 0; kb < BC; kb += 16) {
      Bf16x16 a;
      uint4* ap = reinterpret_cast<uint4*>(&a);
      const uint4* sp4 = reinterpret_cast<const uint4*>(&s_P[q_head][kb]);
      ap[0] = sp4[0];
      ap[1] = sp4[1];
#pragma unroll
      for (int ni = 0; ni < 8; ++ni) {
        const int col_r = (r_blk * 8 + ni) * 16 + col16;
        Bf16x16 b;
        uint4* bp = reinterpret_cast<uint4*>(&b);
        const uint4* sv4 = reinterpret_cast<const uint4*>(&s_shared.v_t[col_r * kVTStride + kb]);
        bp[0] = sv4[0];
        bp[1] = sv4[1];
        acc_o[ni] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, acc_o[ni]);
      }
    }
    __syncthreads();
  }

  if (tid < NH) {
    out_m_part_bxsx64[static_cast<size_t>(slot_id) * NH + tid] = s_m[tid];
    out_l_part_bxsx64[static_cast<size_t>(slot_id) * NH + tid] = s_l[tid];
  }
#pragma unroll
  for (int z = 0; z < 8; ++z) {
    const int h_idx = hg * 16 + row0 + 2 * z;
    const size_t row_dst =
        (static_cast<size_t>(slot_id) * static_cast<size_t>(NH) + static_cast<size_t>(h_idx)) * static_cast<size_t>(R);
#pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
      const int col_r = (r_blk * 8 + ni) * 16 + col16;
      out_o_part_bxsx64x512[row_dst + static_cast<size_t>(col_r)] = acc_o[ni][z];
    }
  }
#endif
}

// Stage 2b: Merge S_k split-K online softmax partials -> FP16 o_lat[B_act, 64, 512].
// Grid: (64, B_act), Block: 256 threads. SCRATCH=0.
__global__ void __launch_bounds__(256) Glm5NextMlaSplitKMergeKernel(
    const float* __restrict__ o_part_bxsx64x512, const float* __restrict__ m_part_bxsx64,
    const float* __restrict__ l_part_bxsx64, int B_act, int n_splits, __half* __restrict__ out_olat_f16_bx64x512) {
  constexpr int NH = 64;
  constexpr int R = 512;
  constexpr float kLog2E = 1.4426950408889634f;
  const int h = static_cast<int>(blockIdx.x);
  const int q = static_cast<int>(blockIdx.y);
  if (h >= NH || q >= B_act || n_splits <= 0 || n_splits > 16) return;

  const int tid = static_cast<int>(threadIdx.x);
  __shared__ float s_w[16];
  __shared__ float s_inv_l;

  if (tid == 0) {
    float m_tot = -1e30f;
    for (int s = 0; s < n_splits; ++s) {
      const size_t idx = static_cast<size_t>(q * n_splits + s) * NH + h;
      if (l_part_bxsx64[idx] > 0.0f && m_part_bxsx64[idx] > m_tot) m_tot = m_part_bxsx64[idx];
    }
    float l_tot = 0.0f;
    for (int s = 0; s < n_splits; ++s) {
      const size_t idx = static_cast<size_t>(q * n_splits + s) * NH + h;
      const float ls = l_part_bxsx64[idx];
      if (ls > 0.0f) {
        const float w = exp2f((m_part_bxsx64[idx] - m_tot) * kLog2E);
        s_w[s] = w;
        l_tot = fmaf(ls, w, l_tot);
      } else {
        s_w[s] = 0.0f;
      }
    }
    s_inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
  }
  __syncthreads();

  float o0 = 0.0f, o1 = 0.0f;
  for (int s = 0; s < n_splits; ++s) {
    const float w = s_w[s];
    if (w > 0.0f) {
      const float* row =
          o_part_bxsx64x512 + (static_cast<size_t>(q * n_splits + s) * NH + static_cast<size_t>(h)) * R;
      o0 = fmaf(w, row[tid], o0);
      o1 = fmaf(w, row[tid + 256], o1);
    }
  }
  const float inv_l = s_inv_l;
  __half* dst = out_olat_f16_bx64x512 + (static_cast<size_t>(q) * NH + static_cast<size_t>(h)) * R;
  dst[tid] = __float2half(o0 * inv_l);
  dst[tid + 256] = __float2half(o1 * inv_l);
}

// Stage 3: 128-block (2 half-Dv blocks per head -> zero wave tail on 40 CUs!) F16 W_uv unabsorb from FP16 o_lat.
// Uses coalesced uint4 (8-half) loads of W_uv ONCE across all B_act <= 16 tokens! Grid: (nh, 2), Block: 256. SCRATCH=0.
template <int B_CAP>
__global__ void __launch_bounds__(256) Glm5NextMlaUnabsorbVDecodeF16Kernel(
    const __half* __restrict__ olat_f16_bxnhx512, const __half* __restrict__ w_uv_hxVx512,
    int B_act, int n_heads, int v_dim, float* __restrict__ out_bxnhxv) {
  static_assert(B_CAP == 1 || B_CAP == 4 || B_CAP == 8 || B_CAP == 16);
  constexpr int R = 512;
  const int h = static_cast<int>(blockIdx.x);
  const int half_v = static_cast<int>(blockIdx.y);
  if (h >= n_heads || half_v >= 2 || B_act <= 0 || v_dim <= 0) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int half_dv = (v_dim + 1) >> 1;
  const int dv_begin = half_v * half_dv;
  const int dv_end = (dv_begin + half_dv <= v_dim) ? (dv_begin + half_dv) : v_dim;

  alignas(16) __shared__ uint4 s_o[B_CAP * 64];  // B_CAP * 512 halves = <= 16 KiB -> 3 WGs/CU!
  const int total_u4 = B_act * 64;
  for (int idx = tid; idx < total_u4; idx += 256) {
    const int b = idx >> 6;
    const int c8 = idx & 63;
    s_o[idx] = reinterpret_cast<const uint4*>(
        olat_f16_bxnhx512 + (static_cast<size_t>(b) * static_cast<size_t>(n_heads) + static_cast<size_t>(h)) * R)[c8];
  }
  __syncthreads();

  const __half* wuv = w_uv_hxVx512 + static_cast<size_t>(h) * static_cast<size_t>(v_dim) * R;
  const size_t o_row_stride = static_cast<size_t>(n_heads) * static_cast<size_t>(v_dim);

  for (int dv = dv_begin + warp; dv < dv_end; dv += 8) {
    const uint4* r8 = reinterpret_cast<const uint4*>(wuv + static_cast<size_t>(dv) * R);
    float acc[B_CAP];
#pragma unroll
    for (int b = 0; b < B_CAP; ++b) acc[b] = 0.0f;
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
      const int k8 = pass * 32 + lane;
      const uint4 rw = r8[k8];
      const float2 w01 = __half22float2(*reinterpret_cast<const __half2*>(&rw.x));
      const float2 w23 = __half22float2(*reinterpret_cast<const __half2*>(&rw.y));
      const float2 w45 = __half22float2(*reinterpret_cast<const __half2*>(&rw.z));
      const float2 w67 = __half22float2(*reinterpret_cast<const __half2*>(&rw.w));
#pragma unroll
      for (int b = 0; b < B_CAP; ++b) {
        if (b < B_act) {
          const uint4 ov = s_o[b * 64 + k8];
          const float2 o01 = __half22float2(*reinterpret_cast<const __half2*>(&ov.x));
          const float2 o23 = __half22float2(*reinterpret_cast<const __half2*>(&ov.y));
          const float2 o45 = __half22float2(*reinterpret_cast<const __half2*>(&ov.z));
          const float2 o67 = __half22float2(*reinterpret_cast<const __half2*>(&ov.w));
          acc[b] = fmaf(o01.x, w01.x, fmaf(o01.y, w01.y, fmaf(o23.x, w23.x, fmaf(o23.y, w23.y, acc[b]))));
          acc[b] = fmaf(o45.x, w45.x, fmaf(o45.y, w45.y, fmaf(o67.x, w67.x, fmaf(o67.y, w67.y, acc[b]))));
        }
      }
    }
#pragma unroll
    for (int b = 0; b < B_CAP; ++b) {
      if (b < B_act) {
        const float sum = MlaWarpReduceSumF(acc[b]);
        if (lane == 0) {
          out_bxnhxv[static_cast<size_t>(b) * o_row_stride + static_cast<size_t>(h) * static_cast<size_t>(v_dim) + dv] =
              sum;
        }
      }
    }
  }
}

__global__ void __launch_bounds__(512) Glm5NextMlaFlashExpandedKernel(
    const uint16_t* q, const uint16_t* kv, const int* selected, const int* counts,
    int rows, int stride, int dim, __half* out) {
  Glm5NextMlaFlash64HeadWmmaBody<true, true, true>(q, nullptr, nullptr, selected, counts,
                                                  0, rows, stride, dim, out, kv);
}

// 64-Head Shared-KV FlashMLA Wave32 BF16 WMMA (FP32 output). Grid: qb, Block: 512. SCRATCH=0.
__global__ void __launch_bounds__(512) Glm5NextMlaFlash64HeadWmmaKernel(
    const uint16_t* __restrict__ qabs_bf16_qx64x512, const uint8_t* __restrict__ c_kv_fp8,
    const float* __restrict__ c_kv_scales, const int* __restrict__ sel_qxk, const int* __restrict__ n_sel_q,
    int pos0, int qb, int sel_stride, int qk_dim, float* __restrict__ out_olat_qx64x512,
    uint8_t* const* __restrict__ fp8_segs = nullptr, float* const* __restrict__ sc_segs = nullptr,
    const int32_t* __restrict__ page_ids = nullptr, int pos_shift = 0) {
  Glm5NextMlaFlash64HeadWmmaBody<false, false>(qabs_bf16_qx64x512, c_kv_fp8, c_kv_scales, sel_qxk, n_sel_q, pos0, qb,
                                               sel_stride, qk_dim, out_olat_qx64x512, nullptr, fp8_segs, sc_segs,
                                               page_ids, pos_shift);
}

// 64-Head Shared-KV FlashMLA Wave32 BF16 WMMA (FP16 output, exact wk=0..1 reduction for CRUCIBLE_EXACT=1!).
// Grid: qb, Block: 512. SCRATCH=0.
__global__ void __launch_bounds__(512) Glm5NextMlaFlash64HeadWmmaF16Kernel(
    const uint16_t* __restrict__ qabs_bf16_qx64x512, const uint8_t* __restrict__ c_kv_fp8,
    const float* __restrict__ c_kv_scales, const int* __restrict__ sel_qxk, const int* __restrict__ n_sel_q,
    int pos0, int qb, int sel_stride, int qk_dim, __half* __restrict__ out_olat_f16_qx64x512,
    uint8_t* const* __restrict__ fp8_segs = nullptr, float* const* __restrict__ sc_segs = nullptr,
    const int32_t* __restrict__ page_ids = nullptr, int pos_shift = 0) {
  Glm5NextMlaFlash64HeadWmmaBody<true, false>(qabs_bf16_qx64x512, c_kv_fp8, c_kv_scales, sel_qxk, n_sel_q, pos0, qb,
                                              sel_stride, qk_dim, out_olat_f16_qx64x512, nullptr, fp8_segs, sc_segs,
                                              page_ids, pos_shift);
}

// 64-Head Shared-KV FlashMLA Wave32 BF16 WMMA (FP16 output + register-cached Q; sparse DSA default mode, off under CRUCIBLE_EXACT=1!).
// Grid: qb, Block: 512. SCRATCH=0.
__global__ void __launch_bounds__(512) Glm5NextMlaFlash64HeadWmmaF16FastKernel(
    const uint16_t* __restrict__ qabs_bf16_qx64x512, const uint8_t* __restrict__ c_kv_fp8,
    const float* __restrict__ c_kv_scales, const int* __restrict__ sel_qxk, const int* __restrict__ n_sel_q,
    int pos0, int qb, int sel_stride, int qk_dim, __half* __restrict__ out_olat_f16_qx64x512,
    uint8_t* const* __restrict__ fp8_segs = nullptr, float* const* __restrict__ sc_segs = nullptr,
    const int32_t* __restrict__ page_ids = nullptr, int pos_shift = 0) {
  Glm5NextMlaFlash64HeadWmmaBody<true, true>(qabs_bf16_qx64x512, c_kv_fp8, c_kv_scales, sel_qxk, n_sel_q, pos0, qb,
                                             sel_stride, qk_dim, out_olat_f16_qx64x512, nullptr, fp8_segs, sc_segs,
                                             page_ids, pos_shift);
}

// BQ=2 Causal Shared-KV 64-Head FlashMLA Wave32 BF16 WMMA (block=1024 = 32 waves: waves 0..15 own q0, 16..31 own q1!).
// Halves FP8 KV loads, LUT decodes, in-place LDS transposes, and barriers across causal prefill while holding each
// query's Q in 32 half-wave-split VGPRs (~140 VGPRs/thread <= 192 -> 0 spills, 59.0 KiB LDS <= 64 KiB!).
// Gated off under CRUCIBLE_EXACT=1! Grid: ceil(qb / 2), Block: 1024. SCRATCH=0.
__global__ void __launch_bounds__(1024) Glm5NextMlaFlash64HeadWmmaF16FastBq2Kernel(
    const uint16_t* __restrict__ qabs_bf16_qx64x512, const uint8_t* __restrict__ c_kv_fp8,
    const float* __restrict__ c_kv_scales, int pos0, int qb, int qk_dim,
    __half* __restrict__ out_olat_f16_qx64x512,
    uint8_t* const* __restrict__ fp8_segs = nullptr, float* const* __restrict__ sc_segs = nullptr,
    const int32_t* __restrict__ page_ids = nullptr, int pos_shift = 0) {
#if defined(__HIP_DEVICE_COMPILE__)
  using Bf16x16 = short __attribute__((ext_vector_type(16)));
  using F32x8 = float __attribute__((ext_vector_type(8)));

  constexpr int NH = 64;
  constexpr int R = 512;
  constexpr int kStride = R + 8;     // 520: 16B aligned & zero bank conflicts
  constexpr int BC = 32;
  constexpr int kVTStride = BC + 8;  // 40: 16B aligned & zero bank conflicts
  constexpr float kLog2E = 1.4426950408889634f;

  const int q0 = static_cast<int>(blockIdx.x) * 2;
  if (q0 >= qb) return;
  const int q1 = q0 + 1;
  const bool has_q1 = (q1 < qb);
  const int n_keys_0 = pos0 + q0 + 1;
  const int n_keys_1 = has_q1 ? (pos0 + q1 + 1) : 0;
  const int n_keys_max = has_q1 ? n_keys_1 : n_keys_0;
  if (n_keys_max <= 0) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;   // 0..31
  const int qi = warp >> 4;    // 0: q0, 1: q1
  const int w16 = warp & 15;   // 0..15
  const int row0 = lane >> 4;
  const int col16 = lane & 15;
  const float scale = rsqrtf(static_cast<float>(qk_dim));
  const bool q_live = (qi == 0) || has_q1;

  // Total LDS = 49,664 + 8,192 + 1,024 + 1,536 = 60,416 B (59.0 KiB <= 64 KiB!).
  union SharedMla64Bq2Buf {
    struct {
      alignas(16) uint16_t kv[BC * kStride];  // 33.28 KiB
      alignas(16) float s_part[2 * NH * BC];  // 16.38 KiB (total 49.66 KiB)
    } qk;
    alignas(16) uint16_t v_t[R * kVTStride];  // 40.96 KiB <= 49.66 KiB
  };
  alignas(16) __shared__ SharedMla64Bq2Buf s_shared;
  alignas(16) __shared__ uint16_t s_P[2][NH * BC];  //  8.19 KiB
  __shared__ float s_fp8_lut[256];                  //  1.02 KiB
  __shared__ float s_m[2][NH];
  __shared__ float s_l[2][NH];
  __shared__ float s_alpha[2][NH];

  if (tid < 256) s_fp8_lut[tid] = DevE4m3FnToF32(static_cast<uint8_t>(tid));
  if (tid < 2 * NH) {
    const int si = tid >> 6;
    const int sh = tid & 63;
    s_m[si][sh] = -1e30f;
    s_l[si][sh] = 0.0f;
    s_alpha[si][sh] = 1.0f;
  }
  __syncthreads();

  const int my_q = (qi == 0) ? q0 : q1;
  const int my_n_keys = (qi == 0) ? n_keys_0 : n_keys_1;
  const int hg = w16 >> 2;
  const int wk4 = w16 & 3;
  const int r_blk = w16 & 3;
  const int q_head = hg * 16 + col16;
  const uint16_t* q_row =
      qabs_bf16_qx64x512 + (static_cast<size_t>(my_q) * static_cast<size_t>(NH) + static_cast<size_t>(q_head)) *
                               static_cast<size_t>(R);

  // Half-wave-split register cache of q_row[wk4*128 .. +127] (32 VGPRs/thread, zero global q_abs re-reads!).
  Bf16x16 q_reg[4];
  if (q_live) {
    const int k_begin = wk4 * 128;
    const int half_off = row0 * 64;
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      uint4* qp = reinterpret_cast<uint4*>(&q_reg[t]);
      const uint4* q4 = reinterpret_cast<const uint4*>(q_row + k_begin + half_off + t * 16);
      qp[0] = q4[0];
      qp[1] = q4[1];
    }
  }

  F32x8 acc_o[8] = {};

  for (int k0 = 0; k0 < n_keys_max; k0 += BC) {
    const int nk_load = ((k0 + BC) <= n_keys_max) ? BC : (n_keys_max - k0);
    // All 1024 threads decode FP8 KV -> BF16 s_kv ONCE for BOTH queries q0 and q1!
    for (int i = tid; i < BC * (R / 8); i += 1024) {
      const int c = i >> 6;
      const int r = (i & 63) << 3;
      uint4* dst4 = reinterpret_cast<uint4*>(&s_shared.qk.kv[c * kStride + r]);
      if (c < nk_load) {
        const int tok = k0 + c;
        const auto kv_row = Glm5NextResolveKvRow(c_kv_fp8, c_kv_scales, fp8_segs, sc_segs,
                                                page_ids, pos_shift, tok, R);
        const float sc = *kv_row.scale;
        const uint2 raw = *reinterpret_cast<const uint2*>(kv_row.fp8 + r);
        const uint32_t lo = raw.x, hi = raw.y;
        const uint32_t p0 = static_cast<uint32_t>(DsaF32ToBf16(s_fp8_lut[lo & 0xFFu] * sc)) |
                            (static_cast<uint32_t>(DsaF32ToBf16(s_fp8_lut[(lo >> 8) & 0xFFu] * sc)) << 16);
        const uint32_t p1 = static_cast<uint32_t>(DsaF32ToBf16(s_fp8_lut[(lo >> 16) & 0xFFu] * sc)) |
                            (static_cast<uint32_t>(DsaF32ToBf16(s_fp8_lut[lo >> 24] * sc)) << 16);
        const uint32_t p2 = static_cast<uint32_t>(DsaF32ToBf16(s_fp8_lut[hi & 0xFFu] * sc)) |
                            (static_cast<uint32_t>(DsaF32ToBf16(s_fp8_lut[(hi >> 8) & 0xFFu] * sc)) << 16);
        const uint32_t p3 = static_cast<uint32_t>(DsaF32ToBf16(s_fp8_lut[(hi >> 16) & 0xFFu] * sc)) |
                            (static_cast<uint32_t>(DsaF32ToBf16(s_fp8_lut[hi >> 24] * sc)) << 16);
        *dst4 = make_uint4(p0, p1, p2, p3);
      } else {
        *dst4 = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    __syncthreads();

    // 1. Both q0 (waves 0..15) and q1 (waves 16..31) compute Q@K^T in parallel from register-cached Q + shared s_kv!
    F32x8 s_acc0 = {};
    F32x8 s_acc1 = {};
    if (q_live && k0 < my_n_keys) {
      const int k_begin = wk4 * 128;
#pragma unroll
      for (int t = 0; t < 4; ++t) {
        const uint32_t* my = reinterpret_cast<const uint32_t*>(&q_reg[t]);
        uint32_t pt[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) pt[j] = __shfl_xor(my[j], 16, 32);

        {
          const int kb = k_begin + t * 16;
          Bf16x16 a, b0, b1;
          uint32_t* au = reinterpret_cast<uint32_t*>(&a);
#pragma unroll
          for (int j = 0; j < 8; ++j) au[j] = row0 ? pt[j] : my[j];
          uint4* bp0 = reinterpret_cast<uint4*>(&b0);
          uint4* bp1 = reinterpret_cast<uint4*>(&b1);
          const uint4* sk0 = reinterpret_cast<const uint4*>(&s_shared.qk.kv[col16 * kStride + kb]);
          const uint4* sk1 = reinterpret_cast<const uint4*>(&s_shared.qk.kv[(16 + col16) * kStride + kb]);
          bp0[0] = sk0[0]; bp0[1] = sk0[1];
          bp1[0] = sk1[0]; bp1[1] = sk1[1];
          s_acc0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b0, s_acc0);
          s_acc1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b1, s_acc1);
        }
        __builtin_amdgcn_sched_barrier(0);
        {
          const int kb = k_begin + 64 + t * 16;
          Bf16x16 a, b0, b1;
          uint32_t* au = reinterpret_cast<uint32_t*>(&a);
#pragma unroll
          for (int j = 0; j < 8; ++j) au[j] = row0 ? my[j] : pt[j];
          uint4* bp0 = reinterpret_cast<uint4*>(&b0);
          uint4* bp1 = reinterpret_cast<uint4*>(&b1);
          const uint4* sk0 = reinterpret_cast<const uint4*>(&s_shared.qk.kv[col16 * kStride + kb]);
          const uint4* sk1 = reinterpret_cast<const uint4*>(&s_shared.qk.kv[(16 + col16) * kStride + kb]);
          bp0[0] = sk0[0]; bp0[1] = sk0[1];
          bp1[0] = sk1[0]; bp1[1] = sk1[1];
          s_acc0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b0, s_acc0);
          s_acc1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b1, s_acc1);
        }
        __builtin_amdgcn_sched_barrier(0);
      }
    }

    // 2. Reduce s_part + online softmax sequentially per query (reuses single 16 KiB s_part -> 59 KiB total LDS!).
    // Derive tid-based addresses locally via opaque tid_s so LICM does not keep softmax/epilogue pointers live across Q@K^T!
    auto reduce_and_softmax = [&](int target_qi, int target_n_keys) {
      int tid_s = static_cast<int>(threadIdx.x);
      asm volatile("" : "+v"(tid_s));
      const int lane_s = tid_s & 31;
      const int warp_s = tid_s >> 5;
      const int qi_s = warp_s >> 4;
      const int w16_s = warp_s & 15;
      const int hg_s = w16_s >> 2;
      const int wk4_s = w16_s & 3;
      const int row0_s = lane_s >> 4;
      const int col16_s = lane_s & 15;
      const int nk_q = (k0 < target_n_keys) ? (((k0 + BC) <= target_n_keys) ? BC : (target_n_keys - k0)) : 0;
      if (qi_s == target_qi && wk4_s < 2 && nk_q > 0) {
#pragma unroll
        for (int z = 0; z < 8; ++z) {
          const int h_idx = hg_s * 16 + row0_s + 2 * z;
          s_shared.qk.s_part[(wk4_s * NH + h_idx) * BC + col16_s] = s_acc0[z];
          s_shared.qk.s_part[(wk4_s * NH + h_idx) * BC + 16 + col16_s] = s_acc1[z];
        }
      }
      __syncthreads();
      if (qi_s == target_qi && wk4_s >= 2 && nk_q > 0) {
        const int slot = wk4_s - 2;
#pragma unroll
        for (int z = 0; z < 8; ++z) {
          const int h_idx = hg_s * 16 + row0_s + 2 * z;
          s_shared.qk.s_part[(slot * NH + h_idx) * BC + col16_s] += s_acc0[z];
          s_shared.qk.s_part[(slot * NH + h_idx) * BC + 16 + col16_s] += s_acc1[z];
        }
      }
      __syncthreads();
      if (qi_s == target_qi) {
        const int tid512 = tid_s & 511;
        const int h = tid512 >> 3;
        const int c0 = tid512 & 7;
        const int c1 = c0 + 8;
        const int c2 = c0 + 16;
        const int c3 = c0 + 24;
        if (nk_q == 0) {
          s_P[target_qi][h * BC + c0] = 0u;
          s_P[target_qi][h * BC + c1] = 0u;
          s_P[target_qi][h * BC + c2] = 0u;
          s_P[target_qi][h * BC + c3] = 0u;
          if (c0 == 0) s_alpha[target_qi][h] = 1.0f;
        } else {
          const float v0 =
              (c0 < nk_q) ? ((s_shared.qk.s_part[h * BC + c0] + s_shared.qk.s_part[(NH + h) * BC + c0]) * scale)
                          : -1e30f;
          const float v1 =
              (c1 < nk_q) ? ((s_shared.qk.s_part[h * BC + c1] + s_shared.qk.s_part[(NH + h) * BC + c1]) * scale)
                          : -1e30f;
          const float v2 =
              (c2 < nk_q) ? ((s_shared.qk.s_part[h * BC + c2] + s_shared.qk.s_part[(NH + h) * BC + c2]) * scale)
                          : -1e30f;
          const float v3 =
              (c3 < nk_q) ? ((s_shared.qk.s_part[h * BC + c3] + s_shared.qk.s_part[(NH + h) * BC + c3]) * scale)
                          : -1e30f;
          float mx = fmaxf(fmaxf(v0, v1), fmaxf(v2, v3));
          mx = fmaxf(mx, __shfl_xor(mx, 4, 8));
          mx = fmaxf(mx, __shfl_xor(mx, 2, 8));
          mx = fmaxf(mx, __shfl_xor(mx, 1, 8));

          const float m_prev = s_m[target_qi][h];
          const float m_new = fmaxf(m_prev, mx);
          const float alpha = (s_l[target_qi][h] > 0.0f) ? exp2f((m_prev - m_new) * kLog2E) : 0.0f;
          const float p0 = (c0 < nk_q) ? exp2f((v0 - m_new) * kLog2E) : 0.0f;
          const float p1 = (c1 < nk_q) ? exp2f((v1 - m_new) * kLog2E) : 0.0f;
          const float p2 = (c2 < nk_q) ? exp2f((v2 - m_new) * kLog2E) : 0.0f;
          const float p3 = (c3 < nk_q) ? exp2f((v3 - m_new) * kLog2E) : 0.0f;
          s_P[target_qi][h * BC + c0] = DsaF32ToBf16(p0);
          s_P[target_qi][h * BC + c1] = DsaF32ToBf16(p1);
          s_P[target_qi][h * BC + c2] = DsaF32ToBf16(p2);
          s_P[target_qi][h * BC + c3] = DsaF32ToBf16(p3);
          float ps = (p0 + p1) + (p2 + p3);
          ps += __shfl_xor(ps, 4, 8);
          ps += __shfl_xor(ps, 2, 8);
          ps += __shfl_xor(ps, 1, 8);
          if (c0 == 0) {
            s_alpha[target_qi][h] = alpha;
            s_m[target_qi][h] = m_new;
            s_l[target_qi][h] = fmaf(s_l[target_qi][h], alpha, ps);
          }
        }
      }
      __syncthreads();
    };
    reduce_and_softmax(0, n_keys_0);
    if (has_q1) reduce_and_softmax(1, n_keys_1);

    // 2.5. All 1024 threads do in-place transpose s_kv[32, 520] -> s_v_T[512, 40] ONCE for BOTH queries!
    {
      int tid_tr = static_cast<int>(threadIdx.x);
      asm volatile("" : "+v"(tid_tr));
      const int rb_tr = (tid_tr >> 7) * 4;
      const int cb_tr = (tid_tr & 127) * 4;
      uint32_t t_col[4][2];
#pragma unroll
      for (int pr = 0; pr < 2; ++pr) {
        const uint2 r0 = *reinterpret_cast<const uint2*>(&s_shared.qk.kv[(rb_tr + 2 * pr) * kStride + cb_tr]);
        const uint2 r1 = *reinterpret_cast<const uint2*>(&s_shared.qk.kv[(rb_tr + 2 * pr + 1) * kStride + cb_tr]);
        t_col[0][pr] = (r0.x & 0xFFFFu) | ((r1.x & 0xFFFFu) << 16);
        t_col[1][pr] = (r0.x >> 16) | (r1.x & 0xFFFF0000u);
        t_col[2][pr] = (r0.y & 0xFFFFu) | ((r1.y & 0xFFFFu) << 16);
        t_col[3][pr] = (r0.y >> 16) | (r1.y & 0xFFFF0000u);
      }
      __syncthreads();
#pragma unroll
      for (int dc = 0; dc < 4; ++dc) {
        *reinterpret_cast<uint2*>(&s_shared.v_t[(cb_tr + dc) * kVTStride + rb_tr]) =
            make_uint2(t_col[dc][0], t_col[dc][1]);
      }
      __syncthreads();
    }

    // 3. Both q0 and q1 rescale O and compute O[64, 512] += P[qi] @ V_shared in parallel!
    if (q_live && k0 < my_n_keys) {
#pragma unroll
      for (int z = 0; z < 8; ++z) {
        const float al = s_alpha[qi][hg * 16 + row0 + 2 * z];
#pragma unroll
        for (int ni = 0; ni < 8; ++ni) acc_o[ni][z] *= al;
      }
      for (int kb = 0; kb < BC; kb += 16) {
        Bf16x16 a;
        uint4* ap = reinterpret_cast<uint4*>(&a);
        const uint4* sp4 = reinterpret_cast<const uint4*>(&s_P[qi][q_head * BC + kb]);
        ap[0] = sp4[0];
        ap[1] = sp4[1];
        __builtin_amdgcn_sched_barrier(0);
#pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
          const int col_r = (r_blk * 8 + ni) * 16 + col16;
          Bf16x16 b;
          uint4* bp = reinterpret_cast<uint4*>(&b);
          const uint4* sv4 = reinterpret_cast<const uint4*>(&s_shared.v_t[col_r * kVTStride + kb]);
          bp[0] = sv4[0];
          bp[1] = sv4[1];
          acc_o[ni] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, acc_o[ni]);
          __builtin_amdgcn_sched_barrier(0);
        }
      }
    }
    __syncthreads();
  }

  if (q_live) {
    int tid_e = static_cast<int>(threadIdx.x);
    asm volatile("" : "+v"(tid_e));
    const int lane_e = tid_e & 31;
    const int warp_e = tid_e >> 5;
    const int qi_e = warp_e >> 4;
    const int w16_e = warp_e & 15;
    const int hg_e = w16_e >> 2;
    const int r_blk_e = w16_e & 3;
    const int row0_e = lane_e >> 4;
    const int col16_e = lane_e & 15;
    const int my_q_e = (qi_e == 0) ? q0 : q1;
#pragma unroll
    for (int z = 0; z < 8; ++z) {
      const int h_idx = hg_e * 16 + row0_e + 2 * z;
      const float inv_l = (s_l[qi_e][h_idx] > 0.0f) ? (1.0f / s_l[qi_e][h_idx]) : 0.0f;
      const size_t row_dst =
          (static_cast<size_t>(my_q_e) * static_cast<size_t>(NH) + static_cast<size_t>(h_idx)) * static_cast<size_t>(R);
#pragma unroll
      for (int ni = 0; ni < 8; ++ni) {
        const int col_r = (r_blk_e * 8 + ni) * 16 + col16_e;
        out_olat_f16_qx64x512[row_dst + static_cast<size_t>(col_r)] = __float2half(acc_o[ni][z] * inv_l);
      }
    }
  }
#endif
}

// Copies `row_count` (1..64) token rows from `(src_pid, src_slot)` to `(dst_pid, dst_slot)` across all MLA + optional
// MTP layers, including DSA `idx_kpool_bf16` blocks covering `[src_slot..src_slot+row_count)`.
// Used for active-page relocation during tail contraction, COW copies, and overflow promotion.
// Grid: (num_mla + (include_mtp ? num_mtp : 0)), Block: 256. Zero udiv, SCRATCH=0.
__global__ void __launch_bounds__(256) Glm5NextCopyKvPageRowsKernel(
    const Glm5NextKvSegTables* __restrict__ tables, int num_mla, int num_mtp, bool has_mtp_kpool,
    int kv_lora_rank, int index_head_dim, int kpool,
    int32_t dst_pid, int dst_slot, int32_t src_pid, int src_slot, int row_count, bool include_mtp) {
  const int layer = static_cast<int>(blockIdx.x);
  const int total_layers = num_mla + (include_mtp ? num_mtp : 0);
  if (layer >= total_layers || row_count <= 0 || dst_slot < 0 || src_slot < 0 ||
      dst_slot + row_count > static_cast<int>(kGlm5NextKvPageTokens) ||
      src_slot + row_count > static_cast<int>(kGlm5NextKvPageTokens)) {
    return;
  }
  const int tid = static_cast<int>(threadIdx.x);

  const uint32_t spid = static_cast<uint32_t>(src_pid);
  const uint32_t dpid = static_cast<uint32_t>(dst_pid);
  const uint32_t s_seg = spid >> kGlm5NextKvSegShift;
  const uint32_t s_loc = spid & kGlm5NextKvSegMask;
  const uint32_t d_seg = dpid >> kGlm5NextKvSegShift;
  const uint32_t d_loc = dpid & kGlm5NextKvSegMask;

  const size_t s_tok0 = (static_cast<size_t>(s_loc) << kGlm5NextKvPageShift) + static_cast<size_t>(src_slot);
  const size_t d_tok0 = (static_cast<size_t>(d_loc) << kGlm5NextKvPageShift) + static_cast<size_t>(dst_slot);
  const uint32_t kp_shift = (kpool > 0) ? static_cast<uint32_t>(__ffs(kpool) - 1) : 0u;
  const uint32_t bpp_shift = kGlm5NextKvPageShift - kp_shift;
  const int bpp = (kpool > 0) ? (1 << bpp_shift) : 0;
  int first_s_blk = 0;
  int first_d_blk = 0;
  int blk_count = 0;
  if (kpool > 0) {
    if (layer < num_mla) {
      first_s_blk = src_slot >> kp_shift;
      first_d_blk = dst_slot >> kp_shift;
      blk_count = ((src_slot + row_count - 1) >> kp_shift) - first_s_blk + 1;
    } else if (has_mtp_kpool) {
      // Unshared MTP kpool uses blk_shift = 1: shifted slot 0 maps to local block 0, slots [1..row_count-1]
      // map to local blocks [1..min(bpp-1, 1 + ((row_count - 2) >> kp_shift))].
      first_s_blk = (src_slot == 0) ? 0 : (((src_slot - 1) >> kp_shift) + 1);
      first_d_blk = (dst_slot == 0) ? 0 : (((dst_slot - 1) >> kp_shift) + 1);
      const int last_slot = src_slot + row_count - 1;
      int last_s_blk = (last_slot == 0) ? 0 : (((last_slot - 1) >> kp_shift) + 1);
      if (last_s_blk >= bpp) last_s_blk = bpp - 1;
      blk_count = (last_s_blk >= first_s_blk) ? (last_s_blk - first_s_blk + 1) : 0;
      if (first_d_blk + blk_count > bpp) blk_count = (bpp > first_d_blk) ? (bpp - first_d_blk) : 0;
    }
  }
  const size_t s_blk0 = (static_cast<size_t>(s_loc) << bpp_shift) + static_cast<size_t>(first_s_blk);
  const size_t d_blk0 = (static_cast<size_t>(d_loc) << bpp_shift) + static_cast<size_t>(first_d_blk);

  const uint8_t* src_fp8 = nullptr;
  uint8_t* dst_fp8 = nullptr;
  const float* src_sc = nullptr;
  float* dst_sc = nullptr;
  const uint16_t* src_kp = nullptr;
  uint16_t* dst_kp = nullptr;
  if (layer < num_mla) {
    src_fp8 = tables->mla_fp8[layer][s_seg] + s_tok0 * static_cast<size_t>(kv_lora_rank);
    dst_fp8 = tables->mla_fp8[layer][d_seg] + d_tok0 * static_cast<size_t>(kv_lora_rank);
    src_sc = tables->mla_scale[layer][s_seg] + s_tok0;
    dst_sc = tables->mla_scale[layer][d_seg] + d_tok0;
    if (kpool > 0 && tables->mla_kpool[layer][s_seg] && tables->mla_kpool[layer][d_seg]) {
      src_kp = tables->mla_kpool[layer][s_seg] + s_blk0 * static_cast<size_t>(index_head_dim);
      dst_kp = tables->mla_kpool[layer][d_seg] + d_blk0 * static_cast<size_t>(index_head_dim);
    }
  } else {
    const int m = layer - num_mla;
    src_fp8 = tables->mtp_fp8[m][s_seg] + s_tok0 * static_cast<size_t>(kv_lora_rank);
    dst_fp8 = tables->mtp_fp8[m][d_seg] + d_tok0 * static_cast<size_t>(kv_lora_rank);
    src_sc = tables->mtp_scale[m][s_seg] + s_tok0;
    dst_sc = tables->mtp_scale[m][d_seg] + d_tok0;
    if (has_mtp_kpool && kpool > 0 && tables->mtp_kpool[m][s_seg] && tables->mtp_kpool[m][d_seg]) {
      src_kp = tables->mtp_kpool[m][s_seg] + s_blk0 * static_cast<size_t>(index_head_dim);
      dst_kp = tables->mtp_kpool[m][d_seg] + d_blk0 * static_cast<size_t>(index_head_dim);
    }
  }

  const size_t fp8_bytes = static_cast<size_t>(row_count) * static_cast<size_t>(kv_lora_rank);
  const size_t fp8_u4 = fp8_bytes >> 4;
  const uint4* s4 = reinterpret_cast<const uint4*>(src_fp8);
  uint4* d4 = reinterpret_cast<uint4*>(dst_fp8);
  for (size_t i = static_cast<size_t>(tid); i < fp8_u4; i += 256u) d4[i] = s4[i];
  for (size_t i = (fp8_u4 << 4) + static_cast<size_t>(tid); i < fp8_bytes; i += 256u) dst_fp8[i] = src_fp8[i];

  if (tid < row_count) dst_sc[tid] = src_sc[tid];

  if (src_kp && dst_kp && blk_count > 0) {
    const size_t kp_bytes = static_cast<size_t>(blk_count) * static_cast<size_t>(index_head_dim) * sizeof(uint16_t);
    const size_t kp_u4 = kp_bytes >> 4;
    const uint4* ks4 = reinterpret_cast<const uint4*>(src_kp);
    uint4* kd4 = reinterpret_cast<uint4*>(dst_kp);
    for (size_t i = static_cast<size_t>(tid); i < kp_u4; i += 256u) kd4[i] = ks4[i];
    const uint8_t* ksb = reinterpret_cast<const uint8_t*>(src_kp);
    uint8_t* kdb = reinterpret_cast<uint8_t*>(dst_kp);
    for (size_t i = (kp_u4 << 4) + static_cast<size_t>(tid); i < kp_bytes; i += 256u) kdb[i] = ksb[i];
  }
}

// Packs (load_from_flat=false) or unpacks (load_from_flat=true) one complete 64-token page between chunked GPU
// segments and a flat staging buffer matching Glm5NextPagedKvGeometry's exact flat_*_off layout.
// Grid: (num_mla + num_mtp), Block: 256. Zero udiv, SCRATCH=0.
__global__ void __launch_bounds__(256) Glm5NextSerializeKvPageKernel(
    const Glm5NextKvSegTables* __restrict__ tables, int num_mla, int num_mtp, bool has_mtp_kpool,
    int kv_lora_rank, int index_head_dim, int kpool,
    int32_t gpu_pid, uint8_t* __restrict__ flat_buf, bool load_from_flat) {
  const int layer = static_cast<int>(blockIdx.x);
  if (layer >= num_mla + num_mtp || !flat_buf) return;
  const int tid = static_cast<int>(threadIdx.x);

  const uint32_t pid = static_cast<uint32_t>(gpu_pid);
  const uint32_t seg = pid >> kGlm5NextKvSegShift;
  const uint32_t loc = pid & kGlm5NextKvSegMask;
  const size_t tok0 = static_cast<size_t>(loc) << kGlm5NextKvPageShift;
  const uint32_t kp_shift = (kpool > 0) ? static_cast<uint32_t>(__ffs(kpool) - 1) : 0u;
  const uint32_t bpp_shift = kGlm5NextKvPageShift - kp_shift;
  const size_t kpool_blks = (kpool > 0) ? (static_cast<size_t>(1) << bpp_shift) : 0u;

  const size_t fp8_bytes = static_cast<size_t>(kGlm5NextKvPageTokens) * static_cast<size_t>(kv_lora_rank);
  const size_t sc_bytes = static_cast<size_t>(kGlm5NextKvPageTokens) * sizeof(float);
  const size_t kp_bytes = kpool_blks * static_cast<size_t>(index_head_dim) * sizeof(uint16_t);

  const size_t off_mla_fp8 = 0u;
  const size_t off_mla_sc = off_mla_fp8 + static_cast<size_t>(num_mla) * fp8_bytes;
  const size_t off_mla_kp = off_mla_sc + static_cast<size_t>(num_mla) * sc_bytes;
  const size_t off_mtp_fp8 = off_mla_kp + static_cast<size_t>(num_mla) * kp_bytes;
  const size_t off_mtp_sc = off_mtp_fp8 + static_cast<size_t>(num_mtp) * fp8_bytes;
  const size_t off_mtp_kp = off_mtp_sc + static_cast<size_t>(num_mtp) * sc_bytes;

  auto copy_vec = [&](uint8_t* seg_p, uint8_t* flat_p, size_t nbytes) {
    uint8_t* dst = load_from_flat ? seg_p : flat_p;
    const uint8_t* src = load_from_flat ? flat_p : seg_p;
    const size_t n4 = nbytes >> 4;
    uint4* d4 = reinterpret_cast<uint4*>(dst);
    const uint4* s4 = reinterpret_cast<const uint4*>(src);
    for (size_t i = static_cast<size_t>(tid); i < n4; i += 256u) d4[i] = s4[i];
    for (size_t i = (n4 << 4) + static_cast<size_t>(tid); i < nbytes; i += 256u) dst[i] = src[i];
  };

  if (layer < num_mla) {
    uint8_t* seg_fp8 = tables->mla_fp8[layer][seg] + tok0 * static_cast<size_t>(kv_lora_rank);
    uint8_t* seg_sc = reinterpret_cast<uint8_t*>(tables->mla_scale[layer][seg] + tok0);
    copy_vec(seg_fp8, flat_buf + off_mla_fp8 + static_cast<size_t>(layer) * fp8_bytes, fp8_bytes);
    copy_vec(seg_sc, flat_buf + off_mla_sc + static_cast<size_t>(layer) * sc_bytes, sc_bytes);
    if (kp_bytes > 0 && tables->mla_kpool[layer][seg]) {
      uint8_t* seg_kp = reinterpret_cast<uint8_t*>(tables->mla_kpool[layer][seg] +
                                                   (static_cast<size_t>(loc) << bpp_shift) * static_cast<size_t>(index_head_dim));
      copy_vec(seg_kp, flat_buf + off_mla_kp + static_cast<size_t>(layer) * kp_bytes, kp_bytes);
    }
  } else {
    const int m = layer - num_mla;
    uint8_t* seg_fp8 = tables->mtp_fp8[m][seg] + tok0 * static_cast<size_t>(kv_lora_rank);
    uint8_t* seg_sc = reinterpret_cast<uint8_t*>(tables->mtp_scale[m][seg] + tok0);
    copy_vec(seg_fp8, flat_buf + off_mtp_fp8 + static_cast<size_t>(m) * fp8_bytes, fp8_bytes);
    copy_vec(seg_sc, flat_buf + off_mtp_sc + static_cast<size_t>(m) * sc_bytes, sc_bytes);
    if (has_mtp_kpool && kp_bytes > 0 && tables->mtp_kpool[m][seg]) {
      uint8_t* seg_kp = reinterpret_cast<uint8_t*>(tables->mtp_kpool[m][seg] +
                                                   (static_cast<size_t>(loc) << bpp_shift) * static_cast<size_t>(index_head_dim));
      copy_vec(seg_kp, flat_buf + off_mtp_kp + static_cast<size_t>(m) * kp_bytes, kp_bytes);
    }
  }
}

}  // namespace crucible::glm5next
