// SPDX-License-Identifier: Apache-2.0
// Persistent 80-block, register-cached verify, and exact sampled-threshold DSA kernels for glm5_next (gfx1151).
#pragma once

#include "gpu_mla_dsa_kernels.h"

namespace crucible::glm5next {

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


// ---------------------------------------------------------------------------
// Exact sampled-threshold persistent DSA decode scoring + filtering (abs-7 Rank 1 + W2-21 + W5-31)
// ---------------------------------------------------------------------------
inline constexpr int kDsaSampleBlocks = 2048;
inline constexpr int kDsaSampleSinkBlocks = 128;
inline constexpr int kDsaSampleRecentBlocks = 512;
inline constexpr int kDsaSampleRecentStart = kDsaSampleBlocks - kDsaSampleRecentBlocks;
inline constexpr int kDsaSampleInteriorBlocks = kDsaSampleRecentStart - kDsaSampleSinkBlocks;
inline constexpr int kDsaFilterMaxSurvivors = 32768;
inline constexpr int kDsaSampleMinBlocks = 8192;

__device__ __forceinline__ int Glm5NextDsaSampleBlockId(int s_idx, int n_blocks) {
  if (s_idx < kDsaSampleSinkBlocks) return s_idx;
  if (s_idx >= kDsaSampleRecentStart) {
    return (n_blocks - kDsaSampleRecentBlocks) + (s_idx - kDsaSampleRecentStart);
  }
  const int b = s_idx - kDsaSampleSinkBlocks;
  const int64_t span = static_cast<int64_t>(n_blocks - (kDsaSampleSinkBlocks + kDsaSampleRecentBlocks));
  const int lo =
      kDsaSampleSinkBlocks + static_cast<int>((static_cast<int64_t>(b) * span) / kDsaSampleInteriorBlocks);
  const int hi =
      kDsaSampleSinkBlocks + static_cast<int>((static_cast<int64_t>(b + 1) * span) / kDsaSampleInteriorBlocks);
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
  constexpr int kBufCap = 64;
  __shared__ float s_k[128];
  __shared__ float s_red[8];
  __shared__ uint32_t s_cand_k[kBufCap];
  __shared__ int s_cand_id[kBufCap];
  __shared__ int s_buf_n;
  __shared__ int s_flush_pos;
  __shared__ int s_do_flush;
  if (tid == 0) s_buf_n = 0;
  __syncthreads();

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

  // Batch up to 64 survivors per block in LDS before reserving once via global atomicAdd and coalesced flush.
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
      s_do_flush = 0;
      float total = 0.0f;
#pragma unroll
      for (int w = 0; w < 8; ++w) total += s_red[w];
      const uint32_t key = DsaFloatToOrderKey(total);
      if (key >= thresh) {
        const int idx = s_buf_n;
        s_cand_k[idx] = key;
        s_cand_id[idx] = b;
        const int next_n = idx + 1;
        if (next_n == kBufCap) {
          s_buf_n = 0;
          s_do_flush = 1;
          s_flush_pos = atomicAdd(&scratch->sample_cand_count, kBufCap);
        } else {
          s_buf_n = next_n;
        }
      }
    }
    __syncthreads();
    if (s_do_flush) {
      if (tid < kBufCap) {
        const int pos = s_flush_pos + tid;
        if (pos < kDsaFilterMaxSurvivors) {
          cand_keys[pos] = s_cand_k[tid];
          cand_ids[pos] = s_cand_id[tid];
        } else {
          scratch->sample_overflow = 1;
        }
      }
      __syncthreads();
    }
  }
  const int rem = s_buf_n;
  if (rem > 0) {
    if (tid == 0) s_flush_pos = atomicAdd(&scratch->sample_cand_count, rem);
    __syncthreads();
    if (tid < rem) {
      const int pos = s_flush_pos + tid;
      if (pos < kDsaFilterMaxSurvivors) {
        cand_keys[pos] = s_cand_k[tid];
        cand_ids[pos] = s_cand_id[tid];
      } else {
        scratch->sample_overflow = 1;
      }
    }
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


}  // namespace crucible::glm5next
