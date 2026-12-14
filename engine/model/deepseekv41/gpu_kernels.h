// Wave32 gfx1151 HIP kernels for DeepSeek-V4.1-Flash (deepseek_v41).
// Covers: RMSNorm, shifted 4-stream Hyper-Connections (Sinkhorn + pre/post), adjacent-pair RoPE (fwd/inv),
// ratio-r Compressor pooling, sparse attention with attn_sink, two-level sparse Indexer (scoring + Level-1
// candidate block selection), Engram gated injection, sqrtsoftplus + noaux_tc MoE gate, asymmetric clamped SwiGLU,
// and EXL3 mul1 K in {15 (1.5 bpw), 2, 25, 3, 35, 4, 5, 6, 7, 8} GEMV/WMMA via engine/exl3/.
// Compiled with SCRATCH=0, VSPILL=0, SSPILL=0 on ROCm 10.2 gfx1151.
#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

#include "../../exl3/exl3.h"
#include "../../exl3/kernels/exl3_gemm.h"
#include "../../gfx1151/common.h"

namespace crucible::deepseekv41 {

__device__ __forceinline__ float Dsv41WaveSum(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off);
  return v;
}

__device__ __forceinline__ float Dsv41WaveMax(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor(v, off));
  return v;
}

__device__ __forceinline__ float Dsv41BlockSum256(float v, float* smem) {
  const int lane = threadIdx.x & 31;
  const int wave = threadIdx.x >> 5;
  v = Dsv41WaveSum(v);
  // Barrier before writing shared reduction scratch prevents WAR races with any prior reduction.
  __syncthreads();
  if (lane == 0) smem[wave] = v;
  __syncthreads();
  float total = 0.0f;
  if (wave == 0) {
    total = (lane < 8) ? smem[lane] : 0.0f;
    total = Dsv41WaveSum(total);
    if (lane == 0) smem[0] = total;
  }
  __syncthreads();
  const float out = smem[0];
  __syncthreads();
  return out;
}

// ---------------------------------------------------------------------------
// 1. RMSNorm (rms_norm_eps = 1e-20)
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(256)
Dsv41RmsNormKernel(const float* __restrict__ x, const float* __restrict__ w, int rows, int dim, float eps,
                   float* __restrict__ out) {
  const int row = static_cast<int>(blockIdx.x);
  if (row >= rows) return;
  __shared__ float s_red[8];
  const float* xr = x + static_cast<size_t>(row) * static_cast<size_t>(dim);
  float* yr = out + static_cast<size_t>(row) * static_cast<size_t>(dim);
  float sq = 0.0f;
  for (int i = static_cast<int>(threadIdx.x); i < dim; i += 256) {
    const float v = xr[i];
    sq = fmaf(v, v, sq);
  }
  const float mean_sq = Dsv41BlockSum256(sq, s_red) / static_cast<float>(dim);
  const float rstd = rsqrtf(mean_sq + eps);
  for (int i = static_cast<int>(threadIdx.x); i < dim; i += 256) {
    yr[i] = xr[i] * rstd * w[i];
  }
}

// ---------------------------------------------------------------------------
// 2. Shifted 4-Stream Hyper-Connections (Mixes + Sinkhorn, Pre, Post)
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(256)
Dsv41HcMixesSinkhornKernel(const float* __restrict__ streams, const float* __restrict__ hc_fn,
                           const float* __restrict__ hc_scale, const float* __restrict__ hc_base, int rows, int hc,
                           int dim, int sinkhorn_iters, float hc_eps, float norm_eps, float* __restrict__ out_pre,
                           float* __restrict__ out_post, float* __restrict__ out_comb) {
  const int row = static_cast<int>(blockIdx.x);
  if (row >= rows || hc <= 0 || hc > 4) return;
  const int flat = hc * dim;
  const int mix_hc = (2 + hc) * hc;
  const float* xr = streams + static_cast<size_t>(row) * static_cast<size_t>(flat);

  __shared__ float s_red[8];
  __shared__ float s_mix[32];  // hc <= 4 => mix_hc <= 24
  __shared__ float s_comb[16];

  float sq = 0.0f;
  for (int i = static_cast<int>(threadIdx.x); i < flat; i += 256) {
    const float v = xr[i];
    sq = fmaf(v, v, sq);
  }
  const float rstd = rsqrtf(Dsv41BlockSum256(sq, s_red) / static_cast<float>(flat) + norm_eps);

  for (int m = 0; m < mix_hc; ++m) {
    const float* fn_row = hc_fn + static_cast<size_t>(m) * static_cast<size_t>(flat);
    float acc = 0.0f;
    for (int i = static_cast<int>(threadIdx.x); i < flat; i += 256) {
      acc = fmaf(xr[i], fn_row[i], acc);
    }
    const float dot = Dsv41BlockSum256(acc, s_red) * rstd;
    if (threadIdx.x == 0) s_mix[m] = dot;
    __syncthreads();
  }

  if (threadIdx.x == 0) {
    const float sc0 = hc_scale[0];
    const float sc1 = hc_scale[1];
    const float sc2 = hc_scale[2];
    float* pre = out_pre + static_cast<size_t>(row) * static_cast<size_t>(hc);
    float* post = out_post + static_cast<size_t>(row) * static_cast<size_t>(hc);
    for (int j = 0; j < hc; ++j) {
      pre[j] = 1.0f / (1.0f + __expf(-(s_mix[j] * sc0 + hc_base[j]))) + hc_eps;
      post[j] = 2.0f / (1.0f + __expf(-(s_mix[j + hc] * sc1 + hc_base[j + hc])));
    }
    for (int j = 0; j < hc; ++j) {
      float rmax = -INFINITY;
      for (int k = 0; k < hc; ++k) {
        const int idx = j * hc + k;
        const float v = s_mix[2 * hc + idx] * sc2 + hc_base[2 * hc + idx];
        s_comb[idx] = v;
        rmax = fmaxf(rmax, v);
      }
      float rsum = 0.0f;
      for (int k = 0; k < hc; ++k) {
        const float e = __expf(s_comb[j * hc + k] - rmax);
        s_comb[j * hc + k] = e;
        rsum += e;
      }
      const float inv_r = 1.0f / rsum;
      for (int k = 0; k < hc; ++k) s_comb[j * hc + k] = s_comb[j * hc + k] * inv_r + hc_eps;
    }
    for (int k = 0; k < hc; ++k) {
      float csum = 0.0f;
      for (int j = 0; j < hc; ++j) csum += s_comb[j * hc + k];
      const float inv_c = 1.0f / (csum + hc_eps);
      for (int j = 0; j < hc; ++j) s_comb[j * hc + k] *= inv_c;
    }
    for (int it = 0; it < sinkhorn_iters - 1; ++it) {
      for (int j = 0; j < hc; ++j) {
        float rsum = 0.0f;
        for (int k = 0; k < hc; ++k) rsum += s_comb[j * hc + k];
        const float inv_r = 1.0f / (rsum + hc_eps);
        for (int k = 0; k < hc; ++k) s_comb[j * hc + k] *= inv_r;
      }
      for (int k = 0; k < hc; ++k) {
        float csum = 0.0f;
        for (int j = 0; j < hc; ++j) csum += s_comb[j * hc + k];
        const float inv_c = 1.0f / (csum + hc_eps);
        for (int j = 0; j < hc; ++j) s_comb[j * hc + k] *= inv_c;
      }
    }
    float* comb = out_comb + static_cast<size_t>(row) * static_cast<size_t>(hc * hc);
    for (int i = 0; i < hc * hc; ++i) comb[i] = s_comb[i];
  }
}

__global__ void __launch_bounds__(256)
Dsv41HcPreMixKernel(const float* __restrict__ streams, const float* __restrict__ pre_mix, int rows, int hc, int dim,
                    float* __restrict__ out) {
  const int row = static_cast<int>(blockIdx.x);
  if (row >= rows) return;
  const float* sr = streams + static_cast<size_t>(row) * static_cast<size_t>(hc * dim);
  const float* pm = pre_mix + static_cast<size_t>(row) * static_cast<size_t>(hc);
  float* dst = out + static_cast<size_t>(row) * static_cast<size_t>(dim);
  for (int d = static_cast<int>(threadIdx.x); d < dim; d += 256) {
    float acc = 0.0f;
    for (int c = 0; c < hc; ++c) acc = fmaf(pm[c], sr[c * dim + d], acc);
    dst[d] = acc;
  }
}

// Matches model.py line 967: y[k, d] = post[k] * sub[d] + sum_j comb[j, k] * residual[j, d].
__global__ void __launch_bounds__(256)
Dsv41HcPostResKernel(const float* __restrict__ sublayer, const float* __restrict__ residual,
                     const float* __restrict__ post, const float* __restrict__ comb, int rows, int hc, int dim,
                     float* __restrict__ out_streams) {
  const int idx = static_cast<int>(blockIdx.x);
  const int row = idx / hc;
  const int k = idx - row * hc;
  if (row >= rows) return;
  const float* sub = sublayer + static_cast<size_t>(row) * static_cast<size_t>(dim);
  const float* res = residual + static_cast<size_t>(row) * static_cast<size_t>(hc * dim);
  const float pk = post[static_cast<size_t>(row) * static_cast<size_t>(hc) + k];
  const float* cm = comb + static_cast<size_t>(row) * static_cast<size_t>(hc * hc);
  float* dst = out_streams + (static_cast<size_t>(row) * static_cast<size_t>(hc) + k) * static_cast<size_t>(dim);
  for (int d = static_cast<int>(threadIdx.x); d < dim; d += 256) {
    float acc = pk * sub[d];
    for (int j = 0; j < hc; ++j) acc = fmaf(cm[j * hc + k], res[j * dim + d], acc);
    dst[d] = acc;
  }
}

// ---------------------------------------------------------------------------
// 3. Adjacent-Pair Complex RoPE (Forward and Inverse) on Trailing rope_dim
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(128)
Dsv41RopeAdjacentKernel(float* __restrict__ x, const float* __restrict__ cos_tbl, const float* __restrict__ sin_tbl,
                        const int* __restrict__ positions, int rows, int n_heads, int head_dim, int rope_dim,
                        int inverse) {
  const int b = static_cast<int>(blockIdx.x);
  const int row = b / n_heads;
  const int h = b - row * n_heads;
  if (row >= rows) return;
  const int half = rope_dim >> 1;
  const int pos = positions[row];
  const float* c = cos_tbl + static_cast<size_t>(pos) * static_cast<size_t>(half);
  const float* s = sin_tbl + static_cast<size_t>(pos) * static_cast<size_t>(half);
  float* vec = x + (static_cast<size_t>(row) * static_cast<size_t>(n_heads) + h) * static_cast<size_t>(head_dim) +
               (head_dim - rope_dim);
  for (int i = static_cast<int>(threadIdx.x); i < half; i += 128) {
    const float xr = vec[2 * i];
    const float xi = vec[2 * i + 1];
    const float cv = c[i];
    const float sv = inverse ? -s[i] : s[i];
    vec[2 * i] = xr * cv - xi * sv;
    vec[2 * i + 1] = xr * sv + xi * cv;
  }
}

// ---------------------------------------------------------------------------
// 4. Ratio-r Compressor Softmax Pooling + RMSNorm
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(256)
Dsv41CompressorPoolKernel(const float* __restrict__ kv_in, const float* __restrict__ score_in,
                          const float* __restrict__ norm_w, int n_groups, int ratio, int head_dim, float eps,
                          float* __restrict__ out) {
  const int grp = static_cast<int>(blockIdx.x);
  if (grp >= n_groups) return;
  __shared__ float s_red[8];
  const float* kv_g = kv_in + static_cast<size_t>(grp) * static_cast<size_t>(ratio * head_dim);
  const float* sc_g = score_in + static_cast<size_t>(grp) * static_cast<size_t>(ratio * head_dim);
  float* dst = out + static_cast<size_t>(grp) * static_cast<size_t>(head_dim);

  float sq = 0.0f;
  for (int d = static_cast<int>(threadIdx.x); d < head_dim; d += 256) {
    float smax = sc_g[d];
    for (int r = 1; r < ratio; ++r) smax = fmaxf(smax, sc_g[r * head_dim + d]);
    float ssum = 0.0f;
    float pooled = 0.0f;
    for (int r = 0; r < ratio; ++r) {
      const float ew = __expf(sc_g[r * head_dim + d] - smax);
      ssum += ew;
      pooled = fmaf(ew, kv_g[r * head_dim + d], pooled);
    }
    const float v = pooled / ssum;
    dst[d] = v;
    sq = fmaf(v, v, sq);
  }
  const float rstd = rsqrtf(Dsv41BlockSum256(sq, s_red) / static_cast<float>(head_dim) + eps);
  for (int d = static_cast<int>(threadIdx.x); d < head_dim; d += 256) {
    dst[d] = dst[d] * rstd * norm_w[d];
  }
}

// ---------------------------------------------------------------------------
// 5. Sparse Multi-Head Attention with attn_sink (Wave32 Online Softmax, SCRATCH=0)
// ---------------------------------------------------------------------------

// One block (256 threads = 8 waves) per (token, head) pair; head_dim <= 512.
__global__ void __launch_bounds__(256)
Dsv41SparseAttnKernel(const float* __restrict__ q, const float* __restrict__ kv_bank,
                      const float* __restrict__ attn_sink, const int* __restrict__ topk_idxs, int rows, int n_heads,
                      int head_dim, int n_topk, float scale, float* __restrict__ out) {
  const int bh = static_cast<int>(blockIdx.x);
  const int row = bh / n_heads;
  const int h = bh - row * n_heads;
  if (row >= rows || head_dim <= 0 || head_dim > 512) return;

  __shared__ float s_red[8];
  __shared__ float s_q[512];
  __shared__ float s_acc[512];

  const float* qh = q + (static_cast<size_t>(row) * static_cast<size_t>(n_heads) + h) * static_cast<size_t>(head_dim);
  const int* idxs = topk_idxs + static_cast<size_t>(row) * static_cast<size_t>(n_topk);

  for (int d = static_cast<int>(threadIdx.x); d < head_dim; d += 256) {
    s_q[d] = qh[d];
    s_acc[d] = 0.0f;
  }
  __syncthreads();

  float max_s = -1e30f;
  float sum_exp = 0.0f;

  for (int t = 0; t < n_topk; ++t) {
    const int kv_idx = idxs[t];
    if (kv_idx < 0) continue;
    const float* kv = kv_bank + static_cast<size_t>(kv_idx) * static_cast<size_t>(head_dim);
    float part = 0.0f;
    for (int d = static_cast<int>(threadIdx.x); d < head_dim; d += 256) {
      part = fmaf(s_q[d], kv[d], part);
    }
    const float score = Dsv41BlockSum256(part, s_red) * scale;
    const float new_max = fmaxf(max_s, score);
    const float corr = __expf(max_s - new_max);
    const float w = __expf(score - new_max);
    sum_exp = sum_exp * corr + w;
    max_s = new_max;
    for (int d = static_cast<int>(threadIdx.x); d < head_dim; d += 256) {
      s_acc[d] = fmaf(w, kv[d], s_acc[d] * corr);
    }
    __syncthreads();
  }

  sum_exp += __expf(attn_sink[h] - max_s);
  const float inv_sum = 1.0f / sum_exp;
  float* oh = out + (static_cast<size_t>(row) * static_cast<size_t>(n_heads) + h) * static_cast<size_t>(head_dim);
  for (int d = static_cast<int>(threadIdx.x); d < head_dim; d += 256) {
    oh[d] = s_acc[d] * inv_sum;
  }
}

// ---------------------------------------------------------------------------
// 6. Two-Level Sparse Indexer: Multi-Head ReLU Scoring + Level-1 Candidate Mask
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(256)
Dsv41IndexerScoreKernel(const float* __restrict__ q_idx, const float* __restrict__ head_w,
                        const float* __restrict__ k_cache, const int* __restrict__ comp_lens,
                        const uint8_t* __restrict__ cand_mask, int rows, int end_comp, int n_heads, int head_dim,
                        float* __restrict__ out_scores) {
  const int row = static_cast<int>(blockIdx.y);
  const int c = static_cast<int>(blockIdx.x);
  if (row >= rows || c >= end_comp) return;
  const int clen = comp_lens[row];
  const uint8_t allowed = (cand_mask == nullptr) ? 1u : cand_mask[static_cast<size_t>(row) * static_cast<size_t>(end_comp) + c];
  if (c >= clen || allowed == 0u) {
    if (threadIdx.x == 0) out_scores[static_cast<size_t>(row) * static_cast<size_t>(end_comp) + c] = -INFINITY;
    return;
  }
  __shared__ float s_red[8];
  const float* qr = q_idx + static_cast<size_t>(row) * static_cast<size_t>(n_heads * head_dim);
  const float* wr = head_w + static_cast<size_t>(row) * static_cast<size_t>(n_heads);
  const float* kc = k_cache + static_cast<size_t>(c) * static_cast<size_t>(head_dim);

  // Each wave processes a subset of heads; reduce across 256 threads.
  float acc = 0.0f;
  const int lane = threadIdx.x & 31;
  const int wave = threadIdx.x >> 5;
  for (int h = wave; h < n_heads; h += 8) {
    const float* qh = qr + static_cast<size_t>(h) * static_cast<size_t>(head_dim);
    float dot = 0.0f;
    for (int d = lane; d < head_dim; d += 32) dot = fmaf(qh[d], kc[d], dot);
    dot = Dsv41WaveSum(dot);
    if (lane == 0 && dot > 0.0f) acc = fmaf(dot, wr[h], acc);
  }
  const float total = Dsv41BlockSum256(acc, s_red);
  if (threadIdx.x == 0) out_scores[static_cast<size_t>(row) * static_cast<size_t>(end_comp) + c] = total;
}

// Level-1 block amax + newest-block +inf pinning.
__global__ void __launch_bounds__(256)
Dsv41CandidateBlockMaxKernel(const float* __restrict__ scores, const int* __restrict__ comp_lens, int rows,
                             int end_comp, int block_size, float* __restrict__ out_bscores) {
  const int num_blocks = (end_comp + block_size - 1) / block_size;
  const int row = static_cast<int>(blockIdx.y);
  const int b = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (row >= rows || b >= num_blocks) return;
  const int clen = comp_lens[row];
  const int last = (clen > 0) ? ((clen - 1) / block_size) : -1;
  if (b == last) {
    out_bscores[static_cast<size_t>(row) * static_cast<size_t>(num_blocks) + b] = INFINITY;
    return;
  }
  const float* sr = scores + static_cast<size_t>(row) * static_cast<size_t>(end_comp);
  const int p0 = b * block_size;
  const int p1 = (p0 + block_size < end_comp) ? (p0 + block_size) : end_comp;
  float best = -INFINITY;
  for (int p = p0; p < p1; ++p) best = fmaxf(best, sr[p]);
  out_bscores[static_cast<size_t>(row) * static_cast<size_t>(num_blocks) + b] = best;
}

// ---------------------------------------------------------------------------
// 7. Engram Per-HC-Copy Gated Injection
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(256)
Dsv41EngramGateKernel(float* __restrict__ streams, const float* __restrict__ key, const float* __restrict__ value,
                      const float* __restrict__ q_weight, const float* __restrict__ k_weight,
                      const uint8_t* __restrict__ token_mask, int rows, int hc, int dim, float eps) {
  const int idx = static_cast<int>(blockIdx.x);
  const int row = idx / hc;
  const int c = idx - row * hc;
  if (row >= rows) return;
  if (token_mask != nullptr && token_mask[row] == 0u) return;

  __shared__ float s_red[8];
  float* hc_ptr = streams + (static_cast<size_t>(row) * static_cast<size_t>(hc) + c) * static_cast<size_t>(dim);
  const float* kc_ptr = key + (static_cast<size_t>(row) * static_cast<size_t>(hc) + c) * static_cast<size_t>(dim);
  const float* val_ptr = value + static_cast<size_t>(row) * static_cast<size_t>(dim);
  const float* qw = q_weight + static_cast<size_t>(c) * static_cast<size_t>(dim);
  const float* kw = k_weight + static_cast<size_t>(c) * static_cast<size_t>(dim);

  float h_sq = 0.0f;
  float k_sq = 0.0f;
  float dot = 0.0f;
  for (int d = static_cast<int>(threadIdx.x); d < dim; d += 256) {
    const float hv = hc_ptr[d];
    const float kv = kc_ptr[d];
    h_sq = fmaf(hv, hv, h_sq);
    k_sq = fmaf(kv, kv, k_sq);
    dot = fmaf(hv * (qw[d] * kw[d]), kv, dot);
  }
  const float sum_h = Dsv41BlockSum256(h_sq, s_red);
  const float sum_k = Dsv41BlockSum256(k_sq, s_red);
  const float sum_d = Dsv41BlockSum256(dot, s_red);
  const float rstd = rsqrtf(sum_h / static_cast<float>(dim) + eps) * rsqrtf(sum_k / static_cast<float>(dim) + eps);
  const float ndot = sum_d * rstd * rsqrtf(static_cast<float>(dim));
  const float mag = sqrtf(fmaxf(fabsf(ndot), 1e-6f));
  const float signed_sq = copysignf(mag, ndot);
  const float gate = 1.0f / (1.0f + __expf(-signed_sq));

  for (int d = static_cast<int>(threadIdx.x); d < dim; d += 256) {
    hc_ptr[d] = fmaf(gate, val_ptr[d], hc_ptr[d]);
  }
}

// ---------------------------------------------------------------------------
// 8. MoE Routing (sqrtsoftplus + noaux_tc) and Asymmetric Clamped SwiGLU
// ---------------------------------------------------------------------------

// Scoring + top-k selection for up to 512 experts per row (384 for V4.1 backbone, 128 for DSpark).
__global__ void __launch_bounds__(256)
Dsv41MoeGateKernel(const float* __restrict__ logits, const float* __restrict__ bias,
                   const float* __restrict__ bias_vl, const uint8_t* __restrict__ image_mask, int rows, int n_experts,
                   int topk, float gate_temp, float route_scale, int norm_topk_prob, int* __restrict__ out_indices,
                   float* __restrict__ out_weights) {
  const int row = static_cast<int>(blockIdx.x);
  if (row >= rows || n_experts <= 0 || n_experts > 512 || topk <= 0 || topk > n_experts || !(gate_temp > 0.0f)) return;
  __shared__ float s_scores[512];
  __shared__ float s_sel[512];
  __shared__ int s_best_idx[8];
  __shared__ float s_best_val[8];

  const float* lr = logits + static_cast<size_t>(row) * static_cast<size_t>(n_experts);
  const bool use_vl = (image_mask != nullptr && image_mask[row] != 0u && bias_vl != nullptr);
  const float* br = use_vl ? bias_vl : bias;
  const float inv_temp = 1.0f / gate_temp;

  for (int e = static_cast<int>(threadIdx.x); e < n_experts; e += 256) {
    const float z = lr[e] * inv_temp;
    const float sp = (z > 20.0f) ? z : log1pf(__expf(z));
    const float sc = sqrtf(fmaxf(sp, 0.0f));
    s_scores[e] = sc;
    s_sel[e] = sc + br[e];
  }
  __syncthreads();

  const int lane = threadIdx.x & 31;
  const int wave = threadIdx.x >> 5;
  int* dst_idx = out_indices + static_cast<size_t>(row) * static_cast<size_t>(topk);
  float* dst_w = out_weights + static_cast<size_t>(row) * static_cast<size_t>(topk);

  float wsum = 0.0f;
  for (int k = 0; k < topk; ++k) {
    float best_v = -INFINITY;
    int best_e = n_experts;
    for (int e = static_cast<int>(threadIdx.x); e < n_experts; e += 256) {
      const float v = s_sel[e];
      if (v > best_v || (v == best_v && e < best_e)) {
        best_v = v;
        best_e = e;
      }
    }
    // Wave-level argmax reduction.
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_xor(best_v, off);
      const int oe = __shfl_xor(best_e, off);
      if (ov > best_v || (ov == best_v && oe < best_e)) {
        best_v = ov;
        best_e = oe;
      }
    }
    if (lane == 0) {
      s_best_val[wave] = best_v;
      s_best_idx[wave] = best_e;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      float gv = -INFINITY;
      int ge = n_experts;
      for (int w = 0; w < 8; ++w) {
        if (s_best_idx[w] < n_experts && (s_best_val[w] > gv || (s_best_val[w] == gv && s_best_idx[w] < ge))) {
          gv = s_best_val[w];
          ge = s_best_idx[w];
        }
      }
      if (ge < n_experts) {
        dst_idx[k] = ge;
        const float raw_w = s_scores[ge];
        dst_w[k] = raw_w;
        wsum += raw_w;
        s_sel[ge] = -INFINITY;
      } else {
        dst_idx[k] = -1;
        dst_w[k] = 0.0f;
      }
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    const float inv = (norm_topk_prob && topk > 1) ? (route_scale / (wsum + 1e-20f)) : route_scale;
    for (int k = 0; k < topk; ++k) dst_w[k] *= inv;
  }
}

__global__ void __launch_bounds__(256)
Dsv41SwigluClampedKernel(const float* __restrict__ gate, const float* __restrict__ up,
                         const float* __restrict__ route_w, int rows, int inter_dim, float limit,
                         float* __restrict__ out) {
  const int row = static_cast<int>(blockIdx.y);
  const int i = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (row >= rows || i >= inter_dim) return;
  const size_t idx = static_cast<size_t>(row) * static_cast<size_t>(inter_dim) + i;
  float gv = gate[idx];
  float uv = up[idx];
  if (limit > 0.0f) {
    uv = fminf(fmaxf(uv, -limit), limit);
    gv = fminf(gv, limit);
  }
  const float silu = gv / (1.0f + __expf(-gv));
  const float rw = (route_w != nullptr) ? route_w[row] : 1.0f;
  out[idx] = rw * silu * uv;
}

// ---------------------------------------------------------------------------
// 9. EXL3 mul1 Input Transform, Decode GEMV (K=1.5..8), Prefill WMMA GEMM,
//    and Output Transform reusing engine/exl3/ (ZERO format-seam violations!)
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(256)
Dsv41Exl3InTransformKernel(const float* __restrict__ src, const __half* __restrict__ in_scale, int rows, int in_dim,
                           __half* __restrict__ xh) {
  const int blk_per_row = in_dim >> 7;
  const int w = static_cast<int>(blockIdx.x) * 8 + static_cast<int>(threadIdx.x >> 5);
  if (w >= rows * blk_per_row) return;
  const int r = w / blk_per_row;
  const int blk = w - r * blk_per_row;
  const int lane = threadIdx.x & 31;
  const int c0 = blk * 128 + lane * 4;
  const float* sr = src + static_cast<size_t>(r) * static_cast<size_t>(in_dim) + c0;
  float s[4] = {sr[0], sr[1], sr[2], sr[3]};
  __half sc[4];
  crucible::LinScaleLane(in_scale, c0, sc);
  float v[4];
  crucible::LinInLane<false, true>(s, sc, v);
  __half* dst = xh + static_cast<size_t>(r) * static_cast<size_t>(in_dim) + c0;
#pragma unroll
  for (int i = 0; i < 4; ++i) dst[i] = __float2half(v[i] * crucible::kHadNorm);
}

__global__ void __launch_bounds__(256)
Dsv41Exl3OutTransformKernel(const float* __restrict__ partial, const __half* __restrict__ out_scale, int rows,
                            int out_dim, int splits, float* __restrict__ dst) {
  const int blk_per_row = out_dim >> 7;
  const int w = static_cast<int>(blockIdx.x) * 8 + static_cast<int>(threadIdx.x >> 5);
  if (w >= rows * blk_per_row) return;
  const int r = w / blk_per_row;
  const int blk = w - r * blk_per_row;
  const int lane = threadIdx.x & 31;
  const int c0 = blk * 128 + lane * 4;
  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (int sp = 0; sp < splits; ++sp) {
    const float* p =
        partial + (static_cast<size_t>(sp) * static_cast<size_t>(rows) + static_cast<size_t>(r)) * out_dim + c0;
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[i] += p[i];
  }
  __half sc[4];
  crucible::LinScaleLane(out_scale, c0, sc);
  float v[4];
  crucible::LinOutLane<true>(acc, sc, v);
  float* out = dst + static_cast<size_t>(r) * static_cast<size_t>(out_dim) + c0;
#pragma unroll
  for (int i = 0; i < 4; ++i) out[i] = v[i];
}

// Single-row EXL3 mul1 GEMV supporting K=15 (1.5 bpw), K=2, 25, 3, 35, 4, 5, 6, 7, 8.
// Grid: (out_dim / 128, 1), Block: 256 (8 waves, 16 output cols per wave).
template <int K>
__global__ void __launch_bounds__(256)
Dsv41Exl3GemvKernel(const uint32_t* __restrict__ tiles, const __half* __restrict__ xh, int in_dim, int out_dim,
                    float* __restrict__ partial) {
  const int lane = threadIdx.x & 31;
  const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
  const int b = static_cast<int>(blockIdx.x) * 8 + wave;
  if (b * 16 >= out_dim) return;
  const int A = in_dim >> 4;
  constexpr int T = crucible::TileDwords(K);
  constexpr bool kNeedW2 = (K >= 5 && K != 15 && K != 25);
  const crucible::LaneWindow<K> win(lane);
  const int q = lane & 3;
  const int o0 = 4 * win.d0;
  const int o1 = 4 * ((win.d0 + 1) % T);
  const int o2 = 4 * ((win.d0 + 2) % T);

  const __amdgpu_buffer_rsrc_t rs =
      crucible::StreamRsrc(tiles + static_cast<size_t>(b) * static_cast<size_t>(A) * T,
                           static_cast<uint32_t>(static_cast<size_t>(A) * T * 4));
  const uint32_t* xg = reinterpret_cast<const uint32_t*>(xh);

  float acc0 = 0.0f;
  float acc1 = 0.0f;
  for (int a = 0; a < A; ++a) {
    const int so = a * T * 4;
    const uint32_t w0 = __builtin_amdgcn_raw_buffer_load_b32(rs, o0, so, 4);
    const uint32_t w1 = __builtin_amdgcn_raw_buffer_load_b32(rs, o1, so, 4);
    const uint32_t w2 = kNeedW2 ? __builtin_amdgcn_raw_buffer_load_b32(rs, o2, so, 4) : 0u;
    __half2 P[4];
    crucible::DecodeLane<K, crucible::kMulMode, crucible::kCbMul1>(w0, w1, w2, win.shift, P);
    const uint32_t xa = xg[a * 8 + q];
    const uint32_t xb = xg[a * 8 + 4 + q];
    const __half2 ha = *reinterpret_cast<const __half2*>(&xa);
    const __half2 hb = *reinterpret_cast<const __half2*>(&xb);
    acc0 = crucible::Dot2(P[0], ha, acc0);
    acc0 = crucible::Dot2(P[1], hb, acc0);
    acc1 = crucible::Dot2(P[2], ha, acc1);
    acc1 = crucible::Dot2(P[3], hb, acc1);
  }

  // Reduce 4 rows per column inside each wave (lanes {4c+0..4c+3} share col c0 = lane >> 2).
  acc0 += __shfl_xor(acc0, 1);
  acc0 += __shfl_xor(acc0, 2);
  acc1 += __shfl_xor(acc1, 1);
  acc1 += __shfl_xor(acc1, 2);
  if (q == 0) {
    const int c0 = lane >> 2;
    partial[b * 16 + c0] = acc0;
    partial[b * 16 + c0 + 8] = acc1;
  }
}

// Multi-row EXL3 mul1 WMMA prefill GEMM (RM=2, 32 rows x 64 cols per block, K=15, 2, 25, 3, 35, 4..8).
template <int K>
__global__ void __launch_bounds__(128)
Dsv41Exl3PrefillGemmKernel(const uint32_t* __restrict__ tiles, const __half* __restrict__ xh, int in_dim, int out_dim,
                           int rows, float* __restrict__ partial) {
  __shared__ uint32_t ws[crucible::kGemmWeightWords];
  crucible::Exl3GemmJob j{};
  j.tiles = tiles;
  j.x = xh;
  j.partial = partial;
  j.row_ids = nullptr;
  j.I = in_dim;
  j.O = out_dim;
  j.M = rows;
  j.S = 1;
  j.K = K;
  j.Xrows = rows;
  j.front_s = 0;

  crucible::Exl3GemmItem it{};
  it.job = 0;
  it.s = 0;
  it.m0 = static_cast<int>(blockIdx.y) * 32;
  it.b0 = static_cast<int>(blockIdx.x) * 4;

  crucible::Exl3GemmBody<K, 2, true, false, 2, false, false, true, false>(j, it, ws);
}

}  // namespace crucible::deepseekv41
