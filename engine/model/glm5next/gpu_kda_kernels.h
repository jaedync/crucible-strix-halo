// Wave32 gfx1151 HIP kernels for GLM-5.3-Flash KDA (Kimi Delta Attention / linear_attention):
//   - Causal depthwise short conv1d (kernel_size=4) + optional SiLU
//   - Log-decay computation with gate_lower_bound (-5.0)
//   - Single-step decode recurrence and multi-token chunked prefill recurrence (SCRATCH=0)
#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>

namespace crucible::glm5next {

inline constexpr int kKdaMaxHeadDim = 256;

__device__ __forceinline__ float KdaSoftplusF(float x) {
  return (x > 20.0f) ? x : log1pf(expf(x));
}

__device__ __forceinline__ float KdaSiluF(float x) {
  return x / (1.0f + expf(-x));
}

// Causal depthwise short conv1d step (conv4 + optional SiLU) with in-place ring shift.
// conv_state: [kernel_size - 1, channels] chronological history; conv_weight: [channels, kernel_size].
// Grid: ceil(channels / 256) blocks, Block: 256 threads.
__global__ void __launch_bounds__(256) Glm5NextKdaShortConvStepKernel(
    const float* __restrict__ x_c, const float* __restrict__ conv_weight_cxk,
    const float* __restrict__ conv_bias_c, int channels, int kernel_size, int apply_silu,
    float* __restrict__ conv_state_k1xc, float* __restrict__ out_c) {
  const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (c >= channels || kernel_size <= 0) return;

  const int hist = kernel_size - 1;
  const float* w = conv_weight_cxk + static_cast<size_t>(c) * static_cast<size_t>(kernel_size);
  float acc = conv_bias_c ? conv_bias_c[c] : 0.0f;
  for (int k = 0; k < hist; ++k) {
    acc = fmaf(w[k], conv_state_k1xc[static_cast<size_t>(k) * static_cast<size_t>(channels) + c], acc);
  }
  const float x_val = x_c[c];
  const float y = fmaf(w[hist], x_val, acc);
  out_c[c] = apply_silu ? KdaSiluF(y) : y;

  if (hist > 0) {
    for (int k = 0; k + 1 < hist; ++k) {
      conv_state_k1xc[static_cast<size_t>(k) * static_cast<size_t>(channels) + c] =
          conv_state_k1xc[static_cast<size_t>(k + 1) * static_cast<size_t>(channels) + c];
    }
    conv_state_k1xc[static_cast<size_t>(hist - 1) * static_cast<size_t>(channels) + c] = x_val;
  }
}

// Batched causal depthwise short conv1d prefill (conv4 + optional SiLU) across T tokens in ONE kernel launch!
// Keeps the (kernel_size - 1) sliding history in registers per channel (zero global conv_state round-trips per t).
// Optional snap0/snap1/snap2 capture post-step-0/1/2 conv_state for zero-replay spec=3 MTP verify!
// Grid: ceil(channels / 256) blocks, Block: 256 threads (SCRATCH=0).
__global__ void __launch_bounds__(256) Glm5NextKdaShortConvPrefillKernel(
    const float* __restrict__ x_txc, const float* __restrict__ conv_weight_cxk,
    const float* __restrict__ conv_bias_c, int T, int channels, int kernel_size, int apply_silu,
    float* __restrict__ conv_state_k1xc, float* __restrict__ out_txc,
    float* __restrict__ snap0 = nullptr, float* __restrict__ snap1 = nullptr, float* __restrict__ snap2 = nullptr) {
  const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (c >= channels || T <= 0 || kernel_size <= 0) return;

  const int hist = kernel_size - 1;
  const float* w = conv_weight_cxk + static_cast<size_t>(c) * static_cast<size_t>(kernel_size);
  const float bias = conv_bias_c ? conv_bias_c[c] : 0.0f;

  if (kernel_size == 4) {
    const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
    float h0 = conv_state_k1xc[c];
    float h1 = conv_state_k1xc[static_cast<size_t>(channels) + c];
    float h2 = conv_state_k1xc[2u * static_cast<size_t>(channels) + c];
    for (int t = 0; t < T; ++t) {
      const size_t off = static_cast<size_t>(t) * static_cast<size_t>(channels) + static_cast<size_t>(c);
      const float xv = x_txc[off];
      const float y = fmaf(w3, xv, fmaf(w2, h2, fmaf(w1, h1, fmaf(w0, h0, bias))));
      out_txc[off] = apply_silu ? KdaSiluF(y) : y;
      h0 = h1;
      h1 = h2;
      h2 = xv;
      float* sp = (t == 0) ? snap0 : ((t == 1) ? snap1 : ((t == 2) ? snap2 : nullptr));
      if (sp && t + 1 < T) {
        sp[c] = h0;
        sp[static_cast<size_t>(channels) + c] = h1;
        sp[2u * static_cast<size_t>(channels) + c] = h2;
      }
    }
    conv_state_k1xc[c] = h0;
    conv_state_k1xc[static_cast<size_t>(channels) + c] = h1;
    conv_state_k1xc[2u * static_cast<size_t>(channels) + c] = h2;
    return;
  }

  for (int t = 0; t < T; ++t) {
    const size_t off = static_cast<size_t>(t) * static_cast<size_t>(channels) + static_cast<size_t>(c);
    float acc = bias;
    for (int k = 0; k < hist; ++k) {
      acc = fmaf(w[k], conv_state_k1xc[static_cast<size_t>(k) * static_cast<size_t>(channels) + c], acc);
    }
    const float xv = x_txc[off];
    const float y = fmaf(w[hist], xv, acc);
    out_txc[off] = apply_silu ? KdaSiluF(y) : y;
    if (hist > 0) {
      for (int k = 0; k + 1 < hist; ++k) {
        conv_state_k1xc[static_cast<size_t>(k) * static_cast<size_t>(channels) + c] =
            conv_state_k1xc[static_cast<size_t>(k + 1) * static_cast<size_t>(channels) + c];
      }
      conv_state_k1xc[static_cast<size_t>(hist - 1) * static_cast<size_t>(channels) + c] = xv;
      float* sp = (t == 0) ? snap0 : ((t == 1) ? snap1 : ((t == 2) ? snap2 : nullptr));
      if (sp && t + 1 < T) {
        for (int k = 0; k < hist; ++k) {
          sp[static_cast<size_t>(k) * static_cast<size_t>(channels) + c] =
              conv_state_k1xc[static_cast<size_t>(k) * static_cast<size_t>(channels) + c];
        }
      }
    }
  }
}

// Fused multi-output KDA input projection: computes b_proj [nh], f_a [f_rank], and g_a [g_rank] from the SAME
// d_in_txh [T, H] in ONE launch (saturates all 40 CUs, eliminates 2 launches/KDA layer = 68 launches/tok!). SCRATCH=0.
// Grid: (ceil((nh + f_rank + g_rank) / 8), ceil(T / 4)), Block: 256 threads.
__global__ void __launch_bounds__(256) Glm5NextKdaFgaBProjF16Kernel(
    const __half* __restrict__ b_w_f16, const __half* __restrict__ fa_w_f16, const __half* __restrict__ ga_w_f16,
    const float* __restrict__ x_txh, int T, int H, int nh, int f_rank, int g_rank,
    float* __restrict__ out_b_txnh, float* __restrict__ out_fa_txfr, float* __restrict__ out_ga_txgr) {
  const int t0 = static_cast<int>(blockIdx.y) * 4;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int g_row = static_cast<int>(blockIdx.x) * 8 + warp;
  const int total_o = nh + f_rank + g_rank;
  if (t0 >= T || g_row >= total_o) return;

  const __half* row = nullptr;
  float* dst = nullptr;
  int out_dim = 0;
  int local_o = 0;
  if (g_row < nh) {
    local_o = g_row;
    out_dim = nh;
    row = b_w_f16 + static_cast<size_t>(local_o) * static_cast<size_t>(H);
    dst = out_b_txnh;
  } else if (g_row < nh + f_rank) {
    local_o = g_row - nh;
    out_dim = f_rank;
    row = fa_w_f16 + static_cast<size_t>(local_o) * static_cast<size_t>(H);
    dst = out_fa_txfr;
  } else {
    local_o = g_row - nh - f_rank;
    out_dim = g_rank;
    row = ga_w_f16 + static_cast<size_t>(local_o) * static_cast<size_t>(H);
    dst = out_ga_txgr;
  }

  const int nt = ((t0 + 4) <= T) ? 4 : (T - t0);
  const float* x0 = x_txh + static_cast<size_t>(t0) * static_cast<size_t>(H);
  const float* x1 = (nt > 1) ? (x0 + static_cast<size_t>(H)) : x0;
  const float* x2 = (nt > 2) ? (x0 + 2u * static_cast<size_t>(H)) : x0;
  const float* x3 = (nt > 3) ? (x0 + 3u * static_cast<size_t>(H)) : x0;

  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  if ((H & 3) == 0) {
    const int n4 = H >> 2;
    const uint2* r4 = reinterpret_cast<const uint2*>(row);
    const float4* p0 = reinterpret_cast<const float4*>(x0);
    const float4* p1 = reinterpret_cast<const float4*>(x1);
    const float4* p2 = reinterpret_cast<const float4*>(x2);
    const float4* p3 = reinterpret_cast<const float4*>(x3);
    for (int k = lane; k < n4; k += 32) {
      const uint2 rw = r4[k];
      const float2 w01 = __half22float2(*reinterpret_cast<const __half2*>(&rw.x));
      const float2 w23 = __half22float2(*reinterpret_cast<const __half2*>(&rw.y));
      const float4 v0 = p0[k];
      a0 = fmaf(w01.x, v0.x, fmaf(w01.y, v0.y, fmaf(w23.x, v0.z, fmaf(w23.y, v0.w, a0))));
      if (nt > 1) {
        const float4 v1 = p1[k];
        a1 = fmaf(w01.x, v1.x, fmaf(w01.y, v1.y, fmaf(w23.x, v1.z, fmaf(w23.y, v1.w, a1))));
      }
      if (nt > 2) {
        const float4 v2 = p2[k];
        a2 = fmaf(w01.x, v2.x, fmaf(w01.y, v2.y, fmaf(w23.x, v2.z, fmaf(w23.y, v2.w, a2))));
      }
      if (nt > 3) {
        const float4 v3 = p3[k];
        a3 = fmaf(w01.x, v3.x, fmaf(w01.y, v3.y, fmaf(w23.x, v3.z, fmaf(w23.y, v3.w, a3))));
      }
    }
  } else {
    for (int k = lane; k < H; k += 32) {
      const float w = __half2float(row[k]);
      a0 = fmaf(w, x0[k], a0);
      if (nt > 1) a1 = fmaf(w, x1[k], a1);
      if (nt > 2) a2 = fmaf(w, x2[k], a2);
      if (nt > 3) a3 = fmaf(w, x3[k], a3);
    }
  }
  for (int off = 16; off > 0; off >>= 1) {
    a0 += __shfl_xor(a0, off, 32);
    if (nt > 1) a1 += __shfl_xor(a1, off, 32);
    if (nt > 2) a2 += __shfl_xor(a2, off, 32);
    if (nt > 3) a3 += __shfl_xor(a3, off, 32);
  }
  if (lane == 0) {
    dst[static_cast<size_t>(t0) * static_cast<size_t>(out_dim) + static_cast<size_t>(local_o)] = a0;
    if (nt > 1) dst[static_cast<size_t>(t0 + 1) * static_cast<size_t>(out_dim) + static_cast<size_t>(local_o)] = a1;
    if (nt > 2) dst[static_cast<size_t>(t0 + 2) * static_cast<size_t>(out_dim) + static_cast<size_t>(local_o)] = a2;
    if (nt > 3) dst[static_cast<size_t>(t0 + 3) * static_cast<size_t>(out_dim) + static_cast<size_t>(local_o)] = a3;
  }
}

// Fused f_b F16 projection + KDA log-decay epilogue (eliminates ws.kda_f DRAM round-trip + 34 launches/tok!). SCRATCH=0.
// Grid: (ceil(kw / 8), ceil(T / 4)), Block: 256 threads.
__global__ void __launch_bounds__(256) Glm5NextKdaFbLogDecayF16Kernel(
    const __half* __restrict__ fb_w_f16, const float* __restrict__ fa_txfr,
    const float* __restrict__ a_log_h, const float* __restrict__ dt_bias_hxd,
    int T, int f_rank, int n_heads, int head_dim, int dt_bias_per_head, float gate_lower_bound,
    float* __restrict__ out_log_decay_txkw) {
  const int kw = n_heads * head_dim;
  const int t0 = static_cast<int>(blockIdx.y) * 4;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int o = static_cast<int>(blockIdx.x) * 8 + warp;
  if (t0 >= T || o >= kw) return;

  const int nt = ((t0 + 4) <= T) ? 4 : (T - t0);
  const __half* row = fb_w_f16 + static_cast<size_t>(o) * static_cast<size_t>(f_rank);
  const float* x0 = fa_txfr + static_cast<size_t>(t0) * static_cast<size_t>(f_rank);
  const float* x1 = (nt > 1) ? (x0 + static_cast<size_t>(f_rank)) : x0;
  const float* x2 = (nt > 2) ? (x0 + 2u * static_cast<size_t>(f_rank)) : x0;
  const float* x3 = (nt > 3) ? (x0 + 3u * static_cast<size_t>(f_rank)) : x0;

  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  if ((f_rank & 3) == 0) {
    const int n4 = f_rank >> 2;
    const uint2* r4 = reinterpret_cast<const uint2*>(row);
    const float4* p0 = reinterpret_cast<const float4*>(x0);
    const float4* p1 = reinterpret_cast<const float4*>(x1);
    const float4* p2 = reinterpret_cast<const float4*>(x2);
    const float4* p3 = reinterpret_cast<const float4*>(x3);
    for (int k = lane; k < n4; k += 32) {
      const uint2 rw = r4[k];
      const float2 w01 = __half22float2(*reinterpret_cast<const __half2*>(&rw.x));
      const float2 w23 = __half22float2(*reinterpret_cast<const __half2*>(&rw.y));
      const float4 v0 = p0[k];
      a0 = fmaf(w01.x, v0.x, fmaf(w01.y, v0.y, fmaf(w23.x, v0.z, fmaf(w23.y, v0.w, a0))));
      if (nt > 1) {
        const float4 v1 = p1[k];
        a1 = fmaf(w01.x, v1.x, fmaf(w01.y, v1.y, fmaf(w23.x, v1.z, fmaf(w23.y, v1.w, a1))));
      }
      if (nt > 2) {
        const float4 v2 = p2[k];
        a2 = fmaf(w01.x, v2.x, fmaf(w01.y, v2.y, fmaf(w23.x, v2.z, fmaf(w23.y, v2.w, a2))));
      }
      if (nt > 3) {
        const float4 v3 = p3[k];
        a3 = fmaf(w01.x, v3.x, fmaf(w01.y, v3.y, fmaf(w23.x, v3.z, fmaf(w23.y, v3.w, a3))));
      }
    }
  } else {
    for (int k = lane; k < f_rank; k += 32) {
      const float w = __half2float(row[k]);
      a0 = fmaf(w, x0[k], a0);
      if (nt > 1) a1 = fmaf(w, x1[k], a1);
      if (nt > 2) a2 = fmaf(w, x2[k], a2);
      if (nt > 3) a3 = fmaf(w, x3[k], a3);
    }
  }
  for (int off = 16; off > 0; off >>= 1) {
    a0 += __shfl_xor(a0, off, 32);
    if (nt > 1) a1 += __shfl_xor(a1, off, 32);
    if (nt > 2) a2 += __shfl_xor(a2, off, 32);
    if (nt > 3) a3 += __shfl_xor(a3, off, 32);
  }
  if (lane == 0) {
    const int h = o / head_dim;
    const float a = expf(a_log_h[h]);
    const float bias = dt_bias_per_head ? dt_bias_hxd[h] : dt_bias_hxd[o];
    auto emit = [&](float fv) -> float {
      const float g = fv + bias;
      return (gate_lower_bound < 0.0f) ? (gate_lower_bound / (1.0f + expf(-(a * g)))) : (-a * KdaSoftplusF(g));
    };
    out_log_decay_txkw[static_cast<size_t>(t0) * static_cast<size_t>(kw) + static_cast<size_t>(o)] = emit(a0);
    if (nt > 1) out_log_decay_txkw[static_cast<size_t>(t0 + 1) * static_cast<size_t>(kw) + static_cast<size_t>(o)] = emit(a1);
    if (nt > 2) out_log_decay_txkw[static_cast<size_t>(t0 + 2) * static_cast<size_t>(kw) + static_cast<size_t>(o)] = emit(a2);
    if (nt > 3) out_log_decay_txkw[static_cast<size_t>(t0 + 3) * static_cast<size_t>(kw) + static_cast<size_t>(o)] = emit(a3);
  }
}

// Elementwise KDA log-decay matching modeling_glm5_next.py:359-369:
//   when gate_lower_bound < 0 (GLM-5.3-Flash: -5.0): gate_lower_bound * sigmoid(exp(A_log[h]) * (f + dt_bias))
//   otherwise: -exp(A_log[h]) * softplus(f + dt_bias).
// Grid: ceil(T * n_heads * head_dim / 256), Block: 256.
__global__ void __launch_bounds__(256) Glm5NextKdaLogDecayKernel(
    const float* __restrict__ f_txhxd, const float* __restrict__ a_log_h,
    const float* __restrict__ dt_bias_hxd, int T, int n_heads, int head_dim, int dt_bias_per_head,
    float gate_lower_bound, float* __restrict__ out_log_decay_txhxd) {
  const size_t total = static_cast<size_t>(T) * static_cast<size_t>(n_heads) * static_cast<size_t>(head_dim);
  const size_t idx = static_cast<size_t>(blockIdx.x) * 256u + static_cast<size_t>(threadIdx.x);
  if (idx >= total) return;

  const int hd = head_dim;
  const int d = static_cast<int>(idx % static_cast<size_t>(hd));
  const int h = static_cast<int>((idx / static_cast<size_t>(hd)) % static_cast<size_t>(n_heads));
  const float a = expf(a_log_h[h]);
  const float bias = dt_bias_per_head ? dt_bias_hxd[h] : dt_bias_hxd[static_cast<size_t>(h) * hd + d];
  const float g = f_txhxd[idx] + bias;
  if (gate_lower_bound < 0.0f) {
    out_log_decay_txhxd[idx] = gate_lower_bound / (1.0f + expf(-(a * g)));
  } else {
    out_log_decay_txhxd[idx] = -a * KdaSoftplusF(g);
  }
}

// Multi-head KDA single-step decode recurrence (zero register arrays, SCRATCH=0):
//   S[h, i, j] <- exp(log_decay[h, i]) * S[h, i, j]
//   v_pred[j]   = sum_i k[h, i] * S[h, i, j]
//   delta[j]    = beta[h] * (v[h, j] - v_pred[j])
//   S[h, i, j] <- S[h, i, j] + k[h, i] * delta[j]
//   out[h, j]   = scale * sum_i q[h, i] * S[h, i, j]
// Grid: n_heads blocks, Block: 128 threads (4 waves). Each thread owns column(s) j = tid, tid+128, ...
__global__ void __launch_bounds__(128) Glm5NextKdaDecodeStepKernel(
    const float* __restrict__ q_hxd, const float* __restrict__ k_hxd,
    const float* __restrict__ v_hxd, const float* __restrict__ log_decay_hxd,
    const float* __restrict__ beta_h, int n_heads, int head_dim, float scale,
    float* __restrict__ state_hxdxd, float* __restrict__ out_hxd) {
  const int h = static_cast<int>(blockIdx.x);
  if (h >= n_heads || head_dim <= 0 || head_dim > kKdaMaxHeadDim) return;

  const int tid = static_cast<int>(threadIdx.x);
  const size_t h_off = static_cast<size_t>(h) * static_cast<size_t>(head_dim);
  const size_t s_off = static_cast<size_t>(h) * static_cast<size_t>(head_dim) * static_cast<size_t>(head_dim);

  __shared__ float s_q[kKdaMaxHeadDim];
  __shared__ float s_k[kKdaMaxHeadDim];
  __shared__ float s_decay[kKdaMaxHeadDim];

  for (int i = tid; i < head_dim; i += 128) {
    s_q[i] = q_hxd[h_off + i];
    s_k[i] = k_hxd[h_off + i];
    s_decay[i] = expf(log_decay_hxd[h_off + i]);
  }
  __syncthreads();

  const float beta = beta_h[h];
  float* S = state_hxdxd + s_off;

  for (int j = tid; j < head_dim; j += 128) {
    float v_pred = 0.0f;
    for (int i = 0; i < head_dim; ++i) {
      const size_t pos = static_cast<size_t>(i) * static_cast<size_t>(head_dim) + static_cast<size_t>(j);
      const float decayed = s_decay[i] * S[pos];
      S[pos] = decayed;
      v_pred = fmaf(s_k[i], decayed, v_pred);
    }
    const float delta = beta * (v_hxd[h_off + j] - v_pred);
    float out_acc = 0.0f;
    for (int i = 0; i < head_dim; ++i) {
      const size_t pos = static_cast<size_t>(i) * static_cast<size_t>(head_dim) + static_cast<size_t>(j);
      const float updated = fmaf(s_k[i], delta, S[pos]);
      S[pos] = updated;
      out_acc = fmaf(s_q[i], updated, out_acc);
    }
    out_hxd[h_off + j] = scale * out_acc;
  }
}

// Multi-head KDA prefill recurrence over T tokens (exact state & output parity with KdaChunkwiseForward).
// Layout: Q, K, V, LogDecay, Out are [T, n_heads, head_dim]; Beta is [T, n_heads]; State is [n_heads, D, D].
// Grid: n_heads blocks, Block: 128 threads (SCRATCH=0).
__global__ void __launch_bounds__(128) Glm5NextKdaPrefillKernel(
    const float* __restrict__ q_txhxd, const float* __restrict__ k_txhxd,
    const float* __restrict__ v_txhxd, const float* __restrict__ log_decay_txhxd,
    const float* __restrict__ beta_txh, int T, int n_heads, int head_dim, float scale,
    float* __restrict__ state_hxdxd, float* __restrict__ out_txhxd) {
  const int h = static_cast<int>(blockIdx.x);
  if (h >= n_heads || head_dim <= 0 || head_dim > kKdaMaxHeadDim || T <= 0) return;

  const int tid = static_cast<int>(threadIdx.x);
  const size_t s_off = static_cast<size_t>(h) * static_cast<size_t>(head_dim) * static_cast<size_t>(head_dim);
  float* S = state_hxdxd + s_off;

  __shared__ float s_q[kKdaMaxHeadDim];
  __shared__ float s_k[kKdaMaxHeadDim];
  __shared__ float s_decay[kKdaMaxHeadDim];

  for (int t = 0; t < T; ++t) {
    const size_t row_off =
        (static_cast<size_t>(t) * static_cast<size_t>(n_heads) + static_cast<size_t>(h)) *
        static_cast<size_t>(head_dim);
    for (int i = tid; i < head_dim; i += 128) {
      s_q[i] = q_txhxd[row_off + i];
      s_k[i] = k_txhxd[row_off + i];
      s_decay[i] = expf(log_decay_txhxd[row_off + i]);
    }
    __syncthreads();

    const float beta = beta_txh[static_cast<size_t>(t) * static_cast<size_t>(n_heads) + h];
    for (int j = tid; j < head_dim; j += 128) {
      float v_pred = 0.0f;
      for (int i = 0; i < head_dim; ++i) {
        const size_t pos = static_cast<size_t>(i) * static_cast<size_t>(head_dim) + static_cast<size_t>(j);
        const float decayed = s_decay[i] * S[pos];
        S[pos] = decayed;
        v_pred = fmaf(s_k[i], decayed, v_pred);
      }
      const float delta = beta * (v_txhxd[row_off + j] - v_pred);
      float out_acc = 0.0f;
      for (int i = 0; i < head_dim; ++i) {
        const size_t pos = static_cast<size_t>(i) * static_cast<size_t>(head_dim) + static_cast<size_t>(j);
        const float updated = fmaf(s_k[i], delta, S[pos]);
        S[pos] = updated;
        out_acc = fmaf(s_q[i], updated, out_acc);
      }
      out_txhxd[row_off + j] = scale * out_acc;
    }
    __syncthreads();
  }
}

__device__ __forceinline__ float KdaBf16ToF32(uint16_t b) {
  const uint32_t u = static_cast<uint32_t>(b) << 16;
  return __uint_as_float(u);
}

__device__ __forceinline__ uint16_t KdaF32ToBf16(float f) {
  const uint32_t u = __float_as_uint(f);
  if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
  const uint32_t rounded = u + 0x7FFFu + ((u >> 16) & 1u);
  return static_cast<uint16_t>(rounded >> 16);
}

// BF16-backed single-step KDA decode recurrence (halves KDA state footprint to 68 MiB/slot; SCRATCH=0).
// Keeps LDS tiny (3 KiB) so 8 WGs/CU (32 waves/CU) hide DRAM latency while RDNA3.5 L1 caches S between passes.
// Grid: n_heads blocks, Block: 128 threads.
__global__ void __launch_bounds__(128) Glm5NextKdaDecodeStepBf16Kernel(
    const float* __restrict__ q_hxd, const float* __restrict__ k_hxd,
    const float* __restrict__ v_hxd, const float* __restrict__ log_decay_hxd,
    const float* __restrict__ beta_h, int n_heads, int head_dim, float scale,
    uint16_t* __restrict__ state_bf16_hxdxd, float* __restrict__ out_hxd) {
  const int h = static_cast<int>(blockIdx.x);
  if (h >= n_heads || head_dim <= 0 || head_dim > kKdaMaxHeadDim) return;

  const int tid = static_cast<int>(threadIdx.x);
  const size_t h_off = static_cast<size_t>(h) * static_cast<size_t>(head_dim);
  const size_t s_off = static_cast<size_t>(h) * static_cast<size_t>(head_dim) * static_cast<size_t>(head_dim);

  __shared__ float s_q[kKdaMaxHeadDim];
  __shared__ float s_k[kKdaMaxHeadDim];
  __shared__ float s_decay[kKdaMaxHeadDim];

  for (int i = tid; i < head_dim; i += 128) {
    s_q[i] = q_hxd[h_off + i];
    s_k[i] = k_hxd[h_off + i];
    s_decay[i] = expf(log_decay_hxd[h_off + i]);
  }
  __syncthreads();

  const float beta = beta_h[h];
  uint16_t* S = state_bf16_hxdxd + s_off;

  for (int j = tid; j < head_dim; j += 128) {
    float v_pred = 0.0f;
    for (int i = 0; i < head_dim; ++i) {
      const size_t pos = static_cast<size_t>(i) * static_cast<size_t>(head_dim) + static_cast<size_t>(j);
      const float decayed = s_decay[i] * KdaBf16ToF32(S[pos]);
      v_pred = fmaf(s_k[i], decayed, v_pred);
    }
    const float delta = beta * (v_hxd[h_off + j] - v_pred);
    float out_acc = 0.0f;
    for (int i = 0; i < head_dim; ++i) {
      const size_t pos = static_cast<size_t>(i) * static_cast<size_t>(head_dim) + static_cast<size_t>(j);
      const float decayed = s_decay[i] * KdaBf16ToF32(S[pos]);
      const uint16_t upd_b = KdaF32ToBf16(fmaf(s_k[i], delta, decayed));
      S[pos] = upd_b;
      out_acc = fmaf(s_q[i], KdaBf16ToF32(upd_b), out_acc);
    }
    out_hxd[h_off + j] = scale * out_acc;
  }
}

// BF16-backed multi-token KDA prefill recurrence (SCRATCH=0).
// When head_dim <= 128, keeps the entire [head_dim, head_dim] BF16 state resident in 32 KiB LDS across ALL T tokens
// (1 DRAM read at t=0 + 1 DRAM write at t=T-1 instead of 3*T DRAM passes!).
// Optional snap0/snap1/snap2 capture post-step-0/1/2 BF16 state directly from LDS for zero-replay spec=3 MTP verify!
// Grid: n_heads blocks, Block: 128 threads.
__global__ void __launch_bounds__(128) Glm5NextKdaPrefillBf16Kernel(
    const float* __restrict__ q_txhxd, const float* __restrict__ k_txhxd,
    const float* __restrict__ v_txhxd, const float* __restrict__ log_decay_txhxd,
    const float* __restrict__ beta_txh, int T, int n_heads, int head_dim, float scale,
    uint16_t* __restrict__ state_bf16_hxdxd, float* __restrict__ out_txhxd,
    uint16_t* __restrict__ snap0 = nullptr, uint16_t* __restrict__ snap1 = nullptr,
    uint16_t* __restrict__ snap2 = nullptr) {
  const int h = static_cast<int>(blockIdx.x);
  if (h >= n_heads || head_dim <= 0 || head_dim > kKdaMaxHeadDim || T <= 0) return;

  const int tid = static_cast<int>(threadIdx.x);
  const size_t s_off = static_cast<size_t>(h) * static_cast<size_t>(head_dim) * static_cast<size_t>(head_dim);
  uint16_t* S = state_bf16_hxdxd + s_off;

  __shared__ float s_q[kKdaMaxHeadDim];
  __shared__ float s_k[kKdaMaxHeadDim];
  __shared__ float s_decay[kKdaMaxHeadDim];
  __shared__ uint16_t s_S[128 * 128];

  if (head_dim <= 128) {
    if (tid < head_dim) {
      for (int i = 0; i < head_dim; ++i) {
        s_S[i * head_dim + tid] = S[i * head_dim + tid];
      }
    }
    for (int t = 0; t < T; ++t) {
      const size_t row_off =
          (static_cast<size_t>(t) * static_cast<size_t>(n_heads) + static_cast<size_t>(h)) *
          static_cast<size_t>(head_dim);
      if (tid < head_dim) {
        s_q[tid] = q_txhxd[row_off + tid];
        s_k[tid] = k_txhxd[row_off + tid];
        s_decay[tid] = expf(log_decay_txhxd[row_off + tid]);
      }
      __syncthreads();

      const float beta = beta_txh[static_cast<size_t>(t) * static_cast<size_t>(n_heads) + h];
      uint16_t* sp_base = (t == 0) ? snap0 : ((t == 1) ? snap1 : ((t == 2) ? snap2 : nullptr));
      uint16_t* sp = (sp_base && t + 1 < T) ? (sp_base + s_off) : nullptr;
      if (tid < head_dim) {
        float v_pred = 0.0f;
        for (int i = 0; i < head_dim; ++i) {
          const int pos = i * head_dim + tid;
          const float decayed = s_decay[i] * KdaBf16ToF32(s_S[pos]);
          v_pred = fmaf(s_k[i], decayed, v_pred);
        }
        const float delta = beta * (v_txhxd[row_off + tid] - v_pred);
        float out_acc = 0.0f;
        for (int i = 0; i < head_dim; ++i) {
          const int pos = i * head_dim + tid;
          const float decayed = s_decay[i] * KdaBf16ToF32(s_S[pos]);
          const uint16_t upd_b = KdaF32ToBf16(fmaf(s_k[i], delta, decayed));
          s_S[pos] = upd_b;
          if (sp) sp[pos] = upd_b;
          out_acc = fmaf(s_q[i], KdaBf16ToF32(upd_b), out_acc);
        }
        out_txhxd[row_off + tid] = scale * out_acc;
      }
      __syncthreads();
    }
    if (tid < head_dim) {
      for (int i = 0; i < head_dim; ++i) {
        S[i * head_dim + tid] = s_S[i * head_dim + tid];
      }
    }
    return;
  }

  for (int t = 0; t < T; ++t) {
    const size_t row_off =
        (static_cast<size_t>(t) * static_cast<size_t>(n_heads) + static_cast<size_t>(h)) *
        static_cast<size_t>(head_dim);
    for (int i = tid; i < head_dim; i += 128) {
      s_q[i] = q_txhxd[row_off + i];
      s_k[i] = k_txhxd[row_off + i];
      s_decay[i] = expf(log_decay_txhxd[row_off + i]);
    }
    __syncthreads();

    const float beta = beta_txh[static_cast<size_t>(t) * static_cast<size_t>(n_heads) + h];
    uint16_t* sp_base = (t == 0) ? snap0 : ((t == 1) ? snap1 : ((t == 2) ? snap2 : nullptr));
    uint16_t* sp = (sp_base && t + 1 < T) ? (sp_base + s_off) : nullptr;
    for (int j = tid; j < head_dim; j += 128) {
      float v_pred = 0.0f;
      for (int i = 0; i < head_dim; ++i) {
        const size_t pos = static_cast<size_t>(i) * static_cast<size_t>(head_dim) + static_cast<size_t>(j);
        const float decayed = s_decay[i] * KdaBf16ToF32(S[pos]);
        v_pred = fmaf(s_k[i], decayed, v_pred);
      }
      const float delta = beta * (v_txhxd[row_off + j] - v_pred);
      float out_acc = 0.0f;
      for (int i = 0; i < head_dim; ++i) {
        const size_t pos = static_cast<size_t>(i) * static_cast<size_t>(head_dim) + static_cast<size_t>(j);
        const float decayed = s_decay[i] * KdaBf16ToF32(S[pos]);
        const uint16_t upd_b = KdaF32ToBf16(fmaf(s_k[i], delta, decayed));
        S[pos] = upd_b;
        if (sp) sp[pos] = upd_b;
        out_acc = fmaf(s_q[i], KdaBf16ToF32(upd_b), out_acc);
      }
      out_txhxd[row_off + j] = scale * out_acc;
    }
    __syncthreads();
  }
}

}  // namespace crucible::glm5next
