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

// Fused f_b + KdaLogDecay AND g_b in ONE launch for decode/verify (T <= 4): cuts 34 launches/token! SCRATCH=0.
// Grid: (ceil(2 * kw / 8), ceil(T / 4)), Block: 256 threads.
__global__ void __launch_bounds__(256) Glm5NextKdaFbGbLogDecayF16Kernel(
    const __half* __restrict__ fb_w_f16, const float* __restrict__ fa_txfr,
    const __half* __restrict__ gb_w_f16, const float* __restrict__ ga_txgr,
    const float* __restrict__ a_log_h, const float* __restrict__ dt_bias_hxd,
    int T, int f_rank, int g_rank, int n_heads, int head_dim, int dt_bias_per_head, float gate_lower_bound,
    float* __restrict__ out_log_decay_txkw, float* __restrict__ out_g_txkw) {
  const int kw = n_heads * head_dim;
  const int t0 = static_cast<int>(blockIdx.y) * 4;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int go = static_cast<int>(blockIdx.x) * 8 + warp;
  if (t0 >= T || go >= 2 * kw) return;

  const bool is_g = (go >= kw);
  const int o = is_g ? (go - kw) : go;
  const int rank = is_g ? g_rank : f_rank;
  const __half* row = (is_g ? gb_w_f16 : fb_w_f16) + static_cast<size_t>(o) * static_cast<size_t>(rank);
  const float* x_base = is_g ? ga_txgr : fa_txfr;
  const int nt = ((t0 + 4) <= T) ? 4 : (T - t0);
  const float* x0 = x_base + static_cast<size_t>(t0) * static_cast<size_t>(rank);
  const float* x1 = (nt > 1) ? (x0 + static_cast<size_t>(rank)) : x0;
  const float* x2 = (nt > 2) ? (x0 + 2u * static_cast<size_t>(rank)) : x0;
  const float* x3 = (nt > 3) ? (x0 + 3u * static_cast<size_t>(rank)) : x0;

  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  if ((rank & 3) == 0) {
    const int n4 = rank >> 2;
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
    for (int k = lane; k < rank; k += 32) {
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
    if (is_g) {
      out_g_txkw[static_cast<size_t>(t0) * static_cast<size_t>(kw) + static_cast<size_t>(o)] = a0;
      if (nt > 1) out_g_txkw[static_cast<size_t>(t0 + 1) * static_cast<size_t>(kw) + static_cast<size_t>(o)] = a1;
      if (nt > 2) out_g_txkw[static_cast<size_t>(t0 + 2) * static_cast<size_t>(kw) + static_cast<size_t>(o)] = a2;
      if (nt > 3) out_g_txkw[static_cast<size_t>(t0 + 3) * static_cast<size_t>(kw) + static_cast<size_t>(o)] = a3;
    } else {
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

// Chunkwise WY Wave32 BF16 WMMA KDA prefill kernel (BT=32, D=128) with hardware exp2f():
// Keeps BF16 recurrent state S[128, 128] in 32 KiB LDS across the entire T sequence (1 DRAM read + 1 write),
// uses ws_lg_txhxd for overflow-free cumulative log2-decay (exp2f(lg2[c]-lg2[s]) <= 1 always -> 1-cycle v_exp_f32!),
// and runs all 4 chunk matrix multiplies (K_dec@S, Q_dec@S, A@U, K_end^T@U) on gfx1151 native BF16 WMMA tensor cores.
// Grid: n_heads blocks, Block: 256 threads (8 waves). SCRATCH=0.
__global__ void __launch_bounds__(256) Glm5NextKdaPrefillWyWmmaBf16Kernel(
    const float* __restrict__ q_txhxd, const float* __restrict__ k_txhxd,
    const float* __restrict__ v_txhxd, const float* __restrict__ log_decay_txhxd,
    const float* __restrict__ beta_txh, int T, int n_heads, float scale,
    float* __restrict__ ws_lg_txhxd, uint16_t* __restrict__ state_bf16_hxdxd,
    float* __restrict__ out_txhxd) {
#if defined(__HIP_DEVICE_COMPILE__)
  using Bf16x16 = short __attribute__((ext_vector_type(16)));
  using F32x8 = float __attribute__((ext_vector_type(8)));

  constexpr int BT = 32;
  constexpr int D = 128;
  constexpr int kDStride = D + 8;  // 136: 16-byte aligned, eliminates 32-way LDS bank conflicts on column loads!
  constexpr float kLog2E = 1.4426950408889634f;
  const int h = static_cast<int>(blockIdx.x);
  if (h >= n_heads || T <= 0) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int row0 = lane >> 4;
  const int col16 = lane & 15;
  const size_t s_off = static_cast<size_t>(h) * static_cast<size_t>(D * D);
  uint16_t* S_glb = state_bf16_hxdxd + s_off;

  alignas(16) __shared__ uint16_t s_S[D * kDStride];     // 34.8 KiB: padded BF16 state [128, 136]
  alignas(16) __shared__ uint16_t s_mat[BT * kDStride];  //  8.7 KiB: padded BF16 K_dec/Q_dec/K_end or s_lhs/s_rhs
  alignas(16) __shared__ float s_U[BT * D];              // 16.4 KiB: FP32 W -> U, then in-place padded BF16 [32, 136]
  alignas(16) __shared__ float s_LA[BT * BT];            //  4.1 KiB: FP32 L / A [32, 32] (then in-place BF16 A)
  __shared__ float s_beta[BT];                           //  128 B
  __shared__ float s_end_dec[D];                         //  512 B (total 64,640 B <= 65,536 B!)

  for (int i = tid; i < (D * D) / 8; i += 256) {
    const int r = i >> 4;
    const int c8 = (i & 15) << 3;
    *reinterpret_cast<uint4*>(&s_S[r * kDStride + c8]) =
        *reinterpret_cast<const uint4*>(S_glb + static_cast<size_t>(r * D + c8));
  }
  __syncthreads();

  auto tok_off = [&](int t) -> size_t {
    return (static_cast<size_t>(t) * static_cast<size_t>(n_heads) + static_cast<size_t>(h)) * static_cast<size_t>(D);
  };

  for (int t0 = 0; t0 < T; t0 += BT) {
    const int C = ((t0 + BT) <= T) ? BT : (T - t0);

    // 1. Cumulative log2-decay inside chunk -> ws_lg_txhxd[t0..t0+C-1, h, d] (all <= 0, zero overflow!).
    if (tid < D) {
      float acc2 = 0.0f;
      for (int c = 0; c < C; ++c) {
        const size_t off = tok_off(t0 + c) + static_cast<size_t>(tid);
        acc2 += log_decay_txhxd[off] * kLog2E;
        ws_lg_txhxd[off] = acc2;
      }
      s_end_dec[tid] = exp2f(acc2);
    }
    if (tid < BT) {
      s_beta[tid] = (tid < C) ? beta_txh[static_cast<size_t>(t0 + tid) * static_cast<size_t>(n_heads) + h] : 0.0f;
    }
    __syncthreads();

    // 2. Stage K_dec[c, d] = k[t0+c, d] * exp2(lg2[c, d]) in padded BF16 s_mat[32, kDStride].
    for (int idx = tid; idx < BT * D; idx += 256) {
      const int c = idx >> 7;
      const int d = idx & 127;
      if (c < C) {
        const size_t off = tok_off(t0 + c) + static_cast<size_t>(d);
        s_mat[c * kDStride + d] = KdaF32ToBf16(k_txhxd[off] * exp2f(ws_lg_txhxd[off]));
      } else {
        s_mat[c * kDStride + d] = 0u;
      }
    }
    __syncthreads();

    // 3. WMMA 1: pred0[32, 128] = K_dec[32, 128] @ S[128, 128] -> s_U[c, j] = beta[c] * (v[c, j] - pred0[c, j]).
    {
      const int col = warp * 16 + col16;
#pragma nounroll
      for (int rm = 0; rm < 2; ++rm) {
        const int r_base = rm * 16;
        F32x8 acc = {};
#pragma nounroll
        for (int kb = 0; kb < D; kb += 16) {
          Bf16x16 a, b;
          uint4* ap = reinterpret_cast<uint4*>(&a);
          const uint4* sm4 = reinterpret_cast<const uint4*>(&s_mat[(r_base + col16) * kDStride + kb]);
          ap[0] = sm4[0];
          ap[1] = sm4[1];
#pragma unroll
          for (int k = 0; k < 16; ++k) b[k] = static_cast<short>(s_S[(kb + k) * kDStride + col]);
          acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, acc);
        }
#pragma unroll
        for (int z = 0; z < 8; ++z) {
          const int r = r_base + row0 + 2 * z;
          if (r < C) {
            const float vv = v_txhxd[tok_off(t0 + r) + static_cast<size_t>(col)];
            s_U[r * D + col] = s_beta[r] * (vv - acc[z]);
          } else {
            s_U[r * D + col] = 0.0f;
          }
        }
      }
    }

    // 4. Strictly lower-triangular L[32, 32] via BF16 WMMA factored 16x16 sub-blocks (ZERO extra LDS, 20x faster!):
    //    Inside each 16-tok block, midpoint shift keeps |lg2 - mid| <= 54.1 << 126 (normal BF16, zero overflow!).
    //    For the off-diagonal (16..31 x 0..15) block, anchor lg2[15] makes BOTH exponents <= 0 (always in (0, 1])!
    //    Reuses existing 8 KiB s_mat as s_lhs[32, 64] (4 KiB) + s_rhs[32, 64] (4 KiB) across 2 d0=64 halves!
    for (int idx = tid; idx < BT * BT; idx += 256) s_LA[idx] = 0.0f;
    __syncthreads();
    {
      uint16_t* s_lhs = s_mat;         // [32, 64] BF16 (4 KiB)
      uint16_t* s_rhs = s_mat + 2048;  // [32, 64] BF16 (4 KiB)
      // 3 sub-blocks: b_id=0 -> (r=0..15, c=0..15), b_id=1 -> (r=16..31, c=16..31), b_id=2 -> (r=16..31, c=0..15).
      // Warps 0..5 run all 3 sub-blocks x 2 k-halves (0..31 and 32..63) in parallel!
      const int b_id = warp >> 1;
      const int k_half = warp & 1;
      F32x8 l_acc = {};
      for (int d0 = 0; d0 < D; d0 += 64) {
        // Diagonal blocks (0..15 and 16..31): midpoint-pivoted lhs & rhs in s_lhs/s_rhs.
        for (int idx = tid; idx < BT * 64; idx += 256) {
          const int c = idx >> 6;
          const int dl = idx & 63;
          const int d = d0 + dl;
          if (c < C) {
            const int blk_s = (c < 16) ? 0 : 16;
            const int blk_e = (c < 16) ? ((C < 16) ? (C - 1) : 15) : (C - 1);
            const float mid = 0.5f * (ws_lg_txhxd[tok_off(t0 + blk_s) + d] + ws_lg_txhxd[tok_off(t0 + blk_e) + d]);
            const size_t off = tok_off(t0 + c) + d;
            const float kv = k_txhxd[off];
            const float lg = ws_lg_txhxd[off];
            s_lhs[idx] = KdaF32ToBf16(kv * exp2f(lg - mid));
            s_rhs[idx] = KdaF32ToBf16(kv * exp2f(mid - lg));
          } else {
            s_lhs[idx] = 0u;
            s_rhs[idx] = 0u;
          }
        }
        __syncthreads();
        if (b_id == 0 || (b_id == 1 && C > 16)) {
          const int rb = b_id * 16;
          for (int kb = k_half * 32; kb < k_half * 32 + 32; kb += 16) {
            Bf16x16 a, b;
            uint4* ap = reinterpret_cast<uint4*>(&a);
            uint4* bp = reinterpret_cast<uint4*>(&b);
            const uint4* la = reinterpret_cast<const uint4*>(&s_lhs[(rb + col16) * 64 + kb]);
            const uint4* rb4 = reinterpret_cast<const uint4*>(&s_rhs[(rb + col16) * 64 + kb]);
            ap[0] = la[0]; ap[1] = la[1];
            bp[0] = rb4[0]; bp[1] = rb4[1];
            l_acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, l_acc);
          }
        }
        __syncthreads();

        // Off-diagonal block (r=16..31, c=0..15): anchor at lg2[15] so BOTH exponents <= 0 (always in (0, 1])!
        if (C > 16) {
          for (int idx = tid; idx < 16 * 64; idx += 256) {
            const int r16 = idx >> 6;
            const int dl = idx & 63;
            const int d = d0 + dl;
            const float anc = ws_lg_txhxd[tok_off(t0 + 15) + d];
            const size_t off_s = tok_off(t0 + r16) + d;
            s_rhs[idx] = KdaF32ToBf16(k_txhxd[off_s] * exp2f(anc - ws_lg_txhxd[off_s]));
            if (16 + r16 < C) {
              const size_t off_c = tok_off(t0 + 16 + r16) + d;
              s_lhs[idx] = KdaF32ToBf16(k_txhxd[off_c] * exp2f(ws_lg_txhxd[off_c] - anc));
            } else {
              s_lhs[idx] = 0u;
            }
          }
          __syncthreads();
          if (b_id == 2) {
            for (int kb = k_half * 32; kb < k_half * 32 + 32; kb += 16) {
              Bf16x16 a, b;
              uint4* ap = reinterpret_cast<uint4*>(&a);
              uint4* bp = reinterpret_cast<uint4*>(&b);
              const uint4* la = reinterpret_cast<const uint4*>(&s_lhs[col16 * 64 + kb]);
              const uint4* rb4 = reinterpret_cast<const uint4*>(&s_rhs[col16 * 64 + kb]);
              ap[0] = la[0]; ap[1] = la[1];
              bp[0] = rb4[0]; bp[1] = rb4[1];
              l_acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, l_acc);
            }
          }
          __syncthreads();
        }
      }
      if (b_id < 3 && (b_id == 0 || C > 16)) {
        const int r_base = (b_id == 0) ? 0 : 16;
        const int c_base = (b_id == 1) ? 16 : 0;
        const int sc = c_base + col16;
#pragma unroll
        for (int z = 0; z < 8; ++z) {
          const int sr = r_base + row0 + 2 * z;
          if (sr < C && sc < sr) {
            atomicAdd(&s_LA[sr * BT + sc], s_beta[sr] * l_acc[z]);
          }
        }
      }
      __syncthreads();
    }

    // 5. In-place forward substitution (I + L) U = W across 128 columns in parallel, then convert U -> padded BF16 ONCE!
    if (tid < D) {
      for (int c = 1; c < C; ++c) {
        float val = s_U[c * D + tid];
        for (int s = 0; s < c; ++s) {
          val = fmaf(-s_LA[c * BT + s], s_U[s * D + tid], val);
        }
        s_U[c * D + tid] = val;
      }
    }
    __syncthreads();
    uint16_t* s_U_b = reinterpret_cast<uint16_t*>(s_U);
    {
      uint16_t ub_tmp[16];
#pragma unroll
      for (int k = 0; k < 16; ++k) ub_tmp[k] = KdaF32ToBf16(s_U[tid + k * 256]);
      __syncthreads();
#pragma unroll
      for (int k = 0; k < 16; ++k) {
        const int idx = tid + k * 256;
        s_U_b[(idx >> 7) * kDStride + (idx & 127)] = ub_tmp[k];
      }
    }
    __syncthreads();

    // 6. Causal A[32, 32] via BF16 WMMA factored 16x16 sub-blocks (reuses 8 KiB s_mat, ZERO extra LDS, 20x faster!).
    for (int idx = tid; idx < BT * BT; idx += 256) s_LA[idx] = 0.0f;
    __syncthreads();
    {
      uint16_t* s_lhs = s_mat;         // [32, 64] BF16 (4 KiB)
      uint16_t* s_rhs = s_mat + 2048;  // [32, 64] BF16 (4 KiB)
      const int b_id = warp >> 1;
      const int k_half = warp & 1;
      F32x8 a_acc = {};
      for (int d0 = 0; d0 < D; d0 += 64) {
        for (int idx = tid; idx < BT * 64; idx += 256) {
          const int c = idx >> 6;
          const int dl = idx & 63;
          const int d = d0 + dl;
          if (c < C) {
            const int blk_s = (c < 16) ? 0 : 16;
            const int blk_e = (c < 16) ? ((C < 16) ? (C - 1) : 15) : (C - 1);
            const float mid = 0.5f * (ws_lg_txhxd[tok_off(t0 + blk_s) + d] + ws_lg_txhxd[tok_off(t0 + blk_e) + d]);
            const size_t off = tok_off(t0 + c) + d;
            const float lg = ws_lg_txhxd[off];
            s_lhs[idx] = KdaF32ToBf16(q_txhxd[off] * exp2f(lg - mid));
            s_rhs[idx] = KdaF32ToBf16(k_txhxd[off] * exp2f(mid - lg));
          } else {
            s_lhs[idx] = 0u;
            s_rhs[idx] = 0u;
          }
        }
        __syncthreads();
        if (b_id == 0 || (b_id == 1 && C > 16)) {
          const int rb = b_id * 16;
          for (int kb = k_half * 32; kb < k_half * 32 + 32; kb += 16) {
            Bf16x16 a, b;
            uint4* ap = reinterpret_cast<uint4*>(&a);
            uint4* bp = reinterpret_cast<uint4*>(&b);
            const uint4* la = reinterpret_cast<const uint4*>(&s_lhs[(rb + col16) * 64 + kb]);
            const uint4* rb4 = reinterpret_cast<const uint4*>(&s_rhs[(rb + col16) * 64 + kb]);
            ap[0] = la[0]; ap[1] = la[1];
            bp[0] = rb4[0]; bp[1] = rb4[1];
            a_acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, a_acc);
          }
        }
        __syncthreads();

        if (C > 16) {
          for (int idx = tid; idx < 16 * 64; idx += 256) {
            const int r16 = idx >> 6;
            const int dl = idx & 63;
            const int d = d0 + dl;
            const float anc = ws_lg_txhxd[tok_off(t0 + 15) + d];
            const size_t off_s = tok_off(t0 + r16) + d;
            s_rhs[idx] = KdaF32ToBf16(k_txhxd[off_s] * exp2f(anc - ws_lg_txhxd[off_s]));
            if (16 + r16 < C) {
              const size_t off_c = tok_off(t0 + 16 + r16) + d;
              s_lhs[idx] = KdaF32ToBf16(q_txhxd[off_c] * exp2f(ws_lg_txhxd[off_c] - anc));
            } else {
              s_lhs[idx] = 0u;
            }
          }
          __syncthreads();
          if (b_id == 2) {
            for (int kb = k_half * 32; kb < k_half * 32 + 32; kb += 16) {
              Bf16x16 a, b;
              uint4* ap = reinterpret_cast<uint4*>(&a);
              uint4* bp = reinterpret_cast<uint4*>(&b);
              const uint4* la = reinterpret_cast<const uint4*>(&s_lhs[col16 * 64 + kb]);
              const uint4* rb4 = reinterpret_cast<const uint4*>(&s_rhs[col16 * 64 + kb]);
              ap[0] = la[0]; ap[1] = la[1];
              bp[0] = rb4[0]; bp[1] = rb4[1];
              a_acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, a_acc);
            }
          }
          __syncthreads();
        }
      }
      if (b_id < 3 && (b_id == 0 || C > 16)) {
        const int r_base = (b_id == 0) ? 0 : 16;
        const int c_base = (b_id == 1) ? 16 : 0;
        const int sc = c_base + col16;
#pragma unroll
        for (int z = 0; z < 8; ++z) {
          const int sr = r_base + row0 + 2 * z;
          if (sr < C && sc <= sr) {
            atomicAdd(&s_LA[sr * BT + sc], a_acc[z]);
          }
        }
      }
      __syncthreads();
    }

    // Pre-convert s_LA[32, 32] -> in-place BF16 ONCE so Step 7 uses uint4 LDS loads with zero inner conversions!
    uint16_t* s_A_b = reinterpret_cast<uint16_t*>(s_LA);
    {
      uint16_t ab_tmp[4];
#pragma unroll
      for (int k = 0; k < 4; ++k) ab_tmp[k] = KdaF32ToBf16(s_LA[tid + k * 256]);
      __syncthreads();
#pragma unroll
      for (int k = 0; k < 4; ++k) s_A_b[tid + k * 256] = ab_tmp[k];
    }

    for (int idx = tid; idx < BT * D; idx += 256) {
      const int c = idx >> 7;
      const int d = idx & 127;
      if (c < C) {
        const size_t off = tok_off(t0 + c) + static_cast<size_t>(d);
        s_mat[c * kDStride + d] = KdaF32ToBf16(q_txhxd[off] * exp2f(ws_lg_txhxd[off]));
      } else {
        s_mat[c * kDStride + d] = 0u;
      }
    }
    __syncthreads();

    // 7. WMMA 2 + 3: out[32, 128] = scale * (Q_dec[32, 128] @ S[128, 128] + A[32, 32] @ U[32, 128]).
    {
      const int col = warp * 16 + col16;
#pragma nounroll
      for (int rm = 0; rm < 2; ++rm) {
        const int r_base = rm * 16;
        F32x8 acc = {};
#pragma nounroll
        for (int kb = 0; kb < D; kb += 16) {
          Bf16x16 a, b;
          uint4* ap = reinterpret_cast<uint4*>(&a);
          const uint4* sm4 = reinterpret_cast<const uint4*>(&s_mat[(r_base + col16) * kDStride + kb]);
          ap[0] = sm4[0];
          ap[1] = sm4[1];
#pragma unroll
          for (int k = 0; k < 16; ++k) b[k] = static_cast<short>(s_S[(kb + k) * kDStride + col]);
          acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, acc);
        }
#pragma nounroll
        for (int sb = 0; sb < BT; sb += 16) {
          Bf16x16 a, b;
          uint4* ap = reinterpret_cast<uint4*>(&a);
          const uint4* sa4 = reinterpret_cast<const uint4*>(&s_A_b[(r_base + col16) * BT + sb]);
          ap[0] = sa4[0];
          ap[1] = sa4[1];
#pragma unroll
          for (int k = 0; k < 16; ++k) b[k] = static_cast<short>(s_U_b[(sb + k) * kDStride + col]);
          acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, acc);
        }
#pragma unroll
        for (int z = 0; z < 8; ++z) {
          const int r = r_base + row0 + 2 * z;
          if (r < C) out_txhxd[tok_off(t0 + r) + static_cast<size_t>(col)] = scale * acc[z];
        }
      }
    }
    __syncthreads();

    // 8. Stage K_end[32, 128] in padded s_mat and update S[128, 128] <- diag(exp2(lg2[C-1])) * S + K_end^T @ U via BF16 WMMA!
    const size_t end_off = tok_off(t0 + C - 1);
    for (int idx = tid; idx < BT * D; idx += 256) {
      const int c = idx >> 7;
      const int d = idx & 127;
      if (c < C) {
        const size_t off = tok_off(t0 + c) + static_cast<size_t>(d);
        s_mat[c * kDStride + d] = KdaF32ToBf16(k_txhxd[off] * exp2f(ws_lg_txhxd[end_off + d] - ws_lg_txhxd[off]));
      } else {
        s_mat[c * kDStride + d] = 0u;
      }
    }
    __syncthreads();

    {
      const int m0 = warp * 16;
      const int row_i = m0 + col16;
#pragma nounroll
      for (int n0 = 0; n0 < D; n0 += 16) {
        const int col_j = n0 + col16;
        F32x8 acc = {};
#pragma nounroll
        for (int sb = 0; sb < BT; sb += 16) {
          Bf16x16 a, b;
#pragma unroll
          for (int k = 0; k < 16; ++k) {
            a[k] = static_cast<short>(s_mat[(sb + k) * kDStride + row_i]);
            b[k] = static_cast<short>(s_U_b[(sb + k) * kDStride + col_j]);
          }
          acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, acc);
        }
#pragma unroll
        for (int z = 0; z < 8; ++z) {
          const int ri = m0 + row0 + 2 * z;
          const int pos = ri * kDStride + col_j;
          s_S[pos] = KdaF32ToBf16(fmaf(s_end_dec[ri], KdaBf16ToF32(s_S[pos]), acc[z]));
        }
      }
    }
    __syncthreads();
  }

  for (int i = tid; i < (D * D) / 8; i += 256) {
    const int r = i >> 4;
    const int c8 = (i & 15) << 3;
    *reinterpret_cast<uint4*>(S_glb + static_cast<size_t>(r * D + c8)) =
        *reinterpret_cast<const uint4*>(&s_S[r * kDStride + c8]);
  }
#endif
}

__device__ __forceinline__ void Glm5NextKdaDecodeGateNormBf16Body(
    const float* __restrict__ q_txhxd, const float* __restrict__ k_txhxd,
    const float* __restrict__ v_txhxd, const float* __restrict__ log_decay_txhxd,
    const float* __restrict__ beta_txh, const float* __restrict__ g_txhxd,
    const float* __restrict__ o_norm, int T, int n_heads, int head_dim, int o_norm_per_head,
    float scale, float rms_eps, uint16_t* __restrict__ state_bf16_hxdxd, float* __restrict__ out_txhxd,
    uint16_t* __restrict__ snap0, uint16_t* __restrict__ snap1, uint16_t* __restrict__ snap2) {
  const int h = static_cast<int>(blockIdx.x);
  if (h >= n_heads || head_dim <= 0 || head_dim > 128 || T <= 0) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const size_t s_off = static_cast<size_t>(h) * static_cast<size_t>(head_dim) * static_cast<size_t>(head_dim);
  uint16_t* S = state_bf16_hxdxd + s_off;

  __shared__ float s_q[128];
  __shared__ float s_k[128];
  __shared__ float s_decay[128];
  __shared__ float s_red[4];
  alignas(16) __shared__ uint16_t s_S[128 * 128];

  if (head_dim == 128) {
    const uint4* s4 = reinterpret_cast<const uint4*>(S);
    uint4* d4 = reinterpret_cast<uint4*>(s_S);
    for (int i = tid; i < 2048; i += 128) d4[i] = s4[i];
    __syncthreads();
  } else if (tid < head_dim) {
    for (int i = 0; i < head_dim; ++i) s_S[i * head_dim + tid] = S[i * head_dim + tid];
  }
  const float w_onorm =
      (tid < head_dim)
          ? (o_norm ? (o_norm_per_head ? o_norm[tid] : o_norm[static_cast<size_t>(h) * head_dim + tid]) : 1.0f)
          : 1.0f;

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
    float out_v = 0.0f;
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
        if (sp && head_dim != 128) sp[pos] = upd_b;
        out_acc = fmaf(s_q[i], KdaBf16ToF32(upd_b), out_acc);
      }
      out_v = scale * out_acc;
    }

    float sq = (tid < head_dim) ? (out_v * out_v) : 0.0f;
    for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor(sq, o, 32);
    if (lane == 0) s_red[warp] = sq;
    __syncthreads();
    if (tid == 0) {
      const float tot = s_red[0] + s_red[1] + s_red[2] + s_red[3];
      s_red[0] = rsqrtf(tot / static_cast<float>(head_dim) + rms_eps);
    }
    __syncthreads();
    if (tid < head_dim) {
      const float sig = 1.0f / (1.0f + expf(-g_txhxd[row_off + tid]));
      out_txhxd[row_off + tid] = (out_v * s_red[0] * w_onorm) * sig;
    }
    if (sp && head_dim == 128) {
      uint4* sp4 = reinterpret_cast<uint4*>(sp);
      const uint4* s4 = reinterpret_cast<const uint4*>(s_S);
      for (int i = tid; i < 2048; i += 128) sp4[i] = s4[i];
    }
    __syncthreads();
  }

  if (head_dim == 128) {
    uint4* d4 = reinterpret_cast<uint4*>(S);
    const uint4* s4 = reinterpret_cast<const uint4*>(s_S);
    for (int i = tid; i < 2048; i += 128) d4[i] = s4[i];
  } else if (tid < head_dim) {
    for (int i = 0; i < head_dim; ++i) S[i * head_dim + tid] = s_S[i * head_dim + tid];
  }
}

// Single-pass LDS-resident BF16 KDA recurrence + fused o_norm RMSNorm + sigmoid(g) gating for decode/verify
// (T >= 1, head_dim <= 128). Reads S[128, 128] ONCE from DRAM into 32 KiB LDS (instead of 2x DRAM reads on T=1 ->
// saves 68 MB/token!), uses identical arithmetic for T=1 and T=2..4 (100% bit-exact AR == MTP1 == MTP3!), supports
// snap0/snap1/snap2 zero-replay verify snapshots, and eliminates 34 Glm5NextKdaGateNormKernel launches/token!
// Grid: n_heads blocks, Block: 128 threads. SCRATCH=0.
__global__ void __launch_bounds__(128) Glm5NextKdaDecodeGateNormBf16Kernel(
    const float* __restrict__ q_txhxd, const float* __restrict__ k_txhxd,
    const float* __restrict__ v_txhxd, const float* __restrict__ log_decay_txhxd,
    const float* __restrict__ beta_txh, const float* __restrict__ g_txhxd,
    const float* __restrict__ o_norm, int T, int n_heads, int head_dim, int o_norm_per_head,
    float scale, float rms_eps, uint16_t* __restrict__ state_bf16_hxdxd, float* __restrict__ out_txhxd,
    uint16_t* __restrict__ snap0 = nullptr, uint16_t* __restrict__ snap1 = nullptr,
    uint16_t* __restrict__ snap2 = nullptr) {
  Glm5NextKdaDecodeGateNormBf16Body(q_txhxd, k_txhxd, v_txhxd, log_decay_txhxd, beta_txh, g_txhxd, o_norm, T, n_heads,
                                    head_dim, o_norm_per_head, scale, rms_eps, state_bf16_hxdxd, out_txhxd, snap0,
                                    snap1, snap2);
}

constexpr int kGlm5NextKdaMaxBatchSlots = 8;
struct Glm5NextKdaBatchSlotArgs {
  uint16_t* state_bf16[kGlm5NextKdaMaxBatchSlots];
  uint16_t* snap0[kGlm5NextKdaMaxBatchSlots];
  uint16_t* snap1[kGlm5NextKdaMaxBatchSlots];
  uint16_t* snap2[kGlm5NextKdaMaxBatchSlots];
  int off[kGlm5NextKdaMaxBatchSlots];
  int tc[kGlm5NextKdaMaxBatchSlots];
};

// Multi-slot 1-launch KDA recurrence + GateNorm across B concurrent slots (grid=(nh, B), 100% bit-exact vs 1-slot!).
// Overlaps DRAM fetches across all B slots and eliminates 34*(B-1) launches per concurrent verify step! SCRATCH=0.
__global__ void __launch_bounds__(128) Glm5NextKdaDecodeGateNormBatchBf16Kernel(
    const float* __restrict__ q_txhxd, const float* __restrict__ k_txhxd,
    const float* __restrict__ v_txhxd, const float* __restrict__ log_decay_txhxd,
    const float* __restrict__ beta_txh, const float* __restrict__ g_txhxd,
    const float* __restrict__ o_norm, Glm5NextKdaBatchSlotArgs args, int B, int n_heads, int head_dim,
    int o_norm_per_head, float scale, float rms_eps, float* __restrict__ out_txhxd) {
  const int b = static_cast<int>(blockIdx.y);
  if (b >= B || b >= kGlm5NextKdaMaxBatchSlots) return;
  const int off = args.off[b];
  const int tc = args.tc[b];
  const size_t kw = static_cast<size_t>(n_heads) * static_cast<size_t>(head_dim);
  Glm5NextKdaDecodeGateNormBf16Body(
      q_txhxd + static_cast<size_t>(off) * kw, k_txhxd + static_cast<size_t>(off) * kw,
      v_txhxd + static_cast<size_t>(off) * kw, log_decay_txhxd + static_cast<size_t>(off) * kw,
      beta_txh + static_cast<size_t>(off) * static_cast<size_t>(n_heads), g_txhxd + static_cast<size_t>(off) * kw,
      o_norm, tc, n_heads, head_dim, o_norm_per_head, scale, rms_eps, args.state_bf16[b],
      out_txhxd + static_cast<size_t>(off) * kw, args.snap0[b], args.snap1[b], args.snap2[b]);
}

}  // namespace crucible::glm5next
