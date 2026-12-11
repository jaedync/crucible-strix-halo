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

// Parallel 4-token-tiled fused ShortConv4 + SiLU + per-head Q/K L2-norm + sigmoid(beta) for KDA prefill (T >= 16)!
// Keeps a 4-element sliding register window across 4 consecutive tokens per block (7 reads vs 16 = 2.3x fewer qkv_in
// reads, 4x fewer conv_weight loads, ZERO kda_qkv_conv intermediate DRAM trip!).
// Grid: (nh, ceil(T / 4)), Block: 128 threads. SCRATCH=0.
__global__ void __launch_bounds__(128) Glm5NextKdaShortConv4L2NormBetaPrefillKernel(
    const float* __restrict__ qkv_in_tx3kw, const float* __restrict__ conv_weight_3kwx4,
    const float* __restrict__ conv_state_3x3kw, const float* __restrict__ beta_raw_txh,
    int T, int n_heads, int head_dim, float eps,
    float* __restrict__ out_q_txhxd, float* __restrict__ out_k_txhxd,
    float* __restrict__ out_v_txhxd, float* __restrict__ out_beta_txh) {
  const int h = static_cast<int>(blockIdx.x);
  const int t0 = static_cast<int>(blockIdx.y) * 4;
  if (h >= n_heads || t0 >= T || head_dim <= 0) return;

  const int nt = ((t0 + 4) <= T) ? 4 : (T - t0);
  const size_t kw = static_cast<size_t>(n_heads) * static_cast<size_t>(head_dim);
  const size_t c3 = 3u * kw;
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const size_t h_off = static_cast<size_t>(h) * static_cast<size_t>(head_dim);

  __shared__ float s_rq[4];
  __shared__ float s_rk[4];

  if (head_dim <= 128) {
    const bool live = (tid < head_dim);
    const size_t cq = h_off + static_cast<size_t>(tid);
    const size_t ck = kw + cq;
    const size_t cv = 2u * kw + cq;
    float4 wq = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 wk = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 wv = make_float4(0.f, 0.f, 0.f, 0.f);
    float q0 = 0.f, q1 = 0.f, q2 = 0.f;
    float k0 = 0.f, k1 = 0.f, k2 = 0.f;
    float v0 = 0.f, v1 = 0.f, v2 = 0.f;
    if (live) {
      wq = *reinterpret_cast<const float4*>(conv_weight_3kwx4 + cq * 4u);
      wk = *reinterpret_cast<const float4*>(conv_weight_3kwx4 + ck * 4u);
      wv = *reinterpret_cast<const float4*>(conv_weight_3kwx4 + cv * 4u);
      auto load_hist = [&](int dt, size_t ch) -> float {
        const int idx = t0 + dt;
        return (idx >= 0) ? qkv_in_tx3kw[static_cast<size_t>(idx) * c3 + ch]
                          : conv_state_3x3kw[static_cast<size_t>(3 + idx) * c3 + ch];
      };
      q0 = load_hist(-3, cq); q1 = load_hist(-2, cq); q2 = load_hist(-1, cq);
      k0 = load_hist(-3, ck); k1 = load_hist(-2, ck); k2 = load_hist(-1, ck);
      v0 = load_hist(-3, cv); v1 = load_hist(-2, cv); v2 = load_hist(-1, cv);
    }
    for (int step = 0; step < nt; ++step) {
      const int t = t0 + step;
      float yq = 0.f, yk = 0.f, yv = 0.f;
      if (live) {
        const size_t row = static_cast<size_t>(t) * c3;
        const float q3 = qkv_in_tx3kw[row + cq];
        const float k3 = qkv_in_tx3kw[row + ck];
        const float v3 = qkv_in_tx3kw[row + cv];
        yq = KdaSiluF(fmaf(wq.w, q3, fmaf(wq.z, q2, fmaf(wq.y, q1, wq.x * q0))));
        yk = KdaSiluF(fmaf(wk.w, k3, fmaf(wk.z, k2, fmaf(wk.y, k1, wk.x * k0))));
        yv = KdaSiluF(fmaf(wv.w, v3, fmaf(wv.z, v2, fmaf(wv.y, v1, wv.x * v0))));
        q0 = q1; q1 = q2; q2 = q3;
        k0 = k1; k1 = k2; k2 = k3;
        v0 = v1; v1 = v2; v2 = v3;
      }
      float aq = yq * yq;
      float ak = yk * yk;
      for (int off = 16; off > 0; off >>= 1) {
        aq += __shfl_xor(aq, off, 32);
        ak += __shfl_xor(ak, off, 32);
      }
      if (lane == 0) {
        s_rq[warp] = aq;
        s_rk[warp] = ak;
      }
      __syncthreads();
      if (tid == 0) {
        s_rq[0] = rsqrtf(s_rq[0] + s_rq[1] + s_rq[2] + s_rq[3] + eps);
        s_rk[0] = rsqrtf(s_rk[0] + s_rk[1] + s_rk[2] + s_rk[3] + eps);
        const size_t bh = static_cast<size_t>(t) * static_cast<size_t>(n_heads) + static_cast<size_t>(h);
        out_beta_txh[bh] = 1.0f / (1.0f + expf(-beta_raw_txh[bh]));
      }
      __syncthreads();
      if (live) {
        const size_t dst_base = (static_cast<size_t>(t) * static_cast<size_t>(n_heads) + static_cast<size_t>(h)) *
                                static_cast<size_t>(head_dim);
        out_q_txhxd[dst_base + tid] = yq * s_rq[0];
        out_k_txhxd[dst_base + tid] = yk * s_rk[0];
        out_v_txhxd[dst_base + tid] = yv;
      }
      if (step + 1 < nt) __syncthreads();
    }
    return;
  }

  for (int step = 0; step < nt; ++step) {
    const int t = t0 + step;
    const size_t dst_base = (static_cast<size_t>(t) * static_cast<size_t>(n_heads) + static_cast<size_t>(h)) *
                            static_cast<size_t>(head_dim);
    auto conv4_silu = [&](size_t ch) -> float {
      const float4 w = *reinterpret_cast<const float4*>(conv_weight_3kwx4 + ch * 4u);
      const float x0 = (t >= 3) ? qkv_in_tx3kw[static_cast<size_t>(t - 3) * c3 + ch]
                                : conv_state_3x3kw[static_cast<size_t>(t) * c3 + ch];
      const float x1 = (t >= 2) ? qkv_in_tx3kw[static_cast<size_t>(t - 2) * c3 + ch]
                                : conv_state_3x3kw[static_cast<size_t>(t + 1) * c3 + ch];
      const float x2 = (t >= 1) ? qkv_in_tx3kw[static_cast<size_t>(t - 1) * c3 + ch]
                                : conv_state_3x3kw[static_cast<size_t>(t + 2) * c3 + ch];
      const float x3 = qkv_in_tx3kw[static_cast<size_t>(t) * c3 + ch];
      return KdaSiluF(fmaf(w.w, x3, fmaf(w.z, x2, fmaf(w.y, x1, w.x * x0))));
    };
    float aq = 0.0f, ak = 0.0f;
    for (int d = tid; d < head_dim; d += 128) {
      const size_t cq = h_off + static_cast<size_t>(d);
      const float yq = conv4_silu(cq);
      const float yk = conv4_silu(kw + cq);
      const float yv = conv4_silu(2u * kw + cq);
      out_q_txhxd[dst_base + d] = yq;
      out_k_txhxd[dst_base + d] = yk;
      out_v_txhxd[dst_base + d] = yv;
      aq = fmaf(yq, yq, aq);
      ak = fmaf(yk, yk, ak);
    }
    for (int off = 16; off > 0; off >>= 1) {
      aq += __shfl_xor(aq, off, 32);
      ak += __shfl_xor(ak, off, 32);
    }
    if (lane == 0) {
      s_rq[warp] = aq;
      s_rk[warp] = ak;
    }
    __syncthreads();
    if (tid == 0) {
      s_rq[0] = rsqrtf(s_rq[0] + s_rq[1] + s_rq[2] + s_rq[3] + eps);
      s_rk[0] = rsqrtf(s_rk[0] + s_rk[1] + s_rk[2] + s_rk[3] + eps);
      const size_t bh = static_cast<size_t>(t) * static_cast<size_t>(n_heads) + static_cast<size_t>(h);
      out_beta_txh[bh] = 1.0f / (1.0f + expf(-beta_raw_txh[bh]));
    }
    __syncthreads();
    const float iq = s_rq[0];
    const float ik = s_rk[0];
    for (int d = tid; d < head_dim; d += 128) {
      out_q_txhxd[dst_base + d] *= iq;
      out_k_txhxd[dst_base + d] *= ik;
    }
    if (step + 1 < nt) __syncthreads();
  }
}

// BF16-output variant of Glm5NextKdaShortConv4L2NormBetaPrefillKernel (halves kda_qkv_conv write+read DRAM!).
// Off under CRUCIBLE_EXACT=1. Grid: (nh, ceil(T / 4)), Block: 128 threads. SCRATCH=0.
__global__ void __launch_bounds__(128) Glm5NextKdaShortConv4L2NormBetaPrefillBf16Kernel(
    const float* __restrict__ qkv_in_tx3kw, const float* __restrict__ conv_weight_3kwx4,
    const float* __restrict__ conv_state_3x3kw, const float* __restrict__ beta_raw_txh,
    int T, int n_heads, int head_dim, float eps,
    uint16_t* __restrict__ out_q_bf16_txhxd, uint16_t* __restrict__ out_k_bf16_txhxd,
    uint16_t* __restrict__ out_v_bf16_txhxd, float* __restrict__ out_beta_txh) {
  const int h = static_cast<int>(blockIdx.x);
  const int t0 = static_cast<int>(blockIdx.y) * 4;
  if (h >= n_heads || t0 >= T || head_dim <= 0 || head_dim > 128) return;

  const int nt = ((t0 + 4) <= T) ? 4 : (T - t0);
  const size_t kw = static_cast<size_t>(n_heads) * static_cast<size_t>(head_dim);
  const size_t c3 = 3u * kw;
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const size_t h_off = static_cast<size_t>(h) * static_cast<size_t>(head_dim);

  __shared__ float s_rq[4];
  __shared__ float s_rk[4];

  const bool live = (tid < head_dim);
  const size_t cq = h_off + static_cast<size_t>(tid);
  const size_t ck = kw + cq;
  const size_t cv = 2u * kw + cq;
  float4 wq = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 wk = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 wv = make_float4(0.f, 0.f, 0.f, 0.f);
  float q0 = 0.f, q1 = 0.f, q2 = 0.f;
  float k0 = 0.f, k1 = 0.f, k2 = 0.f;
  float v0 = 0.f, v1 = 0.f, v2 = 0.f;
  if (live) {
    wq = *reinterpret_cast<const float4*>(conv_weight_3kwx4 + cq * 4u);
    wk = *reinterpret_cast<const float4*>(conv_weight_3kwx4 + ck * 4u);
    wv = *reinterpret_cast<const float4*>(conv_weight_3kwx4 + cv * 4u);
    auto load_hist = [&](int dt, size_t ch) -> float {
      const int idx = t0 + dt;
      return (idx >= 0) ? qkv_in_tx3kw[static_cast<size_t>(idx) * c3 + ch]
                        : conv_state_3x3kw[static_cast<size_t>(3 + idx) * c3 + ch];
    };
    q0 = load_hist(-3, cq); q1 = load_hist(-2, cq); q2 = load_hist(-1, cq);
    k0 = load_hist(-3, ck); k1 = load_hist(-2, ck); k2 = load_hist(-1, ck);
    v0 = load_hist(-3, cv); v1 = load_hist(-2, cv); v2 = load_hist(-1, cv);
  }
  for (int step = 0; step < nt; ++step) {
    const int t = t0 + step;
    float yq = 0.f, yk = 0.f, yv = 0.f;
    if (live) {
      const size_t row = static_cast<size_t>(t) * c3;
      const float q3 = qkv_in_tx3kw[row + cq];
      const float k3 = qkv_in_tx3kw[row + ck];
      const float v3 = qkv_in_tx3kw[row + cv];
      yq = KdaSiluF(fmaf(wq.w, q3, fmaf(wq.z, q2, fmaf(wq.y, q1, wq.x * q0))));
      yk = KdaSiluF(fmaf(wk.w, k3, fmaf(wk.z, k2, fmaf(wk.y, k1, wk.x * k0))));
      yv = KdaSiluF(fmaf(wv.w, v3, fmaf(wv.z, v2, fmaf(wv.y, v1, wv.x * v0))));
      q0 = q1; q1 = q2; q2 = q3;
      k0 = k1; k1 = k2; k2 = k3;
      v0 = v1; v1 = v2; v2 = v3;
    }
    float aq = yq * yq;
    float ak = yk * yk;
    for (int off = 16; off > 0; off >>= 1) {
      aq += __shfl_xor(aq, off, 32);
      ak += __shfl_xor(ak, off, 32);
    }
    if (lane == 0) {
      s_rq[warp] = aq;
      s_rk[warp] = ak;
    }
    __syncthreads();
    if (tid == 0) {
      s_rq[0] = rsqrtf(s_rq[0] + s_rq[1] + s_rq[2] + s_rq[3] + eps);
      s_rk[0] = rsqrtf(s_rk[0] + s_rk[1] + s_rk[2] + s_rk[3] + eps);
      const size_t bh = static_cast<size_t>(t) * static_cast<size_t>(n_heads) + static_cast<size_t>(h);
      out_beta_txh[bh] = 1.0f / (1.0f + expf(-beta_raw_txh[bh]));
    }
    __syncthreads();
    if (live) {
      const size_t dst_base = (static_cast<size_t>(t) * static_cast<size_t>(n_heads) + static_cast<size_t>(h)) *
                              static_cast<size_t>(head_dim);
      out_q_bf16_txhxd[dst_base + tid] = KdaF32ToBf16(yq * s_rq[0]);
      out_k_bf16_txhxd[dst_base + tid] = KdaF32ToBf16(yk * s_rk[0]);
      out_v_bf16_txhxd[dst_base + tid] = KdaF32ToBf16(yv);
    }
    if (step + 1 < nt) __syncthreads();
  }
}

// Updates conv_state[3, channels] with the final 3 tokens after parallel ShortConv4 prefill. SCRATCH=0.
// Grid: ceil(channels / 256), Block: 256.
__global__ void __launch_bounds__(256) Glm5NextKdaShortConv4SaveStateKernel(
    const float* __restrict__ qkv_in_txc, int T, int channels, float* __restrict__ conv_state_3xc) {
  const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (c >= channels || T <= 0) return;
  const size_t cs = static_cast<size_t>(channels);
  if (T >= 3) {
    conv_state_3xc[c] = qkv_in_txc[static_cast<size_t>(T - 3) * cs + c];
    conv_state_3xc[cs + c] = qkv_in_txc[static_cast<size_t>(T - 2) * cs + c];
    conv_state_3xc[2u * cs + c] = qkv_in_txc[static_cast<size_t>(T - 1) * cs + c];
  } else if (T == 2) {
    conv_state_3xc[c] = conv_state_3xc[2u * cs + c];
    conv_state_3xc[cs + c] = qkv_in_txc[c];
    conv_state_3xc[2u * cs + c] = qkv_in_txc[cs + c];
  } else {
    conv_state_3xc[c] = conv_state_3xc[cs + c];
    conv_state_3xc[cs + c] = conv_state_3xc[2u * cs + c];
    conv_state_3xc[2u * cs + c] = qkv_in_txc[c];
  }
}

// Fused 1-pass Wave32 FP16 WMMA KDA b_proj + f_a + g_a prefill kernel (reads d_in_txh ONCE instead of 3x!).
// Bit-exact with calling Glm5NextLinearF16WmmaKernel separately for b_proj, f_a, g_a (identical FP16 x + K-order!).
// Supports total_o = nh + f_rank + g_rank <= 384, (H % 16) == 0. Grid: ceil(T / 32), Block: 256 (5 KiB LDS). SCRATCH=0.
__global__ void __launch_bounds__(256) Glm5NextKdaFgaBProjWmmaF16Kernel(
    const __half* __restrict__ b_w_f16, const __half* __restrict__ fa_w_f16, const __half* __restrict__ ga_w_f16,
    const float* __restrict__ x_txh, int T, int H, int nh, int f_rank, int g_rank,
    float* __restrict__ out_beta, float* __restrict__ out_fa, float* __restrict__ out_ga) {
#if defined(__HIP_DEVICE_COMPILE__)
  using F16x16 = _Float16 __attribute__((ext_vector_type(16)));
  using F32x8 = float __attribute__((ext_vector_type(8)));

  const int t0 = static_cast<int>(blockIdx.x) * 32;
  const int total_o = nh + f_rank + g_rank;
  if (t0 >= T || H <= 0 || (H & 15) != 0 || total_o <= 0 || total_o > 384) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int row0 = lane >> 4;
  const int col16 = lane & 15;

  alignas(16) __shared__ _Float16 s_x[32 * 16];   // 1 KiB
  alignas(16) __shared__ _Float16 s_w[128 * 16];  // 4 KiB (total 5 KiB LDS -> full occupancy!)

  F32x8 acc[3][2] = {};
  const int r_x = tid >> 2;
  const int k4_x = (tid & 3) << 2;
  const int c_w = tid >> 1;
  const int k8_w = (tid & 1) << 3;

#pragma nounroll
  for (int kb = 0; kb < H; kb += 16) {
    if (tid < 128) {
      const int tg = t0 + r_x;
      if (tg < T) {
        const float4 xv = *reinterpret_cast<const float4*>(x_txh + static_cast<size_t>(tg) * static_cast<size_t>(H) + kb + k4_x);
        const __half2 h01 = __floats2half2_rn(xv.x, xv.y);
        const __half2 h23 = __floats2half2_rn(xv.z, xv.w);
        *reinterpret_cast<uint2*>(&s_x[r_x * 16 + k4_x]) = make_uint2(*reinterpret_cast<const uint32_t*>(&h01),
                                                                      *reinterpret_cast<const uint32_t*>(&h23));
      } else {
        *reinterpret_cast<uint2*>(&s_x[r_x * 16 + k4_x]) = make_uint2(0u, 0u);
      }
    }
    __syncthreads();
    F16x16 a0, a1;
    {
      uint4* ap0 = reinterpret_cast<uint4*>(&a0);
      uint4* ap1 = reinterpret_cast<uint4*>(&a1);
      const uint4* sx0 = reinterpret_cast<const uint4*>(&s_x[col16 * 16]);
      const uint4* sx1 = reinterpret_cast<const uint4*>(&s_x[(16 + col16) * 16]);
      ap0[0] = sx0[0]; ap0[1] = sx0[1];
      ap1[0] = sx1[0]; ap1[1] = sx1[1];
    }

#pragma unroll
    for (int ch = 0; ch < 3; ++ch) {
      if (ch * 128 < total_o) {
        const int og = ch * 128 + c_w;
        if (og < total_o) {
          const __half* wp = nullptr;
          int local_o = 0;
          if (og < nh) {
            wp = b_w_f16;
            local_o = og;
          } else if (og < nh + f_rank) {
            wp = fa_w_f16;
            local_o = og - nh;
          } else {
            wp = ga_w_f16;
            local_o = og - nh - f_rank;
          }
          *reinterpret_cast<uint4*>(&s_w[c_w * 16 + k8_w]) =
              *reinterpret_cast<const uint4*>(wp + static_cast<size_t>(local_o) * static_cast<size_t>(H) + kb + k8_w);
        } else {
          *reinterpret_cast<uint4*>(&s_w[c_w * 16 + k8_w]) = make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();
        F16x16 b;
        const int wc = warp * 16 + col16;
        uint4* bp = reinterpret_cast<uint4*>(&b);
        const uint4* sw4 = reinterpret_cast<const uint4*>(&s_w[wc * 16]);
        bp[0] = sw4[0]; bp[1] = sw4[1];
        acc[ch][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b, acc[ch][0]);
        acc[ch][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b, acc[ch][1]);
        __syncthreads();
      }
    }
  }

#pragma unroll
  for (int ch = 0; ch < 3; ++ch) {
    const int og = ch * 128 + warp * 16 + col16;
    if (og < total_o) {
      float* dst = nullptr;
      int stride = 0;
      int local_o = 0;
      if (og < nh) {
        dst = out_beta; stride = nh; local_o = og;
      } else if (og < nh + f_rank) {
        dst = out_fa; stride = f_rank; local_o = og - nh;
      } else {
        dst = out_ga; stride = g_rank; local_o = og - nh - f_rank;
      }
#pragma unroll
      for (int rm = 0; rm < 2; ++rm) {
#pragma unroll
        for (int z = 0; z < 8; ++z) {
          const int tg = t0 + rm * 16 + row0 + 2 * z;
          if (tg < T) dst[static_cast<size_t>(tg) * static_cast<size_t>(stride) + static_cast<size_t>(local_o)] = acc[ch][rm][z];
        }
      }
    }
  }
#endif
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

// 16-token-tiled bit-exact KDA FbGb + LogDecay (reads f_b/g_b ONCE for T=5..16, identical float4 FMA order to 4-tok!).
// Grid: (ceil(2 * kw / 8), ceil(T / 16)), Block: 256 threads. SCRATCH=0.
__global__ void __launch_bounds__(256) Glm5NextKdaFbGbLogDecayF16Batch16Kernel(
    const __half* __restrict__ fb_w_f16, const float* __restrict__ fa_txfr,
    const __half* __restrict__ gb_w_f16, const float* __restrict__ ga_txgr,
    const float* __restrict__ a_log_h, const float* __restrict__ dt_bias_hxd,
    int T, int f_rank, int g_rank, int n_heads, int head_dim, int dt_bias_per_head, float gate_lower_bound,
    float* __restrict__ out_log_decay_txkw, float* __restrict__ out_g_txkw) {
  const int kw = n_heads * head_dim;
  const int t0 = static_cast<int>(blockIdx.y) * 16;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int go = static_cast<int>(blockIdx.x) * 8 + warp;
  if (t0 >= T || go >= 2 * kw) return;

  const bool is_g = (go >= kw);
  const int o = is_g ? (go - kw) : go;
  const int rank = is_g ? g_rank : f_rank;
  const __half* row = (is_g ? gb_w_f16 : fb_w_f16) + static_cast<size_t>(o) * static_cast<size_t>(rank);
  const float* x_base = is_g ? ga_txgr : fa_txfr;
  const int nt = ((t0 + 16) <= T) ? 16 : (T - t0);

  float acc[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) acc[i] = 0.0f;

  if ((rank & 3) == 0) {
    const int n4 = rank >> 2;
    const uint2* r4 = reinterpret_cast<const uint2*>(row);
    for (int k = lane; k < n4; k += 32) {
      const uint2 rw = r4[k];
      const float2 w01 = __half22float2(*reinterpret_cast<const __half2*>(&rw.x));
      const float2 w23 = __half22float2(*reinterpret_cast<const __half2*>(&rw.y));
      const size_t col = static_cast<size_t>(k) << 2;
      for (int i = 0; i < nt; ++i) {
        const float4 v = *reinterpret_cast<const float4*>(x_base + static_cast<size_t>(t0 + i) * static_cast<size_t>(rank) + col);
        acc[i] = fmaf(w01.x, v.x, fmaf(w01.y, v.y, fmaf(w23.x, v.z, fmaf(w23.y, v.w, acc[i]))));
      }
    }
  } else {
    for (int k = lane; k < rank; k += 32) {
      const float w = __half2float(row[k]);
      for (int i = 0; i < nt; ++i) acc[i] = fmaf(w, x_base[static_cast<size_t>(t0 + i) * static_cast<size_t>(rank) + k], acc[i]);
    }
  }
  const int h = o / head_dim;
  const float a = is_g ? 0.0f : expf(a_log_h[h]);
  const float bias = is_g ? 0.0f : (dt_bias_per_head ? dt_bias_hxd[h] : dt_bias_hxd[o]);
  for (int i = 0; i < nt; ++i) {
    float s = acc[i];
    for (int off = 16; off > 0; off >>= 1) s += __shfl_xor(s, off, 32);
    if (lane == 0) {
      const size_t dst_off = static_cast<size_t>(t0 + i) * static_cast<size_t>(kw) + static_cast<size_t>(o);
      if (is_g) {
        out_g_txkw[dst_off] = s;
      } else {
        const float g = s + bias;
        out_log_decay_txkw[dst_off] =
            (gate_lower_bound < 0.0f) ? (gate_lower_bound / (1.0f + expf(-(a * g)))) : (-a * KdaSoftplusF(g));
      }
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

// Chunkwise WY Wave32 BF16 WMMA KDA prefill body (BT=32, D=128) with optional BF16 q/k/v + FP16 g low-precision IO.
template <bool LOWP_IO>
__device__ __forceinline__ void Glm5NextKdaPrefillWyWmmaBf16Body(
    const void* __restrict__ q_v, const void* __restrict__ k_v,
    const void* __restrict__ v_v, const float* __restrict__ log_decay_txhxd,
    const float* __restrict__ beta_txh, int T, int n_heads, float scale,
    float* __restrict__ ws_lg_txhxd, uint16_t* __restrict__ state_bf16_hxdxd,
    float* __restrict__ out_txhxd, const void* __restrict__ g_v,
    const float* __restrict__ o_norm, int o_norm_per_head, float rms_eps) {
#if defined(__HIP_DEVICE_COMPILE__)
  using Bf16x16 = short __attribute__((ext_vector_type(16)));
  using F32x8 = float __attribute__((ext_vector_type(8)));

  constexpr int BT = 32;
  constexpr int D = 128;
  constexpr int kDStride = D + 8;  // 136: 16-byte aligned, eliminates 32-way LDS bank conflicts on column loads!
  constexpr float kLog2E = 1.4426950408889634f;
  const int h = static_cast<int>(blockIdx.x);
  if (h >= n_heads || T <= 0) return;

  auto load_q = [&](size_t off) -> float {
    if constexpr (LOWP_IO) return KdaBf16ToF32(reinterpret_cast<const uint16_t*>(q_v)[off]);
    else return reinterpret_cast<const float*>(q_v)[off];
  };
  auto load_k = [&](size_t off) -> float {
    if constexpr (LOWP_IO) return KdaBf16ToF32(reinterpret_cast<const uint16_t*>(k_v)[off]);
    else return reinterpret_cast<const float*>(k_v)[off];
  };
  auto load_v = [&](size_t off) -> float {
    if constexpr (LOWP_IO) return KdaBf16ToF32(reinterpret_cast<const uint16_t*>(v_v)[off]);
    else return reinterpret_cast<const float*>(v_v)[off];
  };
  auto load_g4 = [&](size_t off) -> float4 {
    if constexpr (LOWP_IO) {
      const uint2 gw = *reinterpret_cast<const uint2*>(reinterpret_cast<const __half*>(g_v) + off);
      const float2 g01 = __half22float2(*reinterpret_cast<const __half2*>(&gw.x));
      const float2 g23 = __half22float2(*reinterpret_cast<const __half2*>(&gw.y));
      return make_float4(g01.x, g01.y, g23.x, g23.y);
    } else {
      return *reinterpret_cast<const float4*>(reinterpret_cast<const float*>(g_v) + off);
    }
  };

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int row0 = lane >> 4;
  const int col16 = lane & 15;
  const size_t s_off = static_cast<size_t>(h) * static_cast<size_t>(D * D);
  uint16_t* S_glb = state_bf16_hxdxd + s_off;

  alignas(16) __shared__ uint16_t s_S[D * kDStride];     // 34.8 KiB: transposed BF16 S^T[col, row] (uint4-aligned!)
  alignas(16) __shared__ uint16_t s_mat[BT * kDStride];  //  8.7 KiB: padded BF16 K_dec/Q_dec, s_lhs/s_rhs, s_out, or K_end^T
  alignas(16) __shared__ float s_U[BT * D];              // 16.4 KiB: FP32 W -> U, then in-place transposed BF16 U^T[128, 32]
  alignas(16) __shared__ float s_LA[BT * BT];            //  4.1 KiB: FP32 L / A [32, 32] (then in-place BF16 A)
  __shared__ float s_beta[BT];                           //  128 B
  __shared__ float s_end_dec[D];                         //  512 B (total 64,640 B <= 65,536 B!)

  // Load S_glb[row, col] -> transposed s_S[col * kDStride + row] once per prefill!
  for (int i = tid; i < (D * D) / 8; i += 256) {
    const int r = i >> 4;
    const int c8 = (i & 15) << 3;
    const uint4 v4 = *reinterpret_cast<const uint4*>(S_glb + static_cast<size_t>(r * D + c8));
    const uint16_t* vp = reinterpret_cast<const uint16_t*>(&v4);
#pragma unroll
    for (int k = 0; k < 8; ++k) s_S[(c8 + k) * kDStride + r] = vp[k];
  }
  __syncthreads();

  auto tok_off = [&](int t) -> size_t {
    return (static_cast<size_t>(t) * static_cast<size_t>(n_heads) + static_cast<size_t>(h)) * static_cast<size_t>(D);
  };

  // Contiguous per-head [BT, D] = 16 KiB slice (1 MiB across all 64 heads -> 100% L2-resident, zero 32 KiB stride!).
  const int lg_stride_c = (T < BT) ? T : BT;
  float* lg_local = ws_lg_txhxd + static_cast<size_t>(h) * static_cast<size_t>(lg_stride_c * D);

  for (int t0 = 0; t0 < T; t0 += BT) {
    const int C = ((t0 + BT) <= T) ? BT : (T - t0);

    // 1. Cumulative log2-decay inside chunk -> contiguous L2-resident lg_local[0..C-1, d] (all <= 0, zero overflow!).
    if (tid < D) {
      float acc2 = 0.0f;
      for (int c = 0; c < C; ++c) {
        const size_t off = tok_off(t0 + c) + static_cast<size_t>(tid);
        acc2 += log_decay_txhxd[off] * kLog2E;
        lg_local[c * D + tid] = acc2;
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
        s_mat[c * kDStride + d] = KdaF32ToBf16(load_k(off) * exp2f(lg_local[c * D + d]));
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
          uint4* bp = reinterpret_cast<uint4*>(&b);
          const uint4* sm4 = reinterpret_cast<const uint4*>(&s_mat[(r_base + col16) * kDStride + kb]);
          const uint4* ss4 = reinterpret_cast<const uint4*>(&s_S[col * kDStride + kb]);
          ap[0] = sm4[0];
          ap[1] = sm4[1];
          bp[0] = ss4[0];
          bp[1] = ss4[1];
          acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, acc);
        }
#pragma unroll
        for (int z = 0; z < 8; ++z) {
          const int r = r_base + row0 + 2 * z;
          if (r < C) {
            const float vv = load_v(tok_off(t0 + r) + static_cast<size_t>(col));
            s_U[r * D + col] = s_beta[r] * (vv - acc[z]);
          } else {
            s_U[r * D + col] = 0.0f;
          }
        }
      }
    }

    // 4. Strictly lower-triangular L[32, 32] (and when LOWP_IO: fused causal A[32, 32] sharing s_rhs + exp2f!).
    for (int idx = tid; idx < BT * BT; idx += 256) s_LA[idx] = 0.0f;
    __syncthreads();
    F32x8 fused_a_acc = {};
    {
      uint16_t* s_lhs = s_mat;
      uint16_t* s_rhs = s_mat + 2048;
      const int b_id = warp >> 1;
      const int k_half = warp & 1;
      F32x8 l_acc = {};
      if constexpr (LOWP_IO) {
        for (int d0 = 0; d0 < D; d0 += 64) {
          // Stage s_lhs = k * e_pos and s_rhs = k * e_neg (e_neg = 1/e_pos -> 2x fewer exp2f!).
          for (int idx = tid; idx < BT * 64; idx += 256) {
            const int c = idx >> 6;
            const int dl = idx & 63;
            const int d = d0 + dl;
            if (c < C) {
              const int blk_s = (c < 16) ? 0 : 16;
              const int blk_e = (c < 16) ? ((C < 16) ? (C - 1) : 15) : (C - 1);
              const float mid = 0.5f * (lg_local[blk_s * D + d] + lg_local[blk_e * D + d]);
              const size_t off = tok_off(t0 + c) + d;
              const float kv = load_k(off);
              const float e_pos = exp2f(lg_local[c * D + d] - mid);
              s_lhs[idx] = KdaF32ToBf16(kv * e_pos);
              s_rhs[idx] = KdaF32ToBf16(kv * (1.0f / e_pos));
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
          // Reuse s_rhs directly for A[32, 32] diag blocks: overwrite only s_lhs with q * e_pos!
          for (int idx = tid; idx < BT * 64; idx += 256) {
            const int c = idx >> 6;
            const int dl = idx & 63;
            const int d = d0 + dl;
            if (c < C) {
              const int blk_s = (c < 16) ? 0 : 16;
              const int blk_e = (c < 16) ? ((C < 16) ? (C - 1) : 15) : (C - 1);
              const float mid = 0.5f * (lg_local[blk_s * D + d] + lg_local[blk_e * D + d]);
              const size_t off = tok_off(t0 + c) + d;
              s_lhs[idx] = KdaF32ToBf16(load_q(off) * exp2f(lg_local[c * D + d] - mid));
            } else {
              s_lhs[idx] = 0u;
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
              fused_a_acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, fused_a_acc);
            }
          }
          __syncthreads();

          if (C > 16) {
            // Off-diagonal 16x16 block (b_id == 2): s_lhs_k [0..1023], s_lhs_q [1024..2047], s_rhs [2048..3071] ALL fit
            // simultaneously in s_mat (4352 uint16) -> ONE exp2f & ONE barrier for both L and A!
            uint16_t* s_lhs_q = s_mat + 1024;
            for (int idx = tid; idx < 16 * 64; idx += 256) {
              const int r16 = idx >> 6;
              const int dl = idx & 63;
              const int d = d0 + dl;
              const float anc = lg_local[15 * D + d];
              const size_t off_s = tok_off(t0 + r16) + d;
              s_rhs[idx] = KdaF32ToBf16(load_k(off_s) * exp2f(anc - lg_local[r16 * D + d]));
              if (16 + r16 < C) {
                const size_t off_c = tok_off(t0 + 16 + r16) + d;
                const float e_c = exp2f(lg_local[(16 + r16) * D + d] - anc);
                s_lhs[idx] = KdaF32ToBf16(load_k(off_c) * e_c);
                s_lhs_q[idx] = KdaF32ToBf16(load_q(off_c) * e_c);
              } else {
                s_lhs[idx] = 0u;
                s_lhs_q[idx] = 0u;
              }
            }
            __syncthreads();
            if (b_id == 2) {
              for (int kb = k_half * 32; kb < k_half * 32 + 32; kb += 16) {
                Bf16x16 ak, aq, b;
                uint4* apk = reinterpret_cast<uint4*>(&ak);
                uint4* apq = reinterpret_cast<uint4*>(&aq);
                uint4* bp = reinterpret_cast<uint4*>(&b);
                const uint4* lak = reinterpret_cast<const uint4*>(&s_lhs[col16 * 64 + kb]);
                const uint4* laq = reinterpret_cast<const uint4*>(&s_lhs_q[col16 * 64 + kb]);
                const uint4* rb4 = reinterpret_cast<const uint4*>(&s_rhs[col16 * 64 + kb]);
                apk[0] = lak[0]; apk[1] = lak[1];
                apq[0] = laq[0]; apq[1] = laq[1];
                bp[0] = rb4[0]; bp[1] = rb4[1];
                l_acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(ak, b, l_acc);
                fused_a_acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(aq, b, fused_a_acc);
              }
            }
            __syncthreads();
          }
        }
      } else {
        for (int d0 = 0; d0 < D; d0 += 64) {
          for (int idx = tid; idx < BT * 64; idx += 256) {
            const int c = idx >> 6;
            const int dl = idx & 63;
            const int d = d0 + dl;
            if (c < C) {
              const int blk_s = (c < 16) ? 0 : 16;
              const int blk_e = (c < 16) ? ((C < 16) ? (C - 1) : 15) : (C - 1);
              const float mid = 0.5f * (lg_local[blk_s * D + d] + lg_local[blk_e * D + d]);
              const size_t off = tok_off(t0 + c) + d;
              const float kv = load_k(off);
              const float lg = lg_local[c * D + d];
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

          if (C > 16) {
            for (int idx = tid; idx < 16 * 64; idx += 256) {
              const int r16 = idx >> 6;
              const int dl = idx & 63;
              const int d = d0 + dl;
              const float anc = lg_local[15 * D + d];
              const size_t off_s = tok_off(t0 + r16) + d;
              s_rhs[idx] = KdaF32ToBf16(load_k(off_s) * exp2f(anc - lg_local[r16 * D + d]));
              if (16 + r16 < C) {
                const size_t off_c = tok_off(t0 + 16 + r16) + d;
                s_lhs[idx] = KdaF32ToBf16(load_k(off_c) * exp2f(lg_local[(16 + r16) * D + d] - anc));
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

    // 5. In-place forward substitution (I + L) U = W across 128 columns, then store TRANSPOSED BF16 s_U_b[col, row]!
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
        const int r_u = idx >> 7;
        const int c_u = idx & 127;
        s_U_b[c_u * BT + r_u] = ub_tmp[k];
      }
    }
    __syncthreads();

    // 6. Causal A[32, 32]: when LOWP_IO, flush already-computed fused_a_acc; else run exact Step 6 WMMA loop.
    for (int idx = tid; idx < BT * BT; idx += 256) s_LA[idx] = 0.0f;
    __syncthreads();
    {
      const int b_id = warp >> 1;
      const int k_half = warp & 1;
      F32x8 a_acc = fused_a_acc;
      if constexpr (!LOWP_IO) {
        uint16_t* s_lhs = s_mat;
        uint16_t* s_rhs = s_mat + 2048;
        for (int d0 = 0; d0 < D; d0 += 64) {
          for (int idx = tid; idx < BT * 64; idx += 256) {
            const int c = idx >> 6;
            const int dl = idx & 63;
            const int d = d0 + dl;
            if (c < C) {
              const int blk_s = (c < 16) ? 0 : 16;
              const int blk_e = (c < 16) ? ((C < 16) ? (C - 1) : 15) : (C - 1);
              const float mid = 0.5f * (lg_local[blk_s * D + d] + lg_local[blk_e * D + d]);
              const size_t off = tok_off(t0 + c) + d;
              const float lg = lg_local[c * D + d];
              s_lhs[idx] = KdaF32ToBf16(load_q(off) * exp2f(lg - mid));
              s_rhs[idx] = KdaF32ToBf16(load_k(off) * exp2f(mid - lg));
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
              const float anc = lg_local[15 * D + d];
              const size_t off_s = tok_off(t0 + r16) + d;
              s_rhs[idx] = KdaF32ToBf16(load_k(off_s) * exp2f(anc - lg_local[r16 * D + d]));
              if (16 + r16 < C) {
                const size_t off_c = tok_off(t0 + 16 + r16) + d;
                s_lhs[idx] = KdaF32ToBf16(load_q(off_c) * exp2f(lg_local[(16 + r16) * D + d] - anc));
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

    // Pre-convert s_LA[32, 32] -> in-place BF16 ONCE.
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
        s_mat[c * kDStride + d] = KdaF32ToBf16(load_q(off) * exp2f(lg_local[c * D + d]));
      } else {
        s_mat[c * kDStride + d] = 0u;
      }
    }
    __syncthreads();

    // 7. WMMA 2 + 3: out[32, 128] = scale * (Q_dec[32, 128] @ S[128, 128] + A[32, 32] @ U[32, 128]).
    {
      const int col = warp * 16 + col16;
      float* s_out = s_U + 2048;
      const float4 w4 = (g_v && o_norm)
                            ? *reinterpret_cast<const float4*>(
                                  o_norm + (o_norm_per_head ? 0u : static_cast<size_t>(h) * D) + lane * 4)
                            : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
#pragma nounroll
      for (int rm = 0; rm < 2; ++rm) {
        const int r_base = rm * 16;
        F32x8 acc = {};
#pragma nounroll
        for (int kb = 0; kb < D; kb += 16) {
          Bf16x16 a, b;
          uint4* ap = reinterpret_cast<uint4*>(&a);
          uint4* bp = reinterpret_cast<uint4*>(&b);
          const uint4* sm4 = reinterpret_cast<const uint4*>(&s_mat[(r_base + col16) * kDStride + kb]);
          const uint4* ss4 = reinterpret_cast<const uint4*>(&s_S[col * kDStride + kb]);
          ap[0] = sm4[0];
          ap[1] = sm4[1];
          bp[0] = ss4[0];
          bp[1] = ss4[1];
          acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, acc);
        }
#pragma unroll
        for (int sb = 0; sb < BT; sb += 16) {
          Bf16x16 a, b;
          uint4* ap = reinterpret_cast<uint4*>(&a);
          uint4* bp = reinterpret_cast<uint4*>(&b);
          const uint4* sa4 = reinterpret_cast<const uint4*>(&s_A_b[(r_base + col16) * BT + sb]);
          const uint4* su4 = reinterpret_cast<const uint4*>(&s_U_b[col * BT + sb]);
          ap[0] = sa4[0];
          ap[1] = sa4[1];
          bp[0] = su4[0];
          bp[1] = su4[1];
          acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, acc);
        }
        if (!g_v) {
#pragma unroll
          for (int z = 0; z < 8; ++z) {
            const int r = r_base + row0 + 2 * z;
            if (r < C) out_txhxd[tok_off(t0 + r) + static_cast<size_t>(col)] = scale * acc[z];
          }
        } else {
          if (rm > 0) __syncthreads();
#pragma unroll
          for (int z = 0; z < 8; ++z) {
            s_out[(row0 + 2 * z) * D + col] = scale * acc[z];
          }
          __syncthreads();
#pragma unroll
          for (int p = 0; p < 2; ++p) {
            const int rl = warp * 2 + p;
            const int r = r_base + rl;
            if (r < C) {
              const float4 v4 = reinterpret_cast<const float4*>(&s_out[rl * D])[lane];
              float sq = fmaf(v4.x, v4.x, fmaf(v4.y, v4.y, fmaf(v4.z, v4.z, v4.w * v4.w)));
              for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor(sq, o, 32);
              const float inv = rsqrtf(sq * (1.0f / static_cast<float>(D)) + rms_eps);
              const size_t goff = tok_off(t0 + r) + static_cast<size_t>(lane * 4);
              const float4 g4 = load_g4(goff);
              float4 res;
              res.x = (v4.x * inv * w4.x) * (1.0f / (1.0f + expf(-g4.x)));
              res.y = (v4.y * inv * w4.y) * (1.0f / (1.0f + expf(-g4.y)));
              res.z = (v4.z * inv * w4.z) * (1.0f / (1.0f + expf(-g4.z)));
              res.w = (v4.w * inv * w4.w) * (1.0f / (1.0f + expf(-g4.w)));
              *reinterpret_cast<float4*>(out_txhxd + goff) = res;
            }
          }
        }
      }
    }
    __syncthreads();

    // 8. Stage K_end transposed in s_mat[128, 32] and update S^T[128, 136] via 100% uint4 BF16 WMMA!
    const int end_c = (C - 1) * D;
    for (int idx = tid; idx < BT * D; idx += 256) {
      const int c = idx >> 7;
      const int d = idx & 127;
      if (c < C) {
        const size_t off = tok_off(t0 + c) + static_cast<size_t>(d);
        s_mat[d * BT + c] = KdaF32ToBf16(load_k(off) * exp2f(lg_local[end_c + d] - lg_local[c * D + d]));
      } else {
        s_mat[d * BT + c] = 0u;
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
#pragma unroll
        for (int sb = 0; sb < BT; sb += 16) {
          Bf16x16 a, b;
          uint4* ap = reinterpret_cast<uint4*>(&a);
          uint4* bp = reinterpret_cast<uint4*>(&b);
          const uint4* sk4 = reinterpret_cast<const uint4*>(&s_mat[row_i * BT + sb]);
          const uint4* su4 = reinterpret_cast<const uint4*>(&s_U_b[col_j * BT + sb]);
          ap[0] = sk4[0];
          ap[1] = sk4[1];
          bp[0] = su4[0];
          bp[1] = su4[1];
          acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, acc);
        }
#pragma unroll
        for (int z = 0; z < 8; ++z) {
          const int ri = m0 + row0 + 2 * z;
          const int pos = col_j * kDStride + ri;
          s_S[pos] = KdaF32ToBf16(fmaf(s_end_dec[ri], KdaBf16ToF32(s_S[pos]), acc[z]));
        }
      }
    }
    __syncthreads();
  }

  // Store transposed s_S[col * kDStride + row] -> row-major S_glb[row, col] once per prefill!
  for (int i = tid; i < (D * D) / 8; i += 256) {
    const int r = i >> 4;
    const int c8 = (i & 15) << 3;
    uint4 v4;
    uint16_t* vp = reinterpret_cast<uint16_t*>(&v4);
#pragma unroll
    for (int k = 0; k < 8; ++k) vp[k] = s_S[(c8 + k) * kDStride + r];
    *reinterpret_cast<uint4*>(S_glb + static_cast<size_t>(r * D + c8)) = v4;
  }
#endif
}

// Chunkwise WY Wave32 BF16 WMMA KDA prefill kernel (FP32 q/k/v/g IO; CRUCIBLE_EXACT=1 + default fallback). SCRATCH=0.
__global__ void __launch_bounds__(256) Glm5NextKdaPrefillWyWmmaBf16Kernel(
    const float* __restrict__ q_txhxd, const float* __restrict__ k_txhxd,
    const float* __restrict__ v_txhxd, const float* __restrict__ log_decay_txhxd,
    const float* __restrict__ beta_txh, int T, int n_heads, float scale,
    float* __restrict__ ws_lg_txhxd, uint16_t* __restrict__ state_bf16_hxdxd,
    float* __restrict__ out_txhxd, const float* __restrict__ g_txhxd = nullptr,
    const float* __restrict__ o_norm = nullptr, int o_norm_per_head = 1, float rms_eps = 1e-6f) {
  Glm5NextKdaPrefillWyWmmaBf16Body<false>(q_txhxd, k_txhxd, v_txhxd, log_decay_txhxd, beta_txh, T, n_heads, scale,
                                          ws_lg_txhxd, state_bf16_hxdxd, out_txhxd, g_txhxd, o_norm, o_norm_per_head,
                                          rms_eps);
}

// Low-precision IO variant (BF16 q/k/v + FP16 g, halves KDA intermediate DRAM; off under CRUCIBLE_EXACT=1!). SCRATCH=0.
__global__ void __launch_bounds__(256) Glm5NextKdaPrefillWyWmmaBf16LowPKernel(
    const uint16_t* __restrict__ q_bf16_txhxd, const uint16_t* __restrict__ k_bf16_txhxd,
    const uint16_t* __restrict__ v_bf16_txhxd, const float* __restrict__ log_decay_txhxd,
    const float* __restrict__ beta_txh, int T, int n_heads, float scale,
    float* __restrict__ ws_lg_txhxd, uint16_t* __restrict__ state_bf16_hxdxd,
    float* __restrict__ out_txhxd, const __half* __restrict__ g_f16_txhxd,
    const float* __restrict__ o_norm = nullptr, int o_norm_per_head = 1, float rms_eps = 1e-6f) {
  Glm5NextKdaPrefillWyWmmaBf16Body<true>(q_bf16_txhxd, k_bf16_txhxd, v_bf16_txhxd, log_decay_txhxd, beta_txh, T,
                                         n_heads, scale, ws_lg_txhxd, state_bf16_hxdxd, out_txhxd, g_f16_txhxd, o_norm,
                                         o_norm_per_head, rms_eps);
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

// Split-head (2 x 64-col blocks per head) LDS-resident BF16 KDA recurrence for head_dim == 128!
// Cuts static LDS from 34 KiB (1 WG/CU, 37.5% CU idle tail on 40 CUs) to 17.5 KiB (3 WGs/CU, 128 blocks = full wave!),
// uses coalesced 128B uint4 row-half loads/stores, and is 100% bit-exact with Glm5NextKdaDecodeGateNormBf16Body when
// followed by Glm5NextKdaGateNormKernel! Grid: (2 * n_heads), Block: 64 threads. SCRATCH=0.
__device__ __forceinline__ void Glm5NextKdaDecodeSplitHalfBf16Body(
    const float* __restrict__ q_txhxd, const float* __restrict__ k_txhxd,
    const float* __restrict__ v_txhxd, const float* __restrict__ log_decay_txhxd,
    const float* __restrict__ beta_txh, int T, int n_heads, float scale,
    uint16_t* __restrict__ state_bf16_hxdxd, float* __restrict__ out_txhxd,
    uint16_t* __restrict__ snap0, uint16_t* __restrict__ snap1, uint16_t* __restrict__ snap2) {
  constexpr int D = 128;
  constexpr int HalfD = 64;
  const int blk = static_cast<int>(blockIdx.x);
  const int h = blk >> 1;
  const int half_idx = blk & 1;
  if (h >= n_heads || T <= 0) return;

  const int tid = static_cast<int>(threadIdx.x);  // 0..63
  const int col0 = half_idx * HalfD;
  const int col = col0 + tid;
  const size_t s_off = static_cast<size_t>(h) * static_cast<size_t>(D) * static_cast<size_t>(D);
  uint16_t* S = state_bf16_hxdxd + s_off;

  __shared__ float s_q[D];
  __shared__ float s_k[D];
  __shared__ float s_decay[D];
  alignas(16) __shared__ uint16_t s_S[D * HalfD];  // 16 KiB (total LDS = 17.5 KiB -> 3 WGs/CU!)

  // Coalesced 128B cache-line uint4 load: 64 threads = 8 rows x 8 uint4s/row (8 * 16B = 128B = 64 uint16_t/row).
  const int r_in_grp = tid >> 3;  // 0..7
  const int c_u4 = tid & 7;       // 0..7
#pragma unroll
  for (int r0 = 0; r0 < D; r0 += 8) {
    const int r = r0 + r_in_grp;
    reinterpret_cast<uint4*>(s_S + r * HalfD)[c_u4] =
        reinterpret_cast<const uint4*>(S + r * D + col0)[c_u4];
  }
  __syncthreads();

  for (int t = 0; t < T; ++t) {
    const size_t row_off =
        (static_cast<size_t>(t) * static_cast<size_t>(n_heads) + static_cast<size_t>(h)) * static_cast<size_t>(D);
    s_q[tid] = q_txhxd[row_off + tid];
    s_q[tid + HalfD] = q_txhxd[row_off + tid + HalfD];
    s_k[tid] = k_txhxd[row_off + tid];
    s_k[tid + HalfD] = k_txhxd[row_off + tid + HalfD];
    s_decay[tid] = expf(log_decay_txhxd[row_off + tid]);
    s_decay[tid + HalfD] = expf(log_decay_txhxd[row_off + tid + HalfD]);
    __syncthreads();

    const float beta = beta_txh[static_cast<size_t>(t) * static_cast<size_t>(n_heads) + h];
    uint16_t* sp_base = (t == 0) ? snap0 : ((t == 1) ? snap1 : ((t == 2) ? snap2 : nullptr));
    uint16_t* sp = (sp_base && t + 1 < T) ? (sp_base + s_off) : nullptr;

    float v_pred = 0.0f;
    for (int i = 0; i < D; ++i) {
      const float decayed = s_decay[i] * KdaBf16ToF32(s_S[i * HalfD + tid]);
      v_pred = fmaf(s_k[i], decayed, v_pred);
    }
    const float delta = beta * (v_txhxd[row_off + col] - v_pred);
    float out_acc = 0.0f;
    for (int i = 0; i < D; ++i) {
      const int pos = i * HalfD + tid;
      const float decayed = s_decay[i] * KdaBf16ToF32(s_S[pos]);
      const uint16_t upd_b = KdaF32ToBf16(fmaf(s_k[i], delta, decayed));
      s_S[pos] = upd_b;
      out_acc = fmaf(s_q[i], KdaBf16ToF32(upd_b), out_acc);
    }
    out_txhxd[row_off + col] = scale * out_acc;

    if (sp) {
      __syncthreads();
#pragma unroll
      for (int r0 = 0; r0 < D; r0 += 8) {
        const int r = r0 + r_in_grp;
        reinterpret_cast<uint4*>(sp + r * D + col0)[c_u4] =
            reinterpret_cast<const uint4*>(s_S + r * HalfD)[c_u4];
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int r0 = 0; r0 < D; r0 += 8) {
    const int r = r0 + r_in_grp;
    reinterpret_cast<uint4*>(S + r * D + col0)[c_u4] =
        reinterpret_cast<const uint4*>(s_S + r * HalfD)[c_u4];
  }
}

__global__ void __launch_bounds__(64) Glm5NextKdaDecodeSplitHalfBf16Kernel(
    const float* __restrict__ q_txhxd, const float* __restrict__ k_txhxd,
    const float* __restrict__ v_txhxd, const float* __restrict__ log_decay_txhxd,
    const float* __restrict__ beta_txh, int T, int n_heads, float scale,
    uint16_t* __restrict__ state_bf16_hxdxd, float* __restrict__ out_txhxd,
    uint16_t* __restrict__ snap0 = nullptr, uint16_t* __restrict__ snap1 = nullptr,
    uint16_t* __restrict__ snap2 = nullptr) {
  Glm5NextKdaDecodeSplitHalfBf16Body(q_txhxd, k_txhxd, v_txhxd, log_decay_txhxd, beta_txh, T, n_heads, scale,
                                     state_bf16_hxdxd, out_txhxd, snap0, snap1, snap2);
}

__global__ void __launch_bounds__(64) Glm5NextKdaDecodeSplitHalfBatchBf16Kernel(
    const float* __restrict__ q_txhxd, const float* __restrict__ k_txhxd,
    const float* __restrict__ v_txhxd, const float* __restrict__ log_decay_txhxd,
    const float* __restrict__ beta_txh, Glm5NextKdaBatchSlotArgs args, int B, int n_heads, float scale,
    float* __restrict__ out_txhxd) {
  const int b = static_cast<int>(blockIdx.y);
  if (b >= B || b >= kGlm5NextKdaMaxBatchSlots) return;
  const int off = args.off[b];
  const int tc = args.tc[b];
  const size_t kw = static_cast<size_t>(n_heads) * 128u;
  Glm5NextKdaDecodeSplitHalfBf16Body(
      q_txhxd + static_cast<size_t>(off) * kw, k_txhxd + static_cast<size_t>(off) * kw,
      v_txhxd + static_cast<size_t>(off) * kw, log_decay_txhxd + static_cast<size_t>(off) * kw,
      beta_txh + static_cast<size_t>(off) * static_cast<size_t>(n_heads), tc, n_heads, scale, args.state_bf16[b],
      out_txhxd + static_cast<size_t>(off) * kw, args.snap0[b], args.snap1[b], args.snap2[b]);
}

}  // namespace crucible::glm5next
