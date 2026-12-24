// Device kernels for Looped Qwen3.8-Flash-Next (gfx1151 wave32 HIP).
// Matches the host reference functions in loop_adapter.h.
#pragma once

#include "loop_adapter.h"
#include "../gfx1151/common.h"
#include "../model/flashnext/geometry.h"

namespace crucible {

struct LoopDevLora {
  const float* a = nullptr;      // [rank, in_dim] FP32
  const float* b_eff = nullptr;  // [out_dim, rank] FP32 (pre-folded alpha/rank * pass_gate)
  int in_dim = 0;
  int out_dim = 0;
  int rank = 0;
  bool Valid() const { return a != nullptr && b_eff != nullptr && rank > 0; }
};

struct LoopDevWorkspaceEntry {
  const float* norm_s_w = nullptr;
  const float* norm_a_w = nullptr;
  const float* entry_a = nullptr;
  const float* entry_b = nullptr;
  std::vector<const float*> gs_eff;
  std::vector<const float*> gm_eff;
};

struct LoopDevMixer {
  const float* norm_w = nullptr;
  const float* mix_a = nullptr;
  const float* mix_b = nullptr;
  std::vector<const float*> g_eff;
  std::vector<const float*> dk_eff;
};

#ifndef MODULAR_SKIP_SHARED_GLOBALS

// Grouped 4-stream RMSNorm: x [n_tok, kWide] (stride x_ld) -> out [n_tok, kWide] contiguous.
// Optional rms_out [n_tok, kStreams] stores sqrt(mean(x^2) + kEps).
// Launch: grid(kStreams, n_tok), block(256).
__global__ void __launch_bounds__(256) LoopGroupedRmsNormKernel(
    const float* __restrict__ x, int x_ld, const float* __restrict__ w,
    float* __restrict__ out, float* __restrict__ rms_out) {
  const int c = blockIdx.x;
  const int t = blockIdx.y;
  const int tid = threadIdx.x;
  const float* xr = x + (size_t)t * (size_t)x_ld + (size_t)c * kHidden;
  const float* wr = w + (size_t)c * kHidden;
  float* yr = out + ((size_t)t * kStreams + (size_t)c) * kHidden;

  float sum = 0.f;
  for (int i = tid; i < kHidden; i += 256) {
    const float v = xr[i];
    sum += v * v;
  }
  __shared__ float red[8];
  const float tot = BlockSum<256>(sum, red);
  const float ms = tot / float(kHidden) + kEps;
  const float inv = rsqrtf(ms);
  if (tid == 0 && rms_out != nullptr) rms_out[(size_t)t * kStreams + (size_t)c] = sqrtf(ms);
  for (int i = tid; i < kHidden; i += 256) yr[i] = xr[i] * inv * wr[i];
}

// Project A over concatenated [ns, na] of width 2 * kWide.
// Launch: grid(rank, n_tok), block(256).
__global__ void __launch_bounds__(256) LoopWorkspaceProjAKernel(
    const float* __restrict__ ns, const float* __restrict__ na,
    const float* __restrict__ entry_a, float* __restrict__ tmp, int rank) {
  const int r = blockIdx.x;
  const int t = blockIdx.y;
  const int tid = threadIdx.x;
  const float* nsr = ns + (size_t)t * kWide;
  const float* nar = na + (size_t)t * kWide;
  const float* ar = entry_a + (size_t)r * (2 * kWide);
  float sum = 0.f;
  for (int k = tid; k < kWide; k += 256) sum += nsr[k] * ar[k] + nar[k] * ar[kWide + k];
  __shared__ float red[8];
  const float tot = BlockSum<256>(sum, red);
  if (tid == 0) tmp[(size_t)t * (size_t)rank + (size_t)r] = tot;
}

// WorkspaceEntry combine: R_out = anchor + gs_eff * (ns * rms_a - anchor) + gm_eff * (tmp @ entry_b^T).
// Launch: grid((kWide + 255) / 256, n_tok), block(256).
__global__ void __launch_bounds__(256) LoopWorkspaceCombineKernel(
    const float* __restrict__ anchor, const float* __restrict__ ns,
    const float* __restrict__ rms_a, const float* __restrict__ tmp,
    const float* __restrict__ entry_b, const float* __restrict__ gs_eff,
    const float* __restrict__ gm_eff, float* __restrict__ r_out, int out_ld, int rank) {
  const int j = blockIdx.x * 256 + threadIdx.x;
  const int t = blockIdx.y;
  if (j >= kWide) return;
  const int c = j / kHidden;
  const size_t cidx = (size_t)t * kWide + (size_t)j;
  const float a = anchor[cidx];
  const float s_hat = ns[cidx] * rms_a[(size_t)t * kStreams + (size_t)c];
  const float* tr = tmp + (size_t)t * (size_t)rank;
  const float* br = entry_b + (size_t)j * (size_t)rank;
  float delta = 0.f;
  for (int r = 0; r < rank; ++r) delta += tr[r] * br[r];
  r_out[(size_t)t * (size_t)out_ld + (size_t)j] = a + gs_eff[j] * (s_hat - a) + gm_eff[j] * delta;
}

// Project A: tmp[t, r] = sum_k x[t, k] * A[r, k] (FP32 input).
// Launch: grid(rank, n_tok), block(256).
__global__ void __launch_bounds__(256) LoopLoraProjAF32Kernel(
    const float* __restrict__ x, int x_ld, const float* __restrict__ a,
    float* __restrict__ tmp, int in_dim, int rank) {
  const int r = blockIdx.x;
  const int t = blockIdx.y;
  const int tid = threadIdx.x;
  const float* xr = x + (size_t)t * (size_t)x_ld;
  const float* ar = a + (size_t)r * (size_t)in_dim;
  float sum = 0.f;
  for (int k = tid; k < in_dim; k += 256) sum += xr[k] * ar[k];
  __shared__ float red[8];
  const float tot = BlockSum<256>(sum, red);
  if (tid == 0) tmp[(size_t)t * (size_t)rank + (size_t)r] = tot;
}

// Project A over FP16 activations (e.g. EXL3 Hadamard-transformed xh or prefill pf_x_).
// Launch: grid(rank, n_tok), block(256).
__global__ void __launch_bounds__(256) LoopLoraProjAF16Kernel(
    const __half* __restrict__ x, int x_ld, const float* __restrict__ a,
    float* __restrict__ tmp, int in_dim, int rank) {
  const int r = blockIdx.x;
  const int t = blockIdx.y;
  const int tid = threadIdx.x;
  const __half* xr = x + (size_t)t * (size_t)x_ld;
  const float* ar = a + (size_t)r * (size_t)in_dim;
  float sum = 0.f;
  for (int k = tid; k < in_dim; k += 256) sum += __half2float(xr[k]) * ar[k];
  __shared__ float red[8];
  const float tot = BlockSum<256>(sum, red);
  if (tid == 0) tmp[(size_t)t * (size_t)rank + (size_t)r] = tot;
}

// Project B and accumulate into y: y[t, o] += sum_r tmp[t, r] * b_eff[o, r].
// Launch: grid((out_dim + 255) / 256, n_tok), block(256).
__global__ void __launch_bounds__(256) LoopLoraProjBAddKernel(
    const float* __restrict__ tmp, const float* __restrict__ b_eff,
    float* __restrict__ y, int y_ld, int out_dim, int rank) {
  const int o = blockIdx.x * 256 + threadIdx.x;
  const int t = blockIdx.y;
  if (o >= out_dim) return;
  const float* tr = tmp + (size_t)t * (size_t)rank;
  const float* br = b_eff + (size_t)o * (size_t)rank;
  float acc = 0.f;
  for (int r = 0; r < rank; ++r) acc += tr[r] * br[r];
  y[(size_t)t * (size_t)y_ld + (size_t)o] += acc;
}

// Project B and write directly into 4-stream HC residual H[t, s, o] += post[t, s] * delta[t, o].
// Launch: grid((kHidden + 255) / 256, n_tok), block(256).
__global__ void __launch_bounds__(256) LoopLoraProjBResidualKernel(
    const float* __restrict__ tmp, const float* __restrict__ b_eff,
    const float* __restrict__ post, float* __restrict__ H, int ldh, int rank) {
  const int o = blockIdx.x * 256 + threadIdx.x;
  const int t = blockIdx.y;
  if (o >= kHidden) return;
  const float* tr = tmp + (size_t)t * (size_t)rank;
  const float* br = b_eff + (size_t)o * (size_t)rank;
  float acc = 0.f;
  for (int r = 0; r < rank; ++r) acc += tr[r] * br[r];
  float* hr = H + (size_t)t * (size_t)ldh;
#pragma unroll
  for (int s = 0; s < kStreams; ++s) hr[s * kHidden + o] = __fmaf_rn(post[t * kStreams + s], acc, hr[s * kHidden + o]);
}

// CrossPassMixer combine: R_out = x + dk_eff * x + g_eff * (tmp @ mix_b^T).
// Launch: grid((kWide + 255) / 256, n_tok), block(256).
__global__ void __launch_bounds__(256) LoopMixerCombineKernel(
    const float* __restrict__ x, int x_ld, const float* __restrict__ tmp,
    const float* __restrict__ mix_b, const float* __restrict__ g_eff,
    const float* __restrict__ dk_eff, float* __restrict__ r_out, int out_ld, int rank) {
  const int j = blockIdx.x * 256 + threadIdx.x;
  const int t = blockIdx.y;
  if (j >= kWide) return;
  const float xv = x[(size_t)t * (size_t)x_ld + (size_t)j];
  const float* tr = tmp + (size_t)t * (size_t)rank;
  const float* br = mix_b + (size_t)j * (size_t)rank;
  float delta = 0.f;
  for (int r = 0; r < rank; ++r) delta += tr[r] * br[r];
  r_out[(size_t)t * (size_t)out_ld + (size_t)j] = xv + dk_eff[j] * xv + g_eff[j] * delta;
}

// Ratio-preserving LoopCD-Hidden across 4 HC streams (when omega != 0).
// Launch: grid(kStreams, n_tok), block(256).
__global__ void __launch_bounds__(256) LoopCdHiddenKernel(
    const float* __restrict__ m_cur, int cur_ld, const float* __restrict__ m_ref,
    float* __restrict__ r_out, int out_ld, float omega) {
  const int c = blockIdx.x;
  const int t = blockIdx.y;
  const int tid = threadIdx.x;
  const float* cr = m_cur + (size_t)t * (size_t)cur_ld + (size_t)c * kHidden;
  const float* rr = m_ref + ((size_t)t * kStreams + (size_t)c) * kHidden;
  float* yr = r_out + (size_t)t * (size_t)out_ld + (size_t)c * kHidden;

  float sc = 0.f, sb = 0.f;
  for (int i = tid; i < kHidden; i += 256) {
    const float cv = cr[i];
    const float bv = cv + omega * (cv - rr[i]);
    sc += cv * cv;
    sb += bv * bv;
  }
  __shared__ float red1[8], red2[8];
  const float t1 = BlockSum<256>(sc, red1);
  const float t2 = BlockSum<256>(sb, red2);
  const float scale = sqrtf(t1 / float(kHidden) + kEps) / sqrtf(t2 / float(kHidden) + kEps);
  for (int i = tid; i < kHidden; i += 256) {
    const float cv = cr[i];
    yr[i] = (cv + omega * (cv - rr[i])) * scale;
  }
}

// Copy [n_tok, kWide] from strided H (stride src_ld) into contiguous dst [n_tok, kWide].
__global__ void __launch_bounds__(256) LoopCopyStridedHToFlatKernel(
    const float* __restrict__ src, int src_ld, float* __restrict__ dst, int n_tok) {
  const int j = blockIdx.x * 256 + threadIdx.x;
  const int t = blockIdx.y;
  if (j >= kWide || t >= n_tok) return;
  dst[(size_t)t * kWide + (size_t)j] = src[(size_t)t * (size_t)src_ld + (size_t)j];
}

// Shared expert activation: mid[i] = silu(g[i]) * u[i].
__global__ void __launch_bounds__(256) LoopSharedSiluMulKernel(
    const float* __restrict__ g, const float* __restrict__ u, float* __restrict__ mid, int total) {
  const int i = blockIdx.x * 256 + threadIdx.x;
  if (i >= total) return;
  const float gv = g[i];
  mid[i] = (gv / (1.f + expf(-gv))) * u[i];
}

// Save shared-expert sigmoid weights wts[r * (top_k + 1) + top_k] into saved[r] and zero them in wts.
__global__ void __launch_bounds__(256) LoopZeroSharedWeightKernel(
    float* __restrict__ wts, float* __restrict__ saved, int n_tok, int top_k = kTopK) {
  const int r = blockIdx.x * 256 + threadIdx.x;
  if (r >= n_tok) return;
  float& slot = wts[(size_t)r * (top_k + 1) + top_k];
  saved[r] = slot;
  slot = 0.f;
}

// Add weighted shared-expert output into either abl_y (flat [n_tok, kHidden]) or 4-stream H (stride ldh).
__global__ void __launch_bounds__(256) LoopSharedWriteKernel(
    const float* __restrict__ sh_y, const float* __restrict__ sh_w,
    const float* __restrict__ post, float* __restrict__ dst, int ldd, bool to_hc) {
  const int o = blockIdx.x * 256 + threadIdx.x;
  const int t = blockIdx.y;
  if (o >= kHidden) return;
  const float v = sh_w[t] * sh_y[(size_t)t * kHidden + (size_t)o];
  if (to_hc) {
    float* hr = dst + (size_t)t * (size_t)ldd;
#pragma unroll
    for (int s = 0; s < kStreams; ++s) hr[s * kHidden + o] = __fmaf_rn(post[t * kStreams + s], v, hr[s * kHidden + o]);
  } else {
    dst[(size_t)t * (size_t)ldd + (size_t)o] += v;
  }
}

// ============================================================================
// Tiled multi-token (64x32x32) prefill GEMM kernels for R >= 16.
// Eliminates per-token weight re-reads (64x DRAM traffic reduction vs decode kernels).
// Launch for all tiled kernels: grid((N + 31) / 32, (n_tok + 63) / 64), block(256).
// ============================================================================

__global__ void __launch_bounds__(256) LoopLoraProjAF32TiledKernel(
    const float* __restrict__ x, int x_ld, const float* __restrict__ a,
    float* __restrict__ tmp, int n_tok, int in_dim, int rank) {
  __shared__ float sX[64][33];
  __shared__ float sW[32][33];
  const int tid = threadIdx.x;
  const int n0 = blockIdx.x * 32;
  const int t0 = blockIdx.y * 64;
  const int tx = tid & 15;
  const int ty = tid >> 4;
  const int lk = tid & 31;
  const int lr0 = tid >> 5;
  float acc[4][2] = {{0.f, 0.f}, {0.f, 0.f}, {0.f, 0.f}, {0.f, 0.f}};

  for (int k0 = 0; k0 < in_dim; k0 += 32) {
    const int k = k0 + lk;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int lr = lr0 + i * 8;
      const int t = t0 + lr;
      sX[lr][lk] = (t < n_tok && k < in_dim) ? x[(size_t)t * (size_t)x_ld + (size_t)k] : 0.f;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int lr = lr0 + i * 8;
      const int n = n0 + lr;
      sW[lr][lk] = (n < rank && k < in_dim) ? a[(size_t)n * (size_t)in_dim + (size_t)k] : 0.f;
    }
    __syncthreads();
#pragma unroll 4
    for (int kk = 0; kk < 32; ++kk) {
      const float w0 = sW[tx][kk];
      const float w1 = sW[tx + 16][kk];
#pragma unroll
      for (int m = 0; m < 4; ++m) {
        const float xv = sX[ty + m * 16][kk];
        acc[m][0] = __fmaf_rn(xv, w0, acc[m][0]);
        acc[m][1] = __fmaf_rn(xv, w1, acc[m][1]);
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int m = 0; m < 4; ++m) {
    const int t = t0 + ty + m * 16;
    if (t >= n_tok) continue;
    const int o0 = n0 + tx;
    const int o1 = o0 + 16;
    if (o0 < rank) tmp[(size_t)t * (size_t)rank + (size_t)o0] = acc[m][0];
    if (o1 < rank) tmp[(size_t)t * (size_t)rank + (size_t)o1] = acc[m][1];
  }
}

__global__ void __launch_bounds__(256) LoopLoraProjAF16TiledKernel(
    const __half* __restrict__ x, int x_ld, const float* __restrict__ a,
    float* __restrict__ tmp, int n_tok, int in_dim, int rank) {
  __shared__ float sX[64][33];
  __shared__ float sW[32][33];
  const int tid = threadIdx.x;
  const int n0 = blockIdx.x * 32;
  const int t0 = blockIdx.y * 64;
  const int tx = tid & 15;
  const int ty = tid >> 4;
  const int lk = tid & 31;
  const int lr0 = tid >> 5;
  float acc[4][2] = {{0.f, 0.f}, {0.f, 0.f}, {0.f, 0.f}, {0.f, 0.f}};

  for (int k0 = 0; k0 < in_dim; k0 += 32) {
    const int k = k0 + lk;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int lr = lr0 + i * 8;
      const int t = t0 + lr;
      sX[lr][lk] = (t < n_tok && k < in_dim) ? __half2float(x[(size_t)t * (size_t)x_ld + (size_t)k]) : 0.f;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int lr = lr0 + i * 8;
      const int n = n0 + lr;
      sW[lr][lk] = (n < rank && k < in_dim) ? a[(size_t)n * (size_t)in_dim + (size_t)k] : 0.f;
    }
    __syncthreads();
#pragma unroll 4
    for (int kk = 0; kk < 32; ++kk) {
      const float w0 = sW[tx][kk];
      const float w1 = sW[tx + 16][kk];
#pragma unroll
      for (int m = 0; m < 4; ++m) {
        const float xv = sX[ty + m * 16][kk];
        acc[m][0] = __fmaf_rn(xv, w0, acc[m][0]);
        acc[m][1] = __fmaf_rn(xv, w1, acc[m][1]);
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int m = 0; m < 4; ++m) {
    const int t = t0 + ty + m * 16;
    if (t >= n_tok) continue;
    const int o0 = n0 + tx;
    const int o1 = o0 + 16;
    if (o0 < rank) tmp[(size_t)t * (size_t)rank + (size_t)o0] = acc[m][0];
    if (o1 < rank) tmp[(size_t)t * (size_t)rank + (size_t)o1] = acc[m][1];
  }
}

__global__ void __launch_bounds__(256) LoopWorkspaceProjATiledKernel(
    const float* __restrict__ ns, const float* __restrict__ na,
    const float* __restrict__ entry_a, float* __restrict__ tmp, int n_tok, int rank) {
  __shared__ float sX[64][33];
  __shared__ float sW[32][33];
  const int tid = threadIdx.x;
  const int n0 = blockIdx.x * 32;
  const int t0 = blockIdx.y * 64;
  const int tx = tid & 15;
  const int ty = tid >> 4;
  const int lk = tid & 31;
  const int lr0 = tid >> 5;
  float acc[4][2] = {{0.f, 0.f}, {0.f, 0.f}, {0.f, 0.f}, {0.f, 0.f}};

  for (int half = 0; half < 2; ++half) {
    const float* src = half == 0 ? ns : na;
    const size_t w_off = half == 0 ? 0u : (size_t)kWide;
    for (int k0 = 0; k0 < kWide; k0 += 32) {
      const int k = k0 + lk;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int lr = lr0 + i * 8;
        const int t = t0 + lr;
        sX[lr][lk] = (t < n_tok && k < kWide) ? src[(size_t)t * kWide + (size_t)k] : 0.f;
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int lr = lr0 + i * 8;
        const int n = n0 + lr;
        sW[lr][lk] = (n < rank && k < kWide) ? entry_a[(size_t)n * (2 * kWide) + w_off + (size_t)k] : 0.f;
      }
      __syncthreads();
#pragma unroll 4
      for (int kk = 0; kk < 32; ++kk) {
        const float w0 = sW[tx][kk];
        const float w1 = sW[tx + 16][kk];
#pragma unroll
        for (int m = 0; m < 4; ++m) {
          const float xv = sX[ty + m * 16][kk];
          acc[m][0] = __fmaf_rn(xv, w0, acc[m][0]);
          acc[m][1] = __fmaf_rn(xv, w1, acc[m][1]);
        }
      }
      __syncthreads();
    }
  }
#pragma unroll
  for (int m = 0; m < 4; ++m) {
    const int t = t0 + ty + m * 16;
    if (t >= n_tok) continue;
    const int o0 = n0 + tx;
    const int o1 = o0 + 16;
    if (o0 < rank) tmp[(size_t)t * (size_t)rank + (size_t)o0] = acc[m][0];
    if (o1 < rank) tmp[(size_t)t * (size_t)rank + (size_t)o1] = acc[m][1];
  }
}

__global__ void __launch_bounds__(256) LoopLoraProjBAddTiledKernel(
    const float* __restrict__ tmp, const float* __restrict__ b_eff,
    float* __restrict__ y, int y_ld, int n_tok, int out_dim, int rank) {
  __shared__ float sT[64][33];
  __shared__ float sB[32][33];
  const int tid = threadIdx.x;
  const int n0 = blockIdx.x * 32;
  const int t0 = blockIdx.y * 64;
  const int tx = tid & 15;
  const int ty = tid >> 4;
  const int lk = tid & 31;
  const int lr0 = tid >> 5;
  float acc[4][2] = {{0.f, 0.f}, {0.f, 0.f}, {0.f, 0.f}, {0.f, 0.f}};

  for (int k0 = 0; k0 < rank; k0 += 32) {
    const int k = k0 + lk;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int lr = lr0 + i * 8;
      const int t = t0 + lr;
      sT[lr][lk] = (t < n_tok && k < rank) ? tmp[(size_t)t * (size_t)rank + (size_t)k] : 0.f;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int lr = lr0 + i * 8;
      const int n = n0 + lr;
      sB[lr][lk] = (n < out_dim && k < rank) ? b_eff[(size_t)n * (size_t)rank + (size_t)k] : 0.f;
    }
    __syncthreads();
#pragma unroll 4
    for (int kk = 0; kk < 32; ++kk) {
      const float b0 = sB[tx][kk];
      const float b1 = sB[tx + 16][kk];
#pragma unroll
      for (int m = 0; m < 4; ++m) {
        const float tv = sT[ty + m * 16][kk];
        acc[m][0] = __fmaf_rn(tv, b0, acc[m][0]);
        acc[m][1] = __fmaf_rn(tv, b1, acc[m][1]);
      }
    }
    __syncthreads();
  }
  const int o0 = n0 + tx;
  const int o1 = o0 + 16;
#pragma unroll
  for (int m = 0; m < 4; ++m) {
    const int t = t0 + ty + m * 16;
    if (t >= n_tok) continue;
    float* yr = y + (size_t)t * (size_t)y_ld;
    if (o0 < out_dim) yr[o0] += acc[m][0];
    if (o1 < out_dim) yr[o1] += acc[m][1];
  }
}

__global__ void __launch_bounds__(256) LoopLoraProjBResidualTiledKernel(
    const float* __restrict__ tmp, const float* __restrict__ b_eff,
    const float* __restrict__ post, float* __restrict__ H, int ldh, int n_tok, int rank) {
  __shared__ float sT[64][33];
  __shared__ float sB[32][33];
  const int tid = threadIdx.x;
  const int n0 = blockIdx.x * 32;
  const int t0 = blockIdx.y * 64;
  const int tx = tid & 15;
  const int ty = tid >> 4;
  const int lk = tid & 31;
  const int lr0 = tid >> 5;
  float acc[4][2] = {{0.f, 0.f}, {0.f, 0.f}, {0.f, 0.f}, {0.f, 0.f}};

  for (int k0 = 0; k0 < rank; k0 += 32) {
    const int k = k0 + lk;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int lr = lr0 + i * 8;
      const int t = t0 + lr;
      sT[lr][lk] = (t < n_tok && k < rank) ? tmp[(size_t)t * (size_t)rank + (size_t)k] : 0.f;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int lr = lr0 + i * 8;
      const int n = n0 + lr;
      sB[lr][lk] = (n < kHidden && k < rank) ? b_eff[(size_t)n * (size_t)rank + (size_t)k] : 0.f;
    }
    __syncthreads();
#pragma unroll 4
    for (int kk = 0; kk < 32; ++kk) {
      const float b0 = sB[tx][kk];
      const float b1 = sB[tx + 16][kk];
#pragma unroll
      for (int m = 0; m < 4; ++m) {
        const float tv = sT[ty + m * 16][kk];
        acc[m][0] = __fmaf_rn(tv, b0, acc[m][0]);
        acc[m][1] = __fmaf_rn(tv, b1, acc[m][1]);
      }
    }
    __syncthreads();
  }
  const int o0 = n0 + tx;
  const int o1 = o0 + 16;
#pragma unroll
  for (int m = 0; m < 4; ++m) {
    const int t = t0 + ty + m * 16;
    if (t >= n_tok) continue;
    float* hr = H + (size_t)t * (size_t)ldh;
#pragma unroll
    for (int s = 0; s < kStreams; ++s) {
      const float p = post[(size_t)t * kStreams + (size_t)s];
      if (o0 < kHidden) hr[s * kHidden + o0] = __fmaf_rn(p, acc[m][0], hr[s * kHidden + o0]);
      if (o1 < kHidden) hr[s * kHidden + o1] = __fmaf_rn(p, acc[m][1], hr[s * kHidden + o1]);
    }
  }
}

__global__ void __launch_bounds__(256) LoopMixerCombineTiledKernel(
    const float* __restrict__ x, int x_ld, const float* __restrict__ tmp,
    const float* __restrict__ mix_b, const float* __restrict__ g_eff,
    const float* __restrict__ dk_eff, float* __restrict__ r_out, int out_ld, int n_tok, int rank) {
  __shared__ float sT[64][33];
  __shared__ float sB[32][33];
  const int tid = threadIdx.x;
  const int n0 = blockIdx.x * 32;
  const int t0 = blockIdx.y * 64;
  const int tx = tid & 15;
  const int ty = tid >> 4;
  const int lk = tid & 31;
  const int lr0 = tid >> 5;
  float acc[4][2] = {{0.f, 0.f}, {0.f, 0.f}, {0.f, 0.f}, {0.f, 0.f}};

  for (int k0 = 0; k0 < rank; k0 += 32) {
    const int k = k0 + lk;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int lr = lr0 + i * 8;
      const int t = t0 + lr;
      sT[lr][lk] = (t < n_tok && k < rank) ? tmp[(size_t)t * (size_t)rank + (size_t)k] : 0.f;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int lr = lr0 + i * 8;
      const int n = n0 + lr;
      sB[lr][lk] = (n < kWide && k < rank) ? mix_b[(size_t)n * (size_t)rank + (size_t)k] : 0.f;
    }
    __syncthreads();
#pragma unroll 4
    for (int kk = 0; kk < 32; ++kk) {
      const float b0 = sB[tx][kk];
      const float b1 = sB[tx + 16][kk];
#pragma unroll
      for (int m = 0; m < 4; ++m) {
        const float tv = sT[ty + m * 16][kk];
        acc[m][0] = __fmaf_rn(tv, b0, acc[m][0]);
        acc[m][1] = __fmaf_rn(tv, b1, acc[m][1]);
      }
    }
    __syncthreads();
  }
  const int o0 = n0 + tx;
  const int o1 = o0 + 16;
  const float g0 = o0 < kWide ? g_eff[o0] : 0.f;
  const float dk0 = o0 < kWide ? dk_eff[o0] : 0.f;
  const float g1 = o1 < kWide ? g_eff[o1] : 0.f;
  const float dk1 = o1 < kWide ? dk_eff[o1] : 0.f;
#pragma unroll
  for (int m = 0; m < 4; ++m) {
    const int t = t0 + ty + m * 16;
    if (t >= n_tok) continue;
    if (o0 < kWide) {
      const float xv = x[(size_t)t * (size_t)x_ld + (size_t)o0];
      r_out[(size_t)t * (size_t)out_ld + (size_t)o0] = xv + dk0 * xv + g0 * acc[m][0];
    }
    if (o1 < kWide) {
      const float xv = x[(size_t)t * (size_t)x_ld + (size_t)o1];
      r_out[(size_t)t * (size_t)out_ld + (size_t)o1] = xv + dk1 * xv + g1 * acc[m][1];
    }
  }
}

__global__ void __launch_bounds__(256) LoopWorkspaceCombineTiledKernel(
    const float* __restrict__ anchor, const float* __restrict__ ns,
    const float* __restrict__ rms_a, const float* __restrict__ tmp,
    const float* __restrict__ entry_b, const float* __restrict__ gs_eff,
    const float* __restrict__ gm_eff, float* __restrict__ r_out, int out_ld, int n_tok, int rank) {
  __shared__ float sT[64][33];
  __shared__ float sB[32][33];
  const int tid = threadIdx.x;
  const int n0 = blockIdx.x * 32;
  const int t0 = blockIdx.y * 64;
  const int tx = tid & 15;
  const int ty = tid >> 4;
  const int lk = tid & 31;
  const int lr0 = tid >> 5;
  float acc[4][2] = {{0.f, 0.f}, {0.f, 0.f}, {0.f, 0.f}, {0.f, 0.f}};

  for (int k0 = 0; k0 < rank; k0 += 32) {
    const int k = k0 + lk;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int lr = lr0 + i * 8;
      const int t = t0 + lr;
      sT[lr][lk] = (t < n_tok && k < rank) ? tmp[(size_t)t * (size_t)rank + (size_t)k] : 0.f;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int lr = lr0 + i * 8;
      const int n = n0 + lr;
      sB[lr][lk] = (n < kWide && k < rank) ? entry_b[(size_t)n * (size_t)rank + (size_t)k] : 0.f;
    }
    __syncthreads();
#pragma unroll 4
    for (int kk = 0; kk < 32; ++kk) {
      const float b0 = sB[tx][kk];
      const float b1 = sB[tx + 16][kk];
#pragma unroll
      for (int m = 0; m < 4; ++m) {
        const float tv = sT[ty + m * 16][kk];
        acc[m][0] = __fmaf_rn(tv, b0, acc[m][0]);
        acc[m][1] = __fmaf_rn(tv, b1, acc[m][1]);
      }
    }
    __syncthreads();
  }
  const int o0 = n0 + tx;
  const int o1 = o0 + 16;
  const int c0 = o0 / kHidden;
  const int c1 = o1 / kHidden;
  const float gs0 = o0 < kWide ? gs_eff[o0] : 0.f;
  const float gm0 = o0 < kWide ? gm_eff[o0] : 0.f;
  const float gs1 = o1 < kWide ? gs_eff[o1] : 0.f;
  const float gm1 = o1 < kWide ? gm_eff[o1] : 0.f;
#pragma unroll
  for (int m = 0; m < 4; ++m) {
    const int t = t0 + ty + m * 16;
    if (t >= n_tok) continue;
    if (o0 < kWide) {
      const size_t cidx = (size_t)t * kWide + (size_t)o0;
      const float a = anchor[cidx];
      const float s_hat = ns[cidx] * rms_a[(size_t)t * kStreams + (size_t)c0];
      r_out[(size_t)t * (size_t)out_ld + (size_t)o0] = a + gs0 * (s_hat - a) + gm0 * acc[m][0];
    }
    if (o1 < kWide) {
      const size_t cidx = (size_t)t * kWide + (size_t)o1;
      const float a = anchor[cidx];
      const float s_hat = ns[cidx] * rms_a[(size_t)t * kStreams + (size_t)c1];
      r_out[(size_t)t * (size_t)out_ld + (size_t)o1] = a + gs1 * (s_hat - a) + gm1 * acc[m][1];
    }
  }
}

#endif  // !MODULAR_SKIP_SHARED_GLOBALS

}  // namespace crucible
