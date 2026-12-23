// Non-EXL3 operators of the Qwen3.8-Flash-Next forward pass. Row r of a
// forward is absolute position pos0 + r of one sequence.
#pragma once

#include "../gfx1151/common.h"
#include "../exl3/exl3.h"
#include "cache_storage.h"
#include "gdn_pend.h"
#include "gdn_state_bf16.h"
#include "moe_routing_config.h"
#include "nonfinite_probe.h"
#include "packed_state.h"
#include "ple_args.h"
#include "rope_tables.h"
#ifndef MODULAR_SKIP_SHARED_GLOBALS
#include "../gfx1151/huffman_bf16_gemv.cuh"
#include "ple_row_codec.h"
#endif

namespace crucible {

#ifndef MODULAR_SKIP_SHARED_GLOBALS
// ---- embedding ---------------------------------------------------------------

__global__ void EmbedKernel(const uint16_t* __restrict__ table, const int* __restrict__ tokens,
                            float* __restrict__ H, int ldh = kWide) {
  const int r = blockIdx.y;
  const int d = blockIdx.x * blockDim.x + threadIdx.x;
  const float e = Bf16(table[(size_t)tokens[r] * kHidden + d]);
#pragma unroll
  for (int s = 0; s < kStreams; ++s) H[(size_t)r * ldh + s * kHidden + d] = e;
}

__global__ void EmbedFp16Kernel(const uint16_t* __restrict__ table, const int* __restrict__ tokens,
                                uint16_t* __restrict__ H, int ldh = kWide) {
  const int r = blockIdx.y;
  const int d = blockIdx.x * blockDim.x + threadIdx.x;
  const uint16_t e = Fp16FromFloat(Bf16(table[(size_t)tokens[r] * kHidden + d]));
#pragma unroll
  for (int s = 0; s < kStreams; ++s) H[(size_t)r * ldh + s * kHidden + d] = e;
}

__global__ void __launch_bounds__(256) Fp16RowsToFp32Kernel(const uint16_t* __restrict__ src, int lds,
                                                            float* __restrict__ dst, int ldd, int rows) {
  const int r = blockIdx.y;
  const int c = (blockIdx.x * 256 + threadIdx.x) * 4;
  if (r >= rows || c >= kWide) return;
  const uint2 raw = *reinterpret_cast<const uint2*>(src + (size_t)r * lds + c);
  float4 out;
  Fp16Unpack2(raw.x, out.x, out.y);
  Fp16Unpack2(raw.y, out.z, out.w);
  *reinterpret_cast<float4*>(dst + (size_t)r * ldd + c) = out;
}

// ---- dense fp16 matvec: y[r][o] = W[o] . x[r] ---------------------------------

// I = kHidden: each lane streams (kHidden / 256) x 16 B of its row, all issued up front.
template <int R>
__global__ void __launch_bounds__(256) DenseGemvKernel(const __half* __restrict__ W, int O,
                                                       const float* __restrict__ x, int ldx,
                                                       float* __restrict__ y, int ldy) {
  PublishWeights(W);
  const int o = blockIdx.x * 8 + (threadIdx.x >> 5);
  if (o >= O) return;
  const int lane = threadIdx.x & 31;
  const __half* w = W + (size_t)o * kHidden + lane * 8;
  constexpr int KSteps = kHidden / 256;
  static_assert(kHidden % 256 == 0);
  uint4 raw[KSteps];
#pragma unroll
  for (int k = 0; k < KSteps; ++k) raw[k] = LoadNT(w + k * 256);
  float acc[R];
#pragma unroll
  for (int r = 0; r < R; ++r) acc[r] = 0.f;
  if constexpr (R >= 3) {
    constexpr int D = KSteps > 7 ? 7 : (KSteps - 1);
    float4 a[KSteps][R], b[KSteps][R];
    auto load_x = [&](int k) {
#pragma unroll
      for (int r = 0; r < R; ++r) {
        const float4* xr = reinterpret_cast<const float4*>(x + (size_t)r * ldx + k * 256 + lane * 8);
        a[k][r] = xr[0];
        b[k][r] = xr[1];
      }
    };
#pragma unroll
    for (int k = 0; k < D; ++k) load_x(k);
#pragma unroll
    for (int k = 0; k < KSteps; ++k) {
      if (k + D < KSteps) load_x(k + D);
      // The empty asm makes raw[k] appear here, so its 8 halves unpack in step k, not all at the top.
      asm volatile("" : "+v"(raw[k].x), "+v"(raw[k].y), "+v"(raw[k].z), "+v"(raw[k].w));
      const __half* h = reinterpret_cast<const __half*>(&raw[k]);
#pragma unroll
      for (int r = 0; r < R; ++r) {
        acc[r] += __half2float(h[0]) * a[k][r].x + __half2float(h[1]) * a[k][r].y + __half2float(h[2]) * a[k][r].z +
                  __half2float(h[3]) * a[k][r].w + __half2float(h[4]) * b[k][r].x + __half2float(h[5]) * b[k][r].y +
                  __half2float(h[6]) * b[k][r].z + __half2float(h[7]) * b[k][r].w;
        // Each row's sum ends in step k (10.1 kept rows 1 and 2 to the end, with 160 VGPR of activations live).
        asm volatile("" : "+v"(acc[r]));
      }
      __builtin_amdgcn_sched_barrier(0);
    }
  } else {
#pragma unroll
    for (int k = 0; k < KSteps; ++k) {
      const __half* h = reinterpret_cast<const __half*>(&raw[k]);
#pragma unroll
      for (int r = 0; r < R; ++r) {
        const float4* xr = reinterpret_cast<const float4*>(x + (size_t)r * ldx + k * 256 + lane * 8);
        const float4 a = xr[0], b = xr[1];
        acc[r] += __half2float(h[0]) * a.x + __half2float(h[1]) * a.y + __half2float(h[2]) * a.z +
                  __half2float(h[3]) * a.w + __half2float(h[4]) * b.x + __half2float(h[5]) * b.y +
                  __half2float(h[6]) * b.z + __half2float(h[7]) * b.w;
      }
    }
  }
#pragma unroll
  for (int r = 0; r < R; ++r) {
    const float v = WaveSum(acc[r]);
    if (lane == 0) y[(size_t)r * ldy + o] = v;
  }
}

// ---- hyper-connection read (gated residual) ----------------------------------
//
// fn = [down; inject] * (1 + hc_norm), folded fp16 [M][10240] (ExLlamaV3's fused
// form). Since N[s] = H[s] * inv_rms[s] * (1 + w[s]), fn . N splits into
// per-stream dots of fn with the RAW streams scaled by inv_rms afterwards, so
// the norm needs no separate pass.
//   dots[r][m][s] = sum_d fn[m][s*D + d] * H[r][s][d]    (m < M)
//   ss[r][s]      = sum_d H[r][s][d]^2                   (waves M..M+3)

// One wave per (row m, stream s): 2560 halves = 10 x 16 B per lane, all
// issued before any math so each wave keeps 160 B per lane in flight.
// Waves with m == M compute the per-stream sum of squares instead.
template <int R>
__global__ void __launch_bounds__(256) HcDotsKernel(const __half* __restrict__ fn, int M,
                                                    const float* __restrict__ H,
                                                    float* __restrict__ dots,
                                                    float* __restrict__ ss) {
  if constexpr (R <= 2) PublishWeights(fn);
  const int w = blockIdx.x * 8 + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  const int m = w >> 2, s = w & 3;
  if (m > M) return;
  if (m == M) {
    for (int r = 0; r < R; ++r) {
      const float* h = H + ((size_t)r * kStreams + s) * kHidden;
      float a = 0.f;
      for (int d = lane; d < kHidden; d += 32) a += h[d] * h[d];
      a = WaveSum(a);
      if (lane == 0) ss[r * kStreams + s] = a;
    }
    return;
  }
  const __half* wp = fn + (size_t)m * kWide + s * kHidden + lane * 8;
  constexpr int KSteps = kHidden / 256;
  uint4 raw[KSteps];
#pragma unroll
  for (int k = 0; k < KSteps; ++k) raw[k] = LoadNT(wp + k * 256);
  float acc[R];
#pragma unroll
  for (int r = 0; r < R; ++r) acc[r] = 0.f;
  if constexpr (R >= 3) {
    constexpr int D = KSteps > 5 ? 5 : (KSteps - 1);
    float4 a[KSteps][R], b[KSteps][R];
    auto load_h = [&](int k) {
#pragma unroll
      for (int r = 0; r < R; ++r) {
        const float4* hr = reinterpret_cast<const float4*>(H + (size_t)r * kWide + s * kHidden + k * 256 + lane * 8);
        a[k][r] = hr[0];
        b[k][r] = hr[1];
      }
    };
#pragma unroll
    for (int k = 0; k < D; ++k) load_h(k);
#pragma unroll
    for (int k = 0; k < KSteps; ++k) {
      if (k + D < KSteps) load_h(k + D);
      asm volatile("" : "+v"(raw[k].x), "+v"(raw[k].y), "+v"(raw[k].z), "+v"(raw[k].w));
      const __half* hw = reinterpret_cast<const __half*>(&raw[k]);
      float wf[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) wf[i] = __half2float(hw[i]);
#pragma unroll
      for (int r = 0; r < R; ++r) {
        acc[r] += wf[0] * a[k][r].x + wf[1] * a[k][r].y + wf[2] * a[k][r].z + wf[3] * a[k][r].w +
                  wf[4] * b[k][r].x + wf[5] * b[k][r].y + wf[6] * b[k][r].z + wf[7] * b[k][r].w;
        asm volatile("" : "+v"(acc[r]));
      }
      __builtin_amdgcn_sched_barrier(0);
    }
  } else {
#pragma unroll
    for (int k = 0; k < KSteps; ++k) {
      const __half* hw = reinterpret_cast<const __half*>(&raw[k]);
      float wf[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) wf[i] = __half2float(hw[i]);
#pragma unroll
      for (int r = 0; r < R; ++r) {
        const float4* hr =
            reinterpret_cast<const float4*>(H + (size_t)r * kWide + s * kHidden + k * 256 + lane * 8);
        const float4 a = hr[0], b = hr[1];
        acc[r] += wf[0] * a.x + wf[1] * a.y + wf[2] * a.z + wf[3] * a.w + wf[4] * b.x + wf[5] * b.y +
                  wf[6] * b.z + wf[7] * b.w;
      }
    }
  }
#pragma unroll
  for (int r = 0; r < R; ++r) {
    const float v = WaveSum(acc[r]);
    if (lane == 0) dots[((size_t)r * M + m) * kStreams + s] = v;
  }
  if constexpr (R == 3) PublishWeights(fn);
}

// mixed[r][d] = mean_s sigmoid(up[s*D+d] . t[r]) * N[r][s][d], with
// t = SiLU((down . N) / 4) rebuilt per block from the dots. One wave per d,
// 8 lanes per stream row of `up` (320 halves = 5 chunks of 8 per lane).
// Block 0 also writes the inject gates when M > kRank.
template <int R>
__global__ void __launch_bounds__(256) HcMixKernel(const __half* __restrict__ up,
                                                   const float* __restrict__ w1,
                                                   const float* __restrict__ dots, int M,
                                                   const float* __restrict__ ss,
                                                   const float* __restrict__ H,
                                                   float* __restrict__ mixed,
                                                   float* __restrict__ post) {
  PublishWeights(up);
  __shared__ float t[R][kRank];
  __shared__ float inv[R][kStreams];
  if (threadIdx.x < R * kStreams) {
    const int r = threadIdx.x / kStreams, s = threadIdx.x % kStreams;
    inv[r][s] = rsqrtf(ss[r * kStreams + s] / kHidden + kEps);
  }
  __syncthreads();
  for (int i = threadIdx.x; i < R * kRank; i += blockDim.x) {
    const int r = i / kRank, m = i % kRank;
    const float* dm = dots + ((size_t)r * M + m) * kStreams;
    float a = 0.f;
#pragma unroll
    for (int s = 0; s < kStreams; ++s) a += inv[r][s] * dm[s];
    t[r][m] = Silu(a / kStreams);
  }
  if (blockIdx.x == 0 && post != nullptr && threadIdx.x < R * kStreams) {
    const int r = threadIdx.x / kStreams, s = threadIdx.x % kStreams;
    const float* dm = dots + ((size_t)r * M + kRank + s) * kStreams;
    float a = 0.f;
#pragma unroll
    for (int s2 = 0; s2 < kStreams; ++s2) a += inv[r][s2] * dm[s2];
    post[r * kStreams + s] = 2.f * Sigmoid(a / kStreams);
  }
  __syncthreads();
  const int lane = threadIdx.x & 31;
  const int s = lane >> 3, li = lane & 7;
  const int d0 = (blockIdx.x * 8 + (threadIdx.x >> 5)) * 2;
  constexpr int RSteps = kRank / 64;
  static_assert(kRank % 64 == 0);
  uint4 raw[2][RSteps];
#pragma unroll
  for (int e = 0; e < 2; ++e) {
    const __half* w = up + ((size_t)s * kHidden + d0 + e) * kRank + li * 8;
#pragma unroll
    for (int k = 0; k < RSteps; ++k) raw[e][k] = LoadNT(w + k * 64);
  }
#pragma unroll
  for (int e = 0; e < 2; ++e) {
    const int d = d0 + e;
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.f;
#pragma unroll
    for (int k = 0; k < RSteps; ++k) {
      const __half* hw = reinterpret_cast<const __half*>(&raw[e][k]);
      const int c = k * 64 + li * 8;
#pragma unroll
      for (int r = 0; r < R; ++r)
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[r] += __half2float(hw[i]) * t[r][c + i];
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
      float g = acc[r];
      g += __shfl_xor(g, 1);
      g += __shfl_xor(g, 2);
      g += __shfl_xor(g, 4);
      const size_t hi = ((size_t)r * kStreams + s) * kHidden + d;
      float v = Sigmoid(g) * H[hi] * inv[r][s] * w1[s * kHidden + d];
      v += __shfl_xor(v, 8);
      v += __shfl_xor(v, 16);
      if (lane == 0) mixed[(size_t)r * kHidden + d] = RoundH(v / kStreams);
    }
  }
}

// 0-ULP Wave32 BF16 Huffman-in-LDS HC read (non-INT8 exact-F16 sites where fn and up pass 0-ULP F16->BF16).
// fn_huff stores [M * kStreams, kHidden] row-major (row = m * kStreams + s); trailing kStreams waves compute ss.
template <int R_MAX>
__global__ void __launch_bounds__(128) HcHuffmanDotsKernel(huff_bf16::Bf16HuffmanDeviceView fn_huff, int M,
                                                           const float* __restrict__ H, float* __restrict__ dots,
                                                           float* __restrict__ ss, int R) {
  constexpr bool kExact = (R_MAX <= 4);
  __shared__ uint32_t lds_lut[huff_bf16::kBf16LutEntries];
  for (int i = threadIdx.x; i < huff_bf16::kBf16LutEntries; i += blockDim.x) lds_lut[i] = fn_huff.lut_u32[i];
  __syncthreads();

  const int lane = threadIdx.x & 31;
  const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
  const int row = blockIdx.x * 4 + wave;
  const int total_fn = M * kStreams;
  if (row >= total_fn + kStreams) return;

  if (row >= total_fn) {
    const int s = row - total_fn;
    for (int r = 0; r < R; ++r) {
      float sq = 0.f;
      const float* hr = H + static_cast<size_t>(r) * kWide + static_cast<size_t>(s) * kHidden;
      for (int c = lane * 4; c < kHidden; c += 128) {
        const float4 v = *reinterpret_cast<const float4*>(hr + c);
        sq = fmaf(v.x, v.x, sq);
        sq = fmaf(v.y, v.y, sq);
        sq = fmaf(v.z, v.z, sq);
        sq = fmaf(v.w, v.w, sq);
      }
      sq = WaveSum(sq);
      if (lane == 0) ss[r * kStreams + s] = sq;
    }
    return;
  }

  const int m = row / kStreams;
  const int s = row % kStreams;
  const int n_chunks = kHidden >> 8;
  const uint32_t* sm_row = fn_huff.sm_u32x2 + static_cast<size_t>(row) * static_cast<size_t>(n_chunks) * 64;
  const uint32_t w0 = __builtin_amdgcn_readfirstlane(fn_huff.sb_word_off[row]);

  huff_bf16::WaveBitReader br;
  br.Init(fn_huff.huff_words, fn_huff.huff_total_bytes, w0, lane);

  float acc[R_MAX];
#pragma unroll
  for (int r = 0; r < R_MAX; ++r) acc[r] = 0.f;

  const float* H_s = H + static_cast<size_t>(s) * kHidden;
  for (int g = 0; g < n_chunks; ++g) {
    const huff_bf16::U32x2 sm2 = huff_bf16::LoadSmU32x2NT(sm_row + (static_cast<size_t>(g) * 32 + lane) * 2);
    const int k_base = g * huff_bf16::kBf16ChunkWeights + lane * 8;
    br.Refill();
    {
      const float w0v = huff_bf16::ReconstructBf16F32<0x00000404u>(sm2.x, br.NextEntryS1(lds_lut));
      const float w1v = huff_bf16::ReconstructBf16F32<0x01010404u>(sm2.x, br.NextEntryS1(lds_lut));
      huff_bf16::AccumPair<R_MAX, false, kExact>(w0v, w1v, H_s, kWide, k_base + 0, R, acc);
    }
    br.Refill();
    {
      const float w2v = huff_bf16::ReconstructBf16F32<0x02020404u>(sm2.x, br.NextEntryS1(lds_lut));
      const float w3v = huff_bf16::ReconstructBf16F32<0x03030404u>(sm2.x, br.NextEntryS1(lds_lut));
      huff_bf16::AccumPair<R_MAX, false, kExact>(w2v, w3v, H_s, kWide, k_base + 2, R, acc);
    }
    br.Refill();
    {
      const float w4v = huff_bf16::ReconstructBf16F32<0x00000404u>(sm2.y, br.NextEntryS1(lds_lut));
      const float w5v = huff_bf16::ReconstructBf16F32<0x01010404u>(sm2.y, br.NextEntryS1(lds_lut));
      huff_bf16::AccumPair<R_MAX, false, kExact>(w4v, w5v, H_s, kWide, k_base + 4, R, acc);
    }
    br.Refill();
    {
      const float w6v = huff_bf16::ReconstructBf16F32<0x02020404u>(sm2.y, br.NextEntryS1(lds_lut));
      const float w7v = huff_bf16::ReconstructBf16F32<0x03030404u>(sm2.y, br.NextEntryS1(lds_lut));
      huff_bf16::AccumPair<R_MAX, false, kExact>(w6v, w7v, H_s, kWide, k_base + 6, R, acc);
    }
  }

  for (int r = 0; r < R_MAX; ++r) {
    if constexpr (!kExact) {
      if (r >= R) break;
    }
    const float v = WaveSum(acc[r]);
    if (lane == 0) dots[(static_cast<size_t>(r) * M + m) * kStreams + s] = v;
  }
}

__global__ void __launch_bounds__(256) HcHuffmanPrepMixKernel(const float* __restrict__ dots, int M,
                                                              const float* __restrict__ ss, int R,
                                                              float* __restrict__ inv_out, float* __restrict__ t_out,
                                                              float* __restrict__ post) {
  const int r = blockIdx.x;
  if (r >= R) return;
  __shared__ float inv_s[kStreams];
  if (threadIdx.x < kStreams) {
    const float iv = rsqrtf(ss[r * kStreams + threadIdx.x] / kHidden + kEps);
    inv_s[threadIdx.x] = iv;
    inv_out[r * kStreams + threadIdx.x] = iv;
  }
  __syncthreads();
  for (int m = threadIdx.x; m < kRank; m += blockDim.x) {
    const float* dm = dots + (static_cast<size_t>(r) * M + m) * kStreams;
    float a = 0.f;
#pragma unroll
    for (int s = 0; s < kStreams; ++s) a += inv_s[s] * dm[s];
    t_out[static_cast<size_t>(r) * kRank + m] = Silu(a / kStreams);
  }
  if (post != nullptr && threadIdx.x < kStreams) {
    const float* dm = dots + (static_cast<size_t>(r) * M + kRank + threadIdx.x) * kStreams;
    float a = 0.f;
#pragma unroll
    for (int s = 0; s < kStreams; ++s) a += inv_s[s] * dm[s];
    post[r * kStreams + threadIdx.x] = 2.f * Sigmoid(a / kStreams);
  }
}

__global__ void __launch_bounds__(256) HcHuffmanFinishMixKernel(const float* __restrict__ g_buf,
                                                                const float* __restrict__ inv_in,
                                                                const float* __restrict__ w1,
                                                                const float* __restrict__ H, int R,
                                                                float* __restrict__ mixed) {
  const int d = blockIdx.x * 256 + threadIdx.x;
  const int r = blockIdx.y;
  if (d >= kHidden || r >= R) return;
  float sum = 0.f;
#pragma unroll
  for (int s = 0; s < kStreams; ++s) {
    const size_t idx = static_cast<size_t>(r) * kWide + static_cast<size_t>(s) * kHidden + d;
    sum += Sigmoid(g_buf[idx]) * H[idx] * inv_in[r * kStreams + s] * w1[s * kHidden + d];
  }
  mixed[static_cast<size_t>(r) * kHidden + d] = RoundH(sum / kStreams);
}

inline void LaunchHcHuffmanDots(const huff_bf16::Bf16HuffmanDeviceView& fn_huff, int M, const float* H,
                                float* dots, float* ss, int R, hipStream_t stream = nullptr) {
  const int blocks = ((M + 1) * kStreams + 3) / 4;
  for (int r0 = 0; r0 < R; r0 += 16) {
    const int n = (R - r0 < 16) ? (R - r0) : 16;
    const float* hc = H + static_cast<size_t>(r0) * kWide;
    float* dc = dots + static_cast<size_t>(r0) * M * kStreams;
    float* sc = ss + static_cast<size_t>(r0) * kStreams;
    if (n == 1) HcHuffmanDotsKernel<1><<<blocks, 128, 0, stream>>>(fn_huff, M, hc, dc, sc, n);
    else if (n == 2) HcHuffmanDotsKernel<2><<<blocks, 128, 0, stream>>>(fn_huff, M, hc, dc, sc, n);
    else if (n == 3) HcHuffmanDotsKernel<3><<<blocks, 128, 0, stream>>>(fn_huff, M, hc, dc, sc, n);
    else if (n == 4) HcHuffmanDotsKernel<4><<<blocks, 128, 0, stream>>>(fn_huff, M, hc, dc, sc, n);
    else if (n <= 8) HcHuffmanDotsKernel<8><<<blocks, 128, 0, stream>>>(fn_huff, M, hc, dc, sc, n);
    else HcHuffmanDotsKernel<16><<<blocks, 128, 0, stream>>>(fn_huff, M, hc, dc, sc, n);
  }
}

inline void LaunchHcHuffmanMix(const huff_bf16::Bf16HuffmanDeviceView& up_huff, const float* w1, const float* dots,
                               int M, const float* ss, const float* H, int R, float* mixed, float* post,
                               float* inv_buf, float* t_buf, float* g_buf, hipStream_t stream = nullptr) {
  HcHuffmanPrepMixKernel<<<R, 256, 0, stream>>>(dots, M, ss, R, inv_buf, t_buf, post);
  huff_bf16::LaunchBf16HuffmanGemv(up_huff, t_buf, kRank, g_buf, kWide, nullptr, R, false, false, kWide, kStreams,
                                   R > 4, stream);
  HcHuffmanFinishMixKernel<<<dim3((kHidden + 255) / 256, R), 256, 0, stream>>>(g_buf, inv_buf, w1, H, R, mixed);
}

#endif  // MODULAR_SKIP_SHARED_GLOBALS

// ---- Gated DeltaNet ------------------------------------------------------------

struct GdnArgs {
  const float* qkv;   // [R][10240] raw projection
  const float* z;     // [R][6144]
  const float* x;     // [R][2560] mixed input, for the a/b projections
  const __half* ab;   // [96][2560]: rows 0..47 a, 48..95 b
  const float* conv;  // [10240][4]
  const float* A_log;
  const float* dt_bias;
  const float* gamma;     // [128] direct gamma
  float* hist;            // [16][10240] raw qkv ring, slot = pos & 15
  float* state;           // [48][128 key][128 value] fp32
  const __half* suh_out;  // [6144] out_proj input scale
  __half* xh_out;         // [R][6144] transformed out_proj input
  float* pend;            // [48][kMaxRows][kPend] speculative rows: khat, v, decay, beta
  int pos0, R;
  int replay;             // pending rows of the previous forward to fold in first
  int commit;             // rows of this forward whose state update is certain
  int pack_rows = 0, pack_off = 0;  // prefill: xh_out in the packed GEMM layout
  const float* ab_delta = nullptr;  // optional [R][96] LoRA delta for in_proj_a (0..47) and in_proj_b (48..95)
  float* hist_side = nullptr;       // optional [3][kGdnQkvWidth] side buffer for solo span rows 13..15
};

// Out-projection input index: row-major [R][6144], or (pack_rows > 0) the
// packed GEMM layout [384][pack_rows][16] at row pack_off + r.
__host__ __device__ __forceinline__ size_t OutProjIndex(int r, int c, int pack_rows, int pack_off) {
  return pack_rows ? ((size_t)(c >> 4) * pack_rows + pack_off + r) * 16 + (c & 15)
                   : (size_t)r * kMixerOutWidth + c;
}

constexpr int kPend = 258;

#ifndef MODULAR_SKIP_SHARED_GLOBALS
// One block per value head, two threads per state column: thread t owns
// column j = t % 128, rows [64 hf, 64 hf + 64) with hf = t / 128, so the
// column half stays in 64 registers without spilling.
__device__ __forceinline__ GdnArgs GdnRowArgs(GdnArgs a, unsigned) { return a; }
template <size_t N>
__device__ __forceinline__ GdnArgs GdnRowArgs(PackedStateArgs<GdnArgs, N> a, unsigned row) {
  return a.rows[row];
}

// The arguments of GdnKernel for a pass that writes or reads more than kMaxRows pending rows (WidePend,
// gdn_pend.h): the same fields, but rows 8..15 of a.pend are in a second part (SpanPendRow). A type of its
// own keeps the names and the code of the default GdnKernel instances those of trunk.
struct GdnSpanArgs { GdnArgs a; };
struct GdnSpanPackedArgs { PackedStateArgs<GdnArgs, kMaxStreams> p; };
// Wrapper arg types for SiLU output gate (Qwen4-27B dense when output_gate_type is "silu").
// Separate wrapper types keep GdnKernel's default symbols and ISA unchanged for Flash-Next and Qwen4-35B-A3B.
struct GdnSiluArgs { GdnArgs a; };
struct GdnSiluPackedArgs { PackedStateArgs<GdnArgs, kMaxStreams> p; };
__device__ __forceinline__ GdnArgs GdnRowArgs(GdnSpanArgs a, unsigned) { return a.a; }
__device__ __forceinline__ GdnArgs GdnRowArgs(GdnSpanPackedArgs a, unsigned row) { return a.p.rows[row]; }
__device__ __forceinline__ GdnArgs GdnRowArgs(GdnSiluArgs a, unsigned) { return a.a; }
__device__ __forceinline__ GdnArgs GdnRowArgs(GdnSiluPackedArgs a, unsigned row) { return a.p.rows[row]; }
template <class Args> inline constexpr int kGdnPendRows = kMaxRows;
template <> inline constexpr int kGdnPendRows<GdnSpanArgs> = 2 * kMaxRows;
template <> inline constexpr int kGdnPendRows<GdnSpanPackedArgs> = 2 * kMaxRows;
// The offset of pending row `row` of head `head` in a.pend.
template <class Args>
__device__ __forceinline__ size_t GdnPendAt(int head, int row) {
  if constexpr (kGdnPendRows<Args> == kMaxRows) return ((size_t)head * kMaxRows + row) * kPend;
  else return SpanPendRow(kGdnHeads, head, row) * kPend;
}
template <class Args> inline constexpr bool kGdnSiluGate = false;
template <> inline constexpr bool kGdnSiluGate<GdnSiluArgs> = true;
template <> inline constexpr bool kGdnSiluGate<GdnSiluPackedArgs> = true;

template <int CACHE = 0, bool STREAM_STORE = false, class Args = GdnArgs, class StateT = float>
__global__ void __launch_bounds__(256) GdnKernel(Args args) {
  static_assert(sizeof(StateT) == sizeof(float) || sizeof(StateT) == sizeof(uint16_t));
  constexpr bool kBf16State = sizeof(StateT) == sizeof(uint16_t);
  const GdnArgs a = GdnRowArgs(args, blockIdx.y);
  PublishWeights(a.ab);
  __shared__ float qs[128], ks[128], red[8], ob[128], part[2][128];
  const int h = blockIdx.x, t = threadIdx.x, j = t & 127, hf = t >> 7, kh = h / kGdnVPerK;
  const int chq = kh * kGdnDim + j, chk = kGdnKeyWidth + kh * kGdnDim + j, chv = 2 * kGdnKeyWidth + h * kGdnDim + j;
  float S[64];
  StateT* const st_head = reinterpret_cast<StateT*>(a.state) + (size_t)h * 128 * 128;
  StateT* const st = st_head + (size_t)hf * 64 * 128;
  const auto state_rs =
      StreamRsrc(reinterpret_cast<const uint32_t*>(st_head), 128 * 128 * (kBf16State ? 2u : 4u));
  if constexpr (kBf16State) {
    GdnBf16x8* const st_u4 = reinterpret_cast<GdnBf16x8*>(st_head) + (size_t)hf * 8 * 128;
    const int hf_s = __builtin_amdgcn_readfirstlane(hf);
    const int jo = j * 16;
    GdnBf16x8 raw[8];
#pragma unroll
    for (int g = 0; g < 8; ++g) {
      if constexpr (CACHE == 0) {
        raw[g] = st_u4[g * 128 + j];
      } else {
        raw[g] = __builtin_amdgcn_raw_buffer_load_b128(state_rs, jo + (g & 1) * 2048,
                                                       (hf_s * 4 + (g >> 1)) * 4096, CACHE);
      }
    }
#pragma unroll
    for (int g = 0; g < 8; ++g) UnpackBf16x8(raw[g], S + g * 8);
  } else {
#pragma unroll
    for (int i = 0; i < 64; ++i) {
      if constexpr (CACHE == 0) {
        S[i] = st[i * 128 + j];
      } else {
        S[i] = __uint_as_float(__builtin_amdgcn_raw_buffer_load_b32(
            state_rs, ((hf * 64 + i) * 128 + j) * 4, 0, CACHE));
      }
    }
  }
  const float A = -__expf(a.A_log[h]), dtb = a.dt_bias[h];
  const float g = a.gamma[j];
  // Lazy commit: accepted draft rows of the previous forward replay the exact
  // update they computed there, so rollback costs no state traffic and the
  // committed state is bitwise what serial decoding would hold.
  for (int i = 0; i < a.replay; ++i) {
    const float* pe = a.pend + GdnPendAt<Args>(h, i);
    if (t < 128) ks[t] = pe[t];
    __syncthreads();
    const float decay = pe[256], beta = pe[257], cv = pe[128 + j];
    const float* kq = ks + hf * 64;
    float mem = 0.f;
#pragma unroll
    for (int ii = 0; ii < 64; ++ii) {
      S[ii] *= decay;
      mem += S[ii] * kq[ii];
    }
    part[hf][j] = mem;
    __syncthreads();
    const float delta = beta * (cv - (part[0][j] + part[1][j]));
#pragma unroll
    for (int ii = 0; ii < 64; ++ii) S[ii] += kq[ii] * delta;
    __syncthreads();
    // Match serial R=1 DRAM round-trip quantization after every replayed row (Gate 3 invariance).
    // Placed after __syncthreads() so kq/delta are dead and peak VGPR pressure stays unchanged.
    if constexpr (kBf16State) {
#pragma unroll
      for (int ii = 0; ii < 64; ii += 4) {
#pragma unroll
        for (int e = 0; e < 4; ++e) S[ii + e] = RoundBf16Rne(S[ii + e]);
#if defined(__clang_major__) && __clang_major__ >= 24
        // Keep RoundBf16Rne live ranges inside each 4-element group so clang 24 does not
        // interleave them with kq[64] across the replay loop edge (198 -> <=168 VGPRs, 7 -> 9 waves).
        asm volatile("" : "+v"(S[ii]), "+v"(S[ii + 1]), "+v"(S[ii + 2]), "+v"(S[ii + 3]));
#endif
        __builtin_amdgcn_sched_barrier(0);
      }
    }
  }
  for (int r = 0; r < a.R; ++r) {
    const int p = a.pos0 + r;
    auto tap = [&](int ch, int back) -> float {
      const int rr = r - back;
      if (rr >= 0) return a.qkv[(size_t)rr * kGdnQkvWidth + ch];
      if (p - back < 0) return 0.f;
      return a.hist[(size_t)((p - back) & 15) * kGdnQkvWidth + ch];
    };
    auto conv = [&](int ch) {
      const float* w = a.conv + (size_t)ch * 4;
      float c = 0.f;
#pragma unroll
      for (int u = 0; u < 4; ++u) c += w[u] * tap(ch, 3 - u);
      return Silu(c);
    };
    // Half 0 convolves the query channel, half 1 the key channel.
    const float cqk = conv(hf ? chk : chq);
    const float cv = conv(chv);
    float pa = 0.f, pb = 0.f;
    const float* xr = a.x + (size_t)r * kHidden;
    const __half* wa = a.ab + (size_t)h * kHidden;
    const __half* wb = a.ab + (size_t)(kGdnHeads + h) * kHidden;
    for (int i = t; i < kHidden; i += 256) {
      pa += __half2float(wa[i]) * xr[i];
      pb += __half2float(wb[i]) * xr[i];
    }
    const float sq = BlockSum<256>(hf ? 0.f : cqk * cqk, red);
    const float sk = BlockSum<256>(hf ? cqk * cqk : 0.f, red);
    pa = BlockSum<256>(pa, red);
    pb = BlockSum<256>(pb, red);
    if (a.ab_delta) {
      pa += a.ab_delta[(size_t)r * (2 * kGdnHeads) + h];
      pb += a.ab_delta[(size_t)r * (2 * kGdnHeads) + kGdnHeads + h];
    }
    if (hf) ks[j] = cqk * rsqrtf(sk + kEps);
    else qs[j] = cqk * rsqrtf(sq + kEps) * 0.08838834764831845f;  // l2norm, then 1/sqrt(128)
    __syncthreads();
    const float sp = pa + dtb;
    const float softplus = sp > 20.f ? sp : log1pf(expf(sp));
    const float decay = expf(A * softplus);
    const float beta = Sigmoid(pb);
    if (r >= a.commit) {
      float* pe = a.pend + GdnPendAt<Args>(h, r - a.commit);
      if (t < 128) {
        pe[t] = ks[t];
        pe[128 + t] = cv;
      }
      if (t == 0) {
        pe[256] = decay;
        pe[257] = beta;
      }
    }
    const float* kq = ks + hf * 64;
    const float* qq = qs + hf * 64;
    float mem = 0.f;
#pragma unroll
    for (int i = 0; i < 64; ++i) {
      S[i] *= decay;
      mem += S[i] * kq[i];
    }
    part[hf][j] = mem;
    __syncthreads();
    const float delta = beta * (cv - (part[0][j] + part[1][j]));
    __syncthreads();
    float y = 0.f;
#pragma unroll
    for (int i = 0; i < 64; ++i) {
      S[i] += kq[i] * delta;
      y += S[i] * qq[i];
    }
    part[hf][j] = y;
    if (r == a.commit - 1) {
      if constexpr (kBf16State) {
        GdnBf16x8* const st_u4 = reinterpret_cast<GdnBf16x8*>(st_head) + (size_t)hf * 8 * 128;
        const int hf_s = __builtin_amdgcn_readfirstlane(hf);
        const int jo = j * 16;
#pragma unroll
        for (int g = 0; g < 8; ++g) {
          const GdnBf16x8 packed = PackBf16x8Rne(S + g * 8);
          if constexpr (!STREAM_STORE) {
            st_u4[g * 128 + j] = packed;
          } else {
            __builtin_amdgcn_raw_buffer_store_b128(packed, state_rs, jo + (g & 1) * 2048,
                                                   (hf_s * 4 + (g >> 1)) * 4096, CACHE);
          }
        }
      } else {
#pragma unroll
        for (int i = 0; i < 64; ++i) {
          if constexpr (!STREAM_STORE) {
            st[i * 128 + j] = S[i];
          } else {
            __builtin_amdgcn_raw_buffer_store_b32(
                __float_as_uint(S[i]), state_rs, ((hf * 64 + i) * 128 + j) * 4, 0, CACHE);
          }
        }
      }
    }
    __syncthreads();
    y = part[0][j] + part[1][j];
    const float yy = BlockSum<256>(hf ? 0.f : y * y, red);
    if (hf == 0) {
      const float yn = y * rsqrtf(yy / 128.f + kEps) * g;
      float o;
      if constexpr (kGdnSiluGate<Args>) {
        o = yn * Silu(a.z[(size_t)r * kGdnValueWidth + h * 128 + j]);
      } else {
        o = yn * Sigmoid(a.z[(size_t)r * kGdnValueWidth + h * 128 + j]);
      }
#ifdef QWEN4_MODEL_TARGET
      if (!a.suh_out) {
        a.xh_out[(size_t)r * kGdnValueWidth + h * 128 + j] = __float2half(o);
      } else
#endif
      ob[j] = RoundH(RoundH(o) * __half2float(a.suh_out[h * 128 + j]));
    }
    __syncthreads();
#ifdef QWEN4_MODEL_TARGET
    const bool do_wht = a.suh_out && t < 32;
#else
    const bool do_wht = t < 32;
#endif
    if (do_wht) {
      float v[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) v[i] = ob[t * 4 + i];
      Wht128(v);
      __half* d = a.xh_out + (size_t)r * kGdnValueWidth + h * 128 + t * 4;
#pragma unroll
      for (int i = 0; i < 4; ++i) d[i] = __float2half(v[i] * kHadNorm);
    }
    __syncthreads();
    // Match serial R=1 DRAM round-trip quantization before the next row (Gates 2 & 3 invariance).
    // Placed after __syncthreads() at the end of the row when all row temporaries are dead.
    if constexpr (kBf16State) {
      if (r < a.R - 1) {
#pragma unroll
        for (int i = 0; i < 64; i += 4) {
#pragma unroll
          for (int e = 0; e < 4; ++e) S[i + e] = RoundBf16Rne(S[i + e]);
#if defined(__clang_major__) && __clang_major__ >= 24
          asm volatile("" : "+v"(S[i]), "+v"(S[i + 1]), "+v"(S[i + 2]), "+v"(S[i + 3]));
#endif
          __builtin_amdgcn_sched_barrier(0);
        }
      }
    }
  }
  // Ring slots of this forward never alias the three slots any block reads; rows >= 13 write to hist_side when set.
  if (hf == 0) {
    for (int r = 0; r < a.R; ++r) {
      float* hs = (a.hist_side && r >= 13)
                      ? (a.hist_side + (size_t)(r - 13) * kGdnQkvWidth)
                      : (a.hist + (size_t)((a.pos0 + r) & 15) * kGdnQkvWidth);
      const float* q = a.qkv + (size_t)r * kGdnQkvWidth;
      hs[chv] = q[chv];
      if (h % kGdnVPerK == 0) {
        hs[chq] = q[chq];
        hs[chk] = q[chk];
      }
    }
  }
}

#endif  // MODULAR_SKIP_SHARED_GLOBALS

// ---- QSA sparse attention -----------------------------------------------------

// The QSA geometry (heads, dims, RoPE, kSelBlocks) is in geometry.h.

struct QsaCache {
  __half* k = nullptr;        // [ctx][2][256] (kv_layout==0) or byte buffer [ctx][2][272] (kv_layout==1 or 5)
  __half* v = nullptr;        // [ctx][2][256] (kv_layout==0), [ctx][2][272] (kv_layout==1), or [ctx][2][160] (kv_layout==5)
  float* ik_raw = nullptr;    // [ctx][128], or a retained raw ring
  QsaPoolElem* ik_pool = nullptr;  // [ceil(ctx/128)] tiles of 4096 FP32 or BF16 elements (cache_storage.h)
  int raw_slots = 0;  // zero keeps the full-prefix layout
  bool pool_bf16 = kQsaPoolBf16;  // runtime pool element format (cache_storage.h)
  int kv_layout = kQsaKvLayoutFp16;  // 0: fp16 (512/512 B), 1: Q8_0-g32 (272/272 B), 5: Q8_0 K / Q4_1 V (272/160 B)
  const QsaPagedLayerSegs* paged_segs = nullptr;  // non-null => chunked dynamic paged GPU KV segments
  const int32_t* page_ids = nullptr;              // device page table [logical_pages], encoded `(seg << 8) | loc`
};

// Zero-udiv bitshift addressing for chunked dynamic paged QSA KV segments.
// The unit of a pool load in the score kernels: one FP32 dim, or one word of two BF16 dims (CRUCIBLE_QSA_POOL_BF16).
// Parameterized on PoolBf16 so host launch sites dispatch FP32 vs BF16 once per kernel with zero hot-loop branch.
template <bool PoolBf16>
using QsaPoolWordOf = std::conditional_t<PoolBf16, uint32_t, float>;
using QsaPoolWord = QsaPoolWordOf<kQsaPoolBf16>;

template <bool PoolBf16>
__device__ __forceinline__ QsaPoolWordOf<PoolBf16> QsaPoolLoadWordOf(const void* pool, int b, int d) {
  if constexpr (PoolBf16) {
    return reinterpret_cast<const uint32_t*>(pool)[QsaPoolWordOffsetOf<true>(b, d)];
  } else {
    return reinterpret_cast<const float*>(pool)[QsaPoolOffsetOf<false>(b, d)];
  }
}
template <bool PoolBf16>
__device__ __forceinline__ QsaPoolWordOf<PoolBf16> QsaPoolWordFromBitsOf(uint32_t bits) {
  if constexpr (PoolBf16) return bits;
  else return __uint_as_float(bits);
}
template <bool PoolBf16>
__device__ __forceinline__ float QsaPoolWordDimOf(QsaPoolWordOf<PoolBf16> w, int e) {
  if constexpr (PoolBf16) return Bf16ToFloat(uint16_t(e ? w >> 16 : w));
  else return w;
}
template <bool PoolBf16>
__device__ __forceinline__ void QsaPoolStoreOf(void* pool, int b, int d, float x) {
  if constexpr (PoolBf16) {
    reinterpret_cast<QsaPoolBf16*>(pool)[QsaPoolOffsetOf<true>(b, d)].bits = FloatToBf16Rne(x);
  } else {
    reinterpret_cast<float*>(pool)[QsaPoolOffsetOf<false>(b, d)] = x;
  }
}

__device__ __forceinline__ QsaPoolWord QsaPoolLoadWord(const QsaPoolElem* pool, int b, int d) {
  return QsaPoolLoadWordOf<kQsaPoolBf16>(pool, b, d);
}
__device__ __forceinline__ QsaPoolWord QsaPoolWordFromBits(uint32_t bits) {
  return QsaPoolWordFromBitsOf<kQsaPoolBf16>(bits);
}
__device__ __forceinline__ float QsaPoolWordDim(QsaPoolWord w, int e) {
  return QsaPoolWordDimOf<kQsaPoolBf16>(w, e);
}
__device__ __forceinline__ void QsaPoolStore(QsaPoolElem* pool, int b, int d, float x) {
  QsaPoolStoreOf<kQsaPoolBf16>(pool, b, d, x);
}
template <int IdxDim, bool PoolBf16 = kQsaPoolBf16>
__device__ __forceinline__ QsaPoolWordOf<PoolBf16> QsaPoolLoadWordDim(const QsaPoolElem* pool, int b, int d) {
  if constexpr (PoolBf16) {
    return reinterpret_cast<const uint32_t*>(pool)[QsaPoolWordOffsetDimOf<true, IdxDim>(b, d)];
  } else {
    return reinterpret_cast<const float*>(pool)[QsaPoolOffsetDimOf<false, IdxDim>(b, d)];
  }
}
template <int IdxDim, bool PoolBf16 = kQsaPoolBf16>
__device__ __forceinline__ void QsaPoolStoreDim(QsaPoolElem* pool, int b, int d, float x) {
  if constexpr (PoolBf16) {
    reinterpret_cast<QsaPoolBf16*>(pool)[QsaPoolOffsetDimOf<true, IdxDim>(b, d)].bits = FloatToBf16Rne(x);
  } else {
    reinterpret_cast<float*>(pool)[QsaPoolOffsetDimOf<false, IdxDim>(b, d)] = x;
  }
}

// Unified dynamic paged QSA KV + indexer pool addressing helpers (zero udiv: pure bitshifts).
template <size_t PosBytes>
__device__ __forceinline__ uint8_t* QsaCacheKPosPtr(const QsaCache& c, int pos) {
  if (!c.page_ids) return reinterpret_cast<uint8_t*>(c.k) + size_t(pos) * PosBytes;
  const uint32_t pid = static_cast<uint32_t>(c.page_ids[pos >> 6]);
  return c.paged_segs->k[pid >> kQsaSegShift] + (size_t(pid & kQsaSegMask) * 64 + size_t(pos & 63)) * PosBytes;
}
template <size_t PosBytes>
__device__ __forceinline__ uint8_t* QsaCacheVPosPtr(const QsaCache& c, int pos) {
  if (!c.page_ids) return reinterpret_cast<uint8_t*>(c.v) + size_t(pos) * PosBytes;
  const uint32_t pid = static_cast<uint32_t>(c.page_ids[pos >> 6]);
  return c.paged_segs->v[pid >> kQsaSegShift] + (size_t(pid & kQsaSegMask) * 64 + size_t(pos & 63)) * PosBytes;
}
__device__ __forceinline__ __half* QsaCacheKHalfPosPtr(const QsaCache& c, int pos) {
  return reinterpret_cast<__half*>(QsaCacheKPosPtr<size_t(kKvHeads) * size_t(kHeadDim) * sizeof(__half)>(c, pos));
}
__device__ __forceinline__ __half* QsaCacheVHalfPosPtr(const QsaCache& c, int pos) {
  return reinterpret_cast<__half*>(QsaCacheVPosPtr<size_t(kKvHeads) * size_t(kHeadDim) * sizeof(__half)>(c, pos));
}
template <bool PoolBf16, int IdxDim = kIdxDim>
__device__ __forceinline__ uint8_t* QsaPoolPageBaseOf(const QsaCache& c, int b) {
  const uint32_t pid = static_cast<uint32_t>(c.page_ids[b >> 4]);
  constexpr size_t kPageBytes = size_t(16) * size_t(IdxDim) * (PoolBf16 ? 2u : 4u);
  return c.paged_segs->pool[pid >> kQsaSegShift] + size_t(pid & kQsaSegMask) * kPageBytes;
}
template <bool PoolBf16, int IdxDim = kIdxDim>
__device__ __forceinline__ QsaPoolWordOf<PoolBf16> QsaPoolLoadPagedWordOf(const uint8_t* page_base, int b_local, int d) {
  if constexpr (PoolBf16) {
    return reinterpret_cast<const uint32_t*>(page_base)[(d >> 1) * 16 + b_local];
  } else {
    return reinterpret_cast<const float*>(page_base)[d * 16 + b_local];
  }
}
template <bool PoolBf16, int IdxDim = kIdxDim>
__device__ __forceinline__ QsaPoolWordOf<PoolBf16> QsaCachePoolLoadWordOf(const QsaCache& c, int b, int d) {
  if (!c.page_ids) {
    if constexpr (IdxDim == kIdxDim) return QsaPoolLoadWordOf<PoolBf16>(c.ik_pool, b, d);
    else return QsaPoolLoadWordDim<IdxDim, PoolBf16>(c.ik_pool, b, d);
  }
  return QsaPoolLoadPagedWordOf<PoolBf16, IdxDim>(QsaPoolPageBaseOf<PoolBf16, IdxDim>(c, b), b & 15, d);
}
template <bool PoolBf16, int IdxDim = kIdxDim>
__device__ __forceinline__ void QsaCachePoolStoreOf(const QsaCache& c, int b, int d, float x) {
  if (!c.page_ids) {
    if constexpr (IdxDim == kIdxDim) QsaPoolStoreOf<PoolBf16>(c.ik_pool, b, d, x);
    else QsaPoolStoreDim<IdxDim, PoolBf16>(c.ik_pool, b, d, x);
    return;
  }
  uint8_t* page_base = QsaPoolPageBaseOf<PoolBf16, IdxDim>(c, b);
  const int bl = b & 15;
  if constexpr (PoolBf16) {
    reinterpret_cast<QsaPoolBf16*>(page_base)[(d >> 1) * 32 + bl * 2 + (d & 1)].bits = FloatToBf16Rne(x);
  } else {
    reinterpret_cast<float*>(page_base)[d * 16 + bl] = x;
  }
}

struct QsaArgs {
  float* q;          // [R][24][512] q_proj output: per head [q 256 | gate 256]; q normed in place
  const float* k;    // [R][512]
  const float* v;    // [R][512]
  float* idx;        // [R][640]: 4x128 query (normed in place) | 128 raw key
  const float* q_norm1;
  const float* k_norm1;   // (1 + w), [256]
  const float* iq_norm1;
  const float* ik_norm1;  // (1 + w), [128]
  QsaCache c;
  float* scores;     // [R][sstride]
  int sstride;
  int* sel;          // [R][kSelBlocks] selected block ids, ascending
  int* nsel;         // [R]: -1 = dense (attend all), else count
  const __half* suh_o;
  __half* xh_o;      // [R][6144]
  int pos0, R;
  float* context = nullptr;  // optional unrounded [R][24][256], for numerical validation
  int pack_rows = 0, pack_off = 0;  // prefill: xh_o in the packed GEMM layout
  // Multimodal RoPE positions [ctx][4] = (T, H, W, 0) for a request with images; null keeps p.
  const int* mrope = nullptr;
  // This span's RoPE table (kRopeTableFloats floats, its sequence's RopeMode): Engine::QArgs sets it.
  // Benches and tests use PlainRopeTable().
  const float* rope = nullptr;
};

// Packed verification: one launch serves every span of a verify pass. The span is blockIdx.z (or z / splits);
// each block reads only its span's arguments, so the arithmetic equals one launch per span. base is the span's
// first row in the pass, for scratch laid out by row. Blocks past a span's rows exit at once.
struct PackedQsaArgs {
  QsaArgs rows[kMaxStreams]{};
  int base[kMaxStreams]{};
};
static_assert(sizeof(PackedStateArgs<GdnArgs, kMaxStreams>) <= 4096, "packed GDN kernarg must stay within 4 KB");
static_assert(sizeof(PackedQsaArgs) <= 4096, "packed QSA kernarg must stay within 4 KB");
template <class Args> inline constexpr bool kPackedQsa = false;
template <> inline constexpr bool kPackedQsa<PackedQsaArgs> = true;
__device__ __forceinline__ QsaArgs QsaSpanArgs(const QsaArgs& a, unsigned) { return a; }
__device__ __forceinline__ QsaArgs QsaSpanArgs(const PackedQsaArgs& p, unsigned s) { return p.rows[s]; }
__device__ __forceinline__ int QsaSpanBase(const QsaArgs&, unsigned) { return 0; }
__device__ __forceinline__ int QsaSpanBase(const PackedQsaArgs& p, unsigned s) { return p.base[s]; }

// RoPE tables. One table per mode (kRopeTableModes; engine/runtime/rope_mode.h RopeMode):
// [0, 32) the inverse frequency of pair j (channels j and j + 32), [32] the cos/sin multiplier, [33, 64) zero.
constexpr int kRopeTableFloats = 64;
constexpr int kRopeMul = kRotDim / 2;
static_assert(kRopeMul < kRopeTableFloats);

#ifndef MODULAR_SKIP_SHARED_GLOBALS
// The plain table on the device, with the expression the kernels used before the table: the same bits.
__global__ void RopePlainFillKernel(float* table) {
  const int j = threadIdx.x;
  if (j < kRotDim / 2) table[j] = powf(kRopeTheta, -2.f * j / kRotDim);
  else if (j < kRopeTableFloats) table[j] = j == kRopeMul ? 1.f : 0.f;
}
// All kRopeTableModes tables: plain on the device, then the YaRN rows of rope_tables.h. Call before a graph capture.
inline void FillRopeTables(float* tables, hipStream_t stream = nullptr) {
  RopePlainFillKernel<<<1, kRopeTableFloats, 0, stream>>>(tables);
  static float yarn[kYarnTables][kRopeTableFloats] = {};
  for (int m = 0; m < kYarnTables; ++m)
    for (int i = 0; i < 33; ++i) yarn[m][i] = kYarnTable[m][i];
  HIP_OK(hipMemcpyAsync(tables + kRopeTableFloats, yarn, sizeof(yarn), hipMemcpyHostToDevice, stream));
  HIP_OK(hipStreamSynchronize(stream));
}
// A lazily filled plain table for benches and tests (the engine owns its own tables).
inline const float* PlainRopeTable() {
  static float* table = [] {
    float* t = nullptr;
    HIP_OK(hipMalloc(&t, kRopeTableFloats * sizeof(float)));
    RopePlainFillKernel<<<1, kRopeTableFloats>>>(t);
    HIP_OK(hipDeviceSynchronize());
    return t;
  }();
  return table;
}
#endif  // MODULAR_SKIP_SHARED_GLOBALS

// Split-half partial RoPE over channels 0..63 of x (in LDS), position p, with the table `rope`.
__device__ __forceinline__ void Rope64(float* x, const float* rope, int p) {
  const int j = threadIdx.x;
  float c = 0.f, s = 0.f, a = 0.f, b = 0.f;
  if (j < kRotDim / 2) {
    const float inv = rope[j], m = rope[kRopeMul];
    const float ang = (float)p * inv;
    c = cosf(ang) * m;
    s = sinf(ang) * m;
    a = x[j];
    b = x[j + 32];
  }
  __syncthreads();
  if (j < kRotDim / 2) {
    x[j] = a * c - b * s;
    x[j + 32] = b * c + a * s;
  }
  __syncthreads();
}

// Interleaved multimodal sections [11, 11, 10]: frequency j uses H if j % 3 == 1 (j < 33), W if
// j % 3 == 2 (j < 30), else T (HF Qwen4ExpTextRotaryEmbedding). Equal axes give Rope64 exactly.
__device__ __forceinline__ void Rope64Axes(float* x, const float* rope, int pt, int ph, int pw) {
  const int j = threadIdx.x;
  float c = 0.f, s = 0.f, a = 0.f, b = 0.f;
  if (j < kRotDim / 2) {
    const int p = j % 3 == 1 && j < 33 ? ph : j % 3 == 2 && j < 30 ? pw : pt;
    const float inv = rope[j], m = rope[kRopeMul];
    const float ang = (float)p * inv;
    c = cosf(ang) * m;
    s = sinf(ang) * m;
    a = x[j];
    b = x[j + 32];
  }
  __syncthreads();
  if (j < kRotDim / 2) {
    x[j] = a * c - b * s;
    x[j + 32] = b * c + a * s;
  }
  __syncthreads();
}

// RoPE for cache position p: the text path is unchanged unless the request has images.
__device__ __forceinline__ void RopeAt(float* x, const float* rope, const int* mrope, int p) {
  if (!mrope) Rope64(x, rope, p);
  else Rope64Axes(x, rope, mrope[4 * p], mrope[4 * p + 1], mrope[4 * p + 2]);
}

// Centered RMSNorm of n (<= 256) values in LDS, one per thread.
__device__ __forceinline__ void CNormLds(float* x, int n, const float* w1, float* red) {
  const int j = threadIdx.x;
  const float v = j < n ? x[j] : 0.f;
  const float ss = BlockSum<256>(v * v, red);
  if (j < n) x[j] = v * rsqrtf(ss / n + kEps) * w1[j];
  __syncthreads();
}

__device__ __forceinline__ float QsaRawValue(const QsaArgs& a, int position, int dimension);
template <int R, bool PoolBf16 = kQsaPoolBf16>
__device__ __forceinline__ void QsaPoolTail(const QsaArgs& a, float own, float* x, float* red);

__device__ __forceinline__ float QsaWaveMaxAbs(float v) {
  float m = fabsf(v);
  m = fmaxf(m, __shfl_xor(m, 16));
  m = fmaxf(m, __shfl_xor(m, 8));
  m = fmaxf(m, __shfl_xor(m, 4));
  m = fmaxf(m, __shfl_xor(m, 2));
  m = fmaxf(m, __shfl_xor(m, 1));
  return m;
}

using QsaHalf2 = _Float16 __attribute__((ext_vector_type(2)));

// Flipping each sign bit maps [-128,127] to [0,255]. Inserting those bytes
// under 0x64 produces halves in [1024,1279] with unit spacing. The packed
// subtraction is exact, including 0, before the one rounding by the scale.
struct QsaQ8Bytes {
  QsaHalf2 lo, hi;
  __device__ __forceinline__ explicit QsaQ8Bytes(uint32_t word) {
    const uint32_t u = word ^ 0x80808080u;
    const QsaHalf2 bias = {1152, 1152};
    lo = __builtin_bit_cast(QsaHalf2, __builtin_amdgcn_perm(0x64646464u, u, 0x04010400u)) - bias;
    hi = __builtin_bit_cast(QsaHalf2, __builtin_amdgcn_perm(0x64646464u, u, 0x04030402u)) - bias;
  }
};

__device__ __forceinline__ uint2 QsaQ8Unpack4(uint32_t word, QsaHalf2 scale) {
  const QsaQ8Bytes q(word);
  return {__builtin_bit_cast(uint32_t, q.lo * scale), __builtin_bit_cast(uint32_t, q.hi * scale)};
}

__device__ __forceinline__ uint2 QsaQ8Unpack4(uint32_t word, _Float16 scale) {
  return QsaQ8Unpack4(word, QsaHalf2{scale, scale});
}

// Unpacks 8 unsigned 4-bit Q4_1 codes from one uint32_t (even channel in bits 0..3, odd in bits 4..7)
// into 8 contiguous _Float16 values [0..7] via packed half fma(q, scale, minv) (single FP16 rounding).
__device__ __forceinline__ uint4 QsaQ4_1Unpack8(uint32_t word, QsaHalf2 scale, QsaHalf2 minv) {
  const QsaHalf2 bias = {1024, 1024};
  const uint32_t ue = word & 0x0f0f0f0fu;
  const uint32_t uo = (word >> 4) & 0x0f0f0f0fu;
  const QsaHalf2 e02 = (__builtin_bit_cast(QsaHalf2, __builtin_amdgcn_perm(0x64646464u, ue, 0x04010400u)) - bias) * scale + minv;
  const QsaHalf2 e46 = (__builtin_bit_cast(QsaHalf2, __builtin_amdgcn_perm(0x64646464u, ue, 0x04030402u)) - bias) * scale + minv;
  const QsaHalf2 o13 = (__builtin_bit_cast(QsaHalf2, __builtin_amdgcn_perm(0x64646464u, uo, 0x04010400u)) - bias) * scale + minv;
  const QsaHalf2 o57 = (__builtin_bit_cast(QsaHalf2, __builtin_amdgcn_perm(0x64646464u, uo, 0x04030402u)) - bias) * scale + minv;
  const QsaHalf2 p01 = {e02[0], o13[0]}, p23 = {e02[1], o13[1]};
  const QsaHalf2 p45 = {e46[0], o57[0]}, p67 = {e46[1], o57[1]};
  return {__builtin_bit_cast(uint32_t, p01), __builtin_bit_cast(uint32_t, p23),
          __builtin_bit_cast(uint32_t, p45), __builtin_bit_cast(uint32_t, p67)};
}

__device__ __forceinline__ uint4 QsaQ4_1Unpack8(uint32_t word, _Float16 scale, _Float16 minv) {
  return QsaQ4_1Unpack8(word, QsaHalf2{scale, scale}, QsaHalf2{minv, minv});
}

__device__ __forceinline__ float QsaWaveMin(float v) {
#pragma unroll
  for (int m = 16; m > 0; m >>= 1) v = fminf(v, __shfl_xor(v, m));
  return v;
}

__device__ __forceinline__ float QsaWaveMax(float v) {
#pragma unroll
  for (int m = 16; m > 0; m >>= 1) v = fmaxf(v, __shfl_xor(v, m));
  return v;
}

// Inline affine Q4_1-g32 head write (160 B/head: uint8_t[128] nibbles, __half[8] scales at 128, __half[8] mins at 144).
// Even channel j in bits 0..3, odd j+1 in bits 4..7. Wave32 == 32-element group (0 LDS, 0 barriers).
__device__ __forceinline__ void QsaStoreQ4_1HeadPtr(uint8_t* dst, int j, float val) {
  // fminf/fmaxf drop NaN when paired with a finite lane; propagate any partial-wave NaN into scale_h and min_h.
  const bool any_nan = __any(isnan(val)) != 0;
  const float vmin = any_nan ? NAN : QsaWaveMin(val);
  const float vmax = any_nan ? NAN : QsaWaveMax(val);
  const __half min_h = __float2half(vmin);
  const __half scale_h = __float2half((vmax - vmin) * (1.f / 15.f));
  const float mf = __half2float(min_h);
  const float df = __half2float(scale_h);
  const float inv = (!any_nan && df > 0.f) ? (1.f / df) : 0.f;
  const unsigned q = any_nan
                         ? 0u
                         : static_cast<unsigned>(static_cast<int>(fminf(fmaxf(rintf((val - mf) * inv), 0.f), 15.f)));
  const unsigned peer = __shfl_xor(q, 1);
  if ((j & 1) == 0) {
    dst[j >> 1] = static_cast<uint8_t>((q & 15u) | ((peer & 15u) << 4));
  }
  if ((j & 31) == 0) {
    reinterpret_cast<__half*>(dst + kQsaQ4_1ScaleOffset)[j >> 5] = scale_h;
    reinterpret_cast<__half*>(dst + kQsaQ4_1MinOffset)[j >> 5] = min_h;
  }
}
__device__ __forceinline__ void QsaStoreQ4_1Head(__half* cache_base, int p, int g, int j, float val) {
  uint8_t* dst = reinterpret_cast<uint8_t*>(cache_base) + ((size_t)p * kKvHeads + g) * kQsaQ4_1HeadBytes;
  QsaStoreQ4_1HeadPtr(dst, j, val);
}

// Inline Q8_0-g32 head write (272 B/head: int8_t[256] followed by __half[8] scales).
// Wave32 == 32-element group on gfx1151, so per-group absmax uses 5 wave shuffles (0 LDS, 0 barriers).
__device__ __forceinline__ void QsaStoreQ8HeadPtr(uint8_t* dst, int j, float val) {
  const bool any_nan = __any(isnan(val)) != 0;
  const float amax = any_nan ? NAN : QsaWaveMaxAbs(val);
  const __half scale_h = __float2half(amax * (1.f / 127.f));
  const float scale = __half2float(scale_h);
  const float inv = (!any_nan && scale > 0.f) ? (1.f / scale) : 0.f;
  const float qf = any_nan ? 0.f : fminf(fmaxf(rintf(val * inv), -127.f), 127.f);
  reinterpret_cast<int8_t*>(dst)[j] = static_cast<int8_t>(static_cast<int>(qf));
  if ((j & 31) == 0) {
    reinterpret_cast<__half*>(dst + kHeadDim)[j >> 5] = scale_h;
  }
}
__device__ __forceinline__ void QsaStoreQ8Head(__half* cache_base, int p, int g, int j, float val) {
  uint8_t* dst = reinterpret_cast<uint8_t*>(cache_base) + ((size_t)p * kKvHeads + g) * kQsaQ8HeadBytes;
  QsaStoreQ8HeadPtr(dst, j, val);
}

// Blocks (unit, r): units 0..kQHeads-1 query heads, next kKvHeads key heads, next kKvHeads value
// heads, next kIdxHeads indexer query heads, last unit indexer raw key. U0 = kQHeads runs the
// cache units only, for the prefill query kernel.
// KvOnly = true (with U0 = kQHeads) runs only K, V, and raw IK units (skipping Q and IQ).
// Tail (R = 1 decode): unit 32 also runs QsaPoolKernel and,
// at short context, QsaTopKernel's result, so neither is launched.
template <class Args = QsaArgs, int U0 = 0, bool Tail = false, bool PUBLISH = true, bool PoolBf16 = kQsaPoolBf16,
          bool KvOnly = false, int KvLayout = kQsaKvLayoutFp16>
__global__ void __launch_bounds__(256) QsaPrepKernel(Args args) {
  static_assert(!(Tail && KvOnly), "KvOnly prefill cache does not use decode tail pooling");
  static_assert(KvLayout == kQsaKvLayoutFp16 || KvLayout == kQsaKvLayoutQ8 || KvLayout == kQsaKvLayoutQ8Q4_1,
                "unsupported QSA KV layout");
  const QsaArgs a = QsaSpanArgs(args, blockIdx.z);
  if constexpr (kPackedQsa<Args>) if ((int)blockIdx.y >= a.R) return;
  if constexpr (PUBLISH) PublishWeights(a.q_norm1);
  __shared__ float x[256], red[8];
  int u = blockIdx.x + U0;
  if constexpr (KvOnly) {
    if (u >= kQHeads + 2 * kKvHeads) u += kIdxHeads;
  }
  const int r = blockIdx.y, j = threadIdx.x, p = a.pos0 + r;
  if (u < kQHeads) {
    float* q = a.q + ((size_t)r * kQHeads + u) * 512;
    x[j] = q[j];
    __syncthreads();
    CNormLds(x, 256, a.q_norm1, red);
    RopeAt(x, a.rope, a.mrope, p);
    q[j] = x[j];
  } else if (u < kQHeads + kKvHeads) {
    const int g = u - kQHeads;
    x[j] = a.k[(size_t)r * kQsaKvWidth + g * kHeadDim + j];
    __syncthreads();
    CNormLds(x, 256, a.k_norm1, red);
    RopeAt(x, a.rope, a.mrope, p);
    if constexpr (KvLayout == kQsaKvLayoutQ8 || KvLayout == kQsaKvLayoutQ8Q4_1) {
      QsaStoreQ8HeadPtr(QsaCacheKPosPtr<kQsaQ8PosBytes>(a.c, p) + size_t(g) * kQsaQ8HeadBytes, j, x[j]);
    } else {
      QsaCacheKHalfPosPtr(a.c, p)[g * kHeadDim + j] = __float2half(x[j]);
    }
  } else if (u < kQHeads + 2 * kKvHeads) {
    const int g = u - (kQHeads + kKvHeads);
    const float val = a.v[(size_t)r * kQsaKvWidth + g * kHeadDim + j];
    if constexpr (KvLayout == kQsaKvLayoutQ8Q4_1) {
      QsaStoreQ4_1HeadPtr(QsaCacheVPosPtr<kQsaQ4_1PosBytes>(a.c, p) + size_t(g) * kQsaQ4_1HeadBytes, j, val);
    } else if constexpr (KvLayout == kQsaKvLayoutQ8) {
      QsaStoreQ8HeadPtr(QsaCacheVPosPtr<kQsaQ8PosBytes>(a.c, p) + size_t(g) * kQsaQ8HeadBytes, j, val);
    } else {
      QsaCacheVHalfPosPtr(a.c, p)[g * kHeadDim + j] = __float2half(val);
    }
  } else if (u < kQHeads + 2 * kKvHeads + kIdxHeads) {
    float* iq = a.idx + (size_t)r * kQsaIdxWidth + (u - (kQHeads + 2 * kKvHeads)) * kIdxDim;
    if (j < kIdxDim) x[j] = iq[j];
    __syncthreads();
    CNormLds(x, kIdxDim, a.iq_norm1, red);
    RopeAt(x, a.rope, a.mrope, p);
    if (j < kIdxDim) iq[j] = x[j];
  } else if constexpr (Tail) {
    // QsaRawUsesChunk is false at R = 1 (kQsaRawDecodeRows), so the raw key always goes to the cache.
    const float own = j < kIdxDim ? a.idx[kIdxHeads * kIdxDim + j] : 0.f;
    if (j < kIdxDim) a.c.ik_raw[QsaRawOffset(a.c.raw_slots, p, j)] = own;
    QsaPoolTail<1, PoolBf16>(a, own, x, red);
  } else if (j < kIdxDim && !QsaRawUsesChunk(a.c.raw_slots, a.R)) {
    a.c.ik_raw[QsaRawOffset(a.c.raw_slots, p, j)] = a.idx[(size_t)r * kQsaIdxWidth + kIdxHeads * kIdxDim + j];
  }
}

__device__ __forceinline__ float QsaRawValue(const QsaArgs& a, int position, int dimension) {
  if (QsaRawFromChunk(a.c.raw_slots, a.R, a.pos0, position))
    return a.idx[(size_t)(position - a.pos0) * kQsaIdxWidth + 512 + dimension];
  return a.c.ik_raw[QsaRawOffset(a.c.raw_slots, position, dimension)];
}

// Bulk preparation must not overwrite the old tail before every pool reads it.
#if defined(MODULAR_BUILD) && !defined(MODULAR_QSA_TU)
void LaunchQsaRetainRaw(const QsaArgs& a, hipStream_t stream = nullptr);
void LaunchQsaRetainRawSpan(const QsaArgs& a, float* raw_side, hipStream_t stream = nullptr);
#else
__global__ void QsaRetainRawKernel(QsaArgs a) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int keep = min(a.R, a.c.raw_slots);
  if (i >= keep * kIdxDim) return;
  const int row = a.R - keep + i / kIdxDim, dimension = i % kIdxDim;
  a.c.ik_raw[QsaRawOffset(a.c.raw_slots, a.pos0 + row, dimension)] =
      a.idx[(size_t)row * kQsaIdxWidth + 512 + dimension];
}
__global__ void QsaRetainRawSpanKernel(QsaArgs a, float* raw_side) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= a.R * kIdxDim) return;
  const int row = i / kIdxDim, dimension = i % kIdxDim;
  const float val = a.idx[(size_t)row * kQsaIdxWidth + 512 + dimension];
  if (row >= 13) raw_side[(size_t)(row - 13) * kIdxDim + dimension] = val;
  else a.c.ik_raw[QsaRawOffset(a.c.raw_slots, a.pos0 + row, dimension)] = val;
}
#ifndef MODULAR_BUILD
inline
#endif
void LaunchQsaRetainRaw(const QsaArgs& a, hipStream_t stream = nullptr) {
  if (QsaRawUsesChunk(a.c.raw_slots, a.R))
    QsaRetainRawKernel<<<(a.c.raw_slots * kIdxDim + 255) / 256, 256, 0, stream>>>(a);
}
#ifndef MODULAR_BUILD
inline
#endif
void LaunchQsaRetainRawSpan(const QsaArgs& a, float* raw_side, hipStream_t stream = nullptr) {
  if (QsaRawUsesChunk(a.c.raw_slots, a.R))
    QsaRetainRawSpanKernel<<<(a.R * kIdxDim + 255) / 256, 256, 0, stream>>>(a, raw_side);
}
#endif

// Pools every 4-token block completed by this forward's rows. One block.
template <class Args = QsaArgs, bool PoolBf16 = kQsaPoolBf16>
__global__ void __launch_bounds__(256) QsaPoolKernel(Args args) {
  const QsaArgs a = QsaSpanArgs(args, blockIdx.z);
  __shared__ float x[256], red[8];
  const int j = threadIdx.x;
  for (int r = 0; r < a.R; ++r) {
    const int p = a.pos0 + r;
    if ((p + 1) % 4 != 0) continue;
    const int blk = p / 4;
    if (j < kIdxDim) {
      float m = 0.f;
#pragma unroll
      for (int t = 0; t < 4; ++t) m += QsaRawValue(a, blk * 4 + t, j);
      x[j] = RoundH(m * 0.25f);
    }
    __syncthreads();
    CNormLds(x, kIdxDim, a.ik_norm1, red);
    RopeAt(x, a.rope, a.mrope, blk * 4);
    if (j < kIdxDim) QsaCachePoolStoreOf<PoolBf16>(a.c, blk, j, x[j]);
    __syncthreads();
  }
}

// QsaPoolKernel's row and QsaTopKernel's short-context result for a one-row
// forward, in Prep's unit-32 block. own: this thread's raw key value at pos0,
// which the pool reads from the cache in QsaPoolKernel (the same float).
template <int R, bool PoolBf16>
__device__ __forceinline__ void QsaPoolTail(const QsaArgs& a, float own, float* x, float* red) {
  static_assert(R == 1, "rows of other blocks are not visible here");
  const int j = threadIdx.x, p = a.pos0;
  if (j == 0 && (p + 1) / 4 <= kSelBlocks) a.nsel[0] = -1;
  if ((p + 1) % 4 != 0) return;
  const int blk = p / 4;
  __syncthreads();  // x, red: the unit-32 block has not used them yet; keeps the pool's barrier pattern
  if (j < kIdxDim) {
    float m = 0.f;
#pragma unroll
    for (int t = 0; t < 3; ++t) m += QsaRawValue(a, blk * 4 + t, j);
    m += own;  // t = 3 is position p
    x[j] = RoundH(m * 0.25f);
  }
  __syncthreads();
  CNormLds(x, kIdxDim, a.ik_norm1, red);
  RopeAt(x, a.rope, a.mrope, blk * 4);
  if (j < kIdxDim) QsaCachePoolStoreOf<PoolBf16>(a.c, blk, j, x[j]);
}

// ---- MoE ------------------------------------------------------------------------

struct ExpertPtrs {
  const uint32_t* tiles[3];  // gate, up, down
  const __half* suh[3];
  const __half* svh[3];
  int K[3];
};

#ifndef MODULAR_SKIP_SHARED_GLOBALS
// Routes each row: top-10 of 512 router logits (logit desc, id asc) by
// direct ranking (each thread counts the logits that beat its own), then
// softmax over the selection. Slot kTopK of wts is the shared-expert gate.
__global__ void __launch_bounds__(kExperts) MoeRouteKernel(const float* __restrict__ logits,
                                                           int* __restrict__ sel,
                                                           float* __restrict__ wts) {
  __shared__ float sl[kTopK];
  const int r = blockIdx.x, e = threadIdx.x;
  const float* lg = logits + (size_t)r * (kExperts + 1);
  const float v = lg[e];
#if CRUCIBLE_DEBUG_NONFINITE & 1
  if (NanOrPosInf(v)) FlagNonfinite(kNfDecodeRoute);
#endif
  if constexpr (kExperts == 256 && kTopK == 8) {
    // Bit-exact 2-stage top-8: each 32-lane wave prunes to its top-8 via readlane (0 LDS), then
    // only those 64 candidates rank against each other (4x fewer comparisons than 256-wide scan).
    __shared__ float cv[64];
    __shared__ int ci[64];
    if (e < 64) { cv[e] = -INFINITY; ci[e] = kExperts; }
    __syncthreads();
    const int wave = e >> 5, lane = e & 31;
    int wr = 0;
#pragma unroll
    for (int j = 0; j < 32; ++j) {
      const float o = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), j));
      wr += (o > v) || (o == v && j < lane);
    }
    if (wr < 8) {
      const int slot = wave * 8 + wr;
      cv[slot] = v;
      ci[slot] = e;
    }
    __syncthreads();
    if (e < 64) {
      const float my_v = cv[e];
      const int my_e = ci[e];
      int rank = 0;
#pragma unroll 8
      for (int i = 0; i < 64; ++i) {
        const float o = cv[i];
        rank += (o > my_v) || (o == my_v && ci[i] < my_e);
      }
      if (rank < kTopK) {
        sel[r * kTopK + rank] = my_e;
        sl[rank] = my_v;
      }
    }
  } else {
    __shared__ float lv[kExperts];
    lv[e] = v;
    __syncthreads();
    int rank = 0;
    for (int i = 0; i < kExperts; ++i) {
      const float o = lv[i];
      rank += (o > v) || (o == v && i < e);
    }
    if (rank < kTopK) {
      sel[r * kTopK + rank] = e;
      sl[rank] = v;
    }
  }
  __syncthreads();
  if (e < kTopK) {
    float sum = 0.f;
    for (int k = 0; k < kTopK; ++k) sum += __expf(sl[k] - sl[0]);
    wts[r * kSlots + e] = __expf(sl[e] - sl[0]) / sum;
  }
  if (e == 0) wts[r * kSlots + kTopK] = Sigmoid(lg[kExperts]);
}

// Runtime top_k + Eq. 4 per-token alpha_norm router (CRUCIBLE_MOE_TOP_K, CRUCIBLE_MOE_ALPHA_NORM).
// Preserves exact (logit desc, expert_id asc) tie-breaking. When alpha_norm != 0, sums exp(sl[k] - sl[0])
// over the trained top-kTopK experts (Z_k) while emitting top_k experts weighted by exp(sl[e] - sl[0]) / Z_k.
__global__ void __launch_bounds__(kExperts) MoeRouteDynKernel(const float* __restrict__ logits,
                                                              int* __restrict__ sel,
                                                              float* __restrict__ wts,
                                                              int top_k, int alpha_norm) {
  __shared__ float lv[kExperts];
  __shared__ float sl[kMaxRuntimeMoeTopK];
  const int r = blockIdx.x, e = threadIdx.x;
  const int denom_k = alpha_norm ? kTopK : top_k;
  const int need_k = top_k > denom_k ? top_k : denom_k;
  if (top_k < 1 || need_k > kMaxRuntimeMoeTopK || need_k > kExperts) __builtin_trap();
  const float* lg = logits + (size_t)r * (kExperts + 1);
  const float v = lg[e];
#if CRUCIBLE_DEBUG_NONFINITE & 1
  if (NanOrPosInf(v)) FlagNonfinite(kNfDecodeRoute);
#endif
  if (e < need_k) sl[e] = 0.f;
  if (e < top_k) sel[(size_t)r * top_k + e] = 0;
  lv[e] = v;
  __syncthreads();
  int rank = 0;
  for (int i = 0; i < kExperts; ++i) {
    const float o = lv[i];
    rank += (o > v) || (o == v && i < e);
  }
  if (rank < need_k) {
    if (rank < top_k) sel[(size_t)r * top_k + rank] = e;
    sl[rank] = v;
  }
  __syncthreads();
  const int slots = top_k + 1;
  if (e < top_k) {
    float sum = 0.f;
    for (int k = 0; k < denom_k; ++k) sum += __expf(sl[k] - sl[0]);
    wts[(size_t)r * slots + e] = __expf(sl[e] - sl[0]) / sum;
  }
  if (e == 0) wts[(size_t)r * slots + top_k] = Sigmoid(lg[kExperts]);
}

// ---- PLE (layer 1) ------------------------------------------------------------

// The row codec (ple_row_codec.h) packs symbols LSB-first, unlike the linear tile codec.
// Packed: table holds the gathered rows in [R][16] order (CRUCIBLE_PLE_HOST).
template <int K, bool Packed = false>
__global__ void __launch_bounds__(kPleRowDim) PleGatherKernel(const uint16_t* __restrict__ table,
                                                              const int64_t* __restrict__ rows,
                                                              const __half* __restrict__ head_bias,
                                                              float* __restrict__ out) {
  const int hd = blockIdx.x, r = blockIdx.y, i = threadIdx.x;
  constexpr int Words = (kPleRowDim / 16) * K;
  const size_t index = Packed ? (size_t)r * kPleHeads + hd : (size_t)rows[r * kPleHeads + hd];
  const uint16_t* row = table + index * (Words + 1);
  const uint32_t state = PleRowState<K>(row, i);
  const uint32_t p = state * kMul1;
  const uint32_t bs = (p & 255) + ((p >> 8) & 255) + ((p >> 16) & 255) + (p >> 24);
  const __half hv = __hfma(__ushort_as_half((unsigned short)(0x6400 + bs)), __ushort_as_half(0x1eee),
                           __ushort_as_half(0xc931));
  const float scale = __half2float(__ushort_as_half(row[0]));
  const float bias = head_bias ? __half2float(head_bias[hd * kPleRowDim + i]) : 0.f;
  out[(size_t)r * kHidden + hd * kPleRowDim + i] = RoundH(__half2float(hv) * scale + bias);
}

// CRUCIBLE_PLE_BF16: table holds the gathered BF16 rows of the original weights in [R][16] order.
// The original model adds no head bias (head_bias belongs to the quantizer's row codec), so a value
// is the BF16 number. The fp16 rounding keeps the values that the packed prefill GEMM reads as fp16,
// as in the quantized kernel, so decode and prefill rows stay equal.
__global__ void __launch_bounds__(kPleRowDim) PleBf16GatherKernel(const uint16_t* __restrict__ table,
                                                                  float* __restrict__ out) {
  const int hd = blockIdx.x, r = blockIdx.y, i = threadIdx.x;
  const uint32_t bits = (uint32_t)table[((size_t)r * kPleHeads + hd) * kPleRowDim + i] << 16;
  out[(size_t)r * kHidden + hd * kPleRowDim + i] = RoundH(__uint_as_float(bits));
}

// PleArgs is defined in ple_args.h.

// One block per stream; each thread owns (kHidden / 512) channels for every row in order, so
// the dilated conv history needs no cross-block synchronization.
__global__ void __launch_bounds__(512) PleMixKernel(PleArgs a) {
  __shared__ float red[16];
  const int s = blockIdx.x, j = threadIdx.x;
  constexpr int C = kHidden / 512;
  static_assert(kHidden % 512 == 0);
  for (int r = 0; r < a.R; ++r) {
    const int p = a.pos0 + r;
    const float* key = a.kv + (size_t)r * kPleKvWidth + s * kHidden;
    const float* val = a.kv + (size_t)r * kPleKvWidth + kWide;
    float* hs = a.H + (size_t)r * a.ldh + s * kHidden;
    float kk[C], qq[C];
    float sk = 0.f, sq = 0.f;
#pragma unroll
    for (int c = 0; c < C; ++c) {
      const int d = j + c * 512;
      kk[c] = key[d];
      qq[c] = hs[d];
      sk += kk[c] * kk[c];
      sq += qq[c] * qq[c];
    }
    sk = BlockSum<512>(sk, red);
    sq = BlockSum<512>(sq, red);
    const float ik = rsqrtf(sk / kHidden + kEps), iqn = rsqrtf(sq / kHidden + kEps);
    float dot = 0.f;
#pragma unroll
    for (int c = 0; c < C; ++c) {
      const int ch = s * kHidden + j + c * 512;
      dot += (kk[c] * ik * a.norm_key1[ch]) * (qq[c] * iqn * a.norm_query1[ch]);
    }
    dot = BlockSum<512>(dot, red) * kInvSqrtHidden;
    const float sg = dot > 0.f ? 1.f : (dot < 0.f ? -1.f : 0.f);
    const float gate = Sigmoid(sg * sqrtf(fmaxf(fabsf(dot), 1e-6f)));
    float gv[C], sn = 0.f;
#pragma unroll
    for (int c = 0; c < C; ++c) {
      gv[c] = gate * val[j + c * 512];
      sn += gv[c] * gv[c];
    }
    sn = BlockSum<512>(sn, red);
    const float in = rsqrtf(sn / kHidden + kEps);
#pragma unroll
    for (int c = 0; c < C; ++c) {
      const int ch = s * kHidden + j + c * 512;
      const float nv = RoundH(gv[c] * in * a.norm_conv1[ch]);
      a.ring[(size_t)(p & 15) * kWide + ch] = nv;
      const float* w = a.conv + (size_t)ch * 4;
      float cv = 0.f;
#pragma unroll
      for (int t = 0; t < 4; ++t) {
        const int src = p - 9 + 3 * t;
        if (src >= 0) cv += w[t] * a.ring[(size_t)(src & 15) * kWide + ch];
      }
      hs[j + c * 512] += gv[c] + Silu(cv);
    }
  }
}

// PleMixKernel for one verify span of more than kMaxRows rows (runtime/spec_span.h): the same arithmetic, but rows
// from kMaxRows on write `side` ([rows - 8][kWide]) instead of the ring, and read it for their own conv taps. A
// rejected row then never overwrites one of the nine old ring rows that the next forward reads. Engine::Truncate
// copies the kept side rows into the ring (PleSideCommitKernel). Rows below kMaxRows are those of PleMixKernel.
__global__ void __launch_bounds__(512) PleMixSpanKernel(PleArgs a, float* side) {
  __shared__ float red[16];
  const int s = blockIdx.x, j = threadIdx.x;
  constexpr int C = kHidden / 512;
  for (int r = 0; r < a.R; ++r) {
    const int p = a.pos0 + r;
    const float* key = a.kv + (size_t)r * kPleKvWidth + s * kHidden;
    const float* val = a.kv + (size_t)r * kPleKvWidth + kWide;
    float* hs = a.H + (size_t)r * a.ldh + s * kHidden;
    float kk[C], qq[C];
    float sk = 0.f, sq = 0.f;
#pragma unroll
    for (int c = 0; c < C; ++c) {
      const int d = j + c * 512;
      kk[c] = key[d];
      qq[c] = hs[d];
      sk += kk[c] * kk[c];
      sq += qq[c] * qq[c];
    }
    sk = BlockSum<512>(sk, red);
    sq = BlockSum<512>(sq, red);
    const float ik = rsqrtf(sk / kHidden + kEps), iqn = rsqrtf(sq / kHidden + kEps);
    float dot = 0.f;
#pragma unroll
    for (int c = 0; c < C; ++c) {
      const int ch = s * kHidden + j + c * 512;
      dot += (kk[c] * ik * a.norm_key1[ch]) * (qq[c] * iqn * a.norm_query1[ch]);
    }
    dot = BlockSum<512>(dot, red) * kInvSqrtHidden;
    const float sg = dot > 0.f ? 1.f : (dot < 0.f ? -1.f : 0.f);
    const float gate = Sigmoid(sg * sqrtf(fmaxf(fabsf(dot), 1e-6f)));
    float gv[C], sn = 0.f;
#pragma unroll
    for (int c = 0; c < C; ++c) {
      gv[c] = gate * val[j + c * 512];
      sn += gv[c] * gv[c];
    }
    sn = BlockSum<512>(sn, red);
    const float in = rsqrtf(sn / kHidden + kEps);
#pragma unroll
    for (int c = 0; c < C; ++c) {
      const int ch = s * kHidden + j + c * 512;
      const float nv = RoundH(gv[c] * in * a.norm_conv1[ch]);
      if (r >= kMaxRows) side[(size_t)(r - kMaxRows) * kWide + ch] = nv;
      else a.ring[(size_t)(p & 15) * kWide + ch] = nv;
      const float* w = a.conv + (size_t)ch * 4;
      float cv = 0.f;
#pragma unroll
      for (int t = 0; t < 4; ++t) {
        const int src = p - 9 + 3 * t;
        if (src >= 0)
          cv += w[t] * (src >= a.pos0 + kMaxRows ? side[(size_t)(src - a.pos0 - kMaxRows) * kWide + ch]
                                                 : a.ring[(size_t)(src & 15) * kWide + ch]);
      }
      hs[j + c * 512] += gv[c] + Silu(cv);
    }
  }
}

// Copies side rows [0, count) of a verify span that started at pos0 into the PLE ring (rows kMaxRows.. of the span).
__global__ void __launch_bounds__(256) PleSideCommitKernel(float* ring, const float* side, int pos0) {
  const int i = blockIdx.x * 256 + threadIdx.x, j = blockIdx.y;
  if (i < kWide) ring[(size_t)((pos0 + kMaxRows + j) & 15) * kWide + i] = side[(size_t)j * kWide + i];
}

// Copies side rows [0, count) of a verify span that started at pos0 into the 16-slot GDN qkv ring (rows 13..).
__global__ void __launch_bounds__(256) GdnHistSideCommitKernel(float* hist, const float* side, int pos0) {
  const int i = blockIdx.x * 256 + threadIdx.x, j = blockIdx.y;
  if (i < kGdnQkvWidth) hist[(size_t)((pos0 + 13 + j) & 15) * kGdnQkvWidth + i] = side[(size_t)j * kGdnQkvWidth + i];
}

// Copies side rows [0, count) of a verify span that started at pos0 into the 16-slot QSA raw-key ring (rows 13..).
__global__ void __launch_bounds__(256) QsaRawSideCommitKernel(float* ik_raw, int raw_slots, const float* side, int pos0) {
  const int i = threadIdx.x, j = blockIdx.y;
  if (i < kIdxDim)
    ik_raw[QsaRawOffset(raw_slots, pos0 + 13 + j, i)] = side[(size_t)j * kIdxDim + i];
}

// ---- MTP input fusion ------------------------------------------------------------

// E = CN(embed[tok], 1 + w_e) over 2560 and N = CN(stack, 1 + w_h) over all
// 10240 features (one full-width norm, not grouped). One block per row.
template <class Stack>
__global__ void __launch_bounds__(1024) MtpPrepKernel(const uint16_t* __restrict__ embed,
                                                      const int* __restrict__ tok,
                                                      Stack stack,
                                                      const float* __restrict__ ne1,
                                                      const float* __restrict__ nh1,
                                                      float* __restrict__ E,
                                                      float* __restrict__ N) {
  __shared__ float red[32];
  const int r = blockIdx.x, t = threadIdx.x;
  const uint16_t* er = embed + (size_t)tok[r] * kHidden;
  float se = 0.f, sh = 0.f;
  for (int d = t; d < kHidden; d += 1024) {
    const float v = Bf16(er[d]);
    se += v * v;
  }
  const float* hr;
  if constexpr (std::is_pointer_v<Stack>) hr = stack + (size_t)r * kWide;
  else hr = stack.rows[r];
  for (int c = t; c < kWide; c += 1024) sh += hr[c] * hr[c];
  se = BlockSum<1024>(se, red);
  sh = BlockSum<1024>(sh, red);
  const float ie = rsqrtf(se / kHidden + kEps), ih = rsqrtf(sh / kWide + kEps);
  for (int d = t; d < kHidden; d += 1024) E[(size_t)r * kHidden + d] = Bf16(er[d]) * ie * ne1[d];
  for (int c = t; c < kWide; c += 1024) N[(size_t)r * kWide + c] = hr[c] * ih * nh1[c];
}

// MtpPrepKernel for the bulk MTP warm-up (mtp_bulk.h): row 0's stack is `first` when set, and the other rows are
// consecutive rows of `rows` (row 0, or row 1 after `first`).
__global__ void __launch_bounds__(1024) MtpPrepPairsKernel(const uint16_t* __restrict__ embed,
                                                           const int* __restrict__ tok,
                                                           const float* __restrict__ first,
                                                           const float* __restrict__ rows,
                                                           const float* __restrict__ ne1,
                                                           const float* __restrict__ nh1,
                                                           float* __restrict__ E,
                                                           float* __restrict__ N) {
  __shared__ float red[32];
  const int r = blockIdx.x, t = threadIdx.x;
  const uint16_t* er = embed + (size_t)tok[r] * kHidden;
  float se = 0.f, sh = 0.f;
  for (int d = t; d < kHidden; d += 1024) {
    const float v = Bf16(er[d]);
    se += v * v;
  }
  const float* hr = first ? (r == 0 ? first : rows + (size_t)(r - 1) * kWide) : rows + (size_t)r * kWide;
  for (int c = t; c < kWide; c += 1024) sh += hr[c] * hr[c];
  se = BlockSum<1024>(se, red);
  sh = BlockSum<1024>(sh, red);
  const float ie = rsqrtf(se / kHidden + kEps), ih = rsqrtf(sh / kWide + kEps);
  for (int d = t; d < kHidden; d += 1024) E[(size_t)r * kHidden + d] = Bf16(er[d]) * ie * ne1[d];
  for (int c = t; c < kWide; c += 1024) N[(size_t)r * kWide + c] = hr[c] * ih * nh1[c];
}

// MtpFuseKernel into a strided H (the bulk prefill layout).
__global__ void MtpFuseStrideKernel(const float* __restrict__ hp, const float* __restrict__ ep,
                                    float* __restrict__ H, int ldh) {
  const int r = blockIdx.y, c = blockIdx.x * blockDim.x + threadIdx.x;
  H[(size_t)r * ldh + c] = hp[(size_t)r * kWide + c] + ep[(size_t)r * kHidden + c % kHidden];
}

__global__ void MtpFuseStrideFp16Kernel(const float* __restrict__ hp, const float* __restrict__ ep,
                                        uint16_t* __restrict__ H, int ldh) {
  const int r = blockIdx.y, c = blockIdx.x * blockDim.x + threadIdx.x;
  H[(size_t)r * ldh + c] = Fp16FromFloat(hp[(size_t)r * kWide + c] + ep[(size_t)r * kHidden + c % kHidden]);
}

// H[r][s][d] = fc_hidden(N[s])[d] + fc_embedding(E)[d].
__global__ void MtpFuseKernel(const float* __restrict__ hp, const float* __restrict__ ep,
                              float* __restrict__ H) {
  const int r = blockIdx.y, c = blockIdx.x * blockDim.x + threadIdx.x;
  H[(size_t)r * kWide + c] = hp[(size_t)r * kWide + c] + ep[(size_t)r * kHidden + c % kHidden];
}

// ---- sampling --------------------------------------------------------------------

// The greedy head's ID for a row with a NaN or +Inf logit. sampling::RequireFiniteHeadIds turns it into an error.
inline constexpr int kNonfiniteId = -1;

// Writes kNonfiniteId for a row with a NaN or +Inf logit: `>` skips a NaN, so without the flag such
// a row gave its best finite token, or token 0, with no error. -Inf stays a masked logit, as in sampling.h.
// The flag does not change b or i0, so a finite row gives the same ID as before.
__global__ void __launch_bounds__(1024) ArgmaxKernel(const float* __restrict__ logits, int V,
                                                     int* __restrict__ out) {
  __shared__ float bv[32];
  __shared__ int bi[32];
  const int r = blockIdx.x, lane = threadIdx.x & 31, w = threadIdx.x >> 5;
  const float* lg = logits + (size_t)r * V;
  float b = -INFINITY;
  int i0 = 0;
  bool bad = false;
  for (int i = threadIdx.x; i < V; i += 1024) {
    const float x = lg[i];
    bad |= !(x < INFINITY);  // NaN or +Inf
    if (x > b) {
      b = x;
      i0 = i;
    }
  }
#pragma unroll
  for (int m = 1; m < 32; m <<= 1) {
    const float ov = __shfl_xor(b, m);
    const int oi = __shfl_xor(i0, m);
    if (ov > b || (ov == b && oi < i0)) {
      b = ov;
      i0 = oi;
    }
  }
  if (lane == 0) {
    bv[w] = b;
    bi[w] = i0;
  }
  const bool row_bad = __syncthreads_or(bad);
  if (threadIdx.x == 0) {
    b = bv[0];
    i0 = bi[0];
    for (int i = 1; i < 32; ++i)
      if (bv[i] > b || (bv[i] == b && bi[i] < i0)) {
        b = bv[i];
        i0 = bi[i];
      }
    out[r] = row_bad ? kNonfiniteId : i0;
  }
}
#endif  // MODULAR_SKIP_SHARED_GLOBALS

}  // namespace crucible
