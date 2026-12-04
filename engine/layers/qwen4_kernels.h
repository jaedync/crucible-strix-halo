// Native gfx1151 kernels for Qwen4-35B-A3B-FP8:
// - BF16 dense decode GEMV (wave32 streaming LoadNT, float or __half input, store or HC residual)
// - BF16 dense prefill GEMM (native gfx1151 WMMA bf16 16x16x16, 64x64x32 LDS-tiled)
// - FP8 E4M3FN 128x128 block-scaled routed MoE (decode + WMMA prefill) + BF16 shared expert
// - FP8 E4M3FN scalar-scaled PLE n-gram gather (GPU-resident and host-gathered CRUCIBLE_PLE_HOST=1)
//
// Designed for zero scratch / zero VGPR spills on gfx1151 (verified with tools/kernel_regs.py).
#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include "../gfx1151/common.h"
#include "../gfx1151/prefill_wmma.h"
#include "../model/flashnext/geometry.h"
#include "kernels/prefill_moe.h"
#include "qwen4_math.h"

namespace crucible::qwen4 {

using BF16x16 = short __attribute__((ext_vector_type(16)));
using H16 = prefill::H16;
using F8 = prefill::F8;

#if !defined(MODULAR_SKIP_SHARED_GLOBALS)

// ---- PLE FP8 gather (GPU-resident or host-gathered) --------------------------------------------

template <bool Packed = false>
__global__ void __launch_bounds__(kPleRowDim) PleFp8GatherKernel(const uint8_t* __restrict__ table,
                                                                 const int64_t* __restrict__ rows,
                                                                 float weight_scale,
                                                                 float* __restrict__ out) {
  const int hd = blockIdx.x, r = blockIdx.y, i = threadIdx.x;
  const size_t index = Packed ? (size_t)r * kPleHeads + hd : (size_t)rows[(size_t)r * kPleHeads + hd];
  const uint8_t code = table[index * kPleRowDim + i];
  out[(size_t)r * kHidden + hd * kPleRowDim + i] = RoundH(E4m3FnFiniteToF32(code) * weight_scale);
}

// Resident BF16 PLE gather (host-gathered already uses PleBf16GatherKernel in ops.h).
__global__ void __launch_bounds__(kPleRowDim) PleBf16ResidentGatherKernel(const uint16_t* __restrict__ table,
                                                                          const int64_t* __restrict__ rows,
                                                                          float* __restrict__ out) {
  const int hd = blockIdx.x, r = blockIdx.y, i = threadIdx.x;
  const size_t index = (size_t)rows[(size_t)r * kPleHeads + hd];
  out[(size_t)r * kHidden + hd * kPleRowDim + i] = RoundH(Bf16ToF32(table[index * kPleRowDim + i]));
}

// ---- BF16 dense decode GEMV --------------------------------------------------------------------
// y[r][o] = sum_i Bf16ToF32(W[o][i]) * x[r][i], with optional HC residual write-back:
//   H[r][s][o] += post[r][s] * y[r][o]  for s in [0, kStreams).
// One wave32 per output row, 8 waves (256 threads) per block. Each lane reads 8 BF16 (16 B) per
// 256-element K step via non-temporal global loads. R_MAX <= 4 keeps VGPR pressure low (0 spills).

template <int R_MAX, bool HALF_X, bool RESIDUAL>
__global__ void __launch_bounds__(256) Bf16GemvKernel(const uint16_t* __restrict__ W, int O, int I,
                                                      const void* __restrict__ x_ptr, int ldx,
                                                      float* __restrict__ y, int ldy,
                                                      const float* __restrict__ post, int R) {
  const int wave = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int o = blockIdx.x * 8 + wave;
  if (o >= O) return;
  const uint16_t* w_row = W + (size_t)o * I + lane * 8;
  float acc[R_MAX];
#pragma unroll
  for (int r = 0; r < R_MAX; ++r) acc[r] = 0.f;

  for (int k = 0; k < I; k += 256) {
    const uint4 w4 = LoadNT(reinterpret_cast<const uint4*>(w_row + k));
    const uint32_t wu[4] = {w4.x, w4.y, w4.z, w4.w};
    float wf[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      wf[2 * i] = BitsToF32(wu[i] << 16);
      wf[2 * i + 1] = BitsToF32(wu[i] & 0xffff0000u);
    }
#pragma unroll
    for (int r = 0; r < R_MAX; ++r) {
      if (r >= R) break;
      if constexpr (HALF_X) {
        const __half* xr = static_cast<const __half*>(x_ptr) + (size_t)r * ldx + k + lane * 8;
        const uint4 x4 = *reinterpret_cast<const uint4*>(xr);
        const __half* xh = reinterpret_cast<const __half*>(&x4);
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[r] = fmaf(wf[i], __half2float(xh[i]), acc[r]);
      } else {
        const float* xr = static_cast<const float*>(x_ptr) + (size_t)r * ldx + k + lane * 8;
        const float4 xa = *reinterpret_cast<const float4*>(xr);
        const float4 xb = *reinterpret_cast<const float4*>(xr + 4);
        acc[r] = fmaf(wf[0], xa.x, acc[r]);
        acc[r] = fmaf(wf[1], xa.y, acc[r]);
        acc[r] = fmaf(wf[2], xa.z, acc[r]);
        acc[r] = fmaf(wf[3], xa.w, acc[r]);
        acc[r] = fmaf(wf[4], xb.x, acc[r]);
        acc[r] = fmaf(wf[5], xb.y, acc[r]);
        acc[r] = fmaf(wf[6], xb.z, acc[r]);
        acc[r] = fmaf(wf[7], xb.w, acc[r]);
      }
    }
  }
#pragma unroll
  for (int r = 0; r < R_MAX; ++r) {
    if (r >= R) break;
    const float v = WaveSum(acc[r]);
    if (lane == 0) {
      if constexpr (RESIDUAL) {
        const float* pr = post + (size_t)r * kStreams;
#pragma unroll
        for (int s = 0; s < kStreams; ++s) y[(size_t)r * ldy + s * kHidden + o] += pr[s] * v;
      } else {
        y[(size_t)r * ldy + o] = v;
      }
    }
  }
}

// ---- BF16 dense prefill WMMA GEMM (native gfx1151 bf16 16x16x16) -------------------------------
// Tile: BM=64, BN=64, BK=32; 8 waves (256 threads): 4 M-waves x 2 N-waves, each wave owns 1x2 16x16
// output tiles (16x32 outputs = 16 VGPR accumulators). Shared memory: 10.24 KB (no bank conflicts).

template <bool HALF_X, bool RESIDUAL>
__global__ void __launch_bounds__(256) Bf16PrefillGemmKernel(const uint16_t* __restrict__ W, int O, int I,
                                                             const void* __restrict__ x_ptr, int ldx,
                                                             float* __restrict__ y, int ldy,
                                                             const float* __restrict__ post, int R) {
  constexpr int BM = 64, BN = 64, BK = 32, PAD = 8;
  __shared__ uint16_t As[BM][BK + PAD];
  __shared__ uint16_t Bs[BN][BK + PAD];

  const int t = threadIdx.x;
  const int wave = t >> 5;
  const int lane = t & 31;
  const int wm = wave >> 1;   // 0..3 (16 rows each)
  const int wn = wave & 1;    // 0..1 (32 cols each = 2 tiles of 16)
  const int m0 = blockIdx.y * BM;
  const int n0 = blockIdx.x * BN;

  F8 c0 = {}, c1 = {};

  // Cooperative tile loader: 256 threads load 64x32 = 2048 elements = 8 elements per thread.
  const int lr = t >> 2;      // 0..63
  const int lc = (t & 3) * 8; // 0, 8, 16, 24

  for (int k0 = 0; k0 < I; k0 += BK) {
    // Load A tile [BM][BK] as BF16
    if (m0 + lr < R) {
      if constexpr (HALF_X) {
        const __half* xr = static_cast<const __half*>(x_ptr) + (size_t)(m0 + lr) * ldx + k0 + lc;
        const uint4 x4 = *reinterpret_cast<const uint4*>(xr);
        const __half* xh = reinterpret_cast<const __half*>(&x4);
#pragma unroll
        for (int i = 0; i < 8; ++i) As[lr][lc + i] = F32ToBf16(__half2float(xh[i]));
      } else {
        const float* xr = static_cast<const float*>(x_ptr) + (size_t)(m0 + lr) * ldx + k0 + lc;
        const float4 xa = *reinterpret_cast<const float4*>(xr);
        const float4 xb = *reinterpret_cast<const float4*>(xr + 4);
        As[lr][lc + 0] = F32ToBf16(xa.x);
        As[lr][lc + 1] = F32ToBf16(xa.y);
        As[lr][lc + 2] = F32ToBf16(xa.z);
        As[lr][lc + 3] = F32ToBf16(xa.w);
        As[lr][lc + 4] = F32ToBf16(xb.x);
        As[lr][lc + 5] = F32ToBf16(xb.y);
        As[lr][lc + 6] = F32ToBf16(xb.z);
        As[lr][lc + 7] = F32ToBf16(xb.w);
      }
    } else {
#pragma unroll
      for (int i = 0; i < 8; ++i) As[lr][lc + i] = 0;
    }

    // Load B tile [BN][BK] directly from BF16 weights
    if (n0 + lr < O) {
      const uint4 w4 = *reinterpret_cast<const uint4*>(W + (size_t)(n0 + lr) * I + k0 + lc);
      *reinterpret_cast<uint4*>(&Bs[lr][lc]) = w4;
    } else {
#pragma unroll
      for (int i = 0; i < 8; ++i) Bs[lr][lc + i] = 0;
    }

    __syncthreads();

    const int row_l = lane & 15;
#pragma unroll
    for (int ks = 0; ks < BK; ks += 16) {
      const BF16x16 a_frag = *reinterpret_cast<const BF16x16*>(&As[wm * 16 + row_l][ks]);
      const BF16x16 b0_frag = *reinterpret_cast<const BF16x16*>(&Bs[(wn * 2 + 0) * 16 + row_l][ks]);
      const BF16x16 b1_frag = *reinterpret_cast<const BF16x16*>(&Bs[(wn * 2 + 1) * 16 + row_l][ks]);
      c0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a_frag, b0_frag, c0);
      c1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a_frag, b1_frag, c1);
    }

    __syncthreads();
  }

  const int col0 = n0 + (wn * 2 + 0) * 16 + (lane & 15);
  const int col1 = n0 + (wn * 2 + 1) * 16 + (lane & 15);
#pragma unroll
  for (int z = 0; z < 8; ++z) {
    const int r = m0 + wm * 16 + prefill::FragmentRow(z);
    if (r >= R) continue;
    if constexpr (RESIDUAL) {
      const float* pr = post + (size_t)r * kStreams;
      if (col0 < O) {
#pragma unroll
        for (int s = 0; s < kStreams; ++s) y[(size_t)r * ldy + s * kHidden + col0] += pr[s] * c0[z];
      }
      if (col1 < O) {
#pragma unroll
        for (int s = 0; s < kStreams; ++s) y[(size_t)r * ldy + s * kHidden + col1] += pr[s] * c1[z];
      }
    } else {
      if (col0 < O) y[(size_t)r * ldy + col0] = c0[z];
      if (col1 < O) y[(size_t)r * ldy + col1] = c1[z];
    }
  }
}

// Host launcher for BF16 dense linear (decode GEMV for R <= 16, native BF16 WMMA GEMM for R > 16).
inline void LaunchBf16Linear(const uint16_t* W, int O, int I, const void* x_ptr, int ldx,
                             float* y, int ldy, const float* post, int R, bool half_x, bool residual,
                             hipStream_t stream = nullptr) {
  if (R <= 0) return;
  if (R > 16) {
    const dim3 grid((O + 63) / 64, (R + 63) / 64);
    if (half_x) {
      if (residual) Bf16PrefillGemmKernel<true, true><<<grid, 256, 0, stream>>>(W, O, I, x_ptr, ldx, y, ldy, post, R);
      else Bf16PrefillGemmKernel<true, false><<<grid, 256, 0, stream>>>(W, O, I, x_ptr, ldx, y, ldy, nullptr, R);
    } else {
      if (residual) Bf16PrefillGemmKernel<false, true><<<grid, 256, 0, stream>>>(W, O, I, x_ptr, ldx, y, ldy, post, R);
      else Bf16PrefillGemmKernel<false, false><<<grid, 256, 0, stream>>>(W, O, I, x_ptr, ldx, y, ldy, nullptr, R);
    }
    return;
  }
  const int blocks = (O + 7) / 8;
  const size_t x_elem = half_x ? sizeof(__half) : sizeof(float);
  for (int r0 = 0; r0 < R; r0 += 4) {
    const int n = (R - r0 < 4) ? (R - r0) : 4;
    const void* xr = static_cast<const uint8_t*>(x_ptr) + (size_t)r0 * ldx * x_elem;
    float* yr = y + (size_t)r0 * ldy;
    const float* pr = post ? post + (size_t)r0 * kStreams : nullptr;
    auto go = [&]<int RM>() {
      if (half_x) {
        if (residual) Bf16GemvKernel<RM, true, true><<<blocks, 256, 0, stream>>>(W, O, I, xr, ldx, yr, ldy, pr, n);
        else Bf16GemvKernel<RM, true, false><<<blocks, 256, 0, stream>>>(W, O, I, xr, ldx, yr, ldy, nullptr, n);
      } else {
        if (residual) Bf16GemvKernel<RM, false, true><<<blocks, 256, 0, stream>>>(W, O, I, xr, ldx, yr, ldy, pr, n);
        else Bf16GemvKernel<RM, false, false><<<blocks, 256, 0, stream>>>(W, O, I, xr, ldx, yr, ldy, nullptr, n);
      }
    };
    if (n == 1) go.template operator()<1>();
    else if (n == 2) go.template operator()<2>();
    else if (n == 3) go.template operator()<3>();
    else go.template operator()<4>();
  }
}

// ---- FP8 E4M3FN 128x128 block-scaled MoE decode (unique-expert grouped) ------------------------

// Groups sel[R * kTopK] by unique expert on 1 block of kExperts threads.
__global__ void __launch_bounds__(kExperts) Fp8MoeUniqueKernel(const int* __restrict__ sel, int R,
                                                               int* __restrict__ u_exp,
                                                               int* __restrict__ u_off,
                                                               int* __restrict__ u_rows,
                                                               int* __restrict__ slot_map,
                                                               int* __restrict__ num_unique) {
  __shared__ int cnt[kExperts];
  __shared__ int off[kExperts];
  __shared__ int uid[kExperts];
  const int e = threadIdx.x;
  const int total = R * kTopK;
  int c = 0;
  for (int i = 0; i < total; ++i) c += (sel[i] == e);
  cnt[e] = c;
  __syncthreads();
  if (e == 0) {
    int u = 0, s = 0;
    for (int i = 0; i < kExperts; ++i) {
      off[i] = s;
      if (cnt[i] > 0) {
        u_exp[u] = i;
        u_off[u] = s;
        uid[i] = u;
        ++u;
        s += cnt[i];
      } else {
        uid[i] = -1;
      }
    }
    u_off[u] = s;
    num_unique[0] = u;
  }
  __syncthreads();
  if (c > 0) {
    int pos = off[e];
    for (int i = 0; i < total; ++i) {
      if (sel[i] == e) {
        u_rows[pos] = i / kTopK;
        slot_map[i] = pos;
        ++pos;
      }
    }
  }
}

// Helper: dot product of 16 packed FP8 E4M3FN bytes (one uint4) with 16 floats.
__device__ __forceinline__ float Fp8Dot16(const uint4 w4, const float* __restrict__ x16) {
  const uint32_t wu[4] = {w4.x, w4.y, w4.z, w4.w};
  float s = 0.f;
#pragma unroll
  for (int g = 0; g < 4; ++g) {
    const float4 xv = *reinterpret_cast<const float4*>(x16 + g * 4);
    const uint32_t u = wu[g];
    s = fmaf(E4m3FnFiniteToF32(uint8_t(u)), xv.x, s);
    s = fmaf(E4m3FnFiniteToF32(uint8_t(u >> 8)), xv.y, s);
    s = fmaf(E4m3FnFiniteToF32(uint8_t(u >> 16)), xv.z, s);
    s = fmaf(E4m3FnFiniteToF32(uint8_t(u >> 24)), xv.w, s);
  }
  return s;
}

// Decode routed MoE Gate + Up + SiLU: 1 wave per output row o in [0, kMoeInter), 8 waves/block.
// Each lane reads 16 consecutive FP8 weights (one uint4) strictly inside one 128-element scale block.
// 32 lanes cover 512 input elements (4 blocks of 128) per step: 4 steps cover kHidden = 2048.
__global__ void __launch_bounds__(256) Fp8MoeDecodeGateUpKernel(const Fp8ExpertPtrs* __restrict__ experts,
                                                                const int* __restrict__ u_exp,
                                                                const int* __restrict__ u_off,
                                                                const int* __restrict__ u_rows,
                                                                const int* __restrict__ num_unique,
                                                                const float* __restrict__ x,
                                                                float* __restrict__ mid) {
  const int u = blockIdx.y;
  if (u >= num_unique[0]) return;
  const int wave = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int o = blockIdx.x * 8 + wave;
  if (o >= kMoeInter) return;

  const int e = u_exp[u];
  const int s0 = u_off[u], s1 = u_off[u + 1];
  const int cnt = s1 - s0;
  const Fp8ExpertPtrs ep = experts[e];
  const int k_blocks = Fp8Grid(kHidden);
  const int sb = o / kFp8Block;
  const uint8_t* wg = ep.w[0] + (size_t)o * kHidden + lane * 16;
  const uint8_t* wu = ep.w[1] + (size_t)o * kHidden + lane * 16;
  const float* sg_row = ep.scale[0] + (size_t)sb * k_blocks;
  const float* su_row = ep.scale[1] + (size_t)sb * k_blocks;

  for (int m0 = 0; m0 < cnt; m0 += 4) {
    const int nm = (cnt - m0 < 4) ? (cnt - m0) : 4;
    int rows[4];
    float ag[4] = {}, au[4] = {};
#pragma unroll
    for (int m = 0; m < 4; ++m) rows[m] = (m < nm) ? u_rows[s0 + m0 + m] : 0;

    for (int k = 0; k < kHidden; k += 512) {
      const int kb = (k >> 7) + (lane >> 3);
      const uint4 g4 = LoadNT(reinterpret_cast<const uint4*>(wg + k));
      const uint4 u4 = LoadNT(reinterpret_cast<const uint4*>(wu + k));
      const float sg = sg_row[kb];
      const float su = su_row[kb];
      const int xoff = k + lane * 16;
#pragma unroll
      for (int m = 0; m < 4; ++m) {
        if (m >= nm) break;
        const float* xm = x + (size_t)rows[m] * kHidden + xoff;
        ag[m] = fmaf(Fp8Dot16(g4, xm), sg, ag[m]);
        au[m] = fmaf(Fp8Dot16(u4, xm), su, au[m]);
      }
    }
#pragma unroll
    for (int m = 0; m < 4; ++m) {
      if (m >= nm) break;
      const float gv = WaveSum(ag[m]);
      const float uv = WaveSum(au[m]);
      if (lane == 0) mid[(size_t)(s0 + m0 + m) * kMoeInter + o] = Silu(gv) * uv;
    }
  }
}

// Decode routed MoE Down: [kHidden, kMoeInter] FP8 128x128 block-scaled.
__global__ void __launch_bounds__(256) Fp8MoeDecodeDownKernel(const Fp8ExpertPtrs* __restrict__ experts,
                                                              const int* __restrict__ u_exp,
                                                              const int* __restrict__ u_off,
                                                              const int* __restrict__ num_unique,
                                                              const float* __restrict__ mid,
                                                              float* __restrict__ dn) {
  const int u = blockIdx.y;
  if (u >= num_unique[0]) return;
  const int wave = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int o = blockIdx.x * 8 + wave;
  if (o >= kHidden) return;

  const int e = u_exp[u];
  const int s0 = u_off[u], s1 = u_off[u + 1];
  const int cnt = s1 - s0;
  const Fp8ExpertPtrs ep = experts[e];
  const int k_blocks = Fp8Grid(kMoeInter);
  const int sb = o / kFp8Block;
  const uint8_t* wd = ep.w[2] + (size_t)o * kMoeInter + lane * 16;
  const float* sd_row = ep.scale[2] + (size_t)sb * k_blocks;

  for (int m0 = 0; m0 < cnt; m0 += 4) {
    const int nm = (cnt - m0 < 4) ? (cnt - m0) : 4;
    float ad[4] = {};
    for (int k = 0; k < kMoeInter; k += 512) {
      const int kb = (k >> 7) + (lane >> 3);
      const uint4 d4 = LoadNT(reinterpret_cast<const uint4*>(wd + k));
      const float sd = sd_row[kb];
      const int moff = k + lane * 16;
#pragma unroll
      for (int m = 0; m < 4; ++m) {
        if (m >= nm) break;
        ad[m] = fmaf(Fp8Dot16(d4, mid + (size_t)(s0 + m0 + m) * kMoeInter + moff), sd, ad[m]);
      }
    }
#pragma unroll
    for (int m = 0; m < 4; ++m) {
      if (m >= nm) break;
      const float dv = WaveSum(ad[m]);
      if (lane == 0) dn[(size_t)(s0 + m0 + m) * kHidden + o] = dv;
    }
  }
}

// Elementwise SwiGLU for BF16 shared expert: mid[i] = Silu(g[i]) * u[i].
__global__ void __launch_bounds__(256) SwigluKernel(const float* __restrict__ g, const float* __restrict__ u,
                                                    float* __restrict__ mid, size_t n) {
  const size_t i = (size_t)blockIdx.x * 256 + threadIdx.x;
  if (i < n) mid[i] = Silu(g[i]) * u[i];
}

// Combine routed experts + shared expert into H (or abl_y when ABLATE=true).
template <bool ABLATE>
__global__ void __launch_bounds__(256) Fp8MoeCombineKernel(const float* __restrict__ dn,
                                                           const float* __restrict__ shared_dn,
                                                           const int* __restrict__ slot_map,
                                                           const float* __restrict__ wts,
                                                           const float* __restrict__ post,
                                                           float* __restrict__ out, int ldo, int R) {
  const int d = blockIdx.x * 256 + threadIdx.x;
  const int r = blockIdx.y;
  if (d >= kHidden || r >= R) return;
  const float* wr = wts + (size_t)r * kSlots;
  float sum = wr[kTopK] * shared_dn[(size_t)r * kHidden + d];
#pragma unroll
  for (int k = 0; k < kTopK; ++k) {
    const int idx = slot_map[(size_t)r * kTopK + k];
    sum = fmaf(wr[k], dn[(size_t)idx * kHidden + d], sum);
  }
  if constexpr (ABLATE) {
    out[(size_t)r * ldo + d] = sum;
  } else {
    const float* pr = post + (size_t)r * kStreams;
#pragma unroll
    for (int s = 0; s < kStreams; ++s) out[(size_t)r * ldo + s * kHidden + d] += pr[s] * sum;
  }
}

// ---- FP8 E4M3FN 128x128 block-scaled MoE prefill (WMMA 16x16x16) -------------------------------

struct Fp8PrefillTile {
  int expert;
  int start;  // offset in sorted pairs/row_ids
  int count;  // 1..16
  int n0;     // output column block start (multiple of 64)
};

// Plans 16-row x 64-col tiles for both GateUp (N=kMoeInter) and Down (N=kHidden).
__global__ void __launch_bounds__(256) Fp8MoePrefillPlanKernel(const int* __restrict__ offsets,
                                                               Fp8PrefillTile* __restrict__ gu_tiles,
                                                               Fp8PrefillTile* __restrict__ dn_tiles,
                                                               int* __restrict__ counts) {
  if (threadIdx.x != 0) return;
  int ng = 0, nd = 0;
  constexpr int kGuCols = (kMoeInter + 63) / 64;
  constexpr int kDnCols = (kHidden + 63) / 64;
  for (int e = 0; e < kExperts; ++e) {
    const int s0 = offsets[e], s1 = offsets[e + 1];
    for (int s = s0; s < s1; s += 16) {
      const int c = (s1 - s < 16) ? (s1 - s) : 16;
      for (int nb = 0; nb < kGuCols; ++nb) gu_tiles[ng++] = {e, s, c, nb * 64};
      for (int nb = 0; nb < kDnCols; ++nb) dn_tiles[nd++] = {e, s, c, nb * 64};
    }
  }
  counts[0] = ng;
  counts[1] = nd;
}

// Unpack 16 consecutive FP8 bytes into a BF16 WMMA fragment.
// Every finite E4M3FN value has <= 3 mantissa bits, so bits [15:0] of its IEEE FP32 encoding are 0
// and shifting right by 16 produces an exact BF16 code with full FP32 exponent range (no FP16 overflow).
__device__ __forceinline__ BF16x16 LoadFp8AsBf16x16(const uint8_t* p) {
  const uint4 q = *reinterpret_cast<const uint4*>(p);
  const uint32_t u[4] = {q.x, q.y, q.z, q.w};
  BF16x16 h;
#pragma unroll
  for (int g = 0; g < 4; ++g) {
    h[4 * g + 0] = static_cast<short>(F32ToBits(E4m3FnFiniteToF32(uint8_t(u[g]))) >> 16);
    h[4 * g + 1] = static_cast<short>(F32ToBits(E4m3FnFiniteToF32(uint8_t(u[g] >> 8))) >> 16);
    h[4 * g + 2] = static_cast<short>(F32ToBits(E4m3FnFiniteToF32(uint8_t(u[g] >> 16))) >> 16);
    h[4 * g + 3] = static_cast<short>(F32ToBits(E4m3FnFiniteToF32(uint8_t(u[g] >> 24))) >> 16);
  }
  return h;
}

// Prefill routed MoE Gate + Up + SiLU using native gfx1151 BF16 WMMA over 128-element FP8 scale blocks.
// 4 waves (128 threads) per block: wave w owns output cols [n0 + 16*w, n0 + 16*w + 16).
// Since 64 divides 128, every row in the wave shares a single scalar scale_inv[n0/128, kb].
__global__ void __launch_bounds__(128) Fp8MoePrefillGateUpKernel(const Fp8ExpertPtrs* __restrict__ experts,
                                                                 const Fp8PrefillTile* __restrict__ tiles,
                                                                 const int* __restrict__ tile_count,
                                                                 const int* __restrict__ row_ids,
                                                                 const float* __restrict__ x,
                                                                 float* __restrict__ mid) {
  __shared__ uint16_t As[16][128 + 8];
  const int t = threadIdx.x;
  const int wave = t >> 5;
  const int lane = t & 31;
  const int row_l = lane & 15;
  const int total = tile_count[0];

  for (int tid = blockIdx.x; tid < total; tid += gridDim.x) {
    const Fp8PrefillTile tile = tiles[tid];
    const Fp8ExpertPtrs ep = experts[tile.expert];
    const int n_col = tile.n0 + wave * 16 + row_l;
    const int sb = tile.n0 / kFp8Block;
    const int k_blocks = Fp8Grid(kHidden);
    const bool valid_col = n_col < kMoeInter;
    const uint8_t* wg = valid_col ? (ep.w[0] + (size_t)n_col * kHidden) : nullptr;
    const uint8_t* wu = valid_col ? (ep.w[1] + (size_t)n_col * kHidden) : nullptr;
    const float* sg_row = ep.scale[0] + (size_t)sb * k_blocks;
    const float* su_row = ep.scale[1] + (size_t)sb * k_blocks;

    F8 ag = {}, au = {};
    for (int kb = 0; kb < k_blocks; ++kb) {
      const int k0 = kb * 128;
      for (int idx = t; idx < 16 * 32; idx += 128) {
        const int mr = idx >> 5;
        const int mc = (idx & 31) * 4;
        if (mr < tile.count) {
          const int r = row_ids[tile.start + mr];
          const float4 xv = *reinterpret_cast<const float4*>(x + (size_t)r * kHidden + k0 + mc);
          As[mr][mc + 0] = F32ToBf16(xv.x);
          As[mr][mc + 1] = F32ToBf16(xv.y);
          As[mr][mc + 2] = F32ToBf16(xv.z);
          As[mr][mc + 3] = F32ToBf16(xv.w);
        } else {
          As[mr][mc + 0] = 0;
          As[mr][mc + 1] = 0;
          As[mr][mc + 2] = 0;
          As[mr][mc + 3] = 0;
        }
      }
      __syncthreads();

      F8 bg = {}, bu = {};
      if (valid_col) {
#pragma unroll
        for (int ks = 0; ks < 128; ks += 16) {
          const BF16x16 a_frag = *reinterpret_cast<const BF16x16*>(&As[row_l][ks]);
          const BF16x16 g_frag = LoadFp8AsBf16x16(wg + k0 + ks);
          const BF16x16 u_frag = LoadFp8AsBf16x16(wu + k0 + ks);
          bg = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a_frag, g_frag, bg);
          bu = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a_frag, u_frag, bu);
        }
        const float sg = sg_row[kb];
        const float su = su_row[kb];
#pragma unroll
        for (int z = 0; z < 8; ++z) {
          ag[z] = fmaf(bg[z], sg, ag[z]);
          au[z] = fmaf(bu[z], su, au[z]);
        }
      }
      __syncthreads();
    }

    if (valid_col) {
#pragma unroll
      for (int z = 0; z < 8; ++z) {
        const int mr = prefill::FragmentRow(z);
        if (mr < tile.count) mid[(size_t)(tile.start + mr) * kMoeInter + n_col] = Silu(ag[z]) * au[z];
      }
    }
  }
}

// Prefill routed MoE Down using native gfx1151 BF16 WMMA over 128-element FP8 scale blocks.
__global__ void __launch_bounds__(128) Fp8MoePrefillDownKernel(const Fp8ExpertPtrs* __restrict__ experts,
                                                               const Fp8PrefillTile* __restrict__ tiles,
                                                               const int* __restrict__ tile_count,
                                                               const float* __restrict__ mid,
                                                               float* __restrict__ dn) {
  __shared__ uint16_t As[16][128 + 8];
  const int t = threadIdx.x;
  const int wave = t >> 5;
  const int lane = t & 31;
  const int row_l = lane & 15;
  const int total = tile_count[0];

  for (int tid = blockIdx.x; tid < total; tid += gridDim.x) {
    const Fp8PrefillTile tile = tiles[tid];
    const Fp8ExpertPtrs ep = experts[tile.expert];
    const int n_col = tile.n0 + wave * 16 + row_l;
    const int sb = tile.n0 / kFp8Block;
    const int k_blocks = Fp8Grid(kMoeInter);
    const bool valid_col = n_col < kHidden;
    const uint8_t* wd = valid_col ? (ep.w[2] + (size_t)n_col * kMoeInter) : nullptr;
    const float* sd_row = ep.scale[2] + (size_t)sb * k_blocks;

    F8 ad = {};
    for (int kb = 0; kb < k_blocks; ++kb) {
      const int k0 = kb * 128;
      for (int idx = t; idx < 16 * 32; idx += 128) {
        const int mr = idx >> 5;
        const int mc = (idx & 31) * 4;
        if (mr < tile.count) {
          const float4 mv = *reinterpret_cast<const float4*>(mid + (size_t)(tile.start + mr) * kMoeInter + k0 + mc);
          As[mr][mc + 0] = F32ToBf16(mv.x);
          As[mr][mc + 1] = F32ToBf16(mv.y);
          As[mr][mc + 2] = F32ToBf16(mv.z);
          As[mr][mc + 3] = F32ToBf16(mv.w);
        } else {
          As[mr][mc + 0] = 0;
          As[mr][mc + 1] = 0;
          As[mr][mc + 2] = 0;
          As[mr][mc + 3] = 0;
        }
      }
      __syncthreads();

      F8 bd = {};
      if (valid_col) {
#pragma unroll
        for (int ks = 0; ks < 128; ks += 16) {
          const BF16x16 a_frag = *reinterpret_cast<const BF16x16*>(&As[row_l][ks]);
          const BF16x16 d_frag = LoadFp8AsBf16x16(wd + k0 + ks);
          bd = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a_frag, d_frag, bd);
        }
        const float sd = sd_row[kb];
#pragma unroll
        for (int z = 0; z < 8; ++z) ad[z] = fmaf(bd[z], sd, ad[z]);
      }
      __syncthreads();
    }

    if (valid_col) {
#pragma unroll
      for (int z = 0; z < 8; ++z) {
        const int mr = prefill::FragmentRow(z);
        if (mr < tile.count) dn[(size_t)(tile.start + mr) * kHidden + n_col] = ad[z];
      }
    }
  }
}

// Inverse permutation for prefill MoE dispatch: inverse[pairs[i]] = i.
__global__ void __launch_bounds__(256) Fp8MoeInverseKernel(const int* __restrict__ pairs, int* __restrict__ inverse,
                                                           int n) {
  const int i = blockIdx.x * 256 + threadIdx.x;
  if (i < n) inverse[pairs[i]] = i;
}

#endif  // !defined(MODULAR_SKIP_SHARED_GLOBALS)

}  // namespace crucible::qwen4
