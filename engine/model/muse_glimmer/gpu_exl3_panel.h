// SPDX-License-Identifier: Apache-2.0
// High-throughput gfx1151 FP16 256x128 WMMA prefill kernels (Expand-once + TileProduct) for
// Meta Muse-Glimmer-1.5-30B EXL3 mul1 matrices (K in {3, 3.5, 4, 5, 6}, R >= 192, !NumericsExact).
//
// Decodes each EXL3 matrix once into an FP16 [O/128][I/16][256] tile buffer, then runs 64x64-per-wave
// FP16 WMMA (32 WMMAs per K=32 step, 512-row weight reuse across adjacent workgroups, fused WHT-128
// output transform in the epilogue, 0 VGPR spills, 0 scratch). Also provides a fused SwiGLU + WHT-128
// panel packer for mlp_down so prefill skips the intermediate FP32 mlp_g write and reload.
#pragma once

#include "../../exl3/exl3.h"
#include "../../exl3/front_order.h"
#include "../../exl3/kernels/exl3_gemm.h"
#include "../../gfx1151/cache_hints.h"
#include "../../gfx1151/common.h"
#include "../../gfx1151/fp16_clamp.h"
#include "dflash_geometry.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>

namespace crucible::muse_glimmer {

inline constexpr int MusePanelRows(int rows) noexcept { return ((rows + 127) / 128) * 128; }

struct MuseProductCoord {
  int cx, ry;
};

template <int Rows, bool Partial>
__device__ __forceinline__ MuseProductCoord MuseProductTile(unsigned block, int columns, int rows) {
  static_assert(Rows == 128 || Rows == 256);
  constexpr int group = 512 / Rows;
  if constexpr (Partial) {
    const int full_strips = (rows + Rows - 1) / 512;
    if (int(block) >= full_strips * group * columns) {
      return {int(block) % columns, int(block) / columns};
    }
  }
  const int tile = int(block) / group;
  return {tile % columns, (tile / columns) * group + int(block) % group};
}

__device__ __forceinline__ void MusePanelLocalSync() {
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
  __builtin_amdgcn_s_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

template <int Rows>
__device__ __forceinline__ crucible::GemmH16 MuseJoinHalf16(
    const crucible::U32x4 (&plane)[4][Rows], int row, int p) {
  const crucible::U32x4 pair[2] = {plane[p][row], plane[p + 1][row]};
  return __builtin_bit_cast(crucible::GemmH16, pair);
}

// Decodes one FrontTile EXL3 matrix once into FP16 WMMA panel layout [O/128][I/16][256] U32x4.
// Grid: (O / 128) * (I / 16), Block: 256 (8 waves = 128 output cols x 16 input rows).
template <int K>
__global__ void __launch_bounds__(256) MuseExpandExl3Fp16Kernel(
    const uint32_t* __restrict__ tiles, crucible::U32x4* __restrict__ dst,
    int in_dim, int out_dim, int front_s) {
  constexpr int T = crucible::TileDwords(K);
  const int lane = threadIdx.x & 31;
  const int wave = threadIdx.x >> 5;
  const int A = in_dim >> 4;
  const int B = out_dim >> 4;
  const int a = int(blockIdx.x) % A;
  const int b = (int(blockIdx.x) / A) * 8 + wave;
  const size_t t_idx = front_s > 0 ? crucible::FrontTile(b, a, A, B, front_s) : (size_t(b) * size_t(A) + size_t(a));
  const uint32_t* tile = tiles + t_idx * size_t(T);
  const crucible::LaneWindow<K> win(lane);
  __half2 pair[4];
  crucible::DecodeLane<K, crucible::kMulTrue16>(
      tile[win.d0], tile[(win.d0 + 1) % T], (K >= 5 ? tile[(win.d0 + 2) % T] : 0u), win.shift, pair);
  __shared__ uint32_t stage[8 * crucible::kGemmWaveWords];
  const auto frag = crucible::GemmBFragment<true>(pair, stage + wave * crucible::kGemmWaveWords, lane);
  if (lane < 16) {
    crucible::U32x4 p[2];
    __builtin_memcpy(p, &frag, sizeof(p));
    crucible::U32x4* col = dst + size_t(blockIdx.x) * 256u + size_t(wave) * 16u + lane;
    col[0] = p[0];
    col[128] = p[1];
  }
}

struct MusePanelInScales4 {
  const __half* in_scales[4] = {};
  int count = 0;
};

// Reads shared FP32 input x[rows, in_dim] ONCE per (16-row strip, 128-col block), applies WHT-128 + in_scales[p]
// for each job p in [0..count), and writes transposed FP16 panels [p][panel_128][in_dim/8][128] U32x4.
// Grid: (in_dim / 128, PanelRows(rows) / 16), Block: 256. LDS: 4,352 B.
__global__ void __launch_bounds__(256) MusePackPanelBatchKernel(
    const float* __restrict__ x, MusePanelInScales4 scales, crucible::U32x4* __restrict__ dst,
    int in_dim, int rows) {
  __shared__ crucible::U32x4 stage[16][17];
  const int t = int(threadIdx.x);
  const int lane = t & 31;
  const int w = t >> 5;
  const int r0 = int(blockIdx.y) * 16;
  const int c0 = int(blockIdx.x) * 128;
  const int c = c0 + lane * 4;
  const int panels = (rows + 127) >> 7;

  // Read the two rows owned by this wave ONCE into registers before looping over jobs.
  float s0[4] = {}, s1[4] = {};
  if (r0 + w < rows) {
    const float4 v4 = *reinterpret_cast<const float4*>(x + size_t(r0 + w) * in_dim + c);
    s0[0] = v4.x; s0[1] = v4.y; s0[2] = v4.z; s0[3] = v4.w;
  }
  if (r0 + w + 8 < rows) {
    const float4 v4 = *reinterpret_cast<const float4*>(x + size_t(r0 + w + 8) * in_dim + c);
    s1[0] = v4.x; s1[1] = v4.y; s1[2] = v4.z; s1[3] = v4.w;
  }

  const int row_out = r0 + (t & 15);
  const int col_out = (c0 >> 3) + (t >> 4);
  const size_t panel_stride = size_t(panels) * size_t(in_dim >> 3) * 128u;
  const size_t local_off = (size_t(row_out >> 7) * size_t(in_dim >> 3) + size_t(col_out)) * 128u + size_t(row_out & 127);

  for (int p = 0; p < scales.count; ++p) {
    if (p > 0) __syncthreads();
    __half s_in[4];
    crucible::LinScaleLane(scales.in_scales[p], c, s_in);
    float v0[4], v1[4];
    crucible::LinInLaneAt(s0, s_in, v0, lane);
    crucible::LinInLaneAt(s1, s_in, v1, lane);
    __half h0[4], h1[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      h0[j] = __float2half(v0[j] * crucible::kHadNorm);
      h1[j] = __float2half(v1[j] * crucible::kHadNorm);
    }
    __builtin_memcpy(reinterpret_cast<__half*>(stage[w]) + lane * 4, h0, sizeof(h0));
    __builtin_memcpy(reinterpret_cast<__half*>(stage[w + 8]) + lane * 4, h1, sizeof(h1));
    __syncthreads();
    dst[size_t(p) * panel_stride + local_off] = stage[t & 15][t >> 4];
  }
}

// Fused SwiGLU(mlp_g, mlp_u) + WHT-128(suh) + FP16 panel pack for mlp_down prefill.
// Eliminates both MuseSiluMulKernel and the FP32 mlp_g write+reload across intermediate=19968!
// Grid: (in_dim / 128, PanelRows(rows) / 16), Block: 256. LDS: 4,352 B.
__global__ void __launch_bounds__(256) MuseSiluMulPackPanelKernel(
    const float* __restrict__ mlp_g, const float* __restrict__ mlp_u,
    const __half* __restrict__ suh, crucible::U32x4* __restrict__ dst,
    int in_dim, int rows, bool bf16_act) {
  __shared__ crucible::U32x4 stage[16][17];
  const int t = int(threadIdx.x);
  const int lane = t & 31;
  const int w = t >> 5;
  const int r0 = int(blockIdx.y) * 16;
  const int c0 = int(blockIdx.x) * 128;
  const int c = c0 + lane * 4;
  __half s_in[4];
  crucible::LinScaleLane(suh, c, s_in);

  auto eval_silu4 = [&](int row, float out4[4]) {
    if (row >= rows) {
      out4[0] = out4[1] = out4[2] = out4[3] = 0.0f;
      return;
    }
    const size_t off = size_t(row) * in_dim + c;
    const float4 g4 = *reinterpret_cast<const float4*>(mlp_g + off);
    const float4 u4 = *reinterpret_cast<const float4*>(mlp_u + off);
    const float gs[4] = {g4.x, g4.y, g4.z, g4.w};
    const float us[4] = {u4.x, u4.y, u4.z, u4.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float val = (gs[i] / (1.0f + __expf(-gs[i]))) * us[i];
      out4[i] = bf16_act ? DFlashRoundBf16(val) : val;
    }
  };

  float s0[4], s1[4], v0[4], v1[4];
  eval_silu4(r0 + w, s0);
  eval_silu4(r0 + w + 8, s1);
  crucible::LinInLaneAt(s0, s_in, v0, lane);
  crucible::LinInLaneAt(s1, s_in, v1, lane);
  __half h0[4], h1[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    h0[j] = __float2half(v0[j] * crucible::kHadNorm);
    h1[j] = __float2half(v1[j] * crucible::kHadNorm);
  }
  __builtin_memcpy(reinterpret_cast<__half*>(stage[w]) + lane * 4, h0, sizeof(h0));
  __builtin_memcpy(reinterpret_cast<__half*>(stage[w + 8]) + lane * 4, h1, sizeof(h1));
  __syncthreads();

  const int row_out = r0 + (t & 15);
  const int col_out = (c0 >> 3) + (t >> 4);
  const size_t local_off = (size_t(row_out >> 7) * size_t(in_dim >> 3) + size_t(col_out)) * 128u + size_t(row_out & 127);
  dst[local_off] = stage[t & 15][t >> 4];
}

// Fused SwiGLU(mlp_g, mlp_u) from FP16 intermediates + WHT-128(suh) + FP16 panel pack for mlp_down prefill.
// Cuts mlp_g/mlp_u DRAM traffic in half (17 GB vs 34 GB per 2K chunk) while preserving FP32 SiLU math.
// Grid: (in_dim / 128, PanelRows(rows) / 16), Block: 256. LDS: 4,352 B.
__global__ void __launch_bounds__(256) MuseSiluMulHalfPackPanelKernel(
    const __half* __restrict__ mlp_g, const __half* __restrict__ mlp_u,
    const __half* __restrict__ suh, crucible::U32x4* __restrict__ dst,
    int in_dim, int rows, bool bf16_act) {
  __shared__ crucible::U32x4 stage[16][17];
  const int t = int(threadIdx.x);
  const int lane = t & 31;
  const int w = t >> 5;
  const int r0 = int(blockIdx.y) * 16;
  const int c0 = int(blockIdx.x) * 128;
  const int c = c0 + lane * 4;
  __half s_in[4];
  crucible::LinScaleLane(suh, c, s_in);
  typedef _Float16 H4 __attribute__((ext_vector_type(4)));

  auto eval_silu4 = [&](int row, float out4[4]) {
    if (row >= rows) {
      out4[0] = out4[1] = out4[2] = out4[3] = 0.0f;
      return;
    }
    const size_t off = size_t(row) * in_dim + c;
    const H4 g4 = *reinterpret_cast<const H4*>(mlp_g + off);
    const H4 u4 = *reinterpret_cast<const H4*>(mlp_u + off);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float gx = float(g4[i]);
      const float ux = float(u4[i]);
      const float val = (gx / (1.0f + __expf(-gx))) * ux;
      out4[i] = bf16_act ? DFlashRoundBf16(val) : val;
    }
  };

  float s0[4], s1[4], v0[4], v1[4];
  eval_silu4(r0 + w, s0);
  eval_silu4(r0 + w + 8, s1);
  crucible::LinInLaneAt(s0, s_in, v0, lane);
  crucible::LinInLaneAt(s1, s_in, v1, lane);
  __half h0[4], h1[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    h0[j] = __float2half(v0[j] * crucible::kHadNorm);
    h1[j] = __float2half(v1[j] * crucible::kHadNorm);
  }
  __builtin_memcpy(reinterpret_cast<__half*>(stage[w]) + lane * 4, h0, sizeof(h0));
  __builtin_memcpy(reinterpret_cast<__half*>(stage[w + 8]) + lane * 4, h1, sizeof(h1));
  __syncthreads();

  const int row_out = r0 + (t & 15);
  const int col_out = (c0 >> 3) + (t >> 4);
  const size_t local_off = (size_t(row_out >> 7) * size_t(in_dim >> 3) + size_t(col_out)) * 128u + size_t(row_out & 127);
  dst[local_off] = stage[t & 15][t >> 4];
}

// 64x64-per-wave FP16 WMMA GEMM with fused WHT-128 output transform (Rows = 128 or 256).
// When HalfOut == true, stores FP16 (__half) outputs directly into `y` (halving MLP gate/up bandwidth).
// When SiluPanel == true, fuses FP16 SwiGLU(gate_half, up) + WHT-128 down-panel pack directly into `y`
// (informed by turboderp-org/exllamav3 PR #816, MIT).
// Grid: ceil(rows / Rows) * (out_dim / 128), Block: Rows (4 or 8 waves).
template <int Rows, bool RoundBf16Out, bool HalfOut, bool GeluPanel, bool SiluPanel = false>
__device__ __forceinline__ void MuseTileProductBody(
    const uint16_t* __restrict__ x_panel, const uint16_t* __restrict__ w_tile,
    const __half* __restrict__ svh, void* __restrict__ y,
    int out_dim, int in_dim, int rows, int out_stride, const float* bias, const __half* down_scale,
    const __half* gate_half = nullptr, bool bf16_act = false) {
  static_assert(Rows == 128 || Rows == 256);
  static_assert(!(GeluPanel && SiluPanel));
  constexpr bool kPanelOut = GeluPanel || SiluPanel;
  constexpr int group = 512 / Rows;
  __shared__ crucible::U32x4 a[Rows / 128][4][128];
  __shared__ crucible::U32x4 b[4][128];

  const auto [cx, ry] = MuseProductTile<Rows, true>(blockIdx.x, out_dim >> 7, rows);
  const int t = int(threadIdx.x);
  const int lane = t & 31;
  const int r0 = (t >> 6) * 64;
  const int c0 = ((t >> 5) & 1) * 64 + (lane & 15);

  const uint32_t* in_p = reinterpret_cast<const uint32_t*>(x_panel + size_t(ry) * Rows * size_t(in_dim));
  const uint32_t x_panel_bytes = uint32_t(128u * size_t(in_dim) * 2u);
  const auto x0 = crucible::StreamRsrc(in_p, x_panel_bytes);
  const auto x1 = crucible::StreamRsrc(in_p + size_t(128) * size_t(in_dim) / 2u,
                                       (ry * Rows + 128 >= rows) ? 0u : x_panel_bytes);
  const auto wt = crucible::StreamRsrc(reinterpret_cast<const uint32_t*>(w_tile + size_t(cx) * 128u * size_t(in_dim)),
                                       x_panel_bytes);

  crucible::U32x4 ra[4], rb[group];
  auto read = [&](int j) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      ra[i] = crucible::LoadB128<0>(i < group ? x0 : x1, uint32_t((j * 512 + (i % group) * Rows + t) * 16), 0);
    }
#pragma unroll
    for (int i = 0; i < group; ++i) {
      rb[i] = crucible::LoadB128<0>(wt, uint32_t((j * 512 + i * Rows + t) * 16), 0);
    }
  };

  crucible::GemmF8 acc[4][4] = {};
  const int k_steps = in_dim >> 5;
  read(0);
#pragma unroll 1
  for (int j = 0; j < k_steps; ++j) {
    MusePanelLocalSync();
#pragma unroll
    for (int i = 0; i < 4; ++i) a[i / group][((t + i * Rows) % 512) >> 7][t & 127] = ra[i];
#pragma unroll
    for (int i = 0; i < group; ++i) b[(t + i * Rows) >> 7][t & 127] = rb[i];
    read(j + 1);
    MusePanelLocalSync();
#pragma unroll
    for (int p = 0; p < 4; p += 2) {
      crucible::GemmH16 bb[4];
#pragma unroll
      for (int h = 0; h < 4; ++h) bb[h] = MuseJoinHalf16(b, c0 + 16 * h, p);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const auto aa = MuseJoinHalf16(a[r0 >> 7], (r0 & 127) + 16 * i + (lane & 15), p);
#pragma unroll
        for (int h = 0; h < 4; ++h) {
          acc[i][h] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(aa, bb[h], acc[i][h]);
        }
      }
    }
  }

  // Fused WHT-128 output transform + svh scaling reusing `a` LDS (2 waves per 64x128 slab).
  float* stage = reinterpret_cast<float*>(a) + (t >> 6) * (8 * 128);
  const int side = (t >> 5) & 1;
  const int first = ry * Rows + r0;
  const int col = cx * 128;
  __half sv_h[4];
  crucible::LinScaleLane(svh, col + lane * 4, sv_h);
  __half down[4];
  if constexpr (kPanelOut) crucible::LinScaleLane(down_scale, col + lane * 4, down);

#pragma unroll
  for (int i = 0; i < 8; ++i) {
    MusePanelLocalSync();
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      const int row = 2 * r + (lane >> 4);
#pragma unroll
      for (int h = 0; h < 4; ++h) {
        stage[row * 128 + ((side * 64 + h * 16 + (lane & 15)) ^ ((row & 1) << 4))] = acc[i >> 1][h][(i & 1) * 4 + r];
      }
    }
    MusePanelLocalSync();
#pragma unroll
    for (int r = 0; r < 8; r += 2) {
      const int row = first + i * 8 + r + side;
      if (!kPanelOut && row >= rows) continue;
      float v[4];
      crucible::LinOutLaneAt(stage + (r + side) * 128 + ((lane * 4) ^ (side << 4)), sv_h, v, lane);
      if constexpr (GeluPanel) {
        // The weight tile is dead. Reuse its LDS to transpose eight GELU rows into the down panel.
        float activated[4], packed[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          // Preserve the FP32 projection round before bias addition, as in the separate kernels.
          asm volatile("" : "+v"(v[j]));
          const float x = v[j] + bias[col + lane * 4 + j];
          activated[j] = x * (0.5f * (1.f + erff(x * 0.7071067811865475f)));
          // Round GELU in FP32 before the FP16 transform instead of using a mixed-precision FMA.
          asm volatile("" : "+v"(activated[j]));
        }
        crucible::LinInLaneAt(activated, down, packed, lane);
        using H4 = _Float16 __attribute__((ext_vector_type(4)));
        H4 val = {};
#pragma unroll
        for (int j = 0; j < 4; ++j) val[j] = row < rows ? _Float16(packed[j] * crucible::kHadNorm) : 0;
        reinterpret_cast<H4*>(b[t >> 6])[(r + side) * 32 + lane] = val;
      } else if constexpr (SiluPanel) {
        // Reuse dead weight LDS to fuse FP16 SwiGLU(gate_half, up) + WHT-128 down-panel pack (0-ULP exact).
        using H4 = _Float16 __attribute__((ext_vector_type(4)));
        float activated[4] = {}, packed[4];
        if (row < rows) {
          const size_t off = size_t(row) * size_t(out_stride) + col + lane * 4;
          const H4 g4 = *reinterpret_cast<const H4*>(gate_half + off);
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const float gx = float(g4[j]);
            float ux = float(static_cast<_Float16>(crucible::ClampFp16Range(v[j])));
            asm volatile("" : "+v"(ux));
            const float val = (gx / (1.0f + __expf(-gx))) * ux;
            activated[j] = bf16_act ? DFlashRoundBf16(val) : val;
          }
        }
        crucible::LinInLaneAt(activated, down, packed, lane);
        H4 val = {};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const __half h = __float2half(packed[j] * crucible::kHadNorm);
          val[j] = row < rows ? static_cast<_Float16>(h) : _Float16(0);
        }
        reinterpret_cast<H4*>(b[t >> 6])[(r + side) * 32 + lane] = val;
      } else if constexpr (HalfOut) {
        typedef _Float16 H4 __attribute__((ext_vector_type(4)));
        // Clamp to the FP16 range so extreme MLP outliers never overflow to -inf and produce NaN in SiLU. A NaN input
        // stays NaN: fminf/fmaxf return the other operand, which hid a numerical fault as a finite -65504.
        auto to_finite_f16 = [](float x) -> _Float16 { return static_cast<_Float16>(crucible::ClampFp16Range(x)); };
        const H4 h4 = {to_finite_f16(v[0]), to_finite_f16(v[1]), to_finite_f16(v[2]), to_finite_f16(v[3])};
        *reinterpret_cast<H4*>(reinterpret_cast<__half*>(y) + size_t(row) * size_t(out_stride) + col + lane * 4) = h4;
      } else {
        float* out = reinterpret_cast<float*>(y) + size_t(row) * size_t(out_stride) + col + lane * 4;
#pragma unroll
        for (int h = 0; h < 4; ++h) out[h] = RoundBf16Out ? DFlashRoundBf16(v[h]) : v[h];
      }
    }
    if constexpr (kPanelOut) {
      MusePanelLocalSync();
      const int row = first + i * 8 + (t & 7);
      if (row < ((rows + 127) & ~127)) {
        const int group_col = (t & 63) >> 3;
        const size_t base = (size_t(row >> 7) * (out_dim >> 3) + (col >> 3) + group_col) * 128 + (row & 127);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          static_cast<crucible::U32x4*>(y)[base + j * 8 * 128] = b[t >> 6][(t & 7) * 16 + group_col + j * 8];
        }
      }
    }
  }
}

template <int Rows, bool RoundBf16Out = false, bool HalfOut = false>
__global__ void __launch_bounds__(Rows) MuseTileProductKernel(
    const uint16_t* __restrict__ x_panel, const uint16_t* __restrict__ w_tile,
    const __half* __restrict__ svh, void* __restrict__ y,
    int out_dim, int in_dim, int rows, int out_stride) {
  MuseTileProductBody<Rows, RoundBf16Out, HalfOut, false>(
      x_panel, w_tile, svh, y, out_dim, in_dim, rows, out_stride, nullptr, nullptr);
}

__global__ void __launch_bounds__(256) VisionGeluPanelKernel(
    const uint16_t* x_panel, const uint16_t* w_tile, const __half* svh, uint16_t* y,
    int out_dim, int in_dim, int rows, const float* bias, const __half* down_scale) {
  MuseTileProductBody<256, false, false, true>(
      x_panel, w_tile, svh, y, out_dim, in_dim, rows, out_dim, bias, down_scale);
}

template <int Rows>
__global__ void __launch_bounds__(Rows) MuseTileSiluPanelKernel(
    const uint16_t* __restrict__ x_panel, const uint16_t* __restrict__ w_tile,
    const __half* __restrict__ svh, const __half* __restrict__ gate_half,
    const __half* __restrict__ down_scale, uint16_t* __restrict__ y,
    int out_dim, int in_dim, int rows, bool bf16_act) {
  MuseTileProductBody<Rows, false, false, false, true>(
      x_panel, w_tile, svh, y, out_dim, in_dim, rows, out_dim, nullptr, down_scale, gate_half, bf16_act);
}

inline void LaunchMuseExpand(const uint32_t* tiles, int k, int front_s, int in_dim, int out_dim,
                             uint16_t* fp16_tile, hipStream_t stream) {
  const int exp_blocks = (out_dim >> 7) * (in_dim >> 4);
  auto* dst_u4 = reinterpret_cast<crucible::U32x4*>(fp16_tile);
  if (k == 4) MuseExpandExl3Fp16Kernel<4><<<exp_blocks, 256, 0, stream>>>(tiles, dst_u4, in_dim, out_dim, front_s);
  else if (k == 35) MuseExpandExl3Fp16Kernel<35><<<exp_blocks, 256, 0, stream>>>(tiles, dst_u4, in_dim, out_dim, front_s);
  else if (k == 5) MuseExpandExl3Fp16Kernel<5><<<exp_blocks, 256, 0, stream>>>(tiles, dst_u4, in_dim, out_dim, front_s);
  else if (k == 3) MuseExpandExl3Fp16Kernel<3><<<exp_blocks, 256, 0, stream>>>(tiles, dst_u4, in_dim, out_dim, front_s);
  else if (k == 6) MuseExpandExl3Fp16Kernel<6><<<exp_blocks, 256, 0, stream>>>(tiles, dst_u4, in_dim, out_dim, front_s);
  HIP_OK(hipGetLastError());
}

template <bool RoundBf16Out = false, bool HalfOut = false>
inline void LaunchMuseExpandTileProduct(
    const uint32_t* tiles, const __half* svh, int k, int front_s, int in_dim, int out_dim, int out_stride,
    int rows, const uint16_t* x_panel, uint16_t* fp16_tile, void* dst, hipStream_t stream) {
  LaunchMuseExpand(tiles, k, front_s, in_dim, out_dim, fp16_tile, stream);
  // Very narrow output matrices (k_proj/v_proj: O <= 1024) use 128-row blocks to keep 40 CUs filled;
  // wider projections (q/gate/o/mlp: O >= 2048) use 256-row blocks to halve weight reload traffic!
  if (out_dim <= 1024 && rows <= 2048) {
    const int blocks = ((rows + 127) / 128) * (out_dim >> 7);
    MuseTileProductKernel<128, RoundBf16Out, HalfOut><<<blocks, 128, 0, stream>>>(
        x_panel, fp16_tile, svh, dst, out_dim, in_dim, rows, out_stride);
  } else {
    const int blocks = ((rows + 255) / 256) * (out_dim >> 7);
    MuseTileProductKernel<256, RoundBf16Out, HalfOut><<<blocks, 256, 0, stream>>>(
        x_panel, fp16_tile, svh, dst, out_dim, in_dim, rows, out_stride);
  }
  HIP_OK(hipGetLastError());
}

inline void LaunchMuseExpandSiluPanel(
    const uint32_t* tiles, const __half* svh, int k, int front_s, int in_dim, int out_dim,
    int rows, const uint16_t* x_panel, uint16_t* fp16_tile, const __half* gate_half,
    const __half* down_scale, bool bf16_act, uint16_t* dst_panel, hipStream_t stream) {
  LaunchMuseExpand(tiles, k, front_s, in_dim, out_dim, fp16_tile, stream);
  if (out_dim <= 1024 && rows <= 2048) {
    const int blocks = ((rows + 127) / 128) * (out_dim >> 7);
    MuseTileSiluPanelKernel<128><<<blocks, 128, 0, stream>>>(
        x_panel, fp16_tile, svh, gate_half, down_scale, dst_panel, out_dim, in_dim, rows, bf16_act);
  } else {
    const int blocks = ((rows + 255) / 256) * (out_dim >> 7);
    MuseTileSiluPanelKernel<256><<<blocks, 256, 0, stream>>>(
        x_panel, fp16_tile, svh, gate_half, down_scale, dst_panel, out_dim, in_dim, rows, bf16_act);
  }
  HIP_OK(hipGetLastError());
}

}  // namespace crucible::muse_glimmer
