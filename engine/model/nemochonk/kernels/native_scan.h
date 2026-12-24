// SPDX-License-Identifier: Apache-2.0
// Native prefill GDP scan kernel (Design C + pure-DPP interleaved recurrence)
// and bank-aware 256-row BF16 TileProduct (Design I, 32/32 three-bank WMMAs).
#pragma once

#include "g64.h"
#include "gdp.h"

namespace crucible::nemochonk::kernels::native_scan {

namespace detail {

using gdp_detail::Filter;
using gdp_detail::gdp_dot;
using gdp_detail::gdp_hi;
using gdp_detail::gdp_lo;
using gdp_detail::Head;
using gdp_detail::kEps;
using gdp_detail::kKey;
using gdp_detail::kQ;
using gdp_detail::kQK;
using gdp_detail::kScanTile;
using gdp_detail::kSteps;
using gdp_detail::kValue;
using gdp_detail::norm_pair;
using gdp_detail::RoundBf;
using gdp_detail::row_peer;
using gdp_detail::sigmoid;
using gdp_detail::silu;
using gdp_detail::wave_sum;

template <bool Compact>
__device__ __forceinline__ float ReadProjected(const float* qkv_gate, size_t index) {
  if constexpr (Compact) return format::Expand(reinterpret_cast<const uint16_t*>(qkv_gate)[index]);
  else return qkv_gate[index];
}

__device__ __forceinline__ void FlushPanelTile(const uint32_t (&out_stage)[8][36],
                                               uint16_t* __restrict__ panel_out,
                                               int head, int t_flush, int tid) {
  if (tid >= 64) return;
  const int c_local = tid >> 3;
  const int r_off = tid & 7;
  const int row = t_flush + r_off;
  U32x4 vec;
  __builtin_memcpy(&vec, &out_stage[r_off][c_local * 4], 16);
  const size_t dst_idx = (size_t(row >> 7) * 192u + size_t(head * 8 + c_local)) * 128u + size_t(row & 127);
  reinterpret_cast<U32x4*>(panel_out)[dst_idx] = vec;
}

__device__ __forceinline__ void ZeroPanelTail(uint16_t* __restrict__ panel_out,
                                              int head, int rows, int tid, int threads) {
  const int tail_start = rows & 127;
  if (!tail_start) return;
  const size_t panel_base = size_t(rows >> 7) * 192u;
  const int span = 128 - tail_start;
  const int count = span * 8;
  for (int i = tid; i < count; i += threads) {
    const int c_local = i / span;
    const int r_in = tail_start + i % span;
    const size_t dst_idx = (panel_base + size_t(head * 8 + c_local)) * 128u + size_t(r_in);
    reinterpret_cast<U32x4*>(panel_out)[dst_idx] = U32x4{};
  }
}

// Bit-exact interleaved recurrence across Values rows: preserves exact FMA and XOR reduction
// order per value row while interleaving single-cycle DPP reductions across independent rows.
template <int Step, int Values>
__device__ __forceinline__ void RunRecurrenceTile(Head (&heads)[kScanTile],
                                                  float (&matrix)[Values][4 * (32 / Step)],
                                                  int v0, int key_lane) {
  static_assert(Step == 8 || Step == 16);
  constexpr int parts = 32 / Step;
  constexpr int dims = 4 * parts;
  auto column = [&](int i) { return key_lane * parts + (i / parts) * 32 + i % parts; };
#pragma unroll 1
  for (int n = 0; n < kScanTile; ++n) {
    const Head& head = heads[n];
#pragma unroll
    for (int v = 0; v < Values; ++v)
#pragma unroll
      for (int i = 0; i < dims; ++i) matrix[v][i] *= head.alpha;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float key[dims];
#pragma unroll
      for (int i = 0; i < dims; ++i) key[i] = head.qk[(j + 1) % 4][column(i)];
      float dots[Values];
#pragma unroll
      for (int v = 0; v < Values; ++v) {
        if constexpr (Step == 16) {
          float x0 = 0.f, x1 = 0.f;
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            x0 = fmaf(matrix[v][i * 2 + 0], key[i * 2 + 0], x0);
            x1 = fmaf(matrix[v][i * 2 + 1], key[i * 2 + 1], x1);
          }
          dots[v] = x0 + x1;
        } else {
          float x[4] = {};
#pragma unroll
          for (int p = 0; p < 4; ++p)
#pragma unroll
            for (int i = 0; i < 4; ++i) x[p] = fmaf(matrix[v][i * 4 + p], key[i * 4 + p], x[p]);
          dots[v] = (x[0] + x[1]) + (x[2] + x[3]);
        }
      }
#pragma unroll
      for (int v = 0; v < Values; ++v) dots[v] += row_peer<1>(dots[v]);
#pragma unroll
      for (int v = 0; v < Values; ++v) dots[v] += row_peer<2>(dots[v]);
#pragma unroll
      for (int v = 0; v < Values; ++v) dots[v] += row_peer<4>(dots[v]);
      if constexpr (Step == 16) {
#pragma unroll
        for (int v = 0; v < Values; ++v) dots[v] += row_peer<8>(dots[v]);
      }
      if (j == 3) {
        if (!key_lane) {
#pragma unroll
          for (int v = 0; v < Values; ++v) heads[n].readout[v0 + v] = dots[v];
        }
      } else {
#pragma unroll
        for (int v = 0; v < Values; ++v) {
          const float delta = (head.v[j * kValue + v0 + v] - dots[v]) * head.beta[j];
#pragma unroll
          for (int i = 0; i < dims; ++i) matrix[v][i] = fmaf(delta, key[i], matrix[v][i]);
        }
      }
    }
  }
}

// 512-thread whole-head scan with interleaved pure-DPP recurrence and overlapped BF16 K=1536 panel flush.
template <bool Compact, bool PanelOut, int Step, int Values>
static __global__ void __launch_bounds__(512)
    ScanWholeHead512(int rows, GdpWeights w, GdpRows io, uint16_t* __restrict__ panel_out, GdpState state) {
  constexpr int channels = kGdpChannels / kGdpHeads, width = kKey * (1 + kSteps), tile = kScanTile;
  constexpr int threads = 512, parts = 32 / Step, dims = 4 * parts;
  constexpr int gateWave = (channels - width) / 32 + 1;
  alignas(16) __shared__ Head heads[tile];
  alignas(16) __shared__ uint32_t out_stage[PanelOut ? tile : 1][PanelOut ? 36 : 1];

  const int h = blockIdx.x, tid = threadIdx.x, lane = tid % 32, wave = tid / 32;
  const int v0 = (tid / Step) * Values, key_lane = tid % Step;
  auto column = [&](int i) { return key_lane * parts + (i / parts) * 32 + i % parts; };

  float matrix[Values][dims];
  float* src = state.matrix + h * kValue * kKey;
  if (v0 < kValue) {
#pragma unroll
    for (int v = 0; v < Values; ++v)
#pragma unroll
      for (int i = 0; i < dims; ++i) matrix[v][i] = src[(v0 + v) * kKey + column(i)];
  }
  const int qk = tid < kKey ? h * kKey + tid : kQ + h * kSteps * kKey + tid - kKey;
  const int value = kQK + h * kSteps * kValue + tid;
  Filter fq, fv;
  fq.load(w, state.history, qk);
  if (tid < channels - width) fv.load(w, state.history, value);
  const int pair = h * kValue + lane * 2, g = wave - gateWave;
  uint32_t norm = 0;
  if (g >= 0 && g < tile) norm = norm_pair(w.o_norm, kGdpOutput, pair);
  const float rate = -expf(w.a_log[h]), bias = w.dt_bias[h];

  float raw[tile], v[tile];
  auto load = [&](int t) {
#pragma unroll
    for (int i = 0; i < tile; ++i) raw[i] = ReadProjected<Compact>(io.qkv_gate, size_t(t + i) * io.qkv_stride + qk);
    if (tid < channels - width) {
#pragma unroll
      for (int i = 0; i < tile; ++i) v[i] = ReadProjected<Compact>(io.qkv_gate, size_t(t + i) * io.qkv_stride + value);
    }
    if (wave == gateWave - 1) {
      const int col = lane % 4 ? kGdpHeads + h * kSteps + lane % 4 - 1 : h;
      return make_float2(io.decay_beta[size_t(t + lane / 4) * io.logit_stride + col], 0.f);
    } else if (g >= 0 && g < tile) {
      const size_t gate = size_t(t + g) * io.qkv_stride + kGdpChannels + pair;
      return make_float2(ReadProjected<Compact>(io.qkv_gate, gate), ReadProjected<Compact>(io.qkv_gate, gate + 1));
    }
    return make_float2(0.f, 0.f);
  };
  float2 z = load(0);
#pragma unroll 1
  for (int t = 0; t < rows; t += tile) {
    float gate0 = 0.f, gate1 = 0.f;
#pragma unroll
    for (int i = 0; i < tile; ++i) heads[i].qk[tid / kKey][tid % kKey] = fq.next(raw[i]);
    if (tid < channels - width) {
#pragma unroll
      for (int i = 0; i < tile; ++i) heads[i].v[tid] = fv.next(v[i]);
    }
    if (wave == gateWave - 1) {
      if (lane % 4) heads[lane / 4].beta[lane % 4 - 1] = sigmoid(z.x);
      else {
        const float x = z.x + bias;
        heads[lane / 4].alpha = expf(rate * (x > 20.f ? x : log1pf(expf(x))));
      }
    } else if (g >= 0 && g < tile) {
      gate0 = silu(z.x);
      gate1 = silu(z.y);
    }
    __syncthreads();
    if constexpr (PanelOut) {
      if (t > 0) FlushPanelTile(out_stage, panel_out, h, t - tile, tid);
    }
#pragma unroll
    for (int j = 0; j < tile; j += threads / kKey) {
      float* qkp = heads[j + wave / 4].qk[wave % 4];
      float a[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) a[i] = qkp[lane + i * 32];
      float inv = 1.f / sqrtf(gdp_dot(a, a) + 1e-6f);
      if (!(wave % 4)) inv *= 0.08838834764831844f;
#pragma unroll
      for (int i = 0; i < 4; ++i) qkp[lane + i * 32] = a[i] * inv;
    }
    __syncthreads();
    if (t + tile < rows) z = load(t + tile);
    if (v0 < kValue) RunRecurrenceTile<Step, Values>(heads, matrix, v0, key_lane);
    __syncthreads();
    if (g >= 0 && g < tile) {
      const float a = RoundBf(heads[g].readout[lane * 2]) * gate0;
      const float b = RoundBf(heads[g].readout[lane * 2 + 1]) * gate1;
      const float inv = 1.f / sqrtf(wave_sum(a * a + b * b) / kValue + kEps);
      const float y0 = RoundBf(a * inv * gdp_lo(norm));
      const float y1 = RoundBf(b * inv * gdp_hi(norm));
      if constexpr (PanelOut) {
        out_stage[g][lane] = __builtin_amdgcn_perm(__float_as_uint(y1), __float_as_uint(y0), 0x07060302u);
      } else {
        float* y = io.output + size_t(t + g) * io.output_stride + pair;
        y[0] = y0;
        y[1] = y1;
      }
    }
  }
  if constexpr (PanelOut) {
    __syncthreads();
    FlushPanelTile(out_stage, panel_out, h, rows - tile, tid);
    ZeroPanelTail(panel_out, h, rows, tid, threads);
  }
  fq.save(state.history, qk);
  if (tid < channels - width) fv.save(state.history, value);
  if (v0 < kValue) {
#pragma unroll
    for (int v = 0; v < Values; ++v)
#pragma unroll
      for (int i = 0; i < dims; ++i) src[(v0 + v) * kKey + column(i)] = matrix[v][i];
  }
}

}  // namespace detail

template <bool Compact = true>
inline hipError_t LaunchScanPanel(hipStream_t stream, int rows, GdpWeights w, GdpRows io,
                                  uint16_t* panel_out, GdpState state) {
  if (rows <= 0 || (rows % gdp_detail::kScanTile) != 0 || !io.native || io.key || !panel_out)
    return hipErrorInvalidValue;
  if (!w.conv || !w.o_norm || !w.a_log || !w.dt_bias || !io.qkv_gate || !io.decay_beta ||
      !state.matrix || !state.history)
    return hipErrorInvalidValue;
  detail::ScanWholeHead512<Compact, true, 8, 2><<<kGdpHeads, 512, 0, stream>>>(rows, w, io, panel_out, state);
  return hipGetLastError();
}

template <bool Compact = false>
inline hipError_t LaunchScanFp32(hipStream_t stream, int rows, GdpWeights w, GdpRows io, GdpState state) {
  if (rows <= 0 || !io.native || io.key || !gdp_detail::valid(w, io, state)) return hipErrorInvalidValue;
  if (Compact && rows % gdp_detail::kScanTile) return hipErrorInvalidValue;
  const int full = rows - rows % gdp_detail::kScanTile;
  if (full) {
    detail::ScanWholeHead512<Compact, false, 8, 2><<<kGdpHeads, 512, 0, stream>>>(full, w, io, nullptr, state);
    const auto err = hipGetLastError();
    if (err != hipSuccess || full == rows) return err;
    io.qkv_gate += size_t(full) * io.qkv_stride;
    io.decay_beta += size_t(full) * io.logit_stride;
    io.output += size_t(full) * io.output_stride;
  }
  return LaunchGdpPrefill(stream, rows - full, w, io, state);
}

// Design I: bank-aware 256-row BF16 TileProduct copy (32/32 WMMAs at 3 distinct VGPR banks (3,0,1),
// 212 VGPRs, 0 spills, 0 occupancy loss). Leaves stock g64::TileProduct untouched.
namespace tile3b_detail {
using U32x9 = unsigned __attribute__((ext_vector_type(9)));

__device__ __forceinline__ linear::Short16 JoinShiftLead(const U32x4 (&plane)[4][128], int row, int p) {
  const U32x4 lo = plane[p][row];
  const U32x4 hi = plane[p + 1][row];
  U32x9 wide = {0u, lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3]};
  asm volatile("" : "+v"(wide));
  unsigned words[8] = {wide[1], wide[2], wide[3], wide[4], wide[5], wide[6], wide[7], wide[8]};
  return __builtin_bit_cast(linear::Short16, words);
}

__device__ __forceinline__ linear::Short16 JoinShiftTrail(const U32x4 (&plane)[4][128], int row, int p) {
  const U32x4 lo = plane[p][row];
  const U32x4 hi = plane[p + 1][row];
  U32x9 wide = {lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3], 0u};
  asm volatile("" : "+v"(wide));
  unsigned words[8] = {wide[0], wide[1], wide[2], wide[3], wide[4], wide[5], wide[6], wide[7]};
  return __builtin_bit_cast(linear::Short16, words);
}

template <bool Round, bool Compact, bool Partial, class Output>
static __global__ void __launch_bounds__(256)
    TileProduct3Bank256(const uint16_t* __restrict__ x, const uint16_t* __restrict__ w,
                        Output* __restrict__ y, int n, int k, int rows) {
  using namespace linear;
  constexpr int Rows = 256, group = 2;
  __shared__ U32x4 a[2][4][128], b[4][128];
  const auto [cx, ry] = g64::ProductTile<Rows, Partial>(blockIdx.x, n / 128, rows);
  const int t = threadIdx.x, lane = t & 31;
  const int r0 = (t / 64) * 64, c0 = ((t / 32) & 1) * 64 + (lane & 15);
  const auto* in = reinterpret_cast<const uint32_t*>(x + size_t(ry) * Rows * k);
  const auto x0 = StreamRsrc(in, 128 * k * 2);
  const auto x1 = StreamRsrc(in + 128 * k / 2, Partial && ry * Rows + 128 >= rows ? 0 : 128 * k * 2);
  const auto wt = StreamRsrc(reinterpret_cast<const uint32_t*>(w + size_t(cx) * 128 * k), 128 * k * 2);
  U32x4 ra[4], rb[group];
  auto read = [&](int j) {
#pragma unroll
    for (int i = 0; i < 4; ++i)
      ra[i] = LoadB128<0>(i < group ? x0 : x1, (j * 512 + i % group * Rows + t) * 16, 0);
#pragma unroll
    for (int i = 0; i < group; ++i) rb[i] = LoadB128<0>(wt, (j * 512 + i * Rows + t) * 16, 0);
  };
  Float8 acc[4][4] = {};
  read(0);
#pragma unroll 1
  for (int j = 0; j < k / 32; ++j) {
    PanelSync();
#pragma unroll
    for (int i = 0; i < 4; ++i) a[i / group][(t + i * Rows) % 512 / 128][t % 128] = ra[i];
#pragma unroll
    for (int i = 0; i < group; ++i) b[(t + i * Rows) / 128][t % 128] = rb[i];
    read(j + 1);
    PanelSync();
#pragma unroll
    for (int p = 0; p < 4; p += 2) {
      Short16 bb[4];
#pragma unroll
      for (int h = 0; h < 4; ++h) bb[h] = Join(b, c0 + 16 * h, p);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const auto aa = (i & 1) ? JoinShiftTrail(a[r0 / 128], r0 % 128 + 16 * i + (lane & 15), p)
                                : JoinShiftLead(a[r0 / 128], r0 % 128 + 16 * i + (lane & 15), p);
#pragma unroll
        for (int h = 0; h < 4; ++h)
          acc[i][h] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(aa, bb[h], acc[i][h]);
      }
    }
  }
  if constexpr (Compact) {
    static_assert(Round && std::is_same_v<Output, uint16_t>);
#pragma unroll
    for (int i = 0; i < 32; ++i) {
      const int r = ry * Rows + r0 + 2 * i + (lane >> 4);
      if (Partial && r >= rows) continue;
#pragma unroll
      for (int h = 0; h < 4; ++h)
        y[size_t(r) * n + cx * 128 + c0 + h * 16] = format::Bfloat(acc[i / 8][h][i % 8]);
    }
  } else {
    float* dst = y + cx * 128;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
      const int r = ry * Rows + r0 + 2 * i + (lane >> 4);
      if (Partial && r >= rows) continue;
#pragma unroll
      for (int h = 0; h < 4; ++h) {
        const float v = acc[i / 8][h][i % 8];
        dst[size_t(r) * n + c0 + h * 16] = Round ? format::Expand(format::Bfloat(v)) : v;
      }
    }
  }
}
}  // namespace tile3b_detail

template <bool Round, bool Compact = false, class Output>
inline hipError_t MultiplyTiles3Bank(const uint16_t* x, const uint16_t* w, Output* y,
                                     int n, int k, int rows) {
  if (rows <= 0 || n <= 0 || (n % 128) != 0 || k <= 0 || (k % 32) != 0 || !x || !w || !y)
    return hipErrorInvalidValue;
  const int blocks = ((rows + 255) / 256) * (n / 128);
  if (rows % 512 == 0)
    tile3b_detail::TileProduct3Bank256<Round, Compact, false><<<blocks, 256>>>(x, w, y, n, k, 0);
  else
    tile3b_detail::TileProduct3Bank256<Round, Compact, true><<<blocks, 256>>>(x, w, y, n, k, rows);
  return hipGetLastError();
}

}  // namespace crucible::nemochonk::kernels::native_scan
