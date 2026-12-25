// SPDX-License-Identifier: Apache-2.0
// Native prefill GDP scan kernel (Design C + pure-DPP interleaved recurrence).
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

template <bool Compact>
inline GdpRows AdvanceGdpIo(GdpRows io, int row_offset) noexcept {
  if (row_offset <= 0) return io;
  if constexpr (Compact) {
    io.qkv_gate = reinterpret_cast<const float*>(
        reinterpret_cast<const uint16_t*>(io.qkv_gate) + size_t(row_offset) * size_t(io.qkv_stride));
  } else {
    io.qkv_gate += size_t(row_offset) * size_t(io.qkv_stride);
  }
  io.decay_beta += size_t(row_offset) * size_t(io.logit_stride);
  if (io.output) io.output += size_t(row_offset) * size_t(io.output_stride);
  if (io.key) {
    io.key += size_t(row_offset) * 9216u;
    io.value += size_t(row_offset) * 4608u;
    io.gate += size_t(row_offset) * 1536u;
    io.beta += size_t(row_offset) * 72u;
  }
  return io;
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
                                              int head, int total_rows, int tid, int threads) {
  const int tail_start = total_rows & 127;
  if (!tail_start) return;
  const size_t panel_base = size_t(total_rows >> 7) * 192u;
  const int span = 128 - tail_start;
  const int count = span * 8;
  for (int i = tid; i < count; i += threads) {
    const int c_local = i / span;
    const int r_in = tail_start + i % span;
    const size_t dst_idx = (panel_base + size_t(head * 8 + c_local)) * 128u + size_t(r_in);
    reinterpret_cast<U32x4*>(panel_out)[dst_idx] = U32x4{};
  }
}

static __global__ void __launch_bounds__(256)
    ZeroPanelTailKernel(uint16_t* __restrict__ panel_out, int total_rows) {
  ZeroPanelTail(panel_out, blockIdx.x, total_rows, threadIdx.x, 256);
}

// Single-row recurrence step with bit-exact FMA and XOR reduction order per value row.
template <int Step, int Values>
__device__ __forceinline__ void RunRecurrenceRow(Head& head, float (&matrix)[Values][4 * (32 / Step)],
                                                 int v0, int key_lane) {
  static_assert(Step == 8 || Step == 16);
  constexpr int parts = 32 / Step;
  constexpr int dims = 4 * parts;
  auto column = [&](int i) { return key_lane * parts + (i / parts) * 32 + i % parts; };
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
        for (int v = 0; v < Values; ++v) head.readout[v0 + v] = dots[v];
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

template <int Step, int Values>
__device__ __forceinline__ void RunRecurrenceTile(Head (&heads)[kScanTile],
                                                  float (&matrix)[Values][4 * (32 / Step)],
                                                  int v0, int key_lane) {
#pragma unroll 1
  for (int n = 0; n < kScanTile; ++n) RunRecurrenceRow<Step, Values>(heads[n], matrix, v0, key_lane);
}

// 512-thread whole-head tail scan for 1..7 trailing rows (or any packed row span not divisible by 8).
template <bool Compact, bool PanelOut>
static __global__ void __launch_bounds__(512)
    ScanTail512(int rows, GdpWeights w, GdpRows io, uint16_t* __restrict__ panel_out, GdpState state,
                int row_base, bool zero_tail) {
  constexpr int channels = kGdpChannels / kGdpHeads, width = kKey * (1 + kSteps);
  constexpr int Step = 8, Values = 2, parts = 32 / Step, dims = 4 * parts;
  constexpr int gateWave = (channels - width) / 32 + 1;
  alignas(16) __shared__ Head head;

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
  const int pair = h * kValue + lane * 2;
  const uint32_t norm = (wave == gateWave) ? norm_pair(w.o_norm, kGdpOutput, pair) : 0u;
  const float rate = -expf(w.a_log[h]), bias = w.dt_bias[h];

#pragma unroll 1
  for (int t = 0; t < rows; ++t) {
    head.qk[tid / kKey][tid % kKey] = fq.next(ReadProjected<Compact>(io.qkv_gate, size_t(t) * io.qkv_stride + qk));
    if (tid < channels - width) {
      head.v[tid] = fv.next(ReadProjected<Compact>(io.qkv_gate, size_t(t) * io.qkv_stride + value));
    }
    float gate0 = 0.f, gate1 = 0.f;
    if (wave == gateWave - 1 && lane < 4) {
      const int col = lane ? kGdpHeads + h * kSteps + lane - 1 : h;
      const float lv = io.decay_beta[size_t(t) * io.logit_stride + col];
      if (lane) head.beta[lane - 1] = sigmoid(lv);
      else {
        const float x = lv + bias;
        head.alpha = expf(rate * (x > 20.f ? x : log1pf(expf(x))));
      }
    } else if (wave == gateWave) {
      const size_t gate = size_t(t) * io.qkv_stride + kGdpChannels + pair;
      gate0 = silu(ReadProjected<Compact>(io.qkv_gate, gate));
      gate1 = silu(ReadProjected<Compact>(io.qkv_gate, gate + 1));
    }
    __syncthreads();
    if (wave < 4) {
      float* qkp = head.qk[wave];
      float a[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) a[i] = qkp[lane + i * 32];
      float inv = 1.f / sqrtf(gdp_dot(a, a) + 1e-6f);
      if (!wave) inv *= 0.08838834764831844f;
#pragma unroll
      for (int i = 0; i < 4; ++i) qkp[lane + i * 32] = a[i] * inv;
    }
    __syncthreads();
    if (v0 < kValue) RunRecurrenceRow<Step, Values>(head, matrix, v0, key_lane);
    __syncthreads();
    if (wave == gateWave) {
      const float a = RoundBf(head.readout[lane * 2]) * gate0;
      const float b = RoundBf(head.readout[lane * 2 + 1]) * gate1;
      const float inv = 1.f / sqrtf(wave_sum(a * a + b * b) / kValue + kEps);
      const float y0 = RoundBf(a * inv * gdp_lo(norm));
      const float y1 = RoundBf(b * inv * gdp_hi(norm));
      if constexpr (PanelOut) {
        const int row = row_base + t;
        const size_t dst_idx = (size_t(row >> 7) * 192u + size_t(h * 8 + (lane >> 2))) * 128u + size_t(row & 127);
        reinterpret_cast<uint32_t*>(panel_out)[dst_idx * 4u + (lane & 3)] =
            __builtin_amdgcn_perm(__float_as_uint(y1), __float_as_uint(y0), 0x07060302u);
      } else {
        float* y = io.output + size_t(t) * io.output_stride + pair;
        y[0] = y0;
        y[1] = y1;
      }
    }
    __syncthreads();
  }
  if constexpr (PanelOut) {
    if (zero_tail) ZeroPanelTail(panel_out, h, row_base + rows, tid, 512);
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

// 512-thread whole-head scan with interleaved pure-DPP recurrence and overlapped BF16 K=1536 panel flush.
template <bool Compact, bool PanelOut, int Step, int Values>
static __global__ void __launch_bounds__(512)
    ScanWholeHead512(int rows, GdpWeights w, GdpRows io, uint16_t* __restrict__ panel_out, GdpState state,
                     int row_base = 0, bool zero_tail = true) {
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
      if (t > 0) FlushPanelTile(out_stage, panel_out, h, row_base + t - tile, tid);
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
    FlushPanelTile(out_stage, panel_out, h, row_base + rows - tile, tid);
    if (zero_tail) ZeroPanelTail(panel_out, h, row_base + rows, tid, threads);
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
                                  uint16_t* panel_out, GdpState state, int row_base = 0, bool zero_tail = true) {
  if (rows <= 0 || row_base < 0 || !io.native || io.key || !panel_out) return hipErrorInvalidValue;
  if (!w.conv || !w.o_norm || !w.a_log || !w.dt_bias || !io.qkv_gate || !io.decay_beta ||
      !state.matrix || !state.history)
    return hipErrorInvalidValue;
  const int full = rows - rows % gdp_detail::kScanTile;
  const int tail = rows - full;
  if (full) {
    detail::ScanWholeHead512<Compact, true, 8, 2><<<kGdpHeads, 512, 0, stream>>>(
        full, w, io, panel_out, state, row_base, zero_tail && tail == 0);
    const auto err = hipGetLastError();
    if (err != hipSuccess || tail == 0) return err;
    io = detail::AdvanceGdpIo<Compact>(io, full);
  }
  detail::ScanTail512<Compact, true><<<kGdpHeads, 512, 0, stream>>>(
      tail, w, io, panel_out, state, row_base + full, zero_tail);
  return hipGetLastError();
}

template <bool Compact = false>
inline hipError_t LaunchScanFp32(hipStream_t stream, int rows, GdpWeights w, GdpRows io, GdpState state) {
  if (rows <= 0 || !io.native || io.key || !gdp_detail::valid(w, io, state)) return hipErrorInvalidValue;
  const int full = rows - rows % gdp_detail::kScanTile;
  const int tail = rows - full;
  if (full) {
    detail::ScanWholeHead512<Compact, false, 8, 2><<<kGdpHeads, 512, 0, stream>>>(
        full, w, io, nullptr, state, 0, false);
    const auto err = hipGetLastError();
    if (err != hipSuccess || tail == 0) return err;
    io = detail::AdvanceGdpIo<Compact>(io, full);
  }
  detail::ScanTail512<Compact, false><<<kGdpHeads, 512, 0, stream>>>(tail, w, io, nullptr, state, 0, false);
  return hipGetLastError();
}

}  // namespace crucible::nemochonk::kernels::native_scan
