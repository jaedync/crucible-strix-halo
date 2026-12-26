// SPDX-License-Identifier: Apache-2.0
// Balanced native prefill GDP scan: four workgroups for each head, with the keys in a small ring (gfx1151).
//
// ScanWholeHead512 gives one head to one workgroup. Then 24 workgroups run on 20 WGPs: four WGPs get two heads and
// the others wait for them. Here a head is four units of 16 value rows, so 96 equal units share the WGPs.
// Each value row keeps its operations and their order, so the output and the state keep their bits. The one
// exception is a SiLU input in (-88.73, -87.33): see QuickSilu.
#pragma once

#include "native_scan.h"

namespace crucible::nemochonk::kernels::native_scan {

// Memory that the four units of a head share. Unit u filters and normalizes vector u of the query and the three
// keys, kLead tiles ahead, and every unit reads all four vectors. Unit u also owns the values of its rows.
struct ScanRing {
  static constexpr int kUnits = 4, kUnitRows = gdp_detail::kValue / kUnits, kTile = gdp_detail::kScanTile;
  static constexpr int kSlots = 4, kLead = 3, kSumSlots = 4;
  static constexpr int kLine = 32;  // Floats in a cache line.
  // A unit finishes a tile two steps after its scan. The sums of the other units then hold it at most two steps
  // ahead, so four slots are enough. A key slot is free when all units have copied the tile that it held.
  static_assert(kSlots > kLead && kLead >= 2 && kSumSlots >= 4);
  static constexpr size_t kKeys = size_t(kSlots) * kTile * kUnits * gdp_detail::kKey;
  static constexpr size_t kSums = size_t(kSumSlots) * kUnits * kLine;
  enum Count { kMade, kUsed, kSummed, kCounts };
  static constexpr size_t kCountFloats = size_t(kGdpHeads) * kCounts * kLine;
  static constexpr size_t kFloats = kCountFloats + size_t(kGdpHeads) * (kKeys + kSums);

  float* base;

  __device__ __forceinline__ int* Counts(int head, Count kind) const {
    return reinterpret_cast<int*>(base) + (head * kCounts + kind) * kLine;
  }
  __device__ __forceinline__ float* Vector(int head, int tile, int row, int vector) const {
    return base + kCountFloats + size_t(head) * (kKeys + kSums) +
           ((tile % kSlots * kTile + row) * kUnits + vector) * gdp_detail::kKey;
  }
  __device__ __forceinline__ float* Sum(int head, int tile, int unit) const {
    return base + kCountFloats + size_t(head) * (kKeys + kSums) + kKeys + (tile % kSumSlots * kUnits + unit) * kLine;
  }
  // Wait until every unit of a head has done count tiles. The dispatcher starts workgroups in index order, so the
  // four units of the lowest head that is not done are all resident.
  __device__ __forceinline__ static void Wait(const int* counts, int count) {
    const int* own = counts + (threadIdx.x & (kUnits - 1));
    while (__ballot(__hip_atomic_load(own, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) < count))
      __builtin_amdgcn_s_sleep(1);
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
  }
  __device__ __forceinline__ static void Signal(int* count, int value) {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    if (!(threadIdx.x & 31)) __hip_atomic_store(count, value, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  }
};

namespace ring_detail {

using namespace detail;
constexpr int kTile = ScanRing::kTile, kRows = ScanRing::kUnitRows;

struct UnitStage {
  U32x4 key[kTile][4][kKey / 4];  // [token][query, then three keys]
  U32x4 scalar[kTile];            // alpha, then three beta
  float value[kTile][kSteps][kRows];
  float readout[2][kTile][kRows];  // [tile parity]
};

__device__ __forceinline__ void StageBarrier() {
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
  __builtin_amdgcn_s_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

// The bits of gdp_detail::silu for each finite x, except in (-88.73, -87.33): there the result is 0, and the exact
// one is below 2^-119. The exponential is the library sequence with one clamp, which also keeps y finite. For the
// reciprocal, one fused Newton step rounds correctly.
__device__ __forceinline__ float QuickSilu(float x) {
  // A fused p - n counts the rounding error of p twice, because q has it already.
#pragma clang fp contract(off)
  const float z = __builtin_amdgcn_fmed3f(x, -88.5f, 104.f);
  const float p = z * -0x1.715476p+0f, n = rintf(p);
  const float q = fmaf(z, -0x1.4ae0bep-26f, fmaf(z, -0x1.715476p+0f, -p));
  const float y = 1.f + __builtin_amdgcn_ldexpf(__builtin_amdgcn_exp2f((p - n) + q), int(n));
  const float r = __builtin_amdgcn_rcpf(y);
  return x * fmaf(fmaf(-y, r, 1.f), r, r);
}

__device__ __forceinline__ float NextSample(Filter& f, float raw) {
  float x = f.oldest * gdp_lo(f.w01);
  x = fmaf(f.middle, gdp_hi(f.w01), x);
  x = fmaf(f.latest, gdp_lo(f.w23), x);
  x = fmaf(raw, gdp_hi(f.w23), x);
  f.oldest = f.middle;
  f.middle = f.latest;
  f.latest = raw;
  return QuickSilu(x);
}

struct Unit {
  GdpWeights w;
  GdpRows io;
  uint16_t* panel;
  GdpState state;
  ScanRing ring;
  int tiles, head, unit, wave, lane, row_base;
};

// Every wave of a unit copies one vector of the next tile from the ring to LDS.
struct KeyCopy {
  U32x4 data[kTile];

  __device__ __forceinline__ void Load(const Unit& a, int tile) {
    if (tile >= a.tiles) return;
    ScanRing::Wait(a.ring.Counts(a.head, ScanRing::kMade), tile + 1);
    const auto* src = reinterpret_cast<const U32x4*>(a.ring.Vector(a.head, tile, 0, a.wave)) + a.lane;
#pragma unroll
    for (int r = 0; r < kTile; ++r) data[r] = src[r * ScanRing::kUnits * kKey / 4];
  }
  __device__ __forceinline__ void Store(const Unit& a, UnitStage& lds) const {
#pragma unroll
    for (int r = 0; r < kTile; ++r) lds.key[r][a.wave][a.lane] = data[r];
  }
};

using Float4 = float __attribute__((ext_vector_type(4)));

// Two value rows for each eight lanes. The reduction tree is the one of RunRecurrenceTile<8, 2>.
__device__ __forceinline__ void ScanRows(const Unit& a, int part, UnitStage& lds) {
  constexpr int Values = 2;
  const int key_lane = a.lane & 7, row = part * 8 + (a.lane >> 3) * Values;
  Float4 state[Values][4];
  auto* saved = reinterpret_cast<Float4*>(a.state.matrix + ((size_t(a.head) * kValue + a.unit * kRows) + row) * kKey);
#pragma unroll
  for (int v = 0; v < Values; ++v)
#pragma unroll
    for (int i = 0; i < 4; ++i) state[v][i] = saved[v * (kKey / 4) + i * 8 + key_lane];
  KeyCopy copy;
  copy.Load(a, 0);
#pragma unroll 1
  for (int tile = 0; tile < a.tiles; ++tile) {
    copy.Store(a, lds);
    StageBarrier();
    copy.Load(a, tile + 1);
#pragma unroll 1
    for (int n = 0; n < kTile; ++n) {
      const Float4 scalar = __builtin_bit_cast(Float4, lds.scalar[n]);
#pragma unroll
      for (int v = 0; v < Values; ++v)
#pragma unroll
        for (int i = 0; i < 4; ++i) state[v][i] *= scalar.x;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        Float4 key[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) key[i] = __builtin_bit_cast(Float4, lds.key[n][(j + 1) % 4][i * 8 + key_lane]);
        float dot[Values];
#pragma unroll
        for (int v = 0; v < Values; ++v) {
          float x[4] = {};
#pragma unroll
          for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int p = 0; p < 4; ++p) x[p] = fmaf(state[v][i][p], key[i][p], x[p]);
          dot[v] = (x[0] + x[1]) + (x[2] + x[3]);
        }
#pragma unroll
        for (int v = 0; v < Values; ++v) dot[v] += row_peer<1>(dot[v]);
#pragma unroll
        for (int v = 0; v < Values; ++v) dot[v] += row_peer<2>(dot[v]);
#pragma unroll
        for (int v = 0; v < Values; ++v) dot[v] += row_peer<4>(dot[v]);
        if (j == 3) {
          if (!key_lane)
#pragma unroll
            for (int v = 0; v < Values; ++v) lds.readout[tile & 1][n][row + v] = dot[v];
        } else {
#pragma unroll
          for (int v = 0; v < Values; ++v) {
            const float delta = (lds.value[n][j][row + v] - dot[v]) * scalar[j + 1];
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
              for (int p = 0; p < 4; ++p) state[v][i][p] = fmaf(delta, key[i][p], state[v][i][p]);
          }
        }
      }
    }
    StageBarrier();
  }
#pragma unroll
  for (int v = 0; v < Values; ++v)
#pragma unroll
    for (int i = 0; i < 4; ++i) saved[v * (kKey / 4) + i * 8 + key_lane] = state[v][i];
}

// Filter and normalize one of the four vectors of the head.
template <bool Compact>
__device__ __forceinline__ void MakeKeys(const Unit& a, UnitStage& lds) {
  const int first = a.lane + (a.unit ? kQ + (a.head * kSteps + a.unit - 1) * kKey : a.head * kKey);
  Filter filter[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) filter[i].load(a.w, a.state.history, first + i * 32);
  float raw[kTile][4];
  auto load = [&](int tile) {
    if (tile >= a.tiles) return;
#pragma unroll
    for (int r = 0; r < kTile; ++r)
#pragma unroll
      for (int i = 0; i < 4; ++i)
        raw[r][i] =
            ReadProjected<Compact>(a.io.qkv_gate, size_t(tile * kTile + r) * a.io.qkv_stride + first + i * 32);
  };
  auto make = [&](int tile) {
    if (tile >= a.tiles) return;
    ScanRing::Wait(a.ring.Counts(a.head, ScanRing::kUsed), tile + 1 - ScanRing::kSlots);
    float* out = a.ring.Vector(a.head, tile, 0, a.unit) + a.lane;
    float now[kTile][4];
#pragma unroll
    for (int r = 0; r < kTile; ++r)
#pragma unroll
      for (int i = 0; i < 4; ++i) now[r][i] = raw[r][i];
    load(tile + 1);
#pragma unroll
    for (int r = 0; r < kTile; ++r) {
      float x[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) x[i] = NextSample(filter[i], now[r][i]);
      float inv = 1.f / sqrtf(gdp_dot(x, x) + 1e-6f);
      if (!a.unit) inv *= 0.08838834764831844f;
#pragma unroll
      for (int i = 0; i < 4; ++i) out[r * ScanRing::kUnits * kKey + i * 32] = x[i] * inv;
    }
    ScanRing::Signal(a.ring.Counts(a.head, ScanRing::kMade) + a.unit, tile + 1);
  };
  load(0);
#pragma unroll 1
  for (int tile = 0; tile < ScanRing::kLead; ++tile) make(tile);
  KeyCopy copy;
  copy.Load(a, 0);
#pragma unroll 1
  for (int tile = 0; tile < a.tiles; ++tile) {
    copy.Store(a, lds);
    StageBarrier();
    ScanRing::Signal(a.ring.Counts(a.head, ScanRing::kUsed) + a.unit, tile + 1);
    copy.Load(a, tile + 1);
    make(tile + ScanRing::kLead);
    StageBarrier();
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) filter[i].save(a.state.history, first + i * 32);
}

// Filter the values of the unit, compute the scalars, then gate and normalize the readout of finished tiles.
template <bool Compact>
__device__ __forceinline__ void MakeValuesAndOutput(const Unit& a, UnitStage& lds) {
  const int lane = a.lane;
  // The second slot has 16 values for 32 lanes: two lanes do the same work.
  const int slot[2] = {lane, 32 + (lane & 15)};
  int channel[2];
  Filter filter[2];
#pragma unroll
  for (int s = 0; s < 2; ++s) {
    channel[s] = kQK + (a.head * kSteps + slot[s] / kRows) * kValue + a.unit * kRows + slot[s] % kRows;
    filter[s].load(a.w, a.state.history, channel[s]);
  }
  const float rate = -expf(a.w.a_log[a.head]), bias = a.w.dt_bias[a.head];
  const int scalar_col = lane % 4 ? kGdpHeads + a.head * kSteps + lane % 4 - 1 : a.head;
  const int pair = lane & 7, row0 = lane >> 3, column = a.head * kValue + a.unit * kRows + 2 * pair;
  const uint32_t norm = norm_pair(a.w.o_norm, kGdpOutput, column);

  float raw[kTile][2], logit, gate_raw[2][2];
  auto load = [&](int tile) {
    if (tile >= a.tiles) return;
    const size_t first = size_t(tile) * kTile;
#pragma unroll
    for (int r = 0; r < kTile; ++r)
#pragma unroll
      for (int s = 0; s < 2; ++s)
        raw[r][s] = ReadProjected<Compact>(a.io.qkv_gate, (first + r) * a.io.qkv_stride + channel[s]);
    logit = a.io.decay_beta[(first + lane / 4) * a.io.logit_stride + scalar_col];
  };
  auto load_gate = [&](int tile) {
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const size_t at = (size_t(tile) * kTile + row0 + 4 * k) * a.io.qkv_stride + kGdpChannels + column;
      gate_raw[k][0] = ReadProjected<Compact>(a.io.qkv_gate, at);
      gate_raw[k][1] = ReadProjected<Compact>(a.io.qkv_gate, at + 1);
    }
  };
  float value[kTile][2], scalar = 0.f;
  auto filter_tile = [&] {
#pragma unroll
    for (int r = 0; r < kTile; ++r)
#pragma unroll
      for (int s = 0; s < 2; ++s) value[r][s] = NextSample(filter[s], raw[r][s]);
    if (lane % 4) scalar = sigmoid(logit);
    else {
      const float x = logit + bias;
      scalar = expf(rate * (x > 20.f ? x : log1pf(expf(x))));
    }
  };
  float done[2][2];  // Gated readout of the tile whose sums are in the ring.
  auto finish = [&](int tile) {
    ScanRing::Wait(a.ring.Counts(a.head, ScanRing::kSummed), tile + 1);
    float sums[2][ScanRing::kUnits];
#pragma unroll
    for (int k = 0; k < 2; ++k)
#pragma unroll
      for (int u = 0; u < ScanRing::kUnits; ++u) sums[k][u] = a.ring.Sum(a.head, tile, u)[row0 + 4 * k];
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const float sum = (sums[k][0] + sums[k][1]) + (sums[k][2] + sums[k][3]);
      const float inv = 1.f / sqrtf(sum / kValue + kEps);
      const float y0 = RoundBf(done[k][0] * inv * gdp_lo(norm));
      const float y1 = RoundBf(done[k][1] * inv * gdp_hi(norm));
      const int row = a.row_base + tile * kTile + row0 + 4 * k;
      const size_t at = (size_t(row >> 7) * (kGdpOutput / 8) + column / 8) * 128 + (row & 127);
      reinterpret_cast<uint32_t*>(a.panel)[at * 4 + pair % 4] =
          __builtin_amdgcn_perm(__float_as_uint(y1), __float_as_uint(y0), 0x07060302u);
    }
  };
  auto gate = [&](int tile) {
    float sum[2];
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const float* readout = &lds.readout[tile & 1][row0 + 4 * k][2 * pair];
      const float x = RoundBf(readout[0]) * QuickSilu(gate_raw[k][0]);
      const float y = RoundBf(readout[1]) * QuickSilu(gate_raw[k][1]);
      sum[k] = x * x + y * y;
      done[k][0] = x;
      done[k][1] = y;
    }
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      sum[k] += row_peer<1>(sum[k]);
      sum[k] += row_peer<2>(sum[k]);
      sum[k] += row_peer<4>(sum[k]);
      if (!pair) a.ring.Sum(a.head, tile, a.unit)[row0 + 4 * k] = sum[k];
    }
    ScanRing::Signal(a.ring.Counts(a.head, ScanRing::kSummed) + a.unit, tile + 1);
  };

  load(0);
  filter_tile();
  load(1);
  KeyCopy copy;
  copy.Load(a, 0);
#pragma unroll 1
  for (int tile = 0; tile < a.tiles; ++tile) {
    copy.Store(a, lds);
#pragma unroll
    for (int r = 0; r < kTile; ++r)
#pragma unroll
      for (int s = 0; s < 2; ++s) lds.value[r][slot[s] / kRows][slot[s] % kRows] = value[r][s];
    reinterpret_cast<float*>(lds.scalar)[lane] = scalar;
    StageBarrier();
    copy.Load(a, tile + 1);
    if (tile + 1 < a.tiles) {
      filter_tile();
      load(tile + 2);
    }
    if (tile > 1) finish(tile - 2);
    if (tile) gate(tile - 1);
    load_gate(tile);
    StageBarrier();
  }
  if (a.tiles > 1) finish(a.tiles - 2);
  gate(a.tiles - 1);
  finish(a.tiles - 1);
#pragma unroll
  for (int s = 0; s < 2; ++s) filter[s].save(a.state.history, channel[s]);
}

template <bool Compact>
static __global__ void __launch_bounds__(128)
    ScanUnits(int rows, GdpWeights w, GdpRows io, uint16_t* panel, GdpState state, ScanRing ring, int row_base) {
  __shared__ UnitStage lds;
  const int block = blockIdx.x, tid = threadIdx.x, wave = tid / 32;
  const Unit unit{w, io, panel, state, ring, rows / kTile, block / ScanRing::kUnits, block % ScanRing::kUnits, wave,
                  tid % 32, row_base};
  // Wave n of each workgroup runs on the same SIMD of its WGP. Without this turn by head, the slow recurrence waves of
  // all units share two of the four SIMDs.
  const int role = (wave + unit.head) & 3;
  if (role < 2) ScanRows(unit, role, lds);
  else if (role == 2) MakeKeys<Compact>(unit, lds);
  else MakeValuesAndOutput<Compact>(unit, lds);
}

}  // namespace ring_detail

// Same contract as LaunchScanPanel, and the same output bits except for the SiLU range that QuickSilu names.
// Supports arbitrary rows > 0 and arbitrary panel row_base >= 0; ring_memory holds ScanRing::kFloats floats.
template <bool Compact = true>
inline hipError_t LaunchScanRing(hipStream_t stream, int rows, GdpWeights w, GdpRows io, uint16_t* panel_out,
                                 GdpState state, float* ring_memory, int row_base = 0, bool zero_tail = true) {
  if (!ring_memory) return LaunchScanPanel<Compact>(stream, rows, w, io, panel_out, state, row_base, zero_tail);
  if (rows <= 0 || row_base < 0 || !io.native || io.key || !panel_out || !w.conv || !w.o_norm || !w.a_log ||
      !w.dt_bias || !io.qkv_gate || !io.decay_beta || !state.matrix || !state.history)
    return hipErrorInvalidValue;
  const int full = rows - rows % gdp_detail::kScanTile;
  const int tail = rows - full;
  if (full) {
    const auto status = hipMemsetAsync(ring_memory, 0, ScanRing::kCountFloats * sizeof(float), stream);
    if (status != hipSuccess) return status;
    ring_detail::ScanUnits<Compact><<<kGdpHeads * ScanRing::kUnits, 128, 0, stream>>>(
        full, w, io, panel_out, state, ScanRing{ring_memory}, row_base);
    const auto err = hipGetLastError();
    if (err != hipSuccess) return err;
    io = detail::AdvanceGdpIo<Compact>(io, full);
  }
  if (tail) {
    detail::ScanTail512<Compact, true><<<kGdpHeads, 512, 0, stream>>>(
        tail, w, io, panel_out, state, row_base + full, zero_tail);
    return hipGetLastError();
  }
  if (zero_tail && ((row_base + rows) & 127) != 0) {
    detail::ZeroPanelTailKernel<<<kGdpHeads, 256, 0, stream>>>(panel_out, row_base + rows);
    return hipGetLastError();
  }
  return hipSuccess;
}

}  // namespace crucible::nemochonk::kernels::native_scan
