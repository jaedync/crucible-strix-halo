// SPDX-License-Identifier: Apache-2.0
// EXL3 decode products over row-interleaved FP16 activations. HIP only.
//
// The lanes, the dot order and the XOR reduction are those of LinGemvBody, so a row has the
// same bits for every row count and every input window.
#pragma once
#include <cstddef>
#include <cstdint>

#include "../../exl3/exl3.h"

namespace crucible::nemochonk::flash::window {
using U2 = uint32_t __attribute__((ext_vector_type(2)));
using U4 = uint32_t __attribute__((ext_vector_type(4)));
inline constexpr int kWaves = 8, kThreads = 256;
inline constexpr int kWindowWords = 1024;  // half of the double-buffered input window

// Each lane decodes eight codes. Two trellis words hold them at 2.5 bits or less.
constexpr int CodeWords(int K) { return K == 1 || K == 15 || K == 2 || K == 25 ? 2 : 3; }
// Interleave step for a tile of 1 to 8 rows.
__host__ __device__ constexpr int StrideOf(int rows) { return rows > 4 ? 8 : (rows > 2 ? 4 : rows); }

__device__ __forceinline__ void LocalBarrier() {
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
  __builtin_amdgcn_s_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

// Weight stream of one wave with PF tiles in flight.
template <int K, int PF>
struct WeightRing {
  static constexpr int T = TileDwords(K);
  __amdgpu_buffer_rsrc_t rs;
  int offset[3], shift;
  uint32_t words[PF][3];
  __device__ __forceinline__ WeightRing(const uint32_t* tiles, int blocks, int lane) {
    const LaneWindow<K> win(lane);
    rs = StreamRsrc(tiles, uint32_t(blocks * T * 4));
    shift = win.shift;
#pragma unroll
    for (int j = 0; j < 3; ++j) offset[j] = 4 * ((win.d0 + j) % T);
#pragma unroll
    for (int f = 0; f < PF; ++f) Load(f, f);
  }
  __device__ __forceinline__ void Load(int tile, int f) {
#pragma unroll
    for (int j = 0; j < 3; ++j)
      words[f][j] = j < CodeWords(K) ? __builtin_amdgcn_raw_buffer_load_b32(rs, offset[j], tile * T * 4, kCacheSlcDlc) : 0u;
  }
  __device__ __forceinline__ void Next(int tile, int f, __half2 (&p)[4]) {
    DecodeLane<K, kMulMode>(words[f][0], words[f][1], words[f][2], shift, p);
    Load(tile + PF, f);
    __builtin_amdgcn_sched_barrier(0);
  }
};

template <int R>
struct Sums {
  float lo[R][2] = {}, hi[R][2] = {};
  // block: 16 inputs of Stride rows, one input pair of each row in turn.
  template <int Stride>
  __device__ __forceinline__ void Add(const uint32_t* block, int q, const __half2 (&p)[4]) {
    uint32_t a[Stride], b[Stride];
    if constexpr (Stride >= 4) {
#pragma unroll
      for (int g = 0; g < Stride / 4; ++g) {
        const U4 u = reinterpret_cast<const U4*>(block)[q * (Stride / 4) + g];
        const U4 v = reinterpret_cast<const U4*>(block)[(q + 4) * (Stride / 4) + g];
#pragma unroll
        for (int i = 0; i < 4; ++i) { a[4 * g + i] = u[i]; b[4 * g + i] = v[i]; }
      }
    } else if constexpr (Stride == 2) {
      const U2 u = reinterpret_cast<const U2*>(block)[q], v = reinterpret_cast<const U2*>(block)[q + 4];
      a[0] = u[0]; a[1] = u[1]; b[0] = v[0]; b[1] = v[1];
    } else {
      a[0] = block[q]; b[0] = block[q + 4];
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
      const auto low = __builtin_bit_cast(__half2, a[r]), high = __builtin_bit_cast(__half2, b[r]);
      lo[r][0] = Dot2(p[0], low, lo[r][0]); hi[r][0] = Dot2(p[1], high, hi[r][0]);
      lo[r][1] = Dot2(p[2], low, lo[r][1]); hi[r][1] = Dot2(p[3], high, hi[r][1]);
    }
  }
  __device__ __forceinline__ void Store(float (*partial)[128], int wave, int lane) const {
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        float s = lo[r][j] + hi[r][j];
        s += __shfl_xor(s, 1);
        s += __shfl_xor(s, 2);
        if (!(lane & 3)) partial[r][wave * 16 + (lane >> 2) + j * 8] = s;
      }
  }
};

// Eight waves share a double-buffered 8 KiB window, so LDS use does not grow with the input width.
// tiles: the strip of this wave. blocks: a multiple of 8. The caller sets the barrier after the sums.
template <int K, int R, int Stride, int PF = 8>
__device__ __forceinline__ void SharedGemv(const uint32_t* tiles, const uint32_t* x, int blocks, int wave, int lane,
                                           uint32_t (*buf)[kWindowWords], float (*partial)[128]) {
  static_assert(R <= Stride && kThreads * 4 == kWindowWords);
  constexpr int kSteps = kWindowWords / 8 / Stride, kBytes = kWindowWords * 4;
  static_assert(kSteps % PF == 0);
  const int q = lane & 3, t = threadIdx.x;
  WeightRing<K, PF> w(tiles, blocks, lane);
  const auto xs = StreamRsrc(x, uint32_t(blocks * 8 * Stride * 4));
  Sums<R> sums;
  reinterpret_cast<U4*>(buf[0])[t] = LoadB128<kCacheDefault>(xs, uint32_t(t * 16), 0u);
  U4 next = LoadB128<kCacheDefault>(xs, uint32_t(t * 16), uint32_t(kBytes));
  LocalBarrier();
  for (int win = 0, a = 0; a < blocks; ++win) {
    reinterpret_cast<U4*>(buf[(win + 1) & 1])[t] = next;
    next = LoadB128<kCacheDefault>(xs, uint32_t(t * 16), uint32_t((win + 2) * kBytes));
    const uint32_t* cur = buf[win & 1];
    const int end = min(blocks, a + kSteps);
    for (; a < end; a += PF) {
#pragma unroll
      for (int f = 0; f < PF; ++f) {
        __half2 p[4];
        w.Next(a + f, f, p);
        sums.template Add<Stride>(cur + ((a + f) % kSteps) * 8 * Stride, q, p);
      }
    }
    LocalBarrier();
  }
  sums.Store(partial, wave, lane);
}

// The whole interleaved input is in LDS.
template <int K, int R, int Stride, int PF>
__device__ __forceinline__ void LdsGemv(const uint32_t* tiles, const uint32_t* x, int blocks, int wave, int lane,
                                        float (*partial)[128]) {
  const int q = lane & 3;
  WeightRing<K, PF> w(tiles, blocks, lane);
  Sums<R> sums;
  for (int base = 0; base < blocks; base += PF) {
#pragma unroll
    for (int f = 0; f < PF; ++f) {
      __half2 p[4];
      w.Next(base + f, f, p);
      sums.template Add<Stride>(x + (base + f) * 8 * Stride, q, p);
    }
  }
  sums.Store(partial, wave, lane);
}
}  // namespace crucible::nemochonk::flash::window
