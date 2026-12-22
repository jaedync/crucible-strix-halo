// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "kernels/g64.h"
#include "../../exl3/lin_fused.h"

namespace crucible::nemochonk::kernels::g64 {
// Keep both Hadamards on the activations. Folding them into the weights
// changes the FP16 rounding before WMMA, so cached tails disagree with
// FrontPrefill. Decode only the codebook, once for all rows in this pass.
template<int K>
static __global__ void __launch_bounds__(256) ExpandTrunk(
    const uint32_t* __restrict__ tiles, U32x4* __restrict__ dst, int in, int out, int splits) {
  constexpr int T = TileDwords(K);
  const int lane = threadIdx.x & 31, wave = threadIdx.x / 32;
  const int a = blockIdx.x % (in / 16), b = blockIdx.x / (in / 16) * 8 + wave;
  const auto* tile = tiles + FrontTile(b, a, in / 16, out / 16, splits) * T;
  const LaneWindow<K> win(lane);
  __half2 pair[4];
  DecodeLane<K, kMulTrue16>(tile[win.d0], tile[(win.d0 + 1) % T],
                           K >= 5 ? tile[(win.d0 + 2) % T] : 0, win.shift, pair);
  __shared__ uint32_t stage[8 * kGemmWaveWords];
  const auto frag = GemmBFragment<true>(pair, stage + wave * kGemmWaveWords, lane);
  if (lane < 16) {
    U32x4 p[2];
    __builtin_memcpy(p, &frag, sizeof(p));
    auto* col = dst + blockIdx.x * 256 + wave * 16 + lane;
    col[0] = p[0];
    col[128] = p[1];
  }
}

// W1 and W2 use groups of 32 MX values. The activation table includes
// the dense clamp and the BF16 rounding after the square.
__device__ __forceinline__ void PrepareTrunk(float (&x)[4], const uint16_t* activation) {
  uint16_t raw[4];
  int peak = 0;
#pragma unroll
  for (int h = 0; h < 4; ++h) {
    const auto bits = format::Bfloat(x[h]);
    raw[h] = activation ? activation[bits] : bits;
    peak = max(peak, raw[h] & 0x7fff);
  }
#pragma unroll
  for (int d = 4; d; d /= 2) peak = max(peak, __shfl_xor(peak, d, 8));
#pragma unroll
  for (int h = 0; h < 4; ++h) x[h] = format::Expand(linear::PrepareAtPeak(raw[h], peak));
}

// A GDP row has four different input transforms. Share its global read,
// and transpose the eight-half vectors in LDS for consecutive stores.
template<int Count> struct TrunkScales { const __half* data[Count]; };

template<bool Prepare, class Input, int Count>
static __global__ void PackTrunk(const Input* x, TrunkScales<Count> scales, U32x4* dst, int k, int rows,
                                 const uint16_t* activation) {
  const int t = threadIdx.x, lane = t & 31;
  const int r0 = blockIdx.y * 16, c0 = blockIdx.x * 128;
  constexpr bool panel = Count == 4 && std::is_same_v<Input, uint16_t>;
  __shared__ U32x4 stage[Count + int(panel)][16][17];
  if constexpr (panel) {
    // Aligned GDP passes share the BF16 panel with the decay and beta
    // projections. Transpose each strip back to rows before the transforms.
    const int offset = ((r0 / 128) * (k / 8) + c0 / 8 + t / 16) * 128 + r0 % 128 + t % 16;
    stage[Count][t % 16][t / 16] = reinterpret_cast<const U32x4*>(x)[offset];
    __syncthreads();
  }
#pragma unroll
  for (int i = 0; i < 16; i += 8) {
    const int row = i + t / 32, c = c0 + lane * 4;
    float src[4] = {};
    if (r0 + row < rows) {
      const Input* in;
      if constexpr (panel) in = reinterpret_cast<const uint16_t*>(stage[Count][row]) + lane * 4;
      else in = x + (r0 + row) * k + c;
#pragma unroll
      for (int h = 0; h < 4; ++h) {
        if constexpr (std::is_same_v<Input, float>) src[h] = in[h];
        else src[h] = format::Expand(in[h]);
      }
      if constexpr (Prepare) PrepareTrunk(src, activation);
    }
#pragma unroll
    for (int p = 0; p < Count; ++p) {
      float v[4];
      LinInLaneAt(src, scales.data[p] + c, v, lane);
      __half h[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) h[j] = __float2half(v[j] * kHadNorm);
      __builtin_memcpy(reinterpret_cast<__half*>(stage[p][row]) + lane * 4, h, sizeof(h));
    }
  }
  __syncthreads();
  const int row = r0 + t % 16, col = c0 / 8 + t / 16;
  const int panels = (rows + 127) / 128;
#pragma unroll
  for (int p = 0; p < Count; ++p)
    dst[((p * panels + row / 128) * (k / 8) + col) * 128 + row % 128] = stage[p][t % 16][t / 16];
}

struct TrunkOutput {
  const __half* gain;
  int stride;

  // Two waves own one 64 x 128 slab. Reuse the input planes for eight
  // rows per pair. Read back four consecutive columns per lane for WHT.
  template<class Output>
  __device__ __forceinline__ void operator()(const linear::Float8 (&acc)[4][4], float* stage,
      Output* dst, float* key, float* value, int first, int col, int rows) const {
    const int t = threadIdx.x, lane = t & 31, side = (t / 32) & 1;
    stage += t / 64 * 8 * 128;
    int pitch = stride;
    if constexpr (std::is_same_v<Output, float>) {
      if (key && col >= 4096) {
        pitch = 256;
        dst = (col < 4352 ? key : value) + (col - 4096) % 256;
      } else dst += col;
    } else dst += col;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      linear::PanelSync();
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        const int row = 2 * r + lane / 16;
#pragma unroll
        for (int h = 0; h < 4; ++h)
          stage[row * 128 + ((side * 64 + h * 16 + lane % 16) ^ (row % 2 * 16))] = acc[i / 2][h][i % 2 * 4 + r];
      }
      linear::PanelSync();
#pragma unroll
      for (int r = 0; r < 8; r += 2) {
        const int row = first + i * 8 + r + side;
        if (row >= rows) continue;
        float v[4];
        LinOutLaneAt(stage + (r + side) * 128 + (lane * 4 ^ side * 16), gain + col + lane * 4, v, lane);
#pragma unroll
        for (int h = 0; h < 4; ++h) v[h] = format::Expand(format::Bfloat(v[h]));
        auto* out = dst + row * pitch + lane * 4;
        if constexpr (std::is_same_v<Output, float>) *reinterpret_cast<mx8::Four*>(out) = __builtin_bit_cast(mx8::Four, v);
        else {
          uint16_t bits[4];
#pragma unroll
          for (int h = 0; h < 4; ++h) bits[h] = __float_as_uint(v[h]) >> 16;
          __builtin_memcpy(out, bits, sizeof(bits));
        }
      }
    }
  }
};

template<class Output>
inline hipError_t MultiplyTrunk(const LinJob& j, Output* y, int rows, const uint16_t* packed,
                               uint16_t* tile, int stride, float* key = nullptr, float* value = nullptr) {
  const int count = j.O / 128 * (j.I / 16);
  auto* dst = reinterpret_cast<U32x4*>(tile);
  if (j.K == 4) ExpandTrunk<4><<<count, 256>>>(j.tiles, dst, j.I, j.O, j.S);
  else if (j.K == 5) ExpandTrunk<5><<<count, 256>>>(j.tiles, dst, j.I, j.O, j.S);
  else return hipErrorInvalidValue;
  if (const auto status = hipGetLastError(); status != hipSuccess) return status;
  auto launch = [&]<int Rows>() {
    const int blocks = (rows + Rows - 1) / Rows * (j.O / 128);
    TileProduct<Rows, true, false, true><<<blocks, Rows>>>(packed, tile, y, j.O, j.I, nullptr, rows, key, value,
                                                         TrunkOutput{j.svh, stride});
  };
  // Narrow matrices need more independent blocks, especially for short appends.
  if (j.O <= 4096 && (rows <= 2048 || j.I <= 3072)) launch.template operator()<128>();
  else launch.template operator()<256>();
  return hipGetLastError();
}

template<bool Prepare=false, class Input, class Output>
inline hipError_t ProjectTrunk(const LinJob& j, const Input* x, Output* y, int rows, uint16_t* packed,
                              uint16_t* tile, int stride, float* key = nullptr, float* value = nullptr,
                              const uint16_t* activation = nullptr) {
  if (!j.tiles || !j.suh || !j.svh || !tile || !packed || !x || !y || rows <= 0 ||
      j.I <= 0 || j.O <= 0 || j.I % 128 || j.O % 128 || j.S <= 0 || j.I % j.S || (j.I / j.S) % 128 ||
      (j.K != 4 && j.K != 5) || (key ? (!value || j.O != 4608 || stride != 4096) : (value || stride < j.O)) ||
      stride % 4) return hipErrorInvalidValue;
  const dim3 grid(j.I / 128, PanelRows(rows) / 16);
  PackTrunk<Prepare><<<grid, 256>>>(x, TrunkScales<1>{{j.suh}}, reinterpret_cast<U32x4*>(packed), j.I, rows, activation);
  if (const auto status = hipGetLastError(); status != hipSuccess) return status;
  return MultiplyTrunk(j, y, rows, packed, tile, stride, key, value);
}
}  // namespace crucible::nemochonk::kernels::g64
