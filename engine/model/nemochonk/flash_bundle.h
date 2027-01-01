// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "flash_linear_gpu.h"
#include "flash_packed.h"
#include "flash_schema.h"

namespace crucible::nemochonk::flash::linear_gpu {
// Issue up to four independent EXL3 decode projections in one launch to
// eliminate narrow-matrix CU underfill and wave-tail stalls (0-ULP bit-exact).
struct Bundle {
  ExpertView views[4];
  float* outputs[4];
};
struct MultiBundle {
  ExpertView views[4];
  const float* inputs[4];
  __half* xh[4];
  float* outputs[4];
  int offsets[5];
  int count;
};
constexpr int kBundleWidth = kQWidth + kKWidth + kVWidth + kGateWidth;
static_assert(RowsPerGroup(kDim) == 5);

static __global__ void __launch_bounds__(256) TransformMultiInKernel(MultiBundle b, int rows) {
  const int id = int(blockIdx.z);
  const auto w = b.views[id];
  const int blks = w.in >> 7;
  const int idx = int(blockIdx.x) * 8 + (int(threadIdx.x) >> 5);
  const int row = idx / blks;
  if (row >= rows) return;
  const int col = (idx % blks) * 128 + (int(threadIdx.x) & 31) * 4;
  const float* src = b.inputs[id] + size_t(row) * w.in + col;
  float v[4] = {src[0], src[1], src[2], src[3]};
  exl3::TransformIn(v, w.su + col, reinterpret_cast<uint16_t*>(b.xh[id] + size_t(row) * w.in + col));
}

template <int K, int R, bool In = true>
static __global__ void __launch_bounds__(kThreads) CombinedMulti(MultiBundle b) {
  extern __shared__ __attribute__((aligned(16))) uint32_t lds[];
  const int col = int(blockIdx.x) * kBlock;
  int id = 0;
  while (id + 1 < b.count && col >= b.offsets[id + 1]) ++id;
  const auto w = b.views[id];
  const size_t row = size_t(blockIdx.y) * R;
  ProjectBlock<K, R, In>(b.outputs[id] + row * w.out, In ? (b.inputs[id] + row * w.in) : nullptr,
                         In ? nullptr : (b.xh[id] + row * w.in), w.tiles,
                         reinterpret_cast<const __half*>(w.su), reinterpret_cast<const __half*>(w.sv),
                         w.in, w.out, lds, col - b.offsets[id]);
}

template <int K, int R, bool In>
inline void LaunchMultiChunk(MultiBundle b, int n, int max_in) {
  const int total_blocks = b.offsets[b.count] / kBlock;
  CombinedMulti<K, R, In><<<dim3(total_blocks, n / R), kThreads, GroupBytes(R, max_in)>>>(b);
  HIP_OK(hipGetLastError());
}

template <int K, bool In, int R = 4>
inline void LaunchMulti(MultiBundle b, int n, int max_in) {
  const int cap = RowsPerGroup(max_in);
  if (R <= cap && n >= R) {
    LaunchMultiChunk<K, R, In>(b, n, max_in);
    const int done = (n / R) * R;
    if (done == n) return;
    for (int i = 0; i < b.count; i++) {
      b.outputs[i] += size_t(done) * b.views[i].out;
      if constexpr (In) b.inputs[i] += size_t(done) * b.views[i].in;
      else b.xh[i] += size_t(done) * b.views[i].in;
    }
    n -= done;
  }
  if constexpr (R > 1) LaunchMulti<K, In, R - 1>(b, n, max_in);
}

// Packed multi-matrix bundle for rows >= 3 (all inputs share the same width in >= 1536).
struct PackedBundle {
  ExpertView views[4];
  const float* inputs[4];
  uint32_t* packed[4];
  float* outputs[4];
  int offsets[5];
  int count;
};

template <int Stride>
static __global__ void __launch_bounds__(Stride * 32) PackBundleKernel(PackedBundle b, int in, int rows) {
  __shared__ uint32_t tile[Stride][64];
  const int id = int(blockIdx.z), t = int(threadIdx.x), lane = t & 31, r = t >> 5;
  const int c = 128 * int(blockIdx.x) + 4 * lane;
  const int src = min(int(blockIdx.y) * Stride + r, rows - 1);
  float v[4];
#pragma unroll
  for (int i = 0; i < 4; i++) v[i] = b.inputs[id][size_t(src) * in + c + i];
  uint16_t encoded[4];
  exl3::TransformIn(v, b.views[id].su + c, encoded);
#pragma unroll
  for (int j = 0; j < 2; j++) {
    uint32_t word;
    __builtin_memcpy(&word, encoded + 2 * j, sizeof(word));
    tile[r][2 * lane + j] = word;
  }
  __syncthreads();
  const size_t base = (size_t(blockIdx.y) * (in / 2) + size_t(blockIdx.x) * 64) * Stride;
  constexpr int kT = Stride * 32;
  for (int idx = t; idx < 64 * Stride; idx += kT) b.packed[id][base + idx] = tile[idx % Stride][idx / Stride];
}

template <int K, int R, int Stride>
static __global__ void __launch_bounds__(256) PackedBundleProduct(PackedBundle b, int rows) {
  const int col = int(blockIdx.x) * kBlock;
  int id = 0;
  while (id + 1 < b.count && col >= b.offsets[id + 1]) ++id;
  const auto w = b.views[id];
  packed::ProductTile<K, R, Stride>(b.outputs[id], b.packed[id], w.tiles, w.sv,
                                     w.in, w.out, rows, col - b.offsets[id], int(blockIdx.y));
}

template <int K, int R>
static __global__ void __launch_bounds__(256) PackedBundleProduct16(PackedBundle b, int rows) {
  const int col = int(blockIdx.x) * kBlock;
  int id = 0;
  while (id + 1 < b.count && col >= b.offsets[id + 1]) ++id;
  const auto w = b.views[id];
  if constexpr (K == 35)
    packed::PhaseProduct<R>(b.outputs[id], b.packed[id], w.tiles, w.sv,
                            w.in, w.out, rows, col - b.offsets[id], int(blockIdx.y));
  else
    packed::ProductBlock16<K>(b.outputs[id], b.packed[id], w.tiles, w.sv,
                              w.in, w.out, rows, col - b.offsets[id], int(blockIdx.y));
}

template <int K, int R, int Stride>
inline void LaunchPackedBundleChunk(PackedBundle b, int in, int rows) {
  const int yblocks = (rows + Stride - 1) / Stride;
  PackBundleKernel<Stride><<<dim3(in / 128, yblocks, b.count), Stride * 32>>>(b, in, rows);
  HIP_OK(hipGetLastError());
  const int total_blocks = b.offsets[b.count] / kBlock;
  PackedBundleProduct<K, R, Stride><<<dim3(total_blocks, yblocks), 256>>>(b, rows);
  HIP_OK(hipGetLastError());
}

template <int K>
inline void LaunchPackedBundle16(PackedBundle b, int in, int rows) {
  const int blocks16 = (rows + 15) / 16;
  PackBundleKernel<8><<<dim3(in / 128, blocks16 * 2, b.count), 8 * 32>>>(b, in, rows);
  HIP_OK(hipGetLastError());
  const int total_blocks = b.offsets[b.count] / kBlock;
  if (K == 35 && rows <= 12)
    PackedBundleProduct16<35, 12><<<dim3(total_blocks, blocks16), 256>>>(b, rows);
  else
    PackedBundleProduct16<K, 16><<<dim3(total_blocks, blocks16), 256>>>(b, rows);
  HIP_OK(hipGetLastError());
}

inline void RunMultiBundle(MultiBundle b, int n, uint32_t* scratch = nullptr) {
  if (b.count <= 0 || b.count > 4 || n <= 0) throw std::invalid_argument("invalid Flash projection bundle");
  const int k = b.views[0].k;
  int max_in = 0;
  bool same_in = true;
  b.offsets[0] = 0;
  for (int i = 0; i < b.count; i++) {
    const auto& w = b.views[i];
    if (w.k != k || w.in <= 0 || w.out <= 0 || w.in % kBlock || w.out % kBlock ||
        !b.inputs[i] || !b.outputs[i] || !w.tiles || !w.su || !w.sv)
      throw std::invalid_argument("invalid Flash projection bundle view");
    if (w.in != b.views[0].in) same_in = false;
    max_in = std::max(max_in, w.in);
    b.offsets[i + 1] = b.offsets[i] + w.out;
  }
  if (scratch && same_in && packed::Use(n, max_in, kBlock) && (k == 35 || k == 5)) {
    int done = 0;
    while (done < n) {
      const int rem = n - done;
      PackedBundle pb{};
      pb.count = b.count;
      for (int i = 0; i <= b.count; i++) pb.offsets[i] = b.offsets[i];
      auto dispatch = [&]<int R, int Stride>(int chunk) {
        const size_t stride_words = size_t((chunk + Stride - 1) / Stride) * (max_in / 2) * Stride;
        for (int i = 0; i < b.count; i++) {
          pb.views[i] = b.views[i];
          pb.inputs[i] = b.inputs[i] + size_t(done) * b.views[i].in;
          pb.outputs[i] = b.outputs[i] + size_t(done) * b.views[i].out;
          pb.packed[i] = scratch + size_t(i) * stride_words;
        }
        if (k == 35) LaunchPackedBundleChunk<35, R, Stride>(pb, max_in, chunk);
        else LaunchPackedBundleChunk<5, R, Stride>(pb, max_in, chunk);
      };
      auto dispatch16 = [&](int chunk) {
        const size_t stride_words = size_t(((chunk + 15) / 16) * 16) * (max_in / 2);
        for (int i = 0; i < b.count; i++) {
          pb.views[i] = b.views[i];
          pb.inputs[i] = b.inputs[i] + size_t(done) * b.views[i].in;
          pb.outputs[i] = b.outputs[i] + size_t(done) * b.views[i].out;
          pb.packed[i] = scratch + size_t(i) * stride_words;
        }
        if (k == 35) LaunchPackedBundle16<35>(pb, max_in, chunk);
        else LaunchPackedBundle16<5>(pb, max_in, chunk);
      };
      if (rem >= 16) { const int c = (rem / 16) * 16; dispatch16(c); done += c; }
      else if (rem >= 9) { dispatch16(rem); done += rem; }
      else if (rem >= 5) { dispatch.template operator()<8, 8>(rem); done += rem; }
      else if (rem == 4) { dispatch.template operator()<4, 4>(4); done += 4; }
      else if (rem == 3) { dispatch.template operator()<3, 4>(3); done += 3; }
      else if (rem == 2 && packed::Use(2, max_in, kBlock)) { dispatch.template operator()<2, 2>(2); done += 2; }
      else {
        MultiBundle tail = b;
        for (int i = 0; i < b.count; i++) {
          tail.inputs[i] += size_t(done) * b.views[i].in;
          tail.outputs[i] += size_t(done) * b.views[i].out;
        }
        if (k == 35) LaunchMulti<35, true>(tail, rem, max_in);
        else LaunchMulti<5, true>(tail, rem, max_in);
        done += rem;
      }
    }
    return;
  }
  if (scratch && b.offsets[b.count] >= 16384 && (k == 35 || k == 5)) {
    auto* xh_cur = reinterpret_cast<__half*>(scratch);
    for (int i = 0; i < b.count; ++i) {
      b.xh[i] = xh_cur;
      xh_cur += size_t(n) * b.views[i].in;
    }
    const int max_blks = (n * (max_in / 128) + 7) / 8;
    TransformMultiInKernel<<<dim3(max_blks, 1, b.count), 256>>>(b, n);
    HIP_OK(hipGetLastError());
    if (k == 35) LaunchMulti<35, false>(b, n, max_in);
    else LaunchMulti<5, false>(b, n, max_in);
    return;
  }
  if (k == 35) LaunchMulti<35, true>(b, n, max_in);
  else if (k == 5) LaunchMulti<5, true>(b, n, max_in);
  else throw std::invalid_argument("invalid Flash bundle bit rate");
}

inline void RunBundle(const Bundle& b, const float* x, int n, uint32_t* scratch = nullptr) {
  constexpr int widths[] = {kQWidth, kKWidth, kVWidth, kGateWidth};
  MultiBundle mb{};
  mb.count = 4;
  for (int i = 0; i < 4; i++) {
    if (b.views[i].in != kDim || b.views[i].out != widths[i])
      throw std::invalid_argument("invalid Flash GDP projection bundle");
    mb.views[i] = b.views[i];
    mb.inputs[i] = x;
    mb.outputs[i] = b.outputs[i];
  }
  RunMultiBundle(mb, n, scratch);
}
}  // namespace crucible::nemochonk::flash::linear_gpu
