// Fused Hyper-Connection pass for DeepSeek-V4.1 bulk prefill (default mode, hc == 4, rows >= 64).
//
// The existing sequence between two sublayers reads the 4-stream FP32 residual three times from DRAM:
//   Dsv41HcPostResKernel (read sub_out + h_cur, write h_nxt), Dsv41HcTileKernel (read h_nxt),
//   Dsv41HcSinkhornFinalizeKernel, Dsv41HcPreMixRmsNormKernel (read h_nxt, write sub_in twice).
// Dsv41HcPostResMixTileKernel reads sub_out + h_cur once, writes h_nxt + sub_in once, and keeps the bits:
//   - Thread tid of a block makes the PostRes values of the exact element set that Dsv41HcTileKernel's thread tid
//     reads: 4 rows x 4 streams x M float4 columns. The projection consumes stream 0 at once (slots j < M) and
//     keeps streams 1..3 as packed BF16 pairs in registers, which is lossless because PostRes rounds to BF16.
//   - The slot walk, the FMA chains, the wave butterflies and the 8-wave sum repeat Dsv41HcTileKernel.
//   - Block x of a row group also owns row x: it stores that h_nxt row, builds the premix row in LDS, and runs
//     the Dsv41HcPreMixRmsNormKernel square sum (thread tid, d = tid + 256 u) and Dsv41BlockSum256.
// The finalize kernel stays unchanged: its input is 25 floats per row, so it costs no residual pass.
#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "gpu_kernels.h"
#include "hc_fused_math.h"

namespace crucible::deepseekv41 {

namespace hc_fused_detail {

__device__ __forceinline__ hc_fused::F4 ToF4(float4 v) { return {v.x, v.y, v.z, v.w}; }

// An empty volatile asm that reads and writes v. Volatile asms keep their order, so a value pinned at the end of
// one step cannot be computed later and an address pinned at the start of a step cannot be loaded earlier. The
// scheduler otherwise interleaves all 20 unrolled steps and needs about 500 VGPRs.
template <class T>
__device__ __forceinline__ void Pin(T& v) {
  asm volatile("" : "+v"(v));
}

// The four BF16-rounded PostRes float4 values (one per output stream) at float4 column q of one row.
__device__ __forceinline__ void PostResColumn(const float4* s4, const float4* r4, int Q, int q, const float* pr,
                                              const float* cm, float4 (&o)[4]) {
  const float4 sv = s4[q];
  const float4 v0 = r4[q], v1 = r4[Q + q], v2 = r4[2 * Q + q], v3 = r4[3 * Q + q];
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const float pk = pr[k], c0 = cm[k], c1 = cm[4 + k], c2 = cm[8 + k], c3 = cm[12 + k];
    o[k] = float4{hc_fused::PostResElem(pk, c0, c1, c2, c3, sv.x, v0.x, v1.x, v2.x, v3.x),
                  hc_fused::PostResElem(pk, c0, c1, c2, c3, sv.y, v0.y, v1.y, v2.y, v3.y),
                  hc_fused::PostResElem(pk, c0, c1, c2, c3, sv.z, v0.z, v1.z, v2.z, v3.z),
                  hc_fused::PostResElem(pk, c0, c1, c2, c3, sv.w, v0.w, v1.w, v2.w, v3.w)};
  }
}

__device__ __forceinline__ float4 PreMixColumn(const float (&p)[4], const float4 (&o)[4]) {
  return float4{hc_fused::PreMixElem(p[0], p[1], p[2], p[3], o[0].x, o[1].x, o[2].x, o[3].x),
                hc_fused::PreMixElem(p[0], p[1], p[2], p[3], o[0].y, o[1].y, o[2].y, o[3].y),
                hc_fused::PreMixElem(p[0], p[1], p[2], p[3], o[0].z, o[1].z, o[2].z, o[3].z),
                hc_fused::PreMixElem(p[0], p[1], p[2], p[3], o[0].w, o[1].w, o[2].w, o[3].w)};
}

// One Dsv41HcTileKernel step (float4 index i) for every row of the group. sq only feeds inv in column block 0.
template <int R, int C>
__device__ __forceinline__ void TileStep(const float4* f4, int N, int col, int i, const float4 (&a)[R],
                                         float (&acc)[R][C], float (&sq)[R]) {
  Pin(i);
#pragma unroll
  for (int r = 0; r < R; ++r) {
    if (!col) sq[r] = hc_fused::Dot4(ToF4(a[r]), ToF4(a[r]), sq[r]);
  }
#pragma unroll
  for (int c = 0; c < C; ++c) {
    const hc_fused::F4 w = ToF4(f4[(col + c) * N + i]);
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r][c] = hc_fused::Dot4(ToF4(a[r]), w, acc[r][c]);
  }
#pragma unroll
  for (int r = 0; r < R; ++r) {
    Pin(sq[r]);
#pragma unroll
    for (int c = 0; c < C; ++c) Pin(acc[r][c]);
  }
}

// Dsv41HcTileKernel's reduction and stores: wave sums, then sum = 0; sum += partial[w] for w = 0..7.
template <int R, int C>
__device__ __forceinline__ void TileReduce(int tid, int first, int rows, int col, int D, float eps,
                                           const float (&acc)[R][C], const float (&sq)[R],
                                           float (&partial)[(C + 1) * R][8], float* part, float* inv) {
#pragma unroll
  for (int r = 0; r < R; ++r) {
#pragma unroll
    for (int c = 0; c <= C; ++c) {
      const float total = Dsv41WaveSum(c == C ? sq[r] : acc[r][c]);
      if ((tid & 31) == 0) partial[r * (C + 1) + c][tid >> 5] = total;
    }
  }
  // This barrier also orders the premix LDS writes before the square-sum reads that follow.
  __syncthreads();
  const int row = first + tid / (C + 1), mix = tid % (C + 1);
  if (tid < R * (C + 1) && row < rows) {
    float sum = 0;
#pragma unroll
    for (int w = 0; w < 8; ++w) sum += partial[tid][w];
    if (mix < C) part[row * hc_fused::kMix + col + mix] = sum;
    else if (!col) inv[row] = rsqrtf(sum / static_cast<float>(4 * D) + eps);
  }
}

// Dsv41HcPreMixRmsNormKernel's second half on the LDS premix row. Every thread joins the block sum.
template <int D>
__device__ __forceinline__ void RmsNormRow(int tid, const float* s_mix, const float* norm_w, float eps, bool live,
                                           float* s_red, float* dst) {
  float sq = 0.0f;
#pragma unroll
  for (int d = tid; d < D; d += 256) sq = fmaf(s_mix[d], s_mix[d], sq);
  const float rstd = rsqrtf(Dsv41BlockSum256(sq, s_red) / static_cast<float>(D) + eps);
  if (!live) return;
#pragma unroll
  for (int d = tid; d < D; d += 256) dst[d] = hc_fused::RoundBf16(s_mix[d] * rstd * norm_w[d]);
}

}  // namespace hc_fused_detail

// M = dim / 1024 float4 columns per stream per thread (5 for the 5120-wide Flash residual).
// Grid (4, ceil(rows / 4)): blockIdx.x picks 6 of the 24 projection columns and the row it owns in the group.
template <int M>
__global__ void __launch_bounds__(256) Dsv41HcPostResMixTileKernel(
    const float* __restrict__ sub, const float* __restrict__ res, const float* __restrict__ post,
    const float* __restrict__ comb, const float* __restrict__ fn, const float* __restrict__ pre_mix,
    const float* __restrict__ norm_w, int rows, float eps, float* __restrict__ h_out, float* __restrict__ part,
    float* __restrict__ inv, float* __restrict__ sub_in) {
  namespace hf = hc_fused;
  namespace dt = hc_fused_detail;
  constexpr int R = hf::kRows, C = hf::kCols, Q = 256 * M, D = 4 * Q, N = D;  // N float4 per 4-stream row
  const int tid = static_cast<int>(threadIdx.x);
  const int first = static_cast<int>(blockIdx.y) * R;
  const int x = static_cast<int>(blockIdx.x);
  const int col = x * C;
  const bool own_live = first + x < rows;
  const size_t own_row = static_cast<size_t>(min(first + x, rows - 1));
  __shared__ float s_mix[D];
  __shared__ float partial[(C + 1) * R][8];
  __shared__ float s_red[8];
  const float p[4] = {pre_mix[own_row * 4u], pre_mix[own_row * 4u + 1], pre_mix[own_row * 4u + 2],
                      pre_mix[own_row * 4u + 3]};
  const float4* f4 = reinterpret_cast<const float4*>(fn);
  float acc[R][C] = {}, sq[R] = {};
  uint32_t hp[R][3][M][2];  // streams 1..3 of every slot, packed BF16 pairs

  // Slots j < M (stream 0): make all four streams, keep 1..3, store the own row, and step the tile at once.
#pragma unroll
  for (int m = 0; m < M; ++m) {
    const int q = tid + 256 * m;
    float4 a[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
      const size_t row = static_cast<size_t>(min(first + r, rows - 1));
      float4 o[4];
      dt::PostResColumn(reinterpret_cast<const float4*>(sub + row * D),
                        reinterpret_cast<const float4*>(res + row * 4u * D), Q, q, post + row * 4u,
                        comb + row * 16u, o);
#pragma unroll
      for (int k = 1; k < 4; ++k) {
        hp[r][k - 1][m][0] = hf::PackBf16Pair(o[k].x, o[k].y);
        hp[r][k - 1][m][1] = hf::PackBf16Pair(o[k].z, o[k].w);
        dt::Pin(hp[r][k - 1][m][0]);
        dt::Pin(hp[r][k - 1][m][1]);
      }
      if (r == x) {
        if (own_live) {
          float4* o4 = reinterpret_cast<float4*>(h_out + row * 4u * D);
#pragma unroll
          for (int k = 0; k < 4; ++k) o4[k * Q + q] = o[k];
        }
        reinterpret_cast<float4*>(s_mix)[q] = dt::PreMixColumn(p, o);
      }
      a[r] = o[0];
    }
    dt::TileStep<R, C>(f4, N, col, hf::Float4Index(tid, m, M), a, acc, sq);
  }
  // Slots j >= M (streams 1..3) from the packed registers, in Dsv41HcTileKernel's i = tid + 256 j order.
#pragma unroll
  for (int j = M; j < 4 * M; ++j) {
    const int k = hf::SlotStream(j, M), m = hf::SlotChunk(j, M);
    float4 a[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
      const uint32_t lo = hp[r][k - 1][m][0], hi = hp[r][k - 1][m][1];
      a[r] = float4{hf::UnpackLo(lo), hf::UnpackHi(lo), hf::UnpackLo(hi), hf::UnpackHi(hi)};
    }
    dt::TileStep<R, C>(f4, N, col, hf::Float4Index(tid, j, M), a, acc, sq);
  }
  dt::TileReduce<R, C>(tid, first, rows, col, D, eps, acc, sq, partial, part, inv);
  dt::RmsNormRow<D>(tid, s_mix, norm_w, eps, own_live, s_red, sub_in + own_row * D);
}

// The fused path replaces Dsv41HcPostResKernel + RunHcMixesAndPreNormGpu only where RunHcMixesAndPreNormGpu takes
// the Dsv41HcTileKernel branch (S == 1, hc == 4, rows >= 64) and the residual width has a compiled instantiation.
inline bool Dsv41HcFusedEligible(bool exact_mode, int rows, int hc, int dim) {
  return !exact_mode && hc == hc_fused::kHc && rows >= 64 && dim == 5 * hc_fused::kDimQuantum;
}

namespace hc_fused_detail {

inline void Require(bool ok, const char* what) {
  if (!ok) throw std::invalid_argument(std::string("deepseek_v41 fused hc: ") + what);
}

inline bool Disjoint(const void* a, size_t a_bytes, const void* b, size_t b_bytes) {
  const auto pa = reinterpret_cast<uintptr_t>(a), pb = reinterpret_cast<uintptr_t>(b);
  return pa + a_bytes <= pb || pb + b_bytes <= pa;
}

inline void CheckLaunch(const char* op) {
  const hipError_t err = hipGetLastError();
  if (err != hipSuccess) {
    throw std::runtime_error(std::string("deepseek_v41 gpu launch failed (") + op + "): " + hipGetErrorString(err));
  }
}

}  // namespace hc_fused_detail

// PostRes of the finished sublayer, then the HC mixes, Sinkhorn and pre-mix RMSNorm of the next sublayer.
// Bitwise equal to: Dsv41HcPostResKernel(sub_out, h_cur, post, comb, round_bf16 = 1) -> h_nxt, then
// RunHcMixesAndPreNormGpu(h_nxt, hc_fn, hc_scale, hc_base, pre_mix_in, norm_w, ..., exact_mode = false).
// Other blocks read h_cur and sub_out rows while a block writes h_nxt and sub_in, so the ranges must not overlap.
inline void RunHcPostResMixPreNormFused(const float* sub_out, const float* h_cur, const float* post,
                                        const float* comb, const float* hc_fn, const float* hc_scale,
                                        const float* hc_base, const float* pre_mix_in, const float* norm_w, int rows,
                                        int hc, int dim, int sinkhorn_iters, float hc_eps, float norm_eps,
                                        bool exact_mode, float* h_nxt, float* hc_part, float* hc_inv_rms,
                                        float* out_pre, float* out_post, float* out_comb, float* sub_in,
                                        hipStream_t stream) {
  using hc_fused_detail::Disjoint;
  using hc_fused_detail::Require;
  Require(Dsv41HcFusedEligible(exact_mode, rows, hc, dim), "needs default mode, hc == 4, rows >= 64, dim == 5120");
  Require(sinkhorn_iters >= 1, "sinkhorn_iters must be >= 1");
  Require(sub_out && h_cur && post && comb && hc_fn && hc_scale && hc_base && pre_mix_in && norm_w,
          "null input pointer");
  Require(h_nxt && hc_part && hc_inv_rms && out_pre && out_post && out_comb && sub_in, "null output pointer");
  Require(((reinterpret_cast<uintptr_t>(sub_out) | reinterpret_cast<uintptr_t>(h_cur) |
            reinterpret_cast<uintptr_t>(hc_fn) | reinterpret_cast<uintptr_t>(h_nxt) |
            reinterpret_cast<uintptr_t>(sub_in)) & 15u) == 0,
          "sub_out, h_cur, hc_fn, h_nxt and sub_in must be 16-byte aligned");
  const size_t r = static_cast<size_t>(rows);
  const size_t h_bytes = r * static_cast<size_t>(hc) * static_cast<size_t>(dim) * sizeof(float);
  const size_t s_bytes = r * static_cast<size_t>(dim) * sizeof(float);
  Require(Disjoint(h_nxt, h_bytes, h_cur, h_bytes), "h_nxt overlaps h_cur");
  Require(Disjoint(h_nxt, h_bytes, sub_out, s_bytes), "h_nxt overlaps sub_out");
  Require(Disjoint(sub_in, s_bytes, sub_out, s_bytes), "sub_in overlaps sub_out");
  Require(Disjoint(sub_in, s_bytes, h_cur, h_bytes), "sub_in overlaps h_cur");
  Require(Disjoint(sub_in, s_bytes, h_nxt, h_bytes), "sub_in overlaps h_nxt");
  Require(Disjoint(out_post, r * 4 * sizeof(float), post, r * 4 * sizeof(float)), "out_post overlaps post");
  Require(Disjoint(out_comb, r * 16 * sizeof(float), comb, r * 16 * sizeof(float)), "out_comb overlaps comb");
  const unsigned groups = static_cast<unsigned>((rows + hc_fused::kRows - 1) / hc_fused::kRows);
  hipLaunchKernelGGL(Dsv41HcPostResMixTileKernel<5>, dim3(hc_fused::kColBlocks, groups), dim3(256), 0, stream,
                     sub_out, h_cur, post, comb, hc_fn, pre_mix_in, norm_w, rows, norm_eps, h_nxt, hc_part,
                     hc_inv_rms, sub_in);
  hc_fused_detail::CheckLaunch("HcPostResMixTile");
  hipLaunchKernelGGL(Dsv41HcSinkhornFinalizeKernel, dim3(static_cast<unsigned>(rows)), dim3(32), 0, stream, hc_part,
                     hc_inv_rms, hc_scale, hc_base, rows, hc, /*S=*/1, sinkhorn_iters, hc_eps, out_pre, out_post,
                     out_comb);
  hc_fused_detail::CheckLaunch("HcSinkhornFinalize");
}

}  // namespace crucible::deepseekv41
