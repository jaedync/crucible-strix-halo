// WMMA prefill router logits for deepseek_v41: logits[rows x cols] = x[rows x width] (FP32) * W[cols x width]^T
// (FP16 weights, FP32 output), for the [rows x 5120] x [5120 x 384] MoE gate on the default (non-exact) path.
//
// Numerics. A plain FP16 cast of x would move router logits by about 2^-12 relative and change top-6 picks, so
// each row is scaled by a power of two 2^e (exact) and split into two binary16 values: hi = fp16(x'), lo =
// fp16(x' - hi), both rounded to nearest even. Two v_wmma_f32_16x16x16_f16 per 16-wide K step multiply lo and hi
// by the same FP16 weight fragment (lo first, C = 0), so the products are exact in FP32. The VALU adds each K step
// into an FP32 accumulator (IEEE round to nearest even), which caps the effect of the undocumented WMMA adder.
// Four waves split K into quarters and add their partials pairwise: (q0 + q1) + (q2 + q3). Output = sum * 2^-e.
//
// Error bound per logit, with u = 2^-24 and scaled inputs |x'| <= 65504:
//   |x' - hi - lo| <= 2^-22 |x'| + 2^-25                          (split; residual x' - hi is exact)
//   |out - x.w| <= 2^-e [ sum_k |w_k| (2^-22 |x'_k| + 2^-25 + 2^-150)
//                         + gamma_N sum_k |w_k| (|hi_k| + |lo_k|) ],   gamma_N = N u / (1 - N u)
//   N = RouterWmmaRoundingUnits(width) = 2 * 32 + width / 64 + 2 = 146 at width 5120: 32 WMMA-internal roundings
//   counted twice (a truncating adder errs by up to 2u), 80 VALU adds per quarter and 2 combine adds. The FP32
//   tile kernel has N = 165 (160 sequential FMAs and a 5-step butterfly).
// tests/deepseekv41/test_deepseekv41_router_wmma_host.cc checks the bound and measures the real error.
//
// Scale choice. Pass 1 uses e = 6 for every row: rows with peak |x| in [2^-4, 1023.5] (RMS-normalized sub_in rows)
// stay in binary16 range, and lo stays a normal binary16 value for |x| >= 2^-9, so a WMMA that flushes binary16
// subnormals still meets the bound to within 1e-7. The first pass also records each row's peak. If any row of the
// 32-row tile needs another exponent, the whole workgroup runs a second pass with per-row exponents that put the
// peak in [2^14, 2^15). Rows that keep e = 6 give bit-identical results in both passes.
// Non-finite inputs give non-finite logits (an infinity can become NaN).
#pragma once

#include <climits>
#include <cstdint>

#if defined(__HIPCC__)
#define DSV41_ROUTER_HD __host__ __device__
#else
#define DSV41_ROUTER_HD
#endif

namespace crucible::deepseekv41 {

constexpr int kRouterWmmaRowTiles = 2;  // 16-row WMMA tiles per workgroup
constexpr int kRouterWmmaColTiles = 6;  // 16-column WMMA tiles per workgroup
constexpr int kRouterWmmaKSplit = 4;    // one K quarter per wave
constexpr int kRouterWmmaThreads = 32 * kRouterWmmaKSplit;
constexpr int kRouterWmmaTileRows = 16 * kRouterWmmaRowTiles;
constexpr int kRouterWmmaTileCols = 16 * kRouterWmmaColTiles;
constexpr int kRouterWmmaPrescaleExp = 6;
constexpr float kRouterWmmaHalfMax = 65504.0f;
constexpr float kRouterWmmaMinPeak = 0.0625f;
constexpr float kRouterWmmaMaxPeak = kRouterWmmaHalfMax / static_cast<float>(1 << kRouterWmmaPrescaleExp);
constexpr int kRouterWmmaMaxGridY = 65535;

// Power-of-two exponent for one row, from the row's peak |x|. Zero, NaN and infinite peaks keep the prescale.
DSV41_ROUTER_HD constexpr int RouterWmmaScaleExponent(float peak) {
  if (!(peak > 0.0f) || !(peak <= 3.40282347e38f)) return kRouterWmmaPrescaleExp;
  if (peak >= kRouterWmmaMinPeak && peak <= kRouterWmmaMaxPeak) return kRouterWmmaPrescaleExp;
  const uint32_t bits = __builtin_bit_cast(uint32_t, peak);
  const int biased = static_cast<int>(bits >> 23);
  const int ilogb = biased != 0 ? biased - 127 : (31 - __builtin_clz(bits)) - 149;
  const int e = 14 - ilogb;  // peak * 2^e in [2^14, 2^15)
  return e > 126 ? 126 : e;  // 2^e must stay a normal FP32 value
}

// Returns nullptr for a supported shape, else the reason.
inline const char* RouterWmmaShapeError(int rows, int width, int cols) {
  if (rows <= 0) return "rows must be positive";
  if (width <= 0 || width % (16 * kRouterWmmaKSplit) != 0) return "width must be a positive multiple of 64";
  if (cols <= 0 || cols % 16 != 0) return "cols must be a positive multiple of 16";
  const long long tiles_y = (static_cast<long long>(rows) + kRouterWmmaTileRows - 1) / kRouterWmmaTileRows;
  const long long tiles_x = (static_cast<long long>(cols) + kRouterWmmaTileCols - 1) / kRouterWmmaTileCols;
  if (tiles_y > kRouterWmmaMaxGridY) return "rows exceed the grid y limit";
  // Lane byte offsets of padded tiles are 32-bit; buffer descriptors take 31-bit sizes.
  if (tiles_y * kRouterWmmaTileRows > INT_MAX / (4LL * width)) return "x exceeds 2 GiB";
  if (tiles_x * kRouterWmmaTileCols > INT_MAX / (2LL * width)) return "weights exceed 2 GiB";
  return nullptr;
}

constexpr double RouterWmmaSplitErrorBound(double abs_scaled_x) { return abs_scaled_x * 0x1p-22 + 0x1p-25; }

static_assert(kRouterWmmaKSplit == 4, "two combine adds assume four K quarters");
constexpr int RouterWmmaRoundingUnits(int width) { return 2 * 32 + width / (16 * kRouterWmmaKSplit) + 2; }

}  // namespace crucible::deepseekv41

#if defined(__HIPCC__)

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <stdexcept>
#include <string>

#include "../../gfx1151/cache_hints.h"
#include "../../gfx1151/hip_checks.h"

namespace crucible::deepseekv41 {

using RouterWmmaH16 = _Float16 __attribute__((ext_vector_type(16)));
using RouterWmmaF8 = float __attribute__((ext_vector_type(8)));
using RouterWmmaU4 = uint32_t __attribute__((ext_vector_type(4)));

constexpr int kRouterWmmaTiles = kRouterWmmaRowTiles * kRouterWmmaColTiles;
constexpr int kRouterWmmaReduceTiles = 3;  // tiles per LDS round of the K-quarter reduction
static_assert(kRouterWmmaTiles % kRouterWmmaReduceTiles == 0, "reduction rounds must cover every tile");

__device__ __forceinline__ float RouterWmmaPow2(int e) {
  return __uint_as_float(static_cast<uint32_t>(e + 127) << 23);
}

// Lane l holds row l % 16 of the A tile; lanes 16..31 repeat lanes 0..15, as wave32 v_wmma requires.
template <bool kPeak>
__device__ __forceinline__ void RouterWmmaSplit(const RouterWmmaU4 (&raw)[4], float scale, RouterWmmaH16& hi,
                                                RouterWmmaH16& lo, float& peak) {
  // A contracted x * scale - hi would differ from the host emulation when x * scale underflows.
#pragma clang fp contract(off)
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const float v = __uint_as_float(raw[i >> 2][i & 3]);
    if constexpr (kPeak) peak = fmaxf(peak, fabsf(v));
    const float xs = v * scale;
    const _Float16 h = static_cast<_Float16>(xs);
    hi[i] = h;
    lo[i] = static_cast<_Float16>(xs - static_cast<float>(h));
  }
}

struct RouterWmmaTile {
  __amdgpu_buffer_rsrc_t x, w;
  uint32_t x_off[kRouterWmmaRowTiles];  // byte offset of this lane's input row, per row tile
  uint32_t w_off[kRouterWmmaColTiles];  // byte offset of this lane's weight row (output column), per column tile
  uint32_t k_x, k_w;                    // first byte of this wave's K quarter inside a row (wave-uniform)
  int steps;                            // 16-wide K steps per quarter
};

// Out-of-range rows and columns read zeros from the buffer descriptors, so the loop has no tail branches.
// The voffset carries the row; the uniform soffset carries K, so a padded row stays out of range.
template <bool kPeak>
__device__ __forceinline__ void RouterWmmaPass(const RouterWmmaTile& t, const float (&scale)[kRouterWmmaRowTiles],
                                               RouterWmmaF8 (&acc)[kRouterWmmaRowTiles][kRouterWmmaColTiles],
                                               float (&peak)[kRouterWmmaRowTiles]) {
  for (int s = 0; s < t.steps; ++s) {
    const uint32_t kx = t.k_x + 64u * static_cast<uint32_t>(s);
    const uint32_t kw = t.k_w + 32u * static_cast<uint32_t>(s);
    RouterWmmaH16 b[kRouterWmmaColTiles];
#pragma unroll
    for (int j = 0; j < kRouterWmmaColTiles; ++j) {
      // Every workgroup of a column group reads the same weights: keep the default cache policy (aux = 0).
      auto* bp = reinterpret_cast<RouterWmmaU4*>(&b[j]);
      bp[0] = LoadB128<kCacheDefault>(t.w, t.w_off[j], kw);
      bp[1] = LoadB128<kCacheDefault>(t.w, t.w_off[j], kw + 16u);
    }
    RouterWmmaH16 hi[kRouterWmmaRowTiles], lo[kRouterWmmaRowTiles];
#pragma unroll
    for (int r = 0; r < kRouterWmmaRowTiles; ++r) {
      RouterWmmaU4 raw[4];
#pragma unroll
      for (int q = 0; q < 4; ++q) raw[q] = LoadB128<kCacheDefault>(t.x, t.x_off[r], kx + 16u * q);
      RouterWmmaSplit<kPeak>(raw, scale[r], hi[r], lo[r], peak[r]);
    }
#pragma unroll
    for (int r = 0; r < kRouterWmmaRowTiles; ++r) {
#pragma unroll
      for (int j = 0; j < kRouterWmmaColTiles; ++j) {
        RouterWmmaF8 d = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(lo[r], b[j], RouterWmmaF8{});
        d = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(hi[r], b[j], d);
        acc[r][j] += d;
      }
    }
  }
}

// Waves 1..3 hand their partials to wave 0 through LDS, three tiles per round, to keep LDS under 10 KiB.
__device__ __forceinline__ void RouterWmmaReduceStore(
    const RouterWmmaF8 (&acc)[kRouterWmmaRowTiles][kRouterWmmaColTiles], int wave, int lane, int r0, int c0,
    int rows, int cols, RouterWmmaF8 (*part)[kRouterWmmaReduceTiles][32], const int* exps, float* out) {
#pragma unroll
  for (int round = 0; round < kRouterWmmaTiles / kRouterWmmaReduceTiles; ++round) {
    if (wave > 0) {
#pragma unroll
      for (int i = 0; i < kRouterWmmaReduceTiles; ++i) {
        const int tile = round * kRouterWmmaReduceTiles + i;
        part[wave - 1][i][lane] = acc[tile / kRouterWmmaColTiles][tile % kRouterWmmaColTiles];
      }
    }
    __syncthreads();
    if (wave == 0) {
#pragma unroll
      for (int i = 0; i < kRouterWmmaReduceTiles; ++i) {
        const int tile = round * kRouterWmmaReduceTiles + i;
        const int rt = tile / kRouterWmmaColTiles, ct = tile % kRouterWmmaColTiles;
        const RouterWmmaF8 sum = (acc[rt][ct] + part[0][i][lane]) + (part[1][i][lane] + part[2][i][lane]);
        const int col = c0 + 16 * ct + (lane & 15);
#pragma unroll
        for (int z = 0; z < 8; ++z) {
          const int local = 16 * rt + 2 * z + (lane >> 4);
          if (r0 + local < rows && col < cols)
            out[static_cast<size_t>(r0 + local) * cols + col] = sum[z] * RouterWmmaPow2(-exps[local]);
        }
      }
    }
    __syncthreads();
  }
}

__global__ void __launch_bounds__(kRouterWmmaThreads) Dsv41RouterWmmaKernel(
    const float* __restrict__ x, const __half* __restrict__ weights, int rows, int width, int cols,
    float* __restrict__ out) {
  constexpr int RT = kRouterWmmaRowTiles, CT = kRouterWmmaColTiles;
  __shared__ float s_peak[kRouterWmmaKSplit][kRouterWmmaTileRows];
  __shared__ int s_exp[kRouterWmmaTileRows];
  __shared__ RouterWmmaF8 s_part[kRouterWmmaKSplit - 1][kRouterWmmaReduceTiles][32];
  const int lane = threadIdx.x & 31;
  const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
  const int r0 = blockIdx.y * kRouterWmmaTileRows;
  const int c0 = blockIdx.x * kRouterWmmaTileCols;
  RouterWmmaTile t;
  t.x = StreamRsrc(reinterpret_cast<const uint32_t*>(x), static_cast<uint32_t>(rows) * width * 4u);
  t.w = StreamRsrc(reinterpret_cast<const uint32_t*>(weights), static_cast<uint32_t>(cols) * width * 2u);
#pragma unroll
  for (int r = 0; r < RT; ++r) t.x_off[r] = static_cast<uint32_t>(r0 + 16 * r + (lane & 15)) * width * 4u;
#pragma unroll
  for (int j = 0; j < CT; ++j) t.w_off[j] = static_cast<uint32_t>(c0 + 16 * j + (lane & 15)) * width * 2u;
  t.steps = width / (16 * kRouterWmmaKSplit);
  t.k_x = static_cast<uint32_t>(wave * t.steps) * 64u;
  t.k_w = static_cast<uint32_t>(wave * t.steps) * 32u;

  float scale[RT], peak[RT];
#pragma unroll
  for (int r = 0; r < RT; ++r) {
    scale[r] = RouterWmmaPow2(kRouterWmmaPrescaleExp);
    peak[r] = 0.0f;
  }
  RouterWmmaF8 acc[RT][CT] = {};
  RouterWmmaPass<true>(t, scale, acc, peak);

  // A row's peak spans all four K quarters. Every wave reads the same peaks, so the rescale decision is
  // identical in all waves of the workgroup.
  if (lane < 16) {
#pragma unroll
    for (int r = 0; r < RT; ++r) s_peak[wave][16 * r + lane] = peak[r];
  }
  __syncthreads();
  bool rescale = false;
#pragma unroll
  for (int r = 0; r < RT; ++r) {
    const int local = 16 * r + (lane & 15);
    float p = s_peak[0][local];
#pragma unroll
    for (int q = 1; q < kRouterWmmaKSplit; ++q) p = fmaxf(p, s_peak[q][local]);
    const int e = RouterWmmaScaleExponent(p);
    scale[r] = RouterWmmaPow2(e);
    rescale = rescale || e != kRouterWmmaPrescaleExp;
    if (wave == 0 && lane < 16) s_exp[local] = e;
  }
  if (__builtin_amdgcn_ballot_w32(rescale) != 0u) {
#pragma unroll
    for (int r = 0; r < RT; ++r) {
#pragma unroll
      for (int j = 0; j < CT; ++j) acc[r][j] = RouterWmmaF8{};
    }
    RouterWmmaPass<false>(t, scale, acc, peak);
  }
  RouterWmmaReduceStore(acc, wave, lane, r0, c0, rows, cols, s_part, s_exp, out);
}

// Router logits for the default prefill path. Throws std::invalid_argument for an unsupported shape or pointer
// and reports a failed launch as FatalError(kDevice) in the C ABI or std::runtime_error in the CLI.
inline void RunRouterPrefillWmma(const float* x, const __half* w, int rows, int width, int cols, float* logits,
                                 hipStream_t stream) {
  if (const char* why = RouterWmmaShapeError(rows, width, cols))
    throw std::invalid_argument(std::string("RunRouterPrefillWmma: ") + why);
  if (x == nullptr || w == nullptr || logits == nullptr)
    throw std::invalid_argument("RunRouterPrefillWmma: null pointer");
  // 16-byte buffer loads, like the float4 and uint4 loads of Dsv41RouterTileKernel.
  if (((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(w)) & 15u) != 0)
    throw std::invalid_argument("RunRouterPrefillWmma: x and w must be 16-byte aligned");
  const dim3 grid(static_cast<unsigned>((cols + kRouterWmmaTileCols - 1) / kRouterWmmaTileCols),
                  static_cast<unsigned>((rows + kRouterWmmaTileRows - 1) / kRouterWmmaTileRows));
  hipLaunchKernelGGL(Dsv41RouterWmmaKernel, grid, dim3(kRouterWmmaThreads), 0, stream, x, w, rows, width, cols,
                     logits);
  CheckHipDevice(hipGetLastError(), "deepseek_v41 gpu launch failed", "RunRouterPrefillWmma");
}

}  // namespace crucible::deepseekv41

#endif  // __HIPCC__
