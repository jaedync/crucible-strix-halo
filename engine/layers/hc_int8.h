// Int8 HC weights (CRUCIBLE_HC_WMMA=2): the layout and the host quantizer.
//
// The decode HC read (hc_wmma.h) is bandwidth bound, and fn and up in fp16
// are 1,281 MB of the 5,595 MB that a 4.05 decode token reads. With the
// switch on, the loader quantizes each HC matrix once, deterministically:
//   s = fp16(absmax / 127), rounded up, for each group of G values along K,
//   q = clamp(rint(w / s), -127, 127),
//   W' = fp16(q * s).
// The fp16 fn and up then hold W', so every path that reads them (prefill,
// the VALU kernels, the fragment copies) runs the same code on W'. The WMMA
// decode read takes q and s and rebuilds W' bit for bit (q * s is exact in
// fp32, so one rounding to fp16 gives the same bits as fp16 q * fp16 s).
// So a row's x and post are the same for the int8 read and the fp16 read of
// W', and prefill and decode agree.
//
// Layout of one [N][K] matrix (one allocation):
//   q: 16-row tiles, 16-value K steps; the step j of tile t is 256 bytes at
//      (t * K / 16 + j) * 256, row r of the tile at r * 16. A byte is q + 128.
//      Rows past N (to the tile end) are zero (byte 128).
//   s: at Hc8ScaleOffset, fp16 [16 * tiles][K / G], row-major; padded rows 0.
// This header has no device code, so CPU tests include it.
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "../exl3/hc8_layout.h"

#ifdef __HIPCC__
#include "../gfx1151/common.h"
#define HC_INT8_HD __host__ __device__ __forceinline__
#else
#define HC_INT8_HD inline
#endif

namespace crucible {

// Int8 blocks of one site, or null: fn [M][kWide] and up [kWide][kRank].
struct HcW8 {
  const uint8_t* fn = nullptr;
  const uint8_t* up = nullptr;
};

constexpr size_t Hc8QIndex(int n, int k, int K) {
  return ((size_t)(n / 16) * (K / 16) + k / 16) * 256 + (size_t)(n % 16) * 16 + k % 16;
}

// One group: the scale, and the codes q in [-127, 127]. A zero group gets s = 0.
inline _Float16 Hc8Group(const _Float16* w, int g, int8_t* q) {
  float amax = 0.f;
  for (int i = 0; i < g; ++i) amax = std::fmax(amax, std::fabs((float)w[i]));
  _Float16 s = (_Float16)(amax / 127.f);
  // Round the scale up, so no code clamps (subnormal scales round coarsely).
  if ((float)s * 127.f < amax) {
    uint16_t bits;
    std::memcpy(&bits, &s, 2);
    ++bits;
    std::memcpy(&s, &bits, 2);
  }
  const float sf = (float)s;
  for (int i = 0; i < g; ++i) {
    float v = sf > 0.f ? std::nearbyint((float)w[i] / sf) : 0.f;
    v = std::fmin(127.f, std::fmax(-127.f, v));
    q[i] = (int8_t)v;
  }
  return s;
}

inline _Float16 Hc8Value(int8_t q, _Float16 s) { return (_Float16)((float)q * (float)s); }

// w: fp16 [n][k] row-major. Writes the int8 block (Hc8Bytes) to `block` if it
// is non-null and W' (fp16 [n][k]) to `wq` if it is non-null; wq may be w.
inline void Hc8Quantize(const _Float16* w, int n, int k, int g, uint8_t* block, _Float16* wq) {
  _Float16* scales = block ? reinterpret_cast<_Float16*>(block + Hc8ScaleOffset(n, k)) : nullptr;
  const int rows = (int)Hc8Tiles(n) * 16;
  int8_t q[256];
  for (int r = 0; r < rows; ++r)
    for (int k0 = 0; k0 < k; k0 += g) {
      _Float16 s = 0;
      if (r < n) s = Hc8Group(w + (size_t)r * k + k0, g, q);
      else
        for (int i = 0; i < g; ++i) q[i] = 0;
      if (scales) scales[(size_t)r * (k / g) + k0 / g] = s;
      for (int i = 0; i < g; ++i) {
        if (block) block[Hc8QIndex(r, k0 + i, k)] = (uint8_t)(q[i] + 128);
        if (wq && r < n) wq[(size_t)r * k + k0 + i] = Hc8Value(q[i], s);
      }
    }
}

// ---- Per-row symmetric INT8 + FP32 scale HC compression (A2-F2, D3 40+) ----
//
// Quantizes row-major [rows][cols] HC projection matrices from FP16 (2 B/weight)
// to signed int8_t [-127, 127] (1 B/weight) plus one FP32 scale per row, cutting
// weight DRAM traffic 2x. On gfx1151, each b128 VMEM load fetches 16 int8_t
// weights per lane (512 weights per wave32 step vs 256 for FP16).

inline constexpr size_t kHcInt8Align = 256;

constexpr size_t HcInt8MatrixQBytes(int rows, int cols) {
  return size_t(rows) * size_t(cols);
}

constexpr size_t HcInt8MatrixScaleOffset(int rows, int cols) {
  return (HcInt8MatrixQBytes(rows, cols) + kHcInt8Align - 1) & ~(kHcInt8Align - 1);
}

constexpr size_t HcInt8MatrixScaleBytes(int rows) {
  return size_t(rows) * sizeof(float);
}

constexpr size_t HcInt8MatrixTotalBytes(int rows, int cols) {
  return (HcInt8MatrixScaleOffset(rows, cols) + HcInt8MatrixScaleBytes(rows) + kHcInt8Align - 1) &
         ~(kHcInt8Align - 1);
}

struct HcInt8Matrix {
  int rows = 0;                   // O (output rows)
  int cols = 0;                   // K (input width, multiple of 16; fast path multiple of 512)
  const int8_t* q = nullptr;      // [rows][cols] row-major signed int8_t in [-127, 127]
  const float* scales = nullptr;  // [rows] FP32 symmetric per-row scale
};

// Pure host+device symmetric per-row INT8 quantizer:
//   scale = max(|w|) / 127.0f
//   q     = clamp(round(w / scale), -127, 127)
// All-zero rows (or subnormal underflow where scale == 0.0f) return scale = 0.0f
// and fill q_out with zeros cleanly without division by zero.
HC_INT8_HD float QuantizeHcRowInt8(const float* w, int cols, int8_t* q_out) {
  float amax = 0.0f;
  for (int c = 0; c < cols; ++c) {
    const float fv = w[c];
    if (!std::isfinite(fv)) {
      for (int j = 0; j < cols; ++j) q_out[j] = 0;
      return 0.0f;
    }
    const float a = fv < 0.0f ? -fv : fv;
    if (a > amax) amax = a;
  }
  const float scale = amax / 127.0f;
  if (!(scale > 0.0f) || !std::isfinite(scale)) {
    for (int c = 0; c < cols; ++c) q_out[c] = 0;
    return 0.0f;
  }
  for (int c = 0; c < cols; ++c) {
#ifdef __HIP_DEVICE_COMPILE__
    float qf = roundf(w[c] / scale);
#else
    float qf = std::round(w[c] / scale);
#endif
    if (!std::isfinite(qf)) qf = 0.0f;
    if (qf > 127.0f) qf = 127.0f;
    if (qf < -127.0f) qf = -127.0f;
    q_out[c] = static_cast<int8_t>(static_cast<int>(qf));
  }
  return scale;
}

HC_INT8_HD float QuantizeHcRowInt8(const _Float16* w, int cols, int8_t* q_out) {
  float amax = 0.0f;
  for (int c = 0; c < cols; ++c) {
    const float fv = static_cast<float>(w[c]);
    if (!std::isfinite(fv)) {
      for (int j = 0; j < cols; ++j) q_out[j] = 0;
      return 0.0f;
    }
    const float a = fv < 0.0f ? -fv : fv;
    if (a > amax) amax = a;
  }
  const float scale = amax / 127.0f;
  if (!(scale > 0.0f) || !std::isfinite(scale)) {
    for (int c = 0; c < cols; ++c) q_out[c] = 0;
    return 0.0f;
  }
  for (int c = 0; c < cols; ++c) {
    const float fv = static_cast<float>(w[c]);
#ifdef __HIP_DEVICE_COMPILE__
    float qf = roundf(fv / scale);
#else
    float qf = std::round(fv / scale);
#endif
    if (!std::isfinite(qf)) qf = 0.0f;
    if (qf > 127.0f) qf = 127.0f;
    if (qf < -127.0f) qf = -127.0f;
    q_out[c] = static_cast<int8_t>(static_cast<int>(qf));
  }
  return scale;
}

inline void HcInt8QuantizeMatrix(const float* w, int rows, int cols, int8_t* q_out,
                                 float* scales_out) {
  for (int r = 0; r < rows; ++r) {
    scales_out[r] = QuantizeHcRowInt8(w + size_t(r) * cols, cols, q_out + size_t(r) * cols);
  }
}

inline void HcInt8QuantizeMatrix(const _Float16* w, int rows, int cols, int8_t* q_out,
                                 float* scales_out) {
  for (int r = 0; r < rows; ++r) {
    scales_out[r] = QuantizeHcRowInt8(w + size_t(r) * cols, cols, q_out + size_t(r) * cols);
  }
}

// Bit-exact CPU reference for HcInt8GemvKernel<R>: reproduces the exact 32-lane
// b128 chunk layout (16 int8_t weights per lane per 512-col step), IEEE-754 FMA
// accumulation order, 5-step butterfly WaveSum reduction, and final scale multiply.
inline void HcInt8GemvCpuRef(const HcInt8Matrix& mat, const float* x, int R, int ldx, float* y,
                             int ldy) {
  const int full_steps = mat.cols / 512;
  const int tail_base = full_steps * 512;
  for (int o = 0; o < mat.rows; ++o) {
    const int8_t* qrow = mat.q + size_t(o) * mat.cols;
    const float scale = mat.scales[o];
    for (int r = 0; r < R; ++r) {
      const float* xr = x + size_t(r) * ldx;
      float lane_acc[32];
      for (int lane = 0; lane < 32; ++lane) {
        float acc = 0.0f;
        for (int step = 0; step < full_steps; ++step) {
          const int col0 = step * 512 + lane * 16;
          for (int u = 0; u < 4; ++u) {
            const int c = col0 + u * 4;
            acc = std::fmaf(float(qrow[c + 0]), xr[c + 0], acc);
            acc = std::fmaf(float(qrow[c + 1]), xr[c + 1], acc);
            acc = std::fmaf(float(qrow[c + 2]), xr[c + 2], acc);
            acc = std::fmaf(float(qrow[c + 3]), xr[c + 3], acc);
          }
        }
        const int tail_col = tail_base + lane * 16;
        if (tail_col + 16 <= mat.cols) {
          for (int u = 0; u < 4; ++u) {
            const int c = tail_col + u * 4;
            acc = std::fmaf(float(qrow[c + 0]), xr[c + 0], acc);
            acc = std::fmaf(float(qrow[c + 1]), xr[c + 1], acc);
            acc = std::fmaf(float(qrow[c + 2]), xr[c + 2], acc);
            acc = std::fmaf(float(qrow[c + 3]), xr[c + 3], acc);
          }
        } else if (tail_col < mat.cols) {
          for (int c = tail_col; c < mat.cols; ++c) {
            acc = std::fmaf(float(qrow[c]), xr[c], acc);
          }
        }
        lane_acc[lane] = acc;
      }
      // Exact 32-lane butterfly reduction matching WaveSum (__shfl_xor m = 1, 2, 4, 8, 16).
      for (int m = 1; m < 32; m <<= 1) {
        float next[32];
        for (int lane = 0; lane < 32; ++lane) next[lane] = lane_acc[lane] + lane_acc[lane ^ m];
        for (int lane = 0; lane < 32; ++lane) lane_acc[lane] = next[lane];
      }
      y[size_t(r) * ldy + o] = lane_acc[0] * scale;
    }
  }
}

#ifdef __HIPCC__

__device__ __forceinline__ void HcInt8AccumDword(uint32_t packed, const float4& xv, float& acc) {
  const float w0 = static_cast<float>(static_cast<int>(static_cast<int8_t>(packed & 0xffu)));
  const float w1 = static_cast<float>(static_cast<int>(static_cast<int8_t>((packed >> 8) & 0xffu)));
  const float w2 = static_cast<float>(static_cast<int>(static_cast<int8_t>((packed >> 16) & 0xffu)));
  const float w3 = static_cast<float>(static_cast<int>(static_cast<int8_t>((packed >> 24) & 0xffu)));
  acc = __builtin_fmaf(w0, xv.x, acc);
  acc = __builtin_fmaf(w1, xv.y, acc);
  acc = __builtin_fmaf(w2, xv.z, acc);
  acc = __builtin_fmaf(w3, xv.w, acc);
}

template <int R>
__device__ __forceinline__ void HcInt8AccumChunk16(const uint4& raw, const float* __restrict__ x,
                                                   int ldx, int col0, float acc[R]) {
  const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
  for (int u = 0; u < 4; ++u) {
    const int c = col0 + u * 4;
#pragma unroll
    for (int r = 0; r < R; ++r) {
      const float4 xv = *reinterpret_cast<const float4*>(x + size_t(r) * ldx + c);
      HcInt8AccumDword(words[u], xv, acc[r]);
      asm volatile("" : "+v"(acc[r]));
    }
  }
}

#ifndef MODULAR_SKIP_SHARED_GLOBALS

// Vectorized b128 (16 x int8_t per load) symmetric per-row INT8 GEMV for R = 1, 2, 4, 8.
// 8 waves per block (256 threads), 1 wave32 per output row o.
// Groups 5 b128 streaming loads per lane (= 2560 weights = 80 B/lane in flight, 20 VGPRs)
// so K = 2560 finishes in a single 5-load prefetch burst with 0 scratch spills across R = 1..8.
template <int R>
__global__ void __launch_bounds__(256) HcInt8GemvKernel(HcInt8Matrix mat,
                                                        const float* __restrict__ x, int ldx,
                                                        float* __restrict__ y, int ldy) {
  static_assert(R >= 1 && R <= 8, "HcInt8GemvKernel supports R in [1, 8]");
  const int o = blockIdx.x * 8 + (threadIdx.x >> 5);
  if (o >= mat.rows) return;
  const int lane = threadIdx.x & 31;
  const int8_t* const qrow = mat.q + size_t(o) * mat.cols;
  const float scale = mat.scales[o];

  float acc[R];
#pragma unroll
  for (int r = 0; r < R; ++r) acc[r] = 0.0f;

  const int full_steps = mat.cols / 512;
  int step = 0;
  // Fast 5-step (2560-col) burst path: issues 5 b128 non-temporal loads up front.
  for (; step + 5 <= full_steps; step += 5) {
    uint4 raw[5];
#pragma unroll
    for (int k = 0; k < 5; ++k) {
      raw[k] = LoadNT(qrow + size_t(step + k) * 512 + lane * 16);
    }
#pragma unroll
    for (int k = 0; k < 5; ++k) {
      asm volatile("" : "+v"(raw[k].x), "+v"(raw[k].y), "+v"(raw[k].z), "+v"(raw[k].w));
      HcInt8AccumChunk16<R>(raw[k], x, ldx, (step + k) * 512 + lane * 16, acc);
      __builtin_amdgcn_sched_barrier(0);
    }
  }
  for (; step < full_steps; ++step) {
    uint4 raw = LoadNT(qrow + size_t(step) * 512 + lane * 16);
    asm volatile("" : "+v"(raw.x), "+v"(raw.y), "+v"(raw.z), "+v"(raw.w));
    HcInt8AccumChunk16<R>(raw, x, ldx, step * 512 + lane * 16, acc);
    __builtin_amdgcn_sched_barrier(0);
  }
  const int tail_col = full_steps * 512 + lane * 16;
  if (tail_col + 16 <= mat.cols) {
    uint4 raw = LoadNT(qrow + tail_col);
    HcInt8AccumChunk16<R>(raw, x, ldx, tail_col, acc);
  } else if (tail_col < mat.cols) {
    for (int c = tail_col; c < mat.cols; ++c) {
      const float wv = static_cast<float>(static_cast<int>(qrow[c]));
#pragma unroll
      for (int r = 0; r < R; ++r) {
        acc[r] = __builtin_fmaf(wv, x[size_t(r) * ldx + c], acc[r]);
      }
    }
  }

#pragma unroll
  for (int r = 0; r < R; ++r) {
    const float v = WaveSum(acc[r]);
    if (lane == 0) y[size_t(r) * ldy + o] = v * scale;
  }
}

template <int R>
inline void LaunchHcInt8Gemv(HcInt8Matrix mat, const float* x, int ldx, float* y, int ldy,
                             hipStream_t stream = nullptr) {
  static_assert(R >= 1 && R <= 8, "LaunchHcInt8Gemv supports R in [1, 8]");
  if (mat.rows <= 0) return;
  const int grid = (mat.rows + 7) / 8;
  HcInt8GemvKernel<R><<<dim3(grid), dim3(256), 0, stream>>>(mat, x, ldx, y, ldy);
}

#endif  // !MODULAR_SKIP_SHARED_GLOBALS
#endif  // __HIPCC__

}  // namespace crucible

#undef HC_INT8_HD
