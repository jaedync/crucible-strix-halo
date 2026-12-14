// On-GPU load quantization (contiguous block-64 symmetric INT8 / Q8_64, 8.25 bpw) with bank-conflict-free
// double-buffered (<= 16 KB LDS) decode GEMV/fused kernels, native gfx1151 BF16 WMMA prefill GEMM for
// CommitContext, and vectorized split-K sliding-window attention helpers for DFlash2.
//
// Why block-64 symmetric INT8 (Q8_64) instead of Q4:
//   - Cuts DFlash2 body + fc.weight + sel_proj DRAM footprint by 1.94x (535.8 MB BF16 -> 276.3 MB Q8,
//     saving ~259.5 MB permanent GPU memory) while keeping >0.99998 per-matrix cosine (>0.999 after 5
//     cascaded diffusion layers), preventing the acceptance-rate drop seen with Q4.
//   - Contiguous 64-element groups keep each scale strictly inside one 2048-wide target layer slice
//     (critical for fc.weight [2048, 10240] concatenating 5 distinct target layers {19, 23, 27, 31, 35}).
//   - Packs 16 contiguous unsigned-biased int8 weights (u = q + 128) per uint4 in (u0, u2, u1, u3) byte
//     order inside each uint32_t so gfx1151 unpacks every pair to exact FP16 via (word | 0x64006400) - 1152.0h
//     with zero LDS LUT and feeds v_dot2_f32_f16 directly.
//   - Double-buffered split-array LDS (xs_lo[2][NR][32] + xs_hi[2][NR][32] <= 16 KB for NR=8) guarantees
//     zero LDS bank conflicts on every ds_read_b128 / ds_write_b128, 2+ WG/CU occupancy, zero separate
//     FP16 packing kernel launch, and zero Split-K reduction overhead.
//   - CommitContext prefill chunks (R > 8) dispatch native gfx1151 wmma_f32_16x16x16_bf16_w32 GEMM
//     (64x64x32 tile, 10.24 KB bank-conflict-free LDS) dequantizing Q8 -> BF16 at half the weight bandwidth.
#pragma once

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#ifdef __HIPCC__
#include "../exl3/kernels/exl3_gemv.h"
#include "../gfx1151/common.h"
#include "../gfx1151/prefill_wmma.h"
#endif

namespace crucible::qwen4 {

inline constexpr int kDFlashQ8GroupSize = 64;
inline constexpr int kDFlashQ8MaxAbs = 127;
inline constexpr int kDFlashQ8Bias = 128;
inline constexpr int kDFlashQ8TileK = 512;  // 32 lanes * 16 weights/lane = 8 groups of 64
inline constexpr int kDFlashQ4GroupSize = 64;
inline constexpr int kDFlashQ4MaxAbs = 7;
inline constexpr int kDFlashQ4Bias = 8;
inline constexpr int kDFlashQ4TileK = 512;  // 32 lanes * 16 weights/lane (uint2 = 8 B) = 8 groups of 64
inline constexpr int kDFlashAttnSplits = 8;
inline constexpr int kDFlashAttnSplitMinWin = 256;
// 1 / sqrt(128) * log2(e), so exp2f(dot * kDFlashAttnScaleLog2E) == expf(dot / sqrt(128)).
inline constexpr float kDFlashAttnScaleLog2E = 0.12751742646624833f;

constexpr int DFlashQ8Groups(int I) { return I / kDFlashQ8GroupSize; }
constexpr int DFlashQ8Chunks16(int I) { return I / 16; }

// Byte footprint of one quantized [O, I] matrix (16-byte aligned uint4 words + fp16 scales).
constexpr size_t DFlashQ8WordsBytes(int O, int I) {
  return size_t(O) * size_t(I);
}
constexpr size_t DFlashQ8ScalesBytes(int O, int I) {
  return size_t(O) * size_t(DFlashQ8Groups(I)) * sizeof(uint16_t);
}
constexpr size_t DFlashQ4WordsBytes(int O, int I) {
  return size_t(O) * size_t(I / 2);
}
constexpr size_t DFlashQ4ScalesBytes(int O, int I) {
  return size_t(O) * size_t(I / kDFlashQ4GroupSize) * sizeof(uint16_t);
}

// Host IEEE-754 float <-> fp16 conversion (round-to-nearest-even) so CPU unit tests match GPU __half bit-for-bit.
inline uint16_t DFlashFloatToFp16Host(float x) {
  uint32_t f = 0;
  std::memcpy(&f, &x, sizeof(f));
  const uint32_t sign = (f >> 16) & 0x8000u;
  const int exp = int((f >> 23) & 0xFFu) - 127;
  uint32_t mant = f & 0x007FFFFFu;
  if (exp == 128) {
    if (mant == 0) return uint16_t(sign | 0x7C00u);
    return uint16_t(sign | 0x7E00u | (mant >> 13));
  }
  if (exp > 15) return uint16_t(sign | 0x7C00u);
  if (exp >= -14) {
    const uint32_t h_exp = uint32_t(exp + 15) << 10;
    const uint32_t round_bit = 0x1000u;
    const uint32_t sticky = mant & 0x1FFFu;
    uint32_t h_mant = mant >> 13;
    if (sticky > round_bit || (sticky == round_bit && (h_mant & 1u))) {
      ++h_mant;
      if (h_mant == 0x400u) return uint16_t(sign | ((uint32_t(exp + 16) << 10)));
    }
    return uint16_t(sign | h_exp | h_mant);
  }
  if (exp < -25) return uint16_t(sign);
  mant |= 0x00800000u;
  const int shift = -14 - exp;
  const uint32_t half_lsb = 1u << (shift + 12);
  const uint32_t mask = (1u << (shift + 13)) - 1u;
  uint32_t h_mant = mant >> (shift + 13);
  const uint32_t rem = mant & mask;
  if (rem > half_lsb || (rem == half_lsb && (h_mant & 1u))) ++h_mant;
  return uint16_t(sign | h_mant);
}

inline float DFlashFp16ToFloatHost(uint16_t h) {
  const uint32_t sign = uint32_t(h & 0x8000u) << 16;
  const uint32_t exp = (h >> 10) & 0x1Fu;
  uint32_t mant = h & 0x03FFu;
  uint32_t f = 0;
  if (exp == 0) {
    if (mant == 0) {
      f = sign;
    } else {
      int e = -14;
      while ((mant & 0x0400u) == 0) {
        mant <<= 1;
        --e;
      }
      mant &= 0x03FFu;
      f = sign | (uint32_t(e + 127) << 23) | (mant << 13);
    }
  } else if (exp == 31) {
    f = sign | 0x7F800000u | (mant << 13);
  } else {
    f = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  float out = 0.f;
  std::memcpy(&out, &f, sizeof(out));
  return out;
}

inline float DFlashQuantRoundBf16Host(float x) {
  uint32_t u = 0;
  std::memcpy(&u, &x, sizeof(u));
  u += 0x7FFFu + ((u >> 16) & 1u);
  u &= 0xFFFF0000u;
  float out = 0.f;
  std::memcpy(&out, &u, sizeof(out));
  return out;
}

// Packs 4 unsigned-biased int8 values (u0, u1, u2, u3) into (u0, u2, u1, u3) byte order for 2-op FP16 unpack.
inline constexpr uint32_t DFlashQ8PackWord(uint8_t u0, uint8_t u1, uint8_t u2, uint8_t u3) {
  return uint32_t(u0) | (uint32_t(u2) << 8) | (uint32_t(u1) << 16) | (uint32_t(u3) << 24);
}

// Host exact magic-bias FP16 unpack mirroring the GPU kernel bit-for-bit.
inline void DFlashQ8UnpackWordHost(uint32_t word, float out4[4]) {
  const uint32_t p0 = (word & 0x00FF00FFu) | 0x64006400u;
  const uint32_t p1 = ((word >> 8) & 0x00FF00FFu) | 0x64006400u;
  out4[0] = DFlashFp16ToFloatHost(uint16_t(p0 & 0xFFFFu)) - 1152.f;
  out4[1] = DFlashFp16ToFloatHost(uint16_t(p0 >> 16)) - 1152.f;
  out4[2] = DFlashFp16ToFloatHost(uint16_t(p1 & 0xFFFFu)) - 1152.f;
  out4[3] = DFlashFp16ToFloatHost(uint16_t(p1 >> 16)) - 1152.f;
}

// Packs 8 unsigned-biased 4-bit weights (u0..u7 in [1..15], q = u - 8 in [-7..7]) into one uint32_t
// for 2-op FP16 magic-bias unpack: ((word >> shift) & 0x000F000Fu) | 0x64006400u minus 1032.0h.
inline constexpr uint32_t DFlashQ4PackWord(uint8_t u0, uint8_t u1, uint8_t u2, uint8_t u3,
                                           uint8_t u4, uint8_t u5, uint8_t u6, uint8_t u7) {
  return uint32_t(u0 & 0xFu) | (uint32_t(u2 & 0xFu) << 4) | (uint32_t(u4 & 0xFu) << 8) |
         (uint32_t(u6 & 0xFu) << 12) | (uint32_t(u1 & 0xFu) << 16) | (uint32_t(u3 & 0xFu) << 20) |
         (uint32_t(u5 & 0xFu) << 24) | (uint32_t(u7 & 0xFu) << 28);
}

// Host exact magic-bias FP16 unpack mirroring the GPU Q4_64 kernel bit-for-bit.
inline void DFlashQ4UnpackWordHost(uint32_t word, float out8[8]) {
  for (int p = 0; p < 4; ++p) {
    const uint32_t pair = ((word >> (4 * p)) & 0x000F000Fu) | 0x64006400u;
    out8[2 * p + 0] = DFlashFp16ToFloatHost(uint16_t(pair & 0xFFFFu)) - 1032.f;
    out8[2 * p + 1] = DFlashFp16ToFloatHost(uint16_t(pair >> 16)) - 1032.f;
  }
}

// Quantizes one contiguous 64-element row group into 8 uint32_t words (4 uint2 chunks) + 1 fp16 scale.
// Non-finite inputs sanitize cleanly to zero.
inline void DFlashQ4QuantizeGroupHost(const float* src64, uint32_t* words8_out, uint16_t* scale_out) {
  float amax = 0.f;
  bool ok = true;
  for (int i = 0; i < kDFlashQ4GroupSize; ++i) {
    if (!std::isfinite(src64[i])) ok = false;
    amax = std::max(amax, std::fabs(src64[i]));
  }
  uint16_t sc_h = 0;
  float sc = 0.f;
  if (ok && amax > 0.f) {
    sc_h = DFlashFloatToFp16Host(amax / float(kDFlashQ4MaxAbs));
    sc = DFlashFp16ToFloatHost(sc_h);
    if (!(sc > 0.f) || !std::isfinite(sc)) {
      sc_h = 0;
      sc = 0.f;
    }
  }
  *scale_out = sc_h;
  const float inv_s = (sc > 0.f) ? (1.f / sc) : 0.f;
  for (int wi = 0; wi < 8; ++wi) {
    uint8_t u[8] = {8, 8, 8, 8, 8, 8, 8, 8};
    if (sc > 0.f) {
      for (int k = 0; k < 8; ++k) {
        const float qf = std::clamp(std::nearbyint(src64[wi * 8 + k] * inv_s),
                                    -float(kDFlashQ4MaxAbs), float(kDFlashQ4MaxAbs));
        u[k] = uint8_t(int(qf) + kDFlashQ4Bias);
      }
    }
    words8_out[wi] = DFlashQ4PackWord(u[0], u[1], u[2], u[3], u[4], u[5], u[6], u[7]);
  }
}

inline void DFlashQ4QuantizeMatrixHost(const uint16_t* w_bf16, int O, int I,
                                       std::vector<uint32_t>& words_out,
                                       std::vector<uint16_t>& scales_out) {
  const int G = I / kDFlashQ4GroupSize;
  words_out.assign(size_t(O) * size_t(I / 8), 0u);
  scales_out.assign(size_t(O) * size_t(G), 0u);
  float buf[kDFlashQ4GroupSize];
  for (int o = 0; o < O; ++o) {
    for (int g = 0; g < G; ++g) {
      for (int i = 0; i < kDFlashQ4GroupSize; ++i) {
        const uint32_t bits = uint32_t(w_bf16[size_t(o) * I + g * kDFlashQ4GroupSize + i]) << 16;
        std::memcpy(&buf[i], &bits, sizeof(float));
      }
      DFlashQ4QuantizeGroupHost(buf, words_out.data() + (size_t(o) * G + g) * 8,
                                &scales_out[size_t(o) * G + g]);
    }
  }
}

inline void DFlashQ4GemvRefHost(const uint32_t* words, const uint16_t* scales,
                                const float* x, int ldx, float* y, int O, int I, int R,
                                bool round_bf16_out = false) {
  const int G = I / kDFlashQ4GroupSize;
  std::vector<float> xh(size_t(R) * size_t(I));
  for (int r = 0; r < R; ++r)
    for (int i = 0; i < I; ++i)
      xh[size_t(r) * I + i] = DFlashFp16ToFloatHost(DFlashFloatToFp16Host(x[size_t(r) * ldx + i]));
  float q8[8];
  for (int o = 0; o < O; ++o) {
    for (int r = 0; r < R; ++r) {
      float acc = 0.f;
      const float* xr = xh.data() + size_t(r) * I;
      for (int g = 0; g < G; ++g) {
        const float sc = DFlashFp16ToFloatHost(scales[size_t(o) * G + g]);
        const uint32_t* w8 = words + (size_t(o) * G + g) * 8;
        float part = 0.f;
        for (int wi = 0; wi < 8; ++wi) {
          DFlashQ4UnpackWordHost(w8[wi], q8);
          const int base = g * kDFlashQ4GroupSize + wi * 8;
          for (int k = 0; k < 8; ++k) part += q8[k] * xr[base + k];
        }
        acc += part * sc;
      }
      y[size_t(r) * O + o] = round_bf16_out ? DFlashQuantRoundBf16Host(acc) : acc;
    }
  }
}

// Quantizes one contiguous 64-element row group from float (already BF16-decoded) into 16 uint32_t words
// (4 uint4 chunks) + 1 fp16 scale. Non-finite inputs sanitize the group cleanly to zero.
inline void DFlashQ8QuantizeGroupHost(const float* src64, uint32_t* words16_out, uint16_t* scale_out) {
  float amax = 0.f;
  bool ok = true;
  for (int i = 0; i < kDFlashQ8GroupSize; ++i) {
    if (!std::isfinite(src64[i])) ok = false;
    amax = std::max(amax, std::fabs(src64[i]));
  }
  uint16_t sc_h = 0;
  float sc = 0.f;
  if (ok && amax > 0.f) {
    sc_h = DFlashFloatToFp16Host(amax / float(kDFlashQ8MaxAbs));
    sc = DFlashFp16ToFloatHost(sc_h);
    if (!(sc > 0.f) || !std::isfinite(sc)) {
      sc_h = 0;
      sc = 0.f;
    }
  }
  *scale_out = sc_h;
  const float inv_s = (sc > 0.f) ? (1.f / sc) : 0.f;
  for (int wi = 0; wi < 16; ++wi) {
    uint8_t u[4] = {kDFlashQ8Bias, kDFlashQ8Bias, kDFlashQ8Bias, kDFlashQ8Bias};
    if (sc > 0.f) {
      for (int k = 0; k < 4; ++k) {
        const float qf = std::clamp(std::nearbyint(src64[wi * 4 + k] * inv_s),
                                    -float(kDFlashQ8MaxAbs), float(kDFlashQ8MaxAbs));
        u[k] = uint8_t(int(qf) + kDFlashQ8Bias);
      }
    }
    words16_out[wi] = DFlashQ8PackWord(u[0], u[1], u[2], u[3]);
  }
}

inline void DFlashQ8QuantizeMatrixHost(const uint16_t* w_bf16, int O, int I,
                                       std::vector<uint32_t>& words_out,
                                       std::vector<uint16_t>& scales_out) {
  const int G = DFlashQ8Groups(I);
  words_out.assign(size_t(O) * size_t(I / 4), 0u);
  scales_out.assign(size_t(O) * size_t(G), 0u);
  float buf[kDFlashQ8GroupSize];
  for (int o = 0; o < O; ++o) {
    for (int g = 0; g < G; ++g) {
      for (int i = 0; i < kDFlashQ8GroupSize; ++i) {
        const uint32_t bits = uint32_t(w_bf16[size_t(o) * I + g * kDFlashQ8GroupSize + i]) << 16;
        std::memcpy(&buf[i], &bits, sizeof(float));
      }
      DFlashQ8QuantizeGroupHost(buf,
                                words_out.data() + (size_t(o) * G + g) * 16,
                                &scales_out[size_t(o) * G + g]);
    }
  }
}

inline void DFlashQ8DequantizeGroupHost(const uint32_t* words16, uint16_t scale_h, float* dst64) {
  const float scale = DFlashFp16ToFloatHost(scale_h);
  for (int wi = 0; wi < 16; ++wi) {
    float q4[4];
    DFlashQ8UnpackWordHost(words16[wi], q4);
    for (int k = 0; k < 4; ++k) dst64[wi * 4 + k] = q4[k] * scale;
  }
}

// Host reference GEMV mirroring GPU FP16 input staging + Q8_64 block-64 Dot2 accumulation.
inline void DFlashQ8GemvRefHost(const uint32_t* words, const uint16_t* scales,
                                const float* x, int ldx, float* y, int O, int I, int R,
                                bool round_bf16_out = false) {
  const int G = DFlashQ8Groups(I);
  std::vector<float> xh(size_t(R) * size_t(I));
  for (int r = 0; r < R; ++r)
    for (int i = 0; i < I; ++i)
      xh[size_t(r) * I + i] = DFlashFp16ToFloatHost(DFlashFloatToFp16Host(x[size_t(r) * ldx + i]));

  float q4[4];
  for (int o = 0; o < O; ++o) {
    for (int r = 0; r < R; ++r) {
      float acc = 0.f;
      const float* xr = xh.data() + size_t(r) * I;
      for (int g = 0; g < G; ++g) {
        const float sc = DFlashFp16ToFloatHost(scales[size_t(o) * G + g]);
        const uint32_t* w16 = words + (size_t(o) * G + g) * 16;
        float part = 0.f;
        for (int wi = 0; wi < 16; ++wi) {
          DFlashQ8UnpackWordHost(w16[wi], q4);
          const int base = g * kDFlashQ8GroupSize + wi * 4;
          part += q4[0] * xr[base + 0] + q4[1] * xr[base + 1] +
                  q4[2] * xr[base + 2] + q4[3] * xr[base + 3];
        }
        acc += part * sc;
      }
      y[size_t(r) * O + o] = round_bf16_out ? DFlashQuantRoundBf16Host(acc) : acc;
    }
  }
}

// Pure CPU reference for causal sliding-window GQA attention (both exact scalar and split-K online-softmax).
inline void DFlashSlidingAttnRef(const float* Q, const uint16_t* K_ctx, const uint16_t* V_ctx,
                                 const float* K_blk, const float* V_blk, float* out,
                                 int cur_pos, int ctx_len) {
  constexpr int kB = 8, kQH = 16, kKVH = 2, kHD = 128, kGqa = 8, kWin = 2048;
  constexpr int kH = kQH * kHD, kKVW = kKVH * kHD;
  constexpr float kScale = 0.08838834764831845f;
  auto bf16 = [](uint16_t b) {
    uint32_t u = uint32_t(b) << 16;
    float f = 0.f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
  };
  for (int r = 0; r < kB; ++r) {
    const int q_pos = cur_pos + r;
    const int start_p = std::max(0, q_pos - kWin + 1);
    const int end_ctx = std::min(ctx_len, cur_pos);
    for (int qh = 0; qh < kQH; ++qh) {
      const int kvh = qh / kGqa;
      const float* qr = Q + size_t(r) * kH + qh * kHD;
      float acc[kHD] = {};
      float m = -INFINITY, l = 0.f;
      for (int p = start_p; p < end_ctx; ++p) {
        const int slot = p % kWin;
        const uint16_t* kr = K_ctx + (size_t(slot) * kKVH + kvh) * kHD;
        const uint16_t* vr = V_ctx + (size_t(slot) * kKVH + kvh) * kHD;
        float dot = 0.f;
        for (int d = 0; d < kHD; ++d) dot += qr[d] * bf16(kr[d]);
        const float sc = dot * kScale;
        const float mn = std::max(m, sc);
        const float a = std::exp(m - mn), b = std::exp(sc - mn);
        l = l * a + b;
        for (int d = 0; d < kHD; ++d) acc[d] = acc[d] * a + b * bf16(vr[d]);
        m = mn;
      }
      for (int j = 0; j <= r; ++j) {
        const float* kr = K_blk + size_t(j) * kKVW + kvh * kHD;
        const float* vr = V_blk + size_t(j) * kKVW + kvh * kHD;
        float dot = 0.f;
        for (int d = 0; d < kHD; ++d) dot += qr[d] * kr[d];
        const float sc = dot * kScale;
        const float mn = std::max(m, sc);
        const float a = std::exp(m - mn), b = std::exp(sc - mn);
        l = l * a + b;
        for (int d = 0; d < kHD; ++d) acc[d] = acc[d] * a + b * vr[d];
        m = mn;
      }
      float* dst = out + size_t(r) * kH + qh * kHD;
      const float inv = 1.f / l;
      for (int d = 0; d < kHD; ++d) dst[d] = DFlashQuantRoundBf16Host(acc[d] * inv);
    }
  }
}

inline void DFlashSlidingAttnSplitKRef(const float* Q, const uint16_t* K_ctx, const uint16_t* V_ctx,
                                       const float* K_blk, const float* V_blk, float* out,
                                       int cur_pos, int ctx_len, int splits) {
  constexpr int kB = 8, kQH = 16, kKVH = 2, kHD = 128, kGqa = 8, kWin = 2048;
  constexpr int kH = kQH * kHD, kKVW = kKVH * kHD;
  auto bf16 = [](uint16_t b) {
    uint32_t u = uint32_t(b) << 16;
    float f = 0.f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
  };
  for (int r = 0; r < kB; ++r) {
    const int q_pos = cur_pos + r;
    const int start_p = std::max(0, q_pos - kWin + 1);
    const int end_ctx = std::min(ctx_len, cur_pos);
    const int win_len = std::max(0, end_ctx - start_p);
    const int chunk = (win_len + splits - 1) / splits;
    for (int qh = 0; qh < kQH; ++qh) {
      const int kvh = qh / kGqa;
      const float* qr = Q + size_t(r) * kH + qh * kHD;
      std::vector<float> pm(size_t(splits), -INFINITY);
      std::vector<float> pl(size_t(splits), 0.f);
      std::vector<float> pacc(size_t(splits) * kHD, 0.f);
      for (int s = 0; s < splits; ++s) {
        const int p0 = start_p + s * chunk;
        const int p1 = std::min(end_ctx, p0 + chunk);
        float m = -INFINITY, l = 0.f;
        float acc[kHD] = {};
        for (int p = p0; p < p1; ++p) {
          const int slot = p % kWin;
          const uint16_t* kr = K_ctx + (size_t(slot) * kKVH + kvh) * kHD;
          const uint16_t* vr = V_ctx + (size_t(slot) * kKVH + kvh) * kHD;
          float dot = 0.f;
          for (int d = 0; d < kHD; ++d) dot += qr[d] * bf16(kr[d]);
          const float sc = dot * kDFlashAttnScaleLog2E;
          const float mn = std::max(m, sc);
          const float a = std::exp2(m - mn), b = std::exp2(sc - mn);
          l = l * a + b;
          for (int d = 0; d < kHD; ++d) acc[d] = acc[d] * a + b * bf16(vr[d]);
          m = mn;
        }
        if (s == splits - 1) {
          for (int j = 0; j <= r; ++j) {
            const float* kr = K_blk + size_t(j) * kKVW + kvh * kHD;
            const float* vr = V_blk + size_t(j) * kKVW + kvh * kHD;
            float dot = 0.f;
            for (int d = 0; d < kHD; ++d) dot += qr[d] * kr[d];
            const float sc = dot * kDFlashAttnScaleLog2E;
            const float mn = std::max(m, sc);
            const float a = std::exp2(m - mn), b = std::exp2(sc - mn);
            l = l * a + b;
            for (int d = 0; d < kHD; ++d) acc[d] = acc[d] * a + b * vr[d];
            m = mn;
          }
        }
        pm[size_t(s)] = m;
        pl[size_t(s)] = l;
        for (int d = 0; d < kHD; ++d) pacc[size_t(s) * kHD + d] = acc[d];
      }
      float m_all = -INFINITY;
      for (int s = 0; s < splits; ++s) m_all = std::max(m_all, pm[size_t(s)]);
      float l_all = 0.f;
      float acc[kHD] = {};
      for (int s = 0; s < splits; ++s) {
        if (pl[size_t(s)] != 0.f) {
          const float w = std::exp2(pm[size_t(s)] - m_all);
          l_all += pl[size_t(s)] * w;
          for (int d = 0; d < kHD; ++d) acc[d] += pacc[size_t(s) * kHD + d] * w;
        }
      }
      float* dst = out + size_t(r) * kH + qh * kHD;
      const float inv = 1.f / l_all;
      for (int d = 0; d < kHD; ++d) dst[d] = DFlashQuantRoundBf16Host(acc[d] * inv);
    }
  }
}

#ifdef __HIPCC__

struct DFlashQ8Matrix {
  const uint4* words = nullptr;   // [O, I/16] uint4 (16 packed uint8 weights per uint4)
  const __half* scales = nullptr; // [O, I/64] __half (1 scale per 64-element group)
  int O = 0;
  int I = 0;
};

using DFlashBf16x16 = short __attribute__((ext_vector_type(16)));
using DFlashF8 = crucible::prefill::F8;

__device__ __forceinline__ uint4 DFlashFloat8ToHalfU4(const float* __restrict__ p) {
  const float4 a = *reinterpret_cast<const float4*>(p);
  const float4 b = *reinterpret_cast<const float4*>(p + 4);
  const __half2 h0 = __floats2half2_rn(a.x, a.y);
  const __half2 h1 = __floats2half2_rn(a.z, a.w);
  const __half2 h2 = __floats2half2_rn(b.x, b.y);
  const __half2 h3 = __floats2half2_rn(b.z, b.w);
  return make_uint4(__builtin_bit_cast(uint32_t, h0), __builtin_bit_cast(uint32_t, h1),
                    __builtin_bit_cast(uint32_t, h2), __builtin_bit_cast(uint32_t, h3));
}

// On-GPU quantizer: converts a [O, I] BF16 matrix into contiguous block-64 symmetric INT8 (Q8_64).
// Grid: (O), 256 threads. Each thread quantizes groups g = tid, tid+256, ... using vectorized uint4 loads.
__global__ void __launch_bounds__(256) DFlashQuantizeBf16ToQ8Kernel(const uint16_t* __restrict__ w_bf16,
                                                                    int O, int I,
                                                                    uint4* __restrict__ words_out,
                                                                    __half* __restrict__ scales_out) {
  const int row = blockIdx.x;
  if (row >= O) return;
  const int G = I / kDFlashQ8GroupSize;
  const int C = I / 16;  // uint4 chunks per row (= 4 * G)
  const uint4* w_row_u4 = reinterpret_cast<const uint4*>(w_bf16 + (size_t)row * I);

  for (int g = threadIdx.x; g < G; g += 256) {
    float amax = 0.f;
    bool ok = true;
    // Pass 1: find group amax from 8 uint4 (64 BF16 weights) without holding 64 floats in VGPRs.
#pragma unroll
    for (int wi = 0; wi < 8; ++wi) {
      const uint4 raw = w_row_u4[g * 8 + wi];
      const uint32_t u[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
      for (int jj = 0; jj < 4; ++jj) {
        const float v0 = __uint_as_float(u[jj] << 16);
        const float v1 = __uint_as_float(u[jj] & 0xFFFF0000u);
        if (!isfinite(v0) || !isfinite(v1)) ok = false;
        amax = fmaxf(amax, fmaxf(fabsf(v0), fabsf(v1)));
      }
    }

    __half sc_h = __float2half(0.f);
    float sc = 0.f;
    if (ok && amax > 0.f) {
      sc_h = __float2half(amax / float(kDFlashQ8MaxAbs));
      sc = __half2float(sc_h);
      if (!(sc > 0.f) || !isfinite(sc)) {
        sc_h = __float2half(0.f);
        sc = 0.f;
      }
    }
    const float inv_s = (sc > 0.f) ? (1.f / sc) : 0.f;

    // Pass 2: quantize and pack 4 uint4 chunks (16 weights each) in (u0, u2, u1, u3) byte order.
#pragma unroll
    for (int ch = 0; ch < 4; ++ch) {
      const uint4 r0 = w_row_u4[g * 8 + ch * 2 + 0];
      const uint4 r1 = w_row_u4[g * 8 + ch * 2 + 1];
      const uint32_t pair[8] = {r0.x, r0.y, r0.z, r0.w, r1.x, r1.y, r1.z, r1.w};
      uint32_t out_w[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float f0 = __uint_as_float(pair[j * 2 + 0] << 16);
        const float f1 = __uint_as_float(pair[j * 2 + 0] & 0xFFFF0000u);
        const float f2 = __uint_as_float(pair[j * 2 + 1] << 16);
        const float f3 = __uint_as_float(pair[j * 2 + 1] & 0xFFFF0000u);
        const uint32_t u0 = sc > 0.f ? (uint32_t)(int(fminf(fmaxf(rintf(f0 * inv_s), -127.f), 127.f)) + 128) : 128u;
        const uint32_t u1 = sc > 0.f ? (uint32_t)(int(fminf(fmaxf(rintf(f1 * inv_s), -127.f), 127.f)) + 128) : 128u;
        const uint32_t u2 = sc > 0.f ? (uint32_t)(int(fminf(fmaxf(rintf(f2 * inv_s), -127.f), 127.f)) + 128) : 128u;
        const uint32_t u3 = sc > 0.f ? (uint32_t)(int(fminf(fmaxf(rintf(f3 * inv_s), -127.f), 127.f)) + 128) : 128u;
        out_w[j] = u0 | (u2 << 8) | (u1 << 16) | (u3 << 24);
      }
      words_out[(size_t)row * C + g * 4 + ch] = make_uint4(out_w[0], out_w[1], out_w[2], out_w[3]);
    }
    scales_out[(size_t)row * G + g] = sc_h;
  }
}

// Bank-conflict-free Q8_64 16-element dot product across all NR rows (unused rows r >= n are zero-staged in LDS).
// xs_lo[r][lane] holds elements 0..7 (uint4 = 4 half2), xs_hi[r][lane] holds elements 8..15 -> 0 LDS bank conflicts!
template <int NR>
__device__ __forceinline__ void DFlashQ8Accum16(const uint4 w4, float scale,
                                                const uint4 xs_lo[NR][32], const uint4 xs_hi[NR][32],
                                                int lane, float (&acc)[NR]) {
  const __half2 bias = __float2half2_rn(1152.f);
  const __half2 w0 = __hsub2(__builtin_bit_cast(__half2, (w4.x & 0x00FF00FFu) | 0x64006400u), bias);
  const __half2 w1 = __hsub2(__builtin_bit_cast(__half2, ((w4.x >> 8) & 0x00FF00FFu) | 0x64006400u), bias);
  const __half2 w2 = __hsub2(__builtin_bit_cast(__half2, (w4.y & 0x00FF00FFu) | 0x64006400u), bias);
  const __half2 w3 = __hsub2(__builtin_bit_cast(__half2, ((w4.y >> 8) & 0x00FF00FFu) | 0x64006400u), bias);
  const __half2 w4h = __hsub2(__builtin_bit_cast(__half2, (w4.z & 0x00FF00FFu) | 0x64006400u), bias);
  const __half2 w5 = __hsub2(__builtin_bit_cast(__half2, ((w4.z >> 8) & 0x00FF00FFu) | 0x64006400u), bias);
  const __half2 w6 = __hsub2(__builtin_bit_cast(__half2, (w4.w & 0x00FF00FFu) | 0x64006400u), bias);
  const __half2 w7 = __hsub2(__builtin_bit_cast(__half2, ((w4.w >> 8) & 0x00FF00FFu) | 0x64006400u), bias);

#pragma unroll
  for (int r = 0; r < NR; ++r) {
    const uint4 lo = xs_lo[r][lane];
    const uint4 hi = xs_hi[r][lane];
    float part = 0.f;
    part = crucible::Dot2(w0, __builtin_bit_cast(__half2, lo.x), part);
    part = crucible::Dot2(w1, __builtin_bit_cast(__half2, lo.y), part);
    part = crucible::Dot2(w2, __builtin_bit_cast(__half2, lo.z), part);
    part = crucible::Dot2(w3, __builtin_bit_cast(__half2, lo.w), part);
    part = crucible::Dot2(w4h, __builtin_bit_cast(__half2, hi.x), part);
    part = crucible::Dot2(w5, __builtin_bit_cast(__half2, hi.y), part);
    part = crucible::Dot2(w6, __builtin_bit_cast(__half2, hi.z), part);
    part = crucible::Dot2(w7, __builtin_bit_cast(__half2, hi.w), part);
    acc[r] = fmaf(part, scale, acc[r]);
    // Keep LDS loads bounded to one row at a time so LLVM does not hoist 64 VGPRs of xs across all 8 rows.
    __builtin_amdgcn_sched_barrier(0);
  }
}

// Cooperatively loads one 512-element FP32 activation tile [n, 512] into bank-conflict-free FP16 LDS
// (xs_lo[r][lane] = elems lane*16..lane*16+7, xs_hi[r][lane] = elems lane*16+8..lane*16+15).
template <int NR, int kWaves>
__device__ __forceinline__ void DFlashQ8StageXTile(const float* __restrict__ x, int ldx, int k0, int n,
                                                   int wave, int lane,
                                                   uint4 xs_lo[NR][32], uint4 xs_hi[NR][32]) {
#pragma unroll
  for (int r = wave; r < NR; r += kWaves) {
    if (r < n) {
      const float* xr = x + (size_t)r * ldx + k0 + lane * 16;
      xs_lo[r][lane] = DFlashFloat8ToHalfU4(xr);
      xs_hi[r][lane] = DFlashFloat8ToHalfU4(xr + 8);
    } else {
      xs_lo[r][lane] = make_uint4(0u, 0u, 0u, 0u);
      xs_hi[r][lane] = make_uint4(0u, 0u, 0u, 0u);
    }
  }
}

// Double-buffered bank-conflict-free Q8_64 decode GEMV kernel (1 wave/row, kWaves in {4, 8}, <= 16 KB LDS).
// Zero separate x-pack kernel, zero Split-K reduction, zero LDS bank conflicts, unconditional __syncthreads().
// Grid: (ceil(O / kWaves)).
template <int NR, int kWaves, bool kRoundOut>
__global__ void __launch_bounds__(kWaves * 32) DFlashQ8GemvKernel(const uint4* __restrict__ words,
                                                                  const __half* __restrict__ scales,
                                                                  const float* __restrict__ x, int ldx,
                                                                  int O, int I, int R,
                                                                  float* __restrict__ out) {
  __shared__ uint4 xs_lo[2][NR][32];
  __shared__ uint4 xs_hi[2][NR][32];

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wave = tid >> 5;
  const int o = blockIdx.x * kWaves + wave;
  const bool valid_o = (o < O);
  const int C = I >> 4;  // uint4 chunks per row
  const int G = I >> 6;  // Q8_64 groups per row
  const int n_tiles = I >> 9;  // I / 512
  const int g_lane = lane >> 2;
  const uint4* w_row = valid_o ? (words + (size_t)o * C) : nullptr;
  const __half* s_row = valid_o ? (scales + (size_t)o * G) : nullptr;

  float acc[NR];
#pragma unroll
  for (int r = 0; r < NR; ++r) acc[r] = 0.f;

  // Stage tile 0 activations + prefetch tile 0 weights before first sync.
  DFlashQ8StageXTile<NR, kWaves>(x, ldx, 0, R, wave, lane, xs_lo[0], xs_hi[0]);
  uint4 w_cur = valid_o ? LoadNT(w_row + lane) : make_uint4(0u, 0u, 0u, 0u);
  float s_cur = valid_o ? __half2float(s_row[g_lane]) : 0.f;

#pragma nounroll
  for (int t = 0; t < n_tiles; ++t) {
    __syncthreads();
    const int buf = t & 1;
    uint4 w_next = make_uint4(0u, 0u, 0u, 0u);
    float s_next = 0.f;
    if (t + 1 < n_tiles) {
      const int next_t = t + 1;
      DFlashQ8StageXTile<NR, kWaves>(x, ldx, next_t * kDFlashQ8TileK, R, wave, lane,
                                     xs_lo[buf ^ 1], xs_hi[buf ^ 1]);
      if (valid_o) {
        w_next = LoadNT(w_row + next_t * 32 + lane);
        s_next = __half2float(s_row[next_t * 8 + g_lane]);
      }
    }
    if (valid_o) {
      DFlashQ8Accum16<NR>(w_cur, s_cur, xs_lo[buf], xs_hi[buf], lane, acc);
    }
    w_cur = w_next;
    s_cur = s_next;
  }

  if (valid_o) {
#pragma unroll
    for (int r = 0; r < NR; ++r) {
      if (r >= R) break;
      const float v = WaveSum(acc[r]);
      if (lane == 0) out[(size_t)r * O + o] = kRoundOut ? DFlashRoundBf16(v) : v;
    }
  }
}

// Fused Q8_64 Q+K+V projection for ForwardBlock (O_q=2048, O_k=256, O_v=256 -> 2560 rows, 8 rows/block ->
// 320 blocks = exact 8.0 blocks/CU across 40 CUs, 16 KB double-buffered LDS, <= 64 VGPRs, zero bank conflicts!).
__global__ void __launch_bounds__(256) DFlashQ8FusedQkvR8Kernel(
    const uint4* __restrict__ wq, const __half* __restrict__ sq,
    const uint4* __restrict__ wk, const __half* __restrict__ sk,
    const uint4* __restrict__ wv, const __half* __restrict__ sv,
    const float* __restrict__ x,
    float* __restrict__ yq, float* __restrict__ yk, float* __restrict__ yv) {
  constexpr int NR = 8;
  constexpr int kO_Q = 2048, kO_KV = 256;
  constexpr int kC = 2048 >> 4;  // 128 uint4/row
  constexpr int kG = 2048 >> 6;  // 32 groups/row
  constexpr int kTiles = 2048 >> 9;  // 4 tiles
  __shared__ uint4 xs_lo[2][NR][32];
  __shared__ uint4 xs_hi[2][NR][32];

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wave = tid >> 5;
  const int g_lane = lane >> 2;
  const int g_row = blockIdx.x * 8 + wave;
  const uint4* w_base = nullptr;
  const __half* s_base = nullptr;
  float* y_ptr = nullptr;
  int local_o = 0, stride_o = 0;
  if (g_row < kO_Q) {
    w_base = wq; s_base = sq; y_ptr = yq; local_o = g_row; stride_o = kO_Q;
  } else if (g_row < kO_Q + kO_KV) {
    w_base = wk; s_base = sk; y_ptr = yk; local_o = g_row - kO_Q; stride_o = kO_KV;
  } else {
    w_base = wv; s_base = sv; y_ptr = yv; local_o = g_row - (kO_Q + kO_KV); stride_o = kO_KV;
  }
  const uint4* w_row = w_base + (size_t)local_o * kC;
  const __half* s_row = s_base + (size_t)local_o * kG;

  float acc[NR] = {};

  DFlashQ8StageXTile<NR, 8>(x, 2048, 0, NR, wave, lane, xs_lo[0], xs_hi[0]);
  uint4 w_cur = LoadNT(w_row + lane);
  float s_cur = __half2float(s_row[g_lane]);

#pragma nounroll
  for (int t = 0; t < kTiles; ++t) {
    __syncthreads();
    const int buf = t & 1;
    uint4 w_next = make_uint4(0u, 0u, 0u, 0u);
    float s_next = 0.f;
    if (t + 1 < kTiles) {
      const int nt = t + 1;
      DFlashQ8StageXTile<NR, 8>(x, 2048, nt * kDFlashQ8TileK, NR, wave, lane,
                                xs_lo[buf ^ 1], xs_hi[buf ^ 1]);
      w_next = LoadNT(w_row + nt * 32 + lane);
      s_next = __half2float(s_row[nt * 8 + g_lane]);
    }
    DFlashQ8Accum16<NR>(w_cur, s_cur, xs_lo[buf], xs_hi[buf], lane, acc);
    w_cur = w_next;
    s_cur = s_next;
  }

#pragma unroll
  for (int r = 0; r < NR; ++r) {
    const float v = WaveSum(acc[r]);
    if (lane == 0) y_ptr[(size_t)r * stride_o + local_o] = v;
  }
}

// Fused Q8_64 K+V decode kernel for CommitContext (R <= 8, O=512 -> 128 blocks of 128 threads, <= 16 KB LDS).
template <int NR>
__global__ void __launch_bounds__(128) DFlashQ8FusedKvKernel(
    const uint4* __restrict__ wk, const __half* __restrict__ sk,
    const uint4* __restrict__ wv, const __half* __restrict__ sv,
    const float* __restrict__ x, int R,
    float* __restrict__ yk, float* __restrict__ yv) {
  constexpr int kO_KV = 256;
  constexpr int kC = 2048 >> 4;
  constexpr int kG = 2048 >> 6;
  constexpr int kTiles = 2048 >> 9;
  __shared__ uint4 xs_lo[2][NR][32];
  __shared__ uint4 xs_hi[2][NR][32];

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wave = tid >> 5;  // 0..3
  const int g_lane = lane >> 2;
  const int g_row = blockIdx.x * 4 + wave;
  const bool is_v = (g_row >= kO_KV);
  const int local_o = is_v ? (g_row - kO_KV) : g_row;
  const uint4* w_row = (is_v ? wv : wk) + (size_t)local_o * kC;
  const __half* s_row = (is_v ? sv : sk) + (size_t)local_o * kG;
  float* y_ptr = is_v ? yv : yk;

  float acc[NR];
#pragma unroll
  for (int r = 0; r < NR; ++r) acc[r] = 0.f;

  DFlashQ8StageXTile<NR, 4>(x, 2048, 0, R, wave, lane, xs_lo[0], xs_hi[0]);
  uint4 w_cur = LoadNT(w_row + lane);
  float s_cur = __half2float(s_row[g_lane]);

#pragma nounroll
  for (int t = 0; t < kTiles; ++t) {
    __syncthreads();
    const int buf = t & 1;
    uint4 w_next = make_uint4(0u, 0u, 0u, 0u);
    float s_next = 0.f;
    if (t + 1 < kTiles) {
      const int nt = t + 1;
      DFlashQ8StageXTile<NR, 4>(x, 2048, nt * kDFlashQ8TileK, R, wave, lane,
                                xs_lo[buf ^ 1], xs_hi[buf ^ 1]);
      w_next = LoadNT(w_row + nt * 32 + lane);
      s_next = __half2float(s_row[nt * 8 + g_lane]);
    }
    DFlashQ8Accum16<NR>(w_cur, s_cur, xs_lo[buf], xs_hi[buf], lane, acc);
    w_cur = w_next;
    s_cur = s_next;
  }

#pragma unroll
  for (int r = 0; r < NR; ++r) {
    if (r >= R) break;
    const float v = WaveSum(acc[r]);
    if (lane == 0) y_ptr[(size_t)r * kO_KV + local_o] = v;
  }
}

// Fused Q8_64 Gate+Up SwiGLU for ForwardBlock (O=6144, I=2048, R=8 -> 768 blocks of 256 threads, 16 KB
// double-buffered LDS, zero bank conflicts, 2 LoadNTs in flight per wave, ~50 VGPRs, SCRATCH=0!).
__global__ void __launch_bounds__(256) DFlashQ8GateUpSwigluR8Kernel(
    const uint4* __restrict__ wg, const __half* __restrict__ sg,
    const uint4* __restrict__ wu, const __half* __restrict__ su,
    const float* __restrict__ x, int O, float* __restrict__ out) {
  constexpr int NR = 8;
  constexpr int kC = 2048 >> 4;
  constexpr int kG = 2048 >> 6;
  constexpr int kTiles = 2048 >> 9;
  __shared__ uint4 xs_lo[2][NR][32];
  __shared__ uint4 xs_hi[2][NR][32];

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wave = tid >> 5;
  const int g_lane = lane >> 2;
  const int o = blockIdx.x * 8 + wave;
  const bool valid_o = (o < O);
  const uint4* wg_row = valid_o ? (wg + (size_t)o * kC) : nullptr;
  const uint4* wu_row = valid_o ? (wu + (size_t)o * kC) : nullptr;
  const __half* sg_row = valid_o ? (sg + (size_t)o * kG) : nullptr;
  const __half* su_row = valid_o ? (su + (size_t)o * kG) : nullptr;

  float acc_g[NR] = {};
  float acc_u[NR] = {};

  DFlashQ8StageXTile<NR, 8>(x, 2048, 0, NR, wave, lane, xs_lo[0], xs_hi[0]);
  uint4 wg_cur = valid_o ? LoadNT(wg_row + lane) : make_uint4(0u, 0u, 0u, 0u);
  uint4 wu_cur = valid_o ? LoadNT(wu_row + lane) : make_uint4(0u, 0u, 0u, 0u);
  float sg_cur = valid_o ? __half2float(sg_row[g_lane]) : 0.f;
  float su_cur = valid_o ? __half2float(su_row[g_lane]) : 0.f;

#pragma nounroll
  for (int t = 0; t < kTiles; ++t) {
    __syncthreads();
    const int buf = t & 1;
    uint4 wg_next = make_uint4(0u, 0u, 0u, 0u), wu_next = make_uint4(0u, 0u, 0u, 0u);
    float sg_next = 0.f, su_next = 0.f;
    if (t + 1 < kTiles) {
      const int nt = t + 1;
      DFlashQ8StageXTile<NR, 8>(x, 2048, nt * kDFlashQ8TileK, NR, wave, lane,
                                xs_lo[buf ^ 1], xs_hi[buf ^ 1]);
      if (valid_o) {
        wg_next = LoadNT(wg_row + nt * 32 + lane);
        wu_next = LoadNT(wu_row + nt * 32 + lane);
        sg_next = __half2float(sg_row[nt * 8 + g_lane]);
        su_next = __half2float(su_row[nt * 8 + g_lane]);
      }
    }
    if (valid_o) {
      DFlashQ8Accum16<NR>(wg_cur, sg_cur, xs_lo[buf], xs_hi[buf], lane, acc_g);
      DFlashQ8Accum16<NR>(wu_cur, su_cur, xs_lo[buf], xs_hi[buf], lane, acc_u);
    }
    wg_cur = wg_next; wu_cur = wu_next;
    sg_cur = sg_next; su_cur = su_next;
  }

  if (valid_o) {
#pragma unroll
    for (int r = 0; r < NR; ++r) {
      const float gv = WaveSum(acc_g[r]);
      const float uv = WaveSum(acc_u[r]);
      if (lane == 0) {
        const float silu = gv / (1.f + __expf(-gv));
        out[(size_t)r * O + o] = silu * uv;
      }
    }
  }
}

// Helper: unpacks 8 Q8_64 weights (uint2 = 2 packed words in (u0, u2, u1, u3) order) scaled by `sc` into 8 BF16s.
__device__ __forceinline__ void DFlashQ8Unpack8ToBf16(uint2 w2, float sc, uint16_t* dst8) {
  const uint32_t ww[2] = {w2.x, w2.y};
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    const uint32_t w = ww[j];
    const float q0 = float(int(w & 0xFFu) - 128) * sc;
    const float q1 = float(int((w >> 16) & 0xFFu) - 128) * sc;
    const float q2 = float(int((w >> 8) & 0xFFu) - 128) * sc;
    const float q3 = float(int(w >> 24) - 128) * sc;
    dst8[j * 4 + 0] = DFlashFloatToBf16(q0);
    dst8[j * 4 + 1] = DFlashFloatToBf16(q1);
    dst8[j * 4 + 2] = DFlashFloatToBf16(q2);
    dst8[j * 4 + 3] = DFlashFloatToBf16(q3);
  }
}

// Native gfx1151 BF16 WMMA prefill GEMM for Q8_64 (CommitContext R > 8: fc [2048, 10240] and general linears).
// Tile: BM=64, BN=64, BK=32, PAD=8 -> 10.24 KB bank-conflict-free LDS; reads half the weight bytes of BF16!
template <bool kRoundOut>
__global__ void __launch_bounds__(256) DFlashQ8PrefillGemmKernel(
    const uint4* __restrict__ words, const __half* __restrict__ scales,
    const float* __restrict__ x, int ldx, int O, int I, int R, float* __restrict__ y) {
  constexpr int BM = 64, BN = 64, BK = 32, PAD = 8;
  __shared__ uint16_t As[BM][BK + PAD];
  __shared__ uint16_t Bs[BN][BK + PAD];

  const int t = threadIdx.x;
  const int wave = t >> 5;
  const int lane = t & 31;
  const int wm = wave >> 1;   // 0..3 (16 rows each)
  const int wn = wave & 1;    // 0..1 (32 cols each = 2 tiles of 16)
  const int m0 = blockIdx.y * BM;
  const int n0 = blockIdx.x * BN;
  const int C2 = I >> 3;  // uint2 chunks (8 weights) per row
  const int G = I >> 6;   // Q8_64 groups per row
  const uint2* w_u2 = reinterpret_cast<const uint2*>(words);

  DFlashF8 c0 = {}, c1 = {};
  const int lr = t >> 2;       // 0..63
  const int lc = (t & 3) * 8;  // 0, 8, 16, 24

  for (int k0 = 0; k0 < I; k0 += BK) {
    if (m0 + lr < R) {
      const float* xr = x + (size_t)(m0 + lr) * ldx + k0 + lc;
      const float4 xa = *reinterpret_cast<const float4*>(xr);
      const float4 xb = *reinterpret_cast<const float4*>(xr + 4);
      As[lr][lc + 0] = DFlashFloatToBf16(xa.x);
      As[lr][lc + 1] = DFlashFloatToBf16(xa.y);
      As[lr][lc + 2] = DFlashFloatToBf16(xa.z);
      As[lr][lc + 3] = DFlashFloatToBf16(xa.w);
      As[lr][lc + 4] = DFlashFloatToBf16(xb.x);
      As[lr][lc + 5] = DFlashFloatToBf16(xb.y);
      As[lr][lc + 6] = DFlashFloatToBf16(xb.z);
      As[lr][lc + 7] = DFlashFloatToBf16(xb.w);
    } else {
#pragma unroll
      for (int i = 0; i < 8; ++i) As[lr][lc + i] = 0;
    }

    if (n0 + lr < O) {
      const uint2 w2 = w_u2[(size_t)(n0 + lr) * C2 + ((k0 + lc) >> 3)];
      const float sc = __half2float(scales[(size_t)(n0 + lr) * G + (k0 >> 6)]);
      DFlashQ8Unpack8ToBf16(w2, sc, &Bs[lr][lc]);
    } else {
#pragma unroll
      for (int i = 0; i < 8; ++i) Bs[lr][lc + i] = 0;
    }

    __syncthreads();

    const int row_l = lane & 15;
#pragma unroll
    for (int ks = 0; ks < BK; ks += 16) {
      const DFlashBf16x16 a_frag = *reinterpret_cast<const DFlashBf16x16*>(&As[wm * 16 + row_l][ks]);
      const DFlashBf16x16 b0_frag = *reinterpret_cast<const DFlashBf16x16*>(&Bs[(wn * 2 + 0) * 16 + row_l][ks]);
      const DFlashBf16x16 b1_frag = *reinterpret_cast<const DFlashBf16x16*>(&Bs[(wn * 2 + 1) * 16 + row_l][ks]);
      c0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a_frag, b0_frag, c0);
      c1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a_frag, b1_frag, c1);
    }

    __syncthreads();
  }

  const int col0 = n0 + (wn * 2 + 0) * 16 + (lane & 15);
  const int col1 = n0 + (wn * 2 + 1) * 16 + (lane & 15);
#pragma unroll
  for (int z = 0; z < 8; ++z) {
    const int r = m0 + wm * 16 + crucible::prefill::FragmentRow(z);
    if (r >= R) continue;
    if (col0 < O) y[(size_t)r * O + col0] = kRoundOut ? DFlashRoundBf16(c0[z]) : c0[z];
    if (col1 < O) y[(size_t)r * O + col1] = kRoundOut ? DFlashRoundBf16(c1[z]) : c1[z];
  }
}

// Fused Q8_64 K+V WMMA prefill GEMM for CommitContext (R > 8, O_k=256, O_v=256 -> 512 cols in 1 launch).
__global__ void __launch_bounds__(256) DFlashQ8FusedKvPrefillGemmKernel(
    const uint4* __restrict__ wk, const __half* __restrict__ sk,
    const uint4* __restrict__ wv, const __half* __restrict__ sv,
    const float* __restrict__ x, int R,
    float* __restrict__ yk, float* __restrict__ yv) {
  constexpr int BM = 64, BN = 64, BK = 32, PAD = 8;
  constexpr int kO_KV = 256, kI = 2048, kC2 = kI >> 3, kG = kI >> 6;
  __shared__ uint16_t As[BM][BK + PAD];
  __shared__ uint16_t Bs[BN][BK + PAD];

  const int t = threadIdx.x;
  const int wave = t >> 5;
  const int lane = t & 31;
  const int wm = wave >> 1;
  const int wn = wave & 1;
  const int m0 = blockIdx.y * BM;
  const int n0 = blockIdx.x * BN;
  const bool is_v = (n0 >= kO_KV);
  const int local_n0 = is_v ? (n0 - kO_KV) : n0;
  const uint2* w_u2 = reinterpret_cast<const uint2*>(is_v ? wv : wk);
  const __half* s_ptr = is_v ? sv : sk;
  float* y_ptr = is_v ? yv : yk;

  DFlashF8 c0 = {}, c1 = {};
  const int lr = t >> 2;
  const int lc = (t & 3) * 8;

  for (int k0 = 0; k0 < kI; k0 += BK) {
    if (m0 + lr < R) {
      const float* xr = x + (size_t)(m0 + lr) * kI + k0 + lc;
      const float4 xa = *reinterpret_cast<const float4*>(xr);
      const float4 xb = *reinterpret_cast<const float4*>(xr + 4);
      As[lr][lc + 0] = DFlashFloatToBf16(xa.x);
      As[lr][lc + 1] = DFlashFloatToBf16(xa.y);
      As[lr][lc + 2] = DFlashFloatToBf16(xa.z);
      As[lr][lc + 3] = DFlashFloatToBf16(xa.w);
      As[lr][lc + 4] = DFlashFloatToBf16(xb.x);
      As[lr][lc + 5] = DFlashFloatToBf16(xb.y);
      As[lr][lc + 6] = DFlashFloatToBf16(xb.z);
      As[lr][lc + 7] = DFlashFloatToBf16(xb.w);
    } else {
#pragma unroll
      for (int i = 0; i < 8; ++i) As[lr][lc + i] = 0;
    }

    const uint2 w2 = w_u2[(size_t)(local_n0 + lr) * kC2 + ((k0 + lc) >> 3)];
    const float sc = __half2float(s_ptr[(size_t)(local_n0 + lr) * kG + (k0 >> 6)]);
    DFlashQ8Unpack8ToBf16(w2, sc, &Bs[lr][lc]);

    __syncthreads();

    const int row_l = lane & 15;
#pragma unroll
    for (int ks = 0; ks < BK; ks += 16) {
      const DFlashBf16x16 a_frag = *reinterpret_cast<const DFlashBf16x16*>(&As[wm * 16 + row_l][ks]);
      const DFlashBf16x16 b0_frag = *reinterpret_cast<const DFlashBf16x16*>(&Bs[(wn * 2 + 0) * 16 + row_l][ks]);
      const DFlashBf16x16 b1_frag = *reinterpret_cast<const DFlashBf16x16*>(&Bs[(wn * 2 + 1) * 16 + row_l][ks]);
      c0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a_frag, b0_frag, c0);
      c1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a_frag, b1_frag, c1);
    }

    __syncthreads();
  }

  const int col0 = local_n0 + (wn * 2 + 0) * 16 + (lane & 15);
  const int col1 = local_n0 + (wn * 2 + 1) * 16 + (lane & 15);
#pragma unroll
  for (int z = 0; z < 8; ++z) {
    const int r = m0 + wm * 16 + crucible::prefill::FragmentRow(z);
    if (r >= R) continue;
    y_ptr[(size_t)r * kO_KV + col0] = c0[z];
    y_ptr[(size_t)r * kO_KV + col1] = c1[z];
  }
}

// Launch helpers selecting optimal decode GEMV (R <= 8) vs native BF16 WMMA prefill GEMM (R > 8).
template <bool kRoundOut = false>
inline void LaunchDFlashQ8Linear(const DFlashQ8Matrix& W, const float* x_fp32, int ldx,
                                 float* out, int R, hipStream_t stream = nullptr) {
  if (R <= 0) return;
  assert(W.I % kDFlashQ8TileK == 0);
  if (R > 8) {
    const dim3 grid((W.O + 63) / 64, (R + 63) / 64);
    DFlashQ8PrefillGemmKernel<kRoundOut><<<grid, 256, 0, stream>>>(W.words, W.scales, x_fp32, ldx, W.O, W.I, R, out);
    return;
  }
  if (W.O <= 512) {
    const int blocks = (W.O + 3) / 4;
    if (R <= 1) DFlashQ8GemvKernel<1, 4, kRoundOut><<<blocks, 128, 0, stream>>>(W.words, W.scales, x_fp32, ldx, W.O, W.I, R, out);
    else if (R <= 2) DFlashQ8GemvKernel<2, 4, kRoundOut><<<blocks, 128, 0, stream>>>(W.words, W.scales, x_fp32, ldx, W.O, W.I, R, out);
    else if (R <= 4) DFlashQ8GemvKernel<4, 4, kRoundOut><<<blocks, 128, 0, stream>>>(W.words, W.scales, x_fp32, ldx, W.O, W.I, R, out);
    else DFlashQ8GemvKernel<8, 4, kRoundOut><<<blocks, 128, 0, stream>>>(W.words, W.scales, x_fp32, ldx, W.O, W.I, R, out);
  } else {
    const int blocks = (W.O + 7) / 8;
    if (R <= 1) DFlashQ8GemvKernel<1, 8, kRoundOut><<<blocks, 256, 0, stream>>>(W.words, W.scales, x_fp32, ldx, W.O, W.I, R, out);
    else if (R <= 2) DFlashQ8GemvKernel<2, 8, kRoundOut><<<blocks, 256, 0, stream>>>(W.words, W.scales, x_fp32, ldx, W.O, W.I, R, out);
    else if (R <= 4) DFlashQ8GemvKernel<4, 8, kRoundOut><<<blocks, 256, 0, stream>>>(W.words, W.scales, x_fp32, ldx, W.O, W.I, R, out);
    else DFlashQ8GemvKernel<8, 8, kRoundOut><<<blocks, 256, 0, stream>>>(W.words, W.scales, x_fp32, ldx, W.O, W.I, R, out);
  }
}

inline void LaunchDFlashQ8FusedQkvR8(const DFlashQ8Matrix& Wq, const DFlashQ8Matrix& Wk, const DFlashQ8Matrix& Wv,
                                     const float* x_fp32, float* yq, float* yk, float* yv,
                                     hipStream_t stream = nullptr) {
  DFlashQ8FusedQkvR8Kernel<<<(2048 + 256 + 256) / 8, 256, 0, stream>>>(
      Wq.words, Wq.scales, Wk.words, Wk.scales, Wv.words, Wv.scales, x_fp32, yq, yk, yv);
}

inline void LaunchDFlashQ8FusedKvCtx(const DFlashQ8Matrix& Wk, const DFlashQ8Matrix& Wv,
                                     const float* x_fp32, float* yk, float* yv, int R,
                                     hipStream_t stream = nullptr) {
  if (R <= 0) return;
  if (R > 8) {
    const dim3 grid(512 / 64, (R + 63) / 64);
    DFlashQ8FusedKvPrefillGemmKernel<<<grid, 256, 0, stream>>>(
        Wk.words, Wk.scales, Wv.words, Wv.scales, x_fp32, R, yk, yv);
    return;
  }
  if (R <= 1) DFlashQ8FusedKvKernel<1><<<512 / 4, 128, 0, stream>>>(Wk.words, Wk.scales, Wv.words, Wv.scales, x_fp32, R, yk, yv);
  else if (R <= 2) DFlashQ8FusedKvKernel<2><<<512 / 4, 128, 0, stream>>>(Wk.words, Wk.scales, Wv.words, Wv.scales, x_fp32, R, yk, yv);
  else if (R <= 4) DFlashQ8FusedKvKernel<4><<<512 / 4, 128, 0, stream>>>(Wk.words, Wk.scales, Wv.words, Wv.scales, x_fp32, R, yk, yv);
  else DFlashQ8FusedKvKernel<8><<<512 / 4, 128, 0, stream>>>(Wk.words, Wk.scales, Wv.words, Wv.scales, x_fp32, R, yk, yv);
}

inline void LaunchDFlashQ8GateUpSwigluR8(const DFlashQ8Matrix& Wg, const DFlashQ8Matrix& Wu,
                                         const float* x_fp32, float* out,
                                         hipStream_t stream = nullptr) {
  DFlashQ8GateUpSwigluR8Kernel<<<(Wg.O + 7) / 8, 256, 0, stream>>>(
      Wg.words, Wg.scales, Wu.words, Wu.scales, x_fp32, Wg.O, out);
}

// ---- Hybrid Q4_64 (4.25 bpw) propose-only kernels for DFlash2 5-layer body --------------------
// Cuts per-step draft-body DRAM reads nearly in half (~230 MB -> ~122 MB) while keeping fc.weight,
// CommitContext k/v, sel_proj in Q8_64 and codebooks in BF16. Zero impact on target quality.

struct DFlashQ4Matrix {
  const uint2* words = nullptr;    // [O, I/16] uint2 (16 packed 4-bit weights per uint2)
  const __half* scales = nullptr;  // [O, I/64] __half (1 scale per 64-element group)
  int O = 0;
  int I = 0;
};

__device__ __forceinline__ uint2 DFlashLoadNT2(const uint2* p) {
  const uint64_t raw = __builtin_nontemporal_load(reinterpret_cast<const uint64_t*>(p));
  return make_uint2(static_cast<uint32_t>(raw), static_cast<uint32_t>(raw >> 32));
}

__global__ void __launch_bounds__(256) DFlashQuantizeBf16ToQ4Kernel(const uint16_t* __restrict__ w_bf16,
                                                                    int O, int I,
                                                                    uint2* __restrict__ words_out,
                                                                    __half* __restrict__ scales_out) {
  const int row = blockIdx.x;
  if (row >= O) return;
  const int G = I / kDFlashQ4GroupSize;
  const int C = I / 16;  // uint2 chunks per row (= 4 * G)
  const uint4* w_row_u4 = reinterpret_cast<const uint4*>(w_bf16 + (size_t)row * I);

  for (int g = threadIdx.x; g < G; g += 256) {
    float amax = 0.f;
    bool ok = true;
#pragma unroll
    for (int wi = 0; wi < 8; ++wi) {
      const uint4 raw = w_row_u4[g * 8 + wi];
      const uint32_t u[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
      for (int jj = 0; jj < 4; ++jj) {
        const float v0 = __uint_as_float(u[jj] << 16);
        const float v1 = __uint_as_float(u[jj] & 0xFFFF0000u);
        if (!isfinite(v0) || !isfinite(v1)) ok = false;
        amax = fmaxf(amax, fmaxf(fabsf(v0), fabsf(v1)));
      }
    }

    __half sc_h = __float2half(0.f);
    float sc = 0.f;
    if (ok && amax > 0.f) {
      sc_h = __float2half(amax / float(kDFlashQ4MaxAbs));
      sc = __half2float(sc_h);
      if (!(sc > 0.f) || !isfinite(sc)) {
        sc_h = __float2half(0.f);
        sc = 0.f;
      }
    }
    const float inv_s = (sc > 0.f) ? (1.f / sc) : 0.f;

    auto q4 = [&](float f) -> uint32_t {
      return sc > 0.f ? uint32_t(int(fminf(fmaxf(rintf(f * inv_s), -7.f), 7.f)) + 8) : 8u;
    };
#pragma unroll
    for (int ch = 0; ch < 4; ++ch) {
      uint32_t packed[2];
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        const uint4 r = w_row_u4[g * 8 + ch * 2 + half];
        const uint32_t u0 = q4(__uint_as_float(r.x << 16));
        const uint32_t u1 = q4(__uint_as_float(r.x & 0xFFFF0000u));
        const uint32_t u2 = q4(__uint_as_float(r.y << 16));
        const uint32_t u3 = q4(__uint_as_float(r.y & 0xFFFF0000u));
        const uint32_t u4 = q4(__uint_as_float(r.z << 16));
        const uint32_t u5 = q4(__uint_as_float(r.z & 0xFFFF0000u));
        const uint32_t u6 = q4(__uint_as_float(r.w << 16));
        const uint32_t u7 = q4(__uint_as_float(r.w & 0xFFFF0000u));
        packed[half] = u0 | (u2 << 4) | (u4 << 8) | (u6 << 12) |
                       (u1 << 16) | (u3 << 20) | (u5 << 24) | (u7 << 28);
      }
      words_out[(size_t)row * C + g * 4 + ch] = make_uint2(packed[0], packed[1]);
    }
    scales_out[(size_t)row * G + g] = sc_h;
  }
}

template <int NR>
__device__ __forceinline__ void DFlashQ4Accum16(const uint2 w2, float scale,
                                                const uint4 xs_lo[NR][32], const uint4 xs_hi[NR][32],
                                                int lane, float (&acc)[NR]) {
  const __half2 bias = __float2half2_rn(1032.f);
  const __half2 w0 = __hsub2(__builtin_bit_cast(__half2, (w2.x & 0x000F000Fu) | 0x64006400u), bias);
  const __half2 w1 = __hsub2(__builtin_bit_cast(__half2, ((w2.x >> 4) & 0x000F000Fu) | 0x64006400u), bias);
  const __half2 w2h = __hsub2(__builtin_bit_cast(__half2, ((w2.x >> 8) & 0x000F000Fu) | 0x64006400u), bias);
  const __half2 w3 = __hsub2(__builtin_bit_cast(__half2, ((w2.x >> 12) & 0x000F000Fu) | 0x64006400u), bias);
  const __half2 w4 = __hsub2(__builtin_bit_cast(__half2, (w2.y & 0x000F000Fu) | 0x64006400u), bias);
  const __half2 w5 = __hsub2(__builtin_bit_cast(__half2, ((w2.y >> 4) & 0x000F000Fu) | 0x64006400u), bias);
  const __half2 w6 = __hsub2(__builtin_bit_cast(__half2, ((w2.y >> 8) & 0x000F000Fu) | 0x64006400u), bias);
  const __half2 w7 = __hsub2(__builtin_bit_cast(__half2, ((w2.y >> 12) & 0x000F000Fu) | 0x64006400u), bias);

#pragma unroll
  for (int r = 0; r < NR; ++r) {
    const uint4 lo = xs_lo[r][lane];
    const uint4 hi = xs_hi[r][lane];
    float part = 0.f;
    part = crucible::Dot2(w0, __builtin_bit_cast(__half2, lo.x), part);
    part = crucible::Dot2(w1, __builtin_bit_cast(__half2, lo.y), part);
    part = crucible::Dot2(w2h, __builtin_bit_cast(__half2, lo.z), part);
    part = crucible::Dot2(w3, __builtin_bit_cast(__half2, lo.w), part);
    part = crucible::Dot2(w4, __builtin_bit_cast(__half2, hi.x), part);
    part = crucible::Dot2(w5, __builtin_bit_cast(__half2, hi.y), part);
    part = crucible::Dot2(w6, __builtin_bit_cast(__half2, hi.z), part);
    part = crucible::Dot2(w7, __builtin_bit_cast(__half2, hi.w), part);
    acc[r] = fmaf(part, scale, acc[r]);
    __builtin_amdgcn_sched_barrier(0);
  }
}

template <int NR, int kWaves, bool kRoundOut>
__global__ void __launch_bounds__(kWaves * 32) DFlashQ4GemvKernel(const uint2* __restrict__ words,
                                                                  const __half* __restrict__ scales,
                                                                  const float* __restrict__ x, int ldx,
                                                                  int O, int I, int R,
                                                                  float* __restrict__ out) {
  __shared__ uint4 xs_lo[2][NR][32];
  __shared__ uint4 xs_hi[2][NR][32];

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wave = tid >> 5;
  const int o = blockIdx.x * kWaves + wave;
  const bool valid_o = (o < O);
  const int C = I >> 4;
  const int G = I >> 6;
  const int n_tiles = I >> 9;
  const int g_lane = lane >> 2;
  const uint2* w_row = valid_o ? (words + (size_t)o * C) : nullptr;
  const __half* s_row = valid_o ? (scales + (size_t)o * G) : nullptr;

  float acc[NR];
#pragma unroll
  for (int r = 0; r < NR; ++r) acc[r] = 0.f;

  DFlashQ8StageXTile<NR, kWaves>(x, ldx, 0, R, wave, lane, xs_lo[0], xs_hi[0]);
  uint2 w_cur = valid_o ? DFlashLoadNT2(w_row + lane) : make_uint2(0u, 0u);
  float s_cur = valid_o ? __half2float(s_row[g_lane]) : 0.f;

#pragma nounroll
  for (int t = 0; t < n_tiles; ++t) {
    __syncthreads();
    const int buf = t & 1;
    uint2 w_next = make_uint2(0u, 0u);
    float s_next = 0.f;
    if (t + 1 < n_tiles) {
      const int nt = t + 1;
      DFlashQ8StageXTile<NR, kWaves>(x, ldx, nt * kDFlashQ4TileK, R, wave, lane,
                                     xs_lo[buf ^ 1], xs_hi[buf ^ 1]);
      if (valid_o) {
        w_next = DFlashLoadNT2(w_row + nt * 32 + lane);
        s_next = __half2float(s_row[nt * 8 + g_lane]);
      }
    }
    if (valid_o) DFlashQ4Accum16<NR>(w_cur, s_cur, xs_lo[buf], xs_hi[buf], lane, acc);
    w_cur = w_next;
    s_cur = s_next;
  }

  if (valid_o) {
#pragma unroll
    for (int r = 0; r < NR; ++r) {
      if (r >= R) break;
      const float v = WaveSum(acc[r]);
      if (lane == 0) out[(size_t)r * O + o] = kRoundOut ? DFlashRoundBf16(v) : v;
    }
  }
}

// Fused Hybrid Q4_64 (Q) + Q8_64 (K, V) projection for ForwardBlock (1..8 rows per chunk, uniform per-WG branch).
template <int NR>
__global__ void __launch_bounds__(256) DFlashQ4Q8FusedQkvKernel(
    const uint2* __restrict__ wq4, const __half* __restrict__ sq4,
    const uint4* __restrict__ wk8, const __half* __restrict__ sk8,
    const uint4* __restrict__ wv8, const __half* __restrict__ sv8,
    const float* __restrict__ x, int R,
    float* __restrict__ yq, float* __restrict__ yk, float* __restrict__ yv) {
  constexpr int kO_Q = 2048, kO_KV = 256;
  constexpr int kC = 2048 >> 4;
  constexpr int kG = 2048 >> 6;
  constexpr int kTiles = 2048 >> 9;
  __shared__ uint4 xs_lo[2][NR][32];
  __shared__ uint4 xs_hi[2][NR][32];

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wave = tid >> 5;
  const int g_lane = lane >> 2;
  const int g_row = blockIdx.x * 8 + wave;
  const bool is_q = (blockIdx.x < kO_Q / 8);

  float acc[NR];
#pragma unroll
  for (int r = 0; r < NR; ++r) acc[r] = 0.f;

  DFlashQ8StageXTile<NR, 8>(x, 2048, 0, R, wave, lane, xs_lo[0], xs_hi[0]);

  if (is_q) {
    const uint2* w_row = wq4 + (size_t)g_row * kC;
    const __half* s_row = sq4 + (size_t)g_row * kG;
    uint2 w_cur = DFlashLoadNT2(w_row + lane);
    float s_cur = __half2float(s_row[g_lane]);
#pragma nounroll
    for (int t = 0; t < kTiles; ++t) {
      __syncthreads();
      const int buf = t & 1;
      uint2 w_next = make_uint2(0u, 0u);
      float s_next = 0.f;
      if (t + 1 < kTiles) {
        const int nt = t + 1;
        DFlashQ8StageXTile<NR, 8>(x, 2048, nt * kDFlashQ4TileK, R, wave, lane,
                                  xs_lo[buf ^ 1], xs_hi[buf ^ 1]);
        w_next = DFlashLoadNT2(w_row + nt * 32 + lane);
        s_next = __half2float(s_row[nt * 8 + g_lane]);
      }
      DFlashQ4Accum16<NR>(w_cur, s_cur, xs_lo[buf], xs_hi[buf], lane, acc);
      w_cur = w_next;
      s_cur = s_next;
    }
#pragma unroll
    for (int r = 0; r < NR; ++r) {
      if (r >= R) break;
      const float v = WaveSum(acc[r]);
      if (lane == 0) yq[(size_t)r * kO_Q + g_row] = v;
    }
  } else {
    const bool is_v = (g_row >= kO_Q + kO_KV);
    const int local_o = is_v ? (g_row - kO_Q - kO_KV) : (g_row - kO_Q);
    const uint4* w_row = (is_v ? wv8 : wk8) + (size_t)local_o * kC;
    const __half* s_row = (is_v ? sv8 : sk8) + (size_t)local_o * kG;
    float* y_ptr = is_v ? yv : yk;
    uint4 w_cur = LoadNT(w_row + lane);
    float s_cur = __half2float(s_row[g_lane]);
#pragma nounroll
    for (int t = 0; t < kTiles; ++t) {
      __syncthreads();
      const int buf = t & 1;
      uint4 w_next = make_uint4(0u, 0u, 0u, 0u);
      float s_next = 0.f;
      if (t + 1 < kTiles) {
        const int nt = t + 1;
        DFlashQ8StageXTile<NR, 8>(x, 2048, nt * kDFlashQ8TileK, R, wave, lane,
                                  xs_lo[buf ^ 1], xs_hi[buf ^ 1]);
        w_next = LoadNT(w_row + nt * 32 + lane);
        s_next = __half2float(s_row[nt * 8 + g_lane]);
      }
      DFlashQ8Accum16<NR>(w_cur, s_cur, xs_lo[buf], xs_hi[buf], lane, acc);
      w_cur = w_next;
      s_cur = s_next;
    }
#pragma unroll
    for (int r = 0; r < NR; ++r) {
      if (r >= R) break;
      const float v = WaveSum(acc[r]);
      if (lane == 0) y_ptr[(size_t)r * kO_KV + local_o] = v;
    }
  }
}

// Fused Q4_64 Gate+Up SwiGLU (O=6144, I=2048, 1..8 rows per chunk, 16 KB double-buffered LDS, SCRATCH=0).
template <int NR>
__global__ void __launch_bounds__(256) DFlashQ4GateUpSwigluKernel(
    const uint2* __restrict__ wg, const __half* __restrict__ sg,
    const uint2* __restrict__ wu, const __half* __restrict__ su,
    const float* __restrict__ x, int O, int R, float* __restrict__ out) {
  constexpr int kC = 2048 >> 4;
  constexpr int kG = 2048 >> 6;
  constexpr int kTiles = 2048 >> 9;
  __shared__ uint4 xs_lo[2][NR][32];
  __shared__ uint4 xs_hi[2][NR][32];

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wave = tid >> 5;
  const int g_lane = lane >> 2;
  const int o = blockIdx.x * 8 + wave;
  const bool valid_o = (o < O);
  const uint2* wg_row = valid_o ? (wg + (size_t)o * kC) : nullptr;
  const uint2* wu_row = valid_o ? (wu + (size_t)o * kC) : nullptr;
  const __half* sg_row = valid_o ? (sg + (size_t)o * kG) : nullptr;
  const __half* su_row = valid_o ? (su + (size_t)o * kG) : nullptr;

  float acc_g[NR];
  float acc_u[NR];
#pragma unroll
  for (int r = 0; r < NR; ++r) acc_g[r] = 0.f, acc_u[r] = 0.f;

  DFlashQ8StageXTile<NR, 8>(x, 2048, 0, R, wave, lane, xs_lo[0], xs_hi[0]);
  uint2 wg_cur = valid_o ? DFlashLoadNT2(wg_row + lane) : make_uint2(0u, 0u);
  uint2 wu_cur = valid_o ? DFlashLoadNT2(wu_row + lane) : make_uint2(0u, 0u);
  float sg_cur = valid_o ? __half2float(sg_row[g_lane]) : 0.f;
  float su_cur = valid_o ? __half2float(su_row[g_lane]) : 0.f;

#pragma nounroll
  for (int t = 0; t < kTiles; ++t) {
    __syncthreads();
    const int buf = t & 1;
    uint2 wg_next = make_uint2(0u, 0u), wu_next = make_uint2(0u, 0u);
    float sg_next = 0.f, su_next = 0.f;
    if (t + 1 < kTiles) {
      const int nt = t + 1;
      DFlashQ8StageXTile<NR, 8>(x, 2048, nt * kDFlashQ4TileK, R, wave, lane,
                                xs_lo[buf ^ 1], xs_hi[buf ^ 1]);
      if (valid_o) {
        wg_next = DFlashLoadNT2(wg_row + nt * 32 + lane);
        wu_next = DFlashLoadNT2(wu_row + nt * 32 + lane);
        sg_next = __half2float(sg_row[nt * 8 + g_lane]);
        su_next = __half2float(su_row[nt * 8 + g_lane]);
      }
    }
    if (valid_o) {
      DFlashQ4Accum16<NR>(wg_cur, sg_cur, xs_lo[buf], xs_hi[buf], lane, acc_g);
      DFlashQ4Accum16<NR>(wu_cur, su_cur, xs_lo[buf], xs_hi[buf], lane, acc_u);
    }
    wg_cur = wg_next; wu_cur = wu_next;
    sg_cur = sg_next; su_cur = su_next;
  }

  if (valid_o) {
#pragma unroll
    for (int r = 0; r < NR; ++r) {
      if (r >= R) break;
      const float gv = WaveSum(acc_g[r]);
      const float uv = WaveSum(acc_u[r]);
      if (lane == 0) {
        const float silu = gv / (1.f + __expf(-gv));
        out[(size_t)r * O + o] = silu * uv;
      }
    }
  }
}

template <bool kRoundOut = false>
inline void LaunchDFlashQ4Linear(const DFlashQ4Matrix& W, const float* x_fp32, int ldx,
                                 float* out, int R, hipStream_t stream = nullptr) {
  if (R <= 0) return;
  assert(W.I % kDFlashQ4TileK == 0);
  for (int r0 = 0; r0 < R; r0 += 8) {
    const int n = std::min(8, R - r0);
    const float* xc = x_fp32 + (size_t)r0 * ldx;
    float* yc = out + (size_t)r0 * W.O;
    if (W.O <= 512) {
      const int blocks = (W.O + 3) / 4;
      if (n <= 4) DFlashQ4GemvKernel<4, 4, kRoundOut><<<blocks, 128, 0, stream>>>(W.words, W.scales, xc, ldx, W.O, W.I, n, yc);
      else DFlashQ4GemvKernel<8, 4, kRoundOut><<<blocks, 128, 0, stream>>>(W.words, W.scales, xc, ldx, W.O, W.I, n, yc);
    } else {
      const int blocks = (W.O + 7) / 8;
      if (n <= 4) DFlashQ4GemvKernel<4, 8, kRoundOut><<<blocks, 256, 0, stream>>>(W.words, W.scales, xc, ldx, W.O, W.I, n, yc);
      else DFlashQ4GemvKernel<8, 8, kRoundOut><<<blocks, 256, 0, stream>>>(W.words, W.scales, xc, ldx, W.O, W.I, n, yc);
    }
  }
}

inline void LaunchDFlashQ4Q8FusedQkv(const DFlashQ4Matrix& Wq, const DFlashQ8Matrix& Wk, const DFlashQ8Matrix& Wv,
                                     const float* x_fp32, int R, float* yq, float* yk, float* yv,
                                     hipStream_t stream = nullptr) {
  for (int r0 = 0; r0 < R; r0 += 8) {
    const int n = std::min(8, R - r0);
    const float* xc = x_fp32 + (size_t)r0 * 2048;
    float* yqc = yq + (size_t)r0 * 2048;
    float* ykc = yk + (size_t)r0 * 256;
    float* yvc = yv + (size_t)r0 * 256;
    if (n <= 4)
      DFlashQ4Q8FusedQkvKernel<4><<<(2048 + 256 + 256) / 8, 256, 0, stream>>>(
          Wq.words, Wq.scales, Wk.words, Wk.scales, Wv.words, Wv.scales, xc, n, yqc, ykc, yvc);
    else
      DFlashQ4Q8FusedQkvKernel<8><<<(2048 + 256 + 256) / 8, 256, 0, stream>>>(
          Wq.words, Wq.scales, Wk.words, Wk.scales, Wv.words, Wv.scales, xc, n, yqc, ykc, yvc);
  }
}

inline void LaunchDFlashQ4GateUpSwiglu(const DFlashQ4Matrix& Wg, const DFlashQ4Matrix& Wu,
                                       const float* x_fp32, int R, float* out,
                                       hipStream_t stream = nullptr) {
  for (int r0 = 0; r0 < R; r0 += 8) {
    const int n = std::min(8, R - r0);
    const float* xc = x_fp32 + (size_t)r0 * 2048;
    float* yc = out + (size_t)r0 * Wg.O;
    if (n <= 4)
      DFlashQ4GateUpSwigluKernel<4><<<(Wg.O + 7) / 8, 256, 0, stream>>>(
          Wg.words, Wg.scales, Wu.words, Wu.scales, xc, Wg.O, n, yc);
    else
      DFlashQ4GateUpSwigluKernel<8><<<(Wg.O + 7) / 8, 256, 0, stream>>>(
          Wg.words, Wg.scales, Wu.words, Wu.scales, xc, Wg.O, n, yc);
  }
}

#endif  // __HIPCC__

}  // namespace crucible::qwen4
