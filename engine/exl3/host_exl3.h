// Pure-host EXL3 mul1 trellis repack, exact codebook decode, 128-point Hadamard transform, and matvec
// supporting integer K=1..8 and half-integer K=1.5 (15), K=2.5 (25), K=3.5 (35).
// Lives in engine/exl3/ (format owner) with zero HIP dependency.
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "front_order.h"
#include "kernels/codebook.h"
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunknown-pragmas"
#endif
#include "kernels/lane_window.h"
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif

namespace crucible::exl3_host {

inline bool IsSupportedHostExl3K(int k) noexcept {
  return (k >= 1 && k <= 8) || k == 15 || k == 25 || k == 35;
}

inline int WidthCodeFromTrellisWords(int64_t words_u16) noexcept {
  if (words_u16 == 24) return 15;
  if (words_u16 == 40) return 25;
  if (words_u16 == 56) return 35;
  if (words_u16 >= 16 && words_u16 <= 128 && (words_u16 % 16) == 0) {
    return static_cast<int>(words_u16 / 16);
  }
  return 0;
}

inline float HalfBitsToF32(uint16_t h) noexcept {
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  const uint32_t exp = (h >> 10) & 0x1Fu;
  const uint32_t frac = h & 0x03FFu;
  uint32_t bits = 0;
  if (exp == 0) {
    if (frac == 0) {
      bits = sign;
    } else {
      int e = -14;
      uint32_t m = frac;
      while ((m & 0x0400u) == 0) {
        m <<= 1;
        --e;
      }
      m &= 0x03FFu;
      bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
    }
  } else if (exp == 31) {
    bits = sign | 0x7F800000u | (frac << 13);
  } else {
    bits = sign | ((exp + 112u) << 23) | (frac << 13);
  }
  float out = 0.0f;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
}

inline uint16_t F32ToHalfBits(float x) noexcept {
  uint32_t bits = 0;
  std::memcpy(&bits, &x, sizeof(bits));
  const uint32_t sign = (bits >> 16) & 0x8000u;
  const int exp = static_cast<int>((bits >> 23) & 0xFFu) - 127;
  const uint32_t frac = bits & 0x007FFFFFu;
  if (exp == 128) {
    return static_cast<uint16_t>(sign | 0x7C00u | (frac ? (0x0200u | (frac >> 13)) : 0u));
  }
  if (exp > 15) return static_cast<uint16_t>(sign | 0x7C00u);
  if (exp < -25) return static_cast<uint16_t>(sign);
  if (exp == -25) return static_cast<uint16_t>(sign | (frac != 0u ? 1u : 0u));
  if (exp < -14) {
    const uint32_t full = 0x00800000u | frac;
    const int shift = -14 - exp + 13;
    const uint32_t half_lsb = 1u << (shift - 1);
    const uint32_t rem = full & ((1u << shift) - 1u);
    uint32_t m = full >> shift;
    if (rem > half_lsb || (rem == half_lsb && (m & 1u))) ++m;
    return static_cast<uint16_t>(sign | m);
  }
  const uint32_t rem = frac & 0x1FFFu;
  uint32_t m = frac >> 13;
  uint32_t e = static_cast<uint32_t>(exp + 15);
  if (rem > 0x1000u || (rem == 0x1000u && (m & 1u))) {
    ++m;
    if (m == 0x0400u) {
      m = 0;
      ++e;
      if (e >= 31u) return static_cast<uint16_t>(sign | 0x7C00u);
    }
  }
  return static_cast<uint16_t>(sign | (e << 10) | m);
}

inline float Bf16BitsToF32(uint16_t b) noexcept {
  const uint32_t bits = static_cast<uint32_t>(b) << 16;
  float out = 0.0f;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
}

inline uint16_t F32ToBf16Bits(float x) noexcept {
  uint32_t bits = 0;
  std::memcpy(&bits, &x, sizeof(bits));
  if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
    return static_cast<uint16_t>((bits >> 16) | 0x0040u);
  }
  const uint32_t rounding_bias = 0x00007FFFu + ((bits >> 16) & 1u);
  return static_cast<uint16_t>((bits + rounding_bias) >> 16);
}

inline float RoundF32ToHalf(float x) noexcept { return HalfBitsToF32(F32ToHalfBits(x)); }

// Exact EXL3 mul1 codebook formula matching engine/exl3/kernels/exl3_gemv.h (Mul1Product + Mul1Pair).
inline float DecodeMul1State(uint32_t state16) noexcept {
  const uint32_t p = (state16 & 0xFFFFu) * crucible::kMul1;
  const uint32_t bsum = (p & 0xFFu) + ((p >> 8) & 0xFFu) + ((p >> 16) & 0xFFu) + ((p >> 24) & 0xFFu);
  const float base = HalfBitsToF32(static_cast<uint16_t>(0x6400u + bsum));
  const float inv = HalfBitsToF32(0x1EEEu);
  const float bias = HalfBitsToF32(0xC931u);
  // Mul1Pair stores the fused result in a half2 before the FP32 dot product.
  return RoundF32ToHalf(std::fma(base, inv, bias));
}

// Orthonormal 128-point Walsh-Hadamard transform (matching Wht128 * kHadNorm).
inline void HostWht128Norm(float* x) noexcept {
  for (int len = 1; len < 128; len <<= 1) {
    for (int i = 0; i < 128; i += (len << 1)) {
      for (int j = 0; j < len; ++j) {
        const float u = x[i + j];
        const float v = x[i + j + len];
        x[i + j] = u + v;
        x[i + j + len] = u - v;
      }
    }
  }
  constexpr float kNorm = 0.08838834764831844f;  // 1 / sqrt(128)
  for (int i = 0; i < 128; ++i) x[i] *= kNorm;
}

// Repacks row-major safetensors trellis [A=I/16, B=O/16, words_u16] I16 into Crucible
// column-block-major order [B, A, TileDwords(k)] U32.
inline void RepackTrellisToCrucible(const uint8_t* src_bytes, int in_dim, int out_dim, int k, uint32_t* dst_tiles) {
  if (!src_bytes || !dst_tiles) {
    throw std::invalid_argument("exl3_host: null pointer in RepackTrellisToCrucible");
  }
  if (in_dim <= 0 || out_dim <= 0 || (in_dim % 128) != 0 || (out_dim % 128) != 0 || !IsSupportedHostExl3K(k)) {
    throw std::invalid_argument("exl3_host: invalid EXL3 dims or K for tile repack");
  }
  const int a_blocks = in_dim / 16;
  const int b_blocks = out_dim / 16;
  const size_t t_dwords = static_cast<size_t>(crucible::TileDwords(k));
  const size_t t_bytes = t_dwords * sizeof(uint32_t);
  for (int a = 0; a < a_blocks; ++a) {
    const uint8_t* src_row = src_bytes + static_cast<size_t>(a) * static_cast<size_t>(b_blocks) * t_bytes;
    for (int b = 0; b < b_blocks; ++b) {
      const size_t dst_tile = static_cast<size_t>(b) * static_cast<size_t>(a_blocks) + static_cast<size_t>(a);
      std::memcpy(dst_tiles + dst_tile * t_dwords, src_row + static_cast<size_t>(b) * t_bytes, t_bytes);
    }
  }
}

// Copy directly from safetensors. An intermediate engine-order matrix doubles the staging memory.
inline void RepackTrellisToFront(const uint8_t* src, int inputs, int outputs, int k, int splits, uint32_t* dst) {
  const int A = inputs / 16, B = outputs / 16;
  if (!src || !dst || inputs <= 0 || outputs <= 0 || inputs % 128 || outputs % 128 ||
      !FrontFitsShape(A, B, splits) || (A / splits) % 8 || !IsSupportedHostExl3K(k))
    throw std::invalid_argument("invalid EXL3 FrontTile geometry");
  const size_t words = TileDwords(k);
  for (int a = 0; a < A; ++a) {
    for (int b = 0; b < B; ++b) {
      const size_t offset = (size_t(a) * B + b) * words * sizeof(uint32_t);
      std::memcpy(dst + FrontTile(b, a, A, B, splits) * words, src + offset, words * sizeof(uint32_t));
    }
  }
}

// Exact host EXL3 mul1 linear forward y[O] = (H_O(W_hat^T H_I(round_h(round_h(x) * suh)))) * svh + bias
// matching engine/exl3/exl3.h for K in {1, 15, 2, 25, 3, 35, 4, 5, 6, 7, 8}.
inline void HostMul1MatVec(const uint32_t* crucible_tiles, const uint16_t* suh_f16, const uint16_t* svh_f16,
                           const float* bias, const float* x_in, int in_dim, int out_dim, int k, float* y_out,
                           bool match_device_f16_rounding = true) {
  if (!crucible_tiles || !suh_f16 || !svh_f16 || !x_in || !y_out) {
    throw std::invalid_argument("exl3_host: null pointer in HostMul1MatVec");
  }
  if (in_dim <= 0 || out_dim <= 0 || (in_dim % 128) != 0 || (out_dim % 128) != 0 || !IsSupportedHostExl3K(k)) {
    throw std::invalid_argument("exl3_host: invalid EXL3 dims or K in HostMul1MatVec");
  }
  std::vector<float> xh(static_cast<size_t>(in_dim));
  for (int blk = 0; blk < in_dim; blk += 128) {
    for (int i = 0; i < 128; ++i) {
      const float su = HalfBitsToF32(suh_f16[blk + i]);
      xh[static_cast<size_t>(blk + i)] =
          match_device_f16_rounding ? RoundF32ToHalf(RoundF32ToHalf(x_in[blk + i]) * su) : (x_in[blk + i] * su);
    }
    HostWht128Norm(xh.data() + blk);
    if (match_device_f16_rounding) {
      for (int i = 0; i < 128; ++i) xh[static_cast<size_t>(blk + i)] = RoundF32ToHalf(xh[static_cast<size_t>(blk + i)]);
    }
  }

  const int A = in_dim / 16;
  const int B = out_dim / 16;
  const int T = crucible::TileDwords(k);
  std::vector<float> partial(static_cast<size_t>(out_dim), 0.0f);

  auto run_k = [&]<int KCode>() {
    for (int b = 0; b < B; ++b) {
      float col_acc[16] = {};
      for (int a = 0; a < A; ++a) {
        const uint32_t* tile = crucible_tiles + (static_cast<size_t>(b) * A + a) * static_cast<size_t>(T);
        for (int lane = 0; lane < 32; ++lane) {
          const crucible::LaneWindow<KCode> win(lane);
          const uint32_t w0 = tile[win.d0];
          const uint32_t w1 = tile[(win.d0 + 1) % T];
          const uint32_t w2 = tile[(win.d0 + 2) % T];
          uint32_t st[8];
          crucible::LaneStates<KCode>(w0, w1, w2, win.shift, st);
          const int r0 = 2 * (lane & 3);
          const int c0 = lane >> 2;
          const int rows[4] = {r0, r0 + 1, r0 + 8, r0 + 9};
          for (int e = 0; e < 4; ++e) {
            const float xv = xh[static_cast<size_t>(a * 16 + rows[e])];
            col_acc[c0] += DecodeMul1State(st[e]) * xv;
            col_acc[c0 + 8] += DecodeMul1State(st[e + 4]) * xv;
          }
        }
      }
      for (int c = 0; c < 16; ++c) partial[static_cast<size_t>(b * 16 + c)] = col_acc[c];
    }
  };

  switch (k) {
    case 1: run_k.template operator()<1>(); break;
    case 15: run_k.template operator()<15>(); break;
    case 2: run_k.template operator()<2>(); break;
    case 25: run_k.template operator()<25>(); break;
    case 3: run_k.template operator()<3>(); break;
    case 35: run_k.template operator()<35>(); break;
    case 4: run_k.template operator()<4>(); break;
    case 5: run_k.template operator()<5>(); break;
    case 6: run_k.template operator()<6>(); break;
    case 7: run_k.template operator()<7>(); break;
    case 8: run_k.template operator()<8>(); break;
    default: throw std::invalid_argument("exl3_host: unsupported EXL3 K");
  }

  for (int blk = 0; blk < out_dim; blk += 128) {
    float buf[128];
    std::memcpy(buf, partial.data() + blk, 128 * sizeof(float));
    HostWht128Norm(buf);
    for (int i = 0; i < 128; ++i) {
      float v = buf[i] * HalfBitsToF32(svh_f16[blk + i]);
      if (bias) v += bias[blk + i];
      y_out[blk + i] = v;
    }
  }
}

}  // namespace crucible::exl3_host
