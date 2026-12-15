// Finite FP16 test inputs only. This reference models gfx1151 arithmetic,
// not the serial FP32 dot product used by the portable model.
#pragma once
#include "../../engine/exl3/host_exl3.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace crucible::deepseekv41::test_util {

// Alignment and signed-zero behavior: https://github.com/ROCm/rocm-systems/issues/12056
// Each half product is exact in float. The hardware truncates all three
// magnitudes on one binary grid. A sign opposite to acc costs one more
// grid unit even for zero. Double can hold the entire aligned sum exactly.
inline float Gfx11Dot2(float acc, float x0, float w0, float x1, float w1) {
  const float p = x0 * w0, q = x1 * w1;
  if (p == 0 && q == 0 && acc == 0) return 0;
  auto product_exp = [](float x, float w) {
    if (x == 0 || w == 0) return -128;
    return std::max(-14, std::ilogb(x)) + std::max(-14, std::ilogb(w));
  };
  const int grid = std::max({product_exp(x0, w0) - 24, product_exp(x1, w1) - 24,
                             acc == 0 ? -128 : std::ilogb(acc) - 26});
  const double scale = std::ldexp(1.0, -grid);
  const auto units = [&](float v) {
    const double magnitude = std::trunc(std::fabs(v) * scale);
    return std::signbit(v) == std::signbit(acc) ? magnitude : -magnitude - 1;
  };
  const double total = units(acc) + units(p) + units(q);
  if (total == 0) return 0;
  return static_cast<float>((std::signbit(acc) ? -total : total) / scale);
}

// Read the bit ring independently of the GPU's lane windows. Each column
// stores consecutive input pairs so both dot orders use the same matrix.
inline std::vector<float> DecodeColumns(const uint32_t* tiles, int n, int k) {
  std::vector<float> w(n * n);
  const int words = crucible::TileDwords(k);
  const int width = crucible::IsHalfK(k) ? k / 10 : k;
  for (int j = 0; j < n; ++j) {
    for (int i = 0; i < n; ++i) {
      const auto* tile = tiles + ((j / 16) * (n / 16) + i / 16) * words;
      const int lane = (j % 8) * 4 + (i % 8) / 2;
      const int count = 8 * lane + (j & 8 ? 4 : 0) + (i & 8 ? 2 : 0) + (i & 1) + 1;
      const int end = count * width + (crucible::IsHalfK(k) ? count / 2 : 0);
      uint32_t state = 0;
      for (int b = end - 16; b < end; ++b) {
        const int bit = (b + words * 32) % (words * 32);
        state = 2 * state + ((tile[bit / 32] >> (31 - bit % 32)) & 1u);
      }
      w[j * n + i] = exl3_host::DecodeMul1State(state);
    }
  }
  return w;
}

inline constexpr float kGfx11Norm = 0.08838834764831844f;

inline float Gfx11NormToHalf(float v) {
  // V_FMA_MIXLO/HI_F16 rounds the product directly to half. An intermediate
  // float can round onto the wrong side of a half-precision midpoint.
  return static_cast<float>(static_cast<_Float16>(static_cast<double>(v) * kGfx11Norm));
}

inline void Gfx11Wht(float* dst, int n) {
  for (int step = 1; step < 128; step *= 2) {
    for (int base = 0; base < n; base += 2 * step) {
      for (int j = base; j < base + step; ++j) {
        const float a = dst[j], b = dst[j + step];
        dst[j] = a + b;
        dst[j + step] = a - b;
      }
    }
  }
}

// Only the square synthetic projections use this helper. WMMA folds pairs
// in input order. GEMV accumulates four lanes before the two xor shuffles.
inline void Gfx11Projection(const std::vector<float>& w, const uint16_t* in, const uint16_t* out,
                            const float* src, float* dst, int n, bool wmma) {
  using namespace crucible::exl3_host;
  std::vector<float> x(n);
  for (int i = 0; i < n; ++i) x[i] = RoundF32ToHalf(RoundF32ToHalf(src[i]) * HalfBitsToF32(in[i]));
  Gfx11Wht(x.data(), n);
  for (auto& v : x) v = Gfx11NormToHalf(v);
  for (int j = 0; j < n; ++j) {
    float acc[4] = {};
    for (int i = 0; i < n; i += 2) {
      float& a = acc[wmma ? 0 : (i / 2) % 4];
      a = Gfx11Dot2(a, x[i], w[j * n + i], x[i + 1], w[j * n + i + 1]);
    }
    dst[j] = (acc[0] + acc[1]) + (acc[2] + acc[3]);
  }
  // The device multiplies norm and scale before the final FP32 multiply.
  // Keep the same rounding point even for non-power-of-two output scales.
  Gfx11Wht(dst, n);
  for (int j = 0; j < n; ++j) dst[j] *= kGfx11Norm * HalfBitsToF32(out[j]);
}

}  // namespace crucible::deepseekv41::test_util
