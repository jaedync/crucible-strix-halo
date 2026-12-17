// NemoChonk projections. Rows are contiguous. Input activations round to
// BF16 first. Dots return FP32; the caller owns any output rounding.
#pragma once

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace crucible::nemochonk {

// Use device addresses, including the pointer tables. Launch on the default
// stream without allocating storage. An empty batch is a no-op.
// x[m,k], w[n,k] BF16, y[m,n]. With scales[n,k/32] (positive normal powers
// of two), quantize both operands to MXFP8. Otherwise use plain BF16.
void gpu_linear(float* y, const float* x, const uint16_t* w, const float* scales,
                int m, int n, int k);

// Tables have 512 entries. ids[count] selects the entries to use. Each
// expert has E2M1 w[n,k/2] and UE8M0 scales[n,k/32]. Both projections use
// dynamic MXFP8 activations. x[broadcast ? 1 : count,k], y[count,n].
void gpu_experts(float* y, const float* x, const uint8_t* const* w,
                 const uint8_t* const* scales, const int* ids, int count,
                 int n, int k, bool broadcast);

namespace linear_detail {

inline void check_shape(int rows, int n, int k, bool mx) {
  if (rows < 0 || n <= 0 || k <= 0 || (mx && k % 32 != 0))
    throw std::invalid_argument("Invalid NemoChonk projection dimensions");
}

inline float bf16_value(uint16_t raw) { return std::bit_cast<float>(uint32_t(raw) << 16); }

inline float round_bf16(float x) {
  const uint32_t bits = std::bit_cast<uint32_t>(x);
  if ((bits & 0x7fffffff) > 0x7f800000) return std::numeric_limits<float>::quiet_NaN();
  return bf16_value((bits + 0x7fff + ((bits >> 16) & 1)) >> 16);
}

// E4M3FN has finite codes through 0x7e (448). The only reserved magnitude
// is 0x7f. Clamp before rounding to nearest, with even ties.
inline uint8_t pack_e4m3(float x) {
  const uint32_t bits = std::bit_cast<uint32_t>(x);
  const uint32_t a = bits & 0x7fffffff;
  const unsigned sign = (bits >> 24) & 128;
  if (a > 0x7f800000) return sign | 127;
  if (a >= std::bit_cast<uint32_t>(448.f)) return sign | 126;
  if (a < std::bit_cast<uint32_t>(0x1p-6f)) {
    // One FP32 ulp at 2^14 equals the FP8 subnormal step, 2^-9.
    return sign | (std::bit_cast<uint32_t>(std::abs(x) + 0x1p14f) & 15);
  }
  const auto rounded = (a + 0x7ffff + ((a >> 20) & 1)) >> 20;
  return sign | (rounded - ((127 - 7) << 3));
}

inline float unpack_e4m3(uint8_t code) {
  const unsigned a = code & 127;
  if (a == 127) return std::numeric_limits<float>::quiet_NaN();
  const float value = a < 8 ? a * 0x1p-9f : std::bit_cast<float>((a + (120u << 3)) << 20);
  return code & 128 ? -value : value;
}

inline float ue8m0(uint8_t e) {
  if (e == 255) return std::numeric_limits<float>::quiet_NaN();
  return e == 0 ? 0x1p-127f : std::bit_cast<float>(uint32_t(e) << 23);
}

inline float as_mxfp8(float x, float scale) {
  return unpack_e4m3(pack_e4m3(x / scale)) * scale;
}

inline void activation(float* a, const float* x, int width, bool mx) {
  float peak = 0;
  for (int i = 0; i < width; ++i) {
    a[i] = round_bf16(x[i]);
    peak = std::max(peak, std::abs(a[i]));
  }
  if (!mx || peak == 0) return;
  // Smallest UE8M0 scale for which the largest element fits in FP8.
  const auto exponent = std::clamp(std::ceil(std::log2(double(peak) / 448.0)), -127., 127.);
  const float scale = ue8m0(static_cast<uint8_t>(exponent + 127));
  for (int i = 0; i < width; ++i) a[i] = as_mxfp8(a[i], scale);
}

// Independent scalar reference. Reuse each 32-value activation block for
// up to 16 outputs. Accumulate in double to isolate quantization errors
// from the device's split-K FP32 reduction. No allocation depends on K.
template <class Weight>
inline void project(float* y, const float* x, int n, int k, bool mx, Weight weight) {
  for (size_t col = 0; col < size_t(n); col += 16) {
    const int cols = std::min<size_t>(16, n - col);
    double sums[16]{};
    for (size_t begin = 0; begin < size_t(k); begin += 32) {
      const int width = std::min<size_t>(32, k - begin);
      float a[32];
      activation(a, x + begin, width, mx);
      for (int j = 0; j < cols; ++j) {
        const size_t base = (col + j) * k + begin;
        for (int i = 0; i < width; ++i) sums[j] += double(a[i]) * weight(base + i);
      }
    }
    for (int j = 0; j < cols; ++j) y[col + j] = static_cast<float>(sums[j]);
  }
}

}  // namespace linear_detail

inline void cpu_linear(float* y, const float* x, const uint16_t* w, const float* scales,
                       int m, int n, int k) {
  linear_detail::check_shape(m, n, k, scales != nullptr);
  for (size_t r = 0; r < size_t(m); ++r) {
    linear_detail::project(y + r * n, x + r * k, n, k, scales != nullptr, [=](size_t i) {
      const float v = linear_detail::bf16_value(w[i]);
      return scales ? linear_detail::as_mxfp8(v, scales[i / 32]) : v;
    });
  }
}

inline void cpu_experts(float* y, const float* x, const uint8_t* const* w,
                        const uint8_t* const* scales, const int* ids, int count,
                        int n, int k, bool broadcast) {
  linear_detail::check_shape(count, n, k, true);
  for (size_t r = 0; r < size_t(count); ++r) {
    const int e = ids[r];
    if (e < 0 || e >= 512) throw std::out_of_range("Invalid NemoChonk expert ID");
    const auto* packed = w[e];
    const auto* scale = scales[e];
    linear_detail::project(y + r * n, broadcast ? x : x + r * k, n, k, true, [=](size_t i) {
      constexpr float values[]{0, 0.5f, 1, 1.5f, 2, 3, 4, 6};
      const unsigned code = (packed[i / 2] >> (4 * (i % 2))) & 15;
      const float v = values[code & 7] * linear_detail::ue8m0(scale[i / 32]);
      return code & 8 ? -v : v;
    });
  }
}

}  // namespace crucible::nemochonk
