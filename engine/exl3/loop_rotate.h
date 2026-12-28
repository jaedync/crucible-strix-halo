// EXL3 Hadamard + input-scale pre-rotation for LoRA A matrices that read EXL3 xh activations.
// Lives in engine/exl3/ to preserve the EXL3 format seam.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

namespace crucible {

inline float Exl3F16BitsToF32(uint16_t bits) {
  const uint32_t sign = uint32_t(bits >> 15) << 31;
  uint32_t exp = (bits >> 10) & 0x1Fu;
  uint32_t mant = bits & 0x3FFu;
  uint32_t out = 0;
  if (exp == 0) {
    if (mant != 0) {
      exp = 1;
      while ((mant & 0x400u) == 0) { mant <<= 1; --exp; }
      mant &= 0x3FFu;
      out = sign | ((exp + 112u) << 23) | (mant << 13);
    } else {
      out = sign;
    }
  } else if (exp == 31u) {
    out = sign | 0x7F800000u | (mant << 13);
  } else {
    out = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  float f = 0.f;
  std::memcpy(&f, &out, sizeof(f));
  return f;
}

namespace loop_rotate_detail {

inline size_t CheckedRotateElements(const std::vector<float>& lora_a, int rank, int in_dim) {
  if (rank < 0)
    throw std::invalid_argument("loop adapter: EXL3 LoRA A rotation requires rank >= 0");
  if (in_dim <= 0 || (in_dim % 128) != 0)
    throw std::invalid_argument("loop adapter: EXL3 LoRA A rotation requires in_dim multiple of 128");
  const size_t u_rank = static_cast<size_t>(rank);
  const size_t u_in_dim = static_cast<size_t>(in_dim);
  if (u_rank > std::numeric_limits<size_t>::max() / u_in_dim)
    throw std::invalid_argument("loop adapter: EXL3 LoRA A rotation size overflow");
  const size_t total = u_rank * u_in_dim;
  if (lora_a.size() != total)
    throw std::invalid_argument("loop adapter: EXL3 LoRA A size does not match rank * in_dim");
  return total;
}

}  // namespace loop_rotate_detail

// Pre-rotate lora_a [rank, in_dim] so dot(a_rot, xh) == dot(lora_a, x) where
// xh = (Wht128 / sqrt(128)) * diag(suh) * x. Keeps GDN and QSA output kernels untouched.
inline std::vector<float> RotateLoraAForExl3Xh(const std::vector<float>& lora_a, int rank, int in_dim,
                                               const float* suh) {
  const size_t total = loop_rotate_detail::CheckedRotateElements(lora_a, rank, in_dim);
  if (total == 0) return {};
  if (!suh)
    throw std::invalid_argument("loop adapter: EXL3 LoRA A rotation requires non-null suh");
  constexpr float kNorm = 0.08838834764831845f;  // 1 / sqrt(128)
  std::vector<float> out(total);
  for (int r = 0; r < rank; ++r) {
    const float* src = lora_a.data() + (size_t)r * (size_t)in_dim;
    float* dst = out.data() + (size_t)r * (size_t)in_dim;
    for (int b0 = 0; b0 < in_dim; b0 += 128) {
      float buf[128];
      for (int i = 0; i < 128; ++i) {
        const float s = suh[b0 + i];
        if (s == 0.f || !std::isfinite(s))
          throw std::invalid_argument("loop adapter: invalid suh entry for EXL3 LoRA rotation");
        buf[i] = src[b0 + i] / s;
      }
      for (int stride = 1; stride < 128; stride <<= 1) {
        for (int base = 0; base < 128; base += stride * 2) {
          for (int i = 0; i < stride; ++i) {
            const float a = buf[base + i];
            const float b = buf[base + i + stride];
            buf[base + i] = a + b;
            buf[base + i + stride] = a - b;
          }
        }
      }
      for (int i = 0; i < 128; ++i) dst[b0 + i] = buf[i] * kNorm;
    }
  }
  return out;
}

inline std::vector<float> RotateLoraAForExl3F16Scale(const std::vector<float>& lora_a, int rank, int in_dim,
                                                     const uint16_t* suh_f16) {
  const size_t total = loop_rotate_detail::CheckedRotateElements(lora_a, rank, in_dim);
  if (total == 0) return {};
  if (!suh_f16)
    throw std::invalid_argument("loop adapter: EXL3 LoRA A rotation requires non-null suh_f16");
  std::vector<float> suh_f(static_cast<size_t>(in_dim));
  for (int k = 0; k < in_dim; ++k) suh_f[static_cast<size_t>(k)] = Exl3F16BitsToF32(suh_f16[k]);
  return RotateLoraAForExl3Xh(lora_a, rank, in_dim, suh_f.data());
}

}  // namespace crucible
