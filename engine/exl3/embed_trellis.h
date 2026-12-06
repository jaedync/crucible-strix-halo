// Host codec for ExLlamaV3 trellis-quantized token embeddings (embed_tokens.trellis + embed_tokens.signs).
// Format (exllamav3/modules/quant/exl3_lib/ngram_codec.py):
//   - Row is split into groups = ceil(hidden / 256) rings of 256 elements stored back to back.
//   - Each ring is (1 + 16 * K) little-endian uint16 words (stored as I16):
//     word 0 is an fp16 scale; remaining 16*K words hold 256 K-bit symbols LSB-first.
//   - Position i's 16-bit trellis state stacks symbols i, i-1, ... (mod 256) from bit 0 up.
//   - Decoded group = signs[g] * orthonormal_fwht256(mul1(state) * scale).
// Rounding note: ExLlamaV3's runtime keeps decoded embeddings in fp16 (.half()), while Crucible
// rounds float32 directly to nearest-even BF16 to match Model::embed's BF16 contract (about 6.1%
// of values differ from bf16(fp16(x))). Runtime comparisons against ExLlamaV3 must allow 1 BF16
// ulp, or an absolute 6e-8 for values below the fp16 normal range (abs value < 6.1e-5, up to 7
// BF16 ulps, absolute error under 1e-8).
#pragma once
#include <array>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace crucible {

inline constexpr int kEmbedGroupDim = 256;
inline constexpr uint32_t kEmbedMul1 = 0x83DCD12Du;

constexpr int EmbedTrellisGroups(int hidden) {
  if (hidden <= 0 || hidden > INT_MAX - kEmbedGroupDim) return 0;
  return (hidden + kEmbedGroupDim - 1) / kEmbedGroupDim;
}

constexpr int64_t EmbedTrellisRowWords(int groups, int k) {
  return int64_t(groups) * (1 + 16 * k);
}

// Returns K in [1, 8] when row_words matches an EXL3 embedding trellis for hidden, else 0.
constexpr int EmbedTrellisK(int64_t row_words, int hidden) {
  const int groups = EmbedTrellisGroups(hidden);
  if (groups <= 0 || row_words <= 0 || row_words % groups != 0) return 0;
  const int64_t per_group = row_words / groups;
  if (per_group <= 1 || (per_group - 1) % 16 != 0) return 0;
  const int64_t k = (per_group - 1) / 16;
  return (k >= 1 && k <= 8) ? int(k) : 0;
}

inline float EmbedF16ToF32(uint16_t bits) {
  _Float16 h;
  std::memcpy(&h, &bits, sizeof(h));
  return float(h);
}

inline uint16_t EmbedF32ToBf16Rne(float f) {
  uint32_t u;
  std::memcpy(&u, &f, sizeof(u));
  if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0)
    return uint16_t((u >> 16) | 0x0040u);
  const uint32_t lsb = (u >> 16) & 1u;
  return uint16_t((u + 0x7FFFu + lsb) >> 16);
}

// All 65536 mul1 codebook values in float32 (rounded through fp16, exact match to decode_3inst<2>).
inline const std::array<float, 65536>& EmbedMul1Codebook() {
  static const std::array<float, 65536> table = []() {
    std::array<float, 65536> t{};
    const float k_inv = EmbedF16ToF32(0x1eeeu);
    const float k_bias = EmbedF16ToF32(0xc931u);
    for (uint32_t s = 0; s < 65536u; ++s) {
      const uint32_t prod = s * kEmbedMul1;
      const uint32_t bsum =
          (prod & 255u) + ((prod >> 8) & 255u) + ((prod >> 16) & 255u) + ((prod >> 24) & 255u);
      const float h = float(1024u + bsum);
      const _Float16 v = static_cast<_Float16>(h * k_inv + k_bias);
      t[s] = float(v);
    }
    return t;
  }();
  return table;
}

inline void DecodeEmbedTrellisGroup(const uint16_t* ring, int k, const float* signs, float* out) {
  const auto& cb = EmbedMul1Codebook();
  const float scale = EmbedF16ToF32(ring[0]);
  const uint16_t* stream = ring + 1;
  const int words = 16 * k;
  const uint32_t mask = (1u << k) - 1u;

  uint32_t sym[kEmbedGroupDim];
  for (int i = 0; i < kEmbedGroupDim; ++i) {
    const int bit = i * k;
    const int w = bit >> 4;
    const int sh = bit & 15;
    const int w_next = (w + 1 == words) ? 0 : (w + 1);
    const uint32_t win = uint32_t(stream[w]) | (uint32_t(stream[w_next]) << 16);
    sym[i] = (win >> sh) & mask;
  }

  const int steps = (15 + k) / k;
  for (int i = 0; i < kEmbedGroupDim; ++i) {
    uint32_t state = 0;
    for (int j = 0; j < steps; ++j)
      state |= sym[(i - j) & (kEmbedGroupDim - 1)] << (j * k);
    out[i] = cb[state & 0xFFFFu] * scale;
  }

  for (int h = 1; h < kEmbedGroupDim; h <<= 1) {
    for (int base = 0; base < kEmbedGroupDim; base += 2 * h) {
      for (int j = 0; j < h; ++j) {
        const float a = out[base + j];
        const float b = out[base + h + j];
        out[base + j] = a + b;
        out[base + h + j] = a - b;
      }
    }
  }

  constexpr float kInvSqrt256 = 0.0625f;
  for (int i = 0; i < kEmbedGroupDim; ++i) out[i] = out[i] * kInvSqrt256 * signs[i];
}

// Decodes `rows` contiguous rows of an EXL3 token embedding trellis into BF16 [rows, hidden].
// Reads ring bytes with memcpy so odd safetensors file offsets are safe.
inline void DecodeEmbedTrellisRowsBf16(const uint8_t* trellis_bytes, const uint8_t* signs_f16_bytes,
                                       int rows, int hidden, int k, uint16_t* out_bf16) {
  if (k < 1 || k > 8 || rows < 0 || hidden <= 0 || EmbedTrellisGroups(hidden) <= 0)
    throw std::invalid_argument("invalid EXL3 embed_tokens decode parameters");
  if (rows == 0) return;
  if (!trellis_bytes || !signs_f16_bytes || !out_bf16)
    throw std::invalid_argument("null pointer in EXL3 embed_tokens decode");
  const int groups = EmbedTrellisGroups(hidden);
  const int group_words = 1 + 16 * k;
  const size_t row_bytes = size_t(groups) * group_words * sizeof(uint16_t);

  const size_t total_signs = size_t(groups) * kEmbedGroupDim;
  std::vector<float> signs_f32(total_signs);
  for (size_t i = 0; i < total_signs; ++i) {
    uint16_t sbits;
    std::memcpy(&sbits, signs_f16_bytes + i * sizeof(uint16_t), sizeof(sbits));
    signs_f32[i] = EmbedF16ToF32(sbits);
  }

  uint16_t ring[1 + 16 * 8];
  float group_out[kEmbedGroupDim];
  for (int r = 0; r < rows; ++r) {
    const uint8_t* rptr = trellis_bytes + size_t(r) * row_bytes;
    uint16_t* dst = out_bf16 + size_t(r) * hidden;
    for (int g = 0; g < groups; ++g) {
      std::memcpy(ring, rptr + size_t(g) * group_words * sizeof(uint16_t),
                  size_t(group_words) * sizeof(uint16_t));
      DecodeEmbedTrellisGroup(ring, k, signs_f32.data() + size_t(g) * kEmbedGroupDim, group_out);
      const int col0 = g * kEmbedGroupDim;
      const int take = (col0 + kEmbedGroupDim <= hidden) ? kEmbedGroupDim : (hidden - col0);
      for (int c = 0; c < take; ++c) dst[col0 + c] = EmbedF32ToBf16Rne(group_out[c]);
    }
  }
}

}  // namespace crucible
