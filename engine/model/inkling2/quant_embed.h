// Host codec for ExLlamaV3 1D trellis-quantized Inkling 2 embeddings (embed.trellis + embed.signs)
// plus Inkling2LoopNormedEmbedding RMSNorm. Reuses engine/exl3/embed_trellis.h (verified bit-exact
// against exllamav3/modules/quant/exl3_lib/ngram_codec.py).
#pragma once

#include "../../exl3/embed_trellis.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

namespace crucible::inkling2 {

struct QuantEmbedView {
  const uint8_t* trellis_bytes = nullptr;
  int vocab = 0;
  int hidden = 0;
  int groups = 0;
  int k = 0;
  size_t row_bytes = 0;
  std::vector<float> signs_f32;
};

// Validates trellis + signs metadata and constructs an immutable decoding view.
inline QuantEmbedView MakeQuantEmbedView(const uint8_t* trellis_bytes, size_t trellis_size,
                                         const uint8_t* signs_f16_bytes, size_t signs_size,
                                         int vocab, int hidden, int k) {
  if (!trellis_bytes || !signs_f16_bytes) {
    throw std::invalid_argument("quant_embed: null buffer pointer");
  }
  if (vocab <= 0 || hidden <= 0 || k < 1 || k > 8) {
    throw std::invalid_argument("quant_embed: invalid vocab, hidden, or K");
  }
  const int groups = crucible::EmbedTrellisGroups(hidden);
  if (groups <= 0) {
    throw std::invalid_argument("quant_embed: hidden exceeds trellis group limit");
  }
  const int64_t row_words = crucible::EmbedTrellisRowWords(groups, k);
  const size_t row_bytes = size_t(row_words) * sizeof(uint16_t);
  if (size_t(vocab) > std::numeric_limits<size_t>::max() / row_bytes) {
    throw std::invalid_argument("quant_embed: trellis byte size overflow");
  }
  const size_t expected_trellis = size_t(vocab) * row_bytes;
  const size_t expected_signs = size_t(groups) * size_t(crucible::kEmbedGroupDim) * sizeof(uint16_t);
  if (trellis_size != expected_trellis) {
    throw std::invalid_argument("quant_embed: trellis byte size mismatch");
  }
  if (signs_size != expected_signs) {
    throw std::invalid_argument("quant_embed: signs byte size mismatch");
  }

  QuantEmbedView view;
  view.trellis_bytes = trellis_bytes;
  view.vocab = vocab;
  view.hidden = hidden;
  view.groups = groups;
  view.k = k;
  view.row_bytes = row_bytes;
  const size_t total_signs = size_t(groups) * size_t(crucible::kEmbedGroupDim);
  view.signs_f32.resize(total_signs);
  for (size_t i = 0; i < total_signs; ++i) {
    uint16_t bits = 0;
    std::memcpy(&bits, signs_f16_bytes + i * sizeof(uint16_t), sizeof(bits));
    view.signs_f32[i] = crucible::EmbedF16ToF32(bits);
  }
  return view;
}

// Decodes one token row in float32, bit-exact with ExLlamaV3 ngram_codec.py dequant_rows().
inline void DecodeQuantEmbedRowF32(const QuantEmbedView& view, int token_id, float* out_f32) {
  if (token_id < 0 || token_id >= view.vocab) {
    throw std::out_of_range("quant_embed: token_id out of range");
  }
  if (!out_f32) {
    throw std::invalid_argument("quant_embed: null output pointer");
  }
  const int gwords = 1 + 16 * view.k;
  const uint8_t* rptr = view.trellis_bytes + size_t(token_id) * view.row_bytes;
  uint16_t ring[1 + 16 * 8];
  float group_out[crucible::kEmbedGroupDim];
  for (int g = 0; g < view.groups; ++g) {
    std::memcpy(ring, rptr + size_t(g) * size_t(gwords) * sizeof(uint16_t),
                size_t(gwords) * sizeof(uint16_t));
    crucible::DecodeEmbedTrellisGroup(
        ring, view.k, view.signs_f32.data() + size_t(g) * size_t(crucible::kEmbedGroupDim), group_out);
    const int col0 = g * crucible::kEmbedGroupDim;
    const int take = (col0 + crucible::kEmbedGroupDim <= view.hidden)
                         ? crucible::kEmbedGroupDim
                         : (view.hidden - col0);
    std::memcpy(out_f32 + col0, group_out, size_t(take) * sizeof(float));
  }
}

// Applies Inkling2LoopRMSNorm (embed_norm) in float32.
inline void ApplyEmbedNormF32(const float* in, const float* weight, int hidden, float eps, float* out) {
  if (!in || !weight || !out || hidden <= 0) {
    throw std::invalid_argument("quant_embed: invalid ApplyEmbedNormF32 arguments");
  }
  float sum_sq = 0.0f;
  for (int i = 0; i < hidden; ++i) sum_sq += in[i] * in[i];
  const float inv_rms = 1.0f / std::sqrt(sum_sq / float(hidden) + eps);
  for (int i = 0; i < hidden; ++i) out[i] = in[i] * inv_rms * weight[i];
}

}  // namespace crucible::inkling2
