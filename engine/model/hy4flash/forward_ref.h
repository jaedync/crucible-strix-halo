#pragma once

#include <functional>
#include <variant>

#include "compressed_indexer.h"
#include "ihc.h"

namespace crucible::hy4flash {

struct Layer {
  std::optional<EngramMix> engram;
  std::optional<CompressedIndexer> indexer;
  Sandwich attention, feed_forward;
  Mla mla;
  std::variant<Mlp, LatentMoE> mlp;
};

struct Target {
  Rows embedding;
  std::array<Layer, kLayers> layers;
  HyperConnection head;
  Vec norm;
  Matrix lm_head;
  std::function<EngramRows(size_t, const TokenWindow&)> lookup;
};

struct ReferenceState {
  std::array<LayerCache, kLayers> layers;
  Vec hidden, logits;
  TokenWindow window{kPad, kPad, kPad};
};

inline void Advance(const Target& model, int token, ReferenceState& state) {
  const auto& embedding = model.embedding.at(token);
  Streams streams;
  streams.fill(embedding);
  state.window = {token, state.window[0], state.window[1]};
  for (int i = 0; i < kLayers; ++i) {
    const auto& layer = model.layers[i];
    if (layer.engram && token != kImage && token != kPad) {
      const auto slot = std::find(kEngramLayers.begin(), kEngramLayers.end(), i);
      Require(slot != kEngramLayers.end(), "Engram layer");
      layer.engram->Apply(streams, model.lookup(slot - kEngramLayers.begin(), state.window));
    }
    layer.attention.Apply(streams, [&](View x) {
      return layer.mla.Apply(x, state.layers[i], layer.indexer ? &*layer.indexer : nullptr);
    });
    layer.feed_forward.Apply(streams, [&](View x) {
      return std::visit([&](const auto& mlp) { return mlp(x); }, layer.mlp);
    });
  }
  state.hidden = Norm(MixStreams(model.head, streams, true).input, model.norm);
  state.logits = model.lm_head(state.hidden);
}

// The exact oracle always uses the same row order. Batching and speculative state never change a row.
inline ReferenceState Forward(const Target& model, std::span<const int> tokens) {
  ReferenceState state;
  for (int token : tokens) Advance(model, token, state);
  return state;
}

}  // namespace crucible::hy4flash
