#pragma once

#include "engram.h"
#include "latent_moe.h"

namespace crucible::hy4flash {

using Streams = std::array<Vec, kStreams>;
struct HyperConnection {
  Matrix fn;
  Vec base, scale;
};
struct Mix {
  Vec input;
  std::array<float, kStreams> post{};
};

inline Mix MixStreams(const HyperConnection& hc, const Streams& streams, bool head = false) {
  Vec flat;
  for (const auto& x : streams) flat.insert(flat.end(), x.begin(), x.end());
  auto logits = hc.fn(flat);
  const float inv = InvRms(flat);
  Require(logits.size() == size_t(head ? 4 : 8) && hc.base.size() == logits.size() &&
          hc.scale.size() == logits.size() / 4, "iHC");
  for (size_t i = 0; i < logits.size(); ++i)
    logits[i] = Sigmoid(logits[i] * inv * hc.scale[i / kStreams] + hc.base[i]);
  Mix mix{Vec(streams[0].size())};
  for (int c = 0; c < kStreams; ++c) {
    Accumulate(mix.input, streams[c], logits[c] + 1e-6f);
    if (!head) mix.post[c] = 2 * logits[c + kStreams] + 1e-6f;
  }
  return mix;
}

struct Sandwich {
  HyperConnection hc;
  Vec before, after;

  void Apply(Streams& streams, auto operation) const {
    const auto mix = MixStreams(hc, streams);
    const auto result = Norm(operation(Norm(mix.input, before)), after);
    // Identity residual: no cross-stream matrix or Sinkhorn iteration.
    for (int c = 0; c < kStreams; ++c) Accumulate(streams[c], result, mix.post[c]);
  }
};

struct EngramMix {
  std::array<Vec, kEngramHeads> head_norm;
  Matrix key, value;
  Vec key_bias, value_bias, gamma;
  Streams norm_key, norm_query, branch;

  static constexpr float kEps = std::numeric_limits<float>::epsilon();

  void Apply(Streams& streams, const EngramRows& rows) const {
    Vec input;
    for (int h = 0; h < kEngramHeads; ++h) {
      const auto x = Norm(rows[h], head_norm[h], kEps);
      input.insert(input.end(), x.begin(), x.end());
    }
    auto keys = key(input);
    auto signal = value(input);
    Accumulate(keys, key_bias);
    Accumulate(signal, value_bias);
    signal = Norm(signal, gamma, kEps);
    const size_t d = signal.size();
    Require(keys.size() == kStreams * d, "Engram key projection");
    for (int c = 0; c < kStreams; ++c) {
      auto k = Norm(View(keys).subspan(c * d, d), norm_key[c], kEps);
      auto q = Norm(streams[c], norm_query[c], kEps);
      const float dot = Dot(k, q) / std::sqrt(float(d));
      const float mag = std::sqrt(std::max(std::abs(dot), 1e-6f));
      const float gate = Sigmoid(dot == 0 ? 0 : std::copysign(mag, dot));
      Require(branch[c].size() == d, "Engram branch");
      for (size_t i = 0; i < d; ++i) streams[c][i] += signal[i] * (gate + branch[c][i]);
    }
  }
};

}  // namespace crucible::hy4flash
