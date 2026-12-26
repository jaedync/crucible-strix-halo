#pragma once

#include <climits>
#include <cmath>
#include <optional>

#include "../../exl3/host_exl3.h"
#include "schema.h"

namespace crucible::hy4flash {

using Vec = std::vector<float>;
using View = std::span<const float>;
using Rows = std::vector<Vec>;

inline float Dot(View a, View b) {
  Require(a.size() == b.size(), "dot width");
  return std::inner_product(a.begin(), a.end(), b.begin(), 0.f);
}
inline float Sum(View x) { return std::accumulate(x.begin(), x.end(), 0.f); }
inline void Accumulate(Vec& dst, View src, float scale = 1) {
  Require(dst.size() == src.size(), "residual width");
  for (size_t i = 0; i < dst.size(); ++i) dst[i] += scale * src[i];
}
inline Vec Concat(View a, View b) {
  Vec result(a.begin(), a.end());
  result.insert(result.end(), b.begin(), b.end());
  return result;
}
inline float Sigmoid(float x) { return 1.f / (1.f + std::exp(-x)); }
inline float InvRms(View x, float eps = 1e-5f) {
  return 1.f / std::sqrt(Dot(x, x) / float(x.size()) + eps);
}
inline Vec Norm(View x, View gain, float eps = 1e-5f) {
  Require(!x.empty() && x.size() == gain.size(), "RMSNorm width");
  const float inv = InvRms(x, eps);
  Vec result(x.size());
  for (size_t i = 0; i < x.size(); ++i) result[i] = x[i] * inv * gain[i];
  return result;
}

// Repack once per projection. The EXL3 path retains the shared host codec's FP16 rounding points.
struct PackedMatrix {
  int width;
  std::vector<uint16_t> suh, svh;
  std::vector<uint32_t> tiles;
};

struct Matrix {
  int in, out;
  Vec data;
  std::optional<PackedMatrix> packed;

  Vec operator()(View x) const {
    Require(in > 0 && out > 0 && x.size() == size_t(in), "projection width");
    if (packed) return ProjectPacked(x);
    Require(data.size() == size_t(out) * in, "matrix shape");
    Vec y(out);
    for (int i = 0; i < out; ++i) y[i] = Dot(View(data).subspan(size_t(i) * in, in), x);
    return y;
  }
 private:
  Vec ProjectPacked(View x) const {
    const auto& w = *packed;
    const size_t n = w.svh.size();
    Require(n >= size_t(out) && n < size_t(out) + 128 && n <= INT_MAX && n % 128 == 0 &&
            w.suh.size() == size_t(in) && in % 128 == 0 && exl3_host::IsSupportedHostExl3K(w.width) &&
            w.tiles.size() == (in / 16) * (n / 16) * TileDwords(w.width), "EXL3 tile count");
    Vec y(n);
    exl3_host::HostMul1MatVec(w.tiles.data(), w.suh.data(), w.svh.data(), nullptr,
                              x.data(), in, int(n), w.width, y.data());
    y.resize(out);
    return y;
  }
};

inline Matrix LoadProjection(st::Checkpoint& ck, const std::string& p, int in, int out) {
  Require(in > 0 && in <= kVocab && out > 0 && out <= kVocab && in % 128 == 0, p);
  Require(!ck.Has(p + ".out_scales"), p + ".out_scales");
  const int padded = (out + 127) / 128 * 128;
  const auto& ti = ck.Info(p + ".trellis");
  Require(ti.dtype == "I16" && ti.shape.size() == 3 && ti.shape[0] == in / 16 && ti.shape[1] == padded / 16, p);
  const int width = exl3_host::WidthCodeFromTrellisWords(ti.shape[2]);
  Require(width != 0, p + ".trellis");
  ck.Require(p + ".suh", {"F16"}, {in});
  ck.Require(p + ".svh", {"F16"}, {padded});
  ck.Require(p + ".mul1", {"I32"}, {});
  uint32_t marker;
  ck.ReadBytes(p + ".mul1", &marker, sizeof(marker));
  Require(marker == kMul1, p + ".mul1");
  PackedMatrix w{width, std::vector<uint16_t>(in), std::vector<uint16_t>(padded), {}};
  ck.ReadBytes(p + ".suh", w.suh.data(), in * 2);
  ck.ReadBytes(p + ".svh", w.svh.data(), padded * 2);
  w.tiles.resize((ti.end - ti.begin) / sizeof(uint32_t));
  exl3_host::RepackTrellisToCrucible(ck.Data(p + ".trellis"), in, padded, width, w.tiles.data());
  return {in, out, {}, std::move(w)};
}

inline float SwiGlu(float gate, float up, bool routed) {
  if (routed) {
    gate = std::min(gate, kSwiGluLimit);
    up = std::clamp(up, -kSwiGluLimit, kSwiGluLimit);
  }
  return gate * Sigmoid(gate) * up;
}

struct Mlp {
  Matrix gate, up, down;
  Vec operator()(View x, bool routed = false) const {
    auto a = gate(x);
    const auto b = up(x);
    Require(a.size() == b.size(), "SwiGLU width");
    for (size_t i = 0; i < a.size(); ++i) a[i] = SwiGlu(a[i], b[i], routed);
    return down(a);
  }
};

inline std::vector<int> TopIds(View scores, size_t k) {
  Require(k <= scores.size(), "top-k");
  std::vector<int> ids(scores.size());
  std::iota(ids.begin(), ids.end(), 0);
  std::partial_sort(ids.begin(), ids.begin() + std::ptrdiff_t(k), ids.end(), [&](int i, int j) {
    if (std::isnan(scores[i]) != std::isnan(scores[j])) return std::isnan(scores[j]);
    if (std::isnan(scores[i]) || scores[i] == scores[j]) return i < j;
    return scores[i] > scores[j];
  });
  ids.resize(k);
  return ids;
}

struct Routes {
  std::vector<int> ids;
  Vec weights;
};

inline Routes Route(View logits, View bias, size_t k) {
  Require(bias.size() == logits.size() && k > 0, "router");
  Vec ranked(logits.size());
  for (size_t i = 0; i < logits.size(); ++i) ranked[i] = Sigmoid(logits[i]) + bias[i];
  Routes route{TopIds(ranked, k), {}};
  // The bias changes membership, never the weight of a selected expert.
  for (int id : route.ids) route.weights.push_back(Sigmoid(logits[id]));
  const float sum = Sum(route.weights) + 1e-20f;
  for (auto& w : route.weights) w = w / sum * kRouteScale;
  return route;
}

struct LatentMoE {
  Matrix router, reduce, expand;
  Vec bias;
  Mlp shared;
  std::vector<Mlp> experts;
  int top = kTop;

  Vec operator()(View x) const {
    const auto route = Route(router(x), bias, top);
    const auto latent = reduce(x);
    Vec combined(latent.size());
    for (int i = 0; i < top; ++i) {
      const auto expert = experts.at(route.ids[i])(latent, true);
      Accumulate(combined, expert, route.weights[i]);
    }
    auto result = shared(x);
    Accumulate(result, expand(combined));
    return result;
  }
};

}  // namespace crucible::hy4flash
