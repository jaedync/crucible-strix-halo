// Stable LatentMoE: the routed experts work in a smaller latent space, and an RMSNorm fixes the scale of their sum before
// the expansion to the hidden width. The shared expert works at the full width and skips that norm.
#pragma once

#include "geometry.h"
#include "ref_ops.h"

#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace crucible::kimi_k3 {

struct LatentMoeWeights {
  std::vector<float> router;           // [experts, hidden]
  std::vector<float> correction_bias;  // [experts]; changes the choice and not the weight
  std::vector<float> reduce;           // [latent, hidden]
  std::vector<float> norm;             // [latent]
  std::vector<float> expand;           // [hidden, latent]
  GluMlp shared;                       // hidden -> shared_experts x moe_intermediate -> hidden
  std::vector<GluMlp> experts;         // latent -> moe_intermediate -> latent
};

struct Routes {
  std::vector<int> ids;  // ascending
  std::vector<float> weights;
};

namespace detail {

inline void RequireRouter(const LatentMoeWeights& w, std::string_view at, const KimiK3Geometry& g) {
  RequireShape(w.router, at, "router", size_t(g.experts), size_t(g.hidden));
  RequireShape(w.correction_bias, at, "correction_bias", size_t(g.experts));
}

inline void RequireMoe(const LatentMoeWeights& w, std::string_view at, const KimiK3Geometry& g) {
  const size_t hidden = size_t(g.hidden), latent = size_t(g.latent_dim);
  RequireRouter(w, at, g);
  RequireShape(w.reduce, at, "reduce", latent, hidden);
  RequireShape(w.norm, at, "norm", latent);
  RequireShape(w.expand, at, "expand", hidden, latent);
  RequireGlu(w.shared, at, "shared", g.hidden, g.moe_intermediate * g.shared_experts);
  if (w.experts.size() != size_t(g.experts))
    throw std::invalid_argument("kimi_k3 reference: " + std::string(at) +
                                "experts has another count than the geometry");
  for (int e = 0; e < g.experts; ++e)
    RequireGlu(w.experts[size_t(e)], at, "experts", g.latent_dim, g.moe_intermediate, e);
}

}  // namespace detail

inline Routes RouteExperts(const LatentMoeWeights& w, const KimiK3Geometry& g, std::span<const float> x) {
  RequireValid(g);
  detail::RequireRouter(w, "", g);
  detail::RequireSize(x.size(), size_t(g.hidden), "the router input");
  std::vector<float> score = Multiply(w.router, x);
  for (float& s : score) s = float(Sigmoid(s));
  Routes out;
  out.ids =
      BestIds(g.experts, g.experts_per_token, [&](int e) { return score[size_t(e)] + w.correction_bias[size_t(e)]; });
  double total = 0.0;
  for (const int e : out.ids) total += double(score[size_t(e)]);
  if (g.renormalize_routes && !(total > 0.0))
    throw std::runtime_error("kimi_k3 reference: the selected route weights have the sum zero");
  const double scale = double(g.route_scale) / (g.renormalize_routes ? total : 1.0);
  for (const int e : out.ids) out.weights.push_back(float(double(score[size_t(e)]) * scale));
  return out;
}

inline std::vector<float> LatentMoe(const LatentMoeWeights& w, const KimiK3Geometry& g, std::span<const float> x) {
  RequireValid(g);
  detail::RequireMoe(w, "", g);
  const Routes routes = RouteExperts(w, g, x);
  const std::vector<float> latent = Multiply(w.reduce, x);
  std::vector<double> sum(latent.size(), 0.0);
  for (size_t n = 0; n < routes.ids.size(); ++n) {
    const std::vector<float> y = RunGlu(w.experts[size_t(routes.ids[n])], latent, g.situ_gate_cap, g.situ_up_cap);
    for (size_t i = 0; i < sum.size(); ++i) sum[i] += double(routes.weights[n]) * double(y[i]);
  }
  const std::vector<float> routed(sum.begin(), sum.end());
  std::vector<float> out = Multiply(w.expand, RmsNorm(routed, w.norm, g.rms_eps));
  const std::vector<float> shared = RunGlu(w.shared, x, g.situ_gate_cap, g.situ_up_cap);
  for (size_t i = 0; i < out.size(); ++i) out[i] += shared[i];
  return out;
}

}  // namespace crucible::kimi_k3
