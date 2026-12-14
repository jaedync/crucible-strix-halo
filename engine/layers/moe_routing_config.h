// Runtime MoE top-k override (CRUCIBLE_MOE_TOP_K) and Ebing & Glavas (arXiv:2612.13386v1)
// Eq. 3 & Eq. 4 per-token alpha_norm (CRUCIBLE_MOE_ALPHA_NORM).
//
// Host-only parser and CPU math reference; zero HIP runtime dependency so every engine family
// and CPU unit test shares one validation contract.
#pragma once

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "../switches.h"

namespace crucible {

// Maximum runtime top_k supported by Wave32 / LDS decode and prefill kernels in Qwen4 / Flash-Next.
inline constexpr int kMaxRuntimeMoeTopK = 32;

struct MoeRoutingConfig {
  int top_k = 0;         // Active routed experts per token (1..min(num_experts, max_top_k)).
  int native_top_k = 0;  // Checkpoint trained top_k (denominator size when alpha_norm=true).
  bool alpha_norm = false;

  constexpr bool IsOverride() const noexcept { return top_k != native_top_k; }
  // Denominator rank count: native_top_k when alpha_norm=true (Eq. 4), else top_k (standard renorm).
  constexpr int DenomTopK() const noexcept { return alpha_norm ? native_top_k : top_k; }
  // Number of ranked top experts needed to form both the routed set S_r and denominator Z_k.
  constexpr int SelectTopK() const noexcept { return top_k > DenomTopK() ? top_k : DenomTopK(); }
};

inline bool ParseMoeAlphaNormText(const char* text) {
  if (!text || !*text || std::string_view(text) == "0") return false;
  if (std::string_view(text) == "1") return true;
  throw std::invalid_argument("CRUCIBLE_MOE_ALPHA_NORM must be 0 or 1");
}

inline int ParseMoeTopKText(const char* text, int native_top_k, int num_experts, int max_top_k) {
  if (native_top_k < 1 || num_experts < 1 || max_top_k < 1) {
    throw std::invalid_argument("invalid MoE model geometry for CRUCIBLE_MOE_TOP_K");
  }
  const int upper = std::min(num_experts, max_top_k);
  if (!text || !*text) return native_top_k;
  const std::string_view sv(text);
  int value = 0;
  const auto res = std::from_chars(sv.data(), sv.data() + sv.size(), value);
  if (res.ec != std::errc{} || res.ptr != sv.data() + sv.size()) {
    throw std::invalid_argument(
        "CRUCIBLE_MOE_TOP_K must be an integer in [1, " + std::to_string(upper) + "] (got '" +
        std::string(sv) + "')");
  }
  if (value < 1 || value > upper) {
    throw std::invalid_argument(
        "CRUCIBLE_MOE_TOP_K=" + std::to_string(value) + " is out of range [1, " +
        std::to_string(upper) + "] (num_experts=" + std::to_string(num_experts) +
        ", kernel_max=" + std::to_string(max_top_k) + ")");
  }
  return value;
}

inline MoeRoutingConfig ResolveMoeRoutingConfig(const char* top_k_text, const char* alpha_norm_text,
                                                int native_top_k, int num_experts, int max_top_k) {
  MoeRoutingConfig cfg;
  cfg.native_top_k = native_top_k;
  cfg.alpha_norm = ParseMoeAlphaNormText(alpha_norm_text);
  cfg.top_k = ParseMoeTopKText(top_k_text, native_top_k, num_experts, max_top_k);
  return cfg;
}

inline MoeRoutingConfig MoeRoutingConfigFromEnv(int native_top_k, int num_experts, int max_top_k) {
  return ResolveMoeRoutingConfig(SwitchText("CRUCIBLE_MOE_TOP_K"),
                                 SwitchText("CRUCIBLE_MOE_ALPHA_NORM"),
                                 native_top_k, num_experts, max_top_k);
}

// Reference Eq. 4 softmax router (Qwen4 / Qwen3.8-Flash-Next).
// Tie-breaks by (logit desc, expert_id asc). Uses exp(sl[k] - sl[0]) / sum_{j < denom_k} exp(sl[j] - sl[0]).
// Because exp(l_i)/Z_all divided by (sum_{j in S_k} exp(l_j)/Z_all) cancels Z_all identically,
// keeping the top-k denominator Z_k gives w_eff_i = w_i / Z_k directly for both r > k and r < k.
inline void RouteSoftmaxTopKRef(const float* logits, int num_experts, int top_k, int native_top_k,
                                bool alpha_norm, int* out_ids, float* out_wts) {
  const int denom_k = alpha_norm ? native_top_k : top_k;
  const int need_k = std::max(top_k, denom_k);
  std::vector<int> order(static_cast<size_t>(num_experts));
  for (int e = 0; e < num_experts; ++e) order[static_cast<size_t>(e)] = e;
  std::partial_sort(order.begin(), order.begin() + need_k, order.end(), [&](int a, int b) {
    const float la = logits[a], lb = logits[b];
    if (la != lb) return la > lb;
    return a < b;
  });
  const float m0 = logits[order[0]];
  float sum = 0.0f;
  for (int k = 0; k < denom_k; ++k) {
    sum += std::exp(logits[order[static_cast<size_t>(k)]] - m0);
  }
  for (int k = 0; k < top_k; ++k) {
    const int e = order[static_cast<size_t>(k)];
    out_ids[k] = e;
    out_wts[k] = std::exp(logits[e] - m0) / sum;
  }
}

// Reference Eq. 4 sigmoid+bias router (GLM-5.3-Flash / Inkling-2-Mini).
// Selects by biased score sigmoid(logit[e]) + bias[e] (desc, expert_id asc), weights by unbiased
// sigmoid(logit[e]) normalized by sum over top denom_k unbiased scores (+ 1e-20f) times scale.
inline void RouteSigmoidTopKRef(const float* logits, const float* bias, int num_experts, int top_k,
                                int native_top_k, bool alpha_norm, bool norm_topk_prob, float scale,
                                int* out_ids, float* out_wts) {
  const int denom_k = alpha_norm ? native_top_k : top_k;
  const int need_k = std::max(top_k, denom_k);
  std::vector<float> raw(static_cast<size_t>(num_experts));
  std::vector<float> biased(static_cast<size_t>(num_experts));
  std::vector<int> order(static_cast<size_t>(num_experts));
  for (int e = 0; e < num_experts; ++e) {
    const float r = 1.0f / (1.0f + std::exp(-logits[e]));
    raw[static_cast<size_t>(e)] = r;
    biased[static_cast<size_t>(e)] = r + (bias ? bias[e] : 0.0f);
    order[static_cast<size_t>(e)] = e;
  }
  std::partial_sort(order.begin(), order.begin() + need_k, order.end(), [&](int a, int b) {
    const float ba = biased[static_cast<size_t>(a)], bb = biased[static_cast<size_t>(b)];
    if (ba != bb) return ba > bb;
    return a < b;
  });
  float denom = 0.0f;
  for (int k = 0; k < denom_k; ++k) denom += raw[static_cast<size_t>(order[static_cast<size_t>(k)])];
  const float factor = norm_topk_prob ? (scale / (denom + 1e-20f)) : scale;
  for (int k = 0; k < top_k; ++k) {
    const int e = order[static_cast<size_t>(k)];
    out_ids[k] = e;
    out_wts[k] = raw[static_cast<size_t>(e)] * factor;
  }
}

}  // namespace crucible
