// Shared arithmetic of the Kimi K3 CPU reference. Rows are stored as FP32 and each sum runs in FP64, so a result does not
// depend on the order of a reduction. This code is for parity checks of small models, not for speed.
#pragma once

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace crucible::kimi_k3 {

namespace detail {

inline void RequireSize(size_t got, size_t want, const char* what) {
  if (got == want) return;
  throw std::invalid_argument(std::string("kimi_k3 reference: ") + what + " has the size " + std::to_string(got) +
                              ", expected " + std::to_string(want));
}

// `at` is the place in the model, for the message only. An operation that runs by itself passes an empty place.
inline void RequireShape(const std::vector<float>& values, std::string_view at, std::string_view name, size_t rows,
                         size_t cols = 1) {
  if (values.size() == rows * cols) return;
  throw std::invalid_argument("kimi_k3 reference: " + std::string(at) + std::string(name) + " has " +
                              std::to_string(values.size()) + " values, expected " + std::to_string(rows) + " x " +
                              std::to_string(cols));
}

inline double Dot(const float* a, const float* b, size_t n) {
  double sum = 0.0;
  for (size_t i = 0; i < n; ++i) sum += double(a[i]) * double(b[i]);
  return sum;
}

}  // namespace detail

inline double Sigmoid(double x) { return 1.0 / (1.0 + std::exp(-x)); }

// w is row-major [rows, x.size()].
inline std::vector<float> Multiply(std::span<const float> w, std::span<const float> x) {
  const size_t cols = x.size();
  if (cols == 0 || w.size() % cols != 0)
    throw std::invalid_argument("kimi_k3 reference: the matrix size is not a multiple of the row size");
  std::vector<float> y(w.size() / cols);
  for (size_t r = 0; r < y.size(); ++r) y[r] = float(detail::Dot(w.data() + r * cols, x.data(), cols));
  return y;
}

inline std::vector<float> RmsNorm(std::span<const float> x, std::span<const float> gain, float eps) {
  detail::RequireSize(gain.size(), x.size(), "the RMSNorm gain");
  if (x.empty()) throw std::invalid_argument("kimi_k3 reference: RMSNorm of an empty row");
  const double scale = 1.0 / std::sqrt(detail::Dot(x.data(), x.data(), x.size()) / double(x.size()) + double(eps));
  std::vector<float> y(x.size());
  for (size_t i = 0; i < x.size(); ++i) y[i] = float(double(x[i]) * scale * double(gain[i]));
  return y;
}

inline std::vector<float> LayerNorm(std::span<const float> x, std::span<const float> gain, std::span<const float> bias,
                                    float eps) {
  detail::RequireSize(gain.size(), x.size(), "the LayerNorm gain");
  detail::RequireSize(bias.size(), x.size(), "the LayerNorm bias");
  if (x.empty()) throw std::invalid_argument("kimi_k3 reference: LayerNorm of an empty row");
  const double mean = std::accumulate(x.begin(), x.end(), 0.0) / double(x.size());
  double variance = 0.0;
  for (const float v : x) variance += (double(v) - mean) * (double(v) - mean) / double(x.size());
  const double scale = 1.0 / std::sqrt(variance + double(eps));
  std::vector<float> y(x.size());
  for (size_t i = 0; i < x.size(); ++i) y[i] = float((double(x[i]) - mean) * scale * double(gain[i]) + double(bias[i]));
  return y;
}

// SiTU-GLU: a smooth cap on each side of the gated product, so one product never exceeds gate_cap x up_cap.
inline float SituGlu(float gate, float up, float gate_cap, float up_cap) {
  const double a = gate_cap, b = up_cap;
  return float(a * std::tanh(double(gate) / a) * Sigmoid(gate) * b * std::tanh(double(up) / b));
}

// The two projections are in two planes (stride 1) or in adjacent pairs (stride 2, up = gate + 1).
inline void SituGluRow(std::span<const float> gate, std::span<const float> up, size_t stride, float gate_cap,
                       float up_cap, std::span<float> out) {
  const auto holds = [&](std::span<const float> row) {
    return out.empty() || (!row.empty() && (row.size() - 1) / stride >= out.size() - 1);
  };
  if (stride < 1 || !holds(gate) || !holds(up))
    throw std::invalid_argument("kimi_k3 reference: a projection does not hold the row at this stride");
  for (size_t i = 0; i < out.size(); ++i) out[i] = SituGlu(gate[i * stride], up[i * stride], gate_cap, up_cap);
}

// Nearest BF16 value, ties to even: the rounding of a kernel that stores a reference row as BF16.
inline float RoundToBf16(float x) {
  if (std::isnan(x)) return x;
  const uint32_t bits = std::bit_cast<uint32_t>(x);
  return std::bit_cast<float>((bits + 0x7FFFu + ((bits >> 16) & 1u)) & 0xFFFF0000u);
}

// A gated MLP. The dense layer, the shared expert and each routed expert use it.
struct GluMlp {
  int in = 0, mid = 0;
  std::vector<float> gate, up;  // [mid, in]
  std::vector<float> down;      // [in, mid]
};

namespace detail {

inline void RequireGlu(const GluMlp& m, std::string_view at, std::string_view name, int in, int mid, int index = -1) {
  const size_t size = size_t(in) * size_t(mid);
  if (in > 0 && mid > 0 && m.in == in && m.mid == mid && m.gate.size() == size && m.up.size() == size &&
      m.down.size() == size)
    return;
  throw std::invalid_argument("kimi_k3 reference: " + std::string(at) + std::string(name) +
                              (index < 0 ? "" : "." + std::to_string(index)) + " has other sizes than an MLP of " +
                              std::to_string(in) + " x " + std::to_string(mid));
}

}  // namespace detail

inline std::vector<float> RunGlu(const GluMlp& m, std::span<const float> x, float gate_cap, float up_cap) {
  detail::RequireGlu(m, "", "the MLP", m.in, m.mid);
  detail::RequireSize(x.size(), size_t(m.in), "the MLP input");
  const std::vector<float> gate = Multiply(m.gate, x), up = Multiply(m.up, x);
  std::vector<float> product(gate.size());
  SituGluRow(gate, up, 1, gate_cap, up_cap, product);
  return Multiply(m.down, product);
}

// IDs of the best min(count, keep) entries of key(0..count-1), in ascending order. A lower ID wins a tie. A key that is
// not finite has no rank, so it is an error and not a silent choice.
template <class Key>
std::vector<int> BestIds(int count, int keep, Key key) {
  if (count < 1 || keep < 1) throw std::invalid_argument("kimi_k3 reference: a top-k range must not be empty");
  std::vector<float> rank(static_cast<size_t>(count));
  for (int i = 0; i < count; ++i) {
    rank[size_t(i)] = key(i);
    if (!std::isfinite(rank[size_t(i)]))
      throw std::runtime_error("kimi_k3 reference: top-k key " + std::to_string(i) + " is not finite");
  }
  std::vector<int> ids(static_cast<size_t>(count));
  std::iota(ids.begin(), ids.end(), 0);
  const auto cut = ids.begin() + std::min(count, keep);
  std::partial_sort(ids.begin(), cut, ids.end(), [&](int a, int b) {
    const float x = rank[size_t(a)], y = rank[size_t(b)];
    return x != y ? x > y : a < b;
  });
  ids.erase(cut, ids.end());
  std::sort(ids.begin(), ids.end());
  return ids;
}

}  // namespace crucible::kimi_k3
