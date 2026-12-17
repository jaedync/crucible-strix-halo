// Exercise the full checkpoint layout with an independent FP64, two-by-two delta product.
#include "../../engine/model/nemochonk/gdp.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iterator>
#include <limits>
#include <vector>

using namespace crucible::nemochonk;

namespace {
constexpr int heads = 24, key = 128, value = 64, steps = 3;
constexpr int nq = heads * key, nk = nq * steps, nv = heads * steps * value;
constexpr int channels = nq + nk + nv, outputs = heads * value, matrix = outputs * key;
static_assert(gdp_state_bytes() == (matrix + 3 * channels) * sizeof(float));
static_assert(gdp_scratch_bytes() == 0);

// All filter and norm constants below are exactly representable in BF16.
uint16_t bf16(float x) { return std::bit_cast<uint32_t>(x) >> 16; }

// Independent nearest-even rounding at BF16 materialization points. These
// fixtures have only normal values and zeros, including two exact midpoint ties.
double rounded(double x) {
  int exponent;
  const double m = std::frexp(x, &exponent);
  return std::ldexp(std::nearbyint(m * 256), exponent - 8);
}

double sigmoid(double x) { return 1 / (1 + std::exp(-x)); }
double silu(double x) { return x * sigmoid(x); }

void normalize(double (&x)[2]) {
  const double length = std::sqrt(x[0] * x[0] + x[1] * x[1] + 1e-6);
  for (double& a : x) a /= length;
}

void check(int token, const char* tensor, int i, float actual, double expected) {
  if (!(std::abs(actual - expected) <= 1e-5)) {
    std::fprintf(stderr, "token %d, %s[%d]: %.9g, expected %.9g\n", token, tensor, i, actual, expected);
    std::exit(1);
  }
}
}  // namespace

int main() {
  constexpr int h = heads - 1, cols[] = {0, key - 1}, rows[] = {0, value - 1};
  constexpr float q0[2] = {1, -0.5f}, k0[3][2] = {{1, 2}, {-1, 0.5f}, {0.25f, 1}};
  constexpr float v0[3][2] = {{1, -1}, {0.5f, 1}, {1.5f, -0.25f}};
  constexpr float filters[3][4] = {{-0.125f, 0.5f, 1, 0.125f}, {0.5f, -0.25f, 0.125f, 0.25f},
                                   {0.75f, 1, -0.5f, 2}};
  constexpr float signal[] = {1.0f / 128, 1.00390625f, -0.5f, 0.75f, 0, 0, 0, 0, 1.01171875f, -1.25f};
  std::vector<float> input(channels), y(outputs), state(gdp_state_bytes() / sizeof(float));
  std::vector<float> history(3 * channels), gate(outputs);
  std::vector<uint16_t> taps(4 * channels), norm(outputs, bf16(1));
  for (int c = 0; c < channels; ++c) {
    for (int i = 0; i < 4; ++i) taps[4 * c + i] = bf16(filters[c < nq ? 0 : c < nq + nk ? 1 : 2][i]);
  }
  float decay[heads]{}, beta[heads * steps]{};
  uint16_t a_log[heads]{}, dt_bias[heads]{};
  a_log[h] = bf16(0.5f);
  dt_bias[h] = bf16(-0.75f);
  beta[h * steps] = 1.004f;
  beta[h * steps + 1] = -2.001f;
  beta[h * steps + 2] = 0.503f;
  gate[h * value] = -1.003f;
  gate[h * value + rows[1]] = 2.009f;
  norm[h * value] = bf16(2);
  norm[h * value + rows[1]] = bf16(-0.5f);

  double s[2][2]{};
  std::vector<double> expected_s(matrix), expected_y(outputs);
  for (int t = 0; t < int(std::size(signal)); ++t) {
    std::fill(y.begin(), y.end(), std::numeric_limits<float>::quiet_NaN());
    decay[h] = t == 2 ? -100.0f : t == 4 ? 100.0f : -0.249f;
    for (int j = 0; j < 2; ++j) {
      input[h * key + cols[j]] = signal[t] * q0[j];
      for (int u = 0; u < steps; ++u) {
        input[nq + (h * steps + u) * key + cols[j]] = signal[t] * k0[u][j];
        input[nq + nk + (h * steps + u) * value + rows[j]] = signal[t] * v0[u][j];
      }
    }
    cpu_gdp(y.data(), input.data(), input.data() + nq, input.data() + nq + nk, gate.data(), decay, beta,
            taps.data(), taps.data() + 4 * nq, taps.data() + 4 * (nq + nk), a_log, dt_bias, norm.data(),
            state.data(), nullptr);
    std::rotate(history.begin(), history.begin() + channels, history.end());
    std::transform(input.begin(), input.end(), history.end() - channels, rounded);
    if (!std::equal(history.begin(), history.end(), state.begin() + matrix)) {
      std::fprintf(stderr, "token %d: incorrect raw projection history\n", t);
      return 1;
    }

    // Convolve the original time series, without using the implementation's state.
    const auto filtered = [&](int group, double coefficient) {
      double sum = 0;
      for (int lag = 0; lag <= std::min(t, 3); ++lag) {
        sum += rounded(signal[t - lag] * coefficient) * filters[group][3 - lag];
      }
      return rounded(silu(sum));
    };
    const double retention = std::exp(-std::exp(0.5) * std::log1p(std::exp(rounded(decay[h]) - 0.75)));
    for (auto& row : s) {
      for (double& x : row) x *= retention;
    }
    for (int u = 0; u < steps; ++u) {
      double k[] = {filtered(1, k0[u][0]), filtered(1, k0[u][1])};
      normalize(k);
      for (int r = 0; r < 2; ++r) {
        const double prediction = s[r][0] * k[0] + s[r][1] * k[1];
        const double change = sigmoid(rounded(beta[h * steps + u])) * (filtered(2, v0[u][r]) - prediction);
        for (int c = 0; c < 2; ++c) s[r][c] += change * k[c];
      }
    }
    double q[] = {filtered(0, q0[0]), filtered(0, q0[1])};
    normalize(q);
    double gated[2];
    for (int r = 0; r < 2; ++r) {
      const int i = h * value + rows[r];
      const double readout = rounded((s[r][0] * q[0] + s[r][1] * q[1]) / std::sqrt(128.0));
      gated[r] = readout * silu(rounded(gate[i]));
      for (int c = 0; c < 2; ++c) expected_s[i * key + cols[c]] = s[r][c];
    }
    const double rms = std::sqrt((gated[0] * gated[0] + gated[1] * gated[1]) / 64.0 + 1e-5);
    expected_y[h * value] = 2 * gated[0] / rms;
    expected_y[h * value + rows[1]] = -0.5 * gated[1] / rms;
    for (int i = 0; i < outputs; ++i) check(t, "output", i, y[i], expected_y[i]);
    for (int i = 0; i < matrix; ++i) check(t, "state", i, state[i], expected_s[i]);
  }
  std::puts("GDP CPU: FP64 reference and full projection history passed");
}
