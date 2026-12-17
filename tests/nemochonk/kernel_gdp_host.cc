// CPU checks of the scalar oracle, including cases with a closed-form answer.
#include "kernel_gdp_ref.h"

#include <cstdio>
#include <stdexcept>

namespace r = gdp_reference;

static void near(float actual, double expected) {
  if (!(std::abs(actual - expected) < 2e-6)) {
    std::fprintf(stderr, "got %.9g, expected %.9g\n", actual, expected);
    throw std::runtime_error("GDP scalar fixture");
  }
}

int main() {
  r::Weights weights;
  r::Inputs in(2);
  r::State state;
  r::Floats y(r::Output);
  std::fill(weights.norm.begin(), weights.norm.end(), r::bf16(2));
  // Zero keys must leave exactly one factor of 1/2, not three factors.
  std::fill(state.matrix.begin(), state.matrix.end(), 2.f);
  state.history[0] = 3.f;
  state.history[r::Channels] = 4.f;
  state.history[2 * r::Channels] = 5.f;
  in.qkv_gate[0] = 6.f;
  r::step(weights, in, 0, state, y.data());
  for (float x : state.matrix) near(x, 1);
  for (float x : y) near(x, 0);
  near(state.history[0], 4);
  near(state.history[r::Channels], 5);
  near(state.history[2 * r::Channels], 6);

  // One query coordinate, three updates of one coordinate, one nonzero gate.
  // Q uses the oldest of the three raw inputs. The keys use the current row.
  weights.filter[0] = r::bf16(1);
  float* row = in.qkv_gate.data() + in.qkv_stride;
  for (int j = 0; j < 3; ++j) {
    int key = 3072 + j * 128, value = 12288 + j * 64;
    row[key] = 1.f;
    row[value] = float(j + 1);
    weights.filter[4 * key + 3] = weights.filter[4 * value + 3] = r::bf16(1);
  }
  row[16896] = -1.f;
  r::step(weights, in, 1, state, y.data());
  auto silu = [](double x) { return x / (1 + std::exp(-x)); };
  auto unit = [](double x) { return x / std::sqrt(x * x + 1e-6); };
  const double k = unit(silu(1));
  const double keep = 1 - 0.5 * k * k;
  const double answer = 0.5 * keep * keep * keep + 0.5 * k *
                        (silu(1) * keep * keep + silu(2) * keep + silu(3));
  near(state.matrix[0], answer);
  near(state.matrix[1], 0.5);
  const double gated = answer * unit(silu(4)) / std::sqrt(128.) * silu(-1);
  near(y[0], 2 * gated / std::sqrt(gated * gated / 64 + 1e-5));
  for (int i = 1; i < r::Output; ++i) near(y[i], 0);

  // For zero logits: write = 1, keep = 0.95, and each read weight = 0.5.
  r::WideFixture residual(1);
  std::fill(residual.norm.begin(), residual.norm.end(), r::bf16(0.5f));
  std::fill(residual.streams.begin(), residual.streams.end(), 2.f);
  residual.update[13] = -3.f;
  residual.extra[13] = 0.1f;
  r::wide(residual, true, true, true);
  for (int s = 0; s < 3; ++s) near(residual.streams[s * 3072 + 13], -1);
  const double rms = std::sqrt((2.85 * 2.85 * 3071 + 1.5 * 1.5) / 3072 + 1e-5);
  near(residual.first[13], -0.75 / rms);
  near(residual.first[14], 1.425 / rms);
  std::puts("PASS GDP scalar: history, decay, Householder order, query scale, SiLU gate, grouped RMS, wide residual");
}
