// Link with engine/model/nemochonk/gdp.hip. Compare every output and the entire recurrent state.
#include "../../engine/model/nemochonk/gdp.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>

using namespace crucible::nemochonk;

namespace {
struct Projections {
  float q[3072], k[9216], v[4608], gate[1536], decay[24], beta[72];
};
struct Weights {
  uint16_t qc[3072 * 4], kc[9216 * 4], vc[4608 * 4], a_log[24], dt_bias[24], norm[1536];
};
struct Result {
  float state[gdp_state_bytes() / sizeof(float)], y[1536];
};
struct Data {
  Projections x;
  Weights w;
  Result result;
};

void check(hipError_t status) {
  if (status != hipSuccess) {
    std::fprintf(stderr, "GDP test: %s\n", hipGetErrorString(status));
    std::exit(1);
  }
}

void step(decltype(&cpu_gdp) op, Data* d) {
  op(d->result.y, d->x.q, d->x.k, d->x.v, d->x.gate, d->x.decay, d->x.beta, d->w.qc, d->w.kc,
     d->w.vc, d->w.a_log, d->w.dt_bias, d->w.norm, d->result.state, nullptr);
}

void weights(Weights& w) {
  std::mt19937 rng(17);
  std::uniform_real_distribution<float> sample(-0.5f, 0.5f);
  auto fill = [&](auto& a, float shift = 0) {
    for (auto& x : a) x = std::bit_cast<uint32_t>(sample(rng) + shift) >> 16;
  };
  fill(w.qc);
  fill(w.kc);
  fill(w.vc);
  fill(w.a_log);
  fill(w.dt_bias, -1);
  fill(w.norm, 1);
}

void inputs(Projections& x, int token) {
  std::mt19937 rng(900 + token);
  std::uniform_real_distribution<float> sample(-1, 1);
  auto fill = [&](auto& a) {
    for (auto& v : a) v = sample(rng);
  };
  fill(x.q);
  fill(x.k);
  fill(x.v);
  fill(x.gate);
  fill(x.decay);
  fill(x.beta);
  // A zero Q/K head exercises both L2 and RMS epsilon. Extreme gates must stay finite.
  std::fill_n(x.q, 128, 0.0f);
  std::fill_n(x.k, 3 * 128, 0.0f);
  x.decay[1] = 100;
  x.decay[2] = -100;
  x.beta[13] = -100;
  x.beta[14] = 100;
}

template <size_t N>
float compare(int token, const char* label, const float (&cpu)[N], const float (&gpu)[N]) {
  float peak = 0;
  for (size_t i = 0; i < N; ++i) {
    const float error = std::abs(cpu[i] - gpu[i]);
    if (!(error <= 1e-5f)) {
      std::fprintf(stderr, "token %d, %s[%zu]: CPU %.9g GPU %.9g\n", token, label, i, cpu[i], gpu[i]);
      std::exit(1);
    }
    peak = std::max(peak, error);
  }
  return peak;
}
}  // namespace

int main() {
  auto host = std::make_unique<Data>();
  auto actual = std::make_unique<Result>();
  auto saved = std::make_unique<Result[]>(4);
  weights(host->w);
  Data* device = nullptr;
  check(hipMalloc(&device, sizeof(Data)));
  check(hipMemcpy(device, host.get(), sizeof(Data), hipMemcpyHostToDevice));
  float y_error = 0, state_error = 0;
  for (int t = 0; t < 8; ++t) {
    inputs(host->x, t);
    check(hipMemcpy(&device->x, &host->x, sizeof(Projections), hipMemcpyHostToDevice));
    step(gpu_gdp, device);
    step(cpu_gdp, host.get());
    check(hipMemcpy(actual.get(), &device->result, sizeof(Result), hipMemcpyDeviceToHost));
    state_error = std::max(state_error, compare(t, "state", host->result.state, actual->state));
    y_error = std::max(y_error, compare(t, "output", host->result.y, actual->y));
    constexpr size_t history = 24 * 64 * 128;
    if (std::memcmp(actual->state + history, host->result.state + history,
                    gdp_state_bytes() - history * sizeof(float)) != 0) {
      std::fprintf(stderr, "token %d: GPU projection history differs\n", t);
      check(hipFree(device));
      return 1;
    }
    if (t >= 4) saved[t - 4] = *actual;
  }

  // Roll back three rejected tokens. Restore only the layer state, not inputs or outputs.
  check(hipMemcpy(device->result.state, saved[0].state, gdp_state_bytes(), hipMemcpyHostToDevice));
  for (int t = 5; t < 8; ++t) {
    inputs(host->x, t);
    check(hipMemcpy(&device->x, &host->x, sizeof(Projections), hipMemcpyHostToDevice));
    step(gpu_gdp, device);
    check(hipMemcpy(actual.get(), &device->result, sizeof(Result), hipMemcpyDeviceToHost));
    if (std::memcmp(actual.get(), &saved[t - 4], sizeof(Result)) != 0) {
      std::fprintf(stderr, "token %d: replay changed the GPU result\n", t);
      check(hipFree(device));
      return 1;
    }
  }
  check(hipFree(device));
  std::printf("GDP GPU: max absolute error output %.9g, state %.9g; replay bit-exact\n", y_error, state_error);
}
