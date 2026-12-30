#pragma once

#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace crucible::nemochonk {
namespace gdp_detail {

inline constexpr int heads = 24, updates = 3, key_dim = 128, value_dim = 64;
inline constexpr int q_size = heads * key_dim, k_size = q_size * updates, v_size = heads * updates * value_dim;
inline constexpr int channels = q_size + k_size + v_size, matrix_size = heads * value_dim * key_dim;
inline constexpr float q_scale = 0.08838834764831844f;  // 1 / sqrt(128)
inline constexpr float l2_eps = 1e-6f, rms_eps = 1e-5f;

inline float from_bf16(uint16_t bits) { return std::bit_cast<float>(uint32_t(bits) << 16); }

// Round each transcendental to FP32 from double. A one-ULP difference in
// expf can move an activation across a BF16 midpoint and change later tokens.
inline float exp32(float x) { return static_cast<float>(std::exp(double(x))); }
inline float silu(float x) { return x / (1.0f + exp32(-x)); }

// Round to nearest, ties to even. Keep NaNs from rounding into infinity or zero.
inline float round_bf16(float x) {
  const uint32_t bits = std::bit_cast<uint32_t>(x);
  if ((bits & 0x7fffffffu) > 0x7f800000u) return x;
  return from_bf16((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}

// Save the raw projection, not the filter result. Tap 3 multiplies this token.
inline float convolve(float x, const uint16_t* taps, float* history, int channels = gdp_detail::channels) {
  x = round_bf16(x);
  float sum = history[0] * from_bf16(taps[0]);
  sum = std::fma(history[channels], from_bf16(taps[1]), sum);
  sum = std::fma(history[2 * channels], from_bf16(taps[2]), sum);
  sum = std::fma(x, from_bf16(taps[3]), sum);
  history[0] = history[channels];
  history[channels] = history[2 * channels];
  history[2 * channels] = x;
  return round_bf16(silu(sum));
}

// Match the FP32 reduction tree of a wave32, both for norms and for state reads.
template <int width>
inline float gdp_dot(const float* x, const float* y) {
  static_assert(width % 32 == 0);
  float partial[32]{};
  for (int i = 0; i < width; ++i) partial[i % 32] = std::fma(x[i], y[i], partial[i % 32]);
  for (int stride = 16; stride; stride /= 2) {
    for (int i = 0; i < stride; ++i) partial[i] += partial[i + stride];
  }
  return partial[0];
}

}  // namespace gdp_detail

// One zero-initialized, float-aligned state per sequence and layer. Save the entire
// buffer for rollback: FP32 [24,64,128] and then raw [3,Q|K|V], oldest row first.
constexpr size_t gdp_state_bytes() noexcept {
  return sizeof(float) * (gdp_detail::matrix_size + 3 * gdp_detail::channels);
}
constexpr size_t gdp_scratch_bytes() noexcept { return 0; }

// One token between the input projections and wo. All arrays are dense and disjoint.
// q [24,128], k [24,3,128], v [24,3,64], gate and y [24,64], decay [24], beta [24,3].
// The BF16 filters have four taps per channel. A_log and dt_bias are per head,
// norm is [24,64]. Round projections, Conv+SiLU and the state readout to BF16.
// Keep the state matrix and y in FP32. The next linear rounds its input.
// The GPU entry uses device pointers and the default stream. Scratch can be null.
void gpu_gdp(float* y, const float* q, const float* k, const float* v, const float* gate, const float* decay,
             const float* beta, const uint16_t* qc, const uint16_t* kc, const uint16_t* vc,
             const uint16_t* a_log, const uint16_t* dt_bias, const uint16_t* norm, void* state, void* scratch);

template<int Heads, bool Bounded>
inline void cpu_gdp_heads(float* y, const float* q, const float* k, const float* v, const float* gate, const float* decay,
                    const float* beta, const uint16_t* qc, const uint16_t* kc, const uint16_t* vc,
                    const uint16_t* a_log, const uint16_t* dt_bias, const uint16_t* norm, void* state) {
  constexpr int q_size = Heads * 128, k_size = q_size * 3;
  constexpr int matrix_size = Heads * 64 * 128;
  constexpr int stride = q_size + k_size + Heads * 3 * 64;
  using namespace gdp_detail;
  auto* matrix = static_cast<float*>(state);
  auto* history = matrix + matrix_size;
  for (int h = 0; h < Heads; ++h) {
    // Each head has one query and three independently normalized keys.
    float qk[1 + updates][key_dim];
    for (int j = 0; j <= updates; ++j) {
      const int base = (j == 0 ? h : h * updates + j - 1) * key_dim;
      float* vec = qk[j];
      for (int i = 0; i < key_dim; ++i) {
        const int c = base + i;
        vec[i] = j == 0 ? convolve(q[c], qc + 4 * c, history + c, stride)
                        : convolve(k[c], kc + 4 * c, history + q_size + c, stride);
      }
      const float inv = 1.0f / std::sqrt(gdp_dot<key_dim>(vec, vec) + l2_eps);
      for (int i = 0; i < key_dim; ++i) vec[i] = vec[i] * inv * (j == 0 ? q_scale : 1.0f);
    }
    const float d = round_bf16(decay[h]) + from_bf16(dt_bias[h]);
    const float softplus = d > 20.0f ? d : static_cast<float>(std::log1p(double(exp32(d))));
    const float log_decay = -exp32(from_bf16(a_log[h])) * softplus;
    const float retention = exp32(Bounded ? std::max(log_decay, -20.f) : log_decay);
    float strength[updates];
    for (int u = 0; u < updates; ++u) {
      strength[u] = 1.0f / (1.0f + exp32(-round_bf16(beta[h * updates + u])));
    }

    // Decay once. Each delta reads the state left by the previous update.
    const int base = h * value_dim;
    for (int r = 0; r < value_dim; ++r) {
      float* row = matrix + (base + r) * key_dim;
      for (int i = 0; i < key_dim; ++i) row[i] *= retention;
      for (int u = 0; u < updates; ++u) {
        const int c = (h * updates + u) * value_dim + r;
        const float target = convolve(v[c], vc + 4 * c, history + q_size + k_size + c, stride);
        const float delta = strength[u] * (target - gdp_dot<key_dim>(row, qk[u + 1]));
        for (int i = 0; i < key_dim; ++i) row[i] = std::fma(delta, qk[u + 1][i], row[i]);
      }
      y[base + r] = round_bf16(gdp_dot<key_dim>(row, qk[0])) * silu(round_bf16(gate[base + r]));
    }
    // Mamba2 gates before the per-head RMS norm, not after it.
    const float inv = 1.0f / std::sqrt(gdp_dot<value_dim>(y + base, y + base) / value_dim + rms_eps);
    for (int r = 0; r < value_dim; ++r) y[base + r] = y[base + r] * inv * from_bf16(norm[base + r]);
  }
}

inline void cpu_gdp(float* y, const float* q, const float* k, const float* v, const float* gate, const float* decay,
                    const float* beta, const uint16_t* qc, const uint16_t* kc, const uint16_t* vc,
                    const uint16_t* a_log, const uint16_t* dt_bias, const uint16_t* norm, void* state, void* /*scratch*/) {
  cpu_gdp_heads<gdp_detail::heads,false>(y,q,k,v,gate,decay,beta,qc,kc,vc,a_log,dt_bias,norm,state);
}
}  // namespace crucible::nemochonk
