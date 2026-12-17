#pragma once

// Scalar FP32 oracle. This file deliberately has no HIP or engine dependencies.
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

namespace gdp_reference {

using Floats = std::vector<float>;
using Bfloats = std::vector<uint16_t>;
constexpr int Heads = 24, K = 128, V = 64, Updates = 3, Width = 3072;
constexpr int Channels = 16896, Output = 1536, Matrix = 196608;

inline uint16_t bf16(float x) {
  auto bits = std::bit_cast<uint32_t>(x);
  return uint16_t((bits + 0x7fff + ((bits >> 16) & 1)) >> 16);
}
inline float unpack(uint16_t x) { return std::bit_cast<float>(uint32_t(x) << 16); }

struct Weights {
  Bfloats filter = Bfloats(Channels * 4);
  Bfloats norm = Bfloats(Output);
  Floats a_log = Floats(Heads), bias = Floats(Heads);
};

struct State {
  Floats matrix = Floats(Matrix);
  Floats history = Floats(3 * Channels);
};

struct Inputs {
  int qkv_stride, logit_stride, output_stride;
  Floats qkv_gate, decay_beta;
  explicit Inputs(int rows, int pad = 0)
      : qkv_stride(18432 + pad), logit_stride(96 + pad), output_stride(Output + pad),
        qkv_gate(rows * qkv_stride), decay_beta(rows * logit_stride) {}
};

inline float sigmoid(float x) { return 1.f / (1.f + std::exp(-x)); }

// Compensated FP32 sums avoid making a 3072-term serial sum the error floor.
template <typename F>
inline float sum(int n, F term) {
  float acc = 0, carry = 0;
  for (int i = 0; i < n; ++i) {
    float a = term(i) - carry;
    float next = acc + a;
    carry = (next - acc) - a;
    acc = next;
  }
  return acc;
}

inline float dot(const float* x, const float* y, int n) {
  return sum(n, [=](int i) { return x[i] * y[i]; });
}

inline void normalize(float* x) {
  float length = std::sqrt(dot(x, x, K) + 1e-6f);
  for (int i = 0; i < K; ++i) x[i] /= length;
}

inline void step(const Weights& w, const Inputs& in, int row, State& s, float* out) {
  const float* raw = in.qkv_gate.data() + row * in.qkv_stride;
  const float* logits = in.decay_beta.data() + row * in.logit_stride;
  Floats filtered(Channels);
  for (int i = 0; i < Channels; ++i) {
    float x = 0;
    for (int t = 0; t < 4; ++t) {
      float sample = t == 3 ? raw[i] : s.history[t * Channels + i];
      x = std::fma(sample, unpack(w.filter[i * 4 + t]), x);
    }
    filtered[i] = x * sigmoid(x);
  }
  std::memmove(s.history.data(), s.history.data() + Channels, 2 * Channels * sizeof(float));
  std::copy_n(raw, Channels, s.history.begin() + 2 * Channels);
  for (int h = 0; h < Heads; ++h) {
    float* matrix = s.matrix.data() + h * V * K;
    float t = logits[h] + w.bias[h];
    float softplus = t > 20 ? t : std::log1p(std::exp(t));
    float decay = std::exp(-std::exp(w.a_log[h]) * softplus);
    for (int i = 0; i < V * K; ++i) matrix[i] *= decay;
    for (int j = 0; j < Updates; ++j) {
      int u = h * Updates + j;
      float* key = filtered.data() + 3072 + u * K;
      const float* value = filtered.data() + 12288 + u * V;
      normalize(key);
      float beta = sigmoid(logits[Heads + u]);
      for (int v = 0; v < V; ++v) {
        float* m = matrix + v * K;
        float diff = beta * (value[v] - dot(m, key, K));
        for (int i = 0; i < K; ++i) m[i] = std::fma(key[i], diff, m[i]);
      }
    }
    float* q = filtered.data() + h * K;
    normalize(q);
    float* result = out + h * V;
    for (int i = 0; i < V; ++i) {
      float z = raw[Channels + h * V + i];
      result[i] = dot(matrix + i * K, q, K) / std::sqrt(float(K)) * (z * sigmoid(z));
    }
    float rms = std::sqrt(dot(result, result, V) / V + 1e-5f);
    for (int i = 0; i < V; ++i) result[i] = result[i] / rms * unpack(w.norm[h * V + i]);
  }
}

struct WideFixture {
  explicit WideFixture(int rows)
      : streams(rows * 3 * Width), update(rows * Width), extra(rows * Width),
        first(rows * Width), second(rows * Width) {}
  Floats streams, update, extra, first, second;
  Bfloats norm = Bfloats(Width), norm2 = Bfloats(Width);
  Floats read = Floats(3), read2 = Floats(3), write = Floats(3), retention = Floats(3);
};

inline void wide(WideFixture& x, bool write, bool extra, bool two_reads) {
  int rows = int(x.update.size() / Width);
  for (int row = 0; row < rows; ++row) {
    float* streams = x.streams.data() + row * 3 * Width;
    if (write) {
      for (int s = 0; s < 3; ++s) {
        float keep = 1.f - .1f * sigmoid(-x.retention[s]);
        float insert = 2 * sigmoid(x.write[s]);
        for (int i = 0; i < Width; ++i) {
          int p = row * Width + i;
          float update = x.update[p] + (extra ? x.extra[p] : 0.f);
          float& value = streams[s * Width + i];
          value = std::fma(insert, update, keep * value);
        }
      }
    }
    auto read = [&](const Floats& logits, const Bfloats& norm, Floats& result) {
      float* y = result.data() + row * Width;
      std::fill_n(y, Width, 0.f);
      for (int s = 0; s < 3; ++s)
        for (int i = 0; i < Width; ++i)
          y[i] = std::fma(sigmoid(logits[s]), streams[s * Width + i], y[i]);
      float rms = std::sqrt(dot(y, y, Width) / Width + 1e-5f);
      for (int i = 0; i < Width; ++i) y[i] = y[i] / rms * unpack(norm[i]);
    };
    read(x.read, x.norm, x.first);
    if (two_reads) read(x.read2, x.norm2, x.second);
  }
}

struct Random {
  std::mt19937 gen{0xa00b71};
  void fill(Floats& v, float low, float high) {
    std::uniform_real_distribution<float> dist(low, high);
    for (float& x : v) x = dist(gen);
  }
  void fill(Bfloats& v, float low, float high) {
    std::uniform_real_distribution<float> dist(low, high);
    for (auto& x : v) x = bf16(dist(gen));
  }
  void init(Weights& w, Inputs& in, State& s) {
    fill(w.filter, -0.8f, 0.8f);
    fill(w.norm, 0.5f, 1.25f);
    fill(w.a_log, -3, 0.5f);
    fill(w.bias, -1, 2);
    fill(s.matrix, -0.15f, 0.15f);
    fill(s.history, -1, 1);
    fill(in.qkv_gate, -1, 1);
    fill(in.decay_beta, -4, 4);
  }
  void init(WideFixture& v) {
    for (auto* x : {&v.streams, &v.update, &v.extra}) fill(*x, -1, 1);
    for (auto* x : {&v.read, &v.read2, &v.write, &v.retention}) fill(*x, -3, 3);
    fill(v.norm, 0.5f, 1.25f);
    fill(v.norm2, 0.5f, 1.25f);
  }
};

}  // namespace gdp_reference
