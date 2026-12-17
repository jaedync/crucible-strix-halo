#pragma once

// Scalar FP32 oracle. Read the specified wire offsets, not the device structs.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

namespace dsa_ref {

inline void check(bool ok, const char* what) {
  if (!ok) {
    std::fprintf(stderr, "DSA failed: %s\n", what);
    std::exit(1);
  }
}

inline constexpr float inf = std::numeric_limits<float>::infinity();

inline float fp8(uint8_t code) {
  static const auto table = [] {
    std::array<float, 256> a{};
    for (int i = 0; i < 256; ++i) {
      const int exponent = (i >> 3) & 15;
      const float m = (exponent ? 1.0f : 0.0f) + (i & 7) * 0.125f;
      const float x = (i & 127) == 127 ? std::numeric_limits<float>::quiet_NaN()
                                       : std::ldexp(m, std::max(1, exponent) - 7);
      a[i] = i & 128 ? -x : x;
    }
    return a;
  }();
  return table[code];
}

inline uint8_t encode(float value) {
  const float x = std::abs(value);
  int lo = 0, hi = 126;
  while (hi - lo > 1) {
    const int mid = (lo + hi) / 2;
    if (x > fp8(mid)) lo = mid;
    else hi = mid;
  }
  const float halfway = (fp8(lo) + fp8(hi)) / 2;
  const int code = x < halfway || (x == halfway && !(lo & 1)) ? lo : hi;
  return uint8_t((std::signbit(value) ? 128 : 0) | code);
}

inline float scale(float maximum) {
  const float quotient = maximum / 448.0f;
  if (quotient == 0) return 0;
  int e = 0;
  const float m = std::frexp(quotient, &e);
  return std::ldexp(1.0f, std::max(-126, e - int(m == 0.5f)));
}

inline float read(const uint8_t* p) {
  float x;
  std::memcpy(&x, p, 4);
  return x;
}

inline void write(uint8_t* p, float x) { std::memcpy(p, &x, 4); }

inline float pack(const float* x, uint8_t* dst) {
  float maximum = 0;
  for (int i = 0; i < 128; ++i) maximum = std::max(maximum, std::abs(x[i]));
  const float s = scale(maximum);
  for (int i = 0; i < 128; ++i) dst[i] = encode(s == 0 ? x[i] * 0.0f : x[i] / s);
  return s;
}

inline void pack_kv(const float* k, const float* v, uint8_t* row) {
  for (int g = 0; g < 4; ++g) {
    const float* src = (g < 2 ? k : v) + (g % 2) * 128;
    write(row + 512 + 4 * g, pack(src, row + g * 128));
  }
}

inline void pack_index_k(const float* k, uint8_t* pages, int position) {
  uint8_t* page = pages + (position / 64) * 8448;
  const int slot = position % 64;
  write(page + 8192 + 4 * slot, pack(k, page + slot * 128));
}

inline void pack_index_q(const float* q, const float* weights, uint8_t* row) {
  for (int h = 0; h < 4; ++h) {
    const float s = pack(q + 128 * h, row + 128 * h);
    write(row + 512 + 4 * h, weights[h] * s * float(1.0 / std::sqrt(512.0)));
  }
}

inline float score(const uint8_t* q, const uint8_t* pages, int position) {
  const uint8_t* page = pages + (position / 64) * 8448;
  const int slot = position % 64;
  const uint8_t* k = page + slot * 128;
  float s = 0;
  for (int h = 0; h < 4; ++h) {
    float dot = 0;
    for (int d = 0; d < 128; ++d) dot += fp8(q[h * 128 + d]) * fp8(k[d]);
    s += read(q + 512 + 4 * h) * std::max(0.0f, dot);
  }
  return s * read(page + 8192 + slot * 4);
}

// Resolve ties by position. Return the selected set in cache order, then -1.
inline std::vector<int> select(const float* scores, int visible, int k) {
  std::vector<int> ids;
  for (int i = 0; i < visible; ++i) {
    if (std::isfinite(scores[i])) ids.push_back(i);
  }
  std::sort(ids.begin(), ids.end(), [&](int a, int b) {
    return scores[a] == scores[b] ? a < b : scores[a] > scores[b];
  });
  if (int(ids.size()) > k) ids.resize(k);
  std::sort(ids.begin(), ids.end());
  ids.resize(k, -1);
  return ids;
}

// Neumaier addition. Track the residual of each rounded FP32 addition separately.
inline void add(float term, float& sum, float& residual) {
  const float next = sum + term;
  residual += std::abs(sum) >= std::abs(term) ? (sum - next) + term : (term - next) + sum;
  sum = next;
}

// Compute a single full softmax over the selected rows. Do not use a split recurrence.
// The serial version also measures the error of an uncompensated FP32 reduction.
template <bool Compensated = false>
inline void attention(const float* q, const uint8_t* rows, const int* ids, int k,
                      int visible, float* out, float* lse) {
  std::vector<float> logits(k);
  for (int h = 0; h < 16; ++h) {
    float* y = out + h * 256;
    std::fill_n(y, 256, 0.0f);
    float maximum = -inf;
    for (int i = 0; i < k; ++i) {
      logits[i] = -inf;
      if (ids[i] < 0 || ids[i] >= visible) continue;
      const uint8_t* row = rows + ids[i] * 528;
      float dot = 0;
      for (int d = 0; d < 256; ++d) {
        const float key = fp8(row[d]) * read(row + 512 + 4 * (d / 128));
        dot = std::fma(q[h * 256 + d], key, dot);
      }
      logits[i] = dot / std::sqrt(256.0f);
      maximum = std::max(maximum, logits[i]);
    }
    lse[h] = inf;
    if (maximum == -inf) continue;
    float sum = 0, sum_residual = 0, residual[256] = {};
    for (int i = 0; i < k; ++i) {
      if (logits[i] == -inf) continue;
      const uint8_t* row = rows + ids[i] * 528;
      const float p = std::exp(logits[i] - maximum);
      if constexpr (Compensated) add(p, sum, sum_residual);
      else sum += p;
      for (int d = 0; d < 256; ++d) {
        const float v = fp8(row[256 + d]) * read(row + 520 + 4 * (d / 128));
        if constexpr (Compensated) {
          const float term = p * v;
          add(term, y[d], residual[d]);
          residual[d] += std::fma(p, v, -term);
        } else {
          y[d] = std::fma(p, v, y[d]);
        }
      }
    }
    sum += sum_residual;
    for (int d = 0; d < 256; ++d) y[d] = (y[d] + residual[d]) / sum;
    lse[h] = maximum + std::log(sum);
  }
}

// An independent check on the FP32 oracle. Update the FP64 maximum one row at a time.
inline void attention64(const float* q, const uint8_t* rows, const int* ids, int k,
                        int visible, float* out, float* lse) {
  for (int h = 0; h < 16; ++h) {
    double maximum = -inf, sum = 0, numerator[256] = {};
    for (int i = 0; i < k; ++i) {
      if (ids[i] < 0 || ids[i] >= visible) continue;
      const uint8_t* row = rows + ids[i] * 528;
      double dot = 0;
      for (int d = 0; d < 256; ++d) {
        dot += double(q[h * 256 + d]) * fp8(row[d]) * read(row + (d < 128 ? 512 : 516));
      }
      const double logit = dot / 16;
      const double m = std::max(maximum, logit);
      const double s = std::exp(maximum - m), p = std::exp(logit - m);
      sum = sum * s + p;
      for (int d = 0; d < 256; ++d) {
        numerator[d] = numerator[d] * s + p * fp8(row[256 + d]) * read(row + (d < 128 ? 520 : 524));
      }
      maximum = m;
    }
    for (int d = 0; d < 256; ++d) out[h * 256 + d] = sum ? float(numerator[d] / sum) : 0;
    lse[h] = sum ? float(maximum + std::log(sum)) : inf;
  }
}

}  // namespace dsa_ref
