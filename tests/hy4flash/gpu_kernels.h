// Single-row FP32 parity kernels. The scalar reductions keep a fixed order on Wave32.
#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include "../../engine/exl3/kernels/codebook.h"

namespace crucible::hy4flash::gpu {

__device__ inline int Lane() { return blockDim.x * blockIdx.x + threadIdx.x; }
__device__ inline float Logistic(float x) { return 1.f / (1.f + expf(-x)); }
__device__ inline float Inner(const float* a, const float* b, int n) {
  float sum = 0;
  for (int i = 0; i < n; ++i) sum += a[i] * b[i];
  return sum;
}
__device__ inline float Inv(const float* x, int n) {
  return 1.f / sqrtf(Inner(x, x, n) / n + 1e-5f);
}

__global__ void Project(const float* x, const float* weight, int in, int out, float* y) {
  const int i = Lane();
  if (i < out) y[i] = Inner(x, weight + i * in, in);
}

__global__ void Ihc(const float* streams, const float* fn, const float* base, const float* scale,
                    const float* branch, int d, float* out) {
  const int j = Lane();
  if (j >= d) return;
  const float inv = Inv(streams, 4 * d);
  float x = 0;
  for (int c = 0; c < 4; ++c) {
    const float pre = Inner(streams, fn + c * 4 * d, 4 * d) * inv;
    const float post = Inner(streams, fn + (c + 4) * 4 * d, 4 * d) * inv;
    x += (Logistic(pre * scale[0] + base[c]) + 1e-6f) * streams[c * d + j];
    const float gate = 2 * Logistic(post * scale[1] + base[c + 4]) + 1e-6f;
    out[(c + 1) * d + j] = streams[c * d + j] + gate * branch[j];
  }
  out[j] = x;
}

__device__ inline bool Ahead(float a, float b, int i, int j) {
  if (isnan(a) != isnan(b)) return isnan(b);
  if (isnan(a) || a == b) return i < j;
  return a > b;
}

__global__ void Route(const float* logits, const float* bias, int n, int top, int* ids) {
  const int i = Lane();
  if (i >= n) return;
  const float score = Logistic(logits[i]) + bias[i];
  int rank = 0;
  for (int j = 0; j < n; ++j) {
    const float other = Logistic(logits[j]) + bias[j];
    rank += Ahead(other, score, j, i);
  }
  if (rank < top) ids[rank] = i;
}

__global__ void RouteWeights(const float* logits, const int* ids, int top, float* weights) {
  const int i = Lane();
  if (i >= top) return;
  float sum = 0;
  for (int j = 0; j < top; ++j) sum += Logistic(logits[ids[j]]);
  weights[i] = Logistic(logits[ids[i]]) / (sum + 1e-20f) * 3.998f;
}

struct Feed {
  const float *gate, *up, *down;
  int in, mid, out;
};

__device__ inline float FeedChannel(Feed m, const float* x, int channel, int expert, bool routed) {
  float sum = 0;
  for (int i = 0; i < m.mid; ++i) {
    const size_t offset = (size_t(expert) * m.mid + i) * m.in;
    float gate = Inner(x, m.gate + offset, m.in);
    float up = Inner(x, m.up + offset, m.in);
    if (routed) {
      gate = fminf(10, gate);
      up = fminf(10, fmaxf(-10, up));
    }
    sum += (gate * Logistic(gate) * up) * m.down[(size_t(expert) * m.out + channel) * m.mid + i];
  }
  return sum;
}

__global__ void Experts(Feed m, const float* x, const int* ids, const float* weights, int top, float* y) {
  const int i = Lane();
  if (i >= m.out) return;
  float sum = 0;
  for (int r = 0; r < top; ++r) sum += weights[r] * FeedChannel(m, x, i, ids[r], true);
  y[i] = sum;
}

__global__ void Shared(Feed m, const float* x, float* y) {
  const int i = Lane();
  if (i < m.out) y[i] += FeedChannel(m, x, i, 0, false);
}

__global__ void Pool4(const float* values, const float* logits, const float* ape, int d, float* pooled) {
  const int i = Lane();
  if (i >= d) return;
  float peak = logits[i] + ape[i];
  for (int k = i + d; k < 4 * d; k += d) peak = fmaxf(peak, logits[k] + ape[k]);
  float sum = 0, denom = 0;
  for (int k = i; k < 4 * d; k += d) {
    const float w = expf(logits[k] + ape[k] - peak);
    sum += w * values[k];
    denom += w;
  }
  pooled[i] = sum / denom;
}

__global__ void Scores(const float* q, const float* keys, const float* weights, int d, int heads,
                       int groups, float* scores) {
  const int i = Lane();
  if (i >= groups) return;
  float sum = 0;
  for (int h = 0; h < heads; ++h) sum += weights[h] * fmaxf(0, Inner(q + h * d, keys + i * d, d));
  scores[i] = sum / sqrtf(float(heads * d));
}

__global__ void Select(const float* scores, int pos, int budget, int* ids) {
  const int i = Lane(), own = pos / 4;
  if (i > own) return;
  int rank = 0;
  if (i == own) rank = min(own, budget - 1);
  else {
    const float s = scores[i];
    for (int j = 0; j < own; ++j) rank += Ahead(scores[j], s, j, i);
    if (rank >= budget - 1) return;
  }
  for (int t = 0; t < 4 && i * 4 + t <= pos; ++t) ids[rank * 4 + t] = i * 4 + t;
}

struct MlaShape { int heads, nope, rope, values, rank; };

// Absorb the non-rotary key projection into Q. Only the compressed KV and rotary tail are resident.
__device__ inline float AttentionLogit(MlaShape s, const float* q, const float* kv, const float* w) {
  float score = Inner(q + s.nope, kv + s.rank, s.rope);
  for (int r = 0; r < s.rank; ++r) {
    float absorbed = 0;
    for (int i = 0; i < s.nope; ++i) absorbed += q[i] * w[i * s.rank + r];
    score += absorbed * kv[r];
  }
  return score / sqrtf(float(s.nope + s.rope));
}

__global__ void Attend(MlaShape s, const float* q, const float* cache, const float* kvb, const float* sink,
                       const float* gates, const int* selected, int count, int pos, float* out) {
  const int i = Lane(), h = i / s.values;
  if (h >= s.heads) return;
  const float* w = kvb + h * (s.nope + s.values) * s.rank;
  float peak = sink[h], denom = 1, sum = 0;
  const int window = min(pos + 1, 512);
  for (int j = 0; j < (selected ? count : window); ++j) {
    const int token = selected ? selected[j] : pos + 1 - window + j;
    const float* kv = cache + token * (s.rank + s.rope);
    const float score = AttentionLogit(s, q + h * (s.nope + s.rope), kv, w);
    const float next = fmaxf(score, peak);
    const float old = expf(peak - next), prob = expf(score - next);
    sum = sum * old + prob * Inner(kv, w + (s.nope + i % s.values) * s.rank, s.rank);
    denom = denom * old + prob;
    peak = next;
  }
  out[i] = sum / denom * Logistic(gates[i]);
}

__global__ void Hash(const int* history, const int32_t* map, const int64_t* primes,
                     const uint64_t* mult, uint64_t* ids) {
  const int h = Lane();
  if (h >= 16) return;
  uint64_t mix = mult[0] * map[history[0]] ^ mult[1] * map[history[1]];
  if (h >= 8) mix ^= mult[2] * map[history[2]];
  uint64_t base = 0;
  for (int i = 0; i < h; ++i) base += primes[i];
  ids[h] = base + mix % primes[h];
}

__device__ inline float Mul1(uint32_t state) {
  const uint32_t prod = state * kMul1;
  const auto b = (prod & 255) + ((prod >> 8) & 255) + ((prod >> 16) & 255) + (prod >> 24);
  const float inv = __half2float(__ushort_as_half(0x1eee));
  const float bias = __half2float(__ushort_as_half(0xc931));
  return __half2float(__float2half(fmaf(1024.f + b, inv, bias)));
}

__global__ void Gather(const uint16_t* table, const uint64_t* ids, const float* biases, bool packed, float* out) {
  const int h = blockIdx.x, i = threadIdx.x;
  if (h >= 16 || i >= 96) return;
  const uint16_t* row = table + ids[h] * (packed ? 25 : 96);
  if (!packed) {
    out[h * 96 + i] = __uint_as_float(uint32_t(row[i]) << 16);
    return;
  }
  const int word = i / 4;
  const uint32_t pair = (uint32_t(row[1 + word]) << 16) | row[1 + (word + 23) % 24];
  uint32_t state = 0;
  for (int j = 0; j < 4; ++j) state |= ((pair >> (16 + 4 * (i % 4 - j))) & 15) << (4 * j);
  out[h * 96 + i] = Mul1(state) * __half2float(__ushort_as_half(row[0])) + biases[h * 96 + i];
}

__global__ void Fuse012(const float* seed, const float* mask, const float* hidden, const float* en,
                        const float* hn, const float* eh, const float* gates, int d, float* out) {
  const int i = Lane();
  if (i >= 7 * d) return;
  float value = i < d ? seed[i] : mask[i % d];
  if (i < 3 * d) {
    const float* w = eh + (i % d) * 2 * d;
    const float a = Inv(seed, d), b = Inv(hidden, d);
    float fused = 0;
    for (int j = 0; j < d; ++j) fused += w[j] * (seed[j] * a * en[j]);
    for (int j = 0; j < d; ++j) fused += w[j + d] * (hidden[j] * b * hn[j]);
    value += gates[i] * fused;
  }
  out[i] = value;
}

__global__ void ConcatNorm(const float* h, const float* prev, const float* hn, const float* en, int d, float* out) {
  const int i = Lane();
  if (i >= 2 * d) return;
  const float* x = i < d ? h : prev;
  out[i] = x[i % d] * Inv(x, d) * (i < d ? hn : en)[i % d];
}

__global__ void LowRank(Feed m, const float* x, float scale, float* low) {
  const int i = Lane();
  if (i < m.out) low[i] = FeedChannel(m, x, i, 0, false) * scale;
}

__global__ void Correct(const float* logits, const float* low, const float* h, const float* out_proj,
                        const float* confidence, float bias, int d, int vocab, float* out) {
  const int i = Lane();
  if (i < vocab) out[i] = logits[i] + Inner(out_proj + i * 128, low, 128);
  if (i == vocab) out[i] = bias + Inner(h, confidence, d) + Inner(low, confidence + d, 128);
}

}  // namespace crucible::hy4flash::gpu
