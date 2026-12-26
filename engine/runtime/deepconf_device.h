// Shared by CPU reference tests and HIP heads. No model or engine dependencies.
#pragma once
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>

#if defined(__HIP__)
#include <hip/hip_runtime.h>
#define DEEPCONF_HD __host__ __device__
#else
#define DEEPCONF_HD
#endif

namespace crucible {

// log_z is relative to max_logit. With fewer than 20 finite logits the sum
// represents 20 times their mean log probability. Only an empty row has NaN log_z.
struct alignas(16) DeepConfRow {
  float log_z, top20_logp_sum, entropy, max_logit;
};
static_assert(sizeof(DeepConfRow) == 16);

namespace deepconf {
inline constexpr int kTop = 20;
inline constexpr int kTile = 1024;
inline constexpr int kThreads = 256;
inline constexpr int kMaxVocab = kTile * kThreads;
// The final reduction assigns one tile per thread. The host retry mask has 32 bits.
constexpr bool ValidShape(int vocab, int rows) {
  return vocab > 0 && vocab <= kMaxVocab && rows > 0 && rows <= 32;
}

// z = sum exp(x-m), w = sum (m-x) exp(x-m). Zero mass is the identity.
template <class T>
struct Moments {
  T m, z, w;

  DEEPCONF_HD Moments At(T peak) const {
    if (!z) return {peak, 0, 0};
    const T d = peak - m;
    // Very distant finite logits can overflow the float subtraction.
    if (d >= T(32)) return {peak, 0, 0};
    const T scale = std::exp(-d);
    return {peak, z * scale, (w + d * z) * scale};
  }

  DEEPCONF_HD Moments Merge(Moments b) const {
    if (!z) return b;
    if (!b.z) return *this;
    const T peak = m > b.m ? m : b.m;
    const auto x = At(peak), y = b.At(peak);
    return {peak, x.z + y.z, x.w + y.w};
  }

  DEEPCONF_HD Moments Stein(T variance) const {
    const T scale = std::exp(T(-0.5) * variance);
    return {m, z * scale, (w + variance * z) * scale};
  }
};

DEEPCONF_HD inline bool NeedsExact(double tail, double total) {
  return !(total > 0 && tail >= 0 && tail <= 0.15 * total);
}
#undef DEEPCONF_HD

// top[0] is also the origin of the two sums. A negative ID preserves the
// sampler's NaN/+Inf failure independently of the finite-only score.
struct alignas(16) TileSummary {
  float top[kTop];
  float z, w;
  int id, count;
};
static_assert(sizeof(TileSummary) == 96);

constexpr int Tiles(int vocab) { return (vocab + kTile - 1) / kTile; }

// Token IDs use fewer than 19 bits. Carry the retry flag in the existing
// ID transfer and strip it before validation, never changing the draw.
inline constexpr int kRetry = 1 << 30;
inline bool Fallback(int id) { return id >= 0 && (id & kRetry); }

#if defined(__HIP__)
// While screening, the exact tiles index rescored blocks. The other blocks
// contribute corrected mass and entropy, never a token ID or a top-20 logit.
struct Tail {
  Moments<float>* blocks;
  int stride;
  float* fractions;
};

__device__ inline float Max32(float x) {
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) x = fmaxf(x, __shfl_xor(x, d));
  return x;
}

template <class T>
__device__ inline T Sum32(T x) {
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) x += __shfl_xor(x, d);
  return x;
}

__device__ inline int Min32(int x) {
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) x = min(x, __shfl_xor(x, d));
  return x;
}

inline constexpr int kWaves = kThreads / 32;
inline constexpr int kNoId = 0x7fffffff;

// Remove exactly one occurrence per round, including ties within one lane.
__device__ inline void Peel(float a, float b, float c, float d, float* list) {
  const int lane = threadIdx.x & 31;
#pragma unroll 1
  for (int j = 0; j < kTop; ++j) {
    const float v = fmaxf(fmaxf(a, b), fmaxf(c, d));
    const float best = Max32(v);
    const bool pop = lane == __ffs(unsigned(__ballot(v == best))) - 1;
    if (!lane) list[j] = best;
    const bool cut_a = pop && a == best;
    const bool cut_b = pop && !cut_a && b == best;
    const bool cut_c = pop && !cut_a && !cut_b && c == best;
    a = cut_a ? -INFINITY : a;
    b = cut_b ? -INFINITY : b;
    c = cut_c ? -INFINITY : c;
    d = pop && !cut_a && !cut_b && !cut_c ? -INFINITY : d;
  }
}

// One lane per sorted list, either a wave in LDS or a tile in global memory.
__device__ inline void MergeLists(const float* list, float* result) {
  const int lane = threadIdx.x & 31;
  int pos = 0;
  float v = list ? list[0] : -INFINITY;
#pragma unroll 1
  for (int j = 0; j < kTop; ++j) {
    const float best = Max32(v);
    if (!lane) result[j] = best;
    if (lane == __ffs(unsigned(__ballot(v == best))) - 1 && list && j + 1 < kTop) v = list[++pos];
  }
}

using WaveTile = TileSummary;

__device__ inline void Accumulate(float x, float peak, float& z, float& w) {
  const float d = peak - x;
  if (d < 32.0f) {
    const float e = expf(-d);
    z += e;
    w += d * e;
  }
}

template <bool Screen>
__device__ inline float ReadLogit(const float* row, int i, int n, const int* chosen, int& id,
                                 float& best, int& count, bool& bad) {
  if (i >= n) return -INFINITY;
  int token = i;
  if constexpr (Screen) {
    const int block = chosen[i / 128];
    if (block < 0) return -INFINITY;
    token = block * 128 + i % 128;
  }
  const float x = row[i];
  bad |= !(x < INFINITY);
  if (!isfinite(x)) return -INFINITY;
  ++count;
  if (x > best || (x == best && token < id)) id = token;
  best = fmaxf(best, x);
  return x;
}

// Four coalesced scalar loads per lane. The only indexed top-20 storage is
// shared across a wave, never a dynamically indexed per-thread array.
template <bool Screen>
__global__ void __launch_bounds__(kThreads) DeepConfTileReduceKernel(
    const float* logits, int n, TileSummary* tiles, const int* chosen, Tail tail) {
  __shared__ WaveTile waves[kWaves];
  const int r = blockIdx.y, lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
  const int start = blockIdx.x * kTile + threadIdx.x;
  const float* row = logits + size_t(r) * n;
  if constexpr (Screen) {
    chosen += r * (n / 128);
    // Exclude the selected blocks before the tail reduction in the next launch.
    if (start < n / 128 && chosen[start] >= 0) tail.blocks[r * tail.stride + chosen[start]] = {};
  }
  int id = kNoId, count = 0;
  bool bad = false;
  float best = -INFINITY;
  auto load = [&](int j) { return ReadLogit<Screen>(row, start + j * kThreads, n, chosen, id, best, count, bad); };
  const float a = load(0), b = load(1), c = load(2), d = load(3);
  const float m = Max32(best);
  float z = 0, w = 0;
  Accumulate(a, m, z, w);
  Accumulate(b, m, z, w);
  Accumulate(c, m, z, w);
  Accumulate(d, m, z, w);
  id = Min32(bad ? -1 : best == m ? id : kNoId);
  count = Sum32(count);
  z = Sum32(z);
  w = Sum32(w);
  if (!lane) {
    waves[wave].id = id;
    waves[wave].count = count;
    waves[wave].z = z;
    waves[wave].w = w;
  }
  Peel(a, b, c, d, waves[wave].top);
  __syncthreads();
  if (wave) return;
  TileSummary& tile = tiles[r * gridDim.x + blockIdx.x];
  const auto* part = lane < kWaves ? &waves[lane] : nullptr;
  const float peak = Max32(part ? part->top[0] : -INFINITY);
  const Moments<float> local = part ? Moments<float>{part->top[0], part->z, part->w} : Moments<float>{};
  const auto shifted = local.At(peak);
  z = Sum32(shifted.z);
  w = Sum32(shifted.w);
  id = Min32(part && (part->id < 0 || local.m == peak) ? part->id : kNoId);
  count = Sum32(part ? part->count : 0);
  if (!lane) {
    tile.z = z;
    tile.w = w;
    tile.id = id;
    tile.count = count;
  }
  MergeLists(part ? part->top : nullptr, tile.top);
}

struct WaveResult {
  double z, w, tail;
  float top[kTop];
  int id, count;
};

__device__ inline DeepConfRow MakeRow(const float* top, int count, double z, double w) {
  if (!count) return {NAN, 0, 0, -INFINITY};
  const double log_z = log(z);
  const int n = min(count, kTop);
  double gaps = 0;
#pragma unroll 1
  for (int i = 0; i < n; ++i) gaps += double(top[0]) - double(top[i]);
  return {float(log_z), float(-kTop * (log_z + gaps / n)), float(fmax(0.0, log_z + w / z)), top[0]};
}

template <bool Screen>
__global__ void __launch_bounds__(kThreads) DeepConfFinalizeKernel(
    const TileSummary* tiles, int groups, DeepConfRow* rows, int* ids, Tail tail) {
  __shared__ WaveResult waves[kWaves];
  __shared__ float maxima[kWaves], top[kTop];
  const int r = blockIdx.x, t = threadIdx.x, lane = t & 31, wave = t >> 5;
  const TileSummary* tile = t < groups ? &tiles[r * groups + t] : nullptr;
  const float m = tile ? tile->top[0] : -INFINITY;
  const float wave_max = Max32(m);
  if (!lane) maxima[wave] = wave_max;
  __syncthreads();
  const float peak = Max32(lane < kWaves ? maxima[lane] : -INFINITY);
  const int id = Min32(tile && (tile->id < 0 || m == peak) ? tile->id : kNoId);
  const int count = Sum32(tile ? tile->count : 0);
  const Moments<double> local = tile ? Moments<double>{m, tile->z, tile->w} : Moments<double>{};
  const auto exact = local.At(peak);
  double rest = 0, extra = 0;
  if constexpr (Screen) {
    for (int i = t; i < tail.stride; i += kThreads) {
      const auto block = tail.blocks[r * tail.stride + i].At(peak);
      rest += block.z;
      extra += block.w;
    }
  }
  const double z = Sum32(exact.z + rest), w = Sum32(exact.w + extra);
  rest = Sum32(rest);
  if (!lane) {
    waves[wave].z = z;
    waves[wave].w = w;
    waves[wave].tail = rest;
    waves[wave].id = id;
    waves[wave].count = count;
  }
  MergeLists(tile ? tile->top : nullptr, waves[wave].top);
  __syncthreads();
  if (wave) return;
  const auto* part = lane < kWaves ? &waves[lane] : nullptr;
  const int winner = Min32(part ? part->id : kNoId);
  const int total = Sum32(part ? part->count : 0);
  const double mass = Sum32(part ? part->z : 0.0);
  const double weight = Sum32(part ? part->w : 0.0);
  const double omitted = Sum32(part ? part->tail : 0.0);
  MergeLists(part ? part->top : nullptr, top);
  if (lane) return;
  int token = winner == kNoId ? (Screen ? -1 : 0) : winner;
  if constexpr (Screen) {
    if (tail.fractions) tail.fractions[r] = float(omitted / mass);
    if (token >= 0 && (!isfinite(mass) || !isfinite(weight) || NeedsExact(omitted, mass))) token |= kRetry;
  }
  if (ids) ids[r] = token;
  rows[r] = MakeRow(top, total, mass, weight);
}

inline void Launch(const float* logits, int vocab, int rows, TileSummary* tiles, DeepConfRow* out,
                   int* ids, hipStream_t stream = nullptr, const int* chosen = nullptr, Tail tail = {}) {
  if (!ValidShape(vocab, rows) || !logits || !tiles || !out ||
      (chosen && (!tail.blocks || vocab % 128 || tail.stride < vocab / 128 || tail.stride > kMaxVocab / 128)))
    throw std::invalid_argument("invalid DeepConf launch");
  const dim3 grid(Tiles(vocab), rows);
  if (chosen) {
    DeepConfTileReduceKernel<true><<<grid, kThreads, 0, stream>>>(logits, vocab, tiles, chosen, tail);
    DeepConfFinalizeKernel<true><<<rows, kThreads, 0, stream>>>(tiles, grid.x, out, ids, tail);
  } else {
    DeepConfTileReduceKernel<false><<<grid, kThreads, 0, stream>>>(logits, vocab, tiles, nullptr, {});
    DeepConfFinalizeKernel<false><<<rows, kThreads, 0, stream>>>(tiles, grid.x, out, ids, {});
  }
}
#endif

}  // namespace deepconf
}  // namespace crucible
