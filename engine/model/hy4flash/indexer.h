// Hy4.1 compressed lightning indexer. Positions and page IDs are read on device,
// including on graph replay. Selection returns compact IDs in ascending token order.
#pragma once

#include "mrope.h"

namespace crucible::hy4flash {
namespace index_detail {

constexpr int kTail = kIdxGroup - 1, kPageGroups = 1 << kHy4FlashKvIndexShift;
constexpr int kFirstDraft = kSparseSource[kDraftSources[0]];
static_assert(kFirstDraft + kDflyLayers == kSparseLayers);
static_assert(kIdxGroup == 4 && kIdxDim == 128 && kIdxHeads == 16 && kPageGroups == 16);

__device__ inline int IndexSlot(const Hy4BatchPlan& b, int row) {
  return b.slots == 1 ? 0 : b.row_slot[row];
}

// Reject a stale graph bucket before loading or ranking any scores. -1
// causes Reserve to clear the entire selection, not publish a truncated one.
__device__ inline int OwnGroup(const Hy4BatchPlan& b, int row, int limit) {
  const int s = IndexSlot(b, row);
  const int own = (*b.slot[s].pos_dev + row - b.row_off[s]) / kIdxGroup;
  return own <= limit ? own : -1;
}

__device__ inline uint8_t* IndexPage(const Hy4DeviceSlot& slot, int source, int group, Hy4FlashKvPaging paging) {
  const uint32_t id = slot.page_ids[group >> kHy4FlashKvIndexShift];
  return slot.tables->index[source][Hy4FlashGpuSegment(id)] + Hy4FlashLocalPage(id) * paging.IndexPageBytes();
}

struct Pool {
  const uint16_t* token_norm;
  const float *norm, *ape;
  const double* inv_freq;
  const Hy4Axes* axes;
  Hy4FlashKvPaging paging;
  int source;
  bool exact;
};

struct PoolScratch {
  float y[kIdxDim], red[4];
};

__device__ inline float Normalize(float x, float gain, PoolScratch& tmp, bool exact) {
  float sum = 0;
  if (exact) {
    tmp.y[threadIdx.x] = x * x;
    __syncthreads();
    if (!threadIdx.x) {
#pragma unroll 4
      for (int i = 0; i < kIdxDim; ++i) sum += tmp.y[i];
      tmp.red[0] = sum;
    }
    __syncthreads();
    sum = tmp.red[0];
  } else {
    sum = BlockSum<kIdxDim>(x * x, tmp.red);
  }
  return x * (1.f / sqrtf(sum / kIdxDim + 1e-5f)) * gain;
}

__device__ inline float WavePeak(float x) {
  x = fmaxf(x, XorLaneMov<1>(x));
  x = fmaxf(x, XorLaneMov<2>(x));
  x = fmaxf(x, XorLaneMov<4>(x));
  x = fmaxf(x, XorLaneMov<8>(x));
  return fmaxf(x, XorLaneMov<16>(x));
}

// Complete only groups that end in this pass. A group that started before
// the chunk may start on another image row. Its saved axes override text time.
__device__ inline void PoolAndStore(const Pool& p, PoolScratch& tmp, const Hy4DeviceSlot& slot,
                                    int first, int local, const Hy4Axes* axes, float* gates, const float* values) {
  const int d = threadIdx.x;
  float peak = -INFINITY;
#pragma unroll
  for (int j = 0; j < kIdxGroup; ++j) {
    gates[j] += p.ape[j * kIdxDim + d];
    peak = fmaxf(peak, gates[j]);
  }
  float den = 0, sum = 0;
#pragma unroll
  for (int j = 0; j < kIdxGroup; ++j) {
    gates[j] = expf(gates[j] - peak);
    den += gates[j];
  }
#pragma unroll
  for (int j = 0; j < kIdxGroup; ++j) sum += (gates[j] / den) * values[j];
  tmp.y[d] = Normalize(sum, p.norm[d], tmp, p.exact);
  __syncthreads();
  const int group = (first + local) / kIdxGroup;
  if (d < kRope / 2) {
    const int start = group * kIdxGroup;
    const Hy4RotaryState text{{start, start, start}, first};
    const auto a = (slot.rotary ? *slot.rotary : text).GroupStart(first, local, axes);
    Hy4RotatePair(tmp.y + kIdxDim - kRope, d, a, p.inv_freq);
  }
  __syncthreads();
  auto* page = IndexPage(slot, p.source, group, p.paging);
  const int r = group & (kPageGroups - 1);
  if (!p.paging.compact_index) {
    reinterpret_cast<float*>(page)[r * kIdxDim + d] = tmp.y[d];
  } else {
    const uint8_t code = Hy4ScaleCode(WavePeak(fabsf(tmp.y[d])), 448.f);
    page[p.paging.IndexKeyOffset(0, r) + d] = Hy4EncodeFp8(tmp.y[d] / Hy4Scale(code));
    if (!(d & 31)) page[p.paging.IndexScaleOffset(0, r) + d / 32] = code;
  }
}

// One WG per packed slot. Keep the three unfinished rows live in LDS. Read
// the two FP32 pooling matrices only when the fourth token actually arrives.
__global__ void __launch_bounds__(128) Hy4IdxCompressStepKernel(
    Hy4BatchPlan batch, Pool p, const float* keys, const float* wv, const float* wg, bool verify) {
  __shared__ float token[kIdxGroup][kIdxDim];
  __shared__ PoolScratch tmp;
  const int s = blockIdx.x, d = threadIdx.x, off = batch.row_off[s];
  const auto& slot = batch.slot[s];
  const int first = *slot.pos_dev;
  auto& tail = slot.tails[p.source];
#pragma unroll
  for (int j = 0; j < kTail; ++j) token[j][d] = j < first % kIdxGroup ? tail[j][d] : 0.f;
  for (int i = 0; i < batch.row_count[s]; ++i) {
    const int t = (first + i) % kIdxGroup;
    token[t][d] = Normalize(keys[(off + i) * kIdxDim + d], Hy4Bf16(p.token_norm[d]), tmp, p.exact);
    if (t == kTail) {
      __syncthreads();
      float values[kIdxGroup] = {}, gates[kIdxGroup] = {};
      // Limit live value/gate columns on Clang 24.
#pragma unroll 2
      for (int c = 0; c < kIdxDim; ++c) {
        const float v = wv[d * kIdxDim + c], g = wg[d * kIdxDim + c];
#pragma unroll
        for (int j = 0; j < kIdxGroup; ++j) {
          values[j] += v * token[j][c];
          gates[j] += g * token[j][c];
        }
      }
      PoolAndStore(p, tmp, slot, first, i, p.axes ? p.axes + off : nullptr, gates, values);
#pragma unroll
      for (int j = 0; j < kTail; ++j) token[j][d] = 0.f;
    }
    if (verify && slot.rollback) {
#pragma unroll
      for (int j = 0; j < kTail; ++j) slot.rollback->steps[p.source][i][j][d] = token[j][d];
    }
  }
#pragma unroll
  for (int j = 0; j < kTail; ++j) tail[j][d] = token[j][d];
}

// A long prompt has one slot. Append its old partial group to the token
// matrix so the two ordinary FP32 projections cover both sides of the seam.
__global__ void __launch_bounds__(128) Hy4IdxNormalizeKeysKernel(
    float* keys, int rows, Pool p, Hy4DeviceSlot slot) {
  __shared__ PoolScratch tmp;
  const int row = blockIdx.x, d = threadIdx.x;
  float& x = keys[row * kIdxDim + d];
  if (row < rows) x = Normalize(x, Hy4Bf16(p.token_norm[d]), tmp, p.exact);
  else x = row - rows < *slot.pos_dev % kIdxGroup ? slot.tails[p.source][row - rows][d] : 0.f;
}

__global__ void __launch_bounds__(128) Hy4IdxPoolGroupsKernel(
    const float* keys, const float* values, const float* gates, int rows, Pool p, Hy4DeviceSlot slot) {
  __shared__ PoolScratch tmp;
  const int d = threadIdx.x, first = *slot.pos_dev;
  const int local = blockIdx.x * kIdxGroup + kTail - first % kIdxGroup;
  if (!blockIdx.x) {
    const int rem = (first + rows) % kIdxGroup;
#pragma unroll
    for (int i = 0; i < kTail; ++i) {
      slot.tails[p.source][i][d] = i < rem ? keys[(rows - rem + i) * kIdxDim + d] : 0.f;
    }
  }
  if (local >= rows) return;
  float v[kIdxGroup], g[kIdxGroup];
#pragma unroll
  for (int j = 0; j < kIdxGroup; ++j) {
    const int t = local - kTail + j;
    const int i = (t < 0 ? rows + first % kIdxGroup + t : t) * kIdxDim + d;
    v[j] = values[i];
    g[j] = gates[i];
  }
  PoolAndStore(p, tmp, slot, first, local, p.axes, g, v);
}

inline void Compress(const Hy4DeviceIndexer& m, int source, const double* freq, const Hy4Pass& pass) {
  const auto& w = pass.workspace.layout;
  const int rows = pass.batch.rows;
  float* keys = Hy4Ptr(pass, w.index_keys);
  const Pool pool{m.token_norm_bf16, m.key_norm, m.intra_group_ape, freq, pass.axes, pass.paging,
                  source, pass.exact_mode};
  RunHy4TargetLinear(m.token_key, Hy4Ptr(pass, w.normalized), rows, Hy4Stride(w.normalized), keys, kIdxDim,
                     Hy4Scratch(pass), pass);
  if (pass.batch.slots > 1 || rows <= kVerifyRows) {
    Hy4IdxCompressStepKernel<<<pass.batch.slots, 128, 0, pass.stream>>>(
        pass.batch, pool, keys, m.key_value.weight_f32, m.key_gate.weight_f32, pass.verify);
  } else {
    const int n = rows + kTail;
    const auto& slot = pass.batch.slot[0];
    Hy4IdxNormalizeKeysKernel<<<n, 128, 0, pass.stream>>>(keys, rows, pool, slot);
    HIP_OK(hipGetLastError());
    // Attention starts after selection. Reuse its output area, not q_latent,
    // gate, or any of the projections consumed by MLA.
    float* values = Hy4Ptr(pass, w.attention);
    float* gates = values + n * kIdxDim;
    RunHy4DeviceLinearTu(m.key_value, keys, n, kIdxDim, values, kIdxDim, Hy4Scratch(pass), pass.exact_mode, pass.stream);
    RunHy4DeviceLinearTu(m.key_gate, keys, n, kIdxDim, gates, kIdxDim, Hy4Scratch(pass), pass.exact_mode, pass.stream);
    Hy4IdxPoolGroupsKernel<<<n / kIdxGroup, 128, 0, pass.stream>>>(keys, values, gates, rows, pool, slot);
  }
  HIP_OK(hipGetLastError());
}

// Scoring uses the branch area for 16 weights and the attention area for a
// transposed FP32 or a normalized FP16 copy of Q. Both expire before MLA.
struct Queries {
  float *q, *weights, *packed;
  int q_stride, weight_stride;
};
constexpr int kHalfStride = kIdxHeads * kIdxDim + 128;  // avoid the 4096-byte bank cliff

__global__ void __launch_bounds__(256) Hy4IdxRotateQueryKernel(
    Hy4BatchPlan batch, Queries x, const Hy4Axes* axes, const double* freq, bool exact, bool half) {
  const int row = blockIdx.x, h = blockIdx.y * 8 + threadIdx.x / 32, lane = threadIdx.x & 31;
  const int s = IndexSlot(batch, row), off = batch.row_off[s];
  const auto a = Hy4RowAxes(batch.slot[s], row - off, axes ? axes + off : nullptr);
  float* q = x.q + row * x.q_stride + h * kIdxDim;
  __shared__ float2 trig[32];
  if (threadIdx.x < 32) trig[lane] = Hy4RopeTrig(lane, a, freq);
  __syncthreads();
  Hy4RotatePair(q + kIdxDim - kRope, lane, trig[lane]);
  if (!exact && !half) return;
  __syncthreads();
  if (exact) {
#pragma unroll
    for (int i = lane; i < kIdxDim; i += 32) x.packed[row * x.q_stride + i * kIdxHeads + h] = q[i];
  } else {
    float peak = 0;
#pragma unroll
    for (int i = lane; i < kIdxDim; i += 32) peak = fmaxf(peak, fabsf(q[i]));
    peak = WavePeak(peak);
    const unsigned exp = min(254u, max(1u, __float_as_uint(peak) >> 23));
    const float scale = peak ? __uint_as_float(exp << 23) : 1.f;
    if (!lane) x.weights[row * x.weight_stride + kIdxHeads + h] = scale;
    auto* packed = reinterpret_cast<_Float16*>(x.packed) + row * kHalfStride;
#pragma unroll
    for (int i = lane; i < kIdxDim; i += 32) packed[((i >> 4) * kIdxHeads + h) * 16 + (i & 15)] = _Float16(q[i] / scale);
  }
}

struct Panel {
  float* scores;
  int stride, row0, start, end, limit;
};

using F4 = float __attribute__((ext_vector_type(4)));
using F8 = float __attribute__((ext_vector_type(8)));
using H16 = _Float16 __attribute__((ext_vector_type(16)));

// One half-wave per key. Each lane owns one head, so the two serial loops
// preserve the oracle's channel and head order without 16 copies of a key.
template <int Hint>
__device__ inline void ScoreExact(const float* keys, int remaining, const float* q, const float* weights, float* out) {
  const int head = threadIdx.x & 15, group = threadIdx.x / 16;
  const auto resource = StreamRsrc(reinterpret_cast<const uint32_t*>(keys), remaining * kIdxDim * sizeof(float));
  const int offset = (group * kIdxDim + head * 8) * sizeof(float);
  const auto lo = __builtin_bit_cast(F4, LoadB128<Hint>(resource, offset, 0));
  const auto hi = __builtin_bit_cast(F4, LoadB128<Hint>(resource, offset + 16, 0));
  float dot = 0;
#pragma unroll 1
  for (int i = 0; i < 16; ++i) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float k = __shfl(j < 4 ? lo[j & 3] : hi[j & 3], i, 16);
      dot += k * q[(i * 8 + j) * kIdxHeads + head];
    }
  }
  const float value = fmaxf(0.f, dot) * weights[head];
  float score = 0;
#pragma unroll
  for (int i = 0; i < kIdxHeads; ++i) score += __shfl(value, i, 16);
  if (!head && group < remaining) out[group] = score / sqrtf(float(kIdxHeads * kIdxDim));
}

using IndexHalf2 = _Float16 __attribute__((ext_vector_type(2)));
using IndexHalf4 = _Float16 __attribute__((ext_vector_type(4)));

// Bytes 0 and 2 map to binary16 at 2^-8 of their E4M3FN magnitudes,
// including subnormals. Restore the exponent and preserve both NaN codes.
__device__ inline IndexHalf2 Fp8Pair(unsigned raw) {
  const unsigned m = raw & 0x007f007fu;
  const IndexHalf2 f = __builtin_bit_cast(IndexHalf2, (m << 7) | ((raw & 0x00800080u) << 8));
  const unsigned nan = ((m + 0x00010001u) & 0x00800080u) >> 7;
  return __builtin_bit_cast(IndexHalf2, __builtin_bit_cast(unsigned, f * _Float16(256)) | nan * 0x7e00u);
}

__device__ inline IndexHalf4 Fp8Four(unsigned raw) {
  return __builtin_shufflevector(Fp8Pair(raw), Fp8Pair(raw >> 8), 0, 2, 1, 3);
}

__device__ inline F4 CompactFour(const uint8_t* page, int group, int lane) {
  const float scale = Hy4Scale(page[kPageGroups * kIdxDim + group * 4 + lane / 8]);
  unsigned raw;
  __builtin_memcpy(&raw, page + group * kIdxDim + lane * 4, 4);
  return __builtin_convertvector(Fp8Four(raw), F4) * scale;
}

__device__ inline float HeadDot(float dot) {
  dot += XorLaneMov<1>(dot);
  dot += XorLaneMov<2>(dot);
  dot += XorLaneMov<4>(dot);
  dot += XorLaneMov<8>(dot);
  return dot + XorLaneMov<16>(dot);
}

// For warm rows the eight waves share eight keys and take two heads each.
// On a cold decode scan, let each wave own its tile to avoid eight uncached
// reads of each key. The 128-byte aligned FP32 rows stream in b128 packets.
template <bool Exact, bool Cold, bool Compact>
__global__ void __launch_bounds__(256) Hy4IdxScoreFp32Kernel(
    Hy4BatchPlan batch, int source, Hy4FlashKvPaging paging, Queries x, Panel panel) {
  constexpr int kHint = Cold ? kCacheSlcDlc : kCacheDefault;
  // Keep the resource descriptor uniform. Otherwise Clang emits a waterfall
  // loop for each cold b128 load on a wave-local tile.
  const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5), lane = threadIdx.x & 31;
  const int row = panel.row0 + blockIdx.y;
  const int first = panel.start + (Exact ? blockIdx.x * 16 : Cold ? (blockIdx.x * 8 + wave) * 8 : blockIdx.x * 8);
  const int own = OwnGroup(batch, row, panel.limit);
  if (own <= kIdxTopK || first >= min(own, panel.end)) return;
  const int rem = min(Exact ? 16 : 8, min(own, panel.end) - first);
  const auto* page = IndexPage(batch.slot[IndexSlot(batch, row)], source, first, paging);
  const int offset = first & (kPageGroups - 1);
  const float* weights = x.weights + row * x.weight_stride;
  float* out = panel.scores + blockIdx.y * panel.stride + (first - panel.start);
  if constexpr (Exact) {
    ScoreExact<kHint>(reinterpret_cast<const float*>(page), rem, x.packed + row * x.q_stride, weights, out);
    return;
  }
  F4 kv[8];
  if constexpr (Compact) {
#pragma unroll
    for (int i = 0; i < 8; ++i) kv[i] = i < rem ? CompactFour(page, offset + i, lane) : F4{};
  } else {
    const auto* keys = reinterpret_cast<const uint32_t*>(page) + offset * kIdxDim;
    const auto resource = StreamRsrc(keys, rem * kIdxDim * sizeof(float));
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      kv[i] = __builtin_bit_cast(F4, LoadB128<kHint>(resource, lane * 16 + i * kIdxDim * sizeof(float), 0));
    }
  }
  float sums[8] = {};
#pragma unroll 1
  for (int h = Cold ? 0 : wave; h < kIdxHeads; h += Cold ? 1 : 8) {
    const auto q = *reinterpret_cast<const F4*>(x.q + row * x.q_stride + h * kIdxDim + lane * 4);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      float dot = 0;
#pragma unroll
      for (int j = 0; j < 4; ++j) dot = fmaf(q[j], kv[i][j], dot);
      sums[i] += weights[h] * fmaxf(0.f, HeadDot(dot));
    }
  }
  if constexpr (Cold) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      if (lane == i && i < rem) out[i] = sums[i] / sqrtf(float(kIdxHeads * kIdxDim));
    }
  } else {
    __shared__ float parts[8][8];
#pragma unroll
    for (int i = 0; i < 8; ++i) if (!lane) parts[wave][i] = sums[i];
    __syncthreads();
    if (int(threadIdx.x) < rem) {
      float score = 0;
#pragma unroll
      for (int w = 0; w < 8; ++w) score += parts[w][lane];
      out[lane] = score / sqrtf(float(kIdxHeads * kIdxDim));
    }
  }
}

// E4M3FN is exactly representable in FP16. Apply each UE8M0 scale *after*
// the corresponding pair of 16-channel WMMAs, in FP32. This never narrows
// either a large or a subnormal dequantized key directly to half.
__global__ void __launch_bounds__(256) Hy4IdxScoreF16WmmaKernel(
    Hy4BatchPlan batch, int source, Hy4FlashKvPaging paging, Queries x, Panel panel) {
  const int row = panel.row0 + blockIdx.y, own = OwnGroup(batch, row, panel.limit);
  const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
  const int first = panel.start + (blockIdx.x * 8 + wave) * kPageGroups;
  if (own <= kIdxTopK || first >= min(own, panel.end)) return;
  const auto* page = IndexPage(batch.slot[IndexSlot(batch, row)], source, first, paging);
  const int lane = threadIdx.x & 15, parity = (threadIdx.x >> 4) & 1;
  const int group = min(lane, min(own, panel.end) - first - 1);
  const auto* q = reinterpret_cast<const H16*>(reinterpret_cast<const _Float16*>(x.packed) + row * kHalfStride);
  const auto* weights = x.weights + row * x.weight_stride;
  F8 dot = {};
#pragma unroll 1
  for (int chunk = 0; chunk < kIdxDim / 32; ++chunk) {
    F8 part = {};
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int tile = chunk * 2 + j;
      U32x4 raw;
      __builtin_memcpy(&raw, page + group * kIdxDim + tile * 16, 16);
      IndexHalf4 frag[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) frag[i] = Fp8Four(raw[i]);
      part = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(q[tile * kIdxHeads + lane], __builtin_bit_cast(H16, frag), part);
    }
    dot += part * Hy4Scale(page[paging.IndexScaleOffset(0, group) + chunk]);
  }
  float score = 0;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int h = 2 * j + parity;
    score += weights[h] * fmaxf(0.f, dot[j] * weights[kIdxHeads + h]);
  }
  score += XorLaneMov<16>(score);
  if (!parity && lane == group) {
    panel.scores[blockIdx.y * panel.stride + first + lane - panel.start] = score / sqrtf(float(kIdxHeads * kIdxDim));
  }
}

// Radix keys totally order scores, not positions. All NaNs tie below -inf,
// and both signs of zero tie. No key is a sentinel: validity is separate.
__device__ inline unsigned Order(float x) {
  const unsigned bits = __float_as_uint(x);
  if (isnan(x)) return 0;
  if ((bits & 0x7fffffffu) == 0) return 0x80000000u;
  return bits & 0x80000000u ? ~bits : bits | 0x80000000u;
}

__device__ inline unsigned Exclusive(unsigned value, unsigned* tails, unsigned& total) {
  const int lane = threadIdx.x & 31, wave = threadIdx.x / 32;
  unsigned prefix = value;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const unsigned v = __shfl_up(prefix, d);
    if (lane >= d) prefix += v;
  }
  if (lane == 31) tails[wave] = prefix;
  __syncthreads();
  total = 0;
#pragma unroll
  for (int w = 0; w < 8; ++w) {
    if (w < wave) prefix += tails[w];
    total += tails[w];
  }
  __syncthreads();
  return prefix - value;
}

struct Cut {
  unsigned pivot, need;
};

// Histograms store the most significant bucket first. Exactly one lane
// owns the target rank. Keep its residual rank for the next digit.
__device__ inline void FindCut(const unsigned* bins, int count, int shift, Cut old, Cut* next, unsigned* tails) {
  unsigned seen = 0;
  for (int base = 0; base < count; base += 256) {
    const int bin = base + threadIdx.x;
    const unsigned n = bins[bin];
    unsigned total;
    const unsigned before = seen + Exclusive(n, tails, total);
    if (before < old.need && before + n >= old.need) {
      *next = {old.pivot | (unsigned(count - 1 - bin) << shift), old.need - before};
    }
    seen += total;
    if (seen >= old.need) break;
  }
}

// Pack counts above and equal to the pivot into one 256-way scan. Visit IDs
// in ascending order and retain only the first 'need' ties. This also works
// on a contiguous subset of the candidates for a multi-WG decode split.
struct Winners {
  unsigned above = 0, equal = 0;

  __device__ int Rank(bool gt, bool eq, unsigned need, unsigned* tails) {
    unsigned total;
    const unsigned prior = Exclusive(unsigned(gt) | (unsigned(eq) << 16), tails, total);
    const unsigned tie = equal + (prior >> 16);
    const int rank = above + (prior & 65535u) + min(tie, need);
    above += total & 65535u;
    equal += total >> 16;
    return gt || (eq && tie < need) ? rank : -1;
  }
};

__device__ inline void Reserve(int* groups, int own) {
  if (own <= kIdxTopK) {
    for (int i = threadIdx.x; i < kGroups; i += 256) groups[i] = i <= own ? i : -1;
  } else if (!threadIdx.x) {
    groups[kIdxTopK] = own;
  }
}

struct Kept {
  unsigned keys[kIdxTopK];
  int ids[kIdxTopK];
};

// In a streaming pass, the previous winners precede the new window in ID
// order. Discarded IDs cannot re-enter the top 511 when more scores arrive.
// A completed row writes groups once, even in a mixed-length packed batch.
template <bool Stream>
__global__ void __launch_bounds__(256) Hy4IdxSelectTop511Kernel(
    Hy4BatchPlan batch, Panel panel, int* ids, unsigned* merge, int merge_stride) {
  __shared__ unsigned bins[256], tails[8];
  __shared__ Cut next;
  __shared__ Kept cache;
  const int tid = threadIdx.x, row = panel.row0 + blockIdx.x;
  const int own = OwnGroup(batch, row, panel.limit);
  int* groups = ids + row * kGroups;
  if (!panel.start) Reserve(groups, own);
  if (own <= kIdxTopK || own <= panel.start) return;
  Kept* dst = nullptr;
  const int nprev = Stream && panel.start ? kIdxTopK : 0;
  if constexpr (Stream) {
    auto* state = reinterpret_cast<Kept*>(merge + blockIdx.x * merge_stride);
    const int buf = (panel.start / kHy4IndexWindow) & 1;
    if (nprev) {
      for (int i = tid; i < nprev; i += 256) {
        cache.keys[i] = state[buf ^ 1].keys[i];
        cache.ids[i] = state[buf ^ 1].ids[i];
      }
    }
    if (own > panel.end) dst = state + buf;
  }
  const int n = nprev + min(own, panel.end) - panel.start;
  const float* scores = panel.scores + blockIdx.x * panel.stride;
  Cut cut{0, kIdxTopK};
  unsigned mask = 0;
  for (int shift = 24; shift >= 0; shift -= 8) {
    bins[tid] = 0;
    __syncthreads();
    for (int i = tid; i < n; i += 256) {
      const unsigned key = i < nprev ? cache.keys[i] : Order(scores[i - nprev]);
      if ((key & mask) == cut.pivot) atomicAdd(&bins[255 - ((key >> shift) & 255)], 1u);
    }
    __syncthreads();
    FindCut(bins, 256, shift, cut, &next, tails);
    __syncthreads();
    cut = next;
    mask |= 255u << shift;
  }
  Winners kept;
  for (int base = 0; base < n; base += 256) {
    const int i = base + tid;
    const unsigned key = i < nprev ? cache.keys[i] : i < n ? Order(scores[i - nprev]) : 0u;
    const int rank = kept.Rank(i < n && key > cut.pivot, i < n && key == cut.pivot, cut.need, tails);
    if (rank >= 0) {
      const int id = i < nprev ? cache.ids[i] : panel.start + i - nprev;
      if (dst) {
        dst->keys[rank] = key;
        dst->ids[rank] = id;
      } else {
        groups[rank] = id;
      }
    }
  }
}

// Long decode: keep 11+11+10-bit histograms in the frozen row stride. Each
// split saves at most 511 IDs, including its first 'need' equal scores.
struct Radix {
  unsigned high[2048], middle[2048], low[1024];
  unsigned above[64], ties[64];
  Cut cuts[3];
  unsigned arrivals[3];
  int own;
  unsigned candidates[kHy4IndexSplits][kIdxTopK];
};
static_assert(sizeof(Radix) <= (2048 + 2048 + 1024 + 3 * 64 + 8 + kHy4IndexSplits * kIdxTopK) * sizeof(unsigned));

struct DecodeRows {
  unsigned* states;
  int stride;
  Panel panel;
  int* ids;

  __device__ Radix& State(int row) const { return *reinterpret_cast<Radix*>(states + row * stride); }
  __device__ const float* Scores(int row) const { return panel.scores + row * panel.stride; }
};

__global__ void __launch_bounds__(256) Hy4IdxMwgInitKernel(Hy4BatchPlan batch, DecodeRows rows) {
  const int r = blockIdx.x, tid = threadIdx.x;
  const int own = OwnGroup(batch, r, rows.panel.limit);
  auto& st = rows.State(r);
  if (!tid) st.own = own;
  Reserve(rows.ids + r * kGroups, own);
  if (own <= kIdxTopK) return;
  if (tid < 3) st.arrivals[tid] = 0;
  for (int i = tid; i < 2048; i += 256) {
    st.high[i] = 0;
    st.middle[i] = 0;
    if (i < 1024) st.low[i] = 0;
  }
}

template <int Pass>
__global__ void __launch_bounds__(256) Hy4IdxMwgRadixKernel(DecodeRows rows) {
  constexpr int kShift = Pass == 0 ? 21 : Pass == 1 ? 10 : 0;
  constexpr int kBins = Pass == 2 ? 1024 : 2048;
  constexpr unsigned kMask = Pass == 0 ? 0u : Pass == 1 ? 0xffe00000u : 0xfffffc00u;
  __shared__ unsigned bins[kBins], tails[8], last;
  auto& st = rows.State(blockIdx.y);
  if (st.own <= kIdxTopK) return;
  const int tid = threadIdx.x, split = blockIdx.x;
  const int lo = st.own * split / kHy4IndexSplits, hi = st.own * (split + 1) / kHy4IndexSplits;
  const Cut old = Pass == 0 ? Cut{0, kIdxTopK} : st.cuts[Pass - 1];
  unsigned* hist = Pass == 0 ? st.high : Pass == 1 ? st.middle : st.low;
  for (int i = tid; i < kBins; i += 256) bins[i] = 0;
  __syncthreads();
  const auto* scores = rows.Scores(blockIdx.y);
  for (int i = lo + tid; i < hi; i += 256) {
    const unsigned key = Order(scores[i]);
    if ((key & kMask) == old.pivot) atomicAdd(&bins[kBins - 1 - ((key >> kShift) & (kBins - 1))], 1u);
  }
  __syncthreads();
  for (int i = tid; i < kBins; i += 256) {
    if (bins[i]) atomicAdd(&hist[i], bins[i]);
  }
  // The last workgroup reads the combined histogram. No WG spins on an
  // unscheduled peer, and the next kernel reads a different immutable cut.
  __threadfence();
  __syncthreads();
  if (!tid) {
    last = __hip_atomic_fetch_add(&st.arrivals[Pass], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT)
           == kHy4IndexSplits - 1;
  }
  __syncthreads();
  if (!last) return;
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
  FindCut(hist, kBins, kShift, old, &st.cuts[Pass], tails);
}

__global__ void __launch_bounds__(256) Hy4IdxMwgScatterKernel(DecodeRows rows) {
  __shared__ unsigned tails[8];
  auto& st = rows.State(blockIdx.y);
  if (st.own <= kIdxTopK) return;
  const int split = blockIdx.x;
  const int lo = st.own * split / kHy4IndexSplits, hi = st.own * (split + 1) / kHy4IndexSplits;
  const auto cut = st.cuts[2];
  const float* scores = rows.Scores(blockIdx.y);
  Winners kept;
  for (int base = lo; base < hi; base += 256) {
    const int i = base + threadIdx.x;
    const unsigned key = i < hi ? Order(scores[i]) : 0u;
    const bool tie = i < hi && key == cut.pivot;
    const int rank = kept.Rank(i < hi && key > cut.pivot, tie, cut.need, tails);
    if (rank >= 0) st.candidates[split][rank] = unsigned(i) | (unsigned(tie) << 31);
  }
  if (!threadIdx.x) {
    st.above[split] = kept.above;
    st.ties[split] = min(kept.equal, cut.need);
  }
}

__global__ void __launch_bounds__(256) Hy4IdxMwgFinalizeKernel(DecodeRows rows) {
  __shared__ unsigned tails[8];
  const auto& st = rows.State(blockIdx.y);
  if (st.own <= kIdxTopK) return;
  const int split = blockIdx.x;
  unsigned gt = 0, eq = 0;
  for (int i = 0; i < split; ++i) {
    gt += st.above[i];
    eq += st.ties[i];
  }
  const unsigned used = min(eq, st.cuts[2].need), left = st.cuts[2].need - used;
  const int n = st.above[split] + st.ties[split];
  int* out = rows.ids + blockIdx.y * kGroups + gt + used;
  Winners kept;
  for (int base = 0; base < n; base += 256) {
    const int i = base + threadIdx.x;
    const unsigned entry = i < n ? st.candidates[split][i] : 0u;
    const int rank = kept.Rank(i < n && !(entry >> 31), entry >> 31, left, tails);
    if (rank >= 0) out[rank] = int(entry & 0x7fffffffu);
  }
}

// Verify cannot know which prefix the host will commit. Preserve all five
// sources by packed slot. Only non-speculative passes may publish token IDs.
__global__ void __launch_bounds__(256) Hy4IdxExportKernel(
    Hy4BatchPlan batch, int draft, const int* ids, Hy4VerifySelections* verify) {
  const int row = blockIdx.x, s = IndexSlot(batch, row), local = row - batch.row_off[s];
  const auto& slot = batch.slot[s];
  const int* groups = ids + row * kGroups;
  if (verify) {
    for (int i = threadIdx.x; i < kGroups; i += 256) verify[s].groups[draft][local][i] = groups[i];
  } else if (slot.draft_indices && local == batch.row_count[s] - 1) {
    const int pos = *slot.pos_dev + local;
    for (int i = threadIdx.x; i < kIdxTokens; i += 256) {
      const int token = groups[i / kIdxGroup] * kIdxGroup + i % kIdxGroup;
      slot.draft_indices[draft * kIdxTokens + i] = token >= 0 && token <= pos ? token : -1;
    }
  }
}

inline bool HalfQuery(const Hy4Pass& p) {
  return p.paging.compact_index && !p.DecodeMath() && p.batch.rows >= kVerifyRows;
}

inline void Score(const Hy4Pass& pass, int source, Queries q, Panel panel, int count) {
  const auto stream = pass.stream;
  // The warm path adds pairs of heads first. Keep a single summation order
  // in decode even when a longer peer changes the index bucket.
  const bool cold = pass.DecodeMath();
  const int width = panel.end - panel.start;
  if (HalfQuery(pass)) {
    Hy4IdxScoreF16WmmaKernel<<<dim3((width + 127) / 128, count), 256, 0, stream>>>(
        pass.batch, source, pass.paging, q, panel);
  } else {
    const int tile = pass.exact_mode ? 16 : cold ? 64 : 8;
    auto kernel = pass.exact_mode ? (cold ? Hy4IdxScoreFp32Kernel<true, true, false>
                                         : Hy4IdxScoreFp32Kernel<true, false, false>)
                : pass.paging.compact_index ? (cold ? Hy4IdxScoreFp32Kernel<false, true, true>
                                                    : Hy4IdxScoreFp32Kernel<false, false, true>)
                : cold ? Hy4IdxScoreFp32Kernel<false, true, false> : Hy4IdxScoreFp32Kernel<false, false, false>;
    kernel<<<dim3((width + tile - 1) / tile, count), 256, 0, stream>>>(pass.batch, source, pass.paging, q, panel);
  }
  HIP_OK(hipGetLastError());
}

inline void Select(const Hy4Pass& pass, int source, Queries q, int limit, int* ids) {
  const auto& w = pass.workspace.layout;
  const int rows = pass.batch.rows;
  const auto stream = pass.stream;
  if (rows <= kVerifyRows && limit >= 4096) {
    const Panel panel{Hy4Ptr(pass, w.index_decode_scores), Hy4Stride(w.index_decode_scores), 0, 0, limit, limit};
    Score(pass, source, q, panel, rows);
    const DecodeRows decode{Hy4Ptr<unsigned>(pass, w.index_radix), Hy4Stride(w.index_radix), panel, ids};
    const dim3 grid(kHy4IndexSplits, rows);
    Hy4IdxMwgInitKernel<<<rows, 256, 0, stream>>>(pass.batch, decode);
    HIP_OK(hipGetLastError());
    Hy4IdxMwgRadixKernel<0><<<grid, 256, 0, stream>>>(decode);
    HIP_OK(hipGetLastError());
    Hy4IdxMwgRadixKernel<1><<<grid, 256, 0, stream>>>(decode);
    HIP_OK(hipGetLastError());
    Hy4IdxMwgRadixKernel<2><<<grid, 256, 0, stream>>>(decode);
    HIP_OK(hipGetLastError());
    Hy4IdxMwgScatterKernel<<<grid, 256, 0, stream>>>(decode);
    HIP_OK(hipGetLastError());
    Hy4IdxMwgFinalizeKernel<<<grid, 256, 0, stream>>>(decode);
    HIP_OK(hipGetLastError());
    return;
  }
  for (int r = 0; r < rows; r += 512) {
    const int count = std::min(rows - r, 512);
    for (int start = 0; start < limit; start += kHy4IndexWindow) {
      const Panel panel{Hy4Ptr(pass, w.index_scores), Hy4Stride(w.index_scores), r, start,
                        std::min(start + kHy4IndexWindow, limit), limit};
      if (limit > kIdxTopK) Score(pass, source, q, panel, count);
      auto kernel = limit > kHy4IndexWindow ? Hy4IdxSelectTop511Kernel<true> : Hy4IdxSelectTop511Kernel<false>;
      kernel<<<count, 256, 0, stream>>>(pass.batch, panel, ids, Hy4Ptr<unsigned>(pass, w.index_merge),
                                      Hy4Stride(w.index_merge));
      HIP_OK(hipGetLastError());
    }
  }
}

}  // namespace index_detail

inline void LaunchHy4CompressedIndexer(const Hy4DeviceIndexer& m, int source, const double* inv_freq,
                                      const Hy4Pass& pass) {
  const auto& w = pass.workspace.layout;
  const int rows = pass.batch.rows, slots = pass.batch.slots;
  if (source < 0 || source >= kSparseLayers || !inv_freq || !pass.workspace.base ||
      rows < 1 || rows > w.rows || slots < 1 || slots > kMaxBatchSlots ||
      (slots > 1 && rows > kMaxBatchRows) || pass.index_limit < 0 || pass.index_limit > kMaxContext / kIdxGroup ||
      !m.token_norm_bf16 || !m.key_norm || !m.intra_group_ape || !m.key_value.weight_f32 || !m.key_gate.weight_f32)
    throw std::invalid_argument("Hy4.1: invalid compressed indexer pass");
  if (pass.exact_mode && (pass.paging.compact_index || pass.paging.tier != Hy4KvTier::kBf16))
    throw std::invalid_argument("Hy4.1: exact indexer requires lossless KV");
  if (pass.verify && w.verify_groups.bytes < size_t(slots) * sizeof(Hy4VerifySelections))
    throw std::invalid_argument("Hy4.1: missing verify selection workspace");
  for (int i = 0; i < slots; ++i) {
    if (pass.verify && pass.batch.row_count[i] > kVerifyRows)
      throw std::invalid_argument("Hy4.1: oversized indexer batch slot");
  }
  index_detail::Compress(m, source, inv_freq, pass);
  // A zero bucket is unspecified. Do not infer a live prefix from host data.
  const int limit = pass.index_limit ? pass.index_limit : kMaxContext / kIdxGroup;
  const index_detail::Queries x{Hy4Ptr(pass, w.index_q), Hy4Ptr(pass, w.branch), Hy4Ptr(pass, w.attention),
                                Hy4Stride(w.index_q), Hy4Stride(w.branch)};
  if (limit > kIdxTopK) {
    RunHy4TargetLinear(m.query, Hy4Ptr(pass, w.q_latent), rows, Hy4Stride(w.q_latent), x.q, x.q_stride,
                       Hy4Scratch(pass), pass);
    RunHy4TargetLinear(m.head_weight, Hy4Ptr(pass, w.normalized), rows, Hy4Stride(w.normalized),
                       x.weights, x.weight_stride, Hy4Scratch(pass), pass);
    const bool half = index_detail::HalfQuery(pass);
    index_detail::Hy4IdxRotateQueryKernel<<<dim3(rows, kIdxHeads / 8), 256, 0, pass.stream>>>(
        pass.batch, x, pass.axes, inv_freq, pass.exact_mode, half);
    HIP_OK(hipGetLastError());
  }
  auto* ids = Hy4Ptr<int>(pass, w.index_groups);
  index_detail::Select(pass, source, x, limit, ids);
  const int draft = source - index_detail::kFirstDraft;
  if (draft >= 0) {
    auto* verify = pass.verify ? Hy4Ptr<Hy4VerifySelections>(pass, w.verify_groups) : nullptr;
    index_detail::Hy4IdxExportKernel<<<rows, 256, 0, pass.stream>>>(pass.batch, draft, ids, verify);
    HIP_OK(hipGetLastError());
  }
}

}  // namespace crucible::hy4flash
