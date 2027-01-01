// One group per KV head and slot. Only verification splits a visit across groups here.
#pragma once

#include "gpu_attention_flash.h"

namespace crucible::inkling2 {

// All lanes select the same slot. Keep both halves of its address uniform across the wave.
template <class Kv>
__device__ __forceinline__ const Kv* SlotAddress(const SlotPointers<Kv>& slots, int b) {
  const uintptr_t addr = reinterpret_cast<uintptr_t>(slots.ptr[b]);
  const uint32_t lo = __builtin_amdgcn_readfirstlane(uint32_t(addr));
  const uint32_t hi = __builtin_amdgcn_readfirstlane(uint32_t(addr >> 32));
  return reinterpret_cast<const Kv*>((uintptr_t(hi) << 32) | lo);
}

template <bool Full, bool Split, class Kv, class Rows>
__global__ void __launch_bounds__(96) InklingAttnVerifySlotsFlashKernel(
    const float* q, SlotPointers<Kv> ks, SlotPointers<Kv> vs, SlotPointers<Kv> stage_k, SlotPointers<Kv> stage_v,
    const float* rel, const float* proj, const float* sinks, const float* gate, SlotBatchMeta8 meta,
    Rows shape, int extent, int window, float* out) {
  static_assert(!Split || Full);
  constexpr int precision = Split && std::is_same_v<Kv, float> ? kFlashFull : kFlashRounded;
  const int b = blockIdx.y, heads = 3 * gridDim.x;
  const int pos = __builtin_amdgcn_readfirstlane(meta.pos[b]);
  const int cap = Full ? 0 : __builtin_amdgcn_readfirstlane(meta.kv_cap[b]);
  const Kv* k = SlotAddress(ks, b);
  const Kv* v = SlotAddress(vs, b);
  const Kv* chunk_k = Full ? nullptr : SlotAddress(stage_k, b);
  const Kv* chunk_v = Full ? nullptr : SlotAddress(stage_v, b);
  const auto layout = VerifyLayout(shape);
  const int rows = layout.Width(b);
  const size_t first = size_t(layout.Base(b)) * heads;
  const int parts = Split ? int(gridDim.z) : 1;
  const size_t pitch = Split ? size_t(parts) * kSplitPartStride : kFlashHd;
  // The last partial has one private tail per query. Distribute these extra tiles
  // over the same grid, including when the scratch cap allows fewer parts than rows.
  const int tiles = Split ? parts - 1 + rows : 1;
  for (int z = blockIdx.z; z < tiles; z += parts) {
    FlashAttentionTile<3, 16, precision, true, Split>(q + first * kFlashHd, k, v, chunk_k, chunk_v,
        rel + first * 16, proj, Split ? nullptr : sinks + first, Split ? nullptr : gate + first * kFlashHd,
        rows, pos, heads, extent, window, cap, Full, true, out + first * pitch, 0, int(blockIdx.x), 0, parts, z, meta.pages[b]);
    if (z + parts < tiles) __syncthreads();
  }
}

template <class Kv, class Rows>
inline void LaunchVerifySlotsFlash(
    const float* q, SlotPointers<Kv> ks, SlotPointers<Kv> vs, SlotPointers<Kv> stage_k, SlotPointers<Kv> stage_v,
    const float* rel, const float* proj, const float* sinks, const float* gate, SlotBatchMeta8 meta,
    int slots, Rows rows, int kv_heads, int extent, int window, bool full, int splits,
    float* parts, float* out, hipStream_t stream) {
  const auto layout = VerifyLayout(rows);
  if (!layout.ValidFor(slots) || layout.WidthBound() > kSplitVerifyMaxRows ||
      (splits && (!full || !parts || splits < 2 || splits > kMaxSplits))) {
    throw std::invalid_argument("inkling2: invalid slot flash shape or workspace");
  }
  auto launch = [&]<bool Full, bool Split>() {
    const dim3 grid(kv_heads, slots, Split ? splits : 1);
    InklingAttnVerifySlotsFlashKernel<Full, Split, Kv><<<grid, 96, 0, stream>>>(
        q, ks, vs, stage_k, stage_v, rel, proj, sinks, gate, meta, rows, extent, window, Split ? parts : out);
    HIP_OK(hipGetLastError());
  };
  if (splits) {
    launch.template operator()<true, true>();
    // Flatten slots in the same order as the projections and the partial buffer.
    InklingAttnSplitKvCombineKernel<<<dim3(3 * kv_heads, layout.Base(slots)), 128, 0, stream>>>(
        parts, sinks, gate, 3 * kv_heads, splits, true, out);
    HIP_OK(hipGetLastError());
  } else if (full) {
    launch.template operator()<true, false>();
  } else {
    launch.template operator()<false, false>();
  }
}

// Keep the eight original reduction stripes, one per wave. A wave uses each loaded
// key and value for all three heads in registers. Three waves then join the stripes.
struct Gqa3Stripe {
  float4 value[32];
  float peak, sum;
};

// Keep the prefetched key in BF16 while the current pair updates three softmax states.
struct Gqa3Key {
  uint16_t k[4];
  uint2 v;
};

__device__ __forceinline__ Gqa3Key LoadGqa3Key(const uint16_t* k, const uint16_t* v) {
  const int lane = threadIdx.x & 31;
  // Slot addresses point into the device KV arena. Global loads do not share the LDS wait counter.
  const auto* x = (const __attribute__((address_space(1))) uint16_t*)k + lane;
  using Pair = uint32_t __attribute__((ext_vector_type(2)));
  const Pair y = *((const __attribute__((address_space(1))) Pair*)v + lane);
  return {{x[0], x[32], x[64], x[96]}, make_uint2(y[0], y[1])};
}

__device__ __forceinline__ void AttendGqa3(AttentionWave (&a)[3], const float4 (&query)[3],
                                          const Gqa3Key& input, const float* bias, int distance, int extent) {
  const float4 key = make_float4(LoadKv(input.k), LoadKv(input.k + 1), LoadKv(input.k + 2), LoadKv(input.k + 3));
  const float4 value = UnpackKv4(input.v);
  float scores[3];
#pragma unroll
  for (int h = 0; h < 3; ++h) {
    const float4 q = query[h];
    float dot = 0;
    dot += q.x * key.x;
    dot += q.y * key.y;
    dot += q.z * key.z;
    dot += q.w * key.w;
    // All lanes process the same key. Match WaveSum's XOR order without five LDS permutations.
    dot += crucible::XorLaneMov<1>(dot);
    dot += crucible::XorLaneMov<2>(dot);
    dot += crucible::XorLaneMov<4>(dot);
    dot += crucible::XorLaneMov<8>(dot);
    dot += crucible::XorLaneMov<16>(dot);
    scores[h] = dot * rsqrtf(128.0f);
    if (distance < extent) scores[h] += bias[h * extent + distance];
  }
#pragma unroll
  for (int h = 0; h < 3; ++h) AccumulateKey(a[h], scores[h], value);
}

__device__ __forceinline__ void FinishGqa3(const Gqa3Stripe* stripes, float sink, const float* gate, float* out) {
  const int lane = threadIdx.x & 31;
  float peak = sink;
  for (int s = 0; s < 8; ++s) {
    if (stripes[s].sum > 0) peak = fmaxf(peak, stripes[s].peak);
  }
  float sum = expf(sink - peak);
  float4 y{};
  for (int s = 0; s < 8; ++s) {
    if (stripes[s].sum > 0) {
      const float weight = expf(stripes[s].peak - peak);
      sum += stripes[s].sum * weight;
      const float4 x = stripes[s].value[lane];
      y.x += x.x * weight;
      y.y += x.y * weight;
      y.z += x.z * weight;
      y.w += x.w * weight;
    }
  }
  const float4 g = reinterpret_cast<const float4*>(gate)[lane];
  reinterpret_cast<float4*>(out)[lane] = make_float4(
      DevRoundBf16((y.x / sum) * DevSigmoid(g.x)), DevRoundBf16((y.y / sum) * DevSigmoid(g.y)),
      DevRoundBf16((y.z / sum) * DevSigmoid(g.z)), DevRoundBf16((y.w / sum) * DevSigmoid(g.w)));
}

template <bool Full>
__global__ void __launch_bounds__(256) InklingAttnGatedSlotsGqa3Kernel(
    const float* q, SlotPointers<uint16_t> ks, SlotPointers<uint16_t> vs, const float* bias,
    const float* sinks, const float* gate, SlotBatchMeta8 meta, const int* positions,
    int extent, int window, float* out) {
  const int b = blockIdx.y, kvh = blockIdx.x;
  const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5), lane = threadIdx.x & 31;
  const int pos = __builtin_amdgcn_readfirstlane(positions ? positions[b] : meta.pos[b]);
  const int cap = Full ? 0 : __builtin_amdgcn_readfirstlane(meta.kv_cap[b]);
  const KvPages pages = meta.pages[b];
  const uint16_t* k = SlotAddress(ks, b);
  const uint16_t* v = SlotAddress(vs, b);
  const size_t first = (size_t(b) * gridDim.x + kvh) * 3;
  const size_t dim = size_t(gridDim.x) * 128, stride = 8 * dim;
  const int start = Full ? 0 : max(0, pos - window + 1);
  float4 query[3];
#pragma unroll
  for (int h = 0; h < 3; ++h) {
    const float* x = q + (first + h) * 128 + lane;
    query[h] = make_float4(x[0], x[32], x[64], x[96]);
  }
  __shared__ Gqa3Stripe stripes[3][8];
  AttentionWave a[3]{};
  for (int pk = start + wave; pk <= pos;) {
    const auto run = AttentionSpan(pk, pos, pos + 1, cap, Full, false, pages.table);
    const auto row = pages.Row(k, v, run.offset, dim);
    const uint16_t* kr = row.k + kvh * 128;
    const uint16_t* vr = row.v + kvh * 128;
    const float* bt = bias + first * extent;
    Gqa3Key current = LoadGqa3Key(kr, vr);
    int i = 0;
    for (; i + 2 < run.keys; i += 2) {
      const auto second = LoadGqa3Key(kr + (i + 1) * stride, vr + (i + 1) * stride);
      const auto next = LoadGqa3Key(kr + (i + 2) * stride, vr + (i + 2) * stride);
      __builtin_amdgcn_sched_barrier(0);
      AttendGqa3(a, query, current, bt, pos - pk - 8 * i, extent);
      AttendGqa3(a, query, second, bt, pos - pk - 8 * (i + 1), extent);
      current = next;
    }
    AttendGqa3(a, query, current, bt, pos - pk - 8 * i, extent);
    if (++i < run.keys) {
      AttendGqa3(a, query, LoadGqa3Key(kr + i * stride, vr + i * stride), bt, pos - pk - 8 * i, extent);
    }
    pk += run.keys * 8;
  }
#pragma unroll
  for (int h = 0; h < 3; ++h) {
    if (!lane) {
      stripes[h][wave].peak = a[h].peak;
      stripes[h][wave].sum = a[h].sum;
    }
    stripes[h][wave].value[lane] = a[h].output;
  }
  __syncthreads();
  if (wave >= 3) return;
  const size_t head = first + wave;
  FinishGqa3(stripes[wave], sinks[head], gate + head * 128, out + head * 128);
}

inline void LaunchGatedSlotsGqa3(const float* q, SlotPointers<uint16_t> ks, SlotPointers<uint16_t> vs,
                                 const float* bias, const float* sinks, const float* gate, SlotBatchMeta8 meta,
                                 const int* positions, int slots, int kv_heads, int extent, int window,
                                 bool full, float* out, hipStream_t stream) {
  const dim3 grid(kv_heads, slots);
  if (full) {
    InklingAttnGatedSlotsGqa3Kernel<true><<<grid, 256, 0, stream>>>(
        q, ks, vs, bias, sinks, gate, meta, positions, extent, window, out);
  } else {
    InklingAttnGatedSlotsGqa3Kernel<false><<<grid, 256, 0, stream>>>(
        q, ks, vs, bias, sinks, gate, meta, positions, extent, window, out);
  }
  HIP_OK(hipGetLastError());
}

}  // namespace crucible::inkling2
