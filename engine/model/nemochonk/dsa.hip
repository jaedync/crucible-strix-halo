// Wave32 decode for the NemoChonk sparse MQA layers. No host-side selection,
// synchronization, or workspace allocation is required between tokens.
#include <hip/hip_runtime.h>

#include "../../runtime/fatal.h"
#include "dsa.h"

namespace crucible::nemochonk {
namespace {

using namespace dsa_detail;

constexpr int threads = 256;
constexpr int hist_blocks = 96;
constexpr int kIndexTile = 4 * threads;

struct DeviceWork {
  Work w;
  float denom[16];
  uint32_t prefix;
  uint32_t rank;
  uint32_t hist[hist_blocks][256];
  uint32_t tile_counts[max_context / kIndexTile];
};
static_assert(sizeof(DeviceWork) <= dsa_scratch_bytes(0));

template <class T>
__device__ __forceinline__ T wave_sum(T x) {
#pragma unroll
  for (int step = 16; step; step /= 2) x += __shfl_xor(x, step, 32);
  return x;
}

__device__ __forceinline__ float wave_max(float x) {
#pragma unroll
  for (int step = 16; step; step /= 2) x = fmaxf(x, __shfl_xor(x, step, 32));
  return x;
}

template<bool Mtp, int Heads> struct DeviceRows {
  Row<Mtp>* flat;
  void* const* segments;
  const int32_t* pages;
  __device__ Row<Mtp>& operator[](int pos) const {
    if constexpr (Heads == 4) return flat[pos];
    const int p = pos+int(Mtp), id = pages[p>>6];
    return static_cast<Row<Mtp>*>(segments[id>>10])[(id&1023)*64+(p&63)];
  }
};

// One wave per 128-value group: K0, K1, V0, V1, IK, one per IQ head.
// For a short prefix every row participates, so only IK needs to be cached.
template <bool Mtp, int Heads, bool Teach = false>
__global__ void __launch_bounds__((5+Heads)*32) prepare(
    const float* k, const float* v, const float* iq, const float* ik,
    const float* iw, DeviceRows<Mtp,Heads> rows, DeviceWork* work, int pos) {
  const int t = threadIdx.x, lane = t % 32, wave = t / 32;
  if constexpr (Teach) {
    pos += blockIdx.x;
    k += size_t(blockIdx.x)*256;
    v += size_t(blockIdx.x)*256;
    ik += size_t(blockIdx.x)*128;
  } else if (pos < topk) {
    for (int i = t; i <= pos; i += (5+Heads)*32) work->w.selected[i] = i;
    if (wave >= 5) return;
  } else if (t == 0) {
    work->prefix = 0;
    work->rank = topk;
  }
  auto& row = rows[pos];
  const int group = wave % 2;
  const float* src = wave < 4 ? (wave < 2 ? k : v) + group * 128
                     : wave == 4 ? ik : iq + (wave - 5) * 128;
  if constexpr (Mtp) {
    if (wave < 4) {
#pragma unroll
      for (int d = lane; d < 128; d += 32) row.kv[wave / 2][group * 128 + d] = pack_bf16(src[d]);
      return;
    }
  }
  float vals[4], peak = 0;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    vals[j] = src[lane + j * 32];
    peak = fmaxf(peak, fabsf(vals[j]));
  }
  const float scale = scale_for(wave_max(peak));
  const float inv = scale == 0 ? 0 : 1.0f / scale;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int d = lane + j * 32;
    const uint8_t code = pack_fp8(vals[j] * inv);
    if (wave < 4) {
      if constexpr (!Mtp) row.kv[wave / 2][group * 128 + d] = code;
    } else if (wave == 4) {
      row.index.codes[d] = code;
    } else {
      work->w.iq[wave - 5][d] = unpack_fp8(code);
    }
  }
  if (lane == 0) {
    if (wave < 4) {
      if constexpr (!Mtp) row.scales[wave / 2][group] = scale;
    } else if (wave == 4) {
      row.index.scale = scale;
    } else {
      work->w.weights[wave - 5] = iw[wave - 5] * scale * (Heads == 4 ? index_scale : 1.f/32);
    }
  }
}

// Each wave reads exactly one index vector per iteration. All query
// heads reuse the same four FP8 values in each lane.
template <bool Mtp, int Heads>
__global__ void __launch_bounds__(threads) score_rows(
    DeviceRows<Mtp,Heads> rows, const DeviceWork* work, uint32_t* keys, int n) {
  const int t = threadIdx.x, lane = t % 32;
  __shared__ float lut[256];
  lut[t] = unpack_fp8(uint8_t(t));
  float q[Heads][4];
#pragma unroll
  for (int h = 0; h < Heads; ++h)
#pragma unroll
    for (int j = 0; j < 4; ++j) q[h][j] = work->w.iq[h][lane * 4 + j];
  __syncthreads();
  for (int i = blockIdx.x * 8 + t / 32; i < n; i += gridDim.x * 8) {
    const auto& index = rows[i].index;
    uint32_t word;
    __builtin_memcpy(&word, index.codes + 4 * lane, sizeof(word));
    float k[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) k[j] = lut[(word >> (j * 8)) & 255u];
    float score = 0;
#pragma unroll
    for (int h = 0; h < Heads; ++h) {
      // The signed products must round independently before the head sum.
#pragma clang fp contract(off)
      float dot = 0;
#pragma unroll
      for (int j = 0; j < 4; ++j) dot = fmaf(q[h][j], k[j], dot);
      score += fmaxf(0.0f, wave_sum(dot)) * work->w.weights[h];
    }
    if (lane == 0) keys[i] = score_key(score * index.scale);
  }
}

// Exclusive scan over a 256-thread block. Packed counts are safe here:
// neither 16-bit field can exceed the 1024 entries in a tile.
__device__ __forceinline__ uint32_t scan(uint32_t value) {
  const int lane = threadIdx.x % 32, wave = threadIdx.x / 32;
  __shared__ uint32_t totals[8];
  uint32_t sum = value;
#pragma unroll
  for (int offset = 1; offset < 32; offset *= 2) {
    const uint32_t other = __shfl_up(sum, offset, 32);
    if (lane >= offset) sum += other;
  }
  if (lane == 31) totals[wave] = sum;
  __syncthreads();
#pragma unroll
  for (int i = 0; i < 7; ++i) if (wave > i) sum += totals[i];
  return sum - value;
}

// Find the kth largest key, one byte per pass. Only matching prefixes
// enter the next histogram. No atomic operation decides which ties win.
__global__ void __launch_bounds__(threads) histogram(
    DeviceWork* work, const uint32_t* keys, int n, int shift) {
  const int t = threadIdx.x;
  __shared__ uint32_t bins[8][256];
#pragma unroll
  for (int wave = 0; wave < 8; ++wave) bins[wave][t] = 0;
  __syncthreads();
  const uint32_t prefix = work->prefix, mask = 0xffffff00u << shift;
  for (int i = blockIdx.x * threads + t; i < n; i += gridDim.x * threads) {
    const uint32_t key = keys[i];
    if ((key & mask) == prefix) atomicAdd(&bins[t / 32][(key >> shift) & 255], 1u);
  }
  __syncthreads();
  uint32_t count = 0;
#pragma unroll
  for (int wave = 0; wave < 8; ++wave) count += bins[wave][t];
  work->hist[blockIdx.x][t] = count;
}

__global__ void __launch_bounds__(threads) choose_byte(DeviceWork* work, int blocks, int shift) {
  const uint32_t bin = 255 - threadIdx.x;
  uint32_t count = 0;
  for (int i = 0; i < blocks; ++i) count += work->hist[i][bin];
  const uint32_t rank = work->rank;
  const uint32_t before = scan(count);
  if (before < rank && rank <= before + count) {
    work->prefix |= bin << shift;
    work->rank = rank - before;
  }
}

__device__ __forceinline__ uint32_t classify(uint32_t key, uint32_t cutoff) {
  return key > cutoff ? 1u : key == cutoff ? 0x10000u : 0u;
}

__global__ void __launch_bounds__(threads) count_tiles(DeviceWork* work, const uint32_t* keys, int n) {
  const int t = threadIdx.x;
  const uint32_t cutoff = work->prefix;
  uint32_t counts = 0;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int i = blockIdx.x * kIndexTile + t + j * threads;
    if (i < n) counts += classify(keys[i], cutoff);
  }
  const uint32_t total = scan(counts) + counts;
  if (t == threads - 1) work->tile_counts[blockIdx.x] = total;
}

// At the final cutoff, rank is the exact number of ties to take. Combine
// tile, thread, and row prefixes to gather in chronological order.
__global__ void __launch_bounds__(threads) gather(DeviceWork* work, const uint32_t* keys, int n) {
  const int t = threadIdx.x, first = blockIdx.x * kIndexTile + t * 4;
  const uint32_t cutoff = work->prefix, take = work->rank;
  __shared__ uint32_t prior_gt, prior_eq;
  if (t < 32) {
    uint32_t gt = 0, eq = 0;
    for (unsigned i = t; i < blockIdx.x; i += 32) {
      const uint32_t c = work->tile_counts[i];
      gt += c & 0xffffu;
      eq += c >> 16;
    }
    gt = wave_sum(gt);
    eq = wave_sum(eq);
    if (t == 0) {
      prior_gt = gt;
      prior_eq = eq;
    }
  }
  uint32_t marks[4], counts = 0;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    marks[j] = first + j < n ? classify(keys[first + j], cutoff) : 0;
    counts += marks[j];
  }
  const uint32_t offset = scan(counts);  // Also publishes prior_gt and prior_eq.
  uint32_t gt = prior_gt + (offset & 0xffffu), eq = prior_eq + (offset >> 16);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    if (marks[j] == 1 || (marks[j] && eq < take)) {
      work->w.selected[gt + (eq < take ? eq : take)] = first + j;
    }
    gt += marks[j] & 0xffffu;
    eq += marks[j] >> 16;
  }
}

// Each block dequantizes one key once for all sixteen query heads.
template <bool Mtp, int Heads>
__global__ void __launch_bounds__(threads) qk_logits(
    const float* q, DeviceRows<Mtp,Heads> rows, DeviceWork* work) {
  const int t = threadIdx.x, lane = t % 32;
  const int i = blockIdx.x;
  const auto& row = rows[work->w.selected[i]];
  __shared__ float key[256];
  if constexpr (Mtp) key[t] = unpack_bf16(row.kv[0][t]);
  else key[t] = unpack_fp8(row.kv[0][t]) * row.scales[0][t / 128];
  __syncthreads();
#pragma unroll
  for (int h = t / 32; h < 16; h += 8) {
    float dot = 0;
#pragma unroll
    for (int d = lane; d < 256; d += 32) dot = fmaf(q[h * 256 + d], key[d], dot);
    dot = wave_sum(dot);
    if (lane == 0) work->w.logits[h][i] = dot / 16.0f;
  }
}

__global__ void __launch_bounds__(threads) softmax(DeviceWork* work, int count) {
  const int t = threadIdx.x;
  float* p = work->w.logits[blockIdx.x];
  float vals[topk / threads];
  float peak = -INFINITY;
#pragma unroll
  for (int j = 0; j < topk / threads; ++j) {
    const int i = t + j * threads;
    vals[j] = i < count ? p[i] : -INFINITY;
    peak = fmaxf(peak, vals[j]);
  }
  __shared__ float maxima[8], sums[threads];
  peak = wave_max(peak);
  if (t % 32 == 0) maxima[t / 32] = peak;
  __syncthreads();
#pragma unroll
  for (int j = 0; j < 8; ++j) peak = fmaxf(peak, maxima[j]);
  float sum = 0;
#pragma unroll
  for (int j = 0; j < topk / threads; ++j) {
    const int i = t + j * threads;
    if (i < count) {
      const float weight = expf(vals[j] - peak);
      p[i] = weight;
      sum += weight;
    }
  }
  sums[t] = sum;
  __syncthreads();
#pragma unroll
  for (int stride = 128; stride >= 32; stride /= 2) {
    if (t < stride) sums[t] += sums[t + stride];
    __syncthreads();
  }
  if (t < 32) {
    sum = wave_sum(sums[t]);
    if (t == 0) work->denom[blockIdx.x] = sum;
  }
}

template <bool Mtp, int Heads>
__global__ void __launch_bounds__(threads) weighted_values(
    float* y, DeviceRows<Mtp,Heads> rows, const DeviceWork* work, int count) {
  const int t = threadIdx.x, lane = t % 32, wave = t / 32;
  const int h = blockIdx.y, d = blockIdx.x * 32 + lane;
  __shared__ float partial[8][32];
  __shared__ float lut[256];
  if constexpr (!Mtp) {
    lut[t] = unpack_fp8(uint8_t(t));
    __syncthreads();
  }
  // Two independent accumulators per wave. Keep the same sixteen shards
  // and merge order for a short prefix, a full top-k, and replay.
  float acc[2]{};
  for (int i = wave; i < count; i += 16) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int slot = i + 8 * j;
      if (slot < count) {
        const auto& row = rows[work->w.selected[slot]];
        float value;
        if constexpr (Mtp) value = unpack_bf16(row.kv[1][d]);
        else value = lut[row.kv[1][d]] * row.scales[1][d / 128];
        acc[j] = fmaf(work->w.logits[h][slot], value, acc[j]);
      }
    }
  }
  partial[wave][lane] = acc[0] + acc[1];
  __syncthreads();
  if (wave == 0) {
    float out = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) out += partial[j][lane];
    y[h * 256 + d] = out / work->denom[h];
  }
}

void check_launch() {
  const hipError_t status = hipGetLastError();
  if (status != hipSuccess)
    throw crucible::FatalError(crucible::FatalKind::kDevice, 1, hipGetErrorString(status));
}

template <bool Mtp, int Heads = 4>
void launch(float* y, const float* q, const float* k, const float* v,
            const float* iq, const float* ik, const float* iw,
            void* cache, void* scratch, int pos, void* const* segments = nullptr, const int32_t* pages = nullptr) {
  DeviceRows<Mtp,Heads> rows{static_cast<Row<Mtp>*>(cache),segments,pages};
  auto* work = static_cast<DeviceWork*>(scratch);
  const int n = pos + 1;
  prepare<Mtp,Heads><<<1, (5+Heads)*32>>>(k, v, iq, ik, iw, rows, work, pos);
  check_launch();
  if (n > topk) {
    auto* keys = score_keys(scratch);
    score_rows<Mtp,Heads><<<std::min((n + 7) / 8, 4096), threads>>>(rows, work, keys, n);
    check_launch();
    const int tiles = (n + kIndexTile - 1) / kIndexTile;
    const int blocks = std::min(tiles, hist_blocks);
    for (int shift = 24; shift >= 0; shift -= 8) {
      histogram<<<blocks, threads>>>(work, keys, n, shift);
      check_launch();
      choose_byte<<<1, threads>>>(work, blocks, shift);
      check_launch();
    }
    count_tiles<<<tiles, threads>>>(work, keys, n);
    check_launch();
    gather<<<tiles, threads>>>(work, keys, n);
    check_launch();
  }
  const int count = std::min(n, topk);
  for (int first = 0; first < Heads*4; first += 16) {
    qk_logits<Mtp,Heads><<<count, threads>>>(q+first*256, rows, work);
    check_launch();
    softmax<<<16, threads>>>(work, count);
    check_launch();
    weighted_values<Mtp,Heads><<<dim3(8, 16), threads>>>(y+first*256, rows, work, count);
    check_launch();
  }
}

}  // namespace

void gpu_dsa(float* y, const float* q, const float* k, const float* v,
             const float* iq, const float* ik, const float* iw,
             void* cache, void* scratch, int pos, bool mtp) {
  dsa_detail::check_args(y, q, k, v, iq, ik, iw, cache, scratch, pos);
  if (mtp) launch<true>(y, q, k, v, iq, ik, iw, cache, scratch, pos);
  else launch<false>(y, q, k, v, iq, ik, iw, cache, scratch, pos);
}

void gpu_flash_teach(const float* k, const float* v, const float* ik, void* const* segments,
                     const int32_t* pages, int pos, int count) {
  DeviceRows<true,8> rows{nullptr,segments,pages};
  prepare<true,8,true><<<count,5*32>>>(k,v,nullptr,ik,nullptr,rows,nullptr,pos);
  check_launch();
}

void gpu_flash_dsa(float* y, const float* q, const float* k, const float* v,
                   const float* iq, const float* ik, const float* iw, void* const* segments,
                   const int32_t* pages, void* scratch, int pos, bool draft) {
  if (draft) launch<true,8>(y,q,k,v,iq,ik,iw,nullptr,scratch,pos,segments,pages);
  else launch<false,8>(y,q,k,v,iq,ik,iw,nullptr,scratch,pos,segments,pages);
}
}  // namespace crucible::nemochonk
