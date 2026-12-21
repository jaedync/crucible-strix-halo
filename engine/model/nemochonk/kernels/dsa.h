// NemoChonk target-model DSA, gfx1151 Wave32. The MTP draft uses a different KV type.
#pragma once

#include "formats.h"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#if defined(__HIPCC__) || defined(__HIP__)
#include <hip/hip_runtime.h>
#define NEMO_DSA_HD __host__ __device__
#else
#define NEMO_DSA_HD
#endif

namespace crucible::nemochonk::kernels {

inline constexpr int kDsaTopK = 2048;
inline constexpr int kDsaContext = 1 << 20;
inline constexpr int kDsaMaxSegments = 256;
inline constexpr int kDsaSegmentTableSlots = kDsaMaxSegments + 1;  // Slot 256 holds private per-slot overflow pages.
inline constexpr int kDsaSegShift = 10;                            // 1024 pages per segment (bitshift, zero udiv).
inline constexpr int kDsaSegMask = (1 << kDsaSegShift) - 1;

// All cache bytes encode finite E4M3FN (bias 7, maximum 448), not FNUZ.
// Each scale is zero or a power of two in FP32. The decoded K/V times its scale must fit FP32.
struct alignas(16) DsaKvRow {
  uint8_t k[256];
  uint8_t v[256];
  float scale[4];  // K[0:128], K[128:256], V[0:128], V[128:256]
};

// The draft keeps its keys and values in BF16. Only the index shares the target format.
struct alignas(16) DsaDraftRow { uint16_t kv[2][256]; };

// Contiguous 64-token pages, unshuffled. Do not interleave a scale after each key.
struct alignas(16) DsaIndexPage {
  uint8_t k[64][128];
  float scale[64];
};

struct alignas(16) DsaIndexQuery {
  uint8_t q[4][128];
  float weight[4];  // Signed weights_proj[h] * q_scale[h] / sqrt(4 * 128).
};
static_assert(sizeof(DsaKvRow) == 528 && sizeof(DsaIndexPage) == 8448 && sizeof(DsaIndexQuery) == 528);

// One contiguous request. Query r can see positions [0, first + r], clipped to the cache.
// When page_ids is non-null, logical position p maps to physical page page_ids[p >> 6], slot p & 63.
struct DsaBatch {
  int queries;  // 0..65535
  int context;  // 0..kDsaContext
  int first;    // First query position. Use -1 for an empty first prefix.
  const int32_t* page_ids = nullptr;
  void* const* kv_segs = nullptr;
  DsaIndexPage* const* idx_segs = nullptr;

  NEMO_DSA_HD constexpr int visible(int r) const {
    const int n = first + r + 1;
    return n < context ? n : context;
  }
  constexpr bool valid() const {
    return queries >= 0 && queries <= 65535 && context >= 0 && context <= kDsaContext &&
           first >= -1 && first < kDsaContext;
  }
};

namespace dsa_detail {

// The checkpoint has no amax floor. Round amax/448 up to a power of two.
NEMO_DSA_HD constexpr float scale(float amax) {
  const uint32_t bits = __builtin_bit_cast(uint32_t, amax / 448.0f);
  return __builtin_bit_cast(float, (bits + 0x7fffffu) & 0x7f800000u);
}

NEMO_DSA_HD constexpr uint8_t encode(float x) { return format::EncodeE4(x); }
NEMO_DSA_HD constexpr uint32_t half_pair(uint32_t x) { return format::HalfPair(x); }

// HalfPair stores x * 2^-8. Convert to units of the smallest E4M3FN step, 2^-9.
NEMO_DSA_HD constexpr int index_units(_Float16 half) { return int(float(half) * 0x1p17f); }

// The full dot in these units is at most 128 * (448 * 512)^2 < 2^43 in magnitude.
// Both pieces fit FP32 exactly. Scale by 2^-18 and round once, without an i64 cast to FP32.
NEMO_DSA_HD constexpr float index_dot(int64_t sum) {
  const int high = int(sum >> 20), low = int(sum & 0xfffff);
  return float(high) * 4.0f + float(low) * 0x1p-18f;
}

// Ascending unsigned order for finite floats. Reserve 0 for excluded positions.
NEMO_DSA_HD constexpr uint32_t score_key(float score) {
  const unsigned bits = __builtin_bit_cast(uint32_t, score);
  const unsigned mag = bits & 0x7fffffffu;
  if (mag >= 0x7f800000u) return 0;
  if (!mag) return 0x80000000u;
  return bits >> 31 ? ~bits : bits ^ 0x80000000u;
}

// Wave32 ballots give the two inclusive counts without a five-step shuffle scan.
NEMO_DSA_HD constexpr unsigned winner_prefix(unsigned above, unsigned equal, unsigned lane) {
  const unsigned mask = ~0u >> (31 - lane);
  return unsigned(__builtin_popcount(above & mask)) | (unsigned(__builtin_popcount(equal & mask)) << 16);
}

struct RadixCut { unsigned pivot, need; };

// When the entire bin fits, all its suffixes win. Use a strict lower
// bound so emission needs no further tie break. Key zero is always excluded.
NEMO_DSA_HD constexpr RadixCut radix_cut(unsigned prefix, unsigned count, unsigned need) {
  return count == need ? RadixCut{prefix ? prefix - 1 : 0, 0} : RadixCut{prefix, need};
}

template <class T>
NEMO_DSA_HD inline const T* resolve_seg_row_const(const T* flat, void* const* segs, int phys, int slot) {
  return segs ? (static_cast<const T*>(segs[phys >> kDsaSegShift]) + size_t(phys & kDsaSegMask) * 64 + size_t(slot))
              : (flat + size_t(phys) * 64 + size_t(slot));
}

NEMO_DSA_HD inline const DsaIndexPage* resolve_seg_page_const(const DsaIndexPage* flat,
                                                             DsaIndexPage* const* segs, int phys) {
  return segs ? (segs[phys >> kDsaSegShift] + size_t(phys & kDsaSegMask)) : (flat + size_t(phys));
}

// Consecutive groups of eight belong to consecutive splits.
NEMO_DSA_HD constexpr int split_position(int split, int splits, int i) {
  return (split + (i / 8) * splits) * 8 + (i & 7);
}

template <bool Draft, class Row>
NEMO_DSA_HD inline const Row* selected_row(const Row* cache, void* const* segs, const int32_t* pages,
                                           const int* ids, int pos, int span, int visible) {
  if (pos >= span) return nullptr;
  const int id = ids ? ids[pos] : pos;
  if (unsigned(id) >= unsigned(visible)) return nullptr;
  if (!pages) return cache + id;
  const int sp = id + int(Draft);
  return resolve_seg_row_const(cache, segs, pages[sp >> 6], sp & 63);
}

// The launch requires a multiple of 16 for each window start. Every lane
// in the wave therefore uses the same page, including on a partial tile.
NEMO_DSA_HD inline const DsaIndexPage* tile_page(const DsaIndexPage* pages, DsaIndexPage* const* segs,
                                               const int32_t* ids, int start) {
  const int page = start >> 6;
  return ids ? resolve_seg_page_const(pages, segs, ids[page]) : pages + page;
}

struct alignas(16) Partial {
  float numerator[256], residual[256];
  float maximum, denominator, denom_error;
};

// Reuse this expanded prefix across prompt queries only. The persistent
// cache and all snapshots retain the original FP8 representation.
inline constexpr int kPanelStart = 128, kPanelLimit = 32768;
// Keep a long prompt's packed keys to 12 MiB per window on a 32 MiB MALL.
inline constexpr int kPanelWindow = 16384;
// The unused tail of Scratch::prepared fits ten full windows during attention.
inline constexpr int kRetainedKeys = 10 * kPanelWindow;
inline constexpr bool retain_window(int end) { return end <= kRetainedKeys; }
// With separate storage, MQA can overwrite even a single oversized window.
inline constexpr bool pack_window(bool pack_keys, bool retained, int end) {
  return pack_keys || (retained && !retain_window(end));
}
inline constexpr int kRetainedKeysF16 = 29 * kPanelWindow;  // 475,136 keys (123.5 MB <= retained Karatsuba storage)
inline constexpr bool retain_window_f16(int end) { return end <= kRetainedKeysF16; }
inline constexpr bool pack_window_f16(bool pack_keys, bool retained, int end) {
  return pack_keys || (retained && !retain_window_f16(end));
}
inline constexpr int kQueryTiles = 2;
inline constexpr int kQueryTilesF16 = 4;
// One PanelIndexScores X-block scores 4 * kQueryTiles = 8 queries. Below this
// width, per-batch key packing exceeds the scalar fallback cost.
inline constexpr int kPanelMinQueries = 4 * kQueryTiles;
static_assert(kPanelLimit % 64 == 0 && kPanelWindow % 64 == 0 && kPanelWindow <= kPanelLimit);
static_assert(kRetainedKeysF16 % kPanelWindow == 0);

}  // namespace dsa_detail
#undef NEMO_DSA_HD

// The unsplit path needs no workspace. Otherwise provide 16-byte aligned device storage.
inline constexpr size_t dsa_workspace_bytes(int queries, int splits) {
  return queries > 0 && queries <= 65535 && splits > 1 && splits <= 128
             ? size_t(queries) * 16 * splits * sizeof(dsa_detail::Partial)
             : 0;
}

// IndexPanel scratch count required by launch_dsa_panel_scores.
// key_window == 0 uses one window covering the full context.
inline constexpr size_t dsa_panel_scratch_panels(int context, int queries, int key_window = 0) {
  if (context <= 0 || queries <= 0) return 0;
  if (key_window < 0 || (key_window & 15)) return 0;
  const int span = (key_window > 0 && context > key_window) ? key_window : context;
  return size_t((span + 15) / 16) + size_t((queries + 3) / 4);
}

// Dispatch windowed exact panel scoring for long prefixes (context > kPanelLimit)
// only on non-exact, non-draft prompt batches with scratch and at least one full X-block.
inline constexpr bool dsa_use_windowed_panel_scores(bool panel, bool draft, bool has_scratch,
                                                    int context, int batch_queries) {
  return panel && !draft && has_scratch && context > dsa_detail::kPanelLimit &&
         batch_queries >= dsa_detail::kPanelMinQueries;
}

#if defined(__HIPCC__) || defined(__HIP__)
namespace dsa_detail {

using Half2 = _Float16 __attribute__((ext_vector_type(2)));
using DsaU32x4 = unsigned __attribute__((ext_vector_type(4)));
using I32x4 = int __attribute__((ext_vector_type(4)));
using F32x4 = float __attribute__((ext_vector_type(4)));
inline constexpr float inf = __builtin_inff();

__device__ __forceinline__ float wave_max(float x) {
#pragma unroll
  for (int d = 16; d; d >>= 1) x = fmaxf(x, __shfl_xor(x, d, 32));
  return x;
}

// TwoSum recovers the low bits of a + b even if the larger operand comes last.
__device__ __forceinline__ float add_error(float a, float b, float sum) {
  const float v = sum - a;
  return (a - (sum - v)) + (b - v);
}

// Keep both residuals at each level. A later cancellation can expose either one.
template <int Width>
__device__ __forceinline__ float wave_sum(float sum, float residual = 0) {
#pragma unroll
  for (int d = Width / 2; d; d >>= 1) {
    const float other = __shfl_xor(sum, d, Width);
    const float next = sum + other;
    residual = (residual + __shfl_xor(residual, d, Width)) + add_error(sum, other, next);
    sum = next;
  }
  return sum + residual;
}

// One Wave32 quantizes one contiguous group. The zero block has no scale floor.
__device__ __forceinline__ float pack_group(const float* x, uint8_t* dst) {
  const int offset = (threadIdx.x & 31) * 4;
  F32x4 values;
  __builtin_memcpy(&values, x + offset, sizeof(values));
  const float m = fmaxf(fmaxf(fabsf(values[0]), fabsf(values[1])),
                        fmaxf(fabsf(values[2]), fabsf(values[3])));
  const float s = scale(wave_max(m));
  const float inverse = s == 0 ? 0 : 1.0f / s;
  unsigned packed = 0;
#pragma unroll
  for (int i = 0; i < 4; ++i) packed |= unsigned(encode(values[i] * inverse)) << (8 * i);
  __builtin_memcpy(dst + offset, &packed, 4);
  return s;
}

template <class T>
__device__ __forceinline__ T* resolve_seg_row(T* flat, void* const* segs, int phys, int slot) {
  return segs ? (static_cast<T*>(segs[phys >> kDsaSegShift]) + size_t(phys & kDsaSegMask) * 64 + size_t(slot))
              : (flat + size_t(phys) * 64 + size_t(slot));
}

__device__ __forceinline__ DsaIndexPage* resolve_seg_page(DsaIndexPage* flat, DsaIndexPage* const* segs, int phys) {
  return segs ? (segs[phys >> kDsaSegShift] + size_t(phys & kDsaSegMask)) : (flat + size_t(phys));
}

template <class = void>
__global__ void __launch_bounds__(128) pack_kv(const float* __restrict__ k, const float* __restrict__ v,
                                               DsaKvRow* __restrict__ dst, const int32_t* __restrict__ page_ids = nullptr,
                                               int first = 0, void* const* kv_segs = nullptr) {
  const int token = blockIdx.x, g = threadIdx.x >> 5;
  const int offset = (g & 1) * 128;
  const float* x = (g < 2 ? k : v) + token * 256 + offset;
  const int pos = first + token;
  DsaKvRow& row = page_ids ? *resolve_seg_row(dst, kv_segs, page_ids[pos >> 6], pos & 63) : dst[size_t(token)];
  const float s = pack_group(x, (g < 2 ? row.k : row.v) + offset);
  if (!(threadIdx.x & 31)) row.scale[g] = s;
}

template <class = void>
__global__ void __launch_bounds__(160) pack_index(const float* __restrict__ q, const float* __restrict__ k,
                                                  const float* __restrict__ w, DsaIndexQuery* __restrict__ dst,
                                                  DsaIndexPage* __restrict__ cache, int first,
                                                  const int32_t* __restrict__ page_ids = nullptr, int shift = 0,
                                                  DsaIndexPage* const* idx_segs = nullptr) {
  const int t = blockIdx.x, h = threadIdx.x >> 5;
  if (h < 4) {
    if (!q) return;  // Teacher forcing only refreshes the keys.
    const float s = pack_group(q + (t * 4 + h) * 128, dst[t].q[h]);
    if (!(threadIdx.x & 31)) dst[t].weight[h] = (w[t * 4 + h] * s) * 0.04419417382415922f;
  } else {
    const int sp = first + t + (page_ids ? shift : 0);
    const int logical = sp >> 6;
    const int phys = page_ids ? page_ids[logical] : logical;
    auto& page = page_ids ? *resolve_seg_page(cache, idx_segs, phys) : cache[phys];
    const int slot = sp & 63;
    const float s = pack_group(k + t * 128, page.k[slot]);
    if (!(threadIdx.x & 31)) page.scale[slot] = s;
  }
}

__device__ __forceinline__ I32x4 index_group(unsigned bytes) {
  const Half2 even = __builtin_bit_cast(Half2, half_pair(bytes));
  const Half2 odd = __builtin_bit_cast(Half2, half_pair(bytes >> 8));
  return {index_units(even[0]), index_units(odd[0]), index_units(even[1]), index_units(odd[1])};
}

// XOR within each eight-lane group. Move both halves through the register path.
template <int Mask>
__device__ __forceinline__ int64_t index_peer(int64_t x) {
  using Pair = int __attribute__((ext_vector_type(2)));
  const Pair v = __builtin_bit_cast(Pair, x);
  const Pair peer = {__builtin_amdgcn_mov_dpp(v[0], 0x160 | Mask, 15, 15, true),
                     __builtin_amdgcn_mov_dpp(v[1], 0x160 | Mask, 15, 15, true)};
  return __builtin_bit_cast(int64_t, peer);
}

// Four groups of eight lanes per wave. Each lane owns 16 columns for all four heads.
// Scan a page per block. Reuse the decoded Q over four independent groups of keys.
template <int CacheHint, class Batch=DsaBatch, bool DraftShift=false>
__global__ void __launch_bounds__(128) index_scores(const DsaIndexQuery* __restrict__ query,
                                                    const DsaIndexPage* __restrict__ pages,
                                                    float* __restrict__ scores, Batch batch) {
  const int r = blockIdx.y, lane = threadIdx.x & 7;
  const int visible = batch.visible(r);
  const int32_t* pt = nullptr;
  DsaIndexPage* const* idx_segs = nullptr;
  if constexpr (std::is_same_v<Batch, DsaBatch>) {
    pt = batch.page_ids;
    idx_segs = batch.idx_segs;
  } else {
    // A shorter sibling may not even have a page at this index.
    if (blockIdx.x*64 >= unsigned(visible)) return;
    pages = batch.rows[r].pages;
    pt = batch.rows[r].page_ids;
    idx_segs = batch.rows[r].idx_segs;
  }
  const bool shifted = DraftShift && (pt != nullptr);
  const int phys0 = pt ? __builtin_amdgcn_readfirstlane(pt[blockIdx.x]) : int(blockIdx.x);
  const bool has_next = shifted && (blockIdx.x * 64 + 63 < unsigned(visible));
  const int phys1 = has_next ? __builtin_amdgcn_readfirstlane(pt[blockIdx.x + 1]) : phys0;
  const DsaIndexPage* pg0 = pt ? resolve_seg_page_const(pages, idx_segs, phys0) : (pages + size_t(phys0));
  const DsaIndexPage* pg1 = pt ? resolve_seg_page_const(pages, idx_segs, phys1) : (pages + size_t(phys1));
  const auto& q = query[r];
  const auto resource = __builtin_amdgcn_make_buffer_rsrc(
      const_cast<DsaIndexPage*>(pg0), short(0), sizeof(DsaIndexPage), 0x31004000);
  const auto resource1 = __builtin_amdgcn_make_buffer_rsrc(
      const_cast<DsaIndexPage*>(pg1), short(0), sizeof(DsaIndexPage), 0x31004000);
  I32x4 qh[4][4];
#pragma unroll
  for (int h = 0; h < 4; ++h) {
    DsaU32x4 raw;
    __builtin_memcpy(&raw, q.q[h] + lane * 16, 16);
#pragma unroll
    for (int i = 0; i < 4; ++i) qh[h][i] = index_group(raw[i]);
  }
#pragma unroll 1
  for (int step = 0; step < 64; step += 16) {
    const int slot = step + (threadIdx.x >> 3), p = blockIdx.x * 64 + slot;
    float score = -inf;
    if (p < visible) {
      DsaU32x4 raw;
      unsigned bits;
      if constexpr (DraftShift) {
        if (shifted) {
          if (slot < 63) {
            raw = __builtin_amdgcn_raw_buffer_load_b128(resource, (slot + 1) * 128 + lane * 16, 0, CacheHint);
            bits = __builtin_amdgcn_raw_buffer_load_b32(resource, 8192 + (slot + 1) * 4, 0, CacheHint);
          } else {
            raw = __builtin_amdgcn_raw_buffer_load_b128(resource1, lane * 16, 0, CacheHint);
            bits = __builtin_amdgcn_raw_buffer_load_b32(resource1, 8192, 0, CacheHint);
          }
        } else {
          raw = __builtin_amdgcn_raw_buffer_load_b128(resource, slot * 128 + lane * 16, 0, CacheHint);
          bits = __builtin_amdgcn_raw_buffer_load_b32(resource, 8192 + slot * 4, 0, CacheHint);
        }
      } else {
        raw = __builtin_amdgcn_raw_buffer_load_b128(resource, slot * 128 + lane * 16, 0, CacheHint);
        bits = __builtin_amdgcn_raw_buffer_load_b32(resource, 8192 + slot * 4, 0, CacheHint);
      }
      // Keep even the smallest product through cancellation in a lane or across lanes.
      int64_t dot[4] = {};
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const I32x4 key = index_group(raw[i]);
#pragma unroll
        for (int h = 0; h < 4; ++h) {
#pragma unroll
          for (int d = 0; d < 4; ++d) {
            // Force a signed multiply-add. Clang otherwise emits unsigned MADs and sign corrections.
            asm("v_mad_i64_i32 %0, null, %1, %2, %0" : "+v"(dot[h]) : "v"(key[d]), "v"(qh[h][i][d]));
          }
        }
      }
      score = 0;
#pragma unroll
      for (int h = 0; h < 4; ++h) {
        dot[h] += index_peer<4>(dot[h]);
        dot[h] += index_peer<2>(dot[h]);
        dot[h] += index_peer<1>(dot[h]);
        // ReLU precedes the signed gate.
        score += fmaxf(0.0f, index_dot(dot[h])) * q.weight[h];
      }
      score *= __builtin_bit_cast(float, bits);
    }
    if (!lane && p < batch.context) scores[size_t(r) * batch.context + p] = score;
  }
}

// 256 lanes. The second barrier lets the caller immediately reuse the same LDS.
template <bool Winners = false>
__device__ __forceinline__ unsigned exclusive(unsigned x, unsigned* tails, unsigned& total) {
  const unsigned lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
  unsigned prefix = x;
  if constexpr (Winners) {
    prefix = winner_prefix(__ballot(x & 1), __ballot(x >> 16), lane);
  } else {
#pragma unroll
    for (unsigned d = 1; d < 32; d <<= 1) {
      const unsigned v = __shfl_up(prefix, d, 32);
      if (lane >= d) prefix += v;
    }
  }
  if (lane == 31) tails[wave] = prefix;
  __syncthreads();
  total = 0;
#pragma unroll
  for (unsigned w = 0; w < 8; ++w) {
    if (w < wave) prefix += tails[w];
    total += tails[w];
  }
  __syncthreads();
  return prefix - x;
}

// Find the cutoff by up to four high-to-low radix passes. Scatter winners in cache
// order. At the cutoff, consume only the first 'need' equal positions.
template <class Batch=DsaBatch>
__global__ void __launch_bounds__(256) select_ids(const float* __restrict__ scores,
                                                  int* __restrict__ ids, Batch batch, int k) {
  __shared__ unsigned bins[256], tails[8];
  __shared__ RadixCut cut;
  const int tid = threadIdx.x, r = blockIdx.x, n = batch.visible(r);
  ids += r * k;
  for (int i = tid; i < k; i += 256) ids[i] = -1;
  __syncthreads();
  if (!n) return;
  scores += size_t(r) * batch.context;
  unsigned pivot = 0, mask = 0, need = n > k ? unsigned(k) : 0;
  for (int shift = 24; shift >= 0 && need; shift -= 8) {
    bins[tid] = 0;
    __syncthreads();
    for (int i = tid; i < n; i += 256) {
      const unsigned key = score_key(scores[i]);
      if (key && (key & mask) == pivot) atomicAdd(&bins[255 - ((key >> shift) & 255)], 1u);
    }
    __syncthreads();
    const unsigned count = bins[tid];
    unsigned total;
    const unsigned prior = exclusive(count, tails, total);
    if (total < need) {
      // Fewer than k finite scores. Keep every finite score.
      pivot = need = 0;
      break;
    }
    if (prior < need && prior + count >= need) {
      cut = radix_cut(pivot | (unsigned(255 - tid) << shift), count, need - prior);
    }
    __syncthreads();
    pivot = cut.pivot;
    need = cut.need;
    mask |= 255u << shift;
  }
  unsigned greater = 0, equal = 0;
  for (int base = 0; base < n; base += 256) {
    const int p = base + tid;
    const unsigned key = p < n ? score_key(scores[p]) : 0;
    // A tile has at most 256 entries. Its two counts fit in disjoint halfwords.
    const unsigned flags = unsigned(key > pivot) | (unsigned(key && key == pivot) << 16);
    unsigned total;
    const unsigned prior = exclusive<true>(flags, tails, total);
    const unsigned eq = equal + (prior >> 16);
    if (key > pivot || (key && key == pivot && eq < need)) {
      ids[greater + (prior & 65535u) + (eq < need ? eq : need)] = p;
    }
    greater += total & 65535u;
    equal += total >> 16;
    if (greater + (equal < need ? equal : need) == unsigned(k)) break;
  }
}

__device__ __forceinline__ F32x4 unpack4(unsigned bytes, float scale) {
  const Half2 even = __builtin_bit_cast(Half2, half_pair(bytes));
  const Half2 odd = __builtin_bit_cast(Half2, half_pair(bytes >> 8));
  // Undo the binary16 bias first. A finite cache scale can be as large as 2^120.
  return F32x4{float(even[0]), float(odd[0]), float(even[1]), float(odd[1])} * 256.0f * scale;
}

// Preserve the multiplication and addition residuals separately from the next
// term. Adding them into a large opposite-signed term can discard them again.
__device__ __forceinline__ void add_product(float x, float y, float& sum, float& residual) {
  const float term = x * y;
  const float next = sum + term;
  residual += add_error(sum, term, next);
  residual += fmaf(x, y, -term);
  sum = next;
}

__device__ __forceinline__ void rescale_sum(float scale, float& sum, float& residual) {
  const float next = sum * scale;
  residual = fmaf(residual, scale, fmaf(sum, scale, -next));
  sum = next;
}

// Match the descending XOR reduction without sending five shuffles per
// logit through LDS. Only the first exchange crosses a 16-lane row.
__device__ __forceinline__ float prefill_sum(float x) {
  int bits=__float_as_int(x);
  x+=__int_as_float(__builtin_amdgcn_permlanex16(bits,bits,0x76543210u,0xfedcba98u,false,false));
  x+=__int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(x),0x168,15,15,true));
  x+=__int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(x),0x164,15,15,true));
  x+=__int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(x),0x162,15,15,true));
  return x+__int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(x),0x161,15,15,true));
}

// Each block covers all 16 heads. Eight waves load K, and eight load V. Each
// wave then owns one query head. Each lane owns four columns in each 128-group.
template <class Row, bool Prefill, class Batch=DsaBatch>
__global__ void __launch_bounds__(512) mqa(const float* __restrict__ query, const Row* __restrict__ cache,
                                          const int* __restrict__ ids, float* __restrict__ out,
                                          float* __restrict__ lse, Batch batch, int k, int splits,
                                          Partial* __restrict__ partials) {
  __shared__ F32x4 tile[2][8][2][32];  // [K/V][selected row][scale group][lane]
  __shared__ int live[8];
  const int lane = threadIdx.x & 31, head = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
  const int slot = head & 7, part = head >> 3;
  const int split = blockIdx.x, r = blockIdx.y, h = r * 16 + head;
  const int visible = batch.visible(r);
  const int32_t* pt = nullptr;
  void* const* kv_segs = nullptr;
  if constexpr (std::is_same_v<Batch, DsaBatch>) {
    pt = batch.page_ids;
    kv_segs = batch.kv_segs;
  } else {
    cache = static_cast<const Row*>(batch.rows[r].kv);
    pt = batch.rows[r].page_ids;
    kv_segs = batch.rows[r].kv_segs;
    batch.context = visible;
  }
  static_assert(std::is_same_v<Row,DsaKvRow> || std::is_same_v<Row,DsaDraftRow>);
  constexpr bool kDraftShift = std::is_same_v<Row, DsaDraftRow>;
  F32x4 q[2], acc[2] = {}, error[2] = {};
#pragma unroll
  for (int g = 0; g < 2; ++g) {
    __builtin_memcpy(&q[g], query + h * 256 + g * 128 + lane * 4, 16);
  }
  float maximum = -inf, denominator = 0, denom_error = 0;
  // The prefill planner emits a compact, causal prefix with padding only
  // at the end. The general control also accepts arbitrary holes and order.
  const int span = Prefill ? min(k,visible) : k;
  // Resolve a split in groups of 16 tiles. Coalesce ID loads and share
  // each resulting address between the K and V waves. The barrier at
  // the end of the tile protects these entries before the next refill.
  constexpr int staged = 128;
  __shared__ const Row* rows[staged];
  if (ids) ids += r * k;
  for (int base = split * 8, i = 0; base < span; base += splits * 8, i += 8) {
    const int offset = i % staged;
    if (!offset) {
      if (threadIdx.x < staged) {
        const int pos = split_position(split, splits, i + threadIdx.x);
        rows[threadIdx.x] = selected_row<kDraftShift>(cache, kv_segs, pt, ids, pos, span, visible);
      }
      __syncthreads();
    }
    const Row* row_ptr = rows[offset + slot];
    const bool valid = row_ptr != nullptr;
    if (!part && !lane) live[slot] = valid;
    const auto resource = __builtin_amdgcn_make_buffer_rsrc(
        const_cast<Row*>(row_ptr), short(0), valid ? unsigned(sizeof(Row)) : 0u, 0x31004000);
#pragma unroll
    for (int g = 0; g < 2; ++g) {
      F32x4 x = {};
      if (valid) {
        if constexpr (std::is_same_v<Row,DsaDraftRow>) {
          const auto raw = __builtin_amdgcn_raw_buffer_load_b64(
              resource, part * 512 + g * 256 + lane * 8, 0, 6);
          x = {format::Expand(raw[0]),format::Expand(raw[0]>>16),
               format::Expand(raw[1]),format::Expand(raw[1]>>16)};
        } else {
          const unsigned raw = __builtin_amdgcn_raw_buffer_load_b32(
              resource, part * 256 + g * 128 + lane * 4, 0, Prefill ? 0 : 6);
          const unsigned bits = __builtin_amdgcn_raw_buffer_load_b32(
              resource, 512 + (part * 2 + g) * 4, 0, Prefill ? 0 : 6);
          x = unpack4(raw, __builtin_bit_cast(float, bits));
        }
      }
      tile[part][slot][g][lane] = x;
    }
    __syncthreads();
    float logit[8];
    float next = maximum;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      float dot = 0, dot_error = 0;
#pragma unroll
      for (int g = 0; g < 2; ++g) {
        const F32x4 key = tile[0][i][g][lane];
#pragma unroll
        for (int d = 0; d < 4; ++d) {
          if constexpr (Prefill) dot = fmaf(q[g][d],key[d],dot);
          else add_product(q[g][d], key[d], dot, dot_error);
        }
      }
      if constexpr (Prefill) dot=prefill_sum(dot);
      else dot = wave_sum<32>(dot, dot_error);
      logit[i] = live[i] ? dot * 0.0625f : -inf;  // 1/sqrt(256)
      next = fmaxf(next, logit[i]);
    }
    // Never subtract two infinities, including on an entirely masked first tile.
    const float origin = next == -inf ? 0 : next;
    const float rescale = expf(maximum - origin);
    rescale_sum(rescale, denominator, denom_error);
#pragma unroll
    for (int g = 0; g < 2; ++g) {
#pragma unroll
      for (int d = 0; d < 4; ++d) {
        float a = acc[g][d], e = error[g][d];
        if constexpr (Prefill) a *= rescale;
        else rescale_sum(rescale, a, e);
        acc[g][d] = a;
        error[g][d] = e;
      }
    }
    maximum = next;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float p = expf(logit[i] - origin);
      add_product(p, 1, denominator, denom_error);
#pragma unroll
      for (int g = 0; g < 2; ++g) {
        const F32x4 v = tile[1][i][g][lane];
#pragma unroll
        for (int d = 0; d < 4; ++d) {
          float a = acc[g][d], e = error[g][d];
          if constexpr (Prefill) a = fmaf(p,v[d],a);
          else add_product(p, v[d], a, e);
          acc[g][d] = a;
          error[g][d] = e;
        }
      }
    }
    __syncthreads();
  }
  if (splits == 1) {
    denominator += denom_error;
    const float divisor = denominator ? denominator : 1.0f;
#pragma unroll
    for (int g = 0; g < 2; ++g) {
      const F32x4 result = (acc[g] + error[g]) / divisor;
      __builtin_memcpy(out + h * 256 + g * 128 + lane * 4, &result, 16);
    }
    if (lse && !lane) lse[h] = denominator ? maximum + logf(denominator) : inf;
  } else {
    // Another split can cancel the high part. Keep the residual until the merge.
    Partial& partial = partials[h * splits + split];
#pragma unroll
    for (int g = 0; g < 2; ++g) {
      __builtin_memcpy(partial.numerator + g * 128 + lane * 4, &acc[g], 16);
      __builtin_memcpy(partial.residual + g * 128 + lane * 4, &error[g], 16);
    }
    if (!lane) {
      partial.maximum = maximum;
      partial.denominator = denominator;
      partial.denom_error = denom_error;
    }
  }
}

// Merge unnormalized partials relative to the global maximum. Empty splits have
// maximum -inf and weight zero. This also handles more splits than populated tiles.
template <class Transform = void>
__global__ void __launch_bounds__(256) merge(const Partial* __restrict__ partials, float* __restrict__ out,
                                            float* __restrict__ lse, int splits) {
  __shared__ float weights[128], divisor;
  const int h = blockIdx.x, d = threadIdx.x;
  const Partial* src = partials + h * splits;
  if (d < 32) {
    float maximum = -inf;
    for (int s = d; s < splits; s += 32) maximum = fmaxf(maximum, src[s].maximum);
    maximum = wave_max(maximum);
    const float origin = maximum == -inf ? 0 : maximum;
    float sum = 0, error = 0;
    for (int s = d; s < splits; s += 32) {
      const float w = expf(src[s].maximum - origin);
      weights[s] = w;
      add_product(src[s].denominator, w, sum, error);
      error = fmaf(src[s].denom_error, w, error);
    }
    sum = wave_sum<32>(sum, error);
    if (!d) {
      divisor = sum ? sum : 1.0f;
      if (lse) lse[h] = sum ? maximum + logf(sum) : inf;
    }
  }
  __syncthreads();
  float numerator = 0, error = 0;
#pragma unroll 4
  for (int s = 0; s < splits; ++s) {
    add_product(weights[s], src[s].numerator[d], numerator, error);
    add_product(weights[s], src[s].residual[d], numerator, error);
  }
  float value = (numerator + error) / divisor;
  if constexpr (!std::is_void_v<Transform>) value = Transform{}(value);
  out[h * 256 + d] = value;
}

// Each panel contains sixteen keys or four queries of four heads each.
// Store three balanced base-64 digits and their pair sums. Six signed-byte
// WMMAs then recover the full product, including all cancellation bits.
struct IndexPanel {
  I32x4 data[8][6][16];  // [16-column group][digit or pair][key or head]
  float scale[16];       // Key panels only. Reuse with every query block.
};

static __global__ void PackIndexPanels(const DsaIndexQuery* query, const DsaIndexPage* pages,
                                       IndexPanel* keys, IndexPanel* queries, DsaBatch batch,
                                       int key_tiles, int key_start, int key_end) {
  const int i = threadIdx.x / 8, j = threadIdx.x % 8;
  const bool key = int(blockIdx.x) < key_tiles;
  const int tile = key ? blockIdx.x : blockIdx.x - key_tiles;
  DsaU32x4 raw = {};
  if (key) {
    const int start = key_start + tile * 16;
    const auto* pg = tile_page(pages, batch.idx_segs, batch.page_ids, start);
    if (start + i < key_end) __builtin_memcpy(&raw, pg->k[(start & 63) + i] + 16 * j, 16);
    // One contiguous scale load per tile. Never read beyond a short last page.
    if (threadIdx.x < 16 && start + int(threadIdx.x) < key_end)
      keys[tile].scale[threadIdx.x] = pg->scale[(start & 63) + threadIdx.x];
  } else {
    // WMMA gives alternating rows to the two half waves. Interleave two
    // queries so that each lane gets all four heads in projection order.
    const int r = tile * 4 + (i / 8) * 2 + (i & 1), h = (i / 2) % 4;
    if (r < batch.queries) __builtin_memcpy(&raw, query[r].q[h] + 16 * j, 16);
  }
  using Bytes = signed char __attribute__((ext_vector_type(16)));
  Bytes a, b, c;
#pragma unroll
  for (int d = 0; d < 4; ++d) {
    const auto v = index_group(raw[d]);
#pragma unroll
    for (int l = 0; l < 4; ++l) {
      // v = 4096*a + 64*b + c, |a| <= 56, b and c in [-32, 31].
      const int mid = (v[l] + 32) >> 6, high = (mid + 32) >> 6;
      a[4 * d + l] = high;
      b[4 * d + l] = mid - high * 64;
      c[4 * d + l] = v[l] - mid * 64;
    }
  }
  const Bytes terms[6] = {a, b, c, a + b, a + c, b + c};
  auto& panel = (key ? keys : queries)[tile];
#pragma unroll
  for (int d = 0; d < 6; ++d) panel.data[j][d][i] = __builtin_bit_cast(I32x4, terms[d]);
}

template <bool WindowLocal = false>
static __global__ void __launch_bounds__(256)
    PanelIndexScores(const DsaIndexQuery* __restrict__ query,
                     const IndexPanel* __restrict__ keys, const IndexPanel* __restrict__ queries,
                     float* __restrict__ scores, DsaBatch batch, int key_start, int key_end,
                     int score_stride = 0) {
  const int tile = blockIdx.y * 8 + threadIdx.x / 32, lane = threadIdx.x % 16;
  if (tile * 16 >= key_end - key_start) return;
  const int p = key_start + tile * 16 + lane, first = blockIdx.x * kQueryTiles;
  using I8 = int __attribute__((ext_vector_type(8)));
  I8 dot[kQueryTiles][6] = {};
  // Each accumulator has magnitude <= 128 * 88^2. Reuse each key across queries.
#pragma unroll 2
  for (int j = 0; j < 8; ++j) {
#pragma unroll
    for (int t = 0; t < kQueryTiles; ++t) {
      const auto& q = queries[min(first + t, (batch.queries - 1) / 4)];
#pragma unroll
      for (int d = 0; d < 6; ++d) {
        dot[t][d] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
            true, q.data[j][d][lane], true, keys[tile].data[j][d][lane], dot[t][d], false);
      }
    }
  }
  if (p >= key_end) return;
  const float page_scale = keys[tile].scale[lane];
#pragma unroll
  for (int t = 0; t < kQueryTiles; ++t) {
#pragma unroll
    for (int pair = 0; pair < 2; ++pair) {
      const int r = (first + t) * 4 + pair * 2 + (threadIdx.x / 16) % 2;
      if (r >= batch.queries) continue;
      float score = 0;
#pragma unroll
      for (int h = 0; h < 4; ++h) {
        const int i = pair * 4 + h;
        const int aa = dot[t][0][i], bb = dot[t][1][i], cc = dot[t][2][i];
        // (a+b)(a'+b') - aa' - bb' recovers both cross terms.
        const int ab = dot[t][3][i] - aa - bb, ac = dot[t][4][i] - aa - cc, bc = dot[t][5][i] - bb - cc;
        const int64_t full = (int64_t(aa) * 4096 + (ab * 64 + ac + bb)) * 4096 + (bc * 64 + cc);
        score += fmaxf(0.0f, index_dot(full)) * query[r].weight[h];
      }
      score *= page_scale;
      const int col = WindowLocal ? (p - key_start) : p;
      const int stride = WindowLocal ? score_stride : batch.context;
      scores[size_t(r) * stride + col] = p < batch.visible(r) ? score : -inf;
    }
  }
}

using B16 = short __attribute__((ext_vector_type(16)));
using F16x16 = _Float16 __attribute__((ext_vector_type(16)));
using F8 = float __attribute__((ext_vector_type(8)));

// Convert bytes 0 and 2 of x from E4M3FN to exact normal binary16 values (2^-9 .. 448).
__device__ __forceinline__ uint32_t half_pair_normal(uint32_t x) {
  const Half2 v = __builtin_bit_cast(Half2, half_pair(x));
  const Half2 scaled = v * Half2{_Float16(256.0f), _Float16(256.0f)};
  return __builtin_bit_cast(uint32_t, scaled);
}

// Unpack 16 contiguous E4M3FN bytes into 16 exact normal FP16 values.
__device__ __forceinline__ F16x16 unpack_e4m3_16(DsaU32x4 raw) {
  uint32_t words[8];
#pragma unroll
  for (int d = 0; d < 4; ++d) {
    const uint32_t even = half_pair_normal(raw[d]);
    const uint32_t odd = half_pair_normal(raw[d] >> 8);
    words[2 * d] = __builtin_amdgcn_perm(odd, even, 0x05040100u);
    words[2 * d + 1] = __builtin_amdgcn_perm(odd, even, 0x07060302u);
  }
  return __builtin_bit_cast(F16x16, words);
}

// Compact FP16 index panel for non-exact prefill: 2.97x smaller than Karatsuba IndexPanel
// and 6x fewer WMMAs, because every finite E4M3FN value is exact in binary16.
struct alignas(32) IndexPanelF16 {
  F16x16 data[8][16];  // [16-dim K chunk][key or head]
  float scale[16];     // Key panels only. Reuse across query blocks.
};
static_assert(sizeof(IndexPanelF16) == 4160);
static_assert(size_t(kRetainedKeysF16 / 16) * sizeof(IndexPanelF16) <=
              size_t(kRetainedKeys / 16) * sizeof(IndexPanel));

static __global__ void PackIndexPanelsF16(const DsaIndexQuery* query, const DsaIndexPage* pages,
                                          IndexPanelF16* keys, IndexPanelF16* queries, DsaBatch batch,
                                          int key_tiles, int key_start, int key_end) {
  const int i = threadIdx.x / 8, j = threadIdx.x % 8;
  const bool key = int(blockIdx.x) < key_tiles;
  const int tile = key ? blockIdx.x : blockIdx.x - key_tiles;
  DsaU32x4 raw = {};
  if (key) {
    const int start = key_start + tile * 16;
    const auto* pg = tile_page(pages, batch.idx_segs, batch.page_ids, start);
    if (start + i < key_end) __builtin_memcpy(&raw, pg->k[(start & 63) + i] + 16 * j, 16);
    if (threadIdx.x < 16 && start + int(threadIdx.x) < key_end)
      keys[tile].scale[threadIdx.x] = pg->scale[(start & 63) + threadIdx.x];
  } else {
    const int r = tile * 4 + (i / 8) * 2 + (i & 1), h = (i / 2) % 4;
    if (r < batch.queries) __builtin_memcpy(&raw, query[r].q[h] + 16 * j, 16);
  }
  auto& panel = (key ? keys : queries)[tile];
  panel.data[j][i] = unpack_e4m3_16(raw);
}

template <bool WindowLocal = false>
static __global__ void __launch_bounds__(256)
    PanelIndexScoresF16(const DsaIndexQuery* __restrict__ query,
                        const IndexPanelF16* __restrict__ keys, const IndexPanelF16* __restrict__ queries,
                        float* __restrict__ scores, DsaBatch batch, int key_start, int key_end,
                        int score_stride = 0) {
  const int tile = blockIdx.y * 8 + threadIdx.x / 32, lane = threadIdx.x % 16;
  if (tile * 16 >= key_end - key_start) return;
  const int p = key_start + tile * 16 + lane, first = blockIdx.x * kQueryTilesF16;
  const int max_qtile = (batch.queries - 1) / 4;
  F8 dot[kQueryTilesF16] = {};
#pragma unroll 2
  for (int j = 0; j < 8; ++j) {
    const F16x16 k_frag = keys[tile].data[j][lane];
#pragma unroll
    for (int t = 0; t < kQueryTilesF16; ++t) {
      const F16x16 q_frag = queries[min(first + t, max_qtile)].data[j][lane];
      dot[t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(q_frag, k_frag, dot[t]);
    }
  }
  if (p >= key_end) return;
  const float page_scale = keys[tile].scale[lane];
#pragma unroll
  for (int t = 0; t < kQueryTilesF16; ++t) {
#pragma unroll
    for (int pair = 0; pair < 2; ++pair) {
      const int r = (first + t) * 4 + pair * 2 + (threadIdx.x / 16) % 2;
      if (r >= batch.queries) continue;
      float score = 0.0f;
#pragma unroll
      for (int h = 0; h < 4; ++h) {
        score += fmaxf(0.0f, dot[t][pair * 4 + h]) * query[r].weight[h];
      }
      score *= page_scale;
      const int col = WindowLocal ? (p - key_start) : p;
      const int stride = WindowLocal ? score_stride : batch.context;
      scores[size_t(r) * stride + col] = p < batch.visible(r) ? score : -inf;
    }
  }
}

struct alignas(32) Decoded {
  B16 key[16];
  uint16_t value[256];
};
static __global__ void DecodeKV(const DsaKvRow* rows, Decoded* decoded, int count,
                                const int32_t* page_ids = nullptr, void* const* kv_segs = nullptr) {
  int row = blockIdx.x * 4 + threadIdx.x / 64, j = threadIdx.x % 64;
  if (row >= count) return;
  const DsaKvRow& src = page_ids ? *resolve_seg_row_const(rows, kv_segs, page_ids[row >> 6], row & 63)
                                 : rows[size_t(row)];
  auto key = unpack4(reinterpret_cast<const unsigned*>(src.k)[j], src.scale[j / 32]);
  auto value = unpack4(reinterpret_cast<const unsigned*>(src.v)[j], src.scale[2 + j / 32]);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    reinterpret_cast<short*>(decoded[row].key)[4 * j + i] = format::Bfloat(key[i]);
    decoded[row].value[4 * j + i] = format::Bfloat(value[i]);
  }
}
// Only LDS needs ordering. Keep the read-only K/V data in the vector cache.
__device__ __forceinline__ void panel_barrier() {
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
  __builtin_amdgcn_s_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

template <int Mask>
__device__ __forceinline__ float panel_peer(float x) {
  return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(x), 0x160 | Mask, 15, 15, true));
}

// A wave evaluates all sixteen query heads against sixteen selected keys.
// Share the probabilities across the 256 value channels in the block.
static __global__ void __launch_bounds__(256)
    GatherAttention(const float* __restrict__ query, const Decoded* __restrict__ cache,
                    const int* __restrict__ ids, DsaBatch batch, int k, Partial* __restrict__ partials) {
  constexpr int Splits = 2;
  __shared__ B16 qs[16][16];
  // Pad by four to spread consecutive keys across banks and keep head groups aligned.
  __shared__ float score[128][20];
  __shared__ unsigned value_offset[128];
  __shared__ float rescale[16];
  const int t = threadIdx.x, w = t / 32, l = t & 31, r = blockIdx.y, split = blockIdx.x;
  const int visible = batch.visible(r), span = min(k, visible);
  const auto resource = __builtin_amdgcn_make_buffer_rsrc(
      const_cast<Decoded*>(cache), short(0), unsigned(visible * sizeof(Decoded)), 0x31004000);
  // The query projection already rounded to BF16.
  B16 q;
#pragma unroll
  for (int j = 0; j < 16; ++j) q[j] = __float_as_uint(query[r * 4096 + t * 16 + j]) >> 16;
  qs[t % 16][t / 16] = q;
  float maximum = -inf, denominator = 0;
  // One lane accumulates four adjacent value channels for four heads.
  // Each weight now serves four FMAs in the original key order.
  const int head = (t / 64) * 4, channel = (t % 64) * 4;
  float sums[4][4] = {};
  for (int base = split * 128; base < span; base += 128 * Splits) {
    panel_barrier();
    const int i = w * 16 + (l & 15);
    int id = base + i < span ? ids[r * k + base + i] : -1;
    const bool valid = unsigned(id) < unsigned(visible);
    if (l < 16) value_offset[i] = (valid ? id : 0) * sizeof(Decoded) + offsetof(Decoded, value);
    F8 acc = {};
#pragma unroll 4
    for (int j = 0; j < 16; ++j) {
      auto a = qs[j][l & 15];
      auto b = cache[valid ? id : 0].key[j];
      acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, acc);
    }
#pragma unroll
    for (int h = 0; h < 8; ++h) score[i][2 * h + l / 16] = valid ? acc[h] * 0.0625f : -inf;
    panel_barrier();
    // A half wave normalizes one head over the current 128 keys.
    float peak = maximum;
    float s[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      s[j] = score[(t & 15) + 16 * j][t / 16];
      peak = fmaxf(peak, s[j]);
    }
    peak = fmaxf(peak, panel_peer<8>(peak));
    peak = fmaxf(peak, panel_peer<4>(peak));
    peak = fmaxf(peak, panel_peer<2>(peak));
    peak = fmaxf(peak, panel_peer<1>(peak));
    float local = 0;
    const float origin = peak == -inf ? 0 : peak;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float p = expf(s[j] - origin);
      local += p;
      score[(t & 15) + 16 * j][t / 16] = p;
    }
    local += panel_peer<8>(local);
    local += panel_peer<4>(local);
    local += panel_peer<2>(local);
    local += panel_peer<1>(local);
    const float scale = expf(maximum - origin);
    denominator = fmaf(denominator, scale, local);
    maximum = peak;
    if (!(t % 16)) rescale[t / 16] = scale;
    panel_barrier();
#pragma unroll
    for (int h = 0; h < 4; ++h) {
#pragma unroll
      for (int c = 0; c < 4; ++c) sums[h][c] *= rescale[head + h];
    }
#pragma unroll 8
    for (int j = 0; j < min(span - base, 128); ++j) {
      using V4 = uint16_t __attribute__((ext_vector_type(4)));
      const auto bits = __builtin_amdgcn_raw_buffer_load_b64(resource, value_offset[j] + channel * 2, 0, 0);
      const auto values = __builtin_bit_cast(V4, bits);
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const float v = format::Expand(values[c]);
#pragma unroll
        for (int h = 0; h < 4; ++h) sums[h][c] = fmaf(v, score[j][head + h], sums[h][c]);
      }
    }
  }
#pragma unroll
  for (int h = 0; h < 4; ++h) {
    auto& partial = partials[(r * 16 + head + h) * Splits + split];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      partial.numerator[channel + c] = sums[h][c];
      partial.residual[channel + c] = 0;
    }
  }
  if (!(t % 16)) {
    auto& partial = partials[(r * 16 + t / 16) * Splits + split];
    partial.denominator = denominator;
    partial.denom_error = 0;
    partial.maximum = maximum;
  }
}

// On-the-fly FP8 -> FP16 WMMA attention directly over flat or paged DsaKvRow caches.
// Eliminates the 32K DecodeKV prefix limit and replaces scalar P@V with FP16 WMMA.
static __global__ void __launch_bounds__(256)
    GatherAttentionFp8(const float* __restrict__ query, const DsaKvRow* __restrict__ cache,
                       const int* __restrict__ ids, DsaBatch batch, int k, Partial* __restrict__ partials) {
  constexpr int Splits = 2;
  __shared__ F16x16 qs[16][16];
  __shared__ float q_scale[16];
  __shared__ const DsaKvRow* row_ptrs[128];
  __shared__ float score[128][20];
  __shared__ float v_scale[2][128];
  __shared__ float rescale[16];
  __shared__ uint8_t v_stage[8][16][36];
  __shared__ float max_w_lds[8][16];

  const int t = threadIdx.x, w = t >> 5, l = t & 31, l16 = l & 15, half = l >> 4;
  const int r = blockIdx.y, split = blockIdx.x;
  const int visible = batch.visible(r), span = min(k, visible);

  // Normalize each query head to [-1, 1] in FP16 so Q*K never overflows or underflows binary16.
  {
    const int head = t >> 4, chunk = t & 15;
    float q_vals[16];
    float peak = 0.0f;
    const float* q_src = query + size_t(r) * 4096 + head * 256 + chunk * 16;
#pragma unroll
    for (int d = 0; d < 16; ++d) {
      q_vals[d] = q_src[d];
      peak = fmaxf(peak, fabsf(q_vals[d]));
    }
    peak = fmaxf(peak, panel_peer<8>(peak));
    peak = fmaxf(peak, panel_peer<4>(peak));
    peak = fmaxf(peak, panel_peer<2>(peak));
    peak = fmaxf(peak, panel_peer<1>(peak));
    const float q_up = (peak > 0.0f && peak < 0x1p-120f) ? 0x1p64f : (peak > 0x1p120f ? 0x1p-64f : 1.0f);
    const float qs_h = peak > 0.0f ? peak : 1.0f;
    const float inv_q = peak > 0.0f ? 1.0f / (qs_h * q_up) : 0.0f;
    if (!chunk) q_scale[head] = qs_h;
    F16x16 qf;
#pragma unroll
    for (int d = 0; d < 16; ++d) qf[d] = _Float16((q_vals[d] * q_up) * inv_q);
    qs[chunk][head] = qf;
  }

  float maximum = -inf, denominator = 0.0f;
  F8 acc_v[2] = {};
  const int* row_ids = ids ? ids + size_t(r) * k : nullptr;
  const int v_grp = w >> 2;

  for (int base = split * 128; base < span; base += 128 * Splits) {
    panel_barrier();
    // Resolve 128 selected physical DsaKvRow pointers once and stage V scales.
    if (t < 128) {
      const DsaKvRow* ptr =
          selected_row<false>(cache, batch.kv_segs, batch.page_ids, row_ids, base + t, span, visible);
      row_ptrs[t] = ptr;
      v_scale[0][t] = ptr ? ptr->scale[2] : 0.0f;
      v_scale[1][t] = ptr ? ptr->scale[3] : 0.0f;
    }
    panel_barrier();

    // Q @ K via FP16 WMMA across two independent 128-dim scale groups.
    const int key_i = w * 16 + l16;
    const DsaKvRow* k_ptr = row_ptrs[key_i];
    const bool valid = k_ptr != nullptr;
    const float ks0 = valid ? k_ptr->scale[0] : 0.0f;
    const float ks1 = valid ? k_ptr->scale[1] : 0.0f;
    F8 acc0 = {}, acc1 = {};
#pragma unroll 4
    for (int j = 0; j < 8; ++j) {
      DsaU32x4 raw = {};
      if (valid) __builtin_memcpy(&raw, k_ptr->k + j * 16, 16);
      const F16x16 b = unpack_e4m3_16(raw);
      acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qs[j][l16], b, acc0);
    }
#pragma unroll 4
    for (int j = 8; j < 16; ++j) {
      DsaU32x4 raw = {};
      if (valid) __builtin_memcpy(&raw, k_ptr->k + j * 16, 16);
      const F16x16 b = unpack_e4m3_16(raw);
      acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qs[j][l16], b, acc1);
    }
#pragma unroll
    for (int h = 0; h < 8; ++h) {
      const int head = 2 * h + half;
      const float qs_h = q_scale[head];
      // Pair k_scale with q_scale before multiplying acc0/acc1 so extreme scales
      // (k_scale up to 2^120, q_scale down to 2^-125) avoid overflow and FTZ flush.
      const float d0 = (acc0[h] == 0.0f || ks0 == 0.0f) ? 0.0f : (acc0[h] * 0.0625f) * (ks0 * qs_h);
      const float d1 = (acc1[h] == 0.0f || ks1 == 0.0f) ? 0.0f : (acc1[h] * 0.0625f) * (ks1 * qs_h);
      score[key_i][head] = valid ? (d0 + d1) : -inf;
    }
    panel_barrier();

    // Online softmax: one 16-lane half-wave per head over the 128 keys.
    {
      const int sm_head = t >> 4, sm_lane = t & 15;
      float peak = maximum;
      float s[8];
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        s[j] = score[sm_lane + 16 * j][sm_head];
        peak = fmaxf(peak, s[j]);
      }
      peak = fmaxf(peak, panel_peer<8>(peak));
      peak = fmaxf(peak, panel_peer<4>(peak));
      peak = fmaxf(peak, panel_peer<2>(peak));
      peak = fmaxf(peak, panel_peer<1>(peak));
      float local = 0.0f;
      const float origin = peak == -inf ? 0.0f : peak;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float p = expf(s[j] - origin);
        local += p;
        score[sm_lane + 16 * j][sm_head] = p;
      }
      local += panel_peer<8>(local);
      local += panel_peer<4>(local);
      local += panel_peer<2>(local);
      local += panel_peer<1>(local);
      const float sc = expf(maximum - origin);
      denominator = fmaf(denominator, sc, local);
      maximum = peak;
      if (!sm_lane) rescale[sm_head] = sc;
    }
    panel_barrier();

    // Rescale running V accumulators for this block's new softmax max.
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float rs = rescale[2 * i + half];
      acc_v[0][i] *= rs;
      acc_v[1][i] *= rs;
    }

    // P @ V via FP16 WMMA: wave w owns value channels [w*32 .. w*32+31] inside one V scale group.
    for (int sub = 0; sub < 8; ++sub) {
      const int bk = sub * 16;
      if (base + bk >= span) break;
      const DsaKvRow* vp = row_ptrs[bk + l16];
      DsaU32x4 v_raw = {};
      if (vp) __builtin_memcpy(&v_raw, vp->v + w * 32 + half * 16, 16);
      __builtin_memcpy(&v_stage[w][l16][half * 16], &v_raw, 16);

      // Per-head dynamic scaling of w_val = p * v_scale prevents FP16 underflow/overflow across any scale range.
      // Boost tiny tile v_scales (< 2^-64) before multiplying by score so subnormal FTZ cannot zero non-peak weights.
      float vs_max = 0.0f;
#pragma unroll
      for (int kk = 0; kk < 16; ++kk) vs_max = fmaxf(vs_max, v_scale[v_grp][bk + kk]);
      const bool tiny_vs = vs_max > 0.0f && vs_max < 0x1p-64f;
      const float vs_up = tiny_vs ? 0x1p64f : 1.0f;
      const float vs_down = tiny_vs ? 0x1p-64f : 1.0f;
      float w_val[16];
      float max_w = 0.0f;
#pragma unroll
      for (int kk = 0; kk < 16; ++kk) {
        const float wv = score[bk + kk][l16] * (v_scale[v_grp][bk + kk] * vs_up);
        w_val[kk] = wv;
        max_w = fmaxf(max_w, wv);
      }
      if (!half) max_w_lds[w][l16] = max_w;
      const float w_up = (max_w > 0.0f && max_w < 0x1p-120f) ? 0x1p64f : (max_w > 0x1p120f ? 0x1p-64f : 1.0f);
      const float inv_w = max_w > 0.0f ? 1.0f / (max_w * w_up) : 0.0f;
      F16x16 a_frag;
#pragma unroll
      for (int kk = 0; kk < 16; ++kk) a_frag[kk] = _Float16((w_val[kk] * w_up) * inv_w);
      panel_barrier();

      DsaU32x4 raw0, raw1;
#pragma unroll
      for (int g = 0; g < 4; ++g) {
        raw0[g] = uint32_t(v_stage[w][4 * g][l16]) |
                  (uint32_t(v_stage[w][4 * g + 1][l16]) << 8) |
                  (uint32_t(v_stage[w][4 * g + 2][l16]) << 16) |
                  (uint32_t(v_stage[w][4 * g + 3][l16]) << 24);
        raw1[g] = uint32_t(v_stage[w][4 * g][16 + l16]) |
                  (uint32_t(v_stage[w][4 * g + 1][16 + l16]) << 8) |
                  (uint32_t(v_stage[w][4 * g + 2][16 + l16]) << 16) |
                  (uint32_t(v_stage[w][4 * g + 3][16 + l16]) << 24);
      }
      const F16x16 b0 = unpack_e4m3_16(raw0);
      const F16x16 b1 = unpack_e4m3_16(raw1);
      F8 t0 = {}, t1 = {};
      t0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b0, t0);
      t1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b1, t1);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float mw = max_w_lds[w][2 * i + half];
        acc_v[0][i] += (t0[i] * mw) * vs_down;
        acc_v[1][i] += (t1[i] * mw) * vs_down;
      }
      panel_barrier();
    }
  }

#pragma unroll
  for (int i = 0; i < 8; ++i) {
    auto& partial = partials[(r * 16 + 2 * i + half) * Splits + split];
    partial.numerator[w * 32 + l16] = acc_v[0][i];
    partial.residual[w * 32 + l16] = 0.0f;
    partial.numerator[w * 32 + 16 + l16] = acc_v[1][i];
    partial.residual[w * 32 + 16 + l16] = 0.0f;
  }
  if (!(t % 16)) {
    auto& partial = partials[(r * 16 + t / 16) * Splits + split];
    partial.denominator = denominator;
    partial.denom_error = 0.0f;
    partial.maximum = maximum;
  }
}
}  // namespace dsa_detail

inline hipError_t launch_dsa_panel_scores_f16(const DsaIndexQuery* query, const DsaIndexPage* pages,
                                              float* scores, DsaBatch batch, dsa_detail::IndexPanelF16* panels,
                                              bool pack_keys, hipStream_t stream, int key_window = 0,
                                              dsa_detail::IndexPanelF16* retained = nullptr) {
  if (!batch.valid()) return hipErrorInvalidValue;
  if (key_window < 0 || (key_window & 15)) return hipErrorInvalidValue;
  if (!batch.queries || !batch.context) return hipSuccess;
  if (!query || (!pages && (!batch.idx_segs || !batch.page_ids)) || !scores || !panels) return hipErrorInvalidValue;
  const int width = key_window && key_window < batch.context ? key_window : batch.context;
  if (!pack_keys && !retained && width < batch.context) return hipErrorInvalidValue;
  const int queries = (batch.queries + 3) / 4;
  auto* packed_queries = panels + (width + 15) / 16;
  constexpr int tiles = dsa_detail::kQueryTilesF16;
  for (int start = 0; start < batch.context; start += width) {
    const int end = std::min(start + width, batch.context);
    const int keys = (end - start + 15) / 16;
    const bool keep = retained && dsa_detail::retain_window_f16(end);
    auto* packed_keys = keep ? retained + start / 16 : panels;
    const int count = dsa_detail::pack_window_f16(pack_keys, retained != nullptr, end) ? keys : 0;
    const int blocks = count + (start ? 0 : queries);
    if (blocks) {
      dsa_detail::PackIndexPanelsF16<<<blocks, 128, 0, stream>>>(
          query, pages, packed_keys, packed_queries, batch, count, start, end);
      const auto status = hipGetLastError();
      if (status != hipSuccess) return status;
    }
    const dim3 grid((queries + tiles - 1) / tiles, (keys + 7) / 8);
    dsa_detail::PanelIndexScoresF16<<<grid, 256, 0, stream>>>(
        query, packed_keys, packed_queries, scores, batch, start, end);
    const auto status = hipGetLastError();
    if (status != hipSuccess) return status;
  }
  return hipSuccess;
}

inline hipError_t launch_dsa_gather_fp8(const float* q, const DsaKvRow* cache, const int* ids,
                                        float* out, DsaBatch batch, int count, dsa_detail::Partial* scratch,
                                        hipStream_t stream) {
  if (!batch.valid() || count < 0 || count > kDsaTopK) return hipErrorInvalidValue;
  if (!batch.queries) return hipSuccess;
  if (!q || !out || !scratch || (batch.context && !cache && (!batch.kv_segs || !batch.page_ids)) || (count && !ids))
    return hipErrorInvalidValue;
  dsa_detail::GatherAttentionFp8<<<dim3(2, batch.queries), 256, 0, stream>>>(q, cache, ids, batch, count, scratch);
  auto status = hipGetLastError();
  if (status != hipSuccess) return status;
  dsa_detail::merge<><<<batch.queries * 16, 256, 0, stream>>>(scratch, out, nullptr, 2);
  return hipGetLastError();
}

// Reuse the keys for all score batches in this prompt chunk, not across calls to Attend.
// Single-window mode (key_window == 0 or context <= key_window) needs ceil(context/16) + ceil(queries/4)
// panels and allows pack_keys=false reuse. Multi-window mode (key_window > 0 and context > key_window)
// needs ceil(key_window/16) + ceil(queries/4) panels, packs queries once, and scans key windows of
// key_window positions (must be a multiple of 16 so every 16-key tile stays inside one 64-token page).
// Optional retained[kRetainedKeys/16] survives MQA. For the same keys and window size,
// pack_keys=false skips complete retained windows and repacks only the streamed tail.
inline hipError_t launch_dsa_panel_scores(const DsaIndexQuery* query, const DsaIndexPage* pages,
                                          float* scores, DsaBatch batch, dsa_detail::IndexPanel* panels,
                                          bool pack_keys, hipStream_t stream, int key_window = 0,
                                          dsa_detail::IndexPanel* retained = nullptr) {
  if (!batch.valid()) return hipErrorInvalidValue;
  if (key_window < 0 || (key_window & 15)) return hipErrorInvalidValue;
  if (!batch.queries || !batch.context) return hipSuccess;
  if (!query || (!pages && (!batch.idx_segs || !batch.page_ids)) || !scores || !panels) return hipErrorInvalidValue;
  const int width = key_window && key_window < batch.context ? key_window : batch.context;
  if (!pack_keys && !retained && width < batch.context) return hipErrorInvalidValue;
  const int queries = (batch.queries + 3) / 4;
  // The final window can be short. Keep queries at a fixed offset and pack them only once.
  auto* packed_queries = panels + (width + 15) / 16;
  constexpr int tiles = dsa_detail::kQueryTiles;
  for (int start = 0; start < batch.context; start += width) {
    const int end = std::min(start + width, batch.context);
    const int keys = (end - start + 15) / 16;
    const bool keep = retained && dsa_detail::retain_window(end);
    auto* packed_keys = keep ? retained + start / 16 : panels;
    const int count = dsa_detail::pack_window(pack_keys, retained != nullptr, end) ? keys : 0;
    const int blocks = count + (start ? 0 : queries);
    if (blocks) {
      dsa_detail::PackIndexPanels<<<blocks, 128, 0, stream>>>(
          query, pages, packed_keys, packed_queries, batch, count, start, end);
      const auto status = hipGetLastError();
      if (status != hipSuccess) return status;
    }
    const dim3 grid((queries + tiles - 1) / tiles, (keys + 7) / 8);
    dsa_detail::PanelIndexScores<<<grid, 256, 0, stream>>>(
        query, packed_keys, packed_queries, scores, batch, start, end);
    const auto status = hipGetLastError();
    if (status != hipSuccess) return status;
  }
  return hipSuccess;
}

// The selected IDs must form a compact causal list with padding at the end.
inline hipError_t launch_dsa_panel(const float* q, const dsa_detail::Decoded* rows, const int* ids,
                                   float* out, DsaBatch batch, int count, dsa_detail::Partial* scratch,
                                   hipStream_t stream) {
  dsa_detail::GatherAttention<<<dim3(2, batch.queries), 256, 0, stream>>>(q, rows, ids, batch, count,
                                                                          scratch);
  auto status = hipGetLastError();
  if (status != hipSuccess) return status;
  dsa_detail::merge<><<<batch.queries * 16, 256, 0, stream>>>(scratch, out, nullptr, 2);
  return hipGetLastError();
}

// All launchers enqueue on 'stream'. Arrays are contiguous, non-overlapping device
// buffers. Supply finite inputs, with no overflow in scales, dot products or sums.
// For both packers, require |x| < 0x1.fp127f for each FP8 source value (Q, K or V).
// At equality E4M3FN rounds to magnitude 256 (code 120) at scale 2^120.
// Decoding would overflow FP32 even for finite BF16 input.
// K and V are [count][256] FP32, usually BF16 projection results widened to FP32.
inline hipError_t launch_dsa_pack_kv(const float* k, const float* v, DsaKvRow* dst, int count,
                                     hipStream_t stream, const int32_t* page_ids = nullptr, int first = 0,
                                     void* const* kv_segs = nullptr) {
  if (count < 0 || count > kDsaContext) return hipErrorInvalidValue;
  if (!count) return hipSuccess;
  if (!k || !v || (!dst && !kv_segs)) return hipErrorInvalidValue;
  dsa_detail::pack_kv<><<<count, 128, 0, stream>>>(k, v, dst, page_ids, first, kv_segs);
  return hipGetLastError();
}

// q[count][4][128] follows q_input_norm and wq_b. k[count][128] follows wk and
// affine LayerNorm (eps 1e-6). w[count][4] is the raw signed weights_proj output.
// No RoPE, SSMax or sigmoid. Write dst[0:count] and cache positions [first, first+count).
inline hipError_t launch_dsa_pack_index(const float* q, const float* k, const float* w,
                                        DsaIndexQuery* dst, DsaIndexPage* cache, int count, int first,
                                        hipStream_t stream, const int32_t* page_ids = nullptr, int shift = 0,
                                        DsaIndexPage* const* idx_segs = nullptr) {
  if (count < 0 || count > kDsaContext || first < 0 || first > kDsaContext - count) return hipErrorInvalidValue;
  if (!count) return hipSuccess;
  if (!q || !k || !w || !dst || (!cache && !idx_segs)) return hipErrorInvalidValue;
  dsa_detail::pack_index<><<<count, 160, 0, stream>>>(q, k, w, dst, cache, first, page_ids, shift, idx_segs);
  return hipGetLastError();
}

// query[queries], pages[ceil(context/64)], scores[queries][context] with -inf for future positions.
// CacheHint=6 requests slc dlc for the cold key scan. CacheHint=0 is the cached control.
template <int CacheHint = 6, bool DraftShift = false>
inline hipError_t launch_dsa_index_scores(const DsaIndexQuery* query, const DsaIndexPage* pages,
                                          float* scores, DsaBatch batch, hipStream_t stream) {
  static_assert(CacheHint == 6 || CacheHint == 0);
  if (!batch.valid()) return hipErrorInvalidValue;
  if (!batch.queries || !batch.context) return hipSuccess;
  if (!query || (!pages && !batch.idx_segs) || !scores) return hipErrorInvalidValue;
  const dim3 grid((batch.context + 63) / 64, batch.queries);
  dsa_detail::index_scores<CacheHint, DsaBatch, DraftShift><<<grid, 128, 0, stream>>>(query, pages, scores, batch);
  return hipGetLastError();
}

// Select up to k finite scores per causal prefix. Resolve ties by lower position.
// ids[queries][k] contains ascending request-relative positions, then -1 padding.
inline hipError_t launch_dsa_select(const float* scores, int* ids, DsaBatch batch, int k,
                                    hipStream_t stream) {
  if (!batch.valid() || k < 0 || k > kDsaTopK) return hipErrorInvalidValue;
  if (!batch.queries || !k) return hipSuccess;
  if ((batch.context && !scores) || !ids) return hipErrorInvalidValue;
  dsa_detail::select_ids<><<<batch.queries, 256, 0, stream>>>(scores, ids, batch, k);
  return hipGetLastError();
}

// query/out[queries][16][256] are FP32. cache[context] shares one KV head.
// ids[queries][k] may contain holes. Ignore negative, future and out-of-cache IDs.
// Optional lse[queries][16] uses natural logs. Empty rows return zero and LSE +inf.
// Supply dsa_workspace_bytes(queries, splits) bytes. Use splits=1 to avoid the merge.
// Prefill=true requires compact IDs and uses FP32 FMAs for the Q8 path.
// Decode, verification, and the exact model keep compensated products.
template <bool Prefill=false, class Row>
inline hipError_t launch_dsa_mqa(const float* query, const Row* cache, const int* ids,
                                 float* out, float* lse, DsaBatch batch, int k, int splits,
                                 void* workspace, size_t bytes, hipStream_t stream) {
  if (!batch.valid() || k < 0 || k > kDsaTopK || splits < 1 || splits > 128) return hipErrorInvalidValue;
  if (!batch.queries) return hipSuccess;
  if (!query || !out || (batch.context && !cache && !batch.kv_segs) || (k && !ids)) return hipErrorInvalidValue;
  if (splits > 1 && (!workspace || (reinterpret_cast<uintptr_t>(workspace) & 15u) ||
                     bytes < dsa_workspace_bytes(batch.queries, splits))) return hipErrorInvalidValue;
  auto* partials = static_cast<dsa_detail::Partial*>(workspace);
  const dim3 grid(splits, batch.queries);
  dsa_detail::mqa<Row,Prefill><<<grid, 512, 0, stream>>>(query, cache, ids, out, lse, batch, k, splits, partials);
  const hipError_t status = hipGetLastError();
  if (status != hipSuccess || splits == 1) return status;
  dsa_detail::merge<><<<batch.queries * 16, 256, 0, stream>>>(partials, out, lse, splits);
  return hipGetLastError();
}
#endif

}  // namespace crucible::nemochonk::kernels

#include "dsa_select.h"

#if defined(__HIPCC__) || defined(__HIP__)
namespace crucible::nemochonk::kernels {

// Streaming windowed panel scoring + exact top-k selection without a full-context score buffer.
// Writes final ascending global IDs into *out_ids (inside select_scratch, disjoint from panels/retained).
inline hipError_t launch_dsa_panel_select(const DsaIndexQuery* query, const DsaIndexPage* pages,
                                          DsaBatch batch, int k, dsa_detail::IndexPanel* panels,
                                          bool pack_keys, void* select_scratch, size_t select_scratch_bytes,
                                          int** out_ids, hipStream_t stream,
                                          int key_window = dsa_detail::kStreamWindow,
                                          dsa_detail::IndexPanel* retained = nullptr) {
  if (!batch.valid() || k <= 0 || k > kDsaTopK) return hipErrorInvalidValue;
  if (key_window <= 0 || (key_window & 15)) return hipErrorInvalidValue;
  if (!out_ids) return hipErrorInvalidValue;
  if (!batch.queries) {
    *out_ids = nullptr;
    return hipSuccess;
  }
  if (!select_scratch || (reinterpret_cast<uintptr_t>(select_scratch) & 15u)) return hipErrorInvalidValue;
  if (!batch.context) {
    const size_t need_ids = size_t(batch.queries) * size_t(k) * sizeof(int);
    if (select_scratch_bytes < need_ids) return hipErrorInvalidValue;
    auto* ids0 = static_cast<int*>(select_scratch);
    *out_ids = ids0;
    dsa_detail::select_ids<><<<batch.queries, 256, 0, stream>>>(nullptr, ids0, batch, k);
    return hipGetLastError();
  }
  if (!query || (!pages && (!batch.idx_segs || !batch.page_ids)) || !panels) return hipErrorInvalidValue;
  const int width = key_window < batch.context ? key_window : batch.context;
  if (!pack_keys && !retained && width < batch.context) return hipErrorInvalidValue;
  const size_t need_bytes = dsa_detail::dsa_stream_select_bytes(batch.queries, k, width);
  if (select_scratch_bytes < need_bytes) return hipErrorInvalidValue;

  auto* win_scores = static_cast<float*>(select_scratch);
  const size_t scores_floats = size_t(batch.queries) * size_t(width);
  auto* kept_keys = reinterpret_cast<uint32_t*>(win_scores + scores_floats);
  const size_t kept_count = 2 * size_t(batch.queries) * size_t(k);
  auto* kept_ids = reinterpret_cast<int*>(kept_keys + kept_count);
  auto* meta = reinterpret_cast<dsa_detail::StreamSelectMeta*>(kept_ids + kept_count);
  *out_ids = kept_ids;

  const int max_visible = batch.visible(batch.queries - 1);
  const int scan_end = max_visible < batch.context ? max_visible : batch.context;
  // When pack_keys is true and keys may be reused by later batches (either in retained or
  // single-window panels), pack all reusable windows through batch.context, not just scan_end.
  const int pack_limit =
      !pack_keys ? scan_end
                 : (retained ? std::min(batch.context, dsa_detail::kRetainedKeys)
                             : (width == batch.context ? batch.context : scan_end));
  const int loop_end = std::max(scan_end, pack_limit);

  if (scan_end <= 0) {
    dsa_detail::select_window_merge<<<batch.queries, 256, 0, stream>>>(
        win_scores, width, 0, 0, true, batch, k, kept_keys, kept_ids, meta);
    auto status = hipGetLastError();
    if (status != hipSuccess) return status;
  }

  const int queries = (batch.queries + 3) / 4;
  auto* packed_queries = panels + (width + 15) / 16;
  constexpr int tiles = dsa_detail::kQueryTiles;
  bool packed_q = false;
  for (int start = 0; start < loop_end; start += width) {
    const int full_end = std::min(start + width, batch.context);
    const bool keep = retained && dsa_detail::retain_window(full_end);
    const bool reusable = keep || (!retained && width == batch.context);
    const bool score_win = (start < scan_end);
    const int score_end = std::min(start + width, scan_end);
    const int pack_end = (pack_keys && reusable) ? full_end : score_end;
    if (!score_win && !(pack_keys && reusable)) break;

    const int pack_keys_tiles = (pack_end - start + 15) / 16;
    auto* packed_keys = keep ? retained + start / 16 : panels;
    const int count = dsa_detail::pack_window(pack_keys, retained != nullptr, full_end) ? pack_keys_tiles : 0;
    const int q_blocks = (score_win && !packed_q) ? queries : 0;
    const int blocks = count + q_blocks;
    if (blocks) {
      dsa_detail::PackIndexPanels<<<blocks, 128, 0, stream>>>(
          query, pages, packed_keys, packed_queries, batch, count, start, pack_end);
      const auto status = hipGetLastError();
      if (status != hipSuccess) return status;
      if (q_blocks) packed_q = true;
    }
    if (!score_win) continue;
    const int score_keys_tiles = (score_end - start + 15) / 16;
    const dim3 grid((queries + tiles - 1) / tiles, (score_keys_tiles + 7) / 8);
    dsa_detail::PanelIndexScores<true><<<grid, 256, 0, stream>>>(
        query, packed_keys, packed_queries, win_scores, batch, start, score_end, width);
    auto status = hipGetLastError();
    if (status != hipSuccess) return status;
    const bool last_window = (score_end >= scan_end);
    dsa_detail::select_window_merge<<<batch.queries, 256, 0, stream>>>(
        win_scores, width, start, score_end, last_window, batch, k, kept_keys, kept_ids, meta);
    status = hipGetLastError();
    if (status != hipSuccess) return status;
  }
  return hipSuccess;
}

// Streaming windowed FP16 WMMA panel scoring + exact top-k selection for non-exact long prefill.
inline hipError_t launch_dsa_panel_select_f16(const DsaIndexQuery* query, const DsaIndexPage* pages,
                                              DsaBatch batch, int k, dsa_detail::IndexPanelF16* panels,
                                              bool pack_keys, void* select_scratch, size_t select_scratch_bytes,
                                              int** out_ids, hipStream_t stream,
                                              int key_window = dsa_detail::kStreamWindowF16,
                                              dsa_detail::IndexPanelF16* retained = nullptr) {
  if (!batch.valid() || k <= 0 || k > kDsaTopK) return hipErrorInvalidValue;
  if (key_window <= 0 || (key_window & 15)) return hipErrorInvalidValue;
  if (!out_ids) return hipErrorInvalidValue;
  if (!batch.queries) {
    *out_ids = nullptr;
    return hipSuccess;
  }
  if (!select_scratch || (reinterpret_cast<uintptr_t>(select_scratch) & 15u)) return hipErrorInvalidValue;
  if (!batch.context) {
    const size_t need_ids = size_t(batch.queries) * size_t(k) * sizeof(int);
    if (select_scratch_bytes < need_ids) return hipErrorInvalidValue;
    auto* ids0 = static_cast<int*>(select_scratch);
    *out_ids = ids0;
    dsa_detail::select_ids<><<<batch.queries, 256, 0, stream>>>(nullptr, ids0, batch, k);
    return hipGetLastError();
  }
  if (!query || (!pages && (!batch.idx_segs || !batch.page_ids)) || !panels) return hipErrorInvalidValue;
  const int width = key_window < batch.context ? key_window : batch.context;
  if (!pack_keys && !retained && width < batch.context) return hipErrorInvalidValue;
  const size_t need_bytes = dsa_detail::dsa_stream_select_bytes(batch.queries, k, width);
  if (select_scratch_bytes < need_bytes) return hipErrorInvalidValue;

  auto* win_scores = static_cast<float*>(select_scratch);
  const size_t scores_floats = size_t(batch.queries) * size_t(width);
  auto* kept_keys = reinterpret_cast<uint32_t*>(win_scores + scores_floats);
  const size_t kept_count = 2 * size_t(batch.queries) * size_t(k);
  auto* kept_ids = reinterpret_cast<int*>(kept_keys + kept_count);
  auto* meta = reinterpret_cast<dsa_detail::StreamSelectMeta*>(kept_ids + kept_count);
  *out_ids = kept_ids;

  const int max_visible = batch.visible(batch.queries - 1);
  const int scan_end = max_visible < batch.context ? max_visible : batch.context;
  const int pack_limit =
      !pack_keys ? scan_end
                 : (retained ? std::min(batch.context, dsa_detail::kRetainedKeysF16)
                             : (width == batch.context ? batch.context : scan_end));
  const int loop_end = std::max(scan_end, pack_limit);

  if (scan_end <= 0) {
    dsa_detail::select_window_merge<<<batch.queries, 256, 0, stream>>>(
        win_scores, width, 0, 0, true, batch, k, kept_keys, kept_ids, meta);
    auto status = hipGetLastError();
    if (status != hipSuccess) return status;
  }

  const int queries = (batch.queries + 3) / 4;
  auto* packed_queries = panels + (width + 15) / 16;
  constexpr int tiles = dsa_detail::kQueryTilesF16;
  bool packed_q = false;
  for (int start = 0; start < loop_end; start += width) {
    const int full_end = std::min(start + width, batch.context);
    const bool keep = retained && dsa_detail::retain_window_f16(full_end);
    const bool reusable = keep || (!retained && width == batch.context);
    const bool score_win = (start < scan_end);
    const int score_end = std::min(start + width, scan_end);
    const int pack_end = (pack_keys && reusable) ? full_end : score_end;
    if (!score_win && !(pack_keys && reusable)) break;

    const int pack_keys_tiles = (pack_end - start + 15) / 16;
    auto* packed_keys = keep ? retained + start / 16 : panels;
    const int count = dsa_detail::pack_window_f16(pack_keys, retained != nullptr, full_end) ? pack_keys_tiles : 0;
    const int q_blocks = (score_win && !packed_q) ? queries : 0;
    const int blocks = count + q_blocks;
    if (blocks) {
      dsa_detail::PackIndexPanelsF16<<<blocks, 128, 0, stream>>>(
          query, pages, packed_keys, packed_queries, batch, count, start, pack_end);
      const auto status = hipGetLastError();
      if (status != hipSuccess) return status;
      if (q_blocks) packed_q = true;
    }
    if (!score_win) continue;
    const int score_keys_tiles = (score_end - start + 15) / 16;
    const dim3 grid((queries + tiles - 1) / tiles, (score_keys_tiles + 7) / 8);
    dsa_detail::PanelIndexScoresF16<true><<<grid, 256, 0, stream>>>(
        query, packed_keys, packed_queries, win_scores, batch, start, score_end, width);
    auto status = hipGetLastError();
    if (status != hipSuccess) return status;
    const bool last_window = (score_end >= scan_end);
    dsa_detail::select_window_merge<<<batch.queries, 256, 0, stream>>>(
        win_scores, width, start, score_end, last_window, batch, k, kept_keys, kept_ids, meta);
    status = hipGetLastError();
    if (status != hipSuccess) return status;
  }
  return hipSuccess;
}

}  // namespace crucible::nemochonk::kernels
#endif
