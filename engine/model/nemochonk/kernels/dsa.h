// NemoChonk target-model DSA, gfx1151 Wave32. The MTP draft uses a different KV type.
#pragma once

#include <cstddef>
#include <cstdint>
#if defined(__HIPCC__) || defined(__HIP__)
#include <hip/hip_runtime.h>
#define CRUCIBLE_DSA_HD __host__ __device__
#else
#define CRUCIBLE_DSA_HD
#endif

namespace crucible::nemochonk::kernels {

inline constexpr int kDsaTopK = 2048;
inline constexpr int kDsaContext = 1 << 20;

// All cache bytes encode finite E4M3FN (bias 7, maximum 448), not FNUZ.
// Each scale is zero or a power of two in FP32. Multiply the decoded values by it.
struct alignas(16) DsaKvRow {
  uint8_t k[256];
  uint8_t v[256];
  float scale[4];  // K[0:128], K[128:256], V[0:128], V[128:256]
};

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
struct DsaBatch {
  int queries;  // 0..65535
  int context;  // 0..kDsaContext
  int first;    // First query position. Use -1 for an empty first prefix.

  CRUCIBLE_DSA_HD constexpr int visible(int r) const {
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
CRUCIBLE_DSA_HD constexpr float scale(float amax) {
  const uint32_t bits = __builtin_bit_cast(uint32_t, amax / 448.0f);
  return __builtin_bit_cast(float, (bits + 0x7fffffu) & 0x7f800000u);
}

// Round finite FP32 to E4M3FN, nearest with ties to even. Preserve signed zero.
CRUCIBLE_DSA_HD constexpr uint8_t encode(float x) {
  const uint32_t raw = __builtin_bit_cast(uint32_t, x);
  const unsigned sign = (raw >> 24) & 128u, mag = raw & 0x7fffffffu;
  if (mag >= 0x43e00000u) return uint8_t(sign | 126u);  // 448
  if (mag < 0x3c800000u) {  // Subnormal. One step is 2^-9.
    const float f = __builtin_bit_cast(float, mag) * 512.0f;
    const unsigned n = unsigned(f);
    const float remainder = f - float(n);
    return uint8_t(sign | (n + unsigned(remainder > 0.5f || (remainder == 0.5f && (n & 1)))));
  }
  const unsigned rounded = mag + 0x7ffffu + ((mag >> 20) & 1u);
  return uint8_t(sign | ((rounded - (120u << 23)) >> 20));
}

// Bytes 0 and 2 become two binary16 values with a common factor 2^-8.
// This also preserves E4M3 subnormals on gfx1151 with FP16 denormals enabled.
CRUCIBLE_DSA_HD constexpr uint32_t half_pair(uint32_t x) {
  return ((x & 0x007f007fu) << 7) | ((x & 0x00800080u) << 8);
}

// Ascending unsigned order for finite floats. Reserve 0 for excluded positions.
CRUCIBLE_DSA_HD constexpr uint32_t score_key(float score) {
  const unsigned bits = __builtin_bit_cast(uint32_t, score);
  const unsigned mag = bits & 0x7fffffffu;
  if (mag >= 0x7f800000u) return 0;
  if (!mag) return 0x80000000u;
  return bits >> 31 ? ~bits : bits ^ 0x80000000u;
}

struct alignas(16) Partial {
  float numerator[256];
  float maximum, denominator;
};

}  // namespace dsa_detail
#undef CRUCIBLE_DSA_HD

// The unsplit path needs no workspace. Otherwise provide 16-byte aligned device storage.
inline constexpr size_t dsa_workspace_bytes(int queries, int splits) {
  return queries > 0 && queries <= 65535 && splits > 1 && splits <= 128
             ? size_t(queries) * 16 * splits * sizeof(dsa_detail::Partial)
             : 0;
}

#if defined(__HIPCC__) || defined(__HIP__)
namespace dsa_detail {

using Half2 = _Float16 __attribute__((ext_vector_type(2)));
using U32x4 = unsigned __attribute__((ext_vector_type(4)));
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

template <class = void>
__global__ void __launch_bounds__(128) pack_kv(const float* __restrict__ k, const float* __restrict__ v,
                                               DsaKvRow* __restrict__ dst) {
  const int token = blockIdx.x, g = threadIdx.x >> 5;
  const int offset = (g & 1) * 128;
  const float* x = (g < 2 ? k : v) + token * 256 + offset;
  const float s = pack_group(x, (g < 2 ? dst[token].k : dst[token].v) + offset);
  if (!(threadIdx.x & 31)) dst[token].scale[g] = s;
}

template <class = void>
__global__ void __launch_bounds__(160) pack_index(const float* __restrict__ q, const float* __restrict__ k,
                                                  const float* __restrict__ w, DsaIndexQuery* __restrict__ dst,
                                                  DsaIndexPage* __restrict__ cache, int first) {
  const int t = blockIdx.x, h = threadIdx.x >> 5;
  if (h < 4) {
    const float s = pack_group(q + (t * 4 + h) * 128, dst[t].q[h]);
    if (!(threadIdx.x & 31)) dst[t].weight[h] = (w[t * 4 + h] * s) * 0.04419417382415922f;
  } else {
    auto& page = cache[(first + t) / 64];
    const int slot = (first + t) & 63;
    const float s = pack_group(k + t * 128, page.k[slot]);
    if (!(threadIdx.x & 31)) page.scale[slot] = s;
  }
}

// Four groups of eight lanes per wave. Each lane owns 16 columns for all four heads.
// Scan a page per block. Reuse the decoded Q over four independent groups of keys.
template <int CacheHint>
__global__ void __launch_bounds__(128) index_scores(const DsaIndexQuery* __restrict__ query,
                                                    const DsaIndexPage* __restrict__ pages,
                                                    float* __restrict__ scores, DsaBatch batch) {
  const int r = blockIdx.y, lane = threadIdx.x & 7;
  const int visible = batch.visible(r);
  const auto& q = query[r];
  const auto resource = __builtin_amdgcn_make_buffer_rsrc(
      const_cast<DsaIndexPage*>(pages + blockIdx.x), short(0), sizeof(DsaIndexPage), 0x31004000);
  Half2 qh[4][8];
#pragma unroll
  for (int h = 0; h < 4; ++h) {
    U32x4 raw;
    __builtin_memcpy(&raw, q.q[h] + lane * 16, 16);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      qh[h][2 * i] = __builtin_bit_cast(Half2, half_pair(raw[i]));
      qh[h][2 * i + 1] = __builtin_bit_cast(Half2, half_pair(raw[i] >> 8));
    }
  }
#pragma unroll 1
  for (int step = 0; step < 64; step += 16) {
    const int slot = step + (threadIdx.x >> 3), p = blockIdx.x * 64 + slot;
    float score = -inf;
    if (p < visible) {
      const U32x4 raw = __builtin_amdgcn_raw_buffer_load_b128(resource, slot * 128 + lane * 16, 0, CacheHint);
      const unsigned bits = __builtin_amdgcn_raw_buffer_load_b32(resource, 8192 + slot * 4, 0, CacheHint);
      float dot[4] = {};
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const Half2 a = __builtin_bit_cast(Half2, half_pair(raw[i]));
        const Half2 b = __builtin_bit_cast(Half2, half_pair(raw[i] >> 8));
#pragma unroll
        for (int h = 0; h < 4; ++h) {
          dot[h] = __builtin_amdgcn_fdot2(a, qh[h][2 * i], dot[h], false);
          dot[h] = __builtin_amdgcn_fdot2(b, qh[h][2 * i + 1], dot[h], false);
        }
      }
      score = 0;
#pragma unroll
      for (int h = 0; h < 4; ++h) {
        // Restore both binary16 bias shifts. ReLU precedes the signed gate.
        score += fmaxf(0.0f, wave_sum<8>(dot[h]) * 65536.0f) * q.weight[h];
      }
      score *= __builtin_bit_cast(float, bits);
    }
    if (!lane && p < batch.context) scores[size_t(r) * batch.context + p] = score;
  }
}

// 256 lanes. The second barrier lets the caller immediately reuse the same LDS.
__device__ __forceinline__ unsigned exclusive(unsigned x, unsigned* tails, unsigned& total) {
  const unsigned lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
  unsigned prefix = x;
#pragma unroll
  for (unsigned d = 1; d < 32; d <<= 1) {
    const unsigned v = __shfl_up(prefix, d, 32);
    if (lane >= d) prefix += v;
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

// Find the cutoff by four high-to-low radix passes. Scatter winners in cache
// order. At the cutoff, consume only the first 'need' equal positions.
template <class = void>
__global__ void __launch_bounds__(256) select_ids(const float* __restrict__ scores,
                                                  int* __restrict__ ids, DsaBatch batch, int k) {
  __shared__ unsigned bins[256], tails[8], cutoff, ties;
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
      cutoff = pivot | (unsigned(255 - tid) << shift);
      ties = need - prior;
    }
    __syncthreads();
    pivot = cutoff;
    need = ties;
    mask |= 255u << shift;
  }
  unsigned greater = 0, equal = 0;
  for (int base = 0; base < n; base += 256) {
    const int p = base + tid;
    const unsigned key = p < n ? score_key(scores[p]) : 0;
    // A tile has at most 256 entries. Its two counts fit in disjoint halfwords.
    const unsigned flags = unsigned(key > pivot) | (unsigned(key && key == pivot) << 16);
    unsigned total;
    const unsigned prior = exclusive(flags, tails, total);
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

// Each block covers all 16 heads. Eight waves load K, and eight load V. Each
// wave then owns one query head. Each lane owns four columns in each 128-group.
template <class = void>
__global__ void __launch_bounds__(512) mqa(const float* __restrict__ query, const DsaKvRow* __restrict__ cache,
                                          const int* __restrict__ ids, float* __restrict__ out,
                                          float* __restrict__ lse, DsaBatch batch, int k, int splits,
                                          Partial* __restrict__ partials) {
  __shared__ F32x4 tile[2][8][2][32];  // [K/V][selected row][scale group][lane]
  __shared__ int live[8];
  const int lane = threadIdx.x & 31, head = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
  const int slot = head & 7, part = head >> 3;
  const int split = blockIdx.x, r = blockIdx.y, h = r * 16 + head;
  const int visible = batch.visible(r);
  const auto resource = __builtin_amdgcn_make_buffer_rsrc(
      const_cast<DsaKvRow*>(cache), short(0), unsigned(batch.context * sizeof(DsaKvRow)), 0x31004000);
  F32x4 q[2], acc[2] = {}, error[2] = {};
#pragma unroll
  for (int g = 0; g < 2; ++g) {
    __builtin_memcpy(&q[g], query + h * 256 + g * 128 + lane * 4, 16);
  }
  float maximum = -inf, denominator = 0, denom_error = 0;
  for (int base = split * 8; base < k; base += splits * 8) {
    const int pos = base + slot;
    const int id = pos < k ? ids[r * k + pos] : -1;
    const bool valid = unsigned(id) < unsigned(visible);
    if (!part && !lane) live[slot] = valid;
#pragma unroll
    for (int g = 0; g < 2; ++g) {
      F32x4 x = {};
      if (valid) {
        const unsigned offset = unsigned(id) * sizeof(DsaKvRow);
        const unsigned raw = __builtin_amdgcn_raw_buffer_load_b32(
            resource, offset + part * 256 + g * 128 + lane * 4, 0, 6);
        const unsigned bits = __builtin_amdgcn_raw_buffer_load_b32(
            resource, offset + 512 + (part * 2 + g) * 4, 0, 6);
        x = unpack4(raw, __builtin_bit_cast(float, bits));
      }
      tile[part][slot][g][lane] = x;
    }
    __syncthreads();
    float logit[8];
    float next = maximum;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      float dot = 0;
#pragma unroll
      for (int g = 0; g < 2; ++g) {
        const F32x4 key = tile[0][i][g][lane];
#pragma unroll
        for (int d = 0; d < 4; ++d) dot = fmaf(q[g][d], key[d], dot);
      }
      dot = wave_sum<32>(dot);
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
        rescale_sum(rescale, a, e);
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
          add_product(p, v[d], a, e);
          acc[g][d] = a;
          error[g][d] = e;
        }
      }
    }
    __syncthreads();
  }
  denominator += denom_error;
#pragma unroll
  for (int g = 0; g < 2; ++g) acc[g] += error[g];
  if (splits == 1) {
    const float divisor = denominator ? denominator : 1.0f;
#pragma unroll
    for (int g = 0; g < 2; ++g) {
      const F32x4 result = acc[g] / divisor;
      __builtin_memcpy(out + h * 256 + g * 128 + lane * 4, &result, 16);
    }
    if (lse && !lane) lse[h] = denominator ? maximum + logf(denominator) : inf;
  } else {
    Partial& partial = partials[h * splits + split];
#pragma unroll
    for (int g = 0; g < 2; ++g) {
      __builtin_memcpy(partial.numerator + g * 128 + lane * 4, &acc[g], 16);
    }
    if (!lane) {
      partial.maximum = maximum;
      partial.denominator = denominator;
    }
  }
}

// Merge unnormalized partials relative to the global maximum. Empty splits have
// maximum -inf and weight zero. This also handles more splits than populated tiles.
template <class = void>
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
  for (int s = 0; s < splits; ++s) add_product(weights[s], src[s].numerator[d], numerator, error);
  out[h * 256 + d] = (numerator + error) / divisor;
}

}  // namespace dsa_detail

// All launchers enqueue on 'stream'. Arrays are contiguous, non-overlapping device
// buffers. Supply finite inputs, with no overflow in scales, dot products or sums.
// K and V are [count][256] FP32, usually BF16 projection results widened to FP32.
inline hipError_t launch_dsa_pack_kv(const float* k, const float* v, DsaKvRow* dst, int count,
                                     hipStream_t stream) {
  if (count < 0 || count > kDsaContext) return hipErrorInvalidValue;
  if (!count) return hipSuccess;
  if (!k || !v || !dst) return hipErrorInvalidValue;
  dsa_detail::pack_kv<><<<count, 128, 0, stream>>>(k, v, dst);
  return hipGetLastError();
}

// q[count][4][128] follows q_input_norm and wq_b. k[count][128] follows wk and
// affine LayerNorm (eps 1e-6). w[count][4] is the raw signed weights_proj output.
// No RoPE, SSMax or sigmoid. Write dst[0:count] and cache positions [first, first+count).
inline hipError_t launch_dsa_pack_index(const float* q, const float* k, const float* w,
                                        DsaIndexQuery* dst, DsaIndexPage* cache, int count, int first,
                                        hipStream_t stream) {
  if (count < 0 || count > kDsaContext || first < 0 || first > kDsaContext - count) return hipErrorInvalidValue;
  if (!count) return hipSuccess;
  if (!q || !k || !w || !dst || !cache) return hipErrorInvalidValue;
  dsa_detail::pack_index<><<<count, 160, 0, stream>>>(q, k, w, dst, cache, first);
  return hipGetLastError();
}

// query[queries], pages[ceil(context/64)], scores[queries][context] with -inf for future positions.
// CacheHint=6 requests slc dlc for the cold key scan. CacheHint=0 is the cached control.
template <int CacheHint = 6>
inline hipError_t launch_dsa_index_scores(const DsaIndexQuery* query, const DsaIndexPage* pages,
                                          float* scores, DsaBatch batch, hipStream_t stream) {
  static_assert(CacheHint == 6 || CacheHint == 0);
  if (!batch.valid()) return hipErrorInvalidValue;
  if (!batch.queries || !batch.context) return hipSuccess;
  if (!query || !pages || !scores) return hipErrorInvalidValue;
  const dim3 grid((batch.context + 63) / 64, batch.queries);
  dsa_detail::index_scores<CacheHint><<<grid, 128, 0, stream>>>(query, pages, scores, batch);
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
inline hipError_t launch_dsa_mqa(const float* query, const DsaKvRow* cache, const int* ids,
                                 float* out, float* lse, DsaBatch batch, int k, int splits,
                                 void* workspace, size_t bytes, hipStream_t stream) {
  if (!batch.valid() || k < 0 || k > kDsaTopK || splits < 1 || splits > 128) return hipErrorInvalidValue;
  if (!batch.queries) return hipSuccess;
  if (!query || !out || (batch.context && !cache) || (k && !ids)) return hipErrorInvalidValue;
  if (splits > 1 && (!workspace || (reinterpret_cast<uintptr_t>(workspace) & 15u) ||
                     bytes < dsa_workspace_bytes(batch.queries, splits))) return hipErrorInvalidValue;
  auto* partials = static_cast<dsa_detail::Partial*>(workspace);
  const dim3 grid(splits, batch.queries);
  dsa_detail::mqa<><<<grid, 512, 0, stream>>>(query, cache, ids, out, lse, batch, k, splits, partials);
  const hipError_t status = hipGetLastError();
  if (status != hipSuccess || splits == 1) return status;
  dsa_detail::merge<><<<batch.queries * 16, 256, 0, stream>>>(partials, out, lse, splits);
  return hipGetLastError();
}
#endif

}  // namespace crucible::nemochonk::kernels
