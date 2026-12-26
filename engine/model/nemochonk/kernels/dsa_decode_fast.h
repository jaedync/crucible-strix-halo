// SPDX-License-Identifier: Apache-2.0
// Width-invariant non-exact DSA decode kernels for gfx1151 (Wave32):
// 1. FP16 fdot2 index scoring: single-pass multi-query for shared DsaBatch pages and
//    bit-identical per-row scoring for heterogeneous AttentionView batches.
// 2. MALL-cached compensated split-K MQA decode with a fixed split ceiling across all
//    query widths (omits only empty trailing splits so reduction order is width-invariant
//    and matches compensated dsa::mqa across the 2048 -> 2049 boundary).
#pragma once

#include "dsa.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#if defined(__HIPCC__) || defined(__HIP__)

namespace crucible::nemochonk::kernels::dsa_decode_fast {

inline constexpr int kMaxMultiQuery = 8;
inline constexpr int kFixedSplits = 32;

using FastPartial = dsa_detail::Partial;

// Read each 64-token E4M3FN index page once and score all Q in [1..8] queries with full-rate FP16 fdot2.
// Queries live in 8 KB LDS (Q * 4 * 128 halves) so VGPR usage stays tiny with zero spills.
template <int Queries, bool DraftShift = false>
__global__ void __launch_bounds__(128) FastIndexScoresF16Kernel(
    const DsaIndexQuery* __restrict__ query, const DsaIndexPage* __restrict__ pages,
    float* __restrict__ scores, DsaBatch batch) {
  static_assert(Queries >= 1 && Queries <= kMaxMultiQuery);
  using dsa_detail::DsaU32x4;
  using dsa_detail::F16x16;
  using dsa_detail::Half2;
  using dsa_detail::inf;
  using dsa_detail::panel_peer;
  using dsa_detail::resolve_seg_page_const;
  using dsa_detail::unpack_e4m3_16;

  __shared__ __align__(16) Half2 sq[Queries][4][64];
  __shared__ float sw[Queries][4];

  for (int i = threadIdx.x; i < Queries * 32; i += 128) {
    const int r = i >> 5;
    const int h = (i >> 3) & 3;
    const int l = i & 7;
    DsaU32x4 raw;
    __builtin_memcpy(&raw, query[r].q[h] + l * 16, 16);
    const F16x16 q16 = unpack_e4m3_16(raw);
    Half2 q2[8];
    __builtin_memcpy(q2, &q16, sizeof(q2));
#pragma unroll
    for (int d = 0; d < 8; ++d) sq[r][h][l * 8 + d] = q2[d];
    if (l == 0) sw[r][h] = query[r].weight[h];
  }
  __syncthreads();

  const int lane = threadIdx.x & 7;
  const int grp = threadIdx.x >> 3;
  const int32_t* pt = batch.page_ids;
  DsaIndexPage* const* idx_segs = batch.idx_segs;
  const bool shifted = DraftShift && (pt != nullptr);
  const int phys0 = pt ? __builtin_amdgcn_readfirstlane(pt[blockIdx.x]) : int(blockIdx.x);
  const bool has_next = shifted && (blockIdx.x * 64 + 63 < unsigned(batch.context));
  const int phys1 = has_next ? __builtin_amdgcn_readfirstlane(pt[blockIdx.x + 1]) : phys0;
  const DsaIndexPage* pg0 = pt ? resolve_seg_page_const(pages, idx_segs, phys0) : (pages + size_t(phys0));
  const DsaIndexPage* pg1 = pt ? resolve_seg_page_const(pages, idx_segs, phys1) : (pages + size_t(phys1));
  const auto res0 = __builtin_amdgcn_make_buffer_rsrc(
      const_cast<DsaIndexPage*>(pg0), short(0), sizeof(DsaIndexPage), 0x31004000);
  const auto res1 = __builtin_amdgcn_make_buffer_rsrc(
      const_cast<DsaIndexPage*>(pg1), short(0), sizeof(DsaIndexPage), 0x31004000);

#pragma unroll 1
  for (int step = 0; step < 64; step += 16) {
    const int slot = step + grp;
    const int p = int(blockIdx.x) * 64 + slot;
    if (p >= batch.context) break;
    DsaU32x4 raw;
    unsigned bits;
    if constexpr (DraftShift) {
      if (shifted) {
        if (slot < 63) {
          raw = __builtin_amdgcn_raw_buffer_load_b128(res0, (slot + 1) * 128 + lane * 16, 0, 6);
          bits = __builtin_amdgcn_raw_buffer_load_b32(res0, 8192 + (slot + 1) * 4, 0, 6);
        } else {
          raw = __builtin_amdgcn_raw_buffer_load_b128(res1, lane * 16, 0, 6);
          bits = __builtin_amdgcn_raw_buffer_load_b32(res1, 8192, 0, 6);
        }
      } else {
        raw = __builtin_amdgcn_raw_buffer_load_b128(res0, slot * 128 + lane * 16, 0, 6);
        bits = __builtin_amdgcn_raw_buffer_load_b32(res0, 8192 + slot * 4, 0, 6);
      }
    } else {
      raw = __builtin_amdgcn_raw_buffer_load_b128(res0, slot * 128 + lane * 16, 0, 6);
      bits = __builtin_amdgcn_raw_buffer_load_b32(res0, 8192 + slot * 4, 0, 6);
    }
    const F16x16 k16 = unpack_e4m3_16(raw);
    Half2 k2[8];
    __builtin_memcpy(k2, &k16, sizeof(k2));
    const float page_scale = __builtin_bit_cast(float, bits);

#pragma unroll
    for (int r = 0; r < Queries; ++r) {
      float score = -inf;
      if (p < batch.visible(r)) {
        float dot[4] = {};
#pragma unroll
        for (int h = 0; h < 4; ++h) {
          const Half2* q2 = &sq[r][h][lane * 8];
#pragma unroll
          for (int d = 0; d < 8; ++d) {
            dot[h] = __builtin_amdgcn_fdot2(k2[d], q2[d], dot[h], false);
          }
        }
        score = 0.0f;
#pragma unroll
        for (int h = 0; h < 4; ++h) {
          dot[h] += panel_peer<4>(dot[h]);
          dot[h] += panel_peer<2>(dot[h]);
          dot[h] += panel_peer<1>(dot[h]);
          score += fmaxf(0.0f, dot[h]) * sw[r][h];
        }
        score *= page_scale;
      }
      if (!lane) scores[size_t(r) * batch.context + p] = score;
    }
  }
}

// Per-row FP16 index scoring for packed AttentionView batches with distinct per-slot page tables.
// Uses the exact same unpack_e4m3_16 + fdot2 + panel_peer reduction as FastIndexScoresF16Kernel.
template <class Batch, bool DraftShift = false>
__global__ void __launch_bounds__(128) FastIndexScoresF16RowKernel(
    const DsaIndexQuery* __restrict__ query, float* __restrict__ scores, Batch batch) {
  using dsa_detail::DsaU32x4;
  using dsa_detail::F16x16;
  using dsa_detail::Half2;
  using dsa_detail::inf;
  using dsa_detail::panel_peer;
  using dsa_detail::resolve_seg_page_const;
  using dsa_detail::unpack_e4m3_16;

  __shared__ __align__(16) Half2 sq[4][64];
  __shared__ float sw[4];

  const int r = int(blockIdx.y);
  const int visible = batch.visible(r);
  const int page_base = int(blockIdx.x) * 64;

  if (page_base >= visible) {
    const int lane = threadIdx.x & 7;
    const int grp = threadIdx.x >> 3;
    for (int step = 0; step < 64; step += 16) {
      const int p = page_base + step + grp;
      if (p < batch.context && !lane) scores[size_t(r) * batch.context + p] = -inf;
    }
    return;
  }

  if (threadIdx.x < 32) {
    const int h = (threadIdx.x >> 3) & 3;
    const int l = threadIdx.x & 7;
    DsaU32x4 raw;
    __builtin_memcpy(&raw, query[r].q[h] + l * 16, 16);
    const F16x16 q16 = unpack_e4m3_16(raw);
    Half2 q2[8];
    __builtin_memcpy(q2, &q16, sizeof(q2));
#pragma unroll
    for (int d = 0; d < 8; ++d) sq[h][l * 8 + d] = q2[d];
    if (l == 0) sw[h] = query[r].weight[h];
  }
  __syncthreads();

  const int lane = threadIdx.x & 7;
  const int grp = threadIdx.x >> 3;
  const DsaIndexPage* pages = batch.rows[r].pages;
  const int32_t* pt = batch.rows[r].page_ids;
  DsaIndexPage* const* idx_segs = batch.rows[r].idx_segs;
  const bool shifted = DraftShift && (pt != nullptr);
  const int phys0 = pt ? __builtin_amdgcn_readfirstlane(pt[blockIdx.x]) : int(blockIdx.x);
  const bool has_next = shifted && (page_base + 63 < visible);
  const int phys1 = has_next ? __builtin_amdgcn_readfirstlane(pt[blockIdx.x + 1]) : phys0;
  const DsaIndexPage* pg0 = pt ? resolve_seg_page_const(pages, idx_segs, phys0) : (pages + size_t(phys0));
  const DsaIndexPage* pg1 = pt ? resolve_seg_page_const(pages, idx_segs, phys1) : (pages + size_t(phys1));
  const auto res0 = __builtin_amdgcn_make_buffer_rsrc(
      const_cast<DsaIndexPage*>(pg0), short(0), sizeof(DsaIndexPage), 0x31004000);
  const auto res1 = __builtin_amdgcn_make_buffer_rsrc(
      const_cast<DsaIndexPage*>(pg1), short(0), sizeof(DsaIndexPage), 0x31004000);

#pragma unroll 1
  for (int step = 0; step < 64; step += 16) {
    const int slot = step + grp;
    const int p = page_base + slot;
    if (p >= batch.context) break;
    float score = -inf;
    if (p < visible) {
      DsaU32x4 raw;
      unsigned bits;
      if constexpr (DraftShift) {
        if (shifted) {
          if (slot < 63) {
            raw = __builtin_amdgcn_raw_buffer_load_b128(res0, (slot + 1) * 128 + lane * 16, 0, 6);
            bits = __builtin_amdgcn_raw_buffer_load_b32(res0, 8192 + (slot + 1) * 4, 0, 6);
          } else {
            raw = __builtin_amdgcn_raw_buffer_load_b128(res1, lane * 16, 0, 6);
            bits = __builtin_amdgcn_raw_buffer_load_b32(res1, 8192, 0, 6);
          }
        } else {
          raw = __builtin_amdgcn_raw_buffer_load_b128(res0, slot * 128 + lane * 16, 0, 6);
          bits = __builtin_amdgcn_raw_buffer_load_b32(res0, 8192 + slot * 4, 0, 6);
        }
      } else {
        raw = __builtin_amdgcn_raw_buffer_load_b128(res0, slot * 128 + lane * 16, 0, 6);
        bits = __builtin_amdgcn_raw_buffer_load_b32(res0, 8192 + slot * 4, 0, 6);
      }
      const F16x16 k16 = unpack_e4m3_16(raw);
      Half2 k2[8];
      __builtin_memcpy(k2, &k16, sizeof(k2));
      const float page_scale = __builtin_bit_cast(float, bits);
      float dot[4] = {};
#pragma unroll
      for (int h = 0; h < 4; ++h) {
        const Half2* q2 = &sq[h][lane * 8];
#pragma unroll
        for (int d = 0; d < 8; ++d) {
          dot[h] = __builtin_amdgcn_fdot2(k2[d], q2[d], dot[h], false);
        }
      }
      score = 0.0f;
#pragma unroll
      for (int h = 0; h < 4; ++h) {
        dot[h] += panel_peer<4>(dot[h]);
        dot[h] += panel_peer<2>(dot[h]);
        dot[h] += panel_peer<1>(dot[h]);
        score += fmaxf(0.0f, dot[h]) * sw[h];
      }
      score *= page_scale;
    }
    if (!lane) scores[size_t(r) * batch.context + p] = score;
  }
}

template <bool DraftShift = false>
inline hipError_t LaunchFastIndexScoresF16(const DsaIndexQuery* query, const DsaIndexPage* pages,
                                           float* scores, DsaBatch batch, hipStream_t stream) {
  if (!batch.valid()) return hipErrorInvalidValue;
  if (!batch.queries || !batch.context) return hipSuccess;
  if (!query || (!pages && (!batch.idx_segs || !batch.page_ids)) || !scores) return hipErrorInvalidValue;
  const int blocks = (batch.context + 63) / 64;
  for (int q0 = 0; q0 < batch.queries; q0 += kMaxMultiQuery) {
    const int qn = std::min(kMaxMultiQuery, batch.queries - q0);
    DsaBatch sub = batch;
    sub.queries = qn;
    sub.first = batch.first + q0;
    auto run = [&]<int Q>() {
      FastIndexScoresF16Kernel<Q, DraftShift><<<blocks, 128, 0, stream>>>(
          query + q0, pages, scores + size_t(q0) * batch.context, sub);
    };
    switch (qn) {
      case 1: run.template operator()<1>(); break;
      case 2: run.template operator()<2>(); break;
      case 3: run.template operator()<3>(); break;
      case 4: run.template operator()<4>(); break;
      case 5: run.template operator()<5>(); break;
      case 6: run.template operator()<6>(); break;
      case 7: run.template operator()<7>(); break;
      default: run.template operator()<8>(); break;
    }
    const hipError_t st = hipGetLastError();
    if (st != hipSuccess) return st;
  }
  return hipSuccess;
}

template <class Batch, bool DraftShift = false>
inline hipError_t LaunchFastIndexScoresF16Batch(const DsaIndexQuery* query, float* scores,
                                                Batch batch, int queries, hipStream_t stream) {
  if (queries < 0 || queries > 65535 || batch.context < 0 || batch.context > kDsaContext)
    return hipErrorInvalidValue;
  if (!queries || !batch.context) return hipSuccess;
  if (!query || !scores || !batch.rows) return hipErrorInvalidValue;
  const dim3 grid((batch.context + 63) / 64, queries);
  FastIndexScoresF16RowKernel<Batch, DraftShift><<<grid, 128, 0, stream>>>(query, scores, batch);
  return hipGetLastError();
}

// MALL-cached compensated split-K MQA decode for DsaKvRow. Keeps live[i] hole support
// for branched trees and matches dsa_detail::mqa compensated arithmetic across boundaries.
template <class Batch = DsaBatch>
__global__ void __launch_bounds__(512) FastMqaDecodeKernel(
    const float* __restrict__ query, const DsaKvRow* __restrict__ cache,
    const int* __restrict__ ids, float* __restrict__ out, Batch batch, int k, int splits,
    FastPartial* __restrict__ partials) {
  using dsa_detail::F32x4;
  using dsa_detail::add_product;
  using dsa_detail::inf;
  using dsa_detail::rescale_sum;
  using dsa_detail::selected_row;
  using dsa_detail::split_position;
  using dsa_detail::unpack4;
  using dsa_detail::wave_sum;

  __shared__ F32x4 tile[2][8][2][32];
  __shared__ int live[8];
  constexpr int staged = 128;
  __shared__ const DsaKvRow* rows[staged];

  const int lane = threadIdx.x & 31;
  const int head = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
  const int slot = head & 7;
  const int part = head >> 3;
  const int split = blockIdx.x;
  const int r = blockIdx.y;
  const int h = r * 16 + head;
  const int visible = batch.visible(r);
  const int32_t* pt = nullptr;
  void* const* kv_segs = nullptr;
  if constexpr (std::is_same_v<Batch, DsaBatch>) {
    pt = batch.page_ids;
    kv_segs = batch.kv_segs;
  } else {
    cache = static_cast<const DsaKvRow*>(batch.rows[r].kv);
    pt = batch.rows[r].page_ids;
    kv_segs = batch.rows[r].kv_segs;
    batch.context = visible;
  }

  F32x4 q[2], acc[2] = {}, error[2] = {};
#pragma unroll
  for (int g = 0; g < 2; ++g) __builtin_memcpy(&q[g], query + h * 256 + g * 128 + lane * 4, 16);
  float maximum = -inf, denominator = 0.0f, denom_error = 0.0f;
  if (ids) ids += r * k;

  for (int base = split * 8, step = 0; base < k; base += splits * 8, step += 8) {
    const int offset = step % staged;
    if (!offset) {
      if (threadIdx.x < staged) {
        const int pos = split_position(split, splits, step + threadIdx.x);
        rows[threadIdx.x] = selected_row<false>(cache, kv_segs, pt, ids, pos, k, visible);
      }
      __syncthreads();
    }
    const DsaKvRow* row_ptr = rows[offset + slot];
    const bool valid = row_ptr != nullptr;
    if (!part && !lane) live[slot] = valid;
    const auto resource = __builtin_amdgcn_make_buffer_rsrc(
        const_cast<DsaKvRow*>(row_ptr), short(0), valid ? unsigned(sizeof(DsaKvRow)) : 0u, 0x31004000);
#pragma unroll
    for (int g = 0; g < 2; ++g) {
      F32x4 x = {};
      if (valid) {
        // Cache hint 0 lets speculative queries and sibling decoders hit the 32 MiB MALL.
        const unsigned raw = __builtin_amdgcn_raw_buffer_load_b32(resource, part * 256 + g * 128 + lane * 4, 0, 0);
        const unsigned bits = __builtin_amdgcn_raw_buffer_load_b32(resource, 512 + (part * 2 + g) * 4, 0, 0);
        x = unpack4(raw, __builtin_bit_cast(float, bits));
      }
      tile[part][slot][g][lane] = x;
    }
    __syncthreads();

    float logit[8];
    float next = maximum;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      float dot = 0.0f, dot_error = 0.0f;
#pragma unroll
      for (int g = 0; g < 2; ++g) {
        const F32x4 key = tile[0][i][g][lane];
#pragma unroll
        for (int d = 0; d < 4; ++d) add_product(q[g][d], key[d], dot, dot_error);
      }
      dot = wave_sum<32>(dot, dot_error);
      logit[i] = live[i] ? dot * 0.0625f : -inf;
      next = fmaxf(next, logit[i]);
    }
    const float origin = next == -inf ? 0.0f : next;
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
      add_product(p, 1.0f, denominator, denom_error);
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

  if (splits == 1) {
    denominator += denom_error;
    const float divisor = denominator ? denominator : 1.0f;
#pragma unroll
    for (int g = 0; g < 2; ++g) {
      const F32x4 result = (acc[g] + error[g]) / divisor;
      __builtin_memcpy(out + h * 256 + g * 128 + lane * 4, &result, 16);
    }
  } else {
    FastPartial& partial = partials[h * splits + split];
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

template <class Batch = DsaBatch>
inline hipError_t LaunchFastMqaDecode(const float* q, const DsaKvRow* cache, const int* ids, float* out,
                                      Batch batch, int queries, int count, void* partials_buf,
                                      size_t partials_bytes, hipStream_t stream) {
  if constexpr (std::is_same_v<Batch, DsaBatch>) {
    if (!batch.valid() || queries != batch.queries) return hipErrorInvalidValue;
  } else {
    if (queries < 0 || queries > 65535 || batch.context < 0 || batch.context > kDsaContext)
      return hipErrorInvalidValue;
  }
  if (count < 0 || count > kDsaTopK) return hipErrorInvalidValue;
  if (!queries) return hipSuccess;
  if (!q || !out) return hipErrorInvalidValue;
  if constexpr (std::is_same_v<Batch, DsaBatch>) {
    if (batch.context && !cache && (!batch.kv_segs || !batch.page_ids)) return hipErrorInvalidValue;
    if (count && !ids) return hipErrorInvalidValue;
  } else {
    if (!batch.rows) return hipErrorInvalidValue;
  }
  // Keep a fixed split ceiling across all query widths so reduction order is width-invariant.
  // Trailing splits beyond ceil(count / 8) are empty for every row and omitted safely.
  const int splits = std::max(1, std::min(kFixedSplits, (count + 7) / 8));
  const size_t need = dsa_workspace_bytes(queries, splits);
  if (splits > 1 && (!partials_buf || (reinterpret_cast<uintptr_t>(partials_buf) & 15u) || partials_bytes < need))
    return hipErrorInvalidValue;
  auto* partials = static_cast<FastPartial*>(partials_buf);
  FastMqaDecodeKernel<Batch><<<dim3(splits, queries), 512, 0, stream>>>(
      q, cache, ids, out, batch, count, splits, partials);
  auto status = hipGetLastError();
  if (status != hipSuccess || splits <= 1) return status;
  dsa_detail::merge<><<<queries * 16, 256, 0, stream>>>(partials, out, nullptr, splits);
  return hipGetLastError();
}

}  // namespace crucible::nemochonk::kernels::dsa_decode_fast

#endif
