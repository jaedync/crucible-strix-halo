// SPDX-License-Identifier: Apache-2.0
// Native prefill DSA row selection: index scores for the visible keys only, and a top-k select that
// holds a whole score row in the registers of one workgroup. Both give the same IDs as dsa.h.
#pragma once

#include "dsa.h"

#include <algorithm>

namespace crucible::nemochonk::kernels::native_select {

inline constexpr int kSelectContext = dsa_detail::kPanelLimit;

namespace detail {

using dsa_detail::DsaU32x4;

// Bits of the scores p .. p + 3 of a row with n visible scores. A row can end at the end of its buffer, so
// the load never reads a score at or after n. Those lanes are 0.
__host__ __device__ inline DsaU32x4 LoadScores(const float* scores, int p, int n) {
  DsaU32x4 raw{};
  if (p + 4 <= n) {
    __builtin_memcpy(&raw, scores + p, 16);
  } else {
#pragma unroll
    for (int z = 0; z < 3; ++z)
      if (p + z < n) {
        unsigned bits;
        __builtin_memcpy(&bits, scores + p + z, 4);
        raw[z] = bits;
      }
  }
  return raw;
}

// Same winners and order as dsa_detail::select_ids. That kernel reads the score row from memory in each of
// its five passes. Here, thread t loads scores 4 t .. 4 t + 3 of each 1,024-score block once.
template <int Blocks>
static __global__ void __launch_bounds__(256)
    SelectRow(const float* __restrict__ scores, int* __restrict__ ids, DsaBatch batch, int k) {
  __shared__ unsigned bins[256], tails[8];
  __shared__ dsa_detail::RadixCut cut;
  const int tid = threadIdx.x, r = blockIdx.x, n = batch.visible(r);
  scores += size_t(r) * batch.context;
  ids += size_t(r) * k;
  DsaU32x4 raw[Blocks];
#pragma unroll
  for (int b = 0; b < Blocks; ++b) raw[b] = LoadScores(scores, 1024 * b + 4 * tid, n);
  // One vector for each z, so that the uniform run-time index b below stays in registers.
  using Column = unsigned __attribute__((ext_vector_type(Blocks)));
  Column keys[4];
#pragma unroll
  for (int b = 0; b < Blocks; ++b)
#pragma unroll
    for (int z = 0; z < 4; ++z)
      keys[z][b] = 1024 * b + 4 * tid + z < n ? dsa_detail::score_key(__uint_as_float(raw[b][z])) : 0;

  // Find the cutoff by up to four high-to-low radix passes.
  unsigned pivot = 0, mask = 0, need = n > k ? unsigned(k) : 0;
#pragma unroll 1
  for (int shift = 24; shift >= 0 && need; shift -= 8) {
    bins[tid] = 0;
    __syncthreads();
    // One range test for a valid key with the prefix 'pivot'. Key 0 is an excluded position.
    const unsigned first = pivot ? pivot : 1u, range = (pivot | ~mask) - first;
#pragma unroll
    for (int b = 0; b < Blocks; ++b)
#pragma unroll
      for (int z = 0; z < 4; ++z) {
        const unsigned key = keys[z][b];
        if (key - first <= range) atomicAdd(&bins[255 - ((key >> shift) & 255)], 1u);
      }
    __syncthreads();
    const unsigned count = bins[tid];
    unsigned total;
    const unsigned prior = dsa_detail::exclusive(count, tails, total);
    if (__builtin_amdgcn_readfirstlane(total) < need) {
      // Fewer than k finite scores. Keep every finite score.
      pivot = need = 0;
      break;
    }
    if (prior < need && prior + count >= need)
      cut = dsa_detail::radix_cut(pivot | (unsigned(255 - tid) << shift), count, need - prior);
    __syncthreads();
    pivot = __builtin_amdgcn_readfirstlane(cut.pivot);
    need = __builtin_amdgcn_readfirstlane(cut.need);
    mask |= 255u << shift;
  }

  // Scatter the winners in cache order. At the cutoff, take only the first 'need' equal scores.
  const unsigned tie_key = pivot ? pivot : ~0u;  // No score has the key ~0.
  unsigned greater = 0, equal = 0;
#pragma unroll 1
  for (int b = 0; b < Blocks; ++b) {
    unsigned flags = 0, total;
#pragma unroll
    for (int z = 0; z < 4; ++z) {
      const unsigned key = keys[z][b];
      flags += unsigned(key > pivot) | (unsigned(key == tie_key) << 16);
    }
    const unsigned prior = dsa_detail::exclusive(flags, tails, total);
    unsigned above = greater + (prior & 65535u), ties = equal + (prior >> 16);
#pragma unroll
    for (int z = 0; z < 4; ++z) {
      const unsigned key = keys[z][b];
      const bool wins = key > pivot, tie = key == tie_key;
      if (wins || (tie && ties < need)) ids[above + (ties < need ? ties : need)] = 1024 * b + 4 * tid + z;
      above += wins;
      ties += tie;
    }
    greater += total & 65535u;
    equal += total >> 16;
  }
  const unsigned used = greater + (equal < need ? equal : need);
  for (unsigned i = used + tid; i < unsigned(k); i += 256) ids[i] = -1;
}

}  // namespace detail

// Same contract as launch_dsa_select, for a context of 4 to kSelectContext rows.
inline hipError_t LaunchSelect(const float* scores, int* ids, DsaBatch batch, int k, hipStream_t stream) {
  if (!batch.valid() || batch.queries <= 0 || batch.context < 4 || batch.context > kSelectContext || k <= 0 ||
      k > kDsaTopK || !scores || !ids)
    return hipErrorInvalidValue;
  if (batch.context <= kSelectContext / 2)
    detail::SelectRow<kSelectContext / 2048><<<batch.queries, 256, 0, stream>>>(scores, ids, batch, k);
  else
    detail::SelectRow<kSelectContext / 1024><<<batch.queries, 256, 0, stream>>>(scores, ids, batch, k);
  return hipGetLastError();
}

// The part of the cache that some query of the batch can see. Every query keeps its visible(r).
inline DsaBatch CausalBatch(DsaBatch batch) {
  batch.context = std::min(batch.context, batch.first + batch.queries);
  return batch;
}

// Index scores for CausalBatch(batch), with its context as the row stride. The first call of a pass
// packs the keys of the full context, and the packed queries stay behind them.
inline hipError_t LaunchCausalScores(const DsaIndexQuery* query, const DsaIndexPage* pages, float* scores,
                                     DsaBatch batch, dsa_detail::IndexPanelF16* panels, bool pack_keys,
                                     hipStream_t stream) {
  if (!batch.valid() || batch.first < 0 || batch.queries <= 0 || batch.context <= 0) return hipErrorInvalidValue;
  if (!query || !scores || !panels || (!pages && (!batch.idx_segs || !batch.page_ids))) return hipErrorInvalidValue;
  constexpr int tiles = dsa_detail::kQueryTilesF16;
  const int all_keys = (batch.context + 15) / 16, query_tiles = (batch.queries + 3) / 4;
  const int packed = pack_keys ? all_keys : 0;
  auto* packed_queries = panels + all_keys;
  dsa_detail::PackIndexPanelsF16<<<packed + query_tiles, 128, 0, stream>>>(query, pages, panels, packed_queries, batch,
                                                                         packed, 0, batch.context);
  const auto status = hipGetLastError();
  if (status != hipSuccess) return status;
  const DsaBatch seen = CausalBatch(batch);
  const dim3 grid((query_tiles + tiles - 1) / tiles, ((seen.context + 15) / 16 + 7) / 8);
  dsa_detail::PanelIndexScoresF16<<<grid, 256, 0, stream>>>(query, panels, packed_queries, scores, seen, 0,
                                                            seen.context);
  return hipGetLastError();
}

}  // namespace crucible::nemochonk::kernels::native_select
