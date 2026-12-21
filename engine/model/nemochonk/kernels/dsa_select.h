// SPDX-License-Identifier: Apache-2.0
// Long-context exact top-k selection for NemoChonk DSA (gfx1151 Wave32):
// 1. Streaming windowed panel scoring + exact top-k merge for long prefill (zero full-context score buffer).
// 2. Multi-workgroup exact radix top-k selection for small-batch / single-user long-context decode.
#pragma once

namespace crucible::nemochonk::kernels {

namespace dsa_detail {

// 8,192 keys keeps 512-query window scores (16 MiB) + packed Karatsuba keys (6 MiB) inside the 32 MiB MALL.
// With compact FP16 panels (4 MiB per 16,384 keys), 16,384-key windows halve window merges across long contexts.
inline constexpr int kStreamWindow = 8192;
inline constexpr int kStreamWindowF16 = 16384;
inline constexpr int kStreamMaxQueries = 512;
static_assert(kRetainedKeys % kStreamWindow == 0 && (kStreamWindow & 63) == 0);
static_assert(kRetainedKeysF16 % kStreamWindowF16 == 0 && (kStreamWindowF16 & 63) == 0);

// Scratch needed for streaming windowed prefill top-k selection (two ping-pong kept buffers + window scores).
struct StreamSelectMeta {
  uint32_t cutoff;
  int count;
  int buf;
  int pad;
};
static_assert(sizeof(StreamSelectMeta) == 16);

inline constexpr size_t dsa_stream_select_bytes(int queries, int k = kDsaTopK, int window = kStreamWindow) {
  if (queries <= 0 || k <= 0 || window <= 0) return 0;
  const size_t scores_bytes = size_t(queries) * size_t(window) * sizeof(float);
  const size_t kept_keys_bytes = 2 * size_t(queries) * size_t(k) * sizeof(uint32_t);
  const size_t kept_ids_bytes = 2 * size_t(queries) * size_t(k) * sizeof(int);
  const size_t meta_bytes = size_t(queries) * sizeof(StreamSelectMeta);
  return scores_bytes + kept_keys_bytes + kept_ids_bytes + meta_bytes;
}

inline constexpr int kMwgMaxSplits = 40;
inline constexpr int kMwgMaxQueries = 8;
inline constexpr int kMwgMinContext = 16384;

struct alignas(16) MwgQueryState {
  unsigned hist1[2048];
  unsigned hist2[2048];
  unsigned hist3[1024];
  unsigned block_gt[64];
  unsigned block_eq[64];
  unsigned block_saved[64];
  unsigned done1, done2, done3, done4;
  unsigned pivot;
  unsigned need;
  unsigned early_done;
  unsigned pad;
};
static_assert(sizeof(MwgQueryState) % 16 == 0);

inline constexpr int dsa_mwg_splits(int queries, int context) {
  if (queries <= 0 || queries > kMwgMaxQueries || context < kMwgMinContext) return 1;
  int s = 64 / queries;
  if (s > kMwgMaxSplits) s = kMwgMaxSplits;
  const int by_ctx = (context + 4095) / 4096;
  if (s > by_ctx) s = by_ctx;
  return s < 4 ? 1 : s;
}

inline constexpr size_t dsa_mwg_select_bytes(int queries, int context, int k = kDsaTopK) {
  const int s = dsa_mwg_splits(queries, context);
  if (s <= 1 || k <= 0) return 0;
  return size_t(queries) * sizeof(MwgQueryState) + size_t(queries) * size_t(s) * size_t(k) * sizeof(uint32_t);
}

#if defined(__HIPCC__) || defined(__HIP__)

__device__ __forceinline__ unsigned wave_min_u32(unsigned x) {
#pragma unroll
  for (int d = 16; d; d >>= 1) x = min(x, __shfl_xor(x, d, 32));
  return x;
}

__device__ __forceinline__ unsigned block_min_u32(unsigned x, unsigned* tails) {
  const unsigned lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
  x = wave_min_u32(x);
  if (lane == 0) tails[wave] = x;
  __syncthreads();
  unsigned out = tails[0];
#pragma unroll
  for (unsigned w = 1; w < 8; ++w) out = min(out, tails[w]);
  __syncthreads();
  return out;
}

// Merge one window [win_start, win_end) of window-local scores into each query's running exact top-k.
// Preserves exact ascending global-ID order and tie-breaking by lower global ID.
__global__ void __launch_bounds__(256)
    select_window_merge(const float* __restrict__ win_scores, int win_stride, int win_start, int win_end,
                        bool last_window, DsaBatch batch, int k, uint32_t* __restrict__ kept_keys_base,
                        int* __restrict__ kept_ids_base, StreamSelectMeta* __restrict__ meta) {
  __shared__ unsigned bins[256], tails[8];
  __shared__ uint32_t new_keys[kDsaTopK];
  __shared__ int new_ids[kDsaTopK];
  __shared__ RadixCut cut;
  const int tid = threadIdx.x, r = blockIdx.x;
  const int visible = batch.visible(r);
  const size_t buf_stride = size_t(batch.queries) * size_t(k);
  int* ids0 = kept_ids_base + size_t(r) * size_t(k);
  int* ids1 = ids0 + buf_stride;
  uint32_t* keys0 = kept_keys_base + size_t(r) * size_t(k);
  uint32_t* keys1 = keys0 + buf_stride;

  int old_count = 0, src_buf = 0;
  uint32_t old_cutoff = 0;
  if (win_start > 0) {
    const StreamSelectMeta m = meta[r];
    old_count = m.count;
    old_cutoff = m.cutoff;
    src_buf = m.buf;
  }

  const int local_end = min(visible, win_end);
  const int local_n = local_end - win_start;
  if (local_n <= 0) {
    if (win_start == 0) {
      for (int i = tid; i < k; i += 256) ids0[i] = -1;
      if (!tid) meta[r] = {0u, 0, 0, 0};
    } else if (last_window && src_buf == 1) {
      for (int i = tid; i < k; i += 256) ids0[i] = ids1[i];
    }
    return;
  }

  const bool full = (old_count == k);
  const float* row_scores = win_scores + size_t(r) * size_t(win_stride);

  // Single pass over the window: count qualifying keys and compact up to kDsaTopK in ascending ID order.
  // Because every earlier kept ID is < win_start <= new ID, a new key == old_cutoff can never displace
  // an earlier kept entry when old_count == k.
  unsigned cand_count = 0;
  for (int base = 0; base < local_n; base += 256) {
    const int i = base + tid;
    const unsigned key = i < local_n ? score_key(row_scores[i]) : 0u;
    const bool qual = (key != 0u) && (!full || key > old_cutoff);
    unsigned total;
    const unsigned prior = exclusive<true>(unsigned(qual), tails, total);
    if (qual && cand_count + prior < unsigned(kDsaTopK)) {
      new_keys[cand_count + prior] = key;
      new_ids[cand_count + prior] = win_start + i;
    }
    cand_count += total;
  }

  if (cand_count == 0u) {
    if (win_start == 0) {
      for (int i = tid; i < k; i += 256) ids0[i] = -1;
      if (!tid) meta[r] = {0u, 0, 0, 0};
    } else if (last_window && src_buf == 1) {
      for (int i = tid; i < k; i += 256) ids0[i] = ids1[i];
    }
    return;
  }
  // Ensure every wave's writes to new_keys/new_ids in LDS are visible before Subcase A/B reads them.
  __syncthreads();

  const int dst_buf = (win_start == 0) ? 0 : (src_buf ^ 1);
  const uint32_t* src_keys = src_buf ? keys1 : keys0;
  const int* src_ids = src_buf ? ids1 : ids0;
  uint32_t* dst_keys = dst_buf ? keys1 : keys0;
  int* dst_ids = dst_buf ? ids1 : ids0;

  // Subcase A: all old kept entries plus all qualifying window entries fit within k.
  if (unsigned(old_count) + cand_count <= unsigned(k)) {
    unsigned local_min = 0xffffffffu;
    for (int i = tid; i < old_count; i += 256) {
      const uint32_t kv = src_keys[i];
      dst_keys[i] = kv;
      dst_ids[i] = src_ids[i];
      local_min = min(local_min, kv);
    }
    for (int i = tid; i < int(cand_count); i += 256) {
      const uint32_t kv = new_keys[i];
      dst_keys[old_count + i] = kv;
      dst_ids[old_count + i] = new_ids[i];
      local_min = min(local_min, kv);
    }
    const int new_count = old_count + int(cand_count);
    for (int i = new_count + tid; i < k; i += 256) dst_ids[i] = -1;
    const unsigned min_key = (new_count == k) ? block_min_u32(local_min, tails) : 0u;
    if (last_window && dst_buf == 1) {
      __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
      __syncthreads();
      __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
      for (int i = tid; i < k; i += 256) ids0[i] = dst_ids[i];
    }
    if (!tid) meta[r] = {min_key, new_count, dst_buf, 0};
    return;
  }

  // Subcase B: select exact top-k over [src (old_count)] ++ [qualifying window items].
  const bool use_lds = (cand_count <= unsigned(kDsaTopK));
  unsigned pivot = 0, mask = 0, need = unsigned(k);
  for (int shift = 24; shift >= 0 && need; shift -= 8) {
    bins[tid] = 0;
    __syncthreads();
    for (int i = tid; i < old_count; i += 256) {
      const unsigned key = src_keys[i];
      if (key && (key & mask) == pivot) atomicAdd(&bins[255 - ((key >> shift) & 255)], 1u);
    }
    if (use_lds) {
      for (int i = tid; i < int(cand_count); i += 256) {
        const unsigned key = new_keys[i];
        if (key && (key & mask) == pivot) atomicAdd(&bins[255 - ((key >> shift) & 255)], 1u);
      }
    } else {
      for (int i = tid; i < local_n; i += 256) {
        const unsigned key = score_key(row_scores[i]);
        if (key && (!full || key > old_cutoff) && (key & mask) == pivot) {
          atomicAdd(&bins[255 - ((key >> shift) & 255)], 1u);
        }
      }
    }
    __syncthreads();
    const unsigned count = bins[tid];
    unsigned total;
    const unsigned prior = exclusive(count, tails, total);
    if (total < need) {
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

  // Scatter winners in strictly ascending global ID order: old kept items first, then new window items.
  unsigned greater = 0, equal = 0, local_min = 0xffffffffu;
  for (int base = 0; base < old_count; base += 256) {
    const int i = base + tid;
    const unsigned key = i < old_count ? src_keys[i] : 0u;
    const unsigned flags = unsigned(key > pivot) | (unsigned(key && key == pivot) << 16);
    unsigned total;
    const unsigned prior = exclusive<true>(flags, tails, total);
    const unsigned eq = equal + (prior >> 16);
    if (key > pivot || (key && key == pivot && eq < need)) {
      const unsigned out_idx = greater + (prior & 65535u) + (eq < need ? eq : need);
      dst_keys[out_idx] = key;
      dst_ids[out_idx] = src_ids[i];
      local_min = min(local_min, key);
    }
    greater += total & 65535u;
    equal += total >> 16;
    if (greater + (equal < need ? equal : need) == unsigned(k)) break;
  }

  if (greater + (equal < need ? equal : need) < unsigned(k)) {
    if (use_lds) {
      for (int base = 0; base < int(cand_count); base += 256) {
        const int i = base + tid;
        const unsigned key = i < int(cand_count) ? new_keys[i] : 0u;
        const unsigned flags = unsigned(key > pivot) | (unsigned(key && key == pivot) << 16);
        unsigned total;
        const unsigned prior = exclusive<true>(flags, tails, total);
        const unsigned eq = equal + (prior >> 16);
        if (key > pivot || (key && key == pivot && eq < need)) {
          const unsigned out_idx = greater + (prior & 65535u) + (eq < need ? eq : need);
          dst_keys[out_idx] = key;
          dst_ids[out_idx] = new_ids[i];
          local_min = min(local_min, key);
        }
        greater += total & 65535u;
        equal += total >> 16;
        if (greater + (equal < need ? equal : need) == unsigned(k)) break;
      }
    } else {
      for (int base = 0; base < local_n; base += 256) {
        const int i = base + tid;
        unsigned key = i < local_n ? score_key(row_scores[i]) : 0u;
        if (full && key <= old_cutoff) key = 0u;
        const unsigned flags = unsigned(key > pivot) | (unsigned(key && key == pivot) << 16);
        unsigned total;
        const unsigned prior = exclusive<true>(flags, tails, total);
        const unsigned eq = equal + (prior >> 16);
        if (key > pivot || (key && key == pivot && eq < need)) {
          const unsigned out_idx = greater + (prior & 65535u) + (eq < need ? eq : need);
          dst_keys[out_idx] = key;
          dst_ids[out_idx] = win_start + i;
          local_min = min(local_min, key);
        }
        greater += total & 65535u;
        equal += total >> 16;
        if (greater + (equal < need ? equal : need) == unsigned(k)) break;
      }
    }
  }

  const unsigned emitted = greater + (equal < need ? equal : need);
  for (int i = int(emitted) + tid; i < k; i += 256) dst_ids[i] = -1;
  const unsigned min_key = (emitted == unsigned(k)) ? block_min_u32(local_min, tails) : 0u;
  if (last_window && dst_buf == 1) {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
    __syncthreads();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
    for (int i = tid; i < k; i += 256) ids0[i] = dst_ids[i];
  }
  if (!tid) meta[r] = {min_key, int(emitted), dst_buf, 0};
}

// --- Multi-workgroup exact radix top-k selection for small-batch long-context decode ---

__global__ void __launch_bounds__(256)
    select_mwg_init(int* __restrict__ ids, MwgQueryState* __restrict__ states, int k) {
  const int tid = threadIdx.x, r = blockIdx.x;
  int* row_ids = ids + size_t(r) * size_t(k);
  for (int i = tid; i < k; i += 256) row_ids[i] = -1;
  auto* words = reinterpret_cast<unsigned*>(&states[r]);
  constexpr int nwords = int(sizeof(MwgQueryState) / sizeof(unsigned));
  for (int i = tid; i < nwords; i += 256) words[i] = 0u;
}

template <int Pass, class Batch>
__global__ void __launch_bounds__(256)
    select_mwg_radix(const float* __restrict__ scores, MwgQueryState* __restrict__ states, Batch batch, int k,
                     int splits) {
  constexpr int kShift = (Pass == 0) ? 21 : (Pass == 1 ? 10 : 0);
  constexpr int kBins = (Pass == 2) ? 1024 : 2048;
  constexpr unsigned kBinMask = unsigned(kBins - 1);
  constexpr unsigned kPrevMask = (Pass == 0) ? 0u : (Pass == 1 ? 0xffe00000u : 0xfffffc00u);

  __shared__ unsigned bins[kBins], tails[8];
  __shared__ unsigned is_last;
  const int tid = threadIdx.x, s = blockIdx.x, r = blockIdx.y;
  const int n = batch.visible(r);
  if (n <= 0) return;
  MwgQueryState& st = states[r];
  if (n <= k) {
    if constexpr (Pass == 0) {
      if (s == 0 && tid == 0) st.early_done = 1u;
    }
    return;
  }
  if constexpr (Pass > 0) {
    if (st.early_done) return;
  }

  const unsigned prev_pivot = (Pass == 0) ? 0u : st.pivot;
  const unsigned target_need = (Pass == 0) ? unsigned(k) : st.need;
  const int chunk = (n + splits - 1) / splits;
  const int lo = min(n, s * chunk);
  const int hi = min(n, lo + chunk);

  for (int b = tid; b < kBins; b += 256) bins[b] = 0u;
  __syncthreads();

  const float* row = scores + size_t(r) * size_t(batch.context);
  for (int i = lo + tid; i < hi; i += 256) {
    const unsigned key = score_key(row[i]);
    if (key && ((key & kPrevMask) == prev_pivot)) {
      atomicAdd(&bins[kBinMask - ((key >> kShift) & kBinMask)], 1u);
    }
  }
  __syncthreads();

  unsigned* ghist = (Pass == 0) ? st.hist1 : (Pass == 1 ? st.hist2 : st.hist3);
  for (int b = tid; b < kBins; b += 256) {
    const unsigned c = bins[b];
    if (c) atomicAdd(&ghist[b], c);
  }
  __threadfence();
  __syncthreads();

  if (tid == 0) {
    unsigned* counter = (Pass == 0) ? &st.done1 : (Pass == 1 ? &st.done2 : &st.done3);
    is_last = (__hip_atomic_fetch_add(counter, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) ==
               unsigned(splits - 1));
  }
  __syncthreads();
  if (!is_last) return;
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");

  unsigned running = 0u;
  bool found = false;
  for (int base = 0; base < kBins; base += 256) {
    const unsigned count = ghist[base + tid];
    unsigned total;
    const unsigned prior = running + exclusive(count, tails, total);
    if (!found && prior < target_need && prior + count >= target_need) {
      const unsigned bin = unsigned(base + tid);
      const RadixCut c = radix_cut(prev_pivot | ((kBinMask - bin) << kShift), count, target_need - prior);
      st.pivot = c.pivot;
      st.need = c.need;
      st.early_done = (c.need == 0u) ? 1u : 0u;
    }
    running += total;
    if (running >= target_need) {
      found = true;
      break;
    }
  }
  if (!found && tid == 0) {
    // Fewer than k finite scores across the entire visible prefix: emit all finite scores.
    st.pivot = 0u;
    st.need = 0u;
    st.early_done = 1u;
  }
}

template <class Batch>
__global__ void __launch_bounds__(256)
    select_mwg_scatter(const float* __restrict__ scores, int* __restrict__ ids,
                       MwgQueryState* __restrict__ states, uint32_t* __restrict__ cand_base, Batch batch, int k,
                       int splits) {
  __shared__ unsigned tails[8];
  __shared__ unsigned is_last;
  const int tid = threadIdx.x, s = blockIdx.x, r = blockIdx.y;
  const int n = batch.visible(r);
  if (n <= 0) return;

  MwgQueryState& st = states[r];
  const unsigned pivot = st.pivot;
  const unsigned need = st.need;
  const int chunk = (n + splits - 1) / splits;
  const int lo = min(n, s * chunk);
  const int hi = min(n, lo + chunk);

  uint32_t* my_cand = cand_base + (size_t(r) * size_t(splits) + size_t(s)) * size_t(k);
  const float* row = scores + size_t(r) * size_t(batch.context);

  unsigned local_gt = 0u, local_eq = 0u;
  for (int base = lo; base < hi; base += 256) {
    const int p = base + tid;
    const unsigned key = p < hi ? score_key(row[p]) : 0u;
    const unsigned is_gt = unsigned(key > pivot);
    const unsigned is_eq = unsigned(key != 0u && key == pivot);
    unsigned total;
    const unsigned prior = exclusive<true>(is_gt | (is_eq << 16), tails, total);
    const unsigned eq_rank = local_eq + (prior >> 16);
    if (is_gt || (is_eq && eq_rank < need)) {
      const unsigned out_pos = local_gt + (prior & 65535u) + (eq_rank < need ? eq_rank : need);
      my_cand[out_pos] = uint32_t(p) | (is_eq ? 0x80000000u : 0u);
    }
    local_gt += total & 65535u;
    local_eq += total >> 16;
  }

  const unsigned saved_eq = local_eq < need ? local_eq : need;
  if (tid == 0) {
    st.block_gt[s] = local_gt;
    st.block_eq[s] = saved_eq;
    st.block_saved[s] = local_gt + saved_eq;
  }
  __threadfence();
  __syncthreads();

  if (tid == 0) {
    is_last = (__hip_atomic_fetch_add(&st.done4, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) ==
               unsigned(splits - 1));
  }
  __syncthreads();
  if (!is_last) return;
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");

  int* out_ids = ids + size_t(r) * size_t(k);
  unsigned out_pos = 0u, eq_used = 0u;
  for (int b = 0; b < splits && out_pos < unsigned(k); ++b) {
    const unsigned cnt = st.block_saved[b];
    const unsigned b_gt = st.block_gt[b];
    const unsigned b_eq = st.block_eq[b];
    if (!cnt || (b_gt == 0u && eq_used >= need)) continue;
    const uint32_t* src = cand_base + (size_t(r) * size_t(splits) + size_t(b)) * size_t(k);
    if (eq_used + b_eq <= need) {
      for (int i = tid; i < int(cnt); i += 256) {
        out_ids[out_pos + unsigned(i)] = int(src[i] & 0x7fffffffu);
      }
      out_pos += cnt;
      eq_used += b_eq;
    } else {
      unsigned cur_gt = 0u, cur_eq = 0u;
      const unsigned eq_rem = eq_used < need ? (need - eq_used) : 0u;
      for (int base = 0; base < int(cnt); base += 256) {
        const int i = base + tid;
        const uint32_t entry = i < int(cnt) ? src[i] : 0u;
        const bool valid = i < int(cnt);
        const unsigned is_eq = valid ? (entry >> 31) : 0u;
        const unsigned is_gt = valid ? (1u - is_eq) : 0u;
        unsigned total;
        const unsigned prior = exclusive<true>(is_gt | (is_eq << 16), tails, total);
        const unsigned eq_rank = cur_eq + (prior >> 16);
        if (is_gt || (is_eq && eq_rank < eq_rem)) {
          const unsigned dst = out_pos + cur_gt + (prior & 65535u) + (eq_rank < eq_rem ? eq_rank : eq_rem);
          out_ids[dst] = int(entry & 0x7fffffffu);
        }
        cur_gt += total & 65535u;
        cur_eq += total >> 16;
      }
      out_pos += cur_gt + (cur_eq < eq_rem ? cur_eq : eq_rem);
      eq_used += (cur_eq < eq_rem ? cur_eq : eq_rem);
    }
  }
}

#endif  // __HIPCC__ || __HIP__

}  // namespace dsa_detail

#if defined(__HIPCC__) || defined(__HIP__)

// Multi-workgroup exact top-k selection when queries are few and context is long.
// Falls back cleanly to single-workgroup select_ids when scratch is null/too small or queries > 8.
template <class Batch = DsaBatch>
inline hipError_t launch_dsa_select_fast(const float* scores, int* ids, Batch batch, int queries, int k,
                                         void* scratch, size_t scratch_bytes, hipStream_t stream) {
  if (queries <= 0 || k <= 0) return hipSuccess;
  const int splits = dsa_detail::dsa_mwg_splits(queries, batch.context);
  const size_t need_bytes = dsa_detail::dsa_mwg_select_bytes(queries, batch.context, k);
  if (splits <= 1 || !scratch || (reinterpret_cast<uintptr_t>(scratch) & 15u) || scratch_bytes < need_bytes) {
    dsa_detail::select_ids<Batch><<<queries, 256, 0, stream>>>(scores, ids, batch, k);
    return hipGetLastError();
  }
  auto* states = static_cast<dsa_detail::MwgQueryState*>(scratch);
  auto* cand_base = reinterpret_cast<uint32_t*>(states + queries);
  dsa_detail::select_mwg_init<<<queries, 256, 0, stream>>>(ids, states, k);
  auto status = hipGetLastError();
  if (status != hipSuccess) return status;
  const dim3 grid(splits, queries);
  dsa_detail::select_mwg_radix<0, Batch><<<grid, 256, 0, stream>>>(scores, states, batch, k, splits);
  status = hipGetLastError();
  if (status != hipSuccess) return status;
  dsa_detail::select_mwg_radix<1, Batch><<<grid, 256, 0, stream>>>(scores, states, batch, k, splits);
  status = hipGetLastError();
  if (status != hipSuccess) return status;
  dsa_detail::select_mwg_radix<2, Batch><<<grid, 256, 0, stream>>>(scores, states, batch, k, splits);
  status = hipGetLastError();
  if (status != hipSuccess) return status;
  dsa_detail::select_mwg_scatter<Batch><<<grid, 256, 0, stream>>>(scores, ids, states, cand_base, batch, k, splits);
  return hipGetLastError();
}

#endif  // __HIPCC__ || __HIP__

}  // namespace crucible::nemochonk::kernels
