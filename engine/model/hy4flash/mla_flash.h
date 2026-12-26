// Expanded prefill. Reuse a slab of eight heads for at most 2048 keys.
// K and V are per head. The rotary key is shared and stays in the KV cache.
#pragma once

#include "mla_absorbed.h"

namespace crucible::hy4flash {
namespace mla_detail {

inline constexpr int kHeadSlab = 8, kQueryTile = 16, kKeyTile = 32;
static_assert(kHeadsSparse % kHeadSlab == 0 && kHeadsSwa % kHeadSlab == 0);

struct Slab {
  History history;
  Hy4DeviceSlot slot;
  uint16_t* expanded;
  int pitch, first_head, slot_row, chunk, rows, capacity;

  __device__ __forceinline__ uint16_t* Row(int head, int key) const {
    return expanded + (head * kIdxTokens + key) * pitch;
  }
};

// A chunk may start in the middle of a large pass. Its prior window can
// include both ring rows and earlier staged rows from that same pass.
struct SlabRange {
  Cache cache;
  int first_query, first_key, end;

  __device__ explicit __forceinline__ SlabRange(const Slab& slab)
      : cache(slab.history.ForSlot(slab.slot, slab.slot_row)), first_query(cache.first + slab.chunk),
        first_key(cache.source >= 0 ? 0 : max(0, first_query + 1 - kSwaWindow)),
        end(first_query + slab.rows) {}

  __device__ __forceinline__ bool Fits(const Slab& slab) const {
    return first_query >= 0 && end - first_key <= slab.capacity;
  }
};

// The checkpoint's F16 KV-B weights have more mantissa bits than BF16.
// Split the weight, not the latent: the cache already holds BF16-exact values.
struct ExpandWeight { Frag hi, lo; };
__device__ __forceinline__ ExpandWeight ExpandParts(Hy4DeviceVector w, int off) {
  if (w.bf16) return {Load16(w.bf16 + off), {}};
  using Float16 = float __attribute__((ext_vector_type(16)));
  Float16 weight;
  if (w.f16) {
    GemmH16 halves;
    __builtin_memcpy(&halves, w.f16 + off, sizeof(halves));
    weight = __builtin_convertvector(halves, Float16);
  } else {
    __builtin_memcpy(&weight, w.f32 + off, sizeof(weight));
  }
  Frag hi, lo;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    // After truncation, an F16 weight has at most three bits left.
    const uint16_t bits = __float_as_uint(weight[i]) >> 16;
    hi[i] = short(bits);
    lo[i] = short(__float_as_uint(weight[i] - Hy4Bf16(bits)) >> 16);
  }
  return {hi, lo};
}

// Stage a quarter of each latent at a time. All four row tiles use the
// same weight fragment before the next conversion from F16 to BF16.
inline constexpr int kExpandRows = 64, kExpandCols = 64, kExpandDepth = 128;
static_assert(kExpandWidth % kExpandCols == 0 && kKvLora % kExpandDepth == 0);
template <Hy4KvTier Tier>
__global__ void __launch_bounds__(128) Hy4MlaExpandWmmaKernel(Hy4DeviceVector w, Slab slab) {
  const SlabRange range(slab);
  const int key0 = blockIdx.x * kExpandRows, head = blockIdx.z;
  const int pos0 = range.first_key + key0;
  if (!range.Fits(slab) || pos0 >= range.end) return;
  const int tid = threadIdx.x, key = tid >> 1, lane = tid & 15, parity = (tid >> 4) & 1;
  alignas(16) __shared__ uint16_t latent[kExpandRows][kExpandDepth + 8];
  const bool valid = pos0 + key < range.end;
  const auto ref = valid ? range.cache.Row<Tier>(pos0 + key) : KvRef{};
  const int col = blockIdx.y * kExpandCols + (tid >> 5) * 16 + lane;
  const int base = ((slab.first_head + head) * kExpandWidth + col) * kKvLora;
  Acc acc[kExpandRows / 16] = {};
#pragma clang loop unroll_count(1)
  for (int d0 = 0; d0 < kKvLora; d0 += kExpandDepth) {
#pragma unroll 2
    for (int d = (tid & 1) * 8; d < kExpandDepth; d += 16)
      *reinterpret_cast<Pack8*>(&latent[key][d]) = valid ? ref.template Load<Tier>(d0 + d) : Pack8{};
    GemmGroupSync();
#pragma unroll 2
    for (int d = 0; d < kExpandDepth; d += 16) {
      const auto weight = ExpandParts(w, base + d0 + d);
#pragma unroll
      for (int j = 0; j < kExpandRows / 16; ++j) {
        const Frag a = Load16(latent[j * 16 + lane] + d);
        if (!w.bf16) acc[j] = Mma(a, weight.lo, acc[j]);
        acc[j] = Mma(a, weight.hi, acc[j]);
      }
    }
    GemmGroupSync();
  }
#pragma unroll
  for (int j = 0; j < kExpandRows / 16; ++j) {
#pragma unroll
    for (int z = 0; z < 8; ++z) {
      const int r = j * 16 + 2 * z + parity;
      if (pos0 + r < range.end) slab.Row(head, key0 + r)[col] = Hy4BfBits(acc[j][z]);
    }
  }
}

struct alignas(16) FlashShared {
  uint16_t q[kQueryTile][kQkHead + 8];
  uint16_t kv[kKeyTile][kQkHead + 8];  // K first, then V after the score barrier
  Tile<kKeyTile, 2> tile;
  float alpha[kQueryTile];
  unsigned nonfinite;
};
static_assert(sizeof(FlashShared) <= 30720 && kQkHead == kVHead);

__device__ __forceinline__ void LoadQueries(FlashShared& sm, MatrixRows q, int first, int n, int head) {
  const int tid = threadIdx.x, row = tid >> 3;
#pragma clang loop unroll_count(1)
  for (int d = (tid & 7) * 8; d < kQkHead; d += 64) {
    Pack8 v = {};
    if (row < n) {
#pragma unroll
      for (int i = 0; i < 8; ++i) v[i] = Hy4BfBits(q[first + row][head * kQkHead + d + i]);
    }
    *reinterpret_cast<Pack8*>(&sm.q[row][d]) = v;
  }
}

template <Hy4KvTier Tier, bool Value>
__device__ __forceinline__ void LoadExpanded(FlashShared& sm, const Slab& slab, const SlabRange& range,
                                             int head, int pos0, int end) {
  const int key = threadIdx.x >> 2, d0 = (threadIdx.x & 3) * 8, pos = pos0 + key;
  const bool valid = pos < end;
  const auto* src = valid ? slab.Row(head, pos - range.first_key) + (Value ? kNope : 0) : nullptr;
#pragma clang loop unroll_count(1)
  for (int d = d0; d < (Value ? kVHead : kNope); d += 32) {
    Pack8 x = valid ? *reinterpret_cast<const Pack8*>(src + d) : Pack8{};
    if constexpr (Value) {
      // A masked WMMA operand still multiplies by zero. Keep nonfinite V
      // out of that product, then flag only queries that can see this key.
      bool bad = false;
#pragma unroll
      for (int i = 0; i < 8; ++i) bad |= (x[i] & 0x7f80u) == 0x7f80u;
      if (bad) {
        atomicOr(&sm.nonfinite, 1u << key);
        x = Pack8{};
      }
    }
    *reinterpret_cast<Pack8*>(&sm.kv[key][d]) = x;
  }
  if constexpr (!Value) {
    const auto ref = valid ? range.cache.Row<Tier>(pos) : KvRef{};
#pragma unroll
    for (int d = d0; d < kRope; d += 32) {
      const Pack8 x = valid ? ref.template Load<Tier>(kKvLora + d) : Pack8{};
      *reinterpret_cast<Pack8*>(&sm.kv[key][kNope + d]) = x;
    }
  }
}

__device__ __forceinline__ void ScoreFlash(FlashShared& sm) {
  const int wave = threadIdx.x >> 5, lane = threadIdx.x & 15, parity = (threadIdx.x >> 4) & 1;
  const int key = (wave & 1) * 16 + lane, part = wave >> 1;
  Acc score = {};
#pragma clang loop unroll_count(2)
  for (int d = part * 128; d < part * 128 + 128; d += 16)
    score = Mma(Load16(sm.q[lane] + d), Load16(sm.kv[key] + d), score);
#pragma unroll
  for (int z = 0; z < 8; ++z) sm.tile.score[part][2 * z + parity][key] = score[z];
}

template <bool IsSparse, Hy4KvTier Tier>
__global__ void __launch_bounds__(128) Hy4MlaExpandedFlashWmmaKernel(
    Slab slab, Hy4DeviceVector sinks, MatrixRows q, MatrixRows gate, MatrixRows out) {
  const SlabRange range(slab);
  const int tile = (gridDim.x - 1 - blockIdx.x) * kQueryTile;
  const int n = min(kQueryTile, slab.rows - tile), head = blockIdx.y, h = slab.first_head + head;
  const int first_row = slab.slot_row + slab.chunk + tile;
  const int first_pos = range.first_query + tile, end = first_pos + n;
  const int start = IsSparse ? 0 : max(0, first_pos + 1 - kSwaWindow);
  const int tid = threadIdx.x, row = tid >> 3, col = tid & 7;
  if (!range.Fits(slab)) {
    // A stale graph bucket cannot hold this device position. Expose the
    // contract error without reading another head's keys or trapping the GPU.
    for (int i = tid; i < n * kVHead; i += 128)
      out[first_row + i / kVHead][h * kVHead + i % kVHead] = NAN;
    return;
  }
  __shared__ FlashShared sm;
  LoadQueries(sm, q, first_row, n, h);
  Acc acc[4] = {};
  // This kernel has no splits. Initialize the denominator with one zero-value sink.
  float peak = Read(sinks, h), denom = 1.f;
  for (int pos0 = start; pos0 < end; pos0 += kKeyTile) {
    LoadExpanded<Tier, false>(sm, slab, range, head, pos0, end);
    GemmGroupSync();
    ScoreFlash(sm);
    if (!tid) sm.nonfinite = 0;
    GemmGroupSync();
    float logits[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int c = col + 8 * i, distance = first_pos + row - (pos0 + c);
      const bool live = row < n && distance >= 0 && (IsSparse || distance < kSwaWindow);
      const float dot = sm.tile.score[0][row][c] + sm.tile.score[1][row][c];
      logits[i] = live ? dot * kAttentionScale : -INFINITY;
    }
    SoftmaxTile<32, 2, 8>(sm.tile, logits, peak, denom, sm.alpha);
    LoadExpanded<Tier, true>(sm, slab, range, head, pos0, end);
    GemmGroupSync();
    if (sm.nonfinite) {
      const int offset = first_pos + row - pos0;
      const int left = IsSparse ? 0 : max(0, offset - kSwaWindow + 1);
      if (offset >= 0 && left < 32 && (sm.nonfinite & (~0u << left) & (~0u >> max(0, 31 - offset))))
        denom = NAN;
    }
    ValueTile(acc, sm.tile, sm.kv, sm.alpha);
    GemmGroupSync();
  }
  if (!col) sm.alpha[row] = 1.f / denom;
  GemmGroupSync();
#pragma unroll
  for (int z = 0; z < 8; ++z) {
    const int r = 2 * z + ((tid >> 4) & 1);
    if (r >= n) continue;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int d = h * kVHead + ValueColumn(i);
      out[first_row + r][d] = Gate(acc[i][z] * sm.alpha[r], gate[first_row + r][d]);
    }
  }
}

template <bool IsSparse, Hy4KvTier Tier>
inline void RunFlash(const Hy4DeviceAttention& a, int layer, int heads, const Hy4Pass& p) {
  const auto& l = p.workspace.layout;
  const auto w = Kvb(a, heads);
  const int pitch = int(l.expanded.stride_bytes / sizeof(uint16_t));
  if (pitch < kExpandWidth || l.expanded.bytes < kHeadSlab * kIdxTokens * l.expanded.stride_bytes)
    throw std::invalid_argument("Hy4.1: expanded MLA workspace is too small");
  constexpr int chunk_limit = IsSparse ? kIdxTokens : kIdxTokens - kSwaWindow;
  for (int s = 0; s < p.batch.slots; ++s) {
    const int count = p.batch.row_count[s];
    for (int chunk = 0; chunk < count; chunk += chunk_limit) {
      const int n = std::min(chunk_limit, count - chunk);
      const int keys = IsSparse ? std::min(kIdxTokens, p.index_limit * kIdxGroup) : n + kSwaWindow - 1;
      const dim3 expand((keys + kExpandRows - 1) / kExpandRows, kExpandWidth / kExpandCols, kHeadSlab);
      const dim3 flash((n + kQueryTile - 1) / kQueryTile, kHeadSlab);
      for (int h = 0; h < heads; h += kHeadSlab) {
        const Slab slab{HistoryFor(p, layer), p.batch.slot[s], Hy4Ptr<uint16_t>(p, l.expanded),
                        pitch, h, p.batch.row_off[s], chunk, n, keys};
        Hy4MlaExpandWmmaKernel<Tier><<<expand, 128, 0, p.stream>>>(w, slab);
        HIP_OK(hipGetLastError());
        Hy4MlaExpandedFlashWmmaKernel<IsSparse, Tier><<<flash, 128, 0, p.stream>>>(
            slab, a.sinks, RowsOf(p, l.query), RowsOf(p, l.gate), RowsOf(p, l.attention));
        HIP_OK(hipGetLastError());
      }
    }
  }
}

// Only the newest writer to a ring slot commits. The stream orders this
// launch after every attention reader, including readers in later chunks.
__global__ void __launch_bounds__(256) Hy4CommitSwaRingKernel(Hy4BatchPlan batch, MatrixRows kv, int ring) {
  const int row = blockIdx.x, s = SlotOf(batch, row), local = row - batch.row_off[s];
  if (local < batch.row_count[s] - kSwaWindow) return;
  const auto& slot = batch.slot[s];
  const int index = (*slot.pos_dev + local) & (kSwaWindow - 1);
  uint16_t* dst = slot.swa[ring * kSwaWindow + index];
  for (int d = threadIdx.x; d < kKvWidth; d += 256) dst[d] = Hy4BfBits(kv[row][d]);
}

}  // namespace mla_detail

inline void LaunchHy4MlaFlash(const Hy4DeviceAttention& a, int layer, const Hy4Pass& p) {
  const int heads = mla_detail::HeadCount(layer, p);
  // index_limit bounds the group count, not the last ID. All 512 groups
  // fit. Larger or unknown bounds require the actual sparse selection.
  if (p.exact_mode || (Sparse(layer) && (p.index_limit <= 0 || p.index_limit > kGroups || p.batch.rows > kIdxTokens))) {
    LaunchHy4MlaAbsorbed(a, layer, p);
  } else if (!Sparse(layer)) {
    mla_detail::RunFlash<false, Hy4KvTier::kBf16>(a, layer, heads, p);
  } else if (p.paging.tier == Hy4KvTier::kBf16) {
    mla_detail::RunFlash<true, Hy4KvTier::kBf16>(a, layer, heads, p);
  } else if (p.paging.tier == Hy4KvTier::kFp8Latent) {
    mla_detail::RunFlash<true, Hy4KvTier::kFp8Latent>(a, layer, heads, p);
  } else {
    mla_detail::RunFlash<true, Hy4KvTier::kQ8Latent>(a, layer, heads, p);
  }
}

inline void LaunchHy4CommitSwaRing(int ring, const Hy4Pass& p) {
  if (ring < 0 || ring >= kSwaLayers) throw std::invalid_argument("Hy4.1: invalid SWA ring");
  mla_detail::Hy4CommitSwaRingKernel<<<p.batch.rows, 256, 0, p.stream>>>(
      p.batch, mla_detail::RowsOf(p, p.workspace.layout.kv), ring);
  HIP_OK(hipGetLastError());
}

inline void LaunchHy4MlaOutput(const Hy4DeviceAttention& a, int layer, const Hy4Pass& p) {
  const auto& l = p.workspace.layout;
  if (a.output.in_dim != mla_detail::HeadCount(layer, p) * kVHead || a.output.logical_out != kHidden)
    throw std::invalid_argument("Hy4.1: invalid attention output width");
  mla_detail::Linear(a.output, mla_detail::RowsOf(p, l.attention), mla_detail::RowsOf(p, l.branch), p);
}

}  // namespace crucible::hy4flash
