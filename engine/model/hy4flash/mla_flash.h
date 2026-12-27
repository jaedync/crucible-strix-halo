// Expanded prefill. Reuse a slab of eight heads for at most 2048 keys.
// K and V are per head. The rotary key is shared and stays in the KV cache.
#pragma once

#include "mla_absorbed.h"

namespace crucible::hy4flash {
namespace mla_detail {

inline constexpr int kHeadSlab = 8, kQueryTile = 16, kKeyTile = 32;
static_assert(kHeadsSparse % kHeadSlab == 0 && kHeadsSwa % kHeadSlab == 0);

// Each sliding tile starts on a 16-key boundary after the first window.
// Store both operands in WMMA order. The unused absorbed matrix holds
// the tail in one slab. Only the initial window overlaps this slab.
struct alignas(32) SwaTile {
  uint16_t key[kQkHead / 16][16][16];
  uint16_t value[kVHead][16];
  uint16_t bad[kVHead / 16];
};
static_assert(sizeof(SwaTile) == (16 * (kQkHead + kVHead) + 16) * sizeof(uint16_t));

struct Slab {
  History history;
  Hy4DeviceSlot slot;
  uint16_t* expanded;
  int pitch, first_head, slot_row, chunk, rows, capacity;

  __device__ __forceinline__ SwaTile* Packed(int head, int key) const {
    return reinterpret_cast<SwaTile*>(expanded) + (head * capacity + key) / 16;
  }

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

// A wave owns 16 columns. Exchange the even and odd keys once here,
// instead of transposing the same value for every query tile.
__device__ __forceinline__ void StoreSwaValue(SwaTile& tile, int d, Acc values, int live) {
  const int lane = threadIdx.x & 31, parity = lane / 16;
  Pack8 v;
  unsigned bad = 0;
#pragma unroll
  for (int z = 0; z < 8; ++z) {
    const int key = 2 * z + parity;
    const uint16_t x = key < live ? Hy4BfBits(values[z]) : 0;
    const bool finite = (x & 0x7f80u) != 0x7f80u;
    bad |= unsigned(!finite) << key;
    v[z] = x;
  }
  // Match the row-major load: a nonfinite channel zeros its whole pack
  // before WMMA, even when only a future query can see the key.
#pragma unroll
  for (int offset = 1; offset < 8; offset *= 2) bad |= __shfl_xor(bad, offset);
#pragma unroll
  for (int z = 0; z < 8; ++z) if ((bad >> (2 * z + parity)) & 1u) v[z] = 0;
  Pack8 pairs;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const unsigned x = v[i], y = v[i + 4];
    const unsigned even = __shfl_xor(y, 16), odd = __shfl_xor(x, 16);
    pairs[2 * i] = parity ? even : x;
    pairs[2 * i + 1] = parity ? y : odd;
  }
  *reinterpret_cast<Pack8*>(tile.value[d] + parity * 8) = pairs;
#pragma unroll
  for (int offset = 8; offset < 32; offset *= 2) bad |= __shfl_xor(bad, offset);
  if (!lane) tile.bad[d / 16] = bad;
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

// The initial window finishes before the packed tail. Reuse its expansion
// buffer for the staged keys and one slab of split KV-B weights.
inline constexpr int kPreparedRows = 128, kDepthTiles = kKvLora / 16;
inline constexpr int kKvPitch = (Hy4SwaTailKeys(kMaxPrefillRows) + kPreparedRows - 1) / kPreparedRows * kPreparedRows;
inline constexpr int kWeightFragments = kHeadSlab * kExpandWidth * kKvLora / 16;
constexpr size_t kPreparedBytes = kKvPitch * kKvWidth * sizeof(uint16_t) + kWeightFragments * sizeof(ExpandWeight);
static_assert(kPreparedBytes <= kHeadSlab * kIdxTokens * kExpandWidth * sizeof(uint16_t));

__global__ void __launch_bounds__(128) Hy4SwaPrepareKernel(MatrixRows kv, int rows, uint16_t* dst) {
  const int key = blockIdx.x;
  for (int d = threadIdx.x * 4; d < kKvWidth; d += 128 * 4) {
    uint16_t v[4]{};
#pragma unroll
    for (int i = 0; i < 4; ++i) if (key < rows) v[i] = Hy4BfBits(kv[key][d + i]);
    __builtin_memcpy(dst + (d / 16 * kKvPitch + key) * 16 + d % 16, v, sizeof(v));
  }
}

__global__ void __launch_bounds__(128) Hy4SwaWeightsKernel(Hy4DeviceVector w, int head, ExpandWeight* dst) {
  const int i = blockIdx.x * 128 + threadIdx.x, col = i / kDepthTiles, depth = i % kDepthTiles;
  dst[(col / 16 * kDepthTiles + depth) * 16 + col % 16] = ExpandParts(w, head * kExpandWidth * kKvLora + i * 16);
}

__global__ void __launch_bounds__(128) Hy4SwaPreparedKernel(
    Slab slab, const uint16_t* x, const ExpandWeight* weights, int live, bool residual) {
  constexpr int height = kPreparedRows;
  const int key0 = blockIdx.x * height, head = blockIdx.z;
  const int tid = threadIdx.x, lane = tid & 15, parity = (tid >> 4) & 1;
  const int col = blockIdx.y * kExpandCols + (tid >> 5) * 16 + lane;
  if (!blockIdx.y && key0 + tid < slab.capacity) {
    const int key = key0 + tid;
#pragma unroll
    for (int d = 0; d < kRope; d += 16) {
      const auto* src = x + ((kKvLora + d) / 16 * kKvPitch + key) * 16;
      __builtin_memcpy(slab.Packed(head, key)->key[(kNope + d) / 16][tid % 16], src, 32);
    }
  }
  const auto* b = weights + ((head * kExpandWidth + col) / 16 * kDepthTiles) * 16 + lane;
  Acc acc[height / 16] = {};
#pragma clang loop unroll_count(2)
  for (int i = 0; i < kKvLora / 16; ++i) {
    const auto weight = b[i * 16];
#pragma unroll
    for (int j = 0; j < height / 16; ++j) {
      const Frag a = Load16(x + (i * kKvPitch + key0 + j * 16 + lane) * 16);
      if (residual) acc[j] = Mma(a, weight.lo, acc[j]);
      acc[j] = Mma(a, weight.hi, acc[j]);
    }
  }
#pragma unroll
  for (int j = 0; j < height / 16; ++j) {
    if (key0 + j * 16 >= slab.capacity) break;
    auto& tile = *slab.Packed(head, key0 + j * 16);
    if (col >= kNope) StoreSwaValue(tile, col - kNope, acc[j], live - key0 - j * 16);
    else {
#pragma unroll
      for (int z = 0; z < 8; ++z) tile.key[col / 16][2 * z + parity][lane] = Hy4BfBits(acc[j][z]);
    }
  }
}

inline void ExpandSwaTail(const Hy4Pass& p, Hy4DeviceVector w, Slab slab) {
  const int blocks = (slab.capacity + kPreparedRows - 1) / kPreparedRows;
  auto* x = Hy4Ptr<uint16_t>(p, p.workspace.layout.expanded);
  auto* weights = reinterpret_cast<ExpandWeight*>(x + kKvPitch * kKvWidth);
  // The first tail query has exactly 511 predecessors. They start at
  // staged row one, even if this pass started midway through a ring.
  const int live = slab.rows + kSwaWindow - 1;
  if (!slab.first_head) {
    auto src = slab.history.kv;
    src.data += (slab.slot_row + 1) * src.stride;
    Hy4SwaPrepareKernel<<<blocks * kPreparedRows, 128, 0, p.stream>>>(src, live, x);
    HIP_OK(hipGetLastError());
  }
  Hy4SwaWeightsKernel<<<kWeightFragments / 128, 128, 0, p.stream>>>(w, slab.first_head, weights);
  HIP_OK(hipGetLastError());
  const dim3 grid(blocks, kExpandWidth / kExpandCols, kHeadSlab);
  Hy4SwaPreparedKernel<<<grid, 128, 0, p.stream>>>(slab, x, weights, live, !w.bf16);
  HIP_OK(hipGetLastError());
}

template <bool Packed>
struct alignas(16) FlashShared {
  uint16_t q[kQueryTile][kQkHead + 8];
  uint16_t kv[Packed ? 1 : kKeyTile][kQkHead + 8];  // K first, then V after the score barrier
  Tile<kKeyTile, 2> tile;
  float alpha[kQueryTile];
  unsigned nonfinite;
};
static_assert(sizeof(FlashShared<false>) <= 30720 && kQkHead == kVHead);

template <bool Packed>
__device__ __forceinline__ void LoadQueries(FlashShared<Packed>& sm, MatrixRows q, int first, int n, int head) {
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
__device__ __forceinline__ void LoadExpanded(FlashShared<false>& sm, const Slab& slab, const SlabRange& range,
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

template <bool Packed>
__device__ __forceinline__ void ScoreFlash(FlashShared<Packed>& sm, const SwaTile* tiles) {
  const int wave = threadIdx.x >> 5, lane = threadIdx.x & 15, parity = (threadIdx.x >> 4) & 1;
  const int key = (wave & 1) * 16 + lane, part = wave >> 1;
  Acc score = {};
#pragma clang loop unroll_count(2)
  for (int d = part * 128; d < part * 128 + 128; d += 16) {
    const auto* k = Packed ? tiles[key / 16].key[d / 16][lane] : sm.kv[key] + d;
    score = Mma(Load16(sm.q[lane] + d), Load16(k), score);
  }
#pragma unroll
  for (int z = 0; z < 8; ++z) sm.tile.score[part][2 * z + parity][key] = score[z];
}

__device__ __forceinline__ void SwaValue(Acc (&acc)[4], const FlashShared<true>& sm, const SwaTile* tiles, int live) {
  const int lane = threadIdx.x & 15, parity = (threadIdx.x >> 4) & 1;
#pragma unroll
  for (int z = 0; z < 8; ++z) {
    const float old = sm.alpha[2 * z + parity];
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[i][z] *= old;
  }
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    const auto hi = Load16(sm.tile.prob.hi[lane] + 16 * k), lo = Load16(sm.tile.prob.lo[lane] + 16 * k);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      // WMMA can round differently even for zero probabilities if the
      // masked V fragment contains larger exponents. Reproduce the zero
      // padding of LoadExpanded at the end of each query tile.
      Frag v = {};
      if (k * 16 < live) {
        v = Load16(tiles[k].value[ValueColumn(i)]);
        if (live < (k + 1) * 16) {
#pragma unroll
          for (int j = 0; j < 16; ++j) if (k * 16 + j >= live) v[j] = 0;
        }
      }
      acc[i] = Mma(hi, v, Mma(lo, v, acc[i]));
    }
  }
}

template <bool IsSparse, Hy4KvTier Tier, bool Packed = false>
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
  __shared__ FlashShared<Packed> sm;
  LoadQueries(sm, q, first_row, n, h);
  if constexpr (Packed) GemmGroupSync();
  Acc acc[4] = {};
  // This kernel has no splits. Initialize the denominator with one zero-value sink.
  float peak = Read(sinks, h), denom = 1.f;
  for (int pos0 = start; pos0 < end; pos0 += kKeyTile) {
    const SwaTile* tiles = Packed ? slab.Packed(head, pos0 - range.first_key) : nullptr;
    if constexpr (Packed) {
      if (tid < 32) {
        unsigned bad = unsigned(tiles[tid / 16].bad[tid % 16]) << (tid & 16);
#pragma unroll
        for (int offset = 1; offset < 32; offset *= 2) bad |= __shfl_xor(bad, offset);
        if (!tid) sm.nonfinite = bad;
      }
    } else {
      LoadExpanded<Tier, false>(sm, slab, range, head, pos0, end);
      GemmGroupSync();
      if (!tid) sm.nonfinite = 0;
    }
    ScoreFlash(sm, tiles);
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
    if constexpr (!Packed) LoadExpanded<Tier, true>(sm, slab, range, head, pos0, end);
    GemmGroupSync();
    if (sm.nonfinite) {
      const int offset = first_pos + row - pos0;
      const int left = IsSparse ? 0 : max(0, offset - kSwaWindow + 1);
      if (offset >= 0 && left < 32 && (sm.nonfinite & (~0u << left) & (~0u >> max(0, 31 - offset))))
        denom = NAN;
    }
    if constexpr (Packed) SwaValue(acc, sm, tiles, end - pos0);
    else ValueTile(acc, sm.tile, sm.kv, sm.alpha);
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
    // The initial window can start at any device position. After 512
    // queries all full windows advance by exactly 16 keys per query tile.
    const int tail = IsSparse ? 0 : Hy4SwaTailKeys(count);
    const bool wide = tail && size_t(tail / 16) * kHeadSlab * sizeof(SwaTile) <= l.absorbed.bytes;
    for (int chunk = 0; chunk < count;) {
      const bool packed = wide && chunk != 0;
      const int n = wide ? (packed ? count - chunk : kSwaWindow) : std::min(chunk_limit, count - chunk);
      const int keys = IsSparse ? std::min(kIdxTokens, p.index_limit * kIdxGroup) : packed ? tail : n + kSwaWindow - 1;
      const dim3 expand((keys + kExpandRows - 1) / kExpandRows, kExpandWidth / kExpandCols, kHeadSlab);
      const dim3 flash((n + kQueryTile - 1) / kQueryTile, kHeadSlab);
      for (int h = 0; h < heads; h += kHeadSlab) {
        const Slab slab{HistoryFor(p, layer), p.batch.slot[s], Hy4Ptr<uint16_t>(p, packed ? l.absorbed : l.expanded),
                        pitch, h, p.batch.row_off[s], chunk, n, keys};
        if constexpr (!IsSparse) {
          if (packed) {
            ExpandSwaTail(p, w, slab);
            Hy4MlaExpandedFlashWmmaKernel<false, Tier, true><<<flash, 128, 0, p.stream>>>(
                slab, a.sinks, RowsOf(p, l.query), RowsOf(p, l.gate), RowsOf(p, l.attention));
            HIP_OK(hipGetLastError());
            continue;
          }
        }
        Hy4MlaExpandWmmaKernel<Tier><<<expand, 128, 0, p.stream>>>(w, slab);
        HIP_OK(hipGetLastError());
        Hy4MlaExpandedFlashWmmaKernel<IsSparse, Tier><<<flash, 128, 0, p.stream>>>(
            slab, a.sinks, RowsOf(p, l.query), RowsOf(p, l.gate), RowsOf(p, l.attention));
        HIP_OK(hipGetLastError());
      }
      chunk += n;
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
