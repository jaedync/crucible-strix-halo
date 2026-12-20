// Exact storage addresses and allocation ownership, independent of HIP execution.
#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <span>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include "../model/flashnext/geometry.h"

namespace crucible {
constexpr int kQsaRawSlots = 16, kQsaRawDim = 128, kQsaRawDecodeRows = kMaxRows;
// Preparation must retain the incomplete four-token pool and every verify row.
static_assert(kQsaRawSlots >= kMaxRows + 3, "increase the raw ring before increasing verification rows");
#ifdef __HIPCC__
#define CACHE_STORAGE_HD __host__ __device__
#else
#define CACHE_STORAGE_HD
#endif
CACHE_STORAGE_HD constexpr size_t QsaRawOffset(int slots, int position, int dimension) {
  return size_t(slots ? position % slots : position) * kQsaRawDim + dimension;
}
template <int IdxDim>
CACHE_STORAGE_HD constexpr size_t QsaRawOffsetDim(int slots, int position, int dimension) {
  return size_t(slots ? position % slots : position) * size_t(IdxDim) + dimension;
}
CACHE_STORAGE_HD constexpr bool QsaRawUsesChunk(int slots, int rows) {
  return slots != 0 && rows > kQsaRawDecodeRows;
}
CACHE_STORAGE_HD constexpr bool QsaRawFromChunk(int slots, int rows, int pos0, int position) {
  return QsaRawUsesChunk(slots, rows) && position >= pos0;
}

// The QSA indexer pool (ik_pool): the pooled, normed, roped key of each closed 4-token block, 128 dims, in tiles of
// 32 blocks (128 positions, 4096 elements). Score kernels read it every step at long context, so its element size
// sets their DRAM traffic.
//   FP32 (default): [ceil(ctx/128)][128 dims][32 blocks] floats.
//   BF16 (build with -DCRUCIBLE_QSA_POOL_BF16=1): [ceil(ctx/128)][64 dim pairs][32 blocks][2] halves, round to
//     nearest even. One 32-bit word holds dims d (low half) and d + 1 (high half) of one block, so a wave of 32 blocks
//     reads one 128-byte row of words per dim pair. Scores stay FP32 (q . k, ReLU, head sum), as in upstream
//     transformers (modeling_qwen4_exp.py: BF16 block keys, .float() matmul).
#ifndef CRUCIBLE_QSA_POOL_BF16
#define CRUCIBLE_QSA_POOL_BF16 0
#endif
static_assert(CRUCIBLE_QSA_POOL_BF16 == 0 || CRUCIBLE_QSA_POOL_BF16 == 1, "CRUCIBLE_QSA_POOL_BF16 must be 0 or 1");
inline constexpr bool kQsaPoolBf16 = CRUCIBLE_QSA_POOL_BF16 == 1;
// One BF16 pool element. A struct, not uint16_t, so code that stores a float into the pool does not compile.
struct QsaPoolBf16 { uint16_t bits; };
using QsaPoolElem = std::conditional_t<kQsaPoolBf16, QsaPoolBf16, float>;
inline constexpr size_t kQsaPoolTileElems = 4096;
inline constexpr size_t kQsaPoolTileBytes = kQsaPoolTileElems * sizeof(QsaPoolElem);
// Dims in one 32-bit word: the unit of a score kernel load.
template <bool Bf16> inline constexpr int kQsaPoolDimsPerWordOf = Bf16 ? 2 : 1;
inline constexpr int kQsaPoolDimsPerWord = kQsaPoolDimsPerWordOf<kQsaPoolBf16>;
// Element offset of dim d of block b (FP32: the expression of every earlier release).
template <bool Bf16> CACHE_STORAGE_HD constexpr size_t QsaPoolOffsetOf(int b, int d) {
  if constexpr (Bf16) return (size_t)(b/32)*4096 + (size_t)(d/2)*64 + (b%32)*2 + d%2;
  else return (size_t)(b/32)*4096 + d*32 + b%32;
}
// 32-bit word offset of the word that holds dim d of block b; d is a multiple of kQsaPoolDimsPerWordOf<Bf16>.
template <bool Bf16> CACHE_STORAGE_HD constexpr size_t QsaPoolWordOffsetOf(int b, int d) {
  if constexpr (Bf16) return (size_t)(b/32)*2048 + (d/2)*32 + b%32;
  else return QsaPoolOffsetOf<false>(b, d);
}
CACHE_STORAGE_HD constexpr size_t QsaPoolOffset(int b, int d) { return QsaPoolOffsetOf<kQsaPoolBf16>(b, d); }
CACHE_STORAGE_HD constexpr size_t QsaPoolWordOffset(int b, int d) { return QsaPoolWordOffsetOf<kQsaPoolBf16>(b, d); }
// Elements (both layouts) and bytes of the pool of ctx positions.
constexpr size_t QsaPoolElems(int ctx) { return (size_t)((ctx+127)/128)*4096; }
template <bool Bf16> constexpr size_t QsaPoolBytesOf(int ctx) { return QsaPoolElems(ctx) * (Bf16 ? 2 : 4); }
constexpr size_t QsaPoolTileBytes(bool bf16) { return kQsaPoolTileElems * (bf16 ? size_t(2) : size_t(4)); }
constexpr size_t QsaPoolBytes(int ctx, bool bf16 = kQsaPoolBf16) {
  return QsaPoolElems(ctx) * (bf16 ? size_t(2) : size_t(4));
}
inline void* QsaPoolTilePtr(void* pool, size_t tile_idx, bool bf16) {
  return static_cast<uint8_t*>(pool) + tile_idx * QsaPoolTileBytes(bf16);
}
inline const void* QsaPoolTilePtr(const void* pool, size_t tile_idx, bool bf16) {
  return static_cast<const uint8_t*>(pool) + tile_idx * QsaPoolTileBytes(bf16);
}
inline void* QsaPoolElemPtr(void* pool, int b, int d, bool bf16) {
  const size_t off = bf16 ? QsaPoolOffsetOf<true>(b, d) * size_t(2) : QsaPoolOffsetOf<false>(b, d) * size_t(4);
  return static_cast<uint8_t*>(pool) + off;
}
static_assert(QsaPoolBytes(128) == QsaPoolBytesOf<kQsaPoolBf16>(128) && kQsaPoolTileBytes == QsaPoolBytes(128));
// Parameterized QSA indexer pool offsets for arbitrary IdxDim (e.g. 128 or 256 for Qwen4-27B dense).
// Reduces identically to QsaPoolOffsetOf / QsaPoolWordOffsetOf at IdxDim == 128.
template <bool Bf16, int IdxDim>
CACHE_STORAGE_HD constexpr size_t QsaPoolOffsetDimOf(int b, int d) {
  static_assert(IdxDim > 0 && IdxDim % 2 == 0);
  if constexpr (Bf16) return size_t(b / 32) * (size_t(32) * IdxDim) + size_t(d / 2) * 64 + (b % 32) * 2 + (d % 2);
  else return size_t(b / 32) * (size_t(32) * IdxDim) + size_t(d) * 32 + (b % 32);
}
template <bool Bf16, int IdxDim>
CACHE_STORAGE_HD constexpr size_t QsaPoolWordOffsetDimOf(int b, int d) {
  static_assert(IdxDim > 0 && IdxDim % 2 == 0);
  if constexpr (Bf16) return size_t(b / 32) * (size_t(16) * IdxDim) + size_t(d / 2) * 32 + (b % 32);
  else return QsaPoolOffsetDimOf<false, IdxDim>(b, d);
}
template <int IdxDim>
CACHE_STORAGE_HD constexpr size_t QsaPoolOffsetDim(int b, int d) {
  return QsaPoolOffsetDimOf<kQsaPoolBf16, IdxDim>(b, d);
}
template <int IdxDim>
CACHE_STORAGE_HD constexpr size_t QsaPoolWordOffsetDim(int b, int d) {
  return QsaPoolWordOffsetDimOf<kQsaPoolBf16, IdxDim>(b, d);
}
template <int IdxDim>
CACHE_STORAGE_HD constexpr size_t QsaPoolElemsDim(int ctx) {
  return ctx <= 0 ? size_t(0) : ((size_t(ctx) + 127u) / 128u) * (size_t(32) * IdxDim);
}
static_assert(QsaPoolOffsetDimOf<false, 128>(37, 91) == QsaPoolOffsetOf<false>(37, 91));
static_assert(QsaPoolOffsetDimOf<true, 128>(37, 91) == QsaPoolOffsetOf<true>(37, 91));
static_assert(QsaPoolWordOffsetDimOf<false, 128>(37, 90) == QsaPoolWordOffsetOf<false>(37, 90));
static_assert(QsaPoolWordOffsetDimOf<true, 128>(37, 90) == QsaPoolWordOffsetOf<true>(37, 90));
static_assert(QsaPoolElemsDim<128>(256) == QsaPoolElems(256));
#undef CACHE_STORAGE_HD

inline bool CompactStateFlag(const char* value) {
  if (!value || std::string_view(value) == "1") return true;
  if (std::string_view(value) == "0") return false;
  throw std::invalid_argument("CRUCIBLE_COMPACT_STATE must be 0 or 1");
}
// Compact storage is default on (saves 1.25 GiB/slot on Qwen4-35B-A3B at 256K); CRUCIBLE_COMPACT_STATE=0 opts out.
inline bool EngineCompactState(const char* value) {
  return CompactStateFlag(value);
}
// Runtime policy for CRUCIBLE_QSA_POOL_BF16:
//   - CRUCIBLE_EXACT=1 forces FP32 (false) unconditionally (after validating value).
//   - "0" forces FP32; "1" forces BF16.
//   - unset, "", or "auto" enables BF16 on EXL3 checkpoints (!native_fp8_bf16) and keeps FP32 on FP8
//     checkpoints (preserving FP8's BF16-gold KL gate while capturing EXL3's -0.01048 dKL and 1M decode gain).
//   - Any other value throws std::invalid_argument.
inline bool ResolveQsaPoolBf16(const char* value, bool exact_mode, bool native_fp8_bf16) {
  const std::string_view v = value ? std::string_view(value) : std::string_view{};
  const bool is_auto = v.empty() || v == "auto";
  if (!is_auto && v != "0" && v != "1") {
    throw std::invalid_argument("CRUCIBLE_QSA_POOL_BF16 must be 0, 1, or auto");
  }
  if (exact_mode) return false;
  if (v == "0") return false;
  if (v == "1") return true;
  return !native_fp8_bf16;
}

// Runtime policy for CRUCIBLE_QSA_KV_QUANT:
//   - kvl = 0 (fp16, default): [ctx][kKvHeads][kHeadDim] FP16 (512 B/head, 1024 B/pos per K or V side; 2048 total).
//   - kvl = 1 (q8): inline Q8_0-g32 symmetric int8 + 8 FP16 scales per head (272 B/head, 544 B/pos per side; 1088 total).
//   - kvl = 5 (q8-q4_1): hybrid Q8_0-g32 K (272 B/head, 544 B/pos) + affine Q4_1-g32 V (160 B/head, 320 B/pos; 864 total).
//   - Reserved distinct IDs: 2 (q4_0/q4_0), 3 (q4_1/q4_1), 4 (q8/q4_0).
//   - CRUCIBLE_EXACT=1 forces fp16 (0) unconditionally after validating the value.
inline constexpr int kQsaKvLayoutFp16 = 0;
inline constexpr int kQsaKvLayoutQ8 = 1;
inline constexpr int kQsaKvLayoutQ4_0 = 2;
inline constexpr int kQsaKvLayoutQ4_1 = 3;
inline constexpr int kQsaKvLayoutQ8Q4_0 = 4;
inline constexpr int kQsaKvLayoutQ8Q4_1 = 5;

inline constexpr int kQsaQ8GroupSize = 32;
inline constexpr int kQsaQ8GroupsPerHead = kHeadDim / kQsaQ8GroupSize;
inline constexpr size_t kQsaQ8HeadBytes = size_t(kHeadDim) + size_t(kQsaQ8GroupsPerHead) * sizeof(uint16_t);
inline constexpr size_t kQsaQ8PosBytes = size_t(kKvHeads) * kQsaQ8HeadBytes;
static_assert(kHeadDim % kQsaQ8GroupSize == 0);
static_assert(kQsaQ8HeadBytes == 272 && kQsaQ8HeadBytes % 16 == 0);
static_assert(kQsaQ8PosBytes == 544 && kQsaQ8PosBytes % 16 == 0);

// Inline affine Q4_1-g32 head layout (160 B/head, 16-byte aligned):
//   [0..127]  : 128 packed bytes (even channel j in bits 0..3, odd j+1 in bits 4..7)
//   [128..143]: 8 FP16 scales d = half((max - min) / 15)
//   [144..159]: 8 FP16 minima m = half(min)
inline constexpr int kQsaQ4GroupSize = 32;
inline constexpr int kQsaQ4GroupsPerHead = kHeadDim / kQsaQ4GroupSize;
inline constexpr size_t kQsaQ4PayloadBytes = size_t(kHeadDim) / 2;
inline constexpr size_t kQsaQ4_1ScaleOffset = kQsaQ4PayloadBytes;
inline constexpr size_t kQsaQ4_1MinOffset = kQsaQ4PayloadBytes + size_t(kQsaQ4GroupsPerHead) * sizeof(uint16_t);
inline constexpr size_t kQsaQ4_1HeadBytes = kQsaQ4_1MinOffset + size_t(kQsaQ4GroupsPerHead) * sizeof(uint16_t);
inline constexpr size_t kQsaQ4_1PosBytes = size_t(kKvHeads) * kQsaQ4_1HeadBytes;
static_assert(kHeadDim % kQsaQ4GroupSize == 0);
static_assert(kQsaQ4PayloadBytes == 128 && kQsaQ4_1ScaleOffset == 128 && kQsaQ4_1MinOffset == 144);
static_assert(kQsaQ4_1HeadBytes == 160 && kQsaQ4_1HeadBytes % 16 == 0);
static_assert(kQsaQ4_1PosBytes == 320 && kQsaQ4_1PosBytes % 16 == 0);

struct QsaKvLayoutDesc {
  int id;
  size_t k_head_bytes;
  size_t v_head_bytes;
  size_t k_pos_bytes;
  size_t v_pos_bytes;
  constexpr size_t TotalPosBytes() const noexcept { return k_pos_bytes + v_pos_bytes; }
};

inline constexpr bool KvqLayoutSupported(int kvl) noexcept {
  return kvl == kQsaKvLayoutFp16 || kvl == kQsaKvLayoutQ8 || kvl == kQsaKvLayoutQ8Q4_1;
}

inline QsaKvLayoutDesc KvqLayoutDesc(int kvl) {
  constexpr size_t kFp16Head = size_t(kHeadDim) * sizeof(uint16_t);
  constexpr size_t kFp16Pos = size_t(kKvHeads) * kFp16Head;
  if (kvl == kQsaKvLayoutFp16) return {kQsaKvLayoutFp16, kFp16Head, kFp16Head, kFp16Pos, kFp16Pos};
  if (kvl == kQsaKvLayoutQ8) return {kQsaKvLayoutQ8, kQsaQ8HeadBytes, kQsaQ8HeadBytes, kQsaQ8PosBytes, kQsaQ8PosBytes};
  if (kvl == kQsaKvLayoutQ8Q4_1) {
    return {kQsaKvLayoutQ8Q4_1, kQsaQ8HeadBytes, kQsaQ4_1HeadBytes, kQsaQ8PosBytes, kQsaQ4_1PosBytes};
  }
  throw std::invalid_argument("unknown KV layout");
}

inline int ResolveQsaKvQuant(const char* value, bool exact_mode) {
  const std::string_view v = value ? std::string_view(value) : std::string_view{};
  if (!v.empty() && v != "fp16" && v != "q8" && v != "q8-q4_1") {
    throw std::invalid_argument("CRUCIBLE_QSA_KV_QUANT must be fp16, q8, or q8-q4_1");
  }
  if (exact_mode) return kQsaKvLayoutFp16;
  if (v == "q8") return kQsaKvLayoutQ8;
  if (v == "q8-q4_1") return kQsaKvLayoutQ8Q4_1;
  return kQsaKvLayoutFp16;
}

inline size_t KvqKPositionBytes(int kvl) { return KvqLayoutDesc(kvl).k_pos_bytes; }
inline size_t KvqVPositionBytes(int kvl) { return KvqLayoutDesc(kvl).v_pos_bytes; }
inline size_t KvqTotalPositionBytes(int kvl) { return KvqLayoutDesc(kvl).TotalPosBytes(); }

// Exact unified paged KV payload bytes per 64-token page for Qwen4 trunk QSA layers.
// Each 64-token page holds 64 K positions, 64 V positions, and 16 closed 4-token ik_pool blocks.
#ifndef QSA_SEG_CONSTANTS_DEFINED
#define QSA_SEG_CONSTANTS_DEFINED
inline constexpr uint32_t kQsaSegShift = 8;
inline constexpr uint32_t kQsaPagesPerSegment = 1u << kQsaSegShift;  // 256
inline constexpr uint32_t kQsaSegMask = kQsaPagesPerSegment - 1;     // 255
inline constexpr uint32_t kQsaMaxSegments = 256;
inline constexpr uint32_t kQsaOverflowSegId = kQsaMaxSegments;       // 256
inline constexpr uint32_t kQsaSegTableSlots = kQsaMaxSegments + 1;   // 257
#endif

// A flat view is valid only within one allocation. Consecutive encoded IDs
// across a segment boundary do not imply consecutive K or V addresses.
inline bool QsaFlatPrefix(std::span<const int32_t> ids, int end) {
  if (end <= 0) return false;
  const size_t pages = (size_t(end) + 63) / 64;
  if (pages > ids.size()) return false;
  const auto first = static_cast<uint32_t>(ids.front());
  if ((first >> kQsaSegShift) >= kQsaMaxSegments || (first & kQsaSegMask) + pages > kQsaPagesPerSegment)
    return false;
  for (size_t i = 1; i < pages; ++i)
    if (static_cast<uint32_t>(ids[i]) != first + i) return false;
  return true;
}

struct QsaPagedLayerSegs {
  uint8_t* k[kQsaSegTableSlots];
  uint8_t* v[kQsaSegTableSlots];
  uint8_t* pool[kQsaSegTableSlots];
};

inline uint64_t QsaPagedKPageBytes(int kvl) { return uint64_t(64) * uint64_t(KvqKPositionBytes(kvl)); }
inline uint64_t QsaPagedVPageBytes(int kvl) { return uint64_t(64) * uint64_t(KvqVPositionBytes(kvl)); }
inline constexpr uint64_t QsaPagedPoolPageBytes(bool pool_bf16, int idx_dim = kIdxDim) noexcept {
  return uint64_t(16) * uint64_t(idx_dim) * (pool_bf16 ? 2ULL : 4ULL);
}
inline uint64_t QsaPagedLayerPageBytes(int kvl, bool pool_bf16, int idx_dim = kIdxDim) {
  return QsaPagedKPageBytes(kvl) + QsaPagedVPageBytes(kvl) + QsaPagedPoolPageBytes(pool_bf16, idx_dim);
}
inline uint64_t QsaPagedPagePayloadBytes(int qsa_trunk_layers, int kvl, bool pool_bf16, int idx_dim = kIdxDim) {
  return uint64_t(qsa_trunk_layers) * QsaPagedLayerPageBytes(kvl, pool_bf16, idx_dim);
}

// Legacy symmetric single-side byte helper; rejects asymmetric layouts so callers must split K and V strides.
inline size_t KvqPositionBytes(int kvl) {
  const auto d = KvqLayoutDesc(kvl);
  if (d.k_pos_bytes != d.v_pos_bytes) {
    throw std::invalid_argument("asymmetric KV layout requires KvqKPositionBytes / KvqVPositionBytes");
  }
  return d.k_pos_bytes;
}

inline std::array<size_t, 4> QsaCacheBytes(int context, bool bounded, bool pool_bf16 = kQsaPoolBf16,
                                           int kv_layout = kQsaKvLayoutFp16) {
  // 1,048,576 = kRopeMaxPositions (engine/runtime/rope_mode.h): the RoPE mode sets the real cap (CheckRopeContext).
  if (context < 1 || context > 1048576) throw std::invalid_argument("QSA cache context is out of range");
  const auto desc = KvqLayoutDesc(kv_layout);
  return {size_t(context) * desc.k_pos_bytes, size_t(context) * desc.v_pos_bytes,
          size_t(bounded ? kQsaRawSlots : context) * kQsaRawDim * sizeof(float),
          QsaPoolBytes(context, pool_bf16)};
}
inline bool CacheAllocationFits(size_t free, size_t needed, size_t reserve) {
  return free > reserve && needed <= free - reserve;
}
// mtp_rows: the positions of the MTP cache.
inline size_t QsaSequenceCacheBytes(int context, bool compact, bool mtp, int mtp_rows, int extra_qsa = 0,
                                    bool pool_bf16 = kQsaPoolBf16, int kv_layout = kQsaKvLayoutFp16) {
  if (mtp_rows < 1 || mtp_rows > context) throw std::invalid_argument("MTP cache rows are out of range");
  const auto bytes = QsaCacheBytes(context, compact, pool_bf16, kv_layout);
  const auto own = QsaCacheBytes(mtp_rows, compact, pool_bf16, kv_layout);
  return (size_t(kLayers / kQsaPeriod) + size_t(extra_qsa > 0 ? extra_qsa : 0)) *
             (bytes[0] + bytes[1] + bytes[2] + bytes[3]) +
         (compact && !mtp ? 0 : own[0] + own[1] + own[2] + own[3]);
}
inline size_t QsaSequenceCacheBytes(int context, bool compact, bool mtp) {
  return QsaSequenceCacheBytes(context, compact, mtp, context, 0, kQsaPoolBf16, kQsaKvLayoutFp16);
}
// Serve admission charges the lazy MTP cache. A speculative request promotes it later;
// a promotion that fails after admission would make that request depend on server load.
inline size_t ServeQsaCacheBytes(int context, bool compact, int mtp_rows, int extra_qsa = 0,
                                 bool pool_bf16 = kQsaPoolBf16, int kv_layout = kQsaKvLayoutFp16) {
  return QsaSequenceCacheBytes(context, compact, true, mtp_rows, extra_qsa, pool_bf16, kv_layout);
}
inline size_t ServeQsaCacheBytes(int context, bool compact) {
  return ServeQsaCacheBytes(context, compact, context, 0, kQsaPoolBf16, kQsaKvLayoutFp16);
}
// Full storage always holds its MTP cache; a compact slot may not have one yet.
inline size_t MissingMtpCacheBytes(int mtp_rows, bool compact, bool has_mtp, bool pool_bf16 = kQsaPoolBf16,
                                   int kv_layout = kQsaKvLayoutFp16) {
  if (!compact || has_mtp) return 0;
  const auto bytes = QsaCacheBytes(mtp_rows, true, pool_bf16, kv_layout);
  return bytes[0] + bytes[1] + bytes[2] + bytes[3];
}
inline size_t QsaRawSnapshotBytes(int slots, size_t length) {
  return length ? size_t(slots ? slots : length) * kQsaRawDim * sizeof(float) : 0;
}
// One span of a QSA layer in a conversation snapshot: `bytes` in all; each `unit_rows` positions take `unit_bytes`, in
// position order (0: the span does not grow by position, as the compact raw ring).
struct QsaSnapshotSpan { size_t bytes, unit_rows, unit_bytes; };
// The four spans of one QSA layer with `rows` positions, in Save order: K, V, raw keys, pool. ConversationStateIO::Spans
// and the block plan of the NVMe tier (state_blocks.h) both use it, so they cannot disagree.
inline std::array<QsaSnapshotSpan, 4> QsaSnapshotSpans(int kvl, int raw_slots, size_t rows,
                                                       bool pool_bf16 = kQsaPoolBf16) {
  const auto desc = KvqLayoutDesc(kvl);
  const size_t pool = QsaPoolTileBytes(pool_bf16);
  const size_t raw_unit = raw_slots ? 0 : kQsaRawDim * sizeof(float);
  return {{{rows * desc.k_pos_bytes, 1, desc.k_pos_bytes},
           {rows * desc.v_pos_bytes, 1, desc.v_pos_bytes},
           {QsaRawSnapshotBytes(raw_slots, rows), raw_slots ? size_t(0) : size_t(1), raw_unit},
           {(rows + 127) / 128 * pool, 128, pool}}};
}

template<class Caches, class Clear>
bool ResetQsaCache(const Caches& caches, int layer, int context, Clear clear, bool pool_bf16 = kQsaPoolBf16,
                   int kv_layout = -1) {
  const auto found = caches.find(layer);
  if (found == caches.end()) return false;
  const auto& cache = found->second;
  if (cache.raw_slots != 0 && cache.raw_slots != kQsaRawSlots)
    throw std::invalid_argument("unsupported raw cache layout");
  const int eff_kvl = [&]() -> int {
    if (kv_layout >= 0) return kv_layout;
    if constexpr (requires { cache.kv_layout; }) return cache.kv_layout;
    return kQsaKvLayoutFp16;
  }();
  const auto bytes = QsaCacheBytes(context, cache.raw_slots != 0, pool_bf16, eff_kvl);
  const std::array<void*, 4> pointers{cache.k, cache.v, cache.ik_raw, cache.ik_pool};
  for (size_t i = 0; i < pointers.size(); ++i) clear(pointers[i], bytes[i]);
  return true;
}

class CacheBufferTransaction {
 public:
  CacheBufferTransaction(const std::array<size_t, 4>& bytes,
      const std::function<void*(size_t)>& allocate, std::function<void(void*)> release)
      : release_(std::move(release)) {
    try {
      for (size_t i = 0; i < pointers_.size(); ++i) {
        pointers_[i] = allocate(bytes[i]);
        if (!pointers_[i]) throw std::runtime_error("QSA cache allocation failed; reduce context or stream count");
      }
    } catch (...) { Clear(); throw; }
  }
  CacheBufferTransaction(const CacheBufferTransaction&) = delete;
  CacheBufferTransaction& operator=(const CacheBufferTransaction&) = delete;
  ~CacheBufferTransaction() { Clear(); }
  const std::array<void*, 4>& Pointers() const { return pointers_; }
  void Commit() { committed_ = true; }
 private:
  // Every buffer is released before the first release failure is thrown again, so one failure does not leak the
  // rest. The engine's release uses HIP_OK_CLEANUP and does not throw: the destructor calls Clear().
  void Clear() {
    const std::array<void*, 4> pointers = pointers_;
    pointers_ = {};
    if (committed_) return;
    std::exception_ptr first;
    for (void* p : pointers) {
      if (!p) continue;
      try {
        release_(p);
      } catch (...) {
        if (!first) first = std::current_exception();
      }
    }
    if (first) std::rethrow_exception(first);
  }
  std::array<void*, 4> pointers_{};
  std::function<void(void*)> release_;
  bool committed_ = false;
};
}  // namespace crucible
