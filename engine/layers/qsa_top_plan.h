// Tiled QsaTop chunk plan and candidate-count math (host and device).
// Shared by engine/layers/qsa_long.h and tests/qsa_top_long_test.cpp so long YaRN contexts
// above 262,144 tokens (512K, 1M and beyond) stay on the tiled LDS path with bounded scratch.
#pragma once
#include <cstddef>

#if defined(__HIPCC__) || defined(__HIP__)
#define QSA_TOP_HOST_DEVICE __host__ __device__
#else
#define QSA_TOP_HOST_DEVICE
#endif

namespace crucible {

constexpr int kQsaTopSelBlocks = 512;
constexpr int kQsaTopMaxBlocks = 262144 / 4;
constexpr int kQsaTopTile = 4096;
constexpr int kQsaCandidates = kQsaTopMaxBlocks / kQsaTopTile * kQsaTopSelBlocks;
constexpr int kQsaTopLongTile = kQsaCandidates;                 // 8192 blocks/tile (32 KB LDS + 16 KB hist <= 64 KB)
constexpr int kQsaTopMaxTiles = kQsaCandidates / kQsaTopSelBlocks;  // 16 tiles per chunk
static_assert(kQsaTopTile >= kQsaTopSelBlocks && kQsaTopMaxBlocks % kQsaTopTile == 0);
static_assert(kQsaTopLongTile >= kQsaTopSelBlocks && kQsaTopMaxTiles >= 2);
constexpr size_t QsaSelectScratchFloats(int rows) { return (size_t)rows * kQsaCandidates * 2; }

struct QsaTopChunk {
  int start;
  int end;
  int ntiles;
  int slot_offset;
  bool final_chunk;
};

// Next tiled chunk starting at block index `start` for a total block count `nb`.
// Chunk 0 fills up to 16 slots (131,072 blocks = 512K tokens in one pass).
// Later chunks carry the running top-512 in slot 0 and fill up to 15 new slots (122,880 blocks/chunk).
QSA_TOP_HOST_DEVICE constexpr QsaTopChunk QsaTopNextChunk(int nb, int start) {
  const int slot_offset = start > 0 ? 1 : 0;
  const int max_tiles = kQsaTopMaxTiles - slot_offset;
  const int rem = nb - start;
  const int cap = max_tiles * kQsaTopLongTile;
  const int chunk_blocks = rem < cap ? rem : cap;
  const int end = start + chunk_blocks;
  const int ntiles = (chunk_blocks + kQsaTopLongTile - 1) / kQsaTopLongTile;
  return {start, end, ntiles, slot_offset, end >= nb};
}

// Valid candidate count in scratch[row] for a row with `row_nb` blocks after tiling [start, chunk_end).
QSA_TOP_HOST_DEVICE constexpr int QsaTopMergeCount(int row_nb, int start, int chunk_end, int slot_offset,
                                                   int tile = kQsaTopLongTile) {
  const int carry = slot_offset * kQsaTopSelBlocks;
  const int end = row_nb < chunk_end ? row_nb : chunk_end;
  const int rem = end > start ? end - start : 0;
  const int tail = rem % tile;
  const int added = (rem / tile) * kQsaTopSelBlocks + (tail < kQsaTopSelBlocks ? tail : kQsaTopSelBlocks);
  return carry + added;
}

QSA_TOP_HOST_DEVICE constexpr bool QsaTopUsesTiledLong(int nb, bool has_scratch) {
  return has_scratch && nb > kQsaTopMaxBlocks;
}

// Single-pass register top-512 selection for nb in (kQsaCandidates, kQsaTopMaxBlocks] (32K..256K ctx).
// Qwen4 uses bit-exact QsaTopRegKernel down to the measured crossover on gfx1151, eliminating the
// >32K 2-pass QsaTopPassKernel<1>+<2> cliff for decode/verify rows while keeping 2-pass where small
// R needs cross-CU tile parallelism:
//   - nb <= 16384 (~64K): all R >= 1 (1.31x-1.45x faster than 2-pass)
//   - nb <= 49152 (~196K): R >= 4 (1.03x-1.58x faster)
//   - nb <= 65536 (256K): R >= 6 (1.10x-1.33x faster)
// Flash-Next (!QWEN4_MODEL_TARGET) keeps its existing R > 8 threshold untouched.
QSA_TOP_HOST_DEVICE constexpr bool QsaTopUsesReg(int nb, int rows, bool qwen4_target) {
  if (nb <= kQsaCandidates || nb > kQsaTopMaxBlocks) return false;
  if (rows > 8) return true;
  if (!qwen4_target) return false;
  if (nb <= 16384) return rows >= 1;
  if (nb <= 49152) return rows >= 4;
  return rows >= 6;
}

QSA_TOP_HOST_DEVICE constexpr int QsaTailMergeChannel(int lane, int half) {
  return half * 128 + lane * 4;
}

}  // namespace crucible
