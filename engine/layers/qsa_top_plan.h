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

}  // namespace crucible
