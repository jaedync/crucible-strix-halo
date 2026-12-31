// Pure host scatter/gather between contiguous ConversationSnapshot bytes and 64-token paged QSA KV pages.
// Wire protocol (4096-token ConversationStateIO blocks) is unchanged; translation happens only at the
// pd_export / pd_claim boundary on the engine loop.
#pragma once

#include "../gfx1151/limits.h"
#include "../layers/cache_storage.h"
#include "snapshot_bytes.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <stdexcept>
#include <vector>

namespace crucible {

struct PagedQsaLayout {
  int trunk_layers = 0;
  int kv_layout = kQsaKvLayoutFp16;
  bool pool_bf16 = kQsaPoolBf16;
  int idx_dim = 128;
  size_t k_pos_bytes = 0;
  size_t v_pos_bytes = 0;
  size_t k_page_bytes = 0;
  size_t v_page_bytes = 0;
  size_t pool_page_bytes = 0;
  size_t layer_page_bytes = 0;
  size_t page_payload_bytes = 0;

  static PagedQsaLayout Make(int trunk_layers, int kv_layout, bool pool_bf16, int idx_dim = 128) {
    PagedQsaLayout l;
    l.trunk_layers = trunk_layers;
    l.kv_layout = kv_layout;
    l.pool_bf16 = pool_bf16;
    l.idx_dim = idx_dim;
    l.k_pos_bytes = KvqKPositionBytes(kv_layout);
    l.v_pos_bytes = KvqVPositionBytes(kv_layout);
    l.k_page_bytes = size_t(64) * l.k_pos_bytes;
    l.v_page_bytes = size_t(64) * l.v_pos_bytes;
    l.pool_page_bytes = size_t(16) * size_t(idx_dim) * (pool_bf16 ? size_t(2) : size_t(4));
    l.layer_page_bytes = l.k_page_bytes + l.v_page_bytes + l.pool_page_bytes;
    l.page_payload_bytes = size_t(trunk_layers) * l.layer_page_bytes;
    return l;
  }

  int PoolWordsPerDim() const noexcept { return pool_bf16 ? (idx_dim / 2) : idx_dim; }
};

struct PagedQsaLayerOffsets {
  size_t k_off = 0;
  size_t v_off = 0;
  size_t pool_off = 0;
};

inline void WriteSnapshotRange(SnapshotBytes& dst, size_t offset, const uint8_t* src, size_t bytes) {
  if (!bytes) return;
  dst.ForEachPiece(offset, bytes, [&](const SnapshotChunk& chunk, size_t inside, size_t count, size_t at) {
    std::memcpy(chunk.host + inside, src + at, count);
  });
}

inline void ReadSnapshotRange(const SnapshotBytes& src, size_t offset, uint8_t* dst, size_t bytes) {
  if (!bytes) return;
  src.ForEachPiece(offset, bytes, [&](const SnapshotChunk& chunk, size_t inside, size_t count, size_t at) {
    std::memcpy(dst + at, chunk.host + inside, count);
  });
}

inline void ZeroSnapshotRange(SnapshotBytes& dst, size_t offset, size_t bytes) {
  if (!bytes) return;
  dst.ForEachPiece(offset, bytes, [&](const SnapshotChunk& chunk, size_t inside, size_t count, size_t) {
    std::memset(chunk.host + inside, 0, count);
  });
}

// Scatters one extracted 64-token paged QSA page (logical `page_idx`) across all trunk QSA layers into
// contiguous ConversationSnapshot storage.
inline void ScatterPagedQsaPageToSnapshot(const PagedQsaLayout& layout, size_t page_idx, size_t total_tokens,
                                          std::span<const PagedQsaLayerOffsets> layers, const uint8_t* page_buf,
                                          SnapshotBytes& dst) {
  if (static_cast<int>(layers.size()) != layout.trunk_layers) {
    throw std::invalid_argument("ScatterPagedQsaPageToSnapshot layer count mismatch");
  }
  const size_t token_base = page_idx * size_t(64);
  if (token_base >= total_tokens) return;
  const size_t rows = std::min<size_t>(64, total_tokens - token_base);
  const size_t k_bytes = rows * layout.k_pos_bytes;
  const size_t v_bytes = rows * layout.v_pos_bytes;
  const size_t tile_idx = page_idx / 2;
  const size_t half = page_idx & 1;
  const int words = layout.PoolWordsPerDim();
  const size_t tile_words = size_t(words) * 32;
  const size_t half_row_bytes = size_t(16) * sizeof(uint32_t);
  const size_t valid_blocks = (rows + 3) / 4;
  const size_t valid_row_bytes = valid_blocks * sizeof(uint32_t);
  const size_t pad_row_bytes = half_row_bytes - valid_row_bytes;

  for (int qi = 0; qi < layout.trunk_layers; ++qi) {
    const uint8_t* layer_flat = page_buf + size_t(qi) * layout.layer_page_bytes;
    const auto& lo = layers[size_t(qi)];
    WriteSnapshotRange(dst, lo.k_off + token_base * layout.k_pos_bytes, layer_flat, k_bytes);
    WriteSnapshotRange(dst, lo.v_off + token_base * layout.v_pos_bytes, layer_flat + layout.k_page_bytes, v_bytes);

    const uint8_t* flat_p = layer_flat + layout.k_page_bytes + layout.v_page_bytes;
    const size_t tile_byte_base = lo.pool_off + tile_idx * tile_words * sizeof(uint32_t);
    for (int w = 0; w < words; ++w) {
      const size_t dst_off = tile_byte_base + (size_t(w) * 32 + half * 16) * sizeof(uint32_t);
      const uint8_t* src_row = flat_p + size_t(w) * half_row_bytes;
      WriteSnapshotRange(dst, dst_off, src_row, valid_row_bytes);
      if (pad_row_bytes > 0) {
        ZeroSnapshotRange(dst, dst_off + valid_row_bytes, pad_row_bytes);
      }
    }
  }
}

// When `num_pages` is odd, the last 128-token ik_pool tile in ConversationSnapshot has an unused second
// 64-token half (blocks 16..31). Zero it so snapshots are deterministic and free of stale chunk bytes.
inline void ZeroTrailingHalfTileInSnapshot(const PagedQsaLayout& layout, size_t num_pages,
                                           std::span<const PagedQsaLayerOffsets> layers, SnapshotBytes& dst) {
  if ((num_pages & 1) == 0) return;
  if (static_cast<int>(layers.size()) != layout.trunk_layers) {
    throw std::invalid_argument("ZeroTrailingHalfTileInSnapshot layer count mismatch");
  }
  const size_t tile_idx = num_pages / 2;
  const int words = layout.PoolWordsPerDim();
  const size_t tile_words = size_t(words) * 32;
  const size_t half_row_bytes = size_t(16) * sizeof(uint32_t);

  for (int qi = 0; qi < layout.trunk_layers; ++qi) {
    const size_t tile_byte_base = layers[size_t(qi)].pool_off + tile_idx * tile_words * sizeof(uint32_t);
    for (int w = 0; w < words; ++w) {
      const size_t dst_off = tile_byte_base + (size_t(w) * 32 + 16) * sizeof(uint32_t);
      ZeroSnapshotRange(dst, dst_off, half_row_bytes);
    }
  }
}

// Gathers one 64-token paged QSA page (logical `page_idx`) across all trunk QSA layers from contiguous
// ConversationSnapshot storage into `page_buf`. A partial page retains zero padding.
inline void GatherSnapshotToPagedQsaPage(const PagedQsaLayout& layout, size_t page_idx, size_t total_tokens,
                                         std::span<const PagedQsaLayerOffsets> layers, const SnapshotBytes& src,
                                         uint8_t* page_buf) {
  if (static_cast<int>(layers.size()) != layout.trunk_layers) {
    throw std::invalid_argument("GatherSnapshotToPagedQsaPage layer count mismatch");
  }
  const size_t token_base = page_idx * size_t(64);
  const size_t rows = token_base < total_tokens ? std::min<size_t>(64, total_tokens - token_base) : 0;
  const size_t k_bytes = rows * layout.k_pos_bytes;
  const size_t v_bytes = rows * layout.v_pos_bytes;
  const size_t tile_idx = page_idx / 2;
  const size_t half = page_idx & 1;
  const int words = layout.PoolWordsPerDim();
  const size_t tile_words = size_t(words) * 32;
  const size_t half_row_bytes = size_t(16) * sizeof(uint32_t);
  // Only packed FP32 pages showed a consistent gain. Odd BF16 dimensions also leave
  // half a word of padding per row, which must stay zero.
  if (layout.pool_bf16 || rows != 64 || k_bytes != layout.k_page_bytes || v_bytes != layout.v_page_bytes ||
      k_bytes + v_bytes + size_t(words) * half_row_bytes != layout.layer_page_bytes ||
      size_t(layout.trunk_layers) * layout.layer_page_bytes != layout.page_payload_bytes) {
    std::memset(page_buf, 0, layout.page_payload_bytes);
    if (!rows) return;
  }

  for (int qi = 0; qi < layout.trunk_layers; ++qi) {
    uint8_t* layer_flat = page_buf + size_t(qi) * layout.layer_page_bytes;
    const auto& lo = layers[size_t(qi)];
    ReadSnapshotRange(src, lo.k_off + token_base * layout.k_pos_bytes, layer_flat, k_bytes);
    ReadSnapshotRange(src, lo.v_off + token_base * layout.v_pos_bytes, layer_flat + layout.k_page_bytes, v_bytes);

    uint8_t* flat_p = layer_flat + layout.k_page_bytes + layout.v_page_bytes;
    const size_t tile_byte_base = lo.pool_off + tile_idx * tile_words * sizeof(uint32_t);
    for (int w = 0; w < words; ++w) {
      const size_t src_off = tile_byte_base + (size_t(w) * 32 + half * 16) * sizeof(uint32_t);
      uint8_t* dst_row = flat_p + size_t(w) * half_row_bytes;
      ReadSnapshotRange(src, src_off, dst_row, half_row_bytes);
    }
  }
}

}  // namespace crucible
