// Exercise the same row loads as the GPU. CPU dot products compare layouts, not WMMA rounding.
#pragma once
#include "../../engine/model/deepseekv41/native_kv.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstring>
#include <memory>
#include <numeric>
#include <random>
#include <vector>

namespace crucible::deepseekv41::test_util {

inline float SplitScore(Dsv41KvBank bank, int key) {
  const auto* row = bank.Row<false>(key, 512);
  float part[4] = {};
  for (int d = 0; d < 512; d += 8) {
    const auto bits = std::bit_cast<std::array<uint16_t, 8>>(bank.Load8From(row, d));
    for (int i = 0; i < 8; ++i) {
      const float v = std::bit_cast<float>(uint32_t(bits[i]) << 16);
      assert(std::bit_cast<uint32_t>(v) == std::bit_cast<uint32_t>(bank.Load<false>(row, 512, d + i)));
      const float q = float((d + i) % 17 - 8) / 16;
      part[d / 128] = std::fma(q, v, part[d / 128]);
    }
  }
  return part[0] + part[1] + part[2] + part[3];
}

inline float IndexScore(Dsv41KvBank bank, const uint8_t* row) {
  float waves[8] = {};
  for (int h = 0; h < 32; ++h) {
    float lanes[32] = {};
    for (int d = 0; d < 128; ++d) {
      const float q = float((d + 3 * h) % 19 - 9) / 16;
      lanes[d % 32] = std::fma(q, bank.Load<true>(row, 128, d), lanes[d % 32]);
    }
    for (int s = 16; s; s /= 2) {
      for (int i = 0; i < s; ++i) lanes[i] += lanes[i + s];
    }
    if (lanes[0] > 0) waves[h % 8] = std::fma(lanes[0], float(h + 1) / 64, waves[h % 8]);
  }
  for (int s = 4; s; s /= 2) {
    for (int i = 0; i < s; ++i) waves[i] += waves[i + s];
  }
  return waves[0];
}

inline void FillKey(uint8_t* src, bool native, bool index, int width, size_t stride, std::mt19937& rng) {
  if (native) {
    for (int j = 0; j < width / 2; ++j) src[j] = uint8_t(rng());
    for (size_t j = width / 2; j < stride; ++j) src[j] = uint8_t((index ? 120 : 32) + rng() % 16);
  } else {
    for (int j = 0; j < width; ++j) {
      const uint16_t v = uint16_t(0x3e00 + rng() % 512);
      std::memcpy(src + 2 * j, &v, 2);
    }
  }
}

template <bool Index>
inline void CheckScatteredRows(bool native, int shift) {
  constexpr int width = Index ? 128 : 512;
  constexpr int pages = 262144 / 64, segments = 4;
  const int per_page = 1 << shift;
  const size_t stride = native ? (Index ? 68 : 288) : width * 2;
  const size_t bytes = size_t(pages) * per_page * stride;
  // Only the sampled rows need physical storage at the 256K shape.
  auto flat = std::make_unique_for_overwrite<uint8_t[]>(bytes);
  auto storage = std::make_unique_for_overwrite<uint8_t[]>(bytes);
  std::array<uint8_t*, segments> bases;
  for (int s = 0; s < segments; ++s) bases[s] = storage.get() + s * (bytes / segments);
  std::mt19937 rng(20261220);
  std::vector<int> order(pages);
  std::iota(order.begin(), order.end(), 0);
  std::shuffle(order.begin(), order.end(), rng);
  std::vector<int32_t> ids(pages);
  for (int j = 0; j < pages; ++j) ids[j] = ((order[j] % segments) << 13) | (order[j] / segments);
  const Dsv41KvBank direct(flat.get(), native), paged(nullptr, native, {ids.data(), bases.data(), shift});
  auto physical = [&](int row) {
    const int slot = order[row / per_page];
    return bases[slot % segments] + ((slot / segments) * per_page + row % per_page) * stride;
  };
  for (int row = 0; row < pages * per_page; ++row) {
    assert(direct.Row<Index>(row, width) == flat.get() + row * stride);
    assert(paged.Row<Index>(row, width) == physical(row));
    if constexpr (Index) {
      const int first = row & ~7;
      const auto* tile = paged.IndexTileBase(first);
      assert((tile != nullptr) == (per_page >= 8));
      assert(paged.IndexTileRow(tile, first, row - first) == physical(row));
    }
  }
  for (int pos : {30720, 122880, 262144}) {
    const int end = pos / 64 * per_page;
    // Include both sides of a page boundary and the last tile at each context length.
    const int boundary = end - std::max(16, per_page);
    for (int first : {boundary - 8, boundary, end - 8}) {
      assert(first % 8 == 0 && first + 8 <= end);
      const uint8_t* tile = Index ? paged.IndexTileBase(first) : nullptr;
      for (int i = 0; i < 8; ++i) {
        const int key = first + i;
        auto* src = flat.get() + key * stride;
        FillKey(src, native, Index, width, stride, rng);
        std::memcpy(physical(key), src, stride);
        const float ref = Index ? IndexScore(direct, src) : SplitScore(direct, key);
        const float got = Index ? IndexScore(paged, paged.IndexTileRow(tile, first, i)) : SplitScore(paged, key);
        assert(std::isfinite(ref) && std::bit_cast<uint32_t>(ref) == std::bit_cast<uint32_t>(got));
      }
    }
  }
  assert(paged.CanStage(8, 2048) && !paged.CanStage(8, 2047));
  assert(direct.CanStage(8, 2048) == native);
}

inline void TestPagedKeyReads() {
  for (int rem = -1; rem <= 9; ++rem) {
    assert(Dsv41IndexTileActive(nullptr, rem) == (rem > 0));
    for (unsigned bits = 0; bits < 256; ++bits) {
      // A short last row has no readable padding. Nonzero mask bytes need not equal one.
      const int count = std::clamp(rem, 0, 8);
      std::vector<uint8_t> mask(count + 1);
      for (int i = 0; i < count; ++i) mask[1 + i] = bits & (1u << i) ? 0x80 : 0;
      assert(Dsv41IndexTileActive(mask.data() + 1, rem) == ((bits & ((1u << count) - 1)) != 0));
    }
  }
  for (bool native : {false, true}) {
    assert(!Dsv41KvBank(nullptr, native).CanStage(1, 256));
    for (int shift : {5, 6}) {
      CheckScatteredRows<false>(native, shift);
      CheckScatteredRows<true>(native, shift);
    }
    // Synthetic ratios up to 64 are legal, so a tile can span more than one page.
    CheckScatteredRows<true>(native, 2);
  }
}

}  // namespace crucible::deepseekv41::test_util
