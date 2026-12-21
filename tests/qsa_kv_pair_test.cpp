#include "../engine/layers/qsa_kv_pair.h"

#include <algorithm>
#include <cassert>
#include <memory>
#include <random>
#include <vector>

namespace {
using namespace crucible;

// Count the actual subscript operations, independently of address equality.
struct Table {
  const int32_t* ids;
  mutable int reads = 0;
  explicit operator bool() const { return ids != nullptr; }
  int32_t operator[](size_t i) const { ++reads; return ids[i]; }
};
struct Cache {
  uint8_t *k, *v;
  const QsaPagedLayerSegs* paged_segs;
  Table page_ids;
};

constexpr int kLast = 1 << 20;
constexpr int kRows = 64 * 256;

// Independent oracle: decode the physical page by division and use runtime strides.
template<int Layout>
void Check(const Cache& c, int pos, int count, int head) {
  const auto fmt = KvqLayoutDesc(Layout);
  const int reads = c.page_ids.reads;
  const auto pair = QsaResolveKv<Layout>(c, pos, head);
  assert(c.page_ids.reads == reads + int(bool(c.page_ids)));
  for (int i = 0; i < count; ++i) {
    int row = pos + i;
    const uint8_t *k = c.k, *v = c.v;
    if (c.page_ids) {
      const auto id = c.page_ids.ids[row / 64];
      k = c.paged_segs->k[id / 256];
      v = c.paged_segs->v[id / 256];
      row = id % 256 * 64 + row % 64;
    }
    k += row * fmt.k_pos_bytes + head * fmt.k_head_bytes;
    v += row * fmt.v_pos_bytes + head * fmt.v_head_bytes;
    assert(pair.K(i) == k && pair.V(i) == v);
    if constexpr (Layout != kQsaKvLayoutFp16) {
      assert(pair.K(i) + kHeadDim == k + 256);
      if constexpr (Layout == kQsaKvLayoutQ8) assert(pair.V(i) + kHeadDim == v + 256);
      else {
        assert(pair.V(i) + kQsaQ4_1ScaleOffset == v + 128);
        assert(pair.V(i) + kQsaQ4_1MinOffset == v + 144);
      }
    }
  }
}

template<int Layout>
void CheckTiles(const Cache& c, std::mt19937& rng) {
  std::vector<int> sel(2 * kSelBlocks, -1);
  for (int trial = 0; trial < 1024; ++trial) {
    const int end = 2048 + int(rng() % (kLast - 2048));
    const int ns = trial < 4 ? kSelBlocks : int(rng() % (kSelBlocks + 1));
    for (int b = 0; b < ns; ++b) sel[kSelBlocks + b] = int(rng() % (end / 4));
    const int n = 4 * ns + end % 4;
    for (int t = 0; t < n; t += 4) {
      const int pos = QsaKvBlockPosition(sel.data(), 1, t, ns, end / 4);
      const int count = std::min(4, n - t);
      for (int i = 0; i < count; ++i) {
        const int idx = t + i;
        const int expected = idx < ns * 4 ? sel[kSelBlocks + idx / 4] * 4 + idx % 4
                                          : end / 4 * 4 + idx - ns * 4;
        assert(pos + i == expected);
      }
      Check<Layout>(c, pos, count, trial % kKvHeads);
    }
  }
}

template<int Layout>
void Run() {
  std::mt19937 rng(0x514b56);
  const auto fmt = KvqLayoutDesc(Layout);
  QsaPagedLayerSegs segs{};
  constexpr int slots[] = {0, 1, 255, 256};  // Include the overflow segment.
  auto k = std::make_unique_for_overwrite<uint8_t[]>(4 * kRows * fmt.k_pos_bytes);
  auto v = std::make_unique_for_overwrite<uint8_t[]>(4 * kRows * fmt.v_pos_bytes);
  for (int i = 0; i < 4; ++i) {
    segs.k[slots[i]] = k.get() + i * kRows * fmt.k_pos_bytes;
    segs.v[slots[i]] = v.get() + (3 - i) * kRows * fmt.v_pos_bytes;
  }
  std::vector<int32_t> ids(kLast / 64 + 1);
  for (auto& id : ids) id = slots[rng() % 4] * 256 + int(rng() % 256);
  ids[0] = 255;
  ids[1] = 256;
  const Cache paged{nullptr, nullptr, &segs, {ids.data()}};
  const Cache flat{k.get(), v.get(), nullptr, {nullptr}};
  for (int pos = 0; pos <= kLast; ++pos) {
    for (int h = 0; h < kKvHeads; ++h) {
      Check<Layout>(paged, pos, 1, h);
      if (pos < kRows) Check<Layout>(flat, pos, 1, h);
    }
  }
  for (int t = 0; t < kRows; t += 4) {
    assert(QsaKvBlockPosition(nullptr, 0, t, -1, 0) == t);
    for (int count = 1; count <= 4; ++count) {
      Check<Layout>(paged, t, count, 1);
      Check<Layout>(flat, t, count, 0);
    }
  }
  // Dense prefill uses a single pair across a whole page, including partial last tiles.
  for (int count = 1; count <= 64; ++count) {
    Check<Layout>(paged, kLast - 64, count, 0);
    Check<Layout>(flat, kRows - 64, count, 1);
  }
  CheckTiles<Layout>(paged, rng);
}
}  // namespace

int main() {
  Run<kQsaKvLayoutFp16>();
  Run<kQsaKvLayoutQ8>();
  Run<kQsaKvLayoutQ8Q4_1>();
}
