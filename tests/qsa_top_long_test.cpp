// CPU reference and contract tests for tiled QsaTop above 262K (engine/layers/qsa_top_plan.h).
// Proves that chunked tiled top-512 selection stays on the tiled path above kQsaTopMaxBlocks (65536 blocks = 262K
// tokens), never writes out of bounds of QsaSelectScratchFloats(R), and reproduces the exact top-512 (score desc,
// id asc) on 512K (nb=131072), 1M (nb=262144), boundary sizes (65537, 131073), and multi-row batches straddling
// chunk boundaries.
#include "../engine/layers/qsa_top_plan.h"

#include <algorithm>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <numeric>
#include <vector>

using namespace crucible;

namespace {

// Exact bit-for-bit host model of QsaRadixPass + QsaEmitSelected on nonnegative IEEE-754 floats (including +Inf).
void RadixTopK(const float* scores, const int* src_ids, int base, int count, int* out_ids, float* out_scores) {
  assert(count > kQsaTopSelBlocks);
  unsigned threshold = 0;
  unsigned remaining = kQsaTopSelBlocks;
  unsigned mask = 0;
  for (int shift = 24; shift >= 0; shift -= 8) {
    unsigned hist[256] = {};
    for (int i = 0; i < count; ++i) {
      const unsigned u = std::bit_cast<unsigned>(scores[i]);
      if ((u & mask) != threshold) continue;
      ++hist[(u >> shift) & 255u];
    }
    unsigned inclusive = 0;
    for (int b = 255; b >= 0; --b) {
      const unsigned c = hist[b];
      if (inclusive < remaining && inclusive + c >= remaining) {
        threshold |= unsigned(b) << shift;
        remaining -= inclusive;
        break;
      }
      inclusive += c;
    }
    mask |= 255u << shift;
  }
  unsigned gt = 0;
  for (int i = 0; i < count; ++i) gt += std::bit_cast<unsigned>(scores[i]) > threshold;
  assert(gt <= unsigned(kQsaTopSelBlocks));
  const unsigned need = unsigned(kQsaTopSelBlocks) - gt;
  unsigned tie = 0, out = 0;
  for (int i = 0; i < count; ++i) {
    const unsigned u = std::bit_cast<unsigned>(scores[i]);
    const bool keep = u > threshold || (u == threshold && tie < need);
    if (u == threshold) ++tie;
    if (keep) {
      out_ids[out] = src_ids ? src_ids[i] : base + i;
      if (out_scores) out_scores[out] = scores[i];
      ++out;
    }
  }
  assert(out == unsigned(kQsaTopSelBlocks));
}

// Host execution of LaunchQsaTopTiledLong using the exact QsaTopNextChunk and QsaTopMergeCount helpers.
void RunTiledLongHost(const std::vector<std::vector<float>>& rows, std::vector<std::vector<int>>& sel_out,
                      std::vector<int>& nsel_out) {
  const int R = int(rows.size());
  int nb_max = 0;
  for (const auto& row : rows) nb_max = std::max(nb_max, int(row.size()));
  assert(nb_max > kQsaTopMaxBlocks);

  std::vector<float> scratch_scores(size_t(R) * kQsaCandidates, -1.f);
  std::vector<int> scratch_ids(size_t(R) * kQsaCandidates, -1);
  sel_out.assign(size_t(R), std::vector<int>(kQsaTopSelBlocks, -1));
  nsel_out.assign(size_t(R), 0);

  int start = 0;
  int chunks = 0;
  while (start < nb_max) {
    const QsaTopChunk c = QsaTopNextChunk(nb_max, start);
    assert(c.start == start && c.end > c.start && c.end <= nb_max);
    assert(c.ntiles >= 1 && c.slot_offset + c.ntiles <= kQsaTopMaxTiles);
    ++chunks;

    // Tile pass: QsaTopChunkTileKernel
    for (int r = 0; r < R; ++r) {
      const int nb = int(rows[size_t(r)].size());
      if (nb <= kQsaTopSelBlocks) continue;
      for (int part = 0; part < c.ntiles; ++part) {
        const int base = c.start + part * kQsaTopLongTile;
        const int count = std::min(kQsaTopLongTile, std::max(0, nb - base));
        if (count <= 0) continue;
        const size_t dst = size_t(r) * kQsaCandidates + size_t(c.slot_offset + part) * kQsaTopSelBlocks;
        assert(dst + size_t(std::min(count, kQsaTopSelBlocks)) <= size_t(r + 1) * kQsaCandidates);
        if (count <= kQsaTopSelBlocks) {
          for (int i = 0; i < count; ++i) {
            scratch_ids[dst + size_t(i)] = base + i;
            scratch_scores[dst + size_t(i)] = rows[size_t(r)][size_t(base + i)];
          }
        } else {
          RadixTopK(rows[size_t(r)].data() + base, nullptr, base, count,
                    scratch_ids.data() + dst, scratch_scores.data() + dst);
        }
      }
    }

    // Merge pass: QsaTopChunkMergeKernel
    for (int r = 0; r < R; ++r) {
      const int nb = int(rows[size_t(r)].size());
      if (nb <= kQsaTopSelBlocks) {
        if (c.final_chunk) nsel_out[size_t(r)] = -1;
        continue;
      }
      const int count = QsaTopMergeCount(nb, c.start, c.end, c.slot_offset, kQsaTopLongTile);
      assert(count >= kQsaTopSelBlocks && count <= kQsaCandidates);
      const size_t row_off = size_t(r) * kQsaCandidates;
      if (count <= kQsaTopSelBlocks) {
        if (c.final_chunk) {
          for (int i = 0; i < count; ++i) sel_out[size_t(r)][size_t(i)] = scratch_ids[row_off + size_t(i)];
          nsel_out[size_t(r)] = kQsaTopSelBlocks;
        }
        continue;
      }
      if (c.final_chunk) {
        RadixTopK(scratch_scores.data() + row_off, scratch_ids.data() + row_off, 0, count,
                  sel_out[size_t(r)].data(), nullptr);
        nsel_out[size_t(r)] = kQsaTopSelBlocks;
      } else {
        std::vector<int> tmp_ids(kQsaTopSelBlocks);
        std::vector<float> tmp_scores(kQsaTopSelBlocks);
        RadixTopK(scratch_scores.data() + row_off, scratch_ids.data() + row_off, 0, count,
                  tmp_ids.data(), tmp_scores.data());
        for (int i = 0; i < kQsaTopSelBlocks; ++i) {
          scratch_ids[row_off + size_t(i)] = tmp_ids[size_t(i)];
          scratch_scores[row_off + size_t(i)] = tmp_scores[size_t(i)];
        }
      }
    }
    start = c.end;
  }
  assert(chunks >= 1);
  if (nb_max <= kQsaTopMaxTiles * kQsaTopLongTile) assert(chunks == 1);  // 512K (131072) finishes in 1 tiled chunk!
}

std::vector<int> ReferenceTop512(const std::vector<float>& values) {
  std::vector<int> order(values.size());
  std::iota(order.begin(), order.end(), 0);
  std::partial_sort(order.begin(), order.begin() + kQsaTopSelBlocks, order.end(), [&](int x, int y) {
    return values[size_t(x)] != values[size_t(y)] ? values[size_t(x)] > values[size_t(y)] : x < y;
  });
  order.resize(kQsaTopSelBlocks);
  std::sort(order.begin(), order.end());
  return order;
}

std::vector<float> MakeScores(int nb, int mode) {
  std::vector<float> values(size_t(nb), 0.f);
  for (int b = 0; b < nb; ++b) {
    const unsigned p = unsigned((uint64_t(b) * 65521u) % uint64_t(nb));
    if (mode == 0) values[size_t(b)] = 0.f;                                          // all-zero tie
    else if (mode == 1) values[size_t(b)] = p < 511 ? 2.f : 1.f;                     // massive tie at threshold
    else if (mode == 2) values[size_t(b)] = std::bit_cast<float>(0x3f800000u + p);   // distinct normal floats
    else if (mode == 3) values[size_t(b)] = std::bit_cast<float>(p + 1u);            // subnormals
    else if (mode == 4) values[size_t(b)] = p % 7 == 0 ? INFINITY : float(p % 97);   // +Inf ties
  }
  return values;
}

void TestDispatch() {
  // Above 262K (65536 blocks), scratch-equipped launches stay on the tiled long path (both decode R<=8 and prefill R>8).
  for (int nb : {65537, 131072, 131073, 262144, 524288}) {
    assert(QsaTopUsesTiledLong(nb, true));
    assert(!QsaTopUsesTiledLong(nb, false));
  }
  assert(!QsaTopUsesTiledLong(65536, true));
  assert(!QsaTopUsesTiledLong(8192, true));

  // Single-pass QsaTopRegKernel dispatch across (8192, 65536] for Qwen4 vs Flash-Next.
  for (int r : {1, 2, 3, 4, 5, 6, 7, 8, 9, 16}) {
    assert(!QsaTopUsesReg(8192, r, true));
    assert(!QsaTopUsesReg(8192, r, false));
    assert(!QsaTopUsesReg(65537, r, true));
    assert(!QsaTopUsesReg(65537, r, false));
  }
  for (int nb : {8193, 10860, 16384}) {
    for (int r = 1; r <= 8; ++r) {
      assert(QsaTopUsesReg(nb, r, true));
      assert(!QsaTopUsesReg(nb, r, false));
    }
    assert(QsaTopUsesReg(nb, 9, true));
    assert(QsaTopUsesReg(nb, 9, false));
  }
  for (int nb : {16385, 32768, 43883, 49152}) {
    for (int r = 1; r <= 3; ++r) assert(!QsaTopUsesReg(nb, r, true));
    for (int r = 4; r <= 8; ++r) assert(QsaTopUsesReg(nb, r, true));
    for (int r = 1; r <= 8; ++r) assert(!QsaTopUsesReg(nb, r, false));
    assert(QsaTopUsesReg(nb, 9, false));
  }
  for (int nb : {49153, 65536}) {
    for (int r = 1; r <= 5; ++r) assert(!QsaTopUsesReg(nb, r, true));
    for (int r = 6; r <= 8; ++r) assert(QsaTopUsesReg(nb, r, true));
    for (int r = 1; r <= 8; ++r) assert(!QsaTopUsesReg(nb, r, false));
    assert(QsaTopUsesReg(nb, 9, false));
  }
  std::puts("PASS: dispatch routes tiled long (>65536) and Qwen4/Flash-Next single-pass reg (8193..65536)");
}

void TestSingleRowEquivalence() {
  int cases = 0;
  for (int nb : {65537, 131072, 131073, 262144}) {
    for (int mode = 0; mode < 5; ++mode) {
      const auto scores = MakeScores(nb, mode);
      const auto ref = ReferenceTop512(scores);
      std::vector<std::vector<int>> sel;
      std::vector<int> nsel;
      RunTiledLongHost({scores}, sel, nsel);
      assert(nsel[0] == kQsaTopSelBlocks);
      assert(sel[0] == ref);
      ++cases;
    }
  }
  std::printf("PASS: exact top-512 equivalence on nb={65537, 131072, 131073, 262144} (%d adversarial cases)\n", cases);
}

void TestMultiRowBoundaryStraddle() {
  // Rows straddling the 131072 chunk boundary (e.g. R=8 decode window at 512K boundary).
  std::vector<std::vector<float>> rows;
  for (int nb : {131070, 131071, 131072, 131072, 131072, 131073, 131073, 131074}) {
    rows.push_back(MakeScores(nb, nb % 5));
  }
  std::vector<std::vector<int>> sel;
  std::vector<int> nsel;
  RunTiledLongHost(rows, sel, nsel);
  for (size_t r = 0; r < rows.size(); ++r) {
    assert(nsel[r] == kQsaTopSelBlocks);
    assert(sel[r] == ReferenceTop512(rows[r]));
  }
  std::puts("PASS: multi-row batch straddling chunk boundary (nb 131070..131074) matches exact reference");
}

}  // namespace

int main() {
  TestDispatch();
  TestSingleRowEquivalence();
  TestMultiRowBoundaryStraddle();
  std::puts("PASS: qsa_top_long_test");
  return 0;
}
