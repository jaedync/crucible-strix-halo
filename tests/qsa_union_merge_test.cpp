// Run the device merge phases one workgroup at a time, against the original
// byte mask and a stable partition by descending WMMA mask.
#include "../engine/layers/kernels/qsa_union_merge.h"
#include "qsa_union_reference.h"
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <random>
#include <vector>

using namespace crucible;
using namespace crucible::prefill;

namespace {
constexpr int k = kQsaTopSelBlocks;
constexpr int ends[] = {64, 4096, 32768, 196096, 196097, 262144, 524288, 1048576};

template<int Rows>
using Merge = QsaUnionMerge<Rows, k>;

template<int Rows>
std::vector<int> Finish(Merge<Rows>& m) {
  for (int t = 0; t < m.threads; ++t) m.CacheEntries(t);
  for (int t = 0; t < m.threads; ++t) m.Count(t);
  for (int t = 1; t < 16; ++t) m.Scan(t);
  const int count = m.Bases();
  assert(count >= 0 && count <= m.capacity);
  std::vector<int> out(m.capacity + 2, -1);
  for (int t = m.threads - 1; t >= 0; --t) m.Emit(t, out.data() + 1);
  assert(out.front() == -1);
  for (int i = count + 1; i <= m.capacity + 1; ++i) assert(out[i] == -1);
  return {out.begin() + 1, out.begin() + 1 + count};
}

template<int Rows>
void Check(int end, int rows, int mode, std::mt19937& rng) {
  const int start = end - rows;
  std::vector<int> sel(rows * k, -1), counts(rows);
  for (int r = 0; r < rows; ++r) {
    const int nb = (start + r + 1) / 4;
    int* ids = sel.data() + r * k;
    // Empty, equal-score ties (lowest IDs win), disjoint, dense, and overlapping random sets.
    if (mode == 0) continue;
    if (mode == 3 && nb <= k) { counts[r] = -1; continue; }
    const int n = std::min(nb, mode < 4 ? k : int(rng() % (k + 1)));
    for (int i = 0; i < n; ++i) {
      if (mode == 1) ids[i] = i;
      else if (mode == 2) ids[i] = (i * Rows + r) % nb;
      else ids[i] = (rng() % 2) ? int(rng() % nb) : nb - 1 - int(rng() % std::min(nb, k));
    }
    std::sort(ids, ids + n);
    counts[r] = int(std::unique(ids, ids + n) - ids);
  }
  Merge<Rows> m;
  for (int t = 0; t < m.threads; ++t) m.Load(t, start, rows, counts.data(), sel.data());
  for (int width = 1; width < Rows; width *= 2)
    for (int t = m.threads - 1; t >= 0; --t) m.MergePairs(t, width);
  const auto expected = qsa_test::ReferenceUnion<Rows>(start, rows, counts.data(), sel.data());
  const auto actual = Finish(m);
  assert(actual == expected);
  if (mode == 2 && start / 4 >= Rows * k) assert(int(actual.size()) >= rows * k);
}

template<int Rows>
void Sweep() {
  std::mt19937 rng(0x551 + Rows);
  for (int end : ends) {
    assert(QsaUnionUseBitmap(end) == (end <= 196096));
    for (int rows = 1; rows <= Rows; ++rows)
      for (int mode = 0; mode < 36; ++mode) Check<Rows>(end, rows, mode, rng);
    std::printf("PASS rows=%d end=%d tiles=%d\n", Rows, end, Rows * 36);
  }
  // Every tail contributes at most one ID per row. Fill even the spare
  // capacity synthetically to exercise the last offset and the output guard.
  Merge<Rows> m;
  for (unsigned i = 0; i < m.capacity; ++i) m.sorted[i] = (i << 8) | 1u;
  const auto full = Finish(m);
  assert(full.size() == m.capacity);
  for (int i = 0; i < m.capacity; ++i) assert(full[i] == (i | (1 << 24)));
}
}  // namespace

int main() {
  Sweep<4>();
  Sweep<8>();
}
