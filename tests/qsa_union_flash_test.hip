// The default QSA union flash (LaunchQsaUnionFlash, LaunchQsaUnionFlashGate)
// must keep the bits of the legacy path: QsaUnionFlashKernel<false> for the
// context, then QsaPrefillGateKernel for xh_o. Synthetic selections, dense and
// sparse rows, partial tiles, absent keys past the call end.
// Build: hipcc -O3 -std=c++20 --offload-arch=gfx1151 -o build/qsa_union_flash_test tests/qsa_union_flash_test.hip
#include "../bench/prefill_common.h"
#include "../engine/layers/kernels/prefill_qsa_union.h"
#include "qsa_union_reference.h"
#include <algorithm>
#include <cmath>
#include <cstring>

using namespace crucible;
using namespace crucible::prefill;
using namespace prefill_bench;

namespace {
void Selections(int pos0, int R, std::vector<int>& sel, std::vector<int>& nsel) {
  std::mt19937 rng(7 + pos0 + R);
  sel.assign((size_t)R * kSelBlocks, 0);
  nsel.assign(R, -1);
  std::vector<int> all;
  for (int r = 0; r < R; ++r) {
    const int nb = (pos0 + r + 1) / 4;
    if (nb <= kSelBlocks) continue;
    all.resize(nb);
    for (int b = 0; b < nb; ++b) all[b] = b;
    // Neighbouring rows share most blocks, as in real selections.
    std::mt19937 row_rng(rng() % 3 == 0 ? 11 + r : 11 + r / 8 * 8);
    for (int i = 0; i < kSelBlocks; ++i) std::swap(all[i], all[i + row_rng() % (nb - i)]);
    std::sort(all.begin(), all.begin() + kSelBlocks);
    std::copy(all.begin(), all.begin() + kSelBlocks, sel.begin() + (size_t)r * kSelBlocks);
    nsel[r] = kSelBlocks;
  }
}

// Exercise the real launch decision, tile stride and final partial tile without
// allocating a million rows of K/V. Compare every packed mask and block ID.
template<int Rows>
void CheckBuilder(int end) {
  constexpr int R = 19, tiles = (R + Rows - 1) / Rows;
  constexpr int cap = Rows == 4 ? kUnionCap : kUnion8Cap;
  std::vector<int> ids, counts;
  Selections(end - R, R, ids, counts);
  Buffer<int> sel(ids), nsel(counts), list(QsaUnionListInts(R)), count(tiles);
  list.Nan();
  QsaArgs q{};
  q.R = R; q.pos0 = end - R; q.sel = sel.p; q.nsel = nsel.p;
  LaunchQsaUnionBuild<Rows>(q, QsaUnion{list.p, count.p});
  CheckLaunch();
  const auto actual = list.Get(), sizes = count.Get();
  for (int tile = 0; tile < tiles; ++tile) {
    const int r0 = tile * Rows;
    const auto ref = qsa_test::ReferenceUnion<Rows>(q.pos0 + r0, std::min(Rows, R - r0),
                                                    counts.data() + r0, ids.data() + r0 * kSelBlocks);
    if (sizes[tile] != int(ref.size()) || !std::equal(ref.begin(), ref.end(), actual.begin() + tile * cap)) {
      std::fprintf(stderr, "FAIL union builder rows=%d end=%d tile=%d\n", Rows, end, tile);
      std::exit(1);
    }
  }
}

template <class T> bool Same(const std::vector<T>& x, const std::vector<T>& y) {
  return x.size() == y.size() && std::memcmp(x.data(), y.data(), x.size() * sizeof(T)) == 0;
}

float MaxAbsDiff(const std::vector<float>& x, const std::vector<float>& y) {
  float m = 0.f;
  for (size_t i = 0; i < x.size(); ++i) m = std::max(m, std::fabs(x[i] - y[i]));
  return m;
}

float MaxAbsDiffHalf(const std::vector<__half>& x, const std::vector<__half>& y) {
  float m = 0.f;
  for (size_t i = 0; i < x.size(); ++i) m = std::max(m, std::fabs(__half2float(x[i]) - __half2float(y[i])));
  return m;
}

void Check(int pos0, int R, bool null_suh = false) {
  std::vector<int> hsel, hnsel;
  Selections(pos0, R, hsel, hnsel);
  // The cache holds 3 positions past the call: their K and V must stay unused.
  const int ctx = pos0 + R + 3;
  Buffer<int> sel(hsel), nsel(hnsel);
  Buffer<__half> ck(Half(Random((size_t)ctx * 512, 1.f, 35)));
  Buffer<__half> cv(Half(Random((size_t)ctx * 512, .4f, 36)));
  Buffer<__half> qhi(Half(Random((size_t)R * kQsaOutWidth, .4f, 31)));
  Buffer<float> context((size_t)R * kQsaOutWidth), gates(Random((size_t)R * kQHeads * 512, 1.f, 33));
  std::vector<float> suh_values = Random(kQsaOutWidth, .3f, 34);
  for (auto& v : suh_values) v += 1.f;
  Buffer<__half> suh(Half(suh_values)), xh((size_t)R * kQsaOutWidth);
  QsaArgs a{};
  a.c.k = ck.p; a.c.v = cv.p; a.sel = sel.p; a.nsel = nsel.p; a.pos0 = pos0; a.R = R;
  a.q = gates.p; a.suh_o = null_suh ? nullptr : suh.p; a.xh_o = xh.p;
  QsaPrefill f{a, context.p, qhi.p, nullptr};
  const int tiles = (R + kUnionRows - 1) / kUnionRows;
  Buffer<int> ulist(QsaUnionListInts(R)), ucount(tiles);
  QsaUnion u{ulist.p, ucount.p};

  context.Zero(); xh.Zero();
  LaunchQsaUnionBuild<kUnionRows>(a, u);
  QsaUnionFlashKernel<false><<<dim3(tiles, 2), 256>>>(f, u);
  QsaPrefillGateKernel<<<dim3(kQHeads, R), 256>>>(f);
  CheckLaunch();
  const auto c0 = context.Get();
  const auto x0 = xh.Get();

  HIP_OK(hipMemset(context.p, 0x7f, context.n * sizeof(float)));
  LaunchQsaUnionFlash(f, u);
  CheckLaunch();
  const bool context_same = Same(context.Get(), c0);
  HIP_OK(hipMemset(xh.p, 0x7f, xh.n * sizeof(__half)));
  LaunchQsaUnionFlashGate(f, u);
  CheckLaunch();
  const bool xh_same = Same(xh.Get(), x0);
  if (!context_same || !xh_same) {
    std::fprintf(stderr, "FAIL: pos0=%d R=%d null_suh=%d context=%d xh=%d\n", pos0, R, null_suh, context_same, xh_same);
    std::exit(1);
  }
  // Check 8-row 8-wave union flash parity against the 4-row reference (dense, sparse, non-multiple-of-8 tails).
  QsaPrefill f8 = f;
  f8.allow_union8 = true;
  HIP_OK(hipMemset(context.p, 0x7f, context.n * sizeof(float)));
  LaunchQsaUnionFlash(f8, u);
  CheckLaunch();
  const float c8_err = MaxAbsDiff(context.Get(), c0);
  HIP_OK(hipMemset(xh.p, 0x7f, xh.n * sizeof(__half)));
  LaunchQsaUnionFlashGate(f8, u);
  CheckLaunch();
  const float x8_err = MaxAbsDiffHalf(xh.Get(), x0);
  const float c8_lim = R <= kUnionRows ? 0.f : 1e-4f;
  const float x8_lim = R <= kUnionRows ? 0.f : 5e-3f;
  if (!(c8_err <= c8_lim) || !(x8_err <= x8_lim)) {
    std::fprintf(stderr, "FAIL union8: pos0=%d R=%d null_suh=%d ctx_err=%.6g xh_err=%.6g\n",
                 pos0, R, null_suh, c8_err, x8_err);
    std::exit(1);
  }
  std::printf("PASS: union flash pos0=%d R=%d null_suh=%d (union8 ctx_err=%.3g xh_err=%.3g)\n",
              pos0, R, null_suh, c8_err, x8_err);
}
}  // namespace

int main() {
  if (setenv("HSA_USERPTR_FOR_PAGED_MEM", "0", 0) != 0) return 2;
  for (int end : {64, 4096, 32768, 196096, 196097, 262144, 524288, 1048576}) {
    CheckBuilder<4>(end);
    CheckBuilder<8>(end);
  }
  Check(0, 1);
  Check(0, 2048);
  Check(1, 5);
  Check(2040, 37);
  Check(4093, 2047);
  Check(30720, 2048);
  Check(65531, 1031);
#ifdef QWEN4_MODEL_TARGET
  // Explicit 8-row boundary, dense->sparse transition, non-multiple-of-8 tail, and FP8 (!suh_o) coverage.
  Check(0, 8);
  Check(3, 9);
  Check(2045, 13);
  Check(8191, 255);
  Check(4093, 37, true);
#endif
  std::printf("PASS: qsa_union_flash_test\n");
}
