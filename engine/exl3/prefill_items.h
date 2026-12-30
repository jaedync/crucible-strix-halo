// Input-transform item arithmetic shared by the prefill kernels and the CPU tests.
#pragma once

#ifdef __HIPCC__
#define PREFILL_ITEMS_HD __host__ __device__
#else
#define PREFILL_ITEMS_HD
#endif
#include <algorithm>
#include <cassert>
#include <cstdlib>
#include <vector>

namespace crucible {
// Item w of the list that PrefillLinear::Build wrote for jobs of R rows and I
// columns each: jobs in order, rows in order, then 128-column blocks.
struct PrefillInIndex { int job, r, blk; };
PREFILL_ITEMS_HD inline PrefillInIndex PrefillInItemAt(int R, int I, int w) {
  const int blocks = I / 128, per = R * blocks;
  const int j = w / per, rem = w - j * per;
  return {j, rem / blocks, rem % blocks};
}

// Fused output-kernel classes of a packed prefill group of n jobs with EXL3
// widths K. The fused kernels take K3..5 or K6 jobs, not both (a K6 branch
// next to K3..5 makes that code spill), so a mixed group (the 4.05 QSA input:
// q, k, v K6, the indexer K4) runs as two fused launches (split).
// fusable: packed and every O % 128 == 0.
struct PrefillFusedClasses { bool fused, k6, split; };
PREFILL_ITEMS_HD inline PrefillFusedClasses PrefillFusedClassesOf(const int* K, int n, bool fusable) {
  int six = 0;
  for (int i = 0; i < n; ++i) six += K[i] == 6;
  if (!fusable) return {false, false, false};
  return {true, six == n, six > 0 && six < n};
}

// Class of a width for the wide-mixed item runs below: K6 first, then the
// K3..5 run (the non-k6 fused kernel takes per-item widths), then K7, then K8.
PREFILL_ITEMS_HD inline int PrefillClassRank(int K) {
  assert(K >= 3 && K <= 8);
  if (K < 3 || K > 8) std::abort();  // NDEBUG builds must not index past cnt[4]/pos[4]
  return K == 6 ? 0 : (K >= 7 ? K - 5 : 1);
}

// One fused launch's item range of a wide-mixed fused group: k is 6, 0 for
// the K3..5 run, 7 or 8.
struct PrefillClassRun { int k, off, count; };

// Item indices of count items with widths item_k, bucketed by PrefillClassRank
// (runs in rank order, item order inside a run). runs[0..3] gets the four
// ranges (an empty one has count 0); the caller launches the non-empty ones.
// The bucket order does not change any output: items are disjoint tiles.
inline std::vector<int> PrefillClassRuns(const int* item_k, int count, PrefillClassRun runs[4]) {
  int cnt[4] = {0, 0, 0, 0};
  for (int i = 0; i < count; ++i) ++cnt[PrefillClassRank(item_k[i])];
  int off[4];
  off[0] = 0;
  for (int r = 1; r < 4; ++r) off[r] = off[r - 1] + cnt[r - 1];
  const int k_of[4] = {6, 0, 7, 8};
  for (int r = 0; r < 4; ++r) runs[r] = {k_of[r], off[r], cnt[r]};
  std::vector<int> perm(count), pos(off, off + 4);
  for (int i = 0; i < count; ++i) perm[pos[PrefillClassRank(item_k[i])]++] = i;
  return perm;
}

// A fused packed GEMM group needs packed activations and every output width
// a multiple of 16 * kFusedWaves (kPrefillFusedOutAlign keeps the constant
// here in sync with prefill_linear.h). A group that cannot fuse cannot carry
// the wide K7 and K8 classes: only the fused kernel implements them.
constexpr int kPrefillFusedOutAlign = 128;
inline bool PrefillGroupFusable(bool packed, const int* outs, int n) {
  if (!packed) return false;
  for (int i = 0; i < n; ++i) if (outs[i] % kPrefillFusedOutAlign != 0) return false;
  return true;
}

// One block covers every row of these short front-order projections. Smaller tiles
// avoid computing padded rows. A second row block would reuse the same weights.
constexpr int PrefillStreamTile(int kw, bool front, int rm, int rows) {
  if (kw != 8 || !front || rm != 8 || rows <= 8 || rows > 64) return 0;
  return rows <= 32 ? 2 : 4;
}

// The width of a fused group with K7 or K8 jobs (the h6_ng8 packs). Those groups run
// PrefillGemmOutWideKernel, one width per launch: 7 or 8 when every job has that width, 0 when no
// job is wider than K6, -1 when a K7 or K8 job shares the group with another width.
PREFILL_ITEMS_HD inline int PrefillWideKOf(const int* K, int n) {
  int wide = 0, other = 0;
  for (int i = 0; i < n; ++i) {
    if (K[i] == 7 || K[i] == 8) {
      if (wide && wide != K[i]) return -1;
      wide = K[i];
    } else {
      ++other;
    }
  }
  return wide && other ? -1 : wide;
}

// Items of the half prefill GEMM (prefill_half.h), 128 rows x 128 columns each: groups of G row
// blocks; inside a group every column block of every job, and for each the group's row blocks.
// Blocks in flight then share B in L2 and the group's A rows stay in the MALL. The order does not
// change any output. M[j], O[j]: rows and columns of job j (O % 128 == 0).
struct PrefillHalfItem { int job, m0, b0; };  // b0 in 16-column tiles
inline std::vector<PrefillHalfItem> PrefillHalfItemsOf(const int* M, const int* O, int n, int G) {
  std::vector<PrefillHalfItem> v;
  int rows = 0;
  for (int j = 0; j < n; ++j) rows = std::max(rows, M[j]);
  for (int g0 = 0; g0 < rows; g0 += 128 * G)
    for (int j = 0; j < n; ++j)
      for (int b = 0; b < O[j] / 16; b += 8)
        for (int m = g0; m < std::min(g0 + 128 * G, M[j]); m += 128) v.push_back({j, m, b});
  return v;
}

// Half-path row floor and supported EXL3 widths (prefill_half.h / PrefillLinear::BuildHalf).
// Qwen4 dense matrices are 36% smaller than Flash-Next (hidden 2048 vs 2560), so decode-once FP16 GEMM wins
// from 1,024 rows and also covers K7/K8 dense projections (5.05 / h6_ng8 packs). Flash-Next stays unchanged.
#ifdef QWEN4_MODEL_TARGET
constexpr int kPrefillHalfMinRows = 1024;
constexpr bool PrefillHalfWidthSupported(int K) { return K >= 3 && K <= 8; }
constexpr int PrefillMoeRowTiles(int R) { return R >= 1024 ? 6 : (R >= 512 ? 4 : 2); }
#else
constexpr int kPrefillHalfMinRows = 1024;
constexpr bool PrefillHalfWidthSupported(int K) { return K >= 3 && K <= 6; }
constexpr int PrefillMoeRowTiles(int R) { return R >= 1024 ? 6 : (R >= 512 ? 4 : 2); }
#endif
constexpr bool PrefillHalfGroupAllowed(bool has_dst, bool fused, int wide) {
  return has_dst && fused && (wide == 0 || PrefillHalfWidthSupported(wide));
}

// Boundary rows of a 128-row HalfGemmOut tile [m0, min(m0+128, R)) that must still be written
// to qkv_[0..4095] when streaming GdnPrepEpi computes conv1d+SiLU+L2-norm in LDS:
// - First 4 rows of the tile (m0..m0+3): read by this tile's GdnLanesPrepQkKernel halo block (u=0..3).
// - Last 3 rows of the tile (m0+125..m0+127): read as taps -3..-1 by the next 128-row tile's halo block.
// - Last 16 rows of each 2,048-row core part (or R): read by GdnPrefillHistoryKernel.
// - Last 16 rows before an interior pre-cut (cut > 0): read by GdnPrefillHistoryKernel at the cut.
PREFILL_ITEMS_HD inline bool GdnNeedRawQkStore(int m0, int row, int R, int cut = 0) {
  if (row - m0 < 4) return true;
  if (m0 + 128 - row <= 3) return true;
  const int part_end = ((row & ~2047) + 2048 < R) ? ((row & ~2047) + 2048) : R;
  if (row >= part_end - 16) return true;
  if (cut > 0 && row >= cut - 16 && row < cut) return true;
  return false;
}
}  // namespace crucible
