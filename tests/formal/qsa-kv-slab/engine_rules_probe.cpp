// Platform-rules verification probe for Formal Verification #4 (qsa-kv-slab).
// Checks every pure rule and layout invariant assumed by qsaKvSlab.qnt directly against the real
// C++ headers (fixed_state.h, gdn_pend.h, spec_span.h, qwen4_kv_pool.h, kv_page_pool.h,
// cache_storage.h, prefill_batch_plan.h, retained_prefix.h). CPU-only, ASan+UBSan clean.
#include "../../../engine/gfx1151/limits.h"
#include "../../../engine/layers/cache_storage.h"
#include "../../../engine/layers/gdn_pend.h"
#include "../../../engine/model/flashnext/fixed_state.h"
#include "../../../engine/runtime/kv_page_pool.h"
#include "../../../engine/runtime/qwen4_kv_pool.h"
#include "../../../engine/runtime/retained_prefix.h"
#include "../../../engine/runtime/spec_span.h"
#include "../../../engine/serve/prefill_batch_plan.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>
#include <string>
#include <vector>

using namespace crucible;

namespace {

#define PROBE_CHECK(cond)                                                                          \
  do {                                                                                             \
    if (!(cond)) {                                                                                 \
      std::fprintf(stderr, "PROBE FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                   \
      std::exit(1);                                                                                \
    }                                                                                              \
  } while (0)

int ModelPendingGdnFoldRows(size_t ret_len, size_t committed, size_t window_start, size_t pending,
                            size_t hist_size, size_t token_pos, int max_pend_rows) {
  constexpr size_t kPage = 64;
  constexpr size_t kMaxR = 8;
  constexpr size_t kPleSafe = 7;
  constexpr size_t kGdnSafe = 13;
  if (token_pos == 0 || (token_pos % kPage) != 0) return -1;
  if (hist_size != ret_len || committed > ret_len || window_start > committed) return -1;
  if (token_pos < committed || token_pos > ret_len) return -1;
  const size_t fold_rows = token_pos - committed;
  if (fold_rows > pending || max_pend_rows < 0 || fold_rows > size_t(max_pend_rows)) return -1;
  const size_t forward_rows = (committed - window_start) + pending;
  const size_t ple_end = (forward_rows <= kMaxR)
                             ? (window_start + forward_rows)
                             : std::max(window_start + kMaxR, ret_len);
  const bool ple_unsafe = ple_end > token_pos && (ple_end - token_pos) > kPleSafe;
  const size_t ghist_end = (forward_rows <= kGdnSafe)
                               ? (window_start + forward_rows)
                               : std::max(window_start + kGdnSafe, ret_len);
  const bool ghist_unsafe = ghist_end > token_pos && (ghist_end - token_pos) > kGdnSafe;
  if (ple_unsafe || ghist_unsafe) return -1;
  return static_cast<int>(fold_rows);
}

int ModelPagedPrefillCut(size_t cursor, int rows, size_t prompt_len, std::string_view cache_ctrl,
                         bool exact_mode) {
  constexpr size_t kPage = 64;
  constexpr size_t kMaxR = 8;
  if (rows <= 0 || cursor >= prompt_len || exact_mode || cache_ctrl != "auto") return rows;
  const size_t chunk_end = cursor + size_t(rows);
  if (chunk_end == prompt_len && (prompt_len % kPage) != 0) {
    size_t tail_cut = (prompt_len / kPage) * kPage;
    if (prompt_len - tail_cut <= kMaxR) {
      tail_cut = tail_cut >= kPage ? tail_cut - kPage : 0;
    }
    if (tail_cut > cursor && (tail_cut - cursor) >= kPage && (prompt_len - tail_cut) > kMaxR) {
      return static_cast<int>(tail_cut - cursor);
    }
  }
  return rows;
}

void ProbeFixedSlabLayoutAndSpanPendRow() {
  std::vector<int> gdn_layers;
  for (int l = 0; l < kLayers; ++l) {
    if ((l + 1) % kQsaPeriod != 0) gdn_layers.push_back(l);
  }
  PROBE_CHECK(gdn_layers.size() == 36);

  for (int pend_rows : {kMaxRows, kSpecSpanMax}) {
    const size_t pend_bytes = size_t(pend_rows) * kGdnHeads * kGdnPendFloats * sizeof(float);
    const FixedStateSlabPlan plan = PlanFixedStateSlab(gdn_layers, pend_bytes);
    PROBE_CHECK(plan.layers.size() == 36);
    PROBE_CHECK((plan.total_bytes % kFixedStateSlabAlign) == 0);
    PROBE_CHECK((plan.ple_ring % kFixedStateSlabAlign) == 0);
    PROBE_CHECK(plan.ple_ring + kPleRingBytes <= plan.total_bytes);
    // PlanFixedStateSlab groups all gstates, then all ghists, then all gpends, then ple_ring (fixed_state.h).
    std::vector<std::pair<size_t, size_t>> spans;
    spans.reserve(plan.layers.size() * 3 + 1);
    for (const auto& lo : plan.layers) {
      PROBE_CHECK((lo.gstate % kFixedStateSlabAlign) == 0);
      PROBE_CHECK((lo.ghist % kFixedStateSlabAlign) == 0);
      PROBE_CHECK((lo.gpend % kFixedStateSlabAlign) == 0);
      spans.push_back({lo.gstate, lo.gstate + kGdnStateBytes});
      spans.push_back({lo.ghist, lo.ghist + kGdnHistBytes});
      spans.push_back({lo.gpend, lo.gpend + pend_bytes});
    }
    spans.push_back({plan.ple_ring, plan.ple_ring + kPleRingBytes});
    std::sort(spans.begin(), spans.end());
    for (size_t i = 0; i < spans.size(); ++i) {
      PROBE_CHECK(spans[i].second <= plan.total_bytes);
      if (i > 0) PROBE_CHECK(spans[i].first >= spans[i - 1].second);
    }
  }

  // SpanPendRow injectivity across all (head, row) for 16-row two-bank layout.
  std::set<int> seen;
  for (int row = 0; row < kSpecSpanMax; ++row) {
    int max_slot = -1;
    for (int h = 0; h < kGdnHeads; ++h) {
      const int slot = SpanPendRow(kGdnHeads, h, row);
      if (row < kMaxRows) {
        PROBE_CHECK(slot == h * kMaxRows + row);
      } else {
        PROBE_CHECK(slot >= kGdnHeads * kMaxRows && slot < kGdnHeads * kSpecSpanMax);
      }
      PROBE_CHECK(seen.insert(slot).second);
      max_slot = std::max(max_slot, slot);
    }
    PROBE_CHECK(static_cast<int>(SpanPendRow(kGdnHeads, kGdnHeads - 1, row)) == max_slot);
  }
  PROBE_CHECK(seen.size() == size_t(kGdnHeads * kSpecSpanMax));
}

void ProbePendingGdnFoldRulesAndGhistDominance() {
  size_t checked = 0;
  size_t accepted = 0;
  for (size_t w = 48; w <= 64; ++w) {
    for (size_t commit = 1; commit <= 16; ++commit) {
      for (size_t pend = 0; pend <= 16; ++pend) {
        if (commit + pend > 16) continue;
        const size_t c = w + commit;
        for (size_t l = c; l <= c + pend; ++l) {
          const std::array<size_t, 4> fields{l, c, w, pend};
          const int got = PendingGdnFoldRowsForCheckpoint(fields, l, 64, kSpecSpanMax, kKvPageTokens);
          const int expect = ModelPendingGdnFoldRows(l, c, w, pend, l, 64, kSpecSpanMax);
          PROBE_CHECK(got == expect);
          ++checked;

          // Verify algebraic dominance: whenever ple_unsafe is false, ghist_unsafe is also false.
          if (64 >= c && 64 <= l && (64 - c) <= pend) {
            const size_t fwd = commit + pend;
            const size_t ple_end = (fwd <= 8) ? (w + fwd) : std::max(w + 8, l);
            const size_t ghist_end = (fwd <= 13) ? (w + fwd) : std::max(w + 13, l);
            const bool ple_unsafe = ple_end > 64 && (ple_end - 64) > 7;
            const bool ghist_unsafe = ghist_end > 64 && (ghist_end - 64) > 13;
            if (!ple_unsafe) PROBE_CHECK(!ghist_unsafe);
          }

          // Simulate exact 16-slot ple_ring and ghist with side buffers and verify accepted folds
          // preserve all 9 PLE prior rows [55..63] and all 3 GDN prior rows [61..63].
          if (got >= 0) {
            ++accepted;
            std::array<int, 16> ple_ring{}, ghist_ring{};
            ple_ring.fill(-1);
            ghist_ring.fill(-1);
            for (size_t p = 0; p < w; ++p) {
              ple_ring[p & 15] = static_cast<int>(p);
              ghist_ring[p & 15] = static_cast<int>(p);
            }
            const size_t fwd = commit + pend;
            const size_t ple_direct = std::min<size_t>(fwd, 8);
            const size_t gdn_direct = std::min<size_t>(fwd, 13);
            for (size_t r = 0; r < ple_direct; ++r) {
              const size_t p = w + r;
              ple_ring[p & 15] = (p < l) ? static_cast<int>(p) : -999;
            }
            for (size_t r = 0; r < gdn_direct; ++r) {
              const size_t p = w + r;
              ghist_ring[p & 15] = (p < l) ? static_cast<int>(p) : -999;
            }
            // Settle side buffers for kept rows up to l.
            const int kept = static_cast<int>(l - w);
            const int ple_keep = PleSideKeep(static_cast<int>(fwd), kept);
            for (int j = 0; j < ple_keep; ++j) {
              const size_t p = w + 8 + size_t(j);
              ple_ring[p & 15] = static_cast<int>(p);
            }
            const int gdn_keep = GdnSideKeep(static_cast<int>(fwd), kept);
            for (int j = 0; j < gdn_keep; ++j) {
              const size_t p = w + 13 + size_t(j);
              ghist_ring[p & 15] = static_cast<int>(p);
            }
            for (size_t k = 1; k <= 9; ++k) {
              const size_t src = 64 - k;
              PROBE_CHECK(ple_ring[src & 15] == static_cast<int>(src));
            }
            for (size_t k = 1; k <= 3; ++k) {
              const size_t src = 64 - k;
              PROBE_CHECK(ghist_ring[src & 15] == static_cast<int>(src));
            }
          }
        }
      }
    }
  }
  PROBE_CHECK(checked > 10000 && accepted > 1000);
  std::printf("  [ok] PendingGdnFoldRowsForCheckpoint sweep: %zu checked, %zu accepted, 0 ring conflicts\n",
              checked, accepted);
}

void ProbeFoldFixedSlabPendingGdnParity() {
  // Single-layer slab plan with 16-row pending buffer to test both bank 0 (0..7) and bank 1 (8..15).
  const std::vector<int> layers{0};
  const size_t pend_bytes_16 = size_t(kSpecSpanMax) * kGdnHeads * kGdnPendFloats * sizeof(float);
  const size_t pend_bytes_8 = size_t(kMaxRows) * kGdnHeads * kGdnPendFloats * sizeof(float);
  const FixedStateSlabPlan plan16 = PlanFixedStateSlab(layers, pend_bytes_16);
  const FixedStateSlabPlan plan8 = PlanFixedStateSlab(layers, pend_bytes_8);

  // Verify out-of-bounds rejection when folding 9 rows on an 8-row slab.
  std::vector<uint8_t> buf8(plan8.total_bytes, 0);
  PROBE_CHECK(!FoldFixedSlabPendingGdn(buf8.data(), buf8.size(), plan8, 9, false));
  PROBE_CHECK(FoldFixedSlabPendingGdn(buf8.data(), buf8.size(), plan8, 8, false));

  // Verify exact FP32 and BF16 parity on a 12-row fold crossing bank 0 -> bank 1.
  for (bool round_bf16 : {false, true}) {
    std::vector<uint8_t> buf(plan16.total_bytes, 0);
    auto* gstate = reinterpret_cast<float*>(buf.data() + plan16.layers[0].gstate);
    auto* gpend = reinterpret_cast<float*>(buf.data() + plan16.layers[0].gpend);

    // Seed head 0 state and 12 pending rows.
    std::vector<float> ref_s(size_t(kGdnDim) * kGdnDim, 0.0f);
    for (int i = 0; i < kGdnDim; ++i) {
      const float val = 0.01f * float((i % 7) - 3);
      gstate[i * kGdnDim + i] = val;
      ref_s[size_t(i) * kGdnDim + size_t(i)] = val;
    }
    constexpr int kFoldRows = 12;
    for (int row = 0; row < kFoldRows; ++row) {
      const int slot = SpanPendRow(kGdnHeads, 0, row);
      float* pe = gpend + size_t(slot) * kGdnPendFloats;
      for (int i = 0; i < kGdnDim; ++i) {
        pe[i] = 0.02f * float(((i + row) % 5) - 2);
        pe[kGdnDim + i] = 0.03f * float(((i * 3 + row) % 5) - 2);
      }
      pe[2 * kGdnDim] = 0.95f - 0.02f * float(row);
      pe[2 * kGdnDim + 1] = 0.25f;

      // Reference update on ref_s (pe[2*kGdnDim] is already the scalar decay factor).
      const float dec = pe[2 * kGdnDim];
      const float beta = pe[2 * kGdnDim + 1];
      for (int j = 0; j < kGdnDim; ++j) {
        double pred = 0.0;
        for (int i = 0; i < kGdnDim; ++i) {
          ref_s[size_t(i) * kGdnDim + size_t(j)] *= dec;
          pred += double(ref_s[size_t(i) * kGdnDim + size_t(j)]) * double(pe[i]);
        }
        const float delta = (pe[kGdnDim + j] - static_cast<float>(pred)) * beta;
        for (int i = 0; i < kGdnDim; ++i) {
          float updated = ref_s[size_t(i) * kGdnDim + size_t(j)] + pe[i] * delta;
          if (round_bf16) updated = RoundBf16RneHost(updated);
          ref_s[size_t(i) * kGdnDim + size_t(j)] = updated;
        }
      }
    }
    PROBE_CHECK(FoldFixedSlabPendingGdn(buf.data(), buf.size(), plan16, kFoldRows, round_bf16));
    double max_err = 0.0;
    for (size_t idx = 0; idx < ref_s.size(); ++idx) {
      max_err = std::max(max_err, std::abs(double(gstate[idx]) - double(ref_s[idx])));
    }
    PROBE_CHECK(max_err < 1e-5);
  }
  std::printf("  [ok] FoldFixedSlabPendingGdn two-bank (12-row) FP32 & BF16 parity + OOB rejection\n");
}

void ProbeSpecSideAndOverflowAndPrefillCut() {
  for (int r = 0; r <= kSpecSpanMax; ++r) {
    for (int k = 0; k <= r; ++k) {
      PROBE_CHECK(PleSideKeep(r, k) == (k > 8 ? k - 8 : 0));
      PROBE_CHECK(GdnSideKeep(r, k) == (k > 13 ? k - 13 : 0));
      PROBE_CHECK(QsaRawSideKeep(r, k) == (k > 13 ? k - 13 : 0));
    }
  }
  for (size_t prev = 0; prev <= 192; ++prev) {
    for (size_t com = 0; com <= 16; ++com) {
      const int got = QsaOverflowRowsToPromote(prev, com);
      const size_t pp = KvPagePool::PagesForTokens(prev);
      const size_t np = KvPagePool::PagesForTokens(prev + com);
      const int expect = (com == 0 || np <= pp || prev + com <= pp * 64)
                             ? 0
                             : static_cast<int>(std::min<size_t>((prev + com) - pp * 64, 64));
      PROBE_CHECK(got == expect);
    }
  }
  // QsaFlatPrefix contiguity rules.
  const std::vector<int32_t> contig{0, 1, 2};
  const std::vector<int32_t> non_contig{0, 2};
  const std::vector<int32_t> cross_seg{255, (1 << kQsaSegShift) | 0};
  PROBE_CHECK(QsaFlatPrefix(contig, 192));
  PROBE_CHECK(!QsaFlatPrefix(non_contig, 128));
  PROBE_CHECK(!QsaFlatPrefix(cross_seg, 128));

  // Single-stream PagedPrefillCut parity with model across all prompt lengths 1..256.
  for (size_t plen = 1; plen <= 256; ++plen) {
    for (size_t cur : {size_t(0), size_t(64), size_t(128)}) {
      if (cur >= plen) continue;
      for (bool exact : {false, true}) {
        for (const char* cc : {"auto", "refresh", "bypass"}) {
          const int rows = static_cast<int>(plen - cur);
          const int got = PagedPrefillCut(cur, rows, plen, 0, {}, {}, 0, cc, exact, kKvPageTokens);
          const int expect = ModelPagedPrefillCut(cur, rows, plen, cc, exact);
          PROBE_CHECK(got == expect);
        }
      }
    }
  }
  std::printf("  [ok] SpecSideKeep, QsaOverflowRowsToPromote, QsaFlatPrefix, and PagedPrefillCut parity\n");
}

void ProbeKvPagePoolPlatformRules() {
  for (size_t n = 0; n <= 300; ++n) {
    const size_t expect = (n == 0) ? 0 : (n - 1) / 64 + 1;
    PROBE_CHECK(KvPagePool::PagesForTokens(n) == expect);
  }
  KvPagePoolConfig cfg{};
  cfg.pages_per_segment = 2;
  cfg.min_segments = 1;
  cfg.max_segments = 2;
  cfg.max_active_sequences = 2;
  cfg.page_bytes = 4096;
  KvPagePool pool(cfg);
  pool.CheckInvariants();
  PROBE_CHECK(pool.AllocatableFreePages() == 2);
  auto seg1 = pool.ExpandSegment();
  PROBE_CHECK(seg1.has_value() && *seg1 == 1);
  PROBE_CHECK(pool.AllocatableFreePages() == 4);
  pool.CheckInvariants();
  std::printf("  [ok] KvPagePool platform rules (PagesForTokens, ExpandSegment, CheckInvariants)\n");
}

}  // namespace

int main() {
  std::printf("Running QSA KV slab platform-rules probe...\n");
  ProbeFixedSlabLayoutAndSpanPendRow();
  ProbePendingGdnFoldRulesAndGhistDominance();
  ProbeFoldFixedSlabPendingGdnParity();
  ProbeSpecSideAndOverflowAndPrefillCut();
  ProbeKvPagePoolPlatformRules();
  std::printf("ALL PLATFORM RULES VERIFIED.\n");
  return 0;
}
