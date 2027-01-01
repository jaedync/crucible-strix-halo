// Host C++20 ASan+UBSan unit & property tests for MoeSgStageKernel<1..8> (moe_sg_stage.h, moe_b128_switch.h,
// moe_chunk_map.h): routing dedup, row packing, SgXStage vs SgX LDS layout bit-exactness, wave-claimed work-item
// scheduling, deterministic combine-block arrival counters, LookaheadHold bounds, and K-pair / runtime fallbacks.
// Compiles under both -DQWEN4_MODEL_TARGET=1 and Flash-Next (-UQWEN4_MODEL_TARGET).
#include "../engine/layers/moe_b128_switch.h"
#include "../engine/layers/moe_chunk_map.h"
#include "../engine/layers/moe_routing_config.h"
#include "../engine/switches.h"

#include <algorithm>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <random>
#include <vector>

using namespace crucible;

namespace {

// Reference SgX<N> LDS store for one 4-tile step (64 packed halves = 32 dwords per row) into slot[0..N*32).
void SimulateSgXStore(const std::vector<uint32_t>& xh_step_dwords, int N, int rows, std::vector<uint32_t>& slot) {
  slot.assign((size_t)N * 32, 0xdeadbeefu);
  const int NX = (N + 3) / 4;
  for (int lane = 0; lane < 32; ++lane) {
    const int so0 = (lane >> 3) * 32 + ((lane & 7) >> 1) * 2 + (lane & 1);
    for (int i = 0; i < NX; ++i) {
      const int row = 4 * i + (lane >> 3);
      uint32_t d[4] = {0u, 0u, 0u, 0u};
      if (row < rows) {
        const int base = row * 32 + 4 * (lane & 7);
        for (int k = 0; k < 4; ++k) d[k] = xh_step_dwords[(size_t)base + k];
      }
      if (row < N) {
        const size_t p = (size_t)128 * i + so0;
        slot[p + 0] = d[0];
        slot[p + 8] = d[1];
        slot[p + 16] = d[2];
        slot[p + 24] = d[3];
      }
    }
  }
}

// Simulated SgXStage<N> LDS store for one 128-element Hadamard block (64 dwords = 2 consecutive steps)
// using MoeSgStageLaneLds(lane), filling slot0 (even step) and slot1 (odd step) simultaneously.
void SimulateSgXStageStore(const std::vector<uint32_t>& xh_even_dwords, const std::vector<uint32_t>& xh_odd_dwords,
                           int N, int rows, std::vector<uint32_t>& xw) {
  xw.assign((size_t)2 * N * 32, 0xdeadbeefu);
  for (int lane = 0; lane < 32; ++lane) {
    const MoeSgStageLdsMap m = MoeSgStageLaneLds(lane);
    const size_t sp_off = (size_t)m.step_slot * N * 32;
    for (int r = 0; r < N; ++r) {
      if (r < rows) {
        const auto& src = m.step_slot == 0 ? xh_even_dwords : xh_odd_dwords;
        // Lane L in [0..15] (or [16..31]) holds elements 4*(L&15) + [0..3] = dwords 2*(L&15) and 2*(L&15) + 1.
        const size_t base = (size_t)r * 32 + 2 * (lane & 15);
        xw[sp_off + (size_t)r * 32 + m.off0] = src[base + 0];
        xw[sp_off + (size_t)r * 32 + m.off1] = src[base + 1];
      } else {
        xw[sp_off + (size_t)r * 32 + m.off0] = 0u;
        xw[sp_off + (size_t)r * 32 + m.off1] = 0u;
      }
    }
  }
}

void TestSgXStageLdsExactParity() {
  std::mt19937 rng(0x44700001u);
  for (int N = 1; N <= kMoeSgStageMaxR; ++N) {
    for (int rows = 1; rows <= N; ++rows) {
      std::vector<uint32_t> even_dw((size_t)rows * 32), odd_dw((size_t)rows * 32);
      for (size_t i = 0; i < even_dw.size(); ++i) {
        even_dw[i] = 0x10000000u | (uint32_t)i;
        odd_dw[i] = 0x20000000u | (uint32_t)i;
      }
      std::vector<uint32_t> ref0, ref1, staged;
      SimulateSgXStore(even_dw, N, rows, ref0);
      SimulateSgXStore(odd_dw, N, rows, ref1);
      SimulateSgXStageStore(even_dw, odd_dw, N, rows, staged);

      // Every single dword of both even (slot 0) and odd (slot 1) buffers must match bit-for-bit.
      for (int i = 0; i < N * 32; ++i) {
        assert(staged[(size_t)i] == ref0[(size_t)i]);
        assert(staged[(size_t)N * 32 + i] == ref1[(size_t)i]);
      }

      // Also verify MoeSgUnitK4's LDS read addresses recover exact (tile g, q) pairs for every lane & row.
      for (int s = 0; s < 2; ++s) {
        const auto& src = s == 0 ? even_dw : odd_dw;
        for (int lane = 0; lane < 32; ++lane) {
          const int e = lane >> 3;
          const size_t xsl = (size_t)s * N * 32 + e * 8;
          for (int r = 0; r < N; ++r) {
            for (int g = 0; g < 4; ++g) {
              const uint32_t got_a = staged[xsl + (size_t)r * 32 + 2 * g];
              const uint32_t got_b = staged[xsl + (size_t)r * 32 + 2 * g + 1];
              const uint32_t exp_a = r < rows ? src[(size_t)r * 32 + g * 8 + e] : 0u;
              const uint32_t exp_b = r < rows ? src[(size_t)r * 32 + g * 8 + 4 + e] : 0u;
              assert(got_a == exp_a && got_b == exp_b);
            }
          }
        }
      }

      // Also verify MoeSgUnitK6's LDS read addresses (q = lane & 3).
      for (int s = 0; s < 2; ++s) {
        const auto& src = s == 0 ? even_dw : odd_dw;
        for (int lane = 0; lane < 32; ++lane) {
          const int q = lane & 3;
          const size_t xsl = (size_t)s * N * 32 + q * 8;
          for (int r = 0; r < N; ++r) {
            for (int g = 0; g < 4; ++g) {
              const uint32_t got_a = staged[xsl + (size_t)r * 32 + 2 * g];
              const uint32_t got_b = staged[xsl + (size_t)r * 32 + 2 * g + 1];
              const uint32_t exp_a = r < rows ? src[(size_t)r * 32 + g * 8 + q] : 0u;
              const uint32_t exp_b = r < rows ? src[(size_t)r * 32 + g * 8 + 4 + q] : 0u;
              assert(got_a == exp_a && got_b == exp_b);
            }
          }
        }
      }
      (void)rng;
    }
  }
}

void CheckRouteDedupAndPack(int R, const std::vector<int>& sel) {
  const int slots = R * kTopK;
  assert((int)sel.size() == slots);

  // Reference sequential BuildMoeChunkMap.
  std::vector<int> seen(kExperts, -1);
  std::vector<int> ref_list(slots, -1), ref_count(slots, 0), ref_rows(slots * kMaxRows, -1);
  std::vector<int> ref_map(slots, -1), ref_mapj(slots, -1);
  const int ref_n =
      BuildMoeChunkMap(sel.data(), R, seen.data(), ref_list.data(), ref_count.data(), ref_rows.data(),
                       ref_map.data(), ref_mapj.data());
  assert(ref_n >= kTopK && ref_n <= slots);

  // Simulated MoeSgStagePrologue parallel slot math.
  std::vector<int> occ(slots, 0), map(slots, -1), mapj(slots, -1);
  std::vector<int> list(slots, -1), count(slots, 0), rows(slots * R, -1);
  std::vector<uint32_t> row_pack(slots, 0u);
  int n = 0;
  for (int t = 0; t < slots; ++t) occ[t] = MoeSlotOcc(sel.data(), t);
  for (int t = 0; t < slots; ++t) {
    const int u = MoeSlotJob(sel.data(), occ.data(), t);
    const int j = occ[t] % kMaxRows;
    map[t] = u;
    mapj[t] = j;
    rows[u * R + j] = t / kTopK;
    if (j == 0) {
      list[u] = sel[t];
      count[u] = MoeSlotCount(sel.data(), occ.data(), R, t);
      ++n;
    }
  }
  assert(n == ref_n);
  for (int t = 0; t < slots; ++t) {
    assert(map[t] == ref_map[t]);
    assert(mapj[t] == ref_mapj[t]);
  }
  int sum_rows = 0;
  for (int u = 0; u < n; ++u) {
    assert(list[u] == ref_list[u]);
    assert(count[u] == ref_count[u]);
    assert(count[u] >= 1 && count[u] <= R);
    sum_rows += count[u];
    row_pack[u] = MoeSgStagePackRows(&rows[u * R], count[u]);
    for (int j = 0; j < count[u]; ++j) {
      assert(rows[u * R + j] == ref_rows[u * kMaxRows + j]);
      assert(MoeSgStageUnpackRow(row_pack[u], j) == ref_rows[u * kMaxRows + j]);
      // Row order inside each unique expert job is strictly ascending.
      if (j > 0) assert(rows[u * R + j] > rows[u * R + j - 1]);
    }
  }
  assert(sum_rows == slots);
  // Shared expert mapping for R <= 8 always targets the lone shared chunk u = R * kTopK.
  for (int r = 0; r < R; ++r) {
    assert(MoeSharedJob(R, r) == R * kTopK);
    assert(MoeSharedRow(r) == r);
    assert(MoeSgStageUnpackRow(kMoeSgStageSharedRowPack, r) == r);
  }
}

void TestPackRowsUint8AllNibbles() {
  const uint8_t seq[8] = {0, 1, 2, 3, 4, 5, 6, 7};
  const uint8_t rev[8] = {7, 6, 5, 4, 3, 2, 1, 0};
  assert(MoeSgStagePackRows(seq, 8) == kMoeSgStageSharedRowPack);
  const uint32_t packed_rev = MoeSgStagePackRows(rev, 8);
  for (int i = 0; i < 8; ++i) assert(MoeSgStageUnpackRow(packed_rev, i) == 7 - i);
  // Extra elements past 8 are ignored without shift overflow.
  const uint8_t over[10] = {1, 3, 5, 7, 2, 4, 6, 0, 9, 9};
  const uint32_t packed_over = MoeSgStagePackRows(over, 10);
  for (int i = 0; i < 8; ++i) assert(MoeSgStageUnpackRow(packed_over, i) == int(over[i]));
}

void TestRoutingDedupAndPacking() {
  std::mt19937 rng(0x44700002u);
  // Deterministic edge cases for R = 1..8: all identical across rows, all disjoint across rows, partial overlap.
  for (int R = 1; R <= kMoeSgStageMaxR; ++R) {
    // Case 1: identical experts across all rows -> maximum dedup (n = kTopK, count[u] = R).
    std::vector<int> same(R * kTopK);
    for (int r = 0; r < R; ++r)
      for (int k = 0; k < kTopK; ++k) same[r * kTopK + k] = (k * 17 + 3) % kExperts;
    CheckRouteDedupAndPack(R, same);

    // Case 2: disjoint experts across all rows -> zero dedup (n = R * kTopK, count[u] = 1).
    std::vector<int> disj(R * kTopK);
    for (int i = 0; i < R * kTopK; ++i) disj[i] = i;
    CheckRouteDedupAndPack(R, disj);

    // Case 3: pathological all-NaN fallback produces distinct lane indices (0..kTopK-1) per row -> count[u] == R.
    std::vector<int> nan_fallback(R * kTopK);
    for (int r = 0; r < R; ++r)
      for (int k = 0; k < kTopK; ++k) nan_fallback[r * kTopK + k] = k;
    CheckRouteDedupAndPack(R, nan_fallback);

    // Case 4: randomized heavy-collision & sparse-collision fuzzing (200 trials per R).
    for (int trial = 0; trial < 200; ++trial) {
      const int pool_sz = (trial % 2 == 0) ? (kTopK + 4) : kExperts;
      std::vector<int> sel(R * kTopK);
      for (int r = 0; r < R; ++r) {
        std::vector<int> pool(pool_sz);
        std::iota(pool.begin(), pool.end(), 0);
        std::shuffle(pool.begin(), pool.end(), rng);
        for (int k = 0; k < kTopK; ++k) sel[r * kTopK + k] = pool[k];
      }
      CheckRouteDedupAndPack(R, sel);
    }
  }
}

void TestWorkItemScheduleAndCombineCounters() {
  constexpr MoeSgShape s = MoeSgModeShape(kMoeB128Stage);
  constexpr int CBG = 1, CBD = s.cbd;
  constexpr int kSgGuUnits = 2 * (kMoeInter / 16);
  constexpr int kSgDnUnits = kHidden / 16;
  constexpr int kSgMidBlocks = kMoeInter / 128;
  constexpr int kSgCombBlocks = kHidden / 128;
  constexpr int kSgJobWords = 8;
  constexpr int kSgCtlWords = 2 + kSgJobWords * (kPackedRows * kTopK + MoeSharedChunks(kPackedRows));
  constexpr int GU = kSgGuUnits / CBG, DN = kSgDnUnits / CBD, GB = 8 / CBG;
  static_assert(8 % CBD == 0 && kSgDnUnits % CBD == 0);

  std::mt19937 rng(0x44700003u);
  for (int R = 1; R <= kMoeSgStageMaxR; ++R) {
    const int U = R * kTopK, J = MoeExpertJobs(R), NS = J - U;
    assert(NS == 1);
    assert(2 + kSgJobWords * J + kSgCombBlocks <= kSgCtlWords);

    for (int n : {kTopK, std::min(U, kTopK + 5), U}) {
      const int nj = NS + n;
      const unsigned n_gu = (unsigned)nj * GU;
      const unsigned total = n_gu + (unsigned)nj * DN;
      // LookaheadHold ramp trigger (grid * 8 for grid = 50) must sit strictly inside total work units.
      assert(unsigned(s.grid * 8) < total);

      std::vector<int> gu_seen((size_t)J * 2 * (kMoeInter / 16), 0);
      std::vector<int> mid_cnt((size_t)J * kSgMidBlocks, 0);
      std::vector<int> mid_triggered((size_t)J * kSgMidBlocks, 0);
      std::vector<int> dn_seen((size_t)J * kSgDnUnits, 0);
      std::vector<int> dn_claims;
      dn_claims.reserve((size_t)nj * DN);

      // Phase 1 & 2: verify every gate/up and down claim covers every live job exactly once.
      for (unsigned c = 0; c < total; ++c) {
        const bool is_gu = c < n_gu;
        const unsigned cc = is_gu ? c : c - n_gu;
        const int li = (int)(cc / (is_gu ? GU : DN));
        const int k = (int)(cc - li * (is_gu ? GU : DN));
        const bool kShLast = (s.opt & 1) != 0;
        const int u = kShLast && !is_gu ? (li < n ? li : U + li - n) : (li < NS ? U + li : li - NS);
        assert((u >= 0 && u < n) || u == U);

        if (is_gu) {
          const int blk = k / (2 * GB);
          const int mat = (k / GB) % 2;
          const int cb = 8 * blk + CBG * (k % GB);
          assert(blk >= 0 && blk < kSgMidBlocks);
          assert(cb >= 0 && cb < kMoeInter / 16);
          const size_t idx = ((size_t)u * 2 + mat) * (kMoeInter / 16) + cb;
          assert(gu_seen[idx] == 0);
          gu_seen[idx] = 1;
          const int old = mid_cnt[(size_t)u * kSgMidBlocks + blk]++;
          if (old == 2 * GB - 1) mid_triggered[(size_t)u * kSgMidBlocks + blk]++;
        } else {
          const int cb = CBD * k;
          assert(cb >= 0 && cb + CBD <= kSgDnUnits);
          // Every down unit must belong strictly to one 128-col combine block.
          assert((cb >> 3) == ((cb + CBD - 1) >> 3));
          for (int b = 0; b < CBD; ++b) {
            const size_t idx = (size_t)u * kSgDnUnits + cb + b;
            assert(dn_seen[idx] == 0);
            dn_seen[idx] = 1;
          }
          dn_claims.push_back(cb >> 3);
        }
      }

      // Every live job had all gate/up blocks, all mid blocks triggered once, and all down columns written once.
      for (int u = 0; u < J; ++u) {
        const bool live = u < n || u == U;
        for (int m = 0; m < 2; ++m)
          for (int cb = 0; cb < kMoeInter / 16; ++cb)
            assert(gu_seen[((size_t)u * 2 + m) * (kMoeInter / 16) + cb] == (live ? 1 : 0));
        for (int blk = 0; blk < kSgMidBlocks; ++blk)
          assert(mid_triggered[(size_t)u * kSgMidBlocks + blk] == (live ? 1 : 0));
        for (int cb = 0; cb < kSgDnUnits; ++cb)
          assert(dn_seen[(size_t)u * kSgDnUnits + cb] == (live ? 1 : 0));
      }

      // Simulate adversarial random arrival orders of down units for combine arrival counters.
      const int target = MoeSgStageCombExpected(nj, CBD) - 1;
      for (int perm = 0; perm < 10; ++perm) {
        std::shuffle(dn_claims.begin(), dn_claims.end(), rng);
        std::vector<int> comb_cnt(kSgCombBlocks, 0), comb_fired(kSgCombBlocks, 0);
        for (int comb_blk : dn_claims) {
          const int old = comb_cnt[comb_blk]++;
          if (old == target) {
            // Must not fire until all expected down units for this block have arrived.
            assert(comb_cnt[comb_blk] == MoeSgStageCombExpected(nj, CBD));
            comb_fired[comb_blk]++;
          }
        }
        for (int b = 0; b < kSgCombBlocks; ++b) {
          assert(comb_cnt[b] == MoeSgStageCombExpected(nj, CBD));
          assert(comb_fired[b] == 1);
        }
      }
    }
  }
}

void TestEligibilityAndFallbacks() {
#ifdef QWEN4_MODEL_TARGET
  static_assert(kMoeSgStageMaxR == 4);
  static_assert(MoeSgStageGridCap(kMoeB128Stage, 1, 4, 6, false) == 52);
  static_assert(MoeSgStageGridCap(kMoeB128Stage, 1, 4, 6, true) == 40);
  static_assert(MoeSgStageGridCap(kMoeB128Stage, 1, 4, 8, false) == 40);
  static_assert(MoeSgStageGridCap(kMoeB128Stage, 2, 4, 6, false) == 50);
  static_assert(MoeSgStageGridCap(kMoeB128Hold, 1, 4, 6, false) == 40);
#else
  static_assert(kMoeSgStageMaxR == 5);
  static_assert(MoeSgStageGridCap(kMoeB128Stage, 1, 4, 6, false) == 50);
#endif
  // Clean stock EXL3 supported (kr, ks) pairs at R = 1..kMoeSgStageMaxR with mode 13 are eligible.
  const std::pair<int, int> supported_k[] = {{4, 6}, {4, 8}, {5, 8}, {6, 8}, {3, 7}, {35, 7}, {4, 7}};
  for (auto [kr, ks] : supported_k) {
    for (int r = 1; r <= kMoeSgStageMaxR; ++r) {
      assert(MoeSgStageEligible(kMoeB128Stage, r, kr, ks, 4, false, false, false, false, false, false, false));
      assert(MoeSgStageEligible(kMoeB128Stage, r, kr, ks, 4, false, false, false, false, false, false, false, kr));
      // Split-routed layers (kr != kr_dn) must never enter MoeSgStageKernel even when (kr, ks) is supported.
      const int diff_dn = kr == 5 ? 4 : 5;
      assert(!MoeSgStageEligible(kMoeB128Stage, r, kr, ks, 4, false, false, false, false, false, false, false, diff_dn));
    }
  }
  // Vemloir Flash-Next Split(3, 5, 8) and Split(35, 5, 8) never enter MoeSgStageKernel.
  for (int r = 1; r <= kMoeSgStageMaxR; ++r) {
    assert(!MoeSgStageEligible(kMoeB128Stage, r, 3, 8, 4, false, false, false, false, false, false, false, 5));
    assert(!MoeSgStageEligible(kMoeB128Stage, r, 35, 8, 4, false, false, false, false, false, false, false, 5));
  }
  // R outside 1..kMoeSgStageMaxR falls back to unfused MoeSgKernel.
  for (int r : {0, kMoeSgStageMaxR + 1, 9, 10, 12, 16, 32}) {
    for (auto [kr, ks] : supported_k) {
      assert(!MoeSgStageEligible(kMoeB128Stage, r, kr, ks, 4, false, false, false, false, false, false, false));
    }
  }
  // Modes other than 13 fall back cleanly (mode 12 -> unfused MoeSgKernel / legacy MoeStageKernel).
  for (int m : {0, 1, 2, 3, 12}) {
    assert(!MoeSgStageEligible(m, 1, 4, 6, 4, false, false, false, false, false, false, false));
    assert(!MoeSgStageEligible(m, 4, 5, 8, 4, false, false, false, false, false, false, false));
  }
  // Unsupported K pairs (3.05bpw K3/K5, 2.17/2.65bpw K2/K2.5/K3+K6, K4/K5, K25/K5) fall back cleanly.
  const std::pair<int, int> unsupported_k[] = {{3, 5}, {2, 6}, {25, 6}, {3, 6}, {35, 6}, {4, 5}, {25, 5}, {5, 6}};
  for (auto [kr, ks] : unsupported_k) {
    for (int r = 1; r <= kMoeSgStageMaxR; ++r) {
      assert(!MoeSgStageEligible(kMoeB128Stage, r, kr, ks, 4, false, false, false, false, false, false, false));
    }
  }
  // Non-default cache policy, FP8, diagnostic dumps/counts, loop adapter, nonfinite probe all fall back.
  // Ablation (abl_mlp = true) runs MoeSgStageKernel in store_y mode followed by AblateWriteMoe.
  assert(!MoeSgStageEligible(kMoeB128Stage, 2, 4, 6, 0, false, false, false, false, false, false, false));
  assert(!MoeSgStageEligible(kMoeB128Stage, 2, 4, 6, 4, true, false, false, false, false, false, false));
  assert(!MoeSgStageEligible(kMoeB128Stage, 2, 4, 6, 4, false, true, false, false, false, false, false));
  assert(!MoeSgStageEligible(kMoeB128Stage, 2, 4, 6, 4, false, false, true, false, false, false, false));
  assert(!MoeSgStageEligible(kMoeB128Stage, 2, 4, 6, 4, false, false, false, true, false, false, false));
  for (int r = 1; r <= kMoeSgStageMaxR; ++r) {
    assert(MoeSgStageEligible(kMoeB128Stage, r, 4, 6, 4, false, false, false, false, true, false, false));
    assert(MoeSgStageEligible(kMoeB128Stage, r, 5, 8, 4, false, false, false, false, true, false, false));
  }
  assert(!MoeSgStageEligible(kMoeB128Stage, 2, 4, 6, 4, false, false, false, false, false, true, false));
  assert(!MoeSgStageEligible(kMoeB128Stage, 2, 4, 6, 4, false, false, false, false, false, false, true));

  // qwen4-fn-02: -prime / runtime top_k override uses MoeSgStageKernel<1,...,DynK=true> at R = 1
  // across all supported EXL3 (kr, ks) pairs (including ablated passes), and falls back cleanly at R >= 2
  // or under debug_nonfinite / route_dump / ecount / loop_active / split-routed layers.
  for (auto [kr, ks] : supported_k) {
    assert(MoeSgStageEligible(kMoeB128Stage, 1, kr, ks, 4, false, false, false, false, false, false, false, kr, true));
    assert(MoeSgStageEligible(kMoeB128Stage, 1, kr, ks, 4, false, false, false, false, true, false, false, kr, true));
    for (int r = 2; r <= kMoeSgStageMaxR; ++r) {
      assert(!MoeSgStageEligible(kMoeB128Stage, r, kr, ks, 4, false, false, false, false, false, false, false, kr, true));
    }
    const int diff_dn = kr == 5 ? 4 : 5;
    assert(!MoeSgStageEligible(kMoeB128Stage, 1, kr, ks, 4, false, false, false, false, false, false, false, diff_dn, true));
  }
  assert(!MoeSgStageEligible(kMoeB128Stage, 1, 4, 6, 4, false, false, false, false, false, false, true, 4, true));
  assert(!MoeSgStageEligible(kMoeB128Stage, 1, 4, 6, 4, false, false, true, false, false, false, false, 4, true));
  assert(!MoeSgStageEligible(kMoeB128Stage, 1, 4, 6, 4, false, false, false, true, false, false, false, 4, true));
  assert(!MoeSgStageEligible(kMoeB128Stage, 1, 4, 6, 4, false, false, false, false, false, true, false, 4, true));
}

void TestCombineFmaExactContract() {
  // Single-rounding FMA differs from unfused mul+add when the exact product rounds before
  // the sum (the Issue #356 CFG-split failure mode on lane v[3]).
  const float wk = std::bit_cast<float>(0x3f800003u);  // 1 + 3*2^-23
  const float v = std::bit_cast<float>(0x3f800003u);   // exact wk*v = 1 + 6*2^-23 + 9*2^-46
  const float acc = -1.0f;
  const float fused = std::fmaf(wk, v, acc);
  const volatile float prod = wk * v;
  const float unfused = acc + prod;
  assert(std::bit_cast<uint32_t>(fused) != std::bit_cast<uint32_t>(unfused));

  // Verify batched kG slot accumulation with optional shared-expert capture matches
  // flat MoeRowsCombineKernel slot order (0..kSlots-1) bit-for-bit under std::fmaf.
  constexpr int kG = (kSlots % 3 == 0) ? 3 : 4;
  std::mt19937 rng(0x35600001u);
  std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
  for (int trial = 0; trial < 200; ++trial) {
    float v_slots[kSlots][4], w_slots[kSlots];
    for (int k = 0; k < kSlots; ++k) {
      w_slots[k] = dist(rng);
      for (int i = 0; i < 4; ++i) v_slots[k][i] = dist(rng);
    }
    float gs[kStreams], h_ref[kStreams][4], h_sg[kStreams][4];
    for (int s = 0; s < kStreams; ++s) {
      gs[s] = dist(rng);
      for (int i = 0; i < 4; ++i) h_ref[s][i] = h_sg[s][i] = dist(rng);
    }

    float y_ref[4] = {0.f, 0.f, 0.f, 0.f};
    for (int k = 0; k < kSlots; ++k)
      for (int i = 0; i < 4; ++i) y_ref[i] = std::fmaf(w_slots[k], v_slots[k][i], y_ref[i]);
    for (int s = 0; s < kStreams; ++s)
      for (int i = 0; i < 4; ++i) h_ref[s][i] = std::fmaf(gs[s], y_ref[i], h_ref[s][i]);

    float y_sg[4] = {0.f, 0.f, 0.f, 0.f};
    float abl_ys[4] = {0.f, 0.f, 0.f, 0.f};
    float abl_wt = 0.f;
    for (int k0 = 0; k0 < kSlots; k0 += kG) {
      for (int q = 0; q < kG; ++q) {
        const int k = k0 + q;
        if (k >= kSlots) break;
        for (int i = 0; i < 4; ++i) y_sg[i] = std::fmaf(w_slots[k], v_slots[k][i], y_sg[i]);
        if (k == kTopK) {
          for (int i = 0; i < 4; ++i) abl_ys[i] = v_slots[k][i];
          abl_wt = w_slots[k];
        }
      }
    }
    for (int s = 0; s < kStreams; ++s)
      for (int i = 0; i < 4; ++i) h_sg[s][i] = std::fmaf(gs[s], y_sg[i], h_sg[s][i]);

    for (int i = 0; i < 4; ++i) {
      assert(std::bit_cast<uint32_t>(y_sg[i]) == std::bit_cast<uint32_t>(y_ref[i]));
      assert(std::bit_cast<uint32_t>(abl_ys[i]) == std::bit_cast<uint32_t>(v_slots[kTopK][i]));
    }
    assert(std::bit_cast<uint32_t>(abl_wt) == std::bit_cast<uint32_t>(w_slots[kTopK]));
    for (int s = 0; s < kStreams; ++s)
      for (int i = 0; i < 4; ++i)
        assert(std::bit_cast<uint32_t>(h_sg[s][i]) == std::bit_cast<uint32_t>(h_ref[s][i]));
  }
}

void TestDynRouteThresholdAndAlphaNormParity() {
  // Verify the Wave32 lane-max threshold reduction (rk == need_k - 1) matches RouteSoftmaxTopKRef
  // across top_k in {1, 4, 6, 8, 10, 12, 16, 32} and alpha_norm in {0, 1}, including exact ties.
  std::mt19937 rng(0x44700009u);
  std::uniform_real_distribution<float> dist(-5.0f, 5.0f);
  constexpr int kPer = kExperts / 32;
  for (int top_k : {1, 4, 6, 8, 10, 12, 16, 32}) {
    for (bool alpha_norm : {false, true}) {
      const int denom_k = alpha_norm ? kTopK : top_k;
      const int need_k = std::max(top_k, denom_k);
      assert(need_k >= 1 && need_k <= 32);
      for (int trial = 0; trial < 40; ++trial) {
        std::vector<float> lg(kExperts + 1);
        for (int e = 0; e <= kExperts; ++e) {
          lg[e] = (trial % 4 == 0) ? float((int(rng() % 7) - 3)) : dist(rng);  // force ties every 4th trial
        }
        std::vector<int> ref_ids(top_k);
        std::vector<float> ref_wts(top_k);
        RouteSoftmaxTopKRef(lg.data(), kExperts, top_k, kTopK, alpha_norm, ref_ids.data(), ref_wts.data());

        // Emulate Wave32 MoeSgStageRouteRow<1, true>.
        float mx[32];
        for (int lane = 0; lane < 32; ++lane) {
          float m = lg[lane];
          for (int j = 1; j < kPer; ++j) m = std::fmax(m, lg[lane + 32 * j]);
          mx[lane] = m;
        }
        float T = -std::numeric_limits<float>::infinity();
        for (int lane = 0; lane < 32; ++lane) {
          int rk = 0;
          for (int j = 0; j < 32; ++j) rk += (mx[j] > mx[lane]) || (mx[j] == mx[lane] && j < lane);
          if (rk == need_k - 1) T = mx[lane];
        }
        std::vector<float> cv;
        std::vector<int> ci;
        for (int j = 0; j < kPer; ++j) {
          for (int lane = 0; lane < 32; ++lane) {
            const float v = lg[lane + 32 * j];
            if (v >= T) {
              cv.push_back(v);
              ci.push_back(lane + 32 * j);
            }
          }
        }
        assert(int(cv.size()) >= need_k);
        std::vector<int> sel(top_k, 0);
        std::vector<float> top(need_k, 0.f);
        for (size_t i = 0; i < cv.size(); ++i) {
          int rank = 0;
          for (size_t q = 0; q < cv.size(); ++q) rank += (cv[q] > cv[i]) || (cv[q] == cv[i] && ci[q] < ci[i]);
          if (rank < need_k) {
            if (rank < top_k) sel[rank] = ci[i];
            top[rank] = cv[i];
          }
        }
        float sum = 0.f;
        for (int k = 0; k < denom_k; ++k) sum += std::exp(top[k] - top[0]);
        for (int k = 0; k < top_k; ++k) {
          const float w = std::exp(top[k] - top[0]) / sum;
          assert(sel[k] == ref_ids[k]);
          assert(std::bit_cast<uint32_t>(w) == std::bit_cast<uint32_t>(ref_wts[k]));
        }
      }
    }
  }
}

}  // namespace

int main() {
  TestSgXStageLdsExactParity();
  TestPackRowsUint8AllNibbles();
  TestRoutingDedupAndPacking();
  TestWorkItemScheduleAndCombineCounters();
  TestEligibilityAndFallbacks();
  TestCombineFmaExactContract();
  TestDynRouteThresholdAndAlphaNormParity();
  std::cout << "qwen4_moe_sg_stage_test: ok\n";
  return 0;
}
