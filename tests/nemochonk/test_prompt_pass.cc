// SPDX-License-Identifier: Apache-2.0
// The host state of a prompt pass: when a wait sleeps (pass_wait.h) and which rows the last layers skip (final_rows.h).
#include "../../engine/model/nemochonk/dflash2_geometry.h"
#include "../../engine/model/nemochonk/final_rows.h"
#include "../../engine/model/nemochonk/kernels/native_select_stream.h"
#include "../../engine/model/nemochonk/pass_wait.h"

#include <cassert>
#include <cstdio>
#include <stdexcept>
#include <vector>

using namespace crucible::nemochonk;

namespace {

// A device that is done at the third test after each record.
struct FakeEvent {
  static inline int records = 0;
  int left = 0;
  void Record() { ++records, left = 2; }
  bool Ready() { return left-- == 0; }
};
using Wait = PassWait<FakeEvent>;

int Records(auto&& run) {
  const int before = FakeEvent::records;
  run();
  return FakeEvent::records - before;
}

void TestOneSleepForEachLongPass() {
  Wait wait;
  assert(Records([&] { assert(wait.Sleep() == 0); }) == 0);
  wait.Begin(true);
  assert(Records([&] { assert(wait.Sleep() == 2 && wait.Sleep() == 0); }) == 1);
}

// A long pass without logits has no wait of its own. The decode step after it must not sleep.
void TestDecodeStepDoesNotInheritTheWait() {
  Wait wait;
  wait.Begin(true);
  wait.Begin(false);
  assert(Records([&] { assert(wait.Sleep() == 0); }) == 0);
}

// Layers of a long pass, a decode step in a pause, the other layers, and the logits.
void TestLayerPause() {
  Wait wait;
  wait.Begin(true);
  assert(Records([&] {
    const Wait::Pause pause(wait);
    wait.Begin(false);
    assert(Records([&] { wait.Sleep(); }) == 0);
  }) == 1);
  assert(Records([&] { assert(wait.Sleep() == 2); }) == 1);

  // A decode step that throws, or a long pass in the pause, leaves the state of the outer pass.
  wait.Begin(true);
  try {
    const Wait::Pause pause(wait);
    wait.Begin(false);
    throw std::runtime_error("decode");
  } catch (const std::runtime_error&) {
  }
  assert(wait.Sleep() == 2);
  wait.Begin(false);
  assert(Records([&] {
    const Wait::Pause pause(wait);
    wait.Begin(true);
  }) == 0);
  assert(wait.Sleep() == 0);
}

void TestSkippedRows() {
  using final_rows::Skipped;
  assert(Skipped(8192, 1, 65) == 8064 && Skipped(8192, 2048, 65) == 6144 && Skipped(16384, 1, 65) == 16256);
  assert(Skipped(128, 1, 65) == 0 && Skipped(255, 1, 65) == 0 && Skipped(256, 1, 65) == 128);
  assert(Skipped(100, 2048, 65) == 0 && Skipped(1, 1, 65) == 0);
  // Mid-pass checkpoint row must always stay in the computed tail (row mid_ckpt_row - 1 >= skipped).
  assert(Skipped(540, 1, 65, 496) == 384);
  assert(Skipped(540, 1, 65, 10) == 0);
  assert(Skipped(4109, 1, 65, 4096) == 3968);
  assert(Skipped(16384, 1, 65, 16320) == 16256);
  for (int m = 1; m <= 1200; ++m)
    for (int read : {1, 127, 128, 129, 512, 2048})
      for (int tile_min : {65, 128, 300}) {
        const int skipped = Skipped(m, read, tile_min), left = m - skipped;
        assert(skipped >= 0 && skipped % 128 == 0);
        assert(!skipped || (left >= read && left >= 128 && left >= tile_min && skipped >= left));
      }
  for (int m : {129, 256, 512, 540, 581, 4109, 16384, 16397}) {
    for (int cut : {1, 16, 64, m / 2, m - 44, m - 13, m - 1}) {
      if (cut <= 0 || cut >= m) continue;
      const int skipped = Skipped(m, 1, 65, cut);
      assert(skipped >= 0 && skipped % 128 == 0);
      assert(skipped <= cut - 1);
      assert(!skipped || (m - skipped >= 128 && skipped >= m - skipped));
    }
  }
}

void TestAlignmentAndTailDispatch() {
  using final_rows::MidPassGridCut;
  using final_rows::UseGdpWidePanel;
  using final_rows::UseHuffmanBrief;
  using final_rows::UseNativePanelPath;
  for (int m : {1, 4, 5, 7, 8, 9, 13, 16, 32, 44, 64}) {
    assert(!UseNativePanelPath(m, 65));
    assert(UseHuffmanBrief(m, 64) == (m > 4));
  }
  for (int m : {65, 100, 127, 128, 129, 256, 512, 540, 581, 4109, 16384, 16397}) {
    assert(UseNativePanelPath(m, 65));
    assert(!UseHuffmanBrief(m, 64));
    assert(!UseHuffmanBrief(m, 128));  // clamped to kHuffmanBriefMax=64 even if mx8_tile_min > 65
  }
  // H1 regression: native_prefill=mx8 (use_native_bf16=false) must NOT enable GDP wide panel for m=65..127
  // because non-native Recurrent only reads panels when UsePanels(m) (m >= 128).
  for (int m = 65; m < 128; ++m) {
    assert(!UseGdpWidePanel(m, true, true, /*use_native_bf16=*/false, /*use_panels=*/false));
    assert(UseGdpWidePanel(m, true, true, /*use_native_bf16=*/true, /*use_panels=*/false));
  }
  for (int m : {128, 129, 256, 540}) {
    assert(UseGdpWidePanel(m, true, true, /*use_native_bf16=*/false, /*use_panels=*/true));
    assert(UseGdpWidePanel(m, false, false, /*use_native_bf16=*/false, /*use_panels=*/true) == (m % 128 == 0));
  }
  assert(!UseGdpWidePanel(0, false, false, false, false));
  // Mid-pass 64-token grid checkpoint fusion: only fuse when grid falls strictly inside (start, end)
  // and leaves a partial tail < 64 tokens.
  assert(MidPassGridCut(32784, 33324, 33280, true) == 496);
  assert(MidPassGridCut(33324, 33905, 33856, true) == 532);
  assert(MidPassGridCut(0, 4109, 4096, true) == 4096);
  assert(MidPassGridCut(0, 16384, 16384, true) == 0);
  assert(MidPassGridCut(0, 13, 0, true) == 0);
  assert(MidPassGridCut(32784, 33324, 33280, false) == 0);
  assert(MidPassGridCut(0, 200, 128, true) == 0);  // tail 72 >= 64 -> not a grid-tail capture
}

// A drafter reads the last rows of its tap. A tap of the last sublayer gets only the rows that were not skipped.
void TestTapsKeepTheirRows() {
  NemoDFlashGeometry geometry = kNemoDFlashTlwu;
  geometry.target_layer_ids[size_t(geometry.num_taps) - 2] = geometry.tap_sublayer_ids[size_t(geometry.num_taps) - 2] = 71;
  assert(geometry.IsValid() && geometry.TapSlotForSublayer(71) >= 0);
  const int sublayers = int(kPattern.size()), window = geometry.MaxLayerWindow();
  for (int m : {8192, 5000, 4096, 2048, 300}) {
    const int skipped = final_rows::Skipped(m, window, 65);
    for (int sublayer = 0; sublayer < sublayers; ++sublayer) {
      if (geometry.TapSlotForSublayer(sublayer) < 0) continue;
      // The input of the sublayer holds the rows of the pass from `first` on, and CaptureTap writes them from `to` on.
      const int first = sublayer + 1 == sublayers ? skipped : 0;
      const int to = final_rows::First(size_t(sublayer), size_t(sublayers), skipped);
      std::vector<int> tap(size_t(m), -1);
      for (int r = first; r < m; ++r) tap[size_t(to + r - first)] = r;
      for (int r = std::max(0, m - window); r < m; ++r) assert(tap[size_t(r)] == r);
    }
  }
}

void TestNativeGdpScanDispatch() {
  using final_rows::NativeGdpScan;
  using final_rows::SelectNativeGdpScan;
  // Separate-buffer FP32 I/O (io.key != nullptr, used by NativeRecurrent for m <= 8) is accepted only by
  // LaunchGdpPrefill. Regression for m == 8 == kScanTile, which previously dispatched LaunchGdpParallel<false> and
  // failed with hipErrorInvalidValue on 8-token follow-up prefills.
  for (int m = 0; m <= 512; ++m) {
    assert(SelectNativeGdpScan(m, true, false, 8) == NativeGdpScan::kPrefill);
    // Compact (BF16) inputs must stay on a compact kernel so LaunchGdpParallel<true> fails closed on invalid I/O.
    assert(SelectNativeGdpScan(m, true, true, 8) == NativeGdpScan::kParallelCompact);
  }
  assert(SelectNativeGdpScan(8, true, false, 8) == NativeGdpScan::kPrefill);
  assert(SelectNativeGdpScan(0, false, false, 8) == NativeGdpScan::kPrefill);
  assert(SelectNativeGdpScan(0, false, true, 8) == NativeGdpScan::kParallelCompact);
  // Packed I/O (io.key == nullptr) uses kRing for any positive compact row count and kPanel for any positive FP32
  // row count (including 1..7-row mid-pass tails in native_prefill=fp32_gdp, H2 regression).
  for (int m = 1; m <= 512; ++m) {
    assert(SelectNativeGdpScan(m, false, true, 8) == NativeGdpScan::kRing);
    assert(SelectNativeGdpScan(m, false, false, 8) == NativeGdpScan::kPanel);
  }
  for (int m : {540, 581, 4109, 16384, 16397}) {
    assert(SelectNativeGdpScan(m, false, true, 8) == NativeGdpScan::kRing);
    assert(SelectNativeGdpScan(m, false, false, 8) == NativeGdpScan::kPanel);
  }
}

void TestQ5ShortTailDispatch() {
  using final_rows::UseNativeQ5Brief;
  assert(!UseNativeQ5Brief(0, false, 0, 65));
  assert(!UseNativeQ5Brief(-1, false, 0, 65));
  for (int m = 1; m <= 64; ++m) {
    assert(UseNativeQ5Brief(m, /*input_panel=*/false, /*skipped=*/0, /*tile_min=*/65));
    assert(!UseNativeQ5Brief(m, /*input_panel=*/true, /*skipped=*/0, /*tile_min=*/65));
    assert(!UseNativeQ5Brief(m, /*input_panel=*/false, /*skipped=*/128, /*tile_min=*/65));
  }
  for (int m : {65, 66, 127, 128, 540, 1024}) {
    assert(!UseNativeQ5Brief(m, false, 0, 65));
    assert(!UseNativeQ5Brief(m, false, 0, 128));  // Clamped to brief::kDenseRows = 64.
  }
  // Respect a tighter tile_min < 65 for m > 8 while preserving m <= 8.
  assert(UseNativeQ5Brief(8, false, 0, 16));
  assert(UseNativeQ5Brief(15, false, 0, 16));
  assert(!UseNativeQ5Brief(16, false, 0, 16));
}

void TestAttendWideCrossover() {
  using final_rows::UseAttendNativeWide;
  using final_rows::UseAttendWide;
  namespace nss = crucible::nemochonk::kernels::native_select_stream;
  constexpr int kWin = kernels::dsa_detail::kStreamWindowF16;
  constexpr size_t kDsaFrontBytes = 84ULL * 1024u * 1024u;
  constexpr size_t kRetainedBytes = size_t(kernels::dsa_detail::kRetainedKeys / 16) * 12352u;

  for (int ctx : {0, 128, 2048, 16384}) {
    assert(!UseAttendNativeWide(true, ctx, kWin));
    assert(!UseAttendNativeWide(false, ctx, kWin));
  }
  for (int ctx : {16385, 20000, 32768, 33324, 180225, 262144, 1048576}) {
    assert(UseAttendNativeWide(true, ctx, kWin));
    assert(!UseAttendNativeWide(false, ctx, kWin));
  }

  assert(!UseAttendWide(false, false, true, 16384, 32768, kWin));
  assert(!UseAttendWide(true, true, true, 16384, 32768, kWin));
  assert(!UseAttendWide(true, false, false, 16384, 32768, kWin));
  assert(!UseAttendWide(true, false, true, 16383, 32768, kWin));
  assert(!UseAttendWide(true, false, true, 16384, 16384, kWin));
  assert(UseAttendWide(true, false, true, 16384, 16385, kWin));
  assert(UseAttendWide(true, false, true, 32768, 33324, kWin));
  assert(UseAttendWide(true, false, true, 200000, 216384, kWin));

  // Adaptive FP8 batch size: Q=1024 for context <= 48K, Q=2048 for context > 48K.
  for (int ctx : {16385, 32768, 33324, 49152}) assert(nss::FilteredFp8BatchQueries(ctx) == 1024);
  for (int ctx : {49153, 65536, 131072, 180225, 262144, 1048576}) assert(nss::FilteredFp8BatchQueries(ctx) == 2048);

  // Adaptive win_q: single-pass for m <= 640 (including warm 540-token TTFT), 512 at Q=1024, 256 at Q=2048.
  for (int q : {1, 13, 44, 129, 512, 540, 640}) {
    assert(nss::FilteredFp8WinQueries(q, kWin, kDsaFrontBytes) == q);
    assert(nss::FilteredFp8ScratchBytes(q, kWin) <= kDsaFrontBytes);
  }
  assert(nss::FilteredFp8WinQueries(1024, kWin, kDsaFrontBytes) == 512);
  assert(nss::FilteredFp8WinQueries(2048, kWin, kDsaFrontBytes) == 256);
  assert(nss::FilteredFp8ScratchBytes(1024, kWin) <= kDsaFrontBytes);
  assert(nss::FilteredFp8ScratchBytes(2048, kWin) <= kDsaFrontBytes);
  assert(nss::FilteredFp8RetainedBytes(2048, kernels::kDsaTopK) <= kRetainedBytes);

  // Property check across all batch sizes 1..2048: win_q fits inside 84 MiB and stays 4-aligned when split.
  for (int q = 1; q <= 2048; ++q) {
    const int wq = nss::FilteredFp8WinQueries(q, kWin, kDsaFrontBytes);
    assert(wq > 0 && wq <= q);
    if (wq < q) assert((wq & 3) == 0);
    const size_t cand_bytes = size_t(q) * size_t(nss::kCandCap) * sizeof(nss::FilteredCand);
    const size_t count_bytes = ((size_t(q) * sizeof(uint32_t) + 15u) & ~size_t(15u));
    const size_t scores_bytes = size_t(wq) * size_t(kWin) * sizeof(float);
    assert(16u + cand_bytes + count_bytes + scores_bytes <= kDsaFrontBytes);
  }
}

}  // namespace

int main() {
  TestOneSleepForEachLongPass();
  TestDecodeStepDoesNotInheritTheWait();
  TestLayerPause();
  TestSkippedRows();
  TestAlignmentAndTailDispatch();
  TestTapsKeepTheirRows();
  TestNativeGdpScanDispatch();
  TestQ5ShortTailDispatch();
  TestAttendWideCrossover();
  std::puts("nemochonk_prompt_pass_test: PASS");
  return 0;
}
