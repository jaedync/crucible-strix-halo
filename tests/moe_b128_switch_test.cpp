// CPU checks of the CRUCIBLE_MOE_B128 switch resolution (moe_b128_switch.h): 13 (the unified fused-stage
// stream-grid kernel MoeSgStageKernel<1..kMoeSgStageMaxR> + mode 12 for larger passes) is the default, 12 is the
// grid-capped unfused stream-grid kernel (moe-r35b), 3 is the stream-grid shape of t28, 0 is the rollback to
// the v0 MoeFusedKernel path, 1 and 2 stay explicit A/B values.
#include "../engine/layers/moe_b128_switch.h"
#include "../engine/switches.h"
#include <cassert>
#include <cstring>
#include <initializer_list>
#include <iostream>
#include <string>
#include <utility>

using namespace crucible;

int main() {
  assert(ResolveMoeB128(nullptr) == 13);  // unset: the default is mode 13
  assert(kMoeB128Default == kMoeB128Stage && kMoeB128Stage == 13 && kMoeB128Hold == 12 && kMoeB128Stream == 3);
  assert(ResolveMoeB128("0") == 0);       // rollback
  assert(ResolveMoeB128("1") == 1);
  assert(ResolveMoeB128("2") == 2);
  assert(ResolveMoeB128("3") == 3);       // the old default (t28) stays reachable
  assert(ResolveMoeB128("12") == 12);     // unfused hold-mode baseline for ABBA comparison
  assert(ResolveMoeB128("13") == 13);     // explicit default (unified MoeSgStageKernel<1..kMoeSgStageMaxR>)
  for (const char* bad : {"", "4", "5", "6", "7", "8", "9", "10", "11", "14", "20", "24", "25", "-1", "01", "012",
                          "013", "on", "off", "3 ", " 3", "12 ", "13 ", "30", "120", "130"})
    assert(ResolveMoeB128(bad) == -1);
  // The unfused stream-grid kernel serves passes of 2..32 rows; modes 3, 12, and 13 need ctl words.
  for (int m : {3, 12, 13}) {
    assert(MoeB128UsesStreamGrid(m, 2) && MoeB128UsesStreamGrid(m, 8) && MoeB128UsesStreamGrid(m, 16) &&
           MoeB128UsesStreamGrid(m, 24) && MoeB128UsesStreamGrid(m, 32) &&
           !MoeB128UsesStreamGrid(m, 1) && !MoeB128UsesStreamGrid(m, 33) && MoeSgCtlNeeded(m));
  }
  // Unified fused-stage stream-grid kernel serves R = 1..5 on Flash-Next and R = 1..4 on Qwen4 in mode 13 only.
#ifdef QWEN4_MODEL_TARGET
  static_assert(kMoeSgStageMaxR == 4);
#else
  static_assert(kMoeSgStageMaxR == 5);
#endif
  for (int r = 1; r <= kMoeSgStageMaxR; ++r) {
    assert(MoeB128UsesSgStage(13, r));
    assert(!MoeB128UsesSgStage(12, r) && !MoeB128UsesSgStage(3, r) && !MoeB128UsesSgStage(0, r));
  }
  assert(!MoeB128UsesSgStage(13, 0) && !MoeB128UsesSgStage(13, kMoeSgStageMaxR + 1) &&
         !MoeB128UsesSgStage(13, 12) && !MoeB128UsesSgStage(13, 16) && !MoeB128UsesSgStage(13, 32));
  // Multi-K stream-grid width support: K4+K6, K4/K5/K6+K8, and K3/K3.5/K4+K7.
  for (auto [kr, ks] : std::initializer_list<std::pair<int, int>>{
           {4, 6}, {4, 8}, {5, 8}, {6, 8}, {3, 7}, {35, 7}, {4, 7}}) {
    assert(MoeSgSupportedWidths(kr, ks));
    assert(MoeSgSupportedWidths(kr, kr, ks));
    assert(MoeSgModeSupportsWidths(12, kr, ks) && MoeSgModeSupportsWidths(13, kr, ks));
    assert(MoeSgModeSupportsWidths(12, kr, kr, ks) && MoeSgModeSupportsWidths(13, kr, kr, ks));
    assert(MoeSgModeSupportsWidths(3, kr, ks) == (kr == 4 && ks == 6));
    assert(MoeSgModeSupportsWidths(3, kr, kr, ks) == (kr == 4 && ks == 6));
    assert(!MoeSgModeSupportsWidths(0, kr, ks) && !MoeSgModeSupportsWidths(1, kr, ks) &&
           !MoeSgModeSupportsWidths(2, kr, ks));
    // Split-routed layers (kr != kr_dn) must route fail-closed out of MoeSg even when (kr, ks) is supported.
    const int diff_dn = kr == 5 ? 4 : 5;
    assert(!MoeSgSupportedWidths(kr, diff_dn, ks));
    assert(!MoeSgModeSupportsWidths(3, kr, diff_dn, ks) && !MoeSgModeSupportsWidths(12, kr, diff_dn, ks) &&
           !MoeSgModeSupportsWidths(13, kr, diff_dn, ks));
  }
  // Vemloir Flash-Next split-routed widths Split(3, 5, 8) and Split(35, 5, 8) never enter stream-grid MoE.
  assert(!MoeSgSupportedWidths(3, 5, 8) && !MoeSgSupportedWidths(35, 5, 8));
  assert(!MoeSgModeSupportsWidths(12, 3, 5, 8) && !MoeSgModeSupportsWidths(13, 3, 5, 8));
  assert(!MoeSgModeSupportsWidths(12, 35, 5, 8) && !MoeSgModeSupportsWidths(13, 35, 5, 8));
  for (auto [kr, ks] : std::initializer_list<std::pair<int, int>>{
           {3, 5}, {2, 6}, {25, 6}, {3, 6}, {4, 5}, {25, 5}, {5, 6}, {6, 6}, {7, 8}, {8, 8}}) {
    assert(!MoeSgSupportedWidths(kr, ks));
    assert(!MoeSgModeSupportsWidths(12, kr, ks) && !MoeSgModeSupportsWidths(13, kr, ks));
  }
  assert(!MoeB128UsesStreamGrid(0, 2) && !MoeB128UsesStreamGrid(0, 16));
  assert(!MoeB128UsesStreamGrid(1, 4) && !MoeB128UsesStreamGrid(2, 4));
  // R = 1 K4/K6 narrow fallback dispatches to B64 (MoeQ4Kernel<1,4,8,1>) in every active mode, never v0.
  for (int m : {1, 2, 3, 12, 13}) assert(MoeNarrowUsesB64(m, 1));
  assert(!MoeNarrowUsesB64(0, 1) && !MoeNarrowUsesB64(0, 4));
  assert(MoeNarrowUsesB64(1, 4) && !MoeNarrowUsesB64(12, 4) && !MoeNarrowUsesB64(13, 4));
  // The stream-grid grid: all 120 blocks when they fit, fewer when not, 0 when the occupancy query gives 0 blocks.
  static_assert(MoeSgGridBlocks(120, 3, 20) == 60 && MoeSgGridBlocks(120, 6, 20) == 120 && MoeSgGridBlocks(120, 1, 40) == 40);
  static_assert(MoeSgGridBlocks(120, 0, 20) == 0 && MoeSgGridBlocks(120, 3, 0) == 0 && MoeSgGridBlocks(120, -1, 20) == 0);
  // t29 review L1: the engine checks the grid of every R at start-up; the message names R and the rollback switch.
  const std::string msg = MoeSgNoBlockMessage(5, 0);
  assert(msg.find("R=5") != std::string::npos && msg.find("occupancy 0") != std::string::npos);
  assert(msg.find("set CRUCIBLE_MOE_B128=0") != std::string::npos);
  static_assert(MoeSgFirstR == 2, "R = 1 is a stage kernel; unfused stream grid serves passes of 2 rows or more");
  assert(!MoeB128UsesStreamGrid(7, 4) && !MoeB128UsesStreamGrid(20, 4));
  assert(!MoeSgCtlNeeded(0) && !MoeSgCtlNeeded(1) && !MoeSgCtlNeeded(2) && !MoeSgCtlNeeded(7));
  // 3: D2, bodies 1, 2, 4 and R at two call sites, all resident blocks, no OPT, no hold.
  static_assert(MoeSgModeShape(3).depth == 2 && MoeSgModeShape(3).np == 1 && MoeSgModeShape(3).waves == 0);
  static_assert(MoeSgModeShape(3).opt == 0 && MoeSgModeShape(3).grid == 0 && MoeSgModeShape(3).cbd == 1 &&
                MoeSgModeShape(3).packed_grid == 0 && !MoeSgHoldsLookahead(3));
  // 12 and 13 share the hold-mode shape: D2, NP=2 (compact 1/2/4/R bodies), CBD=2 (8 KB down units),
  // grid=50 at R=2..8 (40 at R=1 on Qwen4), packed_grid=60 at R=9..32 on both Qwen4 and Flash-Next.
#ifdef QWEN4_MODEL_TARGET
  for (int m : {12, 13}) {
    assert(MoeSgModeShape(m).depth == 2 && MoeSgModeShape(m).np == 2 && MoeSgModeShape(m).waves == 6);
    assert(MoeSgModeShape(m).opt == (16 << 8 | 27) && MoeSgModeShape(m).grid == 50);
    assert(MoeSgModeShape(m).cbd == 2 && MoeSgModeShape(m).packed_grid == 60);
    assert(MoeSgGridCap(m, 1) == 40 && MoeSgGridCap(m, 2) == 50 && MoeSgGridCap(m, 8) == 50);
    assert(MoeSgGridCap(m, 9) == 60 && MoeSgGridCap(m, 12) == 60 && MoeSgGridCap(m, 16) == 60 &&
           MoeSgGridCap(m, 32) == 60);
  }
  static_assert(MoeSgStageUseStagedK6(1, 6) && MoeSgStageUseStagedK6(2, 6) && !MoeSgStageUseStagedK6(3, 6) &&
                !MoeSgStageUseStagedK6(1, 8));
  static_assert(MoeSgStageSharedDepth(1, 6) == 2 && MoeSgStageSharedDepth(2, 6) == 2 &&
                MoeSgStageSharedDepth(3, 6) == 1 && MoeSgStageSharedDepth(1, 8) == 2);
  static_assert(MoeSgGridCap(3, 4) == 0 && MoeSgGridCap(3, 12) == 0);
#else
  for (int m : {12, 13}) {
    assert(MoeSgModeShape(m).depth == 2 && MoeSgModeShape(m).np == 2 && MoeSgModeShape(m).waves == 6);
    assert(MoeSgModeShape(m).opt == (20 << 8 | 27) && MoeSgModeShape(m).grid == 50);
    assert(MoeSgModeShape(m).cbd == 2 && MoeSgModeShape(m).packed_grid == 60);
    assert(MoeSgGridCap(m, 1) == 50 && MoeSgGridCap(m, 2) == 50 && MoeSgGridCap(m, 8) == 50);
    assert(MoeSgGridCap(m, 9) == 60 && MoeSgGridCap(m, 16) == 60 && MoeSgGridCap(m, 32) == 60);
  }
  static_assert(MoeSgGridCap(3, 4) == 0);
#endif
  static_assert(MoeSgRoutedDepth(4, 2) == 2 && MoeSgStageRoutedDepth(8, 4, 2) == 2);
  // Modes 12 and 13 start the helper's hold kernel (LookaheadHoldKernel).
  static_assert(MoeSgHoldsLookahead(12) && MoeSgHoldsLookahead(13) && !MoeSgHoldsLookahead(0) &&
                !MoeSgHoldsLookahead(2) && !MoeSgHoldsLookahead(3));
  // The registry's default text (engine/switches.h) is the resolved default.
  const SwitchInfo* entry = nullptr;
  for (const SwitchInfo& i : kSwitches)
    if (std::strcmp(i.name, "CRUCIBLE_MOE_B128") == 0) entry = &i;
  assert(entry != nullptr && std::to_string(kMoeB128Default) == entry->default_value);
  static_assert(MoeSgCtlNeeded(13) && MoeSgCtlNeeded(12) && MoeSgCtlNeeded(3) && !MoeSgCtlNeeded(0));
  static_assert(MoeSgModeShape(13).waves == MoeSgModeShape(12).waves &&
                MoeSgModeShape(13).depth == MoeSgModeShape(12).depth);
  std::cout << "moe_b128_switch_test: ok\n";
  return 0;
}
