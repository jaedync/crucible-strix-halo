// CPU checks of the CRUCIBLE_MOE_B128 switch resolution (moe_b128_switch.h): 13 (the unified fused-stage
// stream-grid kernel MoeSgStageKernel<1..4> for R = 1..4 + mode 12 for R >= 5) is the default, 12 is the
// grid-capped unfused stream-grid kernel (moe-r35b), 3 is the stream-grid shape of t28, 0 is the rollback to
// the v0 MoeFusedKernel path, 1 and 2 stay explicit A/B values.
#include "../engine/layers/moe_b128_switch.h"
#include "../engine/switches.h"
#include <cassert>
#include <cstring>
#include <iostream>
#include <string>

using namespace crucible;

int main() {
  assert(ResolveMoeB128(nullptr) == 13);  // unset: the default is mode 13
  assert(kMoeB128Default == kMoeB128Stage && kMoeB128Stage == 13 && kMoeB128Hold == 12 && kMoeB128Stream == 3);
  assert(ResolveMoeB128("0") == 0);       // rollback
  assert(ResolveMoeB128("1") == 1);
  assert(ResolveMoeB128("2") == 2);
  assert(ResolveMoeB128("3") == 3);       // the old default (t28) stays reachable
  assert(ResolveMoeB128("12") == 12);     // unfused hold-mode baseline for ABBA comparison
  assert(ResolveMoeB128("13") == 13);     // explicit default (unified MoeSgStageKernel<1..4>)
  for (const char* bad : {"", "4", "5", "6", "7", "8", "9", "10", "11", "14", "20", "24", "25", "-1", "01", "012",
                          "013", "on", "off", "3 ", " 3", "12 ", "13 ", "30", "120", "130"})
    assert(ResolveMoeB128(bad) == -1);
  // The unfused stream-grid kernel serves passes of 2..16 rows (2..32 on Qwen4); modes 3, 12, and 13 need ctl words.
  for (int m : {3, 12, 13}) {
#ifdef QWEN4_MODEL_TARGET
    assert(MoeB128UsesStreamGrid(m, 2) && MoeB128UsesStreamGrid(m, 8) && MoeB128UsesStreamGrid(m, 16) &&
           MoeB128UsesStreamGrid(m, 24) && MoeB128UsesStreamGrid(m, 32) &&
           !MoeB128UsesStreamGrid(m, 1) && !MoeB128UsesStreamGrid(m, 33) && MoeSgCtlNeeded(m));
#else
    assert(MoeB128UsesStreamGrid(m, 2) && MoeB128UsesStreamGrid(m, 8) && MoeB128UsesStreamGrid(m, 16) &&
           !MoeB128UsesStreamGrid(m, 1) && !MoeB128UsesStreamGrid(m, 17) && MoeSgCtlNeeded(m));
#endif
  }
  // Unified fused-stage stream-grid kernel serves R = 1..4 in mode 13 only.
  for (int r = 1; r <= kMoeSgStageMaxR; ++r) {
    assert(MoeB128UsesSgStage(13, r));
    assert(!MoeB128UsesSgStage(12, r) && !MoeB128UsesSgStage(3, r) && !MoeB128UsesSgStage(0, r));
  }
  assert(!MoeB128UsesSgStage(13, 0) && !MoeB128UsesSgStage(13, 5) && !MoeB128UsesSgStage(13, 8));
  assert(!MoeB128UsesStreamGrid(0, 2) && !MoeB128UsesStreamGrid(0, 16));
  assert(!MoeB128UsesStreamGrid(1, 4) && !MoeB128UsesStreamGrid(2, 4));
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
  // 12 and 13 share the hold-mode shape: Flash-Next keeps D5, NP=3, CBD=1, packed_grid=0 unchanged;
  // Qwen4 uses D4, NP=2 (compact 1/2/4/R bodies), CBD=2 (8 KB down units), packed_grid=60 for 9..16.
#ifdef QWEN4_MODEL_TARGET
  for (int m : {12, 13}) {
    assert(MoeSgModeShape(m).depth == 4 && MoeSgModeShape(m).np == 2 && MoeSgModeShape(m).waves == 6);
    assert(MoeSgModeShape(m).opt == (16 << 8 | 27) && MoeSgModeShape(m).grid == 50);
    assert(MoeSgModeShape(m).cbd == 2 && MoeSgModeShape(m).packed_grid == 60);
    assert(MoeSgGridCap(m, 1) == 50 && MoeSgGridCap(m, 2) == 50 && MoeSgGridCap(m, 8) == 50);
    assert(MoeSgGridCap(m, 9) == 60 && MoeSgGridCap(m, 12) == 60 && MoeSgGridCap(m, 16) == 60);
  }
  static_assert(MoeSgGridCap(3, 4) == 0 && MoeSgGridCap(3, 12) == 0);
#else
  for (int m : {12, 13}) {
    assert(MoeSgModeShape(m).depth == 5 && MoeSgModeShape(m).np == 3 && MoeSgModeShape(m).waves == 6);
    assert(MoeSgModeShape(m).opt == (20 << 8 | 27) && MoeSgModeShape(m).grid == 50);
    assert(MoeSgModeShape(m).cbd == 1 && MoeSgModeShape(m).packed_grid == 0);
    assert(MoeSgGridCap(m, 1) == 50 && MoeSgGridCap(m, 2) == 50 && MoeSgGridCap(m, 8) == 50);
    assert(MoeSgGridCap(m, 9) == 0 && MoeSgGridCap(m, 16) == 0);
  }
  static_assert(MoeSgGridCap(3, 4) == 0);
#endif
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
