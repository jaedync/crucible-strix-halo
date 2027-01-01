// Resolution of CRUCIBLE_MOE_B128, the decode expert body: 0 the v0 MoeFusedKernel (rollback), 1 the B64 body,
// 2 the Q4 body (moe_b128.h), 3 the stream-grid kernel (moe_sg.h; the default of t28), 12 the grid-capped
// stream-grid kernel that holds the lookahead helper between its ramp and its tail (moe-r35b), 13 the unified
// fused-stage stream-grid kernel MoeSgStageKernel<1..kMoeSgStageMaxR> (moe_sg_stage.h; R = 1..5 on Flash-Next,
// R = 1..4 on Qwen4) with mode 12 for larger passes. Unset means 13. A pure function so a CPU test can check it
// (tests/moe_b128_switch_test.cpp).
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <string>

#ifdef __HIPCC__
#define MOE_SG_SWITCH_HD __host__ __device__
#else
#define MOE_SG_SWITCH_HD
#endif

namespace crucible {
inline constexpr int kMoeB128Off = 0;
inline constexpr int kMoeB128Stream = 3;
inline constexpr int kMoeB128Hold = 12;
inline constexpr int kMoeB128Stage = 13;
inline constexpr int kMoeB128Default = kMoeB128Stage;
// Target-specific single-launch crossover measured on gfx1151:
//   - Qwen4 (E=256, kHidden=2048): kMoeSgStageMaxR = 4 (unfused MoeSgKernel D=2 beats stage by 0.40..1.11 ms at R=5..8).
//   - Flash-Next (E=512, kHidden=2560): kMoeSgStageMaxR = 5 (stage D=2 beats v0.44.32 by 0.18..1.11 ms at R=1..5;
//     at R=6..8, 22..29.5 KiB LDS and per-unit StageX WHT cost more than unfused MoeSgKernel D=2).
#ifdef QWEN4_MODEL_TARGET
inline constexpr int kMoeSgStageMaxR = 4;
#else
inline constexpr int kMoeSgStageMaxR = 5;
#endif

// Width pairs (routed kr, shared ks) served by persistent stream-grid MoeSgKernel and MoeSgStageKernel:
//   - (4, 6): Qwen4 4.08bpw-hq, Flash-Next 4.05bpw
//   - (4, 8), (5, 8), (6, 8): Qwen4 ProCreations 4.5bpw, 5.05bpw, 6.05bpw, Flash-Next 4.18bpw
//   - (3, 7), (35, 7), (4, 7): Qwen4 3.17bpw, Flash-Next 3.18bpw / 3.68bpw
inline constexpr bool MoeSgSupportedWidths(int kr, int ks) {
  if (ks == 6) return kr == 4;
  if (ks == 8) return kr == 4 || kr == 5 || kr == 6;
  if (ks == 7) return kr == 3 || kr == 35 || kr == 4;
  return false;
}

// Split-routed layers (kr != kr_dn, e.g. Vemloir Split(3, 5, 8) or Split(35, 5, 8)) must route fail-closed to
// MoeFusedKernelWide because stream-grid kernels decode gate/up and down with one routed width kr.
inline constexpr bool MoeSgSupportedWidths(int kr, int kr_dn, int ks) {
  return kr == kr_dn && MoeSgSupportedWidths(kr, ks);
}

// Mode 12 and 13 support all multi-K stream-grid width pairs; legacy mode 3 keeps (4, 6) only.
inline constexpr bool MoeSgModeSupportsWidths(int mode, int kr, int ks) {
  if (mode == kMoeB128Hold || mode == kMoeB128Stage) return MoeSgSupportedWidths(kr, ks);
  return mode == kMoeB128Stream && kr == 4 && ks == 6;
}

inline constexpr bool MoeSgModeSupportsWidths(int mode, int kr, int kr_dn, int ks) {
  return kr == kr_dn && MoeSgModeSupportsWidths(mode, kr, ks);
}

// Steps in flight for routed width `kr` in unfused MoeSgKernel (must divide both kHidden/64 and kMoeInter/64).
// D = 2 beats deeper rings across R = 1..16 on both Qwen4 (steps=32/8) and Flash-Next (steps=40/10): halves
// WGP I-cache footprint and keeps 0 spills across all 7 EXL3 width pairs.
inline constexpr int MoeSgRoutedDepth(int kr, int default_depth) {
  (void)kr;
  (void)default_depth;
  return 2;
}

// Steps in flight for routed width `kr` in fused MoeSgStageKernel<R>.
// D = 2 wins across R = 1..kMoeSgStageMaxR on both Qwen4 and Flash-Next (avoids stalling deeper weight rings
// behind StageBlock's LDS sync and fits WGP I-cache with <= 168 VGPRs and 0 spills).
inline constexpr int MoeSgStageRoutedDepth(int r, int kr, int default_depth) {
  (void)r;
  (void)kr;
  (void)default_depth;
  return 2;
}

// Coalesced per-wave LDS K6 shared expert (DS = 2) wins at R = 1..2 on Qwen4 where shared weights are
// 10..16% of total MoE bytes and total LDS stays <= 12 KB (5..6 blocks/WGP); R >= 3 keeps 0-wt-LDS MoeSgUnitK6.
inline constexpr bool MoeSgStageUseStagedK6(int r, int ks) {
#ifdef QWEN4_MODEL_TARGET
  return ks == 6 && r <= 2;
#else
  (void)r;
  (void)ks;
  return false;
#endif
}

// Minimum waves per EU for MoeSgStageKernel<R> (R = 1..8): WPE = 8 (<= 192 VGPRs -> 2 blocks/CU = 80 blocks).
inline constexpr int MoeSgStageWaves(int r, int kr, int default_waves) {
  (void)r;
  (void)kr;
  (void)default_waves;
  return 8;
}

// Steps in flight for shared width `ks` (must divide both kHidden/64 and kMoeInter/64).
inline constexpr int MoeSgSharedDepth(int ks) { return ks == 6 ? 1 : 2; }
inline constexpr int MoeSgStageSharedDepth(int r, int ks) {
  return MoeSgStageUseStagedK6(r, ks) ? 2 : MoeSgSharedDepth(ks);
}

// nullptr (unset) gives the default; "0".."3", "12" and "13" give their value; any other text gives -1 (the caller stops).
inline int ResolveMoeB128(const char* v) {
  if (!v) return kMoeB128Default;
  if (std::strlen(v) == 1 && v[0] >= '0' && v[0] <= '3') return v[0] - '0';
  if (std::strcmp(v, "12") == 0) return kMoeB128Hold;
  if (std::strcmp(v, "13") == 0) return kMoeB128Stage;
  return -1;
}

// The stream-grid kernel serves passes of 2..16 rows on Flash-Next and 2..32 rows (kPackedRows) on Qwen4.
// A pass of 1 row uses MoeSgStageKernel (mode 13), MoeStageKernel (MoeStageOn), or the v0 body.
inline constexpr bool MoeB128UsesStreamGrid(int mode, int pass_rows) {
  return (mode == kMoeB128Stream || mode == kMoeB128Hold || mode == kMoeB128Stage) && pass_rows >= 2 && pass_rows <= 32;
}

// The unified fused-stage stream-grid kernel serves single-launch MoE for passes of 1..kMoeSgStageMaxR rows.
inline constexpr bool MoeB128UsesSgStage(int mode, int pass_rows) {
  return mode == kMoeB128Stage && pass_rows >= 1 && pass_rows <= kMoeSgStageMaxR;
}

// Complete eligibility check for MoeSgStageKernel<R> (pure function so CPU unit tests cover every fallback).
// Supported (kr, ks) pairs with cache policy 4 run MoeSgStageKernel for stock and ablated passes (when abl_mlp is
// true, MoeSgStageCombineBlock writes unablated y into abl_y_ and optional shared output into abl_ys_/wts_ before
// AblateWriteMoe); runtime top_k overrides (moe_override = true) run MoeSgStageKernel<1,...,DynK=true> at R = 1.
// FP8, route dump, expert count, loop adapter, or nonfinite route probe fall back cleanly.
inline constexpr bool MoeSgStageEligible(int mode, int pass_rows, int kr, int ks, int cache, bool native_fp8_bf16,
                                         bool layer_fp8, bool route_dump, bool ecount, bool abl_mlp, bool loop_active,
                                         bool debug_nonfinite, int kr_dn = -1, bool moe_override = false) {
  (void)abl_mlp;
  return (kr_dn < 0 || kr == kr_dn) && (!moe_override || pass_rows == 1) &&
         MoeB128UsesSgStage(mode, pass_rows) && MoeSgSupportedWidths(kr, ks) &&
         cache == 4 && !native_fp8_bf16 && !layer_fp8 && !route_dump && !ecount && !loop_active &&
         !debug_nonfinite;
}

// K4/K6 narrow decode fallback: dispatch R = 1 passes to the exact B64 body (MoeQ4Kernel<1,4,8,1>) whenever
// CRUCIBLE_MOE_B128 is active (modes 1, 2, 3, 12, 13), avoiding the legacy v0 MoeFusedKernel<1,4> path.
inline constexpr bool MoeNarrowUsesB64(int mode, int pass_rows) {
  return mode != kMoeB128Off && (mode == 1 || pass_rows == 1);
}

// The modes that launch MoeSgKernel or MoeSgStageKernel need the stream-grid control words.
inline constexpr bool MoeSgCtlNeeded(int mode) {
  return mode == kMoeB128Stream || mode == kMoeB128Hold || mode == kMoeB128Stage;
}

// MoeSgKernel shape of a stream-grid mode: K4 steps in flight (depth), the K4 body set (MoeSgKernel's NP), waves per
// SIMD (0 = the default VGPR cap kSgWaves), MoeSgKernel's OPT and the grid cap (0 = all resident blocks).
// 3: D2, bodies for 1, 2, 4 and R rows at two call sites. 12 and 13 (moe-r35b / MoeSgStage): D2 on both Qwen4
// and Flash-Next, 6 waves per SIMD, OPT with shared down units last, mid loads first, LookaheadHold between ramp and
// tail, late claim lead 16 (Qwen4) or 20 (Flash-Next), and a grid cap of 50 blocks for passes of 2..8 rows
// (40 blocks at R = 1 except the Qwen4 K4/K6 stage, 60 blocks for packed passes of 9..32 rows).
struct MoeSgShape {
  int depth, np, waves = 0, opt = 0, grid = 0, cbd = 1, packed_grid = 0;
};
inline constexpr MoeSgShape MoeSgModeShape(int mode) {
  const bool hold = mode == kMoeB128Hold || mode == kMoeB128Stage;
#ifdef QWEN4_MODEL_TARGET
  // Qwen4 has kHidden=2048 (steps=32) and kMoeInter=512 (steps=8): D=2 beats D=4 across R=1..16 on gfx1151
  // (half I-cache footprint, <= 168 VGPRs, 4..6 blocks/WGP, 0 spills across all 7 width pairs).
  // NP=2 keeps compact 1/2/4/R bodies; cbd=2 merges 2 down column blocks; packed_grid=60 saturates R=24..32.
  return hold ? MoeSgShape{2, 2, 6, 16 << 8 | 27, 50, 2, 60} : MoeSgShape{2, 1};
#else
  // Flash-Next has kHidden=2560 (steps=40, kSgDnUnits=40) and kMoeInter=640 (steps=10): D=2 divides both 40 and 10,
  // fits WGP I-cache (cutting cold-MALL 48-layer latency by 0.38..1.49 ms across R=1..8 vs D=5), and pairs with
  // NP=2 (compact 1/2/4/R K4 bodies), cbd=2 (8 KB down units), and packed_grid=60.
  return hold ? MoeSgShape{2, 2, 6, 20 << 8 | 27, 50, 2, 60} : MoeSgShape{2, 1};
#endif
}

// The modes whose MoeSgKernel / MoeSgStageKernel hold the lookahead helper (OPT bit 3): the engine starts the hold kernel.
inline constexpr bool MoeSgHoldsLookahead(int mode) {
  return MoeSgCtlNeeded(mode) && (MoeSgModeShape(mode).opt & 8) != 0;
}

// Base grid cap (0: none). The stage can override it. Decode/verify passes (2..8 rows) use `grid`;
// packed passes (9..32 rows) use `packed_grid` (60 blocks on both Qwen4 and Flash-Next).
inline constexpr int MoeSgGridCap(int mode, int pass_rows) {
  const MoeSgShape s = MoeSgModeShape(mode);
#ifdef QWEN4_MODEL_TARGET
  if (pass_rows == 1 && (mode == kMoeB128Hold || mode == kMoeB128Stage)) return 40;
#endif
  return pass_rows <= 8 ? s.grid : s.packed_grid;
}

// More resident blocks hide weight latency on the single-row K4/K6 stage.
// Keep the other grids: the dynamic route and multi-row schedules have different work per block.
inline constexpr int MoeSgStageGridCap(int mode, int rows, int kr, int ks, bool dynamic) {
#ifdef QWEN4_MODEL_TARGET
  if (mode == kMoeB128Stage && rows == 1 && kr == 4 && ks == 6 && !dynamic) return 52;
#endif
  return MoeSgGridCap(mode, rows);
}

// The grid of the stream-grid launch (moe_sg.h): `cap` persistent blocks, or fewer if not all are resident (`per`
// blocks per CU from the occupancy query, `cus` CUs). 0 means that no block fits; the caller must stop (review L2:
// a launch of 0 blocks would fail with no error check and the combine would read old partials).
inline constexpr int MoeSgGridBlocks(int cap, int per, int cus) {
  return per < 1 || cus < 1 ? 0 : std::min(cap, per * cus);
}

// The unfused stream-grid kernel serves passes of 2 rows or more (MoeB128UsesStreamGrid), so its instances are R = 2 to kMaxRows.
inline constexpr int MoeSgFirstR = 2;

// Pure host+device LDS slot mapping for SgXStage (on-the-fly Wht128Dpp -> SgX LDS layout [slot][row][q][tile][a, b]).
// Lane L (0..31) holds 4 consecutive elements of a 128-element Hadamard block:
//   - step_slot (0 or 1): even step (lanes 0..15) vs odd step (lanes 16..31)
//   - off0, off1: dword offsets inside slot[r * 32 .. r * 32 + 31] for half2(v0,v1) and half2(v2,v3).
struct MoeSgStageLdsMap {
  int step_slot;
  int off0;
  int off1;
};
MOE_SG_SWITCH_HD inline constexpr MoeSgStageLdsMap MoeSgStageLaneLds(int lane) {
  const int sp = lane >> 4;
  const int g = (lane >> 2) & 3;
  const int hi = (lane >> 1) & 1;
  const int q0 = (lane & 1) * 2;
  return {sp, 8 * q0 + 2 * g + hi, 8 * (q0 + 1) + 2 * g + hi};
}

// Packs up to 8 activation row indices (0..7) into one wave-uniform 32-bit word (4 bits per compact row).
inline constexpr uint32_t kMoeSgStageSharedRowPack = 0x76543210u;
template <typename T>
MOE_SG_SWITCH_HD inline constexpr uint32_t MoeSgStagePackRows(const T* rows, int count) {
  uint32_t packed = 0u;
  for (int i = 0; i < count && i < 8; ++i) packed |= (uint32_t(int(rows[i]) & 0xf) << (4 * i));
  return packed;
}
MOE_SG_SWITCH_HD inline constexpr int MoeSgStageUnpackRow(uint32_t packed, int r) {
  return int((packed >> (4 * r)) & 0xfu);
}

// Number of down-unit arrivals expected per 128-column Hadamard combine block (`blk = cb / 8`).
// Every live job contributes `8 / cbd` down units to each 128-column block (cbd must divide 8).
MOE_SG_SWITCH_HD inline constexpr int MoeSgStageCombExpected(int live_jobs, int cbd) {
  return live_jobs * (8 / cbd);
}

// The error text when no block of the instance for R fits on a CU (per = blocks per CU from the occupancy query).
inline std::string MoeSgNoBlockMessage(int r, int per) {
  return "moe_sg: R=" + std::to_string(r) + ": no block of the stream-grid kernel fits on a CU (occupancy " +
         std::to_string(per) + "); set CRUCIBLE_MOE_B128=0 to run without it\n";
}
}  // namespace crucible
#undef MOE_SG_SWITCH_HD
