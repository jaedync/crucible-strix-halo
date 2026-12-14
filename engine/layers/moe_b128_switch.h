// Resolution of CRUCIBLE_MOE_B128, the decode expert body: 0 the v0 MoeFusedKernel (rollback), 1 the B64 body,
// 2 the Q4 body (moe_b128.h), 3 the stream-grid kernel (moe_sg.h; the default of t28), 12 the grid-capped
// stream-grid kernel that holds the lookahead helper between its ramp and its tail (moe-r35b), 13 the unified
// fused-stage stream-grid kernel MoeSgStageKernel<1..4> for R = 1..4 (moe_sg_stage.h) with mode 12 for R >= 5.
// Unset means 13. A pure function so a CPU test can check it (tests/moe_b128_switch_test.cpp).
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
inline constexpr int kMoeSgStageMaxR = 4;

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
// Only K4 routed + K6 shared with cache policy 4 and clean stock decode (no FP8, route dump, expert count,
// ablation, loop adapter, or nonfinite route probe) enter MoeSgStageKernel; all other cases fall back cleanly.
inline constexpr bool MoeSgStageEligible(int mode, int pass_rows, int kr, int ks, int cache, bool native_fp8_bf16,
                                         bool layer_fp8, bool route_dump, bool ecount, bool abl_mlp, bool loop_active,
                                         bool debug_nonfinite) {
  return MoeB128UsesSgStage(mode, pass_rows) && kr == 4 && ks == 6 && cache == 4 && !native_fp8_bf16 && !layer_fp8 &&
         !route_dump && !ecount && !abl_mlp && !loop_active && !debug_nonfinite;
}

// The modes that launch MoeSgKernel or MoeSgStageKernel need the stream-grid control words.
inline constexpr bool MoeSgCtlNeeded(int mode) {
  return mode == kMoeB128Stream || mode == kMoeB128Hold || mode == kMoeB128Stage;
}

// MoeSgKernel shape of a stream-grid mode: K4 steps in flight (depth), the K4 body set (MoeSgKernel's NP), waves per
// SIMD (0 = the default VGPR cap kSgWaves), MoeSgKernel's OPT and the grid cap (0 = all resident blocks).
// 3: D2, bodies for 1, 2, 4 and R rows at two call sites. 12 and 13 (moe-r35b / MoeSgStage): D4 (Qwen4) or D5
// (Flash-Next), 6 waves per SIMD, OPT with shared down units last, mid loads first, LookaheadHold between ramp and
// tail, late claim lead 16 (Qwen4) or 20 (Flash-Next), and a grid cap of 50 blocks for passes of 1..8 rows.
struct MoeSgShape {
  int depth, np, waves = 0, opt = 0, grid = 0, cbd = 1, packed_grid = 0;
};
inline constexpr MoeSgShape MoeSgModeShape(int mode) {
  const bool hold = mode == kMoeB128Hold || mode == kMoeB128Stage;
#ifdef QWEN4_MODEL_TARGET
  // Qwen4 has kHidden=2048 (steps=32) and kMoeInter=512 (steps=8): D=4 divides both 32 and 8 (D=5 traps).
  // NP=2 adds compact 2-row and 4-row K4 bodies so 2..4-row routed experts at R=8..16 avoid the 8-row body;
  // cbd=2 merges 2 down column blocks (8 KB, 16 steps) to halve down-unit atomics and fences;
  // packed_grid=60 caps R=9..16 persistent blocks below 2/CU (80) to curb global atomic and L2 contention.
  return hold ? MoeSgShape{4, 2, 6, 16 << 8 | 27, 50, 2, 60} : MoeSgShape{2, 1};
#else
  // Flash-Next has kHidden=2560 (steps=40, kSgDnUnits=40) and kMoeInter=640 (steps=10): D=5 divides both 40 and 10,
  // NP=2 (compact 1/2/4/R K4 bodies) + cbd=2 (8 KB down units) + packed_grid=60 won -1.41 ms/pass at C=1 MTP-7 and
  // -3.34 ms/pass at C=8 R=32 over NP=3/cbd=1/packed_grid=0 on gfx1151.
  return hold ? MoeSgShape{5, 2, 6, 20 << 8 | 27, 50, 2, 60} : MoeSgShape{2, 1};
#endif
}

// The modes whose MoeSgKernel / MoeSgStageKernel hold the lookahead helper (OPT bit 3): the engine starts the hold kernel.
inline constexpr bool MoeSgHoldsLookahead(int mode) {
  return MoeSgCtlNeeded(mode) && (MoeSgModeShape(mode).opt & 8) != 0;
}

// The grid cap of a mode for a pass (0: none). Decode/verify passes (1..8 rows) use `grid`; packed passes (9..32 rows)
// use `packed_grid` (0 = full grid on Flash-Next, 60 blocks on Qwen4).
inline constexpr int MoeSgGridCap(int mode, int pass_rows) {
  const MoeSgShape s = MoeSgModeShape(mode);
  return pass_rows <= 8 ? s.grid : s.packed_grid;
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

// Packs up to 4 activation row indices into one wave-uniform 32-bit word (1 byte per compact row).
MOE_SG_SWITCH_HD inline constexpr uint32_t MoeSgStagePackRows(const int* rows, int count) {
  uint32_t packed = 0u;
  for (int i = 0; i < count && i < kMoeSgStageMaxR; ++i) packed |= (uint32_t(rows[i] & 0xff) << (8 * i));
  return packed;
}
MOE_SG_SWITCH_HD inline constexpr int MoeSgStageUnpackRow(uint32_t packed, int r) {
  return int((packed >> (8 * r)) & 0xffu);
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
