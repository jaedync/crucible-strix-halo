#pragma once
// Shared launch policy for the host tests and MoE kernels.
#include "../exl3/decode_support.h"
#include "../switches.h"
#include <algorithm>
#include <stdexcept>
#include <string_view>
namespace crucible {
constexpr int kTileRm = 12;
constexpr int kTileRows = 16 * kTileRm;

// Rank by decreasing work. Expert ID breaks ties, including unused experts.
#ifdef __HIPCC__
__host__ __device__
#endif
inline int PrefillMoeRank(const int* counts, int expert, int experts) {
  const int rows = counts[expert];
  int rank = 0;
#ifdef __HIP_DEVICE_COMPILE__
#pragma unroll 8
#endif
  for (int i = 0; i < experts; ++i)
    rank += counts[i] > rows || (counts[i] == rows && i < expert);
  return rank;
}

// Avoid a host read of the device item count. Each active expert needs one
// row for its first tile and kTileRows more for each additional tile.
constexpr int PrefillMoeDownTileLimit(int rows, int top_k, int experts) {
  const int routes = rows * top_k;
  const int active = std::min(routes, experts);
  return active + (routes - active) / kTileRows + (rows + kTileRows - 1) / kTileRows;
}

// Only the K sets that the bench envelope byte-tested take the pair path:
// routed K3 with shared K5 (3.05) and routed K4 with shared K6 (4.05). k6 is
// the engine's flag (any K6 projection); it picks the set. Other K sets keep
// FX + Mid.
template<class Experts> inline bool PrefillMoePairKSet(bool k6, int sg, int su, int sd, const Experts& experts) {
  const int kr=k6 ? 4 : 3, ks=k6 ? 6 : 5;
  bool tested=sg==ks && su==ks && sd==ks;
  for (const auto& e : experts) tested=tested && e.K[0]==kr && e.K[1]==kr && e.K[2]==kr;
  return tested;
}
// prefill-moe: the KMAX codes (PrefillMoeKmax) that the 192-row tile kernels hold (prefill_moe_tile.h): every
// code of the RM6 MoE GEMM kernels, so every K set of kSupportedMoeWidths. 0 (no kernel set) keeps trunk's path.
constexpr bool PrefillMoeTileKmax(int kmax) {
  return kmax==5 || kmax==6 || kmax==7 || kmax==8 || kmax==kPrefillMoeK7Half || kmax==kPrefillMoeK8Half ||
         kmax==kPrefillMoeK6Low;
}
// prefill-rows: the fewest launch rows of the tile path. On Flash-Next (512 experts, top-10), 4,096 rows gives
// ~80 rows/expert so the 192-row items start at 8,192 (prefill-moe.md 14). On Qwen4 (256 experts, top-8), 3,072
// rows already gives 96 rows/expert (128 at 4,096), so the 192-row tile/PC kernels start at 3,072 rows and avoid
// both 2x weight decodes and unfused pg/pu fallbacks on 5.05/h6_ng8 packs.
// Not a switch: SWITCH_CEILING allows no new name (tests/test_switch_ratchet.py).
#ifdef QWEN4_MODEL_TARGET
constexpr int kPrefillMoeTileRows = 3072;
constexpr bool PrefillMoePcKmax(int kmax) { return kmax == 5 || kmax == 6 || kmax == 7 || kmax == 8; }
#else
constexpr int kPrefillMoeTileRows = 1536;
constexpr bool PrefillMoePcKmax(int kmax) { return kmax == 5 || kmax == 6; }
#endif
constexpr bool PrefillMoeTileLaunch(int rows) { return rows >= kPrefillMoeTileRows; }
// CRUCIBLE_MOE_DOWN_LIVE: the waves of a 192-row down item multiply only the row tiles that hold rows of the expert
// (default), or all 12 row tiles (0, the rollback). The same bits (TileDownCleanItem, prefill_moe_tile.h).
constexpr bool PrefillMoeDownLiveText(const char* v) {
  if (!v || !*v || std::string_view(v) == "1") return true;
  if (std::string_view(v) == "0") return false;
  throw std::invalid_argument("CRUCIBLE_MOE_DOWN_LIVE must be 0 or 1");
}
// The engine load reads it too (ReadEngineStartSwitches), so a bad word fails the load and not the first long prompt.
inline bool PrefillMoeDownLiveOnly() { return PrefillMoeDownLiveText(SwitchText("CRUCIBLE_MOE_DOWN_LIVE")); }
}  // namespace crucible
