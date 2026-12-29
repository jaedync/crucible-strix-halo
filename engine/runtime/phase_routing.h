#pragma once
#include <algorithm>
#include <cstddef>
#include "../layers/moe_chunk_map.h"
#include "../layers/moe_routing_config.h"

namespace crucible {
// Worst-case floor for top_k = 32 phase routes; prime routes (top_k <= 12) reserve 12,288 rows on Qwen4
// (1,404.0 MiB <= 1,723.0 MiB PlanAttention at default launch, 3 x 4,096 grid chunks, 0 extra arena bytes)
// and 8,192 rows on Flash-Next (0 extra arena bytes across all launches; 16,384 rows fit at default launch).
inline constexpr int kPhaseMoePrefillRows = 512;
inline constexpr int kPhasePrimeGridChunkRows = 4096;
#ifdef QWEN4_MODEL_TARGET
inline constexpr int kPhasePrimePrefillRows = 3 * kPhasePrimeGridChunkRows;
#else
inline constexpr int kPhasePrimePrefillRows = 2 * kPhasePrimeGridChunkRows;
#endif
inline constexpr int kPhasePrimeMaxTopK = 12;
// Tile/PC MoE prefill kernels handle dynamic widths up to 16; reserve plain pg/pu slots up to this width
// so widths 13..16 keep max_plain >= kPrefillMoeTileRows - 1 and stay on tile/PC MoE kernels.
inline constexpr int kPhaseTileMaxTopK = 16;

// Maximum prefill rows a dynamic route width can launch inside the allocated MoE stage arena.
// Keeps chunks aligned to `step` when at least one full step fits so GDN anchors and prefill plans reuse cleanly.
inline constexpr int PhaseMoePrefillRowLimit(int width, int launch_rows, size_t moe_slots, size_t plain_slots,
                                             bool moe_all_tile, int tile_min_rows, int step) {
  if (launch_rows <= 0) return 0;
  if (width <= 0 || width == kTopK) return launch_rows;
  const size_t slots = size_t(width) + 1;
  const int max_tile = int(std::min<size_t>(size_t(launch_rows), moe_slots / slots));
  const int max_plain = int(std::min<size_t>(size_t(launch_rows), plain_slots / slots));
  const int plain_needed = tile_min_rows > 1 ? std::min(launch_rows, tile_min_rows - 1) : 0;
  int limit = (moe_all_tile && max_plain >= plain_needed) ? max_tile : max_plain;
  if (step > 0 && limit >= step) limit = (limit / step) * step;
  return std::max(1, limit);
}

// Active jobs occupy a suffix of one capacity plan. The shared chunks always stay at its end,
// so a wider request can never overwrite the next request's shared weights with routed weights.
struct MoeJobWindow { int first, count; };
constexpr MoeJobWindow MoeJobWindowFor(int rows, int top_k, int capacity) {
  return {rows * (capacity - top_k), MoeExpertJobs(rows, top_k)};
}
// Shared expert job start indices for device d_jobs (window-shifted) and host G.dn.jobs (unshifted).
constexpr int MoeSharedDeviceJobOffset(int rows, int top_k) { return rows * top_k; }
constexpr int MoeSharedHostJobOffset(int rows, int capacity) { return rows * capacity; }
}  // namespace crucible
