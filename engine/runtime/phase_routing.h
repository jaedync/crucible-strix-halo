#pragma once
#include "../layers/moe_chunk_map.h"
#include "../layers/moe_routing_config.h"

namespace crucible {
// A full merged prompt grid at 32 experts would add several GiB to every batch server.
inline constexpr int kPhaseMoePrefillRows = 512;

// Active jobs occupy a suffix of one capacity plan. The shared chunks always stay at its end,
// so a wider request can never overwrite the next request's shared weights with routed weights.
struct MoeJobWindow { int first, count; };
constexpr MoeJobWindow MoeJobWindowFor(int rows, int top_k, int capacity) {
  return {rows * (capacity - top_k), MoeExpertJobs(rows, top_k)};
}
}  // namespace crucible
