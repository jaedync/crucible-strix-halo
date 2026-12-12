// A failed pinned allocation must leave the shared cache its entire budget.
#include "../engine/serve/glm5next_reserved_frontiers.h"

#include <cassert>

namespace {
struct UnavailableBuffer {
  static inline size_t requested = 0;
  uint8_t* Allocate(size_t bytes) {
    requested = bytes;
    return nullptr;
  }
};
struct State {
  size_t total_bytes = 0;
};
}  // namespace

int main() {
  using namespace crucible::glm5next;
  Glm5NextConfig cfg;
  cfg.geom = kGlm5NextTiny;
  cfg.layer_types = cfg.geom.DefaultLayerTypes();
  cfg.mlp_layer_types = cfg.geom.DefaultMlpTypes();
  const std::vector<int> contexts{64, 128};
  constexpr size_t budget = 2 << 20;
  const auto plan = PlanSlotCheckpoints(cfg, contexts, budget);
  assert(plan.reserved && plan.reserved <= budget * 3 / 4);
  using Pool = ReservedFrontiers<State, UnavailableBuffer>;
  const size_t needed = plan.device + plan.reserved;
  Pool tight(cfg, contexts, budget, 0, needed - 1);
  assert(!UnavailableBuffer::requested && !tight.ReservedBytes());
  Pool failed(cfg, contexts, budget, 0, needed);
  assert(UnavailableBuffer::requested == plan.reserved);
  assert(!failed.ReservedBytes() && !failed.UsedBytes() && !failed.DeviceBytes());
  assert(failed.PendingBytes() == plan.device);
}
