// Use host copies to inject a synchronous failure at the GLM frontier publication boundary.
#include <cassert>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>
#include "../engine/runtime/batch_admission.h"

constexpr int hipSuccess = 0;
int hipHostMalloc(uint8_t** buf, size_t length) {
  *buf = static_cast<uint8_t*>(std::malloc(length));
  return *buf ? hipSuccess : 1;
}
int hipGetLastError() { return 1; }
int hipHostFree(uint8_t* buf) { std::free(buf); return hipSuccess; }
#define HIP_OK_CLEANUP(op) assert((op) == hipSuccess)

namespace crucible::glm5next {
std::optional<uint64_t> AvailableHostMemory() { return 1 << 20; }
struct Glm5NextDeviceState {
  int pos = 0, mtp_warmed_pos = 0, value = 0;
  bool interrupt = false;
};
struct PrefixSnapshot {
  static void SaveTo(const Glm5NextDeviceState& state, uint8_t* dest) {
    std::memcpy(dest, &state.value, sizeof(int));
    if (state.interrupt) throw std::runtime_error("interrupted copy");
  }
  static void RestoreFrom(Glm5NextDeviceState& state, int pos, int mtp, const uint8_t* src) {
    state.pos = pos;
    state.mtp_warmed_pos = mtp;
    std::memcpy(&state.value, src, sizeof(int));
  }
};
}  // namespace crucible::glm5next
#include "../engine/serve/glm5next_reserved_frontiers.h"

int main() {
  using namespace crucible;
  using namespace crucible::glm5next;
  ConversationPolicy policy;
  policy.prefill_rows = 8;
  ReservedFrontiers off(true, 32768, UINT64_MAX);
  assert(!off.ReservedBytes());
  ReservedFrontiers slots(true, 32768, 0);
  assert(slots.ReservedBytes() == 24576);
  const auto save = [&](int id, bool interrupt = false) {
    const std::vector<int> ids(8, id);
    assert(slots.Save({8, 7, id, interrupt}, ids, policy, true, sizeof(int)));
  };
  const auto lookup = [&](int id) {
    const std::vector<int> ids(16, id);
    auto hit = slots.Find(ids, policy, true);
    if (!hit.length) return false;
    Glm5NextDeviceState restored;
    slots.Restore(restored, hit);
    assert(restored.pos == 8 && restored.mtp_warmed_pos == 7 && restored.value == id);
    return true;
  };
  save(1);
  save(2);
  assert(lookup(1));
  save(3);
  assert(!lookup(2) && lookup(1) && lookup(3));
  bool failed = false;
  try { save(3, true); } catch (const std::runtime_error&) { failed = true; }
  assert(failed && !lookup(3));
  save(4);
  assert(lookup(1) && lookup(4));  // Reuse the failed slot, not the remaining good checkpoint.
  assert(slots.UsedBytes() == 18 * sizeof(int));
}
