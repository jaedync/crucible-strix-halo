// Security review M-4: BatchPrefixCacheT frees the zeroed pair (stk_, carry_) that it allocates, when it ends and when its
// constructor throws. The class needs an engine: this test uses the fake device memory of tail_incr_test.cpp and counts
// each allocation of Zeros and each hipFree.
#define main TailIncrMain
#include "tail_incr_test.cpp"
#undef main
#include "support/disk_test_dir.h"
#include <filesystem>
#include <optional>
#include <set>

// The device memory of Zeros (engine/exl3/plans.h).
struct DeviceMemory {
  std::set<void*> live;
  int allocated = 0, freed = 0;
  int fail_at = 0;  // this allocation fails (1: the first; 0: none)
} device;
int hipFree(float* pointer) {
  assert(device.live.erase(pointer) == 1);  // allocated, and not free already
  ++device.freed;
  std::free(pointer);
  return 0;
}
int hipMemsetAsync(void* pointer, int value, size_t bytes, int) { std::memset(pointer, value, bytes); return 0; }
template<class T> T* Zeros(size_t count) {
  if (++device.allocated == device.fail_at) throw std::runtime_error("no device memory");  // crucible::HipFailed throws here
  T* pointer = static_cast<T*>(std::calloc(count, sizeof(T)));
  device.live.insert(pointer);
  return pointer;
}
namespace crucible {
double GenerationNow() { return 0; }
std::optional<uint64_t> AvailableHostMemory() { return uint64_t(1) << 40; }
}  // namespace crucible
#include "../engine/serve/batch_prefix_cache.h"

namespace {

struct FakeEngine : Engine {
  FakeEngine() { sequences_.push_back(std::make_unique<SequenceState>(4096, false, false)); }
  int PrefillRows() const { return 128; }
  int PrefillJoinRows() const { return 0; }
  int ActiveStream() const { return 0; }
  void SelectStream(int) {}
  size_t MaxSlotPooledExtraGdn() const { return 0; }
  size_t MaxSlotPooledExtraQsa() const { return 0; }
  SequenceState& ActiveSequence() { return *sequences_[0]; }
};
using PrefixCache = BatchPrefixCacheT<FakeEngine>;
constexpr size_t kBudget = size_t(64) << 20;
constexpr uint64_t kReserve = uint64_t(1) << 30;

void EndFreesThePair() {
  device = {};
  FakeEngine engine;
  {
    PrefixCache cache(engine, kBudget);
    assert(device.allocated == 2 && device.live.size() == 2);
  }
  if (!device.live.empty()) std::fprintf(stderr, "batch_prefix_cache_test: %zu buffers leaked\n", device.live.size());
  assert(device.live.empty() && device.freed == 2);
}

void FailedAllocationFreesTheFirst() {
  for (const int fail_at : {1, 2}) {
    device = {};
    device.fail_at = fail_at;
    FakeEngine engine;
    bool thrown = false;
    try {
      PrefixCache cache(engine, kBudget);
    } catch (const std::runtime_error&) {
      thrown = true;
    }
    assert(thrown && device.live.empty() && device.freed == fail_at - 1);
  }
}

// The disk tier refuses its folder after the pair exists: the constructor body throws, and no destructor of the class runs.
void RefusedDiskFreesThePair() {
  device = {};
  const auto home = PickDiskTestDir("batch_prefix_cache_test").path;
  ::setenv("HOME", home.c_str(), 1);
  FakeEngine engine;
  StateDiskOptions disk;
  disk.root = home / "states";
  disk.identity = std::string(64, '7');
  disk.directory = "no-identity-folder";
  bool thrown = false;
  try {
    PrefixCache cache(engine, kBudget, /*session_replay=*/true, 1, true, false, kReserve, disk);
  } catch (const std::invalid_argument&) {
    thrown = true;
  }
  std::filesystem::remove_all(home);
  assert(thrown && device.allocated == 2 && device.live.empty() && device.freed == 2);
}

}  // namespace

int main() {
  EndFreesThePair();
  FailedAllocationFreesTheFirst();
  RefusedDiskFreesThePair();
  std::puts("batch_prefix_cache_test passed");
}
