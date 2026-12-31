// A charge that failed before midnight and is counted after it, while an update with older waiting bytes ends. The threads of
// ChargeGroup stop at its locks (tests/formal/storage-reload/step_threads.h), so the order of the events is always the same.
#include "formal/storage-reload/host_stubs.h"
#include "formal/storage-reload/step_threads.h"

#define mutex CrucibleStepMutex
#define condition_variable CrucibleStepCondition
#include "../engine/runtime/charge_group.h"
#undef mutex
#undef condition_variable
#include "../engine/gfx1151/limits.h"
#include "../engine/runtime/state_disk.h"
#include "support/disk_test_dir.h"

#include <cstdio>
#include <fstream>
#include <functional>
#include <new>
#include <thread>
#include <sys/stat.h>

namespace {

namespace fs = std::filesystem;

struct TestSnapshot {
  std::vector<int> hist;
  crucible::RetainedPrefix retained;
  crucible::ConversationResume resume;
  crucible::SnapshotBytes bytes;
  std::vector<std::pair<int, int>> qsa_layout;
};
using Disk = crucible::StateDisk<TestSnapshot>;

// Charge is private. An explicit instantiation can name it, and the friend function gives it to the test.
template <auto kMember>
struct Open {
  friend void ChargeDisk(Disk& disk, uint64_t bytes) { (disk.*kMember)(bytes); }
};
void ChargeDisk(Disk& disk, uint64_t bytes);
template struct Open<&Disk::Charge>;

// Runs at each reading of the day, on the thread that reads it. An update reads the day three times: when it takes the
// waiting bytes, before the lock of the ledger, and under that lock.
thread_local std::function<void(int)> on_reading;
thread_local int readings = 0;
std::atomic<bool> next_day{false};

std::string Today() {
  const std::string day = next_day ? "2026-12-31" : "2026-12-30";
  if (on_reading) on_reading(++readings);
  return day;
}

// A charge whose update finds no memory.
void FailCharge(Disk& disk, uint64_t bytes) {
  readings = 0;
  on_reading = [](int reading) { if (reading == 2) throw std::bad_alloc(); };
  bool refused = false;
  try {
    ChargeDisk(disk, bytes);
  } catch (const std::bad_alloc&) {
    refused = true;
  }
  on_reading = nullptr;
  assert(refused);
}

void MidnightKeepsLateFailure() {
  crucible::StateDiskOptions options;
  options.root = PickDiskTestDir("state_ledger_midnight_test").path / "state";
  options.identity = std::string(64, '1');
  options.directory = "1111111111111111-1111111111111111-1111111111111111";
  options.free_reserve = 0;
  options.log = [](const std::string&) {};
  options.free_space = [] { return uint64_t(1) << 40; };
  options.today = Today;
  constexpr uint64_t kFirst = 4, kLate = 8, kGood = 16;
  {
    Disk disk(options);
    assert(disk.Enabled());
    FailCharge(disk, kFirst);  // these bytes wait
    steps::Thread control;
    std::thread late([&] {
      steps::Control(control);
      FailCharge(disk, kLate);
    });
    control.Arrive();
    control.Go();
    assert(control.At() == steps::kLock);  // the update failed, before the end of its turn
    control.stop_after_unlock.store(true, std::memory_order_relaxed);
    control.Go();
    assert(control.At() == steps::kUnlocked);  // the turn ended, and the day count did not get the bytes
    readings = 0;
    on_reading = [&](int reading) {
      if (reading != 3) return;
      next_day = true;  // after this reading: the update writes the old day
      control.Release();
      late.join();  // its bytes wait in the new day
    };
    ChargeDisk(disk, kGood);
    on_reading = nullptr;
    assert(!late.joinable() && disk.DayWritten() == kLate);
  }
  steps::Forget();
  std::string day;
  uint64_t total = 0;
  std::ifstream(options.root / "write-ledger") >> day >> total;
  assert(day == "2026-12-31" && total == kLate);  // the stop charged them
  fs::remove_all(options.root.parent_path());
}

}  // namespace

int main() {
  ::umask(077);
  MidnightKeepsLateFailure();
  std::puts("state_ledger_midnight_test passed");
}
