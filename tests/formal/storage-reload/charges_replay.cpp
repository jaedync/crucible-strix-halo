// Replays the traces of charges.qnt against the real ChargeGroup and the real ledger code of one StateDisk.
// Three threads call StateDisk::Charge. An update that fails gets EMFILE from openat, and one that throws gets std::bad_alloc
// from there. The other engine writes the ledger file itself. fsync returns at once: durability is outside of the model.
#undef _FORTIFY_SOURCE  // the fortified headers define openat too
#include "host_stubs.h"
#include "step_threads.h"

#include <cstdarg>
#include <filesystem>
#include <fstream>
#include <functional>
#include <new>
#include <thread>
#include <fcntl.h>

namespace {
constexpr int kNoFault = 0, kFail = 1, kThrow = 2;
std::atomic<int> fault{kNoFault};
std::atomic<bool> stop_after_rename{false};
}  // namespace

extern "C" int openat(int folder, const char* name, int flags, ...) {
  mode_t mode = 0;
  if (flags & O_CREAT) {
    va_list list;
    va_start(list, flags);
    mode = va_arg(list, mode_t);
    va_end(list);
  }
  if (std::strcmp(name, "write-ledger") == 0) {
    if (steps::self) steps::self->Stop(steps::kGate);
    const int now = fault.exchange(kNoFault, std::memory_order_relaxed);
    if (now == kFail) { errno = EMFILE; return -1; }
    if (now == kThrow) throw std::bad_alloc();
  }
  return int(::syscall(SYS_openat, folder, name, flags, mode));
}
extern "C" int fsync(int) { return 0; }
extern "C" int renameat(int from, const char* name, int to, const char* target) noexcept {
  const long renamed = ::syscall(SYS_renameat2, from, name, to, target, 0);
  if (steps::self && stop_after_rename.exchange(false, std::memory_order_relaxed)) steps::self->Stop(steps::kGate);
  return int(renamed);
}

#define mutex CrucibleStepMutex
#define condition_variable CrucibleStepCondition
#include <engine/runtime/charge_group.h>
#undef mutex
#undef condition_variable
#include <engine/gfx1151/limits.h>
#include <engine/runtime/state_disk.h>

namespace {

namespace fs = std::filesystem;
using namespace crucible;

struct TestSnapshot {
  std::vector<int> hist;
  RetainedPrefix retained;
  ConversationResume resume;
  SnapshotBytes bytes;
  std::vector<std::pair<int, int>> qsa_layout;
};
using Disk = StateDisk<TestSnapshot>;

constexpr int kThreads = 3;
const char* const kDays[] = {"2026-12-30", "2026-12-31"};
std::atomic<int> today{0};

int DayNumber(const std::string& day) { return day == kDays[1] ? 1 : 0; }

struct Charger {
  steps::Thread control;
  std::atomic<uint64_t> bytes{0};
  std::atomic<bool> quit{false};
  uint64_t owed = 0;     // on the replay: the waiting bytes that the update of this thread took
  bool paying = false;   // on the replay: that update renamed the file, and did not take these bytes out of memory
  bool charged = false;  // on the replay: the update of this thread ended, and its turn did not
  std::thread thread;
};

class World {
 public:
  explicit World(const fs::path& root) : root_(root) {
    fs::remove_all(root_);
    today = 0;
    StateDiskOptions options;
    options.root = root_;
    options.identity = std::string(64, '1');
    options.directory = "1111111111111111-1111111111111111-1111111111111111";
    options.free_reserve = 0;
    options.log = [](const std::string&) {};
    options.free_space = [] { return uint64_t(1) << 40; };
    options.today = [] { return std::string(kDays[today.load(std::memory_order_relaxed)]); };
    options.after_ledger = [] { if (steps::self) steps::self->Stop(steps::kNotified); };
    disk_.emplace(options);
    if (!disk_->Enabled()) wire::Fail("the store is off");
    fs::remove(root_ / "write-ledger");  // the model starts with no file
    for (Charger& charger : chargers_) {
      charger.thread = std::thread([this, &charger] {
        steps::Control(charger.control);
        for (;;) {
          charger.control.Stop(steps::kIdle);
          if (charger.quit.load(std::memory_order_relaxed)) return;
          try {
            disk_->Charge(charger.bytes.load(std::memory_order_relaxed));
          } catch (const std::bad_alloc&) {  // the writer refuses this file, and the count of the day must still have it
            charger.control.stop_after_unlock.store(false, std::memory_order_relaxed);
          }
        }
      });
      charger.control.Arrive();
    }
  }
  ~World() {
    // A trace can end in the middle of a charge. Without stops the threads finish on their own only when a real condition wakes
    // them, so the replay runs them to the end step by step.
    for (int left = 1000; left; --left) {
      bool busy = false;
      for (Charger& charger : chargers_) {
        if (charger.control.At() == steps::kIdle) continue;
        busy = true;
        if (charger.control.At() != steps::kAsleep) charger.control.Go();
      }
      if (!busy) break;
      if (left == 1) wire::Fail("the threads do not come back after the trace");
    }
    for (Charger& charger : chargers_) {
      charger.quit.store(true, std::memory_order_relaxed);
      charger.control.Release();
      charger.thread.join();
    }
    steps::Forget();
    fault = kNoFault;
    disk_.reset();
    fs::remove_all(root_);
  }

  void Do(const wire::Step& step) {
    const std::string& action = step.action;
    if (action == "enter") {
      Charger& charger = chargers_[step.Index("x")];
      charger.bytes.store(uint64_t(1) << charges_++, std::memory_order_relaxed);
      charger.control.Go();
      ExpectAt(charger, steps::kLock);
      TakeTurn(charger);
    } else if (action == "wake") {
      Charger& charger = chargers_[step.Index("x")];
      ExpectAt(charger, steps::kAwake);
      TakeTurn(charger);
    } else if (action == "ledger") {
      Charger& charger = chargers_[step.Index("x")];
      ExpectAt(charger, steps::kGate);
      const std::string& outcome = step.Str("outcome");
      fault = outcome == "ok" ? kNoFault : outcome == "fail" ? kFail : kThrow;
      // The exception of Run has no hook, so the thread then stops after its last unlock.
      if (outcome == "throw") charger.control.stop_after_unlock.store(true, std::memory_order_relaxed);
      charger.paying = outcome == "ok" && charger.owed;
      stop_after_rename = charger.paying;
      charger.control.Go();
      ExpectAt(charger, charger.paying ? steps::kGate : steps::kLock);
      charger.charged = !charger.paying;
    } else if (action == "pay") {
      Charger& charger = chargers_[step.Index("x")];
      charger.control.Go();
      ExpectAt(charger, steps::kLock);
      charger.paying = false;
      charger.charged = true;
    } else if (action == "finish") {
      Charger& charger = chargers_[step.Index("x")];
      charger.charged = false;
      charger.control.Go();
    } else if (action == "count") {
      Charger& charger = chargers_[step.Index("x")];
      charger.control.Go();
      ExpectAt(charger, steps::kIdle);
    } else if (action == "admit") {
      StateFd admission;
      const std::string refused = disk_->AdmitWriteSpace(StateMeta{}, 0, admission);
      if (!refused.empty()) wire::Fail("the admission of an empty write: " + refused);
    } else if (action == "otherCharge") {
      const auto [day, total] = File();
      constexpr uint64_t kOther = 32;
      WriteFile((day == today ? total : 0) + kOther);
    } else if (action == "midnight") {
      ++today;
    } else if (action == "stop") {
      disk_->stopping_ = true;
    } else if (action == "close") {
      if (!step.Bool("works")) fault = kFail;
      disk_.reset();
      fault = kNoFault;
    } else {
      wire::Fail("unknown action");
    }
  }

  std::string State() {
    std::ostringstream out;
    const auto [day, total] = File();
    out << "file=" << day << ":" << total;
    if (!disk_) return out.str() + " closed";
    {
      std::lock_guard lock(disk_->mutex_);
      out << " e=" << DayNumber(disk_->day_) << ":" << disk_->day_written_ << ":" << disk_->day_local_written_ << ":"
          << disk_->day_owed_;
    }
    {
      const steps::Look look;
      const auto& group = disk_->charges_;
      out << " busy=" << group.busy_ << " open=" << (group.open_ ? group.open_->bytes : 0);
    }
    for (int i = 0; i < kThreads; ++i) out << " t" << i + 1 << "=" << Pc(chargers_[i]);
    return out.str();
  }

 private:
  // The thread goes on to its wait, its result or its update. An update takes the waiting bytes first.
  void TakeTurn(Charger& charger) {
    charger.control.Go();
    if (charger.control.At() != steps::kGate) return;
    std::lock_guard lock(disk_->mutex_);
    charger.owed = disk_->day_owed_;
  }
  static void ExpectAt(const Charger& charger, steps::Place place) {
    if (charger.control.At() != place)
      wire::Fail("a thread is at place " + std::to_string(charger.control.At()) + ", not " + std::to_string(place));
  }
  static std::string Pc(const Charger& charger) {
    switch (charger.control.At()) {
      case steps::kIdle: return "idle";
      case steps::kAsleep: return "asleep";
      case steps::kAwake: return "awake";
      case steps::kGate: return charger.paying ? "paying" : "charging";
      case steps::kLock: return charger.charged ? "charged" : "lock";
      case steps::kNotified: case steps::kUnlocked: return "returned";
    }
    return "?";
  }
  std::pair<int, uint64_t> File() const {
    std::string day;
    uint64_t total = 0;
    std::ifstream(root_ / "write-ledger") >> day >> total;
    return {DayNumber(day), total};
  }
  void WriteFile(uint64_t total) const {
    const fs::path staging = root_ / "write-ledger.other";
    std::ofstream(staging) << kDays[today] << " " << total << "\n";
    fs::rename(staging, root_ / "write-ledger");
  }

  fs::path root_;
  std::optional<Disk> disk_;
  Charger chargers_[kThreads];
  int charges_ = 0;
};

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  ::umask(077);
  const fs::path root = fs::path(argv[1]) / "state";
  return wire::Main("charges", [&](const wire::Trace& trace) {
    World world(root);
    for (const wire::Step& step : trace) {
      wire::At(step);
      if (step.number) world.Do(step);
      wire::Compare(step, world.State());
    }
  });
}
