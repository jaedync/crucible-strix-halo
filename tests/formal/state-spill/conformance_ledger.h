// Replays the traces of ledger.qnt against engine processes that run the real ReadDailyLedger, KvWriteLedger::Charge and
// ~KvWriteLedger.
// The two engines have two identities and one state folder. A kill of the model is a real SIGKILL before the renameat.
#pragma once
#include "conformance_common.h"

namespace replay::ledger {

constexpr uint64_t kDay = 1;
constexpr int kEngines = 2;

struct Slot : Gate {
  Slot() : Gate(true) {}
  bool quit = false;
  uint64_t mem = 0;  // at a gate without the lock: the bytes that wait in the memory of the ledger
};
struct Shared { Slot slots[kEngines]; };
inline Slot* own = nullptr;  // in an engine process

inline crucible::KvWriteLedger* own_ledger = nullptr;
inline int lock_fd = -1;  // the ledger lock that this process has

inline void StopAt(const char* gate) {
  own->mem = own_ledger->pending_.bytes;
  own->Stop(gate);
}
inline void EngineHook(gate::Call& call) {
  const std::string_view name = call.name;
  if (!call.after && call.op == gate::Op::Renameat && name == "write-ledger") StopAt("staged");
  if (call.after && call.op == gate::Op::Flock && (call.flags & LOCK_EX) && call.result == 0) {
    lock_fd = call.fd;
    StopAt("locked");
  }
  if (call.after && call.op == gate::Op::Close && call.fd == lock_fd) lock_fd = -1;
  // The steps of a stop: the look for parked names, the tries of the lock, and the parked name.
  if (!own->quit || call.after || call.op != gate::Op::Openat || lock_fd >= 0) return;
  if (name == ".") StopAt("check");
  if (name == "write-ledger.lock") StopAt("lock");
  if (name.starts_with("write-ledger.tmp.")) StopAt("park");
}
constexpr int64_t kFrozen = 1'000'000;  // the 250 tries of a busy lock then take no time
[[noreturn]] inline void EngineMain(const std::filesystem::path& root, const std::string& id) {
  {
    KvPageSpillStore store(Config(root, id, 1 << 20, 512));
    if (!store.Enabled()) ::_exit(4);
    gate::clock = &kFrozen;
    store.ReadDailyLedger(kDay);
    own_ledger = &*store.ledger_;
    gate::hook = EngineHook;
    for (;;) {
      StopAt("idle");
      if (own->quit) break;
      store.ledger_->Charge(kDay, 1);  // a write of 1 byte, the unit of the model
    }
    store.ledger_.reset();
    gate::hook = nullptr;
  }
  own->Set("off");
  ::sem_post(&own->arrive);
  ::_exit(0);
}

class World {
 public:
  explicit World(const std::filesystem::path& root) : root_(root) { MakeRoot(root_); }
  ~World() {
    for (pid_t& pid : pid_) KillAndWait(pid);
    FreeShared(shared_);
  }

  void Do(const std::string& action, int x) {
    Slot& slot = shared_->slots[x];
    static const std::set<std::string> steps{"lock", "giveUp", "charge", "publish", "stop", "check", "stopLock", "stopBusy", "park"};
    if (action == "start") {
      Launch(x);
    } else if (steps.contains(action)) {
      if (action == "stop") slot.quit = true;
      slot.Go();
      if (!slot.At("off")) return;
      int status = 0;
      ::waitpid(std::exchange(pid_[x], 0), &status, 0);
      if (status != 0) Fail("the clean stop failed");
    } else if (action == "kill") {
      KillAndWait(pid_[x]);
    } else {
      Fail("unknown action");
    }
  }

  void Compare(const Json& state) {
    const auto folder = root_ / "kv_pages_v1";
    uint64_t day = 0, total = 0;
    std::ifstream(folder / "write-ledger") >> day >> total;
    Expect("the ledger", state.at("total").Int(), int64_t(total));
    std::set<int64_t> model, code;
    int64_t parked = 0;
    for (const Json& name : state.at("staged").Set()) model.insert(name.Int());
    if (std::filesystem::exists(folder)) {
      const std::string prefix = "write-ledger.tmp.";
      for (const auto& item : std::filesystem::directory_iterator(folder)) {
        const std::string name = item.path().filename();
        if (!name.starts_with(prefix)) continue;
        const std::string number = name.substr(prefix.size());
        if (number[0] == '0') {  // "0", the day and the bytes with 20 digits each, and a serial
          Expect("the day of a parked name", kDay, uint64_t(std::stoull(number.substr(1, 20))));
          parked += std::stoll(number.substr(21, 20));
        } else {
          code.insert(std::stoll(number));
        }
      }
    }
    if (model != code) Fail("the staging files differ");
    Expect("the parked bytes", state.at("parked").Int(), parked);
    struct stat lock{};
    const bool made = ::stat((folder / "write-ledger.lock").c_str(), &lock) == 0;
    for (int x = 0; x < kEngines; ++x) {
      if (pid_[x] && made)
        Expect("the lock", state.at("holder").Str() == "e" + std::to_string(x + 1), HoldsFlock(pid_[x], lock.st_ino, "WRITE"));
      const Json& engine = state.at("e").Get("e" + std::to_string(x + 1));
      Expect("the engine runs", engine.at("up").Bool(), pid_[x] != 0);
      if (!pid_[x]) continue;
      const Slot& slot = shared_->slots[x];
      Expect("gate", engine.at("pc").Str(), std::string(slot.at));
      if (!slot.At("locked") && !slot.At("staged")) Expect("the count in memory", engine.at("mem").Int(), int64_t(slot.mem));
    }
  }

 private:
  void Launch(int x) {
    Slot& slot = shared_->slots[x];
    slot.Drain();
    slot.quit = false;
    const pid_t child = ForkChild();
    if (child == 0) {
      own = &slot;
      EngineMain(root_, "engine " + std::to_string(x));
    }
    pid_[x] = child;
    slot.Arrive();
  }

  std::filesystem::path root_;
  Shared* shared_ = MakeShared<Shared>();
  pid_t pid_[kEngines] = {};
};

inline void Replay(const std::filesystem::path& root, const Trace& trace) {
  where = trace.name + " step 0 init";
  World world(root);
  world.Compare(trace.states.front());
  for (size_t i = 1; i < trace.states.size(); ++i) {
    const std::string x = trace.Pick(i, "x").Str();
    where = trace.name + " step " + std::to_string(i) + " " + trace.Action(i) + " " + x;
    world.Do(trace.Action(i), x.back() - '1');
    world.Compare(trace.states[i]);
  }
}

}  // namespace replay::ledger
