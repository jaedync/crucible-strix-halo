// Replays the traces of ledger.qnt against engine processes that run the real ReadDailyLedger and KvWriteLedger::Charge.
// The two engines have two identities and one state folder. A kill of the model is a real SIGKILL before the renameat.
#pragma once
#include "conformance_common.h"

namespace replay::ledger {

constexpr uint64_t kDay = 1;
constexpr int kEngines = 2;

struct Slot : Gate {
  Slot() : Gate(true) {}
  bool quit = false;
  uint64_t mem = 0;  // at idle: the bytes that wait in the memory of the ledger
};
struct Shared { Slot slots[kEngines]; };
inline Slot* own = nullptr;  // in an engine process

inline void EngineHook(gate::Call& call) {
  if (own->quit) return;
  if (!call.after && call.op == gate::Op::Renameat && std::string_view(call.name) == "write-ledger") own->Stop("staged");
  if (call.after && call.op == gate::Op::Flock && (call.flags & LOCK_EX) && call.result == 0) own->Stop("locked");
}
constexpr int64_t kFrozen = 1'000'000;  // the 250 tries of a busy lock then take no time
[[noreturn]] inline void EngineMain(const std::filesystem::path& root, const std::string& id) {
  {
    KvPageSpillStore store(Config(root, id, 1 << 20, 512));
    if (!store.Enabled()) ::_exit(4);
    gate::clock = &kFrozen;
    store.ReadDailyLedger(kDay);
    gate::hook = EngineHook;
    for (;;) {
      own->mem = store.ledger_->pending_.bytes;
      own->Stop("idle");
      if (own->quit) break;
      store.ledger_->Charge(kDay, 1);  // a write of 1 byte, the unit of the model
    }
  }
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
    if (action == "start") {
      Launch(x);
    } else if (action == "lock" || action == "giveUp" || action == "charge" || action == "publish") {
      slot.Go();
    } else if (action == "kill") {
      KillAndWait(pid_[x]);
    } else if (action == "stop") {
      slot.quit = true;
      ::sem_post(&slot.go);
      int status = 0;
      ::waitpid(std::exchange(pid_[x], 0), &status, 0);
      if (status != 0) Fail("the clean stop failed");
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
    for (const Json& name : state.at("staged").Set()) model.insert(name.Int());
    if (std::filesystem::exists(folder)) {
      const std::string prefix = "write-ledger.tmp.";
      for (const auto& item : std::filesystem::directory_iterator(folder)) {
        const std::string name = item.path().filename();
        if (name.starts_with(prefix)) code.insert(std::stoll(name.substr(prefix.size())));
      }
    }
    if (model != code) Fail("the staging files differ");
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
      if (slot.At("idle")) Expect("the count in memory", engine.at("mem").Int(), int64_t(slot.mem));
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
