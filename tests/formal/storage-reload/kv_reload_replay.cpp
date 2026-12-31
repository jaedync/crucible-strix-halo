// Replays the traces of kv_reload.qnt against the real KvReadAhead inside a real PageReload of a KvPageSpillStore.
// The caller and the two threads stop at each lock and wait. The spill thread of the store runs without stops: the replay
// waits for the end of each write.
#include "step_threads.h"

#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <optional>
#include <thread>
#include <fcntl.h>
#include <sys/stat.h>

#define mutex CrucibleStepMutex
#define condition_variable CrucibleStepCondition
#include "engine/runtime/kv_read_ahead.h"
#undef mutex
#undef condition_variable
#include "engine/runtime/kv_spill_io.h"

namespace {

namespace fs = std::filesystem;
using crucible::PageKey;
using crucible::nemochonk::KvPageSpillStore;
using crucible::nemochonk::KvReadAhead;
using crucible::nemochonk::SpillStoreConfig;

constexpr int kCount = 4, kWorkers = 2, kCap = 4;
constexpr size_t kWindow = 3, kPayload = 8192, kFile = 144 + kPayload + 32;

PageKey Key(int page) {
  PageKey key{};
  key.prefix_block_hash[0] = uint8_t(page + 1);
  return key;
}
std::vector<uint8_t> Payload(int page) {
  std::vector<uint8_t> bytes(kPayload);
  for (size_t i = 0; i < bytes.size(); ++i) bytes[i] = uint8_t(page * 37 + i * 7 + (i >> 8));
  return bytes;
}

class World {
 public:
  World(const fs::path& root, int gone) : root_(root) {
    fs::remove_all(root_);
    fs::create_directories(root_);
    SpillStoreConfig config;
    config.state_dir = root_.string();
    config.max_disk_bytes = kCap * kFile;
    config.page_payload_bytes = kPayload;
    config.runtime_identity = KvPageSpillStore::ComputeRuntimeIdentity("engine");
    config.log = [](const std::string&) {};
    store_.emplace(config);
    if (!store_->Enabled()) wire::Fail("the store is off");
    for (int page = 0; page < kCount; ++page) {
      keys_.push_back(Key(page));
      if (page != gone) Write(page);
    }
    if (gone < 0)  // an earlier reload used these
      for (int page : {0, 2}) store_->TouchDiskEntry(store_->PageFileStem(Key(page)) + ".kvp");
    caller_ = std::thread([this] { Caller(); });
    control_.Arrive();
    for (auto& worker : workers_) worker.Arrive();
  }
  ~World() {
    // A trace can end at any step: let the threads that work finish, end the reload, and let all of them go.
    for (int left = 1000; left; --left) {
      bool busy = false;
      for (steps::Thread* thread : {&control_, &workers_[0], &workers_[1]}) {
        const auto place = thread->At();
        const bool caller = thread == &control_;
        if (place == steps::kAsleep || (caller && (place == steps::kIdle || closing_)) || (!caller && Exited(thread))) continue;
        busy = true;
        Step(*thread);
      }
      if (!busy) {
        if (closed_) break;
        if (closing_) Join();
        else if (control_.At() == steps::kIdle) Close();
        else wire::Fail("the threads do not come back after the trace");
      }
    }
    command_.store(kQuit, std::memory_order_relaxed);
    control_.Release();
    caller_.join();
    steps::Forget();
    store_.reset();
    fs::remove_all(root_);
  }

  void Do(const wire::Step& step) {
    const std::string& action = step.action;
    if (action == "claim" || action == "read" || action == "publish") {
      steps::Thread& worker = workers_[step.Index("x")];
      const bool reads = item_[&worker - workers_] >= 0 && worker.At() == steps::kUnlocked;
      if (reads != (action == "read")) wire::Fail("the thread is at another step");
      Step(worker);
    } else if (action == "nextPage") {
      Command(kNext);
      ExpectAt(steps::kLock);
      ++next_;
      control_.Go();
    } else if (action == "look") {
      ExpectAt(steps::kAwake);
      control_.Go();
    } else if (action == "take") {
      ExpectAt(steps::kUnlocked);
      control_.Go();
      ExpectAt(steps::kIdle);
    } else if (action == "spill") {
      Write(step.Int("page"));
    } else if (action == "damage") {
      const auto path = store_->PageDirectory() / (store_->PageFileStem(Key(step.Int("page"))) + ".kvp");
      const crucible::StateFd fd(::open(path.c_str(), O_WRONLY | O_CLOEXEC));
      const uint8_t wrong = uint8_t(~Payload(step.Int("page"))[4000]);
      if (::pwrite(fd.Get(), &wrong, 1, 144 + 4000) != 1) wire::Fail("cannot change the file");
    } else if (action == "close") {
      Close();
    } else if (action == "joined") {
      Join();
    } else {
      wire::Fail("unknown action");
    }
  }

  std::string State() {
    std::ostringstream out;
    if (closed_) {
      out << "caller=closed";
    } else {
      const steps::Look look;
      const KvReadAhead& ahead = *reload_->ahead_;
      out << "claimed=" << ahead.claimed_ << " head=" << ahead.head_ << " stop=" << ahead.stop_ << " slots=";
      for (const auto& slot : ahead.slots_)
        out << (slot.state == KvReadAhead::State::Read ? 'R' : slot.state == KvReadAhead::State::Reading ? '.' : '-');
      for (int i = 0; i < kWorkers; ++i) out << " w" << i + 1 << "=" << WorkerPc(i);
      out << " caller=" << CallerPc();
    }
    std::lock_guard lock(store_->disk_mu_);
    out << " prob=" << Pages(store_->probation_lru_) << " prot=" << Pages(store_->protected_lru_)
        << " reloaded=" << store_->PagesReloadedTotal();
    size_t files = 0;
    for (const auto& file : fs::directory_iterator(store_->PageDirectory())) files += file.path().extension() == ".kvp";
    if (files != store_->disk_map_.size()) wire::Fail("the index and the files differ");
    return out.str();
  }

 private:
  enum { kNext = 1, kEnd, kQuit };

  void Write(int page) {
    store_->EnqueueSpill(page, Key(page), Payload(page));
    store_->Flush();
    store_->DrainCompleted();
  }
  // On the caller: the bytes of the last page must still be there when it asks for the next one.
  void CheckPayload() const {
    if (payload_ && std::memcmp(payload_, Payload(taken_ - 1).data(), kPayload) != 0) wire::Fail("the bytes of the page are wrong");
  }
  void Caller() {
    steps::Control(control_);
    // PageReload makes its KvReadAhead from the page size. This replay needs three slots and two threads, so it starts
    // PageReload without threads and gives it the object that its constructor makes (kv_spill_io.h, PageReload).
    reload_.emplace(*store_, std::span<const PageKey>(keys_).first(1), kPayload);
    if (reload_->ahead_) wire::Fail("a reload of one page has threads");
    const_cast<std::span<const PageKey>&>(reload_->keys_) = keys_;
    steps::recruits.store(workers_, std::memory_order_relaxed);
    reload_->ahead_.emplace(keys_.size(), (kFile + 4095) / 4096 * 4096, KvReadAhead::Limits{kWorkers, kWindow},
                            [this](size_t item, std::span<uint8_t> out) { return store_->ReadPageAhead(keys_[item], kPayload, out); });
    if (reload_->ahead_->ThreadsForTest() != kWorkers) wire::Fail("too few threads");
    control_.stop_after_unlock.store(true, std::memory_order_relaxed);
    for (;;) {
      control_.Stop(steps::kIdle);
      const int command = command_.load(std::memory_order_relaxed);
      if (command == kQuit) return;
      CheckPayload();
      if (command == kNext) {
        payload_ = reload_->Next();
        ++taken_;
        CheckPayload();
        source_.store(!payload_ ? 0 : payload_ == reload_->own_.data() ? 1 : 2, std::memory_order_relaxed);
      } else {
        payload_ = nullptr;
        reload_->ahead_.reset();
      }
    }
  }

  void Command(int command) {
    ExpectAt(steps::kIdle);
    command_.store(command, std::memory_order_relaxed);
    control_.Go();
  }
  // One step of a thread, and the item that it claimed in it.
  void Step(steps::Thread& thread) {
    if (&thread == &control_) return control_.Go();
    const size_t before = Claimed();
    const bool reads = thread.At() == steps::kUnlocked;
    thread.stop_after_unlock.store(true, std::memory_order_relaxed);
    thread.Go();
    if (reads) return;
    const size_t after = Claimed();
    item_[&thread - workers_] = after > before ? int(before) : -1;
  }
  size_t Claimed() {
    const steps::Look look;
    return reload_->ahead_->claimed_;
  }
  bool Exited(const steps::Thread* thread) const { return thread->At() == steps::kUnlocked && item_[thread - workers_] < 0; }
  void Close() {
    Command(kEnd);
    ExpectAt(steps::kLock);
    control_.stop_after_notify.store(true, std::memory_order_relaxed);
    control_.Go();
    ExpectAt(steps::kUnlocked);
    control_.Go();
    ExpectAt(steps::kNotified);
    closing_ = true;
  }
  void Join() {
    for (auto& worker : workers_) {
      if (!Exited(&worker)) wire::Fail("a thread did not see the stop");
      worker.Release();
    }
    control_.Go();
    ExpectAt(steps::kIdle);
    closed_ = true;
  }
  void ExpectAt(steps::Place place) const {
    if (control_.At() != place)
      wire::Fail("the caller is at place " + std::to_string(control_.At()) + ", not " + std::to_string(place));
  }
  std::string WorkerPc(int i) const {
    const std::string item = ":" + std::to_string(item_[i]);
    switch (workers_[i].At()) {
      case steps::kLock: return item_[i] < 0 ? "start" : "read" + item;
      case steps::kUnlocked: return item_[i] < 0 ? "exit" : "reading" + item;
      case steps::kAsleep: return "asleep";
      case steps::kAwake: return "awake";
      default: return "?";
    }
  }
  std::string CallerPc() const {
    const std::string item = ":" + std::to_string(next_ - 1);
    if (closing_) return "closing";
    switch (control_.At()) {
      case steps::kIdle:
        if (!next_) return "ready";
        return "use" + item + (source_ == 2 ? ":slot" : source_ == 1 ? ":own" : ":none");
      case steps::kUnlocked: return "got" + item;
      case steps::kAsleep: return "asleep" + item;
      case steps::kAwake: return "awake" + item;
      default: return "?";
    }
  }
  template <class List>
  std::string Pages(const List& list) const {
    std::string out;
    for (const auto& entry : list)
      for (int page : {0, 1, 2, 3, 10, 11})
        if (entry.name == store_->PageFileStem(Key(page)) + ".kvp") out += std::to_string(page) + ",";
    return out;
  }

  fs::path root_;
  std::vector<PageKey> keys_;
  std::optional<KvPageSpillStore> store_;
  std::optional<KvPageSpillStore::PageReload> reload_;
  steps::Thread control_, workers_[kWorkers];
  int item_[kWorkers] = {-1, -1};  // the item that a thread claimed, or -1
  std::atomic<int> command_{0}, source_{0};
  int next_ = 0;                                       // on the replay: the calls of Next
  const uint8_t* payload_ = nullptr;                   // on the caller
  int taken_ = 0;                                      // on the caller
  bool closing_ = false, closed_ = false;
  std::thread caller_;
};

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  ::umask(077);
  const fs::path root = fs::path(argv[1]) / "state";
  return wire::Main("kv_reload", [&](const wire::Trace& trace) {
    wire::At(trace.front());
    steps::recruits.store(nullptr, std::memory_order_relaxed);
    World world(root, trace.front().Int("gone"));
    for (const wire::Step& step : trace) {
      wire::At(step);
      if (step.number) world.Do(step);
      wire::Compare(step, world.State());
    }
  });
}
