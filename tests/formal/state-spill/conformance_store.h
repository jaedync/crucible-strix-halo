// Replays the traces of store.qnt against one real KvPageSpillStore with its real worker thread. The worker and the thread
// that stands for the controller stop before each step of the model, and the replay lets one go at a time.
#pragma once
#include "conformance_common.h"

namespace replay::store {

// A header plus this payload ends inside the second sector. Exercise both
// the fixed read path and the exact-length digest on every successful reload.
constexpr uint64_t kPayload = 4096;
constexpr uint64_t kFile = 144 + kPayload + 32;
constexpr uint64_t kCap = 2;  // CAP of the check traces-base

struct Checkpoint { std::optional<PageKey> last_full_key; size_t charge = 0; };

struct Thread : Gate { Thread() : Gate(false) { Set("wait"); } };

enum class Role { Worker, Controller, Replay };
inline thread_local Role role = Role::Worker;  // the store makes the worker; the two others set their role
inline Thread* worker = nullptr;
inline Thread* controller = nullptr;
inline std::atomic<KvPageSpillStore*> live = nullptr;  // the worker reads it while its store starts
inline bool room = true;           // the pick of makeStaging or writeStaging
inline bool read_error = false;    // the pick of readFile
inline bool in_job = false;        // the worker is between its two critical sections
inline int writes = 0;             // write calls for the staging file of this job
inline int staging_fd = -1;
inline thread_local int read_fd = -1;
inline thread_local bool pruning = false;

// A trace can end at any step, so each new store starts with this.
inline void ForgetTrace() {
  room = true;
  read_error = in_job = false;
  writes = 0;
  staging_fd = -1;
}
inline void WorkerHook(gate::Call& call) {
  if (call.op == gate::Op::Openat && (call.flags & O_EXCL)) {
    if (!call.after) {
      in_job = true;
      writes = 0;
      worker->Stop("make");
      call.fault = room ? 0 : ENOSPC;
    } else {
      staging_fd = int(call.result);
    }
  } else if (call.op == gate::Op::Write && call.fd == staging_fd && !call.after) {
    if (writes++ == 0) worker->Stop("write");
    else if (!room) call.fault = ENOSPC;  // the header is on the disk, the payload does not fit
  }
}
inline void ControllerHook(gate::Call& call) {
  if (call.op == gate::Op::Openat && std::string_view(call.name).ends_with(".kvp")) {
    if (!call.after) {
      controller->Stop("open");
      if (read_error) { call.fault = EMFILE; controller->Stop("end"); }
      return;
    }
    if (call.result < 0) return controller->Stop("end");
    read_fd = int(call.result);
  } else if (call.op == gate::Op::Close && !call.after && call.fd == read_fd) {
    read_fd = -1;
    controller->Stop("end");  // ReadVerifiedFile is done: its StateFd closes
  }
}
inline void Hook(gate::Call& call) {
  if (role == Role::Worker) WorkerHook(call);
  else if (role == Role::Controller) ControllerHook(call);
}
inline void LockHook(pthread_mutex_t* mutex) {
  KvPageSpillStore* const store = live;
  if (!store) return;
  if (role == Role::Worker && in_job && mutex == store->mu_.native_handle()) {
    in_job = false;
    worker->Stop("finish");
  } else if (role == Role::Worker && in_job && mutex == store->disk_mu_.native_handle()) {
    worker->Stop("rename");  // the rename and the record have one critical section
  } else if (role == Role::Controller && pruning && mutex == store->disk_mu_.native_handle()) {
    pruning = false;
    controller->Stop("prune");
  }
}

class World {
 public:
  explicit World(const std::filesystem::path& root) : root_(root), pool_(PoolConfig()) {
    ::sem_init(&task_ready_, 0, 0);
    role = Role::Replay;
    ForgetTrace();
    MakeRoot(root_);
    worker = &worker_;
    controller = &controller_;
    gate::hook = Hook;
    gate::before_lock = LockHook;
    Open();
    controller_thread_ = std::thread([this] { ControllerLoop(); });
  }
  ~World() {
    // The trace can end at any step: let both threads run free.
    gate::hook = nullptr;
    gate::before_lock = nullptr;
    for (int i = 0; i < 100; ++i) { ::sem_post(&worker_.go); ::sem_post(&controller_.go); }
    ::sem_post(&task_ready_);  // with no task: the controller thread takes a last task before it ends
    controller_thread_.join();
    store_.reset();
    live = nullptr;
  }

  void Do(const std::string& action, const Trace& trace, size_t i) {
    const Json& before = trace.states[i - 1];
    if (action == "enqueue") {
      const std::string k = trace.Pick(i, "k").Str();
      store_->EnqueueSpill(int32_t(before.at("nextId").Int()), Key(Tag(k)), Payload(k), 0, k == "B");
      if (k == "A") {  // the pool evicted the last full page of an off-grid checkpoint
        if (checkpoints_.empty()) { checkpoints_.push_back({Key(Tag("A")), 1}); ++used_; }
        pruned_at_ = UINT64_MAX;
      }
    } else if (action == "drain") {
      std::vector<std::pair<int64_t, bool>> model, code;
      for (const Json& item : before.at("done").List()) model.emplace_back(item.at("id").Int(), item.at("ok").Bool());
      for (const auto& item : store_->DrainCompleted()) code.emplace_back(item.page_id, item.succeeded);
      if (model != code) Fail("DrainCompleted gives other completions than the model");
    } else if (action == "readStart") {
      reading_ = trace.Pick(i, "k").Str();
      Submit([this] {
        std::vector<uint8_t> page(kPayload);
        served_ = store_->TryReloadPage(Key(Tag(reading_)), page.data(), page.size());
        right_ = page == Payload(reading_);
      });
      controller_.Arrive();
    } else if (action == "readFile") {
      read_error = trace.Pick(i, "error").Bool();
      controller_.Go();
    } else if (action == "readEnd") {
      controller_.Go();
      const bool good = before.at("c").at("got").Str() == "good";
      Expect("the reload result", good, served_);
      if (served_ && !right_) Fail("the reload returned other bytes than the page");
    } else if (action == "pruneStart") {
      Submit([this] {
        pruning = true;
        crucible::PruneOrphanedOffGridCheckpoints(pool_, store_.get(), checkpoints_, used_, pruned_at_, recheck_);
        pruning = false;
      });
      controller_.Arrive();
    } else if (action == "pruneEnd") {
      controller_.Go();
    } else if (action == "stop") {
      Submit([this] { store_.reset(); live = nullptr; });
    } else if (action == "join") {
      controller_.Arrive();
      checkpoints_.clear();
      used_ = 0;
      recheck_ = false;
      worker_.Set("wait");
    } else if (action == "exit") {  // no gate: the worker returns by itself
    } else if (action == "start") {
      Open();
      Reorder(store_->probation_lru_, trace.states[i].at("lru").at("prob"));
      Reorder(store_->protected_lru_, trace.states[i].at("lru").at("prot"));
    } else if (action == "pop") {
      if (before.at("c").at("pc").Str() != "join") Pause(false);  // after a stop the worker takes the next job itself
      worker_.Arrive();
      if (before.at("c").at("pc").Str() != "join") Pause(true);
    } else if (action == "makeStaging" || action == "writeStaging") {
      room = trace.Pick(i, "room").Bool();
      worker_.Go();
    } else if (action == "rename") {
      worker_.Go();
    } else if (action == "finish") {
      const size_t done = before.at("done").List().size();
      worker_.Set("wait");
      ::sem_post(&worker_.go);
      if (before.at("c").at("pc").Str() == "join") return;  // the store can be gone at any time from here
      std::unique_lock<std::mutex> lock(store_->mu_);
      if (!store_->done_cv_.wait_for(lock, std::chrono::seconds(60), [&] { return store_->completed_.size() > done; }))
        Fail("the worker gave no completion");
    } else if (action == "rot") {
      Damage(trace.Pick(i, "k").Str());
    } else {
      Fail("unknown action");
    }
  }

  void Compare(const Json& state) {
    CompareDisk(state);
    const Json& c = state.at("c");
    const bool stopping = c.at("pc").Str() == "join";
    if (!state.at("up").Bool()) return;
    if (!stopping) {
      Expect("controller", c.at("pc").Str(), std::string(controller_.At("wait") ? "idle" : controller_.at));
      if (c.at("pc").Str() == "idle") {
        const bool looks = recheck_ || pruned_at_ != pool_.Stats().cold_evictions;
        Expect("checkpoint", state.at("ckpt").Str(), std::string(checkpoints_.empty() ? "none" : looks ? "check" : "clean"));
      }
    }
    // After a stop the worker takes each next job without a gate, and the store goes with the last one: only the disk counts.
    if (stopping) return;
    Expect("worker", state.at("w").at("pc").Str(), std::string(worker_.at));
    std::lock_guard<std::mutex> lock(store_->mu_);
    std::string model, code;
    for (const Json& job : state.at("queue").List()) model += std::to_string(job.at("id").Int()) + job.at("key").Str() + " ";
    for (const auto& job : store_->queue_) code += std::to_string(job.page_id) + NameOf(store_->PageFileStem(job.key) + ".kvp") + " ";
    Expect("queue", model, code);
    Expect("writing", state.at("w").at("pc").Str() != "wait", store_->writing_);
    model = code = "";
    for (const Json& item : state.at("done").List()) model += std::to_string(item.at("id").Int()) + (item.at("ok").Bool() ? "+ " : "- ");
    for (const auto& item : store_->completed_) code += std::to_string(item.page_id) + (item.succeeded ? "+ " : "- ");
    Expect("completions", model, code);
    std::lock_guard<std::mutex> disk(store_->disk_mu_);
    Expect("probation LRU", Names(state.at("lru").at("prob")), Names(store_->probation_lru_));
    Expect("protected LRU", Names(state.at("lru").at("prot")), Names(store_->protected_lru_));
    const uint64_t entries = store_->probation_lru_.size() + store_->protected_lru_.size();
    Expect("disk_map_", entries, uint64_t(store_->disk_map_.size()));
    Expect("disk_used_bytes_", entries * kFile, store_->disk_used_bytes_);
    Expect("protected_used_bytes_", store_->protected_lru_.size() * kFile, store_->protected_used_bytes_);
    Expect("spilled_kv_pages_", entries, store_->spilled_kv_pages_);
  }

 private:
  static KvPagePoolConfig PoolConfig() {
    KvPagePoolConfig config;
    config.total_pages = 4;
    return config;
  }
  static uint32_t Tag(const std::string& k) { return uint32_t(k.at(0)); }
  static std::vector<uint8_t> Payload(const std::string& k) { return std::vector<uint8_t>(kPayload, uint8_t(k.at(0))); }
  std::filesystem::path FileOf(const std::string& k) const { return folder_ / (stems_.at(k) + ".kvp"); }
  std::string NameOf(const std::string& file) const {
    for (const auto& [k, stem] : stems_) if (file == stem + ".kvp") return k;
    return "?";
  }
  static std::string Names(const Json& keys) {
    std::string out;
    for (const Json& k : keys.List()) out += k.Str() + " ";
    return out;
  }
  std::string Names(const std::list<KvPageSpillStore::DiskEntry>& entries) const {
    std::string out;
    for (const auto& entry : entries) out += NameOf(entry.name) + " ";
    return out;
  }

  void Open() {
    store_ = std::make_unique<KvPageSpillStore>(Config(root_, "engine", kCap * kFile, kPayload));
    if (!store_->Enabled()) Fail("the store is off");
    live = store_.get();
    folder_ = store_->PageDirectory();
    for (const char* k : {"A", "B", "C"}) stems_[k] = store_->PageFileStem(Key(Tag(k)));
    Pause(true);
  }
  void Pause(bool paused) {
    { std::lock_guard<std::mutex> lock(store_->mu_); store_->paused_for_test_ = paused; }
    store_->cv_.notify_all();
  }
  // Directory order gives the first LRU order of a start, and a trace picks one order.
  void Reorder(std::list<KvPageSpillStore::DiskEntry>& entries, const Json& keys) {
    if (entries.size() != keys.List().size()) Fail("the start found other files than the model");
    for (const Json& k : keys.List()) {
      const auto entry = std::find_if(entries.begin(), entries.end(), [&](const auto& e) { return NameOf(e.name) == k.Str(); });
      if (entry == entries.end()) Fail("the start did not find " + k.Str());
      entries.splice(entries.end(), entries, entry);
    }
  }
  void Damage(const std::string& k) {
    std::fstream file(FileOf(k), std::ios::binary | std::ios::in | std::ios::out);
    file.seekp(200);
    file.put('\0');
    if (!file.flush()) Fail("cannot damage " + k);
  }

  void ControllerLoop() {
    role = Role::Controller;
    for (;;) {
      while (::sem_wait(&task_ready_) != 0) {}
      if (!task_) return;
      std::exchange(task_, nullptr)();
      controller_.Set("wait");
      ::sem_post(&controller_.arrive);
    }
  }
  void Submit(std::function<void()> task) {
    task_ = std::move(task);
    ::sem_post(&task_ready_);
  }

  void CompareDisk(const Json& state) {
    for (const auto& [key, want] : state.at("file").Pairs()) {
      const std::string k = key.Str();
      std::ifstream in(FileOf(k), std::ios::binary);
      std::string got = "none";
      if (in) {
        const std::string bytes((std::istreambuf_iterator<char>(in)), {});
        const auto page = Payload(k);
        got = bytes.size() == kFile && std::equal(page.begin(), page.end(), bytes.begin() + 144, [](uint8_t a, char b) { return a == uint8_t(b); }) ? "good" : "bad";
      }
      Expect("the file of " + k, want.Str(), got);
    }
    std::set<std::string> model, code;
    for (const Json& k : state.at("staged").Set()) model.insert(k.Str());
    for (const auto& item : std::filesystem::directory_iterator(folder_)) {
      const std::string name = item.path().filename();
      if (const size_t part = name.find(".tmp."); part != name.npos) code.insert(NameOf(name.substr(0, part)));
    }
    if (model != code) Fail("the staging files differ");
  }

  std::filesystem::path root_, folder_;
  KvPagePool pool_;
  std::unique_ptr<KvPageSpillStore> store_;
  std::map<std::string, std::string> stems_;
  Thread worker_, controller_;
  sem_t task_ready_;
  std::function<void()> task_;
  std::thread controller_thread_;
  std::string reading_;
  bool served_ = false, right_ = false;
  std::list<Checkpoint> checkpoints_;
  size_t used_ = 0;
  uint64_t pruned_at_ = 0;
  bool recheck_ = false;
};

inline void Replay(const std::filesystem::path& root, const Trace& trace) {
  where = trace.name + " step 0 init";
  World world(root);
  world.Compare(trace.states.front());
  for (size_t i = 1; i < trace.states.size(); ++i) {
    where = trace.name + " step " + std::to_string(i) + " " + trace.Action(i);
    world.Do(trace.Action(i), trace, i);
    world.Compare(trace.states[i]);
  }
}

}  // namespace replay::store
