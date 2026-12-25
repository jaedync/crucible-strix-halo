// Replays the traces of siblings.qnt against engine processes that run the real KvPageSpillStore and StateSiblings.
// Each engine is a child process. It stops before each system call that is an action of the model, and the replay lets one
// go at a time. A kill of the model is a real SIGKILL, so the kernel drops the real flocks.
#pragma once
#include "conformance_common.h"

namespace replay::siblings {

constexpr uint64_t kPayload = 512;
constexpr uint64_t kFile = 144 + kPayload + 32;  // kHeaderBytes, payload, kDigestBytes
constexpr int kEngines = 3;

// Shared between the replay and one engine process.
// `at` is a pc of the model, "own" (an eviction) or "exit".
struct Slot : Gate {
  Slot() : Gate(true) {}
  char call[8] = "";              // at rm_files: "list", "file" or "lock"
  int result = 0;                 // of the last call at a gate
  uint64_t own = 0, bytes = 0;    // at idle: DiskFileCount and siblings_->Bytes() in files
  int64_t seconds = 1'000'000;    // the clock of the engine: it moves only for writeScan
};
struct Shared { std::atomic<bool> full; Slot slots[kEngines]; };

// --- The engine process -------------------------------------------------------------------------------------------------
struct Engine {
  Shared* shared = nullptr;
  Slot* slot = nullptr;
  std::string own, target;  // the two identity folder names
  enum class In { Hold, Scan, Remove } in = In::Hold;
  bool scan_opened = false, locked = false;
  bool folder_locked = false, one_left = false;  // a removal with no .lock: it has the flock of the folder; it took its one file
  bool making = false;      // MakeOwnedFolderAt has the O_PATH fd of kv_pages_v1, and opens "." next: that is no scan
};
inline Engine engine;

inline void Stop(const char* at, const char* call = "") {
  std::snprintf(engine.slot->call, sizeof engine.slot->call, "%s", call);
  engine.slot->Stop(at);
}
// ENOSPC as a full disk gives it: only for a name that is not there, in a folder that is not removed (platform_probe.py P5, P9).
inline int FullFault(const gate::Call& call) {
  struct stat info{};
  if (!engine.shared->full || ::fstatat(call.fd, call.name, &info, AT_SYMLINK_NOFOLLOW) == 0) return 0;
  return ::fstat(call.fd, &info) == 0 && info.st_nlink == 0 ? 0 : ENOSPC;
}

inline void OnOpen(gate::Call& call, const std::string& folder) {
  const std::string name = call.name;
  const bool in_target = folder.find(engine.target) != folder.npos;
  if (name == "kv_pages_v1") { engine.making = call.flags & O_PATH; return; }
  if (name == "." && folder.ends_with("/kv_pages_v1")) {
    if (std::exchange(engine.making, false)) return;
    engine.in = Engine::In::Scan;
    engine.scan_opened = false;
    return Stop("scan_open");
  }
  if (name == "." && in_target && engine.in == Engine::In::Remove) {
    if (engine.locked) return Stop("rm_files", "list");
    return Stop(engine.folder_locked && !std::exchange(engine.one_left, true) ? "rm_one" : "rm_count");
  }
  if (name == engine.own && (call.flags & O_PATH)) return Stop("opendir");
  if (name == engine.target) {
    if (engine.in == Engine::In::Scan && !engine.scan_opened) { engine.scan_opened = true; return; }
    engine.in = Engine::In::Remove;
    engine.locked = engine.folder_locked = engine.one_left = false;
    return Stop("rm_open");
  }
  if (name == ".lock" && (call.flags & O_CREAT)) {
    Stop(!in_target ? "oplock" : !engine.folder_locked ? "rm_lock" : engine.one_left ? "rm_lock2" : "rm_recheck");
    call.fault = FullFault(call);
  } else if (name.find(".tmp.") != name.npos && (call.flags & O_EXCL)) {
    Stop("put");
    call.fault = FullFault(call);
  }
}

inline void OnUnlink(gate::Call& call, const std::string& folder) {
  const std::string name = call.name;
  if (call.flags & AT_REMOVEDIR) return Stop("rm_dir");
  if (folder.find(engine.target) != folder.npos) {
    if (engine.locked) Stop("rm_files", name == ".lock" ? "lock" : "file");
  } else if (name.ends_with(".kvp")) {
    Stop("own");
  }
}

// A flock goes to the .lock file, or to the folder itself.
inline bool OnLockFile(int fd) { return gate::PathOf(fd).find("/.lock") != std::string::npos; }

inline void EngineHook(gate::Call& call) {
  if (call.after) {
    if (call.op != gate::Op::Close && call.op != gate::Op::Write) engine.slot->result = call.result < 0 ? errno : 0;
    if (call.op == gate::Op::Flock && (call.flags & LOCK_EX) && call.result == 0) (OnLockFile(call.fd) ? engine.locked : engine.folder_locked) = true;
    return;
  }
  if (call.op == gate::Op::Close || call.op == gate::Op::Write || call.op == gate::Op::Renameat) return;
  const std::string path = gate::PathOf(call.fd);
  if (call.op == gate::Op::Openat) return OnOpen(call, path);
  if (call.op == gate::Op::Unlinkat) return OnUnlink(call, path);
  if (call.op == gate::Op::Mkdirat) {
    if (engine.own != call.name) return;
    Stop("off");
    call.fault = FullFault(call);
  } else if (call.op == gate::Op::Flock) {
    const bool in_target = path.find(engine.target) != path.npos;
    if (!OnLockFile(call.fd)) {
      // The hold takes the flock of its folder in one step with the open, and gives it back in one step with its failure.
      if (in_target) Stop("rm_folder");
      return;
    }
    if (call.flags & LOCK_EX) return Stop(in_target ? "rm_flock" : "flock");
    // A removal asks with LOCK_SH who has the lock, and gives it back in the same step.
    if (engine.in == Engine::In::Scan) Stop(call.flags & LOCK_UN ? "scan_walk" : "scan_sh");
  }
}

inline bool IsHidden(const char* name) {
  return crucible::KvIdentityDirectoryName(name) && engine.own != name && engine.target != name;
}

[[noreturn]] inline void EngineMain(const std::filesystem::path& root, const std::string& id, uint64_t cap) {
  gate::clock = &engine.slot->seconds;  // the 5 s patience of the hold never ends in a trace, and a retry comes at once
  gate::hide_name = IsHidden;
  gate::hook = EngineHook;
  try {
    KvPageSpillStore store(Config(root, id, cap * kFile, kPayload));
    if (!store.Enabled()) { Stop("disabled"); ::_exit(4); }
    for (uint32_t tag = 1;; ++tag) {
      engine.slot->own = store.DiskFileCount();
      engine.slot->bytes = store.siblings_->Bytes() / kFile;
      Stop("idle");
      store.EnqueueSpill(1, Key(uint32_t(::getpid()) * 64 + tag), std::vector<uint8_t>(kPayload, uint8_t(tag)));
      store.Flush();
      if (store.DrainCompleted().size() != 1) ::_exit(5);
    }
  } catch (const std::runtime_error&) {
  }
  engine.slot->Set("exit");
  ::sem_post(&engine.slot->arrive);
  ::_exit(3);
}

// --- The replay ---------------------------------------------------------------------------------------------------------
class World {
 public:
  World(const std::filesystem::path& root, const Json& first) : root_(root) {
    shared_->full = first.at("full").Bool();
    MakeRoot(root_);
    MakeRoot(root_ / "kv_pages_v1");
    for (const auto& [id, inode] : first.at("dirOf").Pairs()) {
      if (inode.Int() == 0) continue;
      std::filesystem::create_directory(Folder(id.Str()));
      std::filesystem::permissions(Folder(id.Str()), std::filesystem::perms::owner_all);
      for (int64_t i = 0; i < first.at("files").Get(inode).Int(); ++i)
        std::ofstream(Folder(id.Str()) / (std::string(63, 'a') + char('0' + i) + ".kvp"), std::ios::binary) << std::string(kFile, 'x');
      if (first.at("dlock").Get(inode).Int()) std::ofstream(Folder(id.Str()) / ".lock");
    }
  }
  ~World() {
    for (pid_t& pid : pid_) KillAndWait(pid);
    FreeShared(shared_);
  }

  void Do(const std::string& action, int p, const Json& before) {
    if (action == "diskChanges") { shared_->full = !shared_->full; return; }
    if (action == "crash") return KillAndWait(pid_[p]);
    if (action == "holdMkdir" && !pid_[p]) Launch(p);
    Slot& slot = shared_->slots[p];
    const auto at = [&](const char* gate) { return slot.At(gate); };
    if (!pid_[p]) Fail(action + ": the engine does not run");
    if (action == "writeScan") slot.seconds += 100;  // the count of the other folders is now older than 60 s
    if (action == "rmFlock" || action == "rmScanGiveUp") {
      while (at("rm_flock")) Go(p);  // TakeUnusedLock tries again; nothing changes between the tries here
    } else if (action == "rmFolderGiveUp") {
      while (at("rm_folder") || at("rm_lock")) Go(p);
    } else if (action == "rmFile") {
      for (bool gone = false; !gone;) {
        const bool file = !std::strcmp(slot.call, "file");
        if (!at("rm_files") || !std::strcmp(slot.call, "lock")) Fail("rmFile: no file to remove");
        Go(p);
        gone = file && last_result_ == 0;
      }
    } else if (action == "rmUnlock") {
      for (bool gone = false; !gone;) {
        gone = !std::strcmp(slot.call, "lock");
        if (!at("rm_files")) Fail("rmUnlock: the .lock stays");
        Go(p);
      }
    } else if (action == "enforce") {
      while (at("own")) Go(p);
    } else if (action == "commit") {
      const Json& r = before.at("pr").Get(p_[p]);
      const bool refused = r.at("bytes").Int() + 1 > kCap;
      if (refused != at("idle")) Fail(refused ? "a write that cannot fit was not refused" : "a write that fits was refused");
      while (at("put") || at("own")) Go(p);
    } else {
      Go(p);
    }
  }

  void Compare(const Json& state) {
    for (const auto& [id, inode] : state.at("dirOf").Pairs()) CompareFolder(state, id.Str(), inode);
    for (int p = 0; p < kEngines; ++p) CompareEngine(state, p);
  }

 private:
  static constexpr int kCap = 2;
  const std::string p_[kEngines] = {"p1", "p2", "p3"};
  const std::string id_[kEngines] = {"a", "b", "c"}, target_[kEngines] = {"b", "a", "a"};

  std::filesystem::path Folder(const std::string& id) const { return root_ / "kv_pages_v1" / IdentityName(id); }

  void Launch(int p) {
    Slot& slot = shared_->slots[p];
    slot.Drain();
    const pid_t child = ForkChild();
    if (child == 0) {
      engine = Engine{};
      engine.shared = shared_;
      engine.slot = &slot;
      engine.own = IdentityName(id_[p]);
      engine.target = IdentityName(target_[p]);
      EngineMain(root_, id_[p], kCap);
    }
    pid_[p] = child;
    slot.Arrive();
    if (slot.At("exit")) KillAndWait(pid_[p]);
  }
  // Lets the engine make one call and run to its next gate.
  void Go(int p) {
    Slot& slot = shared_->slots[p];
    slot.Go();
    last_result_ = slot.result;
    if (slot.At("exit")) KillAndWait(pid_[p]);
  }
  // The processes with flock on this inode: "p1 p2 ".
  std::string Lockers(ino_t inode, std::string_view mode) const {
    std::set<std::string> found;
    for (int p = 0; p < kEngines; ++p)
      if (pid_[p] && HoldsFlock(pid_[p], inode, mode)) found.insert(p_[p]);
    return Join(found);
  }
  static std::string Join(const std::set<std::string>& names) {
    std::string out;
    for (const auto& name : names) out += name + " ";
    return out;
  }

  void CompareFolder(const Json& state, const std::string& id, const Json& inode) {
    const auto folder = Folder(id);
    const bool exists = std::filesystem::exists(folder);
    Expect("folder " + id, inode.Int() != 0, exists);
    if (!exists) return;
    int64_t files = 0;
    for (const auto& item : std::filesystem::directory_iterator(folder)) files += item.path().extension() == ".kvp";
    Expect("files of " + id, state.at("files").Get(inode).Int(), files);
    std::set<std::string> lockers;
    for (const auto& [p, r] : state.at("pr").Pairs())
      if (r.at("d").Int() == inode.Int() || (r.at("tf").Bool() && r.at("td").Int() == inode.Int())) lockers.insert(p.Str());
    struct stat info{};
    if (::stat(folder.c_str(), &info) != 0) Fail("stat");
    Expect("flock on the folder " + id, Join(lockers), Lockers(info.st_ino, "WRITE"));
    const Json& lock = state.at("dlock").Get(inode);
    const bool named = ::stat((folder / ".lock").c_str(), &info) == 0;
    Expect(".lock of " + id, lock.Int() != 0, named);
    if (!named) return;
    const std::string holder = state.at("ex").Get(lock).Str();
    std::set<std::string> scanners;
    for (const Json& p : state.at("sh").Get(lock).Set()) scanners.insert(p.Str());
    Expect("LOCK_EX on " + id, holder.empty() ? holder : holder + " ", Lockers(info.st_ino, "WRITE"));
    Expect("LOCK_SH on " + id, Join(scanners), Lockers(info.st_ino, "READ"));
  }

  void CompareEngine(const Json& state, int p) {
    const Json& r = state.at("pr").Get(p_[p]);
    const std::string pc = r.at("pc").Str();
    const Slot& slot = shared_->slots[p];
    const std::string at = pid_[p] ? slot.at : "off";
    if (pc == "off") return Expect(p_[p] + " gate", pc, at);
    if (pc == "put" && r.at("bytes").Int() + 1 > kCap) return Expect(p_[p] + " gate of a refused write", std::string("idle"), at);
    Expect(p_[p] + " gate", pc == "enforce" ? "own" : pc, at);
    if (pc != "idle") return;
    Expect(p_[p] + " own files in the books", r.at("own").Int(), int64_t(slot.own));
    Expect(p_[p] + " bytes of other folders", r.at("bytes").Int(), int64_t(slot.bytes));
  }

  std::filesystem::path root_;
  Shared* shared_ = MakeShared<Shared>();
  pid_t pid_[kEngines] = {};
  int last_result_ = 0;
};

inline void Replay(const std::filesystem::path& root, const Trace& trace) {
  World world(root, trace.states.front());
  where = trace.name + " step 0 init";
  world.Compare(trace.states.front());
  for (size_t i = 1; i < trace.states.size(); ++i) {
    const std::string action = trace.Action(i);
    const std::string p = action == "diskChanges" ? "p1" : trace.Pick(i, "p").Str();
    where = trace.name + " step " + std::to_string(i) + " " + action + " " + p;
    world.Do(action, p.back() - '1', trace.states[i - 1]);
    world.Compare(trace.states[i]);
  }
}

}  // namespace replay::siblings
