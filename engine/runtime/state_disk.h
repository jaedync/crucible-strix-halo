// NVMe tier for conversation states.
// A state that the host cache evicts, or that a stopping engine holds, goes to a state file and block files (an earlier change,
// two states with equal block bytes share the block files). A later request, also after
// a restart of the same binary, reads it back on a reader thread and restores the same bytes that Save wrote.
// The device worker never waits for the disk: a spill only queues, and a read runs before the request opens.
// Files hold state derived from prompts: directory 0700, files 0600, and logs carry counts and sizes only.
#pragma once
#include "charge_group.h"
#include "state_disk_types.h"

namespace crucible {
enum class StageState { None, Reading, Ready, Failed };
struct StageStatus { StageState state = StageState::None; size_t tokens = 0; std::string reason; };
inline const char* StageName(StageState state) {
  switch (state) {
    case StageState::Reading: return "reading";
    case StageState::Ready: return "ready";
    case StageState::Failed: return "failed";
    default: return "none";
  }
}

// The key of a file that Rebuild kept is kStateKept + name: a path of the same file that no state, read or write looks up.
inline constexpr char kStateKept[] = "./";

template<class Snapshot>
class StateDisk {
 public:
  // A staged state that a request can restore.
  struct ReadyState { std::shared_ptr<const Snapshot> snapshot; StateMeta meta; };

  static_assert(StateFieldCount<Snapshot>() == 5 + StateKvFields<Snapshot>(),
                "a snapshot member changed: store it in BuildStateHeader and Read (state_disk.h)");
  explicit StateDisk(StateDiskOptions options) : options_(std::move(options)) {
    if (!options_.log) options_.log = [](const std::string& line) { std::fprintf(stderr, "%s\n", line.c_str()); };
    if (!options_.free_space) options_.free_space = [this] { return FreeSpace(); };
    if (!options_.today) options_.today = StateToday;
    if (!options_.nvme_temp_celsius) options_.nvme_temp_celsius = [this] { return ReadNvmeTempCelsiusForGate(dir_); };
    options_.io_threads = std::clamp(options_.io_threads, 1, 16);
    options_.max_states = std::max<size_t>(options_.max_states, 1);
    if (!IdentityDirectory(options_.directory) || options_.identity.empty())
      throw std::invalid_argument("state disk identity is malformed");
    if (!options_.ladder_near_band || options_.ladder_mid_band % options_.ladder_near_band ||
        !options_.ladder_mid_band || options_.ladder_far_band % options_.ladder_mid_band || !options_.ladder_far_band ||
        options_.ladder_mid < options_.ladder_near)
      throw std::invalid_argument("state disk ladder widths must nest");
    PrepareRoot();
    dir_ = options_.root / options_.directory;
    // Every file of the tier opens, moves and leaves below one of these two folders: a link that takes the place of a
    // name in the path later does not change them.
    root_fd_ = MakePrivateDirectory(options_.root);
    siblings_.emplace(OpenAgain(root_fd_), options_.directory, options_.log, options_.other_scan_seconds);
    auto hold = siblings_->Hold(options_.budget);
    if (!hold.Ok()) {
      // A folder that can never open (a link, another user's folder) stops the start: this call throws the reason.
      if (!hold.folder.Valid() && hold.error != ENOENT) MakePrivateDirectory(dir_);
      Log("state_disk off reason=" + (hold.busy ? std::string("locked") : "lock errno=" + std::to_string(hold.error)));
      return;
    }
    lock_ = std::move(hold.lock);
    dir_fd_ = std::move(hold.folder);
    const size_t aged = PruneOtherIdentities();
    const double start = Now();
    const auto rebuilt = Rebuild();
    Unlink();
    enabled_ = true;
    const auto init_ledger = LedgerUpdate(0);
    day_ = init_ledger.day;
    day_written_ = init_ledger.total;
    char ms[32];
    std::snprintf(ms, sizeof ms, "%.1f", (Now() - start) * 1e3);
    const auto pruned = TrimOthers(0, true);  // after Rebuild: the cap needs the own bytes
    {
      std::lock_guard lock(mutex_);
      MakeRoom(0, nullptr);  // for the files of the others that could not leave
    }
    Unlink();
    Log("state_disk start entries=" + std::to_string(index_.size()) + " blocks=" + std::to_string(Blocks()) +
        " bytes=" + std::to_string(bytes_) + " orphans=" + std::to_string(rebuilt.orphans) + " broken=" +
        std::to_string(rebuilt.broken) + " rebuild_ms=" + ms + " removed_dirs=" + std::to_string(aged + pruned.removed) +
        " kept_dirs=" + std::to_string(pruned.kept) + " kept_bytes=" + std::to_string(pruned.kept_bytes) +
        " day_written=" + std::to_string(day_written_) + " write_per_day=" + std::to_string(options_.write_per_day) +
        (options_.write_delay_ms ? " write_delay_ms=" + std::to_string(options_.write_delay_ms) : std::string()));
    try {
      writer_ = std::thread([this] { WriterLoop(); });
      reader_ = std::thread([this] { ReaderLoop(); });
    } catch (...) {
      StopThreads();  // no destructor runs for this object, and a joinable thread ends the process
      throw;
    }
  }
  ~StateDisk() {
    StopThreads();
    Contain([&] { ChargeOwedAtStop(); });
  }
  StateDisk(const StateDisk&) = delete;
  StateDisk& operator=(const StateDisk&) = delete;

  bool Enabled() const { return enabled_; }
  const std::filesystem::path& Directory() const { return dir_; }
  size_t MinTokens() const { return options_.min_tokens; }
  size_t BlockRows() const { return options_.block_rows; }
  uint64_t BlockHeadBytes() const { return options_.block_head_bytes; }
  uint64_t BlockTailBytes() const { return options_.block_tail_bytes; }

  // Queues a state for the writer. `keep` holds the snapshot memory until the write ends. Returns "" when queued,
  // else why not: off, short, present (already on disk), queued, memory (the held bytes would pass `room`, the host
  // memory above the reserve that the evicting save leaves, an earlier change), busy (the states that wait for the writer fill the
  // queue). `flush` (a stopping engine) ignores the room and the queue limit, because those states are in memory
  // already.
  std::string Spill(std::span<const int> key, const ConversationPolicy& policy, bool compact, bool shared, bool guarded,
                    std::shared_ptr<const void> keep, const Snapshot& snapshot, bool flush = false,
                    uint64_t room = UINT64_MAX, bool queue_limit = true) {
    return Queue(key, policy, compact, shared, guarded, std::move(keep), snapshot, flush, room, queue_limit, {});
  }
  // A fork point: a state whose trunk blocks [0, base_blocks) are the blocks of the
  // longer state `base_key` of its branch (the tail that the slot released just before). The writer takes their names
  // and digests from the base and never reads those bytes of `snapshot`, so the caller copies only the rest to the host.
  // Refused ("policy") when `key` is not a shorter prefix of `base_key` or the point has fewer full blocks; "mtp" when the
  // point has MTP rows (v1). The writer refuses it ("reason=base") when the base is not on disk then. A queued base
  // job is written first (the writer is FIFO).
  std::string SpillDerived(std::span<const int> key, const ConversationPolicy& policy, bool compact, bool guarded,
                           std::shared_ptr<const void> keep, const Snapshot& snapshot, std::span<const int> base_key,
                           uint64_t base_blocks, uint64_t room = UINT64_MAX) {
    if (!enabled_) return "off";
    if (base_key.size() <= key.size() || !std::equal(key.begin(), key.end(), base_key.begin()) || !base_blocks ||
        base_blocks * options_.block_rows > key.size())
      return "policy";
    if (snapshot.resume.mpos > 0) return "mtp";
    return Queue(key, policy, compact, false, guarded, std::move(keep), snapshot, false, room, true,
                 {Name(policy, compact, base_key), base_blocks});
  }

 private:
  // A derived spill's base: the name of the state whose trunk blocks [0, blocks) it lists (empty: a full spill).
  struct Derive { std::string base; uint64_t blocks = 0; };
  std::string Queue(std::span<const int> key, const ConversationPolicy& policy, bool compact, bool shared, bool guarded,
                    std::shared_ptr<const void> keep, const Snapshot& snapshot, bool flush, uint64_t room,
                    bool queue_limit, Derive derive) {
    if (!enabled_) return "off";
    if (key.size() < options_.min_tokens) return "short";
    if (snapshot.hist.size() != key.size()) return "policy";
    std::string name = Name(policy, compact, key);
    const char* refused = nullptr;
    {
      // Most evicted states are on disk already. Their refusal needs neither the key's copy nor the block plan.
      std::lock_guard lock(mutex_);
      RollDay();
      refused = KnownRefusalLocked(name, StateBytesOfKey(key));
    }
    if (refused) return LogRefusal(refused, key.size(), snapshot.bytes.size());
    StateMeta meta;
    meta.key.assign(key.begin(), key.end());
    meta.policy = policy;
    meta.compact = compact, meta.shared = shared, meta.guarded = guarded;
    meta.resume = snapshot.resume;
    meta.resume.logits.clear();
    meta.payload = snapshot.bytes.size();
    const uint64_t held = HeldBytes(snapshot);
    meta.name = std::move(name);
    BlockPlan plan = Plan(snapshot);
    // Pre-allocate the queued_names_ node before taking the lock or mutating queue state.
    std::set<std::string> new_queued_name;
    new_queued_name.insert(meta.name);
    std::vector<Job> dropped;  // destroyed after the lock: their bytes leave host memory here
    {
      std::lock_guard lock(mutex_);  // the day stays the one of the first look: one call reads the clock once
      meta.file_bytes = QueueEstimate(meta, snapshot, plan, derive.blocks);
      const uint64_t file_est = FileEstimate(meta);
      refused = KnownRefusalLocked(meta.name, file_est);  // the writer can have changed the index since the first look
      if (!refused && !flush && held > room) refused = "memory";
      if (!refused) {
        std::vector<size_t> drop;
        if (!flush && queue_limit && QueueFullLocked(held)) {
          if (!PlanSupersededDropsLocked(meta, held, drop)) {
            refused = "busy";
          } else {
            dropped.reserve(drop.size());  // allocate before mutating jobs_, counters, or queued_names_
          }
        }
        if (!refused) {
          // A derived spill's device ranges are never read (SpillDerived): it is not a lazy job.
          const uint64_t lazy = derive.base.empty() ? LazyHeld(snapshot) : 0;
          Job job{std::move(meta), std::move(keep), &snapshot, std::move(plan), Now(), held, lazy, std::move(derive)};
          if (drop.empty()) {
            // May allocate a deque block; on throw, jobs_, counters, and queued_names_ remain untouched.
            jobs_.push_back(std::move(job));
          } else {
            // Compact in-place (drop.size() >= 1, so final size <= jobs_.size()): zero allocations, noexcept.
            CommitSupersededInsertLocked(std::move(job), drop, dropped);
          }
          queued_file_bytes_ += file_est;
          queued_bytes_ += held;
          queued_names_.insert(new_queued_name.extract(new_queued_name.begin()));
        }
      }
    }
    if (!refused) work_.notify_all();
    for (const auto& job : dropped)
      Contain([&] {
        Log("state_disk queue_drop tokens=" + std::to_string(job.meta.key.size()) + " bytes=" +
            std::to_string(job.held) + " reason=superseded by=" + std::to_string(key.size()));
      });
    if (refused) return LogRefusal(refused, key.size(), snapshot.bytes.size());
    return {};
  }
  // The state file holds the key and the token history, so a state of `key` writes at least these bytes.
  static uint64_t StateBytesOfKey(std::span<const int> key) { return 2 * key.size_bytes(); }
  // Holds mutex_. Why the writer does not take the state `name`, whatever the room is: it is on disk (this counts as a
  // use), it waits for the writer, or `file_bytes` pass the daily limit. Null when none of them applies.
  const char* KnownRefusalLocked(const std::string& name, uint64_t file_bytes) {
    if (const auto found = index_.find(name); found != index_.end()) {
      found->second.used = ++tick_;
      ++stats_.present;
      return "present";
    }
    if (queued_names_.contains(name)) return "queued";
    if (!ExceedsDailyLimit(day_written_, queued_file_bytes_, file_bytes, options_.write_per_day)) return nullptr;
    ++stats_.refused_daily;
    return "daily";
  }
  // Without mutex_. Returns `reason`. A state on disk or in the queue is not lost, so it gets no line.
  std::string LogRefusal(std::string reason, size_t tokens, uint64_t bytes) {
    if (reason == "busy" || reason == "daily" || reason == "memory")
      Contain([&] {
        Log("state_disk spill tokens=" + std::to_string(tokens) + " bytes=" + std::to_string(bytes) +
            " result=refused reason=" + reason + " day_written=" + std::to_string(DayWritten()) +
            " write_per_day=" + std::to_string(options_.write_per_day));
      });
    return reason;
  }

 public:
  // The longest state on disk whose key starts `key`, with the same policy (so the same tenant) and storage mode,
  // that `accept` takes.
  template<class Accept>
  std::optional<StateMeta> Best(std::span<const int> key, const ConversationPolicy& policy, bool compact,
                                Accept accept) const {
    std::lock_guard lock(mutex_);
    const StateMeta* best = LongestAcceptedLocked(key, policy, compact, accept);
    if (!best) return std::nullopt;
    return *best;
  }
  // An earlier change (fix 2): the longest state that waits for the writer or that the writer writes now, as Best would
  // find it once written, if it was queued at most `max_age` seconds ago. Best reads only the written index, so a turn
  // that arrives while its own state is queued (a direct spill of its slot) waits for this write and then reads it.
  template<class Accept>
  std::optional<StateMeta> Pending(std::span<const int> key, const ConversationPolicy& policy, bool compact,
                                   Accept accept, double max_age) const {
    std::lock_guard lock(mutex_);
    const double now = Now();
    const StateMeta* best = nullptr;
    const auto consider = [&](const StateMeta& meta, double queued_at) {
      if (now - queued_at <= max_age && Matches(meta, key, policy, compact) &&
          (!best || meta.key.size() > best->key.size()) && accept(meta))
        best = &meta;
    };
    for (const auto& job : jobs_) consider(job.meta, job.queued_at);
    if (writing_meta_) consider(*writing_meta_, writing_at_);
    if (!best) return std::nullopt;
    return *best;
  }
  // Atomic lookup of both the written index and the pending writer queue under one lock.
  // Checking both together prevents a write completion between separate Best() and Pending()
  // calls from returning nullopt for both.
  template<class Accept>
  std::pair<std::optional<StateMeta>, std::optional<StateMeta>> BestAndPending(
      std::span<const int> key, const ConversationPolicy& policy, bool compact, Accept accept,
      double max_age) const {
    std::lock_guard lock(mutex_);
    const StateMeta* best = LongestAcceptedLocked(key, policy, compact, accept);
    const double now = Now();
    const StateMeta* pending = nullptr;
    const auto consider = [&](const StateMeta& meta, double queued_at) {
      if (now - queued_at <= max_age && Matches(meta, key, policy, compact) &&
          (!pending || meta.key.size() > pending->key.size()) && accept(meta))
        pending = &meta;
    };
    for (const auto& job : jobs_) consider(job.meta, job.queued_at);
    if (writing_meta_) consider(*writing_meta_, writing_at_);
    return {best ? std::optional<StateMeta>(*best) : std::nullopt,
            pending ? std::optional<StateMeta>(*pending) : std::nullopt};
  }
  // Starts or reports the read of `meta`'s files into host memory. `room`: bytes that staged states may hold in all.
  // The read pins the state's blocks, so an eviction cannot remove them while it runs.
  StageStatus Stage(const StateMeta& meta, uint64_t room) {
    StageStatus status;
    {
      std::lock_guard lock(mutex_);
      Expire();
      status.tokens = meta.key.size();
      if (const auto found = staged_.find(meta.name); found != staged_.end()) {
        status.state = found->second.state;
        status.reason = found->second.reason;
        if (status.state == StageState::Failed) Unstage(found);
        // A poll shows that the request still waits (for a slot): its read state stays in memory.
        if (status.state == StageState::Ready) found->second.since = std::chrono::steady_clock::now();
        return status;
      }
      const auto indexed = index_.find(meta.name);
      if (indexed == index_.end() || indexed->second.revision != meta.revision)
        return {StageState::Failed, status.tokens, "missing"};
      for (const auto& block : indexed->second.blocks) {
        const auto found = blocks_.find(block);
        if (found == blocks_.end() || found->second.bad) return {StageState::Failed, status.tokens, "damaged"};
      }
      const auto payload = indexed->second.payload;
      if (staged_bytes_ > room || payload > room - staged_bytes_) return {StageState::None, status.tokens, "memory"};
      // Allocate the staged entry node and read-queue name before mutating pins, staged_, or staged_bytes_.
      Staged staged;
      staged.meta = indexed->second;
      staged.pinned = true;
      std::map<std::string, Staged> new_staged;
      new_staged.emplace(meta.name, std::move(staged));
      reads_.push_back(meta.name);
      // Point of no return: every allocation succeeded; nothing below can throw.
      indexed->second.used = ++tick_;
      Pin(indexed->second.blocks);
      staged_.insert(new_staged.extract(new_staged.begin()));
      staged_bytes_ += payload;
      status.state = StageState::Reading;
    }
    work_.notify_all();
    return status;
  }
  // An earlier change: the longest staged read (reading, ready or failed) that `key` starts with, as Stage reports it, so a turn
  // never starts a second read beside one that it holds. A read that the floor beats is reported (\"floor\") and not
  // kept alive. nullopt: no staged read fits.
  template<class Accept>
  std::optional<StageStatus> PollStaged(std::span<const int> key, const ConversationPolicy& policy, bool compact,
                                        size_t floor, Accept accept) {
    std::lock_guard lock(mutex_);
    Expire();
    auto best = staged_.end();
    for (auto it = staged_.begin(); it != staged_.end(); ++it)
      if (Matches(it->second.meta, key, policy, compact) &&
          (best == staged_.end() || it->second.meta.key.size() > best->second.meta.key.size()) &&
          accept(it->second.meta))
        best = it;
    if (best == staged_.end()) return std::nullopt;
    StageStatus status{best->second.state, best->second.meta.key.size(), best->second.reason};
    if (status.state == StageState::Failed) Unstage(best);  // reported once, as Stage does
    else if (status.tokens <= floor) return StageStatus{StageState::None, status.tokens, "floor"};
    else if (status.state == StageState::Ready) best->second.since = std::chrono::steady_clock::now();
    return status;
  }
  // The longest read state that `key` starts with (as Best). It stays staged until Consume.
  template<class Accept>
  ReadyState Ready(std::span<const int> key, const ConversationPolicy& policy, bool compact, Accept accept) {
    std::lock_guard lock(mutex_);
    Expire();
    const Staged* best = nullptr;
    for (const auto& [name, staged] : staged_)
      if (staged.state == StageState::Ready && Matches(staged.meta, key, policy, compact) &&
          (!best || staged.meta.key.size() > best->meta.key.size()) && accept(staged.meta))
        best = &staged;
    if (!best) return {};
    return {best->snapshot, best->meta};
  }
  // The request restored `ready`: its host copy leaves (the files stay on disk).
  void Consume(const ReadyState& ready) {
    std::lock_guard lock(mutex_);
    if (const auto found = staged_.find(ready.meta.name);
        found != staged_.end() && found->second.state == StageState::Ready && found->second.snapshot == ready.snapshot)
      Unstage(found);
  }
  // Waits until every queued spill is written or refused. False when `seconds` pass first.
  // the waiting lazy jobs whose source ended leave the queue now, with their host bytes and their
  // place in the daily estimate. The writer would refuse them ("lost") when it reached them, which may be minutes later.
  // The writer's job in progress is not touched. Returns the number of jobs that left.
  size_t DropLost() {
    std::vector<Job> dropped;  // destroyed after the lock: their bytes leave host memory here
    {
      std::lock_guard lock(mutex_);
      size_t lost = 0;
      for (const auto& job : jobs_)
        if (job.lazy && LazyLost(*job.snapshot)) ++lost;
      if (lost == 0) return 0;
      // Reserve for the full current queue size before any mutation so a concurrent LazyLost flip cannot
      // trigger reallocation mid-pass.
      dropped.reserve(jobs_.size());
      size_t kept = 0;
      for (size_t i = 0; i < jobs_.size(); ++i) {
        if (jobs_[i].lazy && LazyLost(*jobs_[i].snapshot)) {
          queued_bytes_ -= jobs_[i].held;
          queued_file_bytes_ -= FileEstimate(jobs_[i].meta);
          queued_names_.erase(jobs_[i].meta.name);
          ++stats_.refused;
          dropped.push_back(std::move(jobs_[i]));
        } else {
          if (kept != i) jobs_[kept] = std::move(jobs_[i]);
          ++kept;
        }
      }
      while (jobs_.size() > kept) jobs_.pop_back();
    }
    idle_.notify_all();
    for (const auto& job : dropped)
      Contain([&] {
        Log("state_disk queue_drop tokens=" + std::to_string(job.meta.key.size()) + " bytes=" +
            std::to_string(job.held) + " reason=lost lazy=" + std::to_string(job.lazy));
      });
    return dropped.size();
  }
  bool Drain(double seconds) {
    std::unique_lock lock(mutex_);
    return idle_.wait_for(lock, std::chrono::duration<double>(seconds), [this] { return jobs_.empty() && !writing_; });
  }
  uint64_t StagedBytes() const { std::lock_guard lock(mutex_); return staged_bytes_; }
  // Bytes of reads that Stage reserved and the reader has not allocated yet: MemAvailable does not show them, so a
  // spill's room leaves them out.
  uint64_t UnallocatedReadBytes() const {
    std::lock_guard lock(mutex_);
    uint64_t bytes = 0;
    for (const auto& [name, staged] : staged_)
      if (staged.state == StageState::Reading && !staged.allocated) bytes += staged.meta.payload;
    return bytes;
  }
  // Bytes that the writer queue holds in host memory, and its limit.
  uint64_t QueuedBytes() const { std::lock_guard lock(mutex_); return queued_bytes_; }
  uint64_t QueueLimit() const { return options_.queue_bytes; }
  size_t Entries() const { std::lock_guard lock(mutex_); return index_.size(); }
  size_t Blocks() const {  // without the state files that Rebuild kept
    const auto block = [](const auto& it) { return !it.first.ends_with(".state"); };
    std::lock_guard lock(mutex_);
    return size_t(std::count_if(blocks_.begin(), blocks_.end(), block));
  }
  // Bytes on disk: every state file and every block file once.
  uint64_t Bytes() const { std::lock_guard lock(mutex_); return bytes_; }
  StateDiskStats Stats() const {
    std::lock_guard lock(mutex_);
    StateDiskStats stats = stats_;
    stats.branch_checks = branch_checks_;
    return stats;
  }
  // Bytes that the tier wrote today (all engines that share the state root), as the ledger last showed them.
  uint64_t DayWritten() {
    std::lock_guard lock(mutex_);
    RollDay();
    return day_written_;
  }
  // A file with this full key, policy (with its tenant) and storage mode is on disk: a spill would write nothing.
  bool Present(std::span<const int> key, const ConversationPolicy& policy, bool compact) const {
    const std::string name = Name(policy, compact, key);
    std::lock_guard lock(mutex_);
    return index_.contains(name);
  }
  // A state with this full key, policy (with its tenant) and storage mode waits for the writer (or the writer writes
  // it now).
  bool Waiting(std::span<const int> key, const ConversationPolicy& policy, bool compact) const {
    const std::string name = Name(policy, compact, key);
    std::lock_guard lock(mutex_);
    return queued_names_.contains(name);
  }
  // Atomic check under one lock: 1 if on disk (index_), 0 if queued or writing, -1 if absent.
  // Checking both maps together prevents a write completion between separate Present() and
  // Waiting() calls from reporting a durable state as absent.
  int Presence(std::span<const int> key, const ConversationPolicy& policy, bool compact) const {
    const std::string name = Name(policy, compact, key);
    std::lock_guard lock(mutex_);
    if (index_.contains(name)) return 1;
    if (queued_names_.contains(name)) return 0;
    return -1;
  }
  bool Holds(std::span<const int> key, const ConversationPolicy& policy, bool compact) const {
    return Presence(key, policy, compact) >= 0;
  }
  // A spill would pass the daily write budget (the caller can skip the device copy of a stop flush).
  bool OverDailyBudget(size_t payload) {
    std::lock_guard lock(mutex_);
    RollDay();
    if (options_.write_per_day == kUnlimitedWriteBytes) return false;
    const uint64_t room = DailyRoomLocked();
    // Round the available space down so even a maximum payload cannot wrap.
    return room < kStateAlign || payload > room - room % kStateAlign - kStateAlign;
  }
  // A spill of `payload` bytes would be refused as `busy` (the caller can skip the device copy of a direct spill).
  bool QueueFull(uint64_t payload) const { std::lock_guard lock(mutex_); return QueueFullLocked(payload); }
  // As Spill decides it for a state of this key (fix 3): the waiting prefixes that the state would supersede give
  // their place first (DropSupersededLocked).
  bool QueueFull(uint64_t payload, std::span<const int> key, const ConversationPolicy& policy, bool compact) const {
    StateMeta meta;
    meta.key.assign(key.begin(), key.end());
    meta.policy = policy, meta.compact = compact;  // the policy holds the tenant
    std::lock_guard lock(mutex_);
    return QueueFullLocked(payload) && QueueFullLocked(payload, SupersededBytesLocked(meta));
  }

 private:
  // The limit counts the states that wait, not the one that the writer writes: one state waits beside it, so a
  // spill during a long write is not lost as `busy`. The host memory of both is guarded by the `memory` check (the
  // room that the evicting save leaves) and by the direct spill's own room check.
  // `leaving`: waiting bytes that leave the queue before this state joins it (DropSupersededLocked).
  bool QueueFullLocked(uint64_t payload, uint64_t leaving = 0) const {
    const uint64_t waiting = queued_bytes_ - writing_bytes_ - leaving;
    return waiting && (waiting > options_.queue_bytes || payload > options_.queue_bytes - waiting);
  }
  struct Job {
    StateMeta meta;
    std::shared_ptr<const void> keep;
    const Snapshot* snapshot;
    BlockPlan plan;
    double queued_at = 0;  // Now() at the queue (Pending)
    uint64_t held = 0;     // host bytes that the job pins (a lazy snapshot holds less than meta.payload)
    uint64_t lazy = 0;     // bytes that the writer reads from the device
    Derive derive;         // a fork point's base (SpillDerived)
  };
  // The host bytes that a snapshot pins. A lazy snapshot keeps part of its rows on the device until the writer
  // reads them, so the queue, the room and the limits count the host bytes only. meta.payload stays the file size.
  static uint64_t HeldBytes(const Snapshot& snapshot) {
    if constexpr (requires { snapshot.bytes.HostBytes(); }) return snapshot.bytes.HostBytes();
    else return snapshot.bytes.size();
  }
  static bool LazyLost(const Snapshot& snapshot) {
    if constexpr (requires { snapshot.bytes.LazyLost(); }) return snapshot.bytes.LazyLost();
    else return false;
  }
  static uint64_t LazyHeld(const Snapshot& snapshot) {
    if constexpr (requires { snapshot.bytes.LazyBytes(); }) return snapshot.bytes.LazyBytes();
    else return 0;
  }
  // Fix 3: the waiting jobs that `meta` supersedes. These are the older states of its
  // own branch (`meta` extends their keys, as the disk eviction rule says): a slot's grid frontier that went to the
  // queue just before the slot's tail. Never a shared state (other sessions restore it) and never the job that the
  // writer writes now (it is not in jobs_). Holds mutex_.
  template<class Visit>
  void ForSupersededLocked(const StateMeta& meta, Visit visit) const {
    for (size_t i = 0; i < jobs_.size(); ++i)
      if (!jobs_[i].meta.shared && Extends(meta, jobs_[i].meta)) visit(i);
  }
  uint64_t SupersededBytesLocked(const StateMeta& meta) const {
    uint64_t bytes = 0;
    ForSupersededLocked(meta, [&](size_t i) { bytes += jobs_[i].held; });
    return bytes;
  }
  // Holds mutex_. Computes the ascending indices of waiting jobs that `meta` supersedes when dropping them makes room.
  bool PlanSupersededDropsLocked(const StateMeta& meta, uint64_t held, std::vector<size_t>& drop) const {
    const uint64_t leaving = SupersededBytesLocked(meta);
    if (!leaving || QueueFullLocked(held, leaving)) return false;
    ForSupersededLocked(meta, [&](size_t i) { drop.push_back(i); });
    return !drop.empty();
  }
  // Holds mutex_. Removes `drop` (non-empty, ascending indices) into pre-reserved `dropped` and places `job` in-place
  // at the first dropped index, clamped past its own queued base job when `job.derive.base` is set (CRU-M2).
  // Performs zero host allocations so counter, name, and queue updates stay atomic under OOM.
  void CommitSupersededInsertLocked(Job job, const std::vector<size_t>& drop, std::vector<Job>& dropped) noexcept {
    const size_t first_dropped = drop.front();
    size_t kept = 0, d = 0;
    size_t base_pos = SIZE_MAX;
    for (size_t i = 0; i < jobs_.size(); ++i) {
      if (d < drop.size() && i == drop[d]) {
        queued_bytes_ -= jobs_[i].held;
        queued_file_bytes_ -= FileEstimate(jobs_[i].meta);
        queued_names_.erase(jobs_[i].meta.name);
        dropped.push_back(std::move(jobs_[i]));
        ++d;
      } else {
        if (!job.derive.base.empty() && jobs_[i].meta.name == job.derive.base) base_pos = kept;
        if (kept != i) jobs_[kept] = std::move(jobs_[i]);
        ++kept;
      }
    }
    size_t pos = std::min(first_dropped, kept);
    if (base_pos != SIZE_MAX) pos = std::max(pos, base_pos + 1);
    for (size_t i = kept; i > pos; --i) jobs_[i] = std::move(jobs_[i - 1]);
    jobs_[pos] = std::move(job);
    while (jobs_.size() > kept + 1) jobs_.pop_back();
  }
  struct Staged {
    StateMeta meta;
    StageState state = StageState::Reading;
    std::shared_ptr<const Snapshot> snapshot;
    std::string reason;
    std::chrono::steady_clock::time_point since = std::chrono::steady_clock::now();
    bool allocated = false;  // the reader holds its memory (UnallocatedReadBytes)
    bool pinned = false;     // the read pins the state's blocks until it ends
  };
  // One block file in the index. `refs`: the listings in state files (a state that lists a block twice counts twice);
  // `pins`: the reads and the write in progress that use it. A block leaves when both are 0. `bad`: a read found it
  // damaged; it leaves when its last pin goes, and no spill or read uses it before.
  struct BlockMeta { uint64_t payload = 0, file_bytes = 0; uint32_t refs = 0, pins = 0; bool bad = false; };
  struct RebuildCounts { size_t orphans = 0, broken = 0; };
  // Three groups of 16 lower-case hex digits joined by '-' (StateDiskIdentity::directory).
  static bool IdentityDirectory(const std::string& name) { return StateIdentityDirectoryName(name); }
  static double Now() { return StateNow(); }
  void Log(const std::string& line) const { options_.log(line); }
  void StopThreads() {
    stopping_ = true;  // a block write in progress ends at its next chunk; its temporary file leaves
    {
      std::lock_guard lock(mutex_);
      stop_ = true;
    }
    work_.notify_all();
    if (writer_.joinable()) writer_.join();
    if (reader_.joinable()) reader_.join();
  }
  // Runs the last steps of an operation (its log line, for example) on a thread of the tier. An exception must not leave
  // the thread, so stderr gets its reason word.
  template<class Step>
  static void Contain(Step step) noexcept {
    try {
      step();
    } catch (...) {
      std::fprintf(stderr, "state_disk fault reason=%s\n", StateFaultReason().c_str());
    }
  }
  // A new open file description of the folder `fd`: it has its own flock.
  static StateFd OpenAgain(const StateFd& fd) {
    StateFd again(::openat(fd.Get(), ".", O_RDONLY | O_DIRECTORY | O_CLOEXEC));
    if (!again.Valid()) throw std::system_error(errno, std::generic_category(), "cannot open the state directory");
    return again;
  }
  BlockPlan Plan(const Snapshot& snapshot) const {
    SnapshotGeometry geometry;
    geometry.layout = snapshot.qsa_layout;
    geometry.kvl = SnapshotKvLayout(snapshot);
    geometry.rows = snapshot.hist.size();
    geometry.mpos = size_t(std::max(snapshot.resume.mpos, 0));
    geometry.head = options_.block_head_bytes;
    geometry.tail = options_.block_tail_bytes;
    geometry.total = snapshot.bytes.size();
    geometry.qsa_pool_bf16 = options_.qsa_pool_bf16;
    return PlanBlocks(geometry, options_.block_rows);
  }
  // The state file header before it exists: the fixed part and the fields of BuildStateHeader, with room to spare.
  uint64_t HeaderEstimate(const StateMeta& meta, const Snapshot& snapshot, const BlockPlan& plan) const {
    size_t ranges = plan.rest.size();
    for (const auto& block : plan.blocks) ranges += block.ranges.size();
    return StateRoundUp(kStateFixedHeader + 512 + options_.identity.size() + 4 * (meta.key.size() + snapshot.hist.size()) +
                        4 * (snapshot.resume.logits.size() + snapshot.resume.pending_tokens.size()) +
                        8 * snapshot.qsa_layout.size() + 56 * plan.blocks.size() + 16 * ranges +
                        8 * StateChunks(RangeBytes(plan.rest)));
  }
  uint64_t BlockFileEstimate(uint64_t bytes) const {
    return StateRoundUp(kStateFixedHeader + 128 + options_.identity.size() + 8 * StateChunks(bytes)) + StateRoundUp(bytes);
  }
  // Holds mutex_. The bytes that a spill will write, before the hash: the state file, and the blocks
  // above the rows of the longest state on disk that this one extends (those blocks hold the same bytes in most
  // cases). An estimate only: the writer charges what it writes.
  // A derived spill lists its first `derived` trunk blocks from its base: they cost nothing.
  uint64_t QueueEstimate(const StateMeta& meta, const Snapshot& snapshot, const BlockPlan& plan, uint64_t derived) const {
    const StateMeta* const below = BelowLocked(meta);
    const size_t covered = below ? below->key.size() : 0;
    uint64_t bytes = HeaderEstimate(meta, snapshot, plan) + StateRoundUp(RangeBytes(plan.rest));
    for (const auto& block : plan.blocks)
      if ((block.index + 1) * options_.block_rows > covered && !(block.lane == 0 && block.index < derived))
        bytes += BlockFileEstimate(RangeBytes(block.ranges));
    return bytes;
  }
  // A queued job's estimate (StateMeta::file_bytes holds it until the write).
  static uint64_t FileEstimate(const StateMeta& meta) { return meta.file_bytes; }
  // An existing ledger can exceed a reduced daily limit. Subtract only available bytes.
  uint64_t DailyRoomLocked() const {
    if (day_written_ >= options_.write_per_day) return 0;
    const uint64_t left = options_.write_per_day - day_written_;
    return queued_file_bytes_ >= left ? 0 : left - queued_file_bytes_;
  }
  // Holds mutex_. A new local day starts the day's totals at zero.
  void RollDay() {
    const std::string today = options_.today();
    if (today == day_) return;
    day_ = today;
    day_written_ = day_read_ = day_local_written_ = day_owed_ = 0;
  }
  struct LedgerResult {
    bool ok = false;
    std::string day;
    uint64_t total = 0;
  };
  // Adds `bytes` to today's line of the shared ledger and returns today's day and total.
  // Uses bounded non-blocking flock, inode identity verification, saturating arithmetic, and atomic
  // renameat from dir_fd_ using a `.state.tmp.` name cleaned by Rebuild() and StateSiblings on crash.
  // A stopping store does not wait for the lock, but it still tries once: the write in progress has bytes to count.
  // `last`: the update after the threads ended. It waits as a running store does.
  LedgerResult LedgerUpdate(uint64_t bytes, bool last = false) {
    std::string today = options_.today();
    const auto gives_up = [&](int tries) {
      return tries + 1 >= kStateLockTries || (!last && stopping_.load(std::memory_order_relaxed));
    };
    for (int tries = 0; tries < kStateLockTries; ++tries) {
      StateFd ledger = OpenStateLock(root_fd_.Get(), /*make=*/true, "write-ledger");
      if (!ledger.Valid()) return {false, today, bytes};
      const int fd = ledger.Get();
      int locked = -1;
      do {
        locked = ::flock(fd, LOCK_EX | LOCK_NB);
      } while (locked != 0 && errno == EINTR);
      if (locked != 0) {
        if (errno != EWOULDBLOCK || gives_up(tries)) return {false, today, bytes};
        WaitForStateLock();
        continue;
      }
      struct stat fd_st{}, path_st{};
      if (::fstat(fd, &fd_st) != 0 ||
          ::fstatat(root_fd_.Get(), "write-ledger", &path_st, AT_SYMLINK_NOFOLLOW) != 0 ||
          fd_st.st_dev != path_st.st_dev || fd_st.st_ino != path_st.st_ino) {
        if (gives_up(tries)) return {false, today, bytes};
        WaitForStateLock();
        continue;
      }
      // Midnight can come before the lock. An older day would then replace the new day of another engine.
      today = options_.today();
      char text[64] = {};
      size_t got = 0;
      while (got < sizeof(text) - 1) {
        const ssize_t n = ::pread(fd, text + got, sizeof(text) - 1 - got, off_t(got));
        if (n < 0) {
          if (errno == EINTR) continue;
          return {false, today, bytes};
        }
        if (n == 0) break;
        got += static_cast<size_t>(n);
      }
      uint64_t total = 0;
      std::string_view sv(text, got);
      const auto take_tok = [&] {
        while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t' || sv.front() == '\r' || sv.front() == '\n'))
          sv.remove_prefix(1);
        size_t len = 0;
        while (len < sv.size() && sv[len] != ' ' && sv[len] != '\t' && sv[len] != '\r' && sv[len] != '\n') ++len;
        const std::string_view tok = sv.substr(0, len);
        sv.remove_prefix(len);
        return tok;
      };
      const std::string_view day_tok = take_tok();
      const std::string_view num_tok = take_tok();
      if (day_tok == today && !num_tok.empty()) {
        uint64_t stored = 0;
        const auto [ptr, ec] = std::from_chars(num_tok.data(), num_tok.data() + num_tok.size(), stored);
        if (ec == std::errc{} && ptr == num_tok.data() + num_tok.size()) total = stored;
        else if (ec == std::errc::result_out_of_range && ptr == num_tok.data() + num_tok.size()) total = UINT64_MAX;
      }
      total = StateBytesAdd(total, bytes);
      if (bytes == 0) return {true, today, total};
      const std::string line = today + " " + std::to_string(total) + "\n";
      const std::string tmp = "write-ledger.state.tmp." + std::to_string(::getpid()) + "." +
                              std::to_string(ledger_tmp_seq_.fetch_add(1, std::memory_order_relaxed));
      StateFd tmp_fd(::openat(dir_fd_.Get(), tmp.c_str(),
                              O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600));
      if (!tmp_fd.Valid()) return {false, today, total};
      struct TmpGuard {
        int dir;
        const std::string* name;
        bool active = true;
        ~TmpGuard() { if (active) ::unlinkat(dir, name->c_str(), 0); }
      } guard{dir_fd_.Get(), &tmp, true};
      if (StateWriteAll(tmp_fd.Get(), reinterpret_cast<const uint8_t*>(line.data()), line.size(), 0) != 0)
        return {false, today, total};
      if (::fsync(tmp_fd.Get()) != 0) return {false, today, total};
      if (::close(tmp_fd.Release()) != 0) return {false, today, total};
      if (::renameat(dir_fd_.Get(), tmp.c_str(), root_fd_.Get(), "write-ledger") != 0) return {false, today, total};
      guard.active = false;
      return {true, today, total};
    }
    return {false, today, bytes};
  }
  uint64_t LedgerAdd(uint64_t bytes) { return LedgerUpdate(bytes).total; }
  // One update of the ledger with `sum` and the bytes that wait (day_owed_). One at a time: charges_, or no other thread.
  LedgerResult ChargeOwed(uint64_t sum, bool last = false) {
    uint64_t owed = 0;
    std::string owed_day;
    {
      std::lock_guard lock(mutex_);
      RollDay();
      owed = day_owed_;
      owed_day = day_;
    }
    LedgerResult res = LedgerUpdate(StateBytesAdd(sum, owed), last);
    if (res.ok && owed) {
      std::lock_guard lock(mutex_);
      RollDay();
      // After midnight day_owed_ has only bytes of failures that the new day counts. This update did not take those.
      if (day_ == owed_day) day_owed_ -= std::min(owed, day_owed_);
    }
    return res;
  }
  // The last try for the bytes that wait, after the threads ended. The next start reads only the ledger.
  void ChargeOwedAtStop() {
    {
      std::lock_guard lock(mutex_);
      RollDay();
      if (!day_owed_) return;
    }
    ChargeOwed(0, /*last=*/true);
  }
  // Charges `bytes` that this process wrote: the shared ledger at once (a crash later does not lose them,
  // a review L2) and today's count. Writer threads that charge at the same time share one ledger update. The bytes of a
  // failed update wait in memory for the next update or the stop.
  void Charge(uint64_t bytes) {
    LedgerResult res;
    try {
      res = charges_.Run(bytes, [this](uint64_t sum) { return ChargeOwed(sum); });
    } catch (...) {  // no memory: the file is on the disk all the same
      CountCharge(bytes, {});
      throw;
    }
    if (options_.after_ledger) options_.after_ledger();
    CountCharge(bytes, res);
  }
  // Today's count after a charge. A result without a day comes from an exception.
  void CountCharge(uint64_t bytes, const LedgerResult& res) {
    std::lock_guard lock(mutex_);
    RollDay();
    if (res.day.empty() || res.day == day_) {
      day_local_written_ = StateBytesAdd(day_local_written_, bytes);
      if (res.ok) {
        day_written_ = std::max({day_written_, StateBytesAdd(res.total, day_owed_), day_local_written_});
      } else {
        day_written_ = StateBytesAdd(day_written_, bytes);
        day_owed_ = StateBytesAdd(day_owed_, bytes);
      }
    }
    stats_.written_bytes = StateBytesAdd(stats_.written_bytes, bytes);
  }
  // The policy holds the tenant: a state matches only inside its tenant.
  static bool Matches(const StateMeta& meta, std::span<const int> key, const ConversationPolicy& policy, bool compact) {
    return meta.compact == compact && meta.policy == policy && IsTokenPrefix(meta.key, key);
  }
  // The name of a state. One turn asks for the name of the same long key several times (the plan, the spill and the
  // ledger), so the last names stay with their keys. A hit compares the whole key.
  std::string Name(const ConversationPolicy& policy, bool compact, std::span<const int> key) const {
    std::lock_guard lock(names_mutex_);
    for (const NamedKey& named : names_)
      if (named.compact == compact && named.key.size() == key.size() && !named.name.empty() &&
          named.policy == policy && IsTokenPrefix(named.key, key))
        return named.name;
    NamedKey& oldest = names_[names_next_];
    oldest.name.clear();  // no name while the key changes: an exception below leaves an empty place
    oldest.key.assign(key.begin(), key.end());
    oldest.policy = policy;
    oldest.compact = compact;
    oldest.name = HashName(policy, compact, key);
    names_next_ = (names_next_ + 1) % names_.size();
    return oldest.name;
  }
  // WritePolicy writes the tenant first, where train 23 wrote it: the names of the local tenant's states stay.
  std::string HashName(const ConversationPolicy& policy, bool compact, std::span<const int> key) const {
    StateBytesOut out;
    out.Str(options_.identity);
    WritePolicy(out, policy);
    out.U8(compact);
    out.Ints(key);
    return StateSha256(out.Bytes().data(), out.Bytes().size()) + ".state";
  }
  std::string BlockName(const StateTenant& tenant, const StateDigest& digest, uint64_t bytes) const {
    return BlockFileNameFor(options_.identity, tenant, digest, bytes);
  }
  // state_disk_index.h: root preparation, sibling pruning, index rebuild, eviction, and branch ladder.
  void PrepareRoot();
  // The folder, made one name at a time from "/" with no link at any depth (state_private_dir.h, review cache-folder-r4
  // L-A): each missing name gets mode 0700, and only this user's own folder gets the mode change. Returns its fd.
  static StateFd MakePrivateDirectory(const std::filesystem::path& path) {
    auto result = OpenPrivateDirectory(path, PrivateDirRule::Process(), true);
    if (!result.Ok()) throw std::invalid_argument("the state directory is not accepted: " + result.message);
    return std::move(result.fd);
  }
  size_t PruneOtherIdentities();
  // The other folders, slot states and paged KV, leave for the cap before MakeRoom evicts own states. Runs on the writer
  // thread, or in the constructor before it.
  StateSiblings::TrimCounts TrimOthers(uint64_t need, bool force, const StateMeta* incoming = nullptr) {
    uint64_t own;
    {
      std::lock_guard lock(mutex_);
      own = bytes_ - (incoming ? ReplacedBytes(*incoming) : 0);
    }
    return siblings_->Trim(own, need, options_.budget, force);
  }

  using Aligned = std::unique_ptr<uint8_t, void (*)(void*)>;
  static Aligned AlignedBytes(uint64_t bytes) {
    Aligned p(static_cast<uint8_t*>(std::aligned_alloc(kStateAlign, StateRoundUp(bytes))), std::free);
    if (!p) throw std::bad_alloc();
    return p;
  }
  static int WriteAligned(int fd, const std::vector<uint8_t>& bytes) {
    auto aligned = AlignedBytes(bytes.size());
    std::memcpy(aligned.get(), bytes.data(), bytes.size());
    return StateWriteAll(fd, aligned.get(), bytes.size(), 0);
  }
  // The header of a state or block file: the whole header, or (`index_only`) the pages up to the end of the index
  // section. The first page holds the header size (offset 16) and the index end (offset 48).
  static std::pair<Aligned, uint64_t> ReadFront(int fd, bool index_only) {
    auto first = AlignedBytes(kStateAlign);
    if (StateReadAll(fd, first.get(), kStateAlign, 0)) throw std::runtime_error("cannot read a header");
    uint64_t header_bytes, index_used;
    std::memcpy(&header_bytes, first.get() + 16, 8);
    std::memcpy(&index_used, first.get() + 48, 8);
    if (header_bytes < kStateAlign || header_bytes > kStateMaxHeader || header_bytes % kStateAlign ||
        index_used > header_bytes)
      throw std::runtime_error("header bounds");
    const uint64_t need = index_only ? std::max<uint64_t>(kStateAlign, StateRoundUp(index_used)) : header_bytes;
    if (need == kStateAlign) return {std::move(first), need};
    auto all = AlignedBytes(need);
    if (StateReadAll(fd, all.get(), need, 0)) throw std::runtime_error("cannot read a header");
    return {std::move(all), need};
  }
  static uint64_t FileSize(int fd) {
    struct stat info{};
    return ::fstat(fd, &info) == 0 ? uint64_t(info.st_size) : UINT64_MAX;
  }
  // A block file's header: it must name this identity, its own tenant, digest and size, and fill the file.
  BlockHeader OpenBlock(const std::string& name, int fd) const {
    const auto [bytes, size] = ReadFront(fd, false);
    auto header = ParseBlockHeader(bytes.get(), size);
    if (header.identity != options_.identity || BlockName(header.tenant, header.digest, header.payload) != name ||
        FileSize(fd) != header.FileBytes())
      throw std::runtime_error("foreign block file");
    return header;
  }
  // The block names of a state file's list, in order.
  std::vector<std::string> BlockNames(const StateHeader& header) const {
    std::vector<std::string> names;
    for (const auto& block : header.blocks) names.push_back(BlockName(header.meta.policy.tenant, block.digest, block.bytes));
    return names;
  }
  // The files of dir_ as one Rebuild finds them (state_disk_index.h).
  struct FolderScan {
    struct File { std::string name; uint64_t bytes; std::pair<time_t, long> modified; };
    std::vector<File> states, others;      // others: block files, and temporary files that leave
    std::map<std::string, uint64_t> kept;  // the files that stay for the next start, and their bytes
    bool kept_state = false;      // a state stays
    std::atomic<int> unread = 0;  // the errno of a file that is unreadable now
    RebuildCounts counts;
  };
  enum class HeaderRead { Kept, Broken, Valid };  // Kept: the file is unreadable now, or it is a state with such a block
  RebuildCounts Rebuild();
  void ListFolder(FolderScan& scan);
  template<class ReadOne> void ReadHeaders(size_t count, const ReadOne& read_one) const;
  template<class Parse> HeaderRead ReadHeader(FolderScan& scan, const std::string& name, const Parse& parse) const;
  void IndexBlocks(FolderScan& scan);
  void IndexStates(FolderScan& scan);
  uint64_t FreeSpace() const {
    struct statvfs info{};
    if (::fstatvfs(dir_fd_.Get(), &info) != 0) return 0;
    return uint64_t(info.f_bavail) * info.f_frsize;
  }
  // Holds mutex_ (it counts the check). For states outside of the index; the links answer for two states inside.
  bool Extends(const StateMeta& longer, const StateMeta& meta) const {
    ++branch_checks_;
    return longer.key.size() > meta.key.size() && longer.policy == meta.policy &&
           longer.compact == meta.compact && IsTokenPrefix(meta.key, longer.key);
  }
  // The states of the index that one key extends are the chain of their links (prefix_links.h).
  struct Branch { const ConversationPolicy& policy; bool compact; };
  struct LinkTraits {
    static std::span<const int> Key(const StateMeta& meta) { return meta.key; }
    static Branch Group(const StateMeta& meta) { return {meta.policy, meta.compact}; }
    static bool SameGroup(const StateMeta& meta, const Branch& branch) {
      return meta.compact == branch.compact && meta.policy == branch.policy;
    }
  };
  using Links = PrefixLinks<StateMeta, LinkTraits>;
  // Holds mutex_ (it counts one check for each state that a pass visits).
  auto EachLocked() const {
    return [this](auto visit) {
      for (const auto& [name, meta] : index_) ++branch_checks_, visit(meta);
    };
  }
  auto EachLocked() {
    return [this](auto visit) {
      for (auto& [name, meta] : index_) ++branch_checks_, visit(meta);
    };
  }
  // Holds mutex_. The longest state of the index that `meta` extends, or null. `meta` can be outside of the index.
  const StateMeta* BelowLocked(const StateMeta& meta) const {
    if (meta.key.empty()) return nullptr;
    return Links::Longest(EachLocked(), meta.key, Branch{meta.policy, meta.compact}, meta.key.size() - 1);
  }
  // Holds mutex_. The longest state of the index that starts `key` and that `accept` takes, or null.
  template<class Accept>
  const StateMeta* LongestAcceptedLocked(std::span<const int> key, const ConversationPolicy& policy, bool compact,
                                         Accept& accept) const {
    const StateMeta* meta = Links::Longest(EachLocked(), key, Branch{policy, compact}, key.size());
    while (meta && !accept(*meta)) meta = meta->prefix.Get();
    return meta;
  }
  // Holds mutex_. Links a state that is new in the index, and sets the superseded marks that it gives and gets.
  void LinkLocked(StateMeta& meta) noexcept {
    Links::LinkNode(EachLocked(), meta);
    EachLocked()([&](StateMeta& other) {
      if (Links::OnChain(meta.prefix.Get(), other)) other.superseded = true;
    });
    meta.superseded = Links::Extended(EachLocked(), meta);
  }
  // Holds mutex_. The entries of the kept files that a write of `incoming` replaces, each one once. Each file stays until the
  // new one takes its name, so a write that fails loses nothing: another kept state can list the same blocks.
  using KeptList = std::vector<typename std::map<std::string, BlockMeta>::const_iterator>;
  KeptList Replaced(const StateMeta& incoming) const {
    KeptList list;
    if (blocks_.empty() || !blocks_.begin()->first.starts_with(kStateKept)) return list;
    const auto add = [&](const std::string& name) {
      const auto found = blocks_.find(kStateKept + name);
      if (found != blocks_.end() && std::find(list.begin(), list.end(), found) == list.end()) list.push_back(found);
    };
    add(incoming.name);
    for (const auto& name : incoming.blocks) add(name);
    return list;
  }
  // Whether Rebuild kept a file with this name, and its entry (null without metadata).
  std::pair<bool, BlockMeta*> KeptFile(const std::string& name) {
    std::lock_guard lock(mutex_);
    const auto found = blocks_.find(kStateKept + name);
    if (found != blocks_.end()) return {true, &found->second};
    return {unsized_.contains(name), nullptr};
  }
  // Holds mutex_.
  uint64_t ReplacedBytes(const StateMeta& incoming) const {
    uint64_t bytes = 0;
    for (const auto& it : Replaced(incoming)) bytes += it->second.file_bytes;
    return bytes;
  }
  // Holds mutex_. The bytes that eviction can free for `incoming`: the other state files, and the
  // blocks that no read or write pins and that have no bad mark (the incoming state's own blocks are pinned).
  uint64_t Evictable(const StateMeta& incoming) const {
    uint64_t bytes = 0;
    for (const auto& [name, meta] : index_) if (name != incoming.name) bytes += meta.file_bytes;
    for (const auto& [name, block] : blocks_) if (!block.pins && !block.bad) bytes += block.file_bytes;
    return bytes - ReplacedBytes(incoming);
  }
  // The bytes that MakeRoom would free for a write of `file_bytes` (0 when the budget has room).
  uint64_t EvictableBytes(uint64_t file_bytes, const StateMeta& incoming) {
    std::lock_guard lock(mutex_);
    const uint64_t others = siblings_->Bytes(), own = bytes_ - ReplacedBytes(incoming);
    if (!StateBytesOver(options_.budget, own, others, file_bytes)) return 0;
    return std::min(Evictable(incoming), StateBytesAdd(StateBytesAdd(own, others), file_bytes) - options_.budget);
  }
  // One eviction of MakeRoom, for its log line.
  struct StateEviction { size_t tokens = 0; uint64_t bytes = 0; bool superseded = false, rung = false; };
  void LogEviction(const StateEviction& gone) const {
    Log("state_disk evict tokens=" + std::to_string(gone.tokens) + " bytes=" + std::to_string(gone.bytes) +
        " superseded=" + (gone.superseded ? "1" : "0") +
        (options_.ladder ? std::string(" rung=") + (gone.rung ? "1" : "0") : ""));
  }
  // With `evicted`, MakeRoom adds its evictions there and prints nothing: the caller prints them after it gave the index
  // lock back (AdmitWriteSpace). Null: MakeRoom prints each line itself (the start).
  bool MakeRoom(uint64_t need, const StateMeta* incoming, std::vector<StateEviction>* evicted = nullptr);
  // Holds mutex_. The unlink of a large file can take tens of milliseconds, so a rename (metadata only) takes the
  // file out of the index's name space now, and Unlink removes it later without the lock. With no memory for the new
  // name or queue slot, the rename does not run and the file leaves here: Doom also runs in destructors and noexcept
  // commit paths, so it never throws.
  void Doom(const std::string& name) noexcept {
    try {
      std::string dead = name + ".dead." + std::to_string(++dead_serial_);
      doomed_.reserve(doomed_.size() + 1);
      if (::renameat(dir_fd_.Get(), name.c_str(), dir_fd_.Get(), dead.c_str()) == 0)
        doomed_.push_back(std::move(dead));
    } catch (const std::bad_alloc&) {
      RemoveFile(name);
    }
  }
  // Holds mutex_. A block leaves when no state lists it and no read or write pins it.
  void DropIfUnused(const std::string& name) {
    const auto found = blocks_.find(name);
    if (found == blocks_.end() || found->second.refs || found->second.pins) return;
    Doom(name);
    bytes_ -= found->second.file_bytes;
    blocks_.erase(found);
  }
  void Pin(const std::vector<std::string>& names) {
    for (const auto& name : names) ++blocks_.at(name).pins;
  }
  void Unpin(const std::vector<std::string>& names) {
    for (const auto& name : names) {
      const auto found = blocks_.find(name);
      if (found == blocks_.end()) continue;
      if (found->second.pins) --found->second.pins;
      DropIfUnused(name);
    }
  }
  void Forget(typename std::map<std::string, StateMeta>::iterator found);
  // Holds mutex_. The state file goes first, then its blocks at count 0 (section 6: a lost block removal leaves an
  // orphan; a lost state removal leaves a state that lists a missing block; the next start removes either).
  void Remove(const std::string& name) {
    const auto found = index_.find(name);
    if (found == index_.end()) return;
    Doom(name);
    Forget(found);
  }
  void MarkBad(const std::string& name);
  void Insert(StateMeta meta);
  size_t Prune(const StateMeta& meta);
  std::vector<StateMeta*> OlderOf(const StateMeta& tip, bool skip_staged);
  std::pair<size_t, size_t> LadderBucket(size_t rows, size_t distance) const;
  std::vector<bool> MarkRungs(const StateMeta& tip, const std::vector<StateMeta*>& older, bool clear);
  void Unlink() {
    std::vector<std::string> doomed;
    {
      std::lock_guard lock(mutex_);
      doomed.swap(doomed_);
    }
    for (const auto& name : doomed) RemoveFile(name);
  }
  void RemoveFile(const std::string& name) const { ::unlinkat(dir_fd_.Get(), name.c_str(), 0); }
  // Holds mutex_. A finished read that no turn asked for in stage_seconds leaves: a ready state gives its memory back, and
  // a failed read whose turn never came again does not stay for the life of the process.
  void Expire() {
    const auto now = std::chrono::steady_clock::now();
    for (auto it = staged_.begin(); it != staged_.end();)
      if (it->second.state != StageState::Reading &&
          std::chrono::duration<double>(now - it->second.since).count() > options_.stage_seconds) {
        // A read that no turn used (the checker counts these).
        Log("state_disk expire tokens=" + std::to_string(it->second.meta.key.size()) +
            " bytes=" + std::to_string(it->second.meta.payload) +
            (it->second.state == StageState::Ready ? " result=unused" : " result=failed"));
        it = Unstage(it);
      } else ++it;
  }
  typename std::map<std::string, Staged>::iterator Unstage(typename std::map<std::string, Staged>::iterator it) {
    if (it->second.pinned) Unpin(it->second.meta.blocks);
    staged_bytes_ -= it->second.meta.payload;
    return staged_.erase(it);
  }
  void FinishStagedRead(Staged& staged, std::shared_ptr<Snapshot> snapshot, const std::string& reason) {
    staged.state = snapshot ? StageState::Ready : StageState::Failed;
    staged.snapshot = std::move(snapshot);
    staged.reason = reason;
    staged.since = std::chrono::steady_clock::now();
    if (!staged.snapshot) { staged_bytes_ -= staged.meta.payload; staged.meta.payload = 0; }
  }

  // state_disk_io.h: writer loop, block/state I/O, thermal check, reader loop, and verified reads.
  void WriterLoop();
  // How a write ended: whether CommitWriteIndex committed, the log words of Write, or the exception reason (`fault`).
  struct WriteEnd { bool written = false; std::string result, fault; };
  WriteEnd RunWrite(const Job& job) noexcept;
  void FinishWrite(Job& job, const WriteEnd& end) noexcept;
  // The names of a write's newly published block and state files. Each slot is reserved before ::renameat so marking
  // a published file cannot throw after rename. They leave with this object unless Keep gave them to the index, so a
  // write that ends early, also with std::bad_alloc, leaves no orphaned file on disk.
  // A file that replaced a kept file stays in each case: the next start needs it as it needed the old one.
  class NewFiles {
   public:
    explicit NewFiles(StateDisk& disk) : disk_(disk) {}
    NewFiles(const NewFiles&) = delete;
    NewFiles& operator=(const NewFiles&) = delete;
    ~NewFiles() {
      for (const auto& entry : entries_)
        if (entry.published) disk_.RemoveFile(entry.name);
    }
    void ReserveCapacity(size_t count) {
      std::lock_guard lock(mutex_);
      entries_.reserve(count);
    }
    size_t Prepare(const std::string& name, uint64_t bytes) {
      const auto [stays, kept] = disk_.KeptFile(name);
      std::lock_guard lock(mutex_);
      entries_.push_back({name, bytes, kept, stays});
      return entries_.size() - 1;
    }
    void MarkPublished(size_t slot) noexcept {
      BlockMeta* kept;
      uint64_t bytes;
      {
        std::lock_guard lock(mutex_);
        kept = entries_[slot].kept, bytes = entries_[slot].bytes;
        entries_[slot].published = !entries_[slot].stays;
      }
      if (!kept) return;
      std::lock_guard lock(disk_.mutex_);  // not under mutex_: CommitWriteIndex takes them in the other order
      disk_.bytes_ += bytes - std::exchange(kept->file_bytes, bytes);  // the entry counts the file that has the name now
    }
    void Keep() noexcept {
      std::lock_guard lock(mutex_);
      for (auto& entry : entries_) entry.published = false;
    }

   private:
    struct Entry {
      std::string name;
      uint64_t bytes = 0;
      BlockMeta* kept = nullptr;  // the entry of the kept file that this one replaces: only the writer thread erases it
      bool stays = false;         // it replaces a kept file
      bool published = false;     // it has its name, and it leaves with this object
    };
    StateDisk& disk_;
    std::mutex mutex_;
    std::vector<Entry> entries_;
  };
  uint64_t BlockFileBytes(const StateTenant& tenant, const StateDigest& digest, uint64_t bytes) const;
  std::string WriteBlock(const Snapshot& snapshot, const StateTenant& tenant, const StateBlockEntry& entry,
                         const std::string& name, StateBounce& bounce, NewFiles& written);
  std::string WriteStateFile(const Snapshot& snapshot, const StateMeta& meta, const std::vector<StateBlockEntry>& entries,
                             std::span<const StreamRange> rest, bool stoppable, NewFiles& written);
  void SyncDirectory() const;
  bool DeriveDigests(const Job& job, std::vector<StateDigest>& digests, std::vector<bool>& derived);
  bool ThermalPaused(int& hot_temp_c);
  std::string PrepareWriteBlocks(const Job& job, double start, StateMeta& meta, std::vector<StateBlockEntry>& entries,
                                 std::vector<bool>& derived, std::vector<size_t>& fresh,
                                 std::vector<uint64_t>& fresh_file_bytes, std::vector<std::string>& held,
                                 uint64_t& write_bytes, double& hash_ms);
  std::string AdmitWriteSpace(const StateMeta& meta, uint64_t write_bytes, StateFd& admission);
  bool CommitWriteIndex(StateMeta& meta, const std::vector<StateBlockEntry>& entries, const std::vector<size_t>& fresh,
                        const std::vector<uint64_t>& fresh_file_bytes, std::vector<std::string>& held,
                        size_t& pruned, NewFiles& written);
  std::string Write(const Job& job, bool& committed);
  void ReaderLoop();
  void RunRead(const std::string& name);
  std::array<char, 64> FinishRead(const std::string& name, const StateMeta& meta, std::shared_ptr<Snapshot> snapshot,
                                  const std::string& reason, const std::string& bad);
  void FailRead(const std::string& name, const std::string& reason);
  // One chunk of a read: from file `fd` at `offset`, checked against `sum`, to the stream bytes [from, from + length)
  // of `ranges`. `block`: the block file's name ("" for the state file).
  struct ReadJob {
    int fd;
    uint64_t offset, sum, from, length;
    std::span<const StreamRange> ranges;
    const std::string* block;
  };
  std::shared_ptr<Snapshot> Read(const StateMeta& meta, int fd, std::string& reason, std::string& bad, size_t& files);

  StateDiskOptions options_;
  std::filesystem::path dir_;
  StateFd root_fd_, dir_fd_;  // options_.root and dir_
  StateFd lock_;  // the hold on dir_ until the threads end
  std::optional<StateSiblings> siblings_;  // set when lock_ is held
  bool enabled_ = false;
  mutable std::mutex mutex_;
  std::condition_variable work_, idle_;
  bool stop_ = false, writing_ = false;
  std::atomic<bool> stopping_ = false;
  std::atomic<uint64_t> ledger_tmp_seq_{0};
  ChargeGroup<LedgerResult> charges_;
  std::map<std::string, StateMeta> index_;
  std::map<std::string, BlockMeta> blocks_;
  // Names that Rebuild found without their metadata. Each one can be a file of the user, so it has no entry, and the tier
  // never removes it. A write of the same name still replaces it.
  std::set<std::string> unsized_;
  uint64_t bytes_ = 0, tick_ = 0, dead_serial_ = 0, revision_ = 0;
  std::vector<std::string> doomed_;
  std::deque<Job> jobs_;
  std::set<std::string> queued_names_;
  std::set<std::string> lazy_names_;  // files of this process that were written from device rows (read counter)
  uint64_t queued_bytes_ = 0, queued_file_bytes_ = 0;
  uint64_t writing_bytes_ = 0;  // the part of queued_bytes_ that the writer writes now
  std::optional<StateMeta> writing_meta_;  // the state that the writer writes now (Pending)
  double writing_at_ = 0;
  std::string day_;
  uint64_t day_written_ = 0, day_read_ = 0, day_local_written_ = 0;
  uint64_t day_owed_ = 0;  // written today and not in the ledger, because its update failed
  std::map<std::string, Staged> staged_;
  std::deque<std::string> reads_;
  uint64_t staged_bytes_ = 0;
  StateDiskStats stats_;
  double thermal_checked_at_ = -1e9;
  std::optional<int> thermal_cached_c_;
  double thermal_logged_at_ = -1e9;
  mutable uint64_t branch_checks_ = 0;  // Extends calls and visits of EachLocked (const readers too); guarded by mutex_
  struct NamedKey {
    std::vector<int> key;
    ConversationPolicy policy;
    bool compact = false;
    std::string name;
  };
  mutable std::mutex names_mutex_;  // guards names_ and names_next_; no other lock is taken under it
  mutable std::array<NamedKey, 4> names_;
  mutable size_t names_next_ = 0;
  std::thread writer_, reader_;
};
}  // namespace crucible

// Member definitions, one header for each concern. Each includes this file, so it also stands alone.
#include "state_disk_index.h"
#include "state_disk_io.h"
