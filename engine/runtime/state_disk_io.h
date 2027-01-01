// StateDisk members: writer loop, block and state writes, thermal gate, reader loop, and verified reads.
#pragma once

#include "state_disk.h"

namespace crucible {

template<class Snapshot>
void StateDisk<Snapshot>::WriterLoop() {
  for (;;) {
    Job job;
    {
      std::unique_lock lock(mutex_);
      work_.wait(lock, [this] { return stop_ || !jobs_.empty(); });
      if (stop_) {
        for (const auto& dropped : jobs_) queued_bytes_ -= dropped.held;
        jobs_.clear();
        queued_names_.clear();
        idle_.notify_all();
        return;
      }
      job = std::move(jobs_.front());
      jobs_.pop_front();
      writing_ = true;
      writing_bytes_ = job.held;
      Contain([&] { writing_meta_ = job.meta; });  // without it a turn does not wait for this write (Pending)
      writing_at_ = job.queued_at;
    }
    FinishWrite(job, RunWrite(job));
    {
      std::lock_guard lock(mutex_);
      writing_ = false;
    }
    idle_.notify_all();
  }
}

// Write, with every exception as a refusal of this job alone: "lost" when the slot rows changed, "memory", an I/O error, or
// "fault". The writer goes on with the next job. The refusal takes no heap memory; FinishWrite makes its text for the log.
template<class Snapshot>
typename StateDisk<Snapshot>::WriteEnd StateDisk<Snapshot>::RunWrite(const Job& job) noexcept {
  bool committed = false;
  try {
    if (options_.before_write) options_.before_write();
    if (options_.write_delay_ms) std::this_thread::sleep_for(std::chrono::milliseconds(options_.write_delay_ms));
    std::string result = Write(job, committed);
    return {committed, std::move(result), {}};
  } catch (...) {
    return {committed, {}, committed ? std::string() : StateFaultReason()};
  }
}

// The job leaves the counts of the queue first: a log line that fails does not keep its bytes there.
template<class Snapshot>
void StateDisk<Snapshot>::FinishWrite(Job& job, const WriteEnd& end) noexcept {
  Contain([&] { Unlink(); });  // the blocks that a refused write unpinned
  // the snapshot memory leaves before the queue count falls, so a save never counts a state as free while
  // the writer still pins it. `writing_` stays true until the end, so Drain still waits.
  job.keep.reset();
  const bool written = end.written;
  uint64_t day_written, total_written;
  {
    std::lock_guard lock(mutex_);
    queued_bytes_ -= job.held;
    writing_bytes_ = 0;
    writing_meta_.reset();
    queued_file_bytes_ -= FileEstimate(job.meta);
    queued_names_.erase(job.meta.name);
    ++(written ? stats_.written : stats_.refused);
    if (job.lazy && written) Contain([&] { ++stats_.lazy_written, lazy_names_.insert(job.meta.name); });
    day_written = day_written_, total_written = stats_.written_bytes;
  }
  Contain([&] {
    const std::string body = !end.result.empty() ? end.result
                             : end.written       ? std::string("result=written")
                                                 : "result=refused reason=" + end.fault;
    Log("state_disk spill tokens=" + std::to_string(job.meta.key.size()) + " bytes=" + std::to_string(job.meta.payload) +
        " " + body + " day_written=" + std::to_string(day_written) + " total_written=" + std::to_string(total_written) +
        (job.lazy ? " lazy=" + std::to_string(job.lazy) : std::string()));
  });
}

// The exact size of a block file of `bytes` (its header holds one checksum per chunk).
template<class Snapshot>
uint64_t StateDisk<Snapshot>::BlockFileBytes(const StateTenant& tenant, const StateDigest& digest,
                                             uint64_t bytes) const {
  BlockHeader header{options_.identity, tenant, digest, bytes, 0, std::vector<uint64_t>(StateChunks(bytes))};
  return BuildBlockHeader(header).size() + StateRoundUp(bytes);
}

// Writes one new block file (write path step 6). The header holds the checksums that the hash step took with the digest.
// The host chunks of an eager snapshot stay as they are until the job ends, so the gather reads the hashed bytes. A stray
// write to host memory in between shows at the read, which refuses the block (checksum). Device rows can change: each
// chunk of a lazy snapshot must have the checksum of the hash step here, so other bytes never get the name of the old
// ones. The ledger counts the file at its rename.
template<class Snapshot>
std::string StateDisk<Snapshot>::WriteBlock(const Snapshot& snapshot, const StateTenant& tenant,
                                            const StateBlockEntry& entry, const std::string& name, StateBounce& bounce,
                                            NewFiles& written) {
  constexpr size_t kChunk = SnapshotChunkPool::kChunkBytes;
  std::vector<StreamRange> ranges = entry.ranges;
  if (options_.write_ranges) options_.write_ranges(ranges);
  const size_t chunks = StateChunks(entry.bytes);
  const bool check = LazyHeld(snapshot) || options_.write_ranges || entry.sums.size() != chunks;
  BlockHeader header{options_.identity, tenant, entry.digest, entry.bytes, 0,
                     check ? std::vector<uint64_t>(chunks) : entry.sums};
  const uint64_t header_bytes = header.header_bytes = BuildBlockHeader(header).size();
  StateTempFile file(dir_fd_.Get(), name + ".tmp." + std::to_string(::getpid()));
  if (file.Error()) return StateIoReason(file.Error());
  std::string failed;
  for (size_t index = 0; index < chunks && failed.empty(); ++index) {
    if (options_.before_chunk) options_.before_chunk();
    if (stopping_) { failed = "stopped"; break; }
    const size_t length = std::min<uint64_t>(kChunk, entry.bytes - index * kChunk), padded = StateRoundUp(length);
    uint8_t* source = bounce.Get();
    GatherRanges(snapshot.bytes, ranges, index * kChunk, length, source);
    std::memset(source + length, 0, padded - length);
    if (check) header.sums[index] = StateChecksum(source, length);
    int error = options_.io_fault ? options_.io_fault(source) : 0;
    if (!error) error = StateWriteAll(file.Get(), source, padded, header_bytes + index * kChunk);
    if (error) failed = StateIoReason(error);
  }
  if (!failed.empty()) return failed;
  if (header.sums != entry.sums) return "digest";
  if (const int error = WriteAligned(file.Get(), BuildBlockHeader(header))) return StateIoReason(error);
  // Reserve tracking slot before rename so marking it published cannot throw after the file has its name.
  const size_t slot = written.Prepare(name, header.FileBytes());
  if (const int error = file.Publish(name)) return StateIoReason(error);
  written.MarkPublished(slot);
  Charge(header.FileBytes());
  return "";
}

// Writes the state file (write path step 7): the rest bytes, then the header with their checksums. With new blocks on
// disk (`stoppable` false) it does not stop at the stop flag: else those blocks become orphans.
template<class Snapshot>
std::string StateDisk<Snapshot>::WriteStateFile(const Snapshot& snapshot, const StateMeta& meta,
                                                const std::vector<StateBlockEntry>& entries,
                                                std::span<const StreamRange> rest, bool stoppable, NewFiles& written) {
  constexpr size_t kChunk = SnapshotChunkPool::kChunkBytes;
  const uint64_t rest_bytes = RangeBytes(rest);
  const size_t chunks = StateChunks(rest_bytes);
  std::vector<uint64_t> sums(chunks);
  const uint64_t header_bytes = BuildStateHeader(options_.identity, meta, snapshot, options_.block_rows, entries, rest,
                                                 sums).size();
  StateTempFile file(dir_fd_.Get(), meta.name + ".tmp." + std::to_string(::getpid()));
  if (file.Error()) return StateIoReason(file.Error());
  const std::string failed = StateParallel(chunks, options_.io_threads, [&](size_t index, StateBounce& bounce) -> std::string {
    if (options_.before_chunk) options_.before_chunk();
    if (stoppable && stopping_) return "stopped";
    const size_t length = std::min<uint64_t>(kChunk, rest_bytes - index * kChunk), padded = StateRoundUp(length);
    // Every chunk goes through the bounce buffer: direct I/O from the pinned chunk pages fails with EFAULT on the test machine
    // (Oct 9: every spill was refused). The padding is zero: the file never holds bytes of another state.
    uint8_t* source = bounce.Get();
    GatherRanges(snapshot.bytes, rest, index * kChunk, length, source);
    std::memset(source + length, 0, padded - length);
    sums[index] = StateChecksum(source, length);
    int error = options_.io_fault ? options_.io_fault(source) : 0;
    if (!error) error = StateWriteAll(file.Get(), source, padded, header_bytes + index * kChunk);
    return error ? StateIoReason(error) : "";
  });
  if (!failed.empty()) return failed;
  const auto header = BuildStateHeader(options_.identity, meta, snapshot, options_.block_rows, entries, rest, sums);
  const size_t slot = written.Prepare(meta.name, meta.file_bytes);
  int error = WriteAligned(file.Get(), header);
  if (!error) {
    error = file.Publish(meta.name);
    if (!error) written.MarkPublished(slot);
  }
  return error ? StateIoReason(error) : "";
}

// The folder that the files are in, by its own fd: a link or another folder at its path now is not the one to sync.
template<class Snapshot>
void StateDisk<Snapshot>::SyncDirectory() const {
  ::fsync(dir_fd_.Get());
}

// A derived spill (SpillDerived): the digests of its trunk blocks [0, derive.blocks) from the base state on disk. The
// base must have the same policy and storage mode, list those blocks, and each must have the size of the point's block
// (block b of both holds rows [b block_rows, (b + 1) block_rows) of the same spans). False: the base is not there.
template<class Snapshot>
bool StateDisk<Snapshot>::DeriveDigests(const Job& job, std::vector<StateDigest>& digests,
                                        std::vector<bool>& derived) {
  std::lock_guard lock(mutex_);
  const auto base = index_.find(job.derive.base);
  if (base == index_.end() || !(base->second.policy == job.meta.policy) || base->second.compact != job.meta.compact ||
      base->second.digests.size() != base->second.blocks.size())
    return false;
  // The base's trunk blocks come first in its list (PlanBlocks: lane 0, then the MTP lane), in index order.
  for (size_t i = 0; i < job.plan.blocks.size(); ++i) {
    const auto& block = job.plan.blocks[i];
    if (block.lane != 0 || block.index >= job.derive.blocks) continue;
    if (block.index >= base->second.blocks.size()) return false;
    const auto found = blocks_.find(base->second.blocks[block.index]);
    if (found == blocks_.end() || found->second.payload != RangeBytes(block.ranges)) return false;
    digests[i] = base->second.digests[block.index];
    derived[i] = true;
  }
  return std::count(derived.begin(), derived.end(), true) == std::ptrdiff_t(job.derive.blocks);
}

// Writer thread only: cached read-only NVMe temperature check before starting a spill.
// Fails closed when the user opted into thermal_pause_celsius > 0 and the sensor cannot be read.
template<class Snapshot>
bool StateDisk<Snapshot>::ThermalPaused(int& hot_temp_c) {
  if (options_.thermal_pause_celsius <= 0 || !options_.nvme_temp_celsius) return false;
  const double now = StateNow();
  if (now - thermal_checked_at_ >= options_.thermal_poll_seconds) {
    thermal_cached_c_ = options_.nvme_temp_celsius();
    thermal_checked_at_ = now;
  }
  if (!thermal_cached_c_ || *thermal_cached_c_ >= options_.thermal_pause_celsius) {
    hot_temp_c = thermal_cached_c_.value_or(-1);
    if (now - thermal_logged_at_ >= options_.thermal_log_seconds) {
      thermal_logged_at_ = now;
      Log("state_disk thermal_pause temp_c=" +
          (thermal_cached_c_ ? std::to_string(hot_temp_c) : std::string("unavailable")) +
          " threshold_c=" + std::to_string(options_.thermal_pause_celsius) + " action=skip_spill");
    }
    return true;
  }
  return false;
}

// Write steps 2 and 3: hash or derive every block digest, compute state file bytes, and pin existing blocks.
// Returns "" on success, or the refusal reason string.
template<class Snapshot>
std::string StateDisk<Snapshot>::PrepareWriteBlocks(const Job& job, double start, StateMeta& meta,
                                                    std::vector<StateBlockEntry>& entries, std::vector<bool>& derived,
                                                    std::vector<size_t>& fresh, std::vector<uint64_t>& fresh_file_bytes,
                                                    std::vector<std::string>& held, uint64_t& write_bytes,
                                                    double& hash_ms) {
  const Snapshot& snapshot = *job.snapshot;
  const BlockPlan& plan = job.plan;
  std::vector<StateDigest> digests(plan.blocks.size());
  std::vector<std::vector<uint64_t>> sums(plan.blocks.size());
  derived.assign(plan.blocks.size(), false);
  if (!job.derive.base.empty() && !DeriveDigests(job, digests, derived)) return "result=refused reason=base";
  const std::string unhashed = StateParallel(plan.blocks.size(), options_.io_threads, [&](size_t index, StateBounce&) -> std::string {
    if (!derived[index])
      digests[index] = DigestAndChecksumRanges(snapshot.bytes, plan.blocks[index].ranges, SnapshotChunkPool::kChunkBytes, sums[index]);
    return "";
  });
  if (!unhashed.empty()) return "result=refused reason=" + unhashed;  // memory, or lost
  hash_ms = (StateNow() - start) * 1e3;
  entries.reserve(plan.blocks.size());
  meta.blocks.clear();
  meta.blocks.reserve(plan.blocks.size());
  meta.digests = digests;
  for (size_t i = 0; i < plan.blocks.size(); ++i) {
    entries.push_back({digests[i], RangeBytes(plan.blocks[i].ranges), plan.blocks[i].ranges, std::move(sums[i])});
    meta.blocks.push_back(BlockName(meta.policy.tenant, digests[i], entries.back().bytes));
  }
  meta.file_bytes = BuildStateHeader(options_.identity, meta, snapshot, options_.block_rows, entries, plan.rest,
                                     std::vector<uint64_t>(StateChunks(RangeBytes(plan.rest)))).size() +
                    StateRoundUp(RangeBytes(plan.rest));
  write_bytes = meta.file_bytes;
  fresh.reserve(entries.size());
  fresh_file_bytes.reserve(entries.size());
  held.reserve(entries.size());
  std::lock_guard lock(mutex_);
  std::set<std::string> seen;
  for (size_t i = 0; i < entries.size(); ++i) {
    if (!seen.insert(meta.blocks[i]).second) continue;
    const auto found = blocks_.find(meta.blocks[i]);
    if (found == blocks_.end() && derived[i]) return "result=refused reason=base";  // the base left meanwhile
    if (found == blocks_.end()) {
      const uint64_t block_bytes = BlockFileBytes(meta.policy.tenant, entries[i].digest, entries[i].bytes);
      fresh.push_back(i);
      fresh_file_bytes.push_back(block_bytes);
      write_bytes += block_bytes;
    } else if (found->second.bad) {
      return "result=refused reason=damaged";
    } else {
      // Push into `held` (copies the string) BEFORE incrementing pins so std::bad_alloc never leaks a pin.
      held.push_back(meta.blocks[i]);
      ++found->second.pins;
    }
  }
  return {};
}

// Write steps 4 and 5: take the cross-identity admission lock, verify daily and budget caps, trim other folders,
// check free space, and evict to make room for `write_bytes`. Returns "" on success, or the refusal string.
template<class Snapshot>
std::string StateDisk<Snapshot>::AdmitWriteSpace(const StateMeta& meta, uint64_t write_bytes, StateFd& admission) {
  // Serialize admission through the last charge across identities. The ledger's
  // own lock protects individual updates, not the interval between them.
  admission = OpenAgain(root_fd_);
  while (::flock(admission.Get(), LOCK_EX | LOCK_NB) != 0) {
    if (errno == EINTR) continue;
    if (errno != EWOULDBLOCK) return "result=refused reason=" + StateIoReason(errno);
    // A stopped engine must not wait for another engine's disk I/O.
    constexpr auto retry = std::chrono::milliseconds(20);
    std::unique_lock lock(mutex_);
    if (work_.wait_for(lock, retry, [this] { return stop_; })) return "result=refused reason=stopped";
  }
  const auto shared = LedgerUpdate(0);
  {
    std::lock_guard lock(mutex_);
    RollDay();
    if (shared.ok && shared.day == day_) day_written_ = std::max(day_written_, StateBytesAdd(shared.total, day_owed_));
    if (ExceedsDailyLimit(day_written_, 0, write_bytes, options_.write_per_day)) {
      ++stats_.refused_daily;
      return "result=refused reason=daily";
    }
    if (write_bytes > options_.budget) return "result=refused reason=budget";
  }
  // The folders of other identities leave before any own state (TrimOthers), so their space counts as free here.
  // A write that a later check refuses can still remove them: no state of this process is lost (state_siblings.h).
  TrimOthers(write_bytes, false, &meta);
  // The space of files that eviction would free counts toward the free space (files of earlier evictions leave first).
  Unlink();
  if (StateBytesAdd(options_.free_space(), EvictableBytes(write_bytes, meta)) <
      StateBytesAdd(write_bytes, options_.free_reserve))
    return "result=refused reason=full";
  if (stopping_) return "result=refused reason=stopped";
  // Prints the evictions of step 5 in their order, after the lock and before the next line of this thread. The device
  // worker takes the same lock, and a line can take as long as the eviction.
  struct PrintEvictions {
    const StateDisk& disk;
    std::vector<StateEviction> evicted{};
    ~PrintEvictions() {
      for (const auto& gone : evicted) Contain([&] { disk.LogEviction(gone); });
    }
  };
  {
    PrintEvictions print{*this};  // before the lock, so it ends after it
    // Step 5. Pinned and bad blocks cannot leave, so the room must be there without them.
    std::lock_guard lock(mutex_);
    const uint64_t others = siblings_->Bytes(), own = bytes_ - ReplacedBytes(meta);
    if (StateBytesOver(options_.budget, own, others, write_bytes) &&
        StateBytesOver(options_.budget, own - std::min(own, Evictable(meta)), others, write_bytes))
      return "result=refused reason=budget";
    if (!MakeRoom(write_bytes, &meta, &print.evicted)) return "result=refused reason=budget";
  }
  Unlink();
  return {};
}

// Write step 8: verify held blocks survived, register newly written blocks and the state file in the index, and prune.
// Returns false if a held block was marked damaged meanwhile: then the new files stay in `written`, which removes them.
// All host allocations (blocks_ nodes, index_ node, and Prune victim buffers) complete BEFORE written.Keep() or any
// mutation to blocks_, index_, bytes_, pins, or stats_, giving strong exception safety under std::bad_alloc.
template<class Snapshot>
bool StateDisk<Snapshot>::CommitWriteIndex(StateMeta& meta, const std::vector<StateBlockEntry>& entries,
                                           const std::vector<size_t>& fresh,
                                           const std::vector<uint64_t>& fresh_file_bytes,
                                           std::vector<std::string>& held, size_t& pruned, NewFiles& written) {
  std::lock_guard lock(mutex_);
  for (const auto& name : held)
    if (const auto found = blocks_.find(name); found == blocks_.end() || found->second.bad) return false;

  // Phase 1: perform every fallible host allocation before mutating any index state or calling written.Keep().
  std::map<std::string, BlockMeta> new_blocks;
  for (size_t k = 0; k < fresh.size(); ++k) {
    const size_t i = fresh[k];
    if (blocks_.contains(meta.blocks[i])) continue;
    new_blocks.emplace(meta.blocks[i], BlockMeta{entries[i].bytes, fresh_file_bytes[k], 0, 0, false});
  }
  std::map<std::string, StateMeta> new_entry;
  new_entry.emplace(meta.name, meta);
  StateMeta& committed = new_entry.begin()->second;

  const KeptList replaced = Replaced(meta);  // each of these files has the new bytes now

  // Pre-compute Prune candidates, ladder rungs, and victim iterators without mutating any existing StateMeta::rung.
  using IndexIt = typename std::map<std::string, StateMeta>::iterator;
  std::vector<IndexIt> older_its;
  const StateMeta* const below = BelowLocked(committed);
  for (auto it = index_.begin(); it != index_.end(); ++it) {
    if (Links::OnChain(below, it->second) && !it->second.shared && !staged_.contains(it->first)) {
      older_its.push_back(it);
    }
  }
  std::vector<bool> rung(older_its.size(), false);
  if (options_.ladder && !older_its.empty()) {
    std::map<std::pair<size_t, size_t>, size_t> longest;
    for (size_t i = 0; i < older_its.size(); ++i) {
      const size_t rows = older_its[i]->second.key.size();
      const auto [at, is_new] = longest.try_emplace(LadderBucket(rows, committed.key.size() - rows), i);
      if (!is_new && rows > older_its[at->second]->second.key.size()) at->second = i;
    }
    for (const auto& [bucket, i] : longest) rung[i] = true;
  }
  std::vector<IndexIt> prune_victims;
  if (older_its.size() > options_.keep_superseded) {
    std::vector<size_t> order(older_its.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = i;
    std::sort(order.begin(), order.end(),
              [&](size_t a, size_t b) { return older_its[a]->second.used > older_its[b]->second.used; });
    prune_victims.reserve(older_its.size() - options_.keep_superseded);
    for (size_t i = options_.keep_superseded; i < order.size(); ++i)
      if (!rung[order[i]]) prune_victims.push_back(older_its[order[i]]);
  }

  // Phase 2 (point of no return): every allocation succeeded above. Nothing below allocates or throws.
  written.Keep();
  for (const auto& it : replaced) {
    bytes_ -= it->second.file_bytes;
    blocks_.erase(it);
  }
  unsized_.erase(committed.name);
  for (const auto& name : committed.blocks) unsized_.erase(name);
  while (!new_blocks.empty()) {
    auto node = new_blocks.extract(new_blocks.begin());
    const uint64_t fb = node.mapped().file_bytes;
    if (blocks_.insert(std::move(node)).inserted) bytes_ += fb;
  }
  for (const auto& name : committed.blocks)
    if (const auto found = blocks_.find(name); found != blocks_.end()) ++found->second.refs;
  stats_.blocks_written += fresh.size();
  stats_.blocks_shared += held.size();
  Unpin(held);
  held.clear();
  if (const auto old = index_.find(committed.name); old != index_.end()) Forget(old);
  committed.used = ++tick_;
  committed.revision = ++revision_;
  bytes_ += committed.file_bytes;
  index_.insert(new_entry.extract(new_entry.begin()));
  LinkLocked(committed);
  if (options_.ladder) {
    for (size_t i = 0; i < older_its.size(); ++i) older_its[i]->second.rung = rung[i];
  }
  for (const IndexIt it : prune_victims) {
    Doom(it->first);
    Forget(it);
  }
  stats_.pruned += prune_victims.size();
  pruned = prune_victims.size();
  return true;
}

// Returns "ms=<T> result=written ..." or "result=refused reason=<why>".
// Sets `committed = true` as soon as CommitWriteIndex commits the state to the index.
template<class Snapshot>
std::string StateDisk<Snapshot>::Write(const Job& job, bool& committed) {
  int hot_temp_c = 0;
  if (ThermalPaused(hot_temp_c)) {
    {
      std::lock_guard lock(mutex_);
      ++stats_.refused_thermal;
    }
    return "result=refused reason=thermal temp_c=" +
           (hot_temp_c >= 0 ? std::to_string(hot_temp_c) : std::string("unavailable"));
  }
  const double start = StateNow();
  const Snapshot& snapshot = *job.snapshot;
  const BlockPlan& plan = job.plan;
  StateMeta meta = job.meta;
  std::vector<StateBlockEntry> entries;
  std::vector<bool> derived;
  std::vector<size_t> fresh;             // entries of the new blocks, one for each name
  std::vector<uint64_t> fresh_file_bytes;  // exact file bytes of each entry in `fresh`
  std::vector<std::string> held;         // blocks on disk that this write pinned
  struct Release {
    StateDisk& disk;
    std::vector<std::string>& held;
    ~Release() { std::lock_guard lock(disk.mutex_); disk.Unpin(held); }
  } release{*this, held};
  uint64_t write_bytes = 0;
  double hash_ms = 0;
  if (std::string err =
          PrepareWriteBlocks(job, start, meta, entries, derived, fresh, fresh_file_bytes, held, write_bytes, hash_ms);
      !err.empty())
    return err;
  StateFd admission;
  if (std::string err = AdmitWriteSpace(meta, write_bytes, admission); !err.empty()) return err;
  // Step 6: the new blocks, one thread for each block. They are durable before the state file names them.
  NewFiles written(*this);
  written.ReserveCapacity(fresh.size() + 1);
  std::string failed = StateParallel(fresh.size(), options_.io_threads, [&](size_t index, StateBounce& bounce) {
    const size_t entry = fresh[index];
    return WriteBlock(snapshot, meta.policy.tenant, entries[entry], meta.blocks[entry], bounce, written);
  });
  if (!failed.empty()) return "result=refused reason=" + failed;
  if (!fresh.empty()) SyncDirectory();
  if (options_.after_blocks) options_.after_blocks();
  // Step 7: the state file. Its rename is the commit point on disk; `written` reserves its slot before rename.
  failed = WriteStateFile(snapshot, meta, entries, plan.rest, fresh.empty(), written);
  if (!failed.empty()) return "result=refused reason=" + failed;
  SyncDirectory();
  // Charge the state file's SSD wear before index commit so an OOM in LedgerUpdate rolls back cleanly via `written`.
  Charge(meta.file_bytes);
  // Step 8: a read can have found a listed block damaged meanwhile.
  size_t pruned = 0;
  if (!CommitWriteIndex(meta, entries, fresh, fresh_file_bytes, held, pruned, written))
    return "result=refused reason=damaged";
  committed = true;
  Unlink();
  char text[224];
  std::snprintf(text, sizeof text, "ms=%.1f result=written plan=%s blocks=%zu new_blocks=%zu shared=%zu written=%llu "
                "hash_ms=%.1f pruned=%zu", (StateNow() - start) * 1e3, plan.whole ? "whole" : "blocks", entries.size(),
                fresh.size(), entries.size() - fresh.size(),
                static_cast<unsigned long long>(write_bytes), hash_ms, pruned);
  if (!job.derive.base.empty())
    return text + std::string(" derived=") + std::to_string(std::count(derived.begin(), derived.end(), true));
  return text;
}

template<class Snapshot>
void StateDisk<Snapshot>::ReaderLoop() {
  for (;;) {
    std::string name;
    {
      std::unique_lock lock(mutex_);
      work_.wait(lock, [this] { return stop_ || !reads_.empty(); });
      if (stop_) return;
      name = std::move(reads_.front());
      reads_.pop_front();
    }
    try {
      RunRead(name);
    } catch (...) {
      FailRead(name, StateFaultReason());
    }
  }
}

// One read, from the open of the state file to its log line. An exception of the read itself fails this read alone.
template<class Snapshot>
void StateDisk<Snapshot>::RunRead(const std::string& name) {
  StateMeta meta;
  StateFd file;
  int open_error = 0;
  {
    std::lock_guard lock(mutex_);
    const auto found = staged_.find(name);
    if (found == staged_.end()) return;
    meta = found->second.meta;
    // The read holds the state file from here: an eviction during the read renames it, and the read goes on.
    const auto indexed = index_.find(name);
    if (indexed == index_.end() || indexed->second.revision != meta.revision) {
      open_error = ENOENT;
    } else {
      file = StateOpen(dir_fd_.Get(), name, O_RDONLY);
      if (!file.Valid()) open_error = errno;
    }
  }
  double start = StateNow();
  std::string reason, bad;
  size_t files = 0;
  std::shared_ptr<Snapshot> snapshot;
  try {
    if (options_.before_read) options_.before_read();
    start = StateNow();
    // No file of the tier at the name (the state leaves); any other open error (EMFILE, EIO) keeps the state.
    if (!file.Valid()) reason = StateFileGone(open_error) ? "header" : StateIoReason(open_error);
    else snapshot = Read(meta, file.Get(), reason, bad, files);
  } catch (...) {
    reason = StateFaultReason();  // it says nothing about the files, so they stay
    bad.clear();
  }
  char text[256];
  std::snprintf(text, sizeof text, "state_disk read tokens=%zu bytes=%llu files=%zu ms=%.1f result=%s%s%s",
                meta.key.size(), static_cast<unsigned long long>(meta.payload), files, (StateNow() - start) * 1e3,
                snapshot ? "ok" : "failed", snapshot ? "" : " reason=", snapshot ? "" : reason.c_str());
  const auto more = FinishRead(name, meta, std::move(snapshot), reason, bad);
  Unlink();
  Contain([&] { Log(std::string(text) + more.data()); });
}

// Puts the end of a read in the index, the counts and the staged entry. Returns the last words of its log line, in no heap
// memory: a good read that counts already must not fail here.
template<class Snapshot>
std::array<char, 64> StateDisk<Snapshot>::FinishRead(const std::string& name, const StateMeta& meta,
                                                     std::shared_ptr<Snapshot> snapshot, const std::string& reason,
                                                     const std::string& bad) {
  std::array<char, 64> more{};
  std::lock_guard lock(mutex_);
  ++(snapshot ? stats_.reads : stats_.failed);
  RollDay();
  if (snapshot) {
    stats_.read_bytes += meta.payload, day_read_ += meta.payload;
    const bool lazy = lazy_names_.contains(name);
    if (lazy) ++stats_.lazy_read;
    std::snprintf(more.data(), more.size(), " day_read=%llu%s", static_cast<unsigned long long>(day_read_),
                  lazy ? " lazy=1" : "");
  }
  const auto found = staged_.find(name);
  if (found != staged_.end() && found->second.pinned) {
    Unpin(found->second.meta.blocks);
    found->second.pinned = false;
  }
  // A damaged block leaves with every state that lists it; a damaged or foreign state file leaves alone; a read
  // that only lacked memory, met an I/O error or ended with an exception keeps the files.
  if (!bad.empty()) MarkBad(bad);
  else if (reason == "header" || reason == "checksum") {
    // Eviction and a new spill can both finish while Read checks the old descriptor.
    const auto current = index_.find(name);
    if (current != index_.end() && current->second.revision == meta.revision) Remove(name);
  }
  if (found != staged_.end()) FinishStagedRead(found->second, std::move(snapshot), reason);
  return more;
}

// The end of a read that an exception stopped outside of the read itself (no memory for the copy of its key, for example):
// the turn that waits for it sees a failed read. Unstage gives the pins back.
template<class Snapshot>
void StateDisk<Snapshot>::FailRead(const std::string& name, const std::string& reason) {
  {
    std::lock_guard lock(mutex_);
    const auto found = staged_.find(name);
    if (found == staged_.end() || found->second.state != StageState::Reading) return;
    ++stats_.failed;
    FinishStagedRead(found->second, nullptr, reason);
  }
  Contain([&] { Log("state_disk read result=failed reason=" + reason); });
}

// Reads and checks one state and its blocks. The state header must name this identity and the same tenant, key,
// policy and storage mode; its ranges must cover the snapshot once; each block must be the indexed block; every
// chunk must match its checksum. `bad`: a block that failed its checks.
template<class Snapshot>
std::shared_ptr<Snapshot> StateDisk<Snapshot>::Read(const StateMeta& meta, int fd, std::string& reason,
                                                    std::string& bad, size_t& files) {
  constexpr size_t kChunk = SnapshotChunkPool::kChunkBytes;
  StateHeader header;
  try {
    const auto [bytes, size] = ReadFront(fd, false);
    header = ParseStateHeader(bytes.get(), size);
  } catch (const std::bad_alloc&) { throw; } catch (const std::exception&) {
    reason = "header";
    return nullptr;
  }
  if (header.identity != options_.identity || header.meta.key != meta.key || !(header.meta.policy == meta.policy) ||
      header.meta.compact != meta.compact || header.meta.payload != meta.payload ||
      FileSize(fd) != header.meta.file_bytes || BlockNames(header) != meta.blocks) {
    reason = "header";
    return nullptr;
  }
  {
    std::lock_guard lock(mutex_);
    for (size_t i = 0; i < meta.blocks.size(); ++i)
      if (const auto found = blocks_.find(meta.blocks[i]); found == blocks_.end() || found->second.payload != header.blocks[i].bytes) {
        reason = "header";
        return nullptr;
      }
  }
  auto snapshot = std::make_shared<Snapshot>();
  snapshot->hist = std::move(header.hist);
  if (!RetainedPrefix::FromFields(header.retained, snapshot->retained) || !SetSnapshotKvFields(header.kv, *snapshot)) {
    reason = "header";
    return nullptr;
  }
  if constexpr (requires { snapshot->qsa_pool_bf16; }) {
    if (snapshot->qsa_pool_bf16 != options_.qsa_pool_bf16) {
      reason = "header";
      return nullptr;
    }
  }
  if constexpr (requires { snapshot->kv_layout; }) {
    if (!KvqLayoutSupported(int(snapshot->kv_layout)) || int(snapshot->kv_layout) != options_.kv_layout) {
      reason = "header";
      return nullptr;
    }
  }
  snapshot->resume = std::move(header.resume);
  snapshot->qsa_layout = std::move(header.layout);
  snapshot->bytes = SnapshotBytes(size_t(meta.payload));
  {
    std::lock_guard lock(mutex_);
    if (const auto found = staged_.find(meta.name); found != staged_.end()) found->second.allocated = true;
  }
  // The block files: each once, with its header checked.
  std::map<std::string, std::pair<StateFd, BlockHeader>> blocks;
  for (const auto& name : meta.blocks) {
    if (blocks.contains(name)) continue;
    StateFd block = StateOpen(dir_fd_.Get(), name, O_RDONLY);
    if (const int error = block.Valid() ? 0 : errno; error && !StateFileGone(error)) {
      reason = StateIoReason(error);
      return nullptr;
    }
    try {
      if (!block.Valid()) throw std::runtime_error("missing block");
      auto block_header = OpenBlock(name, block.Get());
      blocks.emplace(name, std::make_pair(std::move(block), std::move(block_header)));
    } catch (const std::bad_alloc&) { throw; } catch (const std::exception&) {
      reason = "block";
      bad = name;
      return nullptr;
    }
  }
  files = 1 + blocks.size();
  std::vector<ReadJob> jobs;
  const auto add = [&](int file, uint64_t header_bytes, const std::vector<uint64_t>& sums, uint64_t bytes,
                       std::span<const StreamRange> ranges, const std::string* block) {
    for (size_t index = 0; index < sums.size(); ++index)
      jobs.push_back({file, header_bytes + index * kChunk, sums[index], index * kChunk,
                      std::min<uint64_t>(kChunk, bytes - index * kChunk), ranges, block});
  };
  add(fd, header.header_bytes, header.sums, RangeBytes(header.rest), header.rest, nullptr);
  for (size_t i = 0; i < meta.blocks.size(); ++i) {
    const auto& [block, block_header] = blocks.at(meta.blocks[i]);
    add(block.Get(), block_header.header_bytes, block_header.sums, block_header.payload, header.blocks[i].ranges,
        &meta.blocks[i]);
  }
  std::mutex bad_mutex;
  reason = StateParallel(jobs.size(), options_.io_threads, [&](size_t index, StateBounce& bounce) -> std::string {
    const ReadJob& job = jobs[index];
    // Through the bounce buffer, as the write: direct I/O into the pinned chunk pages fails with EFAULT.
    uint8_t* into = bounce.Get();
    int error = options_.io_fault ? options_.io_fault(into) : 0;
    if (!error) error = StateReadAll(job.fd, into, StateRoundUp(job.length), job.offset);
    if (error) return "io errno=" + std::to_string(error);
    if (StateChecksum(into, job.length) != job.sum) {
      std::lock_guard lock(bad_mutex);
      if (job.block && bad.empty()) bad = *job.block;
      return "checksum";
    }
    ScatterRanges(snapshot->bytes, job.ranges, job.from, job.length, into);
    return "";
  });
  if (!reason.empty()) {
    if (reason != "checksum") bad.clear();
    return nullptr;
  }
  // Tests: the digest of each block's bytes (a write path that names a block by the wrong bytes fails here).
  if (options_.verify_digest)
    for (size_t i = 0; i < header.blocks.size(); ++i)
      if (DigestRanges(snapshot->bytes, header.blocks[i].ranges) != header.blocks[i].digest) {
        reason = "digest";
        bad = meta.blocks[i];
        return nullptr;
      }
  return snapshot;
}

}  // namespace crucible
