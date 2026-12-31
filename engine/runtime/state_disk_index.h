// StateDisk members: directory setup, index rebuild, eviction, branch ladder, and pruning.
#pragma once

#include "state_disk.h"

namespace crucible {

// The root may be any folder that only this user (or root) can change (state_root.h; Nov 12: a
// second disk). Components that this call creates get mode 0700. An existing root must be the tier's own folder
// (empty, or only the tier's files), so a chmod never changes a shared folder such as ~/.cache.
template<class Snapshot>
void StateDisk<Snapshot>::PrepareRoot() {
  const char* home = crucible::SwitchText("HOME");
  const auto verdict = CheckStateRoot(options_.root, home, ::geteuid(), ::getegid());
  if (!verdict.Accepted()) throw std::invalid_argument("the state directory is not accepted: " + verdict.message);
  const auto& root = verdict.path;
  if (options_.after_root_check) options_.after_root_check();
  MakePrivateDirectory(root);  // makes the missing parents too, one name at a time (state_private_dir.h)
  // Again after the mode change: a file that came before it (from another user, when the folder was open) stops the
  // start, as it does at the next start.
  // The root is the path of this second check (review M1). The walk above already refuses a link that another user made
  // after the first check (L-A), so a changed path here is a second guard only.
  const auto again = CheckStateRoot(root, home, ::geteuid(), ::getegid());
  if (!again.Accepted()) throw std::invalid_argument("the state directory is not accepted: " + again.message);
  if (again.path != root)
    throw std::invalid_argument("the state directory is not accepted: " + root.string() +
                                " changed while the engine made it (now " + again.path.string() + ").");
  options_.root = again.path;
}

// Directories of other identities (another epoch, checkpoint or setting) stay at start, within the limits of
// StateDiskOptions::keep_other_* and of the disk cap (state_siblings.h). The previous identity (the other folder with the
// newest last use) stays under the keep_other_* rules; the cap (TrimOthers) takes it too, last.
// A state of another identity can never be read by this process: Rebuild lists only dir_, and a state or block file
// must name options_.identity in its header and in its file name (Name, BlockName). So a removal changes no token.
// The start rules of keep_other_*: the age limit, then the byte limit of the others without the previous identity,
// oldest first. They cover the slot-state folders. The paged KV folders leave only for the cap.
template<class Snapshot>
size_t StateDisk<Snapshot>::PruneOtherIdentities() {
  auto others = siblings_->Scan(/*kv_pages=*/false);
  size_t removed = 0;
  const time_t now = ::time(nullptr);
  uint64_t kept_other = 0;  // bytes of the folders that the byte limit counts: all but the previous identity
  // others.back() is the previous identity: it stays. The age limit takes the others that were not used for long.
  for (size_t rank = 0; rank + 1 < others.size(); ++rank) {
    auto& other = others[rank];
    if (other.Empty()) continue;
    if (double(now) - double(other.used_ns) / 1e9 > options_.keep_other_days * 86400) {
      if (siblings_->Remove(other, "age")) removed += other.gone;
    } else {
      kept_other += other.bytes;
    }
  }
  // The byte limit takes the oldest of the rest first.
  for (size_t rank = 0; rank + 1 < others.size() && kept_other > options_.keep_other_bytes; ++rank) {
    auto& other = others[rank];
    if (other.cut || other.Empty()) continue;
    kept_other -= std::min(kept_other, other.bytes);
    if (siblings_->Remove(other, "others")) removed += other.gone;
  }
  return removed;
}

// The index comes from the file headers: every block header, then the
// index section of every state header. The references are the state files' lists: no count file can disagree.
// A state that lists a missing or other block, a block that no state lists, a damaged or foreign file and a
// temporary file leave.
template<class Snapshot>
typename StateDisk<Snapshot>::RebuildCounts StateDisk<Snapshot>::Rebuild() {
  RebuildCounts counts;
  std::vector<std::string> names;
  if (const int error = StateFolderNames(dir_fd_.Get(), names))
    throw std::system_error(error, std::generic_category(), "cannot read the state directory");
  std::vector<std::pair<std::pair<time_t, long>, std::string>> states, order;  // by modification time: seconds, ns
  // The headers of a tier are thousands of small reads, so threads open and check the files. This thread then applies the
  // results in the order of the names.
  const auto read_all = [this](size_t count, const auto& read) {
    const std::string failed = StateParallel(count, options_.io_threads, [&](size_t index, StateBounce&) -> std::string {
      read(index);
      return "";
    });
    if (!failed.empty()) throw std::runtime_error("cannot read the state directory: " + failed);
  };
  struct Other { std::string name; bool block = false; std::optional<BlockMeta> meta = {}; };
  std::vector<Other> others;  // block files, and temporary files that leave
  struct stat info{};
  for (const auto& name : names) {
    // Only a regular file of this user is a file of the tier. A link, a pipe or a folder at such a name stays: the tier did
    // not make it, and its target can be a file of the user.
    if (!StateTierFileName(StateFolderKind::Slots, name) ||
        ::fstatat(dir_fd_.Get(), name.c_str(), &info, AT_SYMLINK_NOFOLLOW) != 0 || !S_ISREG(info.st_mode) ||
        info.st_uid != ::geteuid())
      continue;
    if (name.ends_with(".state")) {
      states.push_back({{info.st_mtim.tv_sec, info.st_mtim.tv_nsec}, name});
      continue;
    }
    others.push_back({name, name.ends_with(".block")});
  }
  read_all(others.size(), [&](size_t index) {
    Other& other = others[index];
    if (!other.block) return;
    try {
      const StateFd fd = StateOpen(dir_fd_.Get(), other.name, O_RDONLY);
      if (!fd.Valid()) throw std::runtime_error("cannot open a block file");
      const auto header = OpenBlock(other.name, fd.Get());
      other.meta = BlockMeta{header.payload, header.FileBytes()};
    } catch (const std::exception&) {
      other.meta.reset();  // the file is broken
    }
  });
  for (const auto& other : others) {
    if (other.meta) {
      blocks_[other.name] = *other.meta;
      continue;
    }
    counts.broken += other.block;
    RemoveFile(other.name);
  }
  struct Parsed { StateMeta meta; std::vector<uint64_t> payloads; };  // payloads: the bytes of each listed block
  std::vector<std::optional<Parsed>> parsed(states.size());
  read_all(states.size(), [&](size_t index) {
    const std::string& name = states[index].second;
    try {
      const StateFd fd = StateOpen(dir_fd_.Get(), name, O_RDONLY);
      if (!fd.Valid()) throw std::runtime_error("cannot open a state file");
      const auto [bytes, size] = ReadFront(fd.Get(), true);
      auto header = ParseStateHeader(bytes.get(), size, false);
      if (header.identity != options_.identity || header.meta.file_bytes != FileSize(fd.Get()) ||
          HashName(header.meta.policy, header.meta.compact, header.meta.key) != name)
        throw std::runtime_error("foreign state file");
      Parsed result;
      auto blocks = BlockNames(header);
      result.meta = std::move(header.meta);
      result.meta.name = name;
      result.meta.blocks = std::move(blocks);
      for (const auto& block : header.blocks) {
        result.meta.digests.push_back(block.digest);
        result.payloads.push_back(block.bytes);
      }
      parsed[index] = std::move(result);
    } catch (const std::exception&) {
      parsed[index].reset();  // the file is broken
    }
  });
  for (size_t index = 0; index < states.size(); ++index) {
    const auto& state = states[index];
    const std::string& name = state.second;
    try {
      if (!parsed[index]) throw std::runtime_error("broken state file");
      StateMeta meta = std::move(parsed[index]->meta);
      for (size_t i = 0; i < meta.blocks.size(); ++i) {
        const auto found = blocks_.find(meta.blocks[i]);
        if (found == blocks_.end() || found->second.payload != parsed[index]->payloads[i])
          throw std::runtime_error("missing block");
      }
      for (const auto& block : meta.blocks) ++blocks_[block].refs;
      bytes_ += meta.file_bytes;
      Insert(std::move(meta));
      order.push_back(state);
    } catch (const std::exception&) {
      ++counts.broken;
      RemoveFile(name);
    }
  }
  for (auto it = blocks_.begin(); it != blocks_.end();) {
    if (it->second.refs) { bytes_ += it->second.file_bytes; ++it; continue; }
    ++counts.orphans;
    RemoveFile(it->first);
    it = blocks_.erase(it);
  }
  std::sort(order.begin(), order.end());
  for (const auto& [time, name] : order) index_[name].used = ++tick_;
  // The rung marks live in memory only: each branch tip marks its rungs again before the start evicts.
  if (options_.ladder)
    for (const auto& [name, meta] : index_)
      if (!meta.superseded) MarkRungs(meta, OlderOf(meta, false), false);
  MakeRoom(0, nullptr);
  return counts;
}

// One eviction of MakeRoom, for its log line.
struct StateEviction { size_t tokens = 0; uint64_t bytes = 0; bool superseded = false, rung = false; };
inline std::string StateEvictLine(const StateEviction& gone, bool ladder) {
  return "state_disk evict tokens=" + std::to_string(gone.tokens) + " bytes=" + std::to_string(gone.bytes) +
         " superseded=" + (gone.superseded ? "1" : "0") + (ladder ? std::string(" rung=") + (gone.rung ? "1" : "0") : "");
}
// While a caller on this thread points this at its list, MakeRoom adds its evictions there and prints nothing: the caller
// prints them after it gave the index lock back (AdmitWriteSpace). Null: MakeRoom prints each line itself (the start).
inline thread_local std::vector<StateEviction>* state_evictions = nullptr;

// Disk eviction: a state that a longer state of its own branch extends leaves first (it cannot be the best
// match any more, unless it is a shared frontier), a rung of the branch ladder next, then the least recently used. A state's blocks leave with it
// when no other state lists them and no read pins them. `incoming`: the state that needs the room (it counts as a
// longer state, and as one more state file). The superseded marks are kept up to date on each insert and removal
// (Insert, Remove), so a choice is one pass. Holds mutex_.
template<class Snapshot>
bool StateDisk<Snapshot>::MakeRoom(uint64_t need, const StateMeta* incoming) {
  const auto over = [&] {
    return StateBytesOver(options_.budget, bytes_, siblings_->Bytes(), need) ||
           index_.size() + (incoming ? 1 : 0) > options_.max_states;
  };
  // The states that `incoming` extends: this one and its chain.
  const StateMeta* below = incoming && over() ? BelowLocked(*incoming) : nullptr;
  while (over()) {
    // Class 0: superseded, not a rung; class 1: a superseded rung; class 2: all others (live and shared states).
    const StateMeta* victim = nullptr;
    int victim_class = 3;
    for (const auto& [name, meta] : index_) {
      if (incoming && name == incoming->name) continue;
      const bool superseded = !meta.shared && (meta.superseded || Links::OnChain(below, meta));
      const int victim_of = !superseded ? 2 : meta.rung ? 1 : 0;
      if (!victim || victim_of < victim_class || (victim_of == victim_class && meta.used < victim->used))
        victim = &meta, victim_class = victim_of;
    }
    if (!victim) return false;
    const StateEviction gone{victim->key.size(), victim->file_bytes, victim_class < 2, victim_class == 1};
    if (state_evictions) state_evictions->push_back(gone);  // before the removal: without memory the state stays
    else Log(StateEvictLine(gone, options_.ladder));
    if (victim == below) below = below->prefix.Get();
    Remove(victim->name);
    ++stats_.evicted;
  }
  return true;
}

// Holds mutex_. Takes a state out of the index (its file stays): its references go, and so do the superseded marks
// that only it gave.
template<class Snapshot>
void StateDisk<Snapshot>::Forget(typename std::map<std::string, StateMeta>::iterator found) {
  bytes_ -= found->second.file_bytes;
  const StateMeta* const below = found->second.prefix.Get();
  Links::UnlinkNode(EachLocked(), found->second);
  const StateMeta gone = std::move(found->second);
  lazy_names_.erase(found->first);  // the read counter only knows files that are in the index
  index_.erase(found);
  for (const auto& name : gone.blocks)
    if (const auto block = blocks_.find(name); block != blocks_.end()) {
      if (block->second.refs) --block->second.refs;
      DropIfUnused(name);
    }
  // Only the longest prefix can have no longer state now: it still extends the shorter ones.
  if (below && below->superseded) index_.find(below->name)->second.superseded = Links::Extended(EachLocked(), *below);
}

// Holds mutex_. A read found block `name` damaged: every state that lists it leaves (each read would fail), and the
// block gets the bad mark until its last pin goes, so no spill or read uses it.
template<class Snapshot>
void StateDisk<Snapshot>::MarkBad(const std::string& name) {
  const auto found = blocks_.find(name);
  if (found == blocks_.end()) return;
  found->second.bad = true;
  std::vector<std::string> states;
  for (const auto& [state, meta] : index_)
    if (std::find(meta.blocks.begin(), meta.blocks.end(), name) != meta.blocks.end()) states.push_back(state);
  for (const auto& state : states) Remove(state);
  DropIfUnused(name);
}

// Holds mutex_. Adds `meta`, whose name is not in the index, and updates the links and the superseded marks.
template<class Snapshot>
void StateDisk<Snapshot>::Insert(StateMeta meta) {
  meta.revision = ++revision_;
  const std::string name = meta.name;
  LinkLocked(index_.insert_or_assign(name, std::move(meta)).first->second);
}

// Holds mutex_. The older states of `meta`'s branch: the newest `keep_superseded` stay (a rewind
// restores them); the others cost only their state files, because their blocks belong to `meta` too. A shared
// state and a staged state (a read in progress or a ready copy) stay.
// With the ladder, the rungs of the branch stay too (MarkRungs).
template<class Snapshot>
size_t StateDisk<Snapshot>::Prune(const StateMeta& meta) {
  std::vector<StateMeta*> older = OlderOf(meta, true);
  const std::vector<bool> rung = MarkRungs(meta, older, true);
  if (older.size() <= options_.keep_superseded) return 0;
  std::vector<size_t> order(older.size());
  for (size_t i = 0; i < order.size(); ++i) order[i] = i;
  std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return older[a]->used > older[b]->used; });
  std::vector<std::string> names;
  for (size_t i = options_.keep_superseded; i < order.size(); ++i)
    if (!rung[order[i]]) names.push_back(older[order[i]]->name);
  for (const auto& name : names) Remove(name);
  stats_.pruned += names.size();
  return names.size();
}

// Holds mutex_. The older states of `tip`'s branch that a prune may remove: not shared and (with `skip_staged`) not
// staged. `tip` is in the index.
template<class Snapshot>
std::vector<StateMeta*> StateDisk<Snapshot>::OlderOf(const StateMeta& tip, bool skip_staged) {
  std::vector<StateMeta*> older;
  for (auto& [name, other] : index_)
    if (Links::Extends(tip, other) && !other.shared && !(skip_staged && staged_.contains(name)))
      older.push_back(&other);
  return older;
}

// The ladder bucket of an older state of `rows` tokens, `distance` rows below its branch tip: its width and index.
template<class Snapshot>
std::pair<size_t, size_t> StateDisk<Snapshot>::LadderBucket(size_t rows, size_t distance) const {
  const size_t width = distance < options_.ladder_near ? options_.ladder_near_band :
                       distance < options_.ladder_mid ? options_.ladder_mid_band : options_.ladder_far_band;
  return {width, rows / width};
}

// Holds mutex_. The rungs among `older` (the older states of `tip`'s branch): the longest state of each ladder
// bucket. Sets their marks and returns them; `clear` also clears the marks of the others (a prune). Without the
// ladder, no state is a rung.
template<class Snapshot>
std::vector<bool> StateDisk<Snapshot>::MarkRungs(const StateMeta& tip, const std::vector<StateMeta*>& older, bool clear) {
  std::vector<bool> rung(older.size(), false);
  if (!options_.ladder) return rung;
  std::map<std::pair<size_t, size_t>, size_t> longest;  // bucket -> entry of `older`
  for (size_t i = 0; i < older.size(); ++i) {
    const size_t rows = older[i]->key.size();
    const auto [at, fresh] = longest.try_emplace(LadderBucket(rows, tip.key.size() - rows), i);
    if (!fresh && rows > older[at->second]->key.size()) at->second = i;
  }
  for (const auto& [bucket, i] : longest) rung[i] = true;
  for (size_t i = 0; i < older.size(); ++i)
    if (rung[i] || clear) older[i]->rung = rung[i];
  return rung;
}

}  // namespace crucible
