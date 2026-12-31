// Immutable entries own their KV bytes, so edits cannot mutate an older branch.
#pragma once
#include "prefix_links.h"
#include <algorithm>
#include <cstddef>
#include <iterator>
#include <list>
#include <memory>
#include <span>
#include <vector>
#include <cstdint>
#include <functional>

namespace crucible {
// A span key must refer to immutable storage owned by the entry's snapshot, never the request.
template <class Snapshot, class Policy = int, class KeyStorage = std::vector<int>>
class PrefixCache {
 public:
  explicit PrefixCache(size_t budget) : budget_(budget) {}
  // A named functor, not a lambda, as the default template argument: GCC 13 fails the deduction for a lambda type.
  struct AcceptAny {
    constexpr bool operator()(const Snapshot&) const { return true; }
  };
  // Batch retention fields (BatchConversationCache). Serial serve leaves them at zero.
  struct Entry {
    KeyStorage ids;
    Policy policy;
    size_t bytes;
    std::shared_ptr<const Snapshot> snapshot;
    bool superseded = false;
    uint64_t confirmed = 0;  // when a client prompt last showed this state is its prefix; 0: speculative
    uint64_t used = 0;       // the last save or hit
    bool proven = false;     // a later request used this state or its branch (probation, BatchConversationCache)
    uint64_t active = 0;     // the session clock at the last save or hit that is not on probation
    double active_at = 0;    // the wall clock (seconds) at that save or hit
    PrefixLink<Entry> prefix{};  // the longest other entry of the policy that starts `ids` (prefix_links.h)
  };
  struct DeferredEviction {
    const Entry* entry = nullptr;
    int tier = -1;
  };
  template<class Accept = AcceptAny>
  std::shared_ptr<const Snapshot> Find(std::span<const int> ids, const Policy& policy,
                                       size_t max_length = SIZE_MAX, Accept accept = {}) {
    Entry* found = FindEntry(ids, policy, max_length, accept);
    return found ? found->snapshot : nullptr;
  }
  // As Find, but returns the hit entry (now the most recent) for the caller's retention fields.
  template<class Accept = AcceptAny>
  Entry* FindEntry(std::span<const int> ids, const Policy& policy, size_t max_length = SIZE_MAX, Accept accept = {}) {
    const Entry* const found = LongestAccepted(ids, policy, max_length, accept);
    if (!found) return nullptr;
    const auto best = std::find_if(entries_.begin(), entries_.end(), [&](const Entry& entry) { return &entry == found; });
    best->superseded = false;  // A hit shows the entry is still useful, for example on a fork that continues.
    entries_.splice(entries_.begin(), entries_, best);
    return &entries_.front();
  }
  // The length that FindEntry would return, without a change to the LRU order or the marks (0: none).
  template<class Accept = AcceptAny>
  size_t Longest(std::span<const int> ids, const Policy& policy, size_t max_length = SIZE_MAX, Accept accept = {}) const {
    const Entry* const best = LongestAccepted(ids, policy, max_length, accept);
    return best ? best->ids.size() : 0;
  }
  // The longest entry of at most `max_length` tokens that starts `ids`, or null. Its chain (Entry::prefix) holds the
  // other entries that start `ids`. The pointers are valid until the next Insert or eviction.
  const Entry* LongestPrefix(std::span<const int> ids, const Policy& policy, size_t max_length = SIZE_MAX) const {
    return Links::Longest(Each(entries_), ids, policy, max_length);
  }
  // Whether `entry` is `tip` or one of the entries that start it.
  static bool OnChain(const Entry* tip, const Entry& entry) { return Links::OnChain(tip, entry); }
  // Whether `prefix` is a shorter prefix of `longer` under one policy. Both are entries of this cache.
  static bool Extends(const Entry& longer, const Entry& prefix) { return Links::Extends(longer, prefix); }
  // The entry that the last successful Insert added.
  Entry& Newest() { return entries_.front(); }
  template<class Visit>
  void ForEach(Visit visit) { for (auto& entry : entries_) visit(entry); }
  // Read-only visit of every entry under `policy`, newest first: visit(ids, snapshot). A diagnostic never changes
  // what the cache keeps.
  template<class Visit>
  void ForEach(const Policy& policy, Visit visit) const {
    for (const auto& entry : entries_)
      if (entry.policy == policy) visit(std::span<const int>(entry.ids), *entry.snapshot);
  }
  // As above, with the entry's own retention fields (its marks and clocks): the cache diagnostics read them
  // only, and they never change the cache either.
  template<class Visit>
  void ForEachState(const Policy& policy, Visit visit) const {
    for (const auto& entry : entries_)
      if (entry.policy == policy) visit(entry);
  }
  // `reserve` false: the caller made the room already (BatchConversationCache::Admit). Its evicted entries that went to
  // the disk writer now count in Outside(), and a second reserve here would evict more entries for them.
  bool Insert(std::span<const int> ids, const Policy& policy, size_t bytes,
              std::shared_ptr<const Snapshot> snapshot, bool reserve = true,
              const DeferredEviction* deferred = nullptr) {
    if (ids.empty() || !snapshot || !bytes || bytes > budget_) return false;
    // Staged reads can occupy the entire budget. A failed reservation must preserve a matching entry.
    if (reserve && Outside() > budget_ - bytes) return false;
    std::list<Entry> incoming;
    incoming.push_front({KeyStorage(ids.begin(), ids.end()), policy, bytes, std::move(snapshot)});
    for (auto it = entries_.begin(); it != entries_.end(); ++it) {
      if (it->policy == policy && it->ids.size() == ids.size() && IsTokenPrefix(it->ids, ids)) {
        bytes_ -= it->bytes;
        Links::UnlinkNode(Each(entries_), *it);
        entries_.erase(it);
        break;
      }
    }
    if (reserve && !Reserve(bytes)) return false;
    if (deferred && deferred->tier >= 0) {
      for (auto it = entries_.begin(); it != entries_.end(); ++it) {
        if (&*it != deferred->entry) continue;
        Evict(it, deferred->tier);
        break;
      }
    }
    entries_.splice(entries_.begin(), incoming);
    Links::LinkNode(Each(entries_), entries_.front());
    bytes_ += bytes;
    return true;
  }
  // Marks the older frontiers that `ids` extends, so eviction removes them before any other entry.
  // Without session identity, a fork also marks its parent's frontier; a later hit clears that mark.
  template<class Accept>
  size_t Supersede(std::span<const int> ids, const Policy& policy, Accept accept) {
    size_t marked = 0;
    const Entry* const tip = ids.empty() ? nullptr : LongestPrefix(ids, policy, ids.size() - 1);
    for (auto& entry : entries_) {
      if (entry.superseded || !OnChain(tip, entry) || !accept(*entry.snapshot)) continue;
      entry.superseded = true;
      ++marked;
    }
    return marked;
  }
  // Room for `bytes` in the budget and in host memory (`available` measured now, keep `reserve` free). Evicted
  // entries return their host memory, so they count. When even an empty cache would leave the reserve short, it
  // evicts nothing (a refused save keeps the older states). A restore that still holds an evicted snapshot can
  // delay that memory for one request.
  bool ReserveHost(size_t bytes, uint64_t available, uint64_t reserve) {
    return ReserveHost(bytes, available, reserve, SupersededFirst);
  }
  // `tier` orders the victims: a lower tier leaves first, least recently used first within a tier. A negative tier
  // never leaves. When the evictable entries cannot make the room, nothing is evicted.
  template<class Tier>
  bool ReserveHost(size_t bytes, uint64_t available, uint64_t reserve, Tier tier) {
    return ReserveHost(bytes, bytes, available, reserve, tier, [](const Entry& entry) { return entry.bytes; });
  }
  // a save that shares host chunks with a held snapshot needs only `host_bytes` of new host memory, and an
  // eviction frees only `freed(entry)` of host memory (its chunks that no other snapshot uses). The budget still
  // counts every entry at its whole size. The fallback can stay until Insert only when it is the sole victim
  // and the host can hold both copies above the reserve.
  template<class Tier, class Freed>
  bool ReserveHost(size_t bytes, size_t host_bytes, uint64_t available, uint64_t reserve, Tier tier, Freed freed,
                   DeferredEviction* deferred = nullptr, bool check_budget = true) {
    if (!bytes || (check_budget && bytes > budget_)) return false;
    const uint64_t needed = reserve + host_bytes;
    const uint64_t short_by = needed > available ? needed - available : 0;
    const size_t held = bytes_ + Outside();
    const size_t over = check_budget && held + bytes > budget_ ? held + bytes - budget_ : 0;
    if (!over && !short_by) return true;
    std::vector<std::pair<int, typename std::list<Entry>::iterator>> order;
    for (auto it = entries_.end(); it != entries_.begin();) {
      --it;
      const int rank = tier(static_cast<const Entry&>(*it));
      if (rank >= 0) order.emplace_back(rank, it);
    }
    std::stable_sort(order.begin(), order.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    uint64_t room = 0, host_room = 0;
    size_t victims = 0;
    while ((room < over || host_room < short_by) && victims < order.size()) {
      const Entry& victim = *order[victims].second;
      const size_t released = freed(victim);
      room += victim.bytes;
      host_room += released;
      ++victims;
    }
    if (room < over || host_room < short_by) return false;
    // Keeping the fallback charged would reduce the spill allowance for any other victim.
    const bool keep_fallback = deferred && victims == 1 && !short_by;
    for (size_t i = 0; i < victims; ++i) {
      const auto [rank, victim] = order[i];
      if (keep_fallback && &*victim == deferred->entry) deferred->tier = rank;
      else Evict(victim, rank);
    }
    return true;
  }
  // Puts back an entry that Evict removed (BatchConversationCache: a read-ahead point that the disk refused), with
  // its fields, as the newest entry. Its bytes count again; Evictions() still counts its eviction.
  void Reinsert(Entry entry) {
    bytes_ += entry.bytes;
    entries_.push_front(std::move(entry));
    Links::LinkNode(Each(entries_), entries_.front());
  }
  // Call before allocating GPU snapshots to limit transient memory too.
  bool Reserve(size_t bytes) {
    if (!bytes || bytes > budget_) return false;
    return bytes_ + Outside() <= budget_ - bytes || ReserveHost(bytes, UINT64_MAX, 0);
  }
  // Bytes outside the entries that the budget also holds (the disk reads that wait for their turn):
  // a save makes room for them as for entries. Unset: none.
  void SetOutside(std::function<size_t()> outside) { outside_ = std::move(outside); }
  size_t Outside() const { return outside_ ? outside_() : 0; }
  size_t Budget() const { return budget_; }
  size_t Bytes() const { return bytes_; }
  size_t Entries() const { return entries_.size(); }
  size_t Evictions() const { return evictions_; }
  size_t SupersededEvictions() const { return superseded_evictions_; }
  // The hook may move the key and snapshot. Accounting and the prefix links stay in the list until unlink.
  void SetEvicted(std::function<void(Entry&, int tier)> evicted) { evicted_ = std::move(evicted); }
 private:
  struct LinkTraits {
    static std::span<const int> Key(const Entry& entry) { return entry.ids; }
    static const Policy& Group(const Entry& entry) { return entry.policy; }
    static bool SameGroup(const Entry& entry, const Policy& policy) { return entry.policy == policy; }
  };
  using Links = PrefixLinks<Entry, LinkTraits>;
  template<class List>
  static auto Each(List& entries) {
    return [&entries](auto visit) { for (auto& entry : entries) visit(entry); };
  }
  // The entries that start `ids` are one chain, so the first accepted one from its tip is the longest.
  template<class Accept>
  const Entry* LongestAccepted(std::span<const int> ids, const Policy& policy, size_t max_length, Accept& accept) const {
    const Entry* entry = LongestPrefix(ids, policy, max_length);
    while (entry && !accept(*entry->snapshot)) entry = entry->prefix.Get();
    return entry;
  }
  static int SupersededFirst(const Entry& entry) { return entry.superseded ? 0 : 1; }
  void Evict(typename std::list<Entry>::iterator victim, int tier) {
    if (evicted_) evicted_(*victim, tier);
    superseded_evictions_ += victim->superseded;
    bytes_ -= victim->bytes;
    Links::UnlinkNode(Each(entries_), *victim);
    entries_.erase(victim);
    ++evictions_;
  }
  size_t budget_, bytes_ = 0, evictions_ = 0, superseded_evictions_ = 0;
  std::list<Entry> entries_;
  std::function<void(Entry&, int)> evicted_;
  std::function<size_t()> outside_;
};
}  // namespace crucible
