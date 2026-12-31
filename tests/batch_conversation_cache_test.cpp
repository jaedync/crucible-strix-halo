#include "../engine/serve/batch_conversation_cache.h"
#include "../engine/runtime/sha256.h"
#include "../engine/runtime/spec_span.h"
#include <cstdio>
#include <cassert>
#include <cstring>
#include <map>
#include <numeric>
#include <random>
using namespace crucible;
struct Snapshot { std::vector<int> hist; ConversationResume resume; std::vector<unsigned char> bytes; };
struct Ledger : SnapshotMemoryLedger {
  size_t allocated = 0, released = 0;
  void Update(SnapshotMemoryAction action, size_t bytes) noexcept override {
    (action == SnapshotMemoryAction::Allocate ? allocated : released) += bytes;
  }
};
static std::vector<int> Tokens(int first, size_t count) {
  std::vector<int> ids(count); std::iota(ids.begin(), ids.end(), first); return ids;
}
static std::vector<int> Fork(const std::vector<int>& base, size_t keep, int first) {
  auto ids = Tokens(first, base.size());
  std::copy(base.begin(), base.begin() + keep, ids.begin());
  return ids;
}

// Three 64-byte entries fill the budget (unless `entries` says more), so each later capture evicts one entry.
// The rule tests below save states that no later request uses, so they run without probation (Probation() tests it).
struct Cache {
  BatchConversationCache<Snapshot> cache;
  ConversationPolicy policy;
  explicit Cache(size_t live = 8, size_t entries = 3, bool probation = false, double idle = BatchConversationCache<Snapshot>::kDefaultIdleSeconds)
      : cache(64 * entries, {}, live, kDefaultHostReserve, probation, idle) { policy.prefill_rows = 8; }
  bool Capture(const std::vector<int>& ids, size_t position, CacheRetention retention,
               uint64_t available = uint64_t(9) << 30) {
    return cache.Capture(ids, policy, {position, retention}, 64, available, [&] {
      auto s = std::make_shared<Snapshot>(); s->hist.assign(ids.begin(), ids.begin() + position);
      s->resume.length = position; s->resume.prompt_only = true; s->resume.prompt_boundary = ids.size() - 1;
      return std::shared_ptr<const Snapshot>(s);
    });
  }
  bool Tail(const std::vector<int>& ids, size_t length, bool trusted = false, bool guarded = false,
            bool resident = false, uint64_t available = uint64_t(9) << 30, size_t prompt = 0) {
    return cache.CaptureTail(std::span<const int>(ids.data(), length), policy, 64, available, [&] {
      auto s = std::make_shared<Snapshot>(); s->hist.assign(ids.begin(), ids.begin() + length);
      s->resume.length = length; return std::shared_ptr<const Snapshot>(s);
    }, trusted, guarded, resident, {}, {}, prompt);
  }
  size_t HitTail(const std::vector<int>& ids) {
    const auto entry = cache.FindTail(ids, policy);
    return entry ? entry->snapshot->hist.size() : 0;
  }
  size_t Hit(const std::vector<int>& ids) {
    const auto entry = cache.Find(ids, policy, ids.size() - 1, ids.size(), 8);
    return entry ? entry->snapshot->hist.size() : 0;
  }
};

static void PdBaseLeases() {
  const auto ids = Tokens(1, 40);
  constexpr auto session = CacheRetention::Session;
  // An exact-key replacement removes the old entry even when the budget has room.
  Cache roomy(1, 2);
  assert(roomy.Capture(ids, 8, session));
  auto base = roomy.cache.FindLongestPrefix(ids, roomy.policy, 8);
  assert(base && !roomy.Capture(ids, 8, session));
  base.reset();
  assert(roomy.Capture(ids, 8, session));

  // The receiver can acquire a deferred victim between admission and insertion.
  Cache full(1, 1);
  assert(full.Capture(ids, 8, session));
  assert(!full.cache.Capture(ids, full.policy, {16, session}, 64, kDefaultHostReserve + 64, [&] {
    base = full.cache.FindLongestPrefix(ids, full.policy, 8);
    auto s = std::make_shared<Snapshot>();
    s->hist.assign(ids.begin(), ids.begin() + 16);
    s->resume = BatchFrontierResume(16, 39);
    return s;
  }));
  assert(base && !full.cache.Evictions());
  base.reset();
  assert(full.Capture(ids, 16, session));
}

// Cache policy: superseded Session frontiers leave first, Shared ones never become superseded.
static void SupersededFirst() {
  const auto x = Tokens(1, 40), y = Tokens(101, 40);
  {
    Cache c;
    // A first turn whose own frontier equals its shared frontier keeps the Shared class.
    const auto first = BatchCacheFrontiers(12, 11, 8, 10);
    assert(first.size() == 1 && first[0].position == 8 && first[0].retention == CacheRetention::Shared);
    assert(c.Capture(x, 8, first[0].retention));
    assert(c.Capture(x, 16, CacheRetention::Session));
    assert(c.Capture(x, 24, CacheRetention::Session));  // supersedes 16, never the shared 8
    assert(c.Capture(y, 16, CacheRetention::Session));  // full: evicts 16, not the older shared 8
    assert(c.cache.Evictions() == 1 && c.cache.SupersededEvictions() == 1);
    assert(c.Hit(x) == 24 && c.Hit(Fork(x, 20, 300)) == 8 && c.Hit(y) == 16);
    assert(c.Capture(y, 24, CacheRetention::Session));  // evicts y's superseded 16
    assert(c.cache.SupersededEvictions() == 2 && c.Hit(Fork(x, 20, 300)) == 8);
  }
  {
    // Fork, then the original branch continues before memory runs low: its hit clears the mark.
    Cache c;
    const auto fork = Fork(x, 20, 200);
    assert(c.Capture(x, 8, CacheRetention::Shared) && c.Capture(x, 16, CacheRetention::Session));
    assert(c.Capture(fork, 24, CacheRetention::Session));  // marks x's 16
    assert(c.Hit(x) == 16);
    assert(c.Capture(y, 16, CacheRetention::Session));  // the older session point leaves, not the shared prefix
    assert(c.cache.SupersededEvictions() == 0 && c.Hit(x) == 8 && c.Hit(fork) == 24);
  }
  {
    // Fork, then memory runs low before the original branch returns: it falls back to the shared frontier.
    Cache c;
    const auto fork = Fork(x, 20, 200);
    assert(c.Capture(x, 8, CacheRetention::Shared) && c.Capture(x, 16, CacheRetention::Session));
    assert(c.Capture(fork, 24, CacheRetention::Session));
    assert(c.Capture(y, 16, CacheRetention::Session));
    assert(c.cache.SupersededEvictions() == 1 && c.Hit(x) == 8 && c.Hit(fork) == 24);
  }
}

// G15 tails, with the multi-session rules: a prompt frontier never
// marks a tail. A speculative tail marks nothing; a hit confirms it and marks what it extends. A trusted tail (a
// replayed turn without reasoning) marks what it extends at once, as all tails did before.
static void TailRules() {
  const auto x = Tokens(1, 40), y = Tokens(101, 40), z = Tokens(201, 40);
  {
    Cache c;
    assert(c.Tail(x, 21) && c.Capture(x, 24, CacheRetention::Session));  // the frontier extends the tail
    assert(c.Capture(y, 16, CacheRetention::Session) && c.Capture(z, 16, CacheRetention::Session));
    assert(c.cache.Evictions() == 1 && c.cache.SupersededEvictions() == 0);  // the unconfirmed tail left
    assert(!c.HitTail(x) && c.Hit(x) == 24);
  }
  {
    // train 12 marked x's 16 frontier at the tail save and evicted it here: x then had no resume point.
    Cache c;
    assert(c.Capture(x, 16, CacheRetention::Session) && c.Tail(x, 21));
    assert(c.Capture(y, 16, CacheRetention::Session) && c.Capture(z, 16, CacheRetention::Session));
    assert(c.cache.SupersededEvictions() == 0 && !c.HitTail(x));
    assert(c.Hit(x) == 16 && c.Hit(y) == 16 && c.Hit(z) == 16);
  }
  {
    Cache c;
    assert(c.Capture(x, 8, CacheRetention::Shared) && c.Capture(x, 16, CacheRetention::Session) && c.Tail(x, 21));
    assert(c.HitTail(x) == 21);  // the client repeated the tail: the 16 frontier is superseded, never the shared 8
    assert(c.Capture(y, 16, CacheRetention::Session));
    assert(c.cache.SupersededEvictions() == 1 && c.HitTail(x) == 21 && c.Hit(Fork(x, 12, 300)) == 8);
  }
  {
    Cache c;
    assert(c.Capture(x, 16, CacheRetention::Session) && c.Tail(x, 21, true));  // trusted: marks the 16 at once
    assert(c.Capture(y, 16, CacheRetention::Session) && c.Capture(z, 16, CacheRetention::Session));
    assert(c.cache.SupersededEvictions() == 1 && c.HitTail(x) == 21);
  }
  {
    // A guarded tail (reasoning) says so on a hit: a replay from it shows that the client keeps the reasoning.
    Cache c;
    assert(c.Tail(x, 21, false, true) && c.Tail(y, 21));
    assert(c.cache.FindTail(x, c.policy)->guarded && !c.cache.FindTail(y, c.policy)->guarded);
  }
}

// A speculative save never pushes out a live session's resume point; idle sessions and sessions above their fair
// share lose entries first.
static void SessionRules() {
  const auto x = Tokens(1, 40), y = Tokens(101, 40), z = Tokens(201, 40), w = Tokens(301, 40);
  {
    // train 12 saved this tail and evicted x's own resume point.
    Cache c;
    assert(c.Capture(x, 16, CacheRetention::Session) && c.Capture(y, 16, CacheRetention::Session) &&
           c.Capture(z, 16, CacheRetention::Session));
    assert(!c.Tail(x, 21) && c.cache.Status().last.refused == "protected" && c.cache.Evictions() == 0);
    assert(c.Tail(x, 21, true));  // trusted: x's own 16 is superseded, so it makes the room
    assert(c.HitTail(x) == 21 && c.Hit(y) == 16 && c.Hit(z) == 16);
  }
  {
    // One live session: z, the most recent, is live. x is recent but beyond the live count (it waits for a slot):
    // its resume point outlasts z's speculative tail (tests/slot_copy_soak_test.cpp).
    Cache c(1);
    assert(c.Capture(z, 16, CacheRetention::Session) && c.Tail(z, 21) && c.Capture(x, 16, CacheRetention::Session));
    assert(c.Hit(z) == 16);
    assert(c.Capture(w, 16, CacheRetention::Session));
    assert(c.Hit(x) == 16 && c.HitTail(z) == 0 && c.Hit(w) == 16);
  }
  {
    // A speculative tail never takes a waiting session's resume point; a confirmed save does, as the last choice.
    Cache c(1, 2);
    assert(c.Capture(z, 16, CacheRetention::Session) && c.Capture(x, 16, CacheRetention::Session) && c.Hit(z) == 16);
    assert(!c.Tail(z, 21) && c.cache.Status().last.refused == "protected");
    assert(c.Tail(z, 21, true));  // trusted: z's own 16 makes the room
    assert(c.Hit(x) == 16 && c.HitTail(z) == 21);
    assert(c.Capture(w, 16, CacheRetention::Session) && c.Hit(x) == 0 && c.HitTail(z) == 21);
  }
  {
    // Two live sessions and five entries: x holds three (above its share of 2.5), so x's tails leave first,
    // although y's tail is older.
    Cache c(2, 5);
    assert(c.Capture(y, 16, CacheRetention::Session) && c.Tail(y, 21));
    assert(c.Capture(x, 16, CacheRetention::Session) && c.Tail(x, 21) && c.Tail(x, 23));
    assert(c.Capture(w, 16, CacheRetention::Session));
    assert(c.HitTail(y) == 21 && c.HitTail(x) == 23 && c.Hit(x) == 16 && c.Hit(y) == 16);
  }
  {
    // A session with no save or hit for kIdleRounds * live rounds is idle, so its resume point can leave.
    Cache c(2);
    assert(c.Capture(x, 16, CacheRetention::Session) && c.Capture(y, 16, CacheRetention::Session) &&
           c.Capture(z, 16, CacheRetention::Session));
    for (uint64_t i = 0; i < BatchConversationCache<Snapshot>::kIdleRounds * 2; ++i) assert(c.Hit(y) == 16);
    assert(c.Hit(z) == 16 && c.Tail(y, 21) && c.Hit(x) == 0 && c.HitTail(y) == 21);
  }
}

// Session replay diagnostic: a prompt that leaves the newest tail saved after its restored entry
// names where, in numbers only. Only that tail is compared, and a prompt not longer than it (a retry) is apart.
static void MissedTail() {
  Cache c;
  const auto base = Tokens(1, 40), other = Tokens(101, 40);
  assert(c.Tail(base, 21) && c.Tail(base, 30) && c.Tail(other, 35));
  const auto restored = [&](const std::vector<int>& ids) { return c.cache.FindTail(ids, c.policy); };
  const auto edited = Fork(base, 25, 500);  // repeats the 21-token tail, leaves the 30-token tail at 25
  const auto hit = restored(edited);
  assert(hit && hit->snapshot->hist.size() == 21);
  const auto missed = c.cache.MissedTail(edited, c.policy, hit.get());
  assert(missed && missed->tail == 30 && missed->common == 25 && !missed->shorter);
  assert(SessionReplayDivergenceLine(edited.size(), 21, *missed) ==
         "session_replay diverged prompt=40 restored=21 tail=30 first_mismatch=25\n");
  // Reaching the newest tail, a cold prompt, or a tail of another branch is not a divergence.
  const auto newest = restored(base);
  assert(newest->snapshot->hist.size() == 30 && !c.cache.MissedTail(base, c.policy, newest.get()));
  assert(!c.cache.MissedTail(edited, c.policy, nullptr));
  const auto peer = restored(Fork(other, 36, 900));
  assert(peer->snapshot->hist.size() == 35 && !c.cache.MissedTail(Fork(other, 36, 900), c.policy, peer.get()));
  // A prompt that is not longer than the tail (an edit or a retry) gets its own line, so the diverged count means splits.
  const auto retry = Fork(std::vector<int>(base.begin(), base.begin() + 28), 26, 700);
  const auto shorter = c.cache.MissedTail(retry, c.policy, restored(retry).get());
  assert(shorter && shorter->tail == 30 && shorter->common == 26 && shorter->shorter);
  assert(SessionReplayDivergenceLine(retry.size(), 21, *shorter).starts_with("session_replay shorter prompt=28 "));
  // The newest of two tails saved after one entry is the one compared.
  Cache s;
  assert(s.Tail(base, 21) && s.Tail(base, 30) && s.Tail(Fork(base, 24, 300), 34));  // both follow the 21-token tail
  const auto both = Fork(base, 22, 600);
  const auto sibling = s.cache.MissedTail(both, s.policy, s.cache.FindTail(both, s.policy).get());
  assert(sibling && sibling->tail == 34 && sibling->common == 22);
}

// In-slot checkpoints compare with what the host would restore: Peek gives Find's length and changes nothing.
static void Peek() {
  Cache c;
  const auto base = Tokens(1, 40);
  assert(c.Capture(base, 16, CacheRetention::Session) && c.Tail(base, 21));
  const auto edited = Fork(base, 19, 500);
  assert(c.cache.PeekTail(base, c.policy) == 21 && c.cache.PeekTail(edited, c.policy) == 0);
  assert(c.cache.PeekFind(edited, c.policy, 39, 40, 8) == 16 && c.Hit(edited) == 16);
  const auto& view = c.cache;  // const: no LRU or mark change
  assert(view.PeekTail(std::vector<int>(base.begin(), base.begin() + 21), c.policy) == 0);  // one row must run
  assert(c.HitTail(base) == 21);
}

// Review findings 1 and 2, and host copies of a slot's state ("One copy").
static void ResidentRules() {
  const auto x = Tokens(1, 40), y = Tokens(101, 40), z = Tokens(201, 40), w = Tokens(301, 40);
  const auto S = CacheRetention::Session;
  {
    // A refused trusted tail or frontier keeps its session's resume point protected (finding 1, the 100K fourth
    // session): the marks of a refused save are undone.
    Cache c;
    assert(c.Capture(x, 16, S) && c.Capture(y, 16, S) && c.Capture(z, 16, S));
    assert(!c.Tail(x, 21, true, false, false, uint64_t(7) << 30) && c.cache.Status().last.refused == "host");
    assert(!c.cache.Capture(x, c.policy, {24, S}, 64, uint64_t(7) << 30, []() -> std::shared_ptr<const Snapshot> {
      throw std::logic_error("not reached");
    }));
    assert(!c.Capture(w, 16, S) && c.cache.Status().last.refused == "protected" && c.cache.Evictions() == 0);
    assert(c.Hit(x) == 16 && c.Hit(y) == 16 && c.Hit(z) == 16);
  }
  {
    // A slot resume with no host tail keeps its session live (finding 2): z, not the resumed x, is idle.
    Cache c(2);
    assert(c.Capture(x, 16, S) && c.Capture(y, 16, S) && c.Capture(z, 16, S));
    for (uint64_t i = 0; i < BatchConversationCache<Snapshot>::kIdleRounds * 2; ++i) assert(c.Hit(y) == 16);
    c.cache.Touch(Tokens(1, 30), c.policy);
    assert(c.Capture(w, 16, S));
    assert(c.Hit(z) == 0 && c.Hit(x) == 16);
  }
  {
    // A host copy of the tail that slot 0 holds leaves before states that exist only on the host, even when it is
    // a live resume point. A copy itself takes only free room or superseded entries.
    Cache c;
    assert(c.Capture(x, 16, S) && c.Capture(y, 16, S) && c.Tail(z, 21, true, false, true));
    c.cache.SetResident(0, std::span<const int>(z.data(), 21), 0, c.policy);
    assert(c.cache.CopyBytes() == 64 && c.cache.HoldsTail(std::span<const int>(z.data(), 21), c.policy, 0));
    assert(!c.cache.HoldsTail(std::span<const int>(z.data(), 21), c.policy, 1));
    assert(!c.Tail(w, 21, false, false, true) && c.cache.Status().last.refused == "resident");
    assert(c.Capture(w, 16, S) && !c.cache.HoldsTail(std::span<const int>(z.data(), 21), c.policy, 0));
    assert(c.Hit(x) == 16 && c.Hit(y) == 16 && c.Hit(w) == 16 && c.cache.CopyBytes() == 0);
  }
  {
    // When the slot moves on, the entry is the only copy again and keeps its protection.
    Cache c;
    assert(c.Capture(x, 16, S) && c.Capture(y, 16, S) && c.Tail(z, 21, true, false, true));
    c.cache.SetResident(0, std::span<const int>(z.data(), 21), 0, c.policy);
    c.cache.ClearResident(0);
    assert(!c.Capture(w, 16, S) && c.cache.Status().last.refused == "protected" && c.HitTail(z) == 21);
  }
}

// Cache keys: an entry is found by its key. `tokens` checks the snapshot's own history.
static void KeyedEntries() {
  Cache c;
  const auto tokens = Tokens(1, 21);
  auto key = tokens; key[3] = (1 << 30) + 7;  // an image token: same ID, another image
  assert(c.cache.CaptureTail(key, c.policy, 64, uint64_t(9) << 30, [&] {
    auto s = std::make_shared<Snapshot>(); s->hist = tokens; s->resume.length = tokens.size();
    return std::shared_ptr<const Snapshot>(s);
  }, false, false, false, tokens));
  auto prompt = Tokens(1, 30);
  assert(!c.cache.FindTail(prompt, c.policy));
  std::copy(key.begin(), key.end(), prompt.begin());
  assert(c.cache.FindTail(prompt, c.policy) && c.cache.HoldsTail(key, c.policy, 0) && !c.cache.HoldsTail(tokens, c.policy, 0));
  assert(c.cache.Capture(prompt, c.policy, {16, CacheRetention::Session}, 64, uint64_t(9) << 30, [&] {
    auto s = std::make_shared<Snapshot>(); s->hist = Tokens(1, 16); s->resume.length = 16;
    s->resume.prompt_only = true; s->resume.prompt_boundary = 29;
    return std::shared_ptr<const Snapshot>(s);
  }, Tokens(1, 30)));
  assert(c.Hit(prompt) == 16 && c.Hit(Tokens(1, 30)) == 0);
}

// Image rows key by pixels (engine/model/flashnext/multimodal.h CacheKey), but a snapshot keeps the real token IDs.
static void ImageKeys() {
  const auto ids = Tokens(1, 40);
  auto key = ids;
  for (size_t i = 4; i < 20; ++i) key[i] = -int(i) - 1;
  ConversationPolicy policy; policy.prefill_rows = 8;
  BatchConversationCache<Snapshot> cache(256);
  const auto saved = [&](size_t length, bool prompt) {
    auto s = std::make_shared<Snapshot>(); s->hist.assign(ids.begin(), ids.begin() + length);
    s->resume.length = length; s->resume.prompt_only = prompt; s->resume.prompt_boundary = 39;
    return std::shared_ptr<const Snapshot>(s);
  };
  assert(cache.Capture(key, policy, {16, CacheRetention::Session}, 64, size_t(9) << 30, [&] { return saved(16, true); },
                       ids));
  assert(cache.Find(key, policy, 39, 40, 8)->snapshot->hist.size() == 16);
  assert(!cache.Find(ids, policy, 39, 40, 8));  // the same pad IDs with other pixels never match
  assert(cache.CaptureTail(std::span<const int>(key.data(), 30), policy, 64, size_t(9) << 30,
                           [&] { return saved(30, false); }, false, false, false, std::span<const int>(ids.data(), 30)));
  assert(cache.FindTail(key, policy)->snapshot->hist.size() == 30);
  assert(!cache.FindTail(ids, policy));
}

// A header frontier (the grid point past the stable boundary, an earlier soak run) is speculative: only a next turn
// that repeats the header uses it. It supersedes nothing until a hit confirms it, so a retry of the same prompt and
// a next turn that drops the reasoning keep the own frontier (a review: budget 2, rows 8, prompt 25,
// boundary 22).
static void HeaderFrontier() {
  const auto prompt = Tokens(1, 25);
  const auto frontiers = BatchCacheFrontiers(25, 22, 8);
  assert(frontiers.size() == 2 && frontiers[0].position == 16 && frontiers[1].position == 24);
  assert(!frontiers[0].speculative && frontiers[1].speculative);
  const auto save = [&](Cache& c, const std::vector<int>& ids, size_t boundary, const CacheFrontier& frontier) {
    return c.cache.Capture(ids, c.policy, frontier, 64, uint64_t(9) << 30, [&] {
      auto s = std::make_shared<Snapshot>(); s->hist.assign(ids.begin(), ids.begin() + frontier.position);
      s->resume = BatchFrontierResume(frontier.position, boundary);
      return std::shared_ptr<const Snapshot>(s);
    });
  };
  const auto hit = [](Cache& c, const std::vector<int>& ids, size_t boundary) {
    const auto entry = c.cache.Find(ids, c.policy, boundary, ids.size(), 8);
    return entry ? entry->snapshot->hist.size() : 0;
  };
  auto next = Fork(Tokens(1, 40), 24, 300);  // repeats the header, differs at the reasoning marker
  const auto dropped = Fork(Tokens(1, 40), 20, 400);  // older turns rendered without reasoning
  const auto other = Tokens(101, 25);
  {
    Cache c(8, 2);
    assert(save(c, prompt, 22, frontiers[0]) && save(c, prompt, 22, frontiers[1]));
    assert(hit(c, prompt, 22) == 16);
    assert(save(c, other, 22, frontiers[0]));  // full: the unconfirmed header leaves, not the own frontier
    assert(hit(c, prompt, 22) == 16 && hit(c, dropped, 38) == 16);
  }
  {
    Cache c(8, 2);
    assert(save(c, prompt, 22, frontiers[0]) && save(c, prompt, 22, frontiers[1]));
    assert(hit(c, next, 38) == 24);  // the hit confirms the header and supersedes the own frontier
    assert(save(c, other, 22, frontiers[0]) && c.cache.SupersededEvictions() == 1);
    assert(hit(c, next, 38) == 24 && hit(c, prompt, 22) == 0);
  }
  {
    // No hit between the saves: a hit would clear a wrong mark on the own frontier (conversation_cache.h).
    Cache c(8, 2);
    assert(save(c, prompt, 22, frontiers[0]) && save(c, prompt, 22, frontiers[1]));
    assert(save(c, other, 22, frontiers[0]));
    assert(hit(c, prompt, 22) == 16);
  }
  {
    // One live session: A waits for a slot. B's header, speculative, never takes A's resume point.
    Cache c(1, 2);
    assert(save(c, prompt, 22, frontiers[0]) && save(c, other, 22, frontiers[0]));
    assert(!save(c, other, 22, frontiers[1]));
    assert(hit(c, prompt, 22) == 16 && hit(c, other, 22) == 16);
  }
}

// The host reserve is the server's --host-reserve-mib (default 8 GiB): a save keeps that much MemAvailable free.
static void HostReserve() {
  const auto x = Tokens(1, 40);
  const auto snapshot = [&] {
    auto s = std::make_shared<Snapshot>(); s->hist.assign(x.begin(), x.begin() + 16);
    s->resume.length = 16; s->resume.prompt_only = true; s->resume.prompt_boundary = x.size() - 1;
    return std::shared_ptr<const Snapshot>(s);
  };
  ConversationPolicy policy;
  policy.prefill_rows = 8;
  const uint64_t available = uint64_t(6) << 30;
  BatchConversationCache<Snapshot> standard(192, {}, 8);
  assert(standard.HostReserve() == kDefaultHostReserve && kDefaultHostReserve == uint64_t(8) << 30);
  assert(!standard.Capture(x, policy, {16, CacheRetention::Session}, 64, available, snapshot));
  assert(standard.Status().last.refused == "host");
  BatchConversationCache<Snapshot> lower(192, {}, 8, uint64_t(4) << 30);
  assert(lower.HostReserve() == uint64_t(4) << 30);
  assert(lower.Capture(x, policy, {16, CacheRetention::Session}, 64, available, snapshot) && lower.Bytes() == 64);
}

// The disk tier (state_disk.h): an evicted state of classes kStale to kWaiting goes to the spill
// hook with its key and entry. A superseded entry and a copy of a slot's state stay off the disk.
// the disk writer holds a spilled victim until its write ends, so a victim does not free host memory for the
// save that evicts it. The hook gets the room that the save leaves above the host reserve (available + victims -
// new bytes - reserve), less the victims that it already holds, and says whether it holds this one.
static void SpillRoom() {
  const auto x = Tokens(1, 40), y = Tokens(101, 40), z = Tokens(201, 40), w = Tokens(301, 40), v = Tokens(401, 40);
  using Entry = BatchConversationCache<Snapshot>::Entry;
  constexpr uint64_t reserve = 1000;
  std::vector<uint64_t> rooms;
  std::vector<int> tiers;
  const auto hook = [&](std::span<const int>, const ConversationPolicy&, const std::shared_ptr<const Entry>& entry,
                        int tier, uint64_t room) {
    rooms.push_back(room), tiers.push_back(tier);
    return entry->memory->bytes <= room;
  };
  const auto save = [](BatchConversationCache<Snapshot>& cache, const std::vector<int>& ids, size_t bytes,
                       uint64_t available) {
    ConversationPolicy policy;
    policy.prefill_rows = 8;
    return cache.Capture(ids, policy, {16, CacheRetention::Session}, bytes, available, [&] {
      auto s = std::make_shared<Snapshot>(); s->hist.assign(ids.begin(), ids.begin() + 16);
      s->resume.length = 16; s->resume.prompt_only = true; s->resume.prompt_boundary = ids.size() - 1;
      return std::shared_ptr<const Snapshot>(s);
    });
  };
  {
    // One live session: the older resume points wait (kWaiting) and leave to disk, the least recently used first.
    BatchConversationCache<Snapshot> cache(64 * 3, {}, 1, reserve, false);
    cache.SetSpill(hook);
    assert(save(cache, x, 64, 1 << 20) && save(cache, y, 64, 1 << 20) && save(cache, z, 64, 1 << 20) && rooms.empty());
    // The budget evicts x. The save leaves 74 bytes above the reserve with x held: x's write fits.
    assert(save(cache, w, 64, reserve + 74) && rooms == std::vector<uint64_t>{74} && tiers == std::vector<int>{9});
    // The host is 30 bytes short: y's 64 bytes make the room, and only 34 stay above the reserve. y is not held.
    rooms.clear();
    assert(save(cache, v, 64, reserve + 34) && rooms == std::vector<uint64_t>{34} && cache.Bytes() == 64 * 3);
  }
  {
    // Two victims: the first held write lowers the room of the second.
    rooms.clear();
    BatchConversationCache<Snapshot> cache(64 * 3, {}, 1, reserve, false);
    cache.SetSpill(hook);
    assert(save(cache, x, 64, 1 << 20) && save(cache, y, 64, 1 << 20) && save(cache, z, 64, 1 << 20));
    assert(save(cache, w, 128, reserve + 200) && rooms == (std::vector<uint64_t>{200, 136}));
    // A host that is short by the victim's whole size: the room is 0, so nothing is held.
    rooms.clear();
    BatchConversationCache<Snapshot> tight(64 * 3, {}, 1, reserve, false);
    tight.SetSpill(hook);
    assert(save(tight, x, 64, 1 << 20) && save(tight, y, 64, 1 << 20) && save(tight, z, 64, 1 << 20));
    assert(save(tight, w, 64, reserve) && rooms == std::vector<uint64_t>{0});
  }
}

// one floor for every host allocation, and the writer's queue in the pinned budget. The floor lifts the
// host reserve; the queue is Outside() (the saves evict for it); a save's victims go to the writer only while the
// cache, the queue and the new bytes stay within the budget and the spill slack; a read's victims have no such
// limit (the read waits until the writer frees them, ReadRoom).
static void QueueInTheBudget() {
  const auto x = Tokens(1, 40), y = Tokens(101, 40), z = Tokens(201, 40), w = Tokens(301, 40), v = Tokens(401, 40);
  using Entry = BatchConversationCache<Snapshot>::Entry;
  constexpr uint64_t reserve = 1000;
  const auto save = [](BatchConversationCache<Snapshot>& cache, const std::vector<int>& ids, size_t bytes,
                       uint64_t available) {
    ConversationPolicy policy;
    policy.prefill_rows = 8;
    return cache.Capture(ids, policy, {16, CacheRetention::Session}, bytes, available, [&] {
      auto s = std::make_shared<Snapshot>(); s->hist.assign(ids.begin(), ids.begin() + 16);
      s->resume.length = 16; s->resume.prompt_only = true; s->resume.prompt_boundary = ids.size() - 1;
      return std::shared_ptr<const Snapshot>(s);
    });
  };
  {
    // The floor wins over the lower host reserve, for the save, and the reserve wins over a lower floor.
    BatchConversationCache<Snapshot> cache(192, {}, 8, reserve);
    cache.SetHostFloor(5000);
    assert(cache.HostReserve() == 5000);
    assert(!save(cache, x, 64, 5000 + 63) && cache.Status().last.refused == "host");
    assert(save(cache, x, 64, 5000 + 64) && cache.Bytes() == 64);
    cache.SetHostFloor(500);
    assert(cache.HostReserve() == reserve);
  }
  {
    // Review finding 1: a direct spill is bounded by MemAvailable above the floor and the margin, not by the budget. A
    // full cache leaves at most the spill slack, and a slot tail is larger than that.
    BatchConversationCache<Snapshot> cache(64 * 3, {}, 4, reserve);
    cache.SetHostFloor(5000);
    cache.SetSpillSlack(64);
    assert(cache.DirectRoom(5000 + 100) == 100);  // no margin set
    cache.SetDirectMargin(40);
    assert(cache.DirectRoom(5000 + 100) == 60 && cache.DirectRoom(5040) == 0 && cache.DirectRoom(0) == 0);
    assert(save(cache, x, 64, 1 << 20) && save(cache, y, 64, 1 << 20) && save(cache, z, 64, 1 << 20));
    assert(cache.SpillBudgetRoom() == 64 && cache.DirectRoom(5000 + 40 + 1000) == 1000);  // 1000 > the 64 slack
  }
  uint64_t queued = 0;
  std::vector<uint64_t> rooms;
  const auto hook = [&](std::span<const int>, const ConversationPolicy&, const std::shared_ptr<const Entry>& entry,
                        int, uint64_t room) {
    rooms.push_back(room);
    const bool taken = entry->memory->bytes <= room;
    if (taken) queued += entry->memory->bytes;
    return taken;
  };
  {
    // Three entries fill the budget. The save of w evicts x: cache 128 + w 64 + queue 0 leaves 64 of the 64 slack,
    // so x goes to the writer. The save of v finds the queue in Outside(): it evicts y and z; the slack holds y only.
    BatchConversationCache<Snapshot> cache(64 * 3, {}, 1, reserve, false);
    cache.SetSpill(hook);
    cache.SetSpillSlack(64);
    cache.SetOutside([&] { return size_t(queued); });
    assert(cache.SpillBudgetRoom() == 64 * 4);
    assert(save(cache, x, 64, 1 << 20) && save(cache, y, 64, 1 << 20) && save(cache, z, 64, 1 << 20) && rooms.empty());
    assert(cache.SpillBudgetRoom() == 64);
    assert(save(cache, w, 64, 1 << 20) && rooms == std::vector<uint64_t>{64} && queued == 64 && cache.Bytes() == 192);
    rooms.clear();
    assert(save(cache, v, 64, 1 << 20) && rooms == (std::vector<uint64_t>{64, 0}) && queued == 128 && cache.Bytes() == 128);
    assert(cache.Bytes() + queued == 64 * 3 + 64);  // never over the budget and the slack
  }
  {
    // Review finding 2: the first `slack` bytes of the queue are the slack's own, so a save does not evict host entries
    // for them. Slack of two states: w evicts x to the writer, v evicts y only (z stays, it needed no room), and the
    // total never passes the budget and the slack. u then finds the slack used up: it evicts z, which has no room.
    rooms.clear(), queued = 0;
    BatchConversationCache<Snapshot> cache(64 * 3, {}, 1, reserve, false);
    cache.SetSpill(hook);
    cache.SetSpillSlack(128);
    cache.SetQueued([&] { return size_t(queued); });
    const std::vector<int> u = Tokens(500, 40);
    assert(save(cache, x, 64, 1 << 20) && save(cache, y, 64, 1 << 20) && save(cache, z, 64, 1 << 20) && rooms.empty());
    assert(save(cache, w, 64, 1 << 20) && rooms == std::vector<uint64_t>{128} && queued == 64 && cache.Bytes() == 192);
    rooms.clear();
    assert(save(cache, v, 64, 1 << 20) && rooms == std::vector<uint64_t>{64} && queued == 128 && cache.Bytes() == 192);
    assert(cache.Bytes() + queued == 64 * 3 + 128);
    rooms.clear();
    assert(save(cache, u, 64, 1 << 20) && rooms == std::vector<uint64_t>{0} && queued == 128 && cache.Bytes() == 192);
    assert(cache.Bytes() + queued == 64 * 3 + 128);  // never over the budget and the slack
    // Without a slack the whole queue counts, as SetOutside did.
    BatchConversationCache<Snapshot> plain(64 * 3, {}, 1, reserve, false);
    queued = 64;
    plain.SetQueued([&] { return size_t(queued); });
    assert(save(plain, x, 64, 1 << 20) && save(plain, y, 64, 1 << 20) && plain.Evictions() == 0 && save(plain, z, 64, 1 << 20));
    assert(plain.Bytes() == 128 && plain.Evictions() == 1);  // the queue's 64 bytes made the save evict x
  }
  {
    // A read's victims have no budget limit (the read waits for the writer): the room is the host's. A save's is 0.
    rooms.clear(), queued = 0;
    BatchConversationCache<Snapshot> cache(64 * 3, {}, 1, reserve, false);
    cache.SetSpill(hook);
    cache.SetSpillSlack(0);
    cache.SetOutside([&] { return size_t(queued); });
    assert(save(cache, x, 64, 1 << 20) && save(cache, y, 64, 1 << 20) && save(cache, z, 64, 1 << 20));
    // Start plan B3: the read's own 64 bytes do not cut the room either; the victim's 64 freed bytes are in it.
    assert(cache.MakeRoom(64, 1 << 20) && rooms == std::vector<uint64_t>{(1 << 20) + 64 - reserve});
    rooms.clear();
    assert(save(cache, w, 64, 1 << 20) && rooms == std::vector<uint64_t>{0});
  }
  {
    // No slack set: the hook gets the host room only, as before the card.
    rooms.clear(), queued = 0;
    BatchConversationCache<Snapshot> cache(64 * 3, {}, 1, reserve, false);
    cache.SetSpill(hook);
    assert(cache.SpillBudgetRoom() == UINT64_MAX);
    assert(save(cache, x, 64, 1 << 20) && save(cache, y, 64, 1 << 20) && save(cache, z, 64, 1 << 20));
    assert(save(cache, w, 64, reserve + 74) && rooms == std::vector<uint64_t>{74});
  }
}

static void SpillHook() {
  const auto x = Tokens(1, 40), y = Tokens(101, 40), z = Tokens(201, 40), w = Tokens(301, 40);
  const auto S = CacheRetention::Session;
  using Entry = BatchConversationCache<Snapshot>::Entry;
  struct Spilled { std::vector<int> key; int tier; size_t hist; };
  std::vector<Spilled> spilled;
  const auto hook = [&](std::span<const int> key, const ConversationPolicy& policy, const std::shared_ptr<const Entry>& entry,
                        int tier, uint64_t) {
    assert(policy.prefill_rows == 8 && entry && entry->snapshot);
    spilled.push_back({std::vector<int>(key.begin(), key.end()), tier, entry->snapshot->hist.size()});
    return true;
  };
  {
    Cache c;
    c.cache.SetSpill(hook);
    assert(c.Capture(x, 8, CacheRetention::Shared) && c.Capture(x, 16, S) && c.Capture(x, 24, S));
    assert(c.Capture(y, 16, S) && c.cache.SupersededEvictions() == 1 && spilled.empty());
  }
  {
    Cache c(2);
    c.cache.SetSpill(hook);
    assert(c.Capture(x, 16, S) && c.Hit(x) == 16 && c.Capture(y, 16, S) && c.Capture(z, 16, S));
    for (uint64_t i = 0; i < BatchConversationCache<Snapshot>::kIdleRounds * 2; ++i) assert(c.Hit(y) == 16);
    assert(c.Hit(z) == 16 && c.Tail(y, 21) && c.Hit(x) == 0);
    assert(spilled.size() == 1 && spilled[0].key == std::vector<int>(x.begin(), x.begin() + 16) &&
           spilled[0].tier == 5 && spilled[0].hist == 16);  // kIdle
  }
  spilled.clear();
  {
    Cache c;
    c.cache.SetSpill(hook);
    assert(c.Capture(x, 16, S) && c.Capture(y, 16, S) && c.Tail(z, 21, true, false, true));
    c.cache.SetResident(0, std::span<const int>(z.data(), 21), 0, c.policy);
    assert(c.Capture(w, 16, S) && spilled.empty());
    // A stopping engine writes what the host holds: every entry with its key and its superseded mark.
    // The most recently used first: x after its hit.
    assert(c.Hit(x) == 16);
    c.cache.Touch(std::span<const int>(y.data(), 20), c.policy);  // a slot resume: used moves, the list order stays
    std::vector<int> firsts;
    c.cache.ForEachEntry([&](std::span<const int> key, const ConversationPolicy&, const std::shared_ptr<const Entry>& entry,
                             bool superseded) {
      assert(entry && entry->snapshot->hist.size() == key.size() && !superseded);
      firsts.push_back(key.front());
    });
    assert((firsts == std::vector<int>{y.front(), x.front(), w.front()}));  // z, a copy of a slot state, left
  }
}

// Probation (design decision, Oct 8): a new entry is on probation until a later request uses it (a hit, a slot resume, or a
// trusted tail of its branch). Probation entries leave first and never become a protected resume point, so one-time
// requests (Pi compaction summaries: one long prompt that never continues) cannot push out live sessions.
static void Probation() {
  const auto x = Tokens(1, 40), y = Tokens(101, 40), z = Tokens(201, 40);
  const auto S = CacheRetention::Session;
  {
    Cache c(2, 4, true);
    assert(c.Capture(x, 16, S) && c.Hit(x) == 16 && c.Capture(y, 16, S) && c.Hit(y) == 16);
    // Twenty one-time requests while x and y wait (the user reads): each saves two frontiers and a speculative tail.
    // Without probation x and y count as idle after 32 saves and leave before the newest one-time states.
    for (int k = 0; k < 20; ++k) {
      const auto once = Tokens(1000 + 100 * k, 40);
      c.Capture(once, 16, S);
      c.Capture(once, 24, S);
      c.Tail(once, 30);
    }
    assert(c.Hit(x) == 16 && c.Hit(y) == 16);
  }
  {
    // A new session's first state is on probation, then a hit makes it a resume point like any other.
    Cache c(1, 2, true);
    assert(c.Capture(x, 16, S) && c.Hit(x) == 16);
    assert(c.Capture(z, 16, S));  // on probation: x stays the live session
    assert(c.Capture(y, 16, S) && c.Hit(x) == 16 && c.Hit(z) == 0);  // z left first
    assert(c.Hit(y) == 16);       // y is proven now, and the most recent session
    assert(c.Capture(z, 16, S) && c.Hit(y) == 16 && c.Hit(x) == 0);
  }
  {
    // A trusted tail (its request resumed from its branch's tail) and a frontier that extends a proven state are
    // proven at once.
    Cache c(2, 4, true);
    assert(c.Capture(x, 16, S) && c.Hit(x) == 16 && c.Capture(x, 24, S));
    assert(c.Tail(y, 21, true));
    assert(c.cache.Proven(std::span<const int>(x.data(), 24), c.policy) &&
           c.cache.Proven(std::span<const int>(y.data(), 21), c.policy));
    assert(c.Capture(z, 16, S) && !c.cache.Proven(std::span<const int>(z.data(), 16), c.policy));
    c.cache.Touch(Tokens(201, 30), c.policy);  // a slot resume of z's session
    assert(c.cache.Proven(std::span<const int>(z.data(), 16), c.policy));
  }
  {
    // in a full cache, the next frontier of a proven session supersedes that session's state and evicts it
    // first. The frontier still extends a proven state, so it stays proven: one-time requests cannot push it out
    // while its session decodes a long answer (t17 S5-long lost two resume points of 123K and 164K tokens).
    Cache c(2, 3, true);
    assert(c.Capture(x, 16, S) && c.Hit(x) == 16 && c.Capture(y, 16, S) && c.Hit(y) == 16);
    assert(c.Capture(z, 16, S));  // on probation; the cache is full
    assert(c.Capture(x, 24, S) && c.cache.SupersededEvictions() == 1);
    assert(c.cache.Proven(std::span<const int>(x.data(), 24), c.policy));
    for (int k = 0; k < 4; ++k) c.Capture(Tokens(1000 + 100 * k, 40), 16, S);
    assert(c.Hit(x) == 24 && c.Hit(y) == 16);
  }
}

// with probation, an abandoned proven session stayed protected for ever while two new
// sessions on probation evicted each other (0 hits of 400). A proven state that no request used for longer than
// the configured idle time (30 minutes here) is idle, so it can leave (to disk with the tier on).
static void StaleSession() {
  const auto x = Tokens(1, 40), a = Tokens(1000, 40), b = Tokens(2000, 40);
  const auto S = CacheRetention::Session;
  double now = 0;
  Cache untimed(1, 2, true);
  untimed.cache.SetClock([&] { return now; });
  assert(untimed.Capture(x, 16, S) && untimed.Hit(x) == 16);
  now += 86400;
  assert(untimed.Capture(a, 16, S) && untimed.Capture(b, 16, S));
  assert(untimed.Hit(x) == 16);
  now = 0;
  Cache c(1, 2, true, 1800);
  c.cache.SetClock([&] { return now; });
  assert(c.Capture(x, 16, S) && c.Hit(x) == 16);
  int early = 0, hits = 0;
  for (int round = 0; round < 200; ++round) {
    now += 60;  // one minute a round
    int got = c.Hit(a) == 16;  // each new session's turn: a lookup, then its save (the probe's order)
    c.Capture(a, 16, S);
    got += c.Hit(b) == 16;
    c.Capture(b, 16, S);
    (round < 25 ? early : hits) += got;
  }
  // Within 30 minutes the abandoned session keeps its state. Then it leaves, and the new sessions hit as often as
  // without probation (the probe: 199 of 400 in 200 rounds, one a round; here 170 rounds after the first 30).
  assert(early == 0);
  assert(hits >= 165);
  assert(c.Hit(x) == 0);
  // A session that a request uses within the idle time stays.
  now = 0;
  Cache d(1, 2, true, 1800);
  d.cache.SetClock([&] { return now; });
  assert(d.Capture(x, 16, S) && d.Hit(x) == 16);
  for (int round = 0; round < 100; ++round) {
    now += 60;
    if (round % 20 == 0) assert(d.Hit(x) == 16);
    d.Capture(a, 16, S);
    d.Capture(b, 16, S);
  }
  assert(d.Hit(x) == 16);
}

// a session that runs only from its slot (slot resumes call Touch) for 40 minutes,
// with no new host save or hit. Its host head x30 (a confirmed tail) must stay fresh: Touch's longest prefix is the
// slot's copy x35, which is never a head. Without the fix x30 went stale and left before one-time requests.
static void SlotOnlySession() {
  const auto x = Tokens(1, 40);
  const auto S = CacheRetention::Session;
  double now = 0;
  Cache c(2, 4, true);
  c.cache.SetClock([&] { return now; });
  assert(c.Capture(x, 16, S) && c.Hit(x) == 16);
  assert(c.Tail(x, 30, true) && c.HitTail(Tokens(1, 33)) == 30);
  assert(c.Tail(x, 35, false, false, true));
  c.cache.SetResident(0, std::span<const int>(x.data(), 35), 0, c.policy);
  for (int minute = 5; minute <= 40; minute += 5) {
    now += 300;
    c.cache.Touch(std::span<const int>(x.data(), 38), c.policy);
  }
  for (int k = 1; k <= 4; ++k) c.Capture(Tokens(1000 * k, 40), 16, S);  // one-time requests (probation)
  assert(c.HitTail(Tokens(1, 33)) == 30);
}

// a save that shares host chunks with its base needs only its new bytes of host memory. (The chunks that the
// save keeps and the real freed bytes of victims: tests/tail_incr_test.cpp SpillRoomWithSharedChunks.)
static void SharedSaveRoom() {
  const auto ids = Tokens(1, 40);
  ConversationPolicy policy;
  policy.prefill_rows = 8;
  const uint64_t reserve = uint64_t(8) << 30;
  const auto make = [&](size_t length) {
    auto s = std::make_shared<Snapshot>(); s->hist.assign(ids.begin(), ids.begin() + long(length));
    s->resume.length = length; return std::shared_ptr<const Snapshot>(s);
  };
  const auto run = [&](uint64_t available, size_t host_bytes) {
    BatchConversationCache<Snapshot> cache(1000, {}, 8, reserve, false);
    assert(cache.CaptureTail(std::span<const int>(ids.data(), 30), policy, 200, reserve + 300, [&] { return make(30); }, true));
    const bool saved = cache.CaptureTail(std::span<const int>(ids.data(), 35), policy, 200, available,
                                         [&] { return make(35); }, true, false, false, {}, SharedSave{host_bytes, {}});
    return std::pair{saved, cache.Bytes()};
  };
  // 40 new bytes fit in 50 free bytes: the older tail stays, although the whole save (200) does not fit.
  assert(run(reserve + 50, 40) == std::pair(true, size_t(400)));
  assert(run(reserve + 50, 0) == std::pair(true, size_t(200)));
  // 30 short: the older tail leaves.
  assert(run(reserve + 10, 40) == std::pair(true, size_t(200)));
}

// a slot keeps a session frontier. The older Session frontiers that it extends
// are superseded with no bytes; the host copy later keeps its proven flag; and the live sessions without a slot
// are protected only as far as the budget holds them, so a handover copy can still evict the oldest one.
static void SlotFrontiers() {
  const auto S = CacheRetention::Session;
  const auto x = Tokens(1, 40), y = Tokens(101, 40);
  ConversationPolicy policy;
  policy.prefill_rows = 8;
  {
    Cache c;
    assert(c.Capture(x, 8, S) && c.Hit(x) == 8 && c.cache.ProvenBelow(std::span<const int>(x.data(), 16), c.policy));
    assert(!c.cache.ProvenBelow(std::span<const int>(y.data(), 16), c.policy));
    // Three live heads fill the budget. A speculative point marks nothing (a fourth state finds no room); a confirmed
    // one supersedes frontier 8, which leaves first.
    assert(c.Capture(y, 8, S) && c.Capture(Tokens(201, 40), 8, S));
    c.cache.KeepInSlot(std::span<const int>(x.data(), 16), c.policy, true);
    assert(!c.Capture(Tokens(301, 40), 8, S) && c.cache.SupersededEvictions() == 0);
    c.cache.KeepInSlot(std::span<const int>(x.data(), 16), c.policy, false);
    assert(c.Capture(Tokens(301, 40), 8, S) && c.cache.SupersededEvictions() == 1 && c.Hit(x) == 0);
  }
  // The host copy of a slot frontier keeps the proven flag that the slot recorded (the entry that it extended can
  // be gone); with probation on it is then no one-time state.
  {
    Cache c(8, 3, true);
    const auto make = [&](size_t length) {
      auto s = std::make_shared<Snapshot>(); s->hist.assign(x.begin(), x.begin() + long(length));
      s->resume.length = length; s->resume.prompt_only = true; s->resume.prompt_boundary = 39;
      return std::shared_ptr<const Snapshot>(s);
    };
    assert(c.cache.Capture(x, c.policy, {16, S}, 64, size_t(9) << 30, [&] { return make(16); }, {}, {}, true));
    assert(c.cache.Proven(std::span<const int>(x.data(), 16), c.policy));
    assert(c.cache.Capture(y, c.policy, {16, S}, 64, size_t(9) << 30, [&] {
      auto s = std::make_shared<Snapshot>(*make(16)); s->hist.assign(y.begin(), y.begin() + 16);
      return std::shared_ptr<const Snapshot>(s); }));
    assert(!c.cache.Proven(std::span<const int>(y.data(), 16), c.policy));
  }
  // Three heads of 64, 32 and 128 bytes in a 256-byte budget: two of the largest fit, so with slot frontiers two are
  // live (the newest) and the oldest waits. A new state of 96 bytes evicts it. Without slot frontiers all three stay
  // protected, as before: the save is refused.
  for (const bool on : {true, false}) {
    BatchConversationCache<Snapshot> cache(256, {}, 8, kDefaultHostReserve, false);
    cache.SetSlotFrontiers(on);
    const auto save = [&](const std::vector<int>& ids, size_t bytes) {
      return cache.Capture(ids, policy, {16, S}, bytes, size_t(9) << 30, [&] {
        auto s = std::make_shared<Snapshot>(); s->hist.assign(ids.begin(), ids.begin() + 16);
        s->resume.length = 16; s->resume.prompt_only = true; s->resume.prompt_boundary = 39;
        return std::shared_ptr<const Snapshot>(s);
      });
    };
    assert(save(x, 64) && save(y, 32) && save(Tokens(201, 40), 128) && cache.Bytes() == 224);
    if (!on) {
      assert(!save(Tokens(301, 40), 96) && cache.Evictions() == 0 && cache.Status().last.refused == "protected");
      continue;
    }
    assert(save(Tokens(301, 40), 96) && cache.Bytes() == 256 && cache.Evictions() == 1);
    assert(!cache.Find(x, policy, 39, 40, 8) && cache.Find(y, policy, 39, 40, 8));
  }
  // SlotFrontierFits is Find's rule. A host frontier of each length, saved with its own stable
  // boundary, restores for a prompt exactly when the rule accepts a Frontier point of that length.
  const auto z = Tokens(1, 64);
  size_t accepted = 0, refused = 0;
  for (size_t length = 8; length <= 56; length += 4)
    for (const size_t saved_boundary : {size_t(0), size_t(20), size_t(40)})
      for (const size_t prompt : {size_t(41), size_t(57), size_t(64)})
        for (const size_t boundary : {size_t(0), size_t(16), size_t(32), size_t(48)})
          for (const size_t warmup : {size_t(24), prompt - 1}) {
            if (length > prompt) continue;
            BatchConversationCache<Snapshot> cache(1 << 20, {}, 8, kDefaultHostReserve, false);
            const bool saved = cache.Capture(z, policy, {length, S, length > saved_boundary && saved_boundary}, 64,
                                             size_t(9) << 30, [&] {
              auto s = std::make_shared<Snapshot>(); s->hist.assign(z.begin(), z.begin() + long(length));
              s->resume = BatchFrontierResume(length, saved_boundary);
              return std::shared_ptr<const Snapshot>(s);
            });
            if (!saved) continue;
            const std::span<const int> ids(z.data(), prompt);
            const bool found = cache.PeekFind(ids, policy, boundary, warmup, 8) == length;
            assert(found == SlotFrontierFits(length, saved_boundary, prompt, boundary, warmup, 8));
            ++(found ? accepted : refused);
          }
  assert(accepted > 20 && refused > 20);
  // ResumeHost reads PeekTailState: the length and pending rows that FindTail restores, with no change to the cache.
  {
    Cache c;
    assert(c.cache.PeekTailState(x, c.policy) == std::pair(size_t(0), 0));
    assert(c.cache.CaptureTail(std::span<const int>(x.data(), 30), c.policy, 64, size_t(9) << 30, [&] {
      auto s = std::make_shared<Snapshot>(); s->hist.assign(x.begin(), x.begin() + 30);
      s->resume.length = 30; s->resume.replay = 3; return std::shared_ptr<const Snapshot>(s); }));
    assert(c.Tail(x, 20) && c.cache.PeekTailState(x, c.policy) == std::pair(size_t(30), 3));
    const auto found = c.cache.FindTail(x, c.policy);
    assert(found && found->snapshot->hist.size() == 30 && found->snapshot->resume.replay == 3);
    assert(c.cache.PeekTailState(std::span<const int>(x.data(), 30), c.policy) == std::pair(size_t(20), 0));
  }
}

// W1 LocalTenantUnchanged: a fixed trace of captures, tails, finds, touches and slot marks under budget
// pressure, with probation and slot frontiers on. Its decision log is the log of train 23 (7b3106e8): with the local
// tenant only, the tenant key changes no decision. A changed log prints it.
// An earlier change moved the digest on purpose: the newest state of a recent conversation now leaves last
// (kNewest). With that rank off, this trace gives the digest of train 23, ede7ee6b...69ce5, so the tenant key still
// changes no decision.
// Issue 165 changes the trace again: speculative saves and same-prefix session saves keep Shared entries as kKept,
// while trusted unrelated session saves rank Shared entries behind evictable Session entries (kWaiting) so multi-session pressure can still spill them.
static const std::string kLocalTrace23 = "2396b8a52c711e75f01d1489902732bfa20281978edcb860f609984492919e5a";
static void LocalTenantUnchanged() {
  BatchConversationCache<Snapshot> cache(64 * 7, {}, 3, kDefaultHostReserve, true);
  cache.SetSlotFrontiers(true);
  ConversationPolicy policy;
  policy.prefill_rows = 8;
  uint32_t seed = 124;
  const auto next = [&] { seed = seed * 1103515245u + 12345u; return (seed >> 16) & 0x7fffu; };
  std::vector<std::vector<int>> sessions(5);
  std::vector<std::string> trace;
  const auto log = [&](const std::string& what, size_t value) {
    trace.push_back(what + "=" + std::to_string(value) + " entries=" + std::to_string(cache.Status().entries) +
                    " bytes=" + std::to_string(cache.Bytes()) + " evicted=" + std::to_string(cache.Evictions()) +
                    " refused=" + cache.Status().last.refused);
  };
  const auto make = [](std::span<const int> ids, bool prompt) {
    auto s = std::make_shared<Snapshot>();
    s->hist.assign(ids.begin(), ids.end());
    s->resume.length = ids.size();
    s->resume.prompt_only = prompt;
    s->resume.prompt_boundary = prompt ? ids.size() : 0;
    return std::shared_ptr<const Snapshot>(s);
  };
  for (int step = 0; step < 400; ++step) {
    const size_t s = next() % sessions.size();
    auto& ids = sessions[s];
    if (ids.empty() || ids.size() > 120) ids = Tokens(int(s % 2) * 1000 + 1, 16 + next() % 8);
    if (next() % 4 == 0 && ids.size() > 9) ids.resize(ids.size() - next() % 8);
    auto more = Tokens(int(next() % 5000) + 2000, 3 + next() % 20);
    ids.insert(ids.end(), more.begin(), more.end());
    const size_t boundary = ids.size() - 1 - next() % 4;
    switch (next() % 9) {
      case 0: case 1: {
        for (const auto& frontier : BatchCacheFrontiers(ids.size(), boundary, 8, s % 2 ? 16 : 0))
          log("capture", cache.Capture(ids, policy, frontier, 64, size_t(9) << 30,
                                       [&] { return make(std::span<const int>(ids).first(frontier.position), true); },
                                       ids));
        break;
      }
      case 2: case 3: {
        const bool trusted = next() % 2, guarded = next() % 3 == 0, resident = next() % 3 == 0;
        log("tail", cache.CaptureTail(ids, policy, 64, size_t(9) << 30, [&] { return make(ids, false); }, trusted,
                                      guarded, resident, ids));
        if (resident) cache.SetResident(int(s % 3), ids, 0, policy);
        break;
      }
      case 4: {
        const auto tail = cache.FindTail(ids, policy);
        log("find_tail", tail ? tail->snapshot->hist.size() : 0);
        const auto entry = cache.Find(ids, policy, boundary, ids.size() - 1, 8);
        log("find", entry ? entry->snapshot->hist.size() : 0);
        break;
      }
      case 5:
        log("peek", cache.PeekFind(ids, policy, boundary, ids.size() - 1, 8) + 1000 * cache.PeekTail(ids, policy));
        log("peek_state", cache.PeekTailState(ids, policy).first);
        break;
      case 6:
        cache.Touch(ids, policy);
        log("touch", cache.HoldsTail(ids, policy, 0));
        break;
      case 7: {
        const size_t below = ids.size() / 8 * 8;
        log("proven", cache.ProvenBelow(std::span<const int>(ids).first(below), policy));
        cache.KeepInSlot(std::span<const int>(ids).first(below), policy, next() % 2);
        log("keep", below);
        break;
      }
      default:
        cache.ClearResident(int(next() % 3));
        log("copy_bytes", cache.CopyBytes());
        break;
    }
  }
  crucible::Sha256 hash;
  for (const auto& line : trace) {
    hash.Update(reinterpret_cast<const uint8_t*>(line.data()), line.size());
    hash.Update(reinterpret_cast<const uint8_t*>("\n"), 1);
  }
  const std::string digest = hash.HexDigest();
  if (digest != kLocalTrace23) {
    for (const auto& line : trace) std::printf("%s\n", line.c_str());
    std::printf("trace digest %s\n", digest.c_str());
    std::fflush(stdout);
  }
  assert(digest == kLocalTrace23);
}

// TenantsNeverShareRam (W1, design section 3.5): two tenants with the same tokens. Find, FindTail, PeekFind,
// PeekTail, PeekTailState, HoldsTail, Proven and ProvenBelow of tenant B never see an entry of tenant A. B's calls
// (Touch, KeepInSlot, a slot mark, saves and a trusted tail that would supersede A's branch) change none of A's
// entries: A's later hits, evictions and spills are the same as when B sends other tokens. A spill carries the
// entry's own policy, so a state of A goes to disk as A's.
static void TenantsNeverShareRam() {
  const auto x = Tokens(1, 40), y = Tokens(101, 40), w = Tokens(201, 40), other = Tokens(301, 40);
  ConversationPolicy a, b;
  a.prefill_rows = b.prefill_rows = 8;
  a.tenant[0] = 1;
  b.tenant[31] = 2;
  constexpr auto S = CacheRetention::Session;
  const auto make = [](std::span<const int> ids, bool prompt) {
    auto s = std::make_shared<Snapshot>();
    s->hist.assign(ids.begin(), ids.end());
    s->resume.length = ids.size();
    s->resume.prompt_only = prompt;
    s->resume.prompt_boundary = prompt ? ids.size() : 0;
    return std::shared_ptr<const Snapshot>(s);
  };
  // A's turns with B's calls between them; B sends `bx`. Returns what A finds at the end and A's spills.
  const auto run = [&](const std::vector<int>& bx) {
    BatchConversationCache<Snapshot> cache(64 * 5, {}, 2, kDefaultHostReserve, false);
    std::vector<std::pair<std::vector<int>, ConversationPolicy>> spilled;
    cache.SetSpill([&](std::span<const int> key, const ConversationPolicy& policy, const auto&, int, uint64_t) {
      assert(policy == a || policy == b);
      spilled.emplace_back(std::vector<int>(key.begin(), key.end()), policy);
      return true;
    });
    const auto capture = [&](const ConversationPolicy& p, const std::vector<int>& ids, size_t at) {
      return cache.Capture(ids, p, {at, S}, 64, size_t(9) << 30,
                           [&] { return make(std::span<const int>(ids).first(at), true); }, ids);
    };
    const auto tail = [&](const ConversationPolicy& p, const std::vector<int>& ids, size_t length, bool trusted) {
      return cache.CaptureTail(std::span<const int>(ids).first(length), p, 64, size_t(9) << 30,
                               [&] { return make(std::span<const int>(ids).first(length), false); }, trusted);
    };
    assert(capture(a, x, 16) && tail(a, x, 21, false) && cache.FindTail(x, a));
    // B repeats A's tokens: no hit, no peek, no tail state, no proof, no held tail.
    assert(!cache.Find(bx, b, 39, 39, 8) && !cache.FindTail(bx, b) && cache.PeekFind(bx, b, 39, 39, 8) == 0);
    assert(cache.PeekTail(bx, b) == 0 && cache.PeekTailState(bx, b).first == 0 && !cache.ProvenBelow(bx, b));
    assert(!cache.HoldsTail(std::span<const int>(bx).first(21), b, 0) && !cache.Proven(std::span<const int>(bx).first(16), b));
    cache.Touch(bx, b);
    cache.KeepInSlot(std::span<const int>(bx).first(16), b, false);
    cache.SetResident(0, std::span<const int>(bx).first(21), 0, b);
    assert(cache.CopyBytes() == 0);  // B's slot mark makes no copy of A's tail
    // B saves: its own entries; its trusted tail supersedes none of A's.
    assert(capture(b, bx, 16) && tail(b, bx, 24, true));
    assert(cache.PeekTail(x, a) == 21 && cache.PeekTail(bx, b) == 24 && cache.FindTail(bx, b));
    cache.ClearResident(0);
    // Pressure: A's later captures evict.
    capture(a, y, 16);
    capture(a, w, 16);
    capture(a, y, 32);
    for (int session = 0; session < 4; ++session) {
      const auto more = Tokens(1000 + 100 * session, 40);
      capture(a, more, 16);
      tail(a, more, 21, false);
    }
    const std::vector<size_t> found{cache.PeekFind(x, a, 39, 39, 8), cache.PeekTail(x, a),
                                    cache.PeekFind(y, a, 39, 39, 8), cache.PeekFind(w, a, 39, 39, 8)};
    std::vector<std::vector<int>> of_a;
    for (const auto& [key, policy] : spilled)
      if (policy == a) of_a.push_back(key);
    return std::pair{found, of_a};
  };
  const auto same = run(x), apart = run(other);
  assert(same == apart && !same.second.empty());
}

// An earlier change: a turn that cached nothing names its cause and the state nearest to its prompt (the turn line's
// miss_reason, closest_shared_tokens, closest_age_s and closest_outcome). Numbers and fixed words only.
static void Diagnosis() {
  const auto x = Tokens(1, 40), y = Tokens(101, 40), z = Tokens(201, 40);
  const auto S = CacheRetention::Session;
  const auto diagnose = [](Cache& c, const std::vector<int>& ids, size_t boundary, size_t warmup, int rows) {
    return c.cache.Diagnose(ids, c.policy, boundary, warmup, rows, false);
  };
  {
    // An empty cache: nothing shares the prompt's first token (a new conversation, or a fresh engine).
    Cache c;
    const auto d = diagnose(c, x, 39, 40, 8);
    assert(std::string_view(d.miss) == "new" && d.shared == 0 && !d.outcome);
  }
  {
    // The nearest state shares 8 tokens and then the prompt differs (the client forked its conversation).
    Cache c;
    assert(c.Capture(x, 16, S));
    const auto d = diagnose(c, Fork(x, 8, 300), 39, 40, 8);
    assert(std::string_view(d.miss) == "diverged" && d.shared == 8);
    assert(std::string_view(d.outcome) == "prompt_differs");
  }
  {
    // The shared part reaches the tokens that the earlier turn generated: the reply differs, not the prompt.
    Cache c;
    assert(c.Tail(Tokens(1, 45), 45, false, false, false, uint64_t(9) << 30, 40));
    const auto d = diagnose(c, Fork(Tokens(1, 45), 42, 700), 44, 45, 8);
    assert(std::string_view(d.miss) == "diverged" && d.shared == 42);
    assert(std::string_view(d.outcome) == "reply_differs");
  }
  {
    // A state of the whole prompt: one prompt row must run to give the first token, and a state off the grid.
    Cache c;
    assert(c.Capture(x, 16, S));
    const auto limited = diagnose(c, x, 39, 8, 8);
    assert(std::string_view(limited.miss) == "above_limit" && limited.shared == 16);
    assert(std::string_view(limited.outcome) == "all");
    assert(std::string_view(diagnose(c, x, 39, 40, 5).miss) == "off_grid");
  }
  {
    // The state left the cache: the miss names it, with its length and its age.
    Cache c(1, 2);
    assert(c.Capture(x, 16, S) && c.Capture(y, 16, S) && c.Capture(z, 16, S));
    assert(c.cache.Evictions() == 1 && c.Hit(x) == 0);
    const auto d = diagnose(c, x, 39, 40, 8);
    assert(std::string_view(d.miss) == "evicted" && d.shared == 16 && std::string_view(d.outcome) == "all");
    assert(d.age_s >= 0);
  }
  {
    // A save of the state was refused: the cause of a later miss of the same conversation.
    Cache c;
    c.cache.NoteRefused(std::span<const int>(x.data(), 16), c.policy, 16);
    const auto d = diagnose(c, x, 39, 40, 8);
    assert(std::string_view(d.miss) == "not_saved" && d.shared == 16 && std::string_view(d.outcome) == "all");
  }
}

// An earlier change: per-tier counters (lookup, hit, reused tokens) for the slot, host and disk tiers. The restore hook counts
// the host and disk tiers; the session counts the slot tier (BatchCacheHooks::slot_served, batch_session_test).
static void TierCounters() {
  BatchCacheCounters counters;
  counters.Count(BatchCacheTier::Host, 0);
  counters.Count(BatchCacheTier::Host, 100);
  counters.Count(BatchCacheTier::Disk, 300);
  assert(counters.host.lookups == 2 && counters.host.hits == 1 && counters.host.tokens == 100);
  assert(counters.disk.lookups == 1 && counters.disk.hits == 1 && counters.disk.tokens == 300);
  assert(counters.slot.lookups == 0 && counters.slot.hits == 0 && counters.slot.tokens == 0);
  counters.Count(BatchCacheTier::Slot, 40);
  assert(counters.slot.lookups == 1 && counters.slot.hits == 1 && counters.slot.tokens == 40);
  counters.Count(BatchCacheTier::Slot, 0);  // a slot that held nothing: a lookup, not a hit
  assert(counters.slot.lookups == 2 && counters.slot.hits == 1 && counters.slot.tokens == 40);
}

// An earlier change: the eviction rule keeps the newest saved state of a conversation that had a turn recently. An older
// entry of that conversation, or another session's idle state, can go instead.
static void NewestStateKept() {
  const auto x = Tokens(1, 40), y = Tokens(101, 40), w = Tokens(5000, 40);
  const auto S = CacheRetention::Session;
  // Filler sessions move the cache's own clock, so that y is idle after its one use. They are recent (kWaiting).
  const auto fillers = int(BatchConversationCache<Snapshot>::kIdleRounds) + 1;
  const auto others = [&](Cache& c) {
    for (int k = 0; k < fillers; ++k) {
      const auto other = Tokens(1000 + 100 * k, 40);
      assert(c.Capture(other, 16, S) && c.Hit(other) == 16);
    }
  };
  {
    // The recent session x saved a frontier and then its tail. Its older frontier leaves instead of the tail.
    Cache c(1, size_t(fillers) + 3, true);
    assert(c.Capture(y, 16, S) && c.Hit(y) == 16);
    assert(c.Capture(x, 16, S) && c.Tail(x, 21));
    others(c);
    assert(c.Capture(w, 16, S));  // the cache is full: one entry leaves
    assert(c.HitTail(x) == 21 && c.Hit(x) == 0 && c.Hit(y) == 16);
  }
  {
    // The recent session x holds only its tail: the idle session's state leaves instead.
    Cache c(1, size_t(fillers) + 2, true);
    assert(c.Capture(y, 16, S) && c.Hit(y) == 16);
    assert(c.Tail(x, 21));
    others(c);
    assert(c.Capture(w, 16, S));
    assert(c.HitTail(x) == 21 && c.Hit(y) == 0);
  }
  {
    // The rule protects a recent conversation only: an old one-time state is not protected, so a session's tail that
    // a request saved after it leaves the old state's room.
    double now = 1000;
    Cache c(1, size_t(fillers) + 2, true, 1800);
    c.cache.SetClock([&] { return now; });
    assert(c.Capture(y, 16, S));  // a one-time prompt, then nothing for longer than the idle time
    now += 1801;
    assert(c.Tail(x, 21));
    others(c);
    assert(c.Capture(w, 16, S));
    assert(c.HitTail(x) == 21 && c.Hit(y) == 0);
  }
}

// Review M2: a burst of one-time requests must not protect every state that it saves; only the newest `live_` unproven
// states join the protected set (a conversation's first state and a one-time state look the same until the next turn).
static void NewestBound() {
  const auto x = Tokens(1, 40), y = Tokens(101, 40), z = Tokens(201, 40), w = Tokens(301, 40);
  const auto S = CacheRetention::Session;
  Cache c(1, 3, true);  // one live session: the bound is one unproven state; three entries fit
  assert(c.Capture(x, 16, S) && c.Capture(y, 16, S) && c.Capture(z, 16, S));
  assert(c.cache.LastNewestStates() == 0);  // no plan yet
  assert(c.Capture(w, 16, S));              // the cache is full: one entry leaves, and the plan runs
  assert(c.cache.LastNewestStates() == 1);  // x, y and z are unproven: only the newest of them is protected
  assert(c.cache.NewestStates() == 0);      // L1: the set lives inside Admit only
  assert(c.Hit(x) == 0 && c.Hit(y) == 16 && c.Hit(z) == 16 && c.Hit(w) == 16);
}

// load-miss (v0.38.1 stand load, short-1 turn 2): the Shared prefix that other states extend
// is the floor of each session whose own state left. In the load, the session's own speculative tail save evicted the
// 12,288-token system prefix (kExtra) before two waiting resume points (kWaiting); a trusted save of another session
// then evicted the tail (kNewest), and the next turn found nothing (13,932 of 13,932 tokens prefilled). Both states are
// under the disk minimum of 16,384 tokens, so neither had a disk copy. The waiting resume points had one.
static void SharedPrefixFloor() {
  const auto base = Tokens(1, 8);
  const auto session = [&](int first) {
    auto ids = Tokens(first, 40);
    std::copy(base.begin(), base.end(), ids.begin());
    return ids;
  };
  const auto a = session(100), b = session(200), d = session(300), e = session(400), f = session(500);
  Cache c(1, 3, true);  // one live session (protect 1), three entries, probation on (as the server)
  assert(c.Capture(f, 8, CacheRetention::Shared));  // the system prefix
  assert(c.Tail(b, 21, true) && c.Tail(d, 21, true));  // two resume points that extend it: d is kept, b waits
  assert(c.Hit(a) == 8);  // a's first turn restores the prefix
  // a's speculative tail: the cache is full. A speculative save takes no waiting resume point (b) and not the prefix,
  // so it is refused (trunk: the prefix left for it).
  assert(!c.Tail(a, 21) && c.cache.LastRefusal() == std::string("protected"));
  assert(c.Tail(e, 21, true));  // another session's trusted tail: the waiting b leaves (to disk in the server)
  // The prefix stays, so a's next turn re-prefills only its own turn past the prefix.
  assert(c.Hit(a) == 8 && c.HitTail(d) == 21 && c.HitTail(e) == 21 && !c.HitTail(b));
  // The bound: one prefix only, the one that the most branches extend (P8: x, y and w; Q16: x and y; Q16 itself is
  // not a branch, x extends it). For a competing shared save Q16 leaves before the waiting points x and y.
  const auto x = Tokens(1000, 40), z = Tokens(5000, 40);
  auto y = Tokens(2000, 40), w = Tokens(3000, 40);
  std::copy(x.begin(), x.begin() + 16, y.begin());
  std::copy(x.begin(), x.begin() + 8, w.begin());
  Cache g(1, 5, true);
  assert(g.Capture(x, 8, CacheRetention::Shared) && g.Capture(x, 16, CacheRetention::Shared));
  assert(g.Hit(Fork(x, 12, 800)) == 8 && g.Hit(Fork(x, 18, 800)) == 16);  // both prefixes leave probation
  assert(g.Tail(x, 21, true) && g.Tail(y, 21, true) && g.Tail(w, 21, true));  // w is kept, x and y wait
  assert(g.Capture(z, 8, CacheRetention::Shared));  // full: one entry leaves
  assert(g.Hit(Fork(x, 20, 700)) == 8 && g.HitTail(x) == 21 && g.HitTail(y) == 21 && g.HitTail(w) == 21 &&
         g.Hit(z) == 8);
}

// load-miss review M1 (scenario W): the floor outlasts a waiting resume point only when that point extends the floor
// (it then falls back to the floor) or the disk keeps it. A waiting point of a session without the floor prefix and
// without a disk copy (under the disk minimum) has no fallback: the floor leaves before it, as on trunk.
static void SharedFloorSparesForeignPoint() {
  const auto base = Tokens(1, 8);
  const auto with = [&](int first) {
    auto ids = Tokens(first, 40);
    std::copy(base.begin(), base.end(), ids.begin());
    return ids;
  };
  const auto b1 = with(100), b2 = with(200), r = with(400), f = with(500);
  const auto q = Tokens(7000, 40);  // a session without the system prefix
  Cache c(1, 4, true);
  assert(c.Capture(f, 8, CacheRetention::Shared));
  assert(c.Hit(b1) == 8);  // the prefix leaves probation
  assert(c.Tail(q, 21, true));
  assert(c.Tail(b2, 21, true) && c.Tail(b1, 21, true));  // b1 is kept (live 1); q and b2 wait
  // The floor P has two branches (b1, b2). A trusted save of a new session r needs one entry. q has no fallback, so it
  // stays; b2 extends P, so it leaves and its next turn restores P (an earlier rule made q leave: a full miss of its session).
  assert(c.Tail(r, 21, true));
  assert(c.HitTail(q) == 21 && c.Hit(with(900)) == 8 && c.HitTail(b1) == 21 && c.HitTail(r) == 21 && !c.HitTail(b2));
  // A speculative save still keeps the floor and every waiting point: it is refused.
  assert(!c.Tail(Tokens(8000, 40), 21) && c.cache.LastRefusal() == std::string("protected"));
  assert(c.HitTail(q) == 21 && c.Hit(with(901)) == 8);
  // The same series when the disk keeps q (a disk copy, or 16,384 tokens or more): q waits as b2 does and leaves first
  // (the least recently used waiting point), to the disk. The floor stays.
  Cache d(1, 4, true);
  size_t asked = 0;
  d.cache.SetDiskKeeps([&](std::span<const int> key, const ConversationPolicy&) {
    ++asked;
    return std::ranges::equal(key, std::span<const int>(q.data(), 21));
  });
  assert(d.Capture(f, 8, CacheRetention::Shared));
  assert(d.Hit(b1) == 8);
  assert(d.Tail(q, 21, true));
  assert(d.Tail(b2, 21, true) && d.Tail(b1, 21, true));
  assert(d.Tail(r, 21, true));
  assert(!d.HitTail(q) && d.Hit(with(900)) == 8 && d.HitTail(b1) == 21 && d.HitTail(r) == 21 && d.HitTail(b2) == 21);
  assert(asked > 0);  // only for a waiting point that does not extend the floor
}

// Review L3 (the short form of the review's property probe): seeded series of session turns that share one or two
// Shared system prefixes (nested in some seeds), with sessions without a prefix, one-time requests, reasoning turns
// whose next prompt drops part of the reply, and restarts. A lookup is FindTail, then Find (batched_serve.h); frontiers
// are saved only past the restored length; tails are trusted or speculative. Each hit must restore a prefix of the
// query with the bytes of the last save of its key, and the cache bytes stay inside the budget.
static void SharedPrefixProperty() {
  using Hit = std::shared_ptr<const BatchConversationCache<Snapshot>::Entry>;
  for (uint64_t seed = 0; seed < 240; ++seed) {
    std::mt19937_64 rng(seed * 7919 + 13);
    const auto r = [&](uint64_t n) { return n ? rng() % n : 0; };
    const bool nested = seed % 3 == 2, two = seed % 3 == 1;
    const size_t sessions = 2 + r(7), live = 1 + r(4), per_token = 1 + r(4);
    const size_t p1 = 8 * (2 + r(12)), p2 = nested ? p1 + 8 * (1 + r(4)) : 8 * (2 + r(12));
    const bool probation = r(4) != 0, reasoning = r(2);
    size_t budget = (64 + 120 * per_token) * (3 + r(10));
    if (r(6) == 0) budget = (64 + p1 * per_token) * (2 + r(3));  // a prefix near a third of the budget or more
    BatchConversationCache<Snapshot> cache(budget, {}, live, kDefaultHostReserve, probation, 600.0);
    double now = 0;
    cache.SetClock([&] { return now; });
    cache.SetSlotFrontiers(r(2));
    ConversationPolicy policy;
    policy.prefill_rows = 8;
    std::map<std::vector<int>, uint32_t> last;  // the serial of the last save of each key
    uint32_t serial = 0;
    const auto make = [&](std::span<const int> ids, size_t length, bool prompt_only, uint32_t s) {
      auto snap = std::make_shared<Snapshot>();
      snap->hist.assign(ids.begin(), ids.begin() + length);
      snap->resume.length = length, snap->resume.prompt_only = prompt_only;
      if (prompt_only) snap->resume.prompt_boundary = ids.size() - 1;
      snap->bytes.resize(4);
      std::memcpy(snap->bytes.data(), &s, 4);
      return std::shared_ptr<const Snapshot>(snap);
    };
    bool tail_hit = false;
    const auto lookup = [&](const std::vector<int>& prompt) {
      Hit hit = cache.FindTail(prompt, policy);
      tail_hit = bool(hit);
      if (!hit) hit = cache.Find(prompt, policy, prompt.size() - 1, prompt.size(), 8);
      if (!hit) return size_t(0);
      const auto& h = hit->snapshot->hist;
      uint32_t s = 0;
      std::memcpy(&s, hit->snapshot->bytes.data(), 4);
      assert(h.size() <= prompt.size() && std::equal(h.begin(), h.end(), prompt.begin()));
      assert(last.contains(h) && last.at(h) == s);
      return h.size();
    };
    const auto shared = [&] {
      std::set<uint64_t> serials;
      cache.ForEachEntry([&](auto, const auto&, const auto& entry, bool) {
        if (entry->retention == CacheRetention::Shared) serials.insert(entry->serial);
      });
      return serials;
    };
    const auto own_shared = [&](const std::vector<int>& key) {
      std::set<uint64_t> serials;
      cache.ForEachEntry([&](auto ids, const auto&, const auto& entry, bool) {
        if (entry->retention == CacheRetention::Shared && ids.size() <= key.size() &&
            std::equal(ids.begin(), ids.end(), key.begin()))
          serials.insert(entry->serial);
      });
      return serials;
    };
    const auto save = [&](const std::vector<int>& prompt, size_t prefix, size_t restored, const std::vector<int>& tail,
                          bool trusted) {
      for (const auto& f : BatchCacheFrontiers(prompt.size(), prompt.size() - 1, 8, prefix)) {
        if (f.position <= restored) continue;
        const auto own_before = own_shared(prompt);
        const auto all_before = shared();
        const uint32_t s = ++serial;
        if (cache.Capture(prompt, policy, f, 64 + f.position * per_token, uint64_t(64) << 30,
                          [&] { return make(prompt, f.position, true, s); }))
          last[std::vector<int>(prompt.begin(), prompt.begin() + f.position)] = s;
        if (f.retention == CacheRetention::Session) {
          assert(own_before == own_shared(prompt));
          if (f.speculative) assert(all_before == shared());
        }
        assert(cache.Bytes() <= cache.Budget());
      }
      const auto own_before = own_shared(tail);
      const auto all_before = shared();
      const uint32_t s = ++serial;
      if (cache.CaptureTail(tail, policy, 64 + tail.size() * per_token, uint64_t(64) << 30,
                            [&] { return make(tail, tail.size(), false, s); }, trusted, false, false, {}, {},
                            prompt.size()))
        last[tail] = s;
      assert(own_before == own_shared(tail) && cache.Bytes() <= cache.Budget());
      if (!trusted) assert(all_before == shared());
    };
    std::vector<int> sys0(p1), sys1(p2);
    for (size_t i = 0; i < p1; ++i) sys0[i] = 10000000 + int(i);
    for (size_t i = 0; i < p2; ++i) sys1[i] = nested && i < p1 ? sys0[i] : 20000000 + int(i);
    struct Session { std::vector<int> hist; size_t prefix = 0; int base = 0, next = 0; };
    std::vector<Session> all(sessions);
    for (size_t i = 0; i < sessions; ++i) {
      all[i].base = 100000 * int(i + 1);
      const std::vector<int>* sys = (two || nested) && i % 2 ? &sys1 : &sys0;
      if (r(5) == 0) sys = nullptr;  // a session without a system prompt
      if (sys) all[i].hist = *sys, all[i].prefix = sys->size();
    }
    int onetime = 90000000;
    for (int step = 0, steps = 40 + int(r(120)); step < steps; ++step) {
      now += double(r(30));
      if (r(10) == 0) {  // a one-time request
        std::vector<int> prompt = r(2) ? sys0 : sys1;
        const size_t prefix = prompt.size();
        for (size_t i = 0, n = 4 + r(60); i < n; ++i) prompt.push_back(onetime++);
        auto tail = prompt;
        for (size_t i = 0, n = 1 + r(10); i < n; ++i) tail.push_back(onetime++);
        save(prompt, prefix, lookup(prompt), tail, false);
        continue;
      }
      Session& s = all[r(sessions)];
      std::vector<int> prompt = s.hist;
      for (size_t i = 0, n = 4 + r(40); i < n; ++i) prompt.push_back(s.base + s.next++);
      const size_t restored = lookup(prompt);
      std::vector<int> tail = prompt;
      const size_t reply = 2 + r(30);
      for (size_t i = 0; i < reply; ++i) tail.push_back(s.base + s.next++);
      save(prompt, s.prefix, restored, tail, r(5) == 0 ? !tail_hit : tail_hit);
      s.hist = tail;
      if (reasoning && r(2))  // the client drops the first half of the reply (the reasoning)
        s.hist.erase(s.hist.begin() + long(prompt.size()), s.hist.begin() + long(prompt.size() + reply / 2));
      if (s.hist.size() > 900) s.hist.resize(s.prefix);  // the conversation ends; a new one starts
    }
  }
}

// A single branch is enough to protect a prefix against a session, but not against another shared prefix.
static void SharedFloorNeedsTwoBranches() {
  const auto base = Tokens(1, 8);
  auto a = Tokens(100, 40);
  std::copy(base.begin(), base.end(), a.begin());
  const auto q = Tokens(7000, 40), z = Tokens(8000, 40);
  Cache c(8, 3, true);
  assert(c.Capture(a, 8, CacheRetention::Shared));
  assert(c.Hit(Fork(a, 12, 900)) == 8);  // the prefix leaves probation
  assert(c.Tail(a, 21, true) && c.Tail(q, 21, true));  // one branch extends the prefix (a); q does not
  assert(!c.Tail(z, 21) && c.Hit(Fork(a, 12, 901)) == 8);
  assert(c.Capture(z, 8, CacheRetention::Shared));
  assert(c.Hit(Fork(a, 12, 901)) == 0 && c.HitTail(a) == 21 && c.HitTail(q) == 21 && c.Hit(z) == 8);
}

// Review L3: ties. Two prefixes that the same number of branches extend: the longer one is the floor (a nested prefix
// that every branch passes through), and with the same length the most recently used one is the floor. The other
// prefix keeps its plain class and leaves first.
static void SharedFloorTies() {
  {  // nested: P8 and P16, both branches pass through P16
    const auto x = Tokens(1000, 40);
    auto y = Tokens(2000, 40);
    std::copy(x.begin(), x.begin() + 16, y.begin());
    Cache c(8, 4, true);
    assert(c.Capture(x, 8, CacheRetention::Shared) && c.Capture(x, 16, CacheRetention::Shared));
    assert(c.Hit(Fork(x, 18, 800)) == 16 && c.Hit(Fork(x, 12, 800)) == 8);  // both leave probation; P8 is newer
    assert(c.Tail(x, 21, true) && c.Tail(y, 21, true));  // both live (kept)
    assert(c.Capture(Tokens(5000, 40), 8, CacheRetention::Shared));  // full: one prefix leaves
    assert(c.Hit(Fork(x, 18, 700)) == 16 && c.Hit(Fork(x, 12, 700)) == 0);
  }
  for (const bool p_newer : {true, false}) {  // the same length: the most recently used prefix is the floor
    const auto p = Tokens(1000, 40), q = Tokens(2000, 40);
    auto p1 = Tokens(100, 40), p2 = Tokens(200, 40), q1 = Tokens(300, 40), q2 = Tokens(400, 40);
    std::copy(p.begin(), p.begin() + 8, p1.begin());
    std::copy(p.begin(), p.begin() + 8, p2.begin());
    std::copy(q.begin(), q.begin() + 8, q1.begin());
    std::copy(q.begin(), q.begin() + 8, q2.begin());
    Cache c(8, 6, true);
    assert(c.Capture(p, 8, CacheRetention::Shared) && c.Capture(q, 8, CacheRetention::Shared));
    assert(c.Hit(Fork(p, 12, 800)) == 8 && c.Hit(Fork(q, 12, 800)) == 8);
    assert(c.Tail(p1, 21, true) && c.Tail(p2, 21, true) && c.Tail(q1, 21, true) && c.Tail(q2, 21, true));
    assert(c.Hit(Fork(p_newer ? p : q, 12, 801)) == 8);  // this prefix is now the most recently used
    assert(c.Capture(Tokens(5000, 40), 8, CacheRetention::Shared));  // full: one prefix leaves
    assert(c.Hit(Fork(p, 12, 700)) == (p_newer ? 8u : 0u) && c.Hit(Fork(q, 12, 700)) == (p_newer ? 0u : 8u));
  }
}

// An image key differs from the snapshot tokens. Both must survive the request and read-ahead refusal.
static void EvictionOwnership() {
  for (bool image : {true, false}) {
    Cache c(1, 1);
    const auto tokens = Tokens(1, 521);
    auto ids = tokens;
    if (image) ids[17] = -1000;
    const auto expected = std::vector<int>(ids.begin(), ids.begin() + 512);
    const std::span<const int> raw = image ? std::span<const int>(tokens) : std::span<const int>(ids);
    assert(c.cache.Capture(ids, c.policy, {512, CacheRetention::Session}, 64, uint64_t(9) << 30, [&] {
      auto snapshot = std::make_shared<Snapshot>();
      snapshot->hist.assign(raw.begin(), raw.begin() + 512);
      snapshot->resume = BatchFrontierResume(512, 520);
      return snapshot;
    }, raw));
    std::fill(ids.begin(), ids.end(), 0);
    const int* stored = nullptr;
    c.cache.ForEachEntry([&](std::span<const int> key, const auto&, const auto& entry, bool) {
      assert(std::ranges::equal(key, expected));
      stored = key.data();
      assert((stored == entry->snapshot->hist.data()) == !image);
    });
    size_t calls = 0;
    c.cache.SetSpill([&](std::span<const int> key, const auto&, const auto& entry, int, uint64_t) {
      ++calls;
      assert(key.data() == stored && std::ranges::equal(key, expected));
      assert(std::equal(entry->snapshot->hist.begin(), entry->snapshot->hist.end(), tokens.begin()));
      return false;
    });
    for (bool on_disk : {false, true}) {
      const bool made_room = c.cache.MakeRoom(64, uint64_t(9) << 30, [](auto, const auto&) { return true; },
          [&](auto key, const auto&, size_t bytes, bool spilled) {
            assert(!spilled && bytes == 64 && key.data() == stored);
            return on_disk;
          });
      assert(made_room == on_disk);
    }
    assert(calls == 2 && c.cache.LostRecords() == 0);
  }
}

// Resume the fingerprint after the last compared grid block, including a partial or capped last block.
static void SavedFingerprint() {
  for (size_t length : {size_t(256), size_t(1048), size_t(524320)}) {
    Cache c(1, 1, true);
    auto key = Tokens(1, length + 1);
    auto other = key;
    other[length - 1]++;
    c.cache.NoteStop(std::span<const int>(other).first(length), c.policy, length, 11, false);
    assert(c.Capture(key, length, CacheRetention::Session));
    c.cache.ForEachEntry([&](auto, const auto&, const auto& entry, bool) {
      assert(entry->grid.size() == std::min<size_t>(2048, length / 256));
    });
    assert(c.Capture(Tokens(88, 25), 24, CacheRetention::Session));
    assert(c.cache.LostRecords() == 2);
    assert(c.cache.LedgerOf(key, c.policy).lost.shared == length);
    c.cache.NoteStop(std::span<const int>(key).first(length), c.policy, length, 12, false);
    assert(c.cache.LostRecords() == 2);  // A full recomputation must replace the same record.
    assert(c.cache.LineageOf(key, c.policy) == 12);
  }
}

// Review L4: a state larger than 64 Ki tokens is named too (the record keeps a fingerprint, never the key). The shared
// length of a lost state is the whole length when the keys are equal, else the last grid point that matched.
static void LostFingerprint() {
  // A 65,544-token state: the whole-key copy of the first version kept nothing above 65,536 tokens, so this is the case
  // that the fingerprint adds (the daily profile holds 32K to 130K states).
  const auto x = Tokens(1, 70000), y = Tokens(100000, 70000), z = Tokens(200000, 70000);
  const auto S = CacheRetention::Session;
  Cache c(1, 2);
  assert(c.Capture(x, 65544, S) && c.Capture(y, 65544, S) && c.Capture(z, 65544, S));
  assert(c.Hit(x) == 0);  // x left the cache
  const auto same = c.cache.Diagnose(x, c.policy, 69999, 70000, 8, false);
  assert(std::string_view(same.miss) == "evicted" && same.shared == 65544);
  auto forked = x;
  forked[40000] += 7;  // inside the 256-token block that starts at 39,936
  const auto near = c.cache.Diagnose(forked, c.policy, 69999, 70000, 8, false);
  assert(std::string_view(near.miss) == "evicted" && near.shared == 39936);
  assert(std::string_view(near.outcome) == "prompt_differs");
}

// Random keys that share long starts: each search for the nearest state gives what a compare of every token gives, for
// the states in the cache and for the lost ones (whole grid blocks, or the whole key).
static void NearestStatesMatchFullCompare() {
  constexpr size_t kGrid = 256;
  const auto common = [](const std::vector<int>& a, const std::vector<int>& b) {
    size_t i = 0;
    while (i < std::min(a.size(), b.size()) && a[i] == b[i]) ++i;
    return i;
  };
  for (uint32_t seed = 1; seed <= 12; ++seed) {
    std::mt19937 rng(seed);
    Cache c(2, 6);
    std::vector<std::vector<int>> keys = {Tokens(1, 1200)}, saved;
    const auto next_key = [&] {
      auto key = keys[rng() % keys.size()];
      const size_t keep = rng() % 3 ? (rng() % (key.size() / kGrid + 1)) * kGrid : rng() % (key.size() + 1);
      key.resize(keep);
      const size_t size = std::max<size_t>(16, rng() % 4 ? keep + rng() % 700 : 800);  // often the same length
      while (key.size() < size) key.push_back(int(rng() % 5));
      return key;
    };
    for (int step = 0; step < 150; ++step) {
      auto key = next_key();
      if (keys.size() < 40) keys.push_back(key);
      const size_t length = key.size() / 8 * 8;
      if (rng() % 2) {
        key.push_back(9);
        if (c.Capture(key, length, rng() % 4 ? CacheRetention::Session : CacheRetention::Shared))
          saved.push_back({key.begin(), key.begin() + length});
      } else if (key.size() >= 16 && c.Tail(key, key.size())) {
        saved.push_back(key);
      }
      const auto prompt = next_key();
      std::vector<std::vector<int>> live;
      c.cache.ForEachEntry([&](std::span<const int> ids, const ConversationPolicy&, const auto&, bool) {
        live.emplace_back(ids.begin(), ids.end());
      });
      size_t host = 0;
      for (const auto& ids : live) host = std::max(host, common(ids, prompt));
      const auto tiers = c.cache.LedgerOf(prompt, c.policy);
      assert(tiers.host.shared == host);
      const auto near = c.cache.FindLongestPrefix(prompt, c.policy, 16);
      assert((near ? common(near->hist, prompt) : 0) == (host >= 16 ? host : 0));
      // A lost state is one that was saved and is not in the cache. The 64 newest records stay, so a longer match of the
      // model is possible only for an older one.
      size_t lost = 0;
      for (const auto& ids : saved) {
        if (std::find(live.begin(), live.end(), ids) != live.end()) continue;
        const size_t shared = common(ids, prompt);
        lost = std::max(lost, shared == ids.size() ? shared : shared / kGrid * kGrid);
      }
      const auto seen = c.cache.Diagnose(prompt, c.policy, 0, prompt.size(), 8, true);
      assert(tiers.lost.shared <= lost && seen.shared == std::max(host, tiers.lost.shared));
      bool held = false;
      for (const auto& ids : live) held |= ids == prompt;
      if (!held) assert(!c.cache.Proven(prompt, c.policy) && !c.cache.HoldsTail(prompt, c.policy, 0));
    }
  }
}

// Review L9: only a save that the host had room to keep but did not take is a loss. A refused state of the whole prompt
// ("policy") or one larger than the cache ("budget") is never recorded as "not_saved".
static void RefusalWords() {
  const auto x = Tokens(1, 40);
  const auto S = CacheRetention::Session;
  Cache c(1, 3);
  assert(c.cache.Status().last.refused.empty());
  // A budget refusal: one byte more than the whole cache.
  assert(!c.cache.CaptureTail(std::span<const int>(x.data(), 16), c.policy, 64 * 3 + 1, size_t(9) << 30, [&] {
    auto s = std::make_shared<Snapshot>();
    s->hist.assign(x.begin(), x.begin() + 16); s->resume.length = 16; s->resume.prompt_only = false;
    return std::shared_ptr<const Snapshot>(s);
  }));
  assert(c.cache.LastRefusal() == std::string("budget"));
  c.cache.NoteRefused(std::span<const int>(x.data(), 16), c.policy, 16);
  assert(std::string_view(c.cache.Diagnose(x, c.policy, 39, 40, 8, false).miss) == "new");
  // A host refusal: the reserve cannot be met even with every entry gone (the whole-key state is 3 entries wide).
  c.cache.NoteRefused(std::span<const int>(x.data(), 16), c.policy, 16);  // the refusal word is still "budget"
  assert(std::string_view(c.cache.Diagnose(x, c.policy, 39, 40, 8, false).miss) == "new");
  (void)S;
}

// Review 2 (L10): the word of a refusal is the word of the latest one. A save that the budget refused must not shadow a
// later read's refusal (the stage path names the wrong reason, batched_serve.h:511).
static void LatestRefusal() {
  const auto a = Tokens(2001, 40), b = Tokens(2101, 40);
  Cache c(2, 2);  // two live resume points fill the budget; no probation
  const uint64_t memory = uint64_t(64) << 30;
  assert(c.Capture(a, 16, CacheRetention::Session) && c.Capture(b, 16, CacheRetention::Session));
  // A save of the whole budget plus one byte: the budget refuses it before any eviction.
  assert(!c.cache.CaptureTail(std::span<const int>(a.data(), 16), c.policy, 129, size_t(9) << 30, [&] {
    auto s = std::make_shared<Snapshot>();
    s->hist.assign(a.begin(), a.begin() + 16); s->resume.length = 16; s->resume.prompt_only = false;
    return std::shared_ptr<const Snapshot>(s);
  }));
  assert(c.cache.LastRefusal() == std::string("budget"));
  // A read needs room and the two live points are protected: the latest word is that refusal, not the save's.
  assert(!c.cache.MakeRoom(64, memory));
  assert(c.cache.LastRefusal() == std::string("protected"));
}

// Verify span (CRUCIBLE_SPEC_SPAN, runtime/spec_span.h): a solo step of up to kSpecSpanMax rows can leave that many
// pending replay rows at the close of a request. The tail keeps them (a replay of 13 rows stopped the engine at the
// close of a span 13 copy request). More than kSpecSpanMax rows, or a negative count, is still an engine fault.
static void SpanReplayTail() {
  const auto ids = Tokens(1, 40);
  const auto saved = [&](int replay) {
    Cache c;
    return c.cache.CaptureTail(std::span<const int>(ids.data(), 30), c.policy, 64, size_t(9) << 30, [&] {
      auto s = std::make_shared<Snapshot>(); s->hist.assign(ids.begin(), ids.begin() + 30);
      s->resume.length = 30; s->resume.replay = replay; return std::shared_ptr<const Snapshot>(s); });
  };
  const auto refused = [&](int replay) {
    try { saved(replay); return false; } catch (const std::runtime_error&) { return true; }
  };
  for (int replay = 0; replay <= kSpecSpanMax; ++replay) assert(saved(replay));
  assert(refused(kSpecSpanMax + 1) && refused(-1));
  {
    Cache c;
    assert(c.cache.CaptureTail(std::span<const int>(ids.data(), 30), c.policy, 64, size_t(9) << 30, [&] {
      auto s = std::make_shared<Snapshot>(); s->hist.assign(ids.begin(), ids.begin() + 30);
      s->resume.length = 30; s->resume.replay = kSpecSpanMax; return std::shared_ptr<const Snapshot>(s); }));
    assert(c.cache.PeekTailState(ids, c.policy) == std::pair(size_t(30), kSpecSpanMax));
    const auto found = c.cache.FindTail(ids, c.policy);
    assert(found && found->snapshot->resume.replay == kSpecSpanMax);
  }
}
static void FailedCaptureKeepsFallback() {
  const auto ids = Tokens(1, 40);
  Cache c(1, 1);
  assert(c.Capture(ids, 16, CacheRetention::Session));
  bool attempted = false;
  const auto fail = [&]() -> std::shared_ptr<const Snapshot> {
    attempted = true;
    throw std::bad_alloc();
  };
  assert(!c.cache.Capture(ids, c.policy, {32, CacheRetention::Session}, 64, uint64_t(9) << 30, fail));
  assert(attempted && c.cache.LastRefusal() == "memory");
  assert(c.cache.Evictions() == 0 && c.Hit(Fork(ids, 24, 100)) == 16);
  c.cache.KeepInSlot(std::span(ids).first(32), c.policy, false);
  attempted = false;
  assert(!c.cache.Capture(ids, c.policy, {32, CacheRetention::Session}, 64, c.cache.HostReserve() + 64, fail));
  assert(attempted && c.cache.LastRefusal() == "memory");
  assert(c.cache.Evictions() == 0 && c.Hit(ids) == 16);
  assert(c.Capture(ids, 32, CacheRetention::Session));
  assert(c.Hit(ids) == 32 && c.cache.Bytes() == 64 && c.cache.SupersededEvictions() == 1);

  Cache tail(1, 1);
  assert(tail.Tail(ids, 21, true));
  attempted = false;
  assert(!tail.cache.CaptureTail(std::span(ids).first(32), tail.policy, 64, uint64_t(9) << 30, fail, true));
  assert(attempted && tail.cache.LastRefusal() == "memory");
  assert(tail.cache.Evictions() == 0 && tail.HitTail(ids) == 21);
  assert(tail.Tail(ids, 32, true));
  assert(tail.HitTail(ids) == 32 && tail.cache.Bytes() == 64 && tail.cache.SupersededEvictions() == 1);
}

static void ReplacementKeepsSpillRoom() {
  const auto ids = Tokens(1, 40), other = Tokens(100, 40);
  Cache disk(1, 2, true);
  disk.cache.SetSpillSlack(64);
  std::vector<uint64_t> spill_rooms;
  disk.cache.SetSpill([&](std::span<const int> key, const auto&, const auto&, int, uint64_t room) {
    assert(std::ranges::equal(key, std::span(other).first(16)));
    spill_rooms.push_back(room);
    return room >= 64;
  });
  assert(disk.Capture(other, 16, CacheRetention::Session));
  assert(disk.Capture(ids, 16, CacheRetention::Session));
  assert(disk.cache.Capture(ids, disk.policy, {32, CacheRetention::Session}, 128, uint64_t(9) << 30, [&] {
    auto s = std::make_shared<Snapshot>();
    s->hist.assign(ids.begin(), ids.begin() + 32);
    s->resume = BatchFrontierResume(32, ids.size() - 1);
    return std::shared_ptr<const Snapshot>(s);
  }));
  assert(disk.Hit(ids) == 32 && disk.cache.Bytes() == 128);
  assert(spill_rooms == std::vector<uint64_t>{64});
}

static void AdvanceFrontierAtHostReserve() {
  const auto z = Tokens(1, 40), y = Tokens(100, 40), x = Tokens(200, 40);
  Cache c(1, 4);
  size_t spills = 0;
  c.cache.SetSpill([&](auto, const auto&, const auto&, int, uint64_t) {
    ++spills;
    return true;
  });
  assert(c.Capture(z, 16, CacheRetention::Session));
  assert(c.Capture(y, 16, CacheRetention::Session));
  assert(c.Capture(x, 16, CacheRetention::Session));
  assert(c.Capture(x, 32, CacheRetention::Session, c.cache.HostReserve()));
  assert(c.Hit(x) == 32 && c.Hit(y) == 16 && c.Hit(z) == 16);
  assert(c.cache.Evictions() == 1 && c.cache.SupersededEvictions() == 1 && spills == 0);
}

// Issue 165: the slot checkpoints and cut buffer leave less RAM budget than a spilled tail.
static void TightRestoreBudget() {
  constexpr size_t mib = 1u << 20, payload = 512 * mib;
  BatchConversationCache<Snapshot> cache((1024 - 530 - 87) * mib);
  constexpr uint64_t floor = uint64_t(10) << 30;
  assert(cache.MakeRoom(payload, floor + payload, {}, {}, floor));
  assert(cache.Bytes() == 0 && !cache.Reading());
  assert(!cache.MakeRoom(payload, floor + payload - 1, {}, {}, floor));
  assert(std::string_view(cache.LastRefusal()) == "host");
  assert(!cache.MakeRoom(0, UINT64_MAX));
  const auto ids = Tokens(1, 29471);
  ConversationPolicy policy;
  policy.prefill_rows = 4096;
  assert(!cache.CaptureTail(ids, policy, payload, UINT64_MAX, [] { return std::shared_ptr<Snapshot>{}; }));
  assert(std::string_view(cache.LastRefusal()) == "budget");
}

static void SameTurnSharedFrontier() {
  const auto ids = Tokens(1, 28673), peer = Fork(ids, 24576, 50000);
  const auto points = BatchCacheFrontiers(ids.size(), 28672, 4096, 24576);
  assert(points.size() == 2 && points[0].position == 24576 && points[1].position == 28672);
  for (const bool probation : {true, false}) {
    Cache c(2, 1, probation);
    c.policy.prefill_rows = 4096;
    assert(c.Capture(ids, points[0].position, points[0].retention));
    assert(!c.Capture(ids, points[1].position, points[1].retention));
    assert(std::string_view(c.cache.LastRefusal()) == "protected");
    assert(!c.Tail(ids, 28673, true) && !c.Tail(ids, 28673));
    assert(c.Hit(peer) == 24576 && c.cache.Evictions() == 0);
    // Staging the longer spilled state for its owner must not remove the peer's prefix either.
    assert(c.cache.MakeRoom(64, kDefaultHostReserve + 64));
    assert(c.Hit(peer) == 24576 && c.cache.Evictions() == 0);
  }
  // An eligible Session victim leaves before an older Shared entry.
  Cache c(1, 2, true);
  assert(c.Capture(ids, 8, CacheRetention::Shared));
  assert(c.Capture(ids, 16, CacheRetention::Session));
  assert(c.Capture(Tokens(100, 40), 16, CacheRetention::Session));
  assert(c.Hit(ids) == 8 && c.cache.Evictions() == 1);
  // Even with spare room, an exact-key replacement must not downgrade a shared prompt.
  Cache roomy(1, 3, true);
  assert(roomy.Capture(ids, 8, CacheRetention::Shared));
  assert(!roomy.Tail(ids, 8, true) && !roomy.Capture(ids, 8, CacheRetention::Session));
  assert(roomy.Hit(ids) == 8);
}

// Security review M-3: the age of a lost record comes from a file. An infinite age or a NaN is not an age: the list ends
// there, so no time of the cache becomes infinite.
static void LedgerAgeIsFinite() {
  const auto ids = Tokens(1, 40);
  Cache source;
  source.cache.NoteStop(ids, source.policy, ids.size(), 1, true);
  const auto bytes = source.cache.LedgerBytes();
  // The magic (8 bytes), two counts (u64, u32), then of the first record: three bytes and three u64 before the age.
  const size_t at = 8 + 12 + 3 + 24;
  assert(bytes.size() > at + sizeof(double));
  const auto records = [&](double age) {
    auto copy = bytes;
    std::memcpy(copy.data() + at, &age, sizeof age);
    Cache cache;
    const size_t read = cache.cache.LoadLedgerBytes(copy, false);
    assert(cache.cache.LostRecords() == read);
    return read;
  };
  assert(records(0) == 1 && records(3600.5) == 1 && records(std::numeric_limits<double>::max()) == 1);
  assert(records(-1) == 0 && records(-std::numeric_limits<double>::infinity()) == 0);
  assert(records(std::numeric_limits<double>::infinity()) == 0);
  assert(records(std::numeric_limits<double>::quiet_NaN()) == 0);
}

int main() {
  LedgerAgeIsFinite();
  TightRestoreBudget();
  SameTurnSharedFrontier();
  AdvanceFrontierAtHostReserve();
  FailedCaptureKeepsFallback();
  ReplacementKeepsSpillRoom();
  SpanReplayTail();
  TenantsNeverShareRam();
  LocalTenantUnchanged();
  Diagnosis();
  LatestRefusal();
  EvictionOwnership();
  SavedFingerprint();
  LostFingerprint();
  NearestStatesMatchFullCompare();
  RefusalWords();
  NewestBound();
  SharedPrefixFloor();
  SharedFloorSparesForeignPoint();
  SharedFloorNeedsTwoBranches();
  SharedFloorTies();
  SharedPrefixProperty();
  TierCounters();
  NewestStateKept();
  SlotFrontiers();
  SharedSaveRoom();
  SlotOnlySession();
  StaleSession();
  Probation();
  SpillHook();
  SpillRoom();
  QueueInTheBudget();
  HostReserve();
  PdBaseLeases();
  SupersededFirst();
  HeaderFrontier();
  KeyedEntries();
  TailRules();
  SessionRules();
  MissedTail();
  Peek();
  ResidentRules();
  ImageKeys();
  auto ledger = std::make_shared<Ledger>();
  std::vector<int> ids(40); std::iota(ids.begin(), ids.end(), 1);
  ConversationPolicy policy; policy.prefill_rows = 8;
  const auto snapshot = [&](size_t frontier) {
    auto s = std::make_shared<Snapshot>(); s->hist.assign(ids.begin(), ids.begin()+frontier);
    s->resume.length = frontier; s->resume.prompt_only = true; s->resume.prompt_boundary = 39;
    s->bytes.resize(32); return std::shared_ptr<const Snapshot>(s);
  };
  {
    BatchConversationCache<Snapshot> cache(128, ledger);
    assert(cache.Capture(ids, policy, {16, CacheRetention::Session}, 64, size_t(9)<<30, [&] { return snapshot(16); }));
    assert(cache.Find(ids, policy, 39, 40, 8)->retention == CacheRetention::Session);
    assert(!cache.Find(ids, policy, 8, 40, 8));
    assert(!cache.Find(ids, policy, 39, 8, 8));
    assert(cache.Capture(ids, policy, {24, CacheRetention::Shared}, 64, size_t(9)<<30, [&] { return snapshot(24); }));
    auto live_peer = cache.Find(ids, policy, 39, 40, 8);
    assert(live_peer->retention == CacheRetention::Shared);
    const auto peer_hist = live_peer->snapshot->hist;
    assert(!cache.Find(ids, policy, 8, 40, 8));
    assert(cache.Find(ids, policy, 16, 40, 8)->snapshot->hist.size() == 16);
    auto spec = policy; spec.spec = 2;
    assert(!cache.Find(ids, spec, 39, 40, 8));
    assert(!cache.Capture(ids, spec, {32, CacheRetention::Session}, 64, size_t(9)<<30, [&] { return snapshot(32); }));
    assert(!cache.Capture(ids, policy, {31, CacheRetention::Session}, 64, size_t(9)<<30, [&] { return snapshot(31); }));
    assert(!cache.Capture(ids, policy, {32, CacheRetention::Session}, 64, size_t(7)<<30, [&] { return snapshot(32); }));
    assert(!cache.Capture(ids, policy, {32, CacheRetention::Session}, 64, size_t(9)<<30,
                         []() -> std::shared_ptr<const Snapshot> { throw std::bad_alloc(); }));
    assert(cache.Bytes() <= 128);
    assert(cache.Capture(ids, policy, {32, CacheRetention::Session}, 64, size_t(9)<<30, [&] { return snapshot(32); }));
    assert(cache.Find(ids, policy, 39, 40, 8)->snapshot->hist.size() == 32);
    assert(cache.Evictions() > 0 && live_peer->snapshot->hist == peer_hist);
    assert(!BatchCacheConsumerCompatible(live_peer->snapshot->resume, 40, 8, 40, 8));
    assert(BatchCacheFrontiers(40, 39, 8).front().position == 32);
    assert(BatchCacheFrontiers(7, 6, 8).empty());
    const auto both = BatchCacheFrontiers(40, 39, 8, 20);
    assert(both.size() == 2 && both[0].position == 16 && both[0].retention == CacheRetention::Shared);
    assert(both[1].position == 32 && both[1].retention == CacheRetention::Session);
    assert(BatchCacheFrontiers(40, 39, 8, 35).size() == 1);  // same grid cell as the session frontier
    // A shared prefix that ends in the session frontier cell keeps the shared class (engine-tests 2768c27).
    assert(BatchCacheFrontiers(40, 39, 8, 35).front().retention == CacheRetention::Shared);
    assert(BatchCacheFrontiers(40, 39, 8, 5).size() == 1);   // below one chunk: nothing to share
    assert(BatchCacheFrontiers(40, 12, 8, 30).front().position == 8);  // never beyond the stable boundary
    // A grid point inside the generation prompt (an earlier soak run: prompt 57,345 = 14 x 4096 + 1, boundary
    // 57,341). The next turn repeats the header up to its last token, so the 57,344 state is saved too.
    const auto header = BatchCacheFrontiers(57345, 57341, 4096);
    assert(header.size() == 2 && header[0].position == 53248 && header[1].position == 57344);
    assert(header[1].retention == CacheRetention::Session);
    assert(BatchCacheFrontiers(57346, 57341, 4096).size() == 2 && BatchCacheFrontiers(57344, 57341, 4096).size() == 1);
    assert(BatchCacheFrontiers(57345, 0, 4096).size() == 1);  // no boundary: the frontier is already the last grid point
    // The header state is valid for a later prompt that repeats it, although it passes the capturing boundary.
    {
      BatchConversationCache<Snapshot> header_cache(1000, ledger);
      std::vector<int> prompt(25); std::iota(prompt.begin(), prompt.end(), 1);
      assert(header_cache.Capture(prompt, policy, BatchCacheFrontiers(25, 22, 8)[1], 64, size_t(9)<<30, [&] {
        auto s = std::make_shared<Snapshot>(); s->hist.assign(prompt.begin(), prompt.begin() + 24);
        s->resume.length = 24; s->resume.prompt_only = true; s->resume.prompt_boundary = 0; s->bytes.resize(32);
        return std::shared_ptr<const Snapshot>(s);
      }));
      auto next = prompt; next[24] = 99; next.resize(40, 7);
      assert(header_cache.Find(next, policy, 38, 40, 8)->snapshot->hist.size() == 24);
    }
  }
  {
    // Session replay (G15): at a full cache the host-memory reserve counts the entries that the budget evicts.
    // Measured: a 106K session (served layout, 10 GiB) kept no third tail, because the reserve check ran on the
    // memory measured before eviction freed the older tail and frontier.
    BatchConversationCache<Snapshot> full(256, ledger);
    const auto make = [&](size_t length) {
      auto s = std::make_shared<Snapshot>(); s->hist.assign(ids.begin(), ids.begin() + length);
      s->resume.length = length; s->bytes.resize(32);
      return std::shared_ptr<const Snapshot>(s);
    };
    const uint64_t reserve = uint64_t(8) << 30;
    assert(full.CaptureTail(std::span<const int>(ids.data(), 21), policy, 200, reserve + 300, [&] { return make(21); }));
    // 100 bytes of host memory beyond the reserve, but saving evicts the older 200-byte tail first.
    assert(full.CaptureTail(std::span<const int>(ids.data(), 30), policy, 200, reserve + 100, [&] { return make(30); }));
    assert(full.FindTail(ids, policy)->snapshot->hist.size() == 30 && full.Bytes() == 200);
    // Without enough memory even after eviction, nothing is saved, and nothing is evicted: the old tail stays.
    assert(!full.CaptureTail(std::span<const int>(ids.data(), 35), policy, 200, reserve - 300, [&] { return make(35); }));
    assert(full.Bytes() == 200 && full.FindTail(ids, policy)->snapshot->hist.size() == 30);
    // Each try is visible (crucible_turn): its length, the result, and why a save was refused.
    assert(full.Status().attempts == 3 && full.Status().entries == 1 && full.Status().evictions == 1);
    assert(full.Status().last.tokens == 35 && !full.Status().last.saved && full.Status().last.refused == "host");
    assert(!full.CaptureTail(std::span<const int>(ids.data(), 36), policy, 300, reserve + 900, [&] { return make(36); }));
    assert(full.Status().last.refused == "budget" && full.Status().attempts == 4);
    // The hit above confirmed the 30 tail: a speculative tail cannot push it out, a trusted one replaces it.
    assert(!full.CaptureTail(std::span<const int>(ids.data(), 37), policy, 200, reserve + 900, [&] { return make(37); }));
    assert(full.Status().last.refused == "protected" && full.Bytes() == 200);
    assert(full.CaptureTail(std::span<const int>(ids.data(), 37), policy, 200, reserve + 900, [&] { return make(37); },
                            true));
    assert(full.Status().last.saved && full.Status().last.tokens == 37 && full.Status().last.refused.empty());
  }
  {
    // Host memory, not the budget, can force eviction: evict only what the reserve needs.
    BatchConversationCache<Snapshot> roomy(1000, ledger);
    const auto make = [&](size_t length) {
      auto s = std::make_shared<Snapshot>(); s->hist.assign(ids.begin(), ids.begin() + length);
      s->resume.length = length; s->bytes.resize(32);
      return std::shared_ptr<const Snapshot>(s);
    };
    const uint64_t reserve = uint64_t(8) << 30;
    assert(roomy.CaptureTail(std::span<const int>(ids.data(), 10), policy, 200, reserve + 1000, [&] { return make(10); }));
    // The budget has room, but host memory is 100 bytes short: the older tail leaves, the new one is saved.
    assert(roomy.CaptureTail(std::span<const int>(ids.data(), 20), policy, 200, reserve + 100, [&] { return make(20); }));
    assert(roomy.Bytes() == 200 && roomy.FindTail(ids, policy)->snapshot->hist.size() == 20);
  }
  {
    // Session replay (G15): tails at any length, found only by FindTail; the default Find never returns them.
    BatchConversationCache<Snapshot> cache(256, ledger);
    const auto tail = [&](size_t length, int replay) {
      auto s = std::make_shared<Snapshot>(); s->hist.assign(ids.begin(), ids.begin() + length);
      s->resume.length = length; s->resume.replay = replay; s->bytes.resize(32);
      return std::shared_ptr<const Snapshot>(s);
    };
    const std::span<const int> hist(ids.data(), 21);
    assert(cache.CaptureTail(hist, policy, 64, size_t(9)<<30, [&] { return tail(21, 3); }));
    assert(!cache.Find(ids, policy, 39, 40, 8));
    const auto found = cache.FindTail(ids, policy);
    assert(found && found->snapshot->resume.replay == 3 && found->snapshot->hist.size() == 21);
    // The whole prompt must not come from a tail: one row has to predict the first token.
    assert(!cache.FindTail(std::span<const int>(ids.data(), 21), policy));
    auto edited = ids; edited[5] = 0;
    assert(!cache.FindTail(edited, policy));
    // A prompt state, a wrong length, or MTP state is an engine fault (as in Capture), not a cache miss.
    const auto refused = [&](auto create) {
      try { cache.CaptureTail(hist, policy, 64, size_t(9)<<30, create); assert(false); }
      catch (const std::runtime_error&) {}
    };
    refused([&] { return snapshot(21); });
    refused([&] { return tail(20, 0); });
    refused([&] {
      auto s = std::make_shared<Snapshot>(*tail(21, 0)); s->resume.mpos = 4; return std::shared_ptr<const Snapshot>(s);
    });
    auto spec = policy; spec.spec = 2;
    assert(!cache.CaptureTail(hist, spec, 64, size_t(9)<<30, [&] { return tail(21, 0); }));
    assert(!cache.CaptureTail(hist, policy, 64, size_t(7)<<30, [&] { return tail(21, 0); }));
    assert(cache.Bytes() <= 256);
  }
  {
    // Round 1 H1 + M2 regressions:
    // A: concurrent smaller MakeRoom succeeds while an oversized staged read pushes Outside() above budget.
    // B: oversized MakeRoom evicts evictable Session entries when host RAM above reserve is tight.
    // M2: HasSharedKey returns "present" (non-direct refusal) instead of "protected".
    BatchConversationCache<Snapshot> cache(400, ledger);
    const uint64_t reserve = uint64_t(8) << 30;
    size_t staged = 0;
    cache.SetOutside([&] { return staged; });
    assert(cache.MakeRoom(512, reserve + 4096));
    staged = 512;
    assert(cache.MakeRoom(128, reserve + 4096));
    staged = 0;

    // Populate 350 B of evictable Session tail, then request a 512 B oversized read with only 200 B free above reserve.
    const auto tail = [&](size_t length) {
      auto s = std::make_shared<Snapshot>(); s->hist.assign(ids.begin(), ids.begin() + length);
      s->resume.length = length; s->bytes.resize(32);
      return std::shared_ptr<const Snapshot>(s);
    };
    assert(cache.CaptureTail(std::span<const int>(ids.data(), 18), policy, 350, reserve + 4096, [&] { return tail(18); }));
    assert(cache.Bytes() == 350);
    assert(cache.MakeRoom(512, reserve + 200));
    assert(cache.Bytes() == 0);

    // M2: duplicate Session capture on an existing Shared key refuses with "present", not "protected".
    const CacheFrontier shared_f{16, CacheRetention::Shared, false};
    const CacheFrontier sess_f{16, CacheRetention::Session, false};
    assert(cache.Capture(ids, policy, shared_f, 100, reserve + 4096, [&] { return snapshot(16); }));
    assert(!cache.Capture(ids, policy, sess_f, 100, reserve + 4096, [&] { return snapshot(16); }));
    assert(std::string_view(cache.LastRefusal()) == "present");
    assert(!cache.CaptureTail(std::span<const int>(ids.data(), 16), policy, 100, reserve + 4096, [&] { return tail(16); }));
    assert(std::string_view(cache.LastRefusal()) == "present");
  }
  {
    // Round 2 H1 + L1 regressions:
    // 1. Concurrent normal reads whose sum exceeds budget must still enforce budget (monotonicity):
    //    MakeRoom(64) and MakeRoom(65) both refuse "protected" when protected A=64 and staged=64 under budget=128.
    // 2. Writer-queue bytes in Outside() must not disable budget checks for normal reads.
    // 3. Oversized MakeRoom beside a Shared frontier preserves the Shared entry and evicts Session victims only when
    //    host RAM above reserve is tight.
    BatchConversationCache<Snapshot> cache(128, ledger, 2, 0, false);
    const uint64_t memory = uint64_t(64) << 30;
    size_t staged = 0, queued = 0;
    cache.SetOutside([&] { return staged; });
    cache.SetQueued([&] { return queued; });
    assert(cache.Capture(ids, policy, {16, CacheRetention::Session}, 64, memory, [&] { return snapshot(16); }));
    staged = 64;
    assert(!cache.MakeRoom(64, memory, [](std::span<const int>, const ConversationPolicy&) { return false; }));
    assert(std::string_view(cache.LastRefusal()) == "protected");
    assert(!cache.MakeRoom(65, memory, [](std::span<const int>, const ConversationPolicy&) { return false; }));
    assert(std::string_view(cache.LastRefusal()) == "protected");
    // Writer queue exceeding budget must not bypass budget enforcement for a normal read.
    staged = 0;
    queued = 256;
    assert(!cache.MakeRoom(64, memory, [](std::span<const int>, const ConversationPolicy&) { return false; }));
    assert(std::string_view(cache.LastRefusal()) == "protected");
    queued = 0;
    // Also verify UINT64_MAX available does not wrap unsigned addition in refusal classification.
    assert(!cache.MakeRoom(96, UINT64_MAX, [](std::span<const int>, const ConversationPolicy&) { return false; }));
    assert(std::string_view(cache.LastRefusal()) == "protected");

    // Shared frontier (100 B) + evictable Session tail (200 B) under budget=400 B (room=300 B).
    BatchConversationCache<Snapshot> mixed(400, ledger);
    const uint64_t reserve = uint64_t(8) << 30;
    const auto tail = [&](size_t length) {
      auto s = std::make_shared<Snapshot>(); s->hist.assign(ids.begin(), ids.begin() + length);
      s->resume.length = length; s->bytes.resize(32);
      return std::shared_ptr<const Snapshot>(s);
    };
    assert(mixed.Capture(ids, policy, {16, CacheRetention::Shared}, 100, reserve + 4096, [&] { return snapshot(16); }));
    assert(mixed.CaptureTail(std::span<const int>(ids.data(), 18), policy, 200, reserve + 4096, [&] { return tail(18); }));
    // Oversized read (350 B > room 300 B) with ample host RAM keeps both entries.
    assert(mixed.MakeRoom(350, reserve + 4096));
    assert(mixed.Bytes() == 300);
    // Oversized read (350 B > room 300 B) with tight host RAM (reserve + 200 B) evicts Session tail, keeps Shared.
    assert(mixed.MakeRoom(350, reserve + 200));
    assert(mixed.Bytes() == 100 && mixed.Find(ids, policy, 39, 40, 8));

    // Unrelated Session save can evict another session's Shared frontier when no Session victim exists,
    // while a session never evicts its own Shared frontier (served_cache_soak_test regression).
    BatchConversationCache<Snapshot> cross(100, ledger, 1, 0, true);
    const auto other = Tokens(9000, 40);
    assert(cross.Capture(ids, policy, {16, CacheRetention::Shared}, 100, reserve + 4096, [&] { return snapshot(16); }));
    assert(!cross.Capture(ids, policy, {24, CacheRetention::Session}, 100, reserve + 4096, [&] { return snapshot(24); }));
    assert(std::string_view(cross.LastRefusal()) == "protected");
    assert(cross.Capture(other, policy, {16, CacheRetention::Session}, 100, reserve + 4096, [&] {
      auto s = std::make_shared<Snapshot>(); s->hist.assign(other.begin(), other.begin() + 16);
      s->resume.length = 16; s->resume.prompt_only = true; s->resume.prompt_boundary = 39; s->bytes.resize(32);
      return std::shared_ptr<const Snapshot>(s);
    }));
    assert(!cross.Find(ids, policy, 39, 40, 8) && cross.Find(other, policy, 39, 40, 8));
  }
  assert(ledger->allocated == ledger->released);
}
