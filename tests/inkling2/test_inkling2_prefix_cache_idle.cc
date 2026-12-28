// #375 for a cache of whole conversations: a busy conversation must not take the only snapshot of an idle one, and a client
// that does not send its replies back must still find its last prompt.
#include "../../engine/model/inkling2/prefix_cache.h"

#include <cstdio>
#include <optional>
#include <random>
#include <vector>

using namespace crucible::inkling2;
using Cache = Inkling2PrefixCache<int>;
using Rows = std::vector<Inkling2CacheRow>;
static int failures = 0;
#define CHECK(x) do { if (!(x)) { ++failures; std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); } } while (0)

static constexpr size_t kMaxRows = 200;
// Each snapshot costs the same, so a budget is a number of entries.
static constexpr size_t kSnapshot = 4096;
static size_t Budget(size_t entries) { return entries * Cache::EntryBytes(kSnapshot, kMaxRows); }
static size_t SnapshotBytes(size_t rows) { return Cache::EntryBytes(kSnapshot, kMaxRows) - Cache::EntryBytes(0, rows); }

static Rows Text(int chat, size_t n, size_t shared = 0) {
  Rows rows;
  for (size_t i = 0; i < n; ++i) rows.push_back({i < shared ? int(i) : chat * 100000 + int(i), {4, false}});
  return rows;
}
static bool Put(Cache& cache, const Rows& rows, size_t prompt_rows, int drafts = 0, Cache::Tenant tenant = {}) {
  return cache.Put(tenant, rows, SnapshotBytes(rows.size()), drafts, false, [&] { return std::optional(int(rows.size())); },
                   prompt_rows);
}
static bool Put(Cache& cache, const Rows& prompt) { return Put(cache, prompt, prompt.size()); }
static size_t Reuse(Cache& cache, const Rows& prompt) {
  const int* hit = cache.Find({}, prompt);
  return hit ? size_t(*hit) : 0;
}

// One conversation. Each turn restores, saves its prompt, and saves the prompt with the reply.
struct Chat {
  int id;
  bool repeats;  // The client sends the reply back in the next prompt.
  Rows prompt, reply;
  int nonce = 0;

  Chat(int chat, bool repeats_replies, size_t rows, size_t shared = 0)
      : id(chat), repeats(repeats_replies), prompt(Text(chat, rows, shared)) {}
  void Grow(Rows& rows, size_t n) {
    while (n--) rows.push_back({id * 100000 + 50000 + nonce++, {4, false}});
  }
  // Returns the reused rows of the prompt.
  size_t Turn(Cache& cache, size_t reply_rows, size_t next_rows) {
    const size_t reused = Reuse(cache, prompt);
    Put(cache, prompt);  // Another chat can have stored the same one.
    Rows longer = prompt;
    Grow(longer, 1);
    CHECK(Reuse(cache, longer) == prompt.size());
    reply = prompt;
    Grow(reply, reply_rows);
    CHECK(Put(cache, reply, prompt.size()));
    last_prompt = prompt.size();
    if (repeats) prompt = reply;
    Grow(prompt, next_rows);
    return reused;
  }
  size_t last_prompt = 0;
};

// Idle conversations next to one that works for 30 turns, for both kinds of client.
static void TestIdleConversationsStay() {
  for (const bool repeats : {false, true}) {
    Cache cache(Budget(6));
    std::vector<Chat> idle;
    for (int c = 1; c <= 4; ++c) idle.emplace_back(c, repeats, 100).Turn(cache, 4, 2);
    Chat busy(9, repeats, 20);
    for (int turn = 0; turn < 30; ++turn) {
      const size_t last = busy.last_prompt, reply = busy.reply.size();
      const size_t reused = busy.Turn(cache, 3, 2);
      CHECK(turn == 0 || reused == (repeats ? reply : last));
    }
    int kept = 0;
    for (Chat& chat : idle) kept += Reuse(cache, chat.prompt) >= chat.last_prompt;
    std::printf("client %s its replies: %d of 4 idle conversations keep a snapshot\n", repeats ? "repeats" : "drops", kept);
    CHECK(kept == 4);
  }
}

// After one repeated reply, the snapshot of a reply replaces the snapshot of its prompt, so a conversation needs one entry.
static void TestRepeatedReplyReplacesItsPrompt() {
  Cache cache(Budget(4));
  Chat busy(9, true, 20);
  for (int turn = 0; turn < 2; ++turn) busy.Turn(cache, 3, 2);
  for (int c = 1; c <= 3; ++c) CHECK(Put(cache, Text(c, 100)));
  for (int turn = 0; turn < 20; ++turn) {
    const size_t reply = busy.reply.size();
    CHECK(busy.Turn(cache, 3, 2) == reply);
  }
  for (int c = 1; c <= 3; ++c) CHECK(Reuse(cache, Text(c, 110)) == 100);
}

// Two conversations with the same first prompt. The one that goes on must not make the other look finished.
static void TestSameFirstPrompt() {
  for (const bool repeats : {false, true}) {
    for (const size_t entries : {3, 4, 6}) {
      Cache cache(Budget(entries));
      Chat idle(1, repeats, 100, 100), busy(2, repeats, 100, 100);
      idle.Turn(cache, 4, 2);
      for (int turn = 0; turn < 10; ++turn) {
        const size_t last = busy.last_prompt;
        CHECK(busy.Turn(cache, 3, 2) >= last);
      }
      const size_t reused = Reuse(cache, idle.prompt);
      CHECK(reused >= idle.last_prompt);
      // A client that sends its replies back shows only that its own reply is in use. The idle one keeps its reply too.
      CHECK(!repeats || entries < 6 || reused == idle.reply.size());
    }
  }
}

// A client that sends a prompt twice (a retry, two samples) must not fill the cache with its old turns.
static void TestPromptsSentTwice() {
  Cache cache(Budget(5));
  std::vector<Chat> idle;
  for (int c = 1; c <= 3; ++c) idle.emplace_back(c, false, 100).Turn(cache, 4, 2);
  Chat busy(9, false, 20);
  for (int turn = 0; turn < 8; ++turn) {
    busy.Turn(cache, 3, 2);
    CHECK(!Put(cache, Rows(busy.reply.begin(), busy.reply.begin() + long(busy.last_prompt))));
  }
  for (Chat& chat : idle) CHECK(Reuse(cache, chat.prompt) >= chat.last_prompt);
}

static void TestSharedStartStays() {
  Cache cache(Budget(4));
  CHECK(Put(cache, Text(0, 80, 80)));  // The system prompt.
  CHECK(Put(cache, Text(1, 90, 80)) && Put(cache, Text(2, 90, 80)));
  CHECK(Reuse(cache, Text(1, 95, 80)) == 90 && Reuse(cache, Text(2, 95, 80)) == 90);
  CHECK(Put(cache, Text(2, 98, 80)) && Put(cache, Text(2, 99, 80)));
  CHECK(Reuse(cache, Text(3, 95, 80)) == 80);
}

static void TestVictimRules() {
  {  // The incoming turn replaces the turn before it, also when nothing else continues that one.
    Cache cache(Budget(2));
    CHECK(Put(cache, Text(1, 90)) && Put(cache, Text(2, 90)) && Put(cache, Text(2, 95)));
    CHECK(Reuse(cache, Text(1, 99)) == 90 && Reuse(cache, Text(2, 99)) == 95);
  }
  {  // The same text of another tenant continues nothing.
    Cache cache(Budget(2));
    CHECK(Put(cache, Text(1, 90)) && Put(cache, Text(2, 90)));
    CHECK(Reuse(cache, Text(1, 99)) == 90);
    CHECK(Put(cache, Text(1, 95), 95, 0, {1}));
    CHECK(Reuse(cache, Text(1, 99)) == 90 && Reuse(cache, Text(2, 99)) == 0);
  }
  {  // A longer entry without draft rows does not replace one that has them.
    Cache cache(Budget(2));
    CHECK(Put(cache, Text(1, 90), 90, /*drafts=*/8) && Put(cache, Text(2, 90)));
    CHECK(Reuse(cache, Text(1, 91)) == 90 && Put(cache, Text(1, 95)));
    CHECK(Reuse(cache, Text(1, 91)) == 90 && Reuse(cache, Text(2, 99)) == 0);
  }
  {  // Of the entries with the same loss, the least recently used one leaves first.
    Cache cache(Budget(3));
    CHECK(Put(cache, Text(1, 90)) && Put(cache, Text(1, 92)) && Put(cache, Text(1, 94)) && Put(cache, Text(1, 96)));
    CHECK(Reuse(cache, Text(1, 91)) == 0 && Reuse(cache, Text(1, 93)) == 92);
  }
  {  // A reply leaves before the only entry of another text, and its prompt stays. Without its prompt, it stays too.
    Cache cache(Budget(3));
    CHECK(Put(cache, Text(1, 90)) && Put(cache, Text(2, 90)) && Put(cache, Text(2, 95), 90));
    CHECK(Put(cache, Text(3, 90)));
    CHECK(Reuse(cache, Text(1, 99)) == 90 && Reuse(cache, Text(2, 99)) == 90 && Reuse(cache, Text(3, 99)) == 90);
    Cache alone(Budget(2));
    CHECK(Put(alone, Text(1, 90)) && Put(alone, Text(2, 95), 90) && Put(alone, Text(3, 90)));
    CHECK(Reuse(alone, Text(1, 99)) == 0 && Reuse(alone, Text(2, 99)) == 95);
  }
  {  // A text of two requests stays longer than a reply that has its prompt, also when it is older.
    Cache cache(Budget(4));
    CHECK(Put(cache, Text(1, 90)) && !Put(cache, Text(1, 90)) && Put(cache, Text(1, 95)));
    CHECK(Put(cache, Text(2, 90)) && Put(cache, Text(2, 95), 90) && Put(cache, Text(3, 90)));
    CHECK(Reuse(cache, Text(1, 94)) == 90 && Reuse(cache, Text(2, 99)) == 90);
  }
  {  // A prompt that equals a stored reply shows that the client sent the reply back.
    Cache cache(Budget(3));
    CHECK(Put(cache, Text(1, 90)) && Put(cache, Text(1, 95), 90) && !Put(cache, Text(1, 95)));
    CHECK(Put(cache, Text(2, 90)) && Put(cache, Text(3, 90)));
    CHECK(Reuse(cache, Text(1, 99)) == 95 && Reuse(cache, Text(1, 94)) == 0);
  }
}

// Random turns of k conversations with one more entry than conversations: each next prompt finds at least the last prompt
// of its conversation. A start that all of them share takes one entry more, and so does the same first prompt.
static void FuzzLastPromptStays() {
  size_t turns = 0, whole_replies = 0;
  for (unsigned seed = 1; seed <= 400; ++seed) {
    std::mt19937 rng(seed);
    const size_t chats = 1 + rng() % 6, shared = 20 * (rng() % 3);  // 0, a shared start of 20 rows or the same 40 rows.
    Cache cache(Budget(chats + 1 + (shared ? 1 : 0)));
    if (shared == 20) CHECK(Put(cache, Text(0, shared, shared)));
    std::vector<Chat> all;
    for (size_t c = 0; c < chats; ++c) {
      all.emplace_back(int(c) + 1, rng() % 2, shared == 40 ? 40 : 30 + rng() % 10, shared);
    }
    for (int step = 0; step < 200; ++step) {
      Chat& chat = all[rng() % chats];
      if (chat.prompt.size() > kMaxRows - 10) break;
      const size_t last = chat.last_prompt, reply = chat.reply.size();
      const size_t reused = chat.Turn(cache, 1 + rng() % 5, 1 + rng() % 4);
      CHECK(reused >= last);
      CHECK(cache.UsedBytes() <= cache.MaxBytes());
      ++turns, whole_replies += chat.repeats && reused == reply;
      if (failures) { std::fprintf(stderr, "seed %u step %d\n", seed, step); return; }
    }
  }
  std::printf("random turns that found their last prompt: %zu, with the reply: %zu\n", turns, whole_replies);
  CHECK(whole_replies > turns / 8);
}

int main() {
  TestIdleConversationsStay();
  TestRepeatedReplyReplacesItsPrompt();
  TestSameFirstPrompt();
  TestPromptsSentTwice();
  TestSharedStartStays();
  TestVictimRules();
  FuzzLastPromptStays();
  std::printf(failures ? "FAILED\n" : "PASS: test_inkling2_prefix_cache_idle\n");
  return failures != 0;
}
