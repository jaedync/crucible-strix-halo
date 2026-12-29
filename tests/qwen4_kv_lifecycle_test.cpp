// Lifecycle tests of the Qwen4 paged KV controller. A refused or failed step must leave the leases, the shared blocks, the
// checkpoints and the segments in a state that the next step can use. The model is tests/formal/qsa-kv-slab.
#include "../engine/runtime/qwen4_kv_pool.h"
#include "../engine/runtime/retained_prefix.h"
#include "mock_qsa_kv_slab.h"
#include "spill_test_helpers.h"

#include <array>
#include <cstdlib>
#include <filesystem>
#include <map>
#include <new>
#include <random>
#include <unistd.h>

// ASan-safe allocation-countdown OOM injector for host-OOM tests.
static thread_local long g_fail_after = -1;

[[gnu::noinline]] void* operator new(size_t bytes) {
  if (g_fail_after >= 0 && g_fail_after-- == 0) throw std::bad_alloc();
  if (void* p = std::malloc(bytes ? bytes : 1)) return p;
  throw std::bad_alloc();
}
[[gnu::noinline]] void* operator new(size_t bytes, const std::nothrow_t&) noexcept {
  if (g_fail_after >= 0 && g_fail_after-- == 0) return nullptr;
  return std::malloc(bytes ? bytes : 1);
}
[[gnu::noinline]] void operator delete(void* p) noexcept { std::free(p); }
[[gnu::noinline]] void operator delete(void* p, size_t) noexcept { ::operator delete(p); }
[[gnu::noinline]] void operator delete(void* p, const std::nothrow_t&) noexcept { ::operator delete(p); }

using namespace crucible;

namespace {

constexpr size_t kPageBytes = 64, kStateBytes = 32;

// The host store holds 4 checkpoints, the least that the controller allows.
QsaKvPoolOptions SmallPool(int slots, uint32_t pages_per_segment, uint32_t max_segments) {
  QsaKvPoolOptions opts;
  opts.max_slots = slots;
  opts.pages_per_segment = pages_per_segment;
  opts.min_segments = 1;
  opts.max_segments = max_segments;
  opts.page_payload_bytes = opts.page_budget_bytes = kPageBytes;
  opts.recurrent_checkpoint_bytes = kStateBytes;
  opts.cache_budget_bytes = 4 * kStateBytes;
  return opts;
}

nemochonk::HostPressureSample HostWith(uint64_t available_bytes) {
  nemochonk::HostPressureSample sample;
  sample.host_available_bytes = available_bytes;
  sample.valid = true;
  return sample;
}

struct Rig {
  MockQsaKvSlab slab;
  QsaUnifiedKvController ctrl;
  explicit Rig(const QsaKvPoolOptions& opts) : slab(kPageBytes, kStateBytes, opts.max_slots), ctrl(slab, opts) {
    ctrl.SetHostPressureOverrideForTest(HostWith(64ULL << 30));
  }
  QsaOpenResult Open(uint64_t id, int slot, const std::vector<int32_t>& ids, const char* cache = "auto",
                     size_t shared_start = 0) {
    return ctrl.OpenRequest(id, slot, id, kLocalTenant, ids, {}, cache, std::numeric_limits<size_t>::max(), shared_start);
  }
  // A pass wrote the rows below `rows`. At a page end the state gets a checkpoint.
  void Write(int slot, size_t rows, uint8_t state = 0) {
    ctrl.CanonicalizeCompleted(slot, rows);
    slab.StampGdn(slot, state);
    ctrl.SaveRecurrentCheckpointAt(slot, rows);
  }
  void Seed(uint64_t id, const std::vector<int32_t>& ids, uint8_t state) {
    CHECK(Open(id, 0, ids).ok);
    Write(0, ids.size(), state);
    ctrl.ReleaseSlot(0, ids.size(), /*keep_in_cache=*/true);
  }
};

// A pool with an SSD tier in a folder that ends with the test.
struct DiskRig {
  struct Folder {
    std::filesystem::path path;
    explicit Folder(const char* name)
        : path(std::filesystem::temp_directory_path() / (std::string(name) + "-" + std::to_string(::getpid()))) {
      std::filesystem::remove_all(path);
    }
    ~Folder() { std::filesystem::remove_all(path); }
  };
  Folder folder;  // Before the rig: the writer thread of the rig must end before the folder goes.
  Rig rig;
  explicit DiskRig(QsaKvPoolOptions opts, const char* name) : folder(name), rig(WithDisk(std::move(opts), folder.path)) {}
  static QsaKvPoolOptions WithDisk(QsaKvPoolOptions opts, const std::filesystem::path& dir) {
    opts.state_dir = dir.string();
    opts.state_disk_gib = opts.state_disk_write_gib_per_day = 1;
    opts.runtime_identity_key = "qwen4-lifecycle";
    return opts;
  }
};

template <class Error, class F>
bool Throws(F f) {
  try {
    f();
  } catch (const Error&) {
    return true;
  }
  return false;
}

// ISM-03: the stop wrote "refresh", which is also the mode of a PD open that waits for its promotion.
void TestNoPromotionAfterAStop() {
  const auto ids = MakeTokens(10, 129);
  for (const bool shared : {true, false}) {
    Rig rig(SmallPool(2, 8, 1));
    CHECK(rig.Open(1, 0, ids, shared ? "auto" : "refresh").ok);
    rig.Write(0, 64);
    rig.ctrl.StopSharing(0);
    rig.ctrl.PromotePdRestoredSlot(0);
    rig.Write(0, 128);
    rig.ctrl.ReleaseSlot(0, 129, /*keep_in_cache=*/true);
    CHECK(rig.Open(2, 0, ids).matched_tokens == (shared ? 64u : 0u));
  }
  Rig rig(SmallPool(2, 8, 1));
  CHECK(rig.Open(1, 0, ids, "bypass").ok);
  rig.ctrl.StopSharing(0);
  rig.ctrl.PromotePdRestoredSlot(0);
  rig.ctrl.ReleaseSlot(0, 129, /*keep_in_cache=*/true);
  CHECK(rig.ctrl.Pool().Counts().free_pages == 8);
}

// ISM-03: other slots could push a matched checkpoint out of the host store before its slot loaded it. The slot then ran
// with a reset state behind its matched pages.
void TestMatchedCheckpointStaysUntilTheFirstRow() {
  Rig rig(SmallPool(5, 64, 1));
  std::array<std::vector<int32_t>, 4> prompts;
  for (int i = 0; i < 4; ++i) {
    prompts[size_t(i)] = MakeTokens(1000 * (i + 1), 64);
    rig.Seed(uint64_t(i + 1), prompts[size_t(i)], uint8_t(10 + i));
    prompts[size_t(i)].push_back(7);
  }
  for (int i = 0; i < 4; ++i) CHECK(rig.Open(uint64_t(10 + i), i, prompts[size_t(i)]).matched_tokens == 64);
  CHECK(rig.slab.restore_gdn_calls == 0);  // the caller resets the slot after the open, so an earlier load is lost work
  CHECK(rig.Open(20, 4, MakeTokens(9000, 192)).ok);
  rig.Write(4, 64, 50);
  CHECK(rig.ctrl.CheckpointStoreSizeForTest() == 5);  // the 4 older ones are in use
  for (int i = 0; i < 4; ++i) {
    rig.slab.StampGdn(i, 0);
    rig.ctrl.RestoreSlotRecurrentCheckpoint(i);
    CHECK(rig.slab.ReadGdn(i)[0] == uint8_t(10 + i));
  }
  CHECK(rig.slab.restore_gdn_calls == 4);
  rig.ctrl.CanonicalizeCompleted(0, 65);
  CHECK(Throws<std::logic_error>([&] { rig.ctrl.RestoreSlotRecurrentCheckpoint(0); }));
  rig.Write(4, 128, 51);
  CHECK(rig.ctrl.CheckpointStoreSizeForTest() == 4 && rig.ctrl.CheckpointLruSizeForTest() == 4);
  for (int i = 1; i < 4; ++i) rig.ctrl.RestoreSlotRecurrentCheckpoint(i);
  CHECK(Throws<std::logic_error>([&] { rig.ctrl.RestoreSlotRecurrentCheckpoint(0); }));
  rig.ctrl.Pool().CheckInvariants();
}

// The stored checkpoints of a text by position, and the position that each one links to. The position is 0 for no link. A
// link to a checkpoint of another text or tenant throws.
using Links = std::map<size_t, size_t>;
Links LinksOf(const QsaUnifiedKvController& ctrl, const std::vector<int32_t>& ids, const StateTenant& tenant = kLocalTenant) {
  const auto stored = ctrl.CheckpointLinksForTest();
  const auto plan = ctrl.Pool().PlanPrefix(tenant, ids);
  std::map<uint64_t, size_t> positions{{0, 0}};
  Links links;
  for (size_t block = 0; block < plan.matched_nodes.size(); ++block) {
    const auto meta = ctrl.Pool().GetNodeGdpCheckpoint(plan.matched_nodes[block]);
    if (!meta || !stored.contains(meta->checkpoint_id)) continue;
    const size_t position = (block + 1) * kKvPageTokens;
    links[position] = positions.at(stored.at(meta->checkpoint_id));
    positions[meta->checkpoint_id] = position;
  }
  return links;
}

// Each checkpoint links to the nearest stored one before it in its text.
bool NearestLinks(const Links& links) {
  size_t last = 0;
  for (const auto& [position, before] : links) {
    if (before != last) return false;
    last = position;
  }
  return true;
}

// Conversations of clients that share one slot. The state after a token depends on that token, so each restored
// checkpoint also proves its content. A client sends its whole text again, with or without the last answer.
struct Chats {
  using Text = std::vector<int32_t>;
  static constexpr size_t kLaunchRows = 16384;
  Rig rig;
  int32_t next_token = 1;
  uint64_t request = 0;
  explicit Chats(int checkpoints, int slots = 1) : rig(Options(checkpoints, slots)) {}
  static QsaKvPoolOptions Options(int checkpoints, int slots) {
    QsaKvPoolOptions opts = SmallPool(slots, 256, 16);
    opts.cache_budget_bytes = uint64_t(checkpoints) * kStateBytes;
    return opts;
  }
  void Add(Text& text, size_t tokens) {
    for (const size_t end = text.size() + tokens; text.size() < end;) text.push_back(next_token++);
  }
  Text New(size_t tokens) {
    Text text;
    Add(text, tokens);
    return text;
  }
  void Save(const Text& text, size_t tokens) {
    const size_t end = tokens / kKvPageTokens * kKvPageTokens;
    if (end == 0) return;
    rig.slab.StampGdn(0, uint8_t(text[end - 1]));
    rig.ctrl.SaveRecurrentCheckpointAt(0, end);
  }
  // Runs one request as the server does: a checkpoint at the end of each prefill launch, one near the end of the prompt
  // and one near the end of the answer. `shared` is the page boundary at the end of the shared start: the prefill cuts
  // there too. Returns how many tokens of the prompt it computed.
  size_t Ask(Text& text, size_t answer, size_t shared = 0) {
    const auto open = rig.Open(++request, 0, text, "auto", shared);
    CHECK(open.ok);
    rig.ctrl.RestoreSlotRecurrentCheckpoint(0);
    if (open.matched_tokens) CHECK(rig.slab.ReadGdn(0)[0] == uint8_t(text[open.matched_tokens - 1]));
    const size_t computed = text.size() - open.matched_tokens;
    const size_t cut = (text.size() - 1) / kKvPageTokens * kKvPageTokens;
    for (size_t row = open.matched_tokens; row < cut;) {
      row = std::min(row + kLaunchRows, row < shared ? std::min(shared, cut) : cut);
      rig.ctrl.CanonicalizeCompleted(0, row);
      Save(text, row);
    }
    rig.ctrl.CanonicalizeCompleted(0, text.size());
    Text reply;
    Add(reply, answer);
    text.insert(text.end(), reply.begin(), reply.end());
    CHECK(rig.ctrl.CommitDecodeTokens(0, reply).outcome == QsaCommitOutcome::Ok);
    Save(text, text.size());
    rig.ctrl.ReleaseSlot(0, text.size(), /*keep_in_cache=*/true);
    CHECK(rig.ctrl.CheckpointOrderSoundForTest());
    return computed;
  }
};

// One conversation waits while another one takes 40 messages. The store holds the checkpoints of 14 messages, and all
// pages of both stay in the pool. The next message of the first conversation must not start again from its first token or
// from an earlier launch, also when its client leaves out the last answer.
void TestIdleConversationKeepsItsCheckpoint() {
  for (const bool resends_answer : {true, false}) {
    Chats chats(28);
    const auto next = [&](Chats::Text& text, size_t tokens, size_t answer) {
      if (!resends_answer) text.resize(text.size() - answer);
      chats.Add(text, tokens);
      return chats.Ask(text, answer);
    };
    auto idle = chats.New(88920), busy = chats.New(58152);
    CHECK(chats.Ask(idle, 130) == 88920 && chats.Ask(busy, 130) == 58152);
    for (int message = 0; message < 40; ++message) CHECK(next(busy, 1500, 130) <= 1500 + kKvPageTokens);
    CHECK(chats.rig.ctrl.CheckpointStoreSizeForTest() == 28 && chats.rig.ctrl.Pool().Stats().cold_evictions == 0);
    CHECK(next(idle, 50, 130) <= 50 + 130 + kKvPageTokens);
    CHECK(next(busy, 1500, 130) <= 1500 + kKvPageTokens);
    chats.rig.ctrl.Pool().CheckInvariants();
  }
}

// Conversations start with the same tokens: a system prompt and tools. The checkpoint at the end of that start is far
// before the end of each of them, but clients come back to it. A new conversation must not compute the start again.
void TestSharedStartKeepsItsCheckpoint() {
  Chats chats(12);
  const auto start = chats.New(10240);
  std::array<Chats::Text, 2> open_chats;
  for (auto& text : open_chats) {
    text = start;
    chats.Ask(text, 10);
    text.resize(start.size());
    chats.Add(text, 30000);
    chats.Ask(text, 130);
  }
  for (int message = 0; message < 60; ++message) {
    chats.Add(open_chats[1], 300);
    CHECK(chats.Ask(open_chats[1], 130) <= 300 + kKvPageTokens);
  }
  auto fresh = start;
  chats.Add(fresh, 100);
  CHECK(chats.Ask(fresh, 10) <= 100 + kKvPageTokens);
}

// The same, but a long conversation saves its checkpoints before a request ends at the shared start. The checkpoint of the
// start then comes between stored ones, and the later ones must link to it. Without that, the store takes the start for
// an early part of one conversation and drops it.
void TestSharedStartSavedLateKeepsItsCheckpoint() {
  Chats chats(12);
  const auto start = chats.New(10240);
  auto first = start;
  chats.Add(first, 30000);
  chats.Ask(first, 130);
  auto second = start;
  chats.Add(second, 1);
  chats.Ask(second, 10);
  CHECK(LinksOf(chats.rig.ctrl, first).at(16384) == 10240);
  second.resize(start.size());
  for (int message = 0; message < 60; ++message) {
    chats.Add(second, 300);
    CHECK(chats.Ask(second, 130) <= 300 + kKvPageTokens);
    CHECK(LinksOf(chats.rig.ctrl, start).contains(10240));
  }
  auto fresh = start;
  chats.Add(fresh, 100);
  CHECK(chats.Ask(fresh, 10) <= 100 + kKvPageTokens);
}

// One chat grows and its client then compacts it: the next prompt is the shared start, a summary and the last messages. No
// other request goes back to the end of the start, so the tree does not show that it is an end. The request names it.
// Without that, the store drops the checkpoint there and the client computes the start again. In the second round another
// client names a new start with each message, so the chat keeps its place in the reserve only because it uses it.
void TestCompactedChatFindsItsSharedStart() {
  constexpr size_t kStart = 204 * kKvPageTokens;
  Chats chats(14);
  const auto start = chats.New(kStart);
  auto chat = start;
  chats.Add(chat, 2000);
  CHECK(chats.Ask(chat, 130, kStart) == kStart + 2000);
  for (int compaction = 0; compaction < 2; ++compaction) {
    for (int message = 0; message < 60; ++message) {
      chats.Add(chat, 1500);
      CHECK(chats.Ask(chat, 130, kStart) <= 1500 + 130 + kKvPageTokens);
      if (compaction) {
        auto other = chats.New(1024);
        chats.Add(other, 100);
        chats.Ask(other, 70, 1024);
      }
      CHECK(chats.rig.ctrl.CheckpointStoreSizeForTest() <= 14);
    }
    chat = start;
    chats.Add(chat, 5000);
    CHECK(chats.Ask(chat, 130, kStart) == 5000);
  }
  chats.rig.ctrl.Pool().CheckInvariants();
}

// Each request of a chat counts as a use of its start: an append on a held slot, and an open that matches a later
// checkpoint. The starts of other requests come later and would else take the two places that this store reserves.
void TestEachRequestUsesItsSharedStart() {
  for (const bool holds_slot : {true, false}) {
    auto opts = SmallPool(2, 256, 1);
    opts.cache_budget_bytes = 8 * kStateBytes;
    Rig rig(opts);
    const auto start = MakeTokens(1, 320);
    auto chat = start;
    for (const int token : MakeTokens(5000, 321)) chat.push_back(token);
    CHECK(rig.Open(1, 0, chat, "auto", 320).ok);
    rig.Write(0, 320, 1);
    rig.Write(0, 640, 2);
    rig.ctrl.CanonicalizeCompleted(0, chat.size());
    for (int i = 0; i < 12; ++i) {
      CHECK(rig.Open(uint64_t(10 + i), 1, MakeTokens(1000 * (i + 10), 640), "auto", 256).ok);
      rig.Write(1, 256, 3);
      rig.Write(1, 640, 4);
      rig.ctrl.ReleaseSlot(1, 640, /*keep_in_cache=*/true);
      if (holds_slot) {
        CHECK(rig.ctrl.ExtendPrompt(0, MakeTokens(90000 + 10 * i, 10)));
      } else {
        rig.ctrl.ReleaseSlot(0, chat.size(), /*keep_in_cache=*/true);
        CHECK(rig.Open(uint64_t(100 + i), 0, chat, "auto", 320).matched_tokens == 640);
        rig.ctrl.CanonicalizeCompleted(0, chat.size());
      }
      CHECK(LinksOf(rig.ctrl, start).contains(320) && rig.ctrl.CheckpointStoreSizeForTest() <= 8);
    }
  }
}

// Clients that name many different starts get only the reserve, a quarter of the store. The newest ones stay, the others
// compete as every checkpoint does, and the store never passes its cap.
void TestManySharedStartsGetOnlyTheReserve() {
  Chats chats(12);
  auto chat = chats.New(20000);
  chats.Ask(chat, 130);
  std::vector<Chats::Text> starts;
  for (int i = 0; i < 20; ++i) {
    starts.push_back(chats.New(1024));
    auto text = starts.back();
    chats.Add(text, 100);
    CHECK(chats.Ask(text, 70, 1024) == 1124);
    CHECK(chats.rig.ctrl.CheckpointStoreSizeForTest() <= 12);
  }
  chats.Add(chat, 50);
  CHECK(chats.Ask(chat, 130) <= 50 + 130 + kKvPageTokens);  // the reserve leaves room for a chat that names no start
  for (int message = 0; message < 60; ++message) {
    chats.Add(chat, 3000);
    CHECK(chats.Ask(chat, 130) <= 3000 + kKvPageTokens);
    CHECK(chats.rig.ctrl.CheckpointStoreSizeForTest() == 12);
  }
  for (size_t i = 0; i < starts.size(); ++i)
    CHECK(LinksOf(chats.rig.ctrl, starts[i]).contains(1024) == (i + 3 >= starts.size()));
  chats.rig.ctrl.Pool().CheckInvariants();
}

// A shared start outside the reserve counts in full, as each end of a text does: here it is far before the end of its chat,
// and it saves more tokens than the newer request that leaves in its place.
void TestASharedStartOutsideTheReserveCountsInFull() {
  for (const bool named : {true, false}) {
    Rig rig(SmallPool(1, 256, 1));
    const auto chat = MakeTokens(1, 8832), other = MakeTokens(20000, 64), quick = MakeTokens(30000, 192);
    CHECK(rig.Open(1, 0, chat, "auto", named ? 640 : 0).ok);
    rig.Write(0, 640, 1);
    rig.Write(0, 8832, 2);
    rig.ctrl.ReleaseSlot(0, 8832, /*keep_in_cache=*/true);
    CHECK(rig.Open(2, 0, other, "auto", 64).ok);  // it takes the only place of the reserve
    rig.Write(0, 64, 3);
    rig.ctrl.ReleaseSlot(0, 64, /*keep_in_cache=*/true);
    rig.Seed(3, quick, 4);
    rig.Seed(4, MakeTokens(40000, 192), 5);
    CHECK(rig.ctrl.CheckpointStoreSizeForTest() == 4 && LinksOf(rig.ctrl, other).contains(64));
    CHECK(LinksOf(rig.ctrl, chat).contains(640) == named && LinksOf(rig.ctrl, quick).contains(192) != named);
  }
}

// The reserve gives way when each other checkpoint is in use: the store must not pass its cap for a shared start.
void TestTheReserveGoesBeforeTheCap() {
  Rig rig(SmallPool(4, 64, 1));
  const auto start = MakeTokens(500, 320);
  CHECK(rig.Open(1, 0, start, "auto", 320).ok);
  rig.Write(0, 320, 1);
  rig.ctrl.ReleaseSlot(0, 320, /*keep_in_cache=*/true);
  for (int i = 1; i <= 3; ++i) {
    auto ids = MakeTokens(1000 * i, 64);
    rig.Seed(uint64_t(1 + i), ids, uint8_t(1 + i));
    ids.push_back(7);
    CHECK(rig.Open(uint64_t(10 + i), i, ids).matched_tokens == 64);
  }
  CHECK(LinksOf(rig.ctrl, start).contains(320) && rig.ctrl.CheckpointStoreSizeForTest() == 4);
  rig.Seed(20, MakeTokens(9000, 64), 20);
  CHECK(!LinksOf(rig.ctrl, start).contains(320) && rig.ctrl.CheckpointStoreSizeForTest() == 4);
  for (int i = 1; i <= 3; ++i) rig.ctrl.RestoreSlotRecurrentCheckpoint(i);
}

// Short requests that no client continues fill the store. A long conversation saves more tokens than any of them.
void TestShortRequestsKeepALongConversation() {
  Chats chats(8);
  auto chat = chats.New(20000);
  chats.Ask(chat, 130);
  for (int i = 0; i < 60; ++i) {
    auto quick = chats.New(200);
    CHECK(chats.Ask(quick, 70) == 200);
  }
  chats.Add(chat, 50);
  CHECK(chats.Ask(chat, 130) <= 50 + 130 + kKvPageTokens);
}

// The age counts too. Three conversations take turns among older ones that save more tokens each. They compute less
// than three of their own messages for each new one. Without the age, each message starts again from the first token.
void TestOldConversationsLeaveTheStore() {
  Chats chats(12);
  for (int i = 0; i < 12; ++i) {
    auto older = chats.New(4000 + 64 * size_t(i));
    chats.Ask(older, 70);
  }
  std::array<Chats::Text, 3> turns;
  for (auto& text : turns) {
    text = chats.New(1000);
    chats.Ask(text, 70);
  }
  size_t computed = 0;
  for (int i = 0; i < 60; ++i) {
    auto& text = turns[size_t(i) % turns.size()];
    chats.Add(text, 100);
    computed += chats.Ask(text, 70);
  }
  CHECK(computed < 60 * 3 * (100 + 70));
}

// When a checkpoint leaves, the next one of the same text saves its tokens too. Without that, the store would drop the
// parts of a long text one by one.
void TestTheNextCheckpointTakesOverTheTokens() {
  Rig rig(SmallPool(1, 64, 1));
  const auto text = MakeTokens(1, 640);
  const auto matched = [&](std::vector<int32_t> ids) {
    ids.push_back(7);
    const size_t tokens = rig.Open(100, 0, ids).matched_tokens;
    rig.ctrl.ReleaseSlot(0, tokens, /*keep_in_cache=*/true);
    return tokens;
  };
  CHECK(rig.Open(1, 0, text).ok);
  rig.Write(0, 320, 1);
  rig.Write(0, 640, 2);
  rig.ctrl.ReleaseSlot(0, 640, /*keep_in_cache=*/true);
  for (int i = 0; i < 4; ++i) rig.Seed(uint64_t(2 + i), MakeTokens(1000 * (i + 1), 384), uint8_t(3 + i));
  CHECK(rig.ctrl.CheckpointStoreSizeForTest() == 4 && rig.ctrl.CheckpointOrderSoundForTest());
  CHECK(matched(MakeTokens(1, 320)) == 0 && matched(text) == 640);
  CHECK(matched(MakeTokens(1000, 384)) == 0 && matched(MakeTokens(2000, 384)) == 384);
}

// A checkpoint can come back between two stored ones: a client computes its block again, or an open loads it from the SSD.
// The later one then links to it, and saves only the tokens after it.
void TestACheckpointThatComesBackGetsItsPlace() {
  for (const bool from_disk : {false, true}) {
    DiskRig disk(SmallPool(1, 64, 1), "qwen4-relink");
    Rig& rig = disk.rig;
    const auto text = MakeTokens(1, 192);
    const auto matched = [&](size_t tokens) {
      std::vector<int32_t> ids(text.begin(), text.begin() + long(tokens));
      ids.push_back(7);
      const size_t found = rig.Open(100, 0, ids).matched_tokens;
      rig.ctrl.ReleaseSlot(0, found, /*keep_in_cache=*/true);
      return found;
    };
    CHECK(rig.Open(1, 0, text).ok);
    for (const size_t rows : {64, 128, 192}) rig.Write(0, rows, uint8_t(rows));
    rig.ctrl.ReleaseSlot(0, 192, /*keep_in_cache=*/true);
    CHECK((LinksOf(rig.ctrl, text) == Links{{64, 0}, {128, 64}, {192, 128}}));
    if (from_disk) rig.ctrl.FlushSpills();
    CHECK(matched(64) == 64 && matched(192) == 192);
    rig.Seed(2, MakeTokens(1000, 64), 2);
    rig.Seed(3, MakeTokens(2000, 640), 3);
    CHECK((LinksOf(rig.ctrl, text) == Links{{64, 0}, {192, 64}}));

    CHECK(matched(64) == 64 && matched(192) == 192);
    if (from_disk) CHECK(matched(128) == 128);
    else rig.Seed(4, {text.begin(), text.begin() + 128}, 128);
    CHECK((LinksOf(rig.ctrl, text) == Links{{64, 0}, {128, 64}, {192, 128}}));
    CHECK(rig.ctrl.CheckpointOrderSoundForTest());
    rig.ctrl.Pool().CheckInvariants();
  }
}

// Saves, matches, evictions and SSD reloads in random order. Two tenants use the same texts, and the texts share their
// starts. After each step, each checkpoint links to the nearest stored one before it in its text and tenant.
void TestLinksFollowTheTreeInEachOrder() {
  constexpr size_t kBlocks = 5;
  std::array<StateTenant, 2> tenants{kLocalTenant, kLocalTenant};
  tenants[1][0] = 1;
  std::vector<std::vector<int32_t>> texts;  // the first and the third block have two versions
  for (int version = 0; version < 4; ++version) {
    auto& text = texts.emplace_back();
    for (size_t block = 0; block < kBlocks; ++block) {
      const int kind = block < 1 ? version / 2 : block < 2 ? 0 : version % 2;
      const auto ids = MakeTokens(1000 * int(block + 1) + 100 * kind, kKvPageTokens);
      text.insert(text.end(), ids.begin(), ids.end());
    }
  }
  size_t between = 0, reloads = 0;
  for (uint32_t seed = 0; seed < 24; ++seed) {
    std::mt19937 rng(seed);
    const auto pick = [&](size_t n) { return size_t(rng()) % n; };
    const bool with_disk = seed % 4 == 0;
    auto opts = SmallPool(2, 24, 1);
    opts.cache_budget_bytes = (4 + seed % 3) * kStateBytes;
    DiskRig::Folder folder("qwen4-links");
    Rig rig(with_disk ? DiskRig::WithDisk(opts, folder.path) : opts);
    for (uint64_t step = 1; step <= 150; ++step) {
      const int slot = int(pick(2));
      if (pick(8) == 0) rig.ctrl.SpillColdPages(1 + pick(3));
      if (with_disk && pick(4) == 0) rig.ctrl.FlushSpills();
      if (rig.ctrl.SlotActive(slot)) {
        rig.ctrl.ReleaseSlot(slot, 0, /*keep_in_cache=*/pick(8) != 0);
      } else {
        const StateTenant& tenant = tenants[pick(2)];
        const auto& text = texts[pick(texts.size())];
        std::vector<int32_t> ids(text.begin(), text.begin() + long((1 + pick(kBlocks)) * kKvPageTokens));
        const auto stored = rig.ctrl.CheckpointLinksForTest().size();
        const size_t limit = pick(3) ? ids.size() - 1 : pick(ids.size());
        const auto open = rig.ctrl.OpenRequest(step, slot, step, tenant, ids, {}, "auto", limit);
        reloads += rig.ctrl.CheckpointLinksForTest().size() > stored;
        if (!open.ok) continue;
        for (size_t rows = open.matched_tokens + kKvPageTokens; pick(4) && rows <= ids.size(); rows += kKvPageTokens) {
          if (pick(2)) rig.Write(slot, rows, uint8_t(step));
          const auto links = LinksOf(rig.ctrl, text, tenant);
          between += links.contains(rows) && links.rbegin()->first > rows;
        }
      }
      CHECK(rig.ctrl.CheckpointOrderSoundForTest());
      for (const auto& tenant : tenants)
        for (const auto& text : texts) CHECK(NearestLinks(LinksOf(rig.ctrl, text, tenant)));
    }
    rig.ctrl.Pool().CheckInvariants();
  }
  CHECK(between > 100 && reloads > 10);
}

// Equal checkpoints leave in the order of their last use. A match counts as a use.
void TestEqualCheckpointsLeaveInOrderOfUse() {
  Rig rig(SmallPool(1, 64, 1));
  const auto ids = [](int i) { return MakeTokens(1000 * i, 128); };
  const auto matched = [&](std::vector<int32_t> text) {
    text.push_back(7);
    const size_t tokens = rig.Open(100, 0, text).matched_tokens;
    rig.ctrl.ReleaseSlot(0, tokens, /*keep_in_cache=*/true);
    return tokens;
  };
  for (int i = 1; i <= 4; ++i) rig.Seed(uint64_t(i), ids(i), uint8_t(i));
  CHECK(matched(ids(1)) == 128 && matched(ids(4)) == 128);
  for (int i = 5; i <= 7; ++i) rig.Seed(uint64_t(i), MakeTokens(1000 * i, 640), uint8_t(i));
  CHECK(matched(ids(4)) == 128);
  for (int i = 1; i <= 3; ++i) CHECK(matched(ids(i)) == 0);
}

// A slot can load the checkpoint that its open matched until its first own row. That comes before tokens and age: here
// each other checkpoint saves ten times as many tokens.
void TestCheckpointInUseStaysWhateverItSaves() {
  Rig rig(SmallPool(2, 128, 1));
  auto small = MakeTokens(10, 64);
  rig.Seed(1, small, 1);
  small.push_back(7);
  CHECK(rig.Open(2, 1, small).matched_tokens == 64);
  for (int i = 0; i < 8; ++i) {
    rig.Seed(uint64_t(10 + i), MakeTokens(1000 * (i + 1), 640), uint8_t(10 + i));
    CHECK(rig.ctrl.CheckpointStoreSizeForTest() == size_t(std::min(i + 2, 4)));
    CHECK(rig.ctrl.CheckpointOrderSoundForTest());
  }
  rig.ctrl.RestoreSlotRecurrentCheckpoint(1);
  CHECK(rig.slab.ReadGdn(1)[0] == 1);
  rig.ctrl.CanonicalizeCompleted(1, 65);
  rig.Seed(20, MakeTokens(20000, 640), 20);
  rig.ctrl.ReleaseSlot(1, 65, /*keep_in_cache=*/true);
  CHECK(rig.Open(21, 1, small).matched_tokens == 0 && rig.ctrl.CheckpointStoreSizeForTest() == 4);
  rig.ctrl.Pool().CheckInvariants();
}

// ISM-03: a release uploaded the page table that it was about to drop. When the upload failed, the lease stayed.
void TestReleaseUploadsNoPageTable() {
  Rig rig(SmallPool(2, 8, 1));
  const auto ids = MakeTokens(10, 128);
  rig.Seed(1, ids, 1);
  CHECK(rig.ctrl.OpenRequest(2, 0, 2, kLocalTenant, ids, {}, "auto", /*max_safe_match_tokens=*/0).ok);
  rig.slab.fail_next_upload_ = true;
  rig.ctrl.ReleaseSlot(0, 128, /*keep_in_cache=*/true);  // its private blocks give way to the cached ones
  CHECK(rig.slab.fail_next_upload_);
  CHECK(!rig.ctrl.SlotActive(0) && rig.slab.BoundPages(0).empty() && rig.ctrl.Pool().ActiveSequenceCount() == 0);
  CHECK(rig.ctrl.Pool().Counts().cold_cached_pages == 2 && rig.ctrl.Pool().Counts().free_pages == 6);
  rig.ctrl.Pool().CheckInvariants();
}

// ISM-03: the pool dropped a retired segment before the slab freed it. After a failed free the pool could not grow again,
// because the slab refused the segment number.
void TestFailedSegmentFreeCanRunAgain() {
  Rig rig(SmallPool(2, 2, 2));
  const auto& pool = rig.ctrl.Pool();
  CHECK(rig.Open(1, 0, MakeTokens(10, 128)).ok && rig.Open(2, 1, MakeTokens(500, 128)).ok);
  CHECK(pool.AllocatedSegments() == 2);
  rig.ctrl.ReleaseSlot(1, 128, /*keep_in_cache=*/false);
  rig.slab.fail_next_free_ = true;
  CHECK(Throws<std::runtime_error>([&] { rig.ctrl.ShrinkTailSegmentNow(false); }));
  CHECK(pool.AllocatedSegments() == 2 && pool.HasRetiringSegment());
  CHECK(rig.ctrl.ShrinkTailSegmentNow(false));
  CHECK(pool.AllocatedSegments() == 1 && rig.slab.free_calls == 1);
  CHECK(rig.Open(3, 1, MakeTokens(500, 128)).ok && pool.AllocatedSegments() == 2);
  pool.CheckInvariants();
}

// ISM-03: an appended prompt contains the earlier output, and the status counted that output twice.
void TestAppendedPromptCountsItsTokensOnce() {
  Rig rig(SmallPool(2, 8, 1));
  CHECK(rig.Open(1, 0, MakeTokens(10, 60)).ok);
  rig.ctrl.CanonicalizeCompleted(0, 60);
  CHECK(rig.ctrl.CommitDecodeTokens(0, MakeTokens(70, 3)).outcome == QsaCommitOutcome::Ok);
  CHECK(rig.ctrl.ExtendPrompt(0, MakeTokens(73, 10)));
  CHECK(rig.ctrl.KvPoolStatusJson().find(R"("state":"prefill","prompt_tokens":73,"generated_tokens":0,)") !=
        std::string::npos);
  // A cold run of the longer prompt computes the earlier output in prefill rows, so a fork is not the same request.
  rig.ctrl.CanonicalizeCompleted(0, 73);
  CHECK(!rig.ctrl.CanForkSlot(0, 1));
  CHECK(rig.ctrl.CommitDecodeTokens(0, MakeTokens(83, 1)).outcome == QsaCommitOutcome::Ok);
  CHECK(rig.ctrl.KvPoolStatusJson().find(R"("prompt_tokens":73,"generated_tokens":1,)") != std::string::npos);
}

// FV4 F1: a failed page read left the page in the Spilling state for ever, and its checkpoint in the host store.
void TestFailedSpillReturnsItsPages() {
  DiskRig disk(SmallPool(2, 4, 1), "qwen4-spill-fault");
  Rig& rig = disk.rig;
  rig.Seed(1, MakeTokens(10, 128), 1);
  rig.slab.fail_next_extract_ = true;
  CHECK(Throws<std::runtime_error>([&] { rig.ctrl.SpillColdPages(2); }));
  const auto counts = rig.ctrl.Pool().Counts();
  CHECK(counts.spilling_pages == 0 && counts.free_pages == 3 && counts.cold_cached_pages == 1);
  CHECK(rig.ctrl.CheckpointStoreSizeForTest() == rig.ctrl.Pool().GdpCheckpointCount());
  rig.ctrl.FlushSpills();
  CHECK(rig.ctrl.Pool().GetSpillBudget().PendingBytes() == 0);
  rig.ctrl.Pool().CheckInvariants();
}

// FV4 F1: a page read or a page upload can fail in a shrink. The active page that moved keeps its rows, the next pass can
// bind it, and the evicted pages come back.
void TestFailedShrinkKeepsMovedPages() {
  for (const bool upload : {false, true}) {
    DiskRig disk(SmallPool(2, 4, 2), "qwen4-shrink-fault");
    Rig& rig = disk.rig;
    const auto& pool = rig.ctrl.Pool();
    const auto ids = MakeTokens(500, 192);
    CHECK(rig.Open(1, 0, MakeTokens(10, 256)).ok && rig.Open(2, 1, ids).ok);
    CHECK(pool.AllocatedSegments() == 2 && rig.ctrl.SlotPages(1) == (std::vector<int32_t>{4, 5, 6}));
    rig.slab.StampPage(4, 0xAA);
    const auto rows = rig.slab.ReadPage(4);
    rig.Write(1, 64, 1);
    rig.Write(1, 192, 2);
    rig.ctrl.ReleaseSlot(0, 256, /*keep_in_cache=*/false);
    rig.ctrl.ReleaseSlot(1, 192, /*keep_in_cache=*/true);
    // The tail segment now has one active page and two cold pages.
    CHECK(rig.Open(3, 0, std::vector<int32_t>(ids.begin(), ids.begin() + 65)).matched_tokens == 64);
    CHECK(rig.ctrl.SlotPages(0).front() == 4 && pool.Counts().cold_cached_pages == 2);
    (upload ? rig.slab.fail_next_bind_ : rig.slab.fail_next_extract_) = true;
    CHECK(Throws<std::runtime_error>([&] { rig.ctrl.ShrinkTailSegmentNow(/*allow_spill_cold=*/true); }));
    const int32_t moved = rig.ctrl.SlotPages(0).front();
    CHECK(moved < 4 && rig.slab.ReadPage(moved) == rows);
    CHECK(rig.ctrl.CheckpointStoreSizeForTest() == 1 && pool.GdpCheckpointCount() == 1);
    if (upload) rig.ctrl.PrepareSlotForDecode(0);
    CheckBinding(rig.ctrl, rig.slab, 0);
    CHECK(pool.Counts().spilling_pages == 0);
    rig.ctrl.TickMaintenance();
    CHECK(pool.AllocatedSegments() == 1 && !pool.HasRetiringSegment());
    pool.CheckInvariants();
  }
}

// FV4 F3: a slot that outgrew the pool paused its peers one by one and then ended anyway.
void TestNoPeerPausesForASlotThatOutgrewThePool() {
  for (const int slot : {0, 1}) {
    Rig rig(SmallPool(2, 2, 1));
    CHECK(rig.Open(1, 0, MakeTokens(10, 128)).ok);
    rig.ctrl.CanonicalizeCompleted(0, 128);
    CHECK(rig.ctrl.ForkSlot(2, 0, 1, 2));
    const auto result = rig.ctrl.CommitDecodeTokens(slot, MakeTokens(900, 1));
    CHECK(result.outcome == QsaCommitOutcome::SingleSessionCeiling && result.paused_slots.empty());
    CHECK(rig.ctrl.SlotActive(0) && rig.ctrl.SlotActive(1) && rig.ctrl.Pool().Stats().preemptions == 0);
  }
}

// The pool can still grow when the host has memory again. So the newest slot pauses and can resume, and does not end.
void TestABlockedPoolPausesTheNewestSlot() {
  Rig rig(SmallPool(2, 2, 2));
  const auto prompt = MakeTokens(10, 128);
  rig.ctrl.SetHostPressureOverrideForTest(HostWith(0));
  CHECK(rig.Open(1, 0, prompt).ok);
  rig.ctrl.CanonicalizeCompleted(0, 128);
  CHECK(rig.ctrl.ForkSlot(2, 0, 1, 2) && rig.ctrl.Pool().AllocatedSegments() == 1);
  const auto result = rig.ctrl.CommitDecodeTokens(0, MakeTokens(900, 1));
  CHECK(result.outcome == QsaCommitOutcome::SingleSessionCeiling);
  CHECK(result.paused_slots.size() == 1 && result.paused_slots.front().slot == 1);
  rig.ctrl.ReleaseSlot(0, 128, /*keep_in_cache=*/true);
  rig.ctrl.SetHostPressureOverrideForTest(HostWith(64ULL << 30));
  CHECK(rig.Open(2, 1, prompt).ok);
  CHECK(rig.ctrl.CommitDecodeTokens(1, MakeTokens(900, 1)).outcome == QsaCommitOutcome::Ok);
}

// FV4 F7b: an open gave up while the last write of a retiring segment kept the pool from growing.
void TestOpenWaitsForARetiringSegment() {
  DiskRig disk(SmallPool(2, 2, 3), "qwen4-retire-wait");
  Rig& rig = disk.rig;
  auto& pool = rig.ctrl.Pool();
  CHECK(rig.Open(1, 0, MakeTokens(10, 128)).ok && rig.Open(2, 1, MakeTokens(500, 64)).ok);
  rig.ctrl.CanonicalizeCompleted(1, 64);
  rig.ctrl.ReleaseSlot(1, 64, /*keep_in_cache=*/true);
  rig.ctrl.ReleaseSlot(0, 128, /*keep_in_cache=*/false);
  CHECK(rig.Open(3, 0, MakeTokens(900, 64)).ok);
  rig.ctrl.ShrinkTailSegmentNow(/*allow_spill_cold=*/true);
  CHECK(pool.HasRetiringSegment() && pool.Counts().spilling_pages == 1 && pool.Counts().active_unique_pages == 1);
  const auto ids = MakeTokens(3000, 256);  // 4 pages: the free one and two new segments
  const auto plan = pool.PlanPrefix(kLocalTenant, ids);
  // 6 pages do not fit beside the active one, so no write can help and the open does not wait.
  const auto large = pool.PlanPrefix(kLocalTenant, MakeTokens(7000, 384));
  CHECK(!WaitForAdmissionSpills(pool, *rig.ctrl.SpillStore(), large, [] { CHECK(false); }));
  CHECK(WaitForAdmissionSpills(pool, *rig.ctrl.SpillStore(), plan, [&] { rig.ctrl.TickMaintenance(); }));
  CHECK(rig.Open(4, 1, ids).ok && pool.AllocatedSegments() == 3);
  pool.CheckInvariants();
}

// FV4 F7e: a refused fork marked the prefix as shared by two requests, and the SSD tier then wrote it early.
void TestRefusedForkLeavesThePrefixUnproven() {
  using Tiers = std::pair<uint32_t, uint32_t>;  // probation and protected cold pages
  for (const bool full : {true, false}) {
    Rig rig(SmallPool(2, 2, 1));
    const size_t prompt = full ? 100 : 64;
    CHECK(rig.Open(1, 0, MakeTokens(10, prompt)).ok);
    rig.ctrl.CanonicalizeCompleted(0, prompt);
    rig.slab.refuse_state_copy = !full;
    CHECK(!rig.ctrl.ForkSlot(2, 0, 1, 2));  // no page for the open tail, or no copy of the state
    rig.ctrl.ReleaseSlot(0, prompt, /*keep_in_cache=*/true);
    CHECK((Tiers(rig.ctrl.Pool().ColdTierPageCounts()) == Tiers(1, 0)));
  }
  Rig rig(SmallPool(2, 2, 1));
  CHECK(rig.Open(1, 0, MakeTokens(10, 64)).ok);
  rig.ctrl.CanonicalizeCompleted(0, 64);
  CHECK(rig.ctrl.ForkSlot(2, 0, 1, 2));
  for (const int slot : {0, 1}) rig.ctrl.ReleaseSlot(slot, 64, /*keep_in_cache=*/true);
  CHECK((Tiers(rig.ctrl.Pool().ColdTierPageCounts()) == Tiers(0, 1)));
}

// The key of a checkpoint on disk covers its tokens, images and tenant, so the state of an equal prompt is still valid.
// A second write for each repeat would use the daily write budget: a Qwen4 checkpoint has 83 MiB.
void TestRepeatedPromptWritesItsCheckpointOnce() {
  DiskRig disk(SmallPool(1, 8, 1), "qwen4-repeat");
  Rig& rig = disk.rig;
  const auto ids = MakeTokens(10, 128);
  rig.Seed(1, ids, 1);
  rig.ctrl.FlushSpills();
  const auto written = rig.ctrl.Pool().GetSpillBudget().DayWrittenBytes();
  CHECK(written == 2 * kPageBytes + kStateBytes);
  for (uint64_t id = 2; id < 6; ++id) {
    rig.Seed(id, ids, uint8_t(id));
    rig.ctrl.FlushSpills();
  }
  CHECK(rig.ctrl.Pool().GetSpillBudget().DayWrittenBytes() == written);
}

// FV4 F5: a saved state after a rejected draft has more pending rows than its length, and the loader refused it. The
// loader also took counters that no pass can produce.
void TestRetainedPrefixFieldsRoundTrip() {
  std::mt19937 rng(0x5eed);
  for (int trace = 0; trace < 200; ++trace) {
    RetainedPrefix state;
    for (int step = 0; step < 20; ++step) {
      const auto [length, committed, window_start, pending] = state.Fields();
      const int rows = 1 + int(rng() % 16), commit = 1 + int(rng() % unsigned(rows));
      CHECK(state.Forward(rows, int(length - committed), commit).empty());
      const auto wide = state.Fields();
      CHECK(state.Truncate(wide[1] + rng() % (wide[0] - wide[1] + 1)).empty());
      RetainedPrefix loaded;
      CHECK(RetainedPrefix::FromFields(state.Fields(), loaded) && loaded.Fields() == state.Fields());
    }
  }
  RetainedPrefix untouched;
  for (const std::array<size_t, 4>& bad : {std::array<size_t, 4>{68, 60, 58, 4}, {10, 11, 5, 1}, {10, 8, 9, 2}, {4, 3, 5, 1}})
    CHECK(!RetainedPrefix::FromFields(bad, untouched) && untouched.Clean());
}

// Issue #489: QsaUnifiedKvController shares the same reserve-deficit vs rate-limited PSI contraction policy.
void TestPsiContractionPolicy() {
  auto make_opts = [] {
    auto opts = SmallPool(2, 4, 4);
    opts.reserve_bytes = 1024;  // 4 segments (256 B each); headroom band ends at 2048 B
    opts.idle_shrink_seconds = 0.0;
    return opts;
  };
  auto fill_four_cold = [](Rig& rig) {
    rig.Seed(1, MakeTokens(10, 16 * kKvPageTokens), 1);
    CHECK(rig.ctrl.Pool().AllocatedSegments() == 4 && rig.ctrl.Pool().Counts().cold_cached_pages == 16);
  };
  auto sample = [](uint64_t avail, std::optional<double> psi_some, std::optional<double> psi_full = std::nullopt) {
    auto s = HostWith(avail);
    s.psi_some_avg10 = psi_some;
    s.psi_full_avg10 = psi_full;
    return s;
  };

  // MemAvailable deficit drains immediately until recovered, even while PSI some avg10 remains high.
  {
    const auto opts = make_opts();
    Rig rig(opts);
    fill_four_cold(rig);
    rig.ctrl.SetHostPressureOverrideForTest(std::nullopt);
    rig.ctrl.SetHostPressureProbeForTest([&] {
      const uint32_t freed = 4 - rig.ctrl.Pool().AllocatedSegments();
      return sample(opts.reserve_bytes - 512 + uint64_t(freed) * 256, 25.0);
    });
    rig.ctrl.TickMaintenance();
    CHECK(rig.ctrl.Pool().AllocatedSegments() == 2);
    rig.ctrl.TickMaintenance();
    CHECK(rig.ctrl.Pool().AllocatedSegments() == 2);
  }

  // High psi_some_avg10 with plentiful MemAvailable does not evict; within headroom band it respects cooldown.
  {
    const auto opts = make_opts();
    Rig rig(opts);
    fill_four_cold(rig);
    rig.ctrl.SetHostPressureOverrideForTest(sample(uint64_t(1) << 40, 35.0));
    rig.ctrl.TickMaintenance();
    CHECK(rig.ctrl.Pool().AllocatedSegments() == 4 && rig.ctrl.Pool().Stats().cold_evictions == 0);

    rig.ctrl.SetHostPressureOverrideForTest(sample(opts.reserve_bytes + 512, 15.0));
    rig.ctrl.TickMaintenance();
    CHECK(rig.ctrl.Pool().AllocatedSegments() == 3);
    rig.ctrl.AdvanceTimeForTest(std::chrono::seconds(5));
    rig.ctrl.TickMaintenance();
    CHECK(rig.ctrl.Pool().AllocatedSegments() == 3);
    rig.ctrl.AdvanceTimeForTest(std::chrono::seconds(6));
    rig.ctrl.TickMaintenance();
    CHECK(rig.ctrl.Pool().AllocatedSegments() == 2);

    // Host-wide psi_full_avg10 >= 10.0 contracts with plentiful MemAvailable once cooldown elapses.
    rig.ctrl.SetHostPressureOverrideForTest(sample(uint64_t(1) << 40, 25.0, 10.0));
    rig.ctrl.TickMaintenance();
    CHECK(rig.ctrl.Pool().AllocatedSegments() == 2);
    rig.ctrl.AdvanceTimeForTest(std::chrono::seconds(11));
    rig.ctrl.TickMaintenance();
    CHECK(rig.ctrl.Pool().AllocatedSegments() == 1);
  }

  // Idle contraction still proceeds during the 10s PSI cooldown when idle_shrink_seconds < 10.0,
  // and manual shrinks do not arm the PSI cooldown.
  {
    auto opts = make_opts();
    opts.idle_shrink_seconds = 2.0;
    Rig rig(opts);
    CHECK(rig.Open(1, 0, MakeTokens(10, 16 * kKvPageTokens)).ok);
    rig.ctrl.ReleaseSlot(0, 16 * kKvPageTokens, /*keep_in_cache=*/false);
    CHECK(rig.ctrl.Pool().AllocatedSegments() == 4);
    rig.ctrl.SetHostPressureOverrideForTest(sample(opts.reserve_bytes + 512, 15.0));
    rig.ctrl.TickMaintenance();
    CHECK(rig.ctrl.Pool().AllocatedSegments() == 3);
    rig.ctrl.AdvanceTimeForTest(std::chrono::seconds(3));
    rig.ctrl.TickMaintenance();
    CHECK(rig.ctrl.Pool().AllocatedSegments() == 2);
  }
  {
    const auto opts = make_opts();
    Rig rig(opts);
    fill_four_cold(rig);
    CHECK(rig.ctrl.ShrinkTailSegmentNow(/*allow_spill_cold=*/false));
    CHECK(rig.ctrl.Pool().AllocatedSegments() == 3);
    rig.ctrl.SetHostPressureOverrideForTest(sample(opts.reserve_bytes + 512, 15.0));
    rig.ctrl.TickMaintenance();
    CHECK(rig.ctrl.Pool().AllocatedSegments() == 2);
  }

  // Async retiring segment with an in-flight SSD spill arms the 10s PSI cooldown when finalization completes
  // (both for PSI-only contraction and for a HostBelowReserve deficit that recovers to >= reserve_bytes).
  {
    auto opts = make_opts();
    opts.state_disk_write_delay_ms = 120;
    DiskRig disk(opts, "qwen4-psi-async");
    Rig& rig = disk.rig;
    rig.Seed(1, MakeTokens(10, 14 * kKvPageTokens), 1);
    CHECK(rig.ctrl.Pool().AllocatedSegments() == 4 && rig.ctrl.Pool().Counts().cold_cached_pages == 14);
    CHECK(rig.ctrl.SpillColdPages(1) == 1 && rig.ctrl.Pool().Counts().spilling_pages == 1);
    rig.ctrl.SetHostPressureOverrideForTest(sample(opts.reserve_bytes + 512, 15.0));
    rig.ctrl.TickMaintenance();
    CHECK(rig.ctrl.Pool().HasRetiringSegment() && rig.ctrl.Pool().AllocatedSegments() == 4);
    rig.ctrl.SpillStore()->Flush();
    rig.ctrl.TickMaintenance();
    CHECK(!rig.ctrl.Pool().HasRetiringSegment() && rig.ctrl.Pool().AllocatedSegments() == 3);
    // Immediate follow-up tick must respect the 10s cooldown armed on finalization.
    rig.ctrl.TickMaintenance();
    CHECK(rig.ctrl.Pool().AllocatedSegments() == 3);
    rig.ctrl.AdvanceTimeForTest(std::chrono::seconds(11));
    rig.ctrl.TickMaintenance();
    CHECK(rig.ctrl.Pool().AllocatedSegments() == 2);
    rig.ctrl.FlushSpills();
    rig.ctrl.Pool().CheckInvariants();
  }
  {
    auto opts = make_opts();
    opts.state_disk_write_delay_ms = 120;
    DiskRig disk(opts, "qwen4-deficit-async");
    Rig& rig = disk.rig;
    rig.Seed(1, MakeTokens(10, 14 * kKvPageTokens), 1);
    CHECK(rig.ctrl.Pool().AllocatedSegments() == 4 && rig.ctrl.Pool().Counts().cold_cached_pages == 14);
    CHECK(rig.ctrl.SpillColdPages(1) == 1 && rig.ctrl.Pool().Counts().spilling_pages == 1);
    rig.ctrl.SetHostPressureOverrideForTest(std::nullopt);
    rig.ctrl.SetHostPressureProbeForTest([&] {
      const uint64_t avail = rig.ctrl.Pool().AllocatedSegments() == 4 ? opts.reserve_bytes - 256 : opts.reserve_bytes;
      return sample(avail, 25.0);
    });
    rig.ctrl.TickMaintenance();
    CHECK(rig.ctrl.Pool().HasRetiringSegment() && rig.ctrl.Pool().AllocatedSegments() == 4);
    rig.ctrl.SpillStore()->Flush();
    rig.ctrl.TickMaintenance();
    CHECK(!rig.ctrl.Pool().HasRetiringSegment() && rig.ctrl.Pool().AllocatedSegments() == 3);
    // MemAvailable recovered on async finalize; decaying avg10 EWMA must not drop another segment immediately.
    rig.ctrl.TickMaintenance();
    CHECK(rig.ctrl.Pool().AllocatedSegments() == 3);
    rig.ctrl.FlushSpills();
    rig.ctrl.Pool().CheckInvariants();
  }
}

// CRU-H6: StoreCheckpointPayload must never leave a singular std::list iterator or inconsistent links on host OOM,
// both during SaveRecurrentCheckpointAt (including interior relinking and cap eviction) and during OpenRequest's
// disk-checkpoint reload path (FindPrefixCheckpointMatch, which runs outside DeviceUpdate).
void TestStoreCheckpointPayloadOomKeepsLruSound() {
  // Part 1: SaveRecurrentCheckpointAt OOM sweep with interior link + cap eviction.
  {
    Rig rig(SmallPool(2, 16, 1));
    const auto chain = MakeTokens(100, 3 * kKvPageTokens + 1);
    // Seed endpoints at blocks 0 (pos 64) and 2 (pos 192) so saving block 1 (pos 128) relinks block 2.
    CHECK(rig.Open(1, 0, chain).ok);
    rig.Write(0, 64, 11);
    rig.Write(0, 192, 13);
    rig.ctrl.ReleaseSlot(0, chain.size(), /*keep_in_cache=*/true);
    // Fill remaining two slots of the 4-entry checkpoint cap so the next insert triggers eviction.
    rig.Seed(2, MakeTokens(500, kKvPageTokens), 21);
    rig.Seed(3, MakeTokens(700, kKvPageTokens), 22);
    CHECK(rig.ctrl.CheckpointStoreSizeForTest() == 4 && rig.ctrl.CheckpointOrderSoundForTest());

    CHECK(rig.Open(4, 0, chain).ok);
    CHECK(rig.ctrl.Pool().HasSequence(rig.ctrl.Pool().NewestActiveSequence().value()));
    rig.ctrl.CanonicalizeCompleted(0, 128);
    rig.slab.StampGdn(0, 12);

    size_t oom_hits = 0;
    bool saved = false;
    for (long after = 0; after < 128; ++after) {
      g_fail_after = after;
      try {
        rig.ctrl.SaveRecurrentCheckpointAt(0, 128);
        saved = true;
      } catch (const std::bad_alloc&) {
        ++oom_hits;
      }
      g_fail_after = -1;
      CHECK(rig.ctrl.CheckpointOrderSoundForTest());
      if (saved) break;
    }
    CHECK(oom_hits > 0 && saved);
    CHECK(rig.ctrl.CheckpointStoreSizeForTest() == 4 && rig.ctrl.CheckpointLruSizeForTest() == 4);
    rig.ctrl.ReleaseSlot(0, chain.size(), /*keep_in_cache=*/true);
    // Touch and evict stored checkpoints to verify every lru_it is spliceable and erasable with zero UB.
    const auto reopened = rig.Open(5, 0, chain);
    CHECK(reopened.ok && reopened.matched_tokens == 192);
    rig.ctrl.RestoreSlotRecurrentCheckpoint(0);
    rig.ctrl.ReleaseSlot(0, chain.size(), /*keep_in_cache=*/false);
    CHECK(rig.ctrl.CheckpointOrderSoundForTest());
  }

  // Part 2: OpenRequest -> FindPrefixCheckpointMatch disk-checkpoint reload OOM sweep.
  {
    DiskRig disk(SmallPool(2, 16, 1), "qwen4-ckpt-reload-oom");
    Rig& rig = disk.rig;
    const auto target_seed = MakeTokens(1000, kKvPageTokens);
    const auto target = MakeTokens(1000, kKvPageTokens + 1);
    rig.Seed(1, target_seed, 77);
    // Flush target's page + checkpoint to disk via write-through (promote by reusing once).
    CHECK(rig.Open(2, 0, target).ok);
    rig.ctrl.ReleaseSlot(0, target.size(), /*keep_in_cache=*/true);
    rig.ctrl.FlushSpills();
    // Evict target's host checkpoint while keeping its KV page resident in the pool.
    for (int i = 0; i < 5; ++i) rig.Seed(uint64_t(10 + i), MakeTokens(2000 + i * 200, kKvPageTokens), uint8_t(30 + i));
    CHECK(rig.ctrl.CheckpointOrderSoundForTest());

    // Occupy the remaining 15 pages on slot 1 so OpenRequest runs FindPrefixCheckpointMatch
    // (including disk checkpoint reload -> StoreCheckpointPayload) and returns busy before OpenSequence.
    const auto blocker = MakeTokens(9000, 15 * kKvPageTokens);
    CHECK(rig.Open(50, 1, blocker, "bypass").ok);

    size_t oom_hits = 0;
    QsaOpenResult probe{};
    for (long after = 0; after < 256; ++after) {
      g_fail_after = after;
      try {
        probe = rig.Open(99, 0, target);
      } catch (const std::bad_alloc&) {
        ++oom_hits;
        probe = {};
      }
      g_fail_after = -1;
      CHECK(rig.ctrl.CheckpointOrderSoundForTest());
      CHECK(!rig.ctrl.SlotActive(0));
      if (probe.busy) break;
    }
    CHECK(oom_hits > 0 && probe.busy);
    rig.ctrl.ReleaseSlot(1, 0, /*keep_in_cache=*/false);

    // Unthrottled open must reuse the reloaded host checkpoint cleanly with zero UB.
    const auto opened = rig.Open(100, 0, target);
    CHECK(opened.ok && opened.matched_tokens == kKvPageTokens);
    rig.ctrl.RestoreSlotRecurrentCheckpoint(0);
    CHECK(rig.slab.ReadGdn(0)[0] == 77);
    rig.ctrl.ReleaseSlot(0, target.size(), /*keep_in_cache=*/false);
    rig.ctrl.FlushSpills();
    rig.ctrl.Pool().CheckInvariants();
  }
}

}  // namespace

int main() {
  const std::pair<const char*, void (*)()> tests[] = {
      {"NoPromotionAfterAStop", TestNoPromotionAfterAStop},
      {"MatchedCheckpointStaysUntilTheFirstRow", TestMatchedCheckpointStaysUntilTheFirstRow},
      {"IdleConversationKeepsItsCheckpoint", TestIdleConversationKeepsItsCheckpoint},
      {"SharedStartKeepsItsCheckpoint", TestSharedStartKeepsItsCheckpoint},
      {"SharedStartSavedLateKeepsItsCheckpoint", TestSharedStartSavedLateKeepsItsCheckpoint},
      {"CompactedChatFindsItsSharedStart", TestCompactedChatFindsItsSharedStart},
      {"EachRequestUsesItsSharedStart", TestEachRequestUsesItsSharedStart},
      {"ManySharedStartsGetOnlyTheReserve", TestManySharedStartsGetOnlyTheReserve},
      {"ASharedStartOutsideTheReserveCountsInFull", TestASharedStartOutsideTheReserveCountsInFull},
      {"TheReserveGoesBeforeTheCap", TestTheReserveGoesBeforeTheCap},
      {"ShortRequestsKeepALongConversation", TestShortRequestsKeepALongConversation},
      {"OldConversationsLeaveTheStore", TestOldConversationsLeaveTheStore},
      {"TheNextCheckpointTakesOverTheTokens", TestTheNextCheckpointTakesOverTheTokens},
      {"ACheckpointThatComesBackGetsItsPlace", TestACheckpointThatComesBackGetsItsPlace},
      {"LinksFollowTheTreeInEachOrder", TestLinksFollowTheTreeInEachOrder},
      {"EqualCheckpointsLeaveInOrderOfUse", TestEqualCheckpointsLeaveInOrderOfUse},
      {"CheckpointInUseStaysWhateverItSaves", TestCheckpointInUseStaysWhateverItSaves},
      {"ReleaseUploadsNoPageTable", TestReleaseUploadsNoPageTable},
      {"FailedSegmentFreeCanRunAgain", TestFailedSegmentFreeCanRunAgain},
      {"AppendedPromptCountsItsTokensOnce", TestAppendedPromptCountsItsTokensOnce},
      {"FailedSpillReturnsItsPages", TestFailedSpillReturnsItsPages},
      {"FailedShrinkKeepsMovedPages", TestFailedShrinkKeepsMovedPages},
      {"NoPeerPausesForASlotThatOutgrewThePool", TestNoPeerPausesForASlotThatOutgrewThePool},
      {"ABlockedPoolPausesTheNewestSlot", TestABlockedPoolPausesTheNewestSlot},
      {"OpenWaitsForARetiringSegment", TestOpenWaitsForARetiringSegment},
      {"RefusedForkLeavesThePrefixUnproven", TestRefusedForkLeavesThePrefixUnproven},
      {"RepeatedPromptWritesItsCheckpointOnce", TestRepeatedPromptWritesItsCheckpointOnce},
      {"RetainedPrefixFieldsRoundTrip", TestRetainedPrefixFieldsRoundTrip},
      {"PsiContractionPolicy", TestPsiContractionPolicy},
      {"StoreCheckpointPayloadOomKeepsLruSound", TestStoreCheckpointPayloadOomKeepsLruSound},
  };
  // With CRUCIBLE_TEST_ONLY, one test runs: a failed CHECK ends the process, so this shows each failure of an old tree.
  const char* const only = std::getenv("CRUCIBLE_TEST_ONLY");
  size_t ran = 0;
  for (const auto& [name, run] : tests) {
    if (only && std::string_view(only) != name) continue;
    run();
    ++ran;
    std::printf("PASS %s\n", name);
  }
  CHECK(ran == (only ? 1 : std::size(tests)));
  return 0;
}
