// Direct checks of HostCheckpointStore for cases that the traces reach seldom or never: costs that differ in one term only,
// equal costs, the place of the incoming checkpoint, forks, an optional payload that does not fit, and links through
// checkpoints that leave.
// conformance.cpp includes this after CONF_CHECK and ExpectEq.
#pragma once

struct GuardTail {
  std::optional<PageKey> last_full_key{};
  size_t charge = 0;
  int tag = 0;
  size_t tokens = 0;
  std::vector<int> suffix{};
  CheckpointRecord record{};
  size_t TokenCount() const noexcept { return tokens; }
  std::span<const int> Suffix() const noexcept { return suffix; }
};

// A real pool and a real store with small byte counts. Each text gets its pages, and they stay in the pool as cold pages.
struct StoreRig {
  static constexpr size_t kGridBytes = 100;
  KvPagePool pool;
  HostCheckpointStore<GuardTail> store;
  uint64_t seq = 0;

  explicit StoreRig(size_t budget)
      : pool({.total_pages = 1024, .page_bytes = 256, .max_active_sequences = 2}), store(pool, kGridBytes, budget) {}

  static Ids Text(int seed, size_t tokens) {
    Ids ids(tokens);
    std::iota(ids.begin(), ids.end(), seed * 100000);
    return ids;
  }
  void Open(std::span<const int> text) {
    ++seq;
    CONF_CHECK(pool.OpenSequence(seq, kLocalTenant, text, {}, {}, seq), "store guard: open");
    pool.CanonicalizeCompletedBlocks(seq, text.size() / kKvPageTokens);
  }
  uint32_t NodeOf(size_t tokens) { return pool.SequenceBlockNode(seq, tokens / kKvPageTokens - 1); }
  uint64_t SaveGrid(std::span<const int> text) {
    Open(text);
    const uint64_t cid = store.NextGridId();
    CONF_CHECK(store.StoreGrid(cid, {}, NodeOf(text.size()), text.size()), "store guard: grid refused");
    CONF_CHECK(pool.AttachGdpCheckpoint(seq, text.size() / kKvPageTokens - 1, cid, kGridBytes), "store guard: attach");
    pool.ReleaseSequence(seq, true);
    return cid;
  }
  void SaveTail(std::span<const int> text, size_t charge, int tag) {
    Open(text);
    const size_t blocks = text.size() / kKvPageTokens;
    const auto suffix = text.last(text.size() % kKvPageTokens);
    GuardTail entry{.last_full_key = pool.SequenceBlockKey(seq, blocks - 1), .charge = charge, .tag = tag,
                    .tokens = text.size(), .suffix = {suffix.begin(), suffix.end()}};
    store.EvictForOffGrid(charge, entry.last_full_key, text);
    store.InsertOffGrid(std::move(entry));
    pool.ReleaseSequence(seq, true);
  }
  // What Rank() gives for the stored payload cid.
  HostCheckpointStore<GuardTail>::Ranked RankOf(uint64_t cid) {
    for (const auto& c : store.Rank()) if (c.grid_id == cid) return c;
    Fail("store guard: no rank for a stored payload");
  }
  bool HasTail(int tag) const { return std::ranges::count(store.OffGrid(), tag, &GuardTail::tag) == 1; }
};

inline void RunStoreGuardChecks() {
  g_where = "store-guards";
  {  // A settings header with no full page saves too few tokens to justify the reserve.
    StoreRig rig(400);
    rig.SaveTail(StoreRig::Text(1, 12), 100, 1);
    rig.store.MarkSharedOffGrid(rig.store.OffGrid().front());
    CONF_CHECK(!rig.store.OffGrid().front().record.shared_use, "store guard: marked a short header");
  }
  {  // The same text and offset can name two unrelated states. A longer hit marks only its own path.
    StoreRig rig(400);
    const auto text = StoreRig::Text(1, 128);
    const auto first = rig.SaveGrid(std::span(text).first(64));
    auto other = kLocalTenant;
    other[0] ^= 1;
    CONF_CHECK(rig.pool.OpenSequence(++rig.seq, other, text, {}, {}, 2), "store guard: other tenant");
    const auto second = rig.store.NextGridId();
    CONF_CHECK(rig.pool.AttachGdpCheckpoint(rig.seq, 0, second, 100), "store guard: attach other tenant");
    CONF_CHECK(rig.store.StoreGrid(second, {}, rig.NodeOf(64), 64), "store guard: second tenant");
    rig.store.MarkSharedGridPrefix(rig.seq, 64, 63);
    rig.store.MarkSharedGridPrefix(rig.seq, 65, 128);
    CONF_CHECK(!rig.store.Grid().at(second).record.shared_use, "store guard: invalid boundary");
    rig.store.MarkSharedGridPrefix(rig.seq, 64, 128);
    CONF_CHECK(!rig.store.Grid().at(first).record.shared_use && rig.store.Grid().at(second).record.shared_use,
               "store guard: shared hint changed another tenant");
    rig.pool.ReleaseSequence(rig.seq, true);
  }
  {  // A hint can arrive after capture. A resume alone cannot change the order of the reserve.
    StoreRig rig(400);
    const auto a = rig.SaveGrid(StoreRig::Text(1, 64));
    const auto b = rig.SaveGrid(StoreRig::Text(2, 64));
    rig.store.MarkSharedGrid(a);
    rig.store.MarkSharedGrid(b);
    rig.store.MarkSharedGrid(a);
    rig.store.TouchGrid(b);
    const auto c = rig.SaveGrid(StoreRig::Text(3, 1024));
    const auto d = rig.SaveGrid(StoreRig::Text(4, 1024));
    const auto e = rig.SaveGrid(StoreRig::Text(5, 1024));
    CONF_CHECK(rig.store.FindGrid(a) && !rig.store.FindGrid(b), "store guard: newest shared start");
    const uint64_t pins[]{c, d, e};
    rig.store.EvictFor(100, 400, {}, pins);
    CONF_CHECK(!rig.store.FindGrid(a) && rig.store.TotalBytes() == 300, "store guard: reserve yields to pins");
  }
  {  // The distance from an earlier checkpoint stops at the marked one, not at its continuation.
    StoreRig rig(400);
    const auto text = StoreRig::Text(1, 2048);
    const auto early = rig.SaveGrid(std::span(text).first(64));
    rig.SaveTail(std::span(text).first(66), 100, 1);
    rig.store.MarkSharedOffGrid(rig.store.OffGrid().front());
    rig.SaveGrid(text);
    ExpectEq("store guard: marked tail", size_t(2), rig.RankOf(early).to_end);
    rig.SaveGrid(StoreRig::Text(2, 1024));
    rig.SaveGrid(StoreRig::Text(3, 1024));
    CONF_CHECK(rig.HasTail(1), "store guard: keep marked tail");
  }
  {  // Bytes: 100 tokens in 300 bytes cost less than 100 tokens in 100 bytes, also with a newer use.
    StoreRig rig(400);
    rig.SaveTail(StoreRig::Text(1, 100), 100, 1);
    rig.SaveTail(StoreRig::Text(2, 100), 300, 2);
    rig.SaveTail(StoreRig::Text(3, 100), 100, 3);
    CONF_CHECK(rig.HasTail(1) && !rig.HasTail(2) && rig.HasTail(3), "store guard: the bytes do not count");
  }
  {  // Distance: 4096 tokens that are 4096 before the end of their text cost less than the last 1536 of another text.
    StoreRig rig(400);
    const Ids text = StoreRig::Text(1, 8192);
    const uint64_t early = rig.SaveGrid(std::span(text).first(4096));
    const uint64_t end = rig.SaveGrid(text);
    const uint64_t other = rig.SaveGrid(StoreRig::Text(2, 1536));
    const uint64_t big = rig.SaveGrid(StoreRig::Text(3, 8192));
    rig.SaveGrid(StoreRig::Text(4, 64));
    CONF_CHECK(!rig.store.FindGrid(early), "store guard: the distance to the end does not count");
    CONF_CHECK(rig.store.FindGrid(end) && rig.store.FindGrid(other) && rig.store.FindGrid(big), "store guard: distance");
  }
  {  // The incoming tail counts as the end of its text: the payload far before it leaves, not the shorter one of another text.
    StoreRig rig(200);
    const Ids text = StoreRig::Text(1, 4100);
    const uint64_t early = rig.SaveGrid(std::span(text).first(2048));
    const uint64_t other = rig.SaveGrid(StoreRig::Text(2, 1216));
    rig.SaveTail(text, 100, 1);
    CONF_CHECK(!rig.store.FindGrid(early) && rig.store.FindGrid(other), "store guard: the place of an incoming tail");
  }
  {  // The same for an incoming payload.
    StoreRig rig(400);
    const Ids text = StoreRig::Text(1, 4096);
    const uint64_t early = rig.SaveGrid(std::span(text).first(2048));
    const uint64_t other = rig.SaveGrid(StoreRig::Text(2, 1216));
    for (const int seed : {3, 4}) rig.SaveGrid(StoreRig::Text(seed, 8192));
    rig.SaveGrid(text);
    CONF_CHECK(!rig.store.FindGrid(early) && rig.store.FindGrid(other), "store guard: the place of an incoming payload");
  }
  {  // A checkpoint that two texts continue is an end: the one before it is 64 tokens before this end, and it is at 0.
    StoreRig rig(1000);
    const Ids text = StoreRig::Text(1, 192);
    Ids fork = StoreRig::Text(2, 256);
    std::copy_n(text.begin(), 128, fork.begin());
    const uint64_t first = rig.SaveGrid(std::span(text).first(64));
    const uint64_t shared = rig.SaveGrid(std::span(text).first(128));
    rig.SaveGrid(text);
    rig.SaveGrid(fork);
    ExpectEq("store guard: distance to a fork", size_t(64), rig.RankOf(first).to_end);
    ExpectEq("store guard: distance of a fork", size_t(0), rig.RankOf(shared).to_end);
  }
  {  // The payload after one that leaves links to the one before it.
    StoreRig rig(1000);
    const Ids text = StoreRig::Text(1, 192);
    std::vector<uint64_t> ids;
    for (const size_t tokens : {64, 128, 192}) ids.push_back(rig.SaveGrid(std::span(text).first(tokens)));
    rig.store.EraseGrid(ids[1]);
    ExpectEq("store guard: link of a payload", rig.store.Grid().at(ids[0]).record.id, rig.store.Grid().at(ids[2]).record.before);
  }
  {  // A payload whose page names a newer one saves nothing, so it leaves first.
    StoreRig rig(400);
    const Ids text = StoreRig::Text(1, 1024);
    const uint64_t old = rig.SaveGrid(text);
    const uint64_t newer = rig.SaveGrid(text);
    ExpectEq("store guard: tokens of a superseded payload", size_t(0), rig.RankOf(old).saved_tokens);
    for (const int seed : {2, 3, 4}) rig.SaveGrid(StoreRig::Text(seed, 64));
    CONF_CHECK(!rig.store.FindGrid(old) && rig.store.FindGrid(newer) && rig.store.GridCount() == 4,
               "store guard: a superseded payload stays");
  }
  {  // Equal costs: two resumes between the same saves. The first of them leaves.
    StoreRig rig(400);
    std::vector<uint64_t> ids;
    for (int i = 1; i <= 4; ++i) ids.push_back(rig.SaveGrid(StoreRig::Text(i, 64)));
    for (const int i : {2, 0, 3, 1}) rig.store.TouchGrid(ids[size_t(i)]);
    rig.SaveGrid(StoreRig::Text(5, 64));
    CONF_CHECK(!rig.store.FindGrid(ids[2]) && rig.store.GridCount() == 4, "store guard: equal costs");
  }
  {  // Pinned payloads and a protected tail stay, and an optional payload that does not fit next to them is refused.
    StoreRig rig(400);
    std::vector<uint64_t> ids;
    for (int i = 1; i <= 3; ++i) ids.push_back(rig.SaveGrid(StoreRig::Text(i, 64)));
    rig.SaveTail(StoreRig::Text(4, 65), 100, 4);
    const Ids text = StoreRig::Text(5, 64);
    rig.Open(text);
    const GuardTail* keep = &rig.store.OffGrid().front();
    CONF_CHECK(!rig.store.StoreGrid(50, {}, rig.NodeOf(64), 64, ids, true, keep), "store guard: optional payload over budget");
    CONF_CHECK(rig.store.GridCount() == 3 && rig.HasTail(4) && rig.store.TotalBytes() == 400, "store guard: refusal");
    CONF_CHECK(rig.store.StoreGrid(51, {}, rig.NodeOf(64), 64, std::span(ids).first(2), true, keep), "store guard: optional");
    CONF_CHECK(!rig.store.FindGrid(ids[2]) && rig.HasTail(4), "store guard: the free one leaves");
  }
  {  // A tail whose page left the tree links through a payload that the incoming checkpoint replaces to the one before it.
    StoreRig rig(1000);
    const Ids text = StoreRig::Text(1, 200);
    for (const size_t tokens : {64, 128}) rig.SaveGrid(std::span(text).first(tokens));
    rig.SaveTail(text, 100, 1);
    CONF_CHECK(rig.pool.EvictOneColdLeaf({}, false).evicted, "store guard: evict the page of the tail");
    const uint32_t page = rig.pool.PlanPrefix(kLocalTenant, text).matched_nodes.at(1);
    const auto saved = [&](const CheckpointPlace& incoming) {
      size_t tokens = 0;
      for (const auto& c : rig.store.Rank(incoming)) if (c.off_grid) tokens = c.saved_tokens;
      return tokens;
    };
    ExpectEq("store guard: link without a page", size_t(72), saved({}));
    ExpectEq("store guard: link through a replaced payload", size_t(136), saved({page, 128}));
  }
}
