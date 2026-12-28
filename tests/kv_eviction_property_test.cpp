// Properties of cold-page eviction over random orders of events (#297, #375). Host only: it needs no device.
//   S  Maintenance and idle contraction change the match of no prompt while no age limit is set.
//   L  Pressure takes whole conversations, the least recently used one first, and only as many pages as have no room.
//   D  Each resident block keeps its own payload through every move, eviction and reload.
#include "../engine/runtime/kv_page_pool.h"

#include <pthread.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <random>
#include <set>
#include <vector>

using namespace crucible;

namespace {

#define CHECK(cond)                                                                                   \
  do {                                                                                                \
    if (!(cond)) {                                                                                    \
      std::fprintf(stderr, "FAIL %s:%d: %s (seed %u step %d)\n", __FILE__, __LINE__, #cond, g_seed, g_step); \
      std::abort();                                                                                   \
    }                                                                                                 \
  } while (0)
unsigned g_seed = 0;
int g_step = 0;

using Text = std::vector<int32_t>;

PageKey KeyAt(const Text& text, size_t blocks) {
  BlockDigest parent{};
  for (size_t b = 0; b < blocks; ++b)
    parent = ComputePrefixBlockHash(kLocalTenant, parent, std::span(text).subspan(b * kKvPageTokens, kKvPageTokens), {});
  return {kLocalTenant, parent, {}};
}

struct World {
  explicit World(KvPagePoolConfig cfg, bool disk_on, unsigned seed) : pool(cfg), disk(disk_on), rng(seed) {}
  KvPagePool pool;
  bool disk;
  std::mt19937 rng;
  double now = 1.0;
  uint64_t next_seq = 1, next_ckpt = 1;
  std::vector<Text> texts;                       // each text that a client can send again
  std::set<uint64_t> grid;                       // the payloads in host memory
  std::vector<std::pair<PageKey, size_t>> off;   // off-grid checkpoints: last full page and its number of blocks
  std::set<BlockDigest> disk_pages, disk_ckpts;
  std::map<uint64_t, std::pair<Text, bool>> live;  // open sequences
  std::map<int32_t, BlockDigest> payload;          // what the device holds in each page

  PoolClock Clock() const { return {now, 1, 45.0}; }
  size_t Roll(size_t n) { return std::uniform_int_distribution<size_t>(0, n - 1)(rng); }

  // The tokens that a prompt can skip: as in the find functions of the families, a stored checkpoint must be at the block.
  size_t Match(const Text& text) const {
    const auto plan = pool.PlanPrefix(kLocalTenant, text);
    BlockDigest parent{};
    size_t best = 0;
    for (size_t b = 0; b < text.size() / kKvPageTokens; ++b) {
      parent = ComputePrefixBlockHash(kLocalTenant, parent, std::span(text).subspan(b * kKvPageTokens, kKvPageTokens), {});
      const bool resident = b < plan.matched_nodes.size();
      if (!resident && !disk_pages.contains(parent)) break;
      bool here = disk_ckpts.contains(parent);
      if (resident) {
        const auto meta = pool.GetNodeGdpCheckpoint(plan.matched_nodes[b]);
        here = here || (meta && grid.contains(meta->checkpoint_id));
      }
      for (const auto& [key, blocks] : off) here = here || (blocks == b + 1 && key.prefix_block_hash == parent);
      if (here) best = b + 1;
    }
    return best;
  }
  void Reclaim() {
    for (const auto& meta : pool.DrainEvictedGdpCheckpoints()) grid.erase(meta.checkpoint_id);
    std::erase_if(off, [&](const auto& e) {
      return !pool.HasPrefixKey(e.first) && !disk_pages.contains(e.first.prefix_block_hash);
    });
  }
  void Settle() {  // Disk writes.
    for (const auto& item : pool.DrainEnqueuedSpills()) {
      const bool ok = Roll(10) != 0;
      if (ok) {
        disk_pages.insert(item.key.prefix_block_hash);
        if (item.gdp_checkpoint && grid.contains(item.gdp_checkpoint->checkpoint_id))
          disk_ckpts.insert(item.key.prefix_block_hash);
      }
      pool.CompleteSpill(item.page_id, ok);
    }
    if (disk) {
      pool.DrainProvenWriteThroughs([&](const EnqueuedSpillDesc& item) {
        if (Roll(3) == 0) return false;
        disk_pages.insert(item.key.prefix_block_hash);
        if (item.gdp_checkpoint && grid.contains(item.gdp_checkpoint->checkpoint_id))
          disk_ckpts.insert(item.key.prefix_block_hash);
        return true;
      });
    }
    Reclaim();
  }
  void WritePages(uint64_t seq, const Text& text) {
    const auto view = pool.GetPageTableView(seq);
    for (size_t b = 0; b < text.size() / kKvPageTokens; ++b)
      payload[view.page_ids[b]] = KeyAt(text, b + 1).prefix_block_hash;
  }
  void CheckPayloads() {
    for (const Text& text : texts) {
      const auto plan = pool.PlanPrefix(kLocalTenant, text);
      for (size_t b = 0; b < plan.matched_nodes.size(); ++b)
        CHECK(payload[plan.matched_page_ids[b]] == plan.matched_hashes[b]);
    }
  }
  bool Shrink(ShrinkReason reason, bool spill = false) {
    const auto r = pool.BeginShrinkTailSegment(Clock(), spill, reason);
    if (!r.started) return false;
    std::set<int32_t> written;
    for (const auto& move : r.relocations) {
      CHECK(!written.contains(move.src_page_id) && written.insert(move.dst_page_id).second);
      payload[move.dst_page_id] = payload[move.src_page_id];
    }
    Settle();
    CHECK(pool.FinalizeShrinkTailSegment(r.segment_id));
    return true;
  }
  void AttachByKey() {
    const Text& text = texts[Roll(texts.size())];
    const size_t block = 1 + Roll(text.size() / kKvPageTokens);
    const uint64_t id = next_ckpt++;
    if (pool.AttachGdpCheckpointByKey(KeyAt(text, block), uint32_t(block * kKvPageTokens), id, 1)) grid.insert(id);
  }
  void Maintain() {
    pool.ExpireColdPages(now);
    if (disk) return;  // As in the controllers.
    std::vector<uint32_t> nodes;
    for (const auto& [key, blocks] : off)
      if (const uint32_t id = pool.FindNode(key); id != kInvalidTreeNode) nodes.push_back(id);
    pool.ExpireStrandedPages(now, nodes, [&](uint64_t id) { return grid.contains(id); });
  }
};

KvPagePoolConfig Dynamic(uint32_t pages, uint32_t segments) {
  KvPagePoolConfig cfg;
  cfg.pages_per_segment = pages;
  cfg.min_segments = 1;
  cfg.initial_segments = cfg.max_segments = segments;
  cfg.page_bytes = 1;
  return cfg;
}

// S and D: random conversations that share starts, checkpoints that leave the host, disk writes, reloads and contraction.
void TestMatchesSurviveIdle(unsigned seed, bool disk, size_t& idle_segments, size_t& stranded) {
  g_seed = seed;
  World w(Dynamic(8, 6), disk, seed);
  for (g_step = 0; g_step < 1500; ++g_step) {
    w.now += 0.4 * double(w.Roll(6));
    const size_t op = w.Roll(12);
    if (op < 4) {  // A new text, a longer one, or one that goes back and continues in another way.
      Text text;
      if (!w.texts.empty() && w.Roll(4)) {
        text = w.texts[w.Roll(w.texts.size())];
        if (w.Roll(3) == 0) text.resize(w.Roll(text.size() / kKvPageTokens + 1) * kKvPageTokens);
      }
      const size_t grow = (1 + w.Roll(5)) * kKvPageTokens;
      const int32_t base = int32_t(w.rng() % 100000);
      for (size_t i = 0; i < grow; ++i) text.push_back(base + int32_t(i));
      if (text.size() > 20 * kKvPageTokens) continue;
      const size_t match = w.Match(text);
      const auto plan = w.pool.PlanPrefix(kLocalTenant, text);
      uint32_t parent = plan.matched_nodes.empty() ? kInvalidTreeNode : plan.matched_nodes.back();
      for (size_t b = plan.matched_nodes.size(); w.disk && b < match; ++b) {  // Reload the pages that are on disk only.
        const auto key = KeyAt(text, b + 1);
        const auto block = std::span(text).subspan(b * kKvPageTokens, kKvPageTokens);
        if (!w.pool.RestoreColdPageAfter(parent, key, block, w.Clock(),
                                         [&](int32_t pid) { w.payload[pid] = key.prefix_block_hash; })) break;
        w.Reclaim();
      }
      const uint64_t seq = w.next_seq++;
      if (w.pool.OpenSequence(seq, kLocalTenant, text, {}, w.Clock(), seq)) {
        w.WritePages(seq, text);
        w.live[seq] = {text, true};
        w.texts.push_back(text);
        if (w.texts.size() > 24) w.texts.erase(w.texts.begin());
        for (size_t n = 1 + w.Roll(2); n--;) {
          const size_t block = w.Roll(3) ? text.size() / kKvPageTokens - 1 : w.Roll(text.size() / kKvPageTokens);
          if (w.Roll(3)) {
            const uint64_t id = w.next_ckpt++;
            if (w.pool.AttachGdpCheckpoint(seq, block, id, 1)) w.grid.insert(id);
          } else {
            w.off.emplace_back(KeyAt(text, block + 1), block + 1);
          }
        }
      }
    } else if (op < 7 && !w.live.empty()) {
      auto it = std::next(w.live.begin(), long(w.Roll(w.live.size())));
      CHECK(w.pool.ReleaseSequence(it->first, w.Roll(8) != 0));
      w.live.erase(it);
    } else if (op == 7 && !w.grid.empty()) {  // The host store gives up a checkpoint. Its page stays.
      w.grid.erase(std::next(w.grid.begin(), long(w.Roll(w.grid.size()))));
    } else if (op == 8 && w.Roll(2) && !w.texts.empty()) {  // A checkpoint comes back from disk before its request opens.
      w.AttachByKey();
    } else if (op == 8 && !w.off.empty()) {
      w.off.erase(w.off.begin() + long(w.Roll(w.off.size())));
    } else if (op == 9) {
      if (w.pool.EvictOneColdLeaf(w.Clock(), w.disk && w.Roll(2)).evicted && w.Roll(2)) w.Settle();
    } else if (op == 10) {
      if (w.Roll(3) == 0) w.Shrink(ShrinkReason::Pressure, w.disk && w.Roll(2));
      else w.pool.ExpandSegment();
    } else {
      w.Maintain();  // This evicts nothing.
      w.pool.CheckInvariants();
      stranded += w.pool.ExpiredColdPages();
      for (size_t n = w.texts.empty() ? 0 : w.Roll(4); n--;) w.AttachByKey();
      std::vector<size_t> before;
      for (const Text& text : w.texts) before.push_back(w.Match(text));
      // An allocation takes these pages first too.
      for (uint32_t n = w.Roll(3) ? 0 : w.pool.ExpiredColdPages(); n--;) CHECK(w.pool.EvictOneColdLeaf(w.Clock(), false).evicted);
      while (w.pool.CanIdleShrinkTailSegment() && w.Shrink(ShrinkReason::Idle)) ++idle_segments;
      for (size_t i = 0; i < w.texts.size(); ++i) CHECK(w.Match(w.texts[i]) >= before[i]);  // A disk write can add tokens.
    }
    if (w.Roll(2)) w.Settle();  // Else the writes are still in flight at the next event.
    w.pool.CheckInvariants();
    w.CheckPayloads();
  }
}

// L: separate conversations. After each pressure step, the pages that are left are none of the oldest conversations, a
// part of one and all of the later ones.
void TestPressureTakesTheOldest(unsigned seed, size_t& evicted) {
  g_seed = seed;
  World w(Dynamic(8, 8), false, seed);
  struct Use {
    Text text;
    bool used;  // a second use puts all its pages in the protected tier
    size_t left;
  };
  std::vector<Use> order;  // oldest use first
  for (g_step = 0; g_step < 400; ++g_step) {
    w.now += 1.0;
    size_t need = 0;
    if (w.Roll(4) != 0) {
      Text text;
      bool again = !order.empty() && w.Roll(3) == 0;
      if (again) {
        const auto it = order.begin() + long(w.Roll(order.size()));
        again = it->left == it->text.size() / kKvPageTokens;
        if (again) text = it->text, order.erase(it);
      }
      if (!again) {
        text.resize((1 + w.Roll(7)) * kKvPageTokens);
        const int32_t base = int32_t(w.rng());
        for (size_t i = 0; i < text.size(); ++i) text[i] = base + int32_t(i);
      }
      const uint64_t seq = w.next_seq++;
      const uint32_t cold = w.pool.Counts().cold_cached_pages;
      const auto plan = w.pool.PlanPrefix(kLocalTenant, text);
      const uint32_t missing = uint32_t(text.size() / kKvPageTokens - plan.matched_nodes.size());
      need = missing > w.pool.Counts().free_pages ? missing - w.pool.Counts().free_pages : 0;
      CHECK(w.pool.OpenSequence(seq, kLocalTenant, text, {}, w.Clock(), seq));
      CHECK(cold - plan.matched_nodes.size() - w.pool.Counts().cold_cached_pages == need);
      w.WritePages(seq, text);
      CHECK(w.pool.ReleaseSequence(seq, true));
      order.push_back({text, again, 0});
    } else if (w.pool.AllocatedSegments() > 2 && w.Roll(3)) {
      const uint32_t cold = w.pool.Counts().cold_cached_pages;
      const uint32_t room = (w.pool.AllocatedSegments() - 1) * 8;
      need = cold > room ? cold - room : 0;
      CHECK(w.Shrink(ShrinkReason::Pressure));
      CHECK(cold - w.pool.Counts().cold_cached_pages == need);
    } else {
      w.pool.ExpandSegment();
    }
    evicted += need;
    for (Use& use : order) use.left = w.pool.PlanPrefix(kLocalTenant, use.text).matched_nodes.size();
    for (const bool used : {false, true}) {
      bool older_left = false;
      for (const Use& use : order) {
        if (use.used != used) continue;
        const bool whole = use.left == use.text.size() / kKvPageTokens;
        CHECK(whole || !older_left);  // It gave up a page, so nothing older in its tier is left.
        older_left = older_left || use.left;
      }
    }
    std::erase_if(order, [](const Use& use) { return use.left == 0; });
    w.pool.CheckInvariants();
  }
}

// L for chats of many turns: the pages of the earlier turns are proven and the ones of the last turn are not. A contraction
// still takes whole chats, the least recently used one first.
void TestPressureTakesWholeChats(unsigned seed, size_t& evicted) {
  g_seed = seed;
  KvPagePoolConfig cfg = Dynamic(16, 3);
  cfg.max_segments = 64;
  World w(cfg, false, seed);
  std::vector<Text> chats;  // oldest use first
  const auto left = [&](const Text& text) { return w.pool.PlanPrefix(kLocalTenant, text).matched_nodes.size(); };
  for (g_step = 0; g_step < 400; ++g_step) {
    w.now += 1.0;
    if (w.Roll(8)) {
      Text text;
      if (chats.size() > 3 && w.Roll(5)) {
        const auto it = chats.begin() + long(w.Roll(chats.size()));
        text = *it, chats.erase(it);
      }
      const int32_t base = int32_t(w.rng());
      for (size_t i = 0, grow = (1 + w.Roll(4)) * kKvPageTokens; i < grow; ++i) text.push_back(base + int32_t(i));
      const size_t missing = text.size() / kKvPageTokens - left(text);
      while (w.pool.Counts().free_pages < missing) CHECK(w.pool.ExpandSegment());  // So only a contraction evicts.
      const uint64_t seq = w.next_seq++;
      CHECK(w.pool.OpenSequence(seq, kLocalTenant, text, {}, w.Clock(), seq) && w.pool.ReleaseSequence(seq, true));
      chats.push_back(text);
      continue;
    }
    std::vector<size_t> before;
    for (const Text& text : chats) before.push_back(left(text));
    const uint32_t cold = w.pool.Counts().cold_cached_pages;
    const uint32_t room = (w.pool.AllocatedSegments() - 1) * 16;
    if (!w.Shrink(w.Roll(2) ? ShrinkReason::Pressure : ShrinkReason::Manual)) continue;
    const uint32_t need = cold > room ? cold - room : 0;
    CHECK(cold - w.pool.Counts().cold_cached_pages == need);
    evicted += need;
    bool older_left = false;
    for (size_t i = 0; i < chats.size(); ++i) {
      const size_t now = left(chats[i]);
      CHECK(now == before[i] || !older_left);  // It gave up a page, so nothing older is left.
      older_left = older_left || now;
    }
    std::erase_if(chats, [&](const Text& text) { return left(text) == 0; });
    w.pool.CheckInvariants();
  }
}

// A page that expired by age and then lost its checkpoint still leaves before its ancestors and before each usable page.
void TestStrandedAfterAge() {
  KvPagePoolConfig cfg = Dynamic(4, 2);
  cfg.cold_max_idle_seconds = 5.0;
  KvPagePool pool(cfg);
  const Text chat(2 * kKvPageTokens, 7), start(chat.begin(), chat.begin() + kKvPageTokens), other(2 * kKvPageTokens, 9);
  uint64_t seq = 0;
  const auto use = [&](const Text& text, double now) {
    CHECK(pool.OpenSequence(++seq, kLocalTenant, text, {}, {now, 1, 45.0}, seq) && pool.ReleaseSequence(seq, true));
  };
  use(chat, 1.0), use(chat, 1.0);  // Proven.
  pool.ExpireColdPages(1.0);
  use(start, 5.0);
  pool.ExpireColdPages(7.0);
  CHECK(pool.ExpiredColdPages() == 1);  // The page that only the whole chat uses.
  use(other, 8.0);
  const auto usable = pool.FindNode(KeyAt(other, 2));
  CHECK(pool.ExpireStrandedPages(9.0, std::vector<uint32_t>{usable}, [](uint64_t) { return false; }) == 1);
  pool.CheckInvariants();
  for (size_t left = 2; left--;) {
    CHECK(pool.EvictOneColdLeaf({9.0, 1, 45.0}, false).evicted);
    CHECK(pool.PlanPrefix(kLocalTenant, chat).matched_nodes.size() == left);
    CHECK(pool.PlanPrefix(kLocalTenant, other).matched_nodes.size() == 2);
  }
}

// One stranded conversation of 7,936 pages (507,904 tokens) in a thread with a small stack.
void* EvictLongConversation(void*) {
  KvPagePool pool(Dynamic(1024, 8));  // Both conversations fill it.
  const PoolClock clk{1.0, 1, 45.0};
  Text text(7936 * kKvPageTokens);
  for (size_t i = 0; i < text.size(); ++i) text[i] = int32_t(i);
  const Text other(256 * kKvPageTokens, 9);
  CHECK(pool.OpenSequence(1, kLocalTenant, text, {}, clk, 1) && pool.ReleaseSequence(1, true));
  CHECK(pool.OpenSequence(2, kLocalTenant, other, {}, clk, 2) && pool.ReleaseSequence(2, true));
  const std::vector<uint32_t> usable{pool.FindNode(KeyAt(other, 256))};
  CHECK(pool.ExpireStrandedPages(2.0, usable, [](uint64_t) { return false; }) == 7936);
  const auto shrink = pool.BeginShrinkTailSegment(clk, false, ShrinkReason::Manual);
  CHECK(shrink.started && shrink.cold_pages_evicted == 7936 && shrink.relocations.size() == 256);
  CHECK(pool.PlanPrefix(kLocalTenant, other).matched_nodes.size() == 256);
  return nullptr;
}
void TestLongConversationFitsAThreadStack() {
  pthread_attr_t attr;
  pthread_t thread;
  CHECK(pthread_attr_init(&attr) == 0 && pthread_attr_setstacksize(&attr, 256 << 10) == 0);
  CHECK(pthread_create(&thread, &attr, EvictLongConversation, nullptr) == 0 && pthread_join(thread, nullptr) == 0);
  pthread_attr_destroy(&attr);
}

// S with disk writes in flight: their pages are not free yet, so the last usable prefix has no place to go and stays.
void TestIdleWaitsForDiskWrites() {
  KvPagePoolConfig cfg = Dynamic(4, 3);
  KvPagePool pool(cfg);
  const PoolClock clk{1.0, 1, 45.0};
  Text old_text(8 * kKvPageTokens, 7), text(3 * kKvPageTokens, 9);
  CHECK(pool.OpenSequence(1, kLocalTenant, old_text, {}, clk, 1) && pool.OpenSequence(2, kLocalTenant, text, {}, clk, 2));
  CHECK(pool.ReleaseSequence(1, true) && pool.ReleaseSequence(2, true));
  for (int i = 0; i < 8; ++i) CHECK(pool.EvictOneColdLeaf(clk, /*allow_spill=*/true).spill_decision == SpillDecision::Enqueue);
  CHECK(pool.TailSegmentColdPages() == 3 && pool.WithinIdleShrinkCap() && !pool.CanIdleShrinkTailSegment());
  CHECK(!pool.BeginShrinkTailSegment(clk, false, ShrinkReason::Idle).started);
  for (const auto& item : pool.DrainEnqueuedSpills()) CHECK(pool.CompleteSpill(item.page_id, true));
  const auto shrink = pool.BeginShrinkTailSegment(clk, false, ShrinkReason::Idle);
  CHECK(shrink.started && shrink.cold_pages_evicted == 0 && shrink.relocations.size() == 3);
  CHECK(pool.FinalizeShrinkTailSegment(shrink.segment_id));
  CHECK(pool.PlanPrefix(kLocalTenant, text).matched_nodes.size() == 3);
  pool.CheckInvariants();
}

}  // namespace

int main() {
  TestIdleWaitsForDiskWrites();
  TestStrandedAfterAge();
  TestLongConversationFitsAThreadStack();
  size_t idle = 0, stranded = 0, evicted = 0;
  for (unsigned seed = 1; seed <= 6; ++seed)
    for (const bool disk : {false, true}) TestMatchesSurviveIdle(seed, disk, idle, stranded);
  g_seed = 0;
  CHECK(idle > 50 && stranded > 500);  // The random orders reach the rules that this test is for.
  std::printf("PASS idle contraction keeps each match (segments=%zu expired_seen=%zu)\n", idle, stranded);
  for (unsigned seed = 1; seed <= 10; ++seed) TestPressureTakesTheOldest(seed, evicted);
  std::printf("PASS pressure takes the oldest conversation first (evicted=%zu)\n", evicted);
  evicted = 0;
  for (unsigned seed = 1; seed <= 8; ++seed) TestPressureTakesWholeChats(seed, evicted);
  CHECK(evicted > 500);
  std::printf("PASS pressure takes whole chats of many turns (evicted=%zu)\n", evicted);
}
