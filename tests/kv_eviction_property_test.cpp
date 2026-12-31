// Properties of cold-page eviction over random orders of events (#297, #375). Host only: it needs no device.
//   S  Maintenance and idle contraction change the match of no prompt while no age limit is set.
//   L  Pressure takes whole conversations, the least recently used one first, and only as many pages as have no room.
//   P  Pressure takes a leaf with no saved state, or the one with the least replay for each byte that it frees.
//   B  A contraction moves each binding of a page, also when forks share the page, and names each moved sequence once.
//   D  Each resident block keeps its own payload through every move, eviction and reload.
#include "../engine/runtime/kv_page_pool.h"

#include <pthread.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <limits>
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

// P: the pages, checkpoints and partial states of separate conversations. The price here comes from the texts, so it
// uses no index, no page of the pool and no lookup that an earlier price made.
struct PricedChat {
  Text text;
  size_t left = 0;           // resident pages
  std::map<size_t, double> grid;  // bytes of the checkpoint after each page
};
struct PricedTail {
  size_t chat, pages;
  PageKey key;
  Text suffix;
  size_t rows;  // tokens after the last full page
  double bytes;
};
double PriceOf(const std::vector<PricedChat>& chats, const std::vector<PricedTail>& tails, size_t at, double page_bytes) {
  const PricedChat& chat = chats[at];
  size_t restore_points = chat.grid.count(chat.left), rows_after = 0;
  double bytes = restore_points ? chat.grid.at(chat.left) : 0.0;
  for (const PricedTail& tail : tails)
    if (tail.chat == at && tail.pages == chat.left) ++restore_points, rows_after += tail.rows, bytes += tail.bytes;
  if (!restore_points) return -1.0;  // free: no replay
  size_t pages = 1;
  while (pages < chat.left && !chat.grid.count(chat.left - pages)) ++pages;
  size_t freed = pages, replay = pages * kKvPageTokens;
  for (const PricedTail& tail : tails) {
    if (tail.chat != at || tail.pages >= chat.left || chat.left - tail.pages >= pages) continue;
    const size_t back = chat.left - tail.pages;
    freed = std::min(freed, back);
    const size_t from = tail.pages * kKvPageTokens;
    if (tail.suffix.size() < kKvPageTokens &&
        std::equal(tail.suffix.begin(), tail.suffix.end(), chat.text.begin() + long(from)))
      replay = std::min(replay, back * kKvPageTokens - tail.suffix.size());
  }
  return (double(replay) * double(restore_points) + double(rows_after)) / (double(freed) * page_bytes + bytes);
}
void TestPressureTakesTheLowestPrice(unsigned seed, size_t& priced) {
  g_seed = seed, g_step = 0;
  std::mt19937 rng(seed);
  const auto roll = [&](size_t n) { return std::uniform_int_distribution<size_t>(0, n - 1)(rng); };
  KvPagePoolConfig cfg;
  cfg.total_pages = 640;
  cfg.page_bytes = 4096;
  KvPagePool pool(cfg);
  std::vector<PricedChat> chats;
  std::vector<PricedTail> tails;
  std::set<uint64_t> grid;
  size_t lists = 0;
  pool.SetCheckpointRetention([&](uint64_t id) {
    return grid.contains(id) ? KvPagePool::CheckpointRetention::Resident : KvPagePool::CheckpointRetention::Missing;
  });
  pool.SetTailCharge(
      [&](const PageKey& key) {
        KvPagePool::TailCharge cost;
        for (const PricedTail& tail : tails)
          if (tail.key == key) cost.full_pages = tail.pages, ++cost.count, cost.suffix_rows += tail.rows, cost.bytes += tail.bytes;
        return cost;
      },
      [&](KvPagePool::TailStates& states) {
        ++lists;
        for (const PricedTail& tail : tails) states.push_back({&tail.key, tail.pages, tail.suffix});
      });
  uint64_t seq = 0;
  for (size_t open = 2 + roll(31); open--;) {  // The pool looks at 33 leaves.
    ++seq;
    PricedChat chat;
    chat.left = 1 + roll(20);
    for (size_t i = 0; i < chat.left * kKvPageTokens; ++i) chat.text.push_back(int32_t(rng() % 1000));
    CHECK(pool.OpenSequence(seq, kLocalTenant, chat.text, {}, {}, seq));
    for (size_t n = roll(3); n--;) {
      const size_t pages = roll(2) ? chat.left : 1 + roll(chat.left);
      const uint64_t id = 1000 * seq + n;
      const uint64_t bytes = 1 + roll(20000);
      CHECK(pool.AttachGdpCheckpoint(seq, pages - 1, id, bytes));
      grid.insert(id), chat.grid[pages] = double(bytes);
    }
    for (size_t n = roll(5); n--;) {
      const size_t pages = roll(3) ? 1 + roll(chat.left) : chat.left;
      const size_t from = pages * kKvPageTokens, size = roll(6) ? 1 + roll(kKvPageTokens - 1) : kKvPageTokens + roll(3);
      Text suffix(chat.text.begin() + long(std::min(from, chat.text.size())),
                  chat.text.begin() + long(std::min(from + size, chat.text.size())));
      suffix.resize(size, 5000);
      if (roll(3) == 0) suffix[roll(size)] = 6000;
      tails.push_back({chats.size(), pages, KeyAt(chat.text, pages), suffix, size % kKvPageTokens, double(1 + roll(20000))});
    }
    CHECK(pool.ReleaseSequence(seq));
    chats.push_back(std::move(chat));
  }
  std::shuffle(tails.begin(), tails.end(), rng);
  for (;; ++g_step) {
    std::vector<double> prices(chats.size());
    double best = std::numeric_limits<double>::infinity();
    size_t leaves = 0;
    for (size_t i = 0; i < chats.size(); ++i)
      if (chats[i].left) ++leaves, best = std::min(best, prices[i] = PriceOf(chats, tails, i, cfg.page_bytes));
    if (!leaves) break;
    lists = 0;
    CHECK(pool.EvictOneColdLeaf({}, false).evicted && lists <= 1);
    size_t taken = 0;
    for (size_t i = 0; i < chats.size(); ++i) {
      const size_t left = pool.PlanPrefix(kLocalTenant, chats[i].text).matched_nodes.size();
      if (left == chats[i].left) continue;
      CHECK(left + 1 == chats[i].left && prices[i] == best && ++taken == 1);
      chats[i].left = left;
    }
    CHECK(taken == 1);
    priced += best >= 0.0 && leaves > 1;
    // The store can lose a partial state between two evictions.
    if (!tails.empty() && roll(8) == 0) tails.erase(tails.begin() + long(roll(tails.size())));
  }
}

// B: random open texts and forks of them, and contractions until no segment can leave.
void TestContractionMovesEachBinding(unsigned seed, size_t& moved) {
  g_seed = seed;
  std::mt19937 rng(seed);
  const auto roll = [&](size_t n) { return std::uniform_int_distribution<size_t>(0, n - 1)(rng); };
  KvPagePool pool(Dynamic(8, 8));
  std::set<uint64_t> live;
  uint64_t next = 1;
  const auto pick = [&] { return *std::next(live.begin(), long(roll(live.size()))); };
  for (g_step = 0; g_step < 60; ++g_step) {
    const size_t op = roll(5);
    if (op < 2) {
      const uint64_t id = next++;
      if (pool.OpenSequence(id, kLocalTenant, Text((1 + roll(20)) * kKvPageTokens + roll(2), int32_t(id)), {}, {}, id)) live.insert(id);
    } else if (live.empty()) {
      continue;
    } else if (op < 4) {
      const uint64_t from = pick(), id = next++;
      if (pool.ForkSequence(from, id, id)) live.insert(id);
    } else {
      const uint64_t id = pick();
      CHECK(pool.ReleaseSequence(id));
      live.erase(id);
    }
  }
  // The first texts have the low pages. Without them, the later segments have a place to go.
  for (size_t n = live.size() / 2; n--; live.erase(live.begin())) CHECK(pool.ReleaseSequence(*live.begin()));
  while (true) {
    std::map<uint64_t, std::pair<std::vector<int32_t>, uint64_t>> before;
    uint64_t newest = 0;
    for (const uint64_t id : live) {
      const auto view = pool.GetPageTableView(id);
      before[id] = {{view.page_ids, view.page_ids + view.num_pages}, view.mapping_generation};
      newest = std::max(newest, view.mapping_generation);
    }
    const auto shrink = pool.BeginShrinkTailSegment({}, false, ShrinkReason::Manual);
    if (!shrink.started) break;
    std::map<int32_t, int32_t> to;
    for (const auto& move : shrink.relocations) CHECK(to.emplace(move.src_page_id, move.dst_page_id).second);
    std::vector<uint64_t> changed;
    std::set<uint64_t> generations;
    std::map<uint64_t, int32_t> last;  // new generation: the last page that moved
    for (const uint64_t id : live) {
      auto [pages, generation] = before[id];
      int32_t last_source = -1;
      for (int32_t& page : pages)
        if (const auto it = to.find(page); it != to.end()) last_source = std::max(last_source, page), page = it->second;
      const auto view = pool.GetPageTableView(id);
      CHECK(std::equal(pages.begin(), pages.end(), view.page_ids, view.page_ids + view.num_pages));
      if (last_source < 0) {
        CHECK(view.mapping_generation == generation);
        continue;
      }
      changed.push_back(id);
      CHECK(view.mapping_generation > newest && generations.insert(view.mapping_generation).second);
      last[view.mapping_generation] = last_source;
    }
    CHECK(shrink.remapped_seq_ids == changed);
    CHECK(std::is_sorted(last.begin(), last.end(), [](const auto& a, const auto& b) { return a.second < b.second; }));
    moved += changed.size();
    CHECK(pool.FinalizeShrinkTailSegment(shrink.segment_id));
    pool.CheckInvariants();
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
  size_t priced = 0, moved = 0;
  for (unsigned seed = 1; seed <= 60; ++seed) TestPressureTakesTheLowestPrice(seed, priced);
  CHECK(priced > 500);
  std::printf("PASS pressure takes the lowest price (priced=%zu)\n", priced);
  for (unsigned seed = 1; seed <= 200; ++seed) TestContractionMovesEachBinding(seed, moved);
  CHECK(moved > 200);
  std::printf("PASS contraction moves each binding (sequences=%zu)\n", moved);
}
