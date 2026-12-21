// Independent token and ticket ledgers for the host side of paged KV.
#include "../engine/runtime/kv_page_pool.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstdio>
#include <numeric>
#include <random>
#include <vector>

namespace {
using namespace crucible;
using Tokens = std::vector<int32_t>;
constexpr int kSteps = 60000;

void TestBoundedOpen() {
  KvPagePool pool({.total_pages = 8});
  const Tokens prompt(130, 7);
  assert(pool.OpenSequence(1, kLocalTenant, prompt, {}, {}, 1));
  // The restore limit excludes the second page, but its key is already in the tree.
  AdmitResult result;
  assert(pool.OpenSequence(2, kLocalTenant, prompt, {}, {}, 2, &result, 64));
  pool.CheckInvariants();
  assert(result.matched_prefix_tokens == 64 && result.allocated_new_pages == 1);
  assert(pool.ReleaseSequence(2, false));
  pool.CheckInvariants();
  assert(pool.PlanPrefix(kLocalTenant, prompt).matched_nodes.size() == 2);
}

void TestDeferredFork() {
  KvPagePool pool({.total_pages = 8});
  const Tokens prompt(65, 11);
  assert(pool.OpenSequence(1, kLocalTenant, prompt, {}, {}, 1, nullptr, 0, false));
  // Deferred blocks must stay private until the producer publishes the completed rows.
  const bool premature = pool.ForkSequence(1, 2, 2);
  pool.CanonicalizeCompletedBlocks(1);
  pool.CheckInvariants();
  assert(!premature);
  assert(pool.ForkSequence(1, 2, 3));
  pool.CheckInvariants();
}

// A paused slot keeps its token ledger but owns no physical pages. The model applies
// relocation descriptors to its old bindings rather than copying the new table.
struct Slot {
  Tokens tokens;
  std::vector<int32_t> bound;
  uint64_t order = 0;
  bool active() const { return !bound.empty(); }
};
using Slots = std::array<Slot, 8>;

void Bind(const KvPagePool& pool, Slots& slots, size_t i) {
  const auto view = pool.GetPageTableView(i + 1);
  slots[i].bound.assign(view.page_ids, view.page_ids + view.num_pages);
}

void CheckPool(const KvPagePool& pool, const Slots& slots) {
  pool.CheckInvariants();
  std::vector<uint32_t> refs(pool.TotalPages());
  size_t live = 0;
  for (size_t i = 0; i < slots.size(); ++i) {
    const auto& s = slots[i];
    assert(pool.HasSequence(i + 1) == s.active());
    if (!s.active()) continue;
    ++live;
    const auto table = pool.GetPageTableView(i + 1);
    assert(pool.SnapshotSequenceRequest(i + 1)->prompt_tokens == s.tokens);
    assert(size_t(table.token_count) == s.tokens.size());
    assert(s.bound.size() == (s.tokens.size() + 63) / 64);
    assert(table.PhysicalPage(table.token_count) == kInvalidPageId);
    for (size_t b = 0; b < s.bound.size(); ++b) {
      assert(table.PhysicalPage(int(b * 64)) == s.bound[b]);
      ++refs.at(s.bound[b]);
    }
  }
  assert(pool.ActiveSequenceCount() == live);
  for (size_t p = 0; p < refs.size(); ++p) assert(pool.GetPageActiveRef(int(p)) == refs[p]);
  const auto& budget = pool.GetSpillBudget();
  assert(budget.PendingPages() == pool.Counts().spilling_pages);
  assert(budget.PendingBytes() == pool.Counts().spilling_pages * pool.PageBytes());
  assert(budget.DayWrittenBytes() + budget.DayReservedBytes() <= budget.Config().daily_write_cap_bytes);
}

void Shrink(KvPagePool& pool, Slots& slots, PoolClock clock, ShrinkReason reason) {
  if (auto seg = pool.RetiringSegmentId()) {
    const bool ready = pool.CanFinalizeRetiringSegment();
    assert(pool.FinalizeShrinkTailSegment(*seg) == ready);
    return;
  }
  const auto sr = pool.BeginShrinkTailSegment(clock, reason == ShrinkReason::Manual, reason);
  if (reason == ShrinkReason::Idle) assert(sr.cold_pages_evicted == 0);
  std::vector<uint64_t> remapped;
  for (size_t i = 0; i < slots.size(); ++i) {
    bool changed = false;
    for (auto& p : slots[i].bound) {
      for (const auto& r : sr.relocations) {
        if (p != r.src_page_id) continue;
        assert(uint32_t(p) / pool.PagesPerSegment() == sr.segment_id);
        assert(uint32_t(r.dst_page_id) / pool.PagesPerSegment() < sr.segment_id);
        p = r.dst_page_id;
        changed = true;
      }
    }
    if (changed) remapped.push_back(i + 1);
  }
  assert(remapped == sr.remapped_seq_ids);
}

void Reload(KvPagePool& pool, PoolClock clock, const Tokens& tokens, bool corrupt) {
  const auto n = tokens.size() / 64;
  if (!n) return;
  auto block = std::span(tokens).first(64);
  const auto image = ComputeBlockImageDigest({}, 0, 64);
  PageKey key{kLocalTenant, ComputePrefixBlockHash(kLocalTenant, {}, block, image), image};
  if (corrupt) key.prefix_block_hash[0] ^= 1;
  uint32_t parent = kInvalidTreeNode;
  int32_t pid;
  const auto before = pool.Counts();
  const bool ok = pool.ReloadColdPageAfter(parent, key, block, clock, pid);
  if (corrupt) {
    assert(!ok && parent == kInvalidTreeNode && pid == kInvalidPageId);
    assert(pool.Counts().free_pages == before.free_pages && pool.Counts().cold_cached_pages == before.cold_cached_pages);
  } else if (ok) {
    assert(pool.PlanPrefix(kLocalTenant, block).matched_page_ids == Tokens{pid});
  }
}

void TestPoolTransitions() {
  std::mt19937 rng(0x51c0ffee);
  KvPagePoolConfig cfg;
  cfg.pages_per_segment = 4;
  cfg.max_segments = 6;
  cfg.initial_segments = 3;
  cfg.page_bytes = 256;
  cfg.spill.max_pending_pages = 3;
  cfg.spill.daily_write_cap_bytes = 32 * cfg.page_bytes;
  KvPagePool pool(cfg);
  Slots slots{};
  int forks = 0, rollbacks = 0, resumes = 0, paused = 0;
  for (uint64_t step = 1; step <= kSteps; ++step) {
    const PoolClock clock{step / 1024.0, step / 512, step % 7 ? 40.0 : 74.0};
    const auto op = rng() % 100;
    const auto i = rng() % slots.size();
    auto& s = slots[i];
    const auto id = i + 1;
    if (op < 6) {
      pool.ExpandSegment();
    } else if (op < 18) {
      Shrink(pool, slots, clock, op < 10 ? ShrinkReason::Idle : op < 15 ? ShrinkReason::Pressure : ShrinkReason::Manual);
    } else if (op < 24) {
      const auto ids = pool.SpillingPageIds();
      if (ids.empty()) pool.EvictOneColdLeaf(clock);
      else assert(pool.CompleteSpill(ids[rng() % ids.size()], rng() % 4 != 0));
    } else if (op < 30) {
      Reload(pool, clock, s.tokens, rng() % 2);
    } else if (op < 35 && pool.ActiveSequenceCount()) {
      auto it = std::max_element(slots.begin(), slots.end(), [](const Slot& a, const Slot& b) { return a.order < b.order; });
      const uint64_t victim = 1 + std::distance(slots.begin(), it);
      assert(pool.NewestActiveSequence() == victim);
      assert(pool.ReleaseSequence(victim));
      it->bound.clear();
      it->order = 0;
      ++paused;
    } else if (!s.active()) {
      const auto src = rng() % slots.size();
      if (s.tokens.empty() && slots[src].active() && op < 65) {
        if (pool.ForkSequence(src + 1, id, step)) {
          s = slots[src];
          s.order = step;
          ++forks;
        }
      } else {
        const bool resume = !s.tokens.empty();
        if (!resume) {
          s.tokens.resize(1 + rng() % 256);
          std::iota(s.tokens.begin(), s.tokens.end(), 1000 * int(rng() % 4));
        }
        if (pool.OpenSequence(id, kLocalTenant, s.tokens, {}, clock, step, nullptr, rng() % 260, rng() % 2)) {
          Bind(pool, slots, i);
          s.order = step;
          resumes += resume;
        } else if (!resume || op > 90) s = {};
      }
    } else if (op < 52) {
      assert(pool.ReleaseSequence(id, rng() % 2));
      if (op < 40 && s.tokens.size() > 1) {
        s.tokens.resize(1 + rng() % (s.tokens.size() - 1));
        s.bound.clear();
        s.order = 0;
        ++rollbacks;
      } else s = {};
    } else if (op < 66) {
      pool.CanonicalizeCompletedBlocks(id);
      Bind(pool, slots, i);
      if (s.tokens.size() >= 64) assert(pool.AttachGdpCheckpoint(id, s.tokens.size() / 64 - 1, step, 32));
    } else {
      const Tokens extra(1 + rng() % 64, int(rng() % 8));
      if (pool.AppendTokens(id, extra, clock, rng() % 2).status == GrowStatus::Ok) {
        s.tokens.insert(s.tokens.end(), extra.begin(), extra.end());
        Bind(pool, slots, i);
      }
    }
    CheckPool(pool, slots);
  }
  std::printf("pool: %d steps, %d forks, %d rollbacks, %d pauses, %d reopens, %zu relocations\n",
              kSteps, forks, rollbacks, paused, resumes, size_t(pool.Stats().page_relocations));
  assert(forks > 100 && rollbacks > 100 && paused > 100 && resumes > 100 && pool.Stats().page_relocations > 100);
}

// Derive occupancy from the outstanding tickets, including old days. The daily
// reservation includes only today's writes, even when completions arrive out of order.
void TestSpillTransitions() {
  std::mt19937 rng(0x51b00);
  SpillBudgetConfig cfg;
  cfg.max_pending_pages = 3;
  cfg.max_pending_bytes = 40;
  cfg.max_pending_aux_bytes = 32;
  cfg.daily_write_cap_bytes = 192;
  cfg.thermal_gate_enabled = true;
  cfg.max_nvme_temp_c = 73;
  cfg.max_rate_bytes_per_sec = 256;
  cfg.burst_bytes = 48;
  SpillBudget budget(cfg);
  struct Pending { SpillTicket ticket; int kind; };
  std::vector<Pending> pending;
  uint64_t day = 0, written = 0, total = 0, tokens = cfg.burst_bytes;
  uint64_t tick = 0, last = 0;
  for (int step = 0; step < kSteps; ++step) {
    tick += rng() % 9;
    if (!pending.empty() && rng() % 100 < 40) {
      const auto i = rng() % pending.size();
      auto t = pending[i].ticket;
      const bool success = rng() % 4 != 0;
      assert(budget.Complete(t, success));
      assert(!budget.Complete(pending[i].ticket, true));
      if (success) {
        total += t.bytes;
        if (t.day_id == day) written += t.bytes;
      }
      pending.erase(pending.begin() + i);
    } else {
      const auto today = uint64_t(1 + step / 120) - (rng() % 17 == 0);
      if (today > day) { day = today; written = 0; }
      const auto kind = int(rng() % 3);
      const auto bytes = uint64_t(4 + rng() % 21);
      const double temp = rng() % 8 ? 42 : 73;
      const double now = double(tick) / 256;
      tokens = std::min(cfg.burst_bytes, tokens + tick - last);
      last = tick;
      uint64_t aux = 0, pages = 0, count = 0, reserved = 0;
      for (auto& p : pending) {
        if (p.kind == 2) aux += p.ticket.bytes;
        else { pages += p.ticket.bytes; ++count; }
        if (p.ticket.day_id == day) reserved += p.ticket.bytes;
      }
      const bool full = kind == 2 ? aux + bytes > cfg.max_pending_aux_bytes
                                  : pages + bytes > cfg.max_pending_bytes || count >= cfg.max_pending_pages;
      SpillTicket t;
      const auto got = kind == 0 ? budget.TryEnqueue(bytes, now, today, temp, t)
                     : kind == 1 ? budget.TryReserveWriteThrough(bytes, now, today, temp, t)
                                 : budget.TryReserveAuxiliaryWrite(bytes, now, today, temp, t);
      if (temp >= cfg.max_nvme_temp_c) assert(got == SpillDecision::DropThermal);
      else if (reserved + written + bytes > cfg.daily_write_cap_bytes) assert(got == SpillDecision::DropWriteCap);
      else if (full) assert(got == SpillDecision::DropQueueFull);
      else if (tokens < bytes) assert(got == SpillDecision::DropRateLimited);
      else {
        assert(got == SpillDecision::Enqueue && t.active && t.day_id == day && t.bytes == bytes);
        tokens -= bytes;
        pending.push_back({t, kind});
      }
    }
    uint64_t bytes = 0, reserved = 0, evictions = 0;
    for (const auto& p : pending) {
      bytes += p.ticket.bytes;
      if (p.ticket.day_id == day) reserved += p.ticket.bytes;
      evictions += p.kind == 0;
    }
    assert(budget.PendingBytes() == bytes && budget.PendingPages() == evictions);
    assert(budget.DayReservedBytes() == reserved && budget.DayWrittenBytes() == written);
    assert(budget.AvailableTokens() == double(tokens) && budget.Stats().total_bytes_written == total);
  }
  const auto& stats = budget.Stats();
  assert(stats.drop_thermal && stats.drop_queue_full && stats.drop_write_cap && stats.drop_rate_limited);
  assert(stats.completed && stats.failed);
  std::printf("spill: %d steps, %zu completed, %zu failed, %zu queue, %zu cap, %zu rate, %zu thermal drops\n",
              kSteps, size_t(stats.completed), size_t(stats.failed), size_t(stats.drop_queue_full),
              size_t(stats.drop_write_cap), size_t(stats.drop_rate_limited), size_t(stats.drop_thermal));
}

}  // namespace

int main() {
  TestDeferredFork();
  TestBoundedOpen();
  TestPoolTransitions();
  TestSpillTransitions();
}
