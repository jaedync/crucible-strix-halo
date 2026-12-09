// Host-only C++20 unit + randomized property/fuzz tests for LoopPassPool and CRUCIBLE_LOOP_ADAPTER
// pooled bank options (banks=N, loop_ctx=C).
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "../engine/runtime/loop_pass_pool.h"
#include "../engine/runtime/loop_request.h"

namespace {

using crucible::LoopAdapterSwitch;
using crucible::LoopBankBytes;
using crucible::LoopPassPool;
using crucible::LoopPassesToBanks;
using crucible::ParseLoopAdapterSwitch;
using crucible::ServeQsaCacheBytes;

void TestSwitchParsing() {
  // Default unpooled request mode keeps banks=0, loop_ctx=0.
  {
    const LoopAdapterSwitch sw = ParseLoopAdapterSwitch("/tmp/loop.safetensors,mode=request,passes=4");
    assert(sw.enabled);
    assert(sw.request_mode);
    assert(sw.max_passes == 4);
    assert(sw.pool_banks == 0);
    assert(sw.loop_ctx == 0);
  }
  // Pooled request mode with banks and loop_ctx.
  {
    const LoopAdapterSwitch sw =
        ParseLoopAdapterSwitch("/tmp/loop.safetensors,mode=request,passes=4,banks=3,loop_ctx=65536");
    assert(sw.enabled);
    assert(sw.request_mode);
    assert(sw.max_passes == 4);
    assert(sw.pool_banks == 3);
    assert(sw.loop_ctx == 65536);
  }
  // Option order does not matter (banks before mode=request).
  {
    const LoopAdapterSwitch sw = ParseLoopAdapterSwitch("/tmp/loop.safetensors,banks=2,request,passes=3");
    assert(sw.request_mode);
    assert(sw.pool_banks == 2);
    assert(sw.max_passes == 3);
  }
  // Reject banks with mode=all (explicit or implicit).
  auto expect_throw = [](const char* raw) {
    bool threw = false;
    try {
      (void)ParseLoopAdapterSwitch(raw);
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    assert(threw);
  };
  expect_throw("/tmp/loop.safetensors,banks=2");
  expect_throw("/tmp/loop.safetensors,mode=all,banks=2");
  expect_throw("/tmp/loop.safetensors,mode=request,banks=0");
  expect_throw("/tmp/loop.safetensors,mode=request,banks=-1");
  expect_throw("/tmp/loop.safetensors,mode=request,banks=113");
  assert(ParseLoopAdapterSwitch("/tmp/loop.safetensors,mode=request,banks=112").pool_banks == 112);
  expect_throw("/tmp/loop.safetensors,mode=request,banks=2,banks=3");
  expect_throw("/tmp/loop.safetensors,mode=all,loop_ctx=65536");
  expect_throw("/tmp/loop.safetensors,mode=request,loop_ctx=100");
  expect_throw("/tmp/loop.safetensors,mode=request,loop_ctx=65537");
  expect_throw("/tmp/loop.safetensors,mode=request,loop_ctx=65536,loop_ctx=32768");
}

void TestByteAccounting() {
  // One extra pass over [16, 32) on Flash-Next has 4 QSA layers and 12 GDN layers.
  constexpr size_t kPend = 258;
  const size_t pend_bytes = sizeof(float) * crucible::kGdnHeads * crucible::SpecPendRows(crucible::SpecSpanRows()) * kPend;
  const size_t gdn_layer = crucible::kGdnStateBytes + crucible::kGdnHistBytes + pend_bytes;
  const size_t fixed_stock = 36ull * gdn_layer + crucible::kPleRingBytes;
  const size_t bank_256k = LoopBankBytes(262144, /*compact=*/true, 16, 32);
  const size_t stock_256k = fixed_stock + ServeQsaCacheBytes(262144, /*compact=*/true, 262144, 0);
  const size_t t2_256k = (fixed_stock + 12ull * gdn_layer) + ServeQsaCacheBytes(262144, /*compact=*/true, 262144, 4);
  assert(t2_256k - stock_256k == bank_256k);

  // 4 stock slots + 3 pooled banks must save 9 banks vs 4 eager T=4 slots (12 banks).
  const size_t pooled_total = 4 * stock_256k + 3 * bank_256k;
  const size_t eager_t4_total =
      4 * ((fixed_stock + 36ull * gdn_layer) + ServeQsaCacheBytes(262144, /*compact=*/true, 262144, 12));
  assert(eager_t4_total - pooled_total == 9 * bank_256k);

  // Capped loop_ctx=65536 cuts per-bank memory by >3x vs 262144.
  const size_t bank_64k = LoopBankBytes(65536, /*compact=*/true, 16, 32);
  assert(bank_64k * 3 < bank_256k);

  // 5-arg LoopBankBytes forwards pool_bf16 without hardcoding compile-time kQsaPoolBf16 (review M2).
  const size_t bank_bf16 = LoopBankBytes(262144, /*compact=*/true, 16, 32, /*pool_bf16=*/true);
  const size_t bank_fp32 = LoopBankBytes(262144, /*compact=*/true, 16, 32, /*pool_bf16=*/false);
  assert(bank_bf16 == LoopBankBytes(262144, /*compact=*/true, pend_bytes, 16, 32, /*pool_bf16=*/true));
  assert(bank_fp32 == LoopBankBytes(262144, /*compact=*/true, pend_bytes, 16, 32, /*pool_bf16=*/false));
  assert(bank_fp32 - bank_bf16 == 4ull * (crucible::QsaPoolBytes(262144, false) - crucible::QsaPoolBytes(262144, true)));
}

void TestBasicLeaseResumeAndLruReclaim() {
  // 4 slots, 3 pass banks (supports 3x T=2 or 1x T=4 + 3 stock).
  LoopPassPool pool(/*slots=*/4, /*total_banks=*/3, /*bank_ctx=*/262144);
  pool.CheckInvariants();
  assert(LoopPassesToBanks(0) == 0);
  assert(LoopPassesToBanks(1) == 0);
  assert(LoopPassesToBanks(2) == 1);
  assert(LoopPassesToBanks(4) == 3);

  // T=5 needs 4 banks > 3 total -> kImpossible.
  auto plan_bad = pool.PlanReclaim(0, 5);
  assert(plan_bad.status == LoopPassPool::Status::kImpossible);

  // Slot 0 opens T=2 (1 bank), slot 1 opens T=2 (1 bank), slot 2 opens T=2 (1 bank).
  auto b0 = pool.BindSlot(0, 2, true);
  assert(!b0.reused && b0.attached.size() == 1);
  auto b1 = pool.BindSlot(1, 2, true);
  assert(!b1.reused && b1.attached.size() == 1);
  auto b2 = pool.BindSlot(2, 2, true);
  assert(!b2.reused && b2.attached.size() == 1);
  assert(pool.FreeCount() == 0);
  assert(pool.ActiveBankCount() == 3);

  // Slot 3 wants T=2 -> busy because all 3 banks are active.
  auto plan_busy = pool.PlanReclaim(3, 2);
  assert(plan_busy.status == LoopPassPool::Status::kBusy);
  // Slot 3 wants stock (T=0) -> kOk immediately (0 banks needed).
  auto plan_stock = pool.PlanReclaim(3, 0);
  assert(plan_stock.status == LoopPassPool::Status::kOk && plan_stock.victims.empty());
  auto b3_stock = pool.BindSlot(3, 0, true);
  assert(b3_stock.attached.empty());
  pool.MarkSlotIdle(3);

  // Close slot 1 first (oldest idle), then slot 0 (newer idle).
  pool.MarkSlotIdle(1);
  pool.MarkSlotIdle(0);
  assert(pool.ActiveBankCount() == 1);
  assert(pool.IdleResidentBankCount() == 2);

  // Same-slot resident resume on slot 0 (T=2 again): keeps exact same bank ID!
  const int slot0_bank = pool.SlotBanks(0)[0];
  auto plan_resume = pool.PlanReclaim(0, 2);
  assert(plan_resume.status == LoopPassPool::Status::kOk && plan_resume.victims.empty());
  auto b0_resume = pool.BindSlot(0, 2, true);
  assert(b0_resume.reused && b0_resume.attached.size() == 1 && b0_resume.attached[0] == slot0_bank);
  pool.MarkSlotIdle(0);  // slot 0 is now newer than slot 1

  // Slot 3 now asks for T=2: must pick slot 1 as LRU victim (not slot 0).
  auto plan_lru = pool.PlanReclaim(3, 2);
  assert(plan_lru.status == LoopPassPool::Status::kOk);
  assert(plan_lru.victims.size() == 1 && plan_lru.victims[0] == 1);
  auto reclaimed = pool.ReclaimIdleSlot(1);
  assert(reclaimed.size() == 1);
  auto b3_loop = pool.BindSlot(3, 2, true);
  assert(!b3_loop.reused && b3_loop.attached.size() == 1);
  pool.CheckInvariants();

  // Close slot 2 and slot 3 -> all 3 banks are idle-resident across slots 0, 2, 3.
  pool.MarkSlotIdle(2);
  pool.MarkSlotIdle(3);

  // Slot 0 now requests T=4 (needs 3 banks): keeps its own 1 bank + reclaims 2 victims in LRU order (slot 2 then 3).
  auto plan_t4 = pool.PlanReclaim(0, 4);
  assert(plan_t4.status == LoopPassPool::Status::kOk);
  assert(plan_t4.victims.size() == 2 && plan_t4.victims[0] == 2 && plan_t4.victims[1] == 3);
  for (int victim : plan_t4.victims) pool.ReclaimIdleSlot(victim);
  auto b0_t4 = pool.BindSlot(0, 4, false);
  assert(!b0_t4.reused && b0_t4.attached.size() == 3);
  pool.CheckInvariants();

  // Transition slot 0 back to stock: returns all 3 banks to free list!
  pool.MarkSlotIdle(0);
  auto b0_stock = pool.BindSlot(0, 0, true);
  assert(b0_stock.attached.empty() && b0_stock.detached.size() == 3);
  assert(pool.FreeCount() == 3);
  pool.MarkSlotIdle(0);
  pool.CheckInvariants();
}

void TestRandomizedPropertyFuzz() {
  std::mt19937_64 rng(0xC80C1B1E5EEDULL);
  constexpr int kSlots = 4;
  constexpr int kBanks = 5;
  LoopPassPool pool(kSlots, kBanks, 65536);

  std::vector<bool> active(kSlots, false);
  std::vector<int> active_passes(kSlots, 0);
  std::vector<std::vector<int>> pinned_banks(kSlots);

  for (int step = 0; step < 25000; ++step) {
    const int action = int(rng() % 100);
    if (action < 45) {
      // Open a random inactive slot with random passes in [0, 7].
      std::vector<int> idle;
      for (int s = 0; s < kSlots; ++s) if (!active[s]) idle.push_back(s);
      if (idle.empty()) continue;
      const int slot = idle[rng() % idle.size()];
      const int passes = int(rng() % 8);
      const auto plan = pool.PlanReclaim(slot, passes);
      if (LoopPassesToBanks(passes) > kBanks) {
        assert(plan.status == LoopPassPool::Status::kImpossible);
        continue;
      }
      if (plan.status == LoopPassPool::Status::kBusy) {
        // Must never happen for stock/coda-only (0 banks).
        assert(passes >= 2);
        // Free + all idle-resident banks across all slots must genuinely be < needed.
        assert(pool.FreeCount() + pool.IdleResidentBankCount() < LoopPassesToBanks(passes));
        continue;
      }
      assert(plan.status == LoopPassPool::Status::kOk);
      // Every victim must be inactive and distinct from target slot.
      for (int victim : plan.victims) {
        assert(victim != slot);
        assert(!active[victim]);
        pool.ReclaimIdleSlot(victim);
      }
      const bool keep_same = (rng() % 2 == 0);
      const auto res = pool.BindSlot(slot, passes, keep_same);
      assert(int(res.attached.size()) == LoopPassesToBanks(passes));
      active[slot] = true;
      active_passes[slot] = passes;
      pinned_banks[slot] = res.attached;
    } else if (action < 85) {
      // Close a random active slot.
      std::vector<int> running;
      for (int s = 0; s < kSlots; ++s) if (active[s]) running.push_back(s);
      if (running.empty()) continue;
      const int slot = running[rng() % running.size()];
      // Verify active slot's banks were never stolen while active!
      assert(pool.SlotBanks(slot) == pinned_banks[slot]);
      pool.MarkSlotIdle(slot);
      active[slot] = false;
      active_passes[slot] = 0;
      pinned_banks[slot].clear();
    } else {
      // Explicitly reclaim a random idle slot that holds banks.
      std::vector<int> reclaimable;
      for (int s = 0; s < kSlots; ++s)
        if (!active[s] && !pool.SlotBanks(s).empty()) reclaimable.push_back(s);
      if (reclaimable.empty()) continue;
      const int slot = reclaimable[rng() % reclaimable.size()];
      pool.ReclaimIdleSlot(slot);
      assert(pool.SlotBanks(slot).empty());
    }
    pool.CheckInvariants();
  }

  // Drain everything: all banks must return to free list with zero leaks.
  for (int s = 0; s < kSlots; ++s) {
    if (active[s]) pool.MarkSlotIdle(s);
    pool.ReclaimIdleSlot(s);
  }
  assert(pool.FreeCount() == kBanks);
  assert(pool.ActiveBankCount() == 0);
  assert(pool.IdleResidentBankCount() == 0);
  pool.CheckInvariants();
}

}  // namespace

int main() {
  TestSwitchParsing();
  TestByteAccounting();
  TestBasicLeaseResumeAndLruReclaim();
  TestRandomizedPropertyFuzz();
  std::printf("loop_pass_pool_test: OK\n");
  return 0;
}
