// Adversarial unit tests and randomized state-machine fuzzer for KvPagePool, SpillBudget,
// and FifoAdmissionController (Phase 2A unified dynamic paged KV pool).
#include "../engine/runtime/ablate_request.h"
#include "../engine/runtime/kv_page_pool.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <map>
#include <numeric>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

using namespace crucible;

namespace {

#define CHECK(cond)                                                                                   \
  do {                                                                                                \
    if (!(cond)) {                                                                                    \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                            \
      std::abort();                                                                                   \
    }                                                                                                 \
  } while (0)

std::vector<int32_t> MakeTokens(int32_t base, size_t count) {
  std::vector<int32_t> out(count);
  for (size_t i = 0; i < count; ++i) out[i] = base + static_cast<int32_t>(i);
  return out;
}

BlockDigest MakeDigest(uint8_t tag) {
  BlockDigest d{};
  for (size_t i = 0; i < d.size(); ++i) d[i] = static_cast<uint8_t>(tag ^ static_cast<uint8_t>(i * 13 + 7));
  return d;
}

StateTenant MakeTenant(uint8_t tag) {
  StateTenant t{};
  for (size_t i = 0; i < t.size(); ++i) t[i] = static_cast<uint8_t>(tag + static_cast<uint8_t>(i * 5));
  return t;
}

// The block hashes name pages on disk, so their bytes are a format. The values come from Python hashlib.
void TestPersistedBlockHashes() {
  const auto hex = [](const BlockDigest& digest) {
    std::string out;
    char pair[3];
    for (const uint8_t byte : digest) std::snprintf(pair, sizeof pair, "%02x", byte), out += pair;
    return out;
  };
  StateTenant tenant{};
  BlockDigest parent{}, image{};
  for (size_t i = 0; i < 32; ++i) tenant[i] = uint8_t(i), parent[i] = uint8_t(200 - i), image[i] = uint8_t(i * 3);
  std::vector<int32_t> tokens(64);
  for (size_t i = 0; i < tokens.size(); ++i) tokens[i] = int32_t((i * 2654435761ULL + 7) & 0x7fffffff);
  CHECK(hex(ComputePrefixBlockHash(tenant, parent, tokens, image)) ==
        "79a325821bdddda88b31b1234f918d9b29d5f53c6ab5a4433d07e6615291b2b0");
  CHECK(hex(ComputePrefixBlockHash(tenant, parent, std::span(tokens).first(5), image)) ==
        "bfa15c37c839a0f88c7d85b7c956d6350df84b3ca418476e71570874762e7ec6");
}

// A queued page is offered when it is cold, and again after a refusal. Calls while the pages are active change nothing.
void TestProvenWritesWaitForColdPages() {
  KvPagePoolConfig cfg;
  cfg.total_pages = 16;
  KvPagePool pool(cfg);
  const PoolClock clk{10.0, 1, 45.0};
  const auto tokens = MakeTokens(100, 3 * kKvPageTokens);
  std::vector<int32_t> offered;
  bool take = true;
  const auto drain = [&] {
    offered.clear();
    pool.DrainProvenWriteThroughs([&](const EnqueuedSpillDesc& item) {
      offered.push_back(item.page_id);
      return take;
    });
    pool.CheckInvariants();
    return offered.size();
  };
  const auto open = [&](uint64_t id) { CHECK(pool.OpenSequence(id, kLocalTenant, tokens, {}, clk, id)); };
  open(1);
  CHECK(pool.ReleaseSequence(1));
  CHECK(drain() == 0);  // one use proves nothing
  open(2);              // the second use of the pages puts them in the queue
  for (int step = 0; step < 3; ++step) CHECK(drain() == 0);
  CHECK(pool.ReleaseSequence(2));
  take = false;
  CHECK(drain() == 1 && drain() == 1);  // the scan stops at a refusal, and the next call tries again
  take = true;
  CHECK(drain() == 3 && std::set<int32_t>(offered.begin(), offered.end()).size() == 3);
  CHECK(drain() == 0);
}

// 1. Exact Mistral 5 Nano byte math, PageTableView mapping, and GDP checkpoint attachment.
void TestGeometryPageTableAndGdpCheckpoints() {
  CHECK(kKvPageTokens == 64);
  CHECK(kNemoKvIndexBytesPerToken == 6436);
  CHECK(kNemoBudgetBytesPerToken == 6440);
  CHECK(kNemoPagePayloadBytes == 411904);
  CHECK(kNemoPageBudgetBytes == 412160);
  CHECK(kNemoGdpBankBytes == 31653888ULL);
  CHECK(kNemoGdpCheckpointBytes == 31666176ULL);

  // 65 GiB unified UMA pool capacity check (~169,335 pages at 412,160 B/page; ~165,000 after GDP reserves).
  const uint64_t pool_65_gib = uint64_t(65) << 30;
  const uint64_t pages_65_gib = pool_65_gib / kNemoPageBudgetBytes;
  CHECK(pages_65_gib == 169335);
  CHECK(pages_65_gib * kKvPageTokens == 10837440);

  KvPagePoolConfig cfg;
  cfg.total_pages = 8;
  cfg.spill.daily_write_cap_bytes = 0;
  KvPagePool pool(cfg);
  PoolClock clk{1.0, 1, 45.0};

  auto tokens = MakeTokens(100, 135);  // 2 full pages (128) + 1 partial page (7)
  AdmitResult res;
  CHECK(pool.OpenSequence(1, kLocalTenant, tokens, {}, clk, 1, &res));
  CHECK(res.status == AdmitStatus::Admitted);
  CHECK(res.matched_prefix_pages == 0);
  CHECK(res.allocated_new_pages == 3);
  pool.CheckInvariants();

  // Verify PageTableView maps pos -> (page_ids[pos >> 6], pos & 63).
  PageTableView view = pool.GetPageTableView(1);
  CHECK(view.num_pages == 3);
  CHECK(view.token_count == 135);
  CHECK(view.PhysicalPage(-1) == kInvalidPageId);
  CHECK(view.PhysicalPage(135) == kInvalidPageId);
  for (int32_t pos = 0; pos < 135; ++pos) {
    CHECK(view.LogicalPage(pos) == (pos >> 6));
    CHECK(view.SlotInPage(pos) == (pos & 63));
    CHECK(view.PhysicalPage(pos) == view.page_ids[pos >> 6]);
    CHECK(view.PhysicalPage(pos) >= 0);
  }

  // Attach GDP checkpoints on both full prefix pages; partial page index 2 must fail.
  CHECK(pool.AttachGdpCheckpoint(1, 0, 1001));
  CHECK(pool.AttachGdpCheckpoint(1, 1, 1002));
  CHECK(!pool.AttachGdpCheckpoint(1, 2, 1003));
  CHECK(pool.GdpCheckpointCount() == 2);
  CHECK(pool.GdpCheckpointBytes() == 2 * kNemoGdpCheckpointBytes);
  auto ckpt = pool.GetGdpCheckpoint(1, 1);
  CHECK(ckpt.has_value() && ckpt->checkpoint_id == 1002 && ckpt->token_pos == 128);
  pool.CheckInvariants();

  // Release sequence -> partial page frees immediately, 2 full pages become ColdCached with GDP checkpoints intact.
  CHECK(pool.ReleaseSequence(1, true));
  CHECK(pool.Counts().free_pages == 6);
  CHECK(pool.Counts().active_unique_pages == 0);
  CHECK(pool.Counts().cold_cached_pages == 2);
  CHECK(pool.GdpCheckpointCount() == 2);
  pool.CheckInvariants();

  // Reopen matching sequence -> hits both pages zero-copy and sees the attached GDP checkpoint.
  CHECK(pool.OpenSequence(2, kLocalTenant, tokens, {}, clk, 2, &res));
  CHECK(res.matched_prefix_pages == 2);
  CHECK(res.matched_prefix_tokens == 128);
  CHECK(res.allocated_new_pages == 1);  // only partial tail
  auto ckpt2 = pool.GetGdpCheckpoint(2, 1);
  CHECK(ckpt2.has_value() && ckpt2->checkpoint_id == 1002);
  CHECK(pool.ReleaseSequence(2, true));
  pool.CheckInvariants();

  // Evict both cold leaves and verify GDP checkpoint accounting returns to 0.
  auto ev1 = pool.EvictOneColdLeaf(clk, false);
  CHECK(ev1.evicted && ev1.evicted_gdp_checkpoint.has_value() && ev1.evicted_gdp_checkpoint->checkpoint_id == 1002);
  auto ev2 = pool.EvictOneColdLeaf(clk, false);
  CHECK(ev2.evicted && ev2.evicted_gdp_checkpoint.has_value() && ev2.evicted_gdp_checkpoint->checkpoint_id == 1001);
  CHECK(pool.GdpCheckpointCount() == 0);
  CHECK(pool.GdpCheckpointBytes() == 0);
  CHECK(pool.Counts().free_pages == 8);
  pool.CheckInvariants();
}

// 2. Zero use-after-evict, Copy-on-Write on partial-page fork, and full-block deduplication.
void TestZeroUseAfterEvictAndCowPartialFork() {
  KvPagePoolConfig cfg;
  cfg.total_pages = 6;
  cfg.spill.daily_write_cap_bytes = 0;
  KvPagePool pool(cfg);
  PoolClock clk{1.0, 1, 45.0};

  // Sequence 1 has 70 tokens: 1 full page + 1 partial tail (6 tokens).
  auto base = MakeTokens(10, 70);
  CHECK(pool.OpenSequence(1, kLocalTenant, base, {}, clk, 1));
  const int32_t full_pid = pool.GetPageTableView(1).page_ids[0];
  const int32_t partial_pid = pool.GetPageTableView(1).page_ids[1];
  CHECK(pool.GetPageActiveRef(full_pid) == 1);
  CHECK(pool.GetPageActiveRef(partial_pid) == 1);

  // Zero-copy fork into Sequence 2: shares both full and partial pages without allocating.
  CHECK(pool.ForkSequence(1, 2, 2));
  CHECK(pool.Counts().active_unique_pages == 2);
  CHECK(pool.GetPageActiveRef(full_pid) == 2);
  CHECK(pool.GetPageActiveRef(partial_pid) == 2);
  pool.CheckInvariants();

  // Attempting cold eviction while only active pages exist must evict nothing (zero use-after-evict).
  CHECK(!pool.EvictOneColdLeaf(clk, true).evicted);
  CHECK(pool.GetPageState(full_pid) == PageState::Active);
  CHECK(pool.GetPageState(partial_pid) == PageState::Active);

  // Mutate Sequence 2 by appending 1 token -> must trigger CoW on partial_pid and report CowCopyDesc!
  const int32_t tok_a[1] = {9001};
  auto g2 = pool.AppendTokens(2, tok_a, clk);
  CHECK(g2.status == GrowStatus::Ok);
  CHECK(g2.cow_copies == 1);
  CHECK(g2.cow_copy.has_value());
  CHECK(g2.cow_copy->src_page_id == partial_pid);
  CHECK(g2.cow_copy->dst_page_id == pool.GetPageTableView(2).page_ids[1]);
  CHECK(g2.cow_copy->partial_len == 6);
  CHECK(pool.Stats().cow_copies == 1);
  CHECK(pool.GetPageTableView(1).page_ids[1] == partial_pid);
  CHECK(pool.GetPageTableView(2).page_ids[1] != partial_pid);
  CHECK(pool.GetPageActiveRef(partial_pid) == 1);
  CHECK(pool.GetPageActiveRef(pool.GetPageTableView(2).page_ids[1]) == 1);
  pool.CheckInvariants();

  // Now complete BOTH Sequence 1 and Sequence 2 to 128 tokens with identical remaining suffix -> deduplication!
  std::vector<int32_t> suffix_1(58);
  suffix_1[0] = 9001;
  for (size_t i = 1; i < suffix_1.size(); ++i) suffix_1[i] = 5000 + static_cast<int32_t>(i);
  std::vector<int32_t> suffix_2(suffix_1.begin() + 1, suffix_1.end());

  auto g1 = pool.AppendTokens(1, suffix_1, clk);
  CHECK(g1.status == GrowStatus::Ok);
  CHECK(g1.cow_copies == 0);
  auto g2b = pool.AppendTokens(2, suffix_2, clk);
  CHECK(g2b.status == GrowStatus::Ok);
  CHECK(pool.Stats().deduplicated_pages == 1);
  CHECK(pool.GetPageTableView(1).page_ids[1] == pool.GetPageTableView(2).page_ids[1]);
  CHECK(pool.GetPageActiveRef(pool.GetPageTableView(1).page_ids[1]) == 2);
  CHECK(pool.Counts().active_unique_pages == 2);
  CHECK(pool.Counts().free_pages == 4);
  pool.CheckInvariants();

  // Edge case: CoW on 100%-full pool rescued by preempting forked sibling (active_ref drops 2 -> 1).
  CHECK(pool.ReleaseSequence(1, false));
  CHECK(pool.ReleaseSequence(2, false));
  KvPagePoolConfig small_cfg;
  small_cfg.total_pages = 3;
  small_cfg.spill.daily_write_cap_bytes = 0;
  KvPagePool small_pool(small_cfg);
  FifoAdmissionController ctrl(small_pool);
  auto prompt_140 = MakeTokens(1, 140);  // 2 full + 1 partial = 3 pages (100% of pool)
  CHECK(ctrl.Submit({10, kLocalTenant, prompt_140, {}, 16}, clk).status == AdmitStatus::Admitted);
  CHECK(ctrl.ForkSequence(10, 11));
  CHECK(small_pool.Counts().active_unique_pages == 3);
  CHECK(small_pool.Counts().free_pages == 0);
  // Seq 10 appends 1 token inside its partial 3rd page -> must preempt Seq 11 so active_ref drops 2 -> 1!
  const int32_t one_tok[1] = {777};
  auto grow_cow = ctrl.AppendTokens(10, one_tok, clk);
  CHECK(grow_cow.status == GrowStatus::Ok);
  CHECK(grow_cow.preempted_request_ids.size() == 1 && grow_cow.preempted_request_ids[0] == 11);
  CHECK(small_pool.GetSequenceView(10)->token_count == 141);
  ctrl.CheckInvariants();
}

// 3. Prefix-cache tenant isolation (stock vs abliterated vs other tenant) and multimodal image digest isolation.
void TestTenantAndMultimodalIsolation() {
  KvPagePoolConfig cfg;
  cfg.total_pages = 32;
  cfg.spill.daily_write_cap_bytes = 0;
  KvPagePool pool(cfg);
  PoolClock clk{1.0, 1, 45.0};

  const StateTenant stock = kLocalTenant;
  const StateTenant ablated = AblatedTenant(kLocalTenant);
  const StateTenant other = MakeTenant(0x5A);
  CHECK(stock != ablated && stock != other && ablated != other);

  const auto prompt = MakeTokens(42, 128);  // 2 full pages
  AdmitResult r_stock, r_ablated, r_other, r_stock2;

  CHECK(pool.OpenSequence(1, stock, prompt, {}, clk, 1, &r_stock));
  CHECK(r_stock.matched_prefix_pages == 0);
  CHECK(r_stock.allocated_new_pages == 2);

  // Ablated tenant with identical tokens must NOT hit stock pages!
  CHECK(pool.OpenSequence(2, ablated, prompt, {}, clk, 2, &r_ablated));
  CHECK(r_ablated.matched_prefix_pages == 0);
  CHECK(r_ablated.allocated_new_pages == 2);
  CHECK(pool.GetPageTableView(1).page_ids[0] != pool.GetPageTableView(2).page_ids[0]);

  // Third tenant with identical tokens must NOT hit stock or ablated pages!
  CHECK(pool.OpenSequence(3, other, prompt, {}, clk, 3, &r_other));
  CHECK(r_other.matched_prefix_pages == 0);
  CHECK(r_other.allocated_new_pages == 2);

  // Second stock request hits BOTH pages zero-copy while seq 1 is still active!
  CHECK(pool.OpenSequence(4, stock, prompt, {}, clk, 4, &r_stock2));
  CHECK(r_stock2.matched_prefix_pages == 2);
  CHECK(r_stock2.allocated_new_pages == 0);
  CHECK(pool.GetPageTableView(1).page_ids[0] == pool.GetPageTableView(4).page_ids[0]);
  CHECK(pool.GetPageTableView(1).page_ids[1] == pool.GetPageTableView(4).page_ids[1]);
  pool.CheckInvariants();

  // Multimodal isolation: two distinct same-size images spanning across page 0 and page 1 (offset 50..80).
  const std::vector<ImageSpanDesc> img_a = {{50, 80, 280, 280, MakeDigest(0x11)}};
  const std::vector<ImageSpanDesc> img_b = {{50, 80, 280, 280, MakeDigest(0x22)}};
  const std::vector<ImageSpanDesc> img_a_shifted = {{51, 81, 280, 280, MakeDigest(0x11)}};

  AdmitResult r_img_a, r_img_b, r_img_shift, r_img_a2;
  // Text-only pages already cached for `stock` must NOT match multimodal prompt with img_a.
  CHECK(pool.OpenSequence(10, stock, prompt, img_a, clk, 10, &r_img_a));
  CHECK(r_img_a.matched_prefix_pages == 0);
  CHECK(r_img_a.allocated_new_pages == 2);

  // Distinct same-size image img_b must NOT hit img_a on page 0 or page 1!
  CHECK(pool.OpenSequence(11, stock, prompt, img_b, clk, 11, &r_img_b));
  CHECK(r_img_b.matched_prefix_pages == 0);
  CHECK(r_img_b.allocated_new_pages == 2);

  // Same image digest at shifted offset must NOT hit img_a!
  CHECK(pool.OpenSequence(12, stock, prompt, img_a_shifted, clk, 12, &r_img_shift));
  CHECK(r_img_shift.matched_prefix_pages == 0);
  CHECK(r_img_shift.allocated_new_pages == 2);

  // Exact same tenant + tokens + img_a hits BOTH pages zero-copy!
  CHECK(pool.OpenSequence(13, stock, prompt, img_a, clk, 13, &r_img_a2));
  CHECK(r_img_a2.matched_prefix_pages == 2);
  CHECK(r_img_a2.allocated_new_pages == 0);
  CHECK(pool.GetPageTableView(10).page_ids[0] == pool.GetPageTableView(13).page_ids[0]);
  CHECK(pool.GetPageTableView(10).page_ids[1] == pool.GetPageTableView(13).page_ids[1]);
  pool.CheckInvariants();
}

// A routed reply hangs under the shared native prompt pages, and no other tenant can reach it.
void TestTenantChainSharesPromptAndIsolatesReply() {
  KvPagePoolConfig cfg;
  cfg.total_pages = 32;
  cfg.spill.daily_write_cap_bytes = 0;
  KvPagePool pool(cfg);
  const PoolClock clk{1.0, 1, 45.0};
  const StateTenant base = kLocalTenant;
  const auto all = MakeTokens(7, 320);  // 2 native pages, 2 routed pages, 1 page of a later history
  const TenantChain tail{{2, MakeTenant(0x14)}, {4, MakeTenant(0x15)}}, rival{{2, MakeTenant(0x12)}};
  const std::span<const int32_t> prompt = std::span(all).first(150);

  CHECK(pool.OpenSequence(1, base, prompt, {}, clk, 1, nullptr, SIZE_MAX, false, std::span(tail).first(1)));
  pool.CanonicalizeCompletedBlocks(1, 2);
  CHECK(pool.AppendTokens(1, std::span(all).subspan(150), clk, false).status == GrowStatus::Ok);
  pool.CheckInvariants();
  CHECK(pool.CanonicalizeCompletedBlocks(1, 3) == 0);
  pool.SetSequenceChain(1, tail);  // The writer learns a later change after it published earlier blocks.
  CHECK(pool.CanonicalizeCompletedBlocks(1) == 0);
  pool.CheckInvariants();
  bool rejected = false;
  try { pool.SetSequenceChain(1, rival); } catch (const std::logic_error&) { rejected = true; }
  CHECK(rejected);
  CHECK(pool.SequenceBlockKey(1, 1)->tenant == base && pool.SequenceBlockKey(1, 3)->tenant == tail[0].tenant);
  CHECK(pool.SequenceBlockKey(1, 4)->tenant == tail[1].tenant);

  auto matched = [&](const StateTenant& tenant, const TenantChain& t) {
    return pool.PlanPrefix(tenant, all, {}, SIZE_MAX, t).matched_nodes.size();
  };
  const TenantChain early{{1, tail[0].tenant}}, late{{3, tail[0].tenant}}, open{tail[0]};
  CHECK(matched(base, {}) == 2 && matched(base, tail) == 5 && matched(base, open) == 4);
  CHECK(matched(base, rival) == 2 && matched(base, early) == 1 && matched(base, late) == 2);
  CHECK(matched(tail[0].tenant, {}) == 0 && matched(MakeTenant(1), tail) == 0);

  // A native sequence with the same tokens keeps its own pages beside the routed ones.
  CHECK(pool.OpenSequence(2, base, all, {}, clk, 2));
  pool.CheckInvariants();
  CHECK(pool.GetPageTableView(1).page_ids[1] == pool.GetPageTableView(2).page_ids[1]);
  CHECK(pool.GetPageTableView(1).page_ids[2] != pool.GetPageTableView(2).page_ids[2]);
  CHECK(pool.SnapshotSequenceRequest(1)->chain == tail && pool.SnapshotSequenceRequest(2)->chain.empty());

  // Spill order is leaf first, so a reload crosses the tenant boundary with the native parent in place.
  pool.ReleaseSequence(2, false);
  pool.ReleaseSequence(1);
  const auto keys = pool.PlanPrefix(base, all, {}, SIZE_MAX, tail).matched_hashes;
  for (int i = 0; i < 3; ++i) CHECK(pool.EvictOneColdLeaf(clk, false).evicted);
  CHECK(matched(base, tail) == 2);
  uint32_t parent = pool.PlanPrefix(base, all).matched_nodes.back();
  const auto block = std::span(all).subspan(128, 64);
  const PageKey key{tail[0].tenant, keys[2], {}};
  int32_t page = kInvalidPageId;
  CHECK(!pool.RestoreColdPageAfter(parent, key, block, clk, [](int32_t) {}, &page));
  const StateTenant stranger = MakeTenant(1);
  CHECK(!pool.RestoreColdPageAfter(parent, key, block, clk, [](int32_t) {}, &page, nullptr, &stranger));
  CHECK(pool.RestoreColdPageAfter(parent, key, block, clk, [](int32_t) {}, &page, nullptr, &base));
  CHECK(matched(base, tail) == 3 && matched(base, {}) == 2);
  pool.CheckInvariants();
}

// 4. Probation-first then LRU protected cold-leaf eviction order.
void TestProbationBeforeProtectedLruEviction() {
  KvPagePoolConfig cfg;
  cfg.total_pages = 8;
  cfg.spill.daily_write_cap_bytes = 0;
  KvPagePool pool(cfg);
  PoolClock clk{1.0, 1, 45.0};

  // Branch P1 (proven): 2 full pages, hit twice -> promoted to protected.
  auto p1 = MakeTokens(1000, 128);
  CHECK(pool.OpenSequence(1, kLocalTenant, p1, {}, clk, 1));
  const int32_t p1_leaf = pool.GetPageTableView(1).page_ids[1];
  CHECK(pool.ReleaseSequence(1, true));
  CHECK(pool.OpenSequence(2, kLocalTenant, p1, {}, clk, 2));  // hit promotes p1!
  CHECK(pool.ReleaseSequence(2, true));

  // Branch U1 (unproven probation): 1 full page, never hit again.
  auto u1 = MakeTokens(2000, 64);
  CHECK(pool.OpenSequence(3, kLocalTenant, u1, {}, clk, 3));
  const int32_t u1_leaf = pool.GetPageTableView(3).page_ids[0];
  CHECK(pool.ReleaseSequence(3, true));

  // Branch U2 (unproven probation, newer than U1): 1 full page.
  auto u2 = MakeTokens(3000, 64);
  CHECK(pool.OpenSequence(4, kLocalTenant, u2, {}, clk, 4));
  const int32_t u2_leaf = pool.GetPageTableView(4).page_ids[0];
  CHECK(pool.ReleaseSequence(4, true));

  CHECK(pool.ProbationLeafCount() == 2);
  CHECK(pool.ProtectedLeafCount() == 1);
  pool.CheckInvariants();

  // Evictions must pop probation LRU first (U1, then U2), and only then protected (P1 leaf, then P1 root).
  auto e1 = pool.EvictOneColdLeaf(clk, false);
  CHECK(e1.evicted && e1.from_probation && e1.page_id == u1_leaf);
  auto e2 = pool.EvictOneColdLeaf(clk, false);
  CHECK(e2.evicted && e2.from_probation && e2.page_id == u2_leaf);
  auto e3 = pool.EvictOneColdLeaf(clk, false);
  CHECK(e3.evicted && !e3.from_probation && e3.page_id == p1_leaf);
  // After p1_leaf leaves, p1's root automatically became a protected cold leaf!
  CHECK(pool.ProtectedLeafCount() == 1);
  auto e4 = pool.EvictOneColdLeaf(clk, false);
  CHECK(e4.evicted && !e4.from_probation);
  CHECK(pool.Counts().cold_cached_pages == 0);
  CHECK(pool.Counts().free_pages == 8);
  pool.CheckInvariants();
}

// Stranded conversations all get the age 0. The pool still gives up all of one before it takes a page of the next one.
static void TestEqualAgeEvictsWholeConversations() {
  KvPagePoolConfig cfg;
  cfg.total_pages = 16;
  KvPagePool pool(cfg);
  std::map<int32_t, uint64_t> owner;
  for (uint64_t id : {1, 2, 3}) {
    CHECK(pool.OpenSequence(id, kLocalTenant, MakeTokens(int32_t(id) * 1000, 3 * kKvPageTokens), {}, {}, id));
    for (int block = 0; block < 3; ++block) owner[pool.GetPageTableView(id).page_ids[block]] = id;
    if (id == 3) CHECK(pool.AttachGdpCheckpoint(id, 2, id, 4096));
    CHECK(pool.ReleaseSequence(id));
  }
  CHECK(pool.ExpireStrandedPages(2.0, {}, [](uint64_t) { return true; }) == 6);
  std::vector<uint64_t> order;
  while (pool.ColdLeafCount()) {
    const auto evicted = pool.EvictOneColdLeaf({}, false, KvPagePool::EvictOrder::LeastRecentlyUsed);
    order.push_back(owner.at(evicted.page_id));
    pool.CheckInvariants();
  }
  CHECK((order == std::vector<uint64_t>{2, 2, 2, 1, 1, 1, 3, 3, 3}));
}

// The pages of one round of SSD reloads share an age. The first victim is here the second leaf of the list, because the first
// one has a partial state. Its parent goes before all leaves of that age, not to the place that the victim had.
static void TestEqualAgeParentGoesFirst() {
  KvPagePoolConfig cfg;
  cfg.total_pages = 16;
  KvPagePool pool(cfg);
  std::map<int32_t, uint64_t> owner;
  for (uint64_t id : {1, 2}) {
    const auto tokens = MakeTokens(int32_t(id) * 1000, 3 * kKvPageTokens);
    for (size_t blocks = 1; blocks <= 3; ++blocks) {
      int32_t page = kInvalidPageId;
      CHECK(pool.ReloadColdPage(kLocalTenant, std::span(tokens).first(blocks * kKvPageTokens), {}, {}, page));
      owner[page] = id;
    }
  }
  CHECK(pool.OpenSequence(3, kLocalTenant, MakeTokens(3000, kKvPageTokens), {}, {}, 3));
  owner[pool.GetPageTableView(3).page_ids[0]] = 3;
  CHECK(pool.ReleaseSequence(3));
  bool first = true;
  pool.SetTailCharge([&](const PageKey&) { return KvPagePool::TailCharge{.count = std::exchange(first, false) ? 1u : 0u}; },
                     [](KvPagePool::TailStates&) {});
  std::vector<uint64_t> order;
  while (pool.ColdLeafCount()) {
    using Order = KvPagePool::EvictOrder;
    const auto evicted = pool.EvictOneColdLeaf({}, false, order.empty() ? Order::UnprovenFirst : Order::LeastRecentlyUsed);
    order.push_back(owner.at(evicted.page_id));
    pool.CheckInvariants();
  }
  CHECK((order == std::vector<uint64_t>{2, 2, 2, 1, 1, 1, 3}));
}

// 5. SSD spill saturation tests: 0 MB/s, 50 MB/s burst, daily wear cap, queue-full, and thermal >= 73 C.
void TestSpillBudgetAndPoolSaturation() {
  for (uint64_t cap : std::array<uint64_t, 3>{0, 300ULL << 30, UINT64_MAX}) {
    SpillBudgetConfig cfg;
    cfg.daily_write_cap_bytes = cap;
    SpillBudget budget(cfg);
    budget.RestoreDailyWrittenBytes(1, UINT64_MAX);
    SpillTicket ticket;
    const auto decision = budget.TryEnqueue(8192, 1, 1, 80.0, ticket);
    CHECK(decision == (cap == UINT64_MAX ? SpillDecision::Enqueue : SpillDecision::DropWriteCap));
  }
  constexpr uint64_t kMiB = 1ULL << 20;

  // 5a. 0 MB/s cap -> immediate DropRateLimited in O(1).
  {
    SpillBudgetConfig sc;
    sc.daily_write_cap_bytes = 100ULL << 30;
    sc.max_rate_bytes_per_sec = 0;
    sc.burst_bytes = 0;
    sc.max_pending_pages = 32;
    sc.max_pending_bytes = 32 * kMiB;
    SpillBudget b(sc);
    SpillTicket t;
    CHECK(b.TryEnqueue(kNemoPageBudgetBytes, 1.0, 1, 45.0, t) == SpillDecision::DropRateLimited);
    CHECK(!t.active);
    CHECK(b.Stats().drop_rate_limited == 1);
    CHECK(b.PendingPages() == 0);
  }

  // 5b. 50 MB/s burst cap -> burst exhausts cleanly, then refills at exact 50 MB/s.
  {
    SpillBudgetConfig sc;
    sc.daily_write_cap_bytes = 100ULL << 30;
    sc.max_rate_bytes_per_sec = 50ULL * 1000 * 1000;  // 50 MB/s
    sc.burst_bytes = 50ULL * 1000 * 1000;             // 1 s burst
    sc.max_pending_pages = 512;
    sc.max_pending_bytes = 256 * kMiB;
    SpillBudget b(sc);
    std::vector<SpillTicket> tickets;
    // 50,000,000 / 412,160 = 121.31 -> exactly 121 pages fit in initial burst, 122nd drops!
    for (int i = 0; i < 121; ++i) {
      SpillTicket t;
      CHECK(b.TryEnqueue(kNemoPageBudgetBytes, 0.0, 1, 45.0, t) == SpillDecision::Enqueue);
      tickets.push_back(t);
    }
    SpillTicket overflow;
    CHECK(b.TryEnqueue(kNemoPageBudgetBytes, 0.0, 1, 45.0, overflow) == SpillDecision::DropRateLimited);
    // Advance clock by 0.01 s -> +500,000 B refilled -> 1 more page fits!
    SpillTicket refilled;
    CHECK(b.TryEnqueue(kNemoPageBudgetBytes, 0.01, 1, 45.0, refilled) == SpillDecision::Enqueue);
    CHECK(b.Complete(refilled, true));
    for (auto& t : tickets) CHECK(b.Complete(t, true));
    CHECK(b.PendingPages() == 0);
    CHECK(b.Stats().completed == 122);
  }

  // 5c. Daily wear cap hit + calendar day rollover with in-flight ticket from previous day.
  {
    SpillBudgetConfig sc;
    sc.daily_write_cap_bytes = 2 * kNemoPageBudgetBytes;
    sc.max_rate_bytes_per_sec = 1000 * kMiB;
    sc.burst_bytes = 1000 * kMiB;
    sc.max_pending_pages = 16;
    sc.max_pending_bytes = 16 * kMiB;
    SpillBudget b(sc);
    SpillTicket t1, t2, t3;
    CHECK(b.TryEnqueue(kNemoPageBudgetBytes, 1.0, 10, 45.0, t1) == SpillDecision::Enqueue);
    CHECK(b.TryEnqueue(kNemoPageBudgetBytes, 1.0, 10, 45.0, t2) == SpillDecision::Enqueue);
    CHECK(b.TryEnqueue(kNemoPageBudgetBytes, 1.0, 10, 45.0, t3) == SpillDecision::DropWriteCap);
    // Roll to day 11 while t1 is still in flight; completing t1 must not underflow day 11 counters!
    CHECK(b.TryEnqueue(kNemoPageBudgetBytes, 2.0, 11, 45.0, t3) == SpillDecision::Enqueue);
    CHECK(b.Complete(t1, true));
    CHECK(b.Complete(t2, false));
    CHECK(b.DayReservedBytes() == kNemoPageBudgetBytes);
    CHECK(b.DayWrittenBytes() == 0);
    CHECK(b.Complete(t3, true));
    CHECK(b.DayReservedBytes() == 0);
    CHECK(b.DayWrittenBytes() == kNemoPageBudgetBytes);
    CHECK(b.PendingPages() == 0);
  }

  // 5d. Queue-full cap.
  {
    SpillBudgetConfig sc;
    sc.daily_write_cap_bytes = 100ULL << 30;
    sc.max_rate_bytes_per_sec = 1000 * kMiB;
    sc.burst_bytes = 1000 * kMiB;
    sc.max_pending_pages = 2;
    sc.max_pending_bytes = 16 * kMiB;
    SpillBudget b(sc);
    SpillTicket t1, t2, t3;
    CHECK(b.TryEnqueue(kNemoPageBudgetBytes, 1.0, 1, 45.0, t1) == SpillDecision::Enqueue);
    CHECK(b.TryEnqueue(kNemoPageBudgetBytes, 1.0, 1, 45.0, t2) == SpillDecision::Enqueue);
    CHECK(b.TryEnqueue(kNemoPageBudgetBytes, 1.0, 1, 45.0, t3) == SpillDecision::DropQueueFull);
    CHECK(b.Complete(t1, true));
    CHECK(b.TryEnqueue(kNemoPageBudgetBytes, 1.0, 1, 45.0, t3) == SpillDecision::Enqueue);
    CHECK(b.Complete(t2, true));
    CHECK(b.Complete(t3, true));
  }

  // 5e. NVMe thermal gate (< 73.0 C, fails closed on >= 73.0 C or NaN).
  {
    SpillBudgetConfig sc;
    sc.thermal_gate_enabled = true;
    sc.max_nvme_temp_c = 73.0;
    SpillBudget b(sc);
    SpillTicket t;
    CHECK(b.TryEnqueue(kNemoPageBudgetBytes, 1.0, 1, 73.0, t) == SpillDecision::DropThermal);
    CHECK(b.TryEnqueue(kNemoPageBudgetBytes, 1.0, 1, 78.5, t) == SpillDecision::DropThermal);
    CHECK(b.TryEnqueue(kNemoPageBudgetBytes, 1.0, 1, std::numeric_limits<double>::quiet_NaN(), t) ==
          SpillDecision::DropThermal);
    CHECK(b.Stats().drop_thermal == 3);
    CHECK(b.TryEnqueue(kNemoPageBudgetBytes, 1.0, 1, 72.9, t) == SpillDecision::Enqueue);
    CHECK(b.Complete(t, true));
  }

  // 5f. End-to-end pool progress under every background spill saturation mode
  // (0 MB/s, daily cap, queue full, thermal >= 73 C).
  for (int mode = 0; mode < 4; ++mode) {
    KvPagePoolConfig cfg;
    cfg.total_pages = 8;
    cfg.spill.max_pending_pages = (mode == 2) ? 2 : 8;
    cfg.spill.max_pending_bytes = 64 * kMiB;
    cfg.spill.max_rate_bytes_per_sec = (mode == 0) ? 0 : (1000 * kMiB);
    cfg.spill.burst_bytes = (mode == 0) ? 0 : (1000 * kMiB);
    cfg.spill.daily_write_cap_bytes = (mode == 1) ? 0 : (100ULL << 30);
    cfg.spill.thermal_gate_enabled = true;
    cfg.spill.max_nvme_temp_c = 73.0;
    const double temp = (mode == 3) ? 74.0 : 45.0;

    KvPagePool pool(cfg);
    FifoAdmissionController ctrl(pool);
    PoolClock clk{1.0, 1, temp};

    // Run 30 back-to-back 4-page sequences with explicit background eviction attempting async spills
    // after each completion; saturated guards drop in O(1) while active requests make 100% progress.
    for (uint64_t i = 1; i <= 30; ++i) {
      auto prompt = MakeTokens(static_cast<int32_t>(i * 1000), 256);  // 4 pages
      auto res = ctrl.Submit({i, kLocalTenant, prompt, {}, 0}, clk);
      CHECK(res.status == AdmitStatus::Admitted);
      CHECK(ctrl.CompleteSequence(i, clk).empty());
      while (pool.ColdLeafCount() > 0) {
        pool.EvictOneColdLeaf(clk, /*allow_spill=*/true);
      }
      if (mode == 2) {
        auto drained = pool.DrainEnqueuedSpills();
        CHECK(drained.size() == pool.Counts().spilling_pages);
        for (int32_t pid : pool.SpillingPageIds()) ctrl.CompleteSpill(pid, true, clk);
      }
      ctrl.CheckInvariants();
    }
    if (mode == 0) CHECK(pool.GetSpillBudget().Stats().drop_rate_limited > 0 && pool.Counts().spilling_pages == 0);
    if (mode == 1) CHECK(pool.GetSpillBudget().Stats().drop_write_cap > 0 && pool.Counts().spilling_pages == 0);
    if (mode == 2) CHECK(pool.GetSpillBudget().Stats().drop_queue_full > 0);
    if (mode == 3) CHECK(pool.GetSpillBudget().Stats().drop_thermal > 0 && pool.Counts().spilling_pages == 0);
  }
}

// 6. Strict FIFO ordering and anti-starvation head reservation.
void TestStrictFifoAndAntiStarvation() {
  KvPagePoolConfig cfg;
  cfg.total_pages = 16;
  cfg.spill.daily_write_cap_bytes = 0;
  KvPagePool pool(cfg);
  FifoAdmissionController ctrl(pool);
  PoolClock clk{1.0, 1, 45.0};

  // Impossible request (> total_pages) must be rejected immediately and never wedge the FIFO head.
  auto huge = MakeTokens(99999, 17 * kKvPageTokens);
  CHECK(ctrl.Submit({999, kLocalTenant, huge, {}, 0}, clk).status == AdmitStatus::RejectedExceedsPool);
  CHECK(ctrl.QueueSize() == 0);

  // R1 uses 10 pages (6 free remain).
  auto p1 = MakeTokens(1000, 10 * kKvPageTokens);
  CHECK(ctrl.Submit({1, kLocalTenant, p1, {}, 0}, clk).status == AdmitStatus::Admitted);
  CHECK(pool.Counts().free_pages == 6);

  // Large request R2 needs 12 pages -> waits at FIFO front.
  auto p_big = MakeTokens(2000, 12 * kKvPageTokens);
  auto r2 = ctrl.Submit({2, kLocalTenant, p_big, {}, 0}, clk);
  CHECK(r2.status == AdmitStatus::Queued && r2.queue_position == 0);

  // 10 tiny 1-page requests arrive behind R2: NONE may jump ahead of R2 even though 6 pages are free!
  for (uint64_t id = 3; id <= 12; ++id) {
    auto p_tiny = MakeTokens(static_cast<int32_t>(id * 1000), kKvPageTokens);
    auto rt = ctrl.Submit({id, kLocalTenant, p_tiny, {}, 0}, clk);
    CHECK(rt.status == AdmitStatus::Queued);
    CHECK(rt.queue_position == static_cast<size_t>(id - 2));
    CHECK(!pool.HasSequence(id));
  }
  CHECK(ctrl.FrontRequestId() == 2);
  ctrl.CheckInvariants();

  // R1 completes -> 16 pages available -> R2 (12 pages) admits FIRST, followed by R3..R6 (4 tiny pages = 16 total)!
  auto admitted = ctrl.CompleteSequence(1, clk);
  CHECK(admitted.size() == 5);
  CHECK(admitted[0] == 2);
  CHECK(admitted[1] == 3);
  CHECK(admitted[2] == 4);
  CHECK(admitted[3] == 5);
  CHECK(admitted[4] == 6);
  CHECK(ctrl.FrontRequestId() == 7);
  ctrl.CheckInvariants();

  // Complete R2..R6 -> remaining R7..R12 admit in exact strict FIFO order 7, 8, 9, 10, 11, 12!
  std::vector<uint64_t> order;
  for (uint64_t id : {2ULL, 3ULL, 4ULL, 5ULL, 6ULL}) {
    auto more = ctrl.CompleteSequence(id, clk);
    order.insert(order.end(), more.begin(), more.end());
  }
  CHECK(order == (std::vector<uint64_t>{7, 8, 9, 10, 11, 12}));
  for (uint64_t id : order) ctrl.CompleteSequence(id, clk);
  CHECK(ctrl.QueueSize() == 0);
  CHECK(pool.ActiveSequenceCount() == 0);
  ctrl.CheckInvariants();
}

// 7. Deadlock-freedom under 16 concurrent growing sequences exceeding 100% of pool capacity.
void TestDeadlockFreedom16ConcurrentGrowingSequences() {
  KvPagePoolConfig cfg;
  cfg.total_pages = 48;  // 16 sequences * 8 pages peak = 128 pages (267% of pool!)
  cfg.spill.max_pending_pages = 4;
  cfg.spill.max_pending_bytes = 8ULL << 20;
  cfg.spill.max_rate_bytes_per_sec = 50ULL * 1000 * 1000;
  cfg.spill.burst_bytes = 50ULL * 1000 * 1000;
  cfg.spill.daily_write_cap_bytes = 100ULL << 30;
  KvPagePool pool(cfg);
  FifoAdmissionController ctrl(pool);
  PoolClock clk{0.0, 1, 50.0};

  constexpr uint64_t kSeqs = 16;
  constexpr size_t kTargetTokens = 8 * kKvPageTokens;  // 512 tokens each

  // Admit all 16 sequences at 2 pages each (32 pages active, 16 free).
  for (uint64_t id = 1; id <= kSeqs; ++id) {
    auto prompt = MakeTokens(static_cast<int32_t>(id * 10000), 2 * kKvPageTokens);
    auto r = ctrl.Submit({id, kLocalTenant, prompt, {}, static_cast<uint32_t>(kTargetTokens)}, clk);
    CHECK(r.status == AdmitStatus::Admitted);
  }
  CHECK(pool.ActiveSequenceCount() == kSeqs);
  ctrl.CheckInvariants();

  std::set<uint64_t> completed;
  int32_t next_tok = 900000;
  uint64_t steps = 0;
  const uint64_t kMaxSteps = 200000;

  while (completed.size() < kSeqs && steps < kMaxSteps) {
    ++steps;
    clk.now_s += 0.005;

    // Periodically drain in-flight spills (and keep some stalled for several steps to stress WaitForSpill too).
    if (steps % 7 == 0) {
      for (int32_t pid : pool.SpillingPageIds()) {
        ctrl.CompleteSpill(pid, true, clk);
      }
    }

    bool any_progress = false;
    for (uint64_t id = 1; id <= kSeqs; ++id) {
      if (completed.contains(id) || !pool.HasSequence(id)) continue;
      auto view = pool.GetSequenceView(id);
      CHECK(view.has_value());
      if (view->token_count >= kTargetTokens) {
        ctrl.CompleteSequence(id, clk);
        completed.insert(id);
        any_progress = true;
        ctrl.CheckInvariants();
        continue;
      }

      const size_t step_tokens = std::min<size_t>(16, kTargetTokens - view->token_count);
      std::vector<int32_t> delta(step_tokens);
      for (size_t j = 0; j < step_tokens; ++j) delta[j] = ++next_tok;
      auto grow = ctrl.AppendTokens(id, delta, clk);
      CHECK(grow.status != GrowStatus::ExceedsPoolCapacity && grow.status != GrowStatus::UnknownSequence);
      if (grow.status == GrowStatus::Ok || grow.status == GrowStatus::Preempted) {
        any_progress = true;
      } else if (grow.status == GrowStatus::WaitForSpill) {
        // Complete one spilling page to unblock the sole surviving active sequence.
        auto sp = pool.SpillingPageIds();
        CHECK(!sp.empty());
        ctrl.CompleteSpill(sp.front(), true, clk);
        any_progress = true;
      }
      ctrl.CheckInvariants();
    }

    if (!any_progress) {
      // Drain spills and admit head if all remaining sequences are queued.
      for (int32_t pid : pool.SpillingPageIds()) ctrl.CompleteSpill(pid, true, clk);
      ctrl.TryAdmitFront(clk);
    }
  }

  for (int32_t pid : pool.SpillingPageIds()) ctrl.CompleteSpill(pid, true, clk);
  CHECK(completed.size() == kSeqs);
  CHECK(pool.Stats().preemptions > 0);
  CHECK(pool.ActiveSequenceCount() == 0);
  CHECK(ctrl.QueueSize() == 0);
  CHECK(pool.Counts().spilling_pages == 0);
  CHECK(pool.Counts().free_pages + pool.Counts().cold_cached_pages == cfg.total_pages);
  ctrl.CheckInvariants();
}

// 8. Self-prefix non-eviction under tight pool and SpillBudget edge-case hardening.
void TestSelfPrefixNonEvictionAndEdgeCases() {
  KvPagePoolConfig cfg;
  cfg.total_pages = 4;
  cfg.spill.daily_write_cap_bytes = 0;
  KvPagePool pool(cfg);
  FifoAdmissionController ctrl(pool);
  PoolClock clk{10.0, 1, 45.0};

  // Seed 3 cold prefix pages [P0, P1, P2].
  auto prefix3 = MakeTokens(100, 3 * kKvPageTokens);
  CHECK(ctrl.Submit({1, kLocalTenant, prefix3, {}, 0}, clk).status == AdmitStatus::Admitted);
  CHECK(ctrl.CompleteSequence(1, clk).empty());
  CHECK(pool.Counts().cold_cached_pages == 3);
  CHECK(pool.Counts().free_pages == 1);

  // Active request 2 takes the 1 remaining free page (free = 0, cold = 3, active = 1).
  auto other1 = MakeTokens(9000, kKvPageTokens);
  CHECK(ctrl.Submit({2, kLocalTenant, other1, {}, 0}, clk).status == AdmitStatus::Admitted);
  CHECK(pool.Counts().free_pages == 0);

  // Request 3 matches all 3 cold pages AND needs 1 new page for its 4th block:
  // evictable cold outside its own prefix is 3 - 3 = 0 < 1, so it MUST queue without evicting its own prefix!
  auto prompt4 = prefix3;
  auto extra = MakeTokens(5000, kKvPageTokens);
  prompt4.insert(prompt4.end(), extra.begin(), extra.end());
  auto r3 = ctrl.Submit({3, kLocalTenant, prompt4, {}, 0}, clk);
  CHECK(r3.status == AdmitStatus::Queued);
  CHECK(pool.Counts().cold_cached_pages == 3);
  ctrl.CheckInvariants();

  // Request 2 completes -> its 1 page becomes cold leaf (outside request 3's prefix) -> Request 3 admits
  // with ALL 3 matched prefix pages intact and evicts only request 2's page!
  auto admitted = ctrl.CompleteSequence(2, clk);
  CHECK(admitted.size() == 1 && admitted[0] == 3);
  CHECK(pool.Stats().prefix_page_hits == 3);
  CHECK(pool.Counts().active_unique_pages == 4);
  ctrl.CheckInvariants();

  // SpillBudget clock jitter (backward timestamp, NaN timestamp) and double-Complete idempotence.
  SpillBudgetConfig sc;
  sc.max_rate_bytes_per_sec = 10ULL << 20;
  sc.burst_bytes = 2 * kNemoPageBudgetBytes;
  SpillBudget budget(sc);
  SpillTicket t1, t2, t3;
  CHECK(budget.TryEnqueue(kNemoPageBudgetBytes, 100.0, 1, 50.0, t1) == SpillDecision::Enqueue);
  CHECK(budget.TryEnqueue(kNemoPageBudgetBytes, 50.0, 1, 50.0, t2) == SpillDecision::Enqueue);
  CHECK(budget.TryEnqueue(kNemoPageBudgetBytes, std::numeric_limits<double>::quiet_NaN(), 1, 50.0, t3) ==
        SpillDecision::DropRateLimited);
  CHECK(budget.Complete(t1, true));
  CHECK(!budget.Complete(t1, true));  // idempotent second call must not underflow
  CHECK(budget.Stats().completed == 1);
  CHECK(budget.PendingPages() == 1);
  CHECK(budget.Complete(t2, true));
  CHECK(budget.PendingPages() == 0);
}

// 9. Explicit regression tests for adversarial review findings H1, H2, H3, H4, M1, M2, and L1-L5.
void TestReviewRegressionsH1ToH4AndM1M2() {
  // H1 regression: 100-page cold cache + 1-page request must evict ONLY 1 cold page directly to Free
  // (spilling_pages == 0, cold_cached_pages == 99), and a second 1-page request admits immediately!
  {
    KvPagePoolConfig cfg;
    cfg.total_pages = 100;
    cfg.spill.daily_write_cap_bytes = 100ULL << 30;
    cfg.spill.max_rate_bytes_per_sec = 1000ULL << 20;
    cfg.spill.burst_bytes = 1000ULL << 20;
    cfg.spill.max_pending_pages = 256;
    cfg.spill.max_pending_bytes = 128ULL << 20;
    KvPagePool pool(cfg);
    FifoAdmissionController ctrl(pool);
    PoolClock clk{1.0, 1, 45.0};

    // Fill all 100 pages as ColdCached (with a GDP checkpoint attached on the leaf for M1 check).
    auto cold_100 = MakeTokens(1000, 100 * kKvPageTokens);
    CHECK(ctrl.Submit({1, kLocalTenant, cold_100, {}, 0}, clk).status == AdmitStatus::Admitted);
    CHECK(pool.AttachGdpCheckpoint(1, 99, 9901));
    CHECK(ctrl.CompleteSequence(1, clk).empty());
    CHECK(pool.Counts().cold_cached_pages == 100);
    CHECK(pool.Counts().free_pages == 0);
    CHECK(pool.Counts().spilling_pages == 0);

    // Submit a 1-page request: must evict ONLY 1 cold leaf directly to Free, zero spills!
    auto req_a = MakeTokens(90000, kKvPageTokens);
    auto ra = ctrl.Submit({2, kLocalTenant, req_a, {}, 0}, clk);
    CHECK(ra.status == AdmitStatus::Admitted);
    CHECK(pool.Counts().spilling_pages == 0);
    CHECK(pool.Counts().cold_cached_pages == 99);
    CHECK(pool.Counts().active_unique_pages == 1);

    // M1 check: GDP checkpoint detached inside AllocateUrgentPages was NOT discarded!
    auto evicted_gdps = pool.DrainEvictedGdpCheckpoints();
    CHECK(evicted_gdps.size() == 1 && evicted_gdps[0].checkpoint_id == 9901);
    CHECK(pool.DrainEvictedGdpCheckpoints().empty());

    // Second 1-page request must also admit immediately (proving cold cache was not wiped into Spilling).
    auto req_b = MakeTokens(95000, kKvPageTokens);
    auto rb = ctrl.Submit({3, kLocalTenant, req_b, {}, 0}, clk);
    CHECK(rb.status == AdmitStatus::Admitted);
    CHECK(pool.Counts().spilling_pages == 0);
    CHECK(pool.Counts().cold_cached_pages == 98);
    CHECK(pool.Counts().active_unique_pages == 2);
    ctrl.CheckInvariants();
  }

  // H2 regression: oscillating/backward day_id (10 -> 9 -> 10 -> 0) must NEVER reset daily wear cap!
  {
    SpillBudgetConfig sc;
    sc.daily_write_cap_bytes = 2 * kNemoPageBudgetBytes;
    sc.max_rate_bytes_per_sec = 1000ULL << 20;
    sc.burst_bytes = 1000ULL << 20;
    sc.max_pending_pages = 16;
    sc.max_pending_bytes = 16ULL << 20;
    SpillBudget b(sc);
    SpillTicket t1, t2, t3;
    CHECK(b.TryEnqueue(kNemoPageBudgetBytes, 1.0, 10, 45.0, t1) == SpillDecision::Enqueue);
    CHECK(b.TryEnqueue(kNemoPageBudgetBytes, 1.1, 10, 45.0, t2) == SpillDecision::Enqueue);
    CHECK(b.Complete(t1, true));
    CHECK(b.Complete(t2, true));
    CHECK(b.DayWrittenBytes() == 2 * kNemoPageBudgetBytes);

    // Oscillate day_id backward (9, 0) and back to 10: every spill must still be refused as DropWriteCap!
    CHECK(b.TryEnqueue(kNemoPageBudgetBytes, 1.2, 9, 45.0, t3) == SpillDecision::DropWriteCap);
    CHECK(b.TryEnqueue(kNemoPageBudgetBytes, 1.3, 10, 45.0, t3) == SpillDecision::DropWriteCap);
    CHECK(b.TryEnqueue(kNemoPageBudgetBytes, 1.4, 0, 45.0, t3) == SpillDecision::DropWriteCap);
    CHECK(b.CurrentDayId() == 10);
    CHECK(b.DayWrittenBytes() == 2 * kNemoPageBudgetBytes);

    // Monotonic advance to day 11 resets daily cap cleanly.
    CHECK(b.TryEnqueue(kNemoPageBudgetBytes, 1.5, 11, 45.0, t3) == SpillDecision::Enqueue);
    CHECK(b.CurrentDayId() == 11);
    CHECK(b.Complete(t3, true));
    CHECK(b.DayWrittenBytes() == kNemoPageBudgetBytes);
  }

  // H3 regression: duplicate copy, fabricated ticket, tampered bytes, and cross-budget ticket.
  {
    SpillBudgetConfig sc;
    sc.daily_write_cap_bytes = 100ULL << 30;
    sc.max_rate_bytes_per_sec = 1000ULL << 20;
    sc.burst_bytes = 1000ULL << 20;
    sc.max_pending_pages = 16;
    sc.max_pending_bytes = 16ULL << 20;
    SpillBudget b1(sc), b2(sc);

    SpillTicket t1;
    CHECK(b1.TryEnqueue(kNemoPageBudgetBytes, 1.0, 1, 45.0, t1) == SpillDecision::Enqueue);
    SpillTicket t1_copy = t1;

    // Cross-budget ticket must be rejected by b2 without corrupting b1 or t1!
    CHECK(!b2.Complete(t1, true));
    CHECK(t1.active);
    CHECK(b1.PendingPages() == 1 && b2.PendingPages() == 0);

    // Fabricated ticket must be rejected without mutating counters.
    SpillTicket forged{999999, t1.budget_id, kNemoPageBudgetBytes, 1, true};
    CHECK(!b1.Complete(forged, true));
    CHECK(b1.PendingPages() == 1 && b1.Stats().completed == 0);

    // Tampering with ticket.bytes before Complete must still use the authoritative enqueued byte count.
    t1.bytes = kNemoPageBudgetBytes * 99;
    CHECK(b1.Complete(t1, true));
    CHECK(b1.PendingPages() == 0);
    CHECK(b1.PendingBytes() == 0);
    CHECK(b1.DayWrittenBytes() == kNemoPageBudgetBytes);
    CHECK(b1.Stats().completed == 1);

    // Completing the copied ticket must be rejected with zero double-counting or underflow!
    CHECK(!b1.Complete(t1_copy, true));
    CHECK(b1.PendingPages() == 0);
    CHECK(b1.DayWrittenBytes() == kNemoPageBudgetBytes);
    CHECK(b1.Stats().completed == 1);
  }

  // H4 regression: ForkSequence must fail while a FIFO head waits, preventing indefinite starvation.
  {
    KvPagePoolConfig cfg;
    cfg.total_pages = 10;
    cfg.spill.daily_write_cap_bytes = 0;
    KvPagePool pool(cfg);
    FifoAdmissionController ctrl(pool);
    PoolClock clk{1.0, 1, 45.0};

    // Active R1 holds 6 pages (4 free remain).
    auto p1 = MakeTokens(100, 6 * kKvPageTokens);
    CHECK(ctrl.Submit({1, kLocalTenant, p1, {}, 0}, clk).status == AdmitStatus::Admitted);

    // Large R2 needs 8 pages -> queues at FIFO head.
    auto p2 = MakeTokens(2000, 8 * kKvPageTokens);
    CHECK(ctrl.Submit({2, kLocalTenant, p2, {}, 0}, clk).status == AdmitStatus::Queued);
    CHECK(ctrl.FrontRequestId() == 2);

    // Forking R1 while R2 waits at the FIFO head MUST be refused!
    CHECK(!ctrl.ForkSequence(1, 3));
    CHECK(!pool.HasSequence(3));
    ctrl.CheckInvariants();

    // Once R1 completes and R2 is admitted (queue empty), forking R2 succeeds again.
    auto adm = ctrl.CompleteSequence(1, clk);
    CHECK(adm.size() == 1 && adm[0] == 2);
    CHECK(ctrl.QueueSize() == 0);
    CHECK(ctrl.ForkSequence(2, 4));
    CHECK(pool.HasSequence(4));
    ctrl.CheckInvariants();
  }

  // M2 & L1/L3 regression: seq_id == 0 rejected; empty/inverted image spans ignored; total_pages > INT32_MAX rejected.
  {
    KvPagePoolConfig cfg;
    cfg.total_pages = 4;
    KvPagePool pool(cfg);
    PoolClock clk{1.0, 1, 45.0};
    auto tok = MakeTokens(1, kKvPageTokens);
    CHECK(!pool.OpenSequence(0, kLocalTenant, tok, {}, clk, 1));
    CHECK(pool.OpenSequence(1, kLocalTenant, tok, {}, clk, 1));
    CHECK(!pool.ForkSequence(1, 0, 2));
    CHECK(!pool.ForkSequence(0, 2, 2));

    // L3: empty (offset == end) and inverted (end < offset) image spans must match text-only digest.
    const std::vector<ImageSpanDesc> bogus = {
        {10, 10, 28, 28, MakeDigest(0xAA)},
        {30, 20, 28, 28, MakeDigest(0xBB)},
    };
    CHECK(ComputeBlockImageDigest(bogus, 0, kKvPageTokens) == BlockDigest{});

    // L1: PagesForTokens wrap-safety on near-SIZE_MAX input and constructor guard on total_pages > INT32_MAX.
    CHECK(KvPagePool::PagesForTokens(std::numeric_limits<size_t>::max()) ==
          (std::numeric_limits<size_t>::max() - 1) / kKvPageTokens + 1);
    bool threw = false;
    try {
      KvPagePoolConfig bad;
      bad.total_pages = static_cast<uint32_t>(std::numeric_limits<int32_t>::max()) + 1u;
      KvPagePool invalid_pool(bad);
      (void)invalid_pool;
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    CHECK(threw);
  }
}

// 10. Randomized adversarial state-machine fuzzer (>= 60,000 steps across 6 seeds).
void TestRandomizedStateMachineFuzzer() {
  constexpr int kSeeds = 6;
  constexpr int kStepsPerSeed = 10000;  // 60,000 total steps!
  uint64_t total_steps_checked = 0;

  const std::array<StateTenant, 4> tenants = {
      kLocalTenant,
      AblatedTenant(kLocalTenant),
      MakeTenant(0x33),
      MakeTenant(0x77),
  };

  // Shared prompt prefixes so prefix hits, partial forks, and multimodal branches occur densely.
  std::vector<std::vector<int32_t>> shared_prefixes;
  for (int i = 0; i < 6; ++i) {
    shared_prefixes.push_back(MakeTokens(i * 5000 + 1, 128));
  }

  for (int seed_idx = 0; seed_idx < kSeeds; ++seed_idx) {
    std::mt19937_64 rng(0xC0FFEE123456ULL + static_cast<uint64_t>(seed_idx) * 9973ULL);

    KvPagePoolConfig cfg;
    cfg.total_pages = 24 + static_cast<uint32_t>(seed_idx * 4);
    cfg.max_active_sequences = (seed_idx % 2 == 0) ? 0 : 8;
    cfg.spill.max_pending_pages = 4;
    cfg.spill.max_pending_bytes = 4 * kNemoPageBudgetBytes;
    cfg.spill.max_rate_bytes_per_sec = (seed_idx == 1) ? 0 : (20ULL * 1000 * 1000);
    cfg.spill.burst_bytes = (seed_idx == 1) ? 0 : (2ULL * 1000 * 1000);
    cfg.spill.daily_write_cap_bytes = (seed_idx == 2) ? (6 * kNemoPageBudgetBytes) : (50ULL << 20);
    cfg.spill.thermal_gate_enabled = true;
    cfg.spill.max_nvme_temp_c = 73.0;

    KvPagePool pool(cfg);
    FifoAdmissionController ctrl(pool);
    PoolClock clk{0.0, 1, 45.0};

    uint64_t next_req_id = 1;
    uint64_t next_ckpt_id = 1;
    std::vector<uint64_t> known_reqs;
    std::unordered_map<uint64_t, size_t> target_lengths;
    int32_t next_tok = 500000;

    auto pick_known = [&]() -> uint64_t {
      return known_reqs[rng() % known_reqs.size()];
    };
    auto erase_known = [&](uint64_t id) {
      auto it = std::find(known_reqs.begin(), known_reqs.end(), id);
      if (it != known_reqs.end()) {
        *it = known_reqs.back();
        known_reqs.pop_back();
      }
      target_lengths.erase(id);
    };

    for (int step = 0; step < kStepsPerSeed; ++step) {
      // Advance clock, occasional day rollover, occasional thermal spike >= 73 C.
      clk.now_s += static_cast<double>(rng() % 25) * 0.002;
      if (step % 1500 == 0 && step > 0) ++clk.day_id;
      clk.nvme_temp_c = (rng() % 10 == 0) ? (73.0 + static_cast<double>(rng() % 8)) : (45.0 + static_cast<double>(rng() % 25));

      const uint32_t op = static_cast<uint32_t>(rng() % 100);
      if (op < 26 && known_reqs.size() < 24) {
        // Arrival with shared or random prefix + optional multimodal image span.
        SequenceRequest req;
        req.request_id = next_req_id++;
        req.tenant = tenants[rng() % tenants.size()];
        const size_t max_prompt_tokens = static_cast<size_t>(std::min<uint32_t>(cfg.total_pages / 2, 10)) * kKvPageTokens;
        const size_t len = 1 + (rng() % std::max<size_t>(1, max_prompt_tokens));
        if (rng() % 10 < 7) {
          const auto& pref = shared_prefixes[rng() % shared_prefixes.size()];
          const size_t copy_n = std::min(len, pref.size());
          req.prompt_tokens.assign(pref.begin(), pref.begin() + static_cast<std::ptrdiff_t>(copy_n));
          while (req.prompt_tokens.size() < len) {
            req.prompt_tokens.push_back(static_cast<int32_t>(10000 + (rng() % 32)));
          }
        } else {
          req.prompt_tokens = MakeTokens(static_cast<int32_t>(rng() % 100000), len);
        }
        if (rng() % 4 == 0 && len >= 32) {
          const int32_t off = static_cast<int32_t>(rng() % (len - 16));
          const int32_t end = off + 16;
          req.images.push_back({off, end, 112, 112, MakeDigest(static_cast<uint8_t>(rng() % 4))});
        }
        const size_t max_cap_tokens = static_cast<size_t>(cfg.total_pages) * kKvPageTokens;
        const size_t goal = std::min(max_cap_tokens, len + 1 + (rng() % 192));
        auto res = ctrl.Submit(std::move(req), clk);
        if (res.status == AdmitStatus::Admitted || res.status == AdmitStatus::Queued) {
          known_reqs.push_back(next_req_id - 1);
          target_lengths[next_req_id - 1] = goal;
        }
      } else if (op < 34 && !known_reqs.empty() && known_reqs.size() < 24) {
        // Zero-copy fork of an active sequence (including partial-page forks).
        const uint64_t src = pick_known();
        if (pool.HasSequence(src)) {
          const uint64_t dst = next_req_id++;
          if (ctrl.ForkSequence(src, dst)) {
            known_reqs.push_back(dst);
            target_lengths[dst] = target_lengths[src];
          }
        }
      } else if (op < 66 && !known_reqs.empty()) {
        // Decode / partial-page growth step (1..80 tokens).
        const uint64_t id = pick_known();
        if (pool.HasSequence(id)) {
          auto view = pool.GetSequenceView(id);
          const size_t goal = target_lengths[id];
          if (view->token_count >= goal) {
            ctrl.CompleteSequence(id, clk);
            erase_known(id);
          } else {
            const size_t delta_n = std::min<size_t>(1 + (rng() % 80), goal - view->token_count);
            std::vector<int32_t> delta(delta_n);
            for (size_t j = 0; j < delta_n; ++j) delta[j] = ++next_tok;
            auto gr = ctrl.AppendTokens(id, delta, clk);
            CHECK(gr.status != GrowStatus::UnknownSequence);
            if (gr.status == GrowStatus::ExceedsPoolCapacity) {
              ctrl.CancelSequence(id, clk);
              erase_known(id);
            }
          }
        }
      } else if (op < 74 && !known_reqs.empty()) {
        // Attach GDP checkpoint on a random full page of an active sequence.
        const uint64_t id = pick_known();
        if (pool.HasSequence(id)) {
          auto view = pool.GetSequenceView(id);
          const size_t full = view->token_count / kKvPageTokens;
          if (full > 0) {
            CHECK(pool.AttachGdpCheckpoint(id, rng() % full, next_ckpt_id++));
          }
        }
      } else if (op < 82) {
        // Complete or fail an async SSD spill.
        auto sp = pool.SpillingPageIds();
        if (!sp.empty()) {
          const int32_t pid = sp[rng() % sp.size()];
          ctrl.CompleteSpill(pid, (rng() % 5) != 0, clk);
        }
      } else if (op < 88) {
        // Explicit background cold-leaf eviction.
        pool.EvictOneColdLeaf(clk, true);
      } else if (op < 95 && !known_reqs.empty()) {
        // Cancel a random active or queued sequence.
        const uint64_t id = pick_known();
        ctrl.CancelSequence(id, clk, (rng() % 2) == 0);
        erase_known(id);
      } else {
        // Retry FIFO head admission.
        ctrl.TryAdmitFront(clk);
      }

      ctrl.CheckInvariants();
      ++total_steps_checked;
    }

    // Liveness drain: stop arrivals, finish all remaining spills, and drive every remaining sequence to completion.
    for (int32_t pid : pool.SpillingPageIds()) ctrl.CompleteSpill(pid, true, clk);
    ctrl.TryAdmitFront(clk);
    int drain_guard = 0;
    while (!known_reqs.empty() && drain_guard < 50000) {
      ++drain_guard;
      for (int32_t pid : pool.SpillingPageIds()) ctrl.CompleteSpill(pid, true, clk);
      ctrl.TryAdmitFront(clk);
      bool progressed = false;
      for (size_t i = 0; i < known_reqs.size();) {
        const uint64_t id = known_reqs[i];
        if (!pool.HasSequence(id)) {
          ++i;
          continue;
        }
        auto view = pool.GetSequenceView(id);
        const size_t goal = target_lengths[id];
        if (view->token_count >= goal) {
          ctrl.CompleteSequence(id, clk);
          erase_known(id);
          progressed = true;
          ctrl.CheckInvariants();
          continue;
        }
        const size_t delta_n = std::min<size_t>(32, goal - view->token_count);
        std::vector<int32_t> delta(delta_n, ++next_tok);
        auto gr = ctrl.AppendTokens(id, delta, clk);
        if (gr.status == GrowStatus::ExceedsPoolCapacity) {
          ctrl.CancelSequence(id, clk);
          erase_known(id);
          progressed = true;
        } else if (gr.status == GrowStatus::Ok || gr.status == GrowStatus::Preempted) {
          progressed = true;
        }
        ctrl.CheckInvariants();
        ++i;
      }
      CHECK(progressed);
    }

    for (int32_t pid : pool.SpillingPageIds()) ctrl.CompleteSpill(pid, true, clk);
    CHECK(known_reqs.empty());
    CHECK(pool.ActiveSequenceCount() == 0);
    CHECK(ctrl.QueueSize() == 0);
    CHECK(pool.Counts().spilling_pages == 0);
    CHECK(pool.Counts().free_pages + pool.Counts().cold_cached_pages == cfg.total_pages);
    ctrl.CheckInvariants();
  }

  CHECK(total_steps_checked == static_cast<uint64_t>(kSeeds * kStepsPerSeed));
  std::printf("PASS kv_page_pool_fuzzer seeds=%d steps=%llu\n", kSeeds,
              static_cast<unsigned long long>(total_steps_checked));
}

// 11. Phase 2B polish: CoW + same-call deduplication clears res.cow_copy, and ReloadColdPage preserves invariants.
void TestCowSameCallDedupClearsCowCopyAndReload() {
  KvPagePoolConfig cfg;
  cfg.total_pages = 8;
  cfg.spill.daily_write_cap_bytes = 0;
  KvPagePool pool(cfg);
  PoolClock clk{1.0, 1, 45.0};

  // Pre-seed a canonical full 64-token page (tokens 100..163) in ColdCached.
  const auto full_block = MakeTokens(100, 64);
  CHECK(pool.OpenSequence(1, kLocalTenant, full_block, {}, clk, 1));
  const int32_t canonical_pid = pool.GetPageTableView(1).page_ids[0];
  CHECK(pool.ReleaseSequence(1, true));
  CHECK(pool.GetPageState(canonical_pid) == PageState::ColdCached);

  // Open seq 2 with the first 32 tokens (partial page), then fork into seq 3 so active_ref == 2.
  const std::vector<int32_t> half(full_block.begin(), full_block.begin() + 32);
  const std::vector<int32_t> rest(full_block.begin() + 32, full_block.end());
  CHECK(pool.OpenSequence(2, kLocalTenant, half, {}, clk, 2));
  CHECK(pool.ForkSequence(2, 3, 3));
  const int32_t shared_partial_pid = pool.GetPageTableView(2).page_ids[0];
  CHECK(pool.GetPageActiveRef(shared_partial_pid) == 2);

  // Seq 3 appends the exact remaining 32 tokens in ONE AppendTokens call:
  // CoW allocates a temporary page, then CanonicalizeCompletedTail deduplicates it against canonical_pid
  // and frees the temporary page, so res.cow_copy MUST be cleared (nullopt)!
  const auto grow = pool.AppendTokens(3, rest, clk);
  CHECK(grow.status == GrowStatus::Ok);
  CHECK(grow.cow_copies == 1);
  CHECK(!grow.cow_copy.has_value());
  CHECK(pool.GetPageTableView(3).page_ids[0] == canonical_pid);
  CHECK(pool.GetPageState(canonical_pid) == PageState::Active);
  CHECK(pool.GetPageActiveRef(canonical_pid) == 1);
  CHECK(pool.GetPageActiveRef(shared_partial_pid) == 1);
  pool.CheckInvariants();

  // Evict everything and test ReloadColdPage for a 2-page chain.
  CHECK(pool.ReleaseSequence(2, false));
  CHECK(pool.ReleaseSequence(3, false));
  CHECK(pool.Counts().free_pages == 8);
  const auto two_blocks = MakeTokens(500, 128);
  int32_t p0 = kInvalidPageId, p1 = kInvalidPageId;
  bool already = true;
  CHECK(pool.ReloadColdPage(kLocalTenant, std::span<const int32_t>(two_blocks).first(64), {}, clk, p0, &already));
  CHECK(p0 >= 0 && !already);
  CHECK(pool.ReloadColdPage(kLocalTenant, two_blocks, {}, clk, p1, &already));
  CHECK(p1 >= 0 && p1 != p0 && !already);
  pool.CheckInvariants();

  AdmitResult res;
  CHECK(pool.OpenSequence(4, kLocalTenant, two_blocks, {}, clk, 4, &res));
  CHECK(res.matched_prefix_pages == 2 && res.allocated_new_pages == 0);
  CHECK(pool.GetPageTableView(4).page_ids[0] == p0);
  CHECK(pool.GetPageTableView(4).page_ids[1] == p1);
  CHECK(pool.ReleaseSequence(4, true));
  pool.CheckInvariants();
}

void TestIncrementalColdReload() {
  KvPagePoolConfig cfg;
  cfg.total_pages = 3;
  KvPagePool pool(cfg);
  const PoolClock clk{1.0, 1, 45.0};
  const auto ids = MakeTokens(100, 4 * kKvPageTokens);
  const std::span<const int32_t> tokens(ids);
  const std::vector<ImageSpanDesc> images = {{80, 96, 280, 280, MakeDigest(7)}};
  auto block = [&](size_t i) { return tokens.subspan(i * kKvPageTokens, kKvPageTokens); };
  auto key = [&](size_t i, const BlockDigest& parent) {
    const auto img = ComputeBlockImageDigest(images, i * kKvPageTokens, kKvPageTokens);
    return PageKey{kLocalTenant, ComputePrefixBlockHash(kLocalTenant, parent, block(i), img), img};
  };

  // Resume from a resident prefix, evicting an unrelated leaf to fit the third page.
  int32_t pid;
  CHECK(pool.ReloadColdPage(kLocalTenant, block(0), images, clk, pid));
  const auto plan = pool.PlanPrefix(kLocalTenant, tokens, images);
  CHECK(plan.matched_nodes.size() == 1);
  uint32_t parent = plan.matched_nodes.back();
  const auto second = key(1, plan.matched_hashes.back());
  const auto third = key(2, second.prefix_block_hash);
  uint32_t retry = parent;
  bool already = true;
  CHECK(!pool.ReloadColdPageAfter(parent, second, block(2), clk, pid));
  CHECK(parent == retry && pid == kInvalidPageId);
  CHECK(pool.ReloadColdPageAfter(parent, second, block(1), clk, pid, &already) && !already);
  const int32_t second_pid = pid;
  CHECK(pool.ReloadColdPageAfter(retry, second, block(1), clk, pid, &already) && already);
  CHECK(retry == parent && pid == second_pid);
  CHECK(pool.ReloadColdPage(MakeTenant(1), block(0), {}, clk, pid));
  CHECK(pool.ReloadColdPageAfter(parent, third, block(2), clk, pid));
  CHECK(pool.PlanPrefix(kLocalTenant, tokens, images).matched_nodes.size() == 3);
  CHECK(pool.PlanPrefix(kLocalTenant, tokens).matched_nodes.size() == 1);

  // The parent is now the only cold leaf. Failed allocation must leave it evictable.
  const auto fourth = key(3, third.prefix_block_hash);
  const uint32_t saved = parent;
  CHECK(!pool.ReloadColdPageAfter(parent, fourth, block(3), clk, pid));
  CHECK(parent == saved && pool.ColdLeafCount() == 1);
  pool.CheckInvariants();

  // Recycle the parent's node slot for different tokens under the same tenant.
  CHECK(pool.EvictOneColdLeaf(clk, false).evicted);
  CHECK(pool.ReloadColdPage(kLocalTenant, block(3), {}, clk, pid));
  CHECK(pool.PlanPrefix(kLocalTenant, block(3)).matched_nodes == std::vector<uint32_t>{saved});
  CHECK(!pool.ReloadColdPageAfter(parent, fourth, block(3), clk, pid));
  CHECK(pool.Counts().cold_cached_pages == 3);
  pool.CheckInvariants();
}

// ============================================================================
// Suite 12: Deferred canonicalization invariants (M1/M5) and auxiliary GDP budget (H2).
// ============================================================================
void TestDeferredCanonicalizationAndAuxiliarySpillBudget() {
  KvPagePoolConfig cfg;
  cfg.total_pages = 16;
  cfg.max_active_sequences = 4;
  cfg.spill.daily_write_cap_bytes = 64ULL << 20;  // 64 MiB cap
  cfg.spill.thermal_gate_enabled = true;
  cfg.spill.max_nvme_temp_c = 73;
  cfg.spill.max_rate_bytes_per_sec = 256ULL << 20;
  cfg.spill.burst_bytes = 256ULL << 20;
  cfg.spill.max_pending_bytes = 64ULL << 20;
  KvPagePool pool(cfg);
  PoolClock clk{1.0, 20261218, 45.0};

  // Seed canonical block 0 in the prefix tree via seq 1.
  const auto blk0 = MakeTokens(1000, 64);
  const auto blk1 = MakeTokens(2000, 64);
  std::vector<int32_t> two_blks = blk0;
  two_blks.insert(two_blks.end(), blk1.begin(), blk1.end());
  CHECK(pool.OpenSequence(1, kLocalTenant, two_blks, {}, clk, 1));
  const int32_t canon0 = pool.GetPageTableView(1).page_ids[0];
  const int32_t canon1 = pool.GetPageTableView(1).page_ids[1];
  CHECK(pool.ReleaseSequence(1, true));
  pool.CheckInvariants();

  // M1: Open seq 2 with canonicalize_unmatched=false and max_prefix_match_tokens=0 ->
  // all blocks stay private (tree_node == kInvalidTreeNode, active_ref == 1) and CheckInvariants() passes!
  CHECK(pool.OpenSequence(2, kLocalTenant, blk0, {}, clk, 2, nullptr, /*max_prefix_match_tokens=*/0,
                          /*canonicalize_unmatched=*/false));
  const int32_t priv0 = pool.GetPageTableView(2).page_ids[0];
  CHECK(priv0 != canon0);
  CHECK(pool.GetPageActiveRef(priv0) == 1);
  CHECK(pool.GetPageActiveRef(canon0) == 0);
  pool.CheckInvariants();

  // M1 + M5: Append 64 tokens deferred, then append 64 tokens with canonicalize_completed=true ->
  // all deferred prior blocks canonicalize in parent->child order and dedup accurately!
  const auto gr_def = pool.AppendTokens(2, blk1, clk, /*canonicalize_completed=*/false);
  CHECK(gr_def.status == GrowStatus::Ok && gr_def.deduplicated_pages == 0);
  pool.CheckInvariants();

  const auto blk2 = MakeTokens(3000, 64);
  const auto gr_mix = pool.AppendTokens(2, blk2, clk, /*canonicalize_completed=*/true);
  CHECK(gr_mix.status == GrowStatus::Ok);
  CHECK(gr_mix.deduplicated_pages == 2);
  CHECK(pool.GetPageTableView(2).page_ids[0] == canon0);
  CHECK(pool.GetPageTableView(2).page_ids[1] == canon1);
  CHECK(pool.GetPageState(priv0) == PageState::Free);
  pool.CheckInvariants();
  CHECK(pool.ReleaseSequence(2, true));
  pool.CheckInvariants();

  // H2: Auxiliary GDP write charging + daily ledger restore without mutating PendingPages().
  pool.RestoreDailyWrittenBytes(20261218, 40ULL << 20);  // 40 MiB already written today (24 MiB left).
  SpillTicket t_over{};
  CHECK(pool.TryReserveAuxiliarySpill(kNemoGdpCheckpointBytes, clk, t_over) == SpillDecision::DropWriteCap);
  CHECK(!t_over.active);
  CHECK(pool.GetSpillBudget().PendingPages() == 0);

  // Next day resets cap -> 31.67 MB GDP write is admitted, PendingPages stays 0, PendingBytes tracks it!
  PoolClock next_day{2.0, 20261219, 45.0};
  SpillTicket t_ok{};
  CHECK(pool.TryReserveAuxiliarySpill(kNemoGdpCheckpointBytes, next_day, t_ok) == SpillDecision::Enqueue);
  CHECK(t_ok.active);
  CHECK(pool.GetSpillBudget().PendingPages() == 0);
  CHECK(pool.GetSpillBudget().PendingBytes() == kNemoGdpCheckpointBytes);
  // Thermal gate still blocks auxiliary writes at >= 73 C.
  PoolClock hot{2.5, 20261219, 73.5};
  SpillTicket t_hot{};
  CHECK(pool.TryReserveAuxiliarySpill(1ULL << 20, hot, t_hot) == SpillDecision::DropThermal);
  CHECK(pool.CompleteAuxiliarySpill(t_ok, true));
  CHECK(pool.GetSpillBudget().DayWrittenBytes() == kNemoGdpCheckpointBytes);
  CHECK(pool.GetSpillBudget().PendingBytes() == 0);
  pool.CheckInvariants();
}

// 13. Phase 2C: Dynamic segment expand, shrink, active-page relocation, spill-while-retiring, and telemetry counts.
void TestColdTailShrinkPolicy() {
  KvPagePoolConfig cfg;
  cfg.pages_per_segment = 2;
  cfg.min_segments = cfg.initial_segments = 2;
  cfg.max_segments = 3;
  KvPagePool pool(cfg);
  PoolClock clk{3600.0, 1, 45.0};
  CHECK(pool.ExpandSegment());
  const auto pin = MakeTokens(1, 4 * kKvPageTokens);
  const auto prefix = MakeTokens(800, 2 * kKvPageTokens);
  CHECK(pool.OpenSequence(1, kLocalTenant, pin, {}, clk, 1));
  CHECK(pool.OpenSequence(2, kLocalTenant, std::span(prefix).first(kKvPageTokens), {}, clk, 2));
  CHECK(pool.ReleaseSequence(1, false));
  // The second block lands outside the tail. Retiring its parent also evicts this child.
  CHECK(pool.AppendTokens(2, std::span(prefix).last(kKvPageTokens), clk).status == GrowStatus::Ok);
  CHECK(pool.ReleaseSequence(2, true));
  CHECK(pool.TailSegmentColdPages() == 1);
  // The cold page moves to a free page of an earlier segment, so the prefix stays whole.
  const auto shrink = pool.BeginShrinkTailSegment(clk, false, ShrinkReason::Idle);
  CHECK(shrink.started && shrink.cold_pages_evicted == 0 && shrink.relocations.size() == 1);
  CHECK(pool.PlanPrefix(kLocalTenant, prefix).matched_nodes.size() == 2);
  CHECK(pool.FinalizeShrinkTailSegment(shrink.segment_id));
  pool.CheckInvariants();
  CHECK(!pool.CanShrinkTailSegment());

  // With 4 full pages, pressure evicts only the pages that have no room: the oldest prefix gives up its end.
  CHECK(pool.ExpandSegment());
  const auto late = MakeTokens(1600, 3 * kKvPageTokens);
  CHECK(pool.OpenSequence(4, kLocalTenant, late, {}, clk, 4));
  CHECK(pool.ReleaseSequence(4, true));
  CHECK(pool.Counts().cold_cached_pages == 5 && pool.TailSegmentColdPages() == 1);
  CHECK(!pool.CanIdleShrinkTailSegment());
  const auto tight = pool.BeginShrinkTailSegment(clk, false, ShrinkReason::Pressure);
  CHECK(tight.started && tight.cold_pages_evicted == 1 && tight.relocations.size() == 1);
  CHECK(pool.Stats().pressure_shrink_evicted_pages == 1);
  CHECK(pool.Stats().idle_shrink_evicted_pages == 0);
  CHECK(pool.PlanPrefix(kLocalTenant, prefix).matched_nodes.size() == 1);
  CHECK(pool.PlanPrefix(kLocalTenant, late).matched_nodes.size() == 3);
  CHECK(pool.FinalizeShrinkTailSegment(tight.segment_id));
  pool.CheckInvariants();
  CHECK(pool.EvictOneColdLeaf(clk, false).evicted && pool.EvictOneColdLeaf(clk, false).evicted);
  CHECK(pool.EvictOneColdLeaf(clk, false).evicted && pool.EvictOneColdLeaf(clk, false).evicted);
  CHECK(pool.Counts().cold_cached_pages == 0);

  // An empty tail does not justify retirement if earlier segments exceed the occupancy cap.
  CHECK(pool.OpenSequence(3, kLocalTenant, pin, {}, clk, 3));
  CHECK(pool.ReleaseSequence(3, true));
  CHECK(pool.ExpandSegment());
  CHECK(pool.TailSegmentColdPages() == 0);
  CHECK(!pool.WithinIdleShrinkCap());
  CHECK(!pool.BeginShrinkTailSegment(clk, false, ShrinkReason::Idle).started);
  CHECK(pool.PlanPrefix(kLocalTenant, pin).matched_nodes.size() == 4);
  pool.CheckInvariants();
}

// #297: idle contraction can evict a cold page only after no request used it for cold_max_idle_seconds.
void TestColdMaxIdle() {
  const auto old_prefix = MakeTokens(1, 2 * kKvPageTokens), used_prefix = MakeTokens(800, 2 * kKvPageTokens);
  for (const double limit : {0.0, 600.0}) {
    KvPagePoolConfig cfg;
    cfg.pages_per_segment = 2;
    cfg.min_segments = 1;
    cfg.initial_segments = cfg.max_segments = 5;
    cfg.cold_max_idle_seconds = limit;
    KvPagePool pool(cfg);
    const auto at = [](double s) { return PoolClock{s, 1, 45.0}; };
    CHECK(pool.OpenSequence(1, kLocalTenant, used_prefix, {}, at(0), 1));
    CHECK(pool.OpenSequence(2, kLocalTenant, old_prefix, {}, at(0), 2));
    pool.ExpireColdPages(0);
    CHECK(pool.ReleaseSequence(1, true) && pool.ReleaseSequence(2, true));
    pool.ExpireColdPages(100);  // The age starts here.
    pool.ExpireColdPages(699);
    CHECK(pool.ExpiredColdPages() == 0);
    // A new use restarts the age of its pages. The limit is inclusive.
    CHECK(pool.OpenSequence(3, kLocalTenant, used_prefix, {}, at(699), 3));
    CHECK(pool.ReleaseSequence(3, true));
    pool.ExpireColdPages(700);
    pool.CheckInvariants();
    CHECK(pool.ExpiredColdPages() == (limit > 0.0 ? 2u : 0u));
    // Expired pages stay cached, and a hit makes them current again.
    CHECK(pool.PlanPrefix(kLocalTenant, old_prefix).matched_nodes.size() == 2);
    CHECK(pool.OpenSequence(4, kLocalTenant, old_prefix, {}, at(701), 4));
    CHECK(pool.ExpiredColdPages() == 0);
    CHECK(pool.ReleaseSequence(4, true));
    pool.ExpireColdPages(702);
    pool.ExpireColdPages(1300);  // used_prefix is 600 s old, old_prefix 598 s.
    CHECK(pool.ExpiredColdPages() == (limit > 0.0 ? 2u : 0u));

    // The empty tail segments go first. Then the tail holds old_prefix, which is not expired yet.
    const auto shrink = [&](double s) {
      const auto r = pool.BeginShrinkTailSegment(at(s), false, ShrinkReason::Idle);
      CHECK(!r.started || pool.FinalizeShrinkTailSegment(r.segment_id));
      return r.started;
    };
    while (shrink(1300)) {}
    CHECK(pool.Stats().cold_evictions == 0);
    CHECK(pool.AllocatedSegments() >= 2);
    pool.ExpireColdPages(1302);
    while (shrink(1302)) {}
    pool.CheckInvariants();
    CHECK(pool.AllocatedSegments() == (limit > 0.0 ? 1u : 4u));
    // The pages in the remaining segment stay cached.
    CHECK(pool.Stats().idle_shrink_evicted_pages == (limit > 0.0 ? 2u : 0u));
    CHECK(pool.Counts().cold_cached_pages == (limit > 0.0 ? 2u : 4u));
    CHECK(pool.PlanPrefix(kLocalTenant, used_prefix).matched_nodes.size() == 2);
  }
}

// #297: a reload from disk uses the whole prefix, also when no request opens after it. An expired ancestor must not
// take the new page with it. With no free page, the reload also pins and releases the parent.
void TestColdMaxIdleReload() {
  const auto prefix = MakeTokens(1, 3 * kKvPageTokens);
  const std::span<const int32_t> tokens(prefix);
  for (const bool full : {false, true}) {
    KvPagePoolConfig cfg;
    cfg.pages_per_segment = 2;
    cfg.min_segments = 1;
    cfg.initial_segments = cfg.max_segments = 2;
    cfg.cold_max_idle_seconds = 600.0;
    KvPagePool pool(cfg);
    const auto at = [](double s) { return PoolClock{s, 1, 45.0}; };
    CHECK(pool.OpenSequence(1, kLocalTenant, tokens.first(2 * kKvPageTokens), {}, at(0), 1));
    if (full) CHECK(pool.OpenSequence(2, kLocalTenant, MakeTokens(800, 2 * kKvPageTokens), {}, at(0), 2));
    CHECK(pool.ReleaseSequence(1, true));
    if (full) CHECK(pool.ReleaseSequence(2, true));
    pool.ExpireColdPages(1);
    pool.ExpireColdPages(601);
    CHECK(pool.ExpiredColdPages() == (full ? 4u : 2u));
    int32_t pid = kInvalidPageId;
    CHECK(pool.ReloadColdPage(kLocalTenant, tokens, {}, at(601), pid));
    pool.CheckInvariants();
    pool.ExpireColdPages(603);
    CHECK(pool.ExpiredColdPages() == (full ? 1u : 0u));
    CHECK(pool.PlanPrefix(kLocalTenant, tokens).matched_nodes.size() == 3);
    pool.ExpireColdPages(1203);
    pool.CheckInvariants();
    CHECK(pool.ExpiredColdPages() == pool.Counts().cold_cached_pages);
  }
}

// The expiry scans use the counts of the segments to skip pages. A scan must still reach each cold page, wherever the
// opens, releases, evictions and segment moves put it.
void TestExpiryScansReachEachColdPage() {
  std::mt19937_64 rng(20261230);
  KvPagePoolConfig cfg;
  cfg.pages_per_segment = 4;
  cfg.min_segments = 1;
  cfg.initial_segments = 6;
  cfg.max_segments = 8;
  cfg.max_active_sequences = 8;
  cfg.cold_max_idle_seconds = 0.5;
  KvPagePool pool(cfg);
  std::vector<uint64_t> open;
  uint64_t next_id = 1;
  double now = 0;
  uint64_t aged = 0, stranded = 0, partial = 0;
  for (int step = 0; step < 4000; ++step) {
    now += 0.01;
    const PoolClock clk{now, 1, 45.0};
    const uint64_t op = rng() % 100;
    if (op < 45 && open.size() < 6) {
      const auto tokens = MakeTokens(int32_t(rng() % 6) * 1000 + 1, 1 + size_t(rng() % (4 * kKvPageTokens)));
      if (pool.OpenSequence(next_id, kLocalTenant, tokens, {}, clk, next_id)) open.push_back(next_id);
      ++next_id;
    } else if (op < 80 && !open.empty()) {
      const size_t at = size_t(rng() % open.size());
      CHECK(pool.ReleaseSequence(open[at], true));
      open.erase(open.begin() + std::ptrdiff_t(at));
    } else if (op < 85 && pool.ColdLeafCount() > 0) {
      pool.EvictOneColdLeaf(clk, false);
    } else if (op < 90 && pool.CanExpandSegment()) {
      pool.ExpandSegment();
    } else if (op < 95) {
      const auto shrink = pool.BeginShrinkTailSegment(clk, false, ShrinkReason::Manual);
      if (shrink.started) CHECK(pool.FinalizeShrinkTailSegment(shrink.segment_id));
    }
    if (step % 3) continue;
    const uint32_t cold = pool.Counts().cold_cached_pages, before = pool.ExpiredColdPages();
    partial += before > 0 && before < cold;
    if (rng() % 2) {
      now += 1.5;
      pool.ExpireColdPages(now);  // The age of each cold page starts here or before.
      now += 1.5;
      pool.ExpireColdPages(now);
      aged += cold - before;
    } else {
      now += 1.5;
      CHECK(pool.ExpireStrandedPages(now, {}, [](uint64_t) { return false; }) == cold - before);
      stranded += cold - before;
    }
    CHECK(pool.ExpiredColdPages() == cold);
    pool.CheckInvariants();
  }
  CHECK(aged > 500 && stranded > 500 && partial > 100);
}

void TestSharedTailRemapsEachBinding() {
  KvPagePoolConfig cfg;
  cfg.pages_per_segment = 8;
  cfg.initial_segments = cfg.max_segments = 2;
  KvPagePool pool(cfg);
  const auto ids = MakeTokens(2000, 7 * kKvPageTokens + 9);
  CHECK(pool.OpenSequence(1, kLocalTenant, MakeTokens(100, 8 * kKvPageTokens), {}, {}, 1));
  CHECK(pool.OpenSequence(2, kLocalTenant, ids, {}, {}, 2));
  CHECK(pool.ForkSequence(2, 3, 3));
  CHECK(pool.ReleaseSequence(1, false));
  const auto before = pool.GetPageTableView(3).mapping_generation;
  const auto result = pool.BeginShrinkTailSegment({}, false);
  CHECK(result.ready_to_finalize && result.relocations.size() == 8);
  CHECK(result.remapped_seq_ids == std::vector<uint64_t>({2, 3}));
  const auto a = pool.GetPageTableView(2), b = pool.GetPageTableView(3);
  CHECK(std::min(a.mapping_generation, b.mapping_generation) == before + 15);
  CHECK(std::max(a.mapping_generation, b.mapping_generation) == before + 16);
  for (int i = 0; i < 8; ++i) {
    CHECK(a.page_ids[i] == b.page_ids[i] && a.page_ids[i] < 8);
    CHECK(result.relocations[i].src_page_id == 8 + i);
  }
  CHECK(pool.FinalizeShrinkTailSegment(1));
  pool.CheckInvariants();
}

void TestDynamicSegmentExpandShrinkAndRelocation() {
  static_assert(kKvDefaultPagesPerSegment == 1024);
  static_assert(kKvMaxSegments == 256);
  static_assert(kNemoSegmentPayloadBytes == 421789696ULL);

  // Start lean with 2 segments of 4 pages each (8 pages), max 5 segments (20 pages).
  KvPagePoolConfig cfg;
  cfg.pages_per_segment = 4;
  cfg.min_segments = 2;
  cfg.initial_segments = 2;
  cfg.max_segments = 5;
  cfg.spill.max_pending_pages = 8;
  cfg.spill.max_pending_bytes = 8 * kNemoPageBudgetBytes;
  cfg.spill.max_rate_bytes_per_sec = 100ULL << 20;
  cfg.spill.burst_bytes = 100ULL << 20;
  cfg.spill.daily_write_cap_bytes = 100ULL << 20;
  cfg.spill.thermal_gate_enabled = true;
  cfg.spill.max_nvme_temp_c = 73;
  KvPagePool pool(cfg);
  PoolClock clk{1.0, 20261218, 45.0};

  CHECK(pool.TotalPages() == 8);
  CHECK(pool.AllocatedSegments() == 2);
  CHECK(pool.MinSegments() == 2);
  CHECK(pool.MaxSegments() == 5);
  CHECK(pool.CanExpandSegment());
  CHECK(!pool.CanShrinkTailSegment());  // already at min_segments
  pool.CheckInvariants();

  // Fill segment 0 and 1 with seq 1 (6 pages) and seq 2 (2 pages).
  auto p1 = MakeTokens(100, 6 * kKvPageTokens);
  auto p2 = MakeTokens(2000, 2 * kKvPageTokens);
  CHECK(pool.OpenSequence(1, kLocalTenant, p1, {}, clk, 1));
  CHECK(pool.OpenSequence(2, kLocalTenant, p2, {}, clk, 2));
  CHECK(pool.Counts().free_pages == 0);
  CHECK(pool.Counts().active_unique_pages == 8);

  // Expand to segment 2 (total 12 pages) and grow seq 2 by 4 pages into segment 2!
  auto s2 = pool.ExpandSegment();
  CHECK(s2.has_value() && *s2 == 2);
  CHECK(pool.TotalPages() == 12);
  CHECK(pool.AllocatedSegments() == 3);
  CHECK(pool.Stats().segment_expands == 1);
  auto extra2 = MakeTokens(4000, 4 * kKvPageTokens);
  auto gr = pool.AppendTokens(2, extra2, clk);
  CHECK(gr.status == GrowStatus::Ok);
  CHECK(pool.Counts().active_unique_pages == 12);
  // Cannot shrink while all 12 pages are active (need <= 8 active to drop 1 segment).
  CHECK(!pool.CanShrinkTailSegment());
  pool.CheckInvariants();

  // Release seq 1 (6 pages in segments 0..1 become ColdCached). Now active_unique == 6 <= 8,
  // while seq 2 holds active pages inside segment 2!
  CHECK(pool.ReleaseSequence(1, /*keep_in_cache=*/true));
  CHECK(pool.Counts().cold_cached_pages == 6);
  CHECK(pool.Counts().active_unique_pages == 6);
  CHECK(pool.CanShrinkTailSegment());

  // Record seq 2's pages in segment 2 BEFORE shrink so we verify every one relocates out of seg 2.
  std::vector<int32_t> before_ids;
  {
    auto view = pool.GetPageTableView(2);
    before_ids.assign(view.page_ids, view.page_ids + view.num_pages);
  }
  int in_seg2 = 0;
  for (int32_t pid : before_ids) {
    if (pid >= 8) ++in_seg2;
  }
  CHECK(in_seg2 == 4);

  // Step 1 of shrink: retire segment 2 -> evicts cold pages as needed and relocates all 4 active pages!
  auto shrink = pool.BeginShrinkTailSegment(clk, /*allow_spill_cold=*/false);
  CHECK(shrink.started);
  CHECK(shrink.segment_id == 2);
  CHECK(shrink.relocations.size() == 4);
  CHECK(shrink.remapped_seq_ids.size() == 1 && shrink.remapped_seq_ids[0] == 2);
  CHECK(shrink.ready_to_finalize);
  // Every relocated destination must lie strictly in [0, 8), and seq 2's page table must have zero pages >= 8!
  for (const auto& rel : shrink.relocations) {
    CHECK(rel.src_page_id >= 8 && rel.src_page_id < 12);
    CHECK(rel.dst_page_id >= 0 && rel.dst_page_id < 8);
    CHECK(rel.rows == kKvPageTokens);
  }
  {
    auto view = pool.GetPageTableView(2);
    CHECK(view.num_pages == 6);
    for (int i = 0; i < view.num_pages; ++i) {
      CHECK(view.page_ids[i] >= 0 && view.page_ids[i] < 8);
    }
  }
  // Pool invariants MUST hold even mid-retire before FinalizeShrinkTailSegment!
  pool.CheckInvariants();

  // Finalize shrink after simulated GPU copy + sync -> segment 2 is freed and total_pages drops back to 8!
  CHECK(pool.FinalizeShrinkTailSegment(2));
  CHECK(pool.AllocatedSegments() == 2);
  CHECK(pool.TotalPages() == 8);
  CHECK(pool.Stats().segment_shrinks == 1);
  CHECK(pool.Stats().page_relocations == 4);
  pool.CheckInvariants();

  // Verify shared active pages + cold probation/protected breakdown telemetry.
  CHECK(pool.ForkSequence(2, 3, 3));
  CHECK(pool.ActiveSharedPageCount() == 6);
  CHECK(pool.DedupSavedTokens() == 6 * kKvPageTokens);
  auto br = pool.GetSequencePageBreakdown(2);
  CHECK(br.shared_prefix_pages == 6 && br.private_pages == 0);
  auto segs = pool.SegmentSnapshots();
  CHECK(segs.size() == 2);
  CHECK(segs[0].pages_total == 4 && segs[1].pages_total == 4);
  CHECK(segs[0].pages_active + segs[1].pages_active == 6);
  CHECK(segs[0].pages_cold + segs[1].pages_cold == 2);

  // Test spill-while-retiring: expand to seg 2, put cold pages into seg 2, retire with allow_spill=true ->
  // must stay Retiring (ready_to_finalize == false) until CompleteSpill finishes, then finalize cleanly!
  auto s2b = pool.ExpandSegment();
  CHECK(s2b.has_value() && *s2b == 2);
  auto p4 = MakeTokens(9000, 4 * kKvPageTokens);
  CHECK(pool.OpenSequence(4, kLocalTenant, p4, {}, clk, 4));
  CHECK(pool.ReleaseSequence(4, /*keep_in_cache=*/true));
  auto shrink_spill = pool.BeginShrinkTailSegment(clk, /*allow_spill_cold=*/true);
  CHECK(shrink_spill.started && shrink_spill.segment_id == 2);
  auto spilling_ids = pool.SpillingPageIds();
  if (!spilling_ids.empty()) {
    CHECK(!shrink_spill.ready_to_finalize);
    CHECK(!pool.FinalizeShrinkTailSegment(2));  // MUST refuse while pages are still Spilling!
    for (int32_t pid : spilling_ids) {
      CHECK(pool.CompleteSpill(pid, true));
    }
  }
  CHECK(pool.FinalizeShrinkTailSegment(2));
  CHECK(pool.AllocatedSegments() == 2);
  CHECK(pool.Stats().segment_shrinks == 2);
  pool.CheckInvariants();

  // Verify PSI /proc/pressure/memory parser (including L3 trailing garbage rejection).
  constexpr std::string_view kPsiSample =
      "some avg10=12.34 avg60=5.67 avg300=1.23 total=987654\n"
      "full avg10=0.50 avg60=0.10 avg300=0.00 total=12345\n";
  const auto psi_ok = ParsePsiSomeAvg10(kPsiSample);
  CHECK(psi_ok.has_value() && std::abs(*psi_ok - 12.34) < 1e-6);
  const auto psi_full_ok = ParsePsiFullAvg10(kPsiSample);
  CHECK(psi_full_ok.has_value() && std::abs(*psi_full_ok - 0.50) < 1e-6);
  CHECK(ParsePsiSomeAvg10("some avg10=4.5").has_value());
  CHECK(ParsePsiFullAvg10("full avg10=4.5").has_value());
  CHECK(!ParsePsiSomeAvg10("").has_value());
  CHECK(!ParsePsiFullAvg10("").has_value());
  CHECK(!ParsePsiSomeAvg10("full avg10=1.00\n").has_value());
  CHECK(!ParsePsiFullAvg10("some avg10=1.00\n").has_value());
  CHECK(!ParsePsiSomeAvg10("some avg10=1.23xyz avg60=0.00\n").has_value());
  CHECK(!ParsePsiFullAvg10("full avg10=1.23xyz avg60=0.00\n").has_value());
  CHECK(!ParsePsiSomeAvg10("some avg10=-1.0 avg60=0.00\n").has_value());
  CHECK(!ParsePsiFullAvg10("full avg10=-1.0 avg60=0.00\n").has_value());
  CHECK(!ParsePsiSomeAvg10("some avg10=nan avg60=0.00\n").has_value());
  CHECK(!ParsePsiFullAvg10("full avg10=nan avg60=0.00\n").has_value());
  CHECK(!ParsePsiSomeAvg10("some avg10=inf avg60=0.00\n").has_value());
  CHECK(!ParsePsiFullAvg10("full avg10=inf avg60=0.00\n").has_value());
  CHECK(!ParsePsiSomeAvg10("some avg10=-inf avg60=0.00\n").has_value());
  CHECK(!ParsePsiFullAvg10("full avg10=-inf avg60=0.00\n").has_value());
  CHECK(!ParsePsiSomeAvg10("some avg10=+inf avg60=0.00\n").has_value());
  CHECK(!ParsePsiFullAvg10("full avg10=+inf avg60=0.00\n").has_value());
}

// 14. Randomized dynamic segment expand/shrink + relocation + LIFO preemption fuzzer (20,000 steps).
void TestDynamicSegmentRandomizedFuzzer(double cold_max_idle_seconds) {
  std::mt19937_64 rng(0xD7A41C5E9ULL);
  KvPagePoolConfig cfg;
  cfg.cold_max_idle_seconds = cold_max_idle_seconds;
  cfg.pages_per_segment = 4;
  cfg.min_segments = 2;
  cfg.initial_segments = 2;
  cfg.max_segments = 6;
  cfg.max_active_sequences = 8;
  cfg.spill.max_pending_pages = 4;
  cfg.spill.max_pending_bytes = 4 * kNemoPageBudgetBytes;
  cfg.spill.max_rate_bytes_per_sec = 50ULL << 20;
  cfg.spill.burst_bytes = 4 * kNemoPageBudgetBytes;
  cfg.spill.daily_write_cap_bytes = 50ULL << 20;
  cfg.spill.thermal_gate_enabled = true;
  cfg.spill.max_nvme_temp_c = 73;

  KvPagePool pool(cfg);
  FifoAdmissionController ctrl(pool);
  std::vector<uint64_t> active_ids;
  uint64_t next_id = 1;
  uint64_t expands = 0, shrinks = 0, relocs = 0;
  std::unordered_map<uint64_t, std::vector<int32_t>> bindings;

  for (int step = 0; step < 20000; ++step) {
    PoolClock clk{static_cast<double>(step) * 0.05, 20261218 + static_cast<uint64_t>(step / 5000),
                  (step % 17 == 0) ? 74.5 : 46.0};
    pool.ExpireColdPages(clk.now_s);
    const uint32_t op = static_cast<uint32_t>(rng() % 100);
    if (op < 12 && pool.CanExpandSegment()) {
      auto seg = pool.ExpandSegment();
      CHECK(seg.has_value());
      ++expands;
      ctrl.TryAdmitFront(clk);
    } else if (op < 24) {
      if (auto ret = pool.RetiringSegmentId(); ret.has_value()) {
        if (pool.FinalizeShrinkTailSegment(*ret)) ++shrinks;
      } else if (pool.CanShrinkTailSegment()) {
        const auto before = pool.Stats();
        const uint32_t expired = pool.ExpiredColdPages();
        const auto reason = op < 16 ? ShrinkReason::Idle : op < 20 ? ShrinkReason::Pressure : ShrinkReason::Manual;
        const bool spill = (rng() % 2) == 0 && reason == ShrinkReason::Manual;
        auto sr = pool.BeginShrinkTailSegment(clk, spill, reason);
        const auto evicted = pool.Stats().cold_evictions - before.cold_evictions;
        CHECK(sr.cold_pages_evicted == evicted);
        CHECK(reason != ShrinkReason::Idle || evicted == 0 || cold_max_idle_seconds > 0.0);
        CHECK(pool.Stats().idle_shrink_evicted_pages - before.idle_shrink_evicted_pages ==
              (reason == ShrinkReason::Idle ? evicted : 0));
        // Idle contraction evicts expired pages only, also descendants outside the tail.
        if (reason == ShrinkReason::Idle) CHECK(expired - pool.ExpiredColdPages() == evicted);
        CHECK(pool.Stats().pressure_shrink_evicted_pages - before.pressure_shrink_evicted_pages ==
              (reason == ShrinkReason::Pressure ? evicted : 0));
        if (sr.started) {
          relocs += sr.relocations.size();
          if (sr.ready_to_finalize && pool.FinalizeShrinkTailSegment(sr.segment_id)) ++shrinks;
        }
      }
    } else if (op < 48) {
      const size_t len = static_cast<size_t>(64 + (rng() % 320));
      auto toks = MakeTokens(static_cast<int32_t>((rng() % 8) * 1000 + 1), len);
      const uint64_t id = next_id++;
      auto res = ctrl.Submit({id, kLocalTenant, std::move(toks), {}, 32}, clk);
      if (res.status == AdmitStatus::Admitted) active_ids.push_back(id);
    } else if (op < 78 && !active_ids.empty()) {
      const uint64_t id = active_ids[rng() % active_ids.size()];
      if (pool.HasSequence(id)) {
        auto add = MakeTokens(static_cast<int32_t>(rng() % 50000), 1 + static_cast<size_t>(rng() % 64));
        auto gr = ctrl.AppendTokens(id, add, clk);
        for (uint64_t p : gr.preempted_request_ids) {
          std::erase(active_ids, p);
        }
      } else {
        std::erase(active_ids, id);
      }
    } else if (op < 90 && !active_ids.empty()) {
      // Complete oldest sequence first to punch holes in lower segments and exercise active-page relocation on shrink.
      const size_t idx = (rng() % 4 != 0) ? 0 : (rng() % active_ids.size());
      const uint64_t id = active_ids[idx];
      active_ids.erase(active_ids.begin() + static_cast<std::ptrdiff_t>(idx));
      auto admitted = ctrl.CompleteSequence(id, clk);
      active_ids.insert(active_ids.end(), admitted.begin(), admitted.end());
    } else {
      auto sp = pool.SpillingPageIds();
      if (!sp.empty()) {
        auto admitted = ctrl.CompleteSpill(sp[rng() % sp.size()], (rng() % 4) != 0, clk);
        active_ids.insert(active_ids.end(), admitted.begin(), admitted.end());
      } else if (pool.ColdLeafCount() > 0) {
        pool.EvictOneColdLeaf(clk, true);
      }
    }
    if (step % 100 == 50 && pool.AllocatedSegments() < cfg.max_segments && pool.CanExpandSegment()) {
      // Fill every free page in lower segments, expand tail segment, open seq in tail segment,
      // complete the filler sequences to open room in lower segments, then shrink to force active relocation!
      std::vector<uint64_t> fillers;
      while (pool.AllocatableFreePages() >= 1 && pool.ActiveSequenceCount() < 12) {
        auto tf = MakeTokens(static_cast<int32_t>(step * 17 + int(fillers.size()) * 997), kKvPageTokens);
        const uint64_t fid = next_id++;
        if (ctrl.Submit({fid, kLocalTenant, std::move(tf), {}, 8}, clk).status == AdmitStatus::Admitted) {
          fillers.push_back(fid);
          active_ids.push_back(fid);
        } else {
          break;
        }
      }
      if (pool.CanExpandSegment() && pool.ExpandSegment().has_value()) {
        ++expands;
        auto t_burst = MakeTokens(static_cast<int32_t>(step * 31 + 11), 3 * kKvPageTokens);
        const uint64_t bid = next_id++;
        if (ctrl.Submit({bid, kLocalTenant, std::move(t_burst), {}, 32}, clk).status == AdmitStatus::Admitted) {
          active_ids.push_back(bid);
        }
        for (uint64_t fid : fillers) {
          std::erase(active_ids, fid);
          auto adm = ctrl.CompleteSequence(fid, clk);
          active_ids.insert(active_ids.end(), adm.begin(), adm.end());
        }
        if (pool.CanShrinkTailSegment()) {
          auto sr = pool.BeginShrinkTailSegment(clk, false);
          if (sr.started) {
            relocs += sr.relocations.size();
            if (sr.ready_to_finalize && pool.FinalizeShrinkTailSegment(sr.segment_id)) ++shrinks;
          }
        }
      }
    }
    // A cached generation must never name a different table, even after
    // shrinking a segment, relocating a shared page or preempting a peer.
    for (uint64_t id : active_ids) {
      const auto view = pool.GetPageTableView(id);
      if (!pool.HasSequence(id)) { CHECK(view.mapping_generation == 0); continue; }
      CHECK(view.mapping_generation != 0);
      const std::vector<int32_t> ids(view.page_ids, view.page_ids + view.num_pages);
      const auto [it, inserted] = bindings.try_emplace(view.mapping_generation, ids);
      CHECK(inserted || it->second == ids);
    }
    if (step % 50 == 0) ctrl.CheckInvariants();
  }
  // Drain remaining retiring segment & spills cleanly.
  PoolClock end_clk{10000.0, 20261225, 45.0};
  for (int32_t pid : pool.SpillingPageIds()) ctrl.CompleteSpill(pid, true, end_clk);
  if (auto ret = pool.RetiringSegmentId(); ret.has_value()) {
    CHECK(pool.FinalizeShrinkTailSegment(*ret));
    ++shrinks;
  }
  ctrl.CheckInvariants();
  std::printf("PASS dynamic segment fuzzer: 20,000 steps (expands=%llu shrinks=%llu relocs=%llu)\n",
              static_cast<unsigned long long>(expands), static_cast<unsigned long long>(shrinks),
              static_cast<unsigned long long>(relocs));
  CHECK(expands > 50 && shrinks > 50 && relocs > 20);
}

}  // namespace

static void TestInterleavedCheckpointAccounting() {
  SpillBudgetConfig config;
  config.max_pending_pages = 3;
  config.max_pending_bytes = 30;
  config.max_pending_aux_bytes = 100;
  SpillBudget budget(config);
  std::vector<SpillTicket> pending;
  std::mt19937 rng(199);
  uint64_t bytes = 0;
  unsigned pages = 0, evictions = 0;
  for (int i = 0; i < 2000; ++i) {
    if (!pending.empty() && rng() % 3 == 0) {
      const size_t j = rng() % pending.size();
      auto ticket = pending[j];
      bytes -= ticket.bytes;
      pages -= ticket.bytes < 20;
      evictions -= ticket.bytes == 10;
      CHECK(budget.Complete(ticket, rng() % 2));
      CHECK(!budget.Complete(pending[j], true));
      pending.erase(pending.begin() + j);
    } else {
      SpillTicket ticket;
      const int kind = int(rng() % 3);
      const auto result = kind == 0 ? budget.TryEnqueue(10, i, 1, 40, ticket)
                          : kind == 1 ? budget.TryReserveWriteThrough(9, i, 1, 40, ticket)
                                      : budget.TryReserveAuxiliaryWrite(50, i, 1, 40, ticket);
      const bool full = kind == 2 ? pending.size() - pages >= 2 : pages >= 3;
      CHECK(result == (full ? SpillDecision::DropQueueFull : SpillDecision::Enqueue));
      if (!full) {
        pending.push_back(ticket);
        bytes += ticket.bytes;
        pages += kind != 2;
        evictions += kind == 0;
      }
    }
    CHECK(budget.PendingPages() == evictions);
    CHECK(budget.PendingBytes() == bytes && budget.DayReservedBytes() == bytes);
  }
}

// An engine writes decode rows into the bound tail page before it commits them, so a fork needs its own tail.
static void TestForkMakeTailPrivate() {
  KvPagePoolConfig cfg;
  cfg.total_pages = 4;
  cfg.spill.daily_write_cap_bytes = 0;
  KvPagePool pool(cfg);
  const PoolClock clk{1.0, 1, 45.0};
  const auto prompt = MakeTokens(10, 70);  // 1 full page and 6 tail rows
  CHECK(pool.OpenSequence(1, kLocalTenant, prompt, {}, clk, 1));
  const int32_t* const donor = pool.GetPageTableView(1).page_ids;
  const std::array<int32_t, 2> donor_pages{donor[0], donor[1]};

  CHECK(!pool.MakeTailPrivate(9, clk).ok);
  // The only owner of a tail keeps it.
  const auto own = pool.MakeTailPrivate(1, clk);
  CHECK(own.ok && !own.cow_copy.has_value());

  CHECK(pool.ForkSequence(1, 2, 2));
  const uint64_t generation = pool.GetPageTableView(2).mapping_generation;
  const auto first = pool.MakeTailPrivate(2, clk);
  CHECK(first.ok && first.cow_copy.has_value());
  const auto child = pool.GetPageTableView(2);
  CHECK((*first.cow_copy == CowCopyDesc{donor_pages[1], child.page_ids[1], 6}));
  CHECK(child.page_ids[0] == donor_pages[0] && child.page_ids[1] != donor_pages[1]);
  CHECK(child.mapping_generation != generation);
  CHECK(pool.GetPageActiveRef(donor_pages[0]) == 2);
  CHECK(pool.GetPageActiveRef(donor_pages[1]) == 1);
  CHECK(pool.GetPageActiveRef(child.page_ids[1]) == 1);
  CHECK(pool.Stats().cow_copies == 1);
  CHECK(!pool.MakeTailPrivate(2, clk).cow_copy.has_value());
  pool.CheckInvariants();

  // A full pool refuses and keeps the shared tail. The caller then releases the fork.
  CHECK(pool.ForkSequence(1, 3, 3) && pool.MakeTailPrivate(3, clk).ok);
  CHECK(pool.ForkSequence(1, 4, 4));
  CHECK(!pool.MakeTailPrivate(4, clk).ok);
  CHECK(pool.GetPageTableView(4).page_ids[1] == donor_pages[1]);
  pool.CheckInvariants();
  CHECK(pool.ReleaseSequence(4, false));
  CHECK(pool.GetPageActiveRef(donor_pages[1]) == 1);

  // The donor goes first. Each child then appends its own tokens with no further copy.
  CHECK(pool.ReleaseSequence(1, true));
  for (uint64_t id : {2u, 3u}) {
    const int32_t token[1] = {int32_t(9000 + id)};
    const auto grown = pool.AppendTokens(id, token, clk);
    CHECK(grown.status == GrowStatus::Ok && grown.cow_copies == 0);
  }
  CHECK(pool.GetPageActiveRef(donor_pages[0]) == 2);
  pool.CheckInvariants();

  // A prompt that ends on a page boundary has no tail.
  KvPagePool aligned(cfg);
  CHECK(aligned.OpenSequence(1, kLocalTenant, MakeTokens(1, 128), {}, clk, 1));
  CHECK(aligned.ForkSequence(1, 2, 2));
  const auto none = aligned.MakeTailPrivate(2, clk);
  CHECK(none.ok && !none.cow_copy.has_value());
  CHECK(aligned.Counts().active_unique_pages == 2);
  aligned.CheckInvariants();
}

static void TestCheckpointHeadroom() {
  SpillBudget budget;
  std::vector<SpillTicket> pages(256);
  for (auto& page : pages) {
    CHECK(budget.TryEnqueue(512u << 10, 1, 1, 40, page) == SpillDecision::Enqueue);
  }
  for (uint64_t bytes : std::array<uint64_t, 2>{kNemoGdpCheckpointBytes, 78u << 20}) {
    SpillTicket checkpoint;
    CHECK(budget.TryReserveAuxiliaryWrite(bytes, 1, 1, 40, checkpoint) == SpillDecision::Enqueue);
    CHECK(budget.PendingPages() == 256);
    CHECK(budget.PendingBytes() == (128u << 20) + bytes);
    CHECK(budget.Complete(checkpoint, true));
  }
  for (auto& page : pages) CHECK(budget.Complete(page, true));
  CHECK(budget.PendingBytes() == 0);
}

static void TestOpenSequenceWithPlanValidation() {
  KvPagePoolConfig cfg;
  cfg.total_pages = 16;
  KvPagePool pool(cfg);
  const PoolClock clk{1.0, 1, 45.0};
  const auto tokens = MakeTokens(42, 192);  // 3 full 64-token pages
  CHECK(pool.OpenSequence(1, kLocalTenant, tokens, {}, clk, 1));
  CHECK(pool.ReleaseSequence(1, /*keep_in_cache=*/true));

  const PrefixPlan good = pool.PlanPrefix(kLocalTenant, tokens);
  CHECK(good.matched_nodes.size() == 3 && good.cold_matched_pages == 3 && good.new_pages_needed == 0);

  // Valid plan opens directly and shares all 3 pages.
  AdmitResult res{};
  CHECK(pool.OpenSequenceWithPlan(2, kLocalTenant, tokens, {}, clk, 2, good, &res));
  CHECK(res.matched_prefix_pages == 3 && res.allocated_new_pages == 0);
  CHECK(pool.ReleaseSequence(2, true));

  // Corrupted new_pages_needed falls back to PlanPrefix cleanly.
  PrefixPlan bad_new = good;
  bad_new.new_pages_needed = 1;
  CHECK(pool.OpenSequenceWithPlan(3, kLocalTenant, tokens, {}, clk, 3, bad_new, &res));
  CHECK(res.matched_prefix_pages == 3 && res.allocated_new_pages == 0);
  CHECK(pool.ReleaseSequence(3, true));

  // Corrupted block_hash falls back cleanly.
  PrefixPlan bad_hash = good;
  bad_hash.matched_hashes[1][0] ^= 0xffu;
  CHECK(pool.OpenSequenceWithPlan(4, kLocalTenant, tokens, {}, clk, 4, bad_hash, &res));
  CHECK(res.matched_prefix_pages == 3 && res.allocated_new_pages == 0);
  CHECK(pool.ReleaseSequence(4, true));

  // Swapped parent chain falls back cleanly without pinning wrong order.
  PrefixPlan bad_chain = good;
  std::swap(bad_chain.matched_nodes[0], bad_chain.matched_nodes[1]);
  std::swap(bad_chain.matched_page_ids[0], bad_chain.matched_page_ids[1]);
  std::swap(bad_chain.matched_hashes[0], bad_chain.matched_hashes[1]);
  CHECK(pool.OpenSequenceWithPlan(5, kLocalTenant, tokens, {}, clk, 5, bad_chain, &res));
  CHECK(res.matched_prefix_pages == 3 && res.allocated_new_pages == 0);
  CHECK(pool.ReleaseSequence(5, true));

  // Wrong tenant falls back cleanly and allocates fresh pages (no cross-tenant sharing).
  const StateTenant other = MakeTenant(99);
  CHECK(pool.OpenSequenceWithPlan(6, other, tokens, {}, clk, 6, good, &res));
  CHECK(res.matched_prefix_pages == 0 && res.allocated_new_pages == 3);
  CHECK(pool.ReleaseSequence(6, false));
  pool.CheckInvariants();
}

// Reused short prefixes reach the protected list too. Evicting the oldest leaf there
// must not throw away a long session's checkpoint to retain a one-page helper.
static void TestHotLargePrefixSurvivesRotation(bool expire) {
  constexpr int kRequests = 33, kLong = 200000;
  KvPagePoolConfig cfg;
  cfg.total_pages = kLong / kKvPageTokens + kRequests;
  cfg.cold_max_idle_seconds = 5;
  KvPagePool pool(cfg);
  PoolClock clock{1.0, 1, 45.0};
  const auto long_turn = MakeTokens(500, kLong);
  for (int id : {1, 2}) {
    CHECK(pool.OpenSequence(id, kLocalTenant, long_turn, {}, clock, id));
    CHECK(pool.ReleaseSequence(id));
  }
  if (expire) {
    pool.ExpireColdPages(1);
    pool.ExpireColdPages(7);
    CHECK(pool.ExpiredColdPages() == kLong / kKvPageTokens);
    clock.now_s = 8;
  }
  std::vector<std::vector<int32_t>> prompts;
  for (int id = 3; id < 3 + kRequests; ++id) {
    prompts.push_back(MakeTokens(1000 + id, kKvPageTokens));
    CHECK(pool.OpenSequence(id, kLocalTenant, prompts.back(), {}, clock, id));
  }
  CHECK(pool.ActiveSequenceCount() == kRequests);
  for (int id = 3; id < 3 + kRequests; ++id) {
    CHECK(pool.ReleaseSequence(id));
    CHECK(pool.OpenSequence(id, kLocalTenant, prompts[id - 3], {}, clock, id));
    CHECK(pool.ReleaseSequence(id));
  }
  if (expire) {
    CHECK(pool.EvictOneColdLeaf(clock, false).evicted);
    CHECK(pool.ExpiredColdPages() == kLong / kKvPageTokens - 1);
    pool.CheckInvariants();
    return;
  }
  CHECK(pool.OpenSequence(100, kLocalTenant, MakeTokens(300, kRequests * kKvPageTokens), {}, clock, 100));
  AdmitResult result;
  CHECK(pool.OpenSequence(101, kLocalTenant, long_turn, {}, clock, 101, &result));
  CHECK(result.matched_prefix_pages == kLong / kKvPageTokens);
  pool.CheckInvariants();
}

static void TestParkedPromptDoesNotProveReuse(size_t match_limit, bool prefill = false) {
  constexpr int kLong = 200000;
  KvPagePoolConfig cfg;
  cfg.total_pages = 2 * kLong / kKvPageTokens + 10;
  KvPagePool pool(cfg);
  PoolClock clock{1.0, 1, 45.0};
  const auto hot = MakeTokens(500, kLong);
  auto parked = MakeTokens(1000, kLong);
  for (int id : {1, 2, 3}) {
    CHECK(pool.OpenSequence(id, kLocalTenant, id == 3 ? parked : hot, {}, clock, id));
    CHECK(pool.ReleaseSequence(id));
  }
  if (!prefill) parked.resize(kLong + 8, 17);
  CHECK(pool.OpenSequence(4, kLocalTenant, parked, {}, clock, 4, nullptr, match_limit, true, {},
                          ClassifyPrefix(kLong, parked.size())));
  CHECK(pool.ReleaseSequence(4));
  CHECK(pool.Stats().probation_promotions == kLong / kKvPageTokens);
  CHECK(pool.OpenSequence(5, kLocalTenant, MakeTokens(9, 11 * kKvPageTokens), {}, clock, 5));
  CHECK(pool.PlanPrefix(kLocalTenant, hot, {}).matched_nodes.size() == kLong / kKvPageTokens);
  pool.CheckInvariants();
}

// A replacement saves only the rows since the last surviving recurrent checkpoint.
static void TestJointCheckpointPrice() {
  std::mt19937 rng(0x4155);
  for (int trial = 0; trial < 200; ++trial) {
    KvPagePoolConfig cfg;
    cfg.total_pages = 32;
    cfg.page_bytes = 1 + rng() % 256;
    KvPagePool pool(cfg);
    int32_t expected = -1;
    uint64_t best_rows = 0, best_bytes = 0;
    for (int id = 1; id <= 4; ++id) {
      const size_t length = 2 + rng() % 7;
      const size_t base = rng() % length;
      const uint64_t state = 1 + rng() % 2048;
      CHECK(pool.OpenSequence(id, kLocalTenant, MakeTokens(id * 1000, length * kKvPageTokens), {}, {}, id));
      if (base) CHECK(pool.AttachGdpCheckpoint(id, base - 1, id + 100, 512));
      CHECK(pool.AttachGdpCheckpoint(id, length - 1, id, state));
      const uint64_t rows = (length - base) * kKvPageTokens;
      const uint64_t bytes = state + (length - base) * cfg.page_bytes;
      if (expected < 0 || rows * best_bytes < best_rows * bytes) {
        expected = pool.GetPageTableView(id).page_ids[length - 1];
        best_rows = rows;
        best_bytes = bytes;
      }
      CHECK(pool.ReleaseSequence(id));
    }
    auto evicted = pool.EvictOneColdLeaf({}, false);
    CHECK(evicted.evicted && evicted.page_id == expected);
    CHECK(evicted.evicted_gdp_checkpoint && pool.DrainEvictedGdpCheckpoints().size() == 1);
    pool.CheckInvariants();
  }
}

// The page can outlive its state. A pending shared boundary keeps the whole chain, not only the last image page.
static void TestSharedAncestorHint() {
  using Retention = KvPagePool::CheckpointRetention;
  for (const auto mode : {Retention::Missing, Retention::Shared, Retention::Resident}) {
    KvPagePoolConfig cfg;
    cfg.total_pages = 6;
    KvPagePool pool(cfg);
    pool.SetCheckpointRetention([mode](uint64_t id) {
      return id == (mode == Retention::Shared ? 1u : 2u) ? mode : Retention::Resident;
    });
    for (int id : {1, 2}) {
      CHECK(pool.OpenSequence(id, MakeTenant(id), MakeTokens(10, 128), {}, {}, id));
      CHECK(pool.AttachGdpCheckpoint(id, 1, id, 4096));
      CHECK(pool.ReleaseSequence(id));
    }
    const auto evicted = pool.EvictOneColdLeaf({}, false);
    const int victim = mode == Retention::Resident ? 1 : 2;
    CHECK(evicted.evicted_gdp_checkpoint && evicted.evicted_gdp_checkpoint->checkpoint_id == uint64_t(victim));
    CHECK(pool.PlanPrefix(MakeTenant(3 - victim), MakeTokens(10, 128), {}).matched_nodes.size() == 2);
    CHECK(pool.OpenSequence(3, kLocalTenant, MakeTokens(20, 384), {}, {}, 3));  // progress even for a shared leaf
    pool.CheckInvariants();
  }
}

int main() {
  TestPersistedBlockHashes();
  TestProvenWritesWaitForColdPages();
  TestSharedAncestorHint();
  TestJointCheckpointPrice();
  TestParkedPromptDoesNotProveReuse(200000);
  TestParkedPromptDoesNotProveReuse(200000 - kKvPageTokens);
  TestParkedPromptDoesNotProveReuse(200000, /*prefill=*/true);
  TestHotLargePrefixSurvivesRotation(true);
  TestHotLargePrefixSurvivesRotation(false);
  TestOpenSequenceWithPlanValidation();
  TestCheckpointHeadroom();
  TestInterleavedCheckpointAccounting();
  TestGeometryPageTableAndGdpCheckpoints();
  TestZeroUseAfterEvictAndCowPartialFork();
  TestTenantAndMultimodalIsolation();
  TestTenantChainSharesPromptAndIsolatesReply();
  TestProbationBeforeProtectedLruEviction();
  TestEqualAgeEvictsWholeConversations();
  TestEqualAgeParentGoesFirst();
  TestSpillBudgetAndPoolSaturation();
  TestStrictFifoAndAntiStarvation();
  TestDeadlockFreedom16ConcurrentGrowingSequences();
  TestSelfPrefixNonEvictionAndEdgeCases();
  TestReviewRegressionsH1ToH4AndM1M2();
  TestRandomizedStateMachineFuzzer();
  TestCowSameCallDedupClearsCowCopyAndReload();
  TestIncrementalColdReload();
  TestDeferredCanonicalizationAndAuxiliarySpillBudget();
  TestColdTailShrinkPolicy();
  TestColdMaxIdle();
  TestColdMaxIdleReload();
  TestExpiryScansReachEachColdPage();
  TestSharedTailRemapsEachBinding();
  TestDynamicSegmentExpandShrinkAndRelocation();
  TestDynamicSegmentRandomizedFuzzer(0.0);
  TestDynamicSegmentRandomizedFuzzer(2.0);
  TestForkMakeTailPrivate();
  std::printf("PASS kv_page_pool_test all 24 suites\n");
  return 0;
}
