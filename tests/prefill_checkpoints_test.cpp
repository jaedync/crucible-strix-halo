#include "../engine/runtime/prefill_checkpoints.h"
#include "../engine/runtime/kv_spill_policy.h"

#include <cassert>
#include <cstdio>
#include <list>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

using namespace crucible;

namespace {

ImageSpanDesc MakeImg(int offset, int end) {
  ImageSpanDesc d;
  d.offset = offset;
  d.end = end;
  d.height = 32;
  d.width = 32;
  return d;
}

void TestIntervalValidation() {
  assert(ValidatePrefillCheckpointInterval(0));
  assert(ValidatePrefillCheckpointInterval(64));
  assert(ValidatePrefillCheckpointInterval(4096));
  assert(ValidatePrefillCheckpointInterval(16384));
  assert(ValidatePrefillCheckpointInterval(1048576));

  assert(!ValidatePrefillCheckpointInterval(-64));
  assert(!ValidatePrefillCheckpointInterval(-1));
  assert(!ValidatePrefillCheckpointInterval(1));
  assert(!ValidatePrefillCheckpointInterval(63));
  assert(!ValidatePrefillCheckpointInterval(65));
  assert(!ValidatePrefillCheckpointInterval(100));
  assert(!ValidatePrefillCheckpointInterval(1048576 + 64));

  // CheckPrefillCheckpointInterval accepts 0 under exact mode and rejects > 0 under exact mode.
  CheckPrefillCheckpointInterval(0, true);
  CheckPrefillCheckpointInterval(4096, false);
  bool threw_bad = false;
  try {
    CheckPrefillCheckpointInterval(100, false);
  } catch (const std::invalid_argument&) {
    threw_bad = true;
  }
  assert(threw_bad);

  bool threw_exact = false;
  try {
    CheckPrefillCheckpointInterval(4096, true);
  } catch (const std::invalid_argument&) {
    threw_exact = true;
  }
  assert(threw_exact);
}

void TestAlignSafeCheckpointPos() {
  // Basic grid alignment.
  assert(AlignSafeCheckpointPos(130, 64, 500) == 128);
  assert(AlignSafeCheckpointPos(63, 64, 500) == 0);
  assert(AlignSafeCheckpointPos(64, 64, 500) == 64);

  // Respects min_tail_rows (strictly > 8 trailing rows on Qwen4/Flash-Next).
  assert(AlignSafeCheckpointPos(320, 256, 323, {}, 324, 8) == 256);  // 324 - 320 = 4 <= 8 -> step back to 256
  assert(AlignSafeCheckpointPos(256, 256, 259, {}, 260, 8) == 0);    // 256 -> 192 < min_pos 256
  assert(AlignSafeCheckpointPos(320, 256, 328, {}, 329, 8) == 320);  // 329 - 320 = 9 > 8 -> keeps 320
  assert(AlignSafeCheckpointPos(320, 64, 327, {}, 328, 8) == 256);   // 328 - 320 = 8 <= 8 -> steps back to 256

  // Image span clamping: never cuts strictly inside (offset, end).
  const std::vector<ImageSpanDesc> imgs = {MakeImg(250, 270)};
  assert(AlignSafeCheckpointPos(256, 256, 299, imgs, 300, 8) == 0);   // 256 -> 192 < 256
  assert(AlignSafeCheckpointPos(256, 64, 299, imgs, 300, 8) == 192);  // 256 -> 192 >= 64
  assert(AlignSafeCheckpointPos(320, 64, 399, imgs, 400, 8) == 320);  // after image end 270 -> unchanged

  // Exact boundaries of image span are safe (no straddle).
  const std::vector<ImageSpanDesc> exact_imgs = {MakeImg(64, 256)};
  assert(AlignSafeCheckpointPos(64, 64, 300, exact_imgs, 300, 0) == 64);
  assert(AlignSafeCheckpointPos(256, 64, 300, exact_imgs, 300, 0) == 256);
  assert(AlignSafeCheckpointPos(192, 64, 300, exact_imgs, 300, 0) == 64);

  // Chained overlapping image spans clamp monotonically.
  const std::vector<ImageSpanDesc> chain_imgs = {MakeImg(200, 700), MakeImg(650, 1100)};
  assert(AlignSafeCheckpointPos(1000, 64, 2000, chain_imgs, 2000, 0) == 192);
}

void TestCollectPrefillCheckpoints() {
  // Exact mode and bypass always return empty.
  {
    const std::vector<int> bps = {256, 512, 1024};
    PrefillCheckpointPlan p;
    p.range_start = 0;
    p.range_end = 2048;
    p.prompt_len = 2048;
    p.shared_prefix_tokens = 256;
    p.cache_breakpoints = bps;
    p.periodic_interval = 512;
    p.exact_mode = true;
    assert(CollectPrefillCheckpoints(p).empty());
    p.exact_mode = false;
    p.cache_control = "bypass";
    assert(CollectPrefillCheckpoints(p).empty());
  }

  // Merge shared + breakpoints + periodic into sorted, deduplicated list inside range.
  {
    const std::vector<int> bps = {1500, 300, 1500, 4000, 8000};
    PrefillCheckpointPlan p;
    p.range_start = 0;
    p.range_end = 4096;
    p.prompt_len = 10000;
    p.shared_prefix_tokens = 700;
    p.cache_breakpoints = bps;
    p.periodic_interval = 1024;
    const auto cuts = CollectPrefillCheckpoints(p);
    // Expected: 300->256, 700->640, periodic 1024, 1500->1472, periodic 2048, periodic 3072, 4000->3968.
    // 8000 is outside [0, 4096) and must NOT be clamped into this chunk!
    const std::vector<size_t> expected = {256, 640, 1024, 1472, 2048, 3072, 3968};
    assert(cuts == expected);
  }

  // Chunk 2 [4096, 10000) picks up 4096? No, range_start is exclusive (4096 already passed).
  // Picks up 5120, 6144, 7168, 7936 (from 8000->7936? 8000/64*64=8000!), 8192, 9216.
  {
    const std::vector<int> bps = {1500, 8000};
    PrefillCheckpointPlan p;
    p.range_start = 4096;
    p.range_end = 10000;
    p.prompt_len = 10000;
    p.cache_breakpoints = bps;
    p.periodic_interval = 2048;
    const auto cuts = CollectPrefillCheckpoints(p);
    // 6144, 8000 (8000 = 125 * 64), 8192.
    const std::vector<size_t> expected = {6144, 8000, 8192};
    assert(cuts == expected);
  }

  // Cap at kMaxCacheBreakpoints (16): extra entries beyond 16 are ignored.
  {
    std::vector<int> bps;
    for (int i = 1; i <= 24; ++i) bps.push_back(i * 64);
    PrefillCheckpointPlan p;
    p.range_start = 0;
    p.range_end = 4096;
    p.prompt_len = 4096;
    p.cache_breakpoints = bps;
    const auto cuts = CollectPrefillCheckpoints(p);
    assert(cuts.size() == kMaxCacheBreakpoints);
    assert(cuts.front() == 64 && cuts.back() == 16 * 64);
  }

  // allow_range_end permits landing exactly on range_end when range_end < prompt_len,
  // but still never emits prompt_len itself.
  {
    PrefillCheckpointPlan p;
    p.range_start = 0;
    p.range_end = 1024;
    p.prompt_len = 2048;
    p.periodic_interval = 1024;
    p.allow_range_end = false;
    assert(CollectPrefillCheckpoints(p).empty());
    p.allow_range_end = true;
    assert(CollectPrefillCheckpoints(p) == std::vector<size_t>{1024});

    p.range_end = 2048;
    assert(CollectPrefillCheckpoints(p) == std::vector<size_t>{1024});
  }
}

void TestParseCacheBreakpointsAndBudgetWarning() {
  {
    st::Scanner s("[64, 256, 1024]", "test", true);
    const auto bps = ParseCacheBreakpoints(s);
    s.Finish();
    assert((bps == std::vector<int>{64, 256, 1024}));
    ValidateCacheBreakpoints(bps, 2048);
  }
  {
    // 17 entries rejected.
    std::string json = "[";
    for (int i = 1; i <= 17; ++i) {
      if (i > 1) json += ",";
      json += std::to_string(i * 64);
    }
    json += "]";
    bool threw = false;
    try {
      st::Scanner s(json, "test", true);
      (void)ParseCacheBreakpoints(s);
    } catch (const std::runtime_error&) {
      threw = true;
    }
    assert(threw);
  }
  {
    // Out-of-prompt entry rejected.
    bool threw = false;
    try {
      const std::vector<int> bad = {128, 300};
      ValidateCacheBreakpoints(bad, 256);
    } catch (const std::runtime_error&) {
      threw = true;
    }
    assert(threw);
  }
  {
    // Compare the warning with the actual text planner at and just past a page boundary.
    constexpr int interval = 4096;
    constexpr uint64_t bytes = kNemoGdpCheckpointBytes;
    for (const int ctx : {20479, 20480, 20481}) {
      const auto cuts = CollectPrefillCheckpoints({.range_end = size_t(ctx), .prompt_len = size_t(ctx),
                                                 .periodic_interval = interval, .allow_range_end = true});
      const auto warn = FormatPrefillCheckpointBudgetWarning("nemochonk", ctx, interval, bytes, 4 * bytes);
      assert(warn.empty() == (cuts.size() <= 4));
    }
    const auto full = FormatPrefillCheckpointBudgetWarning("nemochonk", 1048576, interval, bytes, 2048ULL << 20);
    assert(full.find("255 periodic checkpoints") != std::string::npos);
    assert(full.find("LRU") == std::string::npos);
    assert(full.find("try --prefill-checkpoint-interval 16384") != std::string::npos);
    assert(FormatPrefillCheckpointBudgetWarning("nemochonk", 1048576, 16384, bytes, 2048ULL << 20).empty());
    const auto tiny = FormatPrefillCheckpointBudgetWarning("nemochonk", 65536, interval, bytes, bytes - 1);
    assert(!tiny.empty() && tiny.find("try --prefill-checkpoint-interval") == std::string::npos);
    assert(tiny.find("disable periodic checkpoints") != std::string::npos);
    const auto near_cap = FormatPrefillCheckpointBudgetWarning("nemochonk", 2621760, 524352, bytes, 3 * bytes);
    assert(near_cap.find("try --prefill-checkpoint-interval 1048576") != std::string::npos);
    const auto at_cap = FormatPrefillCheckpointBudgetWarning("nemochonk", 4194304, 1048576, bytes, 2 * bytes);
    assert(at_cap.find("disable periodic checkpoints") != std::string::npos);
  }
  {
    // Budget warning emitted only when worst-case periodic count * ckpt_bytes > budget.
    const uint64_t ckpt = 80ULL << 20;
    const uint64_t budget = 512ULL << 20;
    assert(FormatPrefillCheckpointBudgetWarning("glm-5.3", 131072, 0, ckpt, budget).empty());
    assert(FormatPrefillCheckpointBudgetWarning("glm-5.3", 131072, 32768, ckpt, budget).empty());  // 4 * 80 = 320 <= 512
    const std::string warn = FormatPrefillCheckpointBudgetWarning("glm-5.3", 131072, 8192, ckpt, budget);
    assert(!warn.empty());
    assert(warn.find("glm-5.3") != std::string::npos);
    assert(warn.find("8192") != std::string::npos);
    assert(warn.find("--conversation-cache-mib") != std::string::npos);
  }
}

void TestTouchCheckpointLruAndPruneOrphaned() {
  // 1. Map<id, list::iterator> form (NemoChonk, GLM-5.3, DeepSeek-V4.1).
  {
    std::list<uint64_t> lru = {1, 2, 3};
    std::unordered_map<uint64_t, std::list<uint64_t>::iterator> pos;
    for (auto it = lru.begin(); it != lru.end(); ++it) pos[*it] = it;
    assert(TouchCheckpointLru(lru, pos, 1));
    assert(!TouchCheckpointLru(lru, pos, 999));
    const std::vector<uint64_t> order(lru.begin(), lru.end());
    assert((order == std::vector<uint64_t>{2, 3, 1}));
  }

  // 2. Map<id, Entry{data, lru_it}> form (Qwen4 / Flash-Next).
  {
    struct Entry {
      std::vector<uint8_t> data;
      std::list<uint64_t>::iterator lru_it;
    };
    std::list<uint64_t> lru = {10, 20, 30};
    std::unordered_map<uint64_t, Entry> store;
    for (auto it = lru.begin(); it != lru.end(); ++it) {
      store.emplace(*it, Entry{{static_cast<uint8_t>(*it)}, it});
    }
    assert(TouchCheckpointLru(lru, store, 10));
    assert(!TouchCheckpointLru(lru, store, 42));
    const std::vector<uint64_t> order(lru.begin(), lru.end());
    assert((order == std::vector<uint64_t>{20, 30, 10}));
  }

  // 3. Shared PruneOrphanedOffGridCheckpoints drops entries whose last_full_key left the pool.
  {
    KvPagePoolConfig cfg;
    cfg.total_pages = 8;
    cfg.pages_per_segment = 8;
    cfg.min_segments = 1;
    cfg.initial_segments = 1;
    cfg.max_segments = 1;
    cfg.page_bytes = 64;
    cfg.max_active_sequences = 2;
    KvPagePool pool(cfg);

    std::vector<int32_t> tokens(64, 7);
    PoolClock clk{1.0, 20261223, 40.0};
    assert(pool.OpenSequence(1, kLocalTenant, tokens, {}, clk, 1, nullptr, 0, /*canonicalize_unmatched=*/true));
    const auto key = pool.SequenceBlockKey(1, 0);
    assert(key.has_value());

    struct FakeOffGrid {
      std::optional<PageKey> last_full_key;
      size_t charge = 100;
    };
    std::list<FakeOffGrid> off_grid;
    off_grid.push_back(FakeOffGrid{key, 100});
    off_grid.push_back(FakeOffGrid{std::nullopt, 50});
    size_t used = 150;
    uint64_t pruned_at = 0;
    bool recheck = true;

    // While key is still in pool, nothing is pruned.
    assert(PruneOrphanedOffGridCheckpoints(pool, nullptr, off_grid, used, pruned_at, recheck) == 0);
    assert(off_grid.size() == 2 && used == 150);

    // Release sequence with keep_in_cache = false: cold_evictions does NOT increment, so caller sets recheck=true.
    assert(pool.ReleaseSequence(1, /*keep_in_cache=*/false));
    assert(!pool.HasPrefixKey(*key));
    recheck = true;
    assert(PruneOrphanedOffGridCheckpoints(pool, nullptr, off_grid, used, pruned_at, recheck) == 1);
    assert(off_grid.size() == 1 && used == 50 && !off_grid.front().last_full_key.has_value());
  }
}

void TestRandomizedProperty() {
  std::mt19937_64 rng(0x347000349ULL);
  for (int trial = 0; trial < 2000; ++trial) {
    const size_t prompt_len = 1 + (rng() % 16384);
    const size_t range_start = rng() % prompt_len;
    const size_t range_end = range_start + 1 + (rng() % (prompt_len - range_start));
    const int shared = (rng() % 3 == 0) ? 0 : int(rng() % (prompt_len + 128));
    const size_t shared_min = (rng() % 2 == 0) ? 64 : 256;
    const int interval_mult = int(rng() % 32);
    const int interval = (rng() % 3 == 0) ? 0 : (interval_mult * 64);
    const size_t min_tail = (rng() % 2 == 0) ? 0 : 8;
    const bool exact = (rng() % 8 == 0);
    const bool bypass = (rng() % 8 == 1);
    const bool allow_end = (rng() % 2 == 0);

    std::vector<int> bps;
    const size_t n_bps = rng() % 24;
    for (size_t i = 0; i < n_bps; ++i) {
      bps.push_back(int(rng() % (prompt_len + 256)));
    }

    std::vector<ImageSpanDesc> imgs;
    const size_t n_imgs = rng() % 5;
    for (size_t i = 0; i < n_imgs; ++i) {
      const int start = int(rng() % prompt_len);
      const int len = 1 + int(rng() % 512);
      imgs.push_back(MakeImg(start, std::min(int(prompt_len), start + len)));
    }

    PrefillCheckpointPlan p;
    p.range_start = range_start;
    p.range_end = range_end;
    p.prompt_len = prompt_len;
    p.shared_prefix_tokens = shared;
    p.shared_min_tokens = shared_min;
    p.cache_breakpoints = bps;
    p.periodic_interval = interval;
    p.images = imgs;
    p.min_tail_rows = min_tail;
    p.exact_mode = exact;
    p.cache_control = bypass ? "bypass" : "auto";
    p.allow_range_end = allow_end;

    const auto cuts = CollectPrefillCheckpoints(p);
    if (exact || bypass) {
      assert(cuts.empty());
      continue;
    }
    for (size_t i = 0; i < cuts.size(); ++i) {
      const size_t c = cuts[i];
      // Strictly ascending & deduplicated.
      if (i > 0) assert(cuts[i - 1] < c);
      // Grid aligned & non-zero.
      assert(c >= kPrefillCheckpointGrid && (c % kPrefillCheckpointGrid) == 0);
      // Strictly inside prefill range and strictly < prompt_len.
      assert(c > range_start);
      assert(allow_end ? (c <= range_end) : (c < range_end));
      assert(c < prompt_len);
      // Tail invariant.
      if (min_tail > 0) assert(prompt_len - c > min_tail);
      // Never straddles any image span.
      for (const auto& img : imgs) {
        if (img.offset >= 0 && img.end > img.offset) {
          assert(!(size_t(img.offset) < c && c < size_t(img.end)));
        }
      }
    }
  }
}

void TestSizeMaxWrapSafety() {
  const size_t kMax = std::numeric_limits<size_t>::max();
  // L3: AlignSafeCheckpointPos must not wrap when prompt_len - min_tail_rows <= 1 or prompt_len <= min_tail_rows.
  assert(AlignSafeCheckpointPos(128, 0, kMax, {}, /*prompt_len=*/8, /*min_tail_rows=*/8) == 0);
  assert(AlignSafeCheckpointPos(128, 0, kMax, {}, /*prompt_len=*/9, /*min_tail_rows=*/8) == 0);
  assert(AlignSafeCheckpointPos(128, 0, kMax, {}, /*prompt_len=*/4, /*min_tail_rows=*/8) == 0);
  assert(AlignSafeCheckpointPos(128, 0, kMax, {}, /*prompt_len=*/1000, /*min_tail_rows=*/kMax) == 0);
  // L3: CollectPrefillCheckpoints periodic loop must not wrap near SIZE_MAX.
  PrefillCheckpointPlan p;
  p.range_start = kMax - 64;
  p.range_end = kMax;
  p.prompt_len = kMax;
  p.periodic_interval = 128;
  p.allow_range_end = true;
  assert(CollectPrefillCheckpoints(p).empty());
  p.range_start = kMax - 256;
  const auto near_max = CollectPrefillCheckpoints(p);
  for (const size_t c : near_max) {
    assert(c > p.range_start && c < p.prompt_len && (c % 128) == 0);
  }
}

}  // namespace

int main() {
  TestIntervalValidation();
  TestAlignSafeCheckpointPos();
  TestCollectPrefillCheckpoints();
  TestParseCacheBreakpointsAndBudgetWarning();
  TestTouchCheckpointLruAndPruneOrphaned();
  TestRandomizedProperty();
  TestSizeMaxWrapSafety();
  std::puts("prefill_checkpoints_test: PASS");
  return 0;
}
