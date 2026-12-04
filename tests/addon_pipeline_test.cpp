// Pure C++20 host unit tests for AddonPipeline (zero HIP dependency).
#include "../engine/runtime/addon_pipeline.h"
#include "../engine/runtime/ablate_request.h"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace crucible;

AddonSet::Spec SpecOf(int loop_passes = 0, std::string loop_id = "", bool ablate = false,
                      std::string ablate_id = "", std::vector<std::string> lora_ids = {},
                      std::vector<std::string> steer_ids = {}) {
  AddonSet::Spec s;
  s.loop_passes = loop_passes;
  s.loop_id = std::move(loop_id);
  s.ablate = ablate;
  s.ablate_id = std::move(ablate_id);
  s.lora_ids = std::move(lora_ids);
  s.steer_ids = std::move(steer_ids);
  return s;
}

StateTenant LoopedTenantReference(const StateTenant& tenant, int loop_passes) {
  if (loop_passes <= 0) return tenant;
  const std::string tag = "crucible-loop-request-v1:" + std::to_string(loop_passes);
  Sha256 sha;
  sha.Update(reinterpret_cast<const uint8_t*>(tag.data()), tag.size());
  sha.Update(tenant.data(), tenant.size());
  return sha.Digest();
}

StateTenant MakeTenant(uint8_t seed) {
  StateTenant t{};
  for (size_t i = 0; i < t.size(); ++i) t[i] = static_cast<uint8_t>(seed + i * 7u);
  return t;
}

void TestCanonicalAddonSet() {
  const AddonSet stock = AddonSet::Stock();
  assert(stock.IsStock());
  assert(!stock.HasLoop());
  assert(!stock.HasAblate());
  assert(!stock.HasLora());
  assert(!stock.HasSteer());
  assert(stock.CanonicalString() == "stock");

  // Order-independence and deduplication of lora_ids and steer_ids.
  AddonSet a = AddonSet::Make(SpecOf(4, "loop-v2", true, "heretic-4.05", {"coding", "math", "coding"},
                                     {"concise", "calm", "concise"}));
  AddonSet b = AddonSet::Make(
      SpecOf(4, "loop-v2", true, "heretic-4.05", {"math", "coding"}, {"calm", "concise"}));
  assert(a == b);
  assert(a.CanonicalString() == b.CanonicalString());
  assert(a.lora_ids().size() == 2 && a.lora_ids()[0] == "coding" && a.lora_ids()[1] == "math");
  assert(a.steer_ids().size() == 2 && a.steer_ids()[0] == "calm" && a.steer_ids()[1] == "concise");
  assert(a.IsLoopedRecurrent());
  assert(a.ExtraLoopPasses() == 3);

  auto expect_throw = [](auto fn) {
    bool threw = false;
    try {
      fn();
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    assert(threw);
  };
  expect_throw([] { AddonSet::Make(SpecOf(-1)); });
  expect_throw([] { AddonSet::Make(SpecOf(9)); });
  expect_throw([] { AddonSet::Make(SpecOf(0, "x")); });
  expect_throw([] { AddonSet::Make(SpecOf(0, "", false, "heretic")); });
  expect_throw([] { AddonSet::Make(SpecOf(0, "", false, "", {"bad|id"})); });
  expect_throw([] { AddonSet::Make(SpecOf(0, "", false, "", {}, {""})); });
}

void TestTenantIsolationAndCompatibility() {
  const StateTenant base0 = kLocalTenant;
  const StateTenant base1 = MakeTenant(0x2A);

  // 1. Stock preserves base tenant verbatim.
  assert(DeriveAddonTenant(base0, AddonSet::Stock()) == base0);
  assert(DeriveAddonTenant(base1, AddonSet::Stock()) == base1);

  // 2. Default unnamed ablate-only matches existing AblatedTenant() bit-for-bit.
  const AddonSet ablate_default = AddonSet::Make(SpecOf(0, "", true));
  assert(DeriveAddonTenant(base0, ablate_default) == AblatedTenant(base0));
  assert(DeriveAddonTenant(base1, ablate_default) == AblatedTenant(base1));

  // 3. Default unnamed loop-only (T=1..8) matches existing LoopedTenant() bit-for-bit.
  for (int t = 1; t <= 8; ++t) {
    const AddonSet loop_only = AddonSet::Make(SpecOf(t));
    assert(DeriveAddonTenant(base0, loop_only) == LoopedTenantReference(base0, t));
    assert(DeriveAddonTenant(base1, loop_only) == LoopedTenantReference(base1, t));
  }

  // 4. Exhaustive pairwise distinctness across stock, ablate, loop T=1..8, combined, named, LoRA, steer.
  std::vector<AddonSet> variants = {
      AddonSet::Stock(),
      ablate_default,
      AddonSet::Make(SpecOf(0, "", true, "heretic-4.05")),
      AddonSet::Make(SpecOf(0, "", true, "heretic-3.05")),
      AddonSet::Make(SpecOf(0, "", false, "", {"coding"})),
      AddonSet::Make(SpecOf(0, "", false, "", {}, {"concise"})),
      AddonSet::Make(SpecOf(0, "", true, "", {"coding"})),
  };
  for (int t = 1; t <= 8; ++t) {
    variants.push_back(AddonSet::Make(SpecOf(t)));
    variants.push_back(AddonSet::Make(SpecOf(t, "", true)));
    variants.push_back(AddonSet::Make(SpecOf(t, "loop-v2", true, "heretic")));
  }

  std::set<StateTenant> seen_base0;
  std::set<StateTenant> seen_base1;
  for (const AddonSet& v : variants) {
    const StateTenant d0 = DeriveAddonTenant(base0, v);
    const StateTenant d1 = DeriveAddonTenant(base1, v);
    assert(d0 != d1);
    assert(seen_base0.insert(d0).second);
    assert(seen_base1.insert(d1).second);
  }
  assert(seen_base0.size() == variants.size());
}

void TestZeroCostHooksAndLoopedSchedule() {
  const AddonPipeline stock = AddonPipeline::Compile(AddonSet::Stock());
  assert(stock.IsStockFastPath());
  assert(stock.layer_schedule().IsZeroCost());
  assert(stock.lora_delta().IsZeroCost());
  assert(stock.residual_hook().IsZeroCost());
  assert(stock.layer_schedule().TotalLogicalSteps() == 48);
  const auto stock_steps = stock.layer_schedule().BuildSteps();
  assert(stock_steps.size() == 48);
  for (int l = 0; l < 48; ++l) {
    assert(stock_steps[l].physical_layer == l);
    assert(stock_steps[l].pass == 0);
    assert(stock_steps[l].state_layer == l);
    assert(!stock_steps[l].mixer_before && !stock_steps[l].coda_lora_active);
  }

  for (int t = 2; t <= 8; ++t) {
    const AddonSet loop_abl = AddonSet::Make(SpecOf(t, "", true, "heretic"));
    const AddonPipeline pipe = AddonPipeline::Compile(loop_abl);
    assert(!pipe.IsStockFastPath());
    assert(!pipe.layer_schedule().IsZeroCost());
    assert(!pipe.lora_delta().IsZeroCost());
    assert(pipe.lora_delta().AppliesTo(kLoraSiteCore));
    assert(pipe.lora_delta().AppliesTo(kLoraSiteCoda));
    assert(!pipe.residual_hook().IsZeroCost());
    assert(pipe.residual_hook().ablate && pipe.residual_hook().ablate_id == "heretic");

    const int expected_steps = 48 + (t - 1) * 16;
    assert(pipe.layer_schedule().TotalLogicalSteps() == expected_steps);
    const auto steps = pipe.layer_schedule().BuildSteps();
    assert(static_cast<int>(steps.size()) == expected_steps);

    int anchors = 0, ws_entries = 0, post_cores = 0, mixers = 0, coda_steps = 0;
    std::set<int> extra_state_layers;
    for (const LayerStep& s : steps) {
      if (s.save_anchor_before) ++anchors;
      if (s.ws_entry_before) ++ws_entries;
      if (s.post_core_after) ++post_cores;
      if (s.mixer_before) ++mixers;
      if (s.coda_lora_active) ++coda_steps;
      if (s.pass > 0) {
        assert(s.state_layer >= kAddonLoopStateBase);
        assert(s.physical_layer >= 16 && s.physical_layer < 32);
        assert(extra_state_layers.insert(s.state_layer).second);
      } else {
        assert(s.state_layer == s.physical_layer);
      }
    }
    assert(anchors == 1);
    assert(ws_entries == t - 1);
    assert(post_cores == 1);
    assert(mixers == (t - 1) * 16);
    assert(coda_steps == 16);
    assert(static_cast<int>(extra_state_layers.size()) == (t - 1) * 16);
  }

  const AddonPipeline coda = AddonPipeline::Compile(AddonSet::Make(SpecOf(1)));
  assert(coda.layer_schedule().TotalLogicalSteps() == 48);
  const auto coda_steps = coda.layer_schedule().BuildSteps();
  assert(coda_steps.size() == 48);
  for (int l = 0; l < 48; ++l) {
    assert(coda_steps[l].pass == 0 && !coda_steps[l].mixer_before);
    assert(coda_steps[l].coda_lora_active == (l >= 32));
  }
}

void TestMixedBatchMicroBucketing() {
  const StateTenant t0 = MakeTenant(1);
  const StateTenant t1 = MakeTenant(2);
  const AddonSet stock = AddonSet::Stock();
  const AddonSet abl = AddonSet::Make(SpecOf(0, "", true));
  const AddonSet loop2 = AddonSet::Make(SpecOf(2));
  const AddonSet loop4 = AddonSet::Make(SpecOf(4));
  const AddonSet loop4_abl = AddonSet::Make(SpecOf(4, "", true));

  std::vector<BatchSlotAddon> batch = {
      {10, 2, t0, loop4},
      {11, 3, t0, stock},
      {12, 1, t1, abl},
      {13, 2, t1, stock},
      {14, 2, t0, loop2},
      {15, 1, t1, loop4_abl},
  };

  BucketPlannerOptions strict_opts;
  strict_opts.max_rows_per_bucket = 16;
  strict_opts.allow_masked_ablate_with_stock = false;

  const auto strict_buckets = PlanAddonBuckets(batch, strict_opts);
  assert(strict_buckets.size() == 5);
  assert(strict_buckets[0].stock_fast_path);
  assert(strict_buckets[0].loop_passes == 0);
  assert(strict_buckets[0].total_rows == 5);
  assert(strict_buckets[0].slot_ids == (std::vector<int>{11, 13}));
  assert(strict_buckets[0].stock_row_mask == 0b11111ULL);
  assert(strict_buckets[0].ablate_row_mask == 0ULL);
  assert(strict_buckets[0].pipeline.IsStockFastPath());

  for (size_t i = 1; i < strict_buckets.size(); ++i) {
    assert(!strict_buckets[i].stock_fast_path);
  }
  assert(strict_buckets[1].loop_passes == 0 && strict_buckets[1].ablate_row_mask == 0b1ULL);
  assert(strict_buckets[2].loop_passes == 2 && strict_buckets[2].slot_ids == (std::vector<int>{14}));
  assert(strict_buckets[3].loop_passes == 4 && strict_buckets[3].slot_ids == (std::vector<int>{10}));
  assert(strict_buckets[4].loop_passes == 4 && strict_buckets[4].slot_ids == (std::vector<int>{15}));

  BucketPlannerOptions masked_opts;
  masked_opts.max_rows_per_bucket = 16;
  masked_opts.allow_masked_ablate_with_stock = true;
  const auto masked_buckets = PlanAddonBuckets(batch, masked_opts);
  assert(masked_buckets.size() == 4);
  assert(!masked_buckets[0].stock_fast_path);
  assert(masked_buckets[0].loop_passes == 0);
  assert(masked_buckets[0].total_rows == 6);
  assert(masked_buckets[0].slot_ids == (std::vector<int>{11, 12, 13}));
  assert(masked_buckets[0].stock_row_mask == 0b110111ULL);
  assert(masked_buckets[0].ablate_row_mask == 0b001000ULL);
  assert(masked_buckets[0].pipeline.residual_hook().active);

  BucketPlannerOptions cap_opts;
  cap_opts.max_rows_per_bucket = 8;
  cap_opts.allow_masked_ablate_with_stock = false;
  const auto capped = PlanAddonBuckets(
      {
          {1, 4, t0, stock},
          {2, 4, t0, stock},
          {3, 4, t0, stock},
      },
      cap_opts);
  assert(capped.size() == 2);
  assert(capped[0].total_rows == 8 && capped[0].stock_fast_path);
  assert(capped[1].total_rows == 4 && capped[1].stock_fast_path);

  // HIGH-2 regression: max_rows_per_bucket == 0 is truly unlimited for non-masked buckets.
  BucketPlannerOptions unlimited_opts;
  unlimited_opts.max_rows_per_bucket = 0;
  unlimited_opts.allow_masked_ablate_with_stock = false;
  std::vector<BatchSlotAddon> many_stock;
  for (int i = 0; i < 80; ++i) many_stock.push_back({i, 1, t0, stock});
  const auto unlim = PlanAddonBuckets(many_stock, unlimited_opts);
  assert(unlim.size() == 1 && unlim[0].total_rows == 80 && unlim[0].stock_fast_path);

  // HIGH-2 regression: masked ablate bucket rejects single slot with > 64 rows instead of truncating mask.
  BucketPlannerOptions masked_big;
  masked_big.max_rows_per_bucket = 128;
  masked_big.allow_masked_ablate_with_stock = true;
  bool threw_mask_overflow = false;
  try {
    (void)PlanAddonBuckets({{1, 70, t0, abl}}, masked_big);
  } catch (const std::invalid_argument&) {
    threw_mask_overflow = true;
  }
  assert(threw_mask_overflow);

  // MED-4 regression: n_layers > kAddonLoopStateBase with active loop throws instead of colliding.
  LayerScheduleHook bad_sched;
  bad_sched.active = true;
  bad_sched.loop_passes = 2;
  bad_sched.n_layers = 80;
  bad_sched.core_start = 8;
  bad_sched.core_end = 72;
  bool threw_layer_collision = false;
  try {
    (void)bad_sched.BuildSteps();
  } catch (const std::invalid_argument&) {
    threw_layer_collision = true;
  }
  assert(threw_layer_collision);
}

void TestRandomizedBatchInvariants() {
  uint64_t rng = 0x9E3779B97F4A7C15ULL;
  auto next = [&]() -> uint64_t {
    rng ^= rng >> 12;
    rng ^= rng << 25;
    rng ^= rng >> 27;
    return rng * 2685821657736338717ULL;
  };

  for (int trial = 0; trial < 200; ++trial) {
    const int n_slots = 1 + static_cast<int>(next() % 12);
    std::vector<BatchSlotAddon> slots;
    int total_in_rows = 0;
    for (int i = 0; i < n_slots; ++i) {
      const int rows = 1 + static_cast<int>(next() % 4);
      const int lp = static_cast<int>(next() % 9);  // 0..8
      const bool abl = (next() & 1ULL) != 0;
      const bool has_lora = (next() % 5) == 0;
      const std::vector<std::string> loras = has_lora ? std::vector<std::string>{"code"} : std::vector<std::string>{};
      slots.push_back({i, rows, MakeTenant(static_cast<uint8_t>(next() & 3u)),
                       AddonSet::Make(SpecOf(lp, "", abl, "", loras))});
      total_in_rows += rows;
    }

    for (bool allow_masked : {false, true}) {
      BucketPlannerOptions opts;
      opts.max_rows_per_bucket = 16;
      opts.allow_masked_ablate_with_stock = allow_masked;
      const auto buckets = PlanAddonBuckets(slots, opts);

      int total_out_rows = 0;
      std::set<int> seen_slots;
      for (const AddonBucket& b : buckets) {
        assert(b.total_rows > 0 && b.total_rows <= 16);
        assert(b.slot_ids.size() == b.derived_tenants.size());
        total_out_rows += b.total_rows;
        // Every row bit in [0..total_rows) is classified as either stock or ablated, never both.
        const uint64_t expected_mask = (uint64_t{1} << b.total_rows) - 1ULL;
        assert((b.stock_row_mask & b.ablate_row_mask) == 0ULL);
        assert((b.stock_row_mask | b.ablate_row_mask) == expected_mask);
        if (b.stock_fast_path) {
          assert(b.loop_passes == 0 && b.ablate_row_mask == 0ULL && b.pipeline.IsStockFastPath());
        }
        for (int sid : b.slot_ids) {
          assert(seen_slots.insert(sid).second);
          assert(slots[sid].addons.loop_passes() == b.loop_passes);
        }
      }
      assert(total_out_rows == total_in_rows);
      assert(static_cast<int>(seen_slots.size()) == n_slots);
    }
  }
}

}  // namespace

int main() {
  TestCanonicalAddonSet();
  TestTenantIsolationAndCompatibility();
  TestZeroCostHooksAndLoopedSchedule();
  TestMixedBatchMicroBucketing();
  TestRandomizedBatchInvariants();
  std::printf("addon_pipeline_test passed\n");
  return 0;
}
