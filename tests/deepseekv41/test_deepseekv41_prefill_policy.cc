// Host tests for the DeepSeek-V4.1 prefill dispatch rules (prefill_policy.h): the packed 128-row projection must
// cover every K=5 and K=6 dense projection of the 1214 pack, and CRUCIBLE_EXACT=1 must keep the GEMV order.
#include "../../engine/model/deepseekv41/geometry.h"
#include "../../engine/model/deepseekv41/prefill_policy.h"
#include "../../engine/model/deepseekv41/moe_widths.h"

#include <cstdint>
#include <cstdio>
#include <random>
#include <set>
#include <vector>

using namespace crucible::deepseekv41;

static int g_failures = 0;

#define CHECK(cond)                                                        \
  do {                                                                     \
    if (!(cond)) {                                                         \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      ++g_failures;                                                        \
    }                                                                      \
  } while (0)

struct Projection {
  const char* name;
  int in_dim;
  int out_dim;
};

static void TestCoalescedExactMoe() {
  for (int k : {1, 15, 2, 25, 3, 35, 4, 5, 6, 7, 8}) {
    for (int slots : {0, 1, 6, 36, 1536, 65535, 65536}) {
      const bool use = Dsv41MoeWidths::FastWidth(k) && slots > 0 && slots <= 65535;
      CHECK(Dsv41MoeWidths::CoalescedExact(k, slots, 5120, 2304) == use);
      CHECK(!Dsv41MoeWidths::CoalescedExact(k, slots, 5119, 2304));
      CHECK(!Dsv41MoeWidths::CoalescedExact(k, slots, 5120, 2303));
    }
  }
}

static void TestExactRowTiles() {
  for (int k : {5, 6}) {
    for (int rows : {0, 1, 5, 6, 7, 11, 12, 13, 128, 256, 4096, 6 * 65535, 6 * 65535 + 1}) {
      const int tiles = Dsv41ExactRowTiles(true, rows, k, 5120, 2304);
      CHECK(tiles == (rows > 6 && rows <= 6 * 65535 ? (rows + 5) / 6 : 0));
      CHECK(Dsv41ExactRowTiles(false, rows, k, 5120, 2304) == 0);
    }
    CHECK(Dsv41ExactRowTiles(true, 256, k, 4096, 1024) == 43);
    CHECK(Dsv41ExactRowTiles(true, 256, k, 4095, 1024) == 0);
    CHECK(Dsv41ExactRowTiles(true, 256, k, 4096, 1023) == 0);
  }
  for (int k : {0, 1, 15, 2, 25, 3, 35, 4, 7, 8}) CHECK(Dsv41ExactRowTiles(true, 256, k, 4096, 1024) == 0);
}

static void TestPackedWidths() {
  CHECK(Dsv41PackedDenseWidth(5));
  CHECK(Dsv41PackedDenseWidth(6));
  for (int k : {-1, 0, 1, 15, 2, 25, 3, 35, 4, 7, 8}) CHECK(!Dsv41PackedDenseWidth(k));
}

// The ten K=6 dense projection types of the 1214 pack and the K=5 query up projection.
static void TestFlashProjections() {
  constexpr auto g = kDeepseekV41Flash;
  const Projection projections[] = {
      {"wq_a", g.hidden_size, g.q_lora_rank},
      {"wq_b", g.q_lora_rank, g.num_attention_heads * g.head_dim},
      {"wkv", g.hidden_size, g.head_dim},
      {"wo_b", g.OTotalRank(), g.hidden_size},
      {"shared.w1", g.hidden_size, g.moe_intermediate_size * g.n_shared_experts},
      {"shared.w3", g.hidden_size, g.moe_intermediate_size * g.n_shared_experts},
      {"shared.w2", g.moe_intermediate_size * g.n_shared_experts, g.hidden_size},
      {"compressor.wkv", g.hidden_size, 2 * g.head_dim},
      {"compressor.wgate", g.hidden_size, 2 * g.head_dim},
      {"indexer.wq_b", g.q_lora_rank, g.index_n_heads * g.index_head_dim},
  };
  for (const auto& p : projections) {
    for (int k : {5, 6}) {
      for (int rows : {64, 1920, 2048, 4096}) {
        const bool packed = Dsv41UsePackedDense(false, rows, true, k, false, p.in_dim, p.out_dim);
        if (!packed) std::fprintf(stderr, "  %s K=%d rows=%d not packed\n", p.name, k, rows);
        CHECK(packed);
        CHECK(!Dsv41UsePackedDense(true, rows, true, k, false, p.in_dim, p.out_dim));
      }
      CHECK(!Dsv41UsePackedDense(false, 63, true, k, false, p.in_dim, p.out_dim));
      CHECK(!Dsv41UsePackedDense(false, 4096, false, k, false, p.in_dim, p.out_dim));
    }
  }
  for (int rows : {64, 2048, 4096}) {
    CHECK(Dsv41UsePackedWoA(false, true, rows, 6, g.OGroupInDim()));
    CHECK(Dsv41UsePackedWoA(false, true, rows, 5, g.OGroupInDim()));
    CHECK(!Dsv41UsePackedWoA(true, true, rows, 6, g.OGroupInDim()));
    CHECK(!Dsv41UsePackedWoA(false, false, rows, 6, g.OGroupInDim()));
    CHECK(!Dsv41UsePackedWoA(false, true, rows, 4, g.OGroupInDim()));
  }
  CHECK(!Dsv41UsePackedWoA(false, true, 63, 6, g.OGroupInDim()));
}

static void TestShapeLimits() {
  CHECK(!Dsv41UsePackedDense(false, 128, true, 6, false, 5120 + 64, 1024));
  CHECK(!Dsv41UsePackedDense(false, 128, true, 6, false, 5120, 1024 + 64));
  // 2^31 bytes of FP16 activations is the largest packed buffer the 32-bit offsets reach.
  CHECK(Dsv41PackedBytesFit(4096, 1 << 18));
  CHECK(!Dsv41PackedBytesFit(4096, (1 << 18) + 128));
  CHECK(!Dsv41PackedBytesFit(0, 128));
  CHECK(!Dsv41PackedBytesFit(128, 0));
  // F16 dense weights take the packed path independent of the EXL3 width.
  CHECK(Dsv41UsePackedDense(false, 64, true, -1, true, 1024, 1024));
}

// Fixed-seed property check against the rule written out once more, over random shapes and widths.
static void TestPolicyProperty() {
  std::mt19937 rng(20261217);
  const int widths[] = {-1, 1, 15, 2, 25, 3, 35, 4, 5, 6, 7, 8};
  for (int i = 0; i < 20000; ++i) {
    const bool exact = rng() % 4 == 0;
    const bool scratch = rng() % 8 != 0;
    const bool f16 = rng() % 6 == 0;
    const int k = widths[rng() % 12];
    const int rows = static_cast<int>(rng() % 5000);
    const int in_dim = 64 * static_cast<int>(1 + rng() % 160);
    const int out_dim = 64 * static_cast<int>(1 + rng() % 160);
    const bool expect = !exact && rows >= 64 && scratch && (k == 5 || k == 6 || f16) && in_dim % 128 == 0 &&
                        out_dim % 128 == 0 && uint64_t(rows) * uint64_t(in_dim) * 2u <= (uint64_t{1} << 31);
    CHECK(Dsv41UsePackedDense(exact, rows, scratch, k, f16, in_dim, out_dim) == expect);
  }
}

// The MoE tile height follows the silicon table at the prefill grids of interest (384 experts, top-6).
static void TestRouteHeight() {
  constexpr auto g = kDeepseekV41Flash;
  const int experts = g.n_routed_experts, topk = g.num_experts_per_tok;
  struct Grid { int rows, height; };
  for (const Grid grid : {Grid{1920, 32}, Grid{2047, 32}, Grid{2048, 128}, Grid{2560, 128}, Grid{3072, 128},
                          Grid{4096, 128}}) {
    CHECK(Dsv41RouteHeightFor(true, grid.rows * topk, experts) == grid.height);
    CHECK(Dsv41RouteHeightFor(false, grid.rows * topk, experts) == kDsv41RouteRowsSmall);
  }
  // Same rule as v0.45.1 (slots >= 32 * experts) for every slot count around the switch point.
  for (int slots = 0; slots < 40000; slots += 7) {
    const int old_rule = slots >= 32 * experts ? 128 : 32;
    CHECK(Dsv41RouteHeightFor(true, slots, experts) == old_rule);
  }
}

static void TestMixedWidths() {
  // A short prompt and its suffix must keep FP32 expert reductions until a mixed tile fits.
  const Dsv41MoeWidths mixed{1, 2, (1ull << 1) | (1ull << 15), (1ull << 2) | (1ull << 25)};
  const Dsv41MoeWidths uniform_k{1, 2};
  for (int rows : {1, 7, 8, 9, 10, 14, 31, 32, 63, 64, 96, 4096}) {
    CHECK(mixed.UseGrouped(rows) == (rows >= 32));
    CHECK(uniform_k.UseGrouped(rows) == (rows > 8));
    CHECK(!Dsv41MoeWidths{}.UseGrouped(rows));
  }

  struct Mat { int exl3_k; };
  struct Expert { Mat w1, w2, w3; };
  constexpr int codes[] = {1, 15, 2, 25, 3, 35, 4};
  std::mt19937 rng(89);
  std::vector<Expert> experts;
  CHECK(!Dsv41MoeWidths::Detect(experts).Grouped());
  for (int up : codes) for (int down : codes) {
    experts.assign(384, Expert{{up}, {down}, {up}});
    auto uniform = Dsv41MoeWidths::Detect(experts);
    CHECK(!uniform.Mixed() && uniform.Grouped() && uniform.gate_up == up && uniform.down == down);
    for (int i = 0; i < 10; ++i) {
      experts[rng() % experts.size()] = {{codes[rng() % 7]}, {codes[rng() % 7]}, {codes[rng() % 7]}};
      const auto widths = Dsv41MoeWidths::Detect(experts);
      CHECK(widths.Fast() && widths.Grouped());
      for (bool is_down : {false, true}) {
        std::set<int> want, seen;
        for (const auto& ex : experts) {
          want.insert(is_down ? ex.w2.exl3_k : ex.w1.exl3_k);
          if (!is_down) want.insert(ex.w3.exl3_k);
        }
        widths.Each(is_down, [&](int k) { CHECK(seen.insert(k).second); });
        CHECK(want == seen);
      }
    }
  }
  experts.front().w1.exl3_k = 6;
  CHECK(!Dsv41MoeWidths::Detect(experts).Grouped());
  experts.front().w1.exl3_k = -2;
  CHECK(!Dsv41MoeWidths::Detect(experts).Fast());
}

// A batch of 7 to 63 rows streams each weight tile once for up to 32 rows. CRUCIBLE_EXACT=1 never takes this path.
static void TestWideDecode() {
  constexpr auto g = kDeepseekV41Flash;
  for (int rows = 0; rows <= 80; ++rows) {
    const bool wide = rows >= 7 && rows <= 63;
    for (int k : {4, 5, 6}) {
      CHECK(Dsv41UseWideExl3(false, rows, k, g.hidden_size, g.q_lora_rank) == wide);
      CHECK(Dsv41UseWideExl3(false, rows, k, g.hidden_size, 129280) == wide);
      CHECK(!Dsv41UseWideExl3(true, rows, k, g.hidden_size, g.q_lora_rank));
      CHECK(!Dsv41UseWideExl3(false, rows, k, g.hidden_size + 64, g.q_lora_rank));
      CHECK(!Dsv41UseWideExl3(false, rows, k, g.hidden_size, g.q_lora_rank + 64));
    }
    for (int k : {-1, 0, 1, 15, 2, 25, 3, 35, 7, 8}) CHECK(!Dsv41UseWideExl3(false, rows, k, 5120, 1280));
    // The Engram projection gains from two rows. The router has too few columns to fill the GPU.
    CHECK(Dsv41UseWideF16(false, rows, true, true, 6144, 25600) == (rows >= 2 && rows <= 63));
    CHECK(!Dsv41UseWideF16(true, rows, true, true, 6144, 25600));
    CHECK(!Dsv41UseWideF16(false, rows, false, true, 6144, 25600));
    CHECK(!Dsv41UseWideF16(false, rows, true, true, 5120, 384));
    CHECK(!Dsv41UseWideF16(false, rows, true, true, 6144 + 32, 25600));
    // The vision aligner takes FP32 activations, which an FP16 input copy would round.
    CHECK(!Dsv41UseWideF16(false, rows, true, false, 9216, 5120));
    // Every strip stays on the wide path, so a row has the same reduction order in every batch.
    if (wide) {
      const int strip = Dsv41WideStripRows(rows);
      CHECK(strip <= kDsv41WideTileRows && strip * 2 >= rows);
      for (int r0 = 0; r0 < rows; r0 += strip) CHECK(std::min(strip, rows - r0) >= kDsv41WideMinRows);
    }
    CHECK(Dsv41UseWideMoe(false, true, rows, 256) == (rows >= 9 && rows <= 63));
    CHECK(!Dsv41UseWideMoe(true, true, rows, 256) && !Dsv41UseWideMoe(false, false, rows, 256));
  }
  // The group kernel holds one table entry for each expert id.
  CHECK(Dsv41UseWideMoe(false, true, 24, kDsv41GroupExperts));
  CHECK(!Dsv41UseWideMoe(false, true, 24, kDsv41GroupExperts + 1));
  // No row count falls between the wide path and the packed prefill path.
  CHECK(Dsv41UsePackedDense(false, 64, true, 6, false, 5120, 1280));
  // 63 rows of six experts fit the shared-memory tables of the group kernel.
  CHECK((kDsv41PackedMinRows - 1) * g.num_experts_per_tok <= kDsv41GroupSlots);
  CHECK(g.n_routed_experts <= kDsv41GroupExperts);
}

int main() {
  TestWideDecode();
  TestMixedWidths();
  TestPackedWidths();
  TestExactRowTiles();
  TestCoalescedExactMoe();
  TestFlashProjections();
  TestShapeLimits();
  TestPolicyProperty();
  TestRouteHeight();
  if (g_failures != 0) {
    std::fprintf(stderr, "deepseekv41_prefill_policy_test: %d failure(s)\n", g_failures);
    return 1;
  }
  std::printf("deepseekv41_prefill_policy_test: PASS\n");
  return 0;
}
