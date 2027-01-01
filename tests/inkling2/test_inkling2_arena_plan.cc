// Pure host C++20 unit test for Inkling 2 Mini/Tiny 3-arena planner, workspace/state sizing,
// EXL3 tile repacking, and Round 1 overflow/bounds regression checks.
#include "../../engine/model/inkling2/arena_plan.h"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <vector>

using namespace crucible::inkling2;

template <class Exc, class Fn>
static void AssertThrows(Fn&& fn) {
  bool threw = false;
  try {
    fn();
  } catch (const Exc&) {
    threw = true;
  }
  assert(threw);
}

static void TestMiniExl3Plan() {
  const auto plan = PlanInkling2Exl3Arenas(kInkling2Mini, /*attn_k=*/8, /*head_k=*/6, /*moe_k=*/4,
                                          /*embed_k=*/6, /*unembed_padded_vocab=*/201088);
  assert(plan.arena0_moe_layers.size() == 24);
  assert(plan.AllocationCount() == 26);  // 24 MoE layer arenas + 1 attn/head + 1 small/embed
  for (size_t b : plan.arena0_moe_layers) {
    assert(b > 0 && (b % kGpuWeightAlign) == 0);
    assert(b > (400ULL << 20) && b < (500ULL << 20));
  }
  assert((plan.arena1_attn_head % kGpuWeightAlign) == 0);
  assert(plan.arena1_attn_head > (850ULL << 20) && plan.arena1_attn_head < (1400ULL << 20));
  assert((plan.arena2_small_embed % kGpuWeightAlign) == 0);
  assert(plan.arena2_small_embed > (300ULL << 20) && plan.arena2_small_embed < (700ULL << 20));
  assert(plan.TotalBytes() > (11ULL << 30) && plan.TotalBytes() < (14ULL << 30));
  std::printf("PASS: TestMiniExl3Plan (allocs=%zu, total=%.2f GiB, moe_layer=%.1f MiB, a1=%.1f MiB, a2=%.1f MiB)\n",
              plan.AllocationCount(), double(plan.TotalBytes()) / double(1ULL << 30),
              double(plan.arena0_moe_layers[0]) / double(1ULL << 20),
              double(plan.arena1_attn_head) / double(1ULL << 20),
              double(plan.arena2_small_embed) / double(1ULL << 20));
}

static void TestStaticLookahead() {
  // Model the device arena with addresses only. Its upload order differs from the consume order.
  struct Matrix {
    int in_dim, out_dim, k;
    const uint32_t* tiles;
    const uint16_t* suh;
    const uint16_t* svh;
    bool IsExl3() const { return k && tiles; }
  };
  struct Layer { Matrix wq, wk, wv, wo, gate_attn, wr; };
  constexpr auto g = kInkling2Mini;
  constexpr uintptr_t base = 0x100000;
  size_t used = 0;
  auto matrix = [&](int in, int out) {
    const auto* tiles = reinterpret_cast<const uint32_t*>(base + used);
    used += Exl3MatrixBytes(in, out, 6);
    return Matrix{in, out, 6, tiles, reinterpret_cast<const uint16_t*>(base + used - 2 * (in + out)),
                  reinterpret_cast<const uint16_t*>(base + used - 2 * out)};
  };
  std::vector<Layer> layers(g.layers);
  for (auto& l : layers) {
    l = {matrix(2304, 3072), matrix(2304, 1024), matrix(2304, 1024),
         matrix(3072, 2304), matrix(2304, 3072), matrix(2304, 384)};
  }
  auto plan = [&] { return PlanInkling2Lookahead(g, layers, reinterpret_cast<const uint8_t*>(base), used); };
  const auto spans = plan();
  assert(spans.size() == 48 * 6);
  size_t pos = 0, index = 0;
  for (const auto& step : g.BuildSchedule()) {
    const auto& l = layers[step.phys];
    for (const auto* m : {&l.wq, &l.wk, &l.wv, &l.wr, &l.gate_attn, &l.wo}) {
      const auto& span = spans[index++];
      assert(span.tiles == m->tiles && span.first == pos);
      assert(span.bytes == Exl3MatrixBytes(m->in_dim, m->out_dim, 6));
      pos += span.bytes;
    }
  }
  assert(pos == 48 * 20178688u);
  for (int i : {18, 30}) {
    assert(spans[6 * i].tiles == spans[6 * 6].tiles);
    assert(spans[6 * i].first > spans[6 * (i - 1)].first);
  }
  --used;
  assert(plan().empty());  // Last scale would leave the arena.
  ++used;
  layers[7].wo.svh = layers[7].wv.svh;
  assert(plan().empty());  // The helper needs contiguous tiles and scales.
  layers[7].wo = layers[6].wo;
  layers[7].wq.tiles = nullptr;
  assert(plan().empty());
}

static void TestTinyDensePlan() {
  const auto plan = PlanInkling2DenseArenas(kInkling2Tiny);
  assert(plan.arena0_moe_layers.size() == 8);
  assert(plan.AllocationCount() == 10);
  for (size_t b : plan.arena0_moe_layers) assert(b > 0 && (b % kGpuWeightAlign) == 0);
  assert(plan.arena1_attn_head > 0 && (plan.arena1_attn_head % kGpuWeightAlign) == 0);
  assert(plan.arena2_small_embed > 0 && (plan.arena2_small_embed % kGpuWeightAlign) == 0);
  std::printf("PASS: TestTinyDensePlan (allocs=%zu, total=%zu bytes)\n",
              plan.AllocationCount(), plan.TotalBytes());
}

static void TestRepackExl3Tiles() {
  constexpr int I = 128;
  constexpr int O = 256;
  for (int k : {2, 3, 4, 5, 6, 7, 8}) {
    const int A = I / 16;
    const int B = O / 16;
    const size_t T = size_t(8 * k);
    std::vector<uint32_t> src(size_t(A * B) * T);
    for (int a = 0; a < A; ++a) {
      for (int b = 0; b < B; ++b) {
        const size_t tile = size_t(a) * size_t(B) + size_t(b);
        for (size_t d = 0; d < T; ++d) {
          src[tile * T + d] = uint32_t((a << 20) | (b << 10) | int(d));
        }
      }
    }
    std::vector<uint32_t> dst(src.size(), 0u);
    RepackExl3TrellisToCrucible(reinterpret_cast<const uint8_t*>(src.data()), I, O, k, dst.data());
    for (int b = 0; b < B; ++b) {
      for (int a = 0; a < A; ++a) {
        const size_t tile = size_t(b) * size_t(A) + size_t(a);
        for (size_t d = 0; d < T; ++d) {
          const uint32_t want = uint32_t((a << 20) | (b << 10) | int(d));
          assert(dst[tile * T + d] == want);
        }
      }
    }
  }
  std::printf("PASS: TestRepackExl3Tiles (K=2..8)\n");
}

static void TestRound1OverflowAndBoundsRegressions() {
  // L1 / basic invalid EXL3 K and non-128 dims.
  AssertThrows<std::invalid_argument>([] { (void)Exl3MatrixBytes(128, 128, 1); });
  AssertThrows<std::invalid_argument>([] { (void)Exl3MatrixBytes(128, 128, 9); });
  AssertThrows<std::invalid_argument>([] { (void)Exl3MatrixBytes(144, 128, 4); });
  AssertThrows<std::invalid_argument>([] { (void)Exl3MatrixBytes(128, 144, 4); });

  // Checked byte arithmetic overflow.
  AssertThrows<std::overflow_error>([] { (void)CheckedAddBytes(std::numeric_limits<size_t>::max(), 1); });
  AssertThrows<std::overflow_error>([] { (void)CheckedMulBytes(std::numeric_limits<size_t>::max() / 2 + 1, 2); });

  // M4: LogicalApps() signed int32 overflow rejected in geometry.h::IsValid().
  {
    Inkling2Geometry g = kInkling2Tiny;
    g.loop_passes = 1000000000;
    assert(!g.IsValid());
    AssertThrows<std::invalid_argument>([&] { (void)PlanInkling2StateBytes(g, 16); });
  }

  // H1: signed int32 overflows in derived dimensions rejected by IsValid().
  {
    Inkling2Geometry g = kInkling2Tiny;
    g.q_heads = 65537;
    g.kv_heads = 1;
    g.head_dim = 65536;
    assert(!g.IsValid());
    AssertThrows<std::invalid_argument>([&] { (void)PlanInkling2Exl3Arenas(g, 8, 6, 4, 6); });
  }
  {
    Inkling2Geometry g = kInkling2Tiny;
    g.kv_heads = 100000;
    g.q_heads = 100000;
    g.sconv_kernel = 30000;
    assert(!g.IsValid());
  }
  {
    Inkling2Geometry g = kInkling2Tiny;
    g.moe_inter = 1500000000;
    assert(!g.IsValid());
  }

  // H1: negative embed_k, out-of-range embed_k, negative/undersized unembed_padded_vocab.
  AssertThrows<std::invalid_argument>([] { (void)PlanSmallEmbedArenaBytes(kInkling2Tiny, -5); });
  AssertThrows<std::invalid_argument>([] { (void)PlanSmallEmbedArenaBytes(kInkling2Tiny, 9); });
  AssertThrows<std::invalid_argument>([] { (void)PlanInkling2Exl3Arenas(kInkling2Mini, 8, 6, 4, -1); });
  AssertThrows<std::invalid_argument>([] { (void)PlanInkling2Exl3Arenas(kInkling2Mini, 8, 6, 4, 6, -128); });
  AssertThrows<std::invalid_argument>([] { (void)PlanInkling2Exl3Arenas(kInkling2Mini, 8, 6, 4, 6, 128); });

  // H1: unpadded_vocab near INT_MAX must not trigger UB in CheckedAlignUp/CheckedIntSize.
  {
    Inkling2Geometry g = kInkling2Mini;
    g.vocab = std::numeric_limits<int>::max();
    g.unpadded_vocab = std::numeric_limits<int>::max() - 10;
    assert(g.IsValid());
    AssertThrows<std::overflow_error>([&] { (void)PlanInkling2Exl3Arenas(g, 8, 6, 4, 6, 0); });
  }

  // H1: silent 64-bit size_t wraparound in dense arenas, state bytes, and workspace bytes must throw.
  {
    Inkling2Geometry g = kInkling2Tiny;
    g.hidden = 1 << 29;
    g.q_heads = 1 << 20;
    g.kv_heads = 1 << 20;
    g.head_dim = 1 << 10;  // q_dim = 2^30; q_dim * d = 2^59, * 4 * layers overflows size_t
    assert(g.IsValid());
    AssertThrows<std::overflow_error>([&] { (void)PlanInkling2DenseArenas(g); });
    AssertThrows<std::overflow_error>([&] { (void)PlanInkling2StateBytes(g, 1 << 30); });
    AssertThrows<std::overflow_error>([&] { (void)PlanInkling2WorkspaceBytes(g, 1 << 30); });
  }

  // H3: ws.max_io must include r_dim = q_heads * d_rel when d_rel > head_dim.
  {
    Inkling2Geometry g = kInkling2Tiny;
    g.hidden = 128;
    g.vocab = 128;
    g.unpadded_vocab = 128;
    g.q_heads = 16;
    g.kv_heads = 8;
    g.head_dim = 8;
    g.d_rel = 32;  // r_dim = 512 > q_dim = 128, d = 128
    assert(g.IsValid());
    const auto wp = PlanInkling2WorkspaceBytes(g, 4);
    assert(wp.max_io == 512);
    assert(wp.exl3_r == 4);
  }

  // Phase 4A R1-M2 regression: sizing ws.logits to max_logit_r (e.g. 17) instead of prefill_rows (4096)
  // saves > 3.0 GiB on kInkling2Mini, and invalid max_logit_r fails closed.
  {
    const auto wp_full = PlanInkling2WorkspaceBytes(kInkling2Mini, 4096, 4096);
    const auto wp_spec = PlanInkling2WorkspaceBytes(kInkling2Mini, 4096, 17);
    assert(wp_full.max_logit_rows == 4096);
    assert(wp_spec.max_logit_rows == 17);
    assert(wp_full.pool_bytes > wp_spec.pool_bytes);
    const size_t saved = wp_full.pool_bytes - wp_spec.pool_bytes;
    assert(saved > (3ULL << 30));  // ~3.28 GiB saved
    AssertThrows<std::invalid_argument>([] { (void)PlanInkling2WorkspaceBytes(kInkling2Mini, 64, -1); });
    AssertThrows<std::invalid_argument>([] { (void)PlanInkling2WorkspaceBytes(kInkling2Mini, 64, 65); });
  }

  std::printf("PASS: TestRound1OverflowAndBoundsRegressions\n");
}

static void TestPhaseRouteCapacity() {
  // The Rust fit uses the same pool sizes. Only the expert buffers grow with the routing limit.
  assert(PlanInkling2WorkspaceBytes(kInkling2Mini, 2048, 17).pool_bytes == 1094159872);
  assert(PlanInkling2WorkspaceBytes(kInkling2Mini, 256, 17).pool_bytes == 298910208);
  for (const auto& g : {kInkling2Mini, kInkling2Tiny}) {
    AssertThrows<std::invalid_argument>([&] { (void)g.WithRoute({g.MaxRouteK() + 1, true}); });
    auto bad = g;
    bad.native_top_k = g.n_experts + 1;
    assert(!bad.IsValid());  // Eq. 4 cannot select more experts for the denominator than exist.
    for (int rows : {17, 136, 256, 512, 513, 1023, 2048, 4096}) {
      const auto plan = PlanInkling2WorkspaceBytes(g, rows, 17);
      const auto kv = PlanInkling2StateBytes(g, 32);
      for (int k = 1; k <= std::min(g.n_experts, 32); ++k) {
        const auto routed = g.WithRoute({k, true});
        assert(routed.NativeTopK() == g.top_k && routed.top_k == k && routed.moe_alpha_norm);
        const int chunk = k == g.top_k ? rows : Inkling2MaxPrefillRowsForTopK(rows, k);
        assert(size_t(chunk) * k <= plan.expert_slots);
        assert(PlanInkling2WorkspaceBytes(routed, chunk, 17).pool_bytes <= plan.pool_bytes);
        assert(PlanInkling2StateBytes(routed, 32).kv_pool_bytes == kv.kv_pool_bytes);
      }
    }
  }
}

static void TestKvFormatBytes() {
  static_assert(KvElemBytes(KvFormat::kF32) == 4 && KvElemBytes(KvFormat::kBf16) == 2);
  static_assert(kKvFormatOf<float> == KvFormat::kF32 && kKvFormatOf<uint16_t> == KvFormat::kBf16);
  assert(WithKvElement(KvFormat::kF32, []<class Kv>() { return sizeof(Kv); }) == 4);
  assert(WithKvElement(KvFormat::kBf16, []<class Kv>() { return sizeof(Kv); }) == 2);
  // Mini has 8 full and 40 sliding applications with 1,024 K and 1,024 V channels.
  for (const auto& [ctx, bf16] : {std::pair{65536, size_t(2315255808)}, std::pair{1024, size_t(201326592)}}) {
    const auto full = PlanInkling2StateBytes(kInkling2Mini, ctx);
    const auto packed = PlanInkling2StateBytes(kInkling2Mini, ctx, KvFormat::kBf16);
    assert(packed.kv_pool_bytes == bf16 && full.kv_pool_bytes == 2 * bf16);
    assert(packed.conv_pool_bytes == full.conv_pool_bytes);  // The convolution rings stay FP32.
  }
}

static void TestPagedStorage() {
  const auto& g = kInkling2Mini;
  for (auto format : {KvFormat::kBf16, KvFormat::kF32}) {
    for (int ctx : {1, 63, 64, 65, 1024, 65536, 65537}) {
      const auto dense = PlanInkling2StateBytes(g, ctx, format);
      const auto paged = PlanInkling2StateBytes(g, ctx, format, true);
      const size_t row = 1024 * KvElemBytes(format);
      assert(paged.kv_pool_bytes == 80 * row * std::min(ctx, g.sliding_window));
      assert(dense.kv_pool_bytes - paged.kv_pool_bytes == 16 * row * ctx);
      assert(dense.conv_pool_bytes == paged.conv_pool_bytes);
      assert(dense.page_table_bytes == 0);
      assert(paged.page_table_bytes == ((ctx + 63) / 64 + 1) * sizeof(uint8_t*));
    }
  }
}

template <class Kv>
static void TestPagedRows() {
  constexpr int width = 7, visits = 8;
  constexpr int plane = 64 * width, page = visits * 2 * plane;
  std::vector<Kv> storage(4 * page);
  uint8_t* table[4];
  for (int i = 0; i < 4; ++i) table[i] = reinterpret_cast<uint8_t*>(storage.data() + i * page);
  for (int visit = 0; visit < visits; ++visit) {
    const KvPages pages{table, visit};
    // Keep the same captured view through each remap, including a speculative overflow page.
    for (int pass = 0; pass < 4; ++pass) {
      std::rotate(table, table + 1, table + 4);
      for (int pos = 0; pos < 256; ++pos) {
        auto row = pages.Row<Kv>(nullptr, nullptr, pos, width);
        const int physical = (pos / 64 + pass + 1) % 4;
        Kv* expected = storage.data() + physical * page + visit * 2 * plane + (pos % 64) * width;
        assert(row.k == expected && row.v == expected + plane);
        row.k[width - 1] = Kv(pos);
        row.v[0] = Kv(255 - pos);
      }
      for (int wave = 0; wave < 8; ++wave) {
        for (int pk = wave; pk < 239;) {
          const auto run = AttentionSpan(pk, 0, 239, 0, true, false, true);
          assert(run.offset == pk && !run.staged && run.keys > 0);
          const auto first = pages.Row<const Kv>(nullptr, nullptr, run.offset, width);
          for (int i = 0; i < run.keys; ++i, pk += 8) {
            assert(pk < 239 && pk / 64 == run.offset / 64);
            assert(first.k[i * 8 * width + width - 1] == Kv(pk));
            assert(first.v[i * 8 * width] == Kv(255 - pk));
          }
        }
      }
    }
  }
  const auto flat = KvPages{}.Row(storage.data(), storage.data() + page, 65, width);
  assert(flat.k == storage.data() + 65 * width && flat.v == flat.k + page);
}

static void TestExl3ChunkRows() {
  assert(Exl3ChunkRows(2304, 8, 8) == 8);
  assert(Exl3ChunkRows(9216, 8, 8) == 2);
  assert(Exl3ChunkRows(6144, 4, 4) == 4);
  assert(Exl3ChunkRows(12288, 4, 4) == 2);
  assert(Exl3ChunkRows(12416, 4, 4) == 1);
  for (int width = 128; width <= 32768; width += 128) {
    for (int capacity = 1; capacity <= 8; ++capacity) {
      for (int rows = 1; rows <= 17; ++rows) {
        const int n = Exl3ChunkRows(width, rows, capacity);
        assert((n == 1 || n == 2 || n == 4 || n == 8) && n <= rows && n <= capacity);
        assert(n == 1 || n * width * 2 <= 49152);
        assert(n == 8 || n * 2 > rows || n * 2 > capacity || n * 4 * width > 49152);
      }
    }
  }
}

// Compare the device commit primitive with one-row state updates. Reuse the
// same rings across batches to cover prior history and repeated wraps.
template <class Kv>
static void TestVerifyPrefix() {
  constexpr int width = 7, stride = 17;
  for (bool sliding : {false, true}) {
    for (int capacity : {1, 2, 3, 6, 17, 32}) {
      std::vector<Kv> live(3 * capacity * width, Kv(-1)), expected = live, staged(3 * stride * width, Kv(-99));
      int pos = 0;
      for (int rows = 2; rows <= stride; ++rows) {
        for (int keep = 1; keep <= rows; ++keep) {
          for (int t = 0; t < rows; ++t) {
            for (int c = 0; c < width; ++c) staged[(stride + t) * width + c] = Kv((pos + t) * width + c);
          }
          for (int t = 0; t < keep; ++t) {
            if (!sliding) {
              for (int i = 0; i < (capacity - 1) * width; ++i) {
                expected[capacity * width + i] = expected[(capacity + 1) * width + i];
              }
            }
            const int row = sliding ? (pos + t) % capacity : capacity - 1;
            for (int c = 0; c < width; ++c) expected[(capacity + row) * width + c] = Kv((pos + t) * width + c);
          }
          for (int c = 0; c < width; ++c) {
            CommitVerifyChannel(live.data(), staged.data(), width, width, capacity, stride, pos, keep, sliding, c);
          }
          assert(live == expected);
          pos += keep;
        }
      }
    }
  }
}

static void TestSplitVerifyShape() {
  const auto& g = kInkling2Mini;
  static_assert(kSplitStartVerify == 4096 && kSplitStart == 65536);
  assert(AttentionSplits(g, 0, 1, 131071) == 0);
  assert(AttentionSplits(g, -1, 1, 131071) == 0);
  assert(AttentionSplits(g, 2048, 9, 131071) == 0);
  assert(AttentionSplits(kInkling2Tiny, 2048, 4, 131071) == 0);
  for (int capacity : {17, 32, 64, 128, 256, 512, 2048}) {
    for (int n = 1; n <= kSplitVerifyMaxRows; ++n) {
      const int start = n == 1 ? kSplitStart : kSplitStartVerify;
      assert(AttentionSplits(g, capacity, n, start - 2) == 0);
      const int splits = AttentionSplits(g, capacity, n, start - 1);
      assert(splits >= 2 && splits <= kMaxSplits);
      assert(AttentionSplits(g, capacity, n, 32767) == (n == 1 ? 0 : splits));
      assert(splits == AttentionSplits(g, capacity, 1, 131071));
      assert(size_t(n) * g.q_heads * splits * kSplitPartStride <=
             size_t(capacity) * g.top_k * 2 * g.moe_inter);
      assert(SplitVerifyRows(kSplitStartVerify - 2, n) == 1);
      assert(SplitVerifyRows(kSplitStartVerify - 1, n) == n);
      assert(SplitVerifyRows(kSplitStart - 2, n) == n);
    }
  }
}

static void TestVerifySlotSplits() {
  const auto& g = kInkling2Mini;
  constexpr size_t unlimited = std::numeric_limits<size_t>::max();
  assert(VerifySlotSplits(g, unlimited, 4, 8, 4095) == 0);
  assert(VerifySlotSplits(g, unlimited, 4, 8, 4096) == kMaxSplits);
  assert(VerifySlotSplits(g, unlimited, 4, 9, 65536) == 0);
  assert(VerifySlotSplits(g, unlimited, 0, 8, 65536) == 0);
  assert(VerifySlotSplits(kInkling2Tiny, unlimited, 4, 8, 65536) == 0);
  for (int b = 2; b <= 8; ++b) {
    for (int rows = 2; rows <= 8; ++rows) {
      const size_t stride = size_t(b * rows) * g.q_heads * 132 * sizeof(float);
      for (int s = 1; s <= kMaxSplits + 1; ++s) {
        for (size_t bytes : {s * stride - 1, s * stride}) {
          const int actual = VerifySlotSplits(g, bytes, b, rows, 65536);
          const int fit = std::min(kMaxSplits, int(bytes / stride));
          assert(actual == (fit < 2 ? 0 : fit));
          assert(stride * actual <= bytes);
        }
      }
    }
  }
}

static void TestGateScratchAlignment() {
  for (auto g : {kInkling2Mini, kInkling2Tiny}) {
    for (int rank : {1, 2, 3, 4, 8, 63, 64, 65}) {
      g.loop_gate_rank = rank;
      const size_t payload = size_t(g.hidden) + 2 + rank;
      const size_t stride = GateRowStride(g.hidden, rank);
      assert(stride >= payload && stride - payload < 4);
      assert((stride * sizeof(float)) % 16 == 0);
      for (size_t rows : {1, 3, 17, 512}) {
        assert(PrepScratchElements(g, rows) == 3 * rows * stride);
      }
    }
    auto invalid = g;
    invalid.loop_gate_rank = -1;
    AssertThrows<std::invalid_argument>([&] { (void)PrepScratchElements(invalid, 1); });
    g.n_experts = 4 * (g.hidden + 2 + g.loop_gate_rank);
    assert(PrepScratchElements(g, 3) == 3 * size_t(g.n_experts));
    AssertThrows<std::overflow_error>([&] { (void)PrepScratchElements(g, std::numeric_limits<size_t>::max()); });
  }
}

static void TestPrepStorage() {
  auto g = kInkling2Mini;
  const size_t fp32 = PlanSmallEmbedArenaBytes(g, 6);
  const size_t compact = PlanSmallEmbedArenaBytes(g, 6, [](int l, const std::string& key) {
    if (key == "mlp.gate.weight") return l == 0 ? PrepType::kF32 : PrepType::kBf16;
    return PrepType::kF16;
  });
  const size_t elements = size_t(g.layers - 1) * g.n_experts * g.hidden +
                          size_t(g.LoopLen()) * 4 * 4 * g.hidden * g.loop_gate_rank;
  assert(fp32 - compact == 2 * elements);
  assert(PrepDtype("F16") != PrepDtype("BF16"));
  AssertThrows<std::invalid_argument>([] { (void)PrepDtype("I16"); });
  for (size_t bytes : {2, 4}) {
    for (size_t rank = 1; rank <= 65; ++rank) {
      std::vector<uint8_t> src(17 * rank * bytes);
      for (size_t i = 0; i < src.size(); ++i) src[i] = uint8_t(i * 71);
      auto t = TransposePrep(src.data(), 17, rank, bytes);
      assert(TransposePrep(t.data(), rank, 17, bytes) == src);
      for (size_t i = 0; i < src.size(); i += bytes) {
        const size_t j = (i / bytes % rank * 17 + i / bytes / rank) * bytes;
        assert(std::memcmp(src.data() + i, t.data() + j, bytes) == 0);
      }
    }
  }
}

static void TestExpertGroupBounds() {
  uint32_t seed = 17;
  for (int trial = 0; trial < 1024; ++trial) {
    const bool wide = trial % 2;
    int slots = 0, groups = 0;
    for (int experts = 1; experts <= 128; ++experts) {
      seed = 1664525u * seed + 1013904223u;
      const int n = trial < 16 ? trial : int(seed >> 24);
      slots += n;
      groups += ExpertGroupCount(n, wide);
      assert(groups <= ExpertGroupBound(slots, experts, wide));
      assert(ExpertGroupBound(slots, experts, wide) <= slots);
      int visited = 0;
      for (int i = 0; i < ExpertGroupCount(n, wide); ++i) {
        const int width = ExpertGroupRows(n - visited, wide);
        assert(width == 1 || width == 2 || width == 4 || (wide && width == 8));
        visited += width;
      }
      assert(visited == n);
    }
  }
}

static void TestAttentionStorage() {
  const auto& g = kInkling2Mini;
  const auto ref = PlanInkling2DenseArenas(g);
  int seen = 0;
  const auto native = PlanInkling2DenseArenas(g, [&](int layer, const std::string& name) {
    ++seen;
    assert(layer >= 0 && layer < g.layers);
    if (name == "wr_du") return PrepType::kF32;
    return name == "wo_ud" ? PrepType::kF16 : PrepType::kBf16;
  });
  assert(seen == 6 * g.layers);
  const size_t dim = size_t(3 * g.q_heads + 2 * g.kv_heads) * g.head_dim;
  assert(ref.arena1_attn_head - native.arena1_attn_head == 2 * dim * g.hidden * g.layers);
  assert(native.arena2_small_embed == ref.arena2_small_embed);
  assert(native.arena0_moe_layers == ref.arena0_moe_layers);
}

static void TestAttentionSpans() {
  for (int cap : {1, 3, 7, 8, 17, 1024}) {
    for (int pos0 : {0, 1, 8, 15, 255, 512, 1023, 1024, 1025, 2049}) {
      for (int t : {0, 1, 7, 31, 127}) {
        const int end = pos0 + t + 1;
        for (int mode : {0, 1, 2}) {
          if (mode == 1 && t) continue;  // Only serial sliding writes directly into the ring.
          const bool full = mode == 0, staged = mode == 2;
          const int begin = full ? 0 : std::max(0, end - cap);
          for (int wave = 0; wave < 8; ++wave) {
            int pk = begin + wave, spans = 0;
            while (pk < end) {
              const auto run = AttentionSpan(pk, pos0, end, cap, full, staged);
              assert(++spans <= 3 && run.keys > 0);
              for (int i = 0; i < run.keys; ++i, pk += 8) {
                assert(pk < end && run.staged == (staged && pk >= pos0));
                const int offset = run.staged ? pk - pos0 : full ? pk : pk % cap;
                assert(run.offset + i * 8 == offset);
              }
            }
          }
        }
      }
    }
  }
}

// A producer stores four adjacent halves. The GEMM reads each 16-column fragment
// from consecutive rows. A short final group has no room for padded rows.
static void TestWmmaPackedRows() {
  for (int rows = 1; rows <= 128; ++rows) {
    const int tile = WmmaGroupRows(rows);
    assert((tile == 32 || tile == 64 || tile == 128) && rows <= tile);
    assert(tile == 32 || rows > tile / 2);
    for (int width : {128, 1152, 2304, 3072}) {
      for (int column = 0; column < width; column += 16) {
        size_t next = size_t(column) * rows;
        for (int row = 0; row < rows; ++row) {
          for (int lane = 0; lane < 4; ++lane) {
            assert(WmmaPackedOffset(row, column + 4 * lane, rows) == next);
            next += 4;
          }
        }
        assert(next <= size_t(rows) * width);
      }
    }
  }
}

int main() {
  TestWmmaPackedRows();
  // Two padded planes must fit in the idle gate/up allocation, including a partial batch.
  static_assert(SwaChunkPitch(1024, 65, 65 * 1088) == 1088);
  static_assert(SwaChunkPitch(1024, 65, 65 * 1088 - 1) == 1024);
  static_assert(SwaChunkPitch(1024, 65, 65 * 1152, 2) == 1152);
  static_assert(SwaChunkPitch(1024, 65, 65 * 1152 - 1, 2) == 1024);
  static_assert(SwaChunkPitch(1025, 65, 65 * 1089) == 1025);
  static_assert(SwaChunkPitch(1 << 20, 1, 1 << 21) == 1 << 20);
  TestAttentionSpans();
  TestAttentionStorage();
  TestPagedStorage();
  TestPagedRows<uint16_t>();
  TestPagedRows<float>();
  TestExpertGroupBounds();
  TestSplitVerifyShape();
  TestVerifySlotSplits();
  TestGateScratchAlignment();
  TestPrepStorage();
  TestVerifyPrefix<float>();
  TestVerifyPrefix<uint16_t>();
  TestKvFormatBytes();
  TestExl3ChunkRows();
  TestPhaseRouteCapacity();
  TestMiniExl3Plan();
  TestStaticLookahead();
  TestTinyDensePlan();
  TestRepackExl3Tiles();
  TestRound1OverflowAndBoundsRegressions();
  return 0;
}
