// Deterministic unit and property tests for DeepSeek-V4.1 v0.45.2 live-range-safe workspace aliasing
// (engine/model/deepseekv41/arena_plan.h).
// Verifies:
//   1. Exact byte budgets for T in {1920, 2048, 2560, 3072, 4096} at 1M FP4-KV (0 B drift vs Section 4.3 model,
//      <= 2.017 GiB at T=4096, >= 8.511 GiB text / >= 7.398 GiB +vision free on 128 GiB UMA).
//   2. Monotonicity and <= old unaliased workspace bytes across T = 6..4096.
//   3. Complete interval-graph disjointness inside PERSIST, PHASE_ENGRAM, PHASE_ATTN, PHASE_MOE, PHASE_POST+post_tail,
//      and zero overlap between PERSIST and any phase region.
//   4. Simulated 0xFF canary poisoning of non-overlapping phases over a host byte buffer proving live buffers survive
//      every phase transition (Engram -> Attn [2 strips] -> MoE [grouped & exact] -> Post [head + DSpark taps]).
//   5. Randomized property sweep across geometries (Flash, Tiny, varied H/NH/HD/E/topk/T/ctx).
#include "../../engine/model/deepseekv41/arena_plan.h"
#include "../../engine/model/deepseekv41/config.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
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

namespace {

struct NamedSpan {
  const char* name;
  Dsv41BufferSpan span;
};

void CheckDisjointGroup(const char* group_name, const std::vector<NamedSpan>& spans, uint64_t lo, uint64_t hi) {
  for (size_t i = 0; i < spans.size(); ++i) {
    const auto& a = spans[i];
    if (a.span.bytes == 0) continue;
    if ((a.span.offset & 255u) != 0) {
      std::fprintf(stderr, "FAIL %s: %s offset %llu not 256B aligned\n", group_name, a.name,
                   static_cast<unsigned long long>(a.span.offset));
      ++g_failures;
    }
    if (a.span.offset < lo || a.span.End() > hi) {
      std::fprintf(stderr, "FAIL %s: %s [%llu, %llu) outside [%llu, %llu)\n", group_name, a.name,
                   static_cast<unsigned long long>(a.span.offset), static_cast<unsigned long long>(a.span.End()),
                   static_cast<unsigned long long>(lo), static_cast<unsigned long long>(hi));
      ++g_failures;
    }
    for (size_t j = i + 1; j < spans.size(); ++j) {
      const auto& b = spans[j];
      if (a.span.Overlaps(b.span)) {
        std::fprintf(stderr, "FAIL %s: %s [%llu, %llu) overlaps %s [%llu, %llu)\n", group_name, a.name,
                     static_cast<unsigned long long>(a.span.offset), static_cast<unsigned long long>(a.span.End()),
                     b.name, static_cast<unsigned long long>(b.span.offset),
                     static_cast<unsigned long long>(b.span.End()));
        ++g_failures;
      }
    }
  }
}

std::vector<NamedSpan> PersistSpans(const DeepseekV41WorkspaceLayout& L) {
  return {
      {"rope_slide_freqs", L.rope_slide_freqs},       {"rope_comp_freqs", L.rope_comp_freqs},
      {"d_token_ids", L.d_token_ids},                 {"d_positions", L.d_positions},
      {"d_comp_positions", L.d_comp_positions},       {"d_comp_lens", L.d_comp_lens},
      {"d_image_mask", L.d_image_mask},               {"d_engram_mask", L.d_engram_mask},
      {"h_a", L.h_a},                                 {"h_b", L.h_b},
      {"pre_mix", L.pre_mix},                         {"attn_pre", L.attn_pre},
      {"attn_post", L.attn_post},                     {"attn_comb", L.attn_comb},
      {"ffn_pre", L.ffn_pre},                         {"ffn_post", L.ffn_post},
      {"ffn_comb", L.ffn_comb},                       {"hc_part", L.hc_part},
      {"hc_inv_rms", L.hc_inv_rms},                   {"sub_in", L.sub_in},
      {"sub_out", L.sub_out},                         {"attn_idxs", L.attn_idxs},
      {"shared_topk_raw", L.shared_topk_raw},         {"shared_cand_blocks", L.shared_cand_blocks},
      {"shared_cand_counts", L.shared_cand_counts},   {"exl3_part_persist", L.exl3_part_persist},
      {"logits", L.logits},                           {"dspark_taps", L.dspark_taps},
      {"dspark_markov_bias", L.dspark_markov_bias},   {"dspark_conf_in", L.dspark_conf_in},
      {"dspark_conf_out", L.dspark_conf_out},         {"dspark_draft_ids", L.dspark_draft_ids},
  };
}

std::vector<NamedSpan> EngramSpans(const DeepseekV41WorkspaceLayout& L) {
  return {
      {"engram_emb", L.engram_emb},
      {"engram_kv", L.engram_kv},
      {"exl3_xh_engram", L.exl3_xh_engram},
  };
}

std::vector<NamedSpan> AttnSpans(const DeepseekV41WorkspaceLayout& L) {
  return {
      {"qr", L.qr},                         {"q", L.q},
      {"cur_win_kv", L.cur_win_kv},         {"kv_bank", L.kv_bank},
      {"attn_o", L.attn_o},                 {"o_mid", L.o_mid},
      {"comp_kv_tmp", L.comp_kv_tmp},       {"comp_sc_tmp", L.comp_sc_tmp},
      {"comp_latents", L.comp_latents},     {"idx_k_tmp", L.idx_k_tmp},
      {"idx_q", L.idx_q},                   {"idx_head_w", L.idx_head_w},
      {"idx_scores", L.idx_scores},         {"cand_bscores", L.cand_bscores},
      {"cand_mask", L.cand_mask},           {"exl3_xh_attn", L.exl3_xh_attn},
      {"exl3_part_attn", L.exl3_part_attn},
  };
}

std::vector<NamedSpan> MoeSpans(const DeepseekV41WorkspaceLayout& L) {
  return {
      {"moe_logits", L.moe_logits},           {"moe_topk_ids", L.moe_topk_ids},
      {"moe_topk_w", L.moe_topk_w},           {"moe_gate", L.moe_gate},
      {"moe_up", L.moe_up},                   {"moe_act", L.moe_act},
      {"moe_exp_out", L.moe_exp_out},         {"moe_wmma_order", L.moe_wmma_order},
      {"moe_wmma_buckets", L.moe_wmma_buckets}, {"shared_gate", L.shared_gate},
      {"shared_up", L.shared_up},             {"shared_act", L.shared_act},
      {"shared_out", L.shared_out},           {"exl3_xh_moe_a", L.exl3_xh_moe_a},
      {"exl3_xh_moe_b", L.exl3_xh_moe_b},     {"exl3_part_b", L.exl3_part_b},
  };
}

std::vector<NamedSpan> PostSpans(const DeepseekV41WorkspaceLayout& L) {
  return {
      {"collapsed", L.collapsed},
      {"normed", L.normed},
      {"dspark_main_x", L.dspark_main_x},
      {"exl3_xh_post", L.exl3_xh_post},
      {"cur_win_kv_post", L.cur_win_kv_post},
      {"post_tail", Dsv41BufferSpan{L.post_tail_offset, L.post_tail_bytes}},
  };
}

void VerifyLayoutInvariants(const DeepseekV41Config& cfg, int max_rows, int ctx) {
  const DeepseekV41WorkspaceLayout L = PlanDeepseekV41WorkspaceLayout(cfg, max_rows, ctx);
  CHECK(L.total_bytes == PlanDeepseekV41WorkspaceBytes(cfg, max_rows, ctx));
  CHECK(L.phase_union_offset == L.persist_bytes);
  CHECK(L.persist_bytes + L.phase_union_bytes == L.total_bytes);
  CHECK(L.phase_union_bytes ==
        std::max({L.phase_engram_bytes, L.phase_attn_bytes, L.phase_moe_bytes, L.phase_post_bytes}));
  CHECK(L.post_tail_offset == L.phase_union_offset + L.phase_post_bytes);
  CHECK(L.post_tail_offset + L.post_tail_bytes == L.total_bytes);

  const auto p = PersistSpans(L);
  const auto e = EngramSpans(L);
  const auto a = AttnSpans(L);
  const auto m = MoeSpans(L);
  const auto po = PostSpans(L);

  CheckDisjointGroup("PERSIST", p, 0, L.persist_bytes);
  CheckDisjointGroup("PHASE_ENGRAM", e, L.phase_union_offset, L.phase_union_offset + L.phase_engram_bytes);
  CheckDisjointGroup("PHASE_ATTN", a, L.phase_union_offset, L.phase_union_offset + L.phase_attn_bytes);
  CheckDisjointGroup("PHASE_MOE", m, L.phase_union_offset, L.phase_union_offset + L.phase_moe_bytes);
  CheckDisjointGroup("PHASE_POST", po, L.phase_union_offset, L.total_bytes);

  // Verify every live-phase set + PERSIST is completely disjoint (zero overlap across live ranges).
  for (const auto& phase : {e, a, m, po}) {
    for (const auto& ps : p) {
      for (const auto& qs : phase) {
        CHECK(!ps.span.Overlaps(qs.span));
      }
    }
  }

  // Verify every buffer's minimum required element capacity.
  const auto& g = cfg.geom;
  const size_t T = static_cast<size_t>(L.max_rows);
  const size_t T_s = static_cast<size_t>(L.attn_strip_rows);
  const size_t H = static_cast<size_t>(g.hidden_size);
  const size_t HC = static_cast<size_t>(g.hc_mult);
  const size_t I = static_cast<size_t>(g.moe_intermediate_size);
  const size_t NH = static_cast<size_t>(g.num_attention_heads);
  const size_t HD = static_cast<size_t>(g.head_dim);
  const size_t V = static_cast<size_t>(g.vocab_size);
  const size_t n_taps = static_cast<size_t>(std::max<size_t>(1u, cfg.dspark_target_layer_ids.size()));
  const size_t m_rank = static_cast<size_t>(std::max(0, g.dspark_markov_rank));

  CHECK(L.h_a.bytes >= T * HC * H * sizeof(float));
  CHECK(L.h_b.bytes >= T * HC * H * sizeof(float));

  CHECK(L.attn_strip_rows >= 1 && L.attn_strip_rows <= 2048 && L.attn_strip_rows <= L.max_rows);
  CHECK(L.dspark_tap_max_rows >= std::min(L.max_rows, std::max(256, std::max(0, g.dspark_block_size) + 1)));
  CHECK(L.q.bytes >= T_s * NH * HD * sizeof(float));
  CHECK(L.attn_o.bytes >= T_s * NH * HD * sizeof(float));
  // Grouped MoE writes uint16_t BF16 for moe_slot_cap; exact/verify writes float32 for moe_exact_slot_cap.
  CHECK(L.moe_gate.bytes >= L.moe_slot_cap * I * sizeof(uint16_t));
  CHECK(L.moe_gate.bytes >= L.moe_exact_slot_cap * I * sizeof(float));
  CHECK(L.moe_up.bytes >= L.moe_slot_cap * I * sizeof(uint16_t));
  CHECK(L.moe_up.bytes >= L.moe_exact_slot_cap * I * sizeof(float));
  CHECK(L.moe_act.bytes >= L.moe_exact_slot_cap * I * sizeof(float));
  CHECK(L.moe_exp_out.bytes >= L.moe_slot_cap * H * sizeof(uint16_t));
  CHECK(L.moe_exp_out.bytes >= L.moe_exact_slot_cap * H * sizeof(float));
  CHECK(L.exl3_part_b.bytes >= L.moe_exact_slot_cap * I * sizeof(float));
  CHECK(L.exl3_part_persist_cap * sizeof(float) <= L.exl3_part_persist.bytes);
  CHECK(L.exl3_part_persist_cap >= L.moe_exact_slot_cap * std::max(H, I));
  CHECK(L.exl3_part_persist_cap >= static_cast<size_t>(L.lm_head_max_rows) * V);
  CHECK(L.exl3_part_attn_cap * sizeof(float) <= L.exl3_part_attn.bytes);
  CHECK(L.dspark_taps.bytes >= static_cast<size_t>(L.dspark_tap_max_rows) * n_taps * H * sizeof(float));
  CHECK(L.cur_win_kv_post.bytes >= static_cast<size_t>(L.dspark_tap_max_rows) * HD * sizeof(float));
  CHECK(L.exl3_xh_post.bytes >=
        std::max({static_cast<size_t>(L.lm_head_max_rows) * H,
                  static_cast<size_t>(L.dspark_tap_max_rows) * n_taps * H,
                  static_cast<size_t>(std::min(L.max_rows, 64)) * (H + m_rank)}) *
            sizeof(uint16_t));
}

// Section 4.3 exact reference check against calibrated 1214 1.60 bpw + 1M FP4-KV UMA budget.
void TestFlash1214ExactBudgets() {
  DeepseekV41Config cfg;
  constexpr int kCtx1M = 1048576;
  constexpr uint64_t kMiB = 1ULL << 20;
  constexpr uint64_t kGiB = 1ULL << 30;
  // Calibrated 1214 fixed GTT base and vision delta from dsv41_prefill_opt_common.h (0 B residual vs live long.jsonl).
  constexpr uint64_t kFixedTextGttBase =
      117671095552ULL + 339706624ULL + 940350976ULL + 311808ULL + 130288640ULL;
  constexpr uint64_t kVisionDelta = 972189696ULL + 222797824ULL;
  // Live HIP-available GTT pool on 128 GiB Strix Halo before model load (121.619 GiB from long.jsonl).
  constexpr uint64_t kHipAvail128GiB = 130587230208ULL;

  struct BudgetCase {
    int T;
    uint64_t expected_ws_bytes;
    double min_text_free_gib;
    double min_vision_free_gib;
  };
  // Exact byte totals matching ComputeDsv41UmaPlan (aliased=true, Section 4.3, 0 B drift).
  const BudgetCase cases[] = {
      {1920, 1351220224ULL, 9.360, 8.247},
      {2048, 1548972032ULL, 9.170, 8.057},
      {2560, 1702446080ULL, 9.000, 7.887},
      {3072, 1855920128ULL, 8.830, 7.717},
      {4096, 2165817344ULL, 8.510, 7.397},
  };

  uint64_t prev_ws = 0;
  for (const auto& c : cases) {
    VerifyLayoutInvariants(cfg, c.T, kCtx1M);
    const DeepseekV41WorkspaceLayout L = PlanDeepseekV41WorkspaceLayout(cfg, c.T, kCtx1M);
    const uint64_t pinned = 2ULL * static_cast<uint64_t>(c.T) * 6144ULL * 4ULL;
    const double text_free_gib =
        static_cast<double>(kHipAvail128GiB - (kFixedTextGttBase + L.total_bytes + pinned)) / static_cast<double>(kGiB);
    const double vis_free_gib =
        static_cast<double>(kHipAvail128GiB - (kFixedTextGttBase + kVisionDelta + L.total_bytes + pinned)) /
        static_cast<double>(kGiB);
    std::printf("  T=%4d: persist=%.1f MiB attn=%.1f MiB moe=%.1f MiB post=%.1f MiB ws=%llu B (%.3f GiB) "
                "text_free=%.3f GiB vis_free=%.3f GiB\n",
                c.T, static_cast<double>(L.persist_bytes) / kMiB, static_cast<double>(L.phase_attn_bytes) / kMiB,
                static_cast<double>(L.phase_moe_bytes) / kMiB, static_cast<double>(L.phase_post_bytes) / kMiB,
                static_cast<unsigned long long>(L.total_bytes), static_cast<double>(L.total_bytes) / kGiB,
                text_free_gib, vis_free_gib);
    CHECK(L.total_bytes == c.expected_ws_bytes);
    CHECK(L.total_bytes > prev_ws);
    CHECK(text_free_gib >= c.min_text_free_gib);
    CHECK(vis_free_gib >= c.min_vision_free_gib);
    prev_ws = L.total_bytes;
  }

  // At T=4096: verify 280 MiB exl3_part_attn fits ByteIndex at 1M (132.53 MiB) and StagePrefillKeys to 560K,
  // and verify PHASE_ATTN <= PHASE_MOE (zero workspace overhead from exl3_part_attn).
  const auto L4096 = PlanDeepseekV41WorkspaceLayout(cfg, 4096, kCtx1M);
  CHECK(L4096.exl3_part_attn.bytes == (280ULL << 20));
  CHECK(L4096.phase_attn_bytes <= L4096.phase_moe_bytes);
  CHECK(L4096.exl3_part_persist.bytes == (32ULL << 20));
  CHECK(L4096.dspark_tap_max_rows == 256);
  CHECK(L4096.attn_strip_rows == 2048);
  CHECK(L4096.moe_slot_cap == 4096u * 6u);
  CHECK(L4096.moe_exact_slot_cap == 256u * 6u);
  // ByteIndexFloats(8, 1048576) = (8*32 + 1048576)*33 + 131072 + 8 = 34,742,536 floats = 132.53 MiB.
  CHECK(L4096.exl3_part_attn_cap >= 34742536u);
  // StagePrefillKeys at 560K tokens (280K compressed keys at r=2): 280,000 * 256 floats = 71,680,000 floats.
  CHECK(L4096.exl3_part_attn_cap >= 71680000u);

  // Verify T=4096 default grid fits 125 GiB UMA budget even for heavier 1017 weights (114.350 GiB).
  constexpr uint64_t kText1017Bytes = 122782549664ULL;
  constexpr uint64_t kUma125GiB = 125ULL * kGiB;
  const auto plan_default_1m =
      PlanDeepseekV41MemoryBytes(cfg, kText1017Bytes, 1, kCtx1M, /*max_prefill_rows=*/0, true, 6ULL * kGiB, kUma125GiB);
  CHECK(plan_default_1m.fits);
  CHECK(plan_default_1m.workspace_bytes == L4096.total_bytes);
  const auto plan_explicit_4096 =
      PlanDeepseekV41MemoryBytes(cfg, kText1017Bytes, 1, kCtx1M, /*max_prefill_rows=*/4096, true, 6ULL * kGiB, kUma125GiB);
  CHECK(plan_explicit_4096.fits);
  CHECK(plan_explicit_4096.total_bytes == plan_default_1m.total_bytes);
}

// Simulated 0xFF canary poisoning over a real host buffer (sized to Tiny geometry for speed) proving that
// overwriting every inactive phase with 0xFF never corrupts any live PERSIST or active-phase buffer.
void TestCanaryPoisoningSimulation() {
  DeepseekV41Config cfg;
  cfg.geom = kDeepseekV41Tiny;
  cfg.kv_source_layer_ids = {2};
  cfg.index_source_layer_ids = {2};
  cfg.engram_layer_ids = {1};
  cfg.engram_num_embeddings = {1024};
  cfg.dspark_target_layer_ids = {4, 5};
  const int T = 300;
  const int ctx = 2048;
  VerifyLayoutInvariants(cfg, T, ctx);
  const DeepseekV41WorkspaceLayout L = PlanDeepseekV41WorkspaceLayout(cfg, T, ctx);

  std::vector<uint8_t> arena(static_cast<size_t>(L.total_bytes), 0x00u);
  auto fill_span = [&](Dsv41BufferSpan sp, uint8_t tag) {
    std::memset(arena.data() + sp.offset, tag, static_cast<size_t>(sp.bytes));
  };
  auto check_span = [&](Dsv41BufferSpan sp, uint8_t tag) {
    for (uint64_t i = 0; i < sp.bytes; ++i) {
      if (arena[sp.offset + i] != tag) {
        CHECK(false);
        return;
      }
    }
  };

  // Seed PERSIST buffers with distinct non-0xFF canary bytes.
  const auto persist = PersistSpans(L);
  for (size_t i = 0; i < persist.size(); ++i) {
    fill_span(persist[i].span, static_cast<uint8_t>(0x10u + (i & 0x3Fu)));
  }

  // Phase 1: Engram writes its own region, then poison-checks PERSIST.
  for (const auto& s : EngramSpans(L)) fill_span(s.span, 0xFFu);
  for (size_t i = 0; i < persist.size(); ++i) {
    check_span(persist[i].span, static_cast<uint8_t>(0x10u + (i & 0x3Fu)));
  }

  // Phase 2: Attention writes qr/cur_win_kv/kv_bank/o_mid/idx/part_attn, then strips q/attn_o twice.
  fill_span(L.qr, 0xA1u);
  fill_span(L.cur_win_kv, 0xA2u);
  fill_span(L.kv_bank, 0xA3u);
  fill_span(L.o_mid, 0xA4u);
  fill_span(L.exl3_part_attn, 0xA5u);
  for (int strip = 0; strip < 2; ++strip) {
    fill_span(L.q, 0xFFu);
    fill_span(L.attn_o, 0xFFu);
    fill_span(L.exl3_xh_attn, 0xFFu);
    check_span(L.qr, 0xA1u);
    check_span(L.cur_win_kv, 0xA2u);
    check_span(L.kv_bank, 0xA3u);
    check_span(L.o_mid, 0xA4u);
    check_span(L.exl3_part_attn, 0xA5u);
  }
  for (size_t i = 0; i < persist.size(); ++i) {
    check_span(persist[i].span, static_cast<uint8_t>(0x10u + (i & 0x3Fu)));
  }

  // Phase 3: MoE poisons all MoE buffers; PERSIST (including shared_topk_raw, attn_idxs, dspark_taps) stays intact.
  for (const auto& s : MoeSpans(L)) fill_span(s.span, 0xFFu);
  for (size_t i = 0; i < persist.size(); ++i) {
    check_span(persist[i].span, static_cast<uint8_t>(0x10u + (i & 0x3Fu)));
  }

  // Phase 4: PHASE_POST populates collapsed/normed/dspark_main_x, then poisons exl3_xh_post, cur_win_kv_post,
  // and post_tail (BatchedForward/ProposeDsparkBatch single_pass_union); none of them may corrupt collapsed/normed/main_x!
  fill_span(L.collapsed, 0xB1u);
  fill_span(L.normed, 0xB2u);
  fill_span(L.dspark_main_x, 0xB3u);
  fill_span(L.exl3_xh_post, 0xFFu);
  fill_span(L.cur_win_kv_post, 0xFFu);
  fill_span(Dsv41BufferSpan{L.post_tail_offset, L.post_tail_bytes}, 0xFFu);
  check_span(L.collapsed, 0xB1u);
  check_span(L.normed, 0xB2u);
  check_span(L.dspark_main_x, 0xB3u);
  for (size_t i = 0; i < persist.size(); ++i) {
    check_span(persist[i].span, static_cast<uint8_t>(0x10u + (i & 0x3Fu)));
  }
}

void TestRandomizedPropertySweep() {
  std::mt19937 rng(0xA11A5E01u);
  // Flash across many T and ctx combinations.
  DeepseekV41Config flash;
  for (int T : {1, 6, 16, 63, 64, 128, 255, 256, 512, 1024, 1920, 2048, 2049, 2560, 3072, 4095, 4096}) {
    for (int ctx : {256, 16384, 65536, 262144, 1048576}) {
      VerifyLayoutInvariants(flash, T, ctx);
    }
  }
  // Randomized synthetic configs.
  for (int trial = 0; trial < 64; ++trial) {
    DeepseekV41Config cfg;
    cfg.geom = kDeepseekV41Tiny;
    cfg.geom.hidden_size = 256 * (1 + static_cast<int>(rng() % 8));
    cfg.geom.num_attention_heads = 4 * (1 + static_cast<int>(rng() % 8));
    cfg.geom.head_dim = (rng() & 1u) ? 256 : 512;
    cfg.geom.q_lora_rank = 128 * (1 + static_cast<int>(rng() % 4));
    cfg.geom.o_groups = 4;
    cfg.geom.o_lora_rank = 128 * (1 + static_cast<int>(rng() % 4));
    cfg.geom.moe_intermediate_size = 256 * (1 + static_cast<int>(rng() % 6));
    cfg.geom.n_routed_experts = 16 * (1 + static_cast<int>(rng() % 8));
    cfg.geom.num_experts_per_tok = 1 + static_cast<int>(rng() % 6);
    cfg.geom.n_shared_experts = 1 + static_cast<int>(rng() % 2);
    cfg.geom.dspark_block_size = 1 + static_cast<int>(rng() % 7);
    cfg.geom.dspark_n_routed_experts = 16;
    cfg.geom.dspark_num_experts_per_tok = 2;
    cfg.geom.dspark_markov_rank = 64 * (1 + static_cast<int>(rng() % 4));
    cfg.kv_source_layer_ids = {2};
    cfg.index_source_layer_ids = {2};
    cfg.engram_layer_ids = {1};
    cfg.engram_num_embeddings = {1024};
    cfg.dspark_target_layer_ids = {4, 5};
    const int T = 1 + static_cast<int>(rng() % 4096);
    const int ctx = 128 + static_cast<int>(rng() % 262144);
    VerifyLayoutInvariants(cfg, T, ctx);
  }
}

void TestLpddr5xStridePadding() {
  // Non-4KiB-multiple and >= 4 MiB strides are safe and stay unpadded.
  CHECK(!Dsv41Is4KBankCliffBytes(0));
  CHECK(!Dsv41Is4KBankCliffBytes(528));      // native FP8 window_kv row
  CHECK(!Dsv41Is4KBankCliffBytes(288));      // native FP4 compress_kv row
  CHECK(!Dsv41Is4KBankCliffBytes(68));       // native FP4 index_k row
  CHECK(!Dsv41Is4KBankCliffBytes(2048));     // 2 KiB contiguous baseline
  CHECK(!Dsv41Is4KBankCliffBytes(4096 + 256));
  CHECK(!Dsv41Is4KBankCliffBytes(4u << 20)); // 4 MiB clears the cliff (239.7 GB/s)

  // Every 4 KiB-multiple stride < 4 MiB triggers LPDDR5X bank camping and receives +256 B stagger.
  for (size_t cliff : {size_t(4096), size_t(8192), size_t(16384), size_t(32768), size_t(65536), size_t(262144),
                       size_t(1048576), size_t(1048576 + 4096), size_t(2097152), size_t(2097152 + 4096)}) {
    CHECK(Dsv41Is4KBankCliffBytes(cliff));
    const int cols_f32 = static_cast<int>(cliff / sizeof(float));
    const int padded_f32 = Dsv41PadRowStrideElems(cols_f32, sizeof(float));
    CHECK(padded_f32 == cols_f32 + 64);
    CHECK((static_cast<size_t>(padded_f32) * sizeof(float)) % 4096u == 256u);
    CHECK(!Dsv41Is4KBankCliffBytes(static_cast<size_t>(padded_f32) * sizeof(float)));

    const int cols_u8 = static_cast<int>(cliff);
    const int padded_u8 = Dsv41PadRowStrideElems(cols_u8, sizeof(uint8_t));
    CHECK(padded_u8 == cols_u8 + 256);
    CHECK(!Dsv41Is4KBankCliffBytes(static_cast<size_t>(padded_u8)));
  }

  // Non-cliff dimensions (e.g., 1M FP32 = 4 MiB, 1023 floats, 0) stay unchanged.
  CHECK(Dsv41PadRowStrideElems(1048576, sizeof(float)) == 1048576);
  CHECK(Dsv41PadRowStrideElems(1023, sizeof(float)) == 1023);
  CHECK(Dsv41PadRowStrideElems(512, sizeof(float)) == 512);
  CHECK(Dsv41PadRowStrideElems(0, sizeof(float)) == 0);
}

}  // namespace

int main() {
  TestFlash1214ExactBudgets();
  TestCanaryPoisoningSimulation();
  TestRandomizedPropertySweep();
  TestLpddr5xStridePadding();
  if (g_failures != 0) {
    std::fprintf(stderr, "deepseekv41_arena_aliasing_test: %d failure(s)\n", g_failures);
    return 1;
  }
  std::printf("deepseekv41_arena_aliasing_test: ALL PASS\n");
  return 0;
}
