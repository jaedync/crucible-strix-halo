// Unit tests for Glm5NextGeometry, Glm5NextConfig fail-closed JSON parser, and 128 GB UMA arena/slot planner.
#include "../../engine/model/glm5next/arena_plan.h"
#include "../../engine/model/glm5next/config.h"
#include "../../engine/model/glm5next/geometry.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;
using namespace crucible::glm5next;

static int g_failures = 0;

#define CHECK(cond)                                                                      \
  do {                                                                                   \
    if (!(cond)) {                                                                       \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);               \
      ++g_failures;                                                                      \
    }                                                                                    \
  } while (0)

static std::string MakeRealGlm53FlashConfigJson() {
  return R"({
    "architectures": ["Glm5NextForConditionalGeneration"],
    "model_type": "glm5_next",
    "tie_word_embeddings": false,
    "image_token_id": 154854,
    "video_token_id": 154855,
    "image_start_token_id": 154830,
    "image_end_token_id": 154831,
    "video_start_token_id": 154832,
    "video_end_token_id": 154833,
    "text_config": {
      "model_type": "glm5_next_text",
      "dtype": "bfloat16",
      "eos_token_id": [154820, 154827, 154829],
      "pad_token_id": 154820,
      "first_k_dense_replace": 3,
      "hc_eps": 1e-06,
      "hc_mult": 4,
      "hc_sinkhorn_iters": 20,
      "head_dim": 0,
      "hidden_act": "silu",
      "hidden_size": 4096,
      "index_head_dim": 128,
      "index_kpool": 4,
      "index_kpool_always_select_tail": true,
      "index_kpool_compress": true,
      "index_n_heads": 32,
      "index_topk": 2048,
      "index_share_for_mtp_iteration": true,
      "indexer_rope_interleave": true,
      "indexer_types": [
        "full","full","full","full","full","full","full","full","full",
        "full","full","full","full","full","full","full","full","full",
        "full","full","full","full","full","full","full","full","full",
        "full","full","full","full","full","full","full","full","full",
        "full","full","full","full","full","full","full","full","full"
      ],
      "intermediate_size": 12288,
      "kv_lora_rank": 512,
      "layer_types": [
        "linear_attention","linear_attention","linear_attention","deepseek_sparse_attention",
        "linear_attention","linear_attention","linear_attention","deepseek_sparse_attention",
        "linear_attention","linear_attention","linear_attention","deepseek_sparse_attention",
        "linear_attention","linear_attention","linear_attention","deepseek_sparse_attention",
        "linear_attention","linear_attention","linear_attention","deepseek_sparse_attention",
        "linear_attention","linear_attention","linear_attention","deepseek_sparse_attention",
        "linear_attention","linear_attention","linear_attention","deepseek_sparse_attention",
        "linear_attention","linear_attention","linear_attention","deepseek_sparse_attention",
        "linear_attention","linear_attention","linear_attention","deepseek_sparse_attention",
        "linear_attention","linear_attention","linear_attention","deepseek_sparse_attention",
        "linear_attention","linear_attention","linear_attention","deepseek_sparse_attention",
        "linear_attention"
      ],
      "linear_attn_config": {
        "num_heads": 64,
        "gate_lower_bound": -5.0,
        "head_dim": 128,
        "short_conv_kernel_size": 4,
        "kda_layers": [0,1,2,4,5,6,8,9,10,12,13,14,16,17,18,20,21,22,24,25,26,28,29,30,32,33,34,36,37,38,40,41,42,44],
        "full_attn_layers": [3,7,11,15,19,23,27,31,35,39,43]
      },
      "max_position_embeddings": 1048576,
      "mhc": true,
      "mla_use_nope": true,
      "mlp_layer_types": [
        "dense","dense","dense",
        "sparse","sparse","sparse","sparse","sparse","sparse","sparse",
        "sparse","sparse","sparse","sparse","sparse","sparse","sparse",
        "sparse","sparse","sparse","sparse","sparse","sparse","sparse",
        "sparse","sparse","sparse","sparse","sparse","sparse","sparse",
        "sparse","sparse","sparse","sparse","sparse","sparse","sparse",
        "sparse","sparse","sparse","sparse","sparse","sparse","sparse"
      ],
      "moe_intermediate_size": 2048,
      "moe_router_dtype": "float32",
      "n_group": 1,
      "n_routed_experts": 288,
      "n_shared_experts": 1,
      "norm_topk_prob": true,
      "num_attention_heads": 64,
      "num_experts_per_tok": 8,
      "num_hidden_layers": 45,
      "num_key_value_heads": 64,
      "num_nextn_predict_layers": 1,
      "q_lora_rank": 1536,
      "qk_head_dim": 256,
      "qk_nope_head_dim": 256,
      "qk_rope_head_dim": 0,
      "rms_norm_eps": 1e-05,
      "routed_scaling_factor": 2.5,
      "scoring_func": "sigmoid",
      "swiglu_limit": 10.0,
      "tie_word_embeddings": false,
      "topk_group": 1,
      "topk_method": "noaux_tc",
      "v_head_dim": 256,
      "vocab_size": 154880
    },
    "vision_config": {
      "attention_bias": true,
      "depth": 24,
      "hidden_act": "silu",
      "hidden_size": 1024,
      "image_size": 448,
      "in_channels": 3,
      "intermediate_size": 4096,
      "model_type": "glm5_next_vision",
      "num_heads": 16,
      "out_hidden_size": 4096,
      "patch_size": 14,
      "projection_intermediate_size": 10240,
      "rms_norm_eps": 1e-05,
      "spatial_merge_size": 2,
      "swiglu_limit": 10.0,
      "temporal_patch_size": 2
    },
    "quantization_config": {
      "quant_method": "exl3",
      "version": "1.6.1",
      "bits": 2.6,
      "head_bits": 6,
      "vision_bits": 6,
      "mtp_bits": 4,
      "out_scales": "auto",
      "codebook": "mul1"
    }
  })";
}

static bool ExpectParseFails(const std::string& json) {
  try {
    (void)ParseGlm5NextConfigJson(json);
    return false;
  } catch (const std::exception&) {
    return true;
  }
}

// The device assigns one trailing short task at most to an expert. A full task can precede it.
static void TestGroupedMoeBounds() {
  constexpr int span = kGlm5NextMoeTaskRowSpan;
  auto check = [&](const std::vector<int>& counts) {
    int total = 0, low = 0, high = 0;
    for (int n : counts) {
      total += n;
      for (; n > 0; n -= span) {
        if (n <= 64) ++low;
        else ++high;
      }
    }
    const auto grid = Glm5NextMoeTileBounds(static_cast<int>(counts.size()), total);
    CHECK(low <= grid.low && high <= grid.high && low + high <= grid.all);
    CHECK(grid.high <= grid.all && grid.low <= grid.all);
  };
  for (int a = 0; a <= 2 * span + 1; ++a) {
    for (int b : {0, 1, 64, 65, 128, 129, 255, 256, 257, 320, 321}) check({a, b, 0});
  }
  const auto& g = kGlm5NextFlash;
  for (int size : {17, 31, 511, 2047, 2048, 4095, 4096}) {
    for (int experts : {g.num_experts_per_tok, g.n_routed_experts}) {
      std::vector<int> counts(g.n_routed_experts);
      for (int route = 0; route < size * g.num_experts_per_tok; ++route) ++counts[route % experts];
      check(counts);
    }
  }
  CHECK(Glm5NextMoeTileBounds(2, 2 * span).all == 3);
  CHECK(Glm5NextMoeTileBounds(2, 2 * 65 + span - 1).high == 2);
}

// Count distinct blocks directly from the anchor and draft token positions.
static int CheckRollbackRange(const Glm5NextRollbackLayout& layout, int pos, int room) {
  const auto range = DsaRollbackRange(pos, pos + room, layout.kpool, layout.max_drafts_cap);
  int blocks = 0;
  int last = -1;
  for (int t = 0; t <= layout.max_drafts_cap && t < room; ++t) {
    const int block = (pos + t) / layout.kpool;
    if (block == last) continue;
    CHECK(range.first + blocks == block);
    ++blocks;
    last = block;
  }
  CHECK(range.count == blocks);
  CHECK(blocks <= layout.n_saved_blocks);
  return blocks;
}

static void TestRollbackCapacity(Glm5NextConfig cfg) {
  // Include every width accepted by the geometry, even beyond the fused kernel limit.
  for (int pool = 1; pool <= 64; ++pool) {
    cfg.geom.index_kpool = pool;
    cfg.geom.index_topk = 32 * pool;
    for (int drafts = 1; drafts <= Glm5NextRollbackLayout::kMaxDraftTokens; ++drafts) {
      const Glm5NextRollbackLayout layout(cfg, drafts);
      int worst = 0;
      for (int pos = 0; pos <= 2 * 64 + pool; ++pos) {
        for (int room = 0; room <= drafts + 2; ++room) {
          worst = std::max(worst, CheckRollbackRange(layout, pos, room));
        }
      }
      CHECK(layout.n_saved_blocks == worst);
    }
  }
}

int main() {
  TestGroupedMoeBounds();
  // 1. Static preset validity.
  CHECK(kGlm5NextFlash.IsValid());
  CHECK(kGlm5NextVision.IsValid());
  CHECK(kGlm5NextTiny.IsValid());
  CHECK(kGlm5NextVisionTiny.IsValid());
  auto overflow_patch = kGlm5NextVisionTiny;
  overflow_patch.in_channels = overflow_patch.temporal_patch_size = std::numeric_limits<int>::max();
  CHECK(!overflow_patch.IsValid());
  // CRU-M10: reject vision.hidden_size exceeding upper bound or overflowing 3 * hidden_size in signed int32.
  for (int bad_h : {715827883, 715827884, 65540}) {
    auto overflow_qkv = kGlm5NextVisionTiny;
    overflow_qkv.spatial_merge_size = 1;
    overflow_qkv.num_heads = 1;
    overflow_qkv.hidden_size = bad_h;
    CHECK(!overflow_qkv.IsValid());
  }
  {
    auto max_valid_vis = kGlm5NextVisionTiny;
    max_valid_vis.spatial_merge_size = 1;
    max_valid_vis.num_heads = 1;
    max_valid_vis.hidden_size = 65536;
    CHECK(max_valid_vis.IsValid());
  }
  CHECK(ExpectParseFails(
      R"({"model_type":"glm5_next","vision_config":{"spatial_merge_size":1,"num_heads":1,"hidden_size":715827884}})"));
  CHECK(ExpectParseFails(
      R"({"model_type":"glm5_next","vision_config":{"spatial_merge_size":1,"num_heads":1,"hidden_size":715827883}})"));
  CHECK(kGlm5NextFlash.DefaultNumKdaLayers() == 34);
  CHECK(kGlm5NextFlash.DefaultNumMlaLayers() == 11);
  CHECK(kGlm5NextVision.HeadDim() == 64);
  CHECK(kGlm5NextVision.GridPatchesPerSide() == 32);
  CHECK(kGlm5NextVision.MergedWidth() == 4096);

  // 2. Parse verbatim GLM-5.3-Flash EXL3 sc_2.60bpw config.json.
  const Glm5NextConfig cfg = ParseGlm5NextConfigJson(MakeRealGlm53FlashConfigJson());
  TestRollbackCapacity(cfg);
  CHECK(cfg.model_type == "glm5_next");
  CHECK(cfg.text_model_type == "glm5_next_text");
  CHECK(cfg.vision_model_type == "glm5_next_vision");
  CHECK(cfg.architectures.size() == 1 && cfg.architectures[0] == "Glm5NextForConditionalGeneration");
  CHECK(cfg.geom == kGlm5NextFlash);
  CHECK(cfg.has_vision);
  CHECK(cfg.vision == kGlm5NextVision);
  CHECK(cfg.NumKdaLayers() == 34);
  CHECK(cfg.NumMlaLayers() == 11);
  CHECK(cfg.NumDenseMlpLayers() == 3);
  CHECK(cfg.NumSparseMoeLayers() == 42);
  CHECK(cfg.eos_token_ids.size() == 3 && cfg.eos_token_ids[0] == 154820 && cfg.eos_token_ids[2] == 154829);
  CHECK(cfg.quant.quant_method == "exl3");
  CHECK(std::fabs(cfg.quant.bits - 2.6) < 1e-6);
  CHECK(cfg.quant.head_bits == 6 && cfg.quant.vision_bits == 6 && cfg.quant.mtp_bits == 4);
  CHECK(cfg.quant.codebook == "mul1");

  // 3. Directory detection and LoadGlm5NextConfig.
  const fs::path tmp = fs::temp_directory_path() / ("crucible_glm5next_cfg_" + std::to_string(::getpid()));
  fs::remove_all(tmp);
  fs::create_directories(tmp);
  {
    std::ofstream f(tmp / "config.json");
    f << MakeRealGlm53FlashConfigJson();
  }
  CHECK(IsGlm5NextCheckpoint(tmp.string()));
  const Glm5NextConfig loaded = LoadGlm5NextConfig(tmp.string());
  CHECK(loaded.geom == kGlm5NextFlash);
  CHECK(loaded.has_vision && loaded.vision == kGlm5NextVision);
  fs::remove_all(tmp);

  // 4. Fail-closed validation cases.
  CHECK(ExpectParseFails(R"({"model_type":"qwen4_moe"})"));
  CHECK(ExpectParseFails(R"({"model_type":"glm5_next","text_config":{"hidden_size":4294967328}})"));
  CHECK(ExpectParseFails(R"({"model_type":"glm5_next","text_config":{"scoring_func":"softmax"}})"));
  CHECK(ExpectParseFails(R"({"model_type":"glm5_next","text_config":{"topk_method":"greedy"}})"));
  CHECK(ExpectParseFails(R"({"model_type":"glm5_next","text_config":{"hidden_act":"gelu"}})"));
  CHECK(ExpectParseFails(R"({"model_type":"glm5_next","text_config":{"mla_use_nope":true,"qk_rope_head_dim":64,"qk_head_dim":320}})"));
  CHECK(ExpectParseFails(R"({"model_type":"glm5_next","text_config":{"layer_types":["linear_attention"]}})"));
  CHECK(ExpectParseFails(R"({"model_type":"glm5_next","text_config":{"num_hidden_layers":2,"first_k_dense_replace":1,"layer_types":["linear_attention","deepseek_sparse_attention"],"linear_attn_config":{"kda_layers":[1],"full_attn_layers":[0]}}})"));
  CHECK(ExpectParseFails(R"({"model_type":"glm5_next","text_config":{"num_hidden_layers":2,"first_k_dense_replace":1,"layer_types":["linear_attention","deepseek_sparse_attention"],"mlp_layer_types":["sparse","dense"]}})"));
  CHECK(ExpectParseFails(R"({"model_type":"glm5_next","vision_config":{"out_hidden_size":2048}})"));
  CHECK(ExpectParseFails(R"({"model_type":"glm5_next","quantization_config":{"quant_method":"exl3","codebook":"unknown"}})"));
  CHECK(ExpectParseFails(R"({"model_type":"glm5_next","quantization_config":{"quant_method":"awq"}})"));
  CHECK(ExpectParseFails("{not json"));

  // Review H2 + M5 regressions: indexer_types, non-object linear_attn_config, mla_use_nope=false / RoPE MLA,
  // vision head_dim not divisible by 4, and index_topk % index_kpool != 0 all fail closed.
  CHECK(ExpectParseFails(R"({"model_type":"glm5_next","text_config":{"indexer_types":["full"]}})"));
  CHECK(ExpectParseFails(R"({"model_type":"glm5_next","text_config":{"num_hidden_layers":2,"first_k_dense_replace":1,"layer_types":["linear_attention","deepseek_sparse_attention"],"indexer_types":["full","sliding"]}})"));
  CHECK(ExpectParseFails(R"({"model_type":"glm5_next","text_config":{"indexer_types":"full"}})"));
  CHECK(ExpectParseFails(R"({"model_type":"glm5_next","text_config":{"linear_attn_config":123}})"));
  CHECK(ExpectParseFails(R"({"model_type":"glm5_next","text_config":{"linear_attn_config":null}})"));
  CHECK(ExpectParseFails(R"({"model_type":"glm5_next","text_config":{"mla_use_nope":false,"qk_nope_head_dim":192,"qk_rope_head_dim":64,"qk_head_dim":256}})"));
  CHECK(ExpectParseFails(R"({"model_type":"glm5_next","text_config":{"mla_use_nope":false,"qk_nope_head_dim":256,"qk_rope_head_dim":0,"qk_head_dim":256}})"));
  CHECK(ExpectParseFails(R"({"model_type":"glm5_next","text_config":{"index_topk":2050,"index_kpool":4}})"));
  {
    Glm5NextVisionGeometry bad_v = kGlm5NextVision;
    bad_v.hidden_size = 32 * 6;  // num_heads=32 -> head_dim=6 (even, NOT multiple of 4)
    bad_v.num_heads = 32;
    CHECK(!bad_v.IsValid());
  }
  CHECK(ExpectParseFails(R"({"model_type":"glm5_next","vision_config":{"hidden_size":192,"num_heads":32,"out_hidden_size":4096}})"));

  // Review H1 regression: default-constructed Glm5NextConfig{} (empty layer_types/mlp_layer_types)
  // must throw std::invalid_argument instead of reading OOB or returning 0 bytes!
  {
    Glm5NextConfig empty_cfg;
    bool slot_threw = false;
    try {
      (void)PlanGlm5NextSlotBytes(empty_cfg, 1024);
    } catch (const std::invalid_argument&) {
      slot_threw = true;
    }
    CHECK(slot_threw);

    bool arena_threw = false;
    try {
      (void)PlanGlm5NextWeightArenas(empty_cfg);
    } catch (const std::invalid_argument&) {
      arena_threw = true;
    }
    CHECK(arena_threw);
  }

  // Review H1 regression: huge dimensions that would overflow signed 32-bit int must stay UB-free under UBSan!
  {
    Glm5NextConfig big_cfg = cfg;
    big_cfg.geom.num_hidden_layers = 2;
    big_cfg.geom.first_k_dense_replace = 1;
    big_cfg.layer_types = {LayerKind::kLinearKda, LayerKind::kMlaDsa};
    big_cfg.mlp_layer_types = {MlpKind::kDense, MlpKind::kSparseMoe};
    // MlaQWidth() + MlaVWidth() > INT32_MAX (each is 64 * 20_000_000 = 1.28e9 < INT32_MAX, sum = 2.56e9 > INT32_MAX),
    // and num_experts_per_tok * moe_intermediate_size * 2 > INT32_MAX.
    big_cfg.geom.qk_head_dim = 20000000;
    big_cfg.geom.qk_nope_head_dim = 20000000;
    big_cfg.geom.v_head_dim = 20000000;
    big_cfg.geom.n_routed_experts = 16;
    big_cfg.geom.num_experts_per_tok = 8;
    big_cfg.geom.moe_intermediate_size = 200000000;
    big_cfg.vision.depth = 1;
    big_cfg.vision.hidden_size = kVisionMaxHiddenSize;
    big_cfg.vision.num_heads = 16;
    big_cfg.vision.spatial_merge_size = 1;
    CHECK(big_cfg.geom.IsValid());
    CHECK(big_cfg.vision.IsValid());
    const auto big_plan = PlanGlm5NextMemoryBytes(big_cfg, 0, 0, 1, 64, 0, 1);
    CHECK(big_plan.workspace_bytes > 0);
    const auto big_arenas = PlanGlm5NextWeightArenas(big_cfg);
    CHECK(big_arenas.TotalBytes() > 0);

    // Extreme routed expert count cleanly throws std::overflow_error on 64-bit size_t overflow.
    big_cfg.geom.n_routed_experts = 2000000000;
    big_cfg.geom.moe_intermediate_size = 2000000000;
    bool overflow_threw = false;
    try {
      (void)PlanGlm5NextWeightArenas(big_cfg);
    } catch (const std::overflow_error&) {
      overflow_threw = true;
    }
    CHECK(overflow_threw);
  }

  // 5. 128 GB UMA slot and total memory planner verification (101.3 GiB weights).
  const size_t gib = size_t(1u) << 30;
  const size_t weights_101_3g = size_t(101.3 * double(gib));
  const size_t uma_128g_usable = 125u * gib;
  const size_t reserve_10g = 10u * gib;

  const auto slot_256k = PlanGlm5NextSlotBytes(cfg, 262144);
  // 34 * 64 * 128 * 128 * 2 = 71,303,168 B (~71.3 MB / 68.0 MiB)
  CHECK(slot_256k.kda_recurrent_bytes == size_t(34) * 64 * 128 * 128 * 2);
  // 11 * 262144 * (512 + 4) = 1,487,929,344 B (~1.39 GiB; latent alone is 11*512 = 5.5 KiB/tok)
  CHECK(slot_256k.mla_latent_kv_bytes == size_t(11) * 262144 * 516);
  // The indexer keeps both the raw key tail and the gate tail.
  CHECK(slot_256k.dsa_indexer_bytes == size_t(11) * (size_t(65536) * 128 * 2 + size_t(2) * 4 * 128 * 4));
  // 1-layer MTP shares DSA indexer keys -> only 1 * 262144 * 516 bytes (~129 MiB).
  CHECK(slot_256k.mtp_state_bytes == size_t(262144) * 516);
  CHECK(slot_256k.TotalBytes() < 2u * gib);  // ~1.76 GiB per 256K slot!

  // Only the vision plan reserves an image. The smaller arena changes the two longest context fits.
  auto text_cfg = cfg;
  text_cfg.has_vision = false;
  const auto plan_4x256k = PlanGlm5NextMemoryBytes(cfg, weights_101_3g, reserve_10g, /*streams=*/4, 262144, /*cache_mib=*/2048);
  CHECK(plan_4x256k.head_q2_bytes == 178421760u);
  using Mode = Glm5NextHeadMode;
  using Hint = crucible::HeadScreenHint;
  for (int r = 0; r <= 17; ++r) {
    CHECK(!UseGlm5NextTargetHead(Mode::kOff, Hint::kGreedy, r));
    CHECK(!UseGlm5NextTargetHead(Mode::kOn, Hint::kExact, r));
    CHECK(UseGlm5NextTargetHead(Mode::kAuto, Hint::kGreedy, r) == (r > 0 && r <= 10));
    CHECK(UseGlm5NextTargetHead(Mode::kAuto, Hint::kTopK, r) == (r > 0 && r <= 4));
    CHECK(UseGlm5NextTargetHead(Mode::kOn, Hint::kGreedy, r) == (r > 0 && r <= 16));
    CHECK(UseGlm5NextTargetHead(Mode::kOn, Hint::kTopK, r) == (r > 0 && r <= 16));
  }
  for (int slots = 1; slots <= 4; ++slots) {
    CHECK(Glm5NextLogitRows(slots) == 16);
    const auto small = PlanGlm5NextMemoryBytes(cfg, 0, 0, slots, 262144, 0);
    CHECK(small.workspace_bytes == plan_4x256k.workspace_bytes);
    CHECK(small.head_q2_bytes == plan_4x256k.head_q2_bytes);
  }
  CHECK(Glm5NextHeadQ2Bytes(4096, 154880, true) == 0);
  CHECK(Glm5NextHeadQ2Bytes(4096, 154881, false) == 0);
  CHECK(Glm5NextHeadQ2Bytes(2048, 154880, false) == 0);
  constexpr size_t available = (size_t(1) << 30) + 178421760u;
  CHECK(Glm5NextHeadFits(available, available, plan_4x256k.head_q2_bytes));
  CHECK(!Glm5NextHeadFits(available - 1, available, plan_4x256k.head_q2_bytes));
  CHECK(!Glm5NextHeadFits(available, available - 1, plan_4x256k.head_q2_bytes));
  CHECK(!Glm5NextHeadFits(available, available, 0));
  CHECK(!plan_4x256k.FitsBudget(uma_128g_usable));
  CHECK(plan_4x256k.total_need_bytes - plan_4x256k.vision_workspace_bytes <= uma_128g_usable);

  const auto plan_2x524k = PlanGlm5NextMemoryBytes(cfg, weights_101_3g, reserve_10g, /*streams=*/2, 524288, /*cache_mib=*/2048);
  CHECK(plan_2x524k.FitsBudget(uma_128g_usable));
  CHECK(plan_2x524k.total_need_bytes - plan_2x524k.vision_workspace_bytes <= uma_128g_usable);

  const auto plan_1x524k = PlanGlm5NextMemoryBytes(cfg, weights_101_3g, reserve_10g, /*streams=*/1, 524288, /*cache_mib=*/4096);
  CHECK(plan_1x524k.FitsBudget(uma_128g_usable));

  const auto plan_1x1m = PlanGlm5NextMemoryBytes(cfg, weights_101_3g, reserve_10g, /*streams=*/1, 1048576, /*cache_mib=*/2048);
  CHECK(plan_1x1m.FitsBudget(uma_128g_usable));
  CHECK(plan_1x1m.total_need_bytes - plan_1x1m.vision_workspace_bytes <= uma_128g_usable);

  // Odd lengths require independent rounding of the FP8 rows and FP32 scales.
  for (int ctx_len : {1, 257, 65537, 262144, 524288, 1048576}) {
    const size_t planned = PlanGlm5NextSlotBytes(cfg, ctx_len).TotalBytes();
    const size_t actual = ComputeGlm5NextDeviceStateAllocBytes(cfg, ctx_len);
    CHECK(actual > 0 && actual == planned);
  }
  CHECK(ComputeGlm5NextDeviceStateAllocBytes(cfg, 262144) <= size_t(1.7625 * double(gib)));

  // FP32 KDA state option doubles KDA recurrent bytes cleanly.
  Glm5NextSlotStorageOptions fp32_kda;
  fp32_kda.kda_state_elem_bytes = 4;
  const auto slot_256k_fp32 = PlanGlm5NextSlotBytes(cfg, 262144, fp32_kda);
  CHECK(slot_256k_fp32.kda_recurrent_bytes == 2 * slot_256k.kda_recurrent_bytes);

  // 6. 3-arena weight layout estimator sanity check.
  const auto arenas = PlanGlm5NextWeightArenas(cfg, /*moe_k=*/3, /*attn_k=*/4, /*head_k=*/6);
  CHECK(arenas.arena0_ffn_layers.size() == 45);
  CHECK(arenas.AllocationCount() == 47);
  CHECK(arenas.TotalBytes() > 90u * gib && arenas.TotalBytes() < 140u * gib);

  // 7. Calibrated adaptive MTP draft depth controller (Glm5NextAdaptiveDraftState).
  {
    Glm5NextAdaptiveDraftState st;
    // Respects k_cap == 0 and k_cap == 1 ceilings.
    CHECK(st.ChooseDraftDepth(0, 1) == 0);
    CHECK(st.ChooseDraftDepth(0, 4) == 0);
    CHECK(st.ChooseDraftDepth(1, 1) == 1);
    CHECK(st.ChooseDraftDepth(1, 4) == 1);
    // Initial optimistic prior drafts k=3 on both C=1 and C=4 (calibrated to measured gfx1151 step cost ratios).
    CHECK(st.ChooseDraftDepth(3, 1) == 3);
    CHECK(st.ChooseDraftDepth(3, 4) == 3);

    // Code-like high acceptance keeps k=3 on C=1.
    Glm5NextAdaptiveDraftState code_st;
    const float high_p[3] = {0.95f, 0.90f, 0.85f};
    for (int i = 0; i < 10; ++i) code_st.Observe(3, 3, 3, high_p, 3);
    CHECK(code_st.ChooseDraftDepth(3, 1) == 3);
    CHECK(code_st.ChooseDraftDepth(3, 4) == 3);
    CHECK(code_st.survival[0] >= code_st.survival[1] && code_st.survival[1] >= code_st.survival[2]);
    CHECK(code_st.survival[0] <= 0.99f && code_st.survival[2] >= 0.02f);

    // Prose-like lower tail acceptance (draft 0 accepted, drafts 1 & 2 rejected) drops depth below 3 on C=1 and C=4.
    Glm5NextAdaptiveDraftState prose_st;
    const float prose_p[3] = {0.85f, 0.45f, 0.30f};
    for (int i = 0; i < 16; ++i) prose_st.Observe(3, 3, 1, prose_p, 3);
    CHECK(prose_st.ChooseDraftDepth(3, 1) < 3);
    CHECK(prose_st.ChooseDraftDepth(3, 4) <= 2);

    // Collapsed acceptance (0 accepted repeatedly) drops all the way to k=0 on both C=1 and C=4, even for k_cap=1!
    Glm5NextAdaptiveDraftState cold_st;
    for (int i = 0; i < 20; ++i) cold_st.Observe(3, 3, 0, nullptr, 3);
    CHECK(cold_st.ChooseDraftDepth(3, 1) == 0);
    CHECK(cold_st.ChooseDraftDepth(3, 4) == 0);
    CHECK(cold_st.ChooseDraftDepth(1, 1) == 0);

    // Periodic upward probe: after 12 steps below cap, ChooseDraftDepth probes best_k + 1 (clamped to cap).
    for (int i = 0; i < 12; ++i) cold_st.Observe(0, 0, 0, nullptr, 3);
    CHECK(cold_st.ChooseDraftDepth(3, 1) == 1);
    CHECK(cold_st.ChooseDraftDepth(1, 1) == 1);

    // Upward recovery via full_accept_streak >= 2.
    Glm5NextAdaptiveDraftState rec_st;
    for (int i = 0; i < 12; ++i) rec_st.Observe(3, 3, 1, nullptr, 3);
    const int base_k = rec_st.ChooseDraftDepth(3, 4);
    CHECK(base_k >= 1 && base_k < 3);
    rec_st.Observe(base_k, base_k, base_k, nullptr, 3);
    rec_st.Observe(base_k, base_k, base_k, nullptr, 3);
    CHECK(rec_st.ChooseDraftDepth(3, 4) >= base_k + 1);

    // Stage B confidence pruning: high confidence keeps all 3, weak tail prunes cleanly, NaN/<=0 breaks immediately.
    const float p_all[3] = {0.95f, 0.90f, 0.85f};
    const float p_mid[3] = {0.80f, 0.30f, 0.90f};  // cum_p = 0.80, 0.24 (< 0.34 C=1 / < 0.46 C=4)
    const float p_weak[3] = {0.10f, 0.99f, 0.99f};
    const float p_nan[3] = {0.95f, std::numeric_limits<float>::quiet_NaN(), 0.99f};
    const float p_neg[3] = {-0.5f, 0.99f, 0.99f};
    CHECK(st.PruneByConfidence(p_all, 3, 1) == 3);
    CHECK(st.PruneByConfidence(p_all, 3, 4) == 3);
    CHECK(st.PruneByConfidence(p_mid, 3, 1) == 1);
    CHECK(st.PruneByConfidence(p_mid, 3, 4) == 1);
    CHECK(st.PruneByConfidence(p_weak, 3, 1) == 0);
    CHECK(st.PruneByConfidence(p_nan, 3, 1) == 1);
    CHECK(st.PruneByConfidence(p_neg, 3, 1) == 0);
    CHECK(st.PruneByConfidence(nullptr, 3, 1) == 0);
    CHECK(st.PruneByConfidence(p_all, 0, 1) == 0);
    // Stricter floor for concurrent C=4 than C=1.
    const float p_border[3] = {0.22f, 0.90f, 0.90f};
    CHECK(st.PruneByConfidence(p_border, 3, 1) == 1);
    CHECK(st.PruneByConfidence(p_border, 3, 4) == 0);

    // v0.44.26: Adaptive MTP depth up to k=7 climbs on high acceptance and prunes weak tails cleanly.
    CHECK(Glm5NextAdaptiveDraftState::kMaxDepth == 7);
    Glm5NextAdaptiveDraftState deep_st;
    const float high_p7[7] = {0.97f, 0.96f, 0.95f, 0.94f, 0.93f, 0.92f, 0.91f};
    for (int i = 0; i < 16; ++i) {
      const int kd = deep_st.ChooseDraftDepth(7, 1);
      deep_st.Observe(kd, kd, kd, high_p7, 7);
    }
    CHECK(deep_st.ChooseDraftDepth(7, 1) == 7);
    CHECK(deep_st.PruneByConfidence(high_p7, 7, 1) == 7);
    const float tail_drop7[7] = {0.95f, 0.92f, 0.90f, 0.85f, 0.25f, 0.90f, 0.90f};
    CHECK(deep_st.PruneByConfidence(tail_drop7, 7, 1) == 4);
    Glm5NextAdaptiveDraftState prose7;
    const float prose_p7[7] = {0.82f, 0.40f, 0.25f, 0.20f, 0.15f, 0.10f, 0.10f};
    for (int i = 0; i < 16; ++i) prose7.Observe(4, 4, 1, prose_p7, 7);
    CHECK(prose7.ChooseDraftDepth(7, 1) <= 2);
  }

  // 8. v0.44.7 Prefill MALL-strip K=6 sizing + MLA chunk=1024 scratch + 4K UMA budget checks.
  {
    CHECK(kGlm5NextHalfCopyMaxBytes == size_t(16) * 1024u * 1024u);
    CHECK(kGlm5NextHalfCopyMaxElems == size_t(8) * 1024u * 1024u);
    CHECK(kGlm5NextDefaultMlaPrefillChunk == 1024);
    CHECK(kGlm5NextMoeTaskRowSpan == 256);

    // Every GLM-5.3-Flash K=6 matrix strip fits strictly inside 16 MiB (< 32 MiB MALL) and is 128-aligned.
    const int kda_qkv_strip = ComputeGlm5NextHalfCopyStripCols(4096, 24576);
    CHECK(kda_qkv_strip == 2048);
    CHECK(size_t(4096) * size_t(kda_qkv_strip) * 2u <= kGlm5NextHalfCopyMaxBytes);
    CHECK((kda_qkv_strip % 128) == 0);

    const int mla_o_strip = ComputeGlm5NextHalfCopyStripCols(16384, 4096);
    CHECK(mla_o_strip == 512);
    CHECK(size_t(16384) * size_t(mla_o_strip) * 2u <= kGlm5NextHalfCopyMaxBytes);
    CHECK((mla_o_strip % 128) == 0);

    const int kda_o_strip = ComputeGlm5NextHalfCopyStripCols(8192, 4096);
    CHECK(kda_o_strip == 1024);
    CHECK(size_t(8192) * size_t(kda_o_strip) * 2u <= kGlm5NextHalfCopyMaxBytes);

    const int mla_qb_strip = ComputeGlm5NextHalfCopyStripCols(1536, 16384);
    CHECK(mla_qb_strip == 4096);
    CHECK(size_t(1536) * size_t(mla_qb_strip) * 2u <= kGlm5NextHalfCopyMaxBytes);

    const int dense_gu_strip = ComputeGlm5NextHalfCopyStripCols(4096, 12288);
    CHECK(dense_gu_strip == 2048);
    CHECK(size_t(4096) * size_t(dense_gu_strip) * 2u <= kGlm5NextHalfCopyMaxBytes);

    const int dense_dn_strip = ComputeGlm5NextHalfCopyStripCols(12288, 4096);
    CHECK(dense_dn_strip == 640);
    CHECK(size_t(12288) * size_t(dense_dn_strip) * 2u <= kGlm5NextHalfCopyMaxBytes);

    // Small matrices fit in a single strip (full out_dim).
    CHECK(ComputeGlm5NextHalfCopyStripCols(4096, 2048) == 2048);
    CHECK(ComputeGlm5NextHalfCopyStripCols(2048, 4096) == 4096);

    // Fail-closed edge cases: unaligned or non-positive dims or tiny cap return 0.
    CHECK(ComputeGlm5NextHalfCopyStripCols(0, 4096) == 0);
    CHECK(ComputeGlm5NextHalfCopyStripCols(4096, 0) == 0);
    CHECK(ComputeGlm5NextHalfCopyStripCols(4096, 64) == 0);
    CHECK(ComputeGlm5NextHalfCopyStripCols(4096, 192) == 0);
    CHECK(ComputeGlm5NextHalfCopyStripCols(4096, 4096, 1024u) == 0);

    // MLA chunk=1024 scratch: 64-head R=512 uses 2B BF16/FP16 elements -> 64 MiB q_abs + 64 MiB o_lat = 128 MiB!
    const size_t mla_1024 = ComputeGlm5NextMlaChunkScratchBytes(cfg.geom, /*max_rows=*/2048, 1024);
    CHECK(mla_1024 == size_t(128) * 1024u * 1024u);
    // Small max_rows=16 still keeps >= 32 * nh * R * 4 B q_abs floor for batched decode fast dispatch!
    const size_t mla_decode = ComputeGlm5NextMlaChunkScratchBytes(cfg.geom, /*max_rows=*/16, 1024);
    CHECK(mla_decode >= size_t(32) * 64u * 512u * 4u);

    // Independent lower bound: disjoint stream, KDA, MLA, dense, MoE and shared scratch only.
    CHECK(Glm5NextRollbackLayout::kMaxDraftTokens == 15);
    CHECK(Glm5NextLogitRows(1) == 16);
    CHECK(Glm5NextLogitRows(4) == 16);
    CHECK(Glm5NextLogitRows(8) == 32);
    CHECK(Glm5NextLogitRows(20) == 32);
    // H2 regression: VerifyStep draft-row allocation must stay <= ws_budget even when B < ws_budget < 2 * B!
    for (int B : {1, 2, 4, 8, 16, 17, 20, 31, 32}) {
      const int ws_budget = Glm5NextLogitRows(B);
      const int per_slot_ws = std::max(0, (ws_budget / B) - 1);
      int used = 0;
      for (int b = 0; b < B; ++b) {
        const int avail = std::max(0, (ws_budget - B) - used);
        const int base_keep = std::min({15, std::max(1, per_slot_ws), avail});
        used += base_keep;
      }
      CHECK(B + used <= ws_budget);
    }
    {
      const Glm5NextRollbackLayout rb_layout(cfg);
      CHECK(rb_layout.max_drafts_cap == 15);
      CHECK(rb_layout.n_saved_blocks == 5);
      CHECK(rb_layout.verify_kda_replay_offset >= rb_layout.verify_snap_offset);
      CHECK(rb_layout.verify_mla_offset >= rb_layout.verify_kda_replay_offset);
      CHECK(rb_layout.total_bytes == 257330176u);  // The Rust fit check uses the same replay layout.
      auto single = cfg;
      single.geom.index_kpool = 1;
      CHECK(Glm5NextRollbackLayout(single).total_bytes == 257285120u);
    }
    // A score row and the following IDs share the idle KDA allocation during prefill.
    for (size_t blocks : {0u, 1023u, 1024u, 1025u, 2048u, 3072u, 65536u, 1u << 20}) {
      const bool pad = blocks && blocks < (1u << 20) && blocks % 1024 == 0;
      CHECK(DsaScorePitch(blocks) == blocks + (pad ? 64 : 0));
    }
    // The router writes all rows. Grouped outputs use a bounded chunk, including non-divisors of 32768.
    for (int rows : {16, 31, 257, 1024, 2048, 4096}) {
      const Glm5NextWorkspaceLayout ws(cfg, rows, 262144, 128, 16, false);
      const size_t routes = size_t(rows) * 32;
      const size_t grouped = std::min(routes, size_t(32768));
      CHECK(ws.o_tkw - ws.o_tkid >= routes * sizeof(int));
      CHECK(ws.o_mg - ws.o_tkw >= routes * sizeof(float));
      CHECK(ws.o_mxhu - ws.o_mxhg >= grouped * cfg.geom.hidden_size * sizeof(uint16_t));
      CHECK(ws.o_meor - ws.o_mtor >= grouped * sizeof(int));
      CHECK(ws.moe_fp32_part_tk_cap >= 2u * 16 * 32);
      CHECK(ws.moe_chunk_tokens == rows);  // The stock k=8 prefill keeps its original grid.
      for (int k = 1; k <= 32; ++k) {
        const Glm5NextMoeRoute route{k, k != 8};
        const int chunk = route.ChunkTokens(rows);
        CHECK(chunk == std::min(rows, 32768 / std::max(8, k)));
        CHECK(size_t(chunk * k) <= grouped);
        CHECK(route.Fp32PartTk(rows) <= ws.moe_fp32_part_tk_cap);
        CHECK(route.Fp32PartTk(rows) >= size_t(16 * k * 2));
        CHECK(Glm5NextMoeTileBounds(288, chunk * k).all * 32 <= kGlm5NextMaxMoeTasksPerBucket);
      }
    }
    auto grouped = cfg.geom;
    CHECK(Glm5NextMaxThinkingTopK(grouped) == 32);
    grouped.n_group = 16;
    grouped.topk_group = 1;
    CHECK(Glm5NextMaxThinkingTopK(grouped) == 18);
    grouped.first_k_dense_replace = grouped.num_hidden_layers;
    CHECK(Glm5NextMaxThinkingTopK(grouped) == 0);
    // The device router cannot populate a route if its expert or group table would overflow.
    for (int groups : {1, 64}) {
      auto unsupported = cfg;
      unsupported.geom.n_routed_experts = groups == 1 ? 513 : 512;
      unsupported.geom.n_group = groups;
      CHECK(Glm5NextMaxThinkingTopK(unsupported.geom) == 0);
      bool refused = false;
      try {
        (void)Glm5NextWorkspaceLayout(unsupported, 16, 64, 128, 16, false);
      } catch (const std::invalid_argument&) {
        refused = true;
      }
      CHECK(refused);
    }
    for (int rows : {2048, 4096}) {
      const auto plan = PlanGlm5NextMemoryBytes(cfg, weights_101_3g, reserve_10g, 4, 262144, 2048, rows);
      const size_t minimum = size_t(rows) * 1081344 + (128u << 20);
      const Glm5NextRollbackLayout rb_ref(cfg);
      CHECK(plan.workspace_bytes >= minimum);
      CHECK(plan.workspace_bytes == (rows == 2048 ? 3184981760ull : 4921775872ull));
      CHECK(plan.rollback_bytes == 4 * rb_ref.total_bytes);
      CHECK(plan.per_slot_bytes == 1889136640u);
      CHECK(plan.slot_breakdown.TotalBytes() == plan.per_slot_bytes);
      // Each 28x28 tile needs four patches. A rectangular image can use all 5,349 tiles.
      // One residual and three reusable panels, each wide enough for the MLP.
      constexpr size_t tile_floats = 4 * (1024 + 3 * 4096);
      CHECK(plan.vision_workspace_bytes == 5349 * tile_floats * sizeof(float));
      Glm5NextSlotStorageOptions no_draft;
      no_draft.include_mtp = false;
      const auto ar = PlanGlm5NextMemoryBytes(cfg, weights_101_3g, reserve_10g, 4, 262144, 2048, rows, no_draft);
      CHECK(ar.rollback_bytes == 0 && ar.total_need_bytes + plan.rollback_bytes == plan.total_need_bytes);
      no_draft.head_screen = false;
      const auto plain = PlanGlm5NextMemoryBytes(cfg, weights_101_3g, reserve_10g, 4, 262144, 2048, rows, no_draft);
      CHECK(!plain.head_q2_bytes && plain.total_need_bytes + ar.head_q2_bytes == ar.total_need_bytes);
      const auto exact = PlanGlm5NextMemoryBytes(cfg, 0, 0, 4, 262144, 0, rows, {}, 128, true);
      CHECK(exact.workspace_bytes == (rows == 2048 ? 3319199488ull : 5190211328ull));
      CHECK(plan.total_need_bytes >= plan.weights_bytes + plan.reserve_bytes + plan.slots_total_bytes +
            plan.conversation_cache_bytes + plan.vision_workspace_bytes + minimum + 4 * rb_ref.total_bytes);
      CHECK(plan.FitsBudget(plan.total_need_bytes));
      CHECK(!plan.FitsBudget(plan.total_need_bytes - 1));
    }

    const auto small = PlanGlm5NextMemoryBytes(cfg, 0, 0, 1, 64, 0);
    CHECK(small.vision_workspace_bytes * 5349 == plan_4x256k.vision_workspace_bytes * 64);
    CHECK(PlanGlm5NextMemoryBytes(text_cfg, 0, 0, 1, 64, 0).vision_workspace_bytes == 0);
    for (int ctx : {1, 9, 256, 3025, 4096, 5349, 5350}) {
      const auto vision = PlanGlm5NextMemoryBytes(cfg, 0, 0, 1, ctx, 0);
      const auto text = PlanGlm5NextMemoryBytes(text_cfg, 0, 0, 1, ctx, 0);
      CHECK(vision.vision_workspace_bytes == size_t(std::min(ctx, 5349)) * 13 * 4096 * sizeof(float));
      CHECK(vision.total_need_bytes - vision.vision_workspace_bytes == text.total_need_bytes);
    }

    // 4K prefill needs more scratch than the default grid.
    const auto plan_4x256k_p4k =
        PlanGlm5NextMemoryBytes(cfg, weights_101_3g, reserve_10g, /*streams=*/4, 262144, /*cache_mib=*/2048,
                                /*max_prefill_rows=*/4096);
    CHECK(!plan_4x256k_p4k.FitsBudget(uma_128g_usable));
  }

  if (g_failures != 0) {
    std::fprintf(stderr, "glm5next_config_arena_test: %d failures\n", g_failures);
    return 1;
  }
  std::printf("glm5next_config_arena_test: PASS (256K slot=%.2f GiB, 4x256K=%.2f GiB, 2x524K=%.2f GiB, 1x1M=%.2f GiB)\n",
              double(slot_256k.TotalBytes()) / double(gib),
              double(plan_4x256k.total_need_bytes) / double(gib),
              double(plan_2x524k.total_need_bytes) / double(gib),
              double(plan_1x1m.total_need_bytes) / double(gib));
  return 0;
}
