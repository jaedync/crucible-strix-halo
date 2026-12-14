// Unit tests for DeepseekV41Geometry, fail-closed DeepseekV41Config JSON parser, and 128 GiB UMA planner.
#include "../../engine/model/deepseekv41/arena_plan.h"
#include "../../engine/model/deepseekv41/config.h"
#include "../../engine/model/deepseekv41/geometry.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;
using namespace crucible::deepseekv41;

static int g_failures = 0;

#define CHECK(cond)                                                        \
  do {                                                                     \
    if (!(cond)) {                                                         \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      ++g_failures;                                                        \
    }                                                                      \
  } while (0)

static std::string MakeOfficialDeepseekV41Exl3ConfigJson() {
  return R"({
    "architectures": ["DeepseekV41ForCausalLM"],
    "model_type": "deepseek_v41",
    "dtype": "bfloat16",
    "bos_token_id": 0,
    "eos_token_id": 1,
    "pad_token_id": 2,
    "image_token_id": 129264,
    "quantization_config": {
      "quant_method": "exl3",
      "version": "1.6.5",
      "bits": 1.68,
      "head_bits": 6,
      "out_scales": "auto",
      "codebook": "mul1",
      "vision_bits": 6,
      "mtp_bits": 2
    },
    "text_config": {
      "model_type": "deepseek_v41_text",
      "vocab_size": 129280,
      "hidden_size": 5120,
      "moe_intermediate_size": 2304,
      "num_hidden_layers": 40,
      "num_attention_heads": 64,
      "num_key_value_heads": 1,
      "head_dim": 512,
      "qk_rope_head_dim": 64,
      "q_lora_rank": 1280,
      "o_lora_rank": 1024,
      "o_groups": 8,
      "swiglu_limit": 10.0,
      "rms_norm_eps": 1e-20,
      "tie_word_embeddings": false,
      "max_position_embeddings": 1048576,
      "rope_theta": 10000,
      "rope_scaling": {
        "rope_type": "yarn",
        "factor": 16,
        "beta_fast": 32,
        "beta_slow": 1,
        "original_max_position_embeddings": 65536
      },
      "n_routed_experts": 384,
      "n_shared_experts": 1,
      "num_experts_per_tok": 6,
      "scoring_func": "sqrtsoftplus",
      "topk_method": "noaux_tc",
      "norm_topk_prob": true,
      "routed_scaling_factor": 1.5,
      "sliding_window": 128,
      "compress_ratios": [
        0,0,
        2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,
        1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,
        0,0,0
      ],
      "compress_rope_theta": 160000,
      "kv_source_layer_ids": [2, 8, 14, 20],
      "index_source_layer_ids": [2, 8, 14, 20, 24, 28, 32, 36],
      "index_n_heads": 32,
      "index_head_dim": 128,
      "index_topk": 512,
      "candidate_source_layer_id": 20,
      "candidate_topk_blocks": 2048,
      "candidate_block_size": 8,
      "hc_mult": 4,
      "hc_sinkhorn_iters": 20,
      "hc_eps": 1e-06,
      "engram_layer_ids": [1, 14],
      "engram_num_embeddings": [384006168, 384016682],
      "engram_max_ngram_size": 4,
      "engram_vocab_size": 16000000,
      "engram_n_heads": 8,
      "engram_head_dim": 256,
      "engram_pad_token_id": 2,
      "engram_compressed_vocab_size": 99092,
      "num_nextn_predict_layers": 3,
      "dspark_block_size": 5,
      "dspark_noise_token_id": 128799,
      "dspark_target_layer_ids": [37, 38, 39],
      "dspark_markov_rank": 256,
      "dspark_n_routed_experts": 128,
      "dspark_num_experts_per_tok": 3
    },
    "vision_config": {
      "model_type": "deepseek_v41_vision",
      "num_hidden_layers": 32,
      "hidden_size": 1024,
      "num_attention_heads": 16,
      "intermediate_size": 2816,
      "patch_size": 14,
      "rope_theta": 10000,
      "downsample_ratio": 3,
      "max_image_tokens": 1024,
      "min_pixels": 295936,
      "max_wh_ratio": null
    }
  })";
}

static bool ParseThrows(const std::string& json) {
  try {
    (void)ParseDeepseekV41ConfigJson(json);
    return false;
  } catch (const std::exception&) {
    return true;
  }
}

int main() {
  // 1. Official 1.68bpw config parse matches kDeepseekV41Flash exactly.
  const DeepseekV41Config cfg = ParseDeepseekV41ConfigJson(MakeOfficialDeepseekV41Exl3ConfigJson());
  CHECK(cfg.geom == kDeepseekV41Flash);
  CHECK(cfg.has_vision);
  CHECK(cfg.vision == kDeepseekV41Vision);
  CHECK(cfg.quant.quant_method == "exl3");
  CHECK(cfg.quant.codebook == "mul1");
  CHECK(cfg.quant.head_bits == 6);
  CHECK(cfg.quant.mtp_bits == 2);
  CHECK(cfg.quant.vision_bits == 6);
  CHECK(cfg.kv_source_layer_ids == std::vector<int>({2, 8, 14, 20}));
  CHECK(cfg.index_source_layer_ids == std::vector<int>({2, 8, 14, 20, 24, 28, 32, 36}));
  CHECK(cfg.engram_layer_ids == std::vector<int>({1, 14}));
  CHECK(cfg.engram_num_embeddings == std::vector<int64_t>({384006168LL, 384016682LL}));
  CHECK(cfg.ActiveKvSourceFor(0) == -1);
  CHECK(cfg.ActiveKvSourceFor(2) == 2);
  CHECK(cfg.ActiveKvSourceFor(7) == 2);
  CHECK(cfg.ActiveKvSourceFor(19) == 14);
  CHECK(cfg.ActiveKvSourceFor(39) == 20);

  // 2. Fail-closed rejections.
  CHECK(ParseThrows(R"({"model_type":"glm5_next"})"));
  // Unsupported EXL3 codebook.
  {
    std::string bad = MakeOfficialDeepseekV41Exl3ConfigJson();
    bad.replace(bad.find("\"mul1\""), 6, "\"mcg\"");
    CHECK(ParseThrows(bad));
  }
  // kv_source_layer_id not in index_source_layer_ids.
  {
    std::string bad = MakeOfficialDeepseekV41Exl3ConfigJson();
    bad.replace(bad.find("[2, 8, 14, 20, 24, 28, 32, 36]"), 30, "[8, 14, 20, 24, 28, 32, 36]");
    CHECK(ParseThrows(bad));
  }
  // Mismatched engram_layer_ids vs engram_num_embeddings.
  {
    std::string bad = MakeOfficialDeepseekV41Exl3ConfigJson();
    bad.replace(bad.find("[384006168, 384016682]"), 22, "[384006168]");
    CHECK(ParseThrows(bad));
  }
  // Signed 32-bit overflow attempts (High #4 regressions).
  {
    std::string bad = MakeOfficialDeepseekV41Exl3ConfigJson();
    bad.replace(bad.find("\"hidden_size\": 5120"), 19, "\"hidden_size\": 1073741824");
    CHECK(ParseThrows(bad));
  }
  {
    std::string bad = MakeOfficialDeepseekV41Exl3ConfigJson();
    bad.replace(bad.find("\"num_attention_heads\": 64"), 25, "\"num_attention_heads\": 65536");
    bad.replace(bad.find("\"head_dim\": 512"), 15, "\"head_dim\": 65536");
    CHECK(ParseThrows(bad));
  }
  // YaRN invalid theta / beta regressions (avoid NaN/Inf in PrecomputeRopeTable).
  {
    std::string bad = MakeOfficialDeepseekV41Exl3ConfigJson();
    bad.replace(bad.find("\"compress_rope_theta\": 160000"), 29, "\"compress_rope_theta\": 1.0");
    CHECK(ParseThrows(bad));
  }
  {
    std::string bad = MakeOfficialDeepseekV41Exl3ConfigJson();
    bad.replace(bad.find("\"beta_fast\": 32"), 15, "\"beta_fast\": 0");
    CHECK(ParseThrows(bad));
  }
  // Duplicate engram_layer_ids and unsupported topk_method regressions.
  {
    std::string bad = MakeOfficialDeepseekV41Exl3ConfigJson();
    bad.replace(bad.find("[1, 14]"), 7, "[1, 1]");
    CHECK(ParseThrows(bad));
  }
  {
    std::string bad = MakeOfficialDeepseekV41Exl3ConfigJson();
    bad.replace(bad.find("\"noaux_tc\""), 10, "\"greedy\"");
    CHECK(ParseThrows(bad));
  }
  // text_config.eos_token_id honored when top-level eos_token_id is omitted.
  {
    std::string nested_eos = MakeOfficialDeepseekV41Exl3ConfigJson();
    const size_t top_eos = nested_eos.find("\"eos_token_id\": 1,");
    CHECK(top_eos != std::string::npos);
    nested_eos.replace(top_eos, 18, "");
    const size_t tc_anchor = nested_eos.find("\"gate_temp\": 1.0");
    if (tc_anchor == std::string::npos) {
      const size_t sc = nested_eos.find("\"scoring_func\": \"sqrtsoftplus\",");
      nested_eos.replace(sc, 31, "\"scoring_func\": \"sqrtsoftplus\", \"eos_token_id\": [42, 43], \"gate_temp\": 1.25,");
    }
    const DeepseekV41Config c2 = ParseDeepseekV41ConfigJson(nested_eos);
    CHECK(c2.eos_token_ids == std::vector<int>({42, 43}));
    CHECK(c2.PrimaryEos() == 42);
    CHECK(std::fabs(c2.geom.gate_temp - 1.25f) < 1e-6f);
  }

  // 3. Exact 128 GiB UMA byte budget verification matching docs/DEEPSEEK_V41_DESIGN.md.
  constexpr uint64_t kMiB = 1ULL << 20;
  constexpr uint64_t kGiB = 1ULL << 30;
  const DeepseekV41SlotPlan s16k = PlanDeepseekV41SlotBytes(cfg, 16384, true, KvPrecisionTier::kNativeFp4Fp8);
  const DeepseekV41SlotPlan s64k = PlanDeepseekV41SlotBytes(cfg, 65536, true, KvPrecisionTier::kNativeFp4Fp8);
  const DeepseekV41SlotPlan s256k = PlanDeepseekV41SlotBytes(cfg, 262144, true, KvPrecisionTier::kNativeFp4Fp8);
  const DeepseekV41SlotPlan s1m = PlanDeepseekV41SlotBytes(cfg, 1048576, true, KvPrecisionTier::kNativeFp4Fp8);

  // Native FP4-KV (288 B/slot * 2.5*ctx) + FP4-Idx (68 B/slot * 2.5*ctx) + FP8-Win (528 B * 128 * 43) + Engram hist.
  CHECK(s16k.compress_kv_bytes == 40960ULL * 288ULL);
  CHECK(s256k.compress_kv_bytes == 655360ULL * 288ULL);
  CHECK(s1m.compress_kv_bytes == 2621440ULL * 288ULL);  // 720 MiB exact
  CHECK(s1m.indexer_k_bytes == 2621440ULL * 68ULL);     // 170 MiB exact
  CHECK(s1m.total_bytes < 900ULL * kMiB);
  CHECK(s64k.total_bytes < s256k.total_bytes && s256k.total_bytes < s1m.total_bytes);

  // Text + DSpark (122,782,549,664 B = 114.350 GiB) + 4 x 256K + 6 GiB reserve fits 125 GiB UMA.
  constexpr uint64_t kTextDsparkBytes = 122782549664ULL;
  constexpr uint64_t kUma125GiB = 125ULL * kGiB;
  const DeepseekV41MemoryPlan plan_4x256k =
      PlanDeepseekV41MemoryBytes(cfg, kTextDsparkBytes, 4, 262144, 1024, true, 6ULL * kGiB, kUma125GiB);
  CHECK(plan_4x256k.fits);
  const DeepseekV41MemoryPlan plan_1x1m =
      PlanDeepseekV41MemoryBytes(cfg, kTextDsparkBytes, 1, 1048576, 1024, true, 6ULL * kGiB, kUma125GiB);
  CHECK(plan_1x1m.fits);

  // Regression M-R2-4: out-of-range dspark_target_layer_ids and dspark_num_experts_per_tok > dspark_n_routed_experts must fail closed.
  {
    std::string bad_tap = MakeOfficialDeepseekV41Exl3ConfigJson();
    bad_tap.replace(bad_tap.find("[37, 38, 39]"), 12, "[37, 38, 99]");
    bool threw = false;
    try {
      (void)ParseDeepseekV41ConfigJson(bad_tap);
    } catch (const std::exception&) {
      threw = true;
    }
    CHECK(threw);

    std::string bad_dk = MakeOfficialDeepseekV41Exl3ConfigJson();
    bad_dk.replace(bad_dk.find("\"dspark_num_experts_per_tok\": 3"), 31, "\"dspark_num_experts_per_tok\": 200");
    threw = false;
    try {
      (void)ParseDeepseekV41ConfigJson(bad_dk);
    } catch (const std::exception&) {
      threw = true;
    }
    CHECK(threw);
  }

  // Regression H-R3-1 & M-R3-2: untrusted config bounds and DSpark invariants must fail closed.
  {
    auto must_throw = [&](const std::string& from, const std::string& to) {
      std::string bad = MakeOfficialDeepseekV41Exl3ConfigJson();
      const size_t p = bad.find(from);
      CHECK(p != std::string::npos);
      if (p != std::string::npos) bad.replace(p, from.size(), to);
      CHECK(ParseThrows(bad));
    };
    must_throw("\"candidate_block_size\": 8", "\"candidate_block_size\": 2147483647");
    must_throw("\"index_topk\": 512", "\"index_topk\": 2147483647");
    must_throw("\"dspark_markov_rank\": 256", "\"dspark_markov_rank\": 1000000");
    must_throw("\"dspark_block_size\": 5", "\"dspark_block_size\": 1000");
    must_throw("\"dspark_block_size\": 5", "\"dspark_block_size\": 0");
    must_throw("\"dspark_target_layer_ids\": [37, 38, 39]", "\"dspark_target_layer_ids\": []");
    must_throw("\"dspark_n_routed_experts\": 128", "\"dspark_n_routed_experts\": -1");
    must_throw("\"engram_compressed_vocab_size\": 99092", "\"engram_compressed_vocab_size\": 2000000000");
  }

  // Regression M-R3-3: HIP gridDim.y cap (<= 65535) for arbitrary non-Flash MoE geometries (topk >= 9 at prefill 4096).
  {
    CHECK(kDsv41MaxGridDimY == 65535u);
    CHECK(ClampGridDimY(0u) == 0u);
    CHECK(ClampGridDimY(1u) == 1u);
    CHECK(ClampGridDimY(49152u) == 49152u);  // Flash prefill 4096 * topk 6 * 2
    CHECK(ClampGridDimY(65535u) == 65535u);
    CHECK(ClampGridDimY(65536u) == 65535u);
    for (int topk : {6, 9, 10, 16, 17, 64, 512}) {
      const size_t total_slots = size_t(4096) * static_cast<size_t>(topk);
      const uint32_t gy_down = ClampGridDimY(total_slots);
      const uint32_t gy_up = ClampGridDimY(total_slots * 2u);
      CHECK(gy_down >= 1u && gy_down <= 65535u);
      CHECK(gy_up >= 1u && gy_up <= 65535u);
      if (total_slots > 65535u) CHECK(gy_down == 65535u);
      if (total_slots * 2u > 65535u) CHECK(gy_up == 65535u);
    }
    CHECK(ClampGridDimY(100u, 7u) == 7u);
    CHECK(ClampGridDimY(100u, 0u) == 100u);
    CHECK(ClampGridDimY(100000u, 100000u) == 65535u);
  }

  // 4. Directory detector check.
  const fs::path tmp = fs::temp_directory_path() / ("crucible_dsv41_cfg_" + std::to_string(::getpid()));
  fs::create_directories(tmp);
  {
    std::ofstream out(tmp / "config.json");
    out << MakeOfficialDeepseekV41Exl3ConfigJson();
  }
  CHECK(IsDeepseekV41Checkpoint(tmp.string()));
  const DeepseekV41Config loaded = LoadDeepseekV41Config(tmp.string());
  CHECK(loaded.geom == kDeepseekV41Flash);
  fs::remove_all(tmp);

  if (g_failures != 0) {
    std::fprintf(stderr, "deepseekv41_config_arena_test: %d failure(s)\n", g_failures);
    return 1;
  }
  std::printf("deepseekv41_config_arena_test: ALL PASS\n");
  return 0;
}
