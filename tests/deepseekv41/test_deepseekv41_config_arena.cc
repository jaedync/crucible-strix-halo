// Unit tests for DeepseekV41Geometry, fail-closed DeepseekV41Config JSON parser, and 128 GiB UMA planner.
#include "../../engine/model/deepseekv41/arena_plan.h"
#include "../../engine/model/deepseekv41/config.h"
#include "../../engine/model/deepseekv41/geometry.h"

#include "../../engine/model/deepseekv41/native_kv.h"
#include "../../engine/model/deepseekv41/engram_reader.h"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <unistd.h>
#include <utility>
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

static void CheckLastLayerRoutes() {
  DeepseekV41Config cfg;
  // A chunk can straddle the decoder boundary, or end before the last token.
  for (int total : {1, 6, 9, 140, 141, 257, 320, 2048, 2049, 65536}) {
    for (bool exact : {false, true}) {
      for (bool all : {false, true}) {
        for (int pos = 0; pos < total; pos += 256) {
          const int n = std::min(total - pos, 256);
          const bool emit = pos + n == total;
          const auto plan = PlanDsv41Prefill(cfg, total, exact, all, emit);
          const int rows = n - plan.Skip(pos, n);
          CHECK(plan.RoutedRows(38, rows) == rows);
          CHECK(plan.RoutedRows(39, rows) == ((exact || all) ? rows : int(emit)));
        }
      }
    }
  }
  // Unbounded prefill can still omit routes. Only L39 of a 40-layer model qualifies.
  CHECK(PlanDsv41Prefill(cfg, 0, false, false, true).RoutedRows(39, 32) == 1);
  cfg.geom.num_hidden_layers = 41;
  CHECK(PlanDsv41Prefill(cfg, 0, false, false, false).RoutedRows(39, 32) == 32);
  cfg.geom = kDeepseekV41Tiny;
  CHECK(PlanDsv41Prefill(cfg, 0, false, false, true).RoutedRows(5, 32) == 32);
}

static void CheckDecoderPrefill() {
  DeepseekV41Config cfg;
  for (int total : {1, 127, 128, 139, 140, 141, 256, 513, 2047, 2048, 2049, 2187, 2188, 8192, 65536}) {
    for (bool exact : {false, true}) {
      for (bool all : {false, true}) {
        const auto plan = PlanDsv41Prefill(cfg, total, exact, all);
        const int begin = (exact || all) ? 0 : std::max(0, total - 140);
        CHECK(plan.begin == begin);
        for (int grid : {1, 6, 127, 128, 140, 256, 2048, 4096}) {
          int decoded = 0;
          for (int pos = 0; pos < total; pos += grid) {
            const int n = std::min(total - pos, grid);
            const int skip = plan.Skip(pos, n);
            CHECK(skip >= 0 && skip <= n);
            CHECK(plan.History(pos) == decoded);
            decoded += n - skip;
            CHECK(plan.HasWindow(pos + n) == (decoded >= std::min(128, pos + n)));
          }
          CHECK(decoded == total - begin);
          CHECK(plan.HasWindow(total));
        }
      }
    }
  }
  // At grid 256 the last decoder query reads a complete ring, starting at
  // absolute slot 1. The relative start (slot 12) changes the WMMA reduction.
  const auto one = PlanDsv41Prefill(cfg, 257, false, false);
  CHECK(one.History(256) == 139);
  CHECK(one.WindowPosition(256, 1) == 256);
  CHECK(one.WindowPosition(255, 2) == 138);
  CHECK(one.WindowPosition(118, 1) == 1);
  CHECK(!PlanDsv41Prefill(cfg, 257, true, false).CanAppend(256, one.begin));
  CHECK(!PlanDsv41Prefill(cfg, 258, false, false).CanAppend(256, one.begin));
  CHECK(one.CanAppend(256, one.begin));

  // A restored prefix can contain an older decoder window. Replay the new tail
  // from a checkpoint at or before its start. Never expose a cancelled partial tail.
  uint32_t seed = 1017;
  auto draw = [&] { seed = 1664525u * seed + 1013904223u; return seed; };
  for (int i = 0; i < 4096; ++i) {
    const int total = 141 + static_cast<int>(draw() % 65536);
    const auto plan = PlanDsv41Prefill(cfg, total, false, false);
    const int prefix = 1 + static_cast<int>(draw() % (total - 1));
    const auto saved = PlanDsv41Prefill(cfg, prefix, false, false);
    CHECK(saved.HasWindow(prefix));
    CHECK(plan.CanAppend(prefix, 0) == (prefix <= plan.begin));
    const int restore = plan.CanAppend(prefix, 0) ? prefix : 0;
    int ring[128];
    std::fill_n(ring, 128, -1);
    for (int pos = restore; pos < total;) {
      const int n = std::min(total - pos, 1 + static_cast<int>(draw() % 301));
      const auto resumed = PlanDsv41Prefill(cfg, total, false, false);
      const int start = pos + resumed.Skip(pos, n);
      for (int t = start; t < pos + n; ++t) {
        const int prev = std::min(resumed.History(t), 127);
        CHECK(t - prev >= total - 140);
        if (prev) CHECK(ring[(t - prev) % 128] == t - prev);
        ring[t % 128] = t;
      }
      pos += n;
      if (pos < total - 12) CHECK(!resumed.HasWindow(pos));
    }
    for (int t = total - 128; t < total; ++t) CHECK(ring[t % 128] == t);
  }
  cfg.geom = kDeepseekV41Tiny;
  CHECK(PlanDsv41Prefill(cfg, 2048, false, false).begin == 0);
  cfg.geom = kDeepseekV41Flash;
  cfg.kv_source_layer_ids.push_back(24);
  CHECK(PlanDsv41Prefill(cfg, 2048, false, false).begin == 0);
  cfg.kv_source_layer_ids.pop_back();
  cfg.engram_layer_ids.push_back(21);
  CHECK(PlanDsv41Prefill(cfg, 2048, false, false).begin == 0);
}

static void TestNativeKv() {
  constexpr float mag[] = {0, 0.5f, 1, 1.5f, 2, 3, 4, 6};
  for (int i = 0; i < 16; ++i) {
    const float v = (i & 8) ? -mag[i & 7] : mag[i];
    CHECK(Dsv41Fp4Code(v) == i);
    CHECK(Dsv41Fp4Value(i) == v);
    if (i < 7) CHECK(Dsv41Fp4Code((mag[i] + mag[i + 1]) / 2) == ((i + 1) & ~1));
  }
  CHECK(Dsv41Fp4Code(1e30f) == 7);
  CHECK(Dsv41Fp4Code(-0x1p-126f) == 8);
  for (int i = 0; i < 127; ++i) {
    const float a = F8E4M3FnToF32(i);
    CHECK(Dsv41KvScaleCode(a * 6) == std::max(i, 1));
    CHECK(std::isfinite(Dsv41Fp4Value(7) * a));
  }
  CHECK(Dsv41KvScaleCode(1e30f) == 126);
  CHECK(Dsv41KvScaleCode(0.0f) == 1);
  CHECK(Dsv41KvScaleCode(6 * 0x1p-9f) == 1);
}

int main() {
  TestNativeKv();
  CheckLastLayerRoutes();
  CheckDecoderPrefill();
  // 1. Official 1.68bpw config parse matches kDeepseekV41Flash exactly.
  const DeepseekV41Config cfg = ParseDeepseekV41ConfigJson(MakeOfficialDeepseekV41Exl3ConfigJson());
  CHECK(cfg.geom == kDeepseekV41Flash);
  CHECK(cfg.has_vision);
  CHECK(cfg.vision == kDeepseekV41Vision);
  CHECK(cfg.quant.quant_method == "exl3");
  CHECK(cfg.quant.codebook == "mul1");
  CHECK(cfg.quant.head_bits == 6);
  CHECK(cfg.quant.mtp_bits == 2.0);
  CHECK(cfg.quant.vision_bits == 6);
  // Fractional mtp_bits (1.5) and native BF16 vision_bits (16) from adaptive 1214 packs.
  {
    std::string frac = MakeOfficialDeepseekV41Exl3ConfigJson();
    frac.replace(frac.find("\"vision_bits\": 6"), 16, "\"vision_bits\": 16");
    frac.replace(frac.find("\"mtp_bits\": 2"), 13, "\"mtp_bits\": 1.5");
    const DeepseekV41Config fcfg = ParseDeepseekV41ConfigJson(frac);
    CHECK(fcfg.quant.vision_bits == 16);
    CHECK(fcfg.quant.mtp_bits == 1.5);
  }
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
  CHECK(s1m.total_bytes == 940357632);
  const auto tiny = PlanDeepseekV41SlotBytes(cfg, 1, true);
  CHECK(tiny.compress_kv_bytes == 4 * 512 && tiny.indexer_k_bytes == 4 * 256);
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
  CHECK(plan_1x1m.total_bytes == 131518440352ULL);
  CHECK(plan_4x256k.total_bytes == 131528147872ULL);
  // Aliased v0.45.2 layout cuts T=4096 workspace from 3.781 GiB to 2.017 GiB so 1 x 1M at T=4096 fits 125 GiB UMA!
  const auto large = PlanDeepseekV41MemoryBytes(cfg, kTextDsparkBytes, 1, 1048576, 4096, true, 6ULL * kGiB, kUma125GiB);
  CHECK(large.workspace_bytes == 2165817344ULL && large.fits);
  // The 153 native matrices include MTP main_proj and the nine MTP shared projections.
  const uint64_t fp8 = 43 * (PlanDsv41Fp8Bytes(5120, 1280) + PlanDsv41Fp8Bytes(5120, 512) +
                            PlanDsv41Fp8Bytes(4096, 8192)) + 8 * PlanDsv41Fp8Bytes(1280, 4096) +
                       6 * PlanDsv41Fp8Bytes(5120, 8192) + 9 * PlanDsv41Fp8Bytes(5120, 2304) +
                       PlanDsv41Fp8Bytes(15360, 5120);
  CHECK(fp8 == 2318041600ULL);
  CHECK(PlanDsv41Fp8Bytes(96, 64) == 6144 + 256);
  for (bool vision : {false, true}) {
    const uint64_t other = 114770823424ULL;  // Aligned text and DSpark arenas, excluding block FP8.
    const auto plan = PlanDeepseekV41MemoryBytes(cfg, other + fp8 + (vision ? PlanDeepseekV41VisionWeightBytes(cfg) : 0),
        1, 1048576, 4096, true, 6ULL * kGiB, 128ULL * kGiB, KvPrecisionTier::kNativeFp4Fp8, vision);
    CHECK(plan.fits && plan.total_bytes == (vision ? 128488796160ULL : 127293808640ULL));
  }

  const auto def_1m = PlanDeepseekV41MemoryBytes(cfg, kTextDsparkBytes, 1, 1048576, 0, true, 6ULL * kGiB, kUma125GiB);
  CHECK(def_1m.total_bytes == large.total_bytes && def_1m.fits);
  CHECK(plan_1x1m.rollback_bytes == 305152);
  CHECK(plan_4x256k.rollback_bytes == 4 * plan_1x1m.rollback_bytes);
  CHECK(plan_4x256k.engram_cache_bytes == 256 * kMiB);
  CHECK(plan_1x1m.engram_cache_bytes == plan_4x256k.engram_cache_bytes);
  CHECK(s1m.total_bytes + plan_1x1m.rollback_bytes <= 900 * kMiB);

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

  // 3b. Dynamic MoE routing geometry + zero-UMA-bloat Flash workspace sizing.
  {
    CHECK(kDeepseekV41Flash.MaxRouteK() == 32);
    CHECK(kDeepseekV41Tiny.MaxRouteK() == 8);
    CHECK(kDeepseekV41Flash.ResolveMoeRoute({}) == (Dsv41MoeRoute{6, false}));
    CHECK(kDeepseekV41Flash.ResolveMoeRoute({6, true}) == (Dsv41MoeRoute{6, false}));
    CHECK(kDeepseekV41Flash.ResolveMoeRoute({10, true}) == (Dsv41MoeRoute{10, true}));
    CHECK(kDeepseekV41Flash.ResolveMoeRoute({1, false}) == (Dsv41MoeRoute{1, false}));

    DeepseekV41Config flash_cfg;
    // Production Flash prefill widths (>= 32 rows) have T * 6 >= 6 * 32 = 192 -> 0 extra bytes.
    const uint64_t ws_256 = PlanDeepseekV41WorkspaceBytes(flash_cfg, 256, 262144);
    const uint64_t ws_2048 = PlanDeepseekV41WorkspaceBytes(flash_cfg, 2048, 262144);
    const uint64_t ws_6 = PlanDeepseekV41WorkspaceBytes(flash_cfg, 6, 262144);
    CHECK(ws_256 > 0 && ws_2048 > ws_256);
    CHECK(ws_6 > 0 && ws_6 < ws_256);
    // The Rust planner has the same values (rust/crucible-server/tests/deepseekv41_plugin.rs).
    const std::pair<int, uint64_t> kPlans[] = {{6, 47196672},   {8, 61358336},   {64, 111877120},
                                               {128, 167613952}, {255, 279030016}, {256, 282003968}};
    for (const auto& [rows, bytes] : kPlans) CHECK(PlanDeepseekV41WorkspaceBytes(flash_cfg, rows, 1048576) == bytes);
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
