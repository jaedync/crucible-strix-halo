// End-to-end host dlopen ABI verification for libcrucible_glm5next_host.so (crucible_plugin_v1).
#include "../../engine/ffi/crucible_plugin_v1.h"
#include "../../engine/ffi/glm5next_backend.h"
#include "../../engine/model/glm5next/geometry.h"

#include <cstdio>
#include <cstring>
#include <dlfcn.h>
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

static void CollectLine(const char* line, size_t len, void* ud) {
  auto* lines = static_cast<std::vector<std::string>*>(ud);
  lines->emplace_back(line, len);
}

static void WriteTinyGlm5NextConfig(const fs::path& dir) {
  fs::create_directories(dir);
  std::ofstream cfg(dir / "config.json");
  cfg << R"({
    "architectures": ["Glm5NextForConditionalGeneration"],
    "model_type": "glm5_next",
    "text_config": {
      "model_type": "glm5_next_text",
      "hidden_size": 32,
      "num_hidden_layers": 4,
      "first_k_dense_replace": 1,
      "intermediate_size": 64,
      "vocab_size": 64,
      "max_position_embeddings": 128,
      "eos_token_id": [1, 2, 3],
      "pad_token_id": 0,
      "mhc": true,
      "hc_mult": 4,
      "hc_sinkhorn_iters": 20,
      "hc_eps": 1e-6,
      "layer_types": ["linear_attention","linear_attention","linear_attention","deepseek_sparse_attention"],
      "mlp_layer_types": ["dense","sparse","sparse","sparse"],
      "linear_attn_config": {
        "num_heads": 4,
        "head_dim": 8,
        "short_conv_kernel_size": 4,
        "gate_lower_bound": -5.0,
        "kda_layers": [0, 1, 2],
        "full_attn_layers": [3]
      },
      "num_attention_heads": 4,
      "num_key_value_heads": 4,
      "q_lora_rank": 16,
      "kv_lora_rank": 12,
      "qk_head_dim": 8,
      "qk_nope_head_dim": 8,
      "qk_rope_head_dim": 0,
      "v_head_dim": 8,
      "mla_use_nope": true,
      "index_n_heads": 2,
      "index_head_dim": 8,
      "index_kpool": 4,
      "index_kpool_compress": true,
      "index_kpool_always_select_tail": true,
      "index_topk": 16,
      "indexer_rope_interleave": true,
      "index_share_for_mtp_iteration": true,
      "n_routed_experts": 8,
      "num_experts_per_tok": 2,
      "n_shared_experts": 1,
      "moe_intermediate_size": 24,
      "n_group": 1,
      "topk_group": 1,
      "norm_topk_prob": true,
      "routed_scaling_factor": 2.5,
      "scoring_func": "sigmoid",
      "topk_method": "noaux_tc",
      "swiglu_limit": 10.0,
      "num_nextn_predict_layers": 1
    },
    "vision_config": {
      "model_type": "glm5_next_vision",
      "depth": 2,
      "hidden_size": 16,
      "intermediate_size": 32,
      "num_heads": 2,
      "image_size": 16,
      "in_channels": 3,
      "patch_size": 4,
      "temporal_patch_size": 2,
      "spatial_merge_size": 2,
      "out_hidden_size": 32,
      "projection_intermediate_size": 48,
      "swiglu_limit": 10.0,
      "attention_bias": true,
      "rms_norm_eps": 1e-5
    }
  })";
}

static void CheckPhaseParser() {
  using namespace crucible::ffi::glm5next;
  std::vector<Glm5NextImageInput> images;
  const auto r = ParseGlm5NextServeRequest(
      R"({"ids":[1],"tool_sampling":{"top_k":5},"output_sampling":{"top_p":0.6},)"
      R"("temperature":0.8,"tool_start_id":6,"tool_end_id":7,"think_end_id":5,"in_thinking":1,)"
      R"("think_moe_top_k":8,"think_moe_alpha_norm":1,"seed":44})", 64, images);
  const auto& phases = r.phases;
  CHECK(phases.think_moe_top_k == 8 && phases.think_moe_alpha_norm && phases.in_thinking);
  CHECK(phases.output_sampling && phases.output_sampling->top_p == .6 && phases.output_sampling->top_k == 0);
  CHECK(phases.tool_sampling && phases.tool_sampling->top_k == 5 && phases.tool_sampling->top_p == .6 &&
        phases.tool_sampling->temperature == .8 && phases.tool_sampling->seed == 44);
}

// The C ABI supplies an empty vector. The serve path can also supply fixed capacities.
static void CheckSlotContexts(const std::string& checkpoint) {
  using namespace crucible::ffi;
  glm5next::Glm5NextHostEngine engine({.checkpoint = checkpoint, .context = 64});
  SessionConfig config;
  config.slots = 2;
  CHECK(engine.CreateSession(config)->Info().slots == 2);
  config.slot_contexts = {64, 32};
  CHECK(engine.CreateSession(config)->Info().slots == 2);
  for (int count : {1, 3}) {
    config.slot_contexts.assign(count, 64);
    int32_t status = CRUCIBLE_OK;
    try {
      engine.CreateSession(config);
    } catch (const Failure& failure) {
      status = failure.Status();
    }
    CHECK(status == CRUCIBLE_E_INVALID_ARGUMENT);
  }
}

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: %s /path/to/libcrucible_glm5next_host.so\n", argv[0]);
    return 2;
  }
  void* handle = ::dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
  if (!handle) {
    std::fprintf(stderr, "dlopen failed: %s\n", ::dlerror());
    return 1;
  }
  auto entry = reinterpret_cast<crucible_plugin_v1_fn>(::dlsym(handle, CRUCIBLE_PLUGIN_ENTRY_SYMBOL));
  CHECK(entry != nullptr);
  if (!entry) return 1;

  // Fail-closed ABI checks.
  CHECK(entry(nullptr) == CRUCIBLE_E_INVALID_ARGUMENT);
  crucible_plugin_v1_t bad{};
  bad.struct_size = sizeof(crucible_plugin_v1_t) - 8;
  CHECK(entry(&bad) == CRUCIBLE_E_ABI);

  crucible_plugin_v1_t p{};
  p.struct_size = sizeof(crucible_plugin_v1_t);
  CHECK(entry(&p) == CRUCIBLE_OK);
  CHECK(p.abi_version == CRUCIBLE_PLUGIN_ABI_VERSION);
  CHECK(p.family_name != nullptr && std::strcmp(p.family_name, CRUCIBLE_PLUGIN_FAMILY_GLM5NEXT) == 0);
  CHECK(p.c_abi_version != nullptr && p.c_abi_version() == CRUCIBLE_ABI_VERSION);

  const fs::path tmp = fs::temp_directory_path() / ("crucible_glm5next_plugin_" + std::to_string(::getpid()));
  fs::remove_all(tmp);
  fs::create_directories(tmp);

  // Wrong model_type fails closed.
  const fs::path wrong_dir = tmp / "wrong";
  fs::create_directories(wrong_dir);
  {
    std::ofstream f(wrong_dir / "config.json");
    f << R"({"model_type":"qwen4_moe"})";
  }
  {
    crucible_load_cfg_t cfg{};
    cfg.struct_size = sizeof(cfg);
    const std::string s = wrong_dir.string();
    cfg.checkpoint = s.c_str();
    cfg.context = 64;
    crucible_engine_t* eng = nullptr;
    CHECK(p.engine_load(&cfg, &eng) == CRUCIBLE_E_CONFIG);
    CHECK(eng == nullptr);
  }

  // Valid tiny glm5_next checkpoint loads and reports exact EngineInfo.
  const fs::path tiny_dir = tmp / "glm5next_tiny";
  WriteTinyGlm5NextConfig(tiny_dir);
  const std::string tiny_s = tiny_dir.string();
  CheckSlotContexts(tiny_s);
  CheckPhaseParser();
  {
    crucible_load_cfg_t cfg{};
    cfg.struct_size = sizeof(cfg);
    cfg.checkpoint = tiny_s.c_str();
    cfg.context = 64;
    crucible_engine_t* eng = nullptr;
    CHECK(p.engine_load(&cfg, &eng) == CRUCIBLE_OK);
    CHECK(eng != nullptr);

    crucible_engine_info_t info{};
    info.struct_size = sizeof(info);
    CHECK(p.engine_get_info(eng, &info) == CRUCIBLE_OK);
    CHECK(info.vocab == kGlm5NextTiny.vocab_size);
    CHECK(info.context == 64);
    CHECK(info.layers == kGlm5NextTiny.num_hidden_layers);
    CHECK(info.hidden == kGlm5NextTiny.hidden_size);
    CHECK(info.eos == 1);
    CHECK(info.is_fake == 0);

    crucible_session_cfg_t scfg{};
    scfg.struct_size = sizeof(scfg);
    scfg.slots = 2;
    crucible_session_t* sess = nullptr;
    CHECK(p.session_create(eng, &scfg, &sess) == CRUCIBLE_OK);
    CHECK(sess != nullptr);

    crucible_session_info_t sinfo{};
    sinfo.struct_size = sizeof(sinfo);
    CHECK(p.session_get_info(sess, &sinfo) == CRUCIBLE_OK);
    CHECK(sinfo.slots == 2 && sinfo.context == 64);

    CHECK(p.session_free(sess) == CRUCIBLE_OK);
    CHECK(p.engine_free(eng) == CRUCIBLE_OK);
  }

  // A default server window can exceed a small checkpoint's context.
  for (const char* window : {"4096", "262144", "262145"}) {
    const char* args[] = {"--ctx", "64", "--streams", "1", "--prefill", "0", "--mtp-window", window};
    crucible_serve_cfg_t scfg{};
    scfg.struct_size = sizeof(scfg);
    scfg.checkpoint = tiny_s.c_str();
    scfg.args = args;
    scfg.n_args = sizeof(args) / sizeof(args[0]);
    std::vector<std::string> lines;
    crucible_serve_t* srv = nullptr;
    int32_t code = -1;
    const auto status = p.serve_start(&scfg, &CollectLine, &lines, &srv, &code);
    if (std::string_view(window) == "262145") {
      CHECK(status == CRUCIBLE_E_INVALID_ARGUMENT && srv == nullptr);
    } else {
      CHECK(status == CRUCIBLE_OK && srv != nullptr);
      CHECK(!lines.empty() && lines[0].find(R"("prefill_rows":64)") != std::string::npos);
    }
    if (srv) CHECK(p.serve_stop(srv, &code) == CRUCIBLE_OK);
  }

  // Batch-v1 serve handshake: ready -> ping -> shutdown -> stop (including --vision 1 and --session-replay 0).
  {
    const char* args[] = {"--ctx", "64", "--streams", "2", "--prefill", "32", "--vision", "1", "--session-replay", "0"};
    crucible_serve_cfg_t scfg{};
    scfg.struct_size = sizeof(scfg);
    scfg.checkpoint = tiny_s.c_str();
    scfg.args = args;
    scfg.n_args = 10;
    std::vector<std::string> lines;
    crucible_serve_t* srv = nullptr;
    int32_t exit_code = -1;
    CHECK(p.serve_start(&scfg, &CollectLine, &lines, &srv, &exit_code) == CRUCIBLE_OK);
    CHECK(srv != nullptr && exit_code == 0 && !lines.empty());
    if (!lines.empty()) {
      CHECK(lines[0].find("\"family\":\"glm5next\"") != std::string::npos);
      CHECK(lines[0].find("\"has_vision\":true") != std::string::npos);
      CHECK(lines[0].find("\"eos\":1") != std::string::npos);
      CHECK(lines[0].find("\"layers\":4") != std::string::npos);
      CHECK(lines[0].find("\"cache_tail\":false") != std::string::npos);
      CHECK(lines[0].find("\"model\":{\"arch\":\"glm5_next\"") != std::string::npos);
      CHECK(lines[0].find("\"slot_contexts\":[64,64]") != std::string::npos);
      CHECK(lines[0].find("\"ping\":true") != std::string::npos);
      CHECK(lines[0].find(R"("output_sampling":1)") != std::string::npos);
      CHECK(lines[0].find(R"("tool_sampling":1)") != std::string::npos);
      CHECK(lines[0].find(R"("think_moe_top_k_max":8,)") != std::string::npos);
    }

    const std::string ping = R"({"op":"ping"})";
    CHECK(p.serve_command(srv, ping.data(), ping.size()) == CRUCIBLE_OK);
    CHECK(lines.size() == 2 && lines[1].find("\"op\":\"ping\"") != std::string::npos);

    for (const std::string field : {R"("lookup":-1)", R"("lookup":8)", R"("lookup_min":0)", R"("lookup_min":33)"}) {
      const std::string invalid = R"({"op":"open","request_id":1,"request":{"ids":[1,2,3],)" + field + "}}";
      CHECK(p.serve_command(srv, invalid.data(), invalid.size()) == CRUCIBLE_OK);
      CHECK(lines.size() == 4 && lines[2].find("\"event\":\"error\"") != std::string::npos);
      lines.resize(2);
    }
    const std::string start = R"({"op":"open","request_id":2,"request":{"ids":[3],"in_thinking":1,"think_end_id":5,)";
    for (const std::string field : {R"("think_moe_top_k":0)", R"("think_moe_top_k":9)", R"("think_moe_top_k":33)",
                                    R"("output_sampling":{"temperature":-1})", R"("tool_sampling":{"top_k":5})",
                                    R"("tool_sampling":{"top_p":2},"tool_start_id":6,"tool_end_id":7)",
                                    R"("tool_sampling":{"top_p":1},"tool_start_id":6,"tool_end_id":64)"}) {
      const auto invalid = start + field + "}}";
      CHECK(p.serve_command(srv, invalid.data(), invalid.size()) == CRUCIBLE_OK);
      CHECK(lines.size() == 4 && lines[2].find(R"("recoverable":true)") != std::string::npos);
      lines.resize(2);
    }
    const std::string continuation = R"({"op":"open","request_id":3,"request":{"ids":[3,5],)"
                                     R"("tool_sampling":{"top_k":3},"tool_start_id":6,"tool_end_id":7,)"
                                     R"("in_tool_call":1,"think_end_id":5,"think_moe_top_k":4,"think_moe_end":)";
    for (int end : {3, 1}) {
      const auto cmd = continuation + std::to_string(end) + "}}";
      CHECK(p.serve_command(srv, cmd.data(), cmd.size()) == CRUCIBLE_OK);
      CHECK(lines.size() == 4 && lines[2].find(end == 3 ? R"("recoverable":true)" : R"("event":"opened")") !=
                                     std::string::npos);
      lines.resize(2);
    }
    const std::string close_continuation = R"({"op":"close","request_id":3})";
    CHECK(p.serve_command(srv, close_continuation.data(), close_continuation.size()) == CRUCIBLE_OK);
    lines.resize(2);
    const auto phased = start + R"("tool_sampling":{"top_k":5},"output_sampling":{"top_p":0.6},)"
                                R"("temperature":0.8,"tool_start_id":6,"tool_end_id":7,"spec":3,)"
                                R"("think_moe_top_k":8,"think_moe_alpha_norm":1}})";
    CHECK(p.serve_command(srv, phased.data(), phased.size()) == CRUCIBLE_OK);
    CHECK(lines.size() == 4 && lines[2].find(R"("event":"opened")") != std::string::npos);
    lines.resize(2);
    const std::string open_ok =
        R"({"op":"open","request_id":1,"request":{"ids":[1,2,3],"max_tokens":4,"spec":3,"lookup":7,"lookup_min":8}})";
    CHECK(p.serve_command(srv, open_ok.data(), open_ok.size()) == CRUCIBLE_OK);
    CHECK(lines.size() == 4 && lines[2].find("\"event\":\"opened\"") != std::string::npos &&
          lines[3].find("\"op\":\"open\"") != std::string::npos);

    const std::string close_ok = R"({"op":"close","request_id":1})";
    CHECK(p.serve_command(srv, close_ok.data(), close_ok.size()) == CRUCIBLE_OK);
    CHECK(lines.size() == 5 && lines[4].find("\"op\":\"close\"") != std::string::npos);

    const std::string shut = R"({"op":"shutdown"})";
    CHECK(p.serve_command(srv, shut.data(), shut.size()) == CRUCIBLE_OK);
    CHECK(lines.size() == 6 && lines[5].find("\"op\":\"shutdown\"") != std::string::npos);

    int32_t stop_code = -1;
    CHECK(p.serve_stop(srv, &stop_code) == CRUCIBLE_OK);
    CHECK(stop_code == 0);
  }

  // Phase 2A regression: --vision 0 must report has_vision:false and refuse image open requests with a recoverable error,
  // while accepting standard crucible-server flags (--prefill 0, --no-mtp, --slot-resume, --state-disk-*, etc.).
  {
    const char* args[] = {
        "--ctx", "64", "--streams", "1", "--prefill", "0", "--vision", "0", "--no-mtp",
        "--slot-resume", "0", "--slot-checkpoints", "0", "--cache-probation", "0",
        "--kv-idle-shrink-seconds", "0.5", "--kv-cold-max-idle-seconds", "600", "--kv-min-segments", "3",
        "--cache-idle-minutes", "60", "--state-disk-gib", "8",
        "--state-disk-write-gib-per-day", "10", "--state-disk-write-delay-ms", "100"};
    crucible_serve_cfg_t scfg{};
    scfg.struct_size = sizeof(scfg);
    scfg.checkpoint = tiny_s.c_str();
    scfg.args = args;
    scfg.n_args = sizeof(args) / sizeof(args[0]);
    std::vector<std::string> lines;
    crucible_serve_t* srv = nullptr;
    int32_t exit_code = -1;
    CHECK(p.serve_start(&scfg, &CollectLine, &lines, &srv, &exit_code) == CRUCIBLE_OK);
    CHECK(srv != nullptr && !lines.empty());
    if (!lines.empty()) {
      CHECK(lines[0].find("\"has_vision\":false") != std::string::npos);
    }
    const std::string bad_img_open =
        R"({"op":"open","request_id":7,"request":{"ids":[1,2],"max_tokens":2,"images":[{"offset":0,"height":8,"width":8,"digest":"0000000000000000000000000000000000000000000000000000000000000000","path":"/nonexistent.rgb"}]}})";
    CHECK(p.serve_command(srv, bad_img_open.data(), bad_img_open.size()) == CRUCIBLE_OK);
    CHECK(lines.size() == 3 && lines[1].find("\"event\":\"error\"") != std::string::npos &&
          lines[1].find("\"recoverable\":true") != std::string::npos);
    int32_t stop_code = -1;
    CHECK(p.serve_stop(srv, &stop_code) == CRUCIBLE_OK && stop_code == 0);
  }

  // Review R2-H1 regression: --vision takes an integer 0|1; reject "--vision 2" and bare "--vision".
  {
    const std::vector<std::vector<const char*>> bad_vision = {
        {"--ctx", "64", "--streams", "1", "--vision", "2"},
        {"--ctx", "64", "--streams", "1", "--vision"},
    };
    for (const auto& a : bad_vision) {
      crucible_serve_cfg_t scfg{};
      scfg.struct_size = sizeof(scfg);
      scfg.checkpoint = tiny_s.c_str();
      scfg.args = a.data();
      scfg.n_args = a.size();
      std::vector<std::string> lines;
      crucible_serve_t* srv = nullptr;
      int32_t exit_code = 0;
      CHECK(p.serve_start(&scfg, &CollectLine, &lines, &srv, &exit_code) == CRUCIBLE_E_INVALID_ARGUMENT);
      CHECK(srv == nullptr);
      CHECK(exit_code == 2);
    }
  }

  fs::remove_all(tmp);
  ::dlclose(handle);

  if (g_failures != 0) {
    std::fprintf(stderr, "glm5next_plugin_abi_test: %d failures\n", g_failures);
    return 1;
  }
  std::printf("glm5next_plugin_abi_test: PASS (dlopen + crucible_plugin_v1 family=glm5next + batch-v1 serve)\n");
  return 0;
}
