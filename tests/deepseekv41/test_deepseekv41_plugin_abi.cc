// End-to-end host dlopen ABI verification for libcrucible_deepseekv41_host.so (crucible_plugin_v1).
#include "../../engine/ffi/crucible_plugin_v1.h"
#include "../../engine/ffi/deepseekv41_backend.h"
#include "../../engine/model/deepseekv41/geometry.h"

#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <filesystem>
#include <fstream>
#include <string>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;

static int g_failures = 0;

#define CHECK(cond)                                                        \
  do {                                                                     \
    if (!(cond)) {                                                         \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      ++g_failures;                                                        \
    }                                                                      \
  } while (0)

static void CollectLine(const char* line, size_t len, void* ud) {
  auto* lines = static_cast<std::vector<std::string>*>(ud);
  lines->emplace_back(line, len);
}

static void WriteTinyDeepseekV41Config(const fs::path& dir) {
  fs::create_directories(dir);
  std::ofstream cfg(dir / "config.json");
  cfg << R"({
    "architectures": ["DeepseekV41ForCausalLM"],
    "model_type": "deepseek_v41",
    "bos_token_id": 0,
    "eos_token_id": 1,
    "pad_token_id": 2,
    "image_token_id": 250,
    "text_config": {
      "model_type": "deepseek_v41_text",
      "vocab_size": 256,
      "hidden_size": 128,
      "moe_intermediate_size": 128,
      "num_hidden_layers": 6,
      "num_attention_heads": 4,
      "num_key_value_heads": 1,
      "head_dim": 64,
      "qk_rope_head_dim": 16,
      "q_lora_rank": 64,
      "o_lora_rank": 32,
      "o_groups": 2,
      "swiglu_limit": 10.0,
      "rms_norm_eps": 1e-20,
      "max_position_embeddings": 256,
      "rope_theta": 10000,
      "rope_scaling": {
        "rope_type": "yarn",
        "factor": 4,
        "beta_fast": 32,
        "beta_slow": 1,
        "original_max_position_embeddings": 64
      },
      "n_routed_experts": 8,
      "n_shared_experts": 1,
      "num_experts_per_tok": 2,
      "scoring_func": "sqrtsoftplus",
      "topk_method": "noaux_tc",
      "norm_topk_prob": true,
      "routed_scaling_factor": 1.5,
      "sliding_window": 6,
      "compress_ratios": [0, 0, 2, 2, 1, 1],
      "compress_rope_theta": 160000,
      "kv_source_layer_ids": [2, 4],
      "index_source_layer_ids": [2, 4, 5],
      "index_n_heads": 4,
      "index_head_dim": 32,
      "index_topk": 4,
      "candidate_source_layer_id": 4,
      "candidate_topk_blocks": 2,
      "candidate_block_size": 4,
      "hc_mult": 4,
      "hc_sinkhorn_iters": 20,
      "hc_eps": 1e-6,
      "engram_layer_ids": [1],
      "engram_num_embeddings": [1024],
      "engram_max_ngram_size": 4,
      "engram_vocab_size": 100,
      "engram_n_heads": 2,
      "engram_head_dim": 32,
      "engram_pad_token_id": 2,
      "engram_compressed_vocab_size": 64,
      "num_nextn_predict_layers": 0
    }
  })";
}

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: %s <path-to-libcrucible_deepseekv41_host.so>\n", argv[0]);
    return 2;
  }

  void* handle = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
  CHECK(handle != nullptr);
  if (!handle) {
    std::fprintf(stderr, "dlopen failed: %s\n", dlerror());
    return 1;
  }

  auto entry = reinterpret_cast<crucible_plugin_v1_fn>(dlsym(handle, CRUCIBLE_PLUGIN_ENTRY_SYMBOL));
  CHECK(entry != nullptr);
  if (!entry) return 1;

  // Fail-closed ABI guards.
  CHECK(entry(nullptr) == CRUCIBLE_E_INVALID_ARGUMENT);
  crucible_plugin_v1_t bad_table{};
  bad_table.struct_size = 12;
  CHECK(entry(&bad_table) == CRUCIBLE_E_ABI);

  crucible_plugin_v1_t vt{};
  vt.struct_size = sizeof(crucible_plugin_v1_t);
  CHECK(entry(&vt) == CRUCIBLE_OK);
  CHECK(vt.abi_version == CRUCIBLE_PLUGIN_ABI_VERSION);
  CHECK(std::strcmp(vt.family_name, CRUCIBLE_PLUGIN_FAMILY_DEEPSEEKV41) == 0);
  CHECK(vt.serve_start != nullptr && vt.serve_command != nullptr && vt.serve_stop != nullptr);
  CHECK(vt.engine_load != nullptr && vt.engine_get_info != nullptr && vt.engine_free != nullptr);

  const fs::path base = fs::temp_directory_path() / ("crucible_dsv41_abi_" + std::to_string(::getpid()));
  const fs::path valid_dir = base / "valid";
  const fs::path wrong_dir = base / "wrong";
  WriteTinyDeepseekV41Config(valid_dir);
  fs::create_directories(wrong_dir);
  {
    std::ofstream out(wrong_dir / "config.json");
    out << R"({"model_type":"qwen4_moe"})";
  }

  // Wrong model_type must fail closed.
  crucible_load_cfg_t bad_lcfg{};
  bad_lcfg.struct_size = sizeof(bad_lcfg);
  const std::string wrong_str = wrong_dir.string();
  bad_lcfg.checkpoint = wrong_str.c_str();
  bad_lcfg.context = 128;
  crucible_engine_t* bad_eng = nullptr;
  CHECK(vt.engine_load(&bad_lcfg, &bad_eng) == CRUCIBLE_E_CONFIG);
  CHECK(bad_eng == nullptr);

  // Valid config loads and reports expected engine metadata.
  crucible_load_cfg_t lcfg{};
  lcfg.struct_size = sizeof(lcfg);
  const std::string valid_str = valid_dir.string();
  lcfg.checkpoint = valid_str.c_str();
  lcfg.context = 128;
  crucible_engine_t* eng = nullptr;
  CHECK(vt.engine_load(&lcfg, &eng) == CRUCIBLE_OK);
  CHECK(eng != nullptr);
  if (eng) {
    crucible_engine_info_t einfo{};
    einfo.struct_size = sizeof(einfo);
    CHECK(vt.engine_get_info(eng, &einfo) == CRUCIBLE_OK);
    CHECK(einfo.vocab == 256);
    CHECK(einfo.context == 128);
    CHECK(einfo.layers == 6);
    CHECK(einfo.hidden == 128);
    CHECK(einfo.eos == 1);

    crucible_session_cfg_t scfg{};
    scfg.struct_size = sizeof(scfg);
    scfg.slots = 2;
    crucible_session_t* sess = nullptr;
    CHECK(vt.session_create(eng, &scfg, &sess) == CRUCIBLE_OK);
    CHECK(sess != nullptr);
    if (sess) {
      crucible_session_info_t sinfo{};
      sinfo.struct_size = sizeof(sinfo);
      CHECK(vt.session_get_info(sess, &sinfo) == CRUCIBLE_OK);
      CHECK(sinfo.slots == 2);
      CHECK(sinfo.context == 128);
      CHECK(vt.session_free(sess) == CRUCIBLE_OK);
    }
    CHECK(vt.engine_free(eng) == CRUCIBLE_OK);
  }

  // Batch-v1 serve protocol smoke.
  std::vector<std::string> lines;
  const char* argv_serve[] = {"--ctx", "128", "--streams", "2"};
  crucible_serve_cfg_t srv_cfg{};
  srv_cfg.struct_size = sizeof(srv_cfg);
  srv_cfg.checkpoint = valid_str.c_str();
  srv_cfg.args = argv_serve;
  srv_cfg.n_args = 4;
  crucible_serve_t* srv = nullptr;
  int32_t exit_status = -1;
  CHECK(vt.serve_start(&srv_cfg, &CollectLine, &lines, &srv, &exit_status) == CRUCIBLE_OK);
  CHECK(srv != nullptr);
  CHECK(!lines.empty() && lines[0].find("\"event\":\"ready\"") != std::string::npos);
  CHECK(lines[0].find("\"family\":\"deepseekv41\"") != std::string::npos);
  CHECK(lines[0].find("\"arch\":\"deepseek_v41\"") != std::string::npos);
  CHECK(lines[0].find("\"slot_contexts\":[128,128]") != std::string::npos);
  CHECK(lines[0].find("\"ping\":true") != std::string::npos);

  auto send_cmd = [&](const std::string& cmd) {
    CHECK(vt.serve_command(srv, cmd.c_str(), cmd.size()) == CRUCIBLE_OK);
  };
  send_cmd(R"({"op":"ping"})");
  send_cmd(R"({"op":"open","request_id":1,"request":{"ids":[3,4,5],"max_tokens":2,"temperature":0.0}})");
  // Regression (High #5 + Round 2 penalty_prompt): duplicate active request_id, INT_MAX max_tokens overflow, negative
  // token ID, and out-of-range penalty_prompt must emit recoverable errors without poisoning active request 1.
  const size_t before_errs = lines.size();
  send_cmd(R"({"op":"open","request_id":1,"request":{"ids":[3],"max_tokens":1,"temperature":0.0}})");
  send_cmd(R"({"op":"open","request_id":2,"request":{"ids":[3,4],"max_tokens":2147483647,"temperature":0.0}})");
  send_cmd(R"({"op":"open","request_id":3,"request":{"ids":[-1],"max_tokens":1,"temperature":0.0}})");
  send_cmd(R"({"op":"open","request_id":4,"request":{"ids":[3,4],"max_tokens":1,"presence_penalty":0.5,"penalty_prompt":-2}})");
  send_cmd(R"({"op":"open","request_id":5,"request":{"ids":[3,4],"max_tokens":1,"presence_penalty":0.5,"penalty_prompt":99}})");
  int recoverable_errs = 0;
  for (size_t i = before_errs; i < lines.size(); ++i) {
    if (lines[i].find("\"event\":\"error\"") != std::string::npos &&
        lines[i].find("\"recoverable\":true") != std::string::npos) {
      ++recoverable_errs;
    }
  }
  CHECK(recoverable_errs == 5);
  // Valid integer penalty_prompt on a penalized continuation must open and close cleanly.
  const size_t before_pen = lines.size();
  send_cmd(R"({"op":"open","request_id":6,"request":{"ids":[3,4,5],"max_tokens":1,"presence_penalty":0.5,"penalty_prompt":1}})");
  bool opened_pen = false;
  for (size_t i = before_pen; i < lines.size(); ++i) {
    if (lines[i].find("\"event\":\"opened\"") != std::string::npos && lines[i].find("\"request_id\":6") != std::string::npos) {
      opened_pen = true;
    }
  }
  CHECK(opened_pen);
  send_cmd(R"({"op":"close","request_id":6})");
  // Active request 1 must still prefill and step cleanly!
  send_cmd(R"({"op":"prefill","request_id":1})");
  send_cmd(R"({"op":"step","request_ids":[1]})");
  send_cmd(R"({"op":"shutdown"})");
  CHECK(vt.serve_stop(srv, &exit_status) == CRUCIBLE_OK);
  CHECK(exit_status == 0);

  // Unknown serve flag must fail closed.
  {
    const char* bad_argv[] = {"--ctx", "128", "--streams", "1", "--unknown-flag", "1"};
    crucible_serve_cfg_t bad_srv_cfg{};
    bad_srv_cfg.struct_size = sizeof(bad_srv_cfg);
    bad_srv_cfg.checkpoint = valid_str.c_str();
    bad_srv_cfg.args = bad_argv;
    bad_srv_cfg.n_args = 6;
    std::vector<std::string> bad_lines;
    crucible_serve_t* bad_srv = nullptr;
    int32_t bad_exit = 0;
    CHECK(vt.serve_start(&bad_srv_cfg, &CollectLine, &bad_lines, &bad_srv, &bad_exit) == CRUCIBLE_E_INVALID_ARGUMENT);
    CHECK(bad_srv == nullptr && bad_exit == 2);
  }

  int token_events = 0;
  int done_events = 0;
  for (const auto& l : lines) {
    if (l.find("\"event\":\"token\"") != std::string::npos) ++token_events;
    if (l.find("\"event\":\"done\"") != std::string::npos) ++done_events;
  }
  CHECK(token_events == 2);
  CHECK(done_events == 1);

  fs::remove_all(base);
  dlclose(handle);

  if (g_failures != 0) {
    std::fprintf(stderr, "deepseekv41_plugin_abi_test: %d failure(s)\n", g_failures);
    return 1;
  }
  std::printf("deepseekv41_plugin_abi_test: ALL PASS\n");
  return 0;
}
