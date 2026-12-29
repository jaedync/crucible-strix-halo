// End-to-end host dlopen ABI verification for libcrucible_deepseekv41_host.so (crucible_plugin_v1).
#include "../../engine/ffi/crucible_plugin_v1.h"
#include "../../engine/ffi/deepseekv41_backend.h"
#include "../../engine/model/deepseekv41/geometry.h"

#include <algorithm>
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
      "max_position_embeddings": 1024,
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

// An exact GEMV pass over a wide prefill grid can outlast the server watchdog.
// The reported grid stays fixed. The cursor gives the actual work per call.
static void CheckWideGrid(const crucible_plugin_v1_t& vt, const std::string& checkpoint) {
  const char* args[] = {"--ctx", "1024", "--streams", "1", "--prefill", "1024"};
  crucible_serve_cfg_t cfg{};
  cfg.struct_size = sizeof(cfg);
  cfg.checkpoint = checkpoint.c_str();
  cfg.args = args;
  cfg.n_args = 6;
  std::vector<std::string> events;
  int32_t status = -1;
  crucible_serve_t* server = nullptr;
  CHECK(vt.serve_start(&cfg, &CollectLine, &events, &server, &status) == CRUCIBLE_OK);
  if (!server) return;
  CHECK(!events.empty() && events.front().find(R"("prefill_rows":1024)") != std::string::npos);
  auto send = [&](const std::string& cmd) {
    events.clear();
    CHECK(vt.serve_command(server, cmd.c_str(), cmd.size()) == CRUCIBLE_OK);
  };
  std::string ids = "3";
  for (int i = 1; i < 513; ++i) ids += ",3";
  send(R"({"op":"open","request_id":1,"request":{"ids":[)" + ids + R"(],"max_tokens":1}})");
  const int limit = crucible::NumericsExact() ? 256 : 1024;
  for (int offset = 0; offset < 513; offset += limit) {
    send(R"({"op":"prefill","request_id":1})");
    const int end = std::min(offset + limit, 513);
    CHECK(events.size() == (end < 513 ? 1u : 3u));
    CHECK(!events.empty() && events.back().find("\"cursor\":" + std::to_string(end) + ",") != std::string::npos);
  }
  send(R"({"op":"shutdown"})");
  CHECK(vt.serve_stop(server, &status) == CRUCIBLE_OK && status == 0);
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

  CheckWideGrid(vt, valid_str);

  // Batch-v1 serve protocol smoke.
  std::vector<std::string> lines;
  const char* argv_serve[] = {"--ctx", "128", "--streams", "2", "--prefill", "16"};
  crucible_serve_cfg_t srv_cfg{};
  srv_cfg.struct_size = sizeof(srv_cfg);
  srv_cfg.checkpoint = valid_str.c_str();
  srv_cfg.args = argv_serve;
  srv_cfg.n_args = 6;
  crucible_serve_t* srv = nullptr;
  int32_t exit_status = -1;
  CHECK(vt.serve_start(&srv_cfg, &CollectLine, &lines, &srv, &exit_status) == CRUCIBLE_OK);
  CHECK(srv != nullptr);
  CHECK(!lines.empty() && lines[0].find("\"event\":\"ready\"") != std::string::npos);
  CHECK(lines[0].find("\"family\":\"deepseekv41\"") != std::string::npos);
  CHECK(lines[0].find("\"arch\":\"deepseek_v41\"") != std::string::npos);
  CHECK(lines[0].find("\"slot_contexts\":[128,128]") != std::string::npos);
  CHECK(lines[0].find(R"("prefill_rows":16,)") != std::string::npos);
  CHECK(lines[0].find("\"ping\":true") != std::string::npos);
  CHECK(lines[0].find(R"("output_sampling":1,)") != std::string::npos);
  CHECK(lines[0].find(R"("tool_sampling":1,)") != std::string::npos);
  CHECK(lines[0].find(R"("tool_sampling_multi":1,)") != std::string::npos);
  CHECK(lines[0].find(R"("tool_match_len":1,)") != std::string::npos);
  CHECK(lines[0].find(R"("thinking_tool_markers":1,)") != std::string::npos);
  CHECK(lines[0].find(R"("constraint":1,)") != std::string::npos);
  CHECK(lines[0].find(R"("think_moe_top_k_max":8,)") != std::string::npos);

  auto send_cmd = [&](const std::string& cmd) {
    CHECK(vt.serve_command(srv, cmd.c_str(), cmd.size()) == CRUCIBLE_OK);
  };
  send_cmd(R"({"op":"ping"})");
  // Out-of-range router width, orphan alpha_norm, orphan/oversized think_moe_end, and bad phase options must fail
  // closed while keeping the session usable.
  for (const std::string fields : {R"("think_moe_top_k":9,"in_thinking":1,"think_end_id":5)",
                                   R"("think_moe_top_k":0,"in_thinking":1,"think_end_id":5)",
                                   R"("think_moe_alpha_norm":false)", R"("think_moe_end":1)",
                                   R"("think_moe_top_k":4,"think_moe_end":2)",
                                   R"("think_moe_top_k":4,"in_thinking":1)",
                                   R"("output_sampling":{"top_k":257})", R"("in_thinking":1,"output_sampling":{})",
                                   R"("tool_sampling":{},"tool_start_id":1,"tool_end_id":1)",
                                   R"("tool_sampling":{},"tool_start_ids":[1,2],"tool_end_ids":[1,2])",
                                   R"("tool_sampling":{},"tool_start_ids":[],"tool_end_ids":[1,2])",
                                   R"("tool_sampling":{},"tool_start_id":1,"tool_start_ids":[1,2],"tool_end_ids":[3,4])",
                                   R"("tool_sampling":{"min_p":2},"tool_start_id":1,"tool_end_id":2)",
                                   R"("tool_sampling":{},"tool_start_ids":[6,7,8],"tool_end_ids":[9,7,8],"tool_match_len":3)",
                                   R"("think_end_id":5,"in_thinking":1,"tool_start_ids":[6,7,8],"tool_match_len":2)",
                                   R"("tool_start_ids":[6,7,8],"tool_start_closes_thinking":1)"}) {
    const size_t before = lines.size();
    send_cmd(R"({"op":"open","request_id":10,"request":{"ids":[3],)" + fields + "}}");
    CHECK(lines.size() == before + 2 && lines[before].find(R"("event":"error")") != std::string::npos &&
          lines[before].find(R"("recoverable":true)") != std::string::npos);
  }
  for (const std::string fields : {R"("output_sampling":{"temperature":0},"think_end_id":5,"in_thinking":1)",
                                   R"("think_moe_top_k":4,"think_moe_alpha_norm":true,"think_end_id":5,"in_thinking":1)",
                                   R"("think_moe_top_k":4,"think_moe_alpha_norm":false,"think_moe_end":1)",
                                   R"("think_moe_top_k":8,"think_end_id":5,"in_thinking":1)",
                                   R"("tool_sampling":{},"tool_start_id":6,"tool_end_id":7,"in_tool_call":1)",
                                   R"("tool_sampling":{},"tool_start_ids":[6,7,8],"tool_end_ids":[9,7,8],"tool_match_len":2)",
                                   R"("think_end_id":5,"in_thinking":1,"thinking_dry":{},"tool_start_ids":[6,7,8],)"
                                   R"("tool_start_closes_thinking":1,"tool_match_len":2)",
                                   R"("tool_sampling":{"top_p":0.5},"tool_start_ids":[6,7,8],"tool_end_ids":[9,7,8],)"
                                   R"("output_sampling":{"top_k":2},"temperature":0.8,"think_end_id":5,"in_thinking":1)",
                                   R"("tool_sampling":{"top_p":0.5},"tool_start_id":6,"tool_end_id":7,)"
                                   R"("output_sampling":{"top_k":2},"temperature":0.8,"think_end_id":5,"in_thinking":1)"}) {
    const size_t before = lines.size();
    send_cmd(R"({"request":{"ids":[3],)" + fields + R"(},"op":"open","request_id":10})");
    CHECK(lines.size() == before + 2 && lines[before].find(R"("event":"opened")") != std::string::npos);
    send_cmd(R"({"op":"close","request_id":10})");
  }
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
  // Regression H4: duplicate / unknown request_id in step must fail closed WITHOUT advancing request 1 and emit recoverable=false.
  const size_t before_bad_step = lines.size();
  send_cmd(R"({"op":"step","request_ids":[1,1]})");
  send_cmd(R"({"op":"step","request_ids":[1,999]})");
  int nonrec_step_errs = 0;
  int stray_toks = 0;
  for (size_t i = before_bad_step; i < lines.size(); ++i) {
    if (lines[i].find("\"event\":\"error\"") != std::string::npos &&
        lines[i].find("\"recoverable\":false") != std::string::npos) {
      ++nonrec_step_errs;
    }
    if (lines[i].find("\"event\":\"token\"") != std::string::npos) ++stray_toks;
  }
  CHECK(nonrec_step_errs == 2);
  CHECK(stray_toks == 0);
  // Invalid top_logprobs/constraint options, max_tokens=0, spec=17, and "request" before "op" order must fail closed.
  const size_t before_unsup = lines.size();
  send_cmd(R"({"op":"open","request_id":7,"request":{"ids":[3,4],"max_tokens":2,"top_logprobs":2}})");
  send_cmd(R"({"op":"open","request_id":7,"request":{"ids":[3,4],"max_tokens":1,"temperature":0.5,"top_logprobs":2}})");
  send_cmd(R"({"op":"open","request_id":7,"request":{"ids":[3,4],"max_tokens":1,"top_logprobs":21}})");
  send_cmd(R"({"op":"open","request_id":7,"request":{"ids":[3,4],"max_tokens":1,"output_sampling":{},"top_logprobs":2}})");
  send_cmd(R"({"op":"open","request_id":7,"request":{"ids":[3,4],"max_tokens":1,"constraint":{}}})");
  send_cmd(R"({"op":"open","request_id":7,"request":{"ids":[3,4],"max_tokens":1,"constraint":{"kind":"json_object"},"top_logprobs":2}})");
  send_cmd(R"({"op":"open","request_id":7,"request":{"ids":[3,4],"max_tokens":1,"constraint_from":0}})");
  send_cmd(R"({"op":"open","request_id":7,"request":{"ids":[3,4],"max_tokens":0}})");
  send_cmd(R"({"op":"open","request_id":7,"request":{"ids":[3,4],"max_tokens":1,"spec":17}})");
  send_cmd(R"({"request":{"ids":[3,4],"max_tokens":1,"constraint":{}},"op":"open","request_id":7})");
  int open_rec_errs = 0;
  bool saw_req_before_op_open = false;
  for (size_t i = before_unsup; i < lines.size(); ++i) {
    if (lines[i].find("\"event\":\"error\"") != std::string::npos &&
        lines[i].find("\"recoverable\":true") != std::string::npos) {
      ++open_rec_errs;
    }
    if (lines[i].find("\"event\":\"batch_end\"") != std::string::npos &&
        lines[i].find("\"op\":\"open\"") != std::string::npos) {
      saw_req_before_op_open = true;
    }
  }
  CHECK(open_rec_errs == 10);
  CHECK(saw_req_before_op_open);
  // Valid top_logprobs=4 (max_tokens=1, temperature=0) must emit a token event with "logprobs":[[...]].
  {
    const size_t b_lp = lines.size();
    send_cmd(R"({"op":"open","request_id":7,"request":{"ids":[3,4],"max_tokens":1,"temperature":0.0,"top_logprobs":4}})");
    send_cmd(R"({"op":"prefill","request_id":7})");
    bool saw_lp = false;
    for (size_t i = b_lp; i < lines.size(); ++i) {
      if (lines[i].find("\"event\":\"token\"") != std::string::npos &&
          lines[i].find("\"logprobs\":[[") != std::string::npos) {
        saw_lp = true;
      }
    }
    CHECK(saw_lp);
  }
  // Regression M-R2-2 & L-R3-1: empty request_ids and non-open ops carrying stray "request" must emit recoverable=false.
  const size_t before_empty = lines.size();
  send_cmd(R"({"op":"step","request_ids":[]})");
  send_cmd(R"({"op":"verify_step","request_ids":[]})");
  send_cmd(R"({"request":{"ids":[3],"max_tokens":1},"op":"prefill","request_id":999})");
  int empty_errs = 0;
  for (size_t i = before_empty; i < lines.size(); ++i) {
    if (lines[i].find("\"event\":\"error\"") != std::string::npos &&
        lines[i].find("\"recoverable\":false") != std::string::npos) {
      ++empty_errs;
    }
  }
  CHECK(empty_errs == 3);
  // Regression H4: exact-fit open (prompt_len=128, max_tokens=1 -> need = 128 + 1 - 1 = 128) & stop_ids:[] clears default_stop.
  {
    std::string exact_ids = "[";
    for (int k = 0; k < 128; ++k) {
      if (k > 0) exact_ids += ',';
      exact_ids += "3";
    }
    exact_ids += "]";
    const size_t b_ex = lines.size();
    send_cmd(R"({"op":"open","request_id":8,"request":{"ids":)" + exact_ids + R"(,"max_tokens":1,"stop_ids":[]}})");
    bool opened_exact = false;
    for (size_t i = b_ex; i < lines.size(); ++i) {
      if (lines[i].find("\"event\":\"opened\"") != std::string::npos &&
          lines[i].find("\"request_id\":8") != std::string::npos) {
        opened_exact = true;
      }
    }
    CHECK(opened_exact);
    for (int cursor = 16; cursor <= 128; cursor += 16) {
      const size_t before = lines.size();
      send_cmd(R"({"op":"prefill","request_id":8})");
      CHECK(lines.size() == before + (cursor < 128 ? 1 : 3));
      CHECK(lines.back().find(R"("event":"batch_end")") != std::string::npos);
      CHECK(lines.back().find("\"cursor\":" + std::to_string(cursor)) != std::string::npos);
    }
    // Regression H4: stop_ids:[] clears default_stop so EOS token (1) does NOT trigger finish_reason="stop".
    // With base=255: emitted=0 -> (255+0+1)%256=0; emitted=1 -> (255+1+1)%256=1 (EOS!); emitted=2 -> 2 (length!).
    const size_t b_eos = lines.size();
    send_cmd(R"({"op":"open","request_id":9,"request":{"ids":[255],"max_tokens":3,"stop_ids":[]}})");
    send_cmd(R"({"op":"prefill","request_id":9})");
    send_cmd(R"({"op":"step","request_ids":[9]})");
    send_cmd(R"({"op":"step","request_ids":[9]})");
    bool saw_eos_tok = false;
    bool saw_len_done = false;
    for (size_t i = b_eos; i < lines.size(); ++i) {
      if (lines[i].find("\"event\":\"token\"") != std::string::npos && lines[i].find("\"id\":1") != std::string::npos) {
        saw_eos_tok = true;
      }
      if (lines[i].find("\"event\":\"done\"") != std::string::npos &&
          lines[i].find("\"request_id\":9") != std::string::npos &&
          lines[i].find("\"completion_tokens\":3") != std::string::npos &&
          lines[i].find("\"finish_reason\":\"length\"") != std::string::npos) {
        saw_len_done = true;
      }
    }
    CHECK(saw_eos_tok);
    CHECK(saw_len_done);
  }
  send_cmd(R"({"op":"step","request_ids":[1]})");
  int completed_tails = 0;
  // Vary the tail and cancellation point, then reopen the same slot and request id.
  for (int len = 1; len <= 128; ++len) {
    std::string ids = "3";
    for (int i = 1; i < len; ++i) ids += ",3";
    send_cmd(R"({"op":"open","request_id":10,"request":{"ids":[)" + ids + R"(],"max_tokens":1}})");
    const int cancel_after = 16 * ((len * 13) % 9);
    if (cancel_after >= len) ++completed_tails;
    for (int offset = 0; offset < len; offset += 16) {
      if (offset == cancel_after) {
        send_cmd(R"({"op":"close","request_id":10})");
        break;
      }
      const size_t before = lines.size();
      send_cmd(R"({"op":"prefill","request_id":10})");
      const int end = std::min(offset + 16, len);
      CHECK(lines.size() == before + (end < len ? 1 : 3));
      CHECK(lines.back().find("\"cursor\":" + std::to_string(end)) != std::string::npos);
      send_cmd(R"({"op":"ping"})");
      CHECK(lines.back().find("\"cursor\"") == std::string::npos);
    }
  }
  send_cmd(R"({"op":"shutdown"})");
  CHECK(vt.serve_stop(srv, &exit_status) == CRUCIBLE_OK);
  CHECK(exit_status == 0);

  // Regression H4: short-slot lease math (prompt_len + max_tokens - 1 == short_ctx leases short_ctx).
  {
    std::vector<std::string> slines;
    const char* s_argv[] = {"--ctx", "256", "--streams", "2", "--short-streams", "1", "--short-ctx", "128"};
    crucible_serve_cfg_t sc{};
    sc.struct_size = sizeof(sc);
    sc.checkpoint = valid_str.c_str();
    sc.args = s_argv;
    sc.n_args = 8;
    crucible_serve_t* ss = nullptr;
    int32_t sexit = -1;
    CHECK(vt.serve_start(&sc, &CollectLine, &slines, &ss, &sexit) == CRUCIBLE_OK);
    if (ss) {
      std::string ids100 = "[";
      for (int k = 0; k < 100; ++k) {
        if (k > 0) ids100 += ',';
        ids100 += "3";
      }
      ids100 += "]";
      const std::string cmd =
          R"({"op":"open","request_id":1,"request":{"ids":)" + ids100 + R"(,"max_tokens":29,"stop_ids":[]}})";
      CHECK(vt.serve_command(ss, cmd.c_str(), cmd.size()) == CRUCIBLE_OK);
      bool leased_128 = false;
      for (const auto& l : slines) {
        if (l.find("\"event\":\"opened\"") != std::string::npos &&
            l.find("\"slot_context\":128") != std::string::npos) {
          leased_128 = true;
        }
      }
      CHECK(leased_128);
      const std::string sd = R"({"op":"shutdown"})";
      CHECK(vt.serve_command(ss, sd.c_str(), sd.size()) == CRUCIBLE_OK);
      CHECK(vt.serve_stop(ss, &sexit) == CRUCIBLE_OK);
      CHECK(sexit == 0);
    }
  }

  // Regression: set_engram_token_map installs valid compressed vocab map and fails closed on invalid maps.
  {
    std::vector<std::string> elines;
    const char* e_argv[] = {"--ctx", "128", "--streams", "1"};
    crucible_serve_cfg_t ec{};
    ec.struct_size = sizeof(ec);
    ec.checkpoint = valid_str.c_str();
    ec.args = e_argv;
    ec.n_args = 4;
    crucible_serve_t* es = nullptr;
    int32_t eexit = -1;
    CHECK(vt.serve_start(&ec, &CollectLine, &elines, &es, &eexit) == CRUCIBLE_OK);
    if (es) {
      CHECK(!elines.empty() && elines[0].find("\"engram_token_map\":true") != std::string::npos);
      CHECK(!elines.empty() && elines[0].find(R"("prefill_rows":128,)") != std::string::npos);
      std::string good_ids = "[";
      for (int k = 0; k < 256; ++k) {
        if (k > 0) good_ids += ',';
        good_ids += std::to_string((k * 7) % 64);
      }
      good_ids += "]";
      const std::string good_cmd = R"({"op":"set_engram_token_map","ids":)" + good_ids + "}";
      const size_t before_good = elines.size();
      CHECK(vt.serve_command(es, good_cmd.c_str(), good_cmd.size()) == CRUCIBLE_OK);
      bool good_ok = false;
      for (size_t i = before_good; i < elines.size(); ++i) {
        CHECK(elines[i].find("\"event\":\"error\"") == std::string::npos);
        if (elines[i].find("\"event\":\"batch_end\"") != std::string::npos &&
            elines[i].find("\"op\":\"set_engram_token_map\"") != std::string::npos) {
          good_ok = true;
        }
      }
      CHECK(good_ok);

      const std::string bad_len = R"({"op":"set_engram_token_map","ids":[0,1,2]})";
      const size_t before_bad = elines.size();
      CHECK(vt.serve_command(es, bad_len.c_str(), bad_len.size()) == CRUCIBLE_OK);
      bool saw_bad_err = false;
      for (size_t i = before_bad; i < elines.size(); ++i) {
        if (elines[i].find("\"event\":\"error\"") != std::string::npos) saw_bad_err = true;
      }
      CHECK(saw_bad_err);

      const std::string sd = R"({"op":"shutdown"})";
      CHECK(vt.serve_command(es, sd.c_str(), sd.size()) == CRUCIBLE_OK);
      CHECK(vt.serve_stop(es, &eexit) == CRUCIBLE_OK);
      CHECK(eexit == 0);
    }
  }

  // Unknown serve flag and fail-closed --draft-overlay / --draft-overlay-sha256 refusals over dlopen ABI.
  {
    auto check_refused = [&](std::initializer_list<const char*> flag_list, crucible_status_t want_status,
                             int32_t want_exit) {
      std::vector<const char*> argv(flag_list);
      crucible_serve_cfg_t sc{};
      sc.struct_size = sizeof(sc);
      sc.checkpoint = valid_str.c_str();
      sc.args = argv.data();
      sc.n_args = argv.size();
      std::vector<std::string> err_lines;
      crucible_serve_t* s = nullptr;
      int32_t ex = 0;
      CHECK(vt.serve_start(&sc, &CollectLine, &err_lines, &s, &ex) == want_status);
      CHECK(s == nullptr && ex == want_exit);
    };
    const std::string fake_ov = (base / "fake_overlay.safetensors").string();
    {
      std::ofstream out(fake_ov, std::ios::binary);
      out << "placeholder";
    }
    check_refused({"--ctx", "128", "--streams", "1", "--unknown-flag", "1"}, CRUCIBLE_E_INVALID_ARGUMENT, 2);
    check_refused({"--ctx", "128", "--streams", "1", "--draft-overlay-sha256",
                   "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"},
                  CRUCIBLE_E_INVALID_ARGUMENT, 2);
    check_refused({"--ctx", "128", "--streams", "1", "--draft-overlay", fake_ov.c_str(), "--draft-overlay-sha256",
                   "not-hex"},
                  CRUCIBLE_E_INVALID_ARGUMENT, 2);
    check_refused({"--ctx", "128", "--streams", "1", "--mtp-window", "0", "--draft-overlay", fake_ov.c_str()},
                  CRUCIBLE_E_INVALID_ARGUMENT, 2);
    check_refused({"--ctx", "128", "--streams", "1", "--draft-overlay", fake_ov.c_str()}, CRUCIBLE_E_CONFIG, 1);
  }

  int token_events = 0;
  int done_events = 0;
  for (const auto& l : lines) {
    if (l.find("\"event\":\"token\"") != std::string::npos) ++token_events;
    if (l.find("\"event\":\"done\"") != std::string::npos) ++done_events;
  }
  CHECK(token_events == 7 + completed_tails);  // req 1 (2) + req 7 logprobs (1) + req 8 (1) + req 9 (3) + completed tails
  CHECK(done_events == 4 + completed_tails);

  fs::remove_all(base);
  dlclose(handle);

  if (g_failures != 0) {
    std::fprintf(stderr, "deepseekv41_plugin_abi_test: %d failure(s)\n", g_failures);
    return 1;
  }
  std::printf("deepseekv41_plugin_abi_test: ALL PASS\n");
  return 0;
}
