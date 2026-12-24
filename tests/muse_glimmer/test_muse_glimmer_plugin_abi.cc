// SPDX-License-Identifier: Apache-2.0
// Pure-host dlopen ABI and batch-v1 serve test for libcrucible_muse_glimmer_host.so (crucible_plugin_v1).
#include "../../engine/ffi/crucible_plugin_v1.h"
#include "../../engine/model/muse_glimmer/cpu_forward.h"
#include "../../engine/model/muse_glimmer/geometry.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <iterator>
#include <map>
#include <string>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;
using namespace crucible::muse_glimmer;

static int g_failures = 0;

#define CHECK(cond)                                                        \
  do {                                                                     \
    if (!(cond)) {                                                         \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      ++g_failures;                                                        \
    }                                                                      \
  } while (0)

struct TensorBlob {
  std::string dtype;
  std::vector<int64_t> shape;
  std::vector<uint8_t> bytes;
};

static uint16_t F32ToBf16(float x) {
  return crucible::exl3_host::F32ToBf16Bits(x);
}

static TensorBlob MakeBf16(const std::vector<int64_t>& shape, uint32_t seed, float scale = 0.08f) {
  size_t n = 1;
  for (int64_t d : shape) n *= size_t(d);
  TensorBlob b{"BF16", shape, std::vector<uint8_t>(n * 2)};
  uint32_t s = seed ? seed : 1u;
  for (size_t i = 0; i < n; ++i) {
    s = s * 1664525u + 1013904223u;
    const float v = (float(int32_t(s >> 8)) / float(1 << 23) - 1.0f) * scale;
    const uint16_t bf = F32ToBf16(v);
    std::memcpy(b.bytes.data() + i * 2, &bf, 2);
  }
  return b;
}

static TensorBlob MakeConstBf16(const std::vector<int64_t>& shape, float val) {
  size_t n = 1;
  for (int64_t d : shape) n *= size_t(d);
  TensorBlob b{"BF16", shape, std::vector<uint8_t>(n * 2)};
  const uint16_t bf = F32ToBf16(val);
  for (size_t i = 0; i < n; ++i) std::memcpy(b.bytes.data() + i * 2, &bf, 2);
  return b;
}

static void WriteSafetensorsFile(const fs::path& path, const std::map<std::string, TensorBlob>& tensors) {
  std::string hdr = "{";
  size_t off = 0;
  bool first = true;
  for (const auto& [name, blob] : tensors) {
    if (!first) hdr += ",";
    first = false;
    hdr += "\"" + name + "\":{\"dtype\":\"" + blob.dtype + "\",\"shape\":[";
    for (size_t i = 0; i < blob.shape.size(); ++i) {
      if (i) hdr += ",";
      hdr += std::to_string(blob.shape[i]);
    }
    hdr += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + blob.bytes.size()) + "]}";
    off += blob.bytes.size();
  }
  hdr += "}";
  while (hdr.size() % 8 != 0) hdr.push_back(' ');
  std::ofstream out(path, std::ios::binary);
  const uint64_t hlen = hdr.size();
  out.write(reinterpret_cast<const char*>(&hlen), 8);
  out.write(hdr.data(), std::streamsize(hdr.size()));
  for (const auto& [_, blob] : tensors) {
    out.write(reinterpret_cast<const char*>(blob.bytes.data()), std::streamsize(blob.bytes.size()));
  }
  // Write model.safetensors.index.json so st::Checkpoint opens cleanly.
  std::ofstream idx(path.parent_path() / "model.safetensors.index.json");
  idx << "{\"metadata\":{\"total_size\":" << off << "},\"weight_map\":{";
  bool ifirst = true;
  for (const auto& [name, _] : tensors) {
    if (!ifirst) idx << ",";
    ifirst = false;
    idx << "\"" << name << "\":\"" << path.filename().string() << "\"";
  }
  idx << "}}\n";
}

static void WriteTinyMuseCheckpoint(const fs::path& dir) {
  fs::create_directories(dir);
  const auto& g = kMuseGlimmerTiny;
  {
    std::ofstream cfg(dir / "config.json");
    cfg << R"({
      "model_type": "muse_glimmer",
      "text_config": {
        "model_type": "muse_glimmer_text",
        "hidden_size": 128,
        "intermediate_size": 256,
        "num_hidden_layers": 8,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 128,
        "vocab_size": 250,
        "max_position_embeddings": 64,
        "sliding_window": 8,
        "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention",
                        "sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
        "rms_norm_eps": 1e-5,
        "post_norm_eps": 1e-8,
        "qk_scale_factor": 3.87,
        "output_multiplier": 0.19611613513818404,
        "final_logit_softcapping": 20.0,
        "rope_parameters": {
          "sliding_attention": {"rope_theta": 500000.0},
          "full_attention": {"rope_theta": 0.0}
        },
        "bos_token_id": 1,
        "eos_token_id": 2,
        "pad_token_id": 0
      }
    })";
  }

  std::map<std::string, TensorBlob> t;
  const std::string kp = "model.language_model.";
  t[kp + "embed_tokens.weight"] = MakeBf16({g.vocab, g.hidden}, 1, 0.2f);
  t[kp + "norm.weight"] = MakeConstBf16({g.hidden}, 1.0f);
  t["lm_head.weight"] = MakeBf16({g.vocab, g.hidden}, 2, 0.15f);
  // Vision tensor should be cleanly ignored by the text plugin.
  t["model.vision_tower.patch_embedding.weight"] = MakeConstBf16({8, 8}, 0.5f);
  for (int l = 0; l < g.layers; ++l) {
    const std::string lp = kp + "layers." + std::to_string(l) + ".";
    const uint32_t s = uint32_t(100 + l * 37);
    t[lp + "input_layernorm.weight"] = MakeConstBf16({g.hidden}, 0.0f);
    t[lp + "post_attention_layernorm.weight"] = MakeConstBf16({g.hidden}, 0.0f);
    t[lp + "pre_feedforward_layernorm.weight"] = MakeConstBf16({g.hidden}, 0.0f);
    t[lp + "post_feedforward_layernorm.weight"] = MakeConstBf16({g.hidden}, 0.0f);
    t[lp + "self_attn.q_proj.weight"] = MakeBf16({g.QDim(), g.hidden}, s + 1);
    t[lp + "self_attn.k_proj.weight"] = MakeBf16({g.KvDim(), g.hidden}, s + 2);
    t[lp + "self_attn.v_proj.weight"] = MakeBf16({g.KvDim(), g.hidden}, s + 3);
    t[lp + "self_attn.gate_proj.weight"] = MakeBf16({g.QDim(), g.hidden}, s + 4);
    t[lp + "self_attn.o_proj.weight"] = MakeBf16({g.hidden, g.QDim()}, s + 5);
    t[lp + "mlp.gate_proj.weight"] = MakeBf16({g.intermediate, g.hidden}, s + 6);
    t[lp + "mlp.up_proj.weight"] = MakeBf16({g.intermediate, g.hidden}, s + 7);
    t[lp + "mlp.down_proj.weight"] = MakeBf16({g.hidden, g.intermediate}, s + 8);
  }
  WriteSafetensorsFile(dir / "model.safetensors", t);
}

static void LineSinkCb(const char* line, size_t len, void* ud) {
  auto* lines = static_cast<std::vector<std::string>*>(ud);
  lines->emplace_back(line, len);
}

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: %s <path/to/libcrucible_muse_glimmer_host.so>\n", argv[0]);
    return 2;
  }

  void* handle = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
  if (!handle) {
    std::fprintf(stderr, "dlopen failed: %s\n", dlerror());
    return 1;
  }
  auto entry = reinterpret_cast<crucible_plugin_v1_fn>(dlsym(handle, CRUCIBLE_PLUGIN_ENTRY_SYMBOL));
  CHECK(entry != nullptr);
  if (!entry) return 1;

  // Fail-closed ABI checks.
  CHECK(entry(nullptr) == CRUCIBLE_E_INVALID_ARGUMENT);
  crucible_plugin_v1_t bad{};
  bad.struct_size = sizeof(bad) - 4;
  CHECK(entry(&bad) == CRUCIBLE_E_ABI);

  crucible_plugin_v1_t vt{};
  vt.struct_size = sizeof(vt);
  CHECK(entry(&vt) == CRUCIBLE_OK);
  CHECK(vt.abi_version == CRUCIBLE_PLUGIN_ABI_VERSION);
  CHECK(std::strcmp(vt.family_name, CRUCIBLE_PLUGIN_FAMILY_MUSE_GLIMMER) == 0);
  CHECK(vt.serve_start != nullptr && vt.serve_command != nullptr && vt.serve_stop != nullptr);
  CHECK(vt.engine_load != nullptr && vt.session_create != nullptr);

  const fs::path tmp = fs::temp_directory_path() / ("muse_glimmer_abi_" + std::to_string(getpid()));
  WriteTinyMuseCheckpoint(tmp);

  // Engine + Session load check.
  crucible_load_cfg_t lcfg{};
  lcfg.struct_size = sizeof(lcfg);
  const std::string ckpt_str = tmp.string();
  lcfg.checkpoint = ckpt_str.c_str();
  lcfg.context = 64;
  crucible_engine_t* eng = nullptr;
  const int32_t load_rc = vt.engine_load(&lcfg, &eng);
  if (load_rc != CRUCIBLE_OK) {
    char err[512]{};
    vt.last_error(err, sizeof(err));
    std::fprintf(stderr, "engine_load failed rc=%d: %s\n", load_rc, err);
  }
  CHECK(load_rc == CRUCIBLE_OK);
  CHECK(eng != nullptr);
  crucible_engine_info_t einfo{};
  einfo.struct_size = sizeof(einfo);
  CHECK(vt.engine_get_info(eng, &einfo) == CRUCIBLE_OK);
  CHECK(einfo.vocab == 250);
  CHECK(einfo.layers == 8);
  CHECK(einfo.hidden == 128);
  CHECK(einfo.context == 64);
  // H3: zero-initialized LoadConfig (prefill_rows == 0) must default to a positive chunk size.
  CHECK(einfo.prefill_rows == 256);

  crucible_session_cfg_t scfg{};
  scfg.struct_size = sizeof(scfg);
  scfg.slots = 2;
  crucible_session_t* sess = nullptr;
  CHECK(vt.session_create(eng, &scfg, &sess) == CRUCIBLE_OK);
  CHECK(sess != nullptr);
  vt.session_free(sess);
  vt.engine_free(eng);

  // Full batch-v1 serve lifecycle + prefix cache reuse + explicit image refusal.
  std::vector<std::string> lines;
  const char* args[] = {"--streams", "2", "--ctx", "64", "--cache-mib", "64", "--prefill", "2"};
  crucible_serve_cfg_t srv_cfg{};
  srv_cfg.struct_size = sizeof(srv_cfg);
  srv_cfg.checkpoint = ckpt_str.c_str();
  srv_cfg.args = args;
  srv_cfg.n_args = std::size(args);
  crucible_serve_t* srv = nullptr;
  int32_t exit_code = -1;
  CHECK(vt.serve_start(&srv_cfg, LineSinkCb, &lines, &srv, &exit_code) == CRUCIBLE_OK);
  CHECK(srv != nullptr);
  CHECK(!lines.empty() && lines[0].find("\"family\":\"muse_glimmer\"") != std::string::npos);

  auto send = [&](const std::string& cmd) {
    CHECK(vt.serve_command(srv, cmd.c_str(), cmd.size()) == CRUCIBLE_OK);
  };

  send(R"({"op":"ping"})");
  auto expect_prefill = [&](int id, size_t cursor, std::initializer_list<std::string> events = {}) {
    const size_t before = lines.size();
    send(R"({"op":"prefill","request_id":)" + std::to_string(id) + "}");
    CHECK(lines.size() == before + events.size() + 1);
    size_t i = before;
    for (const auto& event : events) CHECK(lines.at(i++).starts_with(R"({"event":")" + event + R"(",)"));
    CHECK(lines.back().starts_with(R"({"event":"batch_end","op":"prefill","cursor":)" +
                                   std::to_string(cursor) + ","));
  };

  // Request 1: cold prefill + 2 decode steps.
  send(R"({"op":"open","request_id":1,"request":{"ids":[1,5,9,13,17],"max_tokens":3,"temperature":0}})");
  expect_prefill(1, 2);
  expect_prefill(1, 4);
  expect_prefill(1, 5, {"token"});
  send(R"({"op":"step","request_ids":[1]})");
  send(R"({"op":"step","request_ids":[1]})");

  // Request 2: extends Request 1's exact prompt -> must hit prefix cache (cached_tokens == 5)!
  const size_t before_r2 = lines.size();
  send(R"({"op":"open","request_id":2,"request":{"ids":[1,5,9,13,17,21,25,29,33],"max_tokens":2,"temperature":0}})");
  bool saw_cache_hit = false;
  for (size_t i = before_r2; i < lines.size(); ++i) {
    if (lines[i].find("\"cached_tokens\":5") != std::string::npos) saw_cache_hit = true;
  }
  CHECK(saw_cache_hit);
  expect_prefill(2, 7);
  expect_prefill(2, 9, {"token"});
  send(R"({"op":"close","request_id":2})");

  // Request 3: different tenant must NOT see Request 1's cached prefix!
  const size_t before_r3 = lines.size();
  send(R"({"op":"open","request_id":3,"request":{"ids":[1,5,9,13,17,21],"max_tokens":1,"temperature":0,"tenant":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"}})");
  bool saw_zero_cache = false;
  for (size_t i = before_r3; i < lines.size(); ++i) {
    if (lines[i].find("\"cached_tokens\":0") != std::string::npos) saw_zero_cache = true;
  }
  CHECK(saw_zero_cache);
  send(R"({"op":"close","request_id":3})");

  // Request 4: image input must be cleanly refused with recoverable error!
  const size_t before_img = lines.size();
  send(R"({"op":"open","request_id":4,"request":{"ids":[1,5],"max_tokens":1,"images":[{"offset":0}]}})");
  bool saw_img_refusal = false;
  for (size_t i = before_img; i < lines.size(); ++i) {
    if (lines[i].find("\"recoverable\":true") != std::string::npos &&
        lines[i].find("image") != std::string::npos) {
      saw_img_refusal = true;
    }
  }
  CHECK(saw_img_refusal);

  // Closing a partial prefill must not cache the unfinished prompt. A one-token
  // response releases the request during the final pass, before batch_end.
  send(R"({"op":"open","request_id":5,"request":{"ids":[2,4,6,8],"max_tokens":1}})");
  expect_prefill(5, 2);
  send(R"({"op":"close","request_id":5})");
  send(R"({"op":"open","request_id":6,"request":{"ids":[2,4,6,8,10],"max_tokens":1}})");
  expect_prefill(6, 2);
  expect_prefill(6, 4);
  expect_prefill(6, 5, {"token", "done"});

  send(R"({"op":"shutdown"})");
  CHECK(vt.serve_stop(srv, &exit_code) == CRUCIBLE_OK);
  CHECK(exit_code == 0);

  // M5: unknown CLI flag must fail closed with exit code 2.
  {
    std::vector<std::string> bad_lines;
    const char* bad_args[] = {"--streams", "1", "--ctx", "64", "--bogus-flag"};
    crucible_serve_cfg_t bad_cfg{};
    bad_cfg.struct_size = sizeof(bad_cfg);
    bad_cfg.checkpoint = ckpt_str.c_str();
    bad_cfg.args = bad_args;
    bad_cfg.n_args = 5;
    crucible_serve_t* bad_srv = nullptr;
    int32_t bad_exit = 0;
    CHECK(vt.serve_start(&bad_cfg, LineSinkCb, &bad_lines, &bad_srv, &bad_exit) != CRUCIBLE_OK);
    CHECK(bad_srv == nullptr);
    CHECK(bad_exit == 2);
  }

  // H3 + H5: --prefill 0 defaults cleanly, and mixed slot contexts (short_ctx=16, full ctx=24)
  // re-stride full-attention KV without OOB write or logit drift.
  {
    std::vector<std::string> mix_lines;
    const char* mix_args[] = {"--streams", "2", "--ctx", "24", "--short-streams", "1", "--short-ctx", "16",
                              "--prefill", "0", "--cache-mib", "64"};
    crucible_serve_cfg_t mix_cfg{};
    mix_cfg.struct_size = sizeof(mix_cfg);
    mix_cfg.checkpoint = ckpt_str.c_str();
    mix_cfg.args = mix_args;
    mix_cfg.n_args = 12;
    crucible_serve_t* mix_srv = nullptr;
    int32_t mix_exit = -1;
    CHECK(vt.serve_start(&mix_cfg, LineSinkCb, &mix_lines, &mix_srv, &mix_exit) == CRUCIBLE_OK);
    CHECK(mix_srv != nullptr);
    auto send_mix = [&](const std::string& cmd) {
      CHECK(vt.serve_command(mix_srv, cmd.c_str(), cmd.size()) == CRUCIBLE_OK);
    };
    // Request 10 (5 tokens, max_tokens=2 -> need=6 <= 16) lands on short_ctx=16 slot and caches prefix.
    send_mix(R"({"op":"open","request_id":10,"request":{"ids":[1,5,9,13,17],"max_tokens":2,"temperature":0}})");
    send_mix(R"({"op":"prefill","request_id":10})");
    send_mix(R"({"op":"close","request_id":10})");

    // Request 11 (18 tokens extending Request 10, max_tokens=2 -> need=19 > 16) lands on ctx=24 slot,
    // restores 5 cached tokens from max_ctx=16 snapshot into max_ctx=24 state, and prefills past pos=16!
    const size_t before_11 = mix_lines.size();
    send_mix(R"({"op":"open","request_id":11,"request":{"ids":[1,5,9,13,17,21,25,29,33,37,41,45,49,53,57,61,65,69],"max_tokens":2,"temperature":0}})");
    bool hit_5 = false;
    for (size_t i = before_11; i < mix_lines.size(); ++i) {
      if (mix_lines[i].find("\"cached_tokens\":5") != std::string::npos) hit_5 = true;
    }
    CHECK(hit_5);
    const size_t before_p11 = mix_lines.size();
    send_mix(R"({"op":"prefill","request_id":11})");
    std::string tok11;
    for (size_t i = before_p11; i < mix_lines.size(); ++i) {
      if (mix_lines[i].find("\"event\":\"token\"") != std::string::npos) {
        const auto p = mix_lines[i].find("\"id\":");
        if (p != std::string::npos) tok11 = mix_lines[i].substr(p);
      }
    }
    send_mix(R"({"op":"close","request_id":11})");

    // Request 12: same 18-token prompt with cache bypass -> cold prefill token MUST match cached Request 11!
    const size_t before_p12 = mix_lines.size();
    send_mix(R"({"op":"open","request_id":12,"request":{"ids":[1,5,9,13,17,21,25,29,33,37,41,45,49,53,57,61,65,69],"max_tokens":2,"temperature":0,"cache_control":"bypass"}})");
    send_mix(R"({"op":"prefill","request_id":12})");
    std::string tok12;
    for (size_t i = before_p12; i < mix_lines.size(); ++i) {
      if (mix_lines[i].find("\"event\":\"token\"") != std::string::npos) {
        const auto p = mix_lines[i].find("\"id\":");
        if (p != std::string::npos) tok12 = mix_lines[i].substr(p);
      }
    }
    CHECK(!tok11.empty() && tok11 == tok12);
    send_mix(R"({"op":"close","request_id":12})");
    send_mix(R"({"op":"shutdown"})");
    CHECK(vt.serve_stop(mix_srv, &mix_exit) == CRUCIBLE_OK);
    CHECK(mix_exit == 0);
  }

  fs::remove_all(tmp);
  dlclose(handle);

  if (g_failures == 0) {
    std::printf("PASS: test_muse_glimmer_plugin_abi (all checks passed)\n");
    return 0;
  }
  std::fprintf(stderr, "FAIL: %d failures in test_muse_glimmer_plugin_abi\n", g_failures);
  return 1;
}
