// SPDX-License-Identifier: Apache-2.0
// Pure-host dlopen ABI and batch-v1 serve test for libcrucible_muse_glimmer_host.so (crucible_plugin_v1).
#include "../../engine/ffi/crucible_plugin_v1.h"
#include "../../engine/ffi/muse_glimmer_backend.h"
#include "../../engine/model/muse_glimmer/cpu_forward.h"
#include "../../engine/model/muse_glimmer/geometry.h"

#include "vision_serve_fixture.h"

#include <random>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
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

static void WriteTinyMuseCheckpoint(const fs::path& dir, bool vision = false) {
  fs::create_directories(dir);
  const auto& g = kMuseGlimmerTiny;
  {
    std::ofstream cfg(dir / "config.json");
    cfg << "{" << (vision ? vision_fixture::kConfigFields : "") << R"(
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
  if (vision) {
    uint32_t seed = 602;
    vision_fixture::AddWeights([&](const std::string& name, std::vector<int64_t> shape, bool gain) {
      t[name] = gain ? MakeConstBf16(shape, 1.0f) : MakeBf16(shape, ++seed, 0.02f);
    }, [&](const std::string& name, int in, int out) {
      t[name + ".weight"] = MakeBf16({out, in}, ++seed, 0.05f);
    });
  } else {
    // An incomplete tower must not affect text-only loading.
    t["model.vision_tower.patch_embedding.weight"] = MakeConstBf16({8, 8}, 0.5f);
  }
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

static bool ExtractJsonInt(const std::string& line, const std::string& key, int& out) {
  const size_t pos = line.find(key);
  if (pos == std::string::npos) return false;
  const char* p = line.c_str() + pos + key.size();
  char* end = nullptr;
  const long v = std::strtol(p, &end, 10);
  if (end == p) return false;
  out = int(v);
  return true;
}

static int FindOpenedCachedTokens(const std::vector<std::string>& lines, size_t from) {
  for (size_t i = from; i < lines.size(); ++i) {
    if (lines[i].find("\"event\":\"opened\"") != std::string::npos) {
      int v = -1;
      if (ExtractJsonInt(lines[i], "\"cached_tokens\":", v)) return v;
    }
  }
  return -1;
}

static std::vector<int> CollectTokens(const std::vector<std::string>& lines, size_t from) {
  std::vector<int> toks;
  for (size_t i = from; i < lines.size(); ++i) {
    if (lines[i].find("\"event\":\"token\"") != std::string::npos) {
      int id = -1;
      if (ExtractJsonInt(lines[i], "\"id\":", id)) toks.push_back(id);
    }
  }
  return toks;
}

static std::string FormatIntArray(const std::vector<int>& ids) {
  std::string out = "[";
  for (size_t i = 0; i < ids.size(); ++i) {
    if (i) out += ",";
    out += std::to_string(ids[i]);
  }
  out += "]";
  return out;
}

static void TestVisionProtocol(const crucible_plugin_v1_t& vt, const fs::path& path) {
  WriteTinyMuseCheckpoint(path, true);
  const auto dir = path.string();
  auto image = WriteImage(dir, 170);
  auto other = WriteImage(dir, 211);
  const char* args[] = {"--streams", "1", "--vision", "1", "--ctx", "64", "--cache-mib", "32", "--prefill", "2"};
  crucible_serve_cfg_t cfg{};
  cfg.struct_size = sizeof(cfg);
  cfg.checkpoint = dir.c_str();
  cfg.args = args;
  cfg.n_args = std::size(args);
  crucible_serve_t* session = nullptr;
  int32_t status = -1;
  std::vector<std::string> lines;
  CHECK(vt.serve_start(&cfg, LineSinkCb, &lines, &session, &status) == CRUCIBLE_OK);
  if (!session) return;
  CHECK(!lines.empty() && lines.front().find(R"("has_vision":true)") != std::string::npos);
  auto send = [&](const std::string& cmd) { CHECK(vt.serve_command(session, cmd.data(), cmd.size()) == CRUCIBLE_OK); };
  auto open = [&](const std::string& desc) {
    lines.clear();
    send(R"({"op":"open","request_id":1,"request":{"ids":[1,248,248,248,248,248,248,9],"max_tokens":1,"images":[)" +
         desc + "]}}");
    return FindOpenedCachedTokens(lines, 0);
  };
  auto reject = [&](const std::string& desc) {
    CHECK(open(desc) < 0);
    CHECK(!lines.empty() && lines.front().find(R"("recoverable":true)") != std::string::npos);
  };
  reject("");
  reject(image + "," + other);
  reject(R"({"offset":1})");
  for (auto [key, bad] : {std::pair{"\"offset\":1", "\"offset\":0"}, {"\"width\":84", "\"width\":82"},
                          {"170.rgb", "211.rgb"}, {"170.rgb", "absent.rgb"}, {"170.rgb", "link.rgb"},
                          {"\"offset\":1", "\"offset\":1.0000000000000001"}, {"\"width\":84", "\"width\":84.000000000000001"},
                          {"\"width\":84", "\"width\":84,\"width\":84"}}) {
    if (std::string(bad) == "link.rgb") fs::create_symlink("170.rgb", path / "link.rgb");
    std::string input = image;
    input.replace(input.find(key), std::strlen(key), bad);
    reject(input);
  }
  auto finish = [&](int cached) {
    for (int i = cached; i < 8; i += 2) send(R"({"op":"prefill","request_id":1})");
    auto tokens = CollectTokens(lines, 0);
    CHECK(tokens.size() == 1);
    return tokens;
  };
  CHECK(open(image) == 0);
  // After staging, a different file at the same path cannot affect the in-flight request.
  fs::rename(path / "170.rgb", path / "saved.rgb");
  const auto cold = finish(0);
  reject(image);
  fs::rename(path / "saved.rgb", path / "170.rgb");
  CHECK(open(other) == 0);
  const auto different = finish(0);
  // PyTorch greedy IDs on the same prompt with two different RGB fixtures.
  CHECK(cold == std::vector<int>{130});
  CHECK(different == std::vector<int>{150});
  CHECK(open(image) == 7);
  CHECK(finish(7) == cold);
  send(R"({"op":"shutdown"})");
  CHECK(vt.serve_stop(session, &status) == CRUCIBLE_OK && status == 0);
}

// Try arbitrary restored cursors and chunk boundaries across two images. Every remaining row must occur once.
static void TestChunkImages() {
  namespace ffi = crucible::ffi::muse_glimmer;
  struct Cursor { int pos; explicit Cursor(int p) : pos(p) {} };
  std::mt19937 rng(726);
  for (int i = 0; i < 256; ++i) {
    const int start = int(rng() % 17);
    ffi::MuseRequest<Cursor> request(1, 1, {}, 250, start);
    request.images.resize(2);
    request.images[0].offset = 1;
    request.images[0].tokens = 6;
    request.images[1].offset = 9;
    request.images[1].tokens = 7;
    int calls = 0;
    std::vector<int> actual, expected;
    for (int j = start; j < 17; ++j) if ((j >= 1 && j < 7) || (j >= 9 && j < 16)) expected.push_back(j);
    while (request.state.pos < 17) {
      const int n = std::min(17 - request.state.pos, 1 + int(rng() % 9));
      auto spans = request.ChunkImages(n, 1, [&](const ffi::MuseImage& image) {
        ++calls;
        std::vector<float> result(image.tokens);
        for (int k = 0; k < image.tokens; ++k) result[k] = float(k + image.offset);
        return result;
      });
      for (auto span : spans) {
        size_t first = request.state.pos + span.offset;
        for (float f : span.rows) {
          CHECK(size_t(f) == first++);
          actual.push_back(int(f));
        }
      }
      request.state.pos += n;
      request.ReleaseConsumedImages();
    }
    CHECK(actual == expected);
    CHECK(calls == int(start < 7) + int(start < 16));
    CHECK(request.images.empty());
  }
}

int main(int argc, char** argv) {
  using crucible::ffi::muse_glimmer::FitsHostReserve;
  CHECK(FitsHostReserve(4096, 3072, 1024));
  CHECK(!FitsHostReserve(4095, 3072, 1024));
  CHECK(!FitsHostReserve(0, UINT64_MAX, 1));
  CHECK(!FitsHostReserve(1023, 0, 1024));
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
  CHECK(lines.at(0).find(R"("kv_pool":true)") != std::string::npos);
  CHECK(lines.at(0).find(R"("kv_pool_release":true)") != std::string::npos);
  send(R"({"op":"kv_pool_status"})");
  send(R"({"op":"kv_pool_release","target_segments":0})");
  for (const char* op : {"kv_pool", "kv_pool_release"}) {
    const auto event = std::string(R"("event":")") + op + "\"";
    CHECK(std::any_of(lines.begin(), lines.end(), [&](const auto& line) {
      return line.find(event) != std::string::npos && line.find(R"("supported":true)") != std::string::npos;
    }));
  }
  auto expect_prefill = [&](int id, size_t cursor, std::initializer_list<std::string> events = {}) {
    const size_t before = lines.size();
    send(R"({"op":"prefill","request_id":)" + std::to_string(id) + "}");
    CHECK(lines.size() == before + events.size() + 1);
    size_t i = before;
    for (const auto& event : events) CHECK(lines.at(i++).starts_with(R"({"event":")" + event + R"(",)"));
    CHECK(lines.back().starts_with(R"({"event":"batch_end","op":"prefill","cursor":)" +
                                   std::to_string(cursor) + ","));
  };

  // Both requests open cold. The second can reuse the first prompt before its first pass.
  send(R"({"op":"open","request_id":91,"request":{"ids":[4,6,8,10],"max_tokens":1,"temperature":0}})");
  send(R"({"op":"open","request_id":92,"request":{"ids":[4,6,8,10,12],"max_tokens":1,"temperature":0}})");
  expect_prefill(91, 2);
  expect_prefill(91, 4, {"token", "done"});
  expect_prefill(92, 5, {"token", "done"});
  CHECK(lines.back().find(R"("restored":4)") != std::string::npos);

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

  // C2 Regression: Post-decode turn-end KV cache capture & restore across AR, spec_step/verify_step,
  // stop-token termination, mid-decode close, multi-turn SWA wrap-around, bypass, and tenant isolation.
  {
    std::vector<std::string> kv_lines;
    const char* kv_args[] = {"--streams", "2", "--ctx", "64", "--cache-mib", "64", "--prefill", "4"};
    crucible_serve_cfg_t kv_cfg{};
    kv_cfg.struct_size = sizeof(kv_cfg);
    kv_cfg.checkpoint = ckpt_str.c_str();
    kv_cfg.args = kv_args;
    kv_cfg.n_args = std::size(kv_args);
    crucible_serve_t* kv_srv = nullptr;
    int32_t kv_exit = -1;
    CHECK(vt.serve_start(&kv_cfg, LineSinkCb, &kv_lines, &kv_srv, &kv_exit) == CRUCIBLE_OK);
    CHECK(kv_srv != nullptr);

    auto send_kv = [&](const std::string& cmd) {
      CHECK(vt.serve_command(kv_srv, cmd.c_str(), cmd.size()) == CRUCIBLE_OK);
    };
    auto prefill_all = [&](int id, size_t prompt_len) {
      for (int iter = 0; iter < 32; ++iter) {
        const size_t before = kv_lines.size();
        send_kv(R"({"op":"prefill","request_id":)" + std::to_string(id) + "}");
        int cursor = -1;
        for (size_t i = before; i < kv_lines.size(); ++i) {
          if (kv_lines[i].find("\"event\":\"batch_end\"") != std::string::npos) {
            ExtractJsonInt(kv_lines[i], "\"cursor\":", cursor);
          }
        }
        if (cursor >= int(prompt_len)) return;
      }
      CHECK(false);
    };

    // Scenario A: Turn 1 AR decode (prompt len 5, max_tokens 4 -> 3 reply tokens have valid KV; 4th is unsent).
    const std::vector<int> p1 = {1, 5, 9, 13, 17};
    const size_t t1_start = kv_lines.size();
    send_kv(R"({"op":"open","request_id":101,"request":{"ids":)" + FormatIntArray(p1) +
            R"(,"max_tokens":4,"temperature":0,"stop_ids":[]}})");
    CHECK(FindOpenedCachedTokens(kv_lines, t1_start) == 0);
    prefill_all(101, p1.size());
    send_kv(R"({"op":"step","request_ids":[101]})");
    send_kv(R"({"op":"step","request_ids":[101]})");
    send_kv(R"({"op":"step","request_ids":[101]})");
    const auto r1_toks = CollectTokens(kv_lines, t1_start);
    CHECK(r1_toks.size() == 4);

    // Turn 2: P1 + R1 + U2 (len 11). Must hit cached_tokens == 8 (5 prompt + 3 KV-valid reply tokens, NOT 9!).
    std::vector<int> p2 = p1;
    p2.insert(p2.end(), r1_toks.begin(), r1_toks.end());
    p2.push_back(41);
    p2.push_back(43);
    const size_t t2_start = kv_lines.size();
    send_kv(R"({"op":"open","request_id":102,"request":{"ids":)" + FormatIntArray(p2) +
            R"(,"max_tokens":3,"temperature":0,"stop_ids":[]}})");
    CHECK(FindOpenedCachedTokens(kv_lines, t2_start) == 8);
    prefill_all(102, p2.size());
    send_kv(R"({"op":"step","request_ids":[102]})");
    send_kv(R"({"op":"step","request_ids":[102]})");
    const auto t2_cached_toks = CollectTokens(kv_lines, t2_start);
    CHECK(t2_cached_toks.size() == 3);

    // Turn 2 cold control (bypass): must produce identical tokens.
    const size_t t2c_start = kv_lines.size();
    send_kv(R"({"op":"open","request_id":103,"request":{"ids":)" + FormatIntArray(p2) +
            R"(,"max_tokens":3,"temperature":0,"stop_ids":[],"cache_control":"bypass"}})");
    CHECK(FindOpenedCachedTokens(kv_lines, t2c_start) == 0);
    prefill_all(103, p2.size());
    send_kv(R"({"op":"step","request_ids":[103]})");
    send_kv(R"({"op":"step","request_ids":[103]})");
    const auto t2_cold_toks = CollectTokens(kv_lines, t2c_start);
    CHECK(t2_cached_toks == t2_cold_toks);

    // Turn 3 multi-turn chain across SWA wrap-around (len(P2) + 2 = 13 > sliding_window=8):
    // must restore 13 tokens and match cold bypass identically!
    std::vector<int> p3 = p2;
    p3.insert(p3.end(), t2_cached_toks.begin(), t2_cached_toks.end());
    p3.push_back(51);
    p3.push_back(53);
    const size_t t3_start = kv_lines.size();
    send_kv(R"({"op":"open","request_id":104,"request":{"ids":)" + FormatIntArray(p3) +
            R"(,"max_tokens":2,"temperature":0,"stop_ids":[]}})");
    CHECK(FindOpenedCachedTokens(kv_lines, t3_start) == 13);
    prefill_all(104, p3.size());
    send_kv(R"({"op":"step","request_ids":[104]})");
    const auto t3_cached_toks = CollectTokens(kv_lines, t3_start);
    CHECK(t3_cached_toks.size() == 2);

    const size_t t3c_start = kv_lines.size();
    send_kv(R"({"op":"open","request_id":105,"request":{"ids":)" + FormatIntArray(p3) +
            R"(,"max_tokens":2,"temperature":0,"stop_ids":[],"cache_control":"bypass"}})");
    CHECK(FindOpenedCachedTokens(kv_lines, t3c_start) == 0);
    prefill_all(105, p3.size());
    send_kv(R"({"op":"step","request_ids":[105]})");
    const auto t3_cold_toks = CollectTokens(kv_lines, t3c_start);
    CHECK(t3_cached_toks == t3_cold_toks);

    // Scenario B: Turn 1 speculative decode (spec_step + verify_step) -> Turn 2 restores reply tokens!
    const std::vector<int> sp1 = {3, 7, 11, 15, 19};
    const size_t st1_start = kv_lines.size();
    send_kv(R"({"op":"open","request_id":201,"request":{"ids":)" + FormatIntArray(sp1) +
            R"(,"max_tokens":4,"spec":3,"temperature":0,"stop_ids":[]}})");
    prefill_all(201, sp1.size());
    send_kv(R"({"op":"spec_step","request_id":201})");
    send_kv(R"({"op":"verify_step","request_ids":[201]})");
    send_kv(R"({"op":"spec_step","request_id":201})");
    const auto sr1_toks = CollectTokens(kv_lines, st1_start);
    CHECK(sr1_toks.size() == 4);

    std::vector<int> sp2 = sp1;
    sp2.insert(sp2.end(), sr1_toks.begin(), sr1_toks.end());
    sp2.push_back(61);
    sp2.push_back(63);
    const size_t st2_start = kv_lines.size();
    send_kv(R"({"op":"open","request_id":202,"request":{"ids":)" + FormatIntArray(sp2) +
            R"(,"max_tokens":2,"spec":3,"temperature":0,"stop_ids":[]}})");
    CHECK(FindOpenedCachedTokens(kv_lines, st2_start) == 8);
    prefill_all(202, sp2.size());
    send_kv(R"({"op":"spec_step","request_id":202})");
    const auto st2_cached = CollectTokens(kv_lines, st2_start);

    const size_t st2c_start = kv_lines.size();
    send_kv(R"({"op":"open","request_id":203,"request":{"ids":)" + FormatIntArray(sp2) +
            R"(,"max_tokens":2,"spec":3,"temperature":0,"stop_ids":[],"cache_control":"bypass"}})");
    prefill_all(203, sp2.size());
    send_kv(R"({"op":"spec_step","request_id":203})");
    const auto st2_cold = CollectTokens(kv_lines, st2c_start);
    CHECK(st2_cached.size() == 2 && st2_cached == st2_cold);

    // Scenario C: Stop-token termination (stop token sampled without running forward on it -> NOT cached!).
    const std::vector<int> stp1 = {4, 8, 12, 16, 20};
    const size_t probe_start = kv_lines.size();
    send_kv(R"({"op":"open","request_id":300,"request":{"ids":)" + FormatIntArray(stp1) +
            R"(,"max_tokens":6,"temperature":0,"stop_ids":[],"cache_control":"bypass"}})");
    prefill_all(300, stp1.size());
    for (int s = 0; s < 5; ++s) send_kv(R"({"op":"step","request_ids":[300]})");
    const auto probe_toks = CollectTokens(kv_lines, probe_start);
    CHECK(probe_toks.size() == 6);
    int stop_tok = probe_toks[2];
    size_t stop_count = 3;
    for (size_t idx = 2; idx < probe_toks.size(); ++idx) {
      bool dup = false;
      for (size_t j = 0; j < idx; ++j) if (probe_toks[j] == probe_toks[idx]) dup = true;
      if (!dup) {
        stop_tok = probe_toks[idx];
        stop_count = idx + 1;
        break;
      }
    }

    const size_t stop_start = kv_lines.size();
    send_kv(R"({"op":"open","request_id":301,"request":{"ids":)" + FormatIntArray(stp1) +
            R"(,"max_tokens":10,"temperature":0,"stop_ids":[)" +
            std::to_string(stop_tok) + "]}}");
    prefill_all(301, stp1.size());
    for (size_t s = 1; s < stop_count; ++s) send_kv(R"({"op":"step","request_ids":[301]})");
    bool saw_stop_reason = false;
    for (size_t i = stop_start; i < kv_lines.size(); ++i) {
      if (kv_lines[i].find("\"finish_reason\":\"stop\"") != std::string::npos) saw_stop_reason = true;
    }
    const auto stop_emitted = CollectTokens(kv_lines, stop_start);
    CHECK(saw_stop_reason && stop_emitted.size() == stop_count && stop_emitted.back() == stop_tok);

    std::vector<int> stp2 = stp1;
    stp2.insert(stp2.end(), stop_emitted.begin(), stop_emitted.end());
    stp2.push_back(71);
    const size_t stop2_start = kv_lines.size();
    send_kv(R"({"op":"open","request_id":302,"request":{"ids":)" + FormatIntArray(stp2) +
            R"(,"max_tokens":2,"temperature":0,"stop_ids":[]}})");
    // Must restore stp1.size() + (stop_emitted.size() - 1): unsent stop token NEVER enters KV!
    CHECK(FindOpenedCachedTokens(kv_lines, stop2_start) == int(stp1.size() + stop_emitted.size() - 1));
    prefill_all(302, stp2.size());
    send_kv(R"({"op":"step","request_ids":[302]})");
    const auto stop2_cached = CollectTokens(kv_lines, stop2_start);

    const size_t stop2c_start = kv_lines.size();
    send_kv(R"({"op":"open","request_id":303,"request":{"ids":)" + FormatIntArray(stp2) +
            R"(,"max_tokens":2,"temperature":0,"stop_ids":[],"cache_control":"bypass"}})");
    prefill_all(303, stp2.size());
    send_kv(R"({"op":"step","request_ids":[303]})");
    const auto stop2_cold = CollectTokens(kv_lines, stop2c_start);
    CHECK(stop2_cached.size() == 2 && stop2_cached == stop2_cold);

    // Scenario D: Explicit mid-decode close captures decoded KV-valid tokens.
    const std::vector<int> mp1 = {6, 10, 14, 18, 22};
    const size_t mid_start = kv_lines.size();
    send_kv(R"({"op":"open","request_id":401,"request":{"ids":)" + FormatIntArray(mp1) +
            R"(,"max_tokens":10,"temperature":0,"stop_ids":[]}})");
    prefill_all(401, mp1.size());
    send_kv(R"({"op":"step","request_ids":[401]})");
    send_kv(R"({"op":"step","request_ids":[401]})");
    send_kv(R"({"op":"close","request_id":401})");
    const auto mid_toks = CollectTokens(kv_lines, mid_start);
    CHECK(mid_toks.size() == 3);

    std::vector<int> mp2 = mp1;
    mp2.insert(mp2.end(), mid_toks.begin(), mid_toks.end());
    mp2.push_back(81);
    const size_t mid2_start = kv_lines.size();
    send_kv(R"({"op":"open","request_id":402,"request":{"ids":)" + FormatIntArray(mp2) +
            R"(,"max_tokens":2,"temperature":0,"stop_ids":[]}})");
    CHECK(FindOpenedCachedTokens(kv_lines, mid2_start) == 7);
    prefill_all(402, mp2.size());
    send_kv(R"({"op":"step","request_ids":[402]})");
    const auto mid2_cached = CollectTokens(kv_lines, mid2_start);

    const size_t mid2c_start = kv_lines.size();
    send_kv(R"({"op":"open","request_id":403,"request":{"ids":)" + FormatIntArray(mp2) +
            R"(,"max_tokens":2,"temperature":0,"stop_ids":[],"cache_control":"bypass"}})");
    prefill_all(403, mp2.size());
    send_kv(R"({"op":"step","request_ids":[403]})");
    const auto mid2_cold = CollectTokens(kv_lines, mid2c_start);
    CHECK(mid2_cached.size() == 2 && mid2_cached == mid2_cold);

    // Scenario E: cache_control="bypass" skips turn-end capture completely.
    const std::vector<int> bp1 = {9, 13, 17, 21, 25};
    const size_t byp_start = kv_lines.size();
    send_kv(R"({"op":"open","request_id":501,"request":{"ids":)" + FormatIntArray(bp1) +
            R"(,"max_tokens":3,"temperature":0,"stop_ids":[],"cache_control":"bypass"}})");
    prefill_all(501, bp1.size());
    send_kv(R"({"op":"step","request_ids":[501]})");
    send_kv(R"({"op":"step","request_ids":[501]})");
    const auto byp_toks = CollectTokens(kv_lines, byp_start);
    CHECK(byp_toks.size() == 3);

    std::vector<int> bp2 = bp1;
    bp2.insert(bp2.end(), byp_toks.begin(), byp_toks.end());
    bp2.push_back(91);
    const size_t byp2_start = kv_lines.size();
    send_kv(R"({"op":"open","request_id":502,"request":{"ids":)" + FormatIntArray(bp2) +
            R"(,"max_tokens":1,"temperature":0}})");
    CHECK(FindOpenedCachedTokens(kv_lines, byp2_start) == 0);
    send_kv(R"({"op":"close","request_id":502})");

    // Scenario F: Tenant isolation on turn-end snapshot (different tenant must see cached_tokens == 0).
    const size_t iso_start = kv_lines.size();
    send_kv(R"({"op":"open","request_id":601,"request":{"ids":)" + FormatIntArray(p2) +
            R"(,"max_tokens":1,"temperature":0,"tenant":"bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"}})");
    CHECK(FindOpenedCachedTokens(kv_lines, iso_start) == 0);
    send_kv(R"({"op":"close","request_id":601})");

    // MG-C1 Regression: sampling penalties (presence, frequency, repetition, and penalty_prompt continuations)
    // must initialize RequestPenalties with vocab instead of writing into an unallocated counts_ vector.
    const std::vector<int> pen_prompt = {1, 5, 9, 13, 17, 5, 9};
    const std::vector<std::string> pen_cases = {
        R"("presence_penalty":1.5)",
        R"("frequency_penalty":1.2)",
        R"("repetition_penalty":1.8)",
        R"("presence_penalty":0.8,"frequency_penalty":0.6,"repetition_penalty":1.4,"penalty_prompt":0)",
        R"("presence_penalty":0.8,"frequency_penalty":0.6,"repetition_penalty":1.4,"penalty_prompt":3)",
    };
    int pen_id = 700;
    for (const auto& pen_opts : pen_cases) {
      ++pen_id;
      const size_t p_start = kv_lines.size();
      send_kv(R"({"op":"open","request_id":)" + std::to_string(pen_id) + R"(,"request":{"ids":)" +
              FormatIntArray(pen_prompt) + R"(,"max_tokens":3,"temperature":0,"stop_ids":[],)" + pen_opts +
              R"(,"cache_control":"bypass"}})");
      prefill_all(pen_id, pen_prompt.size());
      send_kv(R"({"op":"step","request_ids":[)" + std::to_string(pen_id) + "]}");
      send_kv(R"({"op":"step","request_ids":[)" + std::to_string(pen_id) + "]}");
      const auto toks = CollectTokens(kv_lines, p_start);
      CHECK(toks.size() == 3);
      for (int t : toks) CHECK(t >= 0 && t < 250);
    }

    send_kv(R"({"op":"shutdown"})");
    CHECK(vt.serve_stop(kv_srv, &kv_exit) == CRUCIBLE_OK);
    CHECK(kv_exit == 0);
  }

  TestChunkImages();
  TestVisionProtocol(vt, tmp / "images");
  fs::remove_all(tmp);
  dlclose(handle);

  if (g_failures == 0) {
    std::printf("PASS: test_muse_glimmer_plugin_abi (all checks passed)\n");
    return 0;
  }
  std::fprintf(stderr, "FAIL: %d failures in test_muse_glimmer_plugin_abi\n", g_failures);
  return 1;
}
