// Deterministic parity driver for DeepseekV41CpuModel and libcrucible_deepseekv41_host.so.
// Loads a synthetic DeepSeek-V4.1 checkpoint, runs prefill + autoregressive decode steps, and writes FP32 logits
// (binary little-endian float32) plus greedy token IDs for numerical parity comparison against ds1214/inference/model.py.
#include "../../engine/ffi/crucible_plugin_v1.h"
#include "../../engine/model/deepseekv41/cpu_ref.h"
#include "../../engine/model/deepseekv41/pack_reader.h"
#include "synthetic_ckpt.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace crucible::deepseekv41;

static std::vector<int> ParseCsvInts(const std::string& s) {
  std::vector<int> out;
  if (s.empty()) return out;
  std::stringstream ss(s);
  std::string item;
  while (std::getline(ss, item, ',')) {
    if (!item.empty()) out.push_back(std::stoi(item));
  }
  return out;
}

static int Argmax(const std::vector<float>& v) {
  int best = 0;
  for (size_t i = 1; i < v.size(); ++i) {
    if (v[i] > v[static_cast<size_t>(best)]) best = static_cast<int>(i);
  }
  return best;
}

static void CollectLine(const char* line, size_t len, void* ud) {
  static_cast<std::vector<std::string>*>(ud)->emplace_back(line, len);
}

int main(int argc, char** argv) {
  crucible::deepseekv41::EngramIdentityMapForTest() = true;  // synthetic checkpoints have no tokenizer.json
  std::string ckpt_dir;
  std::string out_logits_path;
  std::string plugin_path;
  std::vector<int> prefill_ids;
  std::vector<int> prefill_chunks;
  std::vector<int> decode_ids;
  bool simulate_quant = true;
  int moe_top_k = 0;
  bool moe_alpha_norm = false;

  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--ckpt" && i + 1 < argc) ckpt_dir = argv[++i];
    else if (a == "--prefill" && i + 1 < argc) prefill_ids = ParseCsvInts(argv[++i]);
    else if (a == "--prefill-chunks" && i + 1 < argc) prefill_chunks = ParseCsvInts(argv[++i]);
    else if (a == "--decode" && i + 1 < argc) decode_ids = ParseCsvInts(argv[++i]);
    else if (a == "--out-logits" && i + 1 < argc) out_logits_path = argv[++i];
    else if (a == "--plugin" && i + 1 < argc) plugin_path = argv[++i];
    else if (a == "--moe-top-k" && i + 1 < argc) moe_top_k = std::stoi(argv[++i]);
    else if (a == "--moe-alpha-norm") moe_alpha_norm = true;
    else if (a == "--no-act-quant") simulate_quant = false;
    else {
      std::fprintf(stderr, "unknown argument: %s\n", a.c_str());
      return 2;
    }
  }
  if (ckpt_dir.empty() || prefill_ids.empty()) {
    std::fprintf(stderr, "usage: %s --ckpt DIR --prefill 1,2,3 [--decode 4,5] [--out-logits FILE] [--plugin SO]\n",
                 argv[0]);
    return 2;
  }

  try {
    DeepseekV41HostWeights w = LoadDeepseekV41HostCheckpoint(ckpt_dir);
    DeepseekV41CpuModel model(std::move(w), 256, simulate_quant);
    DeepseekV41CpuState st = model.CreateState();

    std::vector<float> all_logits;
    std::vector<int> emitted_ids;

    // 1. Prefill step (single pass or multi-chunk continuation).
    const Dsv41MoeRoute route{moe_top_k, moe_alpha_norm};
    std::vector<float> pf_logits;
    if (prefill_chunks.empty()) {
      pf_logits = model.Forward(prefill_ids, st, /*full_logits=*/false, nullptr, nullptr, nullptr, route);
    } else {
      size_t off = 0;
      for (int clen : prefill_chunks) {
        if (clen <= 0 || off + static_cast<size_t>(clen) > prefill_ids.size()) {
          throw std::invalid_argument("invalid --prefill-chunks split");
        }
        std::vector<int> slice(prefill_ids.begin() + static_cast<ptrdiff_t>(off),
                               prefill_ids.begin() + static_cast<ptrdiff_t>(off + static_cast<size_t>(clen)));
        pf_logits = model.Forward(slice, st, /*full_logits=*/false, nullptr, nullptr, nullptr, route);
        off += static_cast<size_t>(clen);
      }
      if (off != prefill_ids.size()) throw std::invalid_argument("--prefill-chunks sum != --prefill length");
    }
    all_logits.insert(all_logits.end(), pf_logits.begin(), pf_logits.end());
    int next_tok = Argmax(pf_logits);
    emitted_ids.push_back(next_tok);

    // 2. Decode steps (either forced teacher tokens from --decode or autoregressive greedy tokens).
    for (size_t i = 0; i < decode_ids.size(); ++i) {
      const int tok = (decode_ids[i] >= 0) ? decode_ids[i] : next_tok;
      std::vector<float> dec_logits = model.Forward({tok}, st, /*full_logits=*/false, nullptr, nullptr, nullptr, route);
      all_logits.insert(all_logits.end(), dec_logits.begin(), dec_logits.end());
      next_tok = Argmax(dec_logits);
      emitted_ids.push_back(next_tok);
    }

    if (!out_logits_path.empty()) {
      std::ofstream out(out_logits_path, std::ios::binary);
      out.write(reinterpret_cast<const char*>(all_logits.data()),
                static_cast<std::streamsize>(all_logits.size() * sizeof(float)));
    }

    // 3. Optional end-to-end dlopen plugin check (greedy autoregressive tokens match model.Forward!).
    if (!plugin_path.empty()) {
      void* handle = dlopen(plugin_path.c_str(), RTLD_NOW | RTLD_LOCAL);
      if (!handle) throw std::runtime_error(std::string("dlopen failed: ") + dlerror());
      auto entry = reinterpret_cast<crucible_plugin_v1_fn>(dlsym(handle, CRUCIBLE_PLUGIN_ENTRY_SYMBOL));
      if (!entry) throw std::runtime_error("missing crucible_plugin_v1 symbol");
      crucible_plugin_v1_t vt{};
      vt.struct_size = sizeof(vt);
      if (entry(&vt) != CRUCIBLE_OK) throw std::runtime_error("crucible_plugin_v1 failed");

      std::vector<std::string> lines;
      const char* sargs[] = {"--ctx", "256", "--streams", "1"};
      crucible_serve_cfg_t scfg{};
      scfg.struct_size = sizeof(scfg);
      scfg.checkpoint = ckpt_dir.c_str();
      scfg.args = sargs;
      scfg.n_args = 4;
      crucible_serve_t* srv = nullptr;
      int32_t rc = -1;
      if (vt.serve_start(&scfg, &CollectLine, &lines, &srv, &rc) != CRUCIBLE_OK) {
        throw std::runtime_error("plugin serve_start failed");
      }
      const std::string map_cmd = test_util::IdentityEngramMapCommand(model.Config());
      if (vt.serve_command(srv, map_cmd.c_str(), map_cmd.size()) != CRUCIBLE_OK) {
        throw std::runtime_error("plugin set_engram_token_map failed");
      }
      std::ostringstream ids_json;
      ids_json << "[";
      for (size_t i = 0; i < prefill_ids.size(); ++i) {
        if (i) ids_json << ",";
        ids_json << prefill_ids[i];
      }
      ids_json << "]";
      const int total_gen = 1 + static_cast<int>(decode_ids.size());
      const std::string open_cmd = "{\"op\":\"open\",\"request_id\":1,\"request\":{\"ids\":" + ids_json.str() +
                                   ",\"max_tokens\":" + std::to_string(total_gen) +
                                   ",\"temperature\":0.0,\"default_stop\":false}}";
      if (vt.serve_command(srv, open_cmd.c_str(), open_cmd.size()) != CRUCIBLE_OK) {
        throw std::runtime_error("plugin open failed");
      }
      const std::string pf_cmd = R"({"op":"prefill","request_id":1})";
      if (vt.serve_command(srv, pf_cmd.c_str(), pf_cmd.size()) != CRUCIBLE_OK) {
        throw std::runtime_error("plugin prefill failed");
      }
      const std::string st_cmd = R"({"op":"step","request_ids":[1]})";
      for (int s = 1; s < total_gen; ++s) {
        if (vt.serve_command(srv, st_cmd.c_str(), st_cmd.size()) != CRUCIBLE_OK) {
          throw std::runtime_error("plugin step failed");
        }
      }
      const std::string sh_cmd = R"({"op":"shutdown"})";
      (void)vt.serve_command(srv, sh_cmd.c_str(), sh_cmd.size());
      (void)vt.serve_stop(srv, &rc);
      dlclose(handle);

      std::vector<int> plugin_toks;
      for (const std::string& l : lines) {
        if (l.find("\"event\":\"token\"") != std::string::npos) {
          const size_t pos = l.find("\"id\":");
          if (pos != std::string::npos) plugin_toks.push_back(std::stoi(l.substr(pos + 5)));
        }
      }
      std::printf("PLUGIN_TOKENS:");
      for (size_t i = 0; i < plugin_toks.size(); ++i) {
        std::printf("%s%d", i ? "," : " ", plugin_toks[i]);
      }
      std::printf("\n");
    }

    std::printf("TOKENS:");
    for (size_t i = 0; i < emitted_ids.size(); ++i) {
      std::printf("%s%d", i ? "," : " ", emitted_ids[i]);
    }
    std::printf("\n");
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "deepseekv41_parity_driver error: %s\n", e.what());
    return 1;
  }
}
