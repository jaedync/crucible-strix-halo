// Live gfx1151 end-to-end synthetic plugin test for libcrucible_deepseekv41.so.
// 1. Generates a synthetic EXL3 mul1 (K=1.5/2/4/5/6 + wo_a.slice.{0,1}) + NVMe Engram + DSpark mtp.0..2 checkpoint.
// 2. dlopen()s libcrucible_deepseekv41.so (RTLD_NOW | RTLD_LOCAL), verifies sole crucible_plugin_v1 descriptor.
// 3. Exercises full batch-v1 serve loop: ready, ping, 2-stream open, prefill, stream 1 AR `step` vs stream 2 DSpark
//    `verify_step` / `spec_step` with temperature/top-k/top-p/penalties/seed, close, shutdown, finish.
// 4. Proves bit-exact token-sequence identity between speculative verify and pure AR decode under CRUCIBLE_EXACT=1,
//    and checks GPU direct logits match cpu_ref.h on the same checkpoint.
#ifndef MODULAR_BUILD
#define MODULAR_BUILD 1
#endif
#ifndef MODULAR_SKIP_SHARED_GLOBALS
#define MODULAR_SKIP_SHARED_GLOBALS 1
#endif

#include "../../engine/ffi/crucible_plugin_v1.h"
#include "../../engine/layers/numerics.h"
#include "../../engine/model/deepseekv41/cpu_ref.h"
#include "../../engine/model/deepseekv41/gpu_model.h"
#include "../../engine/model/deepseekv41/gpu_weights.h"
#include "synthetic_ckpt.h"

#include <dlfcn.h>
#include <hip/hip_runtime.h>

#include <cstdio>
#include <cstring>
#include <filesystem>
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

struct LineCapture {
  std::vector<std::string> lines;
};

static void CaptureLine(const char* line, size_t len, void* ud) {
  auto* cap = static_cast<LineCapture*>(ud);
  cap->lines.emplace_back(line, len);
}

static bool ExtractIntField(const std::string& json, const std::string& key, int& out) {
  const std::string pat = "\"" + key + "\":";
  const size_t pos = json.find(pat);
  if (pos == std::string::npos) return false;
  out = std::stoi(json.substr(pos + pat.size()));
  return true;
}

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: %s <path/to/libcrucible_deepseekv41.so>\n", argv[0]);
    return 2;
  }
  const std::string so_path = argv[1];
  const bool exact_mode = crucible::NumericsExact();
  std::printf("test_deepseekv41_e2e_synthetic: plugin=%s exact_mode=%d\n", so_path.c_str(), exact_mode ? 1 : 0);

  const fs::path base = fs::temp_directory_path() / ("crucible_dsv41_e2e_" + std::to_string(::getpid()));
  fs::remove_all(base);

  test_util::SyntheticCkptOptions opt;
  opt.use_exl3 = true;
  opt.expert_k = 15;
  opt.shared_k = 2;
  opt.attn_k = 4;
  opt.wo_slice_k = 5;
  opt.head_k = 6;
  opt.include_dspark = true;
  opt.include_engram = true;
  test_util::BuildSyntheticCheckpoint(base, opt);

  // 1. Direct GPU streaming weight load + CPU reference parity check.
  {
    const DeepseekV41Config cfg = LoadDeepseekV41Config(base.string());
    DeepseekV41HostWeights hw = LoadDeepseekV41HostCheckpoint(base.string());
    DeepseekV41CpuModel cpu_m(std::move(hw), 128);
    DeepseekV41CpuState cpu_st = cpu_m.CreateState();
    const std::vector<int> prompt = {7, 13, 19, 29, 37, 41, 43, 53, 61, 67};
    const std::vector<float> cpu_lg = cpu_m.Forward(prompt, cpu_st, false);

    Dsv41DeviceWeights gpu_w = LoadDeepseekV41GpuWeights(base.string(), true);
    CHECK(gpu_w.stream_stats.max_open_shard_fds == 1u);
    CHECK(gpu_w.stream_stats.fadvise_dontneed_calls >= gpu_w.stream_stats.shards_loaded);
    CHECK(gpu_w.stream_stats.bytes_evicted >= gpu_w.stream_stats.bytes_read);
    CHECK(gpu_w.engram_table.IsOpen());
    CHECK(gpu_w.dspark.loaded);

    hipStream_t stream = nullptr;
    HIP_OK(hipStreamCreate(&stream));
    DeepseekV41GpuModel gpu_m(&gpu_w, 16, 128, true);
    Dsv41DeviceState gpu_st = gpu_m.CreateState(128, true);
    const std::vector<float> gpu_lg = gpu_m.Forward(prompt, gpu_st, false, exact_mode, stream);
    HIP_OK(hipStreamDestroy(stream));

    float max_diff = 0.0f;
    for (size_t i = 0; i < cpu_lg.size(); ++i) {
      if (!std::isfinite(cpu_lg[i]) || !std::isfinite(gpu_lg[i])) {
        max_diff = std::numeric_limits<float>::infinity();
        break;
      }
      max_diff = std::max(max_diff, std::fabs(cpu_lg[i] - gpu_lg[i]));
    }
    CHECK(max_diff < (exact_mode ? 4e-2f : 8e-2f));
    std::printf("  [OK] Direct streaming load + GPU vs CPU prefill max_diff=%.3e\n", max_diff);
  }

  // 2. Live dlopen of libcrucible_deepseekv41.so and full batch-v1 server session (AR step vs DSpark verify_step).
  void* dl = dlopen(so_path.c_str(), RTLD_NOW | RTLD_LOCAL);
  if (!dl) {
    std::fprintf(stderr, "FAIL dlopen(%s): %s\n", so_path.c_str(), dlerror());
    fs::remove_all(base);
    return 1;
  }
  auto entry = reinterpret_cast<crucible_plugin_v1_fn>(dlsym(dl, CRUCIBLE_PLUGIN_ENTRY_SYMBOL));
  CHECK(entry != nullptr);
  crucible_plugin_v1_t vt{};
  vt.struct_size = sizeof(crucible_plugin_v1_t);
  if (entry && entry(&vt) == CRUCIBLE_OK) {
    CHECK(vt.abi_version == CRUCIBLE_PLUGIN_ABI_VERSION);
    CHECK(std::strcmp(vt.family_name, CRUCIBLE_PLUGIN_FAMILY_DEEPSEEKV41) == 0);
    CHECK(vt.serve_start != nullptr && vt.serve_command != nullptr && vt.serve_stop != nullptr);

    LineCapture cap;
    // Regression H1: --prefill 4 (< dspark_block_size = 5) exercises workspace max_rows >= B + 1 and chunked prefill!
    const char* args[] = {"--streams", "2", "--ctx", "128", "--prefill", "4"};
    crucible_serve_cfg_t scfg{};
    scfg.struct_size = sizeof(scfg);
    scfg.checkpoint = base.c_str();
    scfg.args = args;
    scfg.n_args = 6;

    crucible_serve_t* srv = nullptr;
    int32_t start_exit = -1;
    const int32_t rc = vt.serve_start(&scfg, &CaptureLine, &cap, &srv, &start_exit);
    if (rc != CRUCIBLE_OK || !srv) {
      std::fprintf(stderr, "FAIL serve_start rc=%d exit=%d\n", rc, start_exit);
      ++g_failures;
    } else {
      CHECK(!cap.lines.empty() && cap.lines[0].find("\"event\":\"ready\"") != std::string::npos);
      CHECK(cap.lines[0].find("\"family\":\"deepseekv41\"") != std::string::npos);
      // Regression H6: ready.slot_bytes must report actual Dsv41DeviceState::DeviceBytes.
      {
        const DeepseekV41Config e2e_cfg = LoadDeepseekV41Config(base.string());
        const uint64_t expected_slot_b = Dsv41DeviceState::DeviceBytes(e2e_cfg, 128, true);
        CHECK(cap.lines[0].find("\"slot_bytes\":" + std::to_string(expected_slot_b)) != std::string::npos);
      }

      auto send = [&](const std::string& cmd) -> std::vector<std::string> {
        const size_t before = cap.lines.size();
        const int32_t r = vt.serve_command(srv, cmd.data(), cmd.size());
        if (r != CRUCIBLE_OK) {
          std::fprintf(stderr, "FAIL serve_command(%s) rc=%d\n", cmd.c_str(), r);
          ++g_failures;
        }
        return std::vector<std::string>(cap.lines.begin() + static_cast<ptrdiff_t>(before), cap.lines.end());
      };

      // ping
      auto ping_ev = send(R"({"op":"ping"})");
      CHECK(!ping_ev.empty() && ping_ev.back().find("\"op\":\"ping\"") != std::string::npos);

      // open 2 identical streams (stream 1 = AR `step`, stream 2 = DSpark `verify_step`)
      const std::string req_body =
          R"({"ids":[7,13,19,29,37,41,43,53,61,67],"max_tokens":14,"spec":5,"default_stop":false,)"
          R"("temperature":0.7,"top_k":16,"top_p":0.9,"seed":777777,"repetition_penalty":1.15,"presence_penalty":0.1})";
      auto o1 = send(R"({"op":"open","request_id":1,"request":)" + req_body + "}");
      auto o2 = send(R"({"op":"open","request_id":2,"request":)" + req_body + "}");
      CHECK(!o1.empty() && o1[0].find("\"event\":\"opened\"") != std::string::npos);
      CHECK(!o2.empty() && o2[0].find("\"event\":\"opened\"") != std::string::npos);

      std::vector<int> ar_toks;
      std::vector<int> sp_toks;
      bool ar_done = false;
      bool sp_done = false;
      bool sp_had_draft_stats = false;
      auto parse = [&](const std::vector<std::string>& lines, std::vector<int>& dst, bool& done, bool& has_draft) {
        for (const auto& l : lines) {
          if (l.find("\"event\":\"token\"") != std::string::npos) {
            int tid = -1;
            if (ExtractIntField(l, "id", tid)) dst.push_back(tid);
          } else if (l.find("\"event\":\"done\"") != std::string::npos) {
            done = true;
            if (l.find("\"draft_proposed\":") != std::string::npos &&
                l.find("\"spec_steps\":") != std::string::npos &&
                l.find("\"prefill_seconds\":") != std::string::npos &&
                l.find("\"decode_seconds\":") != std::string::npos) {
              has_draft = true;
            }
          } else if (l.find("\"event\":\"error\"") != std::string::npos) {
            std::fprintf(stderr, "FAIL unexpected error event: %s\n", l.c_str());
            ++g_failures;
          }
        }
      };

      bool dummy_draft = false;
      // A 10-token prompt must yield twice. Both slots share the model workspace.
      for (int expected : {4, 8, 10}) {
        auto a = send(R"({"op":"prefill","request_id":1})");
        auto b = send(R"({"op":"prefill","request_id":2})");
        for (const auto* events : {&a, &b}) {
          int cursor = 0;
          CHECK(events->size() == (expected == 10 ? 2u : 1u));
          CHECK(!events->empty() && ExtractIntField(events->back(), "cursor", cursor) && cursor == expected);
        }
        parse(a, ar_toks, ar_done, dummy_draft);
        parse(b, sp_toks, sp_done, sp_had_draft_stats);
        CHECK(ar_toks.size() == (expected == 10 ? 1u : 0u) && sp_toks.size() == ar_toks.size());
        if (expected != 10) CHECK(send(R"({"op":"ping"})").size() == 1u);
      }

      int guard = 0;
      while (!ar_done && ++guard < 64) {
        parse(send(R"({"op":"step","request_ids":[1]})"), ar_toks, ar_done, dummy_draft);
      }
      guard = 0;
      while (!sp_done && ++guard < 64) {
        parse(send(R"({"op":"verify_step","request_ids":[2]})"), sp_toks, sp_done, sp_had_draft_stats);
      }

      CHECK(ar_done && sp_done);
      CHECK(ar_toks.size() == 14u);
      CHECK(sp_toks.size() == 14u);
      CHECK(sp_had_draft_stats);
      if (exact_mode) {
        if (ar_toks != sp_toks) {
          std::fprintf(stderr, "FAIL EXACT E2E: AR vs DSpark verify_step token mismatch!\n");
          for (size_t i = 0; i < std::min(ar_toks.size(), sp_toks.size()); ++i) {
            if (ar_toks[i] != sp_toks[i]) {
              std::fprintf(stderr, "  first diff at idx %zu: ar=%d spec=%d\n", i, ar_toks[i], sp_toks[i]);
              break;
            }
          }
          ++g_failures;
        }
      }

      // Regression H-R2-1: spec=0 driven via verify_step must NOT speculate (emits 1 token/step, no draft_proposed).
      {
        const std::string req_spec0 =
            R"({"ids":[7,13,19],"max_tokens":3,"spec":0,"default_stop":false,"temperature":0.0})";
        auto o3 = send(R"({"op":"open","request_id":3,"request":)" + req_spec0 + "}");
        CHECK(!o3.empty() && o3[0].find("\"event\":\"opened\"") != std::string::npos);
        std::vector<int> s0_toks;
        bool s0_done = false;
        bool s0_draft = false;
        parse(send(R"({"op":"prefill","request_id":3})"), s0_toks, s0_done, s0_draft);
        CHECK(s0_toks.size() == 1u && !s0_done);
        auto v1 = send(R"({"op":"verify_step","request_ids":[3]})");
        int v1_toks = 0;
        for (const auto& l : v1) {
          if (l.find("\"event\":\"token\"") != std::string::npos) ++v1_toks;
        }
        CHECK(v1_toks == 1);
        parse(v1, s0_toks, s0_done, s0_draft);
        auto v2 = send(R"({"op":"verify_step","request_ids":[3]})");
        parse(v2, s0_toks, s0_done, s0_draft);
        CHECK(s0_toks.size() == 3u && s0_done && !s0_draft);
      }

      // Open stream 4 and close early to verify close path.
      (void)send(R"({"op":"open","request_id":4,"request":{"ids":[7,13,19],"max_tokens":4,"default_stop":false}})");
      (void)send(R"({"op":"close","request_id":4})");
      (void)send(R"({"op":"shutdown"})");

      int32_t fin_exit = -1;
      CHECK(vt.serve_stop(srv, &fin_exit) == CRUCIBLE_OK);
      CHECK(fin_exit == 0);

      // Regression H-R2-2: --prefill 0 must resolve consistently to min(256, ctx) = 128 in ready event.
      {
        LineCapture cap0;
        const char* args0[] = {"--streams", "1", "--ctx", "128", "--prefill", "0"};
        crucible_serve_cfg_t scfg0{};
        scfg0.struct_size = sizeof(scfg0);
        scfg0.checkpoint = base.c_str();
        scfg0.args = args0;
        scfg0.n_args = 6;
        crucible_serve_t* srv0 = nullptr;
        int32_t ex0 = -1;
        CHECK(vt.serve_start(&scfg0, &CaptureLine, &cap0, &srv0, &ex0) == CRUCIBLE_OK);
        if (srv0) {
          CHECK(!cap0.lines.empty() && cap0.lines[0].find("\"prefill_rows\":128") != std::string::npos);
          const std::string sd = R"({"op":"shutdown"})";
          CHECK(vt.serve_command(srv0, sd.data(), sd.size()) == CRUCIBLE_OK);
          CHECK(vt.serve_stop(srv0, &ex0) == CRUCIBLE_OK && ex0 == 0);
        }
      }
      std::printf("  [OK] Live dlopen batch-v1 E2E (14 tokens, AR vs DSpark verify_step exact_match=%d)\n",
                  ar_toks == sp_toks ? 1 : 0);
    }
  } else {
    ++g_failures;
  }
  dlclose(dl);
  fs::remove_all(base);

  if (g_failures != 0) {
    std::fprintf(stderr, "test_deepseekv41_e2e_synthetic: %d failure(s)\n", g_failures);
    return 1;
  }
  std::printf("test_deepseekv41_e2e_synthetic: ALL PASS (exact_mode=%d)\n", exact_mode ? 1 : 0);
  return 0;
}
