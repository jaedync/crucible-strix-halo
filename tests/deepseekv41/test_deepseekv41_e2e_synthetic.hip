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
#include "../../engine/model/deepseekv41/gpu_state.h"
#include "../../engine/model/deepseekv41/gpu_weights.h"
#include "../../engine/model/deepseekv41/prefix_snapshot.h"
#include "../../engine/model/deepseekv41/vision_gpu.h"
#include "synthetic_ckpt.h"

#include <dlfcn.h>
#include <hip/hip_runtime.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

namespace crucible::deepseekv41 {
class DeepseekV41GpuModel;
DeepseekV41GpuModel* CreateDsv41GpuModelTu(const Dsv41DeviceWeights* weights, int max_batch_rows, int max_seq_len,
                                           bool simulate_act_quant);
void DestroyDsv41GpuModelTu(DeepseekV41GpuModel* model) noexcept;
std::vector<float> RunDsv41ForwardTu(DeepseekV41GpuModel& model, const std::vector<int>& input_ids,
                                     Dsv41DeviceState& st, bool full_logits, bool exact_mode, hipStream_t stream,
                                     const std::vector<uint8_t>* image_mask = nullptr,
                                     bool capture_dspark_taps = false, Dsv41VerifyRollback* rb = nullptr,
                                     bool compute_logits = true,
                                     crucible::HeadScreenHint hint = crucible::HeadScreenHint::kExact,
                                     int prompt_tokens = 0, Dsv41MoeRoute moe_route = {},
                                     Dsv41VisionGpuWorkspace* vision_ws = nullptr,
                                     const std::vector<int>* override_rows = nullptr,
                                     const std::vector<float>* override_embeds = nullptr);
const void* Dsv41KernelTableAnchor() noexcept;
}  // namespace crucible::deepseekv41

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

static double LogRms(const std::vector<float>& ref, const std::vector<float>& got) {
  if (ref.empty() || got.size() != ref.size()) return std::numeric_limits<double>::infinity();
  double sum = 0;
  for (size_t i = 0; i < ref.size(); ++i) {
    const double d = static_cast<double>(got[i]) - ref[i];
    sum += d * d;
  }
  return std::isfinite(sum) ? 0.5 * std::log(sum / static_cast<double>(ref.size()) + 1e-30)
                            : std::numeric_limits<double>::infinity();
}

// Default mode rounds in a different order for each row count, and random weights amplify it: on one checkpoint two
// correct kernels differed by a factor of 4 in the largest logit error. The geometric mean over checkpoints is stable. For
// 14 rows it is 2.1e-2 to 2.4e-2 on these seeds, and 8 random seeds stay below 4.2e-2 in 99.9% of the draws.
static void CheckDefaultAccuracy(test_util::SyntheticCkptOptions opt, const fs::path& dir) {
  constexpr int kCheckpoints = 8;
  constexpr double kLimit = 4e-2;
  const std::vector<int> tokens = {7, 13, 19, 29, 37, 41, 43, 53, 61, 67, 71, 73, 79, 83};
  const std::vector<int> head(tokens.begin(), tokens.begin() + 10), tail(tokens.begin() + 10, tokens.end());
  const uint32_t first_seed = opt.seed;
  double rows10 = 0, rows14 = 0, split = 0;
  hipStream_t stream = nullptr;
  HIP_OK(hipStreamCreate(&stream));
  for (int s = 0; s < kCheckpoints; ++s) {
    fs::remove_all(dir);
    opt.seed = first_seed + static_cast<uint32_t>(s);
    test_util::BuildSyntheticCheckpoint(dir, opt);
    const DeepseekV41Config cfg = LoadDeepseekV41Config(dir.string());
    DeepseekV41CpuModel cpu(LoadDeepseekV41HostCheckpoint(dir.string()), 128);
    auto reference = [&](const std::vector<int>& ids) {
      DeepseekV41CpuState st = cpu.CreateState();
      return cpu.Forward(ids, st, false);
    };
    const auto ref10 = reference(head), ref14 = reference(tokens);
    Dsv41DeviceWeights weights = LoadDeepseekV41GpuWeights(dir.string(), true);
    DeepseekV41GpuModel* model = CreateDsv41GpuModelTu(&weights, 16, 128, true);
    {
      Dsv41DeviceState whole, parts;
      whole.Init(cfg, 128, true, weights.engram_token_map, true);
      parts.Init(cfg, 128, true, weights.engram_token_map, true);
      rows14 += LogRms(ref14, RunDsv41ForwardTu(*model, tokens, whole, false, false, stream));
      rows10 += LogRms(ref10, RunDsv41ForwardTu(*model, head, parts, false, false, stream));
      split += LogRms(ref14, RunDsv41ForwardTu(*model, tail, parts, false, false, stream));
    }
    DestroyDsv41GpuModelTu(model);
  }
  HIP_OK(hipStreamDestroy(stream));
  fs::remove_all(dir);
  rows10 = std::exp(rows10 / kCheckpoints);
  rows14 = std::exp(rows14 / kCheckpoints);
  split = std::exp(split / kCheckpoints);
  std::printf("  GPU vs CPU logit RMS over %d checkpoints: 10 rows %.3e, 14 rows %.3e, 10+4 rows %.3e\n", kCheckpoints,
              rows10, rows14, split);
  CHECK(rows10 < kLimit);
  CHECK(rows14 < kLimit);
  CHECK(split < kLimit);
}

int main(int argc, char** argv) {
  // Set runtime memory defaults before any HIP call spawns ROCr threads so plugin serve_start passes its guard.
  CHECK(setenv("HSA_USERPTR_FOR_PAGED_MEM", "0", 0) == 0);
  CHECK(setenv("HSA_USE_SVM", "0", 0) == 0);
  CHECK(setenv("GPU_PINNED_MIN_XFER_SIZE", "65536", 0) == 0);
  crucible::deepseekv41::EngramIdentityMapForTest() = true;  // synthetic checkpoints have no tokenizer.json
  if (argc < 2) {
    std::fprintf(stderr, "usage: %s <path/to/libcrucible_deepseekv41.so> [--rexl3|--external-engram]\n", argv[0]);
    return 2;
  }
  const std::string so_path = argv[1];
  const bool exact_mode = crucible::NumericsExact();
  std::printf("test_deepseekv41_e2e_synthetic: plugin=%s exact_mode=%d\n", so_path.c_str(), exact_mode ? 1 : 0);

  const fs::path base = fs::temp_directory_path() / ("crucible_dsv41_e2e_" + std::to_string(::getpid()));
  fs::remove_all(base);

  test_util::SyntheticCkptOptions opt;
  opt.use_exl3 = true;
  if (argc == 3 && std::string_view(argv[2]) == "--rexl3") {
    opt.rexl3 = opt.split_engram = true;
    std::puts("  SAGE REXL3: block FP8, unsplit wo_a, mixed EXL3 and DSpark");
  }
  opt.expert_k = 15;
  opt.shared_k = 2;
  opt.attn_k = 4;
  opt.wo_slice_k = 5;
  opt.head_k = 6;
  if (argc == 3 && std::string_view(argv[2]) == "--external-engram") {
    opt.external_engram = true;
    opt.shared_k = opt.attn_k = 5;
    std::puts("  External Engram: local shards, EXL3 K5 dense and wkv, mixed experts");
  }
  opt.include_dspark = true;
  opt.include_engram = true;
  opt.keep_all_drafts = true;
  test_util::BuildSyntheticCheckpoint(base, opt);
  // Write a matching 256-token ByteLevel tokenizer.json so live GPU xgrammar constraint E2E runs cleanly.
  {
    std::string vocab = "{";
    auto esc = [](const std::string& s) {
      std::string out = "\"";
      for (unsigned char c : s) {
        if (c == '"' || c == '\\') { out += '\\'; out += static_cast<char>(c); }
        else out += static_cast<char>(c);
      }
      out += '"';
      return out;
    };
    const std::vector<std::pair<int, std::string>> added = {
        {0, "<\xef\xbd\x9c" "begin\xe2\x96\x81of\xe2\x96\x81sentence\xef\xbd\x9c>"},
        {1, "<\xef\xbd\x9c" "end\xe2\x96\x81of\xe2\x96\x81sentence\xef\xbd\x9c>"},
        {2, "<\xef\xbd\x9c\xe2\x96\x81pad\xe2\x96\x81\xef\xbd\x9c>"},
        {3, "</think>"},
        {4, "\xef\xbd\x9c" "DSML\xef\xbd\x9c"},
    };
    bool first = true;
    auto add_v = [&](int id, const std::string& tok) {
      if (!first) vocab += ",";
      first = false;
      vocab += esc(tok) + ":" + std::to_string(id);
    };
    for (const auto& [id, tok] : added) add_v(id, tok);
    int nid = 5;
    for (int ch = 0x21; ch <= 0x7e; ++ch) add_v(nid++, std::string(1, static_cast<char>(ch)));
    add_v(nid++, "\xc4\xa0");
    add_v(nid++, "\xc4\x8a");
    for (int a = 0; nid < 256; ++a) {
      std::string s;
      s += static_cast<char>('a' + (a / 26));
      s += static_cast<char>('a' + (a % 26));
      add_v(nid++, s);
    }
    vocab += "}";
    std::string added_json = "[";
    for (size_t i = 0; i < added.size(); ++i) {
      if (i > 0) added_json += ",";
      added_json += "{\"id\":" + std::to_string(added[i].first) + ",\"content\":" + esc(added[i].second) +
                    ",\"single_word\":false,\"lstrip\":false,\"rstrip\":false,\"normalized\":false,\"special\":true}";
    }
    added_json += "]";
    std::ofstream tf(base / "tokenizer.json");
    tf << "{\"version\":\"1.0\",\"added_tokens\":" << added_json
       << ",\"model\":{\"type\":\"BPE\",\"vocab\":" << vocab << ",\"merges\":[]}}";
  }

  if (!exact_mode) CheckDefaultAccuracy(opt, fs::path(base.string() + "_accuracy"));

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
    (void)Dsv41KernelTableAnchor();
    (void)Dsv41VisionKernelTableAnchor();
    struct GpuModelGuard {
      DeepseekV41GpuModel* p = nullptr;
      ~GpuModelGuard() { DestroyDsv41GpuModelTu(p); }
    } gpu_m{CreateDsv41GpuModelTu(&gpu_w, 16, 128, true)};
    Dsv41DeviceState gpu_st;
    gpu_st.Init(cfg, 128, true, gpu_w.engram_token_map, true);
    const std::vector<float> gpu_lg = RunDsv41ForwardTu(*gpu_m.p, prompt, gpu_st, false, exact_mode, stream);

    float max_diff = 0.0f;
    for (size_t i = 0; i < cpu_lg.size(); ++i) {
      if (!std::isfinite(cpu_lg[i]) || !std::isfinite(gpu_lg[i])) {
        max_diff = std::numeric_limits<float>::infinity();
        break;
      }
      max_diff = std::max(max_diff, std::fabs(cpu_lg[i] - gpu_lg[i]));
    }
    CHECK(std::isfinite(max_diff));
    if (exact_mode) CHECK(max_diff < 4e-2f);  // CheckDefaultAccuracy covers default mode.
    std::printf("  [OK] Direct streaming load + GPU vs CPU prefill max_diff=%.3e\n", max_diff);

    // 1b. Direct GPU Dsv41PrefixSnapshot capture/restore parity (pos=7 < W=8 and pos=10 > W=8 ring wrap).
    const std::vector<int> long_prompt = {7, 13, 19, 29, 37, 41, 43, 53, 61, 67, 71, 73, 79, 83};
    Dsv41DeviceState cold_st;
    cold_st.Init(cfg, 128, true, gpu_w.engram_token_map, true);
    const std::vector<float> cold_long = RunDsv41ForwardTu(*gpu_m.p, long_prompt, cold_st, false, exact_mode, stream);
    for (int split : {7, 10}) {
      Dsv41DeviceState cap_st;
      cap_st.Init(cfg, 128, true, gpu_w.engram_token_map, true);
      std::vector<int> prefix(long_prompt.begin(), long_prompt.begin() + split);
      std::vector<int> suffix(long_prompt.begin() + split, long_prompt.end());
      (void)RunDsv41ForwardTu(*gpu_m.p, prefix, cap_st, false, exact_mode, stream);
      Dsv41GpuStateView cap_view(cap_st, stream);
      Dsv41PrefixSnapshot snap = Dsv41PrefixSnapshot::Capture(cap_view, true, false, exact_mode);
      CHECK(snap.Bytes() > 0u);
      // Identical chunk boundaries isolate the restore from row-dependent fast arithmetic.
      const auto continued = RunDsv41ForwardTu(*gpu_m.p, suffix, cap_st, false, exact_mode, stream);

      // Restore into a dirty state and verify continuation matches cold GPU prefill bit-for-bit in exact mode.
      Dsv41DeviceState dirty_st;
      dirty_st.Init(cfg, 128, true, gpu_w.engram_token_map, true);
      (void)RunDsv41ForwardTu(*gpu_m.p, {97, 101, 103, 107, 109, 113, 127, 131, 137}, dirty_st, false, exact_mode,
                              stream);
      Dsv41GpuStateView dirty_view(dirty_st, stream);
      snap.Restore(dirty_view);
      const std::vector<float> resumed_lg = RunDsv41ForwardTu(*gpu_m.p, suffix, dirty_st, false, exact_mode, stream);
      CHECK(resumed_lg.size() == cold_long.size());
      CHECK(resumed_lg == continued);
      float snap_diff = 0.0f;
      int bit_mismatches = 0;
      for (size_t i = 0; i < cold_long.size(); ++i) {
        snap_diff = std::max(snap_diff, std::fabs(cold_long[i] - resumed_lg[i]));
        if (std::memcmp(&cold_long[i], &resumed_lg[i], sizeof(float)) != 0) ++bit_mismatches;
      }
      if (exact_mode) {
        CHECK(bit_mismatches == 0);
      }
      std::printf("  [OK] Direct GPU Dsv41PrefixSnapshot split=%d bytes=%zu max_diff=%.3e bit_mismatches=%d\n", split,
                  snap.Bytes(), snap_diff, bit_mismatches);
    }
    HIP_OK(hipStreamDestroy(stream));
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
      if (cap.lines.empty()) {
        std::fprintf(stderr, "FAIL serve_start emitted no ready event\n");
        ++g_failures;
      } else {
        CHECK(cap.lines[0].find("\"event\":\"ready\"") != std::string::npos);
        CHECK(cap.lines[0].find("\"family\":\"deepseekv41\"") != std::string::npos);
        CHECK(cap.lines[0].find("\"output_sampling\":1") != std::string::npos);
        CHECK(cap.lines[0].find("\"tool_sampling\":1") != std::string::npos);
        CHECK(cap.lines[0].find("\"tool_sampling_multi\":1") != std::string::npos);
        CHECK(cap.lines[0].find("\"constraint\":1") != std::string::npos);
        CHECK(cap.lines[0].find("\"think_moe_top_k_max\":8") != std::string::npos);
        // Regression H6: ready.slot_bytes must report actual Dsv41DeviceState::DeviceBytes.
        {
          const DeepseekV41Config e2e_cfg = LoadDeepseekV41Config(base.string());
          const uint64_t expected_slot_b = Dsv41DeviceState::DeviceBytes(e2e_cfg, 128, true);
          CHECK(cap.lines[0].find("\"slot_bytes\":" + std::to_string(expected_slot_b)) != std::string::npos);
        }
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

      const std::string engram_map_cmd = test_util::IdentityEngramMapCommand(LoadDeepseekV41Config(base.string()));
      // Without a token map the open is refused, and the session stays usable.
      const size_t before_refusal = cap.lines.size();
      const std::string early = R"({"op":"open","request_id":9,"request":{"ids":[7,13],"max_tokens":1}})";
      (void)vt.serve_command(srv, early.data(), early.size());
      CHECK(cap.lines.size() > before_refusal &&
            cap.lines[before_refusal].find("no Engram token map") != std::string::npos);
      (void)send(engram_map_cmd);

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
              int proposed = 0;
              has_draft = ExtractIntField(l, "draft_proposed", proposed) && proposed > 0;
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

      // 3. Live GPU prefix-cache E2E: in-slot reuse, host-RAM restore, thinking-strip cache_prefix_tokens,
      //    shared_prefix_tokens branching, DSpark verify_step, and exact parity against cold bypass.
      {
        LineCapture ccap;
        const char* cargs[] = {"--streams", "1", "--ctx", "128", "--prefill", "8",
                               "--conversation-cache-mib", "64", "--host-reserve-mib", "1024",
                               "--session-replay", "1"};
        crucible_serve_cfg_t ccfg{};
        ccfg.struct_size = sizeof(ccfg);
        ccfg.checkpoint = base.c_str();
        ccfg.args = cargs;
        ccfg.n_args = 12;
        crucible_serve_t* csrv = nullptr;
        int32_t cexit = -1;
        CHECK(vt.serve_start(&ccfg, &CaptureLine, &ccap, &csrv, &cexit) == CRUCIBLE_OK && csrv != nullptr);
        if (csrv) {
          auto csend = [&](const std::string& cmd) -> std::vector<std::string> {
            const size_t before = ccap.lines.size();
            CHECK(vt.serve_command(csrv, cmd.data(), cmd.size()) == CRUCIBLE_OK);
            return std::vector<std::string>(ccap.lines.begin() + static_cast<ptrdiff_t>(before), ccap.lines.end());
          };
          (void)csend(engram_map_cmd);
          auto join_ids = [](const std::vector<int>& v) {
            std::string s = "[";
            for (size_t i = 0; i < v.size(); ++i) {
              if (i) s += ",";
              s += std::to_string(v[i]);
            }
            s += "]";
            return s;
          };
          struct TurnRes {
            int opened_cached = -1;
            int done_cached = -1;
            int done_prefill = -1;
            int done_cache_bytes = -1;
            bool cache_hit = false;
            std::vector<int> toks;
          };
          auto run_gpu_turn = [&](int rid, const std::vector<int>& ids, int max_toks, int spec,
                                  const std::string& extra_fields) -> TurnRes {
            TurnRes r;
            std::string req = "{\"ids\":" + join_ids(ids) + ",\"max_tokens\":" + std::to_string(max_toks) +
                              ",\"spec\":" + std::to_string(spec) + ",\"default_stop\":false,\"temperature\":0.0" +
                              extra_fields + "}";
            auto o = csend("{\"op\":\"open\",\"request_id\":" + std::to_string(rid) + ",\"request\":" + req + "}");
            CHECK(!o.empty() && o[0].find("\"event\":\"opened\"") != std::string::npos);
            if (!o.empty()) ExtractIntField(o[0], "cached_tokens", r.opened_cached);
            bool done = false;
            bool prefill_done = false;
            for (int guard = 0; guard < 32 && !prefill_done && !done; ++guard) {
              auto evs = csend("{\"op\":\"prefill\",\"request_id\":" + std::to_string(rid) + "}");
              for (const auto& l : evs) {
                if (l.find("\"event\":\"token\"") != std::string::npos) {
                  int tid = -1;
                  if (ExtractIntField(l, "id", tid)) r.toks.push_back(tid);
                  prefill_done = true;
                } else if (l.find("\"event\":\"done\"") != std::string::npos) {
                  done = true;
                  ExtractIntField(l, "cached_tokens", r.done_cached);
                  ExtractIntField(l, "prefill_tokens", r.done_prefill);
                  ExtractIntField(l, "cache_bytes", r.done_cache_bytes);
                  r.cache_hit = (l.find("\"cache_hit\":true") != std::string::npos);
                } else if (l.find("\"event\":\"error\"") != std::string::npos) {
                  std::fprintf(stderr, "FAIL gpu prefix cache error: %s\n", l.c_str());
                  ++g_failures;
                  done = true;
                }
              }
            }
            const std::string step_op = (spec > 0) ? "verify_step" : "step";
            for (int guard = 0; guard < 32 && !done; ++guard) {
              auto evs = csend("{\"op\":\"" + step_op + "\",\"request_ids\":[" + std::to_string(rid) + "]}");
              for (const auto& l : evs) {
                if (l.find("\"event\":\"token\"") != std::string::npos) {
                  int tid = -1;
                  if (ExtractIntField(l, "id", tid)) r.toks.push_back(tid);
                } else if (l.find("\"event\":\"done\"") != std::string::npos) {
                  done = true;
                  ExtractIntField(l, "cached_tokens", r.done_cached);
                  ExtractIntField(l, "prefill_tokens", r.done_prefill);
                  ExtractIntField(l, "cache_bytes", r.done_cache_bytes);
                  r.cache_hit = (l.find("\"cache_hit\":true") != std::string::npos);
                } else if (l.find("\"event\":\"error\"") != std::string::npos) {
                  std::fprintf(stderr, "FAIL gpu prefix cache step error: %s\n", l.c_str());
                  ++g_failures;
                  done = true;
                }
              }
            }
            CHECK(done);
            return r;
          };

          // Turn 1: cold 18-token prompt (> W=8) with shared_prefix_tokens=10 and cache_prefix_tokens=16.
          const std::vector<int> p1 = {7, 13, 19, 29, 37, 41, 43, 53, 61, 67, 71, 73, 79, 83, 89, 97, 101, 103};
          auto t1 = run_gpu_turn(101, p1, 4, 0, R"(,"shared_prefix_tokens":10,"cache_prefix_tokens":16)");
          CHECK(t1.opened_cached == 0 && !t1.cache_hit && t1.done_prefill == 18 && t1.toks.size() == 4u);

          // Turn 2: continuation hits in-slot state at 21 tokens (18 prompt + 3 forwarded decode tokens).
          std::vector<int> p2 = p1;
          p2.insert(p2.end(), t1.toks.begin(), t1.toks.end());
          p2.push_back(31);
          p2.push_back(37);
          auto t2 = run_gpu_turn(102, p2, 4, 0, "");
          CHECK(t2.opened_cached == 21 && t2.cache_hit && t2.done_cached == 21 && t2.done_prefill == 3);
          auto t2_cold = run_gpu_turn(103, p2, 4, 0, R"(,"cache_control":"bypass")");
          CHECK(t2_cold.opened_cached == 0 && !t2_cold.cache_hit);
          if (exact_mode) CHECK(t2.toks == t2_cold.toks);

          // Turn 3: thinking-strip divergence hits host-RAM cache_prefix_tokens=16 snapshot.
          std::vector<int> p3(p1.begin(), p1.begin() + 16);
          p3.push_back(41);
          p3.push_back(43);
          auto t3 = run_gpu_turn(104, p3, 4, 0, "");
          CHECK(t3.opened_cached == 16 && t3.cache_hit && t3.done_cached == 16 && t3.done_cache_bytes > 0);
          auto t3_cold = run_gpu_turn(105, p3, 4, 0, R"(,"cache_control":"bypass")");
          if (exact_mode) CHECK(t3.toks == t3_cold.toks);

          // Turn 4: branch from shared_prefix_tokens=10 (captured with spec=0) into DSpark verify_step (spec=5).
          // Append 8 new tokens (>= W=8) so DSpark's sliding window refills cleanly across the spec=0 -> spec=5 switch.
          std::vector<int> p4(p1.begin(), p1.begin() + 10);
          for (int tok : {47, 53, 59, 61, 67, 71, 73, 79}) p4.push_back(tok);
          auto t4 = run_gpu_turn(106, p4, 6, 5, "");
          CHECK(t4.opened_cached == 10 && t4.cache_hit && t4.done_cached == 10 && t4.toks.size() == 6u);
          auto t4_cold = run_gpu_turn(107, p4, 6, 5, R"(,"cache_control":"bypass")");
          if (exact_mode) CHECK(t4.toks == t4_cold.toks);

          // Turn 5: return to Turn 2 conversation after slot evictions -> host-RAM restore at 27 tokens (24 prompt + 3 decode)!
          std::vector<int> p5 = p2;
          p5.insert(p5.end(), t2.toks.begin(), t2.toks.end());
          p5.push_back(61);
          p5.push_back(67);
          auto t5 = run_gpu_turn(108, p5, 4, 0, "");
          CHECK(t5.opened_cached == 27 && t5.cache_hit && t5.done_cached == 27 && t5.done_cache_bytes > 0);
          auto t5_cold = run_gpu_turn(109, p5, 4, 0, R"(,"cache_control":"bypass")");
          if (exact_mode) CHECK(t5.toks == t5_cold.toks);

          // Turn 6: GPU thinking-only dynamic MoE routing (think_moe_top_k=4, alpha_norm=true) + multi-token DSML
          // tool_sampling (AR spec=0 vs DSpark spec=5 parity in exact mode).
          {
            const std::string canon_extra =
                R"(,"cache_control":"bypass","in_thinking":1,"think_end_id":3,"think_moe_top_k":4,)"
                R"("think_moe_alpha_norm":true,"output_sampling":{"temperature":0.0},)"
                R"("tool_sampling":{"temperature":0.0},"tool_start_ids":[4,10,11],"tool_end_ids":[4,12,11])";
            auto m_ar = run_gpu_turn(110, p1, 6, 0, canon_extra);
            auto m_sp = run_gpu_turn(111, p1, 6, 5, canon_extra);
            CHECK(m_ar.toks.size() == 6u && m_sp.toks.size() == 6u);
            if (exact_mode) CHECK(m_ar.toks == m_sp.toks);
          }

          // Turn 7: GPU top_logprobs=5 (max_tokens=1, temperature=0.0) emits logprobs array.
          {
            auto o = csend(R"({"op":"open","request_id":112,"request":{"ids":[7,13,19,29],"max_tokens":1,"temperature":0.0,"top_logprobs":5,"cache_control":"bypass"}})");
            CHECK(!o.empty() && o[0].find("\"event\":\"opened\"") != std::string::npos);
            auto evs = csend(R"({"op":"prefill","request_id":112})");
            bool saw_lp = false;
            for (const auto& l : evs) {
              if (l.find("\"event\":\"token\"") != std::string::npos && l.find("\"logprobs\":[[") != std::string::npos) {
                saw_lp = true;
              }
            }
            CHECK(saw_lp);
          }

          // Turn 8: GPU xgrammar json_object constraint (polling past constraint_pending, spec=0 vs spec=5).
          {
            auto run_gpu_xgr = [&](int rid, int spec) -> std::vector<int> {
              const std::string open_cmd =
                  "{\"op\":\"open\",\"request_id\":" + std::to_string(rid) +
                  ",\"request\":{\"ids\":[7,13,19,29],\"max_tokens\":16,\"spec\":" + std::to_string(spec) +
                  ",\"temperature\":0.0,\"cache_control\":\"bypass\",\"constraint\":{\"kind\":\"json_object\"}}}";
              bool opened = false;
              for (int tries = 0; tries < 250 && !opened; ++tries) {
                auto evs = csend(open_cmd);
                if (!evs.empty() && evs[0].find("\"event\":\"opened\"") != std::string::npos) {
                  opened = true;
                } else if (!evs.empty() && evs[0].find("constraint_pending") != std::string::npos) {
                  std::this_thread::sleep_for(std::chrono::milliseconds(20));
                } else {
                  break;
                }
              }
              CHECK(opened);
              std::vector<int> toks;
              bool done = false;
              bool saw_c_counts = false;
              auto ingest = [&](const std::vector<std::string>& evs) {
                for (const auto& l : evs) {
                  if (l.find("\"event\":\"token\"") != std::string::npos) {
                    int tid = -1;
                    if (ExtractIntField(l, "id", tid)) toks.push_back(tid);
                  } else if (l.find("\"event\":\"done\"") != std::string::npos) {
                    done = true;
                    if (l.find("\"constraint\":{") != std::string::npos) saw_c_counts = true;
                  }
                }
              };
              ingest(csend("{\"op\":\"prefill\",\"request_id\":" + std::to_string(rid) + "}"));
              const std::string op = (spec > 0) ? "verify_step" : "step";
              for (int guard = 0; guard < 32 && !done; ++guard) {
                ingest(csend("{\"op\":\"" + op + "\",\"request_ids\":[" + std::to_string(rid) + "]}"));
              }
              CHECK(done && saw_c_counts && !toks.empty());
              return toks;
            };
            const auto x_ar = run_gpu_xgr(113, 0);
            const auto x_sp = run_gpu_xgr(114, 5);
            if (exact_mode) CHECK(x_ar == x_sp);
          }

          (void)csend(R"({"op":"shutdown"})");
          int32_t cfin = -1;
          CHECK(vt.serve_stop(csrv, &cfin) == CRUCIBLE_OK && cfin == 0);
          std::printf("  [OK] Live GPU prefix-cache E2E (in-slot=%d, strip=%d, branch+DSpark=%d, host-restore=%d, exact=%d)\n",
                      t2.done_cached, t3.done_cached, t4.done_cached, t5.done_cached, exact_mode ? 1 : 0);
        }
      }
    }

    // 3. Unified paged KV pool behind the serve switch (--kv-pages-per-segment): the same conversation through a
    //    flat serve and a paged serve (with --state-dir) emits the same tokens and cached_tokens counts.
    {
      struct ServeRun {
        std::string ready;
        std::string pool_status;
        std::map<int, std::vector<int>> tokens;
        std::map<int, int> cached;
      };
      auto run_serve = [&](std::vector<std::string> extra) -> ServeRun {
        ServeRun out;
        std::vector<std::string> argv = {"--streams", "2", "--ctx", "512", "--conversation-cache-mib", "64"};
        argv.insert(argv.end(), extra.begin(), extra.end());
        std::vector<const char*> cargs;
        for (const auto& a : argv) cargs.push_back(a.c_str());
        LineCapture pcap;
        crucible_serve_cfg_t pcfg{};
        pcfg.struct_size = sizeof(pcfg);
        pcfg.checkpoint = base.c_str();
        pcfg.args = cargs.data();
        pcfg.n_args = cargs.size();
        crucible_serve_t* psrv = nullptr;
        int32_t pexit = -1;
        if (vt.serve_start(&pcfg, &CaptureLine, &pcap, &psrv, &pexit) != CRUCIBLE_OK || !psrv) {
          std::fprintf(stderr, "FAIL paged serve_start exit=%d\n", pexit);
          ++g_failures;
          return out;
        }
        out.ready = pcap.lines.empty() ? std::string{} : pcap.lines[0];
        const std::string map_cmd = test_util::IdentityEngramMapCommand(LoadDeepseekV41Config(base.string()));
        CHECK(vt.serve_command(psrv, map_cmd.data(), map_cmd.size()) == CRUCIBLE_OK);
        auto psend = [&](const std::string& cmd) {
          const size_t before = pcap.lines.size();
          CHECK(vt.serve_command(psrv, cmd.data(), cmd.size()) == CRUCIBLE_OK);
          std::vector<std::string> evs(pcap.lines.begin() + static_cast<ptrdiff_t>(before), pcap.lines.end());
          for (const auto& l : evs) {
            int rid = -1;
            if (!ExtractIntField(l, "request_id", rid)) continue;
            int v = -1;
            if (l.find("\"event\":\"token\"") != std::string::npos && ExtractIntField(l, "id", v)) {
              out.tokens[rid].push_back(v);
            } else if (l.find("\"event\":\"done\"") != std::string::npos && ExtractIntField(l, "cached_tokens", v)) {
              out.cached[rid] = v;
            } else if (l.find("\"event\":\"error\"") != std::string::npos) {
              std::fprintf(stderr, "FAIL paged serve error: %s\n", l.c_str());
              ++g_failures;
              out.cached[rid] = -1;
            }
          }
          return evs;
        };
        auto ids_json = [](const std::vector<int>& ids) {
          std::string s = "[";
          for (size_t i = 0; i < ids.size(); ++i) s += (i ? "," : "") + std::to_string(ids[i]);
          return s + "]";
        };
        auto turn = [&](std::vector<std::pair<int, std::vector<int>>> reqs, int max_tokens, int spec) {
          std::string idlist;
          for (const auto& [rid, ids] : reqs) {
            psend("{\"op\":\"open\",\"request_id\":" + std::to_string(rid) + ",\"request\":{\"ids\":" + ids_json(ids) +
                  ",\"max_tokens\":" + std::to_string(max_tokens) + ",\"spec\":" + std::to_string(spec) +
                  ",\"temperature\":0.0,\"default_stop\":false}}");
            idlist += (idlist.empty() ? "" : ",") + std::to_string(rid);
          }
          for (const auto& [rid, ids] : reqs) psend("{\"op\":\"prefill\",\"request_id\":" + std::to_string(rid) + "}");
          const std::string op = spec > 0 ? "verify_step" : "step";
          for (int guard = 0; guard < 64; ++guard) {
            std::string live;
            for (const auto& [rid, ids] : reqs) {
              if (!out.cached.contains(rid)) live += (live.empty() ? "" : ",") + std::to_string(rid);
            }
            if (live.empty()) break;
            psend("{\"op\":\"" + op + "\",\"request_ids\":[" + live + "]}");
          }
        };
        std::vector<int> p1;
        for (int i = 0; i < 100; ++i) p1.push_back((i * 7 + 3) % 240 + 5);
        turn({{201, p1}}, 20, 0);
        std::vector<int> p2 = p1;
        p2.insert(p2.end(), out.tokens[201].begin(), out.tokens[201].end());
        for (int i = 0; i < 5; ++i) p2.push_back(17 + 11 * i);
        turn({{202, p2}}, 16, 5);
        std::vector<int> p3(p1.begin(), p1.end());
        p3.insert(p3.end(), {9, 99, 199});
        std::vector<int> p4;
        for (int i = 0; i < 70; ++i) p4.push_back((i * 13 + 1) % 240 + 5);
        turn({{203, p3}, {204, p4}}, 12, 0);
        for (const auto& l : psend(R"({"op":"kv_pool_status"})")) {
          if (l.find("\"event\":\"kv_pool\"") != std::string::npos) out.pool_status = l;
        }
        (void)psend(R"({"op":"shutdown"})");
        int32_t pfin = -1;
        CHECK(vt.serve_stop(psrv, &pfin) == CRUCIBLE_OK && pfin == 0);
        return out;
      };
      const ServeRun def_paged = run_serve({});
      const std::string state_dir = (base / "kv_states").string();
      const ServeRun paged = run_serve({"--kv-pages-per-segment", "4", "--kv-min-segments", "2", "--kv-max-segments",
                                        "16", "--state-dir", state_dir});
      CHECK(def_paged.ready.find("\"kv_pool\":true") != std::string::npos);
      CHECK(paged.ready.find("\"kv_pool\":true") != std::string::npos);
      CHECK(def_paged.pool_status.find("\"supported\":true") != std::string::npos);
      CHECK(paged.pool_status.find("\"supported\":true") != std::string::npos);
      CHECK(paged.pool_status.find("\"spill_enabled\":true") != std::string::npos ||
            paged.pool_status.find("\"enabled\":true") != std::string::npos);
      CHECK(def_paged.tokens == paged.tokens);
      CHECK(def_paged.cached == paged.cached);
      CHECK(paged.cached.size() == 4u && paged.cached.at(202) > 0 && paged.cached.at(203) > 0);
      std::printf("  [OK] Default-on paged serve vs small-seg paged+spill: cached 201=%d 202=%d 203=%d 204=%d, identical=%d\n",
                  paged.cached.count(201) ? paged.cached.at(201) : -1, paged.cached.count(202) ? paged.cached.at(202) : -1,
                  paged.cached.count(203) ? paged.cached.at(203) : -1, paged.cached.count(204) ? paged.cached.at(204) : -1,
                  def_paged.tokens == paged.tokens ? 1 : 0);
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
