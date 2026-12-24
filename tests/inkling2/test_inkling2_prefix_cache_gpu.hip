// gfx1151 tests for the Inkling 2 multi-turn prefix cache. This file includes the plugin backend, so the tests drive the
// real GPU session and read its logits. Link it with the kernels of gpu_kernels_tu.hip.
//   test_inkling2_prefix_cache_gpu                                  synthetic AR, MTP and DFlash checkpoints
//   test_inkling2_prefix_cache_gpu --checkpoint DIR [--dflash DIR]  a real checkpoint
// CRUCIBLE_EXACT=1 compares bit for bit.
#include "../../engine/ffi/inkling2_ffi.hip"
#include "prefix_cache_suite.h"

#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string_view>
#include <unistd.h>

using namespace inkling2_test;

namespace {

std::unique_ptr<EngineBackend> MakeGpuEngine(const LoadConfig& load, const std::string& draft_dir, bool tree) {
  return std::make_unique<crucible::ffi::Inkling2GpuEngine>(load, draft_dir, tree);
}

std::vector<int> TextIds(int n, uint32_t seed) {
  std::vector<int> ids(static_cast<size_t>(n));
  for (int& id : ids) {
    seed = seed * 1664525u + 1013904223u;
    id = 1000 + int((seed >> 8) % 60000u);
  }
  return ids;
}

// Fast kernels round differently for each pass width, so two cold runs with different passes differ too. This shows that
// noise for one prompt, and then compares a cached and a cold run that have equal passes: those must agree bit for bit.
void RunPassControls(SuiteConfig config, const std::vector<int>& prompt, const Reply& wide) {
  config.prefill_rows = 1100;
  config.exact = true;
  Suite s(config, 1, 4096);
  const Reply narrow = s.Run(s.Request(prompt, 24, "bypass"));
  float decode = 0.0f;
  size_t rows = 0;
  const auto common = std::mismatch(narrow.tokens.begin(), narrow.tokens.end(), wide.tokens.begin(), wide.tokens.end());
  for (const auto& [count, row] : narrow.logits) {
    // Row n was computed from the first n - 1 reply tokens.
    if (count > size_t(common.first - narrow.tokens.begin()) + 1 || !wide.logits.contains(count)) continue;
    decode = std::max(decode, MaxAbsDiff(row, wide.logits.at(count)));
    ++rows;
  }
  std::printf("[%s] no cache, 2048-row against 1100-row passes: prefill_max_abs_diff=%.7f decode_max_abs_diff=%.7f "
              "rows=%zu tokens=%s\n", config.tag.c_str(), MaxAbsDiff(narrow.logits.at(1), wide.logits.at(1)), decode, rows,
              narrow.tokens == wide.tokens ? "equal" : "differ");
  const auto p1 = TextIds(1100, 7);
  s.Run(s.Request(p1, 2));
  s.Compare("equal passes", s.Request(Join(p1, TextIds(500, 17)), 24), p1.size());
}

// Turn 1 fills the 1,024-row window. Turn 2 restores a wrapped ring.
void RunReal(const SuiteConfig& config) {
  const int before = g_failures;
  std::vector<int> last_prompt;
  Reply last_cold;
  {
    Suite s(config, 2, 4096);
    const auto p1 = TextIds(1100, 7);
    const Reply r1 = s.Run(s.Request(p1, 40));
    const auto p2 = Join(p1, r1.tokens, TextIds(500, 11));
    const Reply r2 = s.Compare("turn 2", s.Request(p2, 24), p1.size() + r1.tokens.size() - 1);
    const auto p3 = Join(p2, r2.tokens, TextIds(64, 13));
    s.Compare("turn 3", s.Request(p3, 24), p2.size() + r2.tokens.size() - 1);
    last_prompt = p3;
    last_cold = s.Run(s.Request(p3, 24, "bypass"));
    s.Compare("edited reply", s.Request(Join(p1, TextIds(90, 17)), 8), p1.size());
    std::printf("[%s] turn 2: prefill %.3f s, restore %.4f s, capture %.4f s, cache %.1f MiB, draft %lld/%lld\n",
                config.tag.c_str(), r2.done.prefill_seconds, r2.done.restore_seconds, r2.done.capture_seconds,
                double(r2.done.cache_bytes) / (1 << 20), (long long)r2.done.draft_accepted,
                (long long)r2.done.draft_proposed);
    if (config.draft != Draft::kTree) {
      std::vector<uint64_t> ids;
      std::vector<std::vector<int>> prompts;
      for (int b = 0; b < 2; ++b) {
        prompts.push_back(TextIds(300 + 40 * b, 23 + uint32_t(b)));
        ids.push_back(s.Open(s.Request(prompts.back(), 20)));
        s.Prefill(ids.back());
      }
      std::vector<uint64_t> live = ids;
      while (!live.empty()) {
        s.Step(live, config.spec > 0);
        std::erase_if(live, [&](uint64_t id) { return s.At(id).finished; });
      }
      for (size_t b = 0; b < ids.size(); ++b) {
        const auto tokens = s.At(ids[b]).tokens;
        s.Compare("turn 2 after C=2", s.Request(Join(prompts[b], tokens, TextIds(30, 31)), 8),
                  prompts[b].size() + tokens.size() - 1);
      }
    }
  }
  TestLiveContinuation(config, TextIds(1200, 41), 8);
  RunPassControls(config, last_prompt, last_cold);
  std::printf("[%s] %s\n", config.tag.c_str(), g_failures == before ? "PASS" : "FAIL");
}

}  // namespace

int main(int argc, char** argv) {
  std::string checkpoint, dflash;
  for (int i = 1; i + 1 < argc; i += 2) {
    if (std::string_view(argv[i]) == "--checkpoint") checkpoint = argv[i + 1];
    if (std::string_view(argv[i]) == "--dflash") dflash = argv[i + 1];
  }
  std::setvbuf(stdout, nullptr, _IOLBF, 0);  // Keep result lines whole between the messages on stderr.
  if (!crucible::SetRuntimeMemoryDefaults()) return 2;
  const bool exact = crucible::NumericsExact();
  const std::string mode = exact ? "-EXACT" : "-FAST";
  if (!checkpoint.empty()) {
    // In fast mode a cached and a cold turn have different passes, so their difference is the noise of the kernels and has
    // no limit here. The live continuation (turn end) and the equal passes (prefill end) must agree bit for bit.
    SuiteConfig base{.checkpoint = checkpoint, .exact = exact, .tolerance = std::numeric_limits<float>::infinity(),
                     .context = 4096, .make = MakeGpuEngine};
    base.tag = "REAL-AR" + mode;
    RunReal(base);
    base.spec = 7;
    base.draft = Draft::kMtp;
    base.tag = "REAL-MTP" + mode;
    RunReal(base);
    if (!dflash.empty()) {
      base.draft_dir = dflash;
      for (const bool tree : {false, true}) {
        base.draft = tree ? Draft::kTree : Draft::kLinear;
        base.tag = (tree ? "REAL-TREE" : "REAL-DFLASH") + mode;
        RunReal(base);
      }
    }
  } else {
    const fs::path tmp = fs::temp_directory_path() / ("inkling2_prefix_cache_gpu_" + std::to_string(::getpid()));
    WriteSyntheticTinyCheckpoint(tmp / "plain");
    WriteSyntheticTinyCheckpoint(tmp / "mtp");
    WriteSyntheticTinyMtpSidecar(tmp / "mtp");
    WriteSyntheticTinyDFlash(tmp / "dflash");
    SuiteConfig base{.checkpoint = (tmp / "plain").string(), .exact = exact, .tolerance = 0.05f, .make = MakeGpuEngine};
    base.tag = "GPU-AR" + mode;
    RunSuite(base);
    base.spec = 3;
    base.draft_dir = (tmp / "dflash").string();
    for (const bool tree : {false, true}) {
      base.draft = tree ? Draft::kTree : Draft::kLinear;
      base.tag = (tree ? "GPU-TREE" : "GPU-DFLASH") + mode;
      RunSuite(base);
    }
    base.checkpoint = (tmp / "mtp").string();
    base.draft_dir.clear();
    base.draft = Draft::kMtp;
    base.tag = "GPU-MTP" + mode;
    RunSuite(base);
    fs::remove_all(tmp);
  }
  if (g_failures != 0) {
    std::fprintf(stderr, "FAILED: %d assertions\n", g_failures);
    return 1;
  }
  std::printf("PASS: test_inkling2_prefix_cache_gpu\n");
  return 0;
}
