// gfx1151 tests for the Inkling 2 multi-turn prefix cache. This file includes the plugin backend, so the tests drive the
// real GPU session and read its logits. Link it with the kernels of gpu_kernels_tu.hip.
//   test_inkling2_prefix_cache_gpu                                  synthetic AR, MTP and DFlash checkpoints
//   test_inkling2_prefix_cache_gpu --checkpoint DIR [--dflash DIR]  a real checkpoint
// CRUCIBLE_EXACT=1 compares bit for bit.
#include "../../engine/ffi/inkling2_ffi.hip"
#include "prefix_cache_suite.h"

#include <cstdio>
#include <cstdlib>
#include <string_view>
#include <unistd.h>

using namespace inkling2_test;

namespace {

using crucible::ffi::inkling2::DraftMode;

std::unique_ptr<EngineBackend> MakeGpuEngine(const LoadConfig& load, const std::string& draft_dir, bool tree) {
  return std::make_unique<crucible::ffi::Inkling2GpuEngine>(load, draft_dir, tree ? DraftMode::Tree : DraftMode::Linear);
}

std::vector<int> TextIds(int n, uint32_t seed) {
  std::vector<int> ids(static_cast<size_t>(n));
  for (int& id : ids) {
    seed = seed * 1664525u + 1013904223u;
    id = 1000 + int((seed >> 8) % 60000u);
  }
  return ids;
}

// Serves the prompts cold without drafts, and returns the replies.
std::vector<Reply> ColdReplies(SuiteConfig config, const std::vector<std::vector<int>>& prompts, int prefill_rows) {
  config.prefill_rows = prefill_rows;
  config.spec = 0;
  Suite s(config, 1, 0);
  std::vector<Reply> replies;
  for (const auto& prompt : prompts) replies.push_back(s.Run(s.Request(prompt, 24)));
  return replies;
}

// Fast kernels round differently for each pass width, so a cached and a cold turn differ, as two cold runs with different
// passes do. This measures the noise of the cold runs, and allows the cached turns twice as much.
void CheckSpread(const SuiteConfig& config, const std::vector<std::vector<int>>& prompts) {
  const auto wide = ColdReplies(config, prompts, -1), narrow = ColdReplies(config, prompts, 1100);
  Spread noise;
  for (size_t i = 0; i < prompts.size(); ++i) {
    const Reply &w = wide[i], &n = narrow[i];
    noise.prefill = Worse(noise.prefill, MaxAbsDiff(n.logits.at(1), w.logits.at(1)));
    const auto common = std::mismatch(n.tokens.begin(), n.tokens.end(), w.tokens.begin(), w.tokens.end());
    for (const auto& [count, row] : n.logits) {
      // Row n was computed from the first n - 1 reply tokens.
      if (count > size_t(common.first - n.tokens.begin()) + 1 || !w.logits.contains(count)) continue;
      noise.decode = Worse(noise.decode, MaxAbsDiff(row, w.logits.at(count)));
    }
  }
  const Spread& turns = *config.spread;
  std::printf("[%s] largest difference: cached turns prefill=%.7f decode=%.7f, two cold runs prefill=%.7f decode=%.7f\n",
              config.tag.c_str(), turns.prefill, turns.decode, noise.prefill, noise.decode);
  CHECK(std::isfinite(noise.prefill) && std::isfinite(noise.decode));
  CHECK(turns.prefill <= 2 * noise.prefill && turns.decode <= 2 * noise.decode);
}

// After prefill the greedy lane has only its correction left. Check published
// tail rows against serial AR, including the sampled lane's continuation.
void TestMixedCompletion(const SuiteConfig& config, bool expect_packed, int top_k = 0) {
  Suite s(config, 2, 0);
  auto a = s.Request({1, 3, 5, 7, 9, 11, 13}, 2, "bypass");
  auto b = s.Request({4, 3, 9}, 3, "bypass");
  b.temperature = .75;
  b.top_k = top_k;
  b.seed = 1729;
  const auto first = s.Open(a);
  s.Prefill(first);
  const auto second = s.Open(b);
  s.Prefill(second);
  s.Step({first, second}, true);
  CHECK(s.At(first).finished && s.At(first).tokens.size() == 2);
  s.Finish(second);
  // The synthetic selector's low-confidence draft does not pay for a third row.
  // Stock, exact and filtered sampling run these two lanes serially, as for C1.
  CHECK(s.At(second).done.draft_proposed == (expect_packed ? 0 : 1));
  CHECK(s.Run(b).done.draft_proposed == 1);
  a.spec = b.spec = 0;
  s.Match("anchor only", s.At(first), s.Run(a), 0);
  s.Match("sampled continuation", s.At(second), s.Run(b), 0);
}

// A cached and a cold run that have equal passes agree bit for bit in every mode.
void TestEqualPasses(SuiteConfig config) {
  config.prefill_rows = 1100;
  config.exact = true;
  Suite s(config, 1, 4096);
  const auto p1 = TextIds(1100, 7);
  s.Run(s.Request(p1, 2));
  s.Compare("equal passes", s.Request(Join(p1, TextIds(500, 17)), 24), p1.size());
}

// Two questions in the chat format of the model. After random ids alone, the model repeats itself, and a reply that
// repeats has no new token that can stop it.
// "Name ten different animals and give one surprising fact about each of them."
const std::vector<int> kAnimalsQuestion = {200002, 200004, 34182,  279,    154554, 150628, 25,     220,    15,     200010,
                                           200000, 200004, 1353,   150482, 150232, 157462, 149880, 150865, 150011, 189094,
                                           151231, 150081, 150154, 149879, 150190, 13,     200010, 200001, 200004};
// "Explain step by step how a sailing boat can move against the wind."
const std::vector<int> kSailingQuestion = {200002, 200004, 34182,  279,    154554, 150628, 25,     220,    15,     200010,
                                           200000, 200004, 100887, 151093, 149910, 151093, 150202, 149878, 180570, 279,
                                           167627, 149951, 151920, 150903, 149876, 152012, 13,     200010, 200001, 200004};

// Turn 1 fills the 1,024-row window. Turn 2 restores a wrapped ring.
void RunReal(SuiteConfig config) {
  const int before = g_failures;
  Spread turns;
  config.spread = &turns;
  std::vector<std::vector<int>> prompts;
  {
    Suite s(config, 2, 4096);
    const auto p1 = TextIds(1100, 7);
    const Reply r1 = s.Run(s.Request(p1, 40));
    const auto p2 = Join(p1, r1.tokens, TextIds(500, 11));
    const Reply r2 = s.Compare("turn 2", s.Request(p2, 24), p1.size() + r1.tokens.size() - 1);
    const auto p3 = Join(p2, r2.tokens, TextIds(64, 13));
    s.Compare("turn 3", s.Request(p3, 24), p2.size() + r2.tokens.size() - 1);
    const auto edited = Join(p1, TextIds(90, 17));
    s.Compare("edited reply", s.Request(edited, 8), p1.size());
    prompts = {p2, p3, edited};
    std::printf("[%s] turn 2: prefill %.3f s, restore %.4f s, capture %.4f s, cache %.1f MiB, draft %lld/%lld\n",
                config.tag.c_str(), r2.done.prefill_seconds, r2.done.restore_seconds, r2.done.capture_seconds,
                double(r2.done.cache_bytes) / (1 << 20), (long long)r2.done.draft_accepted,
                (long long)r2.done.draft_proposed);
    // A tree has more nodes than the linear draft limit, so this shows that the tree passes ran.
    const auto passes = int64_t(r2.logits.size()) - 1;
    if (config.draft == Draft::kTree) CHECK(r2.done.draft_proposed > passes * config.spec);
    if (config.draft != Draft::kTree) {
      std::vector<uint64_t> ids;
      std::vector<std::vector<int>> first;
      for (int b = 0; b < 2; ++b) {
        first.push_back(TextIds(300 + 40 * b, 23 + uint32_t(b)));
        ids.push_back(s.Open(s.Request(first.back(), 20)));
        s.Prefill(ids.back());
      }
      std::vector<uint64_t> live = ids;
      while (!live.empty()) {
        s.Step(live, config.spec > 0);
        std::erase_if(live, [&](uint64_t id) { return s.At(id).finished; });
      }
      for (size_t b = 0; b < ids.size(); ++b) {
        const auto tokens = s.At(ids[b]).tokens;
        prompts.push_back(Join(first[b], tokens, TextIds(30, 31)));
        s.Compare("turn 2 after C=2", s.Request(prompts.back(), 8), first[b].size() + tokens.size() - 1);
      }
    }
  }
  if (!config.exact) CheckSpread(config, prompts);
  TestEqualPasses(config);
  TestLiveContinuations(config, Join(TextIds(1200, 41), kAnimalsQuestion), Join(TextIds(700, 43), kSailingQuestion), 8);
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
    SuiteConfig base{.checkpoint = checkpoint, .exact = exact, .context = 4096, .make = MakeGpuEngine};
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
        if (tree) ::setenv("CRUCIBLE_HEAD_SCREEN", "0", 1);  // The engine uses linear drafts with the head screen.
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
      if (!tree) {
        TestMixedCompletion(base, false);
        auto ragged = base;
        ragged.tag = "GPU-RAGGED" + mode;
        ragged.make = [](const LoadConfig& load, const std::string& dir, bool) {
          return std::make_unique<crucible::ffi::Inkling2GpuEngine>(load, dir, DraftMode::Ragged);
        };
        TestMixedCompletion(ragged, !exact);
        if (!exact) TestMixedCompletion(ragged, false, /*top_k=*/2);
        TestBatches(ragged);
      }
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
