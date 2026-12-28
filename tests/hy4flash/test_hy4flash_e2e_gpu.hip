// SPDX-License-Identifier: Apache-2.0
// Usage: test_hy4flash_e2e_gpu libcrucible_hy4flash.so config.json SCRATCH_DIR
// For the real regression use: test_hy4flash_e2e_gpu PLUGIN --pack PACK SCRATCH_DIR
// Run once per CRUCIBLE_EXACT setting. The plugin alone owns the model kernels.
#include <hip/hip_runtime.h>
#include <dlfcn.h>

#include <bit>
#include <iostream>
#include <map>
#include <utility>

#include "../../engine/ffi/crucible_plugin_v1.h"
#include "../../engine/layers/keyed_noise.h"
#include "../../engine/serve/serve_line.h"
#include "e2e_fixture.h"

namespace {
using namespace crucible::hy4flash;
using namespace crucible::hy4flash::test;
using Fields = config::Fields;
using std::to_string;
using Ids = std::vector<int>;

// With two equal probabilities the larger uniform wins. Search the seeds on
// device, independently of the host sampler and its speculative accept loop.
constexpr int kSeeds = 4096, kDraws = 12;
__global__ void DrawMasks(unsigned* masks, int prompt) {
  using crucible::sampling::KeyedUniform;
  unsigned seed = blockIdx.x * blockDim.x + threadIdx.x;
  unsigned mask = 0;
  for (int i = 0; i < kDraws; ++i) {
    const bool one = KeyedUniform(seed, prompt + i, 1) > KeyedUniform(seed, prompt + i, 0);
    mask |= unsigned(one) << i;
  }
  masks[seed] = mask;
}

struct Trial { int seed = -1; Ids tokens; };
std::array<Trial, kVerifyRows> Trials(int prompt) {
  std::array<unsigned, kSeeds> masks;
  unsigned* device = nullptr;
  Require(hipMalloc(&device, sizeof masks) == hipSuccess, "mask allocation");
  DrawMasks<<<kSeeds / 128, 128>>>(device, prompt);
  const auto copy = hipMemcpy(masks.data(), device, sizeof masks, hipMemcpyDeviceToHost);
  Require(hipFree(device) == hipSuccess && copy == hipSuccess, "mask computation");
  std::array<Trial, kVerifyRows> trials;
  for (int s = 0; s < kSeeds; ++s) {
    // Bit zero is the token from prefill. Each draft always proposes ID zero.
    const int k = std::min(kDflyMaxDraft, std::countr_zero(masks[s] >> 1));
    if (trials[k].seed >= 0) continue;
    trials[k].seed = s;
    for (int i = 0; i < kDraws; ++i) trials[k].tokens.push_back((masks[s] >> i) & 1);
  }
  for (const auto& trial : trials) Require(trial.seed >= 0, "rollback coverage");
  return trials;
}

std::string Array(const Ids& ids) {
  std::string s;
  for (int id : ids) s += (s.empty() ? "" : ",") + to_string(id);
  return "[" + s + "]";
}

struct Result {
  Ids tokens;
  std::vector<std::string> scores;
  int cached = -1, proposed = 0, accepted = 0;
  bool done = false, paused = false;
};

class Server {
  const crucible_plugin_v1_t& api_;
  crucible_serve_t* handle_ = nullptr;
  std::vector<std::string> lines_;
  std::map<int, Result> turns_;
  static void Collect(const char* line, size_t size, void* user) {
    static_cast<Server*>(user)->lines_.emplace_back(line, size);
  }
  void Check(int rc) const {
    if (rc == CRUCIBLE_OK) return;
    char msg[1024]{};
    api_.last_error(msg, sizeof msg);
    throw std::runtime_error("plugin status " + to_string(rc) + ": " + msg);
  }
  void Event(const Fields& f, const std::string& name) {
    auto& r = turns_.at(int(f.Reader("request_id").Uint()));
    Require(!r.done && !r.paused, "event after terminal event");
    if (name == "opened") r.cached = int(f.Reader("cached_tokens").Uint());
    else if (name == "token") {
      r.tokens.push_back(int(f.Reader("id").Uint()));
      r.scores.emplace_back(f.Get("logprobs"));
    } else if (name == "paused") r.paused = true;
    else {
      Require(name == "done" && !f.Has("pool_limit"), "completion");
      r.done = true;
      if (f.Has("draft_proposed")) {
        r.proposed = int(f.Reader("draft_proposed").Uint());
        r.accepted = int(f.Reader("draft_accepted").Uint());
      }
    }
  }

 public:
  Server(const crucible_plugin_v1_t& api, const fs::path& root, const fs::path& scratch, bool dense) : api_(api) {
    const auto state = scratch / (dense ? "state-bf16" : "state-k4");
    fs::create_directory(state);
    fs::permissions(state, fs::perms::owner_all);
    const auto tables = dense ? root / "bf16" : root;
    const char* args[] = {"--ctx", "1024", "--streams", "16", "--prefill", "256", "--vision", "1",
        "--mtp-window", "4096", "--engram-dir", tables.c_str(), "--kv-pool-tokens", "1024",
        "--kv-pages-per-segment", "8", "--kv-min-segments", "1", "--conversation-cache-mib", "128",
        "--state-dir", state.c_str(), "--state-disk-gib", "1", "--state-disk-write-delay-ms", "0"};
    crucible_serve_cfg_t cfg{sizeof cfg, root.c_str(), args, std::size(args)};
    int32_t status = -1;
    Check(api_.serve_start(&cfg, Collect, this, &handle_, &status));
    Require(status == 0 && handle_ && lines_.size() == 1, "serve start");
    const Fields ready(lines_.front());
    ready.Text("family", "hy4flash");
    ready.Number("layers", kLayers);
    ready.Number("max_spec", kDflyMaxDraft);
    ready.Number("streams", kMaxBatchSlots);
    ready.Flag("has_vision", true);
  }
  ~Server() {
    int32_t status = -1;
    if (handle_ && api_.serve_stop(handle_, &status) != CRUCIBLE_OK) std::cerr << "serve cleanup failed\n";
  }
  void Command(const std::string& command) {
    lines_.clear();
    Check(api_.serve_command(handle_, command.data(), command.size()));
    for (const auto& line : lines_) {
      const Fields f(line);
      const auto name = f.Reader("event").Str();
      if (name == "error") throw std::runtime_error(line);
      if (name != "batch_end" && name != "kv_pool") Event(f, name);
    }
    Fields(lines_.at(lines_.size() - 1)).Text("event", "batch_end");
  }
  void Stop() {
    Command(R"({"op":"shutdown"})");
    int32_t status = -1;
    Check(api_.serve_stop(std::exchange(handle_, nullptr), &status));
    Require(status == 0, "shutdown");
  }
  Result& Start(int id, const Ids& prompt, int spec, int count, int seed = -1,
                const std::string& extra = R"(,"cache_control":"bypass")") {
    auto& r = turns_[id] = {};
    const auto sampling = seed < 0 ? std::string(R"(,"temperature":0)") :
        R"(,"temperature":1,"top_k":2,"top_p":1,"seed":)" + to_string(seed);
    Command(R"({"op":"open","request_id":)" + to_string(id) + R"(,"request":{"ids":)" + Array(prompt) +
            R"(,"stop_ids":[],"top_logprobs":2,"max_tokens":)" + to_string(count) +
            R"(,"spec":)" + to_string(spec) + sampling + extra + "}}");
    Require(r.cached >= 0, "opened");
    for (size_t cursor = r.cached; cursor < prompt.size();) {
      Command(R"({"op":"prefill","request_id":)" + to_string(id) + "}");
      const auto next = Fields(lines_.back()).Reader("cursor").Uint();
      Require(next > cursor && next <= prompt.size(), "prefill progress");
      cursor = next;
    }
    Require(r.tokens.size() == 1, "first token");
    return r;
  }
  void Step(const Ids& ids, bool verify) {
    Command(std::string(verify ? R"({"op":"verify_step","request_ids":)" : R"({"op":"step","request_ids":)")
        + Array(ids) + "}");
  }
  const Result& Get(int id) const { return turns_.at(id); }
  void Finish(Ids ids, bool spec) {
    for (int i = 0; !ids.empty(); ++i) {
      Require(i < 64, "decode progress");
      Step(ids, spec);
      std::erase_if(ids, [&](int id) { return Get(id).done; });
    }
  }
  uint64_t SpillCount(const std::string& counter) {
    Command(R"({"op":"kv_pool_status"})");
    const Fields data(Fields(lines_.front()).Get("data"));
    Fields(data.Get("pages")).Number("page_bytes", 983040);
    const Fields spill(data.Get("spill"));
    spill.Flag("enabled", true);
    return spill.Reader(counter).Uint();
  }
};

void Equal(const Result& a, const Result& b) {
  Require(a.done && b.done && a.tokens == b.tokens && a.scores == b.scores, "token or log probability mismatch");
}

void EqualPrefix(const Result& ref, const Result& got, size_t n) {
  Require(got.done && got.tokens.size() == n && got.scores.size() == n && ref.tokens.size() >= n && ref.scores.size() >= n,
          "prefix length mismatch");
  Require(std::equal(got.tokens.begin(), got.tokens.end(), ref.tokens.begin()) &&
          std::equal(got.scores.begin(), got.scores.end(), ref.scores.begin()),
          "prefix token or log probability mismatch");
}

void BatchedDflyParity(Server& server) {
  const std::array<Ids, 4> prompts{
      Ids{9, kPad, 7, 9},
      Ids{7, 9, kPad, 1, 7},
      Ids{1, 7, 9, kPad, 9, 1},
      Ids{9, 7, 1, kPad},
  };
  std::array<Result, 4> refs;
  for (int i = 0; i < 4; ++i) {
    server.Start(200 + i, prompts[size_t(i)], 0, kDraws);
    server.Finish({200 + i}, false);
    refs[size_t(i)] = server.Get(200 + i);
  }
  // Verify exact greedy parity for S = 1, 2, 3, 4 concurrent speculative slots (and CRUCIBLE_EXACT=1 serial fallback).
  for (int S = 1; S <= 4; ++S) {
    Ids ids;
    for (int i = 0; i < S; ++i) {
      const int id = 210 + S * 10 + i;
      server.Start(id, prompts[size_t(i)], kDflyMaxDraft, kDraws);
      ids.insert(ids.begin(), id);
    }
    server.Finish(ids, true);
    for (int i = 0; i < S; ++i) {
      const auto& got = server.Get(210 + S * 10 + i);
      Equal(refs[size_t(i)], got);
      Require(got.proposed >= 3 && got.accepted >= 1, "batched DFly2 progress");
    }
  }
  // Uneven spec limits and staggered max_tokens exercise serial fallback and S=4->3->2->1 shrink transitions.
  const std::array<int, 4> uneven_spec{7, 3, 2, 0};
  const std::array<int, 4> uneven_len{12, 10, 8, 9};
  Ids uneven_ids;
  for (int i = 0; i < 4; ++i) {
    server.Start(300 + i, prompts[size_t(i)], uneven_spec[size_t(i)], uneven_len[size_t(i)]);
    uneven_ids.push_back(300 + i);
  }
  server.Finish({303, 301, 300, 302}, true);
  for (int i = 0; i < 4; ++i) {
    const auto& got = server.Get(300 + i);
    EqualPrefix(refs[size_t(i)], got, size_t(uneven_len[size_t(i)]));
    if (uneven_spec[size_t(i)] > 0) Require(got.proposed > 0, "uneven fallback proposal coverage");
  }
  // Equal spec=7 with staggered max_tokens transitions cleanly from ProposeBatch to uneven fallback as slots drain.
  const std::array<int, 4> staggered_len{6, 8, 10, 12};
  for (int i = 0; i < 4; ++i) server.Start(310 + i, prompts[size_t(i)], kDflyMaxDraft, staggered_len[size_t(i)]);
  server.Finish({310, 311, 312, 313}, true);
  for (int i = 0; i < 4; ++i) EqualPrefix(refs[size_t(i)], server.Get(310 + i), size_t(staggered_len[size_t(i)]));
}

void Rollback(Server& server) {
  const Ids prompt{9, kPad, kImage, 7, 9, kPad};
  const auto trials = Trials(prompt.size());
  Ids ar, spec;
  for (int k = 0; k < kVerifyRows; ++k) {
    ar.push_back(1 + k);
    spec.insert(spec.begin(), 9 + k);
    server.Start(1 + k, prompt, 0, kDraws, trials[k].seed);
    server.Start(9 + k, prompt, 7, kDraws, trials[k].seed);
  }
  server.Step(spec, true);
  for (int k = 0; k < kVerifyRows; ++k)
    Require(server.Get(9 + k).tokens.size() == size_t(k + 2), "accepted prefix " + to_string(k));
  server.Finish(spec, true);
  server.Finish(ar, false);
  for (int k = 0; k < kVerifyRows; ++k) {
    const auto& r = server.Get(9 + k);
    Require(r.tokens == trials[k].tokens && r.proposed >= 7 && r.accepted >= k, "keyed rollback");
    Equal(r, server.Get(1 + k));
  }
}

void BatchAndPause(Server& server) {
  Ids active;
  for (int i = 1; i <= kMaxBatchSlots; ++i) {
    active.push_back(i);
    server.Start(i, {7, i}, 0, i + 1);
  }
  server.Finish(active, false);
  for (int i : active) Require(server.Get(i).tokens == Ids(i + 1, 0), "batch " + to_string(i));
  // Exactly one page per slot. Only the oldest needs another for its anchor.
  for (int i : active) server.Start(i, Ids(i == 1 ? 64 : 1, i), 0, 2);
  server.Step({1}, false);
  Require(server.Get(1).done && server.Get(16).paused, "LIFO pause");
  server.Finish(Ids(active.begin() + 1, active.end() - 1), false);
}

void VisionAndWrap(Server& server, const fs::path& root) {
  const auto path = root / "tile.rgb";
  std::vector<uint8_t> rgb(32 * 32 * 3);
  std::iota(rgb.begin(), rgb.end(), 0);
  std::ofstream image(path, std::ios::binary);
  image.write(reinterpret_cast<const char*>(rgb.data()), rgb.size());
  image.close();
  Require(bool(image), "RGB fixture");
  crucible::Sha256 hash;
  const uint8_t shape[] = {32, 0, 0, 0, 32, 0, 0, 0};
  hash.Update(shape, sizeof shape);
  hash.Update(rgb.data(), rgb.size());
  const auto span = R"(,"images":[{"height":32,"width":32,"offset":1,"digest":")" + hash.HexDigest() +
                    R"(","path":)" + crucible::JsonQuote(path.string()) + "}]";
  Ids prompt{120118, kImage, kImage};
  const auto blank = server.Start(1, prompt, 0, 1);
  const auto encoded = server.Start(2, prompt, 0, 1, -1, span);
  Require(blank.scores != encoded.scores, "vision scatter signal");
  prompt.push_back(120119);
  prompt.resize(510, 7);
  prompt.back() = kPad;
  const auto bypass = span + R"(,"cache_control":"bypass")";
  server.Start(1, prompt, 0, kDraws, -1, bypass);
  server.Finish({1}, false);
  server.Start(2, prompt, 7, kDraws, -1, bypass);
  server.Finish({2}, true);
  const auto& spec = server.Get(2);
  Require(spec.tokens.size() == kDraws && spec.accepted >= 7, "SWA wrap");
  Equal(server.Get(1), spec);
}

void Spill(Server& server) {
  // Hold 15 of 16 pages active. Releasing the only cacheable page then
  // crosses the low-water mark, not just the write-through threshold.
  Ids active;
  for (int id = 1; id < kMaxBatchSlots; ++id) {
    active.push_back(id);
    server.Start(id, {7}, 0, 2);
  }
  server.Start(kMaxBatchSlots, Ids(64, 9), 0, 1, -1, "");
  server.Finish(active, false);
}

void Reload(Server& server) {
  Require(server.SpillCount("pages_spilled_total") > 0, "completed SSD spill");
  Require(server.SpillCount("spilled_pages_on_disk") > 0, "page on disk");
  const auto before = server.SpillCount("pages_reloaded_total");
  Ids prompt(64, 9);
  prompt.push_back(7);
  Require(server.Start(2, prompt, 0, 1, -1, "").cached == 64, "reused page");
  Require(server.SpillCount("pages_reloaded_total") == before + 1, "reloaded SSD page");
  Require(server.Start(3, prompt, 0, 1, -1, R"(,"tenant":")" + std::string(64, 'a') + "\"").cached == 0,
          "private prefix");
}

// The two colon encodings in this repeated-line continuation have close scores.
// Grouping the rows by batch size changed the first winner at output index 7.
void RealBatch(const crucible_plugin_v1_t& api, const fs::path& root, const fs::path& scratch) {
  const Ids prompt{43, 2173, 220, 15, 11, 42700, 220, 15, 25, 220, 15, 9629, 40504, 11, 220, 15, 4180,
      40504, 491, 43, 2173, 220, 15, 11, 42700, 220, 16, 25, 220, 5198, 9629, 40504, 11, 220, 3953, 4180,
      40504, 491, 43, 2173, 220, 15, 11, 42700, 220, 17, 25, 220, 5930, 9629, 40504, 11, 220, 3480, 4180,
      40504, 491, 43, 2173, 220, 198, 11445, 2021, 25};
  Server server(api, root, scratch, false);
  server.Start(1, prompt, 0, 32);
  server.Finish({1}, false);
  const auto ref = server.Get(1);
  Require(ref.tokens.size() == 32, "real continuation length");
  for (int spec : {0, 7}) {
    for (int S : {1, 2, 3, 4}) {
      if (!spec && S != 4) continue;
      Ids order;
      for (int id = 1; id <= S; ++id) {
        server.Start(id, prompt, spec, 32);
        order.insert(order.begin(), id);
      }
      server.Finish(order, spec != 0);
      for (int id = 1; id <= S; ++id) {
        const auto& result = server.Get(id);
        Equal(ref, result);
        if (spec) Require(result.proposed >= 7, "real DFly2 coverage");
      }
    }
  }
  // Mixed uneven limits on the real checkpoint verify fallback parity against solo AR.
  const std::array<int, 4> uneven{7, 3, 2, 0};
  for (int id = 1; id <= 4; ++id) server.Start(id, prompt, uneven[size_t(id - 1)], 32);
  server.Finish({4, 2, 1, 3}, true);
  for (int id = 1; id <= 4; ++id) Equal(ref, server.Get(id));
  server.Stop();
  std::cout << "Real batch, 32 greedy tokens and top-2 log probabilities matched\n";
}

void Run(const crucible_plugin_v1_t& api, const fs::path& root, bool dense) {
  Server server(api, root, root, dense);
  Spill(server);
  VisionAndWrap(server, root);
  Rollback(server);
  BatchedDflyParity(server);
  BatchAndPause(server);
  Reload(server);
  server.Stop();
  std::cout << (dense ? "BF16" : "K4")
            << ": 42 layers, vision, SWA, rollback 0..7, batched DFly2 S=1..4, C=1..16, LIFO, spill and reload passed\n";
}
}  // namespace

int main(int argc, char** argv) try {
  const bool real = argc == 5 && std::string_view(argv[2]) == "--pack";
  Require(real || argc == 4, "arguments: PLUGIN (CONFIG | --pack PACK) SCRATCH");
  Scratch scratch(argv[argc - 1]);
  void* so = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
  if (!so) throw std::runtime_error(dlerror());
  const auto entry = reinterpret_cast<crucible_plugin_v1_fn>(dlsym(so, CRUCIBLE_PLUGIN_ENTRY_SYMBOL));
  crucible_plugin_v1_t api{sizeof api};
  Require(entry && entry(&api) == CRUCIBLE_OK && api.abi_version == CRUCIBLE_PLUGIN_ABI_VERSION &&
          api.c_abi_version() == CRUCIBLE_ABI_VERSION && api.family_name == std::string_view("hy4flash"), "v1 ABI");
  if (real) RealBatch(api, argv[3], scratch.root);
  else {
    fs::copy_file(argv[2], scratch.root / "config.json");
    WriteWeights(scratch.root);
    WriteTables(scratch.root, ParseConfig(ReadConfig(argv[2])));
    for (bool dense : {false, true}) Run(api, scratch.root, dense);
  }
  Require(dlclose(so) == 0, "dlclose");
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
