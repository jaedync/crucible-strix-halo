// End-to-end host dlopen ABI verification for libcrucible_inkling2_host.so (crucible_plugin_v1).
// Verifies symbol table handshake, fail-closed family checks, dense kInkling2Tiny engine/session lifecycle,
// and batch-v1 serve ready/ping/shutdown lines without any GPU or ROCm dependency.
#include "../../engine/ffi/crucible_plugin_v1.h"
#include "../../engine/ffi/inkling2_backend.h"
#include "../../engine/model/inkling2/geometry.h"
#include "../../engine/model/inkling2/mtp_geometry.h"
#include "../../engine/model/inkling2/tensors.h"
#include "../../engine/runtime/sampling.h"
#include "../../engine/runtime/sampling_penalty.h"
#include "synthetic_checkpoint.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <span>
#include <string>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;
using namespace crucible::inkling2;
using namespace inkling2_test;

static int g_failures = 0;

#define CHECK(cond)                                                                        \
  do {                                                                                     \
    if (!(cond)) {                                                                         \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                 \
      ++g_failures;                                                                        \
    }                                                                                      \
  } while (0)

static void CollectLine(const char* line, size_t len, void* ud) {
  auto* lines = static_cast<std::vector<std::string>*>(ud);
  lines->emplace_back(line, len);
}

// The serve loop releases a slot on close or done. Keep the other slot occupied so a leak cannot hide.
static void TestPrefillScheduling(const crucible_plugin_v1_t& p, const std::string& checkpoint) {
  const char* args[] = {"--ctx", "32", "--streams", "2", "--prefill", "2", "--cache-mib", "8"};
  crucible_serve_cfg_t cfg{};
  cfg.struct_size = sizeof(cfg);
  cfg.checkpoint = checkpoint.c_str();
  cfg.args = args;
  cfg.n_args = std::size(args);
  std::vector<std::string> lines;
  crucible_serve_t* srv = nullptr;
  int32_t rc = -1;
  CHECK(p.serve_start(&cfg, &CollectLine, &lines, &srv, &rc) == CRUCIBLE_OK);
  if (!srv) return;
  auto command = [&](const std::string& cmd) {
    lines.clear();
    CHECK(p.serve_command(srv, cmd.data(), cmd.size()) == CRUCIBLE_OK);
    CHECK(!lines.empty() && lines.back().find(R"("event":"batch_end")") != std::string::npos);
  };
  auto open = [&](int id, const std::string& ids, int cached) {
    command(R"({"op":"open","request_id":)" + std::to_string(id) + R"(,"request":{"ids":[)" + ids +
            R"(],"max_tokens":1,"stop_ids":[]}})");
    CHECK(lines.size() == 2 && lines[0].find(R"("event":"opened")") != std::string::npos &&
          lines[0].find(R"("cached_tokens":)" + std::to_string(cached)) != std::string::npos);
  };
  auto prefill = [&](int id, int cursor, bool final, int restored = 0) {
    command(R"({"op":"prefill","request_id":)" + std::to_string(id) + "}");
    CHECK(!lines.empty() && lines.back().find(R"("cursor":)" + std::to_string(cursor) + ",") != std::string::npos);
    const std::string field = R"("restored":)";
    CHECK(!lines.empty() && (restored ? lines.back().find(field + std::to_string(restored) + ",") != std::string::npos
                                     : lines.back().find(field) == std::string::npos));
    if (final) {
      CHECK(lines.size() == 3 && lines[0].find(R"("event":"token")") != std::string::npos &&
            lines[0].find(R"("request_id":)" + std::to_string(id)) != std::string::npos &&
            lines[1].find(R"("event":"done")") != std::string::npos);
    } else {
      CHECK(lines.size() == 1);
    }
  };

  open(1, "3,5", 0);
  prefill(1, 2, true);
  open(2, "3,5,18", 2);
  const std::string prompt = "3,5,7,9,4,8,6,1,6";
  // Cancel at every incomplete boundary. Only the original two rows may be restored on retry.
  for (int stop : {4, 6, 8}) {
    open(1, prompt, 2);
    for (int pos = 4; pos <= stop; pos += 2) prefill(1, pos, false);
    command(R"({"op":"close","request_id":1})");
    CHECK(lines.size() == 1);
  }
  open(1, prompt, 2);
  prefill(1, 4, false);
  command(R"({"op":"step","request_ids":[1]})");
  CHECK(lines.size() == 2 && lines[0].find("not prefilled") != std::string::npos);
  prefill(2, 3, true);
  prefill(1, 6, false);
  prefill(1, 8, false);
  prefill(1, 9, true);
  open(1, prompt + ",10", 9);
  prefill(1, 10, true);

  // The scheduler subtracts late hits from the cursor delta only on the pass that copied them.
  open(3, "2,4,6,8", 0);
  prefill(3, 2, false);
  open(4, "2,4,6,8,10,12,14", 0);
  prefill(3, 4, true);
  prefill(4, 6, false, 4);
  prefill(4, 7, true);
  open(5, "1,2,3", 0);
  prefill(5, 2, false);
  open(6, "1,2,3,4", 0);
  prefill(5, 3, true);
  prefill(6, 4, true, 3);
  CHECK(p.serve_stop(srv, &rc) == CRUCIBLE_OK && rc == 0);
}

static std::vector<int> RunMixedBatch(const crucible_plugin_v1_t& p, const fs::path& dir, Experts format) {
  WriteSyntheticTinyCheckpoint(dir, format);
  WriteSyntheticTinyMtpSidecar(dir);
  const char* args[] = {"--ctx", "32", "--streams", "2", "--prefill", "2"};
  crucible_serve_cfg_t cfg{};
  cfg.struct_size = sizeof(cfg);
  cfg.checkpoint = dir.c_str();
  cfg.args = args;
  cfg.n_args = 6;
  std::vector<std::string> lines;
  crucible_serve_t* srv = nullptr;
  int32_t rc = -1;
  CHECK(p.serve_start(&cfg, &CollectLine, &lines, &srv, &rc) == CRUCIBLE_OK);
  CHECK(srv != nullptr && rc == 0);
  if (!srv) return {};
  for (std::string cmd : {
           R"({"op":"open","request_id":1,"request":{"ids":[3,5,7],"max_tokens":2,"stop_ids":[]}})",
           R"({"op":"open","request_id":2,"request":{"ids":[1,4,6,9,2],"max_tokens":3,"spec":1,"stop_ids":[]}})",
           R"({"op":"prefill","request_id":2})", R"({"op":"prefill","request_id":1})",
           R"({"op":"prefill","request_id":2})", R"({"op":"prefill","request_id":1})",
           R"({"op":"prefill","request_id":2})",
           R"({"op":"verify_step","request_ids":[2,1]})", R"({"op":"shutdown"})"}) {
    CHECK(p.serve_command(srv, cmd.data(), cmd.size()) == CRUCIBLE_OK);
  }
  CHECK(p.serve_stop(srv, &rc) == CRUCIBLE_OK && rc == 0);
  std::vector<int> ids;
  for (const auto& line : lines) {
    CHECK(line.find("\"event\":\"error\"") == line.npos);
    if (line.find("\"event\":\"token\"") != line.npos) ids.push_back(std::stoi(line.substr(line.find("\"id\":") + 5)));
  }
  CHECK(ids.size() >= 4);
  return ids;
}

// Serves two turns. The second repeats the first and its reply. Returns the cached tokens of turn 2 and its reply.
static std::pair<int, std::vector<int>> ServeTwoTurns(const crucible_plugin_v1_t& p, const std::string& checkpoint,
                                                      std::vector<const char*> args) {
  args.insert(args.end(), {"--ctx", "32", "--streams", "2", "--prefill", "4"});
  crucible_serve_cfg_t cfg{};
  cfg.struct_size = sizeof(cfg);
  cfg.checkpoint = checkpoint.c_str();
  cfg.args = args.data();
  cfg.n_args = args.size();
  std::vector<std::string> lines;
  crucible_serve_t* srv = nullptr;
  int32_t rc = -1;
  CHECK(p.serve_start(&cfg, &CollectLine, &lines, &srv, &rc) == CRUCIBLE_OK);
  if (!srv) return {-1, {}};
  CHECK(!lines.empty() && lines[0].find("\"cache_tail\":false") != std::string::npos);
  CHECK(lines.at(0).find(R"("kv_pool":true)") != std::string::npos);
  CHECK(lines.at(0).find(R"("kv_pool_release":true)") != std::string::npos);
  auto send = [&](const std::string& cmd) {
    CHECK(p.serve_command(srv, cmd.data(), cmd.size()) == CRUCIBLE_OK);
  };
  send(R"({"op":"kv_pool_status"})");
  send(R"({"op":"kv_pool_release","target_segments":0})");
  for (const char* op : {"kv_pool", "kv_pool_release"}) {
    const auto event = std::string(R"("event":")") + op + "\"";
    CHECK(std::any_of(lines.begin(), lines.end(), [&](const auto& line) {
      return line.find(event) != std::string::npos && line.find(R"("supported":true)") != std::string::npos;
    }));
  }
  std::vector<int> ids = {3, 5, 7, 9, 4}, reply;
  int cached = -1;
  for (const char* id : {"1", "2"}) {
    std::string prompt;
    for (const int token : ids) prompt += (prompt.empty() ? "" : ",") + std::to_string(token);
    lines.clear();
    reply.clear();
    const std::string rid = std::string("\"request_id\":") + id;
    const std::string step = std::string(R"({"op":"step","request_ids":[)") + id + "]}";
    send(R"({"op":"open",)" + rid + R"(,"request":{"ids":[)" + prompt + R"(],"max_tokens":3,"stop_ids":[]}})");
    for (size_t i = 0; i < ids.size(); ++i) {
      const size_t before = lines.size();
      send(R"({"op":"prefill",)" + rid + "}");
      if (lines.size() > before + 1) break;
    }
    send(step);
    send(step);
    for (const auto& line : lines) {
      CHECK(line.find("\"event\":\"error\"") == std::string::npos);
      const size_t opened = line.find("\"cached_tokens\":");
      if (line.find("\"event\":\"opened\"") != std::string::npos && opened != std::string::npos) {
        cached = std::stoi(line.substr(opened + 16));
      }
      if (line.find("\"event\":\"token\"") != std::string::npos) {
        reply.push_back(std::stoi(line.substr(line.find("\"id\":") + 5)));
      }
    }
    CHECK(reply.size() == 3);
    ids.insert(ids.end(), reply.begin(), reply.end());
    ids.insert(ids.end(), {6, 8});
  }
  CHECK(p.serve_stop(srv, &rc) == CRUCIBLE_OK && rc == 0);
  return {cached, reply};
}

static void TestServeCacheFlag(const crucible_plugin_v1_t& p, const std::string& checkpoint) {
  const auto cold = ServeTwoTurns(p, checkpoint, {});
  CHECK(cold.first == 0);
  // 5 prompt rows and 2 reply rows. The third reply token was not an input yet.
  for (const char* flag : {"--conversation-cache-mib", "--cache-mib"}) {
    CHECK(ServeTwoTurns(p, checkpoint, {flag, "64"}) == std::pair(7, cold.second));
    CHECK(ServeTwoTurns(p, checkpoint, {flag, "0"}) == cold);
  }
  // The Rust server also sends flags that this family does not know.
  CHECK(ServeTwoTurns(p, checkpoint, {"--conversation-cache-mib", "64", "--session-replay", "1", "--host-reserve-mib",
                                      "8192"}) == std::pair(7, cold.second));
}

// Compare complete host logits with fixed-route oracles. Switch the oracle weights back to
// native after the delimiter, without changing any KV or convolution history.
static void TestPhaseRouting(const Inkling2Weights& stock) {
  using namespace crucible::ffi::inkling2;
  const int vocab = stock.geom.unpadded_vocab;
  const std::vector<int> prompt = {3, 5, 7};
  const auto baseline = ForwardTokens(stock, prompt);
  for (int k = 1; k <= stock.geom.n_experts; ++k) {
    for (int alpha : {0, 1}) {
      auto routed = stock;
      routed.geom.native_top_k = stock.geom.top_k;
      routed.geom.top_k = k;
      routed.geom.moe_alpha_norm = alpha;
      Inkling2State oracle(routed.geom, 32);
      const auto prefill = ForwardTokens(routed, prompt, &oracle);
      CHECK((std::memcmp(prefill.data(), baseline.data(), prefill.size() * sizeof(float)) == 0) ==
            (k == stock.geom.top_k));
      const int delimiter = ArgMaxLogits(prefill.data() + prefill.size() - vocab, vocab);
      const auto open = ParseInkling2ServeRequest(
          R"({"ids":[3,5,7],"max_tokens":3,"stop_ids":[],"in_thinking":1,)"
          R"("think_end_id":)" + std::to_string(delimiter) + R"(,"think_moe_top_k":)" + std::to_string(k) +
          R"(,"think_moe_alpha_norm":)" + std::to_string(alpha) + "}", vocab);
      std::vector<float> logits;
      Inkling2HostSession session(stock, 2, 32, &logits);
      session.Open(1, open);
      session.Open(2, ParseInkling2ServeRequest(R"({"ids":[3,5,7],"max_tokens":3,"stop_ids":[]})", vocab));
      auto first = session.Prefill(1, {}, 0, {});
      CHECK(first.front().token == delimiter);
      CHECK(logits.size() == size_t(vocab) &&
            std::memcmp(logits.data(), prefill.data() + prefill.size() - vocab, sizeof(float) * vocab) == 0);
      session.Prefill(2, {}, 0, {});
      CHECK(std::equal(logits.begin(), logits.end(), baseline.end() - vocab));
      oracle.geom = stock.geom;
      const auto next = ForwardTokens(stock, {delimiter}, &oracle);
      auto step = session.Step({2, 1});
      CHECK(step.back().request_id == 1 && step.back().token == ArgMaxLogits(next.data(), vocab));
      CHECK(logits.size() == size_t(2 * vocab) &&
            std::memcmp(next.data(), logits.data() + vocab, sizeof(float) * vocab) == 0);
    }
  }
}

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: %s /path/to/libcrucible_inkling2_host.so\n", argv[0]);
    return 2;
  }
  void* handle = ::dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
  if (!handle) {
    std::fprintf(stderr, "dlopen failed: %s\n", ::dlerror());
    return 1;
  }
  auto entry = reinterpret_cast<crucible_plugin_v1_fn>(::dlsym(handle, CRUCIBLE_PLUGIN_ENTRY_SYMBOL));
  CHECK(entry != nullptr);
  if (!entry) return 1;

  // Fail-closed ABI checks.
  CHECK(entry(nullptr) == CRUCIBLE_E_INVALID_ARGUMENT);
  crucible_plugin_v1_t bad{};
  bad.struct_size = sizeof(crucible_plugin_v1_t) - 8;
  CHECK(entry(&bad) == CRUCIBLE_E_ABI);

  crucible_plugin_v1_t p{};
  p.struct_size = sizeof(crucible_plugin_v1_t);
  CHECK(entry(&p) == CRUCIBLE_OK);
  CHECK(p.abi_version == CRUCIBLE_PLUGIN_ABI_VERSION);
  CHECK(p.family_name != nullptr && std::strcmp(p.family_name, CRUCIBLE_PLUGIN_FAMILY_INKLING2) == 0);
  CHECK(p.c_abi_version != nullptr && p.c_abi_version() == CRUCIBLE_ABI_VERSION);
  CHECK(p.last_error != nullptr && p.engine_load != nullptr && p.serve_start != nullptr);

  const fs::path tmp = fs::temp_directory_path() / ("crucible_inkling2_plugin_" + std::to_string(::getpid()));
  fs::remove_all(tmp);
  fs::create_directories(tmp);

  if (argc == 3 && std::string_view(argv[2]) == "--gpu") {
    const auto expanded = RunMixedBatch(p, tmp / "expanded", Experts::Expanded);
    const auto packed = RunMixedBatch(p, tmp / "packed", Experts::Nvfp4);
    CHECK(packed == expanded);
  }
  // Non-Inkling2 checkpoint fails closed with CRUCIBLE_E_CONFIG.
  const fs::path wrong_dir = tmp / "not_inkling2";
  fs::create_directories(wrong_dir);
  {
    std::ofstream f(wrong_dir / "config.json");
    f << R"({"model_type": "qwen3_next"})";
  }
  {
    crucible_load_cfg_t cfg{};
    cfg.struct_size = sizeof(cfg);
    const std::string wrong_s = wrong_dir.string();
    cfg.checkpoint = wrong_s.c_str();
    cfg.context = 32;
    crucible_engine_t* eng = nullptr;
    CHECK(p.engine_load(&cfg, &eng) == CRUCIBLE_E_CONFIG);
    CHECK(eng == nullptr);
    char err[256] = {};
    CHECK(p.last_error(err, sizeof(err)) > 0);
  }

  // H4 regression: out-of-int32 JSON integers in config.json fail closed with CRUCIBLE_E_CONFIG.
  const fs::path trunc_dir = tmp / "trunc_cfg";
  fs::create_directories(trunc_dir);
  {
    std::ofstream f(trunc_dir / "config.json");
    f << R"({"model_type":"inkling2_loop","text_config":{"hidden_size":4294967328,"num_hidden_layers":8}})";
  }
  {
    crucible_load_cfg_t cfg{};
    cfg.struct_size = sizeof(cfg);
    const std::string s = trunc_dir.string();
    cfg.checkpoint = s.c_str();
    cfg.context = 32;
    crucible_engine_t* eng = nullptr;
    CHECK(p.engine_load(&cfg, &eng) == CRUCIBLE_E_CONFIG);
    CHECK(eng == nullptr);
  }

  // Valid dense kInkling2Tiny checkpoint loads, reports EngineInfo, creates a session, and serves batch-v1.
  const fs::path tiny_dir = tmp / "inkling2_tiny";
  WriteSyntheticTinyCheckpoint(tiny_dir);
  const std::string tiny_s = tiny_dir.string();
  TestPrefillScheduling(p, tiny_s);
  TestServeCacheFlag(p, tiny_s);

  // H2 + M2 regressions: negative --ctx, trailing garbage, missing flag value, and --streams > 8 fail closed.
  {
    const std::vector<std::vector<const char*>> bad_args_cases = {
        {"--ctx", "-5", "--streams", "2"},
        {"--ctx", "0", "--streams", "2"},
        {"--ctx", "32abc", "--streams", "2"},
        {"--conversation-cache-mib", "-1"},
        {"--conversation-cache-mib", "64MiB"},
        {"--conversation-cache-mib"},
        {"--streams", "9", "--ctx", "32"},
        {"--streams", "2", "--ctx"},
        {"--streams", "2", "--dflash"},
        {"--streams", "2", "--dflash", ""},
        {"--streams", "2", "--dflash", "--ctx"},
        {"--streams", "2", "--dflash", "draft", "--dflash", "draft"},
        // R1-L1 regressions: --short-streams must be strictly below --streams, --short-ctx requires --short-streams > 0
        // and must be strictly below --ctx.
        {"--streams", "2", "--short-streams", "2", "--short-ctx", "16", "--ctx", "32"},
        {"--streams", "2", "--short-streams", "0", "--short-ctx", "16", "--ctx", "32"},
        {"--streams", "2", "--short-streams", "1", "--short-ctx", "32", "--ctx", "32"},
        {"--streams", "2", "--stream", "1"},
        {"--streams", "2", "--dflash-adaptive"},
    };
    for (const auto& a : bad_args_cases) {
      crucible_serve_cfg_t scfg{};
      scfg.struct_size = sizeof(scfg);
      scfg.checkpoint = tiny_s.c_str();
      scfg.args = a.data();
      scfg.n_args = a.size();
      std::vector<std::string> lines;
      crucible_serve_t* srv = nullptr;
      int32_t exit_code = 0;
      CHECK(p.serve_start(&scfg, &CollectLine, &lines, &srv, &exit_code) == CRUCIBLE_E_INVALID_ARGUMENT);
      CHECK(srv == nullptr);
      CHECK(exit_code == 2);
    }
  }

  // H5 + M2 regressions: atomic Step() and fail-closed interleaved Prefill on Inkling2HostSession.
  {
    crucible::ffi::LoadConfig lc;
    lc.checkpoint = tiny_s;
    lc.context = 32;
    lc.prefill_rows = 0;
    crucible::ffi::inkling2::Inkling2HostEngine eng(lc);
    CHECK(eng.Info().prefill_rows == 256);
    CHECK(crucible::ffi::inkling2::PrefillRows(0, false) == 2048);
    CHECK(crucible::ffi::inkling2::PrefillRows(128, false) == 128);
    crucible::ffi::SessionConfig sc;
    sc.slots = 2;
    auto sess = eng.CreateSession(sc);
    crucible::ffi::OpenRequest r1;
    r1.ids = {3, 5, 7};
    r1.max_tokens = 2;
    crucible::ffi::OpenRequest r2;
    r2.ids = {4, 6};
    r2.max_tokens = 2;
    sess->Open(1, r1);
    sess->Open(2, r2);
    // M2: non-empty decoders in Prefill must fail closed.
    bool saw_interleave_err = false;
    try {
      sess->Prefill(1, {2}, 1, {});
    } catch (const crucible::ffi::Failure& f) {
      saw_interleave_err = (f.Status() == CRUCIBLE_E_INVALID_ARGUMENT);
    }
    CHECK(saw_interleave_err);
    // Prefill request 1 cleanly, leaving request 2 unprefilled.
    auto ev1 = sess->Prefill(1, {}, 0, {});
    CHECK(!ev1.empty() && ev1[0].kind == CRUCIBLE_EVENT_TOKEN);
    // H5: Step({1, 2}) must fail atomically WITHOUT advancing or erasing request 1!
    bool saw_step_err = false;
    try {
      sess->Step({1, 2});
    } catch (const crucible::ffi::Failure& f) {
      saw_step_err = (f.Status() == CRUCIBLE_E_INVALID_ARGUMENT);
    }
    CHECK(saw_step_err);
    CHECK(!sess->Poisoned());
    // Request 1 must still be alive and complete cleanly on Step({1}).
    auto ev_after = sess->Step({1});
    CHECK(ev_after.size() == 2 && ev_after[0].kind == CRUCIBLE_EVENT_TOKEN && ev_after[1].kind == CRUCIBLE_EVENT_DONE);
  }

  // R1-H2 + R1-M1 regressions: per-slot KV context sizing (short slots allocate slot_context, not full context)
  // and mid-forward exception poisoning in Inkling2HostSession.
  {
    st::Checkpoint ck(tiny_s);
    crucible::inkling2::Inkling2Weights w = crucible::inkling2::LoadDenseWeights(ck, kInkling2Tiny);
    std::vector<float> logits_buf;
    crucible::ffi::inkling2::Inkling2HostSession hs(w, /*slots=*/2, /*context=*/32, &logits_buf);

    crucible::ffi::OpenRequest short_req;
    short_req.ids = {3, 5, 7};
    short_req.max_tokens = 2;
    short_req.slot_context = 12;
    auto opened = hs.Open(10, short_req);
    CHECK(opened.size() == 1 && opened[0].slot_context == 12);
    CHECK(hs.ActiveSlotMaxContext(10) == 12);
    auto pref = hs.Prefill(10, {}, 0, {});
    CHECK(pref.size() == 1 && pref[0].slot_context == 12);
    auto done = hs.Step({10});
    CHECK(done.size() == 2 && done[1].kind == CRUCIBLE_EVENT_DONE && done[1].slot_context == 12);

    // Request exceeding its own short slot_context fails closed, as do out-of-range slot_context values.
    for (int bad_sc : {-1, 33}) {
      crucible::ffi::OpenRequest bad_req = short_req;
      bad_req.slot_context = bad_sc;
      bool threw = false;
      try {
        (void)hs.Open(11, bad_req);
      } catch (const crucible::ffi::Failure& f) {
        threw = (f.Status() == CRUCIBLE_E_INVALID_ARGUMENT);
      }
      CHECK(threw);
    }
    crucible::ffi::OpenRequest too_long;
    too_long.ids.assign(11, 3);
    too_long.max_tokens = 3;  // need = 13 > slot_context 12
    too_long.slot_context = 12;
    bool saw_too_long = false;
    try {
      (void)hs.Open(12, too_long);
    } catch (const crucible::ffi::Failure& f) {
      saw_too_long = (f.Status() == CRUCIBLE_E_INVALID_ARGUMENT);
    }
    CHECK(saw_too_long);
    CHECK(!hs.Poisoned());

    // R1-M1: exception thrown INSIDE ForwardTokens (before return) must poison the session on both Prefill and Step.
    {
      crucible::inkling2::Inkling2Weights broken_w = w;
      crucible::ffi::inkling2::Inkling2HostSession broken_sess(broken_w, /*slots=*/1, /*context=*/32, &logits_buf);
      crucible::ffi::OpenRequest r_fail;
      r_fail.ids = {3, 5};
      r_fail.max_tokens = 2;
      (void)broken_sess.Open(20, r_fail);
      broken_w.geom.hidden = 0;  // forces throw INSIDE ForwardTokens before it returns
      bool saw_prefill_err = false;
      try {
        (void)broken_sess.Prefill(20, {}, 0, {});
      } catch (const std::invalid_argument&) {
        saw_prefill_err = true;
      }
      CHECK(saw_prefill_err);
      CHECK(broken_sess.Poisoned());
    }
    {
      crucible::inkling2::Inkling2Weights broken_w = w;
      crucible::ffi::inkling2::Inkling2HostSession broken_sess(broken_w, /*slots=*/1, /*context=*/32, &logits_buf);
      crucible::ffi::OpenRequest r_fail;
      r_fail.ids = {3, 5};
      r_fail.max_tokens = 3;
      (void)broken_sess.Open(21, r_fail);
      (void)broken_sess.Prefill(21, {}, 0, {});
      broken_w.geom.hidden = 0;  // forces throw INSIDE ForwardTokens during Step
      bool saw_step_err = false;
      try {
        (void)broken_sess.Step({21});
      } catch (const std::invalid_argument&) {
        saw_step_err = true;
      }
      CHECK(saw_step_err);
      CHECK(broken_sess.Poisoned());
    }
  }

  {
    crucible_load_cfg_t cfg{};
    cfg.struct_size = sizeof(cfg);
    cfg.checkpoint = tiny_s.c_str();
    cfg.context = 32;
    crucible_engine_t* eng = nullptr;
    CHECK(p.engine_load(&cfg, &eng) == CRUCIBLE_OK);
    CHECK(eng != nullptr);

    crucible_engine_info_t info{};
    info.struct_size = sizeof(info);
    CHECK(p.engine_get_info(eng, &info) == CRUCIBLE_OK);
    CHECK(info.vocab == kInkling2Tiny.unpadded_vocab);
    CHECK(info.context == 32);
    CHECK(info.layers == kInkling2Tiny.layers);
    CHECK(info.hidden == kInkling2Tiny.hidden);
    CHECK(info.eos == kInkling2Tiny.eos);
    CHECK(info.is_fake == 0);

    crucible_session_cfg_t scfg{};
    scfg.struct_size = sizeof(scfg);
    scfg.slots = 2;
    crucible_session_t* sess = nullptr;
    CHECK(p.session_create(eng, &scfg, &sess) == CRUCIBLE_OK);
    CHECK(sess != nullptr);

    crucible_session_info_t sinfo{};
    sinfo.struct_size = sizeof(sinfo);
    CHECK(p.session_get_info(sess, &sinfo) == CRUCIBLE_OK);
    CHECK(sinfo.slots == 2);
    CHECK(sinfo.context == 32);

    CHECK(p.session_free(sess) == CRUCIBLE_OK);
    CHECK(p.engine_free(eng) == CRUCIBLE_OK);
  }

  // Serve line (H2 batch-v1 compliance): ready with prefill_rows/slot_contexts/ping -> {"op":"ping"} -> batch_end.
  {
    const char* args[] = {"--ctx", "32", "--streams", "2", "--prefill", "128"};
    crucible_serve_cfg_t scfg{};
    scfg.struct_size = sizeof(scfg);
    scfg.checkpoint = tiny_s.c_str();
    scfg.args = args;
    scfg.n_args = 6;
    std::vector<std::string> lines;
    crucible_serve_t* srv = nullptr;
    int32_t exit_code = -1;
    CHECK(p.serve_start(&scfg, &CollectLine, &lines, &srv, &exit_code) == CRUCIBLE_OK);
    CHECK(srv != nullptr);
    CHECK(exit_code == 0);
    CHECK(!lines.empty());
    if (!lines.empty()) {
      CHECK(lines[0].find("\"family\":\"inkling2\"") != std::string::npos);
      CHECK(lines[0].find("\"prefill_rows\":128") != std::string::npos);
      CHECK(lines[0].find("\"output_sampling\":1") != std::string::npos);
      CHECK(lines[0].find("\"tool_sampling\":1") != std::string::npos);
      CHECK(lines[0].find("\"thinking_dry\"") == std::string::npos);
      CHECK(lines[0].find("\"think_moe_top_k_max\":4") != std::string::npos);
      CHECK(lines[0].find("\"slot_contexts\":[32,32]") != std::string::npos);
      CHECK(lines[0].find("\"ping\":true") != std::string::npos);
      CHECK(lines[0].find("\"line_bytes\":") != std::string::npos);
    }

    const std::string ping = R"({"op":"ping"})";
    CHECK(p.serve_command(srv, ping.data(), ping.size()) == CRUCIBLE_OK);
    CHECK(lines.size() == 2 && lines[1].find("\"event\":\"batch_end\"") != std::string::npos &&
          lines[1].find("\"op\":\"ping\"") != std::string::npos);

    // Phase 3B: full batch-v1 streaming generation (open -> prefill -> step -> done) + oracle parity.
    crucible::inkling2::Inkling2Weights tiny_w;
    {
      st::Checkpoint ck(tiny_s);
      tiny_w = crucible::inkling2::LoadDenseWeights(ck, kInkling2Tiny);
    }
    TestPhaseRouting(tiny_w);
    crucible::inkling2::Inkling2State oracle_st(kInkling2Tiny, 32);
    const std::vector<int> prompt = {3, 5, 7};
    auto oracle_logits = crucible::inkling2::ForwardTokens(tiny_w, prompt, &oracle_st, false);
    const int vocab = kInkling2Tiny.unpadded_vocab;
    auto greedy_of = [&](const float* row) {
      int best = 0;
      float bv = -std::numeric_limits<float>::infinity();
      for (int i = 0; i < vocab; ++i) {
        if (row[i] > bv) {
          bv = row[i];
          best = i;
        }
      }
      return best;
    };
    const int exp_t0 = greedy_of(oracle_logits.data() + 2 * size_t(vocab));
    auto oracle_step1 = crucible::inkling2::ForwardTokens(tiny_w, std::vector<int>{exp_t0}, &oracle_st, false);
    const int exp_t1 = greedy_of(oracle_step1.data());
    auto oracle_step2 = crucible::inkling2::ForwardTokens(tiny_w, std::vector<int>{exp_t1}, &oracle_st, false);
    const int exp_t2 = greedy_of(oracle_step2.data());

    // Recoverable bad open must NOT poison the serve loop.
    const size_t before_bad = lines.size();
    const std::string bad_open =
        R"({"op":"open","request_id":99,"request":{"ids":[3,5],"max_tokens":2,"spec":0,"temperature":-1.0}})";
    CHECK(p.serve_command(srv, bad_open.data(), bad_open.size()) == CRUCIBLE_OK);
    CHECK(lines.size() == before_bad + 2);
    if (lines.size() >= before_bad + 2) {
      CHECK(lines[before_bad].find("\"event\":\"error\"") != std::string::npos);
      CHECK(lines[before_bad].find("\"recoverable\":true") != std::string::npos);
      CHECK(lines[before_bad + 1].find("\"event\":\"batch_end\"") != std::string::npos);
      CHECK(lines[before_bad + 1].find("\"op\":\"open\"") != std::string::npos);
    }

    // Valid open -> prefill -> step -> verify_step -> done (exact match with CPU oracle).
    const size_t before_open = lines.size();
    const std::string open1 =
        R"({"op":"open","request_id":1,"request":{"ids":[3,5,7],"max_tokens":3,"spec":0,"stop_ids":[],"temperature":0,"top_k":0,"top_p":1,"min_p":0,"seed":42,"cache_control":"auto","cache_prefix_tokens":0,"draft_q":0.0,"draft_head":"none","mtp_prefix":0}})";
    CHECK(p.serve_command(srv, open1.data(), open1.size()) == CRUCIBLE_OK);
    CHECK(lines.size() == before_open + 2);
    if (lines.size() >= before_open + 2) {
      CHECK(lines[before_open].find("\"event\":\"opened\"") != std::string::npos);
      CHECK(lines[before_open].find("\"request_id\":1") != std::string::npos);
      CHECK(lines[before_open].find("\"slot_generation\":1") != std::string::npos);
      CHECK(lines[before_open].find("\"slot_context\":32") != std::string::npos);
      CHECK(lines[before_open + 1].find("\"event\":\"batch_end\"") != std::string::npos);
    }

    const size_t before_prefill = lines.size();
    const std::string prefill1 = R"({"op":"prefill","request_id":1})";
    CHECK(p.serve_command(srv, prefill1.data(), prefill1.size()) == CRUCIBLE_OK);
    CHECK(lines.size() == before_prefill + 2);
    if (lines.size() >= before_prefill + 2) {
      CHECK(lines[before_prefill].find("\"event\":\"token\"") != std::string::npos);
      CHECK(lines[before_prefill].find("\"id\":" + std::to_string(exp_t0)) != std::string::npos);
      CHECK(lines[before_prefill + 1].find("\"cursor\":3") != std::string::npos);
    }

    const size_t before_step1 = lines.size();
    const std::string step1 = R"({"op":"step","request_ids":[1]})";
    CHECK(p.serve_command(srv, step1.data(), step1.size()) == CRUCIBLE_OK);
    CHECK(lines.size() == before_step1 + 2);
    if (lines.size() >= before_step1 + 2) {
      CHECK(lines[before_step1].find("\"event\":\"token\"") != std::string::npos);
      CHECK(lines[before_step1].find("\"id\":" + std::to_string(exp_t1)) != std::string::npos);
    }

    const size_t before_step2 = lines.size();
    const std::string step2 = R"({"op":"verify_step","request_ids":[1]})";
    CHECK(p.serve_command(srv, step2.data(), step2.size()) == CRUCIBLE_OK);
    CHECK(lines.size() == before_step2 + 3);
    if (lines.size() >= before_step2 + 3) {
      CHECK(lines[before_step2].find("\"event\":\"token\"") != std::string::npos);
      CHECK(lines[before_step2].find("\"id\":" + std::to_string(exp_t2)) != std::string::npos);
      CHECK(lines[before_step2 + 1].find("\"event\":\"done\"") != std::string::npos);
      CHECK(lines[before_step2 + 1].find("\"prompt_tokens\":3") != std::string::npos);
      CHECK(lines[before_step2 + 1].find("\"completion_tokens\":3") != std::string::npos);
      CHECK(lines[before_step2 + 1].find("\"finish_reason\":\"length\"") != std::string::npos);
    }

    // Open + close cancels cleanly and frees the slot.
    const std::string open2 =
        R"({"op":"open","request_id":2,"request":{"ids":[4,6],"max_tokens":2,"spec":0,"stop_ids":[],"temperature":0.8,"top_k":8,"top_p":0.95,"min_p":0.05,"seed":123}})";
    CHECK(p.serve_command(srv, open2.data(), open2.size()) == CRUCIBLE_OK);
    const size_t before_close = lines.size();
    const std::string close2 = R"({"op":"close","request_id":2})";
    CHECK(p.serve_command(srv, close2.data(), close2.size()) == CRUCIBLE_OK);
    CHECK(lines.size() == before_close + 1 && lines[before_close].find("\"op\":\"close\"") != std::string::npos);

    // Sampled determinism (temperature > 0, top_k, top_p, min_p, seed, penalties) matches crucible::sampling::Draw.
    const size_t before_samp = lines.size();
    const std::string open3 =
        R"({"op":"open","request_id":3,"request":{"ids":[3,5,7],"max_tokens":2,"spec":0,"stop_ids":[],"temperature":1.2,"top_k":10,"top_p":0.9,"min_p":0.02,"seed":7777,"repetition_penalty":1.25,"frequency_penalty":0.3,"presence_penalty":0.2}})";
    CHECK(p.serve_command(srv, open3.data(), open3.size()) == CRUCIBLE_OK);
    CHECK(p.serve_command(srv, R"({"op":"prefill","request_id":3})", 31) == CRUCIBLE_OK);
    CHECK(p.serve_command(srv, R"({"op":"spec_step","request_id":3})", 33) == CRUCIBLE_OK);

    crucible::sampling::Options exp_opt;
    exp_opt.temperature = 1.2;
    exp_opt.top_k = 10;
    exp_opt.top_p = 0.9;
    exp_opt.min_p = 0.02;
    exp_opt.seed = 7777;
    exp_opt.repetition_penalty = 1.25;
    exp_opt.frequency_penalty = 0.3;
    exp_opt.presence_penalty = 0.2;
    crucible::sampling::PenaltyHistory exp_pen = crucible::sampling::RequestPenalties(prompt, exp_opt, vocab);
    crucible::inkling2::Inkling2State samp_st(kInkling2Tiny, 32);
    auto samp_l0 = crucible::inkling2::ForwardTokens(tiny_w, prompt, &samp_st, false);
    const int samp_t0 = crucible::sampling::Draw(
        std::span<const float>(samp_l0.data() + 2 * size_t(vocab), size_t(vocab)), exp_opt, exp_pen, 3);
    exp_pen.Add(samp_t0);
    auto samp_l1 = crucible::inkling2::ForwardTokens(tiny_w, std::vector<int>{samp_t0}, &samp_st, false);
    const int samp_t1 = crucible::sampling::Draw(
        std::span<const float>(samp_l1.data(), size_t(vocab)), exp_opt, exp_pen, 4);
    // Lines emitted for request 3: opened, batch_end, token(t0), batch_end, token(t1), done, batch_end.
    CHECK(lines.size() == before_samp + 7);
    if (lines.size() >= before_samp + 7) {
      CHECK(lines[before_samp + 2].find("\"id\":" + std::to_string(samp_t0)) != std::string::npos);
      CHECK(lines[before_samp + 4].find("\"id\":" + std::to_string(samp_t1)) != std::string::npos);
      CHECK(lines[before_samp + 5].find("\"event\":\"done\"") != std::string::npos);
    }

    const size_t before_shut = lines.size();
    const std::string shut = R"({"op":"shutdown"})";
    CHECK(p.serve_command(srv, shut.data(), shut.size()) == CRUCIBLE_OK);
    CHECK(lines.size() == before_shut + 1 && lines[before_shut].find("\"op\":\"shutdown\"") != std::string::npos);
    // The loop has ended: a later command is refused, not run without a line. A malformed one gets the same status.
    CHECK(p.serve_command(srv, "{\n}", 3) == CRUCIBLE_E_POISONED);
    CHECK(p.serve_command(srv, shut.data(), shut.size()) == CRUCIBLE_E_POISONED);
    CHECK(lines.size() == before_shut + 1);

    int32_t stop_code = -1;
    CHECK(p.serve_stop(srv, &stop_code) == CRUCIBLE_OK);
    CHECK(stop_code == 0);
  }

  // Indexed drafts and standalone sidecars must both produce proposals. The batch-v1 test
  // proves 100% bit-exact token parity between spec=0 and spec=3 for both greedy and seeded sampled generation,
  // and emits draft_proposed/draft_accepted/spec_steps on done.
  for (bool indexed : {false, true}) {
    const fs::path mtp_dir = tmp / (indexed ? "inkling2_indexed_mtp" : "inkling2_tiny_mtp");
    WriteSyntheticTinyCheckpoint(mtp_dir);
    WriteSyntheticTinyMtpSidecar(mtp_dir, false, false, indexed);
    const std::string mtp_s = mtp_dir.string();

    const char* args[] = {"--ctx", "64", "--streams", "2", "--prefill", "16"};
    crucible_serve_cfg_t scfg{};
    scfg.struct_size = sizeof(scfg);
    scfg.checkpoint = mtp_s.c_str();
    scfg.args = args;
    scfg.n_args = 6;
    std::vector<std::string> lines;
    crucible_serve_t* srv = nullptr;
    int32_t exit_code = -1;
    CHECK(p.serve_start(&scfg, &CollectLine, &lines, &srv, &exit_code) == CRUCIBLE_OK);
    CHECK(srv != nullptr);

    auto run_serve_req = [&](int req_id, int spec, double temp, uint64_t seed, double rep_pen,
                             std::string* done_line_out, std::string phases = {}) -> std::vector<int> {
      std::vector<int> toks;
      const std::string open_cmd =
          std::string(R"({"op":"open","request_id":)") + std::to_string(req_id) +
          R"(,"request":{"ids":[3,5,7,9],"max_tokens":10,"spec":)" + std::to_string(spec) +
          R"(,"stop_ids":[],"temperature":)" + std::to_string(temp) +
          R"(,"top_k":10,"top_p":0.9,"min_p":0.02,"seed":)" + std::to_string(seed) +
          R"(,"repetition_penalty":)" + std::to_string(rep_pen) + phases + R"(}})";
      const size_t opened = lines.size();
      CHECK(p.serve_command(srv, open_cmd.data(), open_cmd.size()) == CRUCIBLE_OK);
      const bool accepted = lines.size() > opened && lines[opened].find("\"event\":\"opened\"") != std::string::npos;
      CHECK(accepted);
      if (!accepted) return {};

      size_t cursor = lines.size();
      const std::string pref_cmd = std::string(R"({"op":"prefill","request_id":)") + std::to_string(req_id) + "}";
      CHECK(p.serve_command(srv, pref_cmd.data(), pref_cmd.size()) == CRUCIBLE_OK);
      bool finished = false;
      auto harvest = [&]() {
        for (; cursor < lines.size(); ++cursor) {
          const std::string& ln = lines[cursor];
          if (ln.find("\"event\":\"token\"") != std::string::npos) {
            const size_t pos = ln.find("\"id\":");
            if (pos != std::string::npos) toks.push_back(std::stoi(ln.substr(pos + 5)));
          } else if (ln.find("\"event\":\"done\"") != std::string::npos) {
            finished = true;
            if (done_line_out) *done_line_out = ln;
          }
        }
      };
      harvest();
      int guard = 0;
      while (!finished && ++guard < 32) {
        const std::string step_cmd =
            spec > 0 ? (std::string(R"({"op":"verify_step","request_ids":[)") + std::to_string(req_id) + "]}")
                     : (std::string(R"({"op":"step","request_ids":[)") + std::to_string(req_id) + "]}");
        CHECK(p.serve_command(srv, step_cmd.data(), step_cmd.size()) == CRUCIBLE_OK);
        harvest();
      }
      CHECK(finished);
      return toks;
    };

    std::string done_g0, done_g3, done_s0, done_s3;
    const std::vector<int> g0 = run_serve_req(101, 0, 0.0, 42, 1.0, &done_g0);
    const std::vector<int> g3 = run_serve_req(102, 3, 0.0, 42, 1.0, &done_g3);
    CHECK(g0.size() == 10 && g0 == g3);
    const std::string proposed = "\"draft_proposed\":";
    const auto pos = done_g3.find(proposed);
    CHECK(pos != std::string::npos && std::stoi(done_g3.substr(pos + proposed.size())) > 0);
    CHECK(done_g3.find("\"draft_accepted\":") != std::string::npos);
    CHECK(done_g3.find("\"spec_steps\":") != std::string::npos);

    const std::vector<int> s0 = run_serve_req(103, 0, 1.1, 777, 1.25, &done_s0);
    const std::vector<int> s3 = run_serve_req(104, 3, 1.1, 777, 1.25, &done_s3);
    CHECK(s0.size() == 10 && s0 == s3);
    CHECK(done_s3.find("\"draft_proposed\":") != std::string::npos);

    // The first three draws define distinct delimiters. The tool penalty must count both
    // earlier phases. Compare ordinary and speculative requests with independent serial draws.
    {
      st::Checkpoint ck(mtp_s);
      const auto w = LoadDenseWeights(ck, kInkling2Tiny);
      const std::vector<int> prompt = {3, 5, 7, 9};
      const int vocab = w.geom.unpadded_vocab;
      bool covered = false;
      for (int seed = 1; seed <= 64 && !covered; ++seed) {
        crucible::sampling::Options base;
        base.seed = seed;
        base.top_k = 10;
        base.top_p = 0.9;
        base.min_p = 0.02;
        auto output = base;
        output.temperature = 1.1;
        auto tool = output;
        tool.temperature = 0;
        tool.presence_penalty = 2;
        auto history = crucible::sampling::RequestPenalties(prompt, tool, vocab);
        Inkling2State state(w.geom, 64);
        std::vector<int> expected;
        bool in_tool = false;
        int calls = 0;
        for (int i = 0; i < 10; ++i) {
          const auto logits = ForwardTokens(w, i == 0 ? prompt : std::vector<int>{expected.back()}, &state);
          const auto& opts = i == 0 ? base : in_tool ? tool : output;
          const int tok = crucible::sampling::Draw(std::span(logits).last(vocab), opts, history, prompt.size() + i);
          history.Add(tok);
          expected.push_back(tok);
          if (!in_tool && i >= 1 && tok == expected[1]) {
            in_tool = true;
            ++calls;
          } else if (in_tool && i >= 2 && tok == expected[2]) {
            in_tool = false;
          }
        }
        if (calls < 2 || expected[0] == expected[1] || expected[0] == expected[2] || expected[1] == expected[2]) {
          continue;
        }
        const std::string phases =
            R"(,"in_thinking":1,"output_sampling":{"temperature":1.1},)"
            R"("tool_sampling":{"temperature":0,"presence_penalty":2},"think_end_id":)" + std::to_string(expected[0]) +
            R"(,"tool_start_id":)" + std::to_string(expected[1]) + R"(,"tool_end_id":)" + std::to_string(expected[2]);
        std::string done;
        CHECK(run_serve_req(105, 0, 0.0, seed, 1.0, nullptr, phases) == expected);
        CHECK(run_serve_req(106, 3, 0.0, seed, 1.0, &done, phases) == expected);
        CHECK(done.find(proposed) != std::string::npos);
        covered = true;
      }
      CHECK(covered);
    }

    // Phase 4A R1-H1 regression: out-of-range OpenRequest::spec (-1 or > kInkling2MaxSpecDrafts) must fail closed
    // as a recoverable error on Open without poisoning active co-tenant streams!
    {
      const std::string open_good =
          R"({"op":"open","request_id":201,"request":{"ids":[3,5,7],"max_tokens":2,"spec":0}})";
      CHECK(p.serve_command(srv, open_good.data(), open_good.size()) == CRUCIBLE_OK);
      const std::string pref_201 = R"({"op":"prefill","request_id":201})";
      CHECK(p.serve_command(srv, pref_201.data(), pref_201.size()) == CRUCIBLE_OK);

      for (int bad_spec : {-1, crucible::inkling2::kInkling2MaxSpecDrafts + 1}) {
        const size_t before_bad = lines.size();
        const std::string open_bad =
            std::string(R"({"op":"open","request_id":202,"request":{"ids":[3,5],"max_tokens":3,"spec":)") +
            std::to_string(bad_spec) + "}}";
        CHECK(p.serve_command(srv, open_bad.data(), open_bad.size()) == CRUCIBLE_OK);
        CHECK(lines.size() == before_bad + 2);
        if (lines.size() >= before_bad + 2) {
          CHECK(lines[before_bad].find("\"event\":\"error\"") != std::string::npos);
          CHECK(lines[before_bad].find("\"recoverable\":true") != std::string::npos);
        }
      }
      for (const auto* fields : {R"("think_moe_top_k":5,"in_thinking":1,"think_end_id":8)",
                                 R"("output_sampling":{"top_k":41})",
                                 R"("tool_sampling":{"min_p":1.2},"tool_start_id":1,"tool_end_id":2)"}) {
        const auto bad = std::string(R"({"op":"open","request_id":202,"request":{"ids":[3],"max_tokens":1,)") +
                         fields + "}}";
        const auto before = lines.size();
        CHECK(p.serve_command(srv, bad.data(), bad.size()) == CRUCIBLE_OK);
        CHECK(lines.size() == before + 2 && lines[before].find("\"recoverable\":true") != std::string::npos);
      }
      // Co-tenant stream 201 must still complete cleanly (session NOT poisoned!).
      const size_t before_finish = lines.size();
      const std::string step_201 = R"({"op":"step","request_ids":[201]})";
      CHECK(p.serve_command(srv, step_201.data(), step_201.size()) == CRUCIBLE_OK);
      bool saw_done_201 = false;
      for (size_t i = before_finish; i < lines.size(); ++i) {
        if (lines[i].find("\"event\":\"done\"") != std::string::npos &&
            lines[i].find("\"request_id\":201") != std::string::npos) {
          saw_done_201 = true;
        }
      }
      CHECK(saw_done_201);
    }

    int32_t stop_code = -1;
    CHECK(p.serve_stop(srv, &stop_code) == CRUCIBLE_OK);
    CHECK(stop_code == 0);

    // Phase 4A R1-H1 + R1-H2 direct C++ session/engine regressions (co-tenant survival + CopyLogits INT_MAX overflow).
    {
      crucible::ffi::LoadConfig lc;
      lc.checkpoint = mtp_s;
      lc.context = 64;
      crucible::ffi::inkling2::Inkling2HostEngine eng(lc);
      crucible::ffi::SessionConfig sc;
      sc.slots = 2;
      auto sess = eng.CreateSession(sc);

      crucible::ffi::OpenRequest r_ok;
      r_ok.ids = {3, 5, 7};
      r_ok.max_tokens = 2;
      r_ok.spec = 0;
      (void)sess->Open(1, r_ok);
      (void)sess->Prefill(1, {}, 0, {});

      for (int bad_spec : {-1, crucible::inkling2::kInkling2MaxSpecDrafts + 1}) {
        crucible::ffi::OpenRequest r_bad = r_ok;
        r_bad.spec = bad_spec;
        bool saw_invalid = false;
        try {
          (void)sess->Open(2, r_bad);
        } catch (const crucible::ffi::Failure& f) {
          saw_invalid = (f.Status() == CRUCIBLE_E_INVALID_ARGUMENT);
        }
        CHECK(saw_invalid);
      }
      // Direct callers can bypass the JSON parser. Reject invalid phases before any slot changes.
      auto refused = [&](crucible::ffi::OpenRequest request) {
        try {
          (void)sess->Open(2, request);
          sess->Close(2);
          return false;
        } catch (const crucible::ffi::Failure& f) {
          return f.Status() == CRUCIBLE_E_INVALID_ARGUMENT;
        }
      };
      auto invalid = r_ok;
      invalid.phases.in_thinking = true;
      invalid.phases.think_end_id = 6;
      invalid.phases.think_moe_top_k = 5;
      CHECK(refused(invalid));
      invalid.phases.think_moe_top_k = 4;
      invalid.phases.output_sampling.emplace().temperature = -1;
      CHECK(refused(invalid));
      CHECK(!sess->Poisoned());
      auto ev_ok = sess->Step({1});
      CHECK(ev_ok.size() == 2 && ev_ok[1].kind == CRUCIBLE_EVENT_DONE);

      // R1-H2: CopyLogits(INT_MAX, 1, ...) must fail closed without signed overflow UB.
      float dummy = 0.0f;
      bool saw_oob = false;
      try {
        eng.CopyLogits(std::numeric_limits<int>::max(), 1, &dummy);
      } catch (const crucible::ffi::Failure& f) {
        saw_oob = (f.Status() == CRUCIBLE_E_INVALID_ARGUMENT);
      }
      CHECK(saw_oob);
    }

    // Phase 4A R1-M3 regression: FormatBatchEventJson must never truncate large 64-bit done + draft JSON lines.
    {
      crucible::ffi::Event big_done;
      big_done.kind = CRUCIBLE_EVENT_DONE;
      big_done.request_id = std::numeric_limits<uint64_t>::max();
      big_done.slot_generation = std::numeric_limits<uint64_t>::max();
      big_done.prompt_tokens = std::numeric_limits<uint64_t>::max();
      big_done.completion_tokens = std::numeric_limits<uint64_t>::max();
      big_done.cached_tokens = std::numeric_limits<uint64_t>::max() - 100u;
      big_done.slot_context = 1048576;
      big_done.prefill_seconds = 123456789.123456789;
      big_done.decode_seconds = 987654321.987654321;
      big_done.has_draft = true;
      big_done.draft_proposed = std::numeric_limits<int64_t>::max();
      big_done.draft_accepted = std::numeric_limits<int64_t>::max() - 1;
      big_done.draft_steps = std::numeric_limits<int64_t>::max();
      const std::string json = crucible::ffi::FormatPluginEventJson(big_done, big_done.slot_context);
      CHECK(json.size() > 512);
      CHECK(!json.empty() && json.back() == '}');
      CHECK(json.find("\"spec_steps\":9223372036854775807}") != std::string::npos);
    }

    // Corrupt/incompatible mtp_config alongside mtp.safetensors fails closed with CRUCIBLE_E_CONFIG.
    const fs::path bad_mtp_dir = tmp / (indexed ? "inkling2_indexed_bad_mtp" : "inkling2_tiny_bad_mtp");
    WriteSyntheticTinyCheckpoint(bad_mtp_dir);
    WriteSyntheticTinyMtpSidecar(bad_mtp_dir, true, false, indexed);
    const std::string bad_mtp_s = bad_mtp_dir.string();
    crucible_load_cfg_t bad_cfg{};
    bad_cfg.struct_size = sizeof(bad_cfg);
    bad_cfg.checkpoint = bad_mtp_s.c_str();
    bad_cfg.context = 32;
    crucible_engine_t* bad_eng = nullptr;
    CHECK(p.engine_load(&bad_cfg, &bad_eng) == CRUCIBLE_E_CONFIG);
    CHECK(bad_eng == nullptr);
    // Rebuild the target index so this case changes only the draft tensor shape.
    WriteSyntheticTinyCheckpoint(bad_mtp_dir);
    WriteSyntheticTinyMtpSidecar(bad_mtp_dir, false, true, indexed);
    CHECK(p.engine_load(&bad_cfg, &bad_eng) == CRUCIBLE_E_CONFIG);
    CHECK(bad_eng == nullptr);
  }

  fs::remove_all(tmp);
  ::dlclose(handle);
  if (g_failures != 0) {
    std::fprintf(stderr, "FAILED: %d assertions\n", g_failures);
    return 1;
  }
  std::printf("PASS: test_inkling2_plugin_abi\n");
  return 0;
}
