// CPU-only batch-v1 contract test. Link the bridge with this mock, not the model backend.
#include "../../engine/ffi/backend.h"
#include "../../engine/exl3/safetensors.h"
#include "../../engine/serve/serve_line.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <map>
#include <utility>

namespace {
using namespace crucible::ffi;

#define CHECK(condition)                                                           \
  do {                                                                             \
    if (!(condition)) {                                                            \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #condition);   \
      std::exit(1);                                                                \
    }                                                                              \
  } while (false)

// Keep the raw JSON values so the test distinguishes booleans, strings and numbers.
using Object = std::map<std::string, std::string>;
Object Fields(std::string_view line) {
  CHECK(line.find('\n') == line.npos && line.find('\0') == line.npos);
  st::Scanner s(line, "event", true);
  Object fields;
  s.Expect('{');
  while (!s.Peek('}')) {
    const auto key = s.Str();
    s.Expect(':');
    s.Ws();
    const size_t start = s.pos();
    s.Skip();
    CHECK(fields.emplace(key, line.substr(start, s.pos() - start)).second);
    s.Separator('}');
  }
  s.Expect('}');
  s.Finish();
  return fields;
}

struct Mock {
  LoadConfig load;
  SessionConfig config;
  struct Lease {
    OpenRequest request;
    uint64_t generation, cursor = 0, generated = 0;
    int proposed = 0, accepted = 0, draft_steps = 0;
    bool held = false;
  };
  std::map<uint64_t, Lease> active;
  int load_failure = 0, create_failure = 0, open_failure = 0;
  bool fail_after_open = false, prefill_error = false, poison_step = false, poison_reply = false;
  bool fatal_step = false, stale_token = false, bad_count = false;
  bool fail_settle = false, incomplete_context = false, ignore_stop = false, wrong_reason = false;
  bool poisoned = false, paged = true;
  int loads = 0, opens = 0, closes = 0, settles = 0, prefills = 0, steps = 0;
  uint64_t generation = 0, stale_id = 0;
  int batches = 0, draft_depth = 3, extra_leaves = 0, pass_rows_override = 0, full_pass_rows = 0, multi_part = 0;
  bool omit_last = false, early_token = false, ablate_request = false, pause_prefiller_in_part = false;
  bool append = true, omit_held = false, append_moves = false;
  int append_failure = 0, appends = 0, lifts = 0;
  bool fork = true, fork_eligible = true;
  uint64_t fork_from = 0;  // the donor of the last fork; 0: an ordinary open
  bool router_bias = false, route_dump = false;
};
// Each Rust integration test runs the plugin on a dedicated owner thread.
thread_local Mock mock;

class Session final : public SessionBackend {
 public:
  SessionInfo Info() const override {
    const int rows=mock.config.slots==1 && mock.load.context==(1<<20) ? 4096 : 256;
    const int pass = mock.pass_rows_override ? mock.pass_rows_override : (mock.load.context > 256 ? rows : 16);
    const int full = mock.full_pass_rows ? mock.full_pass_rows : pass;
    return {mock.config.slots, mock.load.context, pass, full};
  }
  bool Poisoned() const override { return mock.poisoned; }
  Events Open(uint64_t id, const OpenRequest& request) override {
    CHECK(id && !mock.active.contains(id) && mock.active.size() < size_t(mock.config.slots));
    ++mock.opens;
    mock.fork_from = 0;
    if (mock.open_failure) throw Failure(mock.open_failure, "cannot \"open\"\nthis request");
    mock.active.emplace(id, Mock::Lease{request, ++mock.generation});
    if (mock.fail_after_open) throw std::runtime_error("failure after slot assignment");
    return {Make(id, CRUCIBLE_EVENT_OPENED)};
  }
  bool SupportsFork() const override { return mock.fork; }
  Events OpenFork(uint64_t id, const OpenRequest& request, uint64_t donor) override {
    auto events = Open(id, request);
    mock.fork_from = donor;
    if (!mock.fork_eligible) return events;
    events[0].cached_tokens = mock.active.at(id).cursor = request.ids.size();
    return events;
  }
  bool SupportsAppend() const override { return mock.append; }
  void ReleaseHold(uint64_t id) override {
    auto& slot = mock.active.at(id);
    CHECK(slot.held);
    ++mock.lifts;
    slot.held = false;
    slot.request.pause_at = 0;
  }
  Events AppendTokens(uint64_t id, const OpenRequest& request) override {
    auto& slot = mock.active.at(id);
    CHECK(slot.held);
    ++mock.appends;
    if (mock.append_failure) throw Failure(mock.append_failure, "kv_pool_busy: unified KV pool active pages full");
    const auto live = slot.request.ids.size() + slot.generated - 1;
    slot = {request, slot.generation, live};
    auto e = Make(id, CRUCIBLE_EVENT_OPENED);
    e.cached_tokens = live;
    if (mock.append_moves) ++e.slot_generation;
    return {e};
  }
  Events PrefillBatch(const std::vector<uint64_t>& ids) override {
    ++mock.batches;
    return SessionBackend::PrefillBatch(ids);
  }
  Events Prefill(uint64_t id, const std::vector<uint64_t>& decoders, int every, const PartCallback& part) override {
    auto& slot = mock.active.at(id);
    CHECK(!slot.generated && (decoders.empty() ? !part : every > 0 && part));
    const auto info = Info();
    bool contended = !decoders.empty();
    for (const auto& [other_id, other] : mock.active) {
      if (other_id != id && other.generated > 0) contended = true;
    }
    const int chunk = info.PrefillChunkRows(contended, !decoders.empty(), InterleaveRows());
    ++mock.prefills;
    if (!decoders.empty()) {
      const int passes = std::max(1, mock.multi_part);
      std::vector<uint64_t> live = decoders;
      for (int p = 0; p < passes && !live.empty(); ++p) {
        Events pev = VerifyStep(live);
        if (mock.pause_prefiller_in_part && mock.active.contains(id)) {
          pev.push_back(Make(id, kEventPaused));
          mock.active.erase(id);
        }
        part(pev);
        std::erase_if(live, [](uint64_t did) {
          return !mock.active.contains(did) || mock.active.at(did).held;
        });
        if (!mock.active.contains(id)) return {};
      }
    }
    if (mock.prefill_error) {
      Event error = Make(id, CRUCIBLE_EVENT_ERROR);
      error.message = "a \"quoted\" error\nline";
      mock.active.erase(id);
      return {error};
    }
    slot.cursor += chunk;
    if (!mock.early_token && slot.cursor < slot.request.ids.size()) return {};
    return Generate(id, {1});
  }
  Events Step(const std::vector<uint64_t>& ids) override {
    ++mock.steps;
    if (mock.fatal_step) throw crucible::FatalError(crucible::FatalKind::kDevice, 1, "fatal");
    if (mock.poison_step) {
      mock.poisoned = true;
      throw Failure(CRUCIBLE_E_DEVICE, "device failure");
    }
    if (mock.poison_reply) mock.poisoned = true;
    return Decode(ids, false);
  }
  Events VerifyStep(const std::vector<uint64_t>& ids) override { return Decode(ids, true); }
  Events SpecStep(uint64_t id) override { return Generate(id, {5, 6, 2}, true); }
  void Close(uint64_t id) override {
    CHECK(!Poisoned() && mock.active.erase(id) == 1);
    ++mock.closes;
  }
  std::string KvPoolStatusJson() override { return mock.paged ? R"({"supported":true})" : ""; }
  void Settle() override {
    CHECK(!Poisoned());
    ++mock.settles;
    if (mock.fail_settle) throw Failure(CRUCIBLE_E_DEVICE, "cannot settle");
  }

 private:
  Events Decode(const std::vector<uint64_t>& ids, bool verify) {
    Events all;
    for (uint64_t id : ids) {
      const auto& slot = mock.active.at(id);
      CHECK(slot.generated > 0);
      if (mock.omit_last && id == ids.back()) continue;
      auto events = verify && slot.request.spec ? Generate(id, {3, 4}, true) : Generate(id, {2});
      all.insert(all.end(), events.begin(), events.end());
    }
    return all;
  }
  Event Make(uint64_t id, int kind) const {
    Event e;
    e.kind = kind;
    e.request_id = id;
    const auto& slot = mock.active.at(id);
    e.slot_generation = slot.generation;
    e.has_draft = slot.request.spec != 0;
    e.draft_proposed = slot.proposed;
    e.draft_accepted = slot.accepted;
    e.draft_steps = slot.draft_steps;
    e.slot_context = mock.incomplete_context ? 0 : mock.load.context;
    return e;
  }
  Events Generate(uint64_t id, std::initializer_list<int> ids, bool verify = false) {
    auto& slot = mock.active.at(id);
    const auto& req = slot.request;
    CHECK(!slot.held);
    const int limit = req.pause_at ? req.pause_at : req.max_tokens;
    if (verify) {
      const int depth = std::min({mock.draft_depth, req.spec, limit - int(slot.generated) - 1});
      slot.proposed += depth + mock.extra_leaves;
      if (depth) ++slot.draft_steps;
    }
    Events out;
    bool stopped = false;
    for (const int token : ids) {
      if (slot.generated == uint64_t(limit)) break;
      if (verify && !out.empty()) ++slot.accepted;
      auto e = Make(id, CRUCIBLE_EVENT_TOKEN);
      e.token = token;
      if (req.top_logprobs > 0 && slot.generated == 0) {
        e.logprobs = {{token, -0.125f}, {token + 1, -2.5f}};
      }
      if (mock.stale_token || mock.stale_id == id) ++e.slot_generation;
      out.push_back(e);
      ++slot.generated;
      stopped = req.default_stop ? token == 2 : std::ranges::find(req.stop_ids, token) != req.stop_ids.end();
      if (mock.ignore_stop) stopped = false;
      if (stopped) break;
    }
    if (stopped || slot.generated == uint64_t(req.max_tokens)) {
      auto e = Make(id, CRUCIBLE_EVENT_DONE);
      e.prompt_tokens = req.ids.size();
      e.completion_tokens = slot.generated + mock.bad_count;
      e.stopped = mock.wrong_reason ? !stopped : stopped;
      e.prefill_seconds = 0.125;
      e.decode_seconds = 0.25;
      e.restore_seconds = -1;
      e.capture_seconds = std::numeric_limits<double>::infinity();
      e.cache_bytes = 123;
      if (req.constraint) {
        crucible::ConstraintCounts cc;
        cc.tokens = long(slot.generated);
        cc.refusals = 1;
        cc.cache_hit = 1;
        e.constraint_counts = cc;
      }
      out.push_back(e);
      mock.active.erase(id);  // The engine releases the request, not the bridge.
    } else if (slot.generated == uint64_t(req.pause_at) && !mock.omit_held) {
      slot.held = true;
      out.push_back(Make(id, kEventHeld));
    }
    return out;
  }
};

class Engine final : public EngineBackend {
 public:
  EngineInfo Info() const override {
    if (!mock.load.vision_tower.empty())
      return {262144,mock.load.context,16,2,92,5632,false,false,true,false,false,false,
              mock.load.mtp_file.empty() ? 0 : 3};
    const bool df = !mock.load.dflash_dir.empty();
    EngineInfo info{262144, mock.load.context, 16, 2, 72, 3072, false, mock.ablate_request, mock.load.vision,
                    mock.router_bias, mock.route_dump, df, df ? 15 : 0};
    if (!mock.load.lora_dir.empty()) {
      info.lora_sha256 = std::string(64, 'a');
      info.lora_rank = 64;
      info.lora_registered_modules = 29;
      info.lora_active_modules = mock.load.lora_dir == "zero" ? 0 : 27;
      info.lora_scale = mock.load.lora_scale;
    }
    return info;
  }
  std::unique_ptr<SessionBackend> CreateSession(const SessionConfig& config) override {
    mock.config = config;
    if (mock.create_failure) throw Failure(mock.create_failure, "no room\nfor \"KV\"");
    return std::make_unique<Session>();
  }
  void CopyLogits(int, int, float*) override { CHECK(false); }
  int LogitRows() const override { return 0; }
};

struct Test {
  std::string first;
  std::vector<Object> lines;
  std::unique_ptr<ServeBackend> serve;
  explicit Test(std::vector<std::string> args = {"--ctx", "64", "--streams", "1"}, bool ablate_req = false,
                bool paged = true, bool router_bias = false, bool route_dump = false) {
    mock = {};
    mock.ablate_request = ablate_req;
    mock.paged = paged;
    mock.router_bias = router_bias;
    mock.route_dump = route_dump;
    serve = StartServeBackend({"model", std::move(args)}, [&](auto line) {
      if (lines.empty()) first = line;
      lines.push_back(Fields(line));
    });
    CHECK(lines.size() == 1 && lines[0].at("event") == "\"ready\"");
  }
  void Send(std::string_view line, std::string_view op, std::optional<int> exit = {}) {
    lines.clear();
    CHECK(serve->Command(line) == exit);
    CHECK(!lines.empty());
    CHECK(lines.back().at("event") == "\"batch_end\"");
    CHECK(lines.back().at("op") == "\"" + std::string(op) + "\"");
    const auto& seconds = lines.back().at("engine_s");
    CHECK(seconds.find_first_of(".eE") != seconds.npos && std::stod(seconds) >= 0);
    for (size_t i = 0; i + 1 < lines.size(); ++i) CHECK(lines[i].at("event") != "\"batch_end\"");
  }
  void Bad(std::string_view line, std::string_view op, bool recoverable) {
    Send(line, op);
    CHECK(lines.size() == 2 && lines[0].at("event") == "\"error\"");
    CHECK(lines[0].at("recoverable") == (recoverable ? "true" : "false"));
    CHECK(lines[0].at("error").size() > 2);
  }
  void Open() {
    Send(R"({"op":"open","request_id":1,"request":{"ids":[7,8],"max_tokens":2}})", "open");
    CHECK(lines.size() == 2 && lines[0].at("event") == "\"opened\"");
  }
};

void Startup() {
  Test t({"--streams", "1", "--prefill", "16", "--ctx", "65536", "--mtp-window", "4096", "--vision", "0",
          "--conversation-cache-mib", "0", "--host-reserve-mib", "11264", "--fit", "off",
          "--kv-min-segments", "4", "--kv-idle-shrink-seconds", "0.5", "--kv-cold-max-idle-seconds", "600"});
  const auto& ready = t.lines[0];
  CHECK(ready.at("protocol") == "\"batch-v1\"" && ready.at("family") == "\"nemochonk\"");
  CHECK(ready.at("context") == "65536" && ready.at("streams") == "1" && ready.at("slot_contexts") == "[65536]");
  CHECK(ready.at("prefill_rows") == "16" && ready.at("line_bytes") == std::to_string(crucible::ServeLineBytes(65536)));
  CHECK(ready.at("ping") == "true" && ready.at("prefill_interleave") == "false" && ready.at("has_vision") == "false");
  CHECK(ready.at("constraint") == "1");
  CHECK(ready.at("think_moe_top_k_max") == "32");
  CHECK(ready.at("think_moe_start") == "1" && ready.at("pause_id") == "1");
  CHECK(!ready.contains("ablate_request"));
  CHECK(!ready.contains("router_bias") && !ready.contains("route_dump"));
  CHECK(ready.at("output_sampling") == "1" && ready.at("tool_sampling") == "1");
  CHECK(ready.at("tool_sampling_multi") == "1" && ready.at("tool_match_len") == "1");
  CHECK(ready.at("thinking_dry") == "1" && ready.at("thinking_tool_markers") == "1");
  CHECK(Fields(ready.at("model")) == Fields(R"({"arch":"nemochonk","vocab":262144,"eos":2,"layers":72,"hidden":3072})"));
  CHECK(mock.load.checkpoint == "model" && mock.load.context == 65536 && mock.load.prefill_rows == 16);
  CHECK(mock.load.mtp_window == 4096 && mock.config.slots == 1 && mock.config.slot_contexts == std::vector<int>{65536});
  CHECK(mock.config.cache_mib == 0 && !mock.config.fit && mock.config.host_reserve_mib == 11264);
  CHECK(mock.load.host_reserve_mib == 11264);
  CHECK(mock.config.kv_min_segments == 4 && mock.config.kv_idle_shrink_seconds == 0.5);
  CHECK(mock.config.kv_cold_max_idle_seconds == 600.0);
  t.Send(R"({"op":"ping"})", "ping");
  CHECK(t.lines.size() == 1);
  t.Send(R"({"op":"shutdown"})", "shutdown", 0);
  CHECK(t.lines.size() == 1);
  CHECK(t.serve->Finish() == 0 && mock.settles == 1);
  Test flash({"--streams", "1", "--mtp", "draft.safetensors", "--vision-tower", "tower.safetensors"});
  CHECK(flash.lines.front().at("max_spec") == "3");
  flash.Bad(R"({"op":"open","request_id":1,"request":{"ids":[9],"spec":4}})", "open", true);
  CHECK(mock.load.mtp_file == "draft.safetensors" && mock.load.vision_tower == "tower.safetensors");
  CHECK(mock.load.vision);
  Test ar({"--streams", "1", "--vision-tower", "tower.safetensors"});
  CHECK(ar.lines.front().at("max_spec") == "0");
  ar.Bad(R"({"op":"open","request_id":1,"request":{"ids":[9],"spec":1}})", "open", true);
  Test vision({"--streams", "1", "--ctx", "65536", "--vision", "1"});
  CHECK(vision.lines[0].at("has_vision") == "true" && vision.lines[0].at("constraint") == "1" && mock.load.vision);
  vision.Send(R"({"op":"open","request_id":1,"request":{"ids":[1,3,10,10,12,10,10,13,4],"max_tokens":2,)"
              R"("images":[{"offset":2,"height":56,"width":56,"digest":")"
              R"(0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","path":"/tmp/img.rgb"}],)"
              R"("constraint":{"kind":"json_schema","spec":"{\"type\":\"object\"}","reasoning":0}}})", "open");
  CHECK(vision.lines.size() == 2 && vision.lines[0].at("event") == "\"opened\"");
  CHECK(mock.active.at(1).request.images.size() == 1 && mock.active.at(1).request.images[0].offset == 2);
  CHECK(mock.active.at(1).request.constraint.has_value() && mock.active.at(1).request.constraint->kind == "json_schema");
  vision.Bad(R"({"op":"open","request_id":2,"request":{"ids":[1,3,10,10,12,10,10,12,4],"max_tokens":2,)"
             R"("images":[{"offset":2,"height":56,"width":56,"digest":")"
             R"(0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","path":"/tmp/img.rgb"}]}})",
             "open", true);
  Test cached({"--streams", "1", "--conversation-cache-mib", "256", "--session-replay", "1", "--slot-resume", "1",
               "--state-dir", "/tmp/crucible-nemo-state-test", "--state-disk-gib", "32",
               "--state-disk-write-gib-per-day", "unlimited", "--state-disk-max-temp-c", "75", "--state-disk-write-delay-ms", "5"});
  CHECK(mock.config.cache_mib == 256 && mock.config.slot_resume);
  CHECK(mock.config.state_dir == "/tmp/crucible-nemo-state-test" && mock.config.state_disk_gib == 32);
  CHECK(mock.config.state_disk_write_gib_per_day == -1 && mock.config.state_disk_max_temp_c == 75 && mock.config.state_disk_write_delay_ms == 5);
  CHECK(mock.load.host_reserve_mib == mock.config.host_reserve_mib);
}

void LoraStartup() {
  Test stock;
  for (const auto& [name, value] : stock.lines.front()) CHECK(!name.starts_with("lora_"));
  Test zero({"--streams", "1", "--lora", "zero"});
  CHECK(mock.load.lora_scale == 1.0f && zero.lines[0].at("lora_scale") == "1");
  CHECK(zero.lines[0].at("lora_active_modules") == "0");
  for (const std::string scale : {"0.625", "64", "1.00000012", "1e-35"}) {
    Test t({"--streams", "1", "--lora-scale", scale, "--lora", "/private/adapter"}, true);
    CHECK(mock.load.lora_dir == "/private/adapter" && mock.load.lora_scale == std::stof(scale));
    const auto& ready = t.lines.front();
    CHECK(ready.at("lora_sha256") == "\"" + std::string(64, 'a') + "\"");
    CHECK(ready.at("lora_rank") == "64" && ready.at("lora_registered_modules") == "29");
    CHECK(ready.at("lora_active_modules") == "27" && ready.at("ablate_request") == "1");
    CHECK(std::stof(ready.at("lora_scale")) == mock.load.lora_scale);
    CHECK(t.first.find("/private/") == std::string::npos);
  }
}

void StartupErrors() {
  auto fail = [](std::vector<std::string> args, int status, int code) {
    std::vector<Object> lines;
    try {
      StartServeBackend({"model", std::move(args)}, [&](auto line) { lines.push_back(Fields(line)); });
      CHECK(false);
    } catch (const ServeEnded& e) {
      CHECK(e.Status() == status && e.ExitStatus() == code);
      if (status == CRUCIBLE_E_REFUSED) {
        CHECK(lines.size() == 1 && lines[0].at("event") == "\"admission_refused\"");
        CHECK(st::Scanner(lines[0].at("error"), "error", true).Str() == e.what());
      } else CHECK(lines.empty());
    }
  };
  mock = {};
  for (const auto& args : std::vector<std::vector<std::string>>{
           {"--kv-idle-shrink-seconds", "-1"}, {"--kv-cold-max-idle-seconds", "-1"},
           {"--streams", "1", "--kv-idle-shrink-seconds", "0", "--kv-cold-max-idle-seconds", "600"},
           {"--kv-min-segments", "257"}, {"--streams", "1", "--mtp", ""}, {"--streams", "1", "--mtp", "draft", "--no-mtp"},
           {"--streams", "1", "--vision-tower", "tower", "--vision", "0"},
           {"--streams", "1", "--mtp", "draft", "--dflash", "draft"},
           {"--streams", "0"}, {"--streams", "17"}, {"--streams", "1x"}, {"--streams", "1", "--ctx"},
           {"--streams", "1", "--ctx", "0"}, {"--streams", "1", "--ctx", "1048577"},
           {"--streams", "1", "--prefill", "32"}, {"--streams", "1", "--mtp-window", "262145"},
           {"--streams", "1", "--vision", "2"}, {"--streams", "1", "--conversation-cache-mib", "-1"},
           {"--streams", "1", "--host-reserve-mib", "1000"}, {"--streams", "1", "--state-dir", ""},
           {"--streams", "1", "--state-disk-gib", "0"}, {"--streams", "1", "--state-disk-write-gib-per-day", "-1"},
           {"--streams", "1", "--state-disk-max-temp-c", "-1"},
           {"--streams", "1", "--state-disk-write-gib-per-day", "unlimited!"},
           {"--streams", "1", "--fit", "yes"}, {"--streams", "1", "--streams", "1"}, {"--streams", "1", "--bad"},
           {"--streams", "1", "--lora"}, {"--streams", "1", "--lora", ""},
           {"--streams", "1", "--lora", "bad/../adapter"}, {"--streams", "1", "--lora", "--dflash-tree"},
           {"--streams", "1", "--lora", "bad\npath"}, {"--streams", "1", "--lora-scale", "1"},
           {"--streams", "1", "--lora", "a", "--lora", "b"},
           {"--streams", "1", "--lora", "a", "--lora-scale", "1", "--lora-scale", "2"},
           {"--streams", "1", "--dflash-tree"}, {"--streams", "1", "--dflash", ""},
           {"--streams", "1", "--dflash", "/tmp/df", "--draft-overlay", "/tmp/ov"},
           {"--streams", "1", "--dflash", "/tmp/df", "--no-mtp"},
           {"--streams", "1", "--dflash", "/tmp/df", "--mtp-window", "0"}}) {
    fail(args, CRUCIBLE_E_INVALID_ARGUMENT, 2);
  }
  for (const auto* scale : {"", "nan", "inf", "-inf", "0", "-0", "-2", "64.000001", "1e99", "1e-99", "2x"})
    fail({"--streams", "1", "--lora", "a", "--lora-scale", scale}, CRUCIBLE_E_INVALID_ARGUMENT, 2);
  CHECK(mock.loads == 0);
  mock.load_failure = CRUCIBLE_E_CONFIG;
  fail({"--streams", "1", "--lora", "invalid"}, CRUCIBLE_E_CONFIG, 2);
  mock.load_failure = CRUCIBLE_E_ENGINE;
  fail({"--streams", "1"}, CRUCIBLE_E_ENGINE, 1);
  mock.load_failure = 0;
  mock.create_failure = CRUCIBLE_E_REFUSED;
  fail({"--streams", "1"}, CRUCIBLE_E_REFUSED, 4);
}

void RustRequest() {
  Test t;
  t.Send(R"({"op":"open","request_id":1,"request":{"ids":[1,500,262143],"max_tokens":8,"spec":3,"stop_ids":[2],)"
         R"("temperature":0.7,"top_k":12,"top_p":0.95,"min_p":0.02,"seed":18446744073709551615,)"
         R"("cache_control":"bypass","cache_prefix_tokens":2,"shared_prefix_tokens":1,"draft_q":0.3,)"
         R"("draft_head":"64k","mtp_prefix":4096,"draft_adapt":0,"presence_penalty":-1,"frequency_penalty":1.25,)"
         R"("repetition_penalty":1.1,"penalty_prompt":2,"lookup":0,"lookup_min":8,)"
         R"("tenant":"ab0123456789cdefab0123456789cdefab0123456789cdefab0123456789cdeF"}})", "open");
  CHECK(t.lines.size() == 2);
  CHECK(t.lines[0] == Fields(R"({"event":"opened","request_id":1,"slot_generation":1,"slot_context":64,"cached_tokens":0})"));
  const auto& r = mock.active.at(1).request;
  CHECK(r.ids == std::vector<int>({1, 500, 262143}) && r.max_tokens == 8 && r.spec == 3 && r.slot_context == 64);
  CHECK(!r.default_stop && r.stop_ids == std::vector<int>{2} && r.seed == UINT64_MAX);
  CHECK(r.temperature == 0.7 && r.top_k == 12 && r.top_p == 0.95 && r.min_p == 0.02);
  CHECK(r.presence_penalty == -1 && r.frequency_penalty == 1.25 && r.repetition_penalty == 1.1 && r.penalty_prompt == 2);
  CHECK(r.cache_control == "bypass" && r.cache_prefix_tokens == 2 && r.shared_prefix_tokens == 1);
  CHECK(r.tenant.front() == 0xab && r.tenant.back() == 0xef);
  t.Bad(R"({"op":"open","request_id":2,"request":{"ids":[9]}})", "open", true);
  t.Bad(R"({"op":"open","request_id":1,"request":{"ids":[9]}})", "open", true);
  t.Bad(R"({"op":"step","request_ids":[1]})", "step", false);
  t.Bad(R"({"op":"prefill","request_id":2})", "prefill", false);
  CHECK(mock.opens == 1 && mock.prefills == 0 && mock.steps == 0);
  t.Send(R"({"op":"prefill","request_id":1})", "prefill");
  CHECK(t.lines.size() == 2 && t.lines[1].at("cursor") == "3");
  // sched/link.rs:plain_token bypasses general JSON parsing only for this exact spelling.
  CHECK(t.first == R"({"event":"token","request_id":1,"slot_generation":1,"id":1})");
  t.Bad(R"({"op":"prefill","request_id":1})", "prefill", false);
  t.Bad(R"({"op":"step","request_ids":[1,1]})", "step", false);
  t.Bad(R"({"op":"step","request_ids":[1,2]})", "step", false);
  t.Bad(R"({"op":"verify_step","request_ids":[]})", "verify_step", false);
  t.Bad(R"({"op":"close","request_id":2})", "close", false);
  CHECK(mock.closes == 0 && mock.steps == 0 && mock.prefills == 1);
  t.Send(R"({"op":"verify_step","request_ids":[1]})", "verify_step");
  CHECK(t.lines.size() == 3 && t.lines[0].at("id") == "3" && t.lines[1].at("id") == "4");
  CHECK(t.lines.back().contains("pass_rows") && t.lines.back().at("pass_rows") == "4");  // Two rejected drafts.
  mock.draft_depth = 2;  // Adaptive depth. The second pass must not count the first pass again.
  t.Send(R"({"op":"spec_step","request_id":1})", "spec_step");
  CHECK(t.lines.back().at("pass_rows") == "3");
  CHECK(t.lines.size() == 5 && t.lines[0].at("id") == "5" && t.lines[1].at("id") == "6" && t.lines[2].at("id") == "2");
  const auto& done = t.lines[3];
  CHECK(done.at("event") == "\"done\"" && done.at("request_id") == "1" && done.at("slot_generation") == "1");
  CHECK(done.at("prompt_tokens") == "3" && done.at("completion_tokens") == "6" && done.at("finish_reason") == "\"stop\"");
  CHECK(done.at("slot_context") == "64" && done.at("cache_hit") == "false" && done.at("cached_tokens") == "0");
  CHECK(done.at("prefill_tokens") == "3" && done.at("cache_bytes") == "123");
  CHECK(std::stod(done.at("prefill_seconds")) == 0.125 && std::stod(done.at("decode_seconds")) == 0.25);
  CHECK(std::stod(done.at("restore_seconds")) == 0 && std::stod(done.at("capture_seconds")) == 0);
  CHECK(done.at("draft_proposed") == "5" && done.at("draft_accepted") == "3" && done.at("spec_steps") == "2");
  t.Open();
  CHECK(t.lines[0].at("slot_generation") == "2" && mock.active.at(1).request.default_stop && !mock.active.at(1).request.spec);
  t.Send(R"({"op":"prefill","request_id":1})", "prefill");
  t.Send(R"({"op":"step","request_ids":[1]})", "step");
  CHECK(t.lines.size() == 3 && t.lines[0].at("id") == "2" && t.lines[1].at("finish_reason") == "\"stop\"");
  CHECK(!t.lines[1].contains("draft_proposed") && t.serve->Finish() == 0 && mock.closes == 0);
}

void ChunksAndCancellation() {
  Test t({"--streams", "1", "--ctx", "33", "--prefill", "0", "--no-mtp"});
  CHECK(mock.load.prefill_rows == 16 && mock.load.mtp_window == 0);
  t.Bad(R"({"op":"open","request_id":1,"request":{"ids":[1],"spec":1}})", "open", true);
  const auto open = R"({"request":{"ids":[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,)"
                    R"(27,28,29,30,31,32,33],"max_tokens":1,"stop_ids":[]},"request_id":1,"op":"open"})";
  const auto prefill = R"({"op":"prefill","request_id":1})";
  t.Send(open, "open");
  CHECK(!mock.active.at(1).request.default_stop && mock.active.at(1).request.stop_ids.empty());
  t.Send(prefill, "prefill");
  CHECK(t.lines.size() == 1 && t.lines.back().at("cursor") == "16");
  t.Send(R"({"op":"close","request_id":1})", "close");
  CHECK(t.lines.size() == 1 && mock.closes == 1);
  t.Send(open, "open");
  t.Send(prefill, "prefill");
  CHECK(t.lines.size() == 1 && t.lines.back().at("cursor") == "16");
  t.Send(prefill, "prefill");
  CHECK(t.lines.size() == 1 && t.lines.back().at("cursor") == "32");
  t.Send(prefill, "prefill");
  CHECK(t.lines.size() == 3 && t.lines.back().at("cursor") == "33");
  CHECK(t.lines[1].at("finish_reason") == "\"length\"" && t.lines[1].at("completion_tokens") == "1");
  t.Send(R"({"op":"open","request_id":1,"request":{"ids":[1],"max_tokens":0}})", "open");
  t.Send(prefill, "prefill");
  CHECK(t.lines.size() == 2 && t.lines[0].at("event") == "\"done\"" && t.lines[0].at("completion_tokens") == "0");
  t.Open();
  CHECK(t.serve->Finish() == 0 && mock.closes == 2 && mock.settles == 1);
}

void MultiSlot() {
  Test t({"--streams", "4", "--ctx", "4096", "--prefill", "16", "--slot-resume", "1"});
  const auto& ready = t.lines.front();
  CHECK(ready.at("streams") == "4" && ready.at("slot_contexts") == "[4096,4096,4096,4096]");
  CHECK(ready.at("prefill_rows") == "256" && ready.at("prefill_interleave") == "true");
  CHECK(ready.at("prefill_batch") == "true" && ready.at("prefill_batch_rows") == "256");
  CHECK(mock.config.slot_contexts == std::vector<int>(4, 4096) && mock.config.slot_resume);
  t.Open();
  const auto second = R"({"op":"open","request_id":2,"request":{"ids":[7,8],"spec":3,"max_tokens":8}})";
  t.Send(second, "open");
  t.Bad(second, "open", true);
  t.Send(R"({"op":"open","request_id":3,"request":{"ids":[7],"max_tokens":4}})", "open");
  std::string long_prompt = R"({"op":"open","request_id":4,"request":{"ids":[7)";
  for (int i = 0; i < 256; ++i) long_prompt += ",7";
  t.Send(long_prompt + R"(],"max_tokens":1}})", "open");
  t.Bad(R"({"op":"open","request_id":5,"request":{"ids":[7]}})", "open", true);
  t.Bad(R"({"op":"prefill_batch","request_ids":[1,1]})", "prefill_batch", false);
  t.Bad(R"({"op":"prefill_batch","request_ids":[1,4]})", "prefill_batch", false);
  CHECK(!mock.batches && !mock.prefills && mock.opens == 4);
  t.Send(R"({"op":"prefill_batch","request_ids":[2,1,3]})", "prefill_batch");
  CHECK(mock.batches == 1 && t.lines.size() == 4 && t.lines[0].at("request_id") == "2");
  CHECK(!t.lines.back().contains("cursor"));
  t.Bad(R"({"op":"prefill","request_id":4,"request_ids":[1,4],"every":10})", "prefill", false);
  t.Bad(R"({"op":"prefill","request_id":4,"request_ids":[1]})", "prefill", false);
  t.Bad(R"({"op":"prefill","request_id":4,"request_ids":[1],"every":0})", "prefill", false);
  t.Bad(R"({"op":"prefill","request_id":4,"request_ids":[1],"every":48})", "prefill", false);
  t.Bad(R"({"op":"prefill","request_id":4,"every":10})", "prefill", false);
  t.Bad(R"({"op":"step","request_ids":[1,4]})", "step", false);
  t.Bad(R"({"op":"verify_step","request_ids":[1,2,2]})", "verify_step", false);
  t.Bad(R"({"op":"step","request_ids":[1,0]})", "step", false);
  CHECK(mock.prefills == 3 && !mock.steps);
  t.Send(R"({"request_ids":[1,2],"op":"prefill","request_id":4,"every":47})", "prefill");
  CHECK(t.lines.size() == 6 && t.lines[1].at("event") == "\"done\"" && t.lines[1].at("request_id") == "1");
  CHECK(t.lines[2].at("request_id") == "2" && t.lines[3].at("id") == "4");
  CHECK(t.lines[4] == Fields(R"({"event":"batch_part","op":"verify_step","pass_rows":5})"));
  CHECK(t.lines.back().at("cursor") == "256" && !t.lines.back().contains("pass_rows"));
  t.Send(R"({"op":"close","request_id":3})", "close");
  t.Send(R"({"op":"prefill","request_id":4})", "prefill");
  CHECK(t.lines.back().at("cursor") == "257" && t.lines[1].at("event") == "\"done\"");
  t.Open();
  CHECK(t.lines.front().at("slot_generation") == "5");
  t.Send(R"({"op":"prefill","request_id":1})", "prefill");
  t.Send(R"({"op":"step","request_ids":[2,1]})", "step");
  CHECK(t.lines.size() == 5 && t.lines[1].at("completion_tokens") == "4" && t.lines[3].at("completion_tokens") == "2");
  t.Open();
  t.Send(second, "open");
  CHECK(t.serve->Finish() == 0 && mock.closes == 3 && mock.active.empty());
}

void UncontendedMultiSlotPrefill() {
  mock = {};
  mock.full_pass_rows = 4096;
  std::vector<Object> lines;
  auto serve = StartServeBackend({"model", {"--streams", "4", "--ctx", "8192", "--prefill", "16"}}, [&](auto line) {
    lines.push_back(Fields(line));
  });
  CHECK(lines.size() == 1 && lines[0].at("prefill_rows") == "256" && lines[0].at("prefill_batch_rows") == "256");
  auto send = [&](std::string_view line, std::string_view op) {
    lines.clear();
    CHECK(!serve->Command(line));
    CHECK(!lines.empty() && lines.back().at("event") == "\"batch_end\"" && lines.back().at("op") == "\"" + std::string(op) + "\"");
  };
  // 1. Multi-slot with no active decoders advances by full_pass_rows (4096).
  std::string big = R"({"op":"open","request_id":1,"request":{"ids":[7)";
  for (int i = 1; i < 4200; ++i) big += ",7";
  send(big + R"(],"max_tokens":2}})", "open");
  send(R"({"op":"prefill","request_id":1})", "prefill");
  CHECK(lines.size() == 1 && lines.back().at("cursor") == "4096");
  send(R"({"op":"prefill","request_id":1})", "prefill");
  CHECK(lines.size() == 2 && lines[0].at("event") == "\"token\"" && lines.back().at("cursor") == "4200");
  // 2. With slot 1 decoding, slot 2 prefill drops back to pass_rows (256), even without request_ids
  // and even when slot 1 finishes inside the interleaved verify callback.
  std::string second = R"({"op":"open","request_id":2,"request":{"ids":[7)";
  for (int i = 1; i < 600; ++i) second += ",7";
  send(second + R"(],"max_tokens":1}})", "open");
  send(R"({"op":"prefill","request_id":2})", "prefill");
  CHECK(lines.size() == 1 && lines.back().at("cursor") == "256");
  send(R"({"op":"prefill","request_id":2,"request_ids":[1],"every":10})", "prefill");
  CHECK(lines.back().at("cursor") == "512");
  send(R"({"op":"prefill","request_id":2})", "prefill");
  CHECK(lines.back().at("cursor") == "600");
  CHECK(serve->Finish() == 0 && mock.active.empty());
}

void AllSlots() {
  Test t({"--streams", "8"});
  CHECK(mock.load.context == 1048576 && mock.config.slot_contexts == std::vector<int>(8, 1048576));
  for (int i = 1; i <= 8; ++i) {
    t.Send(R"({"op":"open","request_id":)" + std::to_string(i) + R"(,"request":{"ids":[7],"spec":3,"max_tokens":5}})", "open");
  }
  t.Send(R"({"op":"prefill_batch","request_ids":[1,2,3,4,5,6,7,8]})", "prefill_batch");
  CHECK(t.lines.size() == 9);
  const auto verify = R"({"op":"verify_step","request_ids":[8,7,6,5,4,3,2,1]})";
  t.Send(verify, "verify_step");
  CHECK(t.lines.size() == 17 && t.lines.back().at("pass_rows") == "32");
  t.Send(verify, "verify_step");
  CHECK(t.lines.size() == 25 && mock.active.empty() && t.lines.back().at("pass_rows") == "16");
  for (int i = 0; i < 8; ++i) {
    CHECK(t.lines[3*i].at("slot_generation") == std::to_string(8-i));
    CHECK(t.lines[3*i+2].at("request_id") == std::to_string(8-i));
    CHECK(t.lines[3*i+2].at("event") == "\"done\"");
  }
  // Verify 16 concurrent streams at full 1M context via unified dynamic paged KV pool.
  Test t16({"--streams", "16"});
  CHECK(mock.load.context == 1048576 && mock.config.slot_contexts == std::vector<int>(16, 1048576));
  for (int i = 1; i <= 16; ++i) {
    t16.Send(R"({"op":"open","request_id":)" + std::to_string(i) + R"(,"request":{"ids":[7],"max_tokens":2}})", "open");
  }
  t16.Send(R"({"op":"prefill_batch","request_ids":[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16]})", "prefill_batch");
  CHECK(t16.lines.size() == 17);
  t16.Send(R"({"op":"step","request_ids":[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16]})", "step");
  CHECK(mock.active.empty());
}

void MalformedPeer() {
  {
    Test t({"--streams", "2", "--ctx", "64"});
    t.Send(R"({"op":"open","request_id":1,"request":{"ids":[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17]}})", "open");
    mock.early_token = true;
    t.Send(R"({"op":"prefill","request_id":1})", "prefill", 1);
    CHECK(t.lines.size() == 2 && t.lines[0].at("event") == "\"error\"");
  }
  for (bool missing : {false, true}) {
    Test t({"--streams", "2", "--ctx", "512"});
    t.Open();
    t.Send(R"({"op":"open","request_id":2,"request":{"ids":[7],"max_tokens":3}})", "open");
    t.Send(R"({"op":"prefill_batch","request_ids":[1,2]})", "prefill_batch");
    if (missing) mock.omit_last = true;
    else mock.stale_id = 2;
    t.Send(R"({"op":"step","request_ids":[1,2]})", "step", 1);
    // A malformed peer must suppress even the valid first request's tokens.
    CHECK(t.lines.size() == 2 && t.lines[0].at("event") == "\"error\"" && t.serve->Finish() == 1);
  }
}

void ExplicitStops() {
  Test t({"--streams", "1", "--ctx", "2"});
  mock.incomplete_context = true;  // Use the one selected slot even if an event omits its capacity.
  t.Send(R"({"op":"open","request_id":18446744073709551615,"request":{"ids":[1],"max_tokens":2,"stop_ids":[]}})",
         "open");
  CHECK(mock.active.contains(UINT64_MAX) && t.lines[0].at("slot_context") == "2");
  t.Send(R"({"op":"prefill","request_id":18446744073709551615})", "prefill");
  t.Send(R"({"op":"step","request_ids":[18446744073709551615]})", "step");
  CHECK(t.lines.size() == 3 && t.lines[0].at("request_id") == "18446744073709551615" && t.lines[0].at("id") == "2");
  CHECK(t.lines[1].at("finish_reason") == "\"length\"" && t.lines[1].at("slot_context") == "2");
  t.Bad(R"({"op":"close","request_id":18446744073709551615})", "close", false);
  CHECK(t.serve->Finish() == 0 && mock.closes == 0);
}

void LongPrompt() {
  Test t({"--streams", "1"});
  constexpr int n = 1 << 20;
  CHECK(mock.load.context == n && t.lines[0].at("line_bytes") == std::to_string(crucible::ServeLineBytes(n)));
  std::string line = R"({"op":"open","request_id":1,"request":{"max_tokens":1,"ids":[262143)";
  line.reserve(7 * n + 100);
  for (int i = 1; i < n; ++i) line += ",262143";
  line += "]}}";
  t.Send(line, "open");
  CHECK(mock.active.at(1).request.ids.size() == n && mock.active.at(1).request.ids.back() == 262143);
  for (int pass=1;pass<=3;++pass) {
    t.Send(R"({"op":"prefill","request_id":1})", "prefill");
    CHECK(t.lines.size()==1 && t.lines.back().at("cursor")==std::to_string(pass*4096));
  }
  t.Send(R"({"op":"close","request_id":1})", "close");
  line.resize(crucible::ServeLineBytes(n) + 1, ' ');
  t.Bad(line, "invalid", false);
  CHECK(mock.opens == 1 && t.serve->Finish() == 0);
}

void DeepTree() {
  for (int depth : {4,5}) {
    Test t;
    mock.draft_depth = depth;
    mock.extra_leaves = 2;
    t.Send(R"({"op":"open","request_id":1,"request":{"ids":[1],"max_tokens":10,"spec":)" +
           std::to_string(depth) + "}}", "open");
    t.Send(R"({"op":"prefill","request_id":1})", "prefill");
    t.Send(R"({"op":"verify_step","request_ids":[1]})", "verify_step");
    CHECK(t.lines.back().at("pass_rows") == std::to_string(1+depth+2));
    t.Send(R"({"op":"close","request_id":1})", "close");
  }
}

void RoutedThinking() {
  Test t;
  t.Send(R"({"op":"open","request_id":1,"request":{"ids":[1,34],"in_thinking":1,"think_end_id":35,)"
         R"("think_moe_top_k":32,"think_moe_alpha_norm":true}})", "open");
  const auto& p = mock.active.at(1).request.phases;
  CHECK(p.in_thinking && p.think_end_id == 35 && p.think_moe_top_k == 32 && p.think_moe_alpha_norm);
  t.Send(R"({"op":"close","request_id":1})", "close");
  t.Send(R"({"op":"open","request_id":2,"request":{"ids":[1,34,9,35],"think_moe_end":3,"think_moe_top_k":8}})", "open");
  CHECK(mock.active.at(2).request.phases.think_moe_end == 3);
  CHECK(mock.active.at(2).request.phases.think_moe_start == -1);
  t.Send(R"({"op":"close","request_id":2})", "close");
  t.Send(R"({"op":"open","request_id":3,"request":{"ids":[1,34,35,9],"in_tool_call":1,)"
         R"("tool_sampling":{"temperature":0},"tool_start_id":9,"tool_end_id":2,)"
         R"("output_sampling":{"temperature":0.6,"top_k":4},"seed":42,"min_p":0.005}})", "open");
  const auto& tool = mock.active.at(3).request.phases;
  CHECK(tool.in_tool_call && tool.output_sampling->temperature == 0.6 && tool.tool_sampling->temperature == 0);
  CHECK(tool.tool_sampling->top_k == 4 && tool.tool_sampling->seed == 42 && tool.tool_sampling->min_p == .005);
  t.Send(R"({"op":"close","request_id":3})", "close");
  t.Send(R"({"op":"open","request_id":4,"request":{"ids":[1,9],"tool_sampling":{},"tool_match_len":1,)"
         R"("tool_start_ids":[9,8],"tool_end_ids":[7,2]}})", "open");
  const auto& multi = mock.active.at(4).request.phases;
  CHECK(multi.Step(multi.InitialState(),8).phase == crucible::sampling::Phase::ToolCall);
  t.Send(R"({"op":"close","request_id":4})", "close");
  t.Send(R"({"op":"open","request_id":5,"request":{"ids":[1,4,9],"think_moe_start":2,)"
         R"("think_moe_end":2,"think_moe_top_k":14,"pause_id":18446744073709551615}})", "open");
  CHECK(mock.active.at(5).request.phases.think_moe_start == 2);
  CHECK(mock.active.at(5).request.pause_id == UINT64_MAX);
  t.Send(R"({"op":"close","request_id":5})", "close");
  // The server names the call markers that the reply parser reads in a thought, also without tool_sampling.
  t.Send(R"({"op":"open","request_id":6,"request":{"ids":[1,4],"in_thinking":1,"think_end_id":35,"thinking_dry":{},)"
         R"("tool_start_id":9,"tool_start_closes_thinking":1}})", "open");
  const auto& call = mock.active.at(6).request.phases;
  CHECK(call.Next(call.Initial(), 9) == crucible::sampling::Phase::Output && !call.think_end_closes_tool);
  t.Send(R"({"op":"close","request_id":6})", "close");
  t.Send(R"({"op":"open","request_id":7,"request":{"ids":[1,4],"in_thinking":1,"think_end_id":35,"tool_sampling":{},)"
         R"("tool_start_id":9,"tool_end_id":2,"tool_start_closes_thinking":1,"think_end_closes_tool":1}})", "open");
  const auto& rehearsal = mock.active.at(7).request.phases;
  CHECK(rehearsal.Next(rehearsal.Initial(), 9) == crucible::sampling::Phase::ToolCall);
  CHECK(rehearsal.Next(crucible::sampling::Phase::ToolCall, 35) == crucible::sampling::Phase::Output);
  t.Send(R"({"op":"close","request_id":7})", "close");
}

void Rejections() {
  Test t;
  for (const std::string fields : {R"("ids":[])", R"("ids":[-1])", R"("ids":[262144])", R"("ids":[4294967297])",
       R"("ids":[1],"ids":[2])", R"("ids":[1,2],"max_tokens":64)", R"("ids":[1],"max_tokens":2147483647)",
       R"("ids":[1],"max_tokens":-1)", R"("ids":[1],"spec":6)", R"("ids":[1],"stop_ids":[-1])",
       R"("ids":[1],"default_stop":1)", R"("ids":[1],"temperature":-0.1)", R"("ids":[1],"top_k":262145)",
       R"("ids":[1],"seed":-1)", R"("ids":[1],"pause_id":-1)", R"("ids":[1],"min_p":2)", R"("ids":[1],"frequency_penalty":-2.1)",
       R"("ids":[1],"repetition_penalty":0)", R"("ids":[1],"penalty_prompt":2)", R"("ids":[1],"lookup":8)",
       R"("ids":[1],"draft_q":2)", R"("ids":[1],"tenant":"not-hex")", R"("ids":[1],"cache_control":"invalid")",
       R"("ids":[1],"cache_prefix_tokens":2)", R"("ids":[1],"shared_prefix_tokens":-1)", R"("ids":[1],"slot_context":65)",
       R"("ids":[1],"think_moe_start":0)", R"("ids":[1],"think_moe_top_k":14,"think_moe_start":-1)",
       R"("ids":[1],"think_moe_top_k":14,"think_moe_start":1.5)", R"("ids":[1],"think_moe_top_k":14,"think_moe_start":2)",
       R"("ids":[1,2],"think_moe_top_k":14,"think_moe_start":2,"think_moe_end":1)",
       R"("ids":[1,2],"think_moe_top_k":14,"think_moe_start":1,"think_moe_end":0)",
       R"("ids":[1],"max_tokens":3,"pause_at":0)", R"("ids":[1],"max_tokens":3,"pause_at":3)",
       R"("ids":[1],"max_tokens":3,"pause_at":-1)", R"("ids":[1],"max_tokens":3,"pause_at":true)",
       R"("ids":[1],"think_moe_top_k":0)", R"("ids":[1],"think_moe_top_k":33)",
       R"("ids":[1],"think_moe_alpha_norm":false)", R"("ids":[1],"think_moe_alpha_norm":1)",
       R"("ids":[1],"think_moe_top_k":8,"think_moe_end":2)", R"("ids":[1],"think_moe_top_k":8,"in_thinking":1)",
       R"("ids":[1],"reasoning_effort":"max")",
       R"("ids":[1,10,13],"images":[{"offset":1,"height":28,"width":28,"digest":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","path":"/tmp/x.rgb"}])",
       R"("ids":[1],"constraint":{})",
       R"("ids":[1],"ablate":1)", R"("ids":[1],"top_logprobs":3)", R"("ids":[1],"output_sampling":{"top_k":-1})",
       R"("ids":[1],"output_sampling":{"temperature":1,"temperature":0})",
       R"("ids":[1],"max_tokens":1,"top_logprobs":1,"output_sampling":{"temperature":1})",
       R"("ids":[1],"tool_sampling":{})", R"("ids":[1],"in_tool_call":1)",
       R"("ids":[1],"tool_sampling":{"seed":0},"tool_start_id":9,"tool_end_id":2)",
       R"("ids":[1],"tool_sampling":{"top_p":2},"tool_start_id":9,"tool_end_id":2)",
       R"("ids":[1],"tool_sampling":{},"tool_start_ids":[9],"tool_end_ids":[9])",
       R"("ids":[1],"tool_sampling":{},"tool_start_ids":[9,8],"tool_end_ids":[2],"tool_match_len":2)",
       R"("ids":[1],"think_end_id":35,"tool_start_closes_thinking":1)",
       R"("ids":[1],"tool_start_id":9,"tool_start_closes_thinking":1)",
       R"("ids":[1],"think_end_id":35,"tool_start_id":9,"think_end_closes_tool":2)"}) {
    t.Bad(R"({"request":{)" + fields + R"(},"op":"open","request_id":1})", "open", true);
    CHECK(t.lines[0].at("error").find("not-hex") == std::string::npos);
  }
  CHECK(mock.opens == 0);
  t.Bad(R"({"op":"ping","request_id":1})", "ping", false);
  t.Bad(R"({"op":"bogus"})", "bogus", false);
  t.Bad(R"({"op":"open","request_id":1,"request":{"ids":[2]},"request_ids":[1]})", "open", true);
  t.Bad(R"({"op":"open","request_id":1,"request":{"ids":[2],"tenant":null}})", "open", true);
  t.Bad(R"({"op":"ping"} trailing)", "ping", false);
  t.Bad(R"({"op":"prefill","request_id":1,"request_ids":[2],"every":1})", "prefill", false);
  t.Bad(R"({"op":"spec_step","request_id":0})", "spec_step", false);
  t.Bad(R"({"op":"ping","op":"ping"})", "ping", false);
  t.Bad("{", "invalid", false);
  mock.open_failure = CRUCIBLE_E_REFUSED;
  t.Bad(R"({"op":"open","request_id":1,"request":{"ids":[1]}})", "open", true);
  CHECK(st::Scanner(t.lines[0].at("error"), "error", true).Str() == "cannot \"open\"\nthis request");
  mock.open_failure = 0;
  t.Open();
  mock.prefill_error = true;
  t.Bad(R"({"op":"prefill","request_id":1})", "prefill", true);
  CHECK(t.lines[0].at("request_id") == "1" && t.lines[0].at("slot_generation") == "1");
  CHECK(st::Scanner(t.lines[0].at("error"), "error", true).Str() == "a \"quoted\" error\nline");
  t.Open();
  CHECK(t.serve->Finish() == 0 && mock.closes == 1);
}

void HeldAppend() {
  const std::string open = R"({"op":"open","request_id":1,"request":{"ids":[7,8],"max_tokens":9,"spec":3,"stop_ids":[99],)";
  const auto hold = [&](Test& t) {
    t.Send(open + R"("pause_at":3}})", "open");
    t.Send(R"({"op":"prefill","request_id":1})", "prefill");
    t.Send(R"({"op":"verify_step","request_ids":[1]})", "verify_step");
    CHECK(t.lines.size() == 4 && t.lines[2] == Fields(R"({"event":"held","request_id":1,"slot_generation":1})"));
    CHECK(t.lines.back().at("pass_rows") == "2");  // One draft fits before the pause.
  };
  const std::string full = R"({"op":"append","request_id":1,"request":{"ids":[7,8,1,3,4,50],"max_tokens":4,"spec":3,"stop_ids":[99]}})";
  {
    Test t;
    CHECK(t.lines[0].at("append") == "true");
    hold(t);
    // A held request runs no pass. Close and append are its only commands.
    t.Bad(R"({"op":"append","request_id":2})", "append", true);
    for (const std::string bad : {R"({"op":"append"})", R"({"op":"append","request_id":0})", R"({"op":"append","request_id":1,"every":1})",
         R"({"op":"append","request_id":1,"request_ids":[1]})", R"({"op":"append","request_id":1,"request":{"ids":[]}})",
         R"({"op":"append","request_id":1,"request":{"ids":[7,8,1,3,4,50],"max_tokens":60}})",
         R"({"op":"append","request_id":1,"request":{"ids":[7,8,1,3,4,50],"ids":[1]}})"}) t.Bad(bad, "append", true);
    CHECK(mock.appends == 0 && mock.lifts == 0 && mock.active.at(1).held);
    t.Send(full, "append");
    CHECK(t.lines.size() == 2 && mock.appends == 1);
    CHECK(t.lines[0] == Fields(R"({"event":"opened","request_id":1,"slot_generation":1,"slot_context":64,"cached_tokens":4})"));
    t.Bad(full, "append", true);  // The request is not held now.
    t.Send(R"({"op":"prefill","request_id":1})", "prefill");
    CHECK(t.lines[0].at("event") == "\"token\"" && t.lines.back().at("cursor") == "6");
    t.Send(R"({"op":"spec_step","request_id":1})", "spec_step");
    CHECK(t.lines[3].at("event") == "\"done\"" && t.lines[3].at("completion_tokens") == "4");
    CHECK(t.lines[3].at("prompt_tokens") == "6");
    CHECK(mock.active.empty() && t.serve->Finish() == 0);
  }
  {
    // Without a request the same turn decodes on. A close ends a held turn.
    Test t;
    hold(t);
    t.Send(R"({"op":"append","request_id":1})", "append");
    CHECK(t.lines.size() == 1 && mock.lifts == 1);
    t.Send(R"({"op":"verify_step","request_ids":[1]})", "verify_step");
    CHECK(t.lines.back().at("pass_rows") == "4");
    t.Send(R"({"op":"close","request_id":1})", "close");
    t.Send(open + R"("pause_at":1}})", "open");
    t.Send(R"({"op":"prefill","request_id":1})", "prefill");
    CHECK(t.lines.size() == 3 && t.lines[1].at("event") == "\"held\"" && t.lines[2].at("cursor") == "2");
    t.Send(R"({"op":"close","request_id":1})", "close");
    CHECK(mock.active.empty() && mock.closes == 2);
  }
  {
    // A refused append leaves the held slot, and a later append can succeed.
    Test t;
    hold(t);
    mock.append_failure = CRUCIBLE_E_REFUSED;
    t.Bad(full, "append", true);
    CHECK(mock.active.at(1).held);
    mock.append_failure = 0;
    t.Send(full, "append");
    CHECK(t.lines[0].at("event") == "\"opened\"");
  }
  {
    Test t;
    hold(t);
    t.Bad(R"({"op":"step","request_ids":[1]})", "step", false);
  }
  {
    Test t;
    hold(t);
    mock.append_moves = true;
    t.Send(full, "append", 1);
    CHECK(t.lines[0].at("event") == "\"error\"");
  }
  {
    Test t;
    t.Send(open + R"("pause_at":1}})", "open");
    mock.omit_held = true;
    t.Send(R"({"op":"prefill","request_id":1})", "prefill", 1);
  }
  {
    // A decoder that reaches its pause in the first pass of a chunk takes no part in the next pass.
    Test t({"--ctx", "64", "--streams", "2"});
    t.Send(R"({"op":"open","request_id":1,"request":{"ids":[7,8],"max_tokens":9,"stop_ids":[99],"pause_at":2}})", "open");
    t.Send(R"({"op":"prefill","request_id":1})", "prefill");
    t.Send(R"({"op":"open","request_id":2,"request":{"ids":[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18],"max_tokens":4}})", "open");
    mock.multi_part = 3;
    t.Send(R"({"op":"prefill","request_id":2,"request_ids":[1],"every":8})", "prefill");
    const auto count = [&](const char* event) {
      return std::ranges::count_if(t.lines, [&](const Object& l) { return l.at("event") == event; });
    };
    CHECK(count("\"batch_part\"") == 1 && count("\"held\"") == 1 && t.lines.back().at("cursor") == "16");
  }
  {
    mock = {};
    std::vector<Object> lines;
    mock.append = false;
    auto serve = StartServeBackend({"model", {"--ctx", "64", "--streams", "1"}}, [&](auto line) { lines.push_back(Fields(line)); });
    CHECK(!lines[0].contains("append"));
  }
}

void Fork() {
  const std::string request = R"("request":{"ids":[7,8],"max_tokens":3,"stop_ids":[99]}})";
  {
    Test t({"--ctx", "64", "--streams", "3"});
    CHECK(t.lines[0].at("fork") == "true");
    CHECK(t.first.find(R"("append":true,"fork":true,"cache_tail":false)") != t.first.npos);
    // The hint changes nothing for this engine.
    t.Send(R"({"op":"open","request_id":1,"fork_children":2,)" + request, "open");
    CHECK(t.lines[0] == Fields(R"({"event":"opened","request_id":1,"slot_generation":1,"slot_context":64,"cached_tokens":0})"));
    CHECK(mock.opens == 1 && mock.fork_from == 0);
    t.Send(R"({"op":"prefill","request_id":1})", "prefill");
    t.Send(R"({"op":"open","request_id":2,"fork_from":1,)" + request, "open");
    CHECK(t.lines.size() == 2 && mock.fork_from == 1);
    CHECK(t.lines[0] == Fields(R"({"event":"opened","request_id":2,"slot_generation":2,"slot_context":64,"cached_tokens":2})"));
    // No row is left. The prefill gives the first token.
    t.Send(R"({"op":"prefill","request_id":2})", "prefill");
    CHECK(t.lines.size() == 2 && t.lines[0].at("event") == "\"token\"" && t.lines[0].at("request_id") == "2");
    CHECK(t.lines.back().at("cursor") == "2");
    // A child that cannot fork is an ordinary open. The fields can follow the request.
    mock.fork_eligible = false;
    t.Send(R"({"request":{"ids":[7,8],"max_tokens":3,"stop_ids":[99]},"fork_from":1,"request_id":3,"op":"open"})", "open");
    CHECK(mock.fork_from == 1 && t.lines[0].at("cached_tokens") == "0");
    t.Send(R"({"op":"prefill","request_id":3,"request_ids":[1,2],"every":8})", "prefill");
    t.Send(R"({"op":"step","request_ids":[1,2,3]})", "step");
    CHECK(t.serve->Finish() == 0);
  }
  {
    // A refused fork is a refused open.
    Test t({"--ctx", "64", "--streams", "2"});
    mock.open_failure = CRUCIBLE_E_REFUSED;
    t.Bad(R"({"op":"open","request_id":2,"fork_from":1,)" + request, "open", true);
    mock.open_failure = 0;
    t.Send(R"({"op":"open","request_id":2,"fork_from":1,)" + request, "open");
    t.Bad(R"({"op":"open","request_id":2,"fork_from":1,)" + request, "open", true);
  }
  {
    Test t({"--ctx", "64", "--streams", "2"});
    for (const std::string bad : {R"("fork_from":0)", R"("fork_from":2)", R"("fork_from":-1)", R"("fork_from":1.5)",
         R"("fork_from":"1")", R"("fork_from":true)", R"("fork_from":null)", R"("fork_from":[1])",
         R"("fork_from":18446744073709551616)", R"("fork_from":1,"fork_from":1)", R"("fork_children":0)",
         R"("fork_children":16)", R"("fork_children":-1)", R"("fork_children":2.5)", R"("fork_children":"2")",
         R"("fork_children":true)", R"("fork_children":null)", R"("fork_children":4294967297)",
         R"("fork_from":1,"fork_children":1)", R"("fork":1)", R"("fork_from":1,"every":1)"})
      t.Bad(R"({"op":"open","request_id":2,)" + bad + "," + request, "open", true);
    CHECK(mock.opens == 0);
    for (int n : {1, 15}) {
      t.Send(R"({"op":"open","request_id":2,"fork_children":)" + std::to_string(n) + "," + request, "open");
      t.Send(R"({"op":"close","request_id":2})", "close");
    }
    // Only an open takes the fields.
    t.Bad(R"({"op":"append","request_id":2,"fork_from":1})", "append", true);
    t.Bad(R"({"op":"ping","fork_from":1})", "ping", false);
    t.Bad(R"({"op":"prefill","request_id":2,"fork_children":1})", "prefill", false);
    t.Bad(R"({"op":"open","request_id":2,"fork_from":1})", "open", true);
  }
  {
    // An engine without the feature reports the same bytes as before.
    std::string first;
    mock = {};
    const auto ready = [&](bool fork) {
      mock.fork = fork;
      std::string line;
      auto serve = StartServeBackend({"model", {"--ctx", "64", "--streams", "2"}}, [&](auto text) { line = text; });
      return line;
    };
    std::string with = ready(true);
    const auto without = ready(false);
    const std::string field = R"("fork":true,)";
    with.erase(with.find(field), field.size());
    CHECK(with == without && without.find("fork") == without.npos);
  }
}

void FatalErrors() {
  {
    Test t;
    mock.fail_after_open = true;
    t.Send(R"({"op":"open","request_id":1,"request":{"ids":[7]}})", "open", 1);
    CHECK(t.lines.size() == 2 && t.lines[0].at("recoverable") == "false");
    CHECK(t.serve->Finish() == 1 && mock.settles == 0 && mock.closes == 0);
  }
  {
    Test t;
    mock.fail_settle = true;
    try {
      t.serve->Finish();
      CHECK(false);
    } catch (const ServeEnded& e) {
      CHECK(e.Status() == CRUCIBLE_E_DEVICE && e.ExitStatus() == 1);
    }
    CHECK(t.serve->Finish() == 1 && mock.settles == 1);
  }
  {
    Test t;
    // A speculative pass that crosses a stop ID cannot publish its first token either.
    t.Send(R"({"op":"open","request_id":1,"request":{"ids":[7],"spec":3,"max_tokens":8,"stop_ids":[3]}})", "open");
    t.Send(R"({"op":"prefill","request_id":1})", "prefill");
    mock.ignore_stop = true;
    t.Send(R"({"op":"verify_step","request_ids":[1]})", "verify_step", 1);
    CHECK(t.lines.size() == 2 && t.lines[0].at("event") == "\"error\"");
  }
  for (int mode = 0; mode < 6; ++mode) {
    Test t;
    t.Open();
    t.Send(R"({"op":"prefill","request_id":1})", "prefill");
    mock.poison_step = mode == 0;
    mock.stale_token = mode == 1;
    mock.fatal_step = mode == 2;
    mock.poison_reply = mode == 3;
    mock.bad_count = mode == 4;
    mock.wrong_reason = mode == 5;
    const auto step = R"({"op":"step","request_ids":[1]})";
    if (mock.fatal_step) {
      try {
        t.serve->Command(step);
        CHECK(false);
      } catch (const crucible::FatalError& e) {
        CHECK(e.Kind() == crucible::FatalKind::kDevice);
      }
    } else {
      t.Send(step, "step", 1);
      CHECK(t.lines.size() == 2 && t.lines[0].at("event") == "\"error\"" && t.lines[0].at("recoverable") == "false");
      CHECK(t.serve->Finish() == 1 && mock.settles == 0 && mock.closes == 0);
    }
  }
}
}  // namespace

namespace crucible::ffi {
std::unique_ptr<EngineBackend> LoadEngineBackend(const LoadConfig& config) {
  ++mock.loads;
  if (mock.load_failure) throw Failure(mock.load_failure, "load failed");
  mock.load = config;
  return std::make_unique<Engine>();
}
}  // namespace crucible::ffi

int main() {
  Startup();
  LoraStartup();
  StartupErrors();
  RustRequest();
  ChunksAndCancellation();
  MultiSlot();
  UncontendedMultiSlotPrefill();
  AllSlots();
  MalformedPeer();
  ExplicitStops();
  LongPrompt();
  DeepTree();
  RoutedThinking();
  Rejections();
  HeldAppend();
  Fork();
  FatalErrors();
  // Verify structured output and top_logprobs protocol fields, emission, and JSON serialization.
  {
    Test t;
    t.Send(R"({"op":"open","request_id":1,"request":{"ids":[7,8],"max_tokens":1,"temperature":0,"top_logprobs":2}})", "open");
    CHECK(t.lines.size() == 2 && t.lines[0].at("event") == "\"opened\"");
    t.Send(R"({"op":"prefill","request_id":1})", "prefill");
    CHECK(t.lines.size() == 3 && t.lines[0].at("event") == "\"token\"");
    CHECK(t.lines[0].at("logprobs") == "[[1,-0.125],[2,-2.5]]");
    CHECK(t.lines[1].at("event") == "\"done\"");

    t.Bad(R"({"op":"open","request_id":2,"request":{"ids":[7,8],"max_tokens":2,"temperature":0,"top_logprobs":3}})", "open", true);
    t.Bad(R"({"op":"open","request_id":3,"request":{"ids":[7,8],"max_tokens":1,"temperature":0,"top_logprobs":3,"constraint":{"kind":"json_object","spec":"","reasoning":0}}})", "open", true);
    t.Send(R"({"op":"open","request_id":4,"request":{"ids":[7,8],"max_tokens":1,"constraint":{"kind":"json_schema","spec":"{\"type\":\"object\"}","reasoning":1},"constraint_from":2}})", "open");
    CHECK(t.lines.size() == 2 && t.lines[0].at("event") == "\"opened\"");
    CHECK(mock.active.at(4).request.constraint.has_value());
    CHECK(mock.active.at(4).request.constraint->kind == "json_schema" && mock.active.at(4).request.constraint->reasoning);
    CHECK(!mock.active.at(4).request.constraint->require_answer);
    CHECK(mock.active.at(4).request.constraint_from == 2);
    t.Send(R"({"op":"prefill","request_id":4})", "prefill");
    CHECK(t.lines.size() == 3 && t.lines[0].at("event") == "\"token\"");
    CHECK(t.lines[1].at("event") == "\"done\"" && t.lines[1].contains("constraint"));
    const auto cc = Fields(t.lines[1].at("constraint"));
    CHECK(cc.at("tokens") == "1" && cc.at("refusals") == "1" && cc.at("cache_hit") == "1");
    t.Bad(R"({"op":"open","request_id":5,"request":{"ids":[7,8],"max_tokens":4,"constraint_from":1}})", "open", true);
    t.Bad(R"({"op":"open","request_id":6,"request":{"ids":[7],"constraint":{"kind":"structural_tag","require_answer":2}}})", "open", true);
    t.Send(R"({"op":"open","request_id":7,"request":{"ids":[7],"max_tokens":1,)"
           R"("constraint":{"kind":"structural_tag","reasoning":1,"require_answer":1}}})", "open");
    CHECK(mock.active.at(7).request.constraint->require_answer);
    t.Send(R"({"op":"prefill","request_id":7})", "prefill");
  }
  // Verify per-request abliteration ready advertisement and open field validation.
  {
    Test t({"--ctx", "64", "--streams", "2"}, /*ablate_req=*/true);
    CHECK(t.lines[0].at("ablate_request") == "1");
    CHECK(t.lines[0].at("kv_pool") == "true" && t.lines[0].at("kv_pool_release") == "true");
    t.Send(R"({"op":"kv_pool_status"})", "kv_pool_status");
    CHECK(t.lines.size() == 2 && t.lines[0].at("event") == "\"kv_pool\"");
    t.Send(R"({"op":"kv_pool_release","target_segments":2})", "kv_pool_release");
    CHECK(t.lines.size() == 2 && t.lines[0].at("event") == "\"kv_pool_release\"");
    t.Send(R"({"op":"open","request_id":1,"request":{"ids":[7,8],"max_tokens":1,"ablate":0}})", "open");
    CHECK(t.lines[0].at("event") == "\"opened\"" && !mock.active.at(1).request.ablate);
    t.Send(R"({"op":"open","request_id":2,"request":{"ids":[7,8],"max_tokens":1,"ablate":1}})", "open");
    CHECK(t.lines[0].at("event") == "\"opened\"" && mock.active.at(2).request.ablate);
    t.Bad(R"({"op":"open","request_id":3,"request":{"ids":[7,8],"max_tokens":1,"ablate":2}})", "open", true);
  }
  // #297: a session without the page pool does not offer the release.
  {
    Test t({"--ctx", "64", "--streams", "2"}, /*ablate_req=*/false, /*paged=*/false);
    CHECK(!t.lines[0].contains("kv_pool_release"));
    t.Send(R"({"op":"kv_pool_release","target_segments":2})", "kv_pool_release");
    CHECK(Fields(t.lines[0].at("data")).at("supported") == "false");
  }
  // C1 regression: interleaved prefill where VerifyStep(decoders) LIFO-pauses the prefilling slot inside part().
  {
    Test t({"--ctx", "64", "--streams", "2"});
    t.Send(R"({"op":"open","request_id":1,"request":{"ids":[7,8],"max_tokens":4,"stop_ids":[99]}})", "open");
    t.Send(R"({"op":"prefill","request_id":1})", "prefill");
    t.Send(R"({"op":"open","request_id":2,"request":{"ids":[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18],"max_tokens":4}})", "open");
    mock.pause_prefiller_in_part = true;
    t.Send(R"({"op":"prefill","request_id":2,"request_ids":[1],"every":4})", "prefill");
    bool saw_paused_2 = false, saw_part = false;
    for (const auto& l : t.lines) {
      if (l.at("event") == "\"paused\"" && l.at("request_id") == "2") saw_paused_2 = true;
      if (l.at("event") == "\"batch_part\"") saw_part = true;
    }
    CHECK(saw_paused_2 && saw_part);
    CHECK(!t.lines.back().contains("cursor"));
    // Request 1 remains alive and can still step cleanly.
    t.Send(R"({"op":"step","request_ids":[1]})", "step");
    CHECK(t.lines[0].at("event") == "\"token\"" && t.lines[0].at("request_id") == "1");
  }
  // Issue #264: multi-pass layer-boundary interleave prunes a decoder that finishes on pass 1
  // so subsequent batch_part passes validate only the surviving decoders.
  {
    Test t({"--ctx", "64", "--streams", "3"});
    t.Send(R"({"op":"open","request_id":1,"request":{"ids":[7,8],"max_tokens":2,"stop_ids":[99]}})", "open");
    t.Send(R"({"op":"open","request_id":2,"request":{"ids":[7,9],"max_tokens":16,"stop_ids":[99]}})", "open");
    t.Send(R"({"op":"prefill_batch","request_ids":[1,2]})", "prefill_batch");
    t.Send(R"({"op":"open","request_id":3,"request":{"ids":[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18],"max_tokens":4,"stop_ids":[99]}})", "open");
    mock.multi_part = 3;
    t.Send(R"({"op":"prefill","request_id":3,"request_ids":[1,2],"every":8})", "prefill");
    int parts = 0, done_1 = 0, tok_2 = 0;
    for (const auto& l : t.lines) {
      if (l.at("event") == "\"batch_part\"") ++parts;
      if (l.at("event") == "\"done\"" && l.at("request_id") == "1") ++done_1;
      if (l.at("event") == "\"token\"" && l.at("request_id") == "2") ++tok_2;
    }
    CHECK(parts == 3 && done_1 == 1 && tok_2 == 3);
    CHECK(t.lines.back().at("cursor") == "16");
    // Decoder 2 remains alive and can still step; decoder 1 is closed.
    t.Send(R"({"op":"step","request_ids":[2]})", "step");
    CHECK(t.lines[0].at("event") == "\"token\"" && t.lines[0].at("request_id") == "2");
  }
  // M2 regression: with 2048/4096 pass_rows, contended prefill without decoders advances by 512
  // while interleaved prefill with decoders advances by 2048.
  {
    mock = {};
    mock.pass_rows_override = 2048;
    mock.full_pass_rows = 4096;
    std::vector<Object> lines;
    auto serve = StartServeBackend({"model", {"--ctx", "8192", "--streams", "2"}}, [&](auto line) {
      lines.push_back(Fields(line));
    });
    CHECK(lines.size() == 1 && lines[0].at("prefill_rows") == "2048");
    auto send = [&](std::string_view cmd) {
      lines.clear();
      CHECK(!serve->Command(cmd));
      CHECK(!lines.empty() && lines.back().at("event") == "\"batch_end\"");
    };
    send(R"({"op":"open","request_id":1,"request":{"ids":[7,8],"max_tokens":16,"stop_ids":[99]}})");
    send(R"({"op":"prefill","request_id":1})");
    std::string ids(4096 * 2 - 1, ',');
    for (size_t i = 0; i < 4096; ++i) ids[i * 2] = '3';
    send(std::string(R"({"op":"open","request_id":2,"request":{"ids":[)") + ids + R"(],"max_tokens":4,"stop_ids":[99]}})");
    // Contended without interleave decoders -> 512-row chunk.
    send(R"({"op":"prefill","request_id":2})");
    CHECK(lines.back().at("cursor") == "512");
    // Contended WITH interleave decoders -> 2048-row chunk (512 + 2048 = 2560).
    mock.multi_part = 2;
    send(R"({"op":"prefill","request_id":2,"request_ids":[1],"every":8})");
    CHECK(lines.back().at("cursor") == "2560");
    // The scheduler's row count shrinks an interleaved chunk (2560 + 512 = 3072).
    mock.multi_part = 2;
    send(R"({"op":"prefill","request_id":2,"request_ids":[1],"every":8,"rows":512})");
    CHECK(lines.back().at("cursor") == "3072");
    // The row count does not survive its command: the last 1024 rows finish in one chunk, not 512.
    mock.multi_part = 2;
    send(R"({"op":"prefill","request_id":2,"request_ids":[1],"every":8})");
    CHECK(lines.back().at("cursor") == "4096");
    CHECK(serve->Finish() == 0);
  }
  // H1/H2: router_bias and route_dump ready advertisement + think_moe_start/end replay without think_moe_top_k
  // and fail-closed missing think_end_id when router_bias is active.
  {
    Test t({"--ctx", "64", "--streams", "2"}, /*ablate_req=*/false, /*paged=*/true,
           /*router_bias=*/true, /*route_dump=*/true);
    CHECK(t.lines[0].at("router_bias") == "1" && t.lines[0].at("route_dump") == "1");
    // Open thinking resume with think_moe_start and no think_moe_top_k is accepted.
    t.Send(R"({"op":"open","request_id":1,"request":{"ids":[1,3,4,34,100],"max_tokens":4,"in_thinking":1,"think_end_id":35,"think_moe_start":3,"pause_id":7}})", "open");
    CHECK(t.lines[0].at("event") == "\"opened\"");
    CHECK(mock.active.at(1).request.phases.in_thinking && mock.active.at(1).request.phases.think_moe_start == 3);
    CHECK(mock.active.at(1).request.pause_id == 7);
    // Closed thinking resume with think_moe_start/think_moe_end and no think_moe_top_k is accepted.
    t.Send(R"({"op":"open","request_id":2,"request":{"ids":[1,3,4,34,100,35,200],"max_tokens":4,"in_thinking":0,"think_end_id":35,"think_moe_start":3,"think_moe_end":5,"pause_id":8}})", "open");
    CHECK(t.lines[0].at("event") == "\"opened\"");
    CHECK(!mock.active.at(2).request.phases.in_thinking && mock.active.at(2).request.phases.think_moe_end == 5);
    // H2: in_thinking=1 without think_end_id fails closed under active router_bias.
    t.Bad(R"({"op":"open","request_id":3,"request":{"ids":[1,3,4],"max_tokens":4,"in_thinking":1}})", "open", true);
    // think_moe_end with in_thinking=1 stays refused.
    t.Bad(R"({"op":"open","request_id":4,"request":{"ids":[1,3,4,34],"max_tokens":4,"in_thinking":1,"think_end_id":35,"think_moe_start":3,"think_moe_end":3}})", "open", true);
  }
  {
    // Without router_bias, think_moe_start without think_moe_top_k stays refused.
    Test t({"--ctx", "64", "--streams", "1"}, /*ablate_req=*/false, /*paged=*/true,
           /*router_bias=*/false, /*route_dump=*/true);
    CHECK(!t.lines[0].contains("router_bias") && t.lines[0].at("route_dump") == "1");
    t.Bad(R"({"op":"open","request_id":1,"request":{"ids":[1,3,4,34],"max_tokens":4,"in_thinking":1,"think_end_id":35,"think_moe_start":3}})", "open", true);
  }
  // H5: DFlash2 serve flags, ready advertisement, and wide spec=15 verification keep emitting pass_rows.
  {
    Test t({"--ctx", "64", "--streams", "1", "--dflash", "/tmp/df2", "--dflash-tree"});
    CHECK(mock.load.dflash_dir == "/tmp/df2" && mock.load.dflash_tree);
    CHECK(t.lines[0].at("has_dflash") == "true" && t.lines[0].at("max_spec") == "15");
    t.Bad(R"({"op":"open","request_id":1,"request":{"ids":[7],"max_tokens":20,"spec":16}})", "open", true);
    mock.draft_depth = 15;
    t.Send(R"({"op":"open","request_id":1,"request":{"ids":[7],"max_tokens":20,"spec":15,"stop_ids":[99]}})", "open");
    t.Send(R"({"op":"prefill","request_id":1})", "prefill");
    t.Send(R"({"op":"verify_step","request_ids":[1]})", "verify_step");
    CHECK(t.lines.back().at("pass_rows") == "16");
    t.Send(R"({"op":"close","request_id":1})", "close");
    CHECK(t.serve->Finish() == 0);
  }
  // Issue #347 + #349 Ask #3: cache_breakpoints ready advertisement, request validation, and --prefill-checkpoint-interval.
  {
    Test t({"--ctx", "64", "--streams", "2", "--prefill-checkpoint-interval", "4096"}, /*ablate_req=*/false, /*paged=*/true);
    CHECK(t.lines[0].at("cache_breakpoints") == "true");
    CHECK(mock.config.prefill_checkpoint_interval == 4096);
    t.Send(R"({"op":"open","request_id":1,"request":{"ids":[7,8,9],"max_tokens":1,"cache_breakpoints":[0,2,3]}})", "open");
    CHECK(t.lines[0].at("event") == "\"opened\"");
    CHECK((mock.active.at(1).request.cache_breakpoints == std::vector<int>{0, 2, 3}));
    t.Bad(R"({"op":"open","request_id":2,"request":{"ids":[7,8],"max_tokens":1,"cache_breakpoints":[3]}})", "open", true);
    t.Bad(R"({"op":"open","request_id":2,"request":{"ids":[7,8],"max_tokens":1,"cache_breakpoints":[-1]}})", "open", true);
    t.Bad(R"({"op":"open","request_id":2,"request":{"ids":[7,8],"max_tokens":1,"cache_breakpoints":[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0]}})", "open", true);
  }
  {
    Test t({"--ctx", "64", "--streams", "1"}, /*ablate_req=*/false, /*paged=*/false);
    CHECK(!t.lines[0].contains("cache_breakpoints"));
  }
  for (const char* bad : {"-64", "65", "1048577"}) {
    mock = {};
    bool threw = false;
    try {
      (void)StartServeBackend({"model", {"--ctx", "64", "--streams", "1", "--prefill-checkpoint-interval", bad}}, [](auto) {});
    } catch (const ServeEnded& e) {
      threw = (e.ExitStatus() == 2);
    }
    CHECK(threw);
  }
  {
    setenv("CRUCIBLE_EXACT", "1", 1);
    {
      Test ok_zero({"--ctx", "64", "--streams", "1", "--prefill-checkpoint-interval", "0"});
      CHECK(mock.config.prefill_checkpoint_interval == 0);
    }
    mock = {};
    bool threw = false;
    try {
      (void)StartServeBackend({"model", {"--ctx", "64", "--streams", "1", "--prefill-checkpoint-interval", "64"}}, [](auto) {});
    } catch (const ServeEnded& e) {
      threw = (e.ExitStatus() == 2);
    }
    unsetenv("CRUCIBLE_EXACT");
    CHECK(threw);
  }
  std::puts("NemoChonk batch-v1 serve tests passed");
}
