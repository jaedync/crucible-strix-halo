// The batch-v1 codec and the serve loop that the family plugins share (engine/serve/plugin_batch_protocol.h,
// engine/ffi/plugin_batch_serve.h), run through all five families with mock engines. CPU only.
#include "../engine/ffi/deepseekv41_backend.h"
#include "../engine/ffi/glm5next_backend.h"
#include "../engine/ffi/inkling2_backend.h"
#include "../engine/ffi/muse_glimmer_backend.h"
#include "../engine/ffi/plugin_batch_serve.h"
#include "../engine/serve/plugin_batch_protocol.h"

// The NemoChonk serve lives in an unnamed namespace, so this test compiles it here with a mock engine.
#include "../engine/ffi/nemochonk_serve.cc"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <new>
#include <random>
#include <set>
#include <unistd.h>

static std::atomic<size_t> g_allocations{0};
static thread_local long g_fail_in = -1;  // The allocations before the one that fails. Negative: none fails.
[[gnu::noinline]] void* operator new(std::size_t size) {
  ++g_allocations;
  if (g_fail_in >= 0 && g_fail_in-- == 0) throw std::bad_alloc();
  if (void* p = std::malloc(size ? size : 1)) return p;
  throw std::bad_alloc();
}
[[gnu::noinline]] void operator delete(void* p) noexcept { std::free(p); }
[[gnu::noinline]] void operator delete(void* p, std::size_t) noexcept { std::free(p); }

namespace {
namespace fs = std::filesystem;
namespace ffi = crucible::ffi;
using crucible::StateTenant;

#define CHECK(condition)                                                         \
  do {                                                                           \
    if (!(condition)) {                                                          \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #condition); \
      std::exit(1);                                                              \
    }                                                                            \
  } while (false)

#define CHECK_TEXT(actual, expected)                                                                      \
  do {                                                                                                    \
    const std::string a_ = (actual), e_ = (expected);                                                     \
    if (a_ != e_) {                                                                                       \
      std::fprintf(stderr, "FAIL %s:%d\n  got  %s\n  want %s\n", __FILE__, __LINE__, a_.c_str(), e_.c_str()); \
      std::exit(1);                                                                                       \
    }                                                                                                     \
  } while (false)

template <class Fn>
std::string ErrorOf(Fn&& fn) {
  try {
    fn();
  } catch (const std::exception& e) {
    return e.what();
  }
  return "(no error)";
}

// ---- The codec ----------------------------------------------------------------------------------------------

constexpr std::string_view kNoFeature[] = {"lora_ids"};
constexpr crucible::RequestDialect kPlain{.label = "fam serve: ", .max_spec = 16, .ablate = true, .unsupported = kNoFeature};
constexpr crucible::RequestDialect kLabeled{.label = "fam serve: ", .labeled_faults = true, .unsupported = kNoFeature};

ffi::OpenRequest ReadOpen(std::string_view json, const crucible::RequestDialect& dialect = kPlain) {
  st::Scanner s(json, "test", /*recover=*/true);
  crucible::PhaseParser phases;
  ffi::OpenRequest r;
  crucible::ParseCommonOpenFields(s, dialect, phases, r, [](const std::string&, st::Scanner&, auto&) { return false; });
  s.Finish();
  return r;
}

void TestScalarReaders() {
  CHECK(crucible::ProtocolName("spec_step2") && !crucible::ProtocolName("") && !crucible::ProtocolName("Spec") &&
        !crucible::ProtocolName("a\"b") && !crucible::ProtocolName(std::string(49, 'a')) &&
        crucible::ProtocolName(std::string(48, 'a')));

  const auto tokens = [](std::string_view json, size_t limit) {
    st::Scanner s(json, "test", true);
    return crucible::ReadBoundedTokens(s, limit, 10);
  };
  CHECK((tokens("[0, 9, 3]", 3) == std::vector<int>{0, 9, 3}) && tokens("[]", 0).empty());
  CHECK_TEXT(ErrorOf([&] { tokens("[1,2,3]", 2); }), "too many token IDs");
  CHECK_TEXT(ErrorOf([&] { tokens("[10]", 2); }), "token IDs must be in [0,vocabulary)");
  CHECK_TEXT(ErrorOf([&] { tokens("[-1]", 2); }), "token IDs must be in [0,vocabulary)");

  const auto flag = [](std::string_view json) {
    st::Scanner s(json, "test", true);
    return crucible::ReadFieldBool(s, "default_stop");
  };
  CHECK(flag(" true") && !flag("false"));
  CHECK_TEXT(ErrorOf([&] { flag("1"); }), "default_stop must be a boolean");
  CHECK(ErrorOf([&] { flag("tru"); }) != "(no error)");
}

void TestOpenFields() {
  const auto r = ReadOpen(R"({"ids":[1,2],"max_tokens":7,"spec":3,"stop_ids":[9],"temperature":0.5,"top_k":4,"top_p":0.9,)"
                          R"("min_p":0.1,"seed":18446744073709551615,"presence_penalty":1,"frequency_penalty":-1,)"
                          R"("repetition_penalty":1.5,"penalty_prompt":2,"cache_control":"refresh","cache_tail":"guard",)"
                          R"("cache_prefix_tokens":1,"shared_prefix_tokens":2,"draft_q":0.1,"draft_head":"x","rope":"y",)"
                          R"("cache_breakpoints":[0,1,2],)"
                          R"("mtp_prefix":1,"draft_adapt":1,"draft_detail":1,"lookup":5,"lookup_min":6,"ablate":0,)"
                          R"("tenant":"00000000000000000000000000000000000000000000000000000000000000ff"})");
  CHECK((r.ids == std::vector<int>{1, 2}) && r.max_tokens == 7 && r.spec == 3 && !r.default_stop &&
        r.stop_ids == std::vector<int>{9});
  CHECK(r.temperature == 0.5 && r.top_k == 4 && r.top_p == 0.9 && r.min_p == 0.1 && r.seed == UINT64_MAX);
  CHECK(r.presence_penalty == 1 && r.frequency_penalty == -1 && r.repetition_penalty == 1.5 && r.penalty_prompt == 2);
  CHECK(r.cache_control == "refresh" && r.cache_prefix_tokens == 1 && r.shared_prefix_tokens == 2);
  CHECK((r.cache_breakpoints == std::vector<int>{0, 1, 2}));
  CHECK(r.lookup == 5 && r.lookup_min == 6 && !r.ablate && r.tenant[31] == 0xff);

  struct Case {
    const char *json, *plain, *labeled;
  };
  const Case cases[] = {
      {R"({"top_k":2147483648})", "fam serve: top_k exceeds 32-bit integer range", "fam serve: top_k out of int32 range"},
      {R"({"ids":[1,-2147483649]})", "fam serve: ids entry exceeds 32-bit integer range",
       "fam serve: ids out of int32 range"},
      {R"({"top_k":1,"top_k":1})", "duplicate request field: top_k", "fam serve: duplicate request field \"top_k\""},
      {R"({"cache_control":"on"})", "cache_control must be auto, bypass, or refresh", "fam serve: invalid cache_control"},
      {R"({"cache_tail":"on"})", "cache_tail must be auto or guard", "fam serve: invalid cache_tail"},
      {R"({"cache_prefix_tokens":-1})", "cache_prefix_tokens must be nonnegative",
       "fam serve: negative cache_prefix_tokens"},
      {R"({"tenant":"ff"})", "tenant must be 64 hex characters", "fam serve: tenant must be 64 hex characters"},
      {R"({"tenant":7})", "tenant must be 64 hex characters", "fam serve: tenant must be 64 hex characters"},
      {R"({"lora_ids":[1]})", "fam serve: request feature \"lora_ids\" is not supported",
       "fam serve: request feature \"lora_ids\" is not supported"},
      {R"({"nope":1})", "fam serve: unknown request field \"nope\"", "fam serve: unknown request field \"nope\""},
  };
  for (const auto& c : cases) {
    CHECK_TEXT(ErrorOf([&] { ReadOpen(c.json); }), c.plain);
    CHECK_TEXT(ErrorOf([&] { ReadOpen(c.json, kLabeled); }), c.labeled);
  }
  const std::string hex(64, 'a');
  CHECK_TEXT(ErrorOf([&] { ReadOpen(R"({"tenant":")" + hex + R"(","tenant":")" + hex + "\"}"); }),
             "tenant must be 64 hex characters");
  CHECK_TEXT(ErrorOf([] { ReadOpen(R"({"spec":17})"); }), "spec must be in [0, 16]");
  CHECK(ReadOpen(R"({"spec":17})", kLabeled).spec == 17);  // This dialect leaves the range to the session.
  CHECK_TEXT(ErrorOf([] { ReadOpen(R"({"ablate":2})"); }), "ablate must be 0 or 1");
  CHECK_TEXT(ErrorOf([] { ReadOpen(R"({"ablate":0})", kLabeled); }), "fam serve: unknown request field \"ablate\"");
}

void TestConstraintSpec() {
  const auto parse = [](std::string_view json) {
    st::Scanner s(json, "test", true);
    return crucible::ParseConstraintSpecObj(s);
  };
  const auto spec = parse(R"({"kind":"json_schema","spec":"{}","require_answer":1,"reasoning":0})");
  CHECK(spec.kind == "json_schema" && spec.spec == "{}" && spec.require_answer && !spec.reasoning);
  CHECK(parse(R"({"kind":"structural_tag","reasoning":1})").reasoning);
  CHECK(!spec.implicit && parse(R"({"kind":"structural_tag","implicit":1})").implicit);
  CHECK_TEXT(ErrorOf([&] { parse(R"({"kind":"json_object","kind":"json_object"})"); }), "duplicate constraint field");
  CHECK_TEXT(ErrorOf([&] { parse(R"({"kind":"regex"})"); }),
             "constraint kind must be json_schema, json_object or structural_tag");
  CHECK_TEXT(ErrorOf([&] { parse(R"({"kind":"json_object","require_answer":2})"); }),
             "constraint require_answer must be 0 or 1");
  CHECK_TEXT(ErrorOf([&] { parse(R"({"kind":"json_object","reasoning":4294967296})"); }),
             "constraint reasoning must be 0 or 1");
  CHECK_TEXT(ErrorOf([&] { parse(R"({"kind":"json_object","implicit":2})"); }), "constraint implicit must be 0 or 1");
  CHECK_TEXT(ErrorOf([&] { parse(R"({"grammar":"x"})"); }),
             "unknown constraint field; check the serve protocol documentation");
}

void TestHostSampling() {
  constexpr float kInf = std::numeric_limits<float>::infinity(), kNan = std::numeric_limits<float>::quiet_NaN();
  const crucible::sampling::Options greedy;
  const crucible::sampling::PenaltyHistory none;
  const auto draw = [&](std::vector<float> row) {
    return crucible::SampleHostToken("fam", row.data(), int(row.size()), greedy, none, 0);
  };
  CHECK(draw({1, 5, 5, -kInf}) == 1);  // The lower ID wins a tie.
  CHECK(draw({-kInf, -3, -kInf}) == 1 && draw({-0.0f, 0.0f}) == 0);
  CHECK_TEXT(ErrorOf([&] { draw({9, kNan}); }), "nonfinite model logits");
  CHECK_TEXT(ErrorOf([&] { draw({kInf, 1}); }), "nonfinite model logits");
  CHECK_TEXT(ErrorOf([&] { draw({-kInf, -kInf}); }), "model logits have no finite value");
  CHECK_TEXT(ErrorOf([&] { crucible::SampleHostToken("fam", nullptr, 4, greedy, none, 0); }),
             "fam sampling: empty logits row");
  CHECK_TEXT(ErrorOf([&] { draw({}); }), "fam sampling: empty logits row");

  std::mt19937 rng(7);
  std::normal_distribution<float> noise;
  std::vector<float> row(513);
  for (int round = 0; round < 64; ++round) {
    for (float& v : row) v = noise(rng);
    const size_t before = g_allocations;
    const int token = crucible::SampleHostToken("fam", row.data(), int(row.size()), greedy, none, 0);
    CHECK(g_allocations == before);  // The greedy path runs for each decode token.
    CHECK(token == crucible::sampling::Draw(row, greedy, none, 0));
    crucible::sampling::Options keyed;
    keyed.temperature = 0.8;
    keyed.seed = uint64_t(round);
    CHECK(crucible::SampleHostToken("fam", row.data(), int(row.size()), keyed, none, 11) ==
          crucible::sampling::Draw(row, keyed, none, 11));
  }
}

void TestMuseFilteredVerification() {
  // Check both the draft and the bonus draw against serial sampling at the request's absolute positions.
  constexpr int vocab = 4;
  const float rows[] = {0, 0.3f, 0.1f, 0.2f, 0.1f, 0.3f, 0.2f, 0};
  for (int k : {0, 2}) {
    ffi::OpenRequest req;
    req.ids = {1, 2, 3};
    req.temperature = 1;
    req.top_k = k;
    req.top_p = 0.8;
    req.seed = 42;
    ffi::muse_glimmer::MuseRequest<int> r(1, 1, req, vocab);
    for (int i = 0; i < 16; ++i) {
      r.Commit(1);
      const auto draw = [&](int row) {
        return crucible::sampling::Draw({rows + row * vocab, vocab}, r.sampling_opts, r.penalties,
                                         req.ids.size() + r.generated + row);
      };
      const int first = draw(0);
      const auto result = r.VerifyHostDraftRows({first}, rows, vocab, 2, [](int) { return false; });
      CHECK(result.verified_tokens == std::vector<int>({first, draw(1)}));
      CHECK(result.done && result.committed_rows == 2 && result.accepted_drafts == 1);
      const auto miss = r.VerifyHostDraftRows({(first + 1) % vocab}, rows, vocab, 2, [](int) { return false; });
      CHECK(!miss.done && miss.committed_rows == 1 && miss.verified_tokens == std::vector<int>{first});
    }
  }
}

void TestEnvelope() {
  const auto parse = [](std::string_view line, const crucible::EnvelopeTexts& texts) {
    crucible::BatchEnvelope cmd;
    crucible::ParseBatchEnvelope(line, texts, cmd, [&](const std::string& key, st::Scanner& s) {
      if (key != "every") return false;
      cmd.every = crucible::RequestInt(s);
      return true;
    });
    return cmd;
  };
  const crucible::EnvelopeTexts skip{.duplicate = "dup"}, plain{.duplicate = "dup", .unknown = "unknown"},
      named{.duplicate = "dup", .unknown = "unknown: ", .name_unknown = true};
  const auto cmd = parse(R"({"request":{"a":[1,{}]} ,"later":0,"request_ids":[4,5],"every":2,"request_id":3,"op":"open"})", skip);
  CHECK(cmd.op == "open" && cmd.id == 3 && (cmd.ids == std::vector<uint64_t>{4, 5}) && cmd.every == 2);
  CHECK(cmd.has_request && cmd.fields.contains("later"));
  CHECK_TEXT(std::string(cmd.raw_request), R"({"a":[1,{}]})");
  CHECK_TEXT(ErrorOf([&] { parse(R"({"op":"a","op":"a"})", skip); }), "dup");
  CHECK_TEXT(ErrorOf([&] { parse(R"({"later":0})", plain); }), "unknown");
  CHECK_TEXT(ErrorOf([&] { parse(R"({"later":0})", named); }), "unknown: later");

  const crucible::StrictEnvelopeLimits limits{
      .label = "fam serve: ", .max_ids = 3, .max_every = 4, .every_text = "bad every", .kv_pool = true};
  const auto strict = [&](std::string_view line) { return crucible::ParseStrictBatchEnvelope(line, limits); };
  CHECK(strict(R"({"op":"open","request_id":1,"request":{}})").id == 1);
  CHECK(strict(R"({"op":"ping"})").op == "ping" && strict(R"({"op":"kv_pool_status"})").op == "kv_pool_status");
  CHECK(strict(R"({"op":"kv_pool_release","target_segments":2})").target_segments == 2);
  CHECK(strict(R"({"op":"prefill","request_id":1,"request_ids":[2],"every":4})").every == 4);
  struct Case {
    const char *line, *error;
  };
  const Case cases[] = {
      {R"({"op":"ping","op":"ping"})", "duplicate batch command field"},
      {R"({"op":"ping","x":1})", "unknown batch command field: x"},
      {R"({"cmd":"ping"})", "unknown batch command field: cmd"},
      {R"({"cmd":"close","request_id":1})", "unknown batch command field: cmd"},
      {R"({"op":"ping","request_id":1})", "ping takes no extra fields"},
      {R"({"op":"open","request_id":0,"request":{}})", "open requires a positive request_id and request object"},
      {R"({"op":"open","request_id":1})", "open requires a positive request_id and request object"},
      {R"({"op":"step","request_ids":[]})", "step and verify_step require unique positive request_ids"},
      {R"({"op":"step","request_ids":[1,1]})", "step and verify_step require unique positive request_ids"},
      {R"({"op":"verify_step","request_ids":[0]})", "step and verify_step require unique positive request_ids"},
      {R"({"op":"step","request_ids":[1,2,3,4]})", "batch command exceeds maximum streams"},
      {R"({"op":"prefill","request_id":1,"request_ids":[2]})", "invalid interleaved prefill command"},
      {R"({"op":"prefill","request_id":1,"request_ids":[2],"every":5})", "bad every"},
      {R"({"op":"prefill","request_id":1,"request_ids":[2],"every":0})", "bad every"},
      {R"({"op":"close"})", "close requires a positive request_id"},
      {R"({"op":"spec_step","request_id":0})", "spec_step requires a positive request_id"},
      {R"({"op":"kv_pool_release"})", "kv_pool_release takes only target_segments"},
      {R"({"op":"kv_pool_release","target_segments":257})", "target_segments must be in [0,256]"},
      {R"({"op":"nope"})", "fam serve: unsupported batch op \"nope\""},
      {R"({})", "fam serve: unsupported batch op \"\""},
  };
  for (const auto& c : cases) CHECK_TEXT(ErrorOf([&] { strict(c.line); }), c.error);
  auto no_pool = limits;
  no_pool.kv_pool = false;
  CHECK_TEXT(ErrorOf([&] { crucible::ParseStrictBatchEnvelope(R"({"op":"kv_pool_status"})", no_pool); }),
             "fam serve: unsupported batch op \"kv_pool_status\"");
  CHECK_TEXT(ErrorOf([&] { crucible::ParseStrictBatchEnvelope(R"({"target_segments":1})", no_pool); }),
             "unknown batch command field: target_segments");
}

void TestLineFormats() {
  CHECK_TEXT(crucible::FormatBatchEndJson("step", {}, {}, 0.5), R"({"event":"batch_end","op":"step","engine_s":0.500000})");
  CHECK_TEXT(crucible::FormatBatchEndJson("prefill", 12, {}, -1), R"({"event":"batch_end","op":"prefill","cursor":12,"engine_s":0.000000})");
  CHECK_TEXT(crucible::FormatBatchEndJson("verify_step", {}, 9, 1.25),
             R"({"event":"batch_end","op":"verify_step","pass_rows":9,"engine_s":1.250000})");
  CHECK_TEXT(crucible::FormatCommandErrorJson("a\"b\n", true), R"({"event":"error","error":"a\"b\u000a","recoverable":true})");
  CHECK_TEXT(crucible::FormatKvPoolStatusJson(""),
             R"({"event":"kv_pool","data":{"object":"crucible.kv_pool","schema_version":1,"supported":false}})");
  CHECK_TEXT(crucible::FormatKvPoolReleaseJson(R"({"x":1})"), R"({"event":"kv_pool_release","data":{"x":1}})");
}

ffi::Event Lease(int kind) {
  ffi::Event e;
  e.kind = kind;
  e.request_id = 7;
  e.slot_generation = 3;
  return e;
}

void TestEventLines() {
  auto token = Lease(CRUCIBLE_EVENT_TOKEN);
  token.token = 42;
  // sched/link.rs reads this exact spelling without a JSON parser.
  CHECK_TEXT(ffi::FormatPluginEventJson(token, 64), R"({"event":"token","request_id":7,"slot_generation":3,"id":42})");
  token.logprobs = {{42, -0.5f}, {1, -std::numeric_limits<float>::infinity()}, {2, -0.1f}};
  CHECK_TEXT(ffi::FormatPluginEventJson(token, 64),
             R"({"event":"token","request_id":7,"slot_generation":3,"id":42,"logprobs":[[42,-0.5],[1,0],[2,-0.100000001]]})");
  auto opened = Lease(CRUCIBLE_EVENT_OPENED);
  opened.cached_tokens = 5;
  CHECK_TEXT(ffi::FormatPluginEventJson(opened, 64),
             R"({"event":"opened","request_id":7,"slot_generation":3,"slot_context":64,"cached_tokens":5})");
  CHECK_TEXT(ffi::FormatPluginEventJson(Lease(ffi::kEventHeld), 64), R"({"event":"held","request_id":7,"slot_generation":3})");
  CHECK_TEXT(ffi::FormatPluginEventJson(Lease(ffi::kEventPaused), 64),
             R"({"event":"paused","request_id":7,"slot_generation":3,"reason":"kv_pool_lifo"})");
  for (auto event : {token, Lease(ffi::kEventPaused)}) {
    event.has_draft = true;
    event.draft_proposed = 7;
    event.draft_accepted = 4;
    event.draft_steps = 3;
    const auto json = ffi::FormatPluginEventJson(event, 64);
    CHECK(json.find(R"(,"draft_proposed":7,"draft_accepted":4,"spec_steps":3)") != std::string::npos);
  }
  auto error = Lease(CRUCIBLE_EVENT_ERROR);
  error.message = "bad \"x\"";
  CHECK_TEXT(ffi::FormatPluginEventJson(error, 64),
             R"({"event":"error","request_id":7,"slot_generation":3,"error":"bad \"x\"","recoverable":true})");

  auto done = Lease(CRUCIBLE_EVENT_DONE);
  done.prompt_tokens = 10;
  done.completion_tokens = 4;
  done.cached_tokens = 6;
  done.prefill_seconds = std::numeric_limits<double>::quiet_NaN();
  done.decode_seconds = 0.25;
  done.restore_seconds = -1;
  done.cache_bytes = 99;
  const std::string head = R"({"event":"done","request_id":7,"slot_generation":3,"prompt_tokens":10,"completion_tokens":4,)";
  const std::string tail = R"("prefill_seconds":0.000000000,"decode_seconds":0.250000000,"cache_hit":true,"cached_tokens":6,)"
                           R"("prefill_tokens":4,"cache_bytes":99,"restore_seconds":0.000000000,"capture_seconds":0.000000000,)"
                           R"("slot_context":64)";
  CHECK_TEXT(ffi::FormatPluginEventJson(done, 64), head + R"("finish_reason":"length",)" + tail + "}");
  done.pool_limit = true;
  CHECK_TEXT(ffi::FormatPluginEventJson(done, 64), head + R"("finish_reason":"length","pool_limit":true,)" + tail + "}");
  done.stopped = true;  // A stop token ends the request before the pool limit does.
  done.slot_device_bytes = 8;
  done.slot_checkpoint_bytes = 2;
  done.has_draft = true;
  done.draft_proposed = 5;
  done.draft_accepted = 3;
  done.draft_steps = 2;
  done.constraint_counts.emplace();
  CHECK_TEXT(ffi::FormatPluginEventJson(done, 64),
             head + R"("finish_reason":"stop",)" + tail +
                 R"(,"slot_device_bytes":8,"slot_checkpoint_bytes":2,"draft_proposed":5,"draft_accepted":3,"spec_steps":2,)" +
                 R"("constraint":)" + crucible::ConstraintCountsJson({}) + "}");
}

// ---- Startup flags and slots --------------------------------------------------------------------------------

void TestServeFlags() {
  CHECK(ffi::ParseStrictServeInt("fam", "12", 0, 12, "--x") == 12);
  CHECK_TEXT(ErrorOf([] { ffi::ParseStrictServeInt("fam", "", 0, 1, "--x"); }), "fam serve: empty value for --x");
  for (const char* bad : {"2", "-1", "1x", " 1", "99999999999"})
    CHECK_TEXT(ErrorOf([&] { ffi::ParseStrictServeInt("fam", bad, 0, 1, "--x"); }),
               "fam serve: invalid --x value (expected 0..1)");

  const std::vector<std::string> argv{"--ctx", "128", "--streams", "3", "--short-streams", "1", "--short-ctx", "32", "--prefill", "16", "--other"};
  ffi::ServeArgs args("fam", argv);
  ffi::PluginServeStart start;
  const ffi::CommonServeLimits limits{.max_context = 256, .max_streams = 8, .max_short_streams = 8, .max_prefill = 64};
  int common = 0;
  while (args.Next()) common += ffi::ParseCommonServeFlag(args, limits, start);
  CHECK(common == 5 && args.Flag() == "--other");
  CHECK(start.load.context == 128 && start.streams == 3 && start.short_streams == 1 && start.short_ctx == 32 &&
        start.load.prefill_rows == 16);
  CHECK((ffi::SplitSlotContexts(start, 128) == std::vector<int>{128, 128, 32}));
  ffi::CheckShortStreams("fam", start, "< --streams");
  ffi::CheckShortContext("fam", start, 128, "below --ctx");
  CHECK_TEXT(ErrorOf([&] { ffi::CheckShortContext("fam", start, 32, "below --ctx"); }),
             "fam serve: --short-ctx must be below --ctx");
  start.short_streams = 3;
  CHECK_TEXT(ErrorOf([&] { ffi::CheckShortStreams("fam", start, "< --streams"); }),
             "fam serve: --short-streams must be < --streams");
  start.short_streams = 0;
  CHECK_TEXT(ErrorOf([&] { ffi::CheckShortStreams("fam", start, "< --streams"); }),
             "fam serve: --short-ctx requires --short-streams > 0");
  // A path that starts with two dashes needs a "./" before it.
  const std::vector<std::string> paths{"--state-dir", "--cache", "--state-dir", "./--cache"};
  ffi::ServeArgs dashes("fam", paths);
  CHECK(dashes.Next());
  CHECK_TEXT(ErrorOf([&] { ffi::ParsePagedServeFlag(dashes, start); }), "fam serve: missing value for --state-dir");
  CHECK(dashes.Next() && dashes.Is("--cache") && dashes.Next() && ffi::ParsePagedServeFlag(dashes, start));
  CHECK_TEXT(start.session.state_dir, "./--cache");
  const std::vector<std::string> cut{"--ctx"};
  ffi::ServeArgs missing("fam", cut);
  CHECK(missing.Next());
  try {
    ffi::ParseCommonServeFlag(missing, limits, start);
    CHECK(false);
  } catch (const ffi::ServeEnded& e) {
    CHECK_TEXT(e.what(), "fam serve: missing value for --ctx");
    CHECK(e.ExitStatus() == 2 && e.Status() == CRUCIBLE_E_INVALID_ARGUMENT);
  }
}

// Every order of opens and releases must pick the smallest free slot that fits, and the lowest index on a tie.
void TestSlotTable() {
  ffi::SlotTable fixed({128, 64, 64, 32});
  CHECK(fixed.FindSmallestFree(33) == 1 && fixed.FindSmallestFree(32) == 3 && fixed.FindSmallestFree(129) == -1);
  fixed.Bind(5, 1, 20);
  CHECK(fixed.FindSmallestFree(33) == 2 && fixed.Find(5)->context == 64 && fixed.Find(5)->prompt == 20 && !fixed.Find(6));
  fixed.Release(6);
  fixed.Release(5);
  CHECK(fixed.FindSmallestFree(33) == 1 && !fixed.Find(5));

  std::mt19937 rng(11);
  for (int round = 0; round < 200; ++round) {
    std::vector<int> contexts(1 + rng() % 8);
    for (int& c : contexts) c = 1 + int(rng() % 4);
    ffi::SlotTable table(contexts);
    std::map<uint64_t, int> model;  // request -> slot
    for (int event = 0; event < 64; ++event) {
      const uint64_t id = 1 + rng() % 10;
      if (rng() % 2) {
        table.Release(id);
        model.erase(id);
      } else if (!model.contains(id)) {
        const uint64_t need = 1 + rng() % 5;
        int want = -1;
        for (int s = 0; s < int(contexts.size()); ++s) {
          const bool busy = std::ranges::any_of(model, [&](const auto& m) { return m.second == s; });
          if (!busy && uint64_t(contexts[s]) >= need && (want < 0 || contexts[s] < contexts[want])) want = s;
        }
        CHECK(table.FindSmallestFree(need) == want);
        if (want >= 0) {
          table.Bind(id, want, need);
          model[id] = want;
        }
      }
      for (uint64_t probe = 1; probe <= 10; ++probe) {
        const auto* lease = table.Find(probe);
        CHECK(bool(lease) == model.contains(probe) && (!lease || lease->context == contexts[model.at(probe)]));
      }
    }
  }
}

// ---- The five serve loops over one mock session ---------------------------------------------------------------

struct Mock {
  ffi::EngineInfo info;
  ffi::OpenRequest opened;
  ffi::Events reply;           // The events of the next step.
  bool poisoned = false, poison_open = false, refuse_open = false, poison_step = false, fatal_step = false, refuse_load = false;
  bool early_open = false;  // The open fails before the session took the request.
  bool late_open = false;   // The open fails after the session took the request.
  bool lose_opened = false;  // The line of the OPENED event does not reach the client.
  bool strict_close = false;  // The session refuses an ID that it does not run, as Hy4.1 does.
  void (*fail_close)() = nullptr;  // The close throws this, and the session keeps the request.
  int settles = 0, closes = 0, slots = 0, ticks = 0;
  std::set<uint64_t> live;  // The requests that the session opened and did not close.
};
Mock g_mock;

ffi::Event TokenOf(uint64_t id) {
  auto e = Lease(CRUCIBLE_EVENT_TOKEN);
  e.request_id = id;
  e.slot_generation = id;
  e.token = 1;
  return e;
}

template <class Base>
class MockSession : public Base {
 public:
  using Base::Base;
  ffi::SessionInfo Info() const override { return {g_mock.slots, g_mock.info.context, 16}; }
  bool Poisoned() const override { return g_mock.poisoned; }
  ffi::Events Open(uint64_t id, const ffi::OpenRequest& request) override {
    g_mock.opened = request;
    if (g_mock.refuse_open) throw ffi::Failure(CRUCIBLE_E_REFUSED, "no memory");
    if (g_mock.poison_open) {
      g_mock.poisoned = true;
      throw std::runtime_error("device failure");
    }
    auto e = Lease(CRUCIBLE_EVENT_OPENED);
    e.request_id = id;
    e.slot_generation = id;
    e.slot_context = request.slot_context ? request.slot_context : g_mock.info.context;
    if (g_mock.early_open) throw std::bad_alloc();
    ffi::Events out{e};
    g_mock.live.insert(id);
    if (g_mock.late_open) throw std::bad_alloc();
    return out;
  }
  ffi::Events Step(const std::vector<uint64_t>& ids) override {
    if (g_mock.fatal_step) throw crucible::FatalError(crucible::FatalKind::kDevice, 3, "device lost");
    if (g_mock.poison_step) {
      g_mock.poisoned = true;
      throw std::runtime_error("device failure");
    }
    if (!g_mock.reply.empty()) return std::exchange(g_mock.reply, {});
    ffi::Events out;
    for (uint64_t id : ids) out.push_back(TokenOf(id));
    return out;
  }
  ffi::Events VerifyStep(const std::vector<uint64_t>& ids) override { return Step(ids); }
  ffi::Events SpecStep(uint64_t id) override { return Step({id}); }
  void Settle() override { ++g_mock.settles; }
  void TickMaintenance() override { ++g_mock.ticks; }
  void Close(uint64_t id) override {
    ++g_mock.closes;
    if (g_mock.fail_close) g_mock.fail_close();
    if (!g_mock.live.erase(id) && g_mock.strict_close) throw ffi::UnknownRequest("unknown request ID");
  }
};

struct PlainSession final : MockSession<ffi::SessionBackend> {
  ffi::Events Prefill(uint64_t id, const std::vector<uint64_t>&, int, const ffi::PartCallback&) override {
    return {TokenOf(id)};
  }
};

struct MuseSession final : MockSession<ffi::muse_glimmer::MuseSessionBase> {
  ffi::Events PrefillChunk(uint64_t id, size_t& cursor, size_t* restored = nullptr) override {
    if (restored) *restored = 0;
    cursor = g_mock.opened.ids.size();
    return {TokenOf(id)};
  }
};

struct GlmSession final : MockSession<ffi::glm5next::Glm5NextSessionBase> {
  using MockSession::MockSession;
  ffi::Events Prefill(uint64_t id, const std::vector<uint64_t>&, int, const ffi::PartCallback&) override {
    return {TokenOf(id)};
  }
  void AttachImages(uint64_t, std::vector<ffi::glm5next::Glm5NextImageInput>) override {}
};

struct DeepseekSession final : MockSession<ffi::deepseekv41::DeepseekV41Session> {
  bool HasVisionLoaded() const noexcept override { return false; }
  uint64_t VisionImagesEncoded() const noexcept override { return 0; }
  bool UsesUnifiedKv() const noexcept override { return false; }
  bool OpenCommitsLast() const noexcept override { return !g_mock.late_open; }
  void SetEngramTokenMap(std::vector<int>) override {}
  ffi::Events OpenWithImages(uint64_t id, const ffi::OpenRequest& r,
                             std::vector<crucible::deepseekv41::Dsv41ImageInput>) override {
    return Open(id, r);
  }
  ffi::Events PrefillChunk(uint64_t id, size_t& cursor) override {
    cursor = g_mock.opened.ids.size();
    return {TokenOf(id)};
  }
};

enum class Family { kInkling2, kMuse, kGlm, kDeepseek, kNemo };
constexpr Family kFamilies[] = {Family::kInkling2, Family::kMuse, Family::kGlm, Family::kDeepseek, Family::kNemo};

template <Family family>
class MockEngine final : public ffi::EngineBackend {
 public:
  ffi::EngineInfo Info() const override { return g_mock.info; }
  std::unique_ptr<ffi::SessionBackend> CreateSession(const ffi::SessionConfig& config) override {
    g_mock.slots = config.slots;
    if constexpr (family == Family::kGlm) return std::make_unique<GlmSession>(config.slots, config);
    else if constexpr (family == Family::kMuse) return std::make_unique<MuseSession>();
    else if constexpr (family == Family::kDeepseek) return std::make_unique<DeepseekSession>();
    else return std::make_unique<PlainSession>();
  }
  void CopyLogits(int, int, float*) override {}
  int LogitRows() const override { return 0; }
};

struct Run {
  std::unique_ptr<ffi::ServeBackend> serve;
  std::vector<std::string> lines;
  std::optional<int> Send(std::string_view line) {
    lines.clear();
    return serve->Command(line);
  }
};

std::unique_ptr<Run> Start(Family family, const std::string& checkpoint) {
  g_mock = {};
  g_mock.info = {.vocab = 128, .context = 64, .prefill_rows = 16, .eos = 2, .layers = 2, .hidden = 64, .ablate_request = true};
  auto run = std::make_unique<Run>();
  const ffi::LineSink sink = [lines = &run->lines](std::string_view line) {
    if (g_mock.lose_opened && line.starts_with(R"({"event":"opened")")) throw std::bad_alloc();
    lines->emplace_back(line);
  };
  ffi::ServeConfig config{checkpoint, {"--ctx", "64", "--streams", "2"}};
  if (family == Family::kInkling2) {
    const auto& g = crucible::inkling2::kInkling2Tiny;
    g_mock.info.hidden = g.hidden;
    g_mock.info.layers = g.layers;
    run->serve = std::make_unique<ffi::inkling2::Inkling2HostServe>(
        config, sink,
        [](const ffi::LoadConfig&, const std::string&, bool) { return std::make_unique<MockEngine<Family::kInkling2>>(); });
  } else if (family == Family::kMuse) {
    run->serve = std::make_unique<ffi::muse_glimmer::MuseGlimmerHostServe>(
        config, sink,
        [](const ffi::LoadConfig&, const std::string&, ffi::muse_glimmer::DraftMode) {
          return std::make_unique<MockEngine<Family::kMuse>>();
        });
  } else if (family == Family::kGlm) {
    run->serve = std::make_unique<ffi::glm5next::Glm5NextHostServe>(
        config, sink, [](const ffi::LoadConfig&) { return std::make_unique<MockEngine<Family::kGlm>>(); });
  } else if (family == Family::kDeepseek) {
    run->serve = std::make_unique<ffi::deepseekv41::DeepseekV41HostServe>(
        config, sink, [](const ffi::LoadConfig&, bool) { return std::make_unique<MockEngine<Family::kDeepseek>>(); });
  } else {
    run->serve = ffi::StartServeBackend(config, sink);
  }
  CHECK(run->lines.size() == 1 && run->lines[0].starts_with(R"({"event":"ready","protocol":"batch-v1","family":")"));
  return run;
}

void TestMuseDraftFlags() {
  using namespace ffi::muse_glimmer;
  auto parse = [](std::vector<std::string> args) {
    DraftMode mode = DraftMode::Linear;
    MuseGlimmerHostServe serve({"model", args}, [](std::string_view) {},
        [&](const ffi::LoadConfig&, const std::string& dir, DraftMode selected) {
          CHECK_TEXT(dir, "draft");
          mode = selected;
          return std::make_unique<MockEngine<Family::kMuse>>();
        });
    return mode;
  };
  CHECK(parse({"--dflash", "draft"}) == DraftMode::Linear);
  CHECK(parse({"--dflash-adaptive", "--dflash", "draft"}) == DraftMode::Adaptive);
  CHECK(parse({"--dflash", "draft", "--dflash-tree"}) == DraftMode::Tree);
  const char* error = "muse_glimmer serve: --dflash-adaptive requires --dflash without --dflash-tree";
  CHECK_TEXT(ErrorOf([&] { parse({"--dflash-adaptive"}); }), error);
  CHECK_TEXT(ErrorOf([&] { parse({"--dflash", "draft", "--dflash-tree", "--dflash-adaptive"}); }), error);
}

// A mistyped flag must stop the start, not change the run without a word.
void TestInkling2Flags() {
  using namespace ffi::inkling2;
  const auto start = [](std::vector<std::string> args) {
    g_mock = {};
    const auto& g = crucible::inkling2::kInkling2Tiny;
    g_mock.info = {.vocab = 128, .context = 64, .prefill_rows = 16, .eos = 2, .layers = g.layers, .hidden = g.hidden};
    Inkling2HostServe serve({"model", args}, [](std::string_view) {},
                            [](const ffi::LoadConfig&, const std::string&, bool) {
                              return std::make_unique<MockEngine<Family::kInkling2>>();
                            });
  };
  for (const char* flag : {"--stream", "--dflash-adaptive", "64"})
    CHECK_TEXT(ErrorOf([&] { start({"--ctx", "64", flag}); }), "inkling2 serve: unknown argument: " + std::string(flag));
  // The host sends these to every family.
  start({"--profile", "balanced", "--admission-reserve-mib", "4096", "--fit", "off", "--kv-cache-dtype", "fp16", "--streams", "2"});
  CHECK(g_mock.slots == 2);
  CHECK_TEXT(ErrorOf([&] { start({"--fit"}); }), "inkling2 serve: missing value for --fit");
  // A skipped flag must not take the next flag as its value: that flag would have no effect and no error.
  CHECK_TEXT(ErrorOf([&] { start({"--fit", "--dflash-adaptive"}); }), "inkling2 serve: missing value for --fit");
  CHECK_TEXT(ErrorOf([&] { start({"--streams", "2", "--state-dir", "--dflash-adaptive"}); }),
             "inkling2 serve: missing value for --state-dir");
}

struct Checkpoints {
  fs::path root;
  Checkpoints() {
    std::string name = (fs::temp_directory_path() / "plugin-batch-serve-XXXXXX").string();
    CHECK(mkdtemp(name.data()));
    root = name;
    Write("glm", R"({"model_type":"glm5_next","architectures":["Glm5NextForCausalLM"],"vocab_size":128,"hidden_size":64,
      "intermediate_size":128,"num_hidden_layers":2,"num_attention_heads":2,"num_key_value_heads":2,"kv_lora_rank":16,
      "qk_nope_head_dim":8,"qk_rope_head_dim":8,"v_head_dim":8,"q_lora_rank":16,"index_head_dim":8,"index_n_heads":2,
      "index_topk":4,"index_kpool":4,"kda_num_heads":2,"kda_head_dim":8,"kda_short_conv_kernel":4,"hc_mult":4,
      "num_nextn_predict_layers":0,"max_position_embeddings":512,"eos_token_id":[2],
      "layer_types":["kda","full_attention"],"mlp_layer_types":["dense","dense"]})");
    Write("deepseek", R"({"model_type":"deepseek_v41","vocab_size":256,"hidden_size":64,"intermediate_size":128,
      "moe_intermediate_size":64,"num_hidden_layers":6,"num_attention_heads":4,"num_key_value_heads":4,
      "n_routed_experts":4,"n_shared_experts":1,"num_experts_per_tok":2,"first_k_dense_replace":2,
      "max_position_embeddings":1024,"sliding_window":6,"kv_lora_rank":32,"q_lora_rank":32,"qk_nope_head_dim":16,
      "qk_rope_head_dim":16,"v_head_dim":16,"index_head_dim":32,"index_n_heads":2,"compress_ratios":[0,0,2,2,1,1],
      "kv_source_layer_ids":[2,4],"index_source_layer_ids":[2,4,5],"engram_layer_ids":[1],"engram_num_embeddings":[1000],
      "engram_compressed_vocab_size":64,"bos_token_id":1,"eos_token_id":2})");
  }
  ~Checkpoints() { fs::remove_all(root); }
  void Write(const char* name, const char* json) const {
    fs::create_directories(root / name);
    std::ofstream(root / name / "config.json") << json;
  }
  std::string For(Family family) const {
    return family == Family::kGlm ? root / "glm" : family == Family::kDeepseek ? root / "deepseek" : root;
  }
};

constexpr const char* kTenantHex = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

// The serve derives the tenant exactly once: only for what the family's session does not derive.
void TestTenantBoundary(const Checkpoints& checkpoints) {
  const StateTenant plain = *crucible::ParseTenantHex(kTenantHex);
  for (const Family family : kFamilies) {
    const auto open = [&](const std::string& extra) {
      auto run = Start(family, checkpoints.For(family));
      run->Send(R"({"op":"open","request_id":1,"request":{"ids":[3,4],"max_tokens":4,"tenant":")" + std::string(kTenantHex) +
                "\"" + extra + "}}");
      return run->lines.at(0).find("\"opened\"") != std::string::npos;
    };
    CHECK(open("") && g_mock.opened.tenant == plain);

    // Muse has no expert routes.
    const std::string route = R"(,"think_moe_top_k":1,"think_end_id":5,"in_thinking":1)";
    CHECK(open(route) == (family != Family::kMuse));
    if (family != Family::kMuse) {
      const StateTenant routed = crucible::PhaseTenant(plain, g_mock.opened.phases);
      CHECK(routed != plain && g_mock.opened.tenant == (family == Family::kInkling2 ? routed : plain));
    }

    setenv("CRUCIBLE_ABLATE_MODE", "request", 1);
    const bool ablates = family != Family::kMuse && family != Family::kDeepseek;
    CHECK(open(R"(,"ablate":1)") == ablates);
    if (ablates) {
      const bool derived = family == Family::kInkling2 || family == Family::kGlm;
      CHECK(g_mock.opened.ablate && g_mock.opened.tenant == (derived ? crucible::AblatedTenant(plain) : plain));
    }
    if (family == Family::kInkling2) {
      CHECK(open(route + R"(,"ablate":1)"));
      CHECK(g_mock.opened.tenant == crucible::PhaseTenant(crucible::AblatedTenant(plain), g_mock.opened.phases));
    }
    unsetenv("CRUCIBLE_ABLATE_MODE");
  }
}

bool Has(const std::string& line, std::string_view text) { return line.find(text) != std::string::npos; }

// The server sends cache_breakpoints to every family whose ready line offers it.
void TestCacheBreakpoints(const Checkpoints& checkpoints) {
  const auto open = [](const std::string& breakpoints) {
    return R"({"op":"open","request_id":1,"request":{"ids":[3,4],"max_tokens":4,"cache_breakpoints":)" + breakpoints + "}}";
  };
  int offered = 0;
  for (const Family family : kFamilies) {
    auto run = Start(family, checkpoints.For(family));
    if (!Has(run->lines[0], R"("cache_breakpoints":true)")) continue;
    ++offered;
    CHECK(!run->Send(open("[1,2]")) && Has(run->lines.at(0), R"("event":"opened")"));
    CHECK((g_mock.opened.cache_breakpoints == std::vector<int>{1, 2}));
    for (const char* invalid : {"[3]", "[-1]", "[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0]"}) {
      run = Start(family, checkpoints.For(family));
      CHECK(!run->Send(open(invalid)) && Has(run->lines.at(0), "cache_breakpoints") &&
            run->lines[0].ends_with(R"("recoverable":true})"));
    }
  }
  CHECK(offered >= 2);  // Inkling 2 and Muse-Glimmer always offer it.
}

void TestLoopContract(const Checkpoints& checkpoints) {
  const std::string open = R"({"op":"open","request_id":1,"request":{"ids":[3,4],"max_tokens":4}})";
  for (const Family family : kFamilies) {
    auto run = Start(family, checkpoints.For(family));
    CHECK(!run->Send(open) && run->lines.size() == 2 && Has(run->lines[0], R"("event":"opened","request_id":1)"));
    CHECK(run->lines[1].starts_with(R"({"event":"batch_end","op":"open","engine_s":0.)"));
    CHECK(!run->Send(R"({"op":"prefill","request_id":1})") && run->lines.size() == 2);
    CHECK_TEXT(run->lines[0], R"({"event":"token","request_id":1,"slot_generation":1,"id":1})");
    CHECK(run->lines[1].starts_with(R"({"event":"batch_end","op":"prefill","cursor":2,"engine_s":0.)"));

    // A refused open keeps the loop alive. Every other refusal is not recoverable.
    CHECK(!run->Send(R"({"op":"open","request_id":2,"request":{"ids":[3],"nope":1}})"));
    CHECK(run->lines.size() == 2 && Has(run->lines[0], "nope") && run->lines[0].ends_with(R"("recoverable":true})"));
    CHECK(!run->Send(R"({"op":"nope"})") && run->lines[0].ends_with(R"("recoverable":false})"));
    CHECK(!run->Send("[") && run->lines.size() == 2 && run->lines[0].ends_with(R"("recoverable":false})"));
    const bool empty_op = family == Family::kInkling2 || family == Family::kMuse;
    CHECK(run->lines[1].starts_with(empty_op ? R"({"event":"batch_end","op":"","engine_s")"
                                             : R"({"event":"batch_end","op":"invalid","engine_s")"));
    CHECK(!run->Send(R"({"op":"ping"})") && run->lines.size() == 1);
    CHECK(!run->Send(R"({"op":"close","request_id":1})") && run->lines.size() == 1 && g_mock.closes == 1);
    CHECK(run->serve->Finish() == 0);
    const bool settles = family != Family::kInkling2 && family != Family::kGlm;
    CHECK(g_mock.settles == (settles ? 1 : 0));
  }
}

// A command after the shutdown must not look like a command that ran and printed nothing.
void TestCommandAfterShutdown(const Checkpoints& checkpoints) {
  for (const Family family : kFamilies) {
    auto run = Start(family, checkpoints.For(family));
    // The command reports the end itself: no later line has to find it.
    CHECK(run->Send(R"({"op":"shutdown"})") == 0 && run->lines.size() == 1);
    CHECK(run->lines[0].starts_with(R"({"event":"batch_end","op":"shutdown",)"));
    CHECK(run->Send(R"({"op":"ping"})") == 0);
    if (family == Family::kNemo) CHECK(run->lines.size() == 2 && Has(run->lines[0], "has ended"));
    else CHECK(run->lines.empty());
    CHECK(run->serve->Finish() == 0);

    // A poisoned loop keeps its own status.
    if (family == Family::kNemo) continue;
    run = Start(family, checkpoints.For(family));
    g_mock.poisoned = true;
    CHECK(run->Send(R"({"op":"step","request_ids":[1]})") == 1);
    CHECK(run->Send(R"({"op":"ping"})") == 1 && run->lines.empty());
  }
}

// A shutdown that runs out of memory either did not happen or ended the loop, and its own status says which.
void TestShutdownOutOfMemory(const Checkpoints& checkpoints) {
  int ended = 0;
  for (long allocations = 0;; ++allocations) {
    auto run = Start(Family::kInkling2, checkpoints.For(Family::kInkling2));
    run->lines.reserve(8);
    g_fail_in = allocations;
    const auto exit = run->Send(R"({"op":"shutdown"})");
    const bool failed = g_fail_in < 0;
    g_fail_in = -1;
    CHECK(!exit || exit == 0);
    CHECK(Has(run->lines.back(), "\"batch_end\""));
    ended += failed && exit;
    CHECK(run->Send(R"({"op":"ping"})") == exit && run->lines.size() == (exit ? 0 : 1));
    if (!failed) break;
  }
  CHECK(ended > 0);
}

// DeepSeek-V4.1 reads the request in place, so a bad request can come before the op. The reply is still that of an open.
void TestRequestBeforeOp(const Checkpoints& checkpoints) {
  auto run = Start(Family::kDeepseek, checkpoints.For(Family::kDeepseek));
  CHECK(!run->Send(R"({"request_id":1,"request":{"ids":[3],"nope":1},"op":"open"})") && run->lines.size() == 2);
  CHECK(Has(run->lines[0], "nope") && run->lines[0].ends_with(R"("recoverable":true})"));
  CHECK(run->lines[1].starts_with(R"({"event":"batch_end","op":"open",)"));
}

void TestPoisonAndFatal(const Checkpoints& checkpoints) {
  const std::string open = R"({"op":"open","request_id":1,"request":{"ids":[3,4],"max_tokens":4}})";
  for (const Family family : kFamilies) {
    auto run = Start(family, checkpoints.For(family));
    run->Send(open);
    run->Send(R"({"op":"prefill","request_id":1})");
    g_mock.poison_step = true;
    CHECK(run->Send(R"({"op":"step","request_ids":[1]})") == 1);
    CHECK(run->lines.size() == 2);
    CHECK_TEXT(run->lines[0], R"({"event":"error","error":"device failure","recoverable":false})");
    CHECK(run->lines[1].starts_with(R"({"event":"batch_end","op":"step",)"));
    CHECK(run->serve->Finish() == 1);

    // A failed open is recoverable only while the session is healthy.
    run = Start(family, checkpoints.For(family));
    g_mock.poison_open = true;
    CHECK(run->Send(open) == 1);
    CHECK_TEXT(run->lines.at(0), R"({"event":"error","error":"device failure","recoverable":false})");

    run = Start(family, checkpoints.For(family));
    run->Send(open);
    run->Send(R"({"op":"prefill","request_id":1})");
    g_mock.fatal_step = true;
    bool fatal = false;
    try {
      run->Send(R"({"op":"step","request_ids":[1]})");
    } catch (const crucible::FatalError&) {
      fatal = true;
    }
    CHECK(fatal && run->lines.empty());
  }
}

void TestSlotPolicy(const Checkpoints& checkpoints) {
  for (const Family family : {Family::kInkling2, Family::kMuse, Family::kGlm}) {
    auto run = Start(family, checkpoints.For(family));
    const auto open = [&](int id, int max_tokens) {
      run->Send(R"({"op":"open","request_id":)" + std::to_string(id) + R"(,"request":{"ids":[3],"max_tokens":)" +
                std::to_string(max_tokens) + "}}");
      return run->lines.at(0);
    };
    CHECK(Has(open(1, 64), "opened") && g_mock.opened.slot_context == 64);
    CHECK(Has(open(1, 4), "duplicate active request_id"));
    CHECK(Has(open(2, 65), "no free slot fits the requested prompt and max_tokens"));
    CHECK(Has(open(2, 4), "opened") && Has(open(3, 4), "no free slot"));
    run->Send(R"({"op":"close","request_id":2})");
    CHECK(Has(open(3, 4), "opened"));
    run->Send(R"({"op":"close","request_id":2})");
    CHECK(Has(run->lines.at(0), "unknown request_id for close"));
    run->Send(R"({"op":"prefill","request_id":2})");
    CHECK(Has(run->lines.at(0), "unknown request_id for prefill"));
    run->Send(R"({"op":"prefill","request_id":1,"request_ids":[3],"every":1})");
    CHECK(Has(run->lines.at(0), "interleaved prefill is not supported"));
  }
}

// A finished, failed or paused request gives its slot back. A refused open takes none.
void TestSlotRelease(const Checkpoints& checkpoints) {
  for (const Family family : {Family::kInkling2, Family::kMuse, Family::kGlm}) {
    auto run = Start(family, checkpoints.For(family));
    const auto open = [&](int id) {
      run->Send(R"({"op":"open","request_id":)" + std::to_string(id) + R"(,"request":{"ids":[3],"max_tokens":4}})");
      return run->lines.at(0);
    };
    CHECK(Has(open(9), "opened"));
    g_mock.refuse_open = true;
    CHECK(Has(open(1), "no memory"));
    g_mock.refuse_open = false;
    int id = 1;
    for (const int kind : {int(CRUCIBLE_EVENT_DONE), int(CRUCIBLE_EVENT_ERROR), int(ffi::kEventPaused)}) {
      CHECK(Has(open(id), "opened") && Has(open(id + 1), "no free slot"));
      auto e = TokenOf(uint64_t(id));
      e.kind = kind;
      g_mock.reply = {e};
      run->Send(R"({"op":"step","request_ids":[)" + std::to_string(id++) + "]}");
      CHECK(run->lines.size() == 2);
    }
    CHECK(Has(open(id), "opened"));
  }
}

// An open can fail before the session takes the request, after it, or when its OPENED event goes to the client. The
// error promises a recovery only when the session holds no request afterwards, and then each slot is free again.
void TestOpenRollback(const Checkpoints& checkpoints) {
  const auto open = [](int id) {
    return R"({"op":"open","request_id":)" + std::to_string(id) + R"(,"request":{"ids":[3,4],"max_tokens":4}})";
  };
  bool Mock::*const fails[] = {&Mock::refuse_open, &Mock::early_open, &Mock::late_open, &Mock::lose_opened};
  void (*const closes[])() = {[] { throw std::bad_alloc(); },
                              [] { throw ffi::Failure(CRUCIBLE_E_REFUSED, "no inference"); },
                              [] { throw ffi::Failure(CRUCIBLE_E_INVALID_ARGUMENT, "invalid slot state"); },
                              [] { throw std::invalid_argument("invalid slot state"); }};
  const auto goes_on = [&](Run& run) {
    CHECK(!run.Send(open(1)) && run.lines.size() == 2);
    CHECK(run.lines[0].starts_with(R"({"event":"error")") && run.lines[0].ends_with(R"("recoverable":true})"));
    CHECK(g_mock.live.empty());
    g_mock.refuse_open = g_mock.early_open = g_mock.late_open = g_mock.lose_opened = false;
    for (const int id : {1, 2}) {
      run.Send(open(id));
      CHECK(Has(run.lines.at(0), "\"opened\""));
    }
    CHECK(g_mock.live.size() == 2);
  };
  for (const Family family : {Family::kInkling2, Family::kMuse, Family::kGlm}) {
    for (const auto fail : fails) {
      for (const bool strict : {false, true}) {
        auto run = Start(family, checkpoints.For(family));
        g_mock.*fail = true;
        g_mock.strict_close = strict;
        goes_on(*run);
      }
      // No other answer to the close says that the session has no request, so the slot can be lost.
      for (const auto close : closes) {
        auto run = Start(family, checkpoints.For(family));
        g_mock.*fail = true;
        g_mock.fail_close = close;
        CHECK(run->Send(open(1)) == 1 && run->lines.size() == 2);
        CHECK(run->lines[0].starts_with(R"({"event":"error")") && run->lines[0].ends_with(R"("recoverable":false})"));
        CHECK(run->Send(open(2)) == 1 && run->lines.empty());
        CHECK(run->serve->Finish() == 1);
      }
    }
  }

  // The session of DeepSeek-V4.1 owns the slots, and the mock takes its slot first, as the GPU session does.
  auto run = Start(Family::kDeepseek, checkpoints.For(Family::kDeepseek));
  g_mock.late_open = true;
  CHECK(run->Send(open(1)) == 1 && run->lines.size() == 2);
  CHECK(run->lines[0].starts_with(R"({"event":"error")") && run->lines[0].ends_with(R"("recoverable":false})"));

  run = Start(Family::kDeepseek, checkpoints.For(Family::kDeepseek));
  g_mock.lose_opened = true;
  goes_on(*run);
  for (const auto close : closes) {
    run = Start(Family::kDeepseek, checkpoints.For(Family::kDeepseek));
    g_mock.lose_opened = true;
    g_mock.fail_close = close;
    CHECK(run->Send(open(1)) == 1 && run->lines.at(0).ends_with(R"("recoverable":false})"));
  }
}

// The real CPU session of DeepSeek-V4.1, which owns its slots: an error that a client may recover from leaves the one
// slot free.
void TestDeepseekOpenOutOfMemory(const Checkpoints& checkpoints) {
  using namespace ffi::deepseekv41;
  struct HostEngine final : ffi::EngineBackend {
    crucible::deepseekv41::DeepseekV41Config config;
    explicit HostEngine(const std::string& dir) : config(LoadValidatedConfig(dir)) {}
    ffi::EngineInfo Info() const override { return g_mock.info; }
    std::unique_ptr<ffi::SessionBackend> CreateSession(const ffi::SessionConfig& session) override {
      return std::make_unique<DeepseekV41HostSession>(config, nullptr, nullptr, g_mock.info.context, session, 16);
    }
    void CopyLogits(int, int, float*) override {}
    int LogitRows() const override { return 0; }
  };
  const std::string dir = checkpoints.For(Family::kDeepseek);
  const auto open = [](int id) {
    return R"({"op":"open","request_id":)" + std::to_string(id) + R"(,"request":{"ids":[3,4],"max_tokens":4}})";
  };
  const std::string first = open(1);
  int refused = 0;
  for (long allocations = 0;; ++allocations) {
    g_mock = {};
    g_mock.info = {.vocab = 256, .context = 64, .prefill_rows = 16, .eos = 2, .layers = 6, .hidden = 64};
    std::vector<std::string> lines;
    lines.reserve(8);
    DeepseekV41HostServe serve({dir, {"--ctx", "64", "--streams", "1"}},
                               [&](std::string_view line) { lines.emplace_back(line); },
                               [&](const ffi::LoadConfig&, bool) { return std::make_unique<HostEngine>(dir); });
    lines.clear();
    bool ended = false;
    g_fail_in = allocations;
    try {
      CHECK(!serve.Command(first));
    } catch (const std::bad_alloc&) {
      ended = true;  // The batch_end line itself: the C layer ends the loop.
    }
    const bool failed = g_fail_in < 0;
    g_fail_in = -1;
    if (!failed) break;
    if (ended || !lines.at(0).ends_with(R"("recoverable":true})")) continue;
    ++refused;
    lines.clear();
    CHECK(!serve.Command(open(2)));
    if (!Has(lines.at(0), "\"opened\"")) std::fprintf(stderr, "after %ld allocations: %s\n", allocations, lines[0].c_str());
    CHECK(Has(lines.at(0), "\"opened\""));
  }
  CHECK(refused > 5);
}

// An allocation can fail at each point of an open. The host closes no request after an error reply, so the session must
// not keep one.
void TestOpenOutOfMemory(const Checkpoints& checkpoints) {
  const auto open = [](int id) {
    return R"({"op":"open","request_id":)" + std::to_string(id) + R"(,"request":{"ids":[3,4],"max_tokens":4}})";
  };
  const std::string first = open(1);
  for (const Family family : {Family::kInkling2, Family::kMuse, Family::kGlm, Family::kDeepseek}) {
    int refused = 0;
    for (long allocations = 0;; ++allocations) {
      auto run = Start(family, checkpoints.For(family));
      run->lines.reserve(4);
      bool ended = false;
      g_fail_in = allocations;
      try {
        CHECK(!run->Send(first));
      } catch (const std::bad_alloc&) {
        ended = true;  // The batch_end line itself: the C layer ends the loop.
      }
      const bool failed = g_fail_in < 0;
      g_fail_in = -1;
      if (!failed) break;
      if (ended) continue;
      if (Has(run->lines.at(0), "\"opened\"")) {
        CHECK(g_mock.live.contains(1));
      } else {
        ++refused;
        CHECK(run->lines.at(0).starts_with(R"({"event":"error")"));
        CHECK(g_mock.live.empty());
        run->Send(open(2));
        CHECK(Has(run->lines.at(0), "\"opened\""));
      }
      run->Send(open(3));
      CHECK(Has(run->lines.at(0), "\"opened\"") && g_mock.live.size() == 2);
    }
    CHECK(refused > 10);
  }
}

// The idle operations drive the maintenance of the session.
void TestMaintenance(const Checkpoints& checkpoints) {
  for (const Family family : {Family::kGlm, Family::kDeepseek, Family::kNemo}) {
    auto run = Start(family, checkpoints.For(family));
    run->Send(R"({"op":"ping"})");
    CHECK(g_mock.ticks == 1);
    run->Send(R"({"op":"kv_pool_status"})");
    CHECK(g_mock.ticks == 2 && run->lines.size() == 2 && Has(run->lines[0], R"("supported":false)"));
  }
}

// NemoChonk keeps its own verifier. It alone reports pass_rows and maps an admission refusal to exit status 4.
void TestNemoKeepsItsVerifier(const Checkpoints& checkpoints) {
  auto run = Start(Family::kNemo, checkpoints.For(Family::kNemo));
  run->Send(R"({"op":"open","request_id":1,"request":{"ids":[3,4],"max_tokens":4}})");
  run->Send(R"({"op":"prefill","request_id":1})");
  run->Send(R"({"op":"verify_step","request_ids":[1]})");
  CHECK(run->lines.size() == 2 && run->lines[1].starts_with(R"({"event":"batch_end","op":"verify_step","pass_rows":1,)"));
  g_mock = {};
  g_mock.refuse_load = true;
  std::vector<std::string> lines;
  try {
    ffi::StartServeBackend({"ckpt", {"--streams", "1"}}, [&](std::string_view line) { lines.emplace_back(line); });
    CHECK(false);
  } catch (const ffi::ServeEnded& e) {
    CHECK(e.ExitStatus() == 4 && e.Status() == CRUCIBLE_E_REFUSED);
  }
  CHECK(lines.size() == 1);
  CHECK_TEXT(lines[0], R"({"event":"admission_refused","error":"memory"})");
}
}  // namespace

std::unique_ptr<crucible::ffi::EngineBackend> crucible::ffi::LoadEngineBackend(const LoadConfig&) {
  if (g_mock.refuse_load) throw crucible::AdmissionRefused("memory");
  return std::make_unique<MockEngine<Family::kNemo>>();
}

// The mock engines never start the grammar service, so this test links without the constraint library.
std::shared_ptr<crucible::ConstraintVocab> crucible::LoadConstraintVocab(const std::string&, const ConstraintFamily&) {
  return nullptr;
}
std::shared_ptr<crucible::ConstraintService> crucible::StartConstraintService(
    std::function<std::shared_ptr<ConstraintVocab>()>) {
  return nullptr;
}
crucible::ConstraintFactory crucible::ServeConstraintFactory(std::shared_ptr<ConstraintService>, int, int) { return {}; }

int main() {
  unsetenv("CRUCIBLE_ABLATE_MODE");
  TestScalarReaders();
  TestOpenFields();
  TestConstraintSpec();
  TestHostSampling();
  TestMuseFilteredVerification();
  TestEnvelope();
  TestLineFormats();
  TestEventLines();
  TestServeFlags();
  TestMuseDraftFlags();
  TestInkling2Flags();
  TestSlotTable();
  const Checkpoints checkpoints;
  TestTenantBoundary(checkpoints);
  TestCacheBreakpoints(checkpoints);
  TestLoopContract(checkpoints);
  TestCommandAfterShutdown(checkpoints);
  TestShutdownOutOfMemory(checkpoints);
  TestRequestBeforeOp(checkpoints);
  TestPoisonAndFatal(checkpoints);
  TestSlotPolicy(checkpoints);
  TestSlotRelease(checkpoints);
  TestOpenRollback(checkpoints);
  TestDeepseekOpenOutOfMemory(checkpoints);
  TestOpenOutOfMemory(checkpoints);
  TestMaintenance(checkpoints);
  TestNemoKeepsItsVerifier(checkpoints);
  std::puts("plugin_batch_serve_test: pass");
}
