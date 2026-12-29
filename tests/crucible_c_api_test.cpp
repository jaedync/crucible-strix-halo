// Unit tests of the engine C ABI (engine/ffi/crucible_c_api.h) on the CPU fake backend (engine/ffi/fake_backend.cc).
// The checks: handles, struct sizes, argument checks, the owner thread, reentrancy, error codes, poisoning, idempotent
// close, and that a request's tokens do not depend on batching or speculation.
#include "../engine/ffi/crucible_c_api.h"
#include "../engine/ffi/fake_backend.h"
#include "../engine/runtime/fatal.h"

#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace fake = crucible::ffi::fake;

#define CHECK(cond)                                                                    \
  do {                                                                                 \
    if (!(cond)) {                                                                     \
      std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #cond);   \
      std::abort();                                                                    \
    }                                                                                  \
  } while (0)
#define CHECK_RC(expr, want)                                                                              \
  do {                                                                                                    \
    const int32_t rc_ = (expr);                                                                           \
    if (rc_ != (want)) {                                                                                  \
      std::fprintf(stderr, "%s:%d: %s returned %d, want %d (%s)\n", __FILE__, __LINE__, #expr, int(rc_), \
                   int(want), LastError().c_str());                                                       \
      std::abort();                                                                                       \
    }                                                                                                     \
  } while (0)

namespace {

std::string LastError() {
  const size_t n = crucible_last_error(nullptr, 0);
  std::string text(n + 1, '\0');
  crucible_last_error(text.data(), text.size());
  text.resize(n);
  return text;
}

struct Seen {
  int32_t kind;
  uint64_t id;
  int32_t token;
  int32_t stopped;
  uint64_t prompt_tokens, completion_tokens;
  int32_t slot_context;
  int32_t has_draft;
  int64_t proposed, accepted, steps;
  std::string message;
};

struct Collector {
  std::vector<Seen> events;
  crucible_session_t* reenter = nullptr;  // when set, the callback tries a nested call
  int32_t reenter_rc = 1;
  static void Callback(const crucible_event_t* e, void* user) {
    auto* self = static_cast<Collector*>(user);
    CHECK(e != nullptr && e->struct_size == sizeof(crucible_event_t));
    self->events.push_back(Seen{e->kind, e->request_id, e->token, e->stopped, e->prompt_tokens, e->completion_tokens,
                                e->slot_context, e->has_draft, e->draft_proposed, e->draft_accepted, e->draft_steps,
                                e->message ? std::string(e->message) : std::string()});
    if (self->reenter) self->reenter_rc = crucible_session_close(self->reenter, 12345);
  }
  std::vector<int> Tokens(uint64_t id) const {
    std::vector<int> out;
    for (const auto& e : events)
      if (e.kind == CRUCIBLE_EVENT_TOKEN && e.id == id) out.push_back(e.token);
    return out;
  }
  const Seen* Done(uint64_t id) const {
    for (const auto& e : events)
      if (e.kind == CRUCIBLE_EVENT_DONE && e.id == id) return &e;
    return nullptr;
  }
  bool Has(int32_t kind, uint64_t id) const {
    return std::any_of(events.begin(), events.end(), [&](const Seen& e) { return e.kind == kind && e.id == id; });
  }
};

std::vector<int> Expected(const std::vector<int>& ids, int max_tokens, const std::set<int>& stops, uint64_t seed = 0,
                          bool sampled = false) {
  const uint64_t hash = fake::PromptHash(ids);
  std::vector<int> out;
  int last = ids.back();
  for (int count = 0; count < max_tokens; ++count) {
    const int token = fake::NextToken(hash, last, size_t(count), seed, sampled);
    out.push_back(token);
    if (stops.contains(token)) break;
    last = token;
  }
  return out;
}

crucible_engine_t* Load(const char* checkpoint = "fake", int context = 4096) {
  crucible_load_cfg_t cfg{};
  cfg.struct_size = sizeof cfg;
  cfg.checkpoint = checkpoint;
  cfg.context = context;
  cfg.prefill_rows = -1;
  cfg.mtp_window = -1;
  crucible_engine_t* engine = nullptr;
  CHECK_RC(crucible_engine_load(&cfg, &engine), CRUCIBLE_OK);
  CHECK(engine != nullptr);
  return engine;
}

crucible_session_t* Session(crucible_engine_t* engine, int slots = 4) {
  crucible_session_cfg_t cfg{};
  cfg.struct_size = sizeof cfg;
  cfg.slots = slots;
  crucible_session_t* session = nullptr;
  CHECK_RC(crucible_session_create(engine, &cfg, &session), CRUCIBLE_OK);
  CHECK(session != nullptr);
  return session;
}

crucible_open_req_t Request(const std::vector<int>& ids, int max_tokens, int spec = 0) {
  crucible_open_req_t req{};
  req.struct_size = sizeof req;
  req.ids = ids.data();
  req.n_ids = ids.size();
  req.max_tokens = max_tokens;
  req.spec = spec;
  req.stop_mode = CRUCIBLE_STOP_LIST;  // no stop IDs: runs max_tokens
  req.top_p = 1;
  req.repetition_penalty = 1;
  return req;
}

// Open, prefill until the first token, then plain steps until done.
std::vector<int> RunSolo(crucible_session_t* s, uint64_t id, const crucible_open_req_t& req, Collector& c) {
  CHECK_RC(crucible_session_open(s, id, &req, Collector::Callback, &c), CRUCIBLE_OK);
  CHECK(c.Has(CRUCIBLE_EVENT_OPENED, id));
  while (c.Tokens(id).empty() && !c.Done(id))
    CHECK_RC(crucible_session_prefill(s, id, nullptr, 0, 0, Collector::Callback, &c), CRUCIBLE_OK);
  while (!c.Done(id)) {
    CHECK_RC(crucible_session_settle(s), CRUCIBLE_OK);
    CHECK_RC(crucible_session_step(s, &id, 1, Collector::Callback, &c), CRUCIBLE_OK);
  }
  return c.Tokens(id);
}

void TestVersionAndLoadArguments() {
  CHECK(crucible_abi_version() == CRUCIBLE_ABI_VERSION);
  crucible_engine_t* engine = nullptr;
  crucible_load_cfg_t cfg{};
  cfg.struct_size = sizeof cfg;
  cfg.checkpoint = "fake";
  cfg.context = 64;
  cfg.prefill_rows = -1;
  cfg.mtp_window = -1;
  CHECK_RC(crucible_engine_load(nullptr, &engine), CRUCIBLE_E_INVALID_ARGUMENT);
  CHECK(!LastError().empty());
  CHECK_RC(crucible_engine_load(&cfg, nullptr), CRUCIBLE_E_INVALID_ARGUMENT);
  crucible_load_cfg_t bad = cfg;
  bad.struct_size = 0;
  CHECK_RC(crucible_engine_load(&bad, &engine), CRUCIBLE_E_ABI);
  bad.struct_size = sizeof cfg + 8;
  CHECK_RC(crucible_engine_load(&bad, &engine), CRUCIBLE_E_ABI);
  bad = cfg;
  bad.checkpoint = nullptr;
  CHECK_RC(crucible_engine_load(&bad, &engine), CRUCIBLE_E_INVALID_ARGUMENT);
  bad = cfg;
  bad.context = 0;
  CHECK_RC(crucible_engine_load(&bad, &engine), CRUCIBLE_E_INVALID_ARGUMENT);
  bad = cfg;
  bad.prefill_rows = 5000;
  CHECK_RC(crucible_engine_load(&bad, &engine), CRUCIBLE_E_INVALID_ARGUMENT);
  bad = cfg;
  bad.checkpoint = "fake:load_error";
  CHECK_RC(crucible_engine_load(&bad, &engine), CRUCIBLE_E_ENGINE);
  CHECK(LastError().find("fake load error") != std::string::npos);
  bad.checkpoint = "/models/real";
  CHECK_RC(crucible_engine_load(&bad, &engine), CRUCIBLE_E_INVALID_ARGUMENT);
  CHECK(engine == nullptr);
  CHECK_RC(crucible_engine_free(nullptr), CRUCIBLE_OK);
  CHECK_RC(crucible_session_free(nullptr), CRUCIBLE_OK);
}

void TestLastErrorCutsAtUtf8Boundary() {
  crucible_load_cfg_t cfg{};
  cfg.struct_size = sizeof cfg;
  cfg.checkpoint = "fake:\xc3\xa9\xc3\xa9";  // "fake:éé": an unknown option, echoed in the message
  cfg.context = 64;
  cfg.prefill_rows = -1;
  cfg.mtp_window = -1;
  crucible_engine_t* engine = nullptr;
  CHECK_RC(crucible_engine_load(&cfg, &engine), CRUCIBLE_E_INVALID_ARGUMENT);
  const std::string full = LastError();
  const size_t at = full.find("\xc3\xa9");
  CHECK(at != std::string::npos);
  char buf[64];
  std::memset(buf, 'x', sizeof buf);
  // Room for the text before "é" and one byte of it: the cut must drop the partial character.
  CHECK(crucible_last_error(buf, at + 2) == full.size());
  CHECK(std::strlen(buf) == at);
  CHECK(std::string(buf) == full.substr(0, at));
  CHECK(crucible_last_error(buf, 1) == full.size() && buf[0] == '\0');
}

void TestInfoAndSessionLifetime() {
  crucible_engine_t* engine = Load("fake", 2048);
  crucible_engine_info_t info{};
  info.struct_size = sizeof info;
  CHECK_RC(crucible_engine_get_info(engine, &info), CRUCIBLE_OK);
  CHECK(info.abi_version == CRUCIBLE_ABI_VERSION && info.vocab == fake::kVocab && info.context == 2048 &&
        info.eos == fake::kEos && info.is_fake == 1);
  info.struct_size = 4;
  CHECK_RC(crucible_engine_get_info(engine, &info), CRUCIBLE_E_ABI);
  CHECK_RC(crucible_engine_get_info(engine, nullptr), CRUCIBLE_E_INVALID_ARGUMENT);

  crucible_session_cfg_t cfg{};
  cfg.struct_size = sizeof cfg;
  crucible_session_t* session = nullptr;
  cfg.slots = 0;
  CHECK_RC(crucible_session_create(engine, &cfg, &session), CRUCIBLE_E_INVALID_ARGUMENT);
  cfg.slots = 17;
  CHECK_RC(crucible_session_create(engine, &cfg, &session), CRUCIBLE_E_INVALID_ARGUMENT);
  cfg.slots = 2;
  cfg.cache_mib = 16;
  CHECK_RC(crucible_session_create(engine, &cfg, &session), CRUCIBLE_E_INVALID_ARGUMENT);
  CHECK_RC(crucible_session_create(nullptr, &cfg, &session), CRUCIBLE_E_INVALID_ARGUMENT);
  CHECK(session == nullptr);
  session = Session(engine, 2);
  crucible_session_info_t sinfo{};
  sinfo.struct_size = sizeof sinfo;
  CHECK_RC(crucible_session_get_info(session, &sinfo), CRUCIBLE_OK);
  CHECK(sinfo.slots == 2 && sinfo.context == 2048);
  // One session per engine in ABI version 1, and the engine outlives it.
  crucible_session_t* second = nullptr;
  cfg.cache_mib = 0;
  CHECK_RC(crucible_session_create(engine, &cfg, &second), CRUCIBLE_E_BUSY);
  CHECK_RC(crucible_engine_free(engine), CRUCIBLE_E_BUSY);
  CHECK_RC(crucible_session_free(session), CRUCIBLE_OK);
  // The serve slots are set up once per load: a second session needs a new load.
  CHECK_RC(crucible_session_create(engine, &cfg, &second), CRUCIBLE_E_BUSY);
  CHECK(second == nullptr);
  CHECK_RC(crucible_engine_free(engine), CRUCIBLE_OK);
}

void TestGreedyRunAndIdempotentClose() {
  crucible_engine_t* engine = Load("fake", 512);
  crucible_session_t* s = Session(engine, 2);
  const std::vector<int> ids{5, 6, 7, 8, 9, 10, 11, 12, 13, 14};
  Collector c;
  const auto req = Request(ids, 12);
  const auto tokens = RunSolo(s, 1, req, c);
  CHECK(tokens == Expected(ids, 12, {}));
  const Seen* done = c.Done(1);
  CHECK(done && done->prompt_tokens == ids.size() && done->completion_tokens == 12 && done->stopped == 0 &&
        done->slot_context == 512 && done->has_draft == 0);
  for (const auto& e : c.events)
    if (e.kind == CRUCIBLE_EVENT_OPENED) CHECK(e.slot_context == 512);
  // Done erased the request: close is a no-op, twice, and so is an unknown ID.
  CHECK_RC(crucible_session_close(s, 1), CRUCIBLE_OK);
  CHECK_RC(crucible_session_close(s, 1), CRUCIBLE_OK);
  CHECK_RC(crucible_session_close(s, 99), CRUCIBLE_OK);
  // A closed active request is gone: a step with it is a bad argument and the session stays usable.
  Collector d;
  CHECK_RC(crucible_session_open(s, 2, &req, Collector::Callback, &d), CRUCIBLE_OK);
  CHECK_RC(crucible_session_close(s, 2), CRUCIBLE_OK);
  const uint64_t two = 2;
  CHECK_RC(crucible_session_step(s, &two, 1, Collector::Callback, &d), CRUCIBLE_E_INVALID_ARGUMENT);
  Collector e;
  CHECK(RunSolo(s, 3, req, e) == tokens);  // the same request again: the same tokens
  CHECK_RC(crucible_session_free(s), CRUCIBLE_OK);
  CHECK_RC(crucible_engine_free(engine), CRUCIBLE_OK);
}

void TestStopIds() {
  crucible_engine_t* engine = Load();
  crucible_session_t* s = Session(engine);
  const std::vector<int> ids{40, 41, 42};
  const auto plain = Expected(ids, 10, {});
  const std::vector<int> stop{plain[2]};
  auto req = Request(ids, 10);
  req.stop_ids = stop.data();
  req.n_stop_ids = stop.size();
  Collector c;
  const auto tokens = RunSolo(s, 7, req, c);
  CHECK(tokens == Expected(ids, 10, {plain[2]}));
  CHECK(c.Done(7)->stopped == 1 && c.Done(7)->completion_tokens == tokens.size());
  req.stop_mode = 2;
  Collector d;
  CHECK_RC(crucible_session_open(s, 8, &req, Collector::Callback, &d), CRUCIBLE_E_INVALID_ARGUMENT);
  // The default stop set is EOS and the end-of-turn ID.
  req.stop_mode = CRUCIBLE_STOP_DEFAULT;
  req.stop_ids = nullptr;
  req.n_stop_ids = 0;
  Collector e;
  CHECK(RunSolo(s, 9, req, e) == Expected(ids, 10, {fake::kEos, fake::kEndOfTurn}));
  CHECK_RC(crucible_session_free(s), CRUCIBLE_OK);
  CHECK_RC(crucible_engine_free(engine), CRUCIBLE_OK);
}

void TestOpenValidation() {
  crucible_engine_t* engine = Load("fake", 64);
  crucible_session_t* s = Session(engine, 1);
  const std::vector<int> ids{1, 2, 3};
  Collector c;
  auto check = [&](crucible_open_req_t req, uint64_t id, int32_t want) {
    CHECK_RC(crucible_session_open(s, id, &req, Collector::Callback, &c), want);
  };
  const auto good = Request(ids, 4);
  check(good, 0, CRUCIBLE_E_INVALID_ARGUMENT);
  auto r = good; r.n_ids = 0; check(r, 1, CRUCIBLE_E_INVALID_ARGUMENT);
  r = good; r.ids = nullptr; check(r, 1, CRUCIBLE_E_INVALID_ARGUMENT);
  const std::vector<int> big{1, fake::kVocab};
  r = good; r.ids = big.data(); r.n_ids = big.size(); check(r, 1, CRUCIBLE_E_INVALID_ARGUMENT);
  r = good; r.max_tokens = 0; check(r, 1, CRUCIBLE_E_INVALID_ARGUMENT);
  r = good; r.max_tokens = 62; check(r, 1, CRUCIBLE_E_INVALID_ARGUMENT);  // 3 + 62 > 64
  r = good; r.spec = 8; check(r, 1, CRUCIBLE_E_INVALID_ARGUMENT);
  r = good; r.temperature = std::numeric_limits<double>::quiet_NaN(); check(r, 1, CRUCIBLE_E_INVALID_ARGUMENT);
  r = good; r.top_p = 1.5; check(r, 1, CRUCIBLE_E_INVALID_ARGUMENT);
  r = good; r.n_stop_ids = 1; r.stop_ids = nullptr; check(r, 1, CRUCIBLE_E_INVALID_ARGUMENT);
  r = good; r.struct_size = 8; check(r, 1, CRUCIBLE_E_ABI);
  CHECK_RC(crucible_session_open(s, 1, nullptr, Collector::Callback, &c), CRUCIBLE_E_INVALID_ARGUMENT);
  CHECK_RC(crucible_session_open(s, 1, &good, nullptr, nullptr), CRUCIBLE_E_INVALID_ARGUMENT);
  CHECK(c.events.empty());
  check(good, 1, CRUCIBLE_OK);
  check(good, 1, CRUCIBLE_E_INVALID_ARGUMENT);  // already active
  check(good, 2, CRUCIBLE_E_INVALID_ARGUMENT);  // one slot, in use
  CHECK_RC(crucible_session_close(s, 1), CRUCIBLE_OK);
  check(good, 2, CRUCIBLE_OK);  // the slot is free again
  CHECK_RC(crucible_session_free(s), CRUCIBLE_OK);
  CHECK_RC(crucible_engine_free(engine), CRUCIBLE_OK);
}

void TestBatchAndSpeculationKeepTokens() {
  crucible_engine_t* engine = Load();
  crucible_session_t* s = Session(engine, 4);
  const std::vector<int> a{3, 1, 4, 1, 5}, b{9, 2, 6}, d{5, 3, 5, 8, 9, 7, 9};
  Collector c;
  const auto ra = Request(a, 9), rb = Request(b, 6, 3), rd = Request(d, 11, 2);
  CHECK_RC(crucible_session_open(s, 1, &ra, Collector::Callback, &c), CRUCIBLE_OK);
  CHECK_RC(crucible_session_open(s, 2, &rb, Collector::Callback, &c), CRUCIBLE_OK);
  CHECK_RC(crucible_session_open(s, 3, &rd, Collector::Callback, &c), CRUCIBLE_OK);
  for (uint64_t id = 1; id <= 3; ++id)
    while (c.Tokens(id).empty()) CHECK_RC(crucible_session_prefill(s, id, nullptr, 0, 0, Collector::Callback, &c), CRUCIBLE_OK);
  // A plain step refuses a speculative request; spec_step refuses a plain one.
  const uint64_t both[2] = {1, 2};
  CHECK_RC(crucible_session_step(s, both, 2, Collector::Callback, &c), CRUCIBLE_E_INVALID_ARGUMENT);
  CHECK_RC(crucible_session_spec_step(s, 1, Collector::Callback, &c), CRUCIBLE_E_INVALID_ARGUMENT);
  // Mixed packed verify passes, then single spec steps for request 3.
  int guard = 0;
  while (!(c.Done(1) && c.Done(2)) && ++guard < 100) {
    std::vector<uint64_t> live;
    for (uint64_t id : {uint64_t(1), uint64_t(2)}) if (!c.Done(id)) live.push_back(id);
    CHECK_RC(crucible_session_verify_step(s, live.data(), live.size(), Collector::Callback, &c), CRUCIBLE_OK);
  }
  while (!c.Done(3) && ++guard < 200) CHECK_RC(crucible_session_spec_step(s, 3, Collector::Callback, &c), CRUCIBLE_OK);
  CHECK(c.Tokens(1) == Expected(a, 9, {}));
  CHECK(c.Tokens(2) == Expected(b, 6, {}));
  CHECK(c.Tokens(3) == Expected(d, 11, {}));
  CHECK(c.Done(2)->has_draft == 1 && c.Done(2)->steps > 0 && c.Done(2)->accepted <= c.Done(2)->proposed);
  CHECK(c.Done(3)->has_draft == 1 && c.Done(1)->has_draft == 0);
  CHECK(c.Done(3)->completion_tokens == 11);
  CHECK_RC(crucible_session_free(s), CRUCIBLE_OK);
  CHECK_RC(crucible_engine_free(engine), CRUCIBLE_OK);
}

void TestStepArguments() {
  crucible_engine_t* engine = Load();
  crucible_session_t* s = Session(engine, 8);
  Collector c;
  const std::vector<int> ids{7, 7, 7};
  const auto req = Request(ids, 5);
  CHECK_RC(crucible_session_open(s, 1, &req, Collector::Callback, &c), CRUCIBLE_OK);
  while (c.Tokens(1).empty()) CHECK_RC(crucible_session_prefill(s, 1, nullptr, 0, 0, Collector::Callback, &c), CRUCIBLE_OK);
  const uint64_t one = 1, zero = 0, dup[2] = {1, 1},
                 seventeen[17] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17};
  CHECK_RC(crucible_session_step(s, nullptr, 1, Collector::Callback, &c), CRUCIBLE_E_INVALID_ARGUMENT);
  CHECK_RC(crucible_session_step(s, &one, 0, Collector::Callback, &c), CRUCIBLE_E_INVALID_ARGUMENT);
  CHECK_RC(crucible_session_step(s, seventeen, 17, Collector::Callback, &c), CRUCIBLE_E_INVALID_ARGUMENT);
  CHECK_RC(crucible_session_step(s, dup, 2, Collector::Callback, &c), CRUCIBLE_E_INVALID_ARGUMENT);
  CHECK_RC(crucible_session_step(s, &zero, 1, Collector::Callback, &c), CRUCIBLE_E_INVALID_ARGUMENT);
  CHECK_RC(crucible_session_step(s, &one, 1, nullptr, nullptr), CRUCIBLE_E_INVALID_ARGUMENT);
  CHECK_RC(crucible_session_verify_step(s, dup, 2, Collector::Callback, &c), CRUCIBLE_E_INVALID_ARGUMENT);
  CHECK_RC(crucible_session_prefill(s, 1, nullptr, 0, 0, Collector::Callback, &c), CRUCIBLE_E_INVALID_ARGUMENT);
  CHECK_RC(crucible_session_spec_step(s, 0, Collector::Callback, &c), CRUCIBLE_E_INVALID_ARGUMENT);
  // After every refused call the session still works.
  CHECK_RC(crucible_session_step(s, &one, 1, Collector::Callback, &c), CRUCIBLE_OK);
  CHECK(c.Tokens(1).size() == 2);
  CHECK_RC(crucible_session_free(s), CRUCIBLE_OK);
  CHECK_RC(crucible_engine_free(engine), CRUCIBLE_OK);
  // Regression H2: 12- and 16-slot sessions open, prefill, step, and close cleanly through C ABI.
  for (int nslots : {12, 16}) {
    crucible_engine_t* e16 = Load();
    crucible_session_t* s16 = Session(e16, nslots);
    Collector c16;
    std::vector<uint64_t> active_ids;
    for (int i = 1; i <= nslots; ++i) {
      const std::vector<int> p{i + 1, i + 2, i + 3};
      const auto r = Request(p, 4);
      CHECK_RC(crucible_session_open(s16, uint64_t(i), &r, Collector::Callback, &c16), CRUCIBLE_OK);
      while (c16.Tokens(uint64_t(i)).empty())
        CHECK_RC(crucible_session_prefill(s16, uint64_t(i), nullptr, 0, 0, Collector::Callback, &c16), CRUCIBLE_OK);
      active_ids.push_back(uint64_t(i));
    }
    CHECK_RC(crucible_session_step(s16, active_ids.data(), active_ids.size(), Collector::Callback, &c16), CRUCIBLE_OK);
    for (uint64_t id : active_ids) {
      CHECK(c16.Tokens(id).size() == 2);
      CHECK_RC(crucible_session_close(s16, id), CRUCIBLE_OK);
    }
    CHECK_RC(crucible_session_free(s16), CRUCIBLE_OK);
    CHECK_RC(crucible_engine_free(e16), CRUCIBLE_OK);
  }
  return;
}

void TestInterleavedPrefill() {
  crucible_engine_t* engine = Load();
  crucible_session_t* s = Session(engine, 2);
  Collector c;
  const std::vector<int> a{1, 2}, b{4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4};
  const auto ra = Request(a, 20), rb = Request(b, 3);
  CHECK_RC(crucible_session_open(s, 1, &ra, Collector::Callback, &c), CRUCIBLE_OK);
  CHECK_RC(crucible_session_prefill(s, 1, nullptr, 0, 0, Collector::Callback, &c), CRUCIBLE_OK);
  CHECK(c.Tokens(1).size() == 1);
  CHECK_RC(crucible_session_open(s, 2, &rb, Collector::Callback, &c), CRUCIBLE_OK);
  const uint64_t self = 2, other = 1;
  CHECK_RC(crucible_session_prefill(s, 2, &self, 1, 2, Collector::Callback, &c), CRUCIBLE_E_INVALID_ARGUMENT);
  CHECK_RC(crucible_session_prefill(s, 2, &other, 1, 0, Collector::Callback, &c), CRUCIBLE_E_INVALID_ARGUMENT);
  CHECK_RC(crucible_session_prefill(s, 2, &other, 1, 48, Collector::Callback, &c), CRUCIBLE_E_INVALID_ARGUMENT);
  CHECK_RC(crucible_session_prefill(s, 2, nullptr, 1, 2, Collector::Callback, &c), CRUCIBLE_E_INVALID_ARGUMENT);
  c.events.clear();
  CHECK_RC(crucible_session_prefill(s, 2, &other, 1, 2, Collector::Callback, &c), CRUCIBLE_OK);
  // One prompt chunk (4 of 12 IDs) with one verify pass: the decoder's token, then the PART_END marker, and no event
  // of the prefilled request.
  CHECK(c.events.size() == 2);
  CHECK(c.events[0].kind == CRUCIBLE_EVENT_TOKEN && c.events[0].id == 1);
  CHECK(c.events[1].kind == CRUCIBLE_EVENT_PART_END && c.events[1].id == 0);
  CHECK_RC(crucible_session_free(s), CRUCIBLE_OK);
  CHECK_RC(crucible_engine_free(engine), CRUCIBLE_OK);
}

void TestOwnerThread() {
  crucible_engine_t* engine = Load();
  crucible_session_t* s = Session(engine, 1);
  int32_t info_rc = 0, step_rc = 0, free_rc = 0;
  std::string message;
  std::thread other([&] {
    crucible_engine_info_t info{};
    info.struct_size = sizeof info;
    info_rc = crucible_engine_get_info(engine, &info);
    const uint64_t id = 1;
    Collector c;
    step_rc = crucible_session_step(s, &id, 1, Collector::Callback, &c);
    free_rc = crucible_session_free(s);
    message = LastError();
  });
  other.join();
  CHECK(info_rc == CRUCIBLE_E_WRONG_THREAD && step_rc == CRUCIBLE_E_WRONG_THREAD && free_rc == CRUCIBLE_E_WRONG_THREAD);
  CHECK(message.find("thread") != std::string::npos);
  CHECK_RC(crucible_session_free(s), CRUCIBLE_OK);
  CHECK_RC(crucible_engine_free(engine), CRUCIBLE_OK);
}

void TestReentrantCallIsRefused() {
  crucible_engine_t* engine = Load();
  crucible_session_t* s = Session(engine, 1);
  Collector c;
  c.reenter = s;
  const std::vector<int> ids{1, 2, 3};
  const auto req = Request(ids, 2);
  CHECK_RC(crucible_session_open(s, 1, &req, Collector::Callback, &c), CRUCIBLE_OK);
  CHECK(c.reenter_rc == CRUCIBLE_E_REENTRANT);
  c.reenter = nullptr;
  // The refused nested close did not close the request.
  while (!c.Done(1)) {
    const uint64_t id = 1;
    if (c.Tokens(1).empty()) CHECK_RC(crucible_session_prefill(s, 1, nullptr, 0, 0, Collector::Callback, &c), CRUCIBLE_OK);
    else CHECK_RC(crucible_session_step(s, &id, 1, Collector::Callback, &c), CRUCIBLE_OK);
  }
  CHECK(c.Tokens(1) == Expected(ids, 2, {}));
  CHECK_RC(crucible_session_free(s), CRUCIBLE_OK);
  CHECK_RC(crucible_engine_free(engine), CRUCIBLE_OK);
}

void TestDeviceFailurePoisonsTheSession() {
  crucible_engine_t* engine = Load("fake:fail_op=2");
  crucible_session_t* s = Session(engine, 1);
  Collector c;
  const std::vector<int> ids{1, 2, 3};
  const auto req = Request(ids, 5);
  CHECK_RC(crucible_session_open(s, 1, &req, Collector::Callback, &c), CRUCIBLE_OK);
  CHECK_RC(crucible_session_prefill(s, 1, nullptr, 0, 0, Collector::Callback, &c), CRUCIBLE_OK);
  const uint64_t id = 1;
  CHECK_RC(crucible_session_step(s, &id, 1, Collector::Callback, &c), CRUCIBLE_E_POISONED);
  CHECK(LastError().find("fake device failure") != std::string::npos);
  CHECK_RC(crucible_session_step(s, &id, 1, Collector::Callback, &c), CRUCIBLE_E_POISONED);
  CHECK_RC(crucible_session_open(s, 2, &req, Collector::Callback, &c), CRUCIBLE_E_POISONED);
  CHECK_RC(crucible_session_close(s, 1), CRUCIBLE_E_POISONED);
  CHECK_RC(crucible_session_settle(s), CRUCIBLE_E_POISONED);
  CHECK_RC(crucible_session_free(s), CRUCIBLE_OK);
  CHECK_RC(crucible_engine_free(engine), CRUCIBLE_OK);
  // A new load starts healthy.
  engine = Load("fake");
  s = Session(engine, 1);
  Collector d;
  CHECK(RunSolo(s, 3, req, d) == Expected(ids, 5, {}));
  CHECK_RC(crucible_session_free(s), CRUCIBLE_OK);
  CHECK_RC(crucible_engine_free(engine), CRUCIBLE_OK);
}

void TestRequestErrorEventEndsOnlyThatRequest() {
  crucible_engine_t* engine = Load("fake:error_token=777");
  crucible_session_t* s = Session(engine, 2);
  Collector c;
  const std::vector<int> bad{1, 777, 3}, good{1, 2, 3};
  const auto rb = Request(bad, 4), rg = Request(good, 4);
  CHECK_RC(crucible_session_open(s, 1, &rb, Collector::Callback, &c), CRUCIBLE_OK);
  CHECK_RC(crucible_session_prefill(s, 1, nullptr, 0, 0, Collector::Callback, &c), CRUCIBLE_OK);
  CHECK(c.Has(CRUCIBLE_EVENT_ERROR, 1));
  for (const auto& e : c.events)
    if (e.kind == CRUCIBLE_EVENT_ERROR) CHECK(!e.message.empty());
  CHECK_RC(crucible_session_close(s, 1), CRUCIBLE_OK);  // already ended
  Collector d;
  CHECK(RunSolo(s, 2, rg, d) == Expected(good, 4, {}));
  CHECK_RC(crucible_session_free(s), CRUCIBLE_OK);
  CHECK_RC(crucible_engine_free(engine), CRUCIBLE_OK);
}

void TestCopyLogits() {
  crucible_engine_t* engine = Load();
  crucible_session_t* s = Session(engine, 1);
  Collector c;
  const std::vector<int> ids{8, 8};
  const auto req = Request(ids, 3);
  CHECK(RunSolo(s, 1, req, c).size() == 3);
  std::vector<float> row(fake::kVocab);
  CHECK_RC(crucible_engine_copy_logits(engine, 0, 1, nullptr, 0), CRUCIBLE_E_INVALID_ARGUMENT);
  CHECK_RC(crucible_engine_copy_logits(engine, 0, 1, row.data(), row.size() - 1), CRUCIBLE_E_INVALID_ARGUMENT);
  CHECK_RC(crucible_engine_copy_logits(engine, 0, 0, row.data(), row.size()), CRUCIBLE_E_INVALID_ARGUMENT);
  CHECK_RC(crucible_engine_copy_logits(engine, -1, 1, row.data(), row.size()), CRUCIBLE_E_INVALID_ARGUMENT);
  CHECK_RC(crucible_engine_copy_logits(engine, fake::kLogitRows, 1, row.data(), row.size()), CRUCIBLE_E_INVALID_ARGUMENT);
  CHECK_RC(crucible_engine_copy_logits(engine, 0, 1, row.data(), row.size()), CRUCIBLE_OK);
  const int last = c.Tokens(1).back();
  for (int v = 0; v < fake::kVocab; v += 97) CHECK(row[size_t(v)] == fake::Logit(last, v));
  CHECK_RC(crucible_session_free(s), CRUCIBLE_OK);
  CHECK_RC(crucible_engine_free(engine), CRUCIBLE_OK);
}

void TestSampledRequestIsDeterministic() {
  crucible_engine_t* engine = Load();
  crucible_session_t* s = Session(engine, 2);
  const std::vector<int> ids{11, 12, 13};
  auto req = Request(ids, 8);
  req.temperature = 0.7;
  req.seed = 5;
  Collector c, d;
  const auto first = RunSolo(s, 1, req, c);
  const auto second = RunSolo(s, 2, req, d);
  CHECK(first == second && first == Expected(ids, 8, {}, 5, true));
  CHECK(first != Expected(ids, 8, {}));
  CHECK_RC(crucible_session_free(s), CRUCIBLE_OK);
  CHECK_RC(crucible_engine_free(engine), CRUCIBLE_OK);
}


void TestLoadReservedMustBeZero() {
  crucible_load_cfg_t cfg{};
  cfg.struct_size = sizeof cfg;
  cfg.checkpoint = "fake";
  cfg.context = 4096;
  cfg.prefill_rows = -1;
  cfg.mtp_window = -1;
  cfg.reserved = 1;
  crucible_engine_t* engine = nullptr;
  CHECK_RC(crucible_engine_load(&cfg, &engine), CRUCIBLE_E_INVALID_ARGUMENT);
  CHECK(engine == nullptr);
}

void TestInfoCallsInsideCallbackAreReentrant() {
  crucible_engine_t* engine = Load();
  crucible_session_t* s = Session(engine, 1);
  struct Probe {
    crucible_engine_t* engine;
    crucible_session_t* session;
    int32_t engine_rc = 1, session_rc = 1, load_rc = 1, serve_rc = 1;
  };
  Probe p{engine, s};
  const auto cb = [](const crucible_event_t*, void* user) {
    auto* probe = static_cast<Probe*>(user);
    crucible_engine_info_t info{};
    info.struct_size = sizeof info;
    crucible_session_info_t sinfo{};
    sinfo.struct_size = sizeof sinfo;
    probe->engine_rc = crucible_engine_get_info(probe->engine, &info);
    probe->session_rc = crucible_session_get_info(probe->session, &sinfo);
    crucible_load_cfg_t lcfg{};
    lcfg.struct_size = sizeof lcfg;
    lcfg.checkpoint = "fake";
    lcfg.context = 64;
    lcfg.prefill_rows = -1;
    lcfg.mtp_window = -1;
    crucible_engine_t* nested_engine = nullptr;
    probe->load_rc = crucible_engine_load(&lcfg, &nested_engine);
    CHECK(nested_engine == nullptr);
    const char* sargs[] = {"--streams", "1"};
    crucible_serve_cfg_t scfg{};
    scfg.struct_size = sizeof scfg;
    scfg.checkpoint = "fake";
    scfg.args = sargs;
    scfg.n_args = 2;
    crucible_serve_t* nested_serve = nullptr;
    int32_t exit_status = -1;
    auto noop_sink = [](const char*, size_t, void*) {};
    probe->serve_rc = crucible_serve_start(&scfg, noop_sink, nullptr, &nested_serve, &exit_status);
    CHECK(nested_serve == nullptr);
  };
  const std::vector<int> ids{1, 2};
  const auto req = Request(ids, 1);
  CHECK_RC(crucible_session_open(s, 1, &req, cb, &p), CRUCIBLE_OK);
  CHECK(p.engine_rc == CRUCIBLE_E_REENTRANT && p.session_rc == CRUCIBLE_E_REENTRANT &&
        p.load_rc == CRUCIBLE_E_REENTRANT && p.serve_rc == CRUCIBLE_E_REENTRANT);
  CHECK_RC(crucible_session_free(s), CRUCIBLE_OK);
  CHECK_RC(crucible_engine_free(engine), CRUCIBLE_OK);
}

// A C++ callback that throws: every event of the call still comes, the call returns CRUCIBLE_E_UNKNOWN, and the
// session stays usable (the ended request is not active).
void TestThrowingCallbackKeepsTheSessionUsable() {
  crucible_engine_t* engine = Load();
  crucible_session_t* s = Session(engine, 1);
  struct Thrower {
    Collector c;
    int throws = 0;
  };
  Thrower t;
  const auto cb = [](const crucible_event_t* e, void* user) {
    auto* self = static_cast<Thrower*>(user);
    Collector::Callback(e, &self->c);
    if (e->kind == CRUCIBLE_EVENT_TOKEN) {
      ++self->throws;
      throw std::runtime_error("callback failure");
    }
  };
  const std::vector<int> ids{5, 6};
  const auto req = Request(ids, 1);
  CHECK_RC(crucible_session_open(s, 1, &req, cb, &t), CRUCIBLE_OK);
  CHECK_RC(crucible_session_prefill(s, 1, nullptr, 0, 0, cb, &t), CRUCIBLE_E_UNKNOWN);
  CHECK(LastError().find("callback") != std::string::npos);
  CHECK(t.throws == 1 && t.c.Done(1) != nullptr);
  CHECK_RC(crucible_session_close(s, 1), CRUCIBLE_OK);
  Collector d;
  CHECK(RunSolo(s, 2, req, d) == Expected(ids, 1, {}));
  CHECK_RC(crucible_session_free(s), CRUCIBLE_OK);
  CHECK_RC(crucible_engine_free(engine), CRUCIBLE_OK);
}

// Close is a no-op for every request that is not active: never opened, a failed open of an active ID (which stays
// active), and a request that ended inside an interleaved-prefill part. The fake backend throws on a close of an
// inactive request, as BatchSession::Close does.
void TestCloseAfterEveryEnd() {
  crucible_engine_t* engine = Load();
  crucible_session_t* s = Session(engine, 2);
  Collector c;
  CHECK_RC(crucible_session_close(s, 99), CRUCIBLE_OK);
  const std::vector<int> a{1, 2}, b{4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4};
  const auto ra = Request(a, 2), rb = Request(b, 3);
  CHECK_RC(crucible_session_open(s, 1, &ra, Collector::Callback, &c), CRUCIBLE_OK);
  CHECK_RC(crucible_session_open(s, 1, &ra, Collector::Callback, &c), CRUCIBLE_E_INVALID_ARGUMENT);
  CHECK_RC(crucible_session_prefill(s, 1, nullptr, 0, 0, Collector::Callback, &c), CRUCIBLE_OK);
  CHECK(c.Tokens(1).size() == 1);
  CHECK_RC(crucible_session_open(s, 2, &rb, Collector::Callback, &c), CRUCIBLE_OK);
  const uint64_t one = 1;
  CHECK_RC(crucible_session_prefill(s, 2, &one, 1, 2, Collector::Callback, &c), CRUCIBLE_OK);
  CHECK(c.Done(1) != nullptr && c.Tokens(1) == Expected(a, 2, {}));
  CHECK_RC(crucible_session_close(s, 1), CRUCIBLE_OK);
  CHECK_RC(crucible_session_close(s, 2), CRUCIBLE_OK);  // active: frees the slot
  CHECK_RC(crucible_session_close(s, 2), CRUCIBLE_OK);
  Collector d;
  CHECK(RunSolo(s, 1, ra, d) == Expected(a, 2, {}));
  CHECK_RC(crucible_session_free(s), CRUCIBLE_OK);
  CHECK_RC(crucible_engine_free(engine), CRUCIBLE_OK);
}

}  // namespace

// Pillar 2 M1 part A: a HIP failure and a bad CRUCIBLE_* switch inside a C ABI call return a status; the host
// process does not exit. The fake calls crucible::HipFailed, the function behind HIP_OK.
void TestHipFailureReturnsDeviceStatus() {
  crucible_engine_t* engine = Load("fake:hip_fail_op=2");
  crucible_session_t* s = Session(engine, 1);
  Collector c;
  const std::vector<int> ids{1, 2, 3};
  const auto req = Request(ids, 5);
  CHECK_RC(crucible_session_open(s, 1, &req, Collector::Callback, &c), CRUCIBLE_OK);
  CHECK_RC(crucible_session_prefill(s, 1, nullptr, 0, 0, Collector::Callback, &c), CRUCIBLE_OK);
  const uint64_t id = 1;
  CHECK_RC(crucible_session_step(s, &id, 1, Collector::Callback, &c), CRUCIBLE_E_DEVICE);
  CHECK(LastError().find("HIP error hipErrorIllegalAddress") != std::string::npos);
  // The session and its engine are poisoned: the device state is uncertain.
  CHECK_RC(crucible_session_step(s, &id, 1, Collector::Callback, &c), CRUCIBLE_E_POISONED);
  CHECK_RC(crucible_session_open(s, 2, &req, Collector::Callback, &c), CRUCIBLE_E_POISONED);
  std::vector<float> logits(size_t(fake::kVocab));
  CHECK_RC(crucible_engine_copy_logits(engine, 0, 1, logits.data(), logits.size()), CRUCIBLE_E_POISONED);
  CHECK_RC(crucible_session_free(s), CRUCIBLE_OK);
  crucible_session_cfg_t cfg{};
  cfg.struct_size = sizeof cfg;
  cfg.slots = 1;
  crucible_session_t* again = nullptr;
  CHECK_RC(crucible_session_create(engine, &cfg, &again), CRUCIBLE_E_POISONED);
  CHECK(again == nullptr);
  CHECK_RC(crucible_engine_free(engine), CRUCIBLE_OK);
  engine = Load("fake");
  s = Session(engine, 1);
  Collector d;
  CHECK(RunSolo(s, 3, req, d) == Expected(ids, 5, {}));
  CHECK_RC(crucible_session_free(s), CRUCIBLE_OK);
  CHECK_RC(crucible_engine_free(engine), CRUCIBLE_OK);
}

void TestHipFailureDuringLoadAndFree() {
  crucible_load_cfg_t cfg{};
  cfg.struct_size = sizeof cfg;
  cfg.checkpoint = "fake:hip_fail_load";
  cfg.context = 4096;
  cfg.prefill_rows = -1;
  cfg.mtp_window = -1;
  crucible_engine_t* engine = nullptr;
  CHECK_RC(crucible_engine_load(&cfg, &engine), CRUCIBLE_E_DEVICE);
  CHECK(engine == nullptr);
  CHECK(LastError().find("HIP error") != std::string::npos);
  // A failure inside a destructor cannot throw: the free completes, reports it, and the next load works.
  engine = Load("fake:hip_fail_free");
  CHECK_RC(crucible_engine_free(engine), CRUCIBLE_E_DEVICE);
  CHECK(LastError().find("HIP error") != std::string::npos);
  engine = Load("fake");
  CHECK_RC(crucible_engine_free(engine), CRUCIBLE_OK);
}

void TestBadSwitchReturnsConfigStatus() {
  const char* const cases[][2] = {
      {"CRUCIBLE_COMPACT_STATE", "maybe"}, {"CRUCIBLE_ROPE_MODE", "yarn:3"}, {"CRUCIBLE_FUSE", "9"},
      {"CRUCIBLE_HC_MIX_HI", "5"},         {"CRUCIBLE_EXACT", "2"},          {"CRUCIBLE_PF_GDN_EAGER", "yes"},
      {"CRUCIBLE_MOE_DOWN_LIVE", "2"},
      {"CRUCIBLE_PAGED_CUT", "false"},
  };
  for (const auto& entry : cases) {
    CHECK(setenv(entry[0], entry[1], 1) == 0);
    crucible_load_cfg_t cfg{};
    cfg.struct_size = sizeof cfg;
    cfg.checkpoint = "fake";
    cfg.context = 4096;
    cfg.prefill_rows = -1;
    cfg.mtp_window = -1;
    crucible_engine_t* engine = nullptr;
    const int32_t rc = crucible_engine_load(&cfg, &engine);
    CHECK(unsetenv(entry[0]) == 0);
    if (rc != CRUCIBLE_E_CONFIG) {
      std::fprintf(stderr, "%s=%s: load returned %d (%s)\n", entry[0], entry[1], int(rc), LastError().c_str());
      std::abort();
    }
    CHECK(engine == nullptr);
    CHECK(!LastError().empty());
  }
  crucible_engine_t* engine = Load("fake");
  CHECK_RC(crucible_engine_free(engine), CRUCIBLE_OK);
}

// Review M1 H2: a destructor that sees a HIP error at a normal scope exit inside a call (no exception in flight) must
// not throw (std::terminate); the call returns CRUCIBLE_E_DEVICE and poisons the session and the engine.
void TestHipFailureInCleanupAtNormalExit() {
  crucible_engine_t* engine = Load("fake:hip_fail_cleanup_op=2");
  crucible_session_t* s = Session(engine, 1);
  Collector c;
  const std::vector<int> ids{1, 2, 3};
  const auto req = Request(ids, 5);
  CHECK_RC(crucible_session_open(s, 1, &req, Collector::Callback, &c), CRUCIBLE_OK);
  CHECK_RC(crucible_session_prefill(s, 1, nullptr, 0, 0, Collector::Callback, &c), CRUCIBLE_OK);
  const uint64_t id = 1;
  CHECK_RC(crucible_session_step(s, &id, 1, Collector::Callback, &c), CRUCIBLE_E_DEVICE);
  CHECK_RC(crucible_session_step(s, &id, 1, Collector::Callback, &c), CRUCIBLE_E_POISONED);
  std::vector<float> logits(size_t(fake::kVocab));
  CHECK_RC(crucible_engine_copy_logits(engine, 0, 1, logits.data(), logits.size()), CRUCIBLE_E_POISONED);
  CHECK_RC(crucible_session_free(s), CRUCIBLE_OK);
  CHECK_RC(crucible_engine_free(engine), CRUCIBLE_OK);
}

// Review M1 M2: a HIP failure recorded while an earlier error unwinds the stack poisons the session and the engine,
// and the call returns CRUCIBLE_E_DEVICE with the first error in the message.
void TestHipFailureDuringUnwindPoisons() {
  crucible_engine_t* engine = Load("fake:hip_fail_unwind_op=2");
  crucible_session_t* s = Session(engine, 1);
  Collector c;
  const std::vector<int> ids{1, 2, 3};
  const auto req = Request(ids, 5);
  CHECK_RC(crucible_session_open(s, 1, &req, Collector::Callback, &c), CRUCIBLE_OK);
  CHECK_RC(crucible_session_prefill(s, 1, nullptr, 0, 0, Collector::Callback, &c), CRUCIBLE_OK);
  const uint64_t id = 1;
  CHECK_RC(crucible_session_step(s, &id, 1, Collector::Callback, &c), CRUCIBLE_E_DEVICE);
  CHECK(LastError().find("fake device failure") != std::string::npos);
  CHECK_RC(crucible_session_step(s, &id, 1, Collector::Callback, &c), CRUCIBLE_E_POISONED);
  std::vector<float> logits(size_t(fake::kVocab));
  CHECK_RC(crucible_engine_copy_logits(engine, 0, 1, logits.data(), logits.size()), CRUCIBLE_E_POISONED);
  CHECK_RC(crucible_session_free(s), CRUCIBLE_OK);
  CHECK_RC(crucible_engine_free(engine), CRUCIBLE_OK);
}

// Review M1 M3: a device failure in copy_logits, session_create or session_free poisons the engine too.
void TestHipFailureOutsideSessionCallsPoisonsTheEngine() {
  std::vector<float> logits(size_t(fake::kVocab));
  crucible_engine_t* engine = Load("fake:hip_fail_logits");
  CHECK_RC(crucible_engine_copy_logits(engine, 0, 1, logits.data(), logits.size()), CRUCIBLE_E_DEVICE);
  CHECK_RC(crucible_engine_copy_logits(engine, 0, 1, logits.data(), logits.size()), CRUCIBLE_E_POISONED);
  CHECK_RC(crucible_engine_free(engine), CRUCIBLE_OK);

  engine = Load("fake:hip_fail_session");
  crucible_session_cfg_t cfg{};
  cfg.struct_size = sizeof cfg;
  cfg.slots = 1;
  crucible_session_t* s = nullptr;
  CHECK_RC(crucible_session_create(engine, &cfg, &s), CRUCIBLE_E_DEVICE);
  CHECK(s == nullptr);
  CHECK_RC(crucible_session_create(engine, &cfg, &s), CRUCIBLE_E_POISONED);
  CHECK(s == nullptr);
  CHECK_RC(crucible_engine_free(engine), CRUCIBLE_OK);

  engine = Load("fake:hip_fail_session_free");
  s = Session(engine, 1);
  CHECK_RC(crucible_session_free(s), CRUCIBLE_E_DEVICE);
  CHECK_RC(crucible_engine_copy_logits(engine, 0, 1, logits.data(), logits.size()), CRUCIBLE_E_POISONED);
  CHECK_RC(crucible_engine_free(engine), CRUCIBLE_OK);
}

// Review M1 round 2, H-B: a HIP failure counted inside session_create (no throw) returns CRUCIBLE_E_DEVICE and no
// session: the caller gets no handle that it must free, and the engine stays free-able.
void TestCountedHipFailureInSessionCreate() {
  crucible_engine_t* engine = Load("fake:hip_count_session");
  crucible_session_cfg_t cfg{};
  cfg.struct_size = sizeof cfg;
  cfg.slots = 1;
  crucible_session_t* s = nullptr;
  CHECK_RC(crucible_session_create(engine, &cfg, &s), CRUCIBLE_E_DEVICE);
  CHECK(s == nullptr);
  std::vector<float> logits(size_t(fake::kVocab));
  CHECK_RC(crucible_engine_copy_logits(engine, 0, 1, logits.data(), logits.size()), CRUCIBLE_E_POISONED);
  CHECK_RC(crucible_engine_free(engine), CRUCIBLE_OK);
}

// Round 2: a HIP failure counted inside the load returns CRUCIBLE_E_DEVICE and no engine; a later load works.
void TestCountedHipFailureInLoad() {
  crucible_load_cfg_t cfg{};
  cfg.struct_size = sizeof cfg;
  cfg.checkpoint = "fake:hip_count_load:hip_fail_free";
  cfg.context = 4096;
  cfg.prefill_rows = -1;
  cfg.mtp_window = -1;
  crucible_engine_t* engine = nullptr;
  CHECK_RC(crucible_engine_load(&cfg, &engine), CRUCIBLE_E_DEVICE);
  CHECK(engine == nullptr);
  engine = Load("fake");
  CHECK_RC(crucible_engine_free(engine), CRUCIBLE_OK);
}

// Round 2, M-A: a switch error whose unwinding counts a HIP failure poisons the engine too.
void TestSwitchErrorWithCountedHipFailurePoisonsTheEngine() {
  crucible_engine_t* engine = Load("fake:hip_switch_op=2");
  crucible_session_t* s = Session(engine, 1);
  Collector c;
  const std::vector<int> ids{1, 2, 3};
  const auto req = Request(ids, 5);
  CHECK_RC(crucible_session_open(s, 1, &req, Collector::Callback, &c), CRUCIBLE_OK);
  CHECK_RC(crucible_session_prefill(s, 1, nullptr, 0, 0, Collector::Callback, &c), CRUCIBLE_OK);
  const uint64_t id = 1;
  CHECK_RC(crucible_session_step(s, &id, 1, Collector::Callback, &c), CRUCIBLE_E_DEVICE);
  CHECK(LastError().find("fake switch error: a bad value") != std::string::npos);
  std::vector<float> logits(size_t(fake::kVocab));
  CHECK_RC(crucible_engine_copy_logits(engine, 0, 1, logits.data(), logits.size()), CRUCIBLE_E_POISONED);
  CHECK_RC(crucible_session_free(s), CRUCIBLE_OK);
  CHECK_RC(crucible_engine_free(engine), CRUCIBLE_OK);
}

// Outside a C ABI call (the CLI binaries) the old exit codes stay: HIP 1, switch 2, load 1.
int ExitCodeOf(void (*body)()) {
  std::fflush(nullptr);
  const pid_t pid = fork();
  CHECK(pid >= 0);
  if (pid == 0) {
    body();
    _exit(99);
  }
  int status = 0;
  CHECK(waitpid(pid, &status, 0) == pid);
  CHECK(WIFEXITED(status));
  return WEXITSTATUS(status);
}

void TestFatalModeOutsideTheAbiExits() {
  CHECK(crucible::CurrentFatalMode() == crucible::FatalMode::kExit);
  CHECK(ExitCodeOf([] { crucible::HipFailed("hipErrorIllegalAddress", __FILE__, __LINE__, "probe"); }) == 1);
  CHECK(ExitCodeOf([] { crucible::SwitchFatal("CRUCIBLE_PROBE must be 0 or 1"); }) == 2);
  CHECK(ExitCodeOf([] { crucible::LoadFatal("load error: probe"); }) == 1);
  // A throw during unwinding would end the process: Fatal exits then, and HipFailed records and returns.
  CHECK(ExitCodeOf([] {
          crucible::FatalScope scope(crucible::FatalMode::kThrow);
          try {
            crucible::SwitchFatal("probe");
          } catch (const crucible::FatalError& error) {
            _exit(error.Kind() == crucible::FatalKind::kSwitch && error.ExitCode() == 2 ? 7 : 8);
          }
        }) == 7);
  CHECK(ExitCodeOf([] {
          crucible::FatalScope scope(crucible::FatalMode::kThrow);
          static const unsigned long before = crucible::RecordedDeviceFailures();
          struct Cleanup {
            ~Cleanup() {
              crucible::HipFailed("hipErrorIllegalAddress", __FILE__, __LINE__, "probe in a destructor");
              if (crucible::RecordedDeviceFailures() == before + 1) _exit(9);
            }
          };
          try {
            Cleanup cleanup;
            throw std::runtime_error("first failure");
          } catch (...) {
          }
        }) == 9);
}

int main() {
  TestVersionAndLoadArguments();
  TestLastErrorCutsAtUtf8Boundary();
  TestInfoAndSessionLifetime();
  TestGreedyRunAndIdempotentClose();
  TestStopIds();
  TestOpenValidation();
  TestBatchAndSpeculationKeepTokens();
  TestStepArguments();
  TestInterleavedPrefill();
  TestOwnerThread();
  TestReentrantCallIsRefused();
  TestDeviceFailurePoisonsTheSession();
  TestRequestErrorEventEndsOnlyThatRequest();
  TestCopyLogits();
  TestSampledRequestIsDeterministic();
  TestLoadReservedMustBeZero();
  TestInfoCallsInsideCallbackAreReentrant();
  TestThrowingCallbackKeepsTheSessionUsable();
  TestCloseAfterEveryEnd();
  TestHipFailureReturnsDeviceStatus();
  TestHipFailureDuringLoadAndFree();
  TestBadSwitchReturnsConfigStatus();
  TestFatalModeOutsideTheAbiExits();
  TestHipFailureOutsideSessionCallsPoisonsTheEngine();
  TestHipFailureDuringUnwindPoisons();
  TestHipFailureInCleanupAtNormalExit();
  TestCountedHipFailureInLoad();
  TestSwitchErrorWithCountedHipFailurePoisonsTheEngine();
  TestCountedHipFailureInSessionCreate();
  // crucible_session_prefill_batch: validates IDs and prefills multiple active requests in one call.
  {
    crucible_engine_t* engine = Load("fake");
    crucible_session_t* s = Session(engine, 4);
    Collector c;
    const std::vector<int> p1{1, 2, 3}, p2{4, 5, 6};
    const auto r1 = Request(p1, 2), r2 = Request(p2, 2);
    CHECK_RC(crucible_session_open(s, 1, &r1, Collector::Callback, &c), CRUCIBLE_OK);
    CHECK_RC(crucible_session_open(s, 2, &r2, Collector::Callback, &c), CRUCIBLE_OK);
    CHECK_RC(crucible_session_prefill_batch(s, nullptr, 0, Collector::Callback, &c), CRUCIBLE_E_INVALID_ARGUMENT);
    const uint64_t dup[2] = {1, 1};
    CHECK_RC(crucible_session_prefill_batch(s, dup, 2, Collector::Callback, &c), CRUCIBLE_E_INVALID_ARGUMENT);
    const uint64_t pair[2] = {1, 2};
    CHECK_RC(crucible_session_prefill_batch(s, pair, 2, Collector::Callback, &c), CRUCIBLE_OK);
    CHECK(c.Tokens(1).size() == 1 && c.Tokens(2).size() == 1);
    CHECK_RC(crucible_session_free(s), CRUCIBLE_OK);
    CHECK_RC(crucible_engine_free(engine), CRUCIBLE_OK);
  }
  std::printf("crucible_c_api_test: PASS\n");
  return 0;
}
