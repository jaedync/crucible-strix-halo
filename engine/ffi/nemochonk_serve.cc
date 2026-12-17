// Single-slot batch-v1 bridge for the NemoChonk plugin. The Rust frontend encodes
// reasoning effort and tool delimiters in the prompt. Only token IDs reach the model.
#include "backend.h"
#include "../model/nemochonk/schema.h"
#include "../runtime/batch_admission.h"
#include "../serve/serve_line.h"
#include "../serve/serve_settings.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <locale>
#include <set>
#include <sstream>
#include <utility>

namespace crucible::ffi {
namespace {
constexpr int kContextLimit = 1 << 20;
constexpr int kGrid = nemochonk::kPrefillGrid;
constexpr int kDraftDepth = 3;
constexpr size_t kStopLimit = 1024;  // Same bound as the raw C ABI.

struct Settings {
  LoadConfig load;
  SessionConfig session;
};

Settings ParseArgs(const ServeConfig& config) {
  if (config.checkpoint.empty()) throw std::runtime_error("checkpoint path is empty");
  Settings settings;
  auto& load = settings.load;
  auto& session = settings.session;
  load.checkpoint = config.checkpoint;
  load.context = kContextLimit;
  load.prefill_rows = kGrid;
  session.fit = true;
  bool replay = false;
  std::set<std::string_view> seen;
  for (size_t i = 0; i < config.args.size(); ++i) {
    const auto& flag = config.args[i];
    if (!seen.insert(flag).second) throw std::runtime_error("duplicate serve flag: " + flag);
    if (flag == "--batch" || flag == "--batched" || flag == "--no-mtp") continue;
    if (++i == config.args.size()) throw std::runtime_error("missing value for " + flag);
    const auto& value = config.args[i];
    if (flag == "--ctx") {
      load.context = ServeNumber<int>(value);
      if (load.context < 1 || load.context > kContextLimit) throw std::runtime_error("--ctx must be in [1,1048576]");
    } else if (flag == "--streams") {
      if (ServeNumber<int>(value) != 1) throw std::runtime_error("NemoChonk requires --streams 1");
    } else if (flag == "--prefill") {
      const int rows = ServeNumber<int>(value);
      if (rows != 0 && rows != kGrid) throw std::runtime_error("--prefill must be 0 or 16");
    } else if (flag == "--mtp-window") {
      load.mtp_window = ServeNumber<int>(value);
      if (load.mtp_window < 0 || load.mtp_window > 262144) throw std::runtime_error("--mtp-window must be in [0,262144]");
    } else if (flag == "--fit") {
      if (value != "auto" && value != "off") throw std::runtime_error("--fit must be auto or off");
      session.fit = value == "auto";
    } else if (flag == "--host-reserve-mib") {
      session.host_reserve_mib = ServeNumber<int>(value);
      CheckHostReserve(session.host_reserve_mib);
    } else if (flag == "--conversation-cache-mib") {
      session.cache_mib = ServeNumber<int>(value);
      if (session.cache_mib < 0 || session.cache_mib > kServeMaxCacheMib)
        throw std::runtime_error("--conversation-cache-mib must be in [0,131072]");
    } else if (flag == "--slot-resume" || flag == "--session-replay") {
      const int on = ServeNumber<int>(value);
      if (on != 0 && on != 1) throw std::runtime_error(flag + " must be 0 or 1");
      if (flag == "--slot-resume") session.slot_resume = on;
      else replay = on;
    } else if (flag == "--vision" || flag == "--short-streams" || flag == "--short-ctx" ||
               flag == "--slot-checkpoints") {
      if (ServeNumber<int>(value) != 0) throw std::runtime_error("NemoChonk supports only " + flag + " 0");
    } else {
      throw std::runtime_error("unsupported serve flag: " + flag);
    }
  }
  if (!seen.contains("--streams")) throw std::runtime_error("batch-v1 requires --streams 1");
  if (seen.contains("--no-mtp")) load.mtp_window = 0;
  if (replay && !session.cache_mib) throw std::runtime_error("session replay needs --conversation-cache-mib");
  if (!seen.contains("--slot-resume")) session.slot_resume = replay;
  load.host_reserve_mib = session.host_reserve_mib + session.cache_mib;
  session.slot_contexts = {load.context};
  return settings;
}

std::string NemoReady(const EngineInfo& info) {
  const auto context = std::to_string(info.context);
  const auto model = R"("vocab":)" + std::to_string(info.vocab) + R"(,"eos":)" + std::to_string(info.eos) +
                     R"(,"layers":)" + std::to_string(info.layers);
  return R"({"event":"ready","protocol":"batch-v1","family":"nemochonk",)" + model +
         R"(,"context":)" + context + R"(,"streams":1,"slot_contexts":[)" + context +
         R"(],"prefill_rows":)" + std::to_string(info.prefill_rows) + R"(,"ping":true,"cache_tail":false)"
         R"(,"has_vision":false,"prefill_interleave":false,"line_bytes":)" + std::to_string(ServeLineBytes(info.context)) +
         R"(,"model":{"arch":"nemochonk",)" + model + R"(,"hidden":)" + std::to_string(info.hidden) + "}}";
}

// Do not allocate a second, 64-bit copy of a million-token prompt.
std::vector<int> Tokens(st::Scanner& s, size_t limit, int vocab) {
  std::vector<int> tokens;
  s.Expect('[');
  while (!s.Peek(']')) {
    if (tokens.size() == limit) throw std::runtime_error("too many token IDs");
    const int token = RequestInt(s);
    if (token < 0 || token >= vocab) throw std::runtime_error("token IDs must be in [0,vocabulary)");
    tokens.push_back(token);
    s.Separator(']');
  }
  s.Expect(']');
  return tokens;
}

// Only echo bounded field and operation names. Never put request values in an error.
bool ProtocolName(std::string_view text) {
  return !text.empty() && text.size() <= 48 && text.find_first_not_of("abcdefghijklmnopqrstuvwxyz_0123456789") == text.npos;
}

OpenRequest ParseRequest(std::string_view json, const EngineInfo& info) {
  st::Scanner s(json, "nemochonk request", /*recover=*/true);
  OpenRequest r;
  r.max_tokens = 32;
  // Rust sends generic draft hints even for plain decode. Check their wire ranges;
  // the native MTP head has a fixed layout. Only spec and lookup select work.
  DecodePolicy draft;
  std::set<std::string> fields;
  s.Expect('{');
  while (!s.Peek('}')) {
    const auto k = s.Str();
    if (!fields.insert(k).second)
      throw std::runtime_error(k == "tenant" ? "tenant must be 64 hex characters" : "duplicate request field");
    s.Expect(':');
    if (k == "ids") r.ids = Tokens(s, info.context, info.vocab);
    else if (k == "max_tokens") r.max_tokens = RequestInt(s);
    else if (k == "spec") r.spec = RequestInt(s);
    else if (k == "slot_context") r.slot_context = RequestInt(s);
    else if (k == "stop_ids") r.stop_ids = Tokens(s, kStopLimit, info.vocab);
    else if (k == "default_stop") {
      if (!s.Peek('t') && !s.Peek('f')) throw std::runtime_error("default_stop must be a boolean");
      r.default_stop = s.Peek('t');
      s.Skip();
    } else if (k == "temperature") r.temperature = s.Real();
    else if (k == "top_k") r.top_k = RequestInt(s);
    else if (k == "top_p") r.top_p = s.Real();
    else if (k == "min_p") r.min_p = s.Real();
    else if (k == "seed") r.seed = s.Uint();
    else if (k == "presence_penalty") r.presence_penalty = s.Real();
    else if (k == "frequency_penalty") r.frequency_penalty = s.Real();
    else if (k == "repetition_penalty") r.repetition_penalty = s.Real();
    else if (k == "penalty_prompt") r.penalty_prompt = RequestInt(s);
    else if (k == "cache_control") r.cache_control = s.Str();
    else if (k == "cache_prefix_tokens") r.cache_prefix_tokens = RequestInt(s);
    else if (k == "shared_prefix_tokens") r.shared_prefix_tokens = RequestInt(s);
    else if (k == "cache_tail") {
      const auto mode = s.Str();
      if (mode != "auto" && mode != "guard") throw std::runtime_error("cache_tail must be auto or guard");
    } else if (k == "tenant") {
      const auto tenant = s.Peek('"') ? ParseTenantHex(s.Str()) : std::nullopt;
      if (!tenant) throw std::runtime_error("tenant must be 64 hex characters");
      r.tenant = *tenant;
    } else if (k == "lookup") draft.lookup = RequestInt(s);
    else if (k == "lookup_min") draft.lookup_min = RequestInt(s);
    else if (k == "draft_q") draft.draft_q = s.Real();
    else if (k == "draft_head") draft.draft_head = s.Str();
    else if (k == "mtp_prefix") draft.mtp_prefix = RequestInt(s);
    else if (k == "draft_adapt" || k == "draft_detail") {
      if (RequestInt(s) != 0) throw std::runtime_error("NemoChonk supports only " + k + " 0");
    } else if (k == "rope") {
      if (s.Str() != "plain") throw std::runtime_error("NemoChonk does not support RoPE scaling");
    } else {
      throw std::runtime_error("unsupported request field" + (ProtocolName(k) ? ": " + k : std::string{}));
    }
    s.Separator('}');
  }
  s.Expect('}');
  s.Finish();
  if (r.slot_context && r.slot_context != info.context) throw std::runtime_error("slot_context does not match --ctx");
  r.slot_context = info.context;
  // Direct line clients can request a prompt-only pass (DONE without a TOKEN).
  // The Rust scheduler and raw session C API require positive max_tokens.
  if (r.max_tokens < 0 || !RequestFitsContext(r.ids.size(), std::max(1, r.max_tokens), info.context))
    throw std::runtime_error("a nonempty prompt and max_tokens must fit the slot");
  if (!fields.contains("default_stop")) r.default_stop = !fields.contains("stop_ids");
  if (r.default_stop && !r.stop_ids.empty()) throw std::runtime_error("default_stop cannot specify stop IDs");
  if (r.spec < 0 || r.spec > kDraftDepth) throw std::runtime_error("spec must be in [0,3]");
  draft.spec = r.spec;
  CheckDecodePolicy(draft);
  r.lookup = draft.lookup;
  r.lookup_min = draft.lookup_min;
  if (r.cache_control != "auto" && r.cache_control != "bypass" && r.cache_control != "refresh")
    throw std::runtime_error("cache_control must be auto, bypass, or refresh");
  if (r.cache_prefix_tokens < 0 || size_t(r.cache_prefix_tokens) > r.ids.size() ||
      r.shared_prefix_tokens < 0 || size_t(r.shared_prefix_tokens) > r.ids.size())
    throw std::runtime_error("cache and shared prefixes must be inside the prompt");
  const sampling::Options options{r.temperature, r.top_k, r.top_p, r.min_p, r.seed, r.presence_penalty,
                                  r.frequency_penalty, r.repetition_penalty, r.penalty_prompt};
  if (const auto error = options.Error(info.vocab); !error.empty()) throw std::runtime_error(error);
  if (r.penalty_prompt > int64_t(r.ids.size())) throw std::runtime_error("penalty_prompt exceeds prompt length");
  return r;
}

struct CommandLine {
  std::string op = "invalid";
  uint64_t id = 0;
  std::optional<OpenRequest> request;
};

// Parse the envelope first. A rejected request must still get the open boundary
// when the request object precedes the op field.
void ParseCommand(std::string_view line, const EngineInfo& info, CommandLine& cmd) try {
  if (line.size() > ServeLineBytes(info.context)) throw std::runtime_error("request exceeds the serve JSON-line limit");
  st::Scanner s(line, "batch-v1", /*recover=*/true);
  std::string_view request;
  std::set<std::string> fields;
  s.Expect('{');
  while (!s.Peek('}')) {
    const auto k = s.Str();
    if (!fields.insert(k).second) throw std::runtime_error("duplicate batch field");
    s.Expect(':');
    if (k == "op") {
      const auto op = s.Str();
      if (!ProtocolName(op)) throw std::runtime_error("invalid operation name");
      cmd.op = op;
    } else if (k == "request_id") cmd.id = s.Uint();
    else if (k == "every") throw std::runtime_error("NemoChonk does not support interleaved prefill");
    else if (k == "request_ids") {
      s.Expect('[');
      if (s.Peek(']')) throw std::runtime_error("request_ids cannot be empty");
      cmd.id = s.Uint();
      if (s.Peek(',')) throw std::runtime_error("NemoChonk supports one request at a time");
      s.Expect(']');
    } else if (k == "request") {
      const auto start = s.pos();
      s.Skip();
      request = line.substr(start, s.pos() - start);
    } else throw std::runtime_error("unknown batch field");
    s.Separator('}');
  }
  s.Expect('}');
  s.Finish();
  if (cmd.op == "ping" || cmd.op == "shutdown") {
    if (fields.size() != 1) throw std::runtime_error(cmd.op + " takes no arguments");
  } else if (cmd.op == "open") {
    if (!cmd.id || fields != std::set<std::string>{"op", "request_id", "request"})
      throw std::runtime_error("open requires a positive request_id and a request");
    cmd.request = ParseRequest(request, info);
  } else if (cmd.op == "prefill" || cmd.op == "close" || cmd.op == "spec_step") {
    if (!cmd.id || fields != std::set<std::string>{"op", "request_id"})
      throw std::runtime_error(cmd.op + " requires one positive request_id");
  } else if (cmd.op == "step" || cmd.op == "verify_step") {
    if (!cmd.id || fields != std::set<std::string>{"op", "request_ids"})
      throw std::runtime_error(cmd.op + " requires one positive ID in request_ids");
  } else throw std::runtime_error("unsupported batch operation: " + cmd.op);
} catch (const std::runtime_error& e) {
  // Only the parser and explicit engine refusals can reject an open safely.
  throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, e.what());
}

std::string EventLine(const Event& e, int context) {
  const auto lease = R"(,"request_id":)" + std::to_string(e.request_id) +
                     R"(,"slot_generation":)" + std::to_string(e.slot_generation);
  // Keep this spelling identical to sched/link.rs:plain_token in the Rust host.
  if (e.kind == CRUCIBLE_EVENT_TOKEN)
    return R"({"event":"token")" + lease + R"(,"id":)" + std::to_string(e.token) + "}";
  if (e.kind == CRUCIBLE_EVENT_OPENED)
    return R"({"event":"opened")" + lease + R"(,"slot_context":)" + std::to_string(context) +
           R"(,"cached_tokens":)" + std::to_string(e.cached_tokens) + "}";
  if (e.kind == CRUCIBLE_EVENT_ERROR)
    return R"({"event":"error")" + lease + R"(,"recoverable":true,"error":)" + JsonQuote(e.message) + "}";

  const auto seconds = [](double t) { return std::isfinite(t) && t > 0 ? t : 0.0; };
  std::ostringstream out;
  out.imbue(std::locale::classic());
  out << std::fixed << std::setprecision(9) << std::boolalpha
      << R"({"event":"done")" << lease << R"(,"finish_reason":)" << (e.stopped ? "\"stop\"" : "\"length\"")
      << R"(,"prompt_tokens":)" << e.prompt_tokens << R"(,"completion_tokens":)" << e.completion_tokens
      << R"(,"prefill_seconds":)" << seconds(e.prefill_seconds) << R"(,"decode_seconds":)" << seconds(e.decode_seconds)
      << R"(,"cache_hit":)" << (e.cached_tokens > 0) << R"(,"cached_tokens":)" << e.cached_tokens
      << R"(,"prefill_tokens":)" << e.prompt_tokens - e.cached_tokens << R"(,"cache_bytes":)" << e.cache_bytes
      << R"(,"restore_seconds":)" << seconds(e.restore_seconds) << R"(,"capture_seconds":)" << seconds(e.capture_seconds)
      << R"(,"slot_context":)" << context;
  if (e.has_draft) {
    out << R"(,"draft_proposed":)" << e.draft_proposed << R"(,"draft_accepted":)" << e.draft_accepted
        << R"(,"spec_steps":)" << e.draft_steps;
  }
  out << '}';
  return std::move(out).str();
}

class NemoServe final : public ServeBackend {
 public:
  NemoServe(const Settings& settings, LineSink sink)
      : sink_(std::move(sink)), engine_(LoadEngineBackend(settings.load)), no_mtp_(settings.load.mtp_window == 0) {
    if (!engine_) throw Failure(CRUCIBLE_E_ENGINE, "NemoChonk engine did not load");
    info_ = engine_->Info();
    if (info_.context != settings.load.context || info_.prefill_rows != kGrid || info_.eos < 0 ||
        info_.eos >= info_.vocab || info_.layers <= 0 || info_.hidden <= 0)
      throw Failure(CRUCIBLE_E_ENGINE, "invalid NemoChonk engine information");
    session_ = engine_->CreateSession(settings.session);
    if (!session_ || session_->Poisoned()) throw Failure(CRUCIBLE_E_ENGINE, "NemoChonk session did not start");
    const auto si = session_->Info();
    if (si.slots != 1 || si.context != info_.context) throw Failure(CRUCIBLE_E_ENGINE, "invalid NemoChonk slot layout");
    pass_rows_ = si.pass_rows;
    sink_(NemoReady(info_));
  }

  std::optional<int> Command(std::string_view line) override {
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    CommandLine cmd;
    std::optional<size_t> cursor;
    try {
      ParseCommand(line, info_, cmd);
      if (exit_) throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "the NemoChonk serve loop has ended");
      CheckSession();
      if (cmd.op == "shutdown") {
        Finish();
        CheckSession();
      } else if (cmd.op == "open") Open(cmd);
      else if (cmd.op != "ping") Run(cmd, cursor);
    } catch (const FatalError&) {
      exit_ = 1;
      throw;  // The C layer preserves the device status and ends the loop.
    } catch (const Failure& e) {
      if (e.Status() != CRUCIBLE_E_REFUSED && e.Status() != CRUCIBLE_E_INVALID_ARGUMENT) exit_ = 1;
      Error(cmd, e.what());
    } catch (const std::exception& e) {
      exit_ = 1;  // The engine can throw after it writes to the slot.
      Error(cmd, e.what());
    }
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << R"({"event":"batch_end","op":)" << JsonQuote(cmd.op);
    if (cursor) out << R"(,"cursor":)" << *cursor;
    out << R"(,"engine_s":)" << std::fixed << std::setprecision(6)
        << std::chrono::duration<double>(Clock::now() - start).count() << '}';
    sink_(std::move(out).str());
    if (session_->Poisoned()) exit_ = 1;
    // The C layer treats any returned status as a poisoned loop, including zero.
    if (exit_ && *exit_) return exit_;
    return std::nullopt;
  }

  int Finish() override {
    if (exit_) return *exit_;
    exit_ = 1;
    try {
      if (session_->Poisoned()) return 1;
      if (slot_) session_->Close(slot_->id);
      slot_.reset();
      if (!session_->Poisoned()) session_->Settle();
      if (!session_->Poisoned()) exit_ = 0;
      return *exit_;
    } catch (const FatalError&) {
      throw;
    } catch (const Failure& e) {
      throw ServeEnded(e.Status(), 1, e.what());
    } catch (const std::exception& e) {
      throw ServeEnded(CRUCIBLE_E_ENGINE, 1, e.what());
    }
  }

 private:
  struct Slot {
    uint64_t id, generation;
    size_t prompt, cursor;
    int limit, generated;
    std::vector<int> stops;
  };

  void Error(const CommandLine& cmd, const std::string& text) {
    const bool recoverable = cmd.op == "open" && !exit_ && !session_->Poisoned();
    sink_(R"({"event":"error","error":)" + JsonQuote(text) + R"(,"recoverable":)" + (recoverable ? "true}" : "false}"));
  }

  void CheckSession() const {
    if (session_->Poisoned()) throw Failure(CRUCIBLE_E_POISONED, "the NemoChonk session is poisoned");
  }

  void Open(const CommandLine& cmd) {
    if (slot_) throw Failure(CRUCIBLE_E_REFUSED, "the NemoChonk slot is busy");
    const auto& request = *cmd.request;
    if (request.spec && no_mtp_) throw Failure(CRUCIBLE_E_REFUSED, "spec requires MTP");
    const auto events = session_->Open(cmd.id, request);
    CheckSession();
    if (events.size() != 1 || events.front().request_id != cmd.id)
      throw Failure(CRUCIBLE_E_ENGINE, "invalid NemoChonk open reply");
    const auto& e = events.front();
    if (e.kind != CRUCIBLE_EVENT_ERROR) {
      if (e.kind != CRUCIBLE_EVENT_OPENED || !e.slot_generation || (e.slot_context && e.slot_context != info_.context) ||
          e.cached_tokens > request.ids.size()) throw Failure(CRUCIBLE_E_ENGINE, "invalid NemoChonk slot lease");
      slot_ = Slot{cmd.id, e.slot_generation, request.ids.size(), e.cached_tokens, request.max_tokens, 0,
                   request.default_stop ? std::vector<int>{info_.eos} : request.stop_ids};
    }
    sink_(EventLine(e, info_.context));
  }

  void Run(const CommandLine& cmd, std::optional<size_t>& cursor) {
    if (!slot_ || cmd.id != slot_->id) throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "no active request with that ID");
    if (cmd.op == "close") {
      session_->Close(cmd.id);
      CheckSession();
      slot_.reset();
      return;
    }
    const bool prefill = cmd.op == "prefill";
    if (prefill != (slot_->generated == 0))
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "wrong operation for the current request phase");
    Events events;
    // Report the actual native cursor, not the negotiated grid size.
    if (prefill) events = session_->Prefill(cmd.id, {}, kGrid, {});
    else if (cmd.op == "step") events = session_->Step({cmd.id});
    else if (cmd.op == "verify_step") events = session_->VerifyStep({cmd.id});
    else events = session_->SpecStep(cmd.id);
    CheckSession();
    if (events.empty()) {
      if (!prefill || slot_->prompt - slot_->cursor <= pass_rows_)
        throw Failure(CRUCIBLE_E_ENGINE, "NemoChonk omitted a token or completion");
      slot_->cursor += pass_rows_;
      cursor = slot_->cursor;
      return;
    }
    // Validate the entire pass before publishing any token. A stale sequence or
    // malformed completion leaves the state uncertain: never reuse its slot.
    const bool error = events.back().kind == CRUCIBLE_EVENT_ERROR;
    const bool done = events.back().kind == CRUCIBLE_EVENT_DONE;
    const auto count = events.size() - (done || error);
    const size_t span = prefill || cmd.op == "step" ? 1 : 1 + kDraftDepth;
    if (count > span || (error && count) || (!error && !count && slot_->limit != 0))
      throw Failure(CRUCIBLE_E_ENGINE, "invalid NemoChonk output span");
    bool stopped = false;
    for (size_t i = 0; i < events.size(); ++i) {
      const auto& e = events[i];
      if (e.request_id != cmd.id || e.slot_generation != slot_->generation)
        throw Failure(CRUCIBLE_E_ENGINE, "invalid NemoChonk sequence event");
      if (i < count) {
        if (stopped || e.kind != CRUCIBLE_EVENT_TOKEN || e.token < 0 || e.token >= info_.vocab)
          throw Failure(CRUCIBLE_E_ENGINE, "invalid NemoChonk token event");
        stopped = std::ranges::find(slot_->stops, e.token) != slot_->stops.end();
      }
    }
    slot_->generated += int(count);
    const auto& last = events.back();
    const bool terminal = stopped || slot_->generated == slot_->limit;
    if (slot_->generated > slot_->limit || (!error && done != terminal) ||
        (done && (last.stopped != stopped || last.prompt_tokens != slot_->prompt ||
                  last.completion_tokens != uint64_t(slot_->generated) || last.cached_tokens > slot_->prompt ||
                  (last.slot_context && last.slot_context != info_.context))))
      throw Failure(CRUCIBLE_E_ENGINE, "invalid NemoChonk completion");
    if (prefill && !error) cursor = slot_->prompt;
    if (done || error) slot_.reset();  // The session has already freed the request.
    for (const auto& event : events) sink_(EventLine(event, info_.context));
  }

  LineSink sink_;
  std::unique_ptr<EngineBackend> engine_;
  std::unique_ptr<SessionBackend> session_;
  EngineInfo info_;
  size_t pass_rows_;
  bool no_mtp_;
  std::optional<Slot> slot_;
  std::optional<int> exit_;
};
}  // namespace

std::unique_ptr<ServeBackend> StartServeBackend(const ServeConfig& config, LineSink sink) {
  if (!sink) throw ServeEnded(CRUCIBLE_E_INVALID_ARGUMENT, 2, "missing NemoChonk line sink");
  Settings settings;
  try {
    settings = ParseArgs(config);
  } catch (const std::runtime_error& e) {
    throw ServeEnded(CRUCIBLE_E_INVALID_ARGUMENT, 2, e.what());
  }
  try {
    return std::make_unique<NemoServe>(settings, sink);
  } catch (const FatalError&) {
    throw;
  } catch (const AdmissionRefused& e) {
    sink(R"({"event":"admission_refused","error":)" + JsonQuote(e.what()) + "}");
    throw ServeEnded(CRUCIBLE_E_REFUSED, 4, e.what());
  } catch (const Failure& e) {
    if (e.Status() == CRUCIBLE_E_REFUSED) {
      sink(R"({"event":"admission_refused","error":)" + JsonQuote(e.what()) + "}");
      throw ServeEnded(e.Status(), 4, e.what());
    }
    const bool option = e.Status() == CRUCIBLE_E_INVALID_ARGUMENT || e.Status() == CRUCIBLE_E_CONFIG;
    throw ServeEnded(e.Status(), option ? 2 : 1, e.what());
  } catch (const std::bad_alloc&) {
    throw ServeEnded(CRUCIBLE_E_OUT_OF_MEMORY, 1, "NemoChonk startup ran out of memory");
  } catch (const std::exception& e) {
    throw ServeEnded(CRUCIBLE_E_ENGINE, 1, e.what());
  }
}
}  // namespace crucible::ffi
