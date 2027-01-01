// The batch-v1 serve loop of the family plugins. A family gives its engine, its flags, its request dialect and the few
// hooks where its session differs; PluginBatchServe owns the command loop, the slots and the reply lines.
#pragma once
#include <algorithm>
#include <charconv>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "../layers/numerics.h"
#include "../runtime/fatal.h"
#include "../runtime/prefill_checkpoints.h"
#include "../serve/plugin_batch_protocol.h"
#include "backend.h"

namespace crucible::ffi {

inline constexpr size_t kPluginServeLineBytes = size_t(16) << 20;

// What a family declares about its serve loop.
struct PluginServeCaps {
  std::string_view family;  // The "family" of the ready line and the start of the error texts.
  std::string_view arch;
  RequestDialect request;
  // The serve derives a cache tenant only when the session of the family does not. Deriving twice would split the
  // cache, and deriving nowhere would share the state of one mode with another.
  bool derive_ablate_in_serve = false;
  bool derive_phase_in_serve = false;
  std::string_view unnamed_op = "invalid";  // The batch_end op of a command without a valid operation.
  std::string_view oversized = "request exceeds the serve JSON-line limit";
};

[[noreturn]] inline void RefuseOpen(std::string_view label, std::string_view text) {
  throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, std::string(label) + std::string(text));
}

// The answer of a session to an ID that it does not run. The serve loop trusts only this type: a close that fails for
// another reason can leave the request in the session, whatever its status is.
class UnknownRequest final : public Failure {
 public:
  explicit UnknownRequest(const std::string& message) : Failure(CRUCIBLE_E_INVALID_ARGUMENT, message) {}
};

// ---- Startup flags ------------------------------------------------------------------------------------------

[[noreturn]] inline void RefuseServeStart(std::string_view family, const std::string& text) {
  throw ServeEnded(CRUCIBLE_E_INVALID_ARGUMENT, 2, std::string(family) + " serve: " + text);
}

inline int ParseStrictServeInt(std::string_view family, std::string_view text, int low, int high,
                               const std::string& flag) {
  if (text.empty()) RefuseServeStart(family, "empty value for " + flag);
  int value = 0;
  const auto parsed = std::from_chars(text.data(), text.data() + text.size(), value);
  if (parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size() || value < low || value > high)
    RefuseServeStart(family, "invalid " + flag + " value (expected " + std::to_string(low) + ".." +
                                 std::to_string(high) + ")");
  return value;
}

class ServeArgs {
 public:
  ServeArgs(std::string_view family, const std::vector<std::string>& args) : family_(family), args_(args) {}

  bool Next() {
    if (next_ == args_.size()) return false;
    flag_ = args_[next_++];
    return true;
  }
  const std::string& Flag() const { return flag_; }
  bool Is(std::string_view flag) const { return flag_ == flag; }
  // No value starts with two dashes: a flag in its place means that the value is missing. A path can start with "./".
  std::string_view Value() {
    if (next_ == args_.size() || args_[next_].starts_with("--")) Refuse("missing value for " + flag_);
    return args_[next_++];
  }
  int Int(int low, int high) { return ParseStrictServeInt(family_, Value(), low, high, flag_); }
  bool Switch() { return Int(0, 1) == 1; }
  [[noreturn]] void Refuse(const std::string& text) const { RefuseServeStart(family_, text); }

 private:
  std::string_view family_;
  const std::vector<std::string>& args_;
  size_t next_ = 0;
  std::string flag_;
};

struct PluginServeStart {
  LoadConfig load;
  SessionConfig session;
  int streams = 1, short_streams = 0, short_ctx = 0;
  std::string draft_dir;
  bool draft_tree = false, vision = false;
};

struct CommonServeLimits {
  int max_context = 0;
  int max_streams = 8;
  int max_short_streams = 8;
  int max_prefill = 0;
};

// The slot layout flags that every family takes. False: the flag is another one, and its value is still unread.
inline bool ParseCommonServeFlag(ServeArgs& args, const CommonServeLimits& limits, PluginServeStart& start) {
  if (args.Is("--ctx")) start.load.context = args.Int(1, limits.max_context);
  else if (args.Is("--streams")) start.streams = args.Int(1, limits.max_streams);
  else if (args.Is("--short-streams")) start.short_streams = args.Int(0, limits.max_short_streams);
  else if (args.Is("--short-ctx")) start.short_ctx = args.Int(1, limits.max_context);
  else if (args.Is("--prefill")) start.load.prefill_rows = args.Int(0, limits.max_prefill);
  else return false;
  return true;
}

// The cache, state disk and unified KV flags of GLM-5.3 and DeepSeek-V4.1.
inline bool ParsePagedServeFlag(ServeArgs& args, PluginServeStart& start) {
  auto& sc = start.session;
  if (args.Is("--vision")) start.vision = args.Switch();
  else if (args.Is("--session-replay")) (void)args.Switch();
  else if (args.Is("--slot-resume")) sc.slot_resume = args.Switch();
  else if (args.Is("--slot-checkpoints")) sc.slot_checkpoints = args.Switch();
  else if (args.Is("--cache-probation")) sc.cache_probation = args.Switch();
  else if (args.Is("--cache-idle-minutes")) sc.cache_idle_minutes = args.Int(0, 10080);
  else if (args.Is("--conversation-cache-mib")) sc.cache_mib = args.Int(0, kServeMaxCacheMib);
  else if (args.Is("--host-reserve-mib")) sc.host_reserve_mib = args.Int(kServeMinHostReserveMib, kServeMaxCacheMib);
  else if (args.Is("--kv-idle-shrink-seconds")) sc.kv_idle_shrink_seconds = ParseKvIdleShrinkSeconds(args.Value());
  else if (args.Is("--kv-cold-max-idle-seconds")) sc.kv_cold_max_idle_seconds = ParseKvColdMaxIdleSeconds(args.Value());
  else if (args.Is("--kv-min-segments")) sc.kv_min_segments = uint32_t(args.Int(0, 256));
  else if (args.Is("--prefill-checkpoint-interval"))
    sc.prefill_checkpoint_interval = args.Int(0, kMaxPrefillCheckpointInterval);
  else if (args.Is("--state-dir")) sc.state_dir = std::string(args.Value());
  else if (args.Is("--state-disk-gib")) sc.state_disk_gib = args.Int(1, 65536);
  else if (args.Is("--state-disk-write-gib-per-day"))
    sc.state_disk_write_gib_per_day = ParseServeDiskLimit(ParseDailyWriteGiB, args.Value());
  else if (args.Is("--state-disk-max-temp-c"))
    sc.state_disk_max_temp_c = ParseServeDiskLimit(ParseDiskMaxTemp, args.Value());
  else if (args.Is("--state-disk-write-delay-ms")) sc.state_disk_write_delay_ms = args.Int(0, 60000);
  else if (args.Is("--mtp-window")) start.load.mtp_window = args.Int(0, 262144);
  else if (!args.Is("--batched")) return false;
  return true;
}

inline void CheckPagedServeStart(std::string_view family, const SessionConfig& session) {
  CheckKvColdMaxIdle(session.kv_idle_shrink_seconds, session.kv_cold_max_idle_seconds);
  try {
    CheckPrefillCheckpointInterval(session.prefill_checkpoint_interval, NumericsExact());
  } catch (const std::invalid_argument& e) {
    RefuseServeStart(family, e.what());
  }
}

// The external DFlash drafter flags of Inkling 2 and Muse-Glimmer. The host plugin has no drafter.
inline bool ParseDraftServeFlag(ServeArgs& args, std::string_view family, bool gpu_plugin, PluginServeStart& start) {
  if (args.Is("--dflash-tree")) {
    start.draft_tree = true;
    return true;
  }
  if (!args.Is("--dflash")) return false;
  const auto dir = args.Value();
  const bool control = std::ranges::any_of(dir, [](unsigned char c) { return c < 32 || c == 127; });
  if (!gpu_plugin || !start.draft_dir.empty() || dir.empty() || dir.size() > 4096 || control)
    throw ServeEnded(CRUCIBLE_E_INVALID_ARGUMENT, 2,
                     std::string(family) + ": --dflash requires one draft directory and the GPU plugin");
  start.draft_dir = std::string(dir);
  return true;
}

// The last step of a flag chain. The host passes the flags of this list to every family, each with a value, and an
// engine without a use for one skips it. Any other flag is a mistake that must not start the engine with a default.
inline void SkipOrRefuseServeFlag(ServeArgs& args) {
  constexpr std::string_view kSkipped[] = {"--profile", "--admission-reserve-mib", "--fit", "--kv-cache-dtype"};
  if (std::ranges::find(kSkipped, args.Flag()) == std::end(kSkipped)) args.Refuse("unknown argument: " + args.Flag());
  (void)args.Value();
}

inline void CheckShortStreams(std::string_view family, const PluginServeStart& start, const char* bound) {
  if (start.short_streams > 0 && start.short_streams >= start.streams)
    RefuseServeStart(family, std::string("--short-streams must be ") + bound);
  if (start.short_streams == 0 && start.short_ctx > 0)
    RefuseServeStart(family, "--short-ctx requires --short-streams > 0");
}

inline void CheckShortContext(std::string_view family, const PluginServeStart& start, int context, const char* bound) {
  if (start.short_streams > 0 && (start.short_ctx <= 0 || start.short_ctx >= context))
    RefuseServeStart(family, std::string("--short-ctx must be ") + bound);
}

// The short slots come last.
inline std::vector<int> SplitSlotContexts(const PluginServeStart& start, int context) {
  std::vector<int> contexts(size_t(start.streams), context);
  std::fill_n(contexts.end() - start.short_streams, start.short_streams, start.short_ctx);
  return contexts;
}

// ---- Open checks --------------------------------------------------------------------------------------------

inline sampling::Options SamplingOptionsFromRequest(const OpenRequest& r) {
  return {r.temperature,        r.top_k, r.top_p, r.min_p, r.seed, r.presence_penalty, r.frequency_penalty,
          r.repetition_penalty, r.penalty_prompt};
}

inline int ResolveSlotContext(const OpenRequest& r, int session_context, std::string_view label) {
  if (r.slot_context < 0 || r.slot_context > session_context) RefuseOpen(label, "requested slot_context out of range");
  return r.slot_context ? r.slot_context : session_context;
}

// max_route_k 0: the family has no phase fields.
inline sampling::Options ValidateOpenSampling(const OpenRequest& r, int vocab, int max_route_k, std::string_view label,
                                              bool allow_multi_tool = false) {
  const auto options = SamplingOptionsFromRequest(r);
  if (const auto error = options.Error(vocab); !error.empty()) RefuseOpen(label, error);
  if (max_route_k > 0) {
    if (const auto error = r.phases.Error(vocab, max_route_k, allow_multi_tool); !error.empty()) RefuseOpen(label, error);
    if (r.phases.think_moe_end > int64_t(r.ids.size())) RefuseOpen(label, "think_moe_end exceeds prompt length");
  }
  if (r.penalty_prompt > int64_t(r.ids.size())) RefuseOpen(label, "penalty_prompt exceeds prompt length");
  return options;
}

// The rows that a request can write: its last token never enters the cache.
inline uint64_t SlotRowsNeeded(const OpenRequest& r) {
  return uint64_t(r.ids.size()) + (r.max_tokens > 0 ? uint64_t(r.max_tokens) - 1u : 0u);
}

inline void ValidateCommonOpenRequest(const OpenRequest& r, int vocab, int slot_context, int max_spec, int max_route_k,
                                      std::string_view label) {
  if (slot_context <= 0 || vocab <= 0) RefuseOpen(label, "invalid session geometry");
  if (r.ids.empty()) RefuseOpen(label, "prompt ids must be non-empty");
  if (r.max_tokens < 0) RefuseOpen(label, "max_tokens must be nonnegative");
  if (r.spec < 0 || r.spec > max_spec) RefuseOpen(label, "spec depth out of range");
  if (SlotRowsNeeded(r) > uint64_t(slot_context)) RefuseOpen(label, "prompt and max_tokens exceed slot context");
  const auto outside = [vocab](int token) { return token < 0 || token >= vocab; };
  if (std::ranges::any_of(r.ids, outside)) RefuseOpen(label, "prompt token id out of vocabulary range");
  if (std::ranges::any_of(r.stop_ids, outside)) RefuseOpen(label, "stop token id out of vocabulary range");
  (void)ValidateOpenSampling(r, vocab, max_route_k, label);
}

inline StateTenant DeriveServeTenant(const PluginServeCaps& caps, const OpenRequest& r) {
  const StateTenant tenant = caps.derive_ablate_in_serve && r.ablate ? AblatedTenant(r.tenant) : r.tenant;
  return caps.derive_phase_in_serve ? PhaseTenant(tenant, r.phases) : tenant;
}

// Parses and checks one request object for the families with a strict envelope.
template <class ReadFamilyField>
OpenRequest ParsePluginOpenRequest(const PluginServeCaps& caps, std::string_view json, int vocab, int max_route_k,
                                   ReadFamilyField&& read_family_field) {
  st::Scanner s(json, "request", /*recover=*/true);
  PhaseParser phases;
  OpenRequest r;
  r.max_tokens = 32;
  ParseCommonOpenFields(s, caps.request, phases, r, read_family_field);
  s.Finish();
  if (r.max_tokens <= 0) throw std::runtime_error(std::string(caps.request.label) + "max_tokens must be positive");
  const auto base = SamplingOptionsFromRequest(r);
  if (const auto error = base.Error(vocab); !error.empty()) throw std::runtime_error(error);
  if (caps.request.phases) phases.Apply(r.phases, base, vocab, max_route_k);
  if (r.phases.think_moe_end > int64_t(r.ids.size())) throw std::runtime_error("think_moe_end exceeds prompt length");
  if (r.penalty_prompt > int64_t(r.ids.size()))
    throw std::runtime_error("penalty_prompt must be -1 or a prompt length");
  ValidateCacheBreakpoints(r.cache_breakpoints, r.ids.size());
  r.tenant = DeriveServeTenant(caps, r);
  return r;
}

// ---- Events and reply lines ---------------------------------------------------------------------------------

// An event of an active request with the fields that every session fills in.
template <class Request>
Event LeaseEvent(int kind, const Request& r, int slot_context) {
  Event e;
  e.kind = kind;
  e.request_id = r.id;
  e.slot_generation = r.slot_generation;
  e.slot_context = slot_context;
  e.prompt_tokens = r.req.ids.size();
  e.completion_tokens = uint64_t(r.generated);
  return e;
}

template <class Request>
Event TokenEvent(const Request& r, int token, int slot_context) {
  Event e = LeaseEvent(CRUCIBLE_EVENT_TOKEN, r, slot_context);
  e.token = token;
  return e;
}

template <class Request>
Event DoneEvent(const Request& r, bool stopped, int slot_context) {
  Event e = LeaseEvent(CRUCIBLE_EVENT_DONE, r, slot_context);
  e.stopped = stopped;
  e.prefill_seconds = r.prefill_seconds;
  e.decode_seconds = r.decode_seconds;
  return e;
}

inline Event OpenedEvent(uint64_t id, uint64_t generation, int slot_context, uint64_t cached_tokens) {
  Event e;
  e.kind = CRUCIBLE_EVENT_OPENED;
  e.request_id = id;
  e.slot_generation = generation;
  e.slot_context = slot_context;
  e.cached_tokens = cached_tokens;
  return e;
}

// A lease can close without a done event. Keep cumulative counters on the wire before that close.
inline std::string PluginDraftFields(const Event& e) {
  if (!e.has_draft) return {};
  return R"(,"draft_proposed":)" + std::to_string(e.draft_proposed) +
         R"(,"draft_accepted":)" + std::to_string(e.draft_accepted) + R"(,"spec_steps":)" + std::to_string(e.draft_steps);
}

inline std::string FormatDoneFields(const Event& e, int slot_context) {
  const auto field = [](const char* name, const std::string& value) { return std::string(name) + value; };
  const uint64_t prefilled = e.prompt_tokens - std::min(e.prompt_tokens, e.cached_tokens);
  std::string out = field(R"(,"prompt_tokens":)", std::to_string(e.prompt_tokens)) +
                    field(R"(,"completion_tokens":)", std::to_string(e.completion_tokens)) +
                    field(R"(,"finish_reason":)", e.stopped ? R"("stop")" : R"("length")");
  if (e.pool_limit && !e.stopped) out += R"(,"pool_limit":true)";
  out += field(R"(,"prefill_seconds":)", JsonSeconds(e.prefill_seconds)) +
         field(R"(,"decode_seconds":)", JsonSeconds(e.decode_seconds)) +
         field(R"(,"cache_hit":)", e.cached_tokens ? "true" : "false") +
         field(R"(,"cached_tokens":)", std::to_string(e.cached_tokens)) +
         field(R"(,"prefill_tokens":)", std::to_string(prefilled)) +
         field(R"(,"cache_bytes":)", std::to_string(e.cache_bytes)) +
         field(R"(,"restore_seconds":)", JsonSeconds(e.restore_seconds)) +
         field(R"(,"capture_seconds":)", JsonSeconds(e.capture_seconds)) +
         field(R"(,"slot_context":)", std::to_string(slot_context));
  if (e.slot_device_bytes)
    out += field(R"(,"slot_device_bytes":)", std::to_string(e.slot_device_bytes)) +
           field(R"(,"slot_checkpoint_bytes":)", std::to_string(e.slot_checkpoint_bytes));
  out += PluginDraftFields(e);
  if (e.constraint_counts) out += R"(,"constraint":)" + ConstraintCountsJson(*e.constraint_counts);
  return out;
}

// One session event as its batch-v1 line.
inline std::string FormatPluginEventJson(const Event& e, int slot_context) {
  const auto line = [&e](const char* name, const std::string& fields) {
    return std::string(R"({"event":")") + name + R"(","request_id":)" + std::to_string(e.request_id) +
           R"(,"slot_generation":)" + std::to_string(e.slot_generation) + fields + "}";
  };
  switch (e.kind) {
    case CRUCIBLE_EVENT_OPENED:
      return line("opened", R"(,"slot_context":)" + std::to_string(slot_context) + R"(,"cached_tokens":)" +
                                std::to_string(e.cached_tokens));
    case CRUCIBLE_EVENT_TOKEN: {
      // Keep this spelling identical to sched/link.rs:plain_token in the Rust host.
      std::string fields = R"(,"id":)" + std::to_string(e.token);
      for (size_t i = 0; i < e.logprobs.size(); ++i)
        fields += (i ? ",[" : R"(,"logprobs":[[)") + std::to_string(e.logprobs[i].id) + "," +
                  JsonNumber(e.logprobs[i].logprob, std::chars_format::general, 9) + "]";
      if (!e.logprobs.empty()) fields += "]";
      if (e.has_draft && e.draft_steps) fields += PluginDraftFields(e);
      return line("token", fields);
    }
    case CRUCIBLE_EVENT_DONE:
      return line("done", FormatDoneFields(e, slot_context));
    case kEventHeld:
      return line("held", {});
    case kEventPaused:
      return line("paused", R"(,"reason":)" + JsonQuote(e.message.empty() ? "kv_pool_lifo" : e.message) + PluginDraftFields(e));
    default:
      return line("error", R"(,"error":)" + JsonQuote(e.message) + R"(,"recoverable":true)");
  }
}

// The ready line: this head, the fields of the family, then the tail.
inline std::string FormatReadyHead(const PluginServeCaps& caps, const EngineInfo& info, int context,
                                   std::span<const int> slot_contexts) {
  std::string slots;
  for (const int slot : slot_contexts) slots += (slots.empty() ? "" : ",") + std::to_string(slot);
  return R"({"event":"ready","protocol":"batch-v1","family":")" + std::string(caps.family) + R"(","vocab":)" +
         std::to_string(info.vocab) + R"(,"context":)" + std::to_string(context) + R"(,"eos":)" +
         std::to_string(info.eos) + R"(,"layers":)" + std::to_string(info.layers) + R"(,"streams":)" +
         std::to_string(slot_contexts.size()) + R"(,"prefill_rows":)" + std::to_string(info.prefill_rows) +
         R"(,"slot_contexts":[)" + slots + "]";
}

inline std::string FormatReadyTail(const PluginServeCaps& caps, const EngineInfo& info) {
  return R"(,"line_bytes":)" + std::to_string(kPluginServeLineBytes) + R"(,"model":{"arch":")" + std::string(caps.arch) +
         R"(","vocab":)" + std::to_string(info.vocab) + R"(,"eos":)" + std::to_string(info.eos) + R"(,"layers":)" +
         std::to_string(info.layers) + R"(,"hidden":)" + std::to_string(info.hidden) + "}}";
}

// ---- Slots --------------------------------------------------------------------------------------------------

class SlotTable {
 public:
  struct Lease {
    int slot = -1, context = 0;
    size_t prompt = 0;
  };

  SlotTable() = default;
  explicit SlotTable(std::vector<int> contexts) : contexts_(std::move(contexts)), busy_(contexts_.size(), false) {}

  // The free slot with the smallest context that holds the rows. A tie keeps the lowest index. -1: none.
  int FindSmallestFree(uint64_t rows) const noexcept {
    int best = -1;
    for (size_t s = 0; s < contexts_.size(); ++s) {
      if (busy_[s] || uint64_t(contexts_[s]) < rows) continue;
      if (best < 0 || contexts_[s] < contexts_[size_t(best)]) best = int(s);
    }
    return best;
  }
  int Context(int slot) const { return contexts_.at(size_t(slot)); }
  const Lease* Find(uint64_t id) const noexcept {
    const auto it = active_.find(id);
    return it == active_.end() ? nullptr : &it->second;
  }
  void Bind(uint64_t id, int slot, size_t prompt) {
    active_[id] = {slot, Context(slot), prompt};
    busy_[size_t(slot)] = true;
  }
  void Release(uint64_t id) noexcept {
    const auto it = active_.find(id);
    if (it == active_.end()) return;
    busy_[size_t(it->second.slot)] = false;
    active_.erase(it);
  }

 private:
  std::vector<int> contexts_;
  std::vector<bool> busy_;
  std::map<uint64_t, Lease> active_;
};

// ---- The loop -----------------------------------------------------------------------------------------------

// Family derives from PluginBatchServe<Family>, declares kCaps and ParseCommand(line, Envelope&), and overrides the
// hooks below by name. A family on the slot table also gives ParseOpen and ValidateOpen.
template <class Family, class Envelope = BatchEnvelope>
class PluginBatchServe : public ServeBackend {
 public:
  std::optional<int> Command(std::string_view line) final {
    if (ended_) return ExitStatus();
    const double start = SteadyNowSeconds();
    Envelope cmd;
    prefill_restored_ = 0;
    std::optional<size_t> cursor;
    const auto end = [&] {
      Emit(FormatBatchEndJson(cmd.op.empty() ? std::string(Family::kCaps.unnamed_op) : cmd.op, cursor, std::nullopt,
                              SteadyNowSeconds() - start, prefill_restored_));
    };
    try {
      if (line.size() > kPluginServeLineBytes) throw std::runtime_error(std::string(Family::kCaps.oversized));
      Self().ParseCommand(line, cmd);
      if (RunControl(cmd)) {
        end();
        if (ended_) return ExitStatus();
        return std::nullopt;
      }
      const Events events = Dispatch(cmd, cursor);
      try {
        EmitEvents(events);
      } catch (...) {
        // The client gets an error for this open, so it never closes the request.
        if (cmd.op == "open" && std::ranges::none_of(events, EndsRequest)) DropFailedOpen(cmd.id, /*taken=*/true);
        throw;
      }
    } catch (const FatalError&) {
      throw;
    } catch (const std::exception& e) {
      // A request that failed to parse before the op field still gets the boundary of an open.
      if (cmd.op.empty() && cmd.has_request) cmd.op = "open";
      Emit(FormatCommandErrorJson(e.what(), cmd.op == "open" && !Broken()));
    }
    end();
    ended_ = ended_ || Broken();  // A shutdown stays one when its own reply failed.
    return ended_ ? std::optional<int>(ExitStatus()) : std::nullopt;
  }

  int Finish() override {
    ended_ = true;
    return ExitStatus();
  }

 protected:
  explicit PluginBatchServe(LineSink sink) : sink_(std::move(sink)) {}

  Family& Self() { return static_cast<Family&>(*this); }
  bool Broken() const { return lost_request_ || (session_ && session_->Poisoned()); }
  int ExitStatus() const { return Broken() ? 1 : 0; }
  void Emit(const std::string& line) {
    if (sink_) sink_(line);
  }

  // load() returns the engine. configure(info) completes the session config between the two loads.
  template <class Load, class Configure>
  void StartEngine(Load&& load, SessionConfig& session, Configure&& configure) {
    try {
      engine_ = load();
      configure(engine_->Info());
      session_ = engine_->CreateSession(session);
      info_ = engine_->Info();
    } catch (const Failure& f) {
      throw ServeEnded(f.Status(), Family::LoadExitStatus(f), f.what());
    }
  }
  static int LoadExitStatus(const Failure&) { return 2; }

  Events Open(BatchEnvelope& cmd) {
    const std::string_view label = Family::kCaps.request.label;
    auto open = Self().ParseOpen(cmd.raw_request);
    OpenRequest& request = open.request;
    if (request.ablate && !info_.ablate_request)
      throw Failure(CRUCIBLE_E_REFUSED, std::string(label) +
                                            "ablate=1 requires CRUCIBLE_ABLATE=FILE and CRUCIBLE_ABLATE_MODE=request");
    Self().CheckOpen(open);
    if (slots_.Find(cmd.id)) RefuseOpen(label, "duplicate active request_id");
    const int slot = slots_.FindSmallestFree(SlotRowsNeeded(request));
    if (slot < 0)
      throw Failure(CRUCIBLE_E_REFUSED,
                    std::string(label) + "no free slot fits the requested prompt and max_tokens");
    request.slot_context = slots_.Context(slot);
    Self().ValidateOpen(request);
    // Before the session opens: a lease that cannot be made must not leave a request without one.
    slots_.Bind(cmd.id, slot, request.ids.size());
    try {
      return Self().OpenSession(cmd.id, open);
    } catch (const FatalError&) {
      throw;  // The loop ends, and the device may be lost: no more calls.
    } catch (...) {
      DropFailedOpen(cmd.id, /*taken=*/false);
      throw;
    }
  }
  // A session can take the request and then fail to make its events. The client gets an error and never closes it, so
  // the loop does. The lease goes last: a slot is free only after the session gave it back.
  // taken: the open returned, so the session has the request, and only a close that succeeds gives the slot back.
  void DropFailedOpen(uint64_t id, bool taken) {
    if (Broken()) return;
    try {
      session_->Close(id);
    } catch (const FatalError&) {
      throw;
    } catch (const UnknownRequest&) {
      lost_request_ = taken;
    } catch (const std::exception&) {
      // No command can reach a request that stays in the session, so the error of the open must not promise a recovery.
      lost_request_ = true;
    }
    slots_.Release(id);
  }
  struct PlainOpen {
    OpenRequest request;
  };
  void CheckOpen(const PlainOpen&) {}
  Events OpenSession(uint64_t id, PlainOpen& open) { return session_->Open(id, open.request); }

  Events Prefill(BatchEnvelope& cmd, std::optional<size_t>& cursor) {
    if (!cmd.ids.empty()) RefuseOpen(Family::kCaps.request.label, "interleaved prefill is not supported");
    const auto* lease = slots_.Find(cmd.id);
    if (!lease) RefuseOpen(Family::kCaps.request.label, "unknown request_id for prefill");
    return Self().PrefillSession(cmd.id, lease->prompt, cursor);
  }
  Events PrefillSession(uint64_t id, size_t prompt, std::optional<size_t>& cursor) {
    Events events = session_->Prefill(id, {}, 0, {});
    cursor = prompt;
    return events;
  }

  void Close(uint64_t id) {
    if (!slots_.Find(id)) RefuseOpen(Family::kCaps.request.label, "unknown request_id for close");
    session_->Close(id);
    slots_.Release(id);
  }

  Events RunFamilyOp(BatchEnvelope& cmd) { RefuseOpen(Family::kCaps.request.label, "unknown op " + cmd.op); }

  // The session goes first: it can use the engine until its destructor ends.
  LineSink sink_;
  // A late cache hit advances the cursor without computing these rows in this command.
  size_t prefill_restored_ = 0;
  bool ended_ = false;
  bool lost_request_ = false;  // The session can hold a request that the client was told is gone.
  EngineInfo info_;
  std::unique_ptr<EngineBackend> engine_;
  std::unique_ptr<SessionBackend> session_;
  SlotTable slots_;

 private:
  // The operations that end without a poison check.
  bool RunControl(const BatchEnvelope& cmd) {
    if (cmd.op == "shutdown") {
      ended_ = true;
      return true;
    }
    if (cmd.op != "ping" && cmd.op != "kv_pool_status") return false;
    if (!session_->Poisoned()) session_->TickMaintenance();
    if (cmd.op == "kv_pool_status") Emit(FormatKvPoolStatusJson(session_->KvPoolStatusJson()));
    return true;
  }

  Events Dispatch(Envelope& cmd, std::optional<size_t>& cursor) {
    if (cmd.op == "open") return Self().Open(cmd);
    if (cmd.op == "prefill") return Self().Prefill(cmd, cursor);
    if (cmd.op == "step") return session_->Step(cmd.ids);
    if (cmd.op == "verify_step") return session_->VerifyStep(cmd.ids);
    if (cmd.op == "spec_step") return session_->SpecStep(cmd.id);
    if (cmd.op == "close") Self().Close(cmd.id);
    else if (cmd.op == "kv_pool_release") Emit(FormatKvPoolReleaseJson(session_->KvPoolReleaseJson(cmd.target_segments)));
    else return Self().RunFamilyOp(cmd);
    return {};
  }

  static bool EndsRequest(const Event& e) {
    return e.kind == CRUCIBLE_EVENT_DONE || e.kind == CRUCIBLE_EVENT_ERROR || e.kind == kEventPaused;
  }

  void EmitEvents(const Events& events) {
    for (const Event& e : events) {
      const auto* lease = slots_.Find(e.request_id);
      Emit(FormatPluginEventJson(e, lease ? lease->context : e.slot_context));
      if (EndsRequest(e)) slots_.Release(e.request_id);
    }
  }
};

}  // namespace crucible::ffi
