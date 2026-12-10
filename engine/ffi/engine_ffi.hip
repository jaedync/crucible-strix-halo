// The real backend of the engine C ABI (backend.h): BatchSession<Engine>, set up as batched serve sets it up
// (engine/serve/batched_serve.h BatchedServeLoop), without the conversation cache, the grammar service and the line
// loop; and the serve line (RealServe), which runs the whole batched serve loop of the CLI.
// It includes the whole engine (the Engine class has internal linkage in engine.hip), so this TU is the engine core
// object of libcrucible_engine.a. ENGINE_LIBRARY renames the CLI entry to CrucibleCliMain (engine/cli/main.cc).
#define ENGINE_LIBRARY
#include "../engine.hip"

#include <charconv>
#include <cstring>
#include <atomic>

#include "backend.h"

namespace crucible::ffi {
namespace {

void AppendNumber(std::string& out, double value) {
  char text[64];
  const auto result = std::to_chars(text, text + sizeof text, value);  // shortest text that reads back exactly
  if (result.ec != std::errc{}) throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "sampling value cannot be written");
  out.append(text, result.ptr);
}

void AppendIds(std::string& out, const std::vector<int>& ids) {
  out += '[';
  for (size_t i = 0; i < ids.size(); ++i) {
    if (i) out += ',';
    out += std::to_string(ids[i]);
  }
  out += ']';
}

// The request as a batch-v1 request object, so that ParseServeRequest (the parser of the Python server's lines) checks
// it and derives its tenant and RoPE mode exactly as for a served request. Numbers only: no text field.
// mtp_prefix: the load's MTP window, as server/api.py sends --mtp-window in every request.
std::string RequestLine(const OpenRequest& r, int mtp_prefix) {
  std::string line = "{\"ids\":";
  AppendIds(line, r.ids);
  line += ",\"max_tokens\":" + std::to_string(r.max_tokens) + ",\"spec\":" + std::to_string(r.spec) +
          ",\"mtp_prefix\":" + std::to_string(mtp_prefix);
  if (!r.default_stop) {
    line += ",\"stop_ids\":";
    AppendIds(line, r.stop_ids);
  }
  line += ",\"temperature\":";
  AppendNumber(line, r.temperature);
  line += ",\"top_k\":" + std::to_string(r.top_k) + ",\"top_p\":";
  AppendNumber(line, r.top_p);
  line += ",\"min_p\":";
  AppendNumber(line, r.min_p);
  line += ",\"seed\":" + std::to_string(r.seed) + ",\"presence_penalty\":";
  AppendNumber(line, r.presence_penalty);
  line += ",\"frequency_penalty\":";
  AppendNumber(line, r.frequency_penalty);
  line += ",\"repetition_penalty\":";
  AppendNumber(line, r.repetition_penalty);
  return line + "}";
}

Event Convert(const crucible::BatchEvent& e) {
  Event out;
  out.request_id = e.request_id;
  out.slot_generation = e.slot_generation;
  out.prompt_tokens = e.prompt_tokens;
  out.completion_tokens = e.completion_tokens;
  out.cached_tokens = e.cached_tokens;
  out.slot_context = e.slot_context;
  if (e.error) {
    out.kind = CRUCIBLE_EVENT_ERROR;
    out.message = *e.error;
  } else if (e.token) {
    out.kind = CRUCIBLE_EVENT_TOKEN;
    out.token = *e.token;
  } else if (e.done) {
    out.kind = CRUCIBLE_EVENT_DONE;
    out.stopped = e.stopped;
    out.prefill_seconds = e.prefill_seconds;
    out.decode_seconds = e.decode_seconds;
    if (e.draft) {
      out.has_draft = true;
      out.draft_proposed = e.draft->proposed;
      out.draft_accepted = e.draft->accepted;
      out.draft_steps = e.draft->steps;
    }
  } else {
    out.kind = CRUCIBLE_EVENT_OPENED;
  }
  return out;
}

class RealSession final : public SessionBackend {
 public:
  RealSession(Engine& engine, const SessionConfig& config, int mtp_window)
      : engine_(engine), mtp_window_(mtp_window) {
    int streams = config.slots;
    int context = engine.Context();
    uint64_t cache_budget = 0;
    if (config.fit) {
      // Memory stage 2, as BatchedServe: the layout that fits now; a lower --ctx rebuilds slot 0 first.
      crucible::FitLayout layout = engine.FitServeLayout(streams, cache_budget, 0, 0);
      if (layout.step != crucible::FitStep::kRequested) {
        bool measure_short = false;
        if (layout.context != context) {
          engine.FitContext(layout.context, crucible::MtpSlotRows(layout.context, mtp_window));
          const auto measured = engine.FitCacheAfterContext(layout.streams, cache_budget, layout.cache_budget, 0, 0);
          measure_short = !measured;
          if (measured) layout.cache_budget = *measured;
        }
        engine.SetServeFitNote(crucible::FitRefusalNote(layout, streams, context, cache_budget, measure_short));
        streams = layout.streams;
        context = layout.context;
      }
    }
    session_ = std::make_unique<crucible::BatchSession<Engine>>(engine, streams, 0, 0, 0);
    session_->SetAddonBucketOptions(crucible::BucketPlannerOptions{crucible::kMaxStreams, true});
    engine.EnsureServeMtpCaches(crucible::MtpCacheCaller::kBatchedServe);
    spec_ = std::make_unique<BatchSpecDecoder>(engine, std::vector<int>{});
    session_->SetSpecHooks(spec_->Hooks());
    const crucible::PackedRowsSetting pass_rows =
        crucible::PackedRowsOption(crucible::SwitchText("CRUCIBLE_PACKED_ROWS"));
    session_->SetPassRows(pass_rows.rows, pass_rows.wide_from);
    engine.WarmPlans(std::max(session_->PassRows(),
                              crucible::PackedPassRowCap(session_->PassRows(), session_->WideFrom(), streams)));
    HIP_OK(hipDeviceSynchronize());
    info_ = {streams, context, session_->PassRows()};
  }

  ~RealSession() override {
    // The hooks of session_ point into spec_: the session goes first.
    session_.reset();
    spec_.reset();
  }

  SessionInfo Info() const override { return info_; }
  bool Poisoned() const override { return session_->Poisoned(); }

  Events Open(uint64_t id, const OpenRequest& request) override {
    crucible::DecodePolicy explicit_spec;
    explicit_spec.spec = -1;
    crucible::ServeRequest parsed;
    try {
      parsed = crucible::ParseServeRequest(RequestLine(request, mtp_window_), engine_.Context(), explicit_spec);
    } catch (const Failure&) {
      throw;
    } catch (const std::exception& error) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, error.what());
    }
    std::vector<crucible::BatchEvent> events;
    try {
      events = session_->Open(id, parsed, true);
    } catch (const crucible::RecoverableOpenError& error) {
      if (session_->Poisoned()) throw;
      throw Failure(CRUCIBLE_E_REFUSED, error.what());
    }
    return Convert(events);
  }

  Events Prefill(uint64_t id, const std::vector<uint64_t>& decoders, int every, const PartCallback& part) override {
    if (decoders.empty()) return Convert(session_->Prefill(id));
    return Convert(session_->Prefill(id, decoders, every, [&](std::vector<crucible::BatchEvent> events) {
      part(Convert(events));
    }));
  }
  Events PrefillBatch(const std::vector<uint64_t>& ids) override { return Convert(session_->PrefillBatch(ids)); }

  Events Step(const std::vector<uint64_t>& ids) override { return Convert(session_->Step(ids)); }
  Events VerifyStep(const std::vector<uint64_t>& ids) override { return Convert(session_->VerifyStep(ids)); }
  Events SpecStep(uint64_t id) override { return Convert(session_->SpecStep(id)); }
  void Settle() override { session_->SettlePrompt(); }
  void Close(uint64_t id) override { session_->Close(id); }

 private:
  static Events Convert(const std::vector<crucible::BatchEvent>& events) {
    Events out;
    out.reserve(events.size());
    for (const auto& event : events) out.push_back(ffi::Convert(event));
    return out;
  }

  Engine& engine_;
  const int mtp_window_;
  std::unique_ptr<BatchSpecDecoder> spec_;
  std::unique_ptr<crucible::BatchSession<Engine>> session_;
  SessionInfo info_;
};

class RealEngine final : public EngineBackend {
 public:
  explicit RealEngine(const LoadConfig& config)
      : mtp_window_(config.mtp_window < 0 ? crucible::kDefaultMtpPrefix : config.mtp_window) {
    engine_ = std::make_unique<Engine>(config.checkpoint, config.context, config.prefill_rows,
                                       crucible::MtpSlotRows(config.context, mtp_window_));
  }

  EngineInfo Info() const override {
    EngineInfo info;
    info.vocab = kVocab;
    info.context = engine_->Context();
    info.prefill_rows = engine_->PrefillRows();
    info.eos = kEos;
    info.layers = kLayers;
    info.hidden = kHidden;
    return info;
  }

  std::unique_ptr<SessionBackend> CreateSession(const SessionConfig& config) override {
    // The serve slots are configured once per engine (ConfigureServeStreams, FitServeLayout).
    if (session_made_) throw Failure(CRUCIBLE_E_BUSY, "ABI version 1 allows one session per engine load");
    session_made_ = true;
    return std::make_unique<RealSession>(*engine_, config, mtp_window_);
  }

  void CopyLogits(int first_row, int rows, float* dst) override {
    const std::vector<float> host = engine_->CopyLogits(rows, first_row);
    if (host.size() != size_t(rows) * size_t(kVocab)) throw std::runtime_error("logit copy returned the wrong size");
    std::memcpy(dst, host.data(), host.size() * sizeof(float));
  }

  int LogitRows() const override { return kPackedRows; }

 private:
  const int mtp_window_;
  std::unique_ptr<Engine> engine_;
  bool session_made_ = false;
};

// One engine per process: Lookahead::Init and its destructor write per-TU device globals (engine.hip), so a second
// engine would overwrite the first engine's pointers, and a free of either would clear them for both.
std::atomic<bool> engine_loaded{false};

// The claim of the process's one engine. Freed with the engine, or at once when the load fails.
struct EngineClaim {
  EngineClaim() {
    if (engine_loaded.exchange(true))
      throw Failure(CRUCIBLE_E_BUSY, "this process already has a loaded engine; free it before the next load");
  }
  ~EngineClaim() { engine_loaded.store(false); }
  EngineClaim(const EngineClaim&) = delete;
  EngineClaim& operator=(const EngineClaim&) = delete;
};

class ClaimedEngine final : public EngineBackend {
 public:
  ClaimedEngine(std::unique_ptr<EngineClaim> claim, const LoadConfig& config)
      : claim_(std::move(claim)), engine_(config) {}
  EngineInfo Info() const override { return engine_.Info(); }
  std::unique_ptr<SessionBackend> CreateSession(const SessionConfig& c) override { return engine_.CreateSession(c); }
  void CopyLogits(int first_row, int rows, float* dst) override { engine_.CopyLogits(first_row, rows, dst); }
  int LogitRows() const override { return engine_.LogitRows(); }

 private:
  std::unique_ptr<EngineClaim> claim_;  // declared first: released after engine_ is destroyed
  RealEngine engine_;
};

// The serve line (backend.h ServeBackend): the CLI's BatchedServeLoop (engine/serve/batched_serve.h) with its lines
// going to the host's sink. Each part runs in crucible::BatchedServeGuard, so stderr and the exit status are those of
// "crucible serve CKPT --streams N ...".
class RealServe final : public ServeBackend {
 public:
  RealServe(std::unique_ptr<EngineClaim> claim, LineSink sink) : claim_(std::move(claim)), out_(std::move(sink)) {}

  // The CLI's start (engine/cli/gen_cli.h CrucibleCliMain, then TryBatchedServeCommand) up to the ready event.
  void Start(const ServeConfig& config) {
    if (const int status = EngineStartDefaults())
      throw ServeEnded(CRUCIBLE_E_ENGINE, status, "cannot set the HIP host allocation policy");
    std::string numerics;
    if (const int status = EngineStartNumerics(&numerics)) throw ServeEnded(CRUCIBLE_E_CONFIG, status, numerics);
    const std::vector<std::string_view> args(config.args.begin(), config.args.end());
    std::exception_ptr caught;
    const int status = crucible::BatchedServeGuard(
        out_, [&] { return BatchedServeLoop::Start(config.checkpoint, args, out_, false, loop_); }, &caught);
    if (status) Ended(status, caught);
  }

  std::optional<int> Command(std::string_view line) override {
    // As ServeLineReader: an oversized line keeps its first LineLimit() bytes, and the loop refuses it.
    const size_t limit = loop_->LineLimit();
    const bool oversized = line.size() > limit;
    const std::string text(line.substr(0, limit));
    std::exception_ptr caught;
    const int status = crucible::BatchedServeGuard(out_, [&] { return loop_->Handle(text, oversized) ? 0 : 1; }, &caught);
    if (caught) Ended(status, caught);
    if (status) return status;
    return std::nullopt;
  }

  int Finish() override {
    std::exception_ptr caught;
    const int status = crucible::BatchedServeGuard(out_, [&] {
      loop_->Finish();
      return 0;
    }, &caught);
    if (caught) Ended(status, caught);
    return status;
  }

  ~RealServe() override { loop_.reset(); }  // before claim_: the engine goes before the process claim

 private:
  // The host's sink. The CLI's flush points have no meaning here: each line reaches the host at once.
  struct Output final : crucible::BatchServeOutput {
    explicit Output(LineSink s) : sink(std::move(s)) {}
    void Line(std::string_view line) override { sink(line); }
    void Flush() override {}
    LineSink sink;
  };

  // A part ended with the CLI's exit status. caught: the exception that the guard mapped (none: a start check
  // returned the status, with its text on stderr).
  [[noreturn]] static void Ended(int exit_status, std::exception_ptr caught) {
    if (!caught)
      throw ServeEnded(CRUCIBLE_E_CONFIG, exit_status,
                       "the serve start failed with exit status " + std::to_string(exit_status) + " (see stderr)");
    try {
      std::rethrow_exception(caught);
    } catch (const crucible::AdmissionRefused& error) {
      throw ServeEnded(CRUCIBLE_E_REFUSED, exit_status, error.what());
    } catch (const std::invalid_argument& error) {
      throw ServeEnded(CRUCIBLE_E_INVALID_ARGUMENT, exit_status, error.what());
    } catch (const std::bad_alloc&) {
      throw ServeEnded(CRUCIBLE_E_OUT_OF_MEMORY, exit_status, "out of memory");
    } catch (const std::exception& error) {
      throw ServeEnded(CRUCIBLE_E_ENGINE, exit_status, error.what());
    }
  }

  std::unique_ptr<EngineClaim> claim_;  // declared first: released after the loop and its engine
  Output out_;
  std::unique_ptr<BatchedServeLoop> loop_;
};

}  // namespace

std::unique_ptr<ServeBackend> StartServeBackend(const ServeConfig& config, LineSink sink) {
  // One engine per process, as crucible_engine_load (the serve loop builds its own Engine).
  auto serve = std::make_unique<RealServe>(std::make_unique<EngineClaim>(), std::move(sink));
  serve->Start(config);
  return serve;
}

std::unique_ptr<EngineBackend> LoadEngineBackend(const LoadConfig& config) {
  // The CLI's start checks (engine/cli/gen_cli.h CrucibleCliMain), before the first HIP call of the engine.
  auto claim = std::make_unique<EngineClaim>();
  if (!SetRuntimeMemoryDefaults()) throw Failure(CRUCIBLE_E_ENGINE, "cannot set the HIP host allocation policy");
  crucible::ValidateNumericsSwitchesOrFatal();
  return std::make_unique<ClaimedEngine>(std::move(claim), config);
}

}  // namespace crucible::ffi
