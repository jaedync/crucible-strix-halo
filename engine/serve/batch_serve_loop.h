// The batch-v1 command loop of batched serve (engine/serve/batched_serve.h), apart from the engine setup: one command
// line in, its event lines out. The lines go to a BatchServeOutput in place of stdout, so the same loop serves the CLI
// (crucible serve CKPT --streams N, StdoutServeOutput) and an in-process host (the serve-line functions of the C ABI,
// engine/ffi/crucible_c_api.h). Host code only and a template over the engine, so a CPU test runs it with a mock engine
// (tests/batch_serve_loop_test.cpp proves that the CLI bytes did not change).
#pragma once
#include "batch_session.h"
#include "batched_serve_protocol.h"
#include "serve_line.h"
#include "../runtime/batch_admission.h"
#include "../runtime/fatal.h"
#include "../runtime/generation.h"
#include "../switches.h"
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace crucible {

// Where the event lines of the loop go.
class BatchServeOutput {
 public:
  virtual ~BatchServeOutput() = default;
  // One event line without its newline.
  virtual void Line(std::string_view line) = 0;
  // A point where the CLI flushes stdout: the server reads every line before it.
  virtual void Flush() = 0;
};

// The CLI output: each line and its newline to stdout, and fflush at the flush points. The bytes are those of the
// printf calls that the loop had before (tests/batch_serve_loop_test.cpp).
class StdoutServeOutput final : public BatchServeOutput {
 public:
  void Line(std::string_view line) override {
    std::fwrite(line.data(), 1, line.size(), stdout);
    std::fputc('\n', stdout);
  }
  void Flush() override { std::fflush(stdout); }
};

// printf-style text. The loop keeps the format strings of its old printf calls, so the bytes cannot drift.
[[gnu::format(printf, 1, 2)]] inline std::string ServeText(const char* format, ...) {
  va_list args;
  va_start(args, format);
  va_list copy;
  va_copy(copy, args);
  const int n = std::vsnprintf(nullptr, 0, format, copy);
  va_end(copy);
  if (n < 0) {
    va_end(args);
    throw std::runtime_error("serve: an event line cannot be formatted");
  }
  std::string text(size_t(n), '\0');
  std::vsnprintf(text.data(), text.size() + 1, format, args);
  va_end(args);
  return text;
}

// The event line of one BatchEvent (opened, token, done, or the error of one request).
inline std::string BatchEventLine(const BatchEvent& event) {
  const auto id = static_cast<unsigned long long>(event.request_id);
  const auto generation = static_cast<unsigned long long>(event.slot_generation);
  if (event.error) {
    // Only this request ends; the session continues (an image file failed its check after the open).
    return ServeText("{\"event\":\"error\",\"request_id\":%llu,\"slot_generation\":%llu,\"error\":%s,\"recoverable\":true}",
                     id, generation, JsonQuote(*event.error).c_str());
  } else if (event.paused) {
    const std::string& reason = event.pause_reason.empty() ? std::string("kv_pool_lifo") : event.pause_reason;
    return ServeText("{\"event\":\"paused\",\"request_id\":%llu,\"slot_generation\":%llu,\"reason\":%s}",
                     id, generation, JsonQuote(reason).c_str());
  } else if (event.held) {
    return ServeText("{\"event\":\"held\",\"request_id\":%llu,\"slot_generation\":%llu}", id, generation);
  } else if (event.token) {
    std::string scores;  // only a scoring request adds this field, so other token lines stay byte-identical
    for (size_t i = 0; i < event.logprobs.size(); ++i) {
      char value[32];
      std::snprintf(value, sizeof value, "%.9g", double(event.logprobs[i].logprob));
      scores += (i ? "," : ",\"logprobs\":[") + ("[" + std::to_string(event.logprobs[i].id) + "," + value + "]");
    }
    if (!scores.empty()) scores += "]";
    if (event.tok_conf) scores += ServeText(",\"tok_conf\":%.17g", *event.tok_conf);
    return ServeText("{\"event\":\"token\",\"request_id\":%llu,\"slot_generation\":%llu,\"id\":%d%s%s}",
                     id, generation, *event.token, BatchStepDraftFields(event).c_str(), scores.c_str());
  } else if (event.done) {
    return ServeText("{\"event\":\"done\",\"request_id\":%llu,\"slot_generation\":%llu,"
                     "\"prompt_tokens\":%zu,\"completion_tokens\":%zu,\"finish_reason\":\"%s\","
                     "\"prefill_seconds\":%.9f,\"decode_seconds\":%.9f,\"cache_hit\":%s,\"cached_tokens\":%zu,"
                     "\"prefill_tokens\":%zu,\"cache_bytes\":%zu,\"restore_seconds\":%.9f,\"capture_seconds\":%.9f,"
                     "\"slot_context\":%d%s%s%s%s%s%s}",
                     id, generation, event.prompt_tokens, event.completion_tokens, event.stopped ? "stop" : "length",
                     event.prefill_seconds, event.decode_seconds, event.cached_tokens ? "true" : "false",
                     event.cached_tokens, event.prompt_tokens - event.cached_tokens, event.cache_bytes,
                     event.restore_seconds, event.capture_seconds, event.slot_context,
                     event.pool_limit ? ",\"pool_limit\":true" : "",
                     !event.cached_tokens ? "" : event.cache_tail ? ",\"cache_class\":\"replay\",\"session_replay\":true"
                     : event.cache_shared ? ",\"cache_class\":\"shared\"" : ",\"cache_class\":\"session\"",
                     event.cached_tokens && event.cache_tail ? (",\"replay_rows\":" + std::to_string(event.tail_replay)).c_str() : "",
                     BatchCacheFields(event).c_str(),
                     (BatchDraftFields(event) + BatchConstraintFields(event)).c_str(),
                     BatchRopeFields(event).c_str());
  } else {
    // Only image requests add the slice count, so text opened lines stay byte-identical.
    return ServeText("{\"event\":\"opened\",\"request_id\":%llu,\"slot_generation\":%llu,\"slot_context\":%d,"
                     "\"cached_tokens\":%zu%s%s}", id, generation, event.slot_context, event.cached_tokens,
                     event.forked ? ",\"forked\":true" : "",
                     event.vision_slices ? (",\"vision_slices\":" + std::to_string(*event.vision_slices)).c_str() : "");
  }
}

// The fields of the ready event that the engine setup measures. The other fields are fixed.
struct BatchReadyFields {
  int context = 0, streams = 0, prefill_rows = 0;
  std::string slot_contexts;  // comma-separated
  size_t line_bytes = 0;
  std::string model;          // ReadyModelJson()
  bool state_disk = false, ablate_request = false, prefill_batch = false, kv_pool = false;
  bool append = false;  // a request may pause (pause_at), and its slot takes the append op
  bool fork_route_jitter = false, confidence = false;
  bool fork = false;    // an open may name a donor (fork_from) whose prompt state it shares
  int prefill_batch_rows = 0;
  std::string loop;           // the loop request fields, or empty
  std::string constraint;     // BatchReadyConstraintField()
  std::string output_sampling;  // BatchReadyOutputSamplingField()
  std::string fit;            // BatchFitJson, or empty when the layout fits as requested
  std::string lora_sha256;    // canonical 64-hex SHA-256 of loaded --lora adapter (empty when off)
  int lora_rank = 0;
  int lora_registered_modules = 0;
  int lora_active_modules = 0;
};

inline std::string BatchReadyLine(const BatchReadyFields& f) {
  const std::string prefill_batch_fields = f.prefill_batch
      ? (f.prefill_batch_rows > 0
             ? (",\"prefill_batch\":true,\"prefill_batch_rows\":" + std::to_string(f.prefill_batch_rows))
             : std::string(",\"prefill_batch\":true"))
      : std::string();
  const std::string lora_fields = f.lora_sha256.empty()
      ? std::string()
      : ServeText(",\"lora_sha256\":%s,\"lora_rank\":%d,\"lora_registered_modules\":%d,\"lora_active_modules\":%d",
                  JsonQuote(f.lora_sha256).c_str(), f.lora_rank, f.lora_registered_modules, f.lora_active_modules);
  return ServeText("{\"event\":\"ready\",\"context\":%d,\"streams\":%d,\"prefill_rows\":%d,\"slot_contexts\":[%s],"
                   "\"protocol\":\"batch-v1\",\"prefill_interleave\":true,\"cache_tail\":true,\"line_bytes\":%zu,\"ping\":true,%s%s%s%s%s%s%s%s%s%s%s%s}", f.context, f.streams,
                   f.prefill_rows, f.slot_contexts.c_str(), f.line_bytes, f.append ? "\"append\":true," : "",
                   f.fork ? "\"fork\":true," : "", f.model.c_str(),
                   f.state_disk ? ",\"state_disk\":true,\"stage_job\":true" : "", f.ablate_request ? ",\"ablate_request\":1" : "",
                   prefill_batch_fields.c_str(),
                   f.kv_pool ? ",\"kv_pool\":true,\"kv_pool_release\":true,\"cache_breakpoints\":true" : "",
                   f.loop.c_str(), f.constraint.c_str(),
                   (f.output_sampling + (f.fork && f.fork_route_jitter ? R"(,"fork_route_jitter":true)" : "") +
                    (f.confidence ? R"(,"confidence":1)" : "")).c_str(),
                   lora_fields.c_str(),
                   f.fit.empty() ? "" : (",\"fit\":" + f.fit).c_str());
}

// The usage text of a batched serve start error.
inline constexpr const char* kBatchedServeOptions =
    "serve CKPT --streams 1..8 [--ctx 1..262144] [--prefill 0..4096] [--conversation-cache-mib 0..131072] [--host-reserve-mib 1024..131072] [--admission-reserve-mib 1024..1048576] [--short-streams N --short-ctx T] [--cache-probation 0|1] [--cache-idle-minutes 0..10080] [--mtp-window 0..262144] [--draft-blocks FILE] [--state-dir DIR [--state-disk-gib 1..65536] [--state-disk-write-gib-per-day 0..65536|unlimited] [--state-disk-max-temp-c N] [--state-disk-write-delay-ms 0..60000] [--state-disk-ladder 0|1] [--state-disk-fork 0|1]]";

// Runs body() (it returns the exit status) and maps an exception that leaves it as the CLI does: an admission refusal
// prints its event and exits 4, any other std::exception prints the error and the options and exits 2.
// A FatalError passes: it exists only inside a C ABI call (runtime/fatal.h), and the C layer maps it.
// caught (when not NULL) gets the exception that the guard mapped, so the C ABI can choose its status.
template <class Body>
int BatchedServeGuard(BatchServeOutput& out, Body&& body, std::exception_ptr* caught = nullptr) {
  try {
    return body();
  } catch (const FatalError&) {
    throw;
  } catch (const AdmissionRefused& error) {
    if (caught) *caught = std::current_exception();
    std::fprintf(stderr, "%s\n", error.what());
    out.Line(ServeText("{\"event\":\"admission_refused\",\"error\":%s}", JsonQuote(error.what()).c_str()));
    out.Flush();
    return 4;
  } catch (const std::exception& error) {
    if (caught) *caught = std::current_exception();
    // A memory refusal is a block of lines (engine/runtime/batch_admission.h): keep the options on their own line.
    std::fprintf(stderr, "batched serve error: %s\n  options: %s\n", error.what(), kBatchedServeOptions);
    return 2;
  }
}

// The command part of the loop over a set-up session. Engine needs EnableProfile and Report (CRUCIBLE_SERVE_PROFILE).
template <class Engine>
class BatchCommandLoop {
 public:
  BatchCommandLoop(Engine& engine, BatchSession<Engine>& session, int context, BatchServeOutput& out,
                   int mtp_window = kDefaultMtpPrefix)
      : engine_(engine), session_(session), context_(context), out_(out), mtp_window_(mtp_window),
        profile_every_(SwitchText("CRUCIBLE_SERVE_PROFILE") ? std::atoi(SwitchText("CRUCIBLE_SERVE_PROFILE")) : 0) {}

  // One command line; oversized: the line passed the serve line limit (ServeLineReader). Writes the command's event
  // lines and its batch_end. Returns false when the session is poisoned: the engine must stop (the CLI exits 1).
  bool Handle(const std::string& line, bool oversized) {
    std::string op;
    std::optional<size_t> cursor;
    size_t restored = 0;  // rows that a prefill command copied from another slot (BatchSession::PrefillRestored)
    const double command_start = GenerationNow();
    try {
      if (oversized) throw std::runtime_error("request exceeds the serve JSON-line limit");
      const auto command = ParseBatchCommand(line, context_, mtp_window_);
      op = command.op;
      std::vector<BatchEvent> events;
      // W1: a bad tenant field refuses only this open (recoverable, the fixed message). A stage reads nothing.
      if (command.refusal && (op == "open" || op == "append")) throw RecoverableOpenError(*command.refusal);
      if (command.refusal && op == "stage") out_.Line("{\"event\":\"staged\",\"state\":\"none\",\"tokens\":0}");
      else if (op == "open") events = session_.Open(command.request_id, *command.request, true, command.fork);
      else if (op == "append") {
        if (command.request) events = session_.Append(command.request_id, *command.request);
        else session_.ReleaseHold(command.request_id);
      }
      else if (op == "prefill" && !command.request_ids.empty()) {
        // Each verify pass inside the chunk publishes at once, then marks its end, so tokens reach clients during
        // the chunk. The command's own events follow the last part.
        events = session_.Prefill(command.request_id, command.request_ids, command.every,
                                  [this](std::vector<BatchEvent> part) {
                                    for (const auto& event : part) out_.Line(BatchEventLine(event));
                                    out_.Line("{\"event\":\"batch_part\",\"op\":\"verify_step\"}");
                                    out_.Flush();
                                  });
        cursor = session_.PrefillCursor();
        restored = session_.PrefillRestored();
      }
      else if (op == "prefill") {
        events = session_.Prefill(command.request_id);
        cursor = session_.PrefillCursor();
        restored = session_.PrefillRestored();
      }
      else if (op == "prefill_batch") {
        events = session_.PrefillBatch(command.request_ids);
      }
      else if (op == "step") events = session_.Step(command.request_ids);
      else if (op == "spec_step") events = session_.SpecStep(command.request_id);
      else if (op == "verify_step") {
        events = session_.VerifyStep(command.request_ids);
        // CRUCIBLE_SERVE_PROFILE=N: per-stage GPU time of packed passes, reported every N passes (marks add time).
        if (profile_every_ > 0 && ++profiled_ == 1) engine_.EnableProfile(true);
        if (profile_every_ > 0 && profiled_ > profile_every_) {
          std::fprintf(stderr, "serve profile: %d verify_step commands, %zu requests in the last\n", profile_every_,
                       command.request_ids.size());
          engine_.Report(profile_every_);
          engine_.EnableProfile(true);
          profiled_ = 1;
        }
      }
      else if (op == "stage") {
        // Counts only: the read state and the length of the disk state.
        const auto staged = session_.Stage(*command.request, command.position, command.read, command.job);
        out_.Line(ServeText("{\"event\":\"staged\",\"state\":\"%s\",\"tokens\":%zu,\"reason\":%s,\"tag\":%llu,\"best\":%zu,"
                            "\"wait\":%s}", staged.state.c_str(), staged.tokens,
                            JsonQuote(staged.reason.empty() ? "-" : staged.reason).c_str(),
                            static_cast<unsigned long long>(staged.tag), staged.best_tokens,
                            JsonQuote(staged.wait_cause).c_str()));
      }
      else if (op == "pd_reserve") {
        const bool accepted = session_.PdReserve(command.ticket, command.rows, command.mtp);
        try {
          out_.Line(accepted ? R"({"event":"pd_capacity","accepted":true})"
                             : R"({"event":"pd_capacity","accepted":false})");
        } catch (...) {
          if (accepted) session_.PdCancel(command.ticket);
          throw;
        }
      }
      else if (op == "pd_cancel") session_.PdCancel(command.ticket);
      else if (op == "ping") {
        session_.TickMaintenance();
      }  // the watchdog's liveness check: batch_end below is the reply
      else if (op == "kv_pool_status") {
        // A client that polls the status resets the server's idle timer, so an idle server sends no ping. The status
        // then does the maintenance of the ping. With open requests, their own commands do it (#168).
        if (session_.Active() == 0) session_.TickMaintenance();
        const std::string status_json = session_.KvPoolStatusJson();
        out_.Line("{\"event\":\"kv_pool\",\"data\":" + status_json + "}");
      }
      else if (op == "kv_pool_release") {
        out_.Line("{\"event\":\"kv_pool_release\",\"data\":" + session_.KvPoolReleaseJson(command.target_segments) + "}");
      }
      else session_.Close(command.request_id);
      for (const auto& event : events) out_.Line(BatchEventLine(event));
      // Decode commands run once per token on the GPU submission thread. Maintenance probes /proc and
      // can contract KV segments, so it runs after the other commands and on the idle ping (#168).
      const bool decode_op = op == "step" || op == "spec_step" || op == "verify_step";
      if (!decode_op && op != "ping" && op != "kv_pool_status" && op != "kv_pool_release") session_.TickMaintenance();
    } catch (const FatalError&) {
      // Only inside a C ABI call (runtime/fatal.h): the CLI would have exited here with no more lines. The C layer
      // maps it and ends the loop.
      throw;
    } catch (const std::exception& error) {
      out_.Line(ServeText("{\"event\":\"error\",\"error\":%s,\"recoverable\":%s}", JsonQuote(error.what()).c_str(),
                          IsRecoverableBatchError(error, op, session_.Poisoned()) ? "true" : "false"));
    }
    // engine_s: from the parsed line to this event, so the server can tell its own overhead from engine time.
    // restored: the server counts those rows as progress with no prefill time (server/batch_backend.py _copied_rows).
    out_.Line(ServeText("{\"event\":\"batch_end\",\"op\":%s%s%s,\"engine_s\":%.6f}", JsonQuote(op).c_str(),
                        cursor ? (",\"cursor\":" + std::to_string(*cursor)).c_str() : "",
                        restored ? (",\"restored\":" + std::to_string(restored)).c_str() : "",
                        GenerationNow() - command_start));
    out_.Flush();
    // A first token is out: its prompt end (MTP warm-up, End checkpoint) runs while the server reads it.
    // A failure poisons the session, and the engine stops below, as after a failed command. Its error event comes
    // after the boundary, so the server reads it with the next command and fails the requests (a fatal error).
    if (const auto failed = session_.TrySettlePrompt()) {
      std::fprintf(stderr, "prompt end failed: %s\n", failed->c_str());
      out_.Line(ServeText("{\"event\":\"error\",\"error\":%s,\"recoverable\":false}",
                          JsonQuote("prompt end failed: " + *failed).c_str()));
      out_.Flush();
    }
    // Sampler or allocation failures can follow a state write. No retry is safe.
    return !session_.Poisoned();
  }

 private:
  Engine& engine_;
  BatchSession<Engine>& session_;
  const int context_;
  BatchServeOutput& out_;
  const int mtp_window_;
  const int profile_every_;
  int profiled_ = 0;
};

// The CLI's input side: one command per line of reader until the end of input. Returns false when a command poisoned
// the session (the CLI exits 1 and does not flush its states to disk).
template <class Loop>
bool RunServeLines(ServeLineReader& reader, Loop& loop) {
  std::string line;
  bool oversized;
  while (reader.Next(line, oversized))
    if (!loop.Handle(line, oversized)) return false;
  return true;
}

}  // namespace crucible
