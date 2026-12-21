// The batched serve CLI code before the serve-line refactor, kept as a reference for tests/batch_serve_loop_test.cpp.
// Each block between BEGIN and END is a verbatim copy of engine/serve/batched_serve.h at commit 01a85b9 (the last
// change of that file before the refactor); the lines are named in the BEGIN marker. Check a block with:
//   diff <(git show 01a85b9:engine/serve/batched_serve.h | sed -n A,Bp) <(sed -n X,Yp tests/batch_serve_loop_old.h)
// Only the wrappers around the blocks are new: they give the blocks the names that the old function had in scope.
#pragma once
#include "../engine/serve/batch_session.h"
#include "../engine/serve/batched_serve_protocol.h"
#include "../engine/serve/serve_line.h"
#include "../engine/runtime/batch_admission.h"
#include "../engine/runtime/generation.h"
#include "../engine/switches.h"
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <optional>
#include <string>
#include <vector>

namespace old_serve {
using namespace crucible;  // the old code sat in engine.hip after "using namespace crucible"

// BEGIN 26-65
inline void PrintBatchEvent(const crucible::BatchEvent& event) {
  const auto id = static_cast<unsigned long long>(event.request_id);
  const auto generation = static_cast<unsigned long long>(event.slot_generation);
  if (event.error) {
    // Only this request ends; the session continues (an image file failed its check after the open).
    std::printf("{\"event\":\"error\",\"request_id\":%llu,\"slot_generation\":%llu,\"error\":%s,\"recoverable\":true}\n",
                id, generation, JsonQuote(*event.error).c_str());
  } else if (event.token) {
    std::string scores;  // only a scoring request adds this field, so other token lines stay byte-identical
    for (size_t i = 0; i < event.logprobs.size(); ++i) {
      char value[32];
      std::snprintf(value, sizeof value, "%.9g", double(event.logprobs[i].logprob));
      scores += (i ? "," : ",\"logprobs\":[") + ("[" + std::to_string(event.logprobs[i].id) + "," + value + "]");
    }
    if (!scores.empty()) scores += "]";
    std::printf("{\"event\":\"token\",\"request_id\":%llu,\"slot_generation\":%llu,\"id\":%d%s%s}\n",
                id, generation, *event.token, crucible::BatchStepDraftFields(event).c_str(), scores.c_str());
  } else if (event.done) {
    std::printf("{\"event\":\"done\",\"request_id\":%llu,\"slot_generation\":%llu,"
                "\"prompt_tokens\":%zu,\"completion_tokens\":%zu,\"finish_reason\":\"%s\","
                "\"prefill_seconds\":%.9f,\"decode_seconds\":%.9f,\"cache_hit\":%s,\"cached_tokens\":%zu,"
                "\"prefill_tokens\":%zu,\"cache_bytes\":%zu,\"restore_seconds\":%.9f,\"capture_seconds\":%.9f,"
                "\"slot_context\":%d%s%s%s%s%s}\n",
                id, generation, event.prompt_tokens, event.completion_tokens, event.stopped ? "stop" : "length",
                event.prefill_seconds, event.decode_seconds, event.cached_tokens ? "true" : "false",
                event.cached_tokens, event.prompt_tokens - event.cached_tokens, event.cache_bytes,
                event.restore_seconds, event.capture_seconds, event.slot_context,
                !event.cached_tokens ? "" : event.cache_tail ? ",\"cache_class\":\"replay\",\"session_replay\":true"
                : event.cache_shared ? ",\"cache_class\":\"shared\"" : ",\"cache_class\":\"session\"",
                event.cached_tokens && event.cache_tail ? (",\"replay_rows\":" + std::to_string(event.tail_replay)).c_str() : "",
                crucible::BatchCacheFields(event).c_str(),
                (crucible::BatchDraftFields(event) + crucible::BatchConstraintFields(event)).c_str(),
                crucible::BatchRopeFields(event).c_str());
  } else {
    // Only image requests add the slice count, so text opened lines stay byte-identical.
    std::printf("{\"event\":\"opened\",\"request_id\":%llu,\"slot_generation\":%llu,\"slot_context\":%d,"
                "\"cached_tokens\":%zu%s}\n", id, generation, event.slot_context, event.cached_tokens,
                event.vision_slices ? (",\"vision_slices\":" + std::to_string(*event.vision_slices)).c_str() : "");
  }
}
// END

// The ready event. The parameters carry the names of the old function's locals.
template <class Engine>
void Ready(Engine& engine, int context, int streams, const std::string& contexts, bool disk, const std::string& fit_json) {
// BEGIN 2126-2136
  crucible::ServeLineReader reader(0, crucible::ServeLineBytes(context));
  const std::string loop_ready = engine.LoopRequests()
      ? (",\"loop_request\":1,\"loop_max_passes\":" + std::to_string(engine.LoopMaxPasses())) : "";
  std::printf("{\"event\":\"ready\",\"context\":%d,\"streams\":%d,\"prefill_rows\":%d,\"slot_contexts\":[%s],"
              "\"protocol\":\"batch-v1\",\"cache_tail\":true,\"line_bytes\":%zu,\"ping\":true,%s%s%s%s%s%s%s}\n", context, streams,
              engine.PrefillRows(), contexts.c_str(), reader.Limit(), crucible::ReadyModelJson().c_str(),
              disk ? ",\"state_disk\":true,\"stage_job\":true" : "", engine.AblateRequests() ? ",\"ablate_request\":1" : "",
              loop_ready.c_str(), crucible::BatchReadyConstraintField().c_str(),
              crucible::BatchReadyOutputSamplingField().c_str(),
              fit_json.empty() ? "" : (",\"fit\":" + fit_json).c_str());
  std::fflush(stdout);
// END
}

// The command loop. Returns the exit status of the old function at the end of input or after a poisoned command
// (without a conversation cache, so the end-of-input flush is not part of it).
template <class Engine>
int ServeLines(Engine& engine, crucible::BatchSession<Engine>& session, int context, crucible::ServeLineReader& reader) {
// BEGIN 2137-2217
  std::string line;
  bool oversized;
  const int profile_every = crucible::SwitchText("CRUCIBLE_SERVE_PROFILE") ? std::atoi(crucible::SwitchText("CRUCIBLE_SERVE_PROFILE")) : 0;
  int profiled = 0;
  while (reader.Next(line, oversized)) {
    std::string op;
    std::optional<size_t> cursor;
    size_t restored = 0;  // rows that a prefill command copied from another slot (BatchSession::PrefillRestored)
    const double command_start = crucible::GenerationNow();
    try {
      if (oversized) throw std::runtime_error("request exceeds the serve JSON-line limit");
      const auto command = crucible::ParseBatchCommand(line, context);
      op = command.op;
      std::vector<crucible::BatchEvent> events;
      // W1: a bad tenant field refuses only this open (recoverable, the fixed message). A stage reads nothing.
      if (command.refusal && op == "open") throw crucible::RecoverableOpenError(*command.refusal);
      if (command.refusal && op == "stage") std::printf("{\"event\":\"staged\",\"state\":\"none\",\"tokens\":0}\n");
      else if (op == "open") events = session.Open(command.request_id, *command.request, true);
      else if (op == "prefill" && !command.request_ids.empty()) {
        // Each verify pass inside the chunk publishes at once, then marks its end, so tokens reach clients during
        // the chunk. The command's own events follow the last part.
        events = session.Prefill(command.request_id, command.request_ids, command.every,
                                 [](std::vector<crucible::BatchEvent> part) {
                                   for (const auto& event : part) PrintBatchEvent(event);
                                   std::printf("{\"event\":\"batch_part\",\"op\":\"verify_step\"}\n");
                                   std::fflush(stdout);
                                 });
        cursor = session.PrefillCursor();
        restored = session.PrefillRestored();
      }
      else if (op == "prefill") {
        events = session.Prefill(command.request_id);
        cursor = session.PrefillCursor();
        restored = session.PrefillRestored();
      }
      else if (op == "step") events = session.Step(command.request_ids);
      else if (op == "spec_step") events = session.SpecStep(command.request_id);
      else if (op == "verify_step") {
        events = session.VerifyStep(command.request_ids);
        // CRUCIBLE_SERVE_PROFILE=N: per-stage GPU time of packed passes, reported every N passes (marks add time).
        if (profile_every > 0 && ++profiled == 1) engine.EnableProfile(true);
        if (profile_every > 0 && profiled > profile_every) {
          std::fprintf(stderr, "serve profile: %d verify_step commands, %zu requests in the last\n", profile_every,
                       command.request_ids.size());
          engine.Report(profile_every);
          engine.EnableProfile(true);
          profiled = 1;
        }
      }
      else if (op == "stage") {
        // Counts only: the read state and the length of the disk state.
        const auto staged = session.Stage(*command.request, command.position, command.read, command.job);
        std::printf("{\"event\":\"staged\",\"state\":\"%s\",\"tokens\":%zu,\"reason\":%s,\"tag\":%llu,\"best\":%zu,"
                    "\"wait\":%s}\n", staged.state.c_str(), staged.tokens,
                    JsonQuote(staged.reason.empty() ? "-" : staged.reason).c_str(), static_cast<unsigned long long>(staged.tag),
                    staged.best_tokens, JsonQuote(staged.wait_cause).c_str());
      }
      else if (op == "ping") {}  // the watchdog's liveness check: no state change, the batch_end below is the reply
      else session.Close(command.request_id);
      for (const auto& event : events) PrintBatchEvent(event);
    } catch (const std::exception& error) {
      std::printf("{\"event\":\"error\",\"error\":%s,\"recoverable\":%s}\n", JsonQuote(error.what()).c_str(),
                  crucible::IsRecoverableBatchError(error, op, session.Poisoned()) ? "true" : "false");
    }
    // engine_s: from the parsed line to this event, so the server can tell its own overhead from engine time.
    // restored: the server counts those rows as progress with no prefill time (server/batch_backend.py _copied_rows).
    std::printf("{\"event\":\"batch_end\",\"op\":%s%s%s,\"engine_s\":%.6f}\n", JsonQuote(op).c_str(),
                cursor ? (",\"cursor\":" + std::to_string(*cursor)).c_str() : "",
                restored ? (",\"restored\":" + std::to_string(restored)).c_str() : "", crucible::GenerationNow() - command_start);
    std::fflush(stdout);
    // A first token is out: its prompt end (MTP warm-up, End checkpoint) runs while the server reads it.
    // A failure poisons the session, and the engine stops below, as after a failed command. Its error event comes
    // after the boundary, so the server reads it with the next command and fails the requests (a fatal error).
    if (const auto failed = session.TrySettlePrompt()) {
      std::fprintf(stderr, "prompt end failed: %s\n", failed->c_str());
      std::printf("{\"event\":\"error\",\"error\":%s,\"recoverable\":false}\n", JsonQuote("prompt end failed: " + *failed).c_str());
      std::fflush(stdout);
    }
    // Sampler or allocation failures can follow a state write. No retry is safe.
    if (session.Poisoned()) return 1;
  }
// END
  return 0;
}

// The two catch blocks of the old TryBatchedServeCommand around a start.
inline int Guard(const std::function<int()>& body) {
  try {
    return body();
// BEGIN 2245-2254
  } catch (const crucible::AdmissionRefused& error) {
    std::fprintf(stderr, "%s\n", error.what());
    std::printf("{\"event\":\"admission_refused\",\"error\":%s}\n", JsonQuote(error.what()).c_str());
    std::fflush(stdout);
    return 4;
  } catch (const std::exception& error) {
    // A memory refusal is a block of lines (engine/runtime/batch_admission.h): keep the options on their own line.
    std::fprintf(stderr, "batched serve error: %s\n  options: serve CKPT --streams 1..8 [--ctx 1..262144] [--prefill 0..4096] [--conversation-cache-mib 0..131072] [--host-reserve-mib 1024..131072] [--admission-reserve-mib 1024..1048576] [--short-streams N --short-ctx T] [--cache-probation 0|1] [--cache-idle-minutes 0..10080] [--mtp-window 0..262144] [--draft-blocks FILE] [--state-dir DIR [--state-disk-gib 1..65536] [--state-disk-write-gib-per-day 0..65536|unlimited] [--state-disk-max-temp-c N] [--state-disk-write-delay-ms 0..60000] [--state-disk-ladder 0|1] [--state-disk-fork 0|1]]\n", error.what());
    return 2;
  }
// END
}

}  // namespace old_serve
