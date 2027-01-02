// The C++ side of the engine C ABI (crucible_c_api.h). crucible_c_api.cc owns handles, argument checks, the owner
// thread, reentrancy and error codes; a backend owns the engine. Three backends implement LoadEngineBackend: the
// Flash-Next/Qwen4 engine (engine_ffi.hip, BatchSession<Engine>), the Inkling 2 engine (inkling2_ffi.hip for GPU
// libcrucible_inkling2.so and inkling2_backend.cc for host CPU tests), and the CPU fake (fake_backend.cc). A shared
// library links exactly one.
#pragma once
#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "../runtime/constraint.h"
#include "../runtime/tenant.h"
#include "../runtime/state_disk_limits.h"
#include "../runtime/sampling.h"
#include "../serve/logprobs.h"
#include "crucible_c_api.h"

namespace crucible::ffi {

// A failure with a chosen status (for example CRUCIBLE_E_REFUSED). Other exception types map in crucible_c_api.cc.
class Failure : public std::runtime_error {
 public:
  Failure(int32_t status, const std::string& message) : std::runtime_error(message), status_(status) {}
  int32_t Status() const { return status_; }

 private:
  int32_t status_;
};

struct RequestImage {
  int offset = 0, height = 0, width = 0;
  std::string digest, path;
};

struct LoadConfig {
  std::string checkpoint;
  int context = 0;
  int prefill_rows = -1;
  int mtp_window = -1;
  // Backends that allocate the entire slot at load need the reserve before CreateSession.
  int host_reserve_mib = 8192;
  bool vision = false;
  // DeepSeek-V4.1-Flash routed-expert streaming (CLI --dsv41-expert-cache etc.).
  uint64_t dsv41_expert_cache_mib = 0;
  std::string dsv41_expert_store;
  bool dsv41_expert_trace = false;
  // Internal parent-verified source-weight fingerprint; empty means the plugin hashes source itself.
  std::string dsv41_expert_fingerprint;
  // Optional draft overlay for NemoChonk (BF16 MTP) and DeepSeek-V4.1 (DSpark EXL3/dense)
  // (CLI --draft-overlay / --draft-overlay-sha256).
  std::string draft_overlay;
  std::string draft_overlay_sha256;
  // Optional external DFlash 2 drafter directory for NemoChonk (CLI --dflash / --dflash-tree).
  std::string dflash_dir;
  bool dflash_tree = false;
  std::string mtp_file, vision_tower;
  std::string lora_dir{};
  float lora_scale = 1.0f;
};

struct EngineInfo {
  int vocab = 0, context = 0, prefill_rows = 0, eos = 0, layers = 0, hidden = 0;
  bool fake = false;
  bool ablate_request = false;
  bool has_vision = false;
  bool router_bias = false;
  bool route_dump = false;
  bool has_dflash = false;
  int max_spec = 0;
  std::string lora_sha256{};
  int lora_rank = 0, lora_active_modules = 0, lora_registered_modules = 0;
  float lora_scale = 1.0f;
};

struct SessionConfig {
  int slots = 1;
  int cache_mib = 0;
  bool fit = false;
  int host_reserve_mib = 8192;
  bool cache_probation = true;
  int cache_idle_minutes = 0;
  bool slot_resume = true;
  bool slot_checkpoints = false;
  std::vector<int> slot_contexts;  // Empty for sessions with caller-selected per-request capacities.
  uint32_t kv_pool_pages = 0;      // 0 => dynamic UMA sizing; >0 => explicit unified KV page pool count.
  uint32_t kv_pages_per_segment = 0;  // 0 => default 1024 in dynamic segment mode.
  uint32_t kv_min_segments = 0;       // 0 => default 2 (lean startup).
  uint32_t kv_max_segments = 0;       // 0 => auto-fit from host UMA headroom.
  double kv_idle_shrink_seconds = 45.0;  // Zero disables idle contraction, not pressure relief.
  double kv_cold_max_idle_seconds = 0.0;  // Zero keeps cold pages through idle contraction.
  // Internal C++ test toggle (no CLI/env switch): false keeps flat slots for bit-exact parity tests.
  bool kv_pool_enabled = true;
  std::string state_dir;           // Optional async SSD spill directory (--state-dir).
  int state_disk_gib = 64;         // Max SSD spill disk usage in GiB.
  int state_disk_write_gib_per_day = 300;  // 0 reads only, -1 removes the daily cap.
  int state_disk_max_temp_c = 0;
  int state_disk_write_delay_ms = 0;       // Optional per-page SSD write delay in ms.
  int prefill_checkpoint_interval = 0;     // 0 => off; positive multiple of 64 => periodic prefill checkpoints.
};

struct SessionInfo {
  int slots = 0, context = 0, pass_rows = 0, full_pass_rows = 0;

  // Both the session and its protocol cursor must use the contention state before verification.
  // Contended chunks without active layer-boundary interleave stay capped at 512 rows.
  // `requested` is the scheduler's row count for an interleaved chunk (0: the engine grid).
  int PrefillChunkRows(bool contended, bool interleaved, int requested = 0) const {
    if (!contended) return full_pass_rows ? full_pass_rows : pass_rows;
    if (!interleaved) return std::min(pass_rows, 512);
    return requested > 0 ? std::min(pass_rows, requested) : pass_rows;
  }
  int PrefillChunkRows(bool contended) const { return PrefillChunkRows(contended, true); }
};

struct OpenRequest {
  std::vector<int> ids;
  int max_tokens = 0;
  // Hold the slot open after this many output tokens (below max_tokens); 0: never. No pass, draft or token goes past it.
  int pause_at = 0;
  int spec = 0;
  bool default_stop = true;
  std::vector<int> stop_ids;
  double temperature = 0;
  int top_k = 0;
  double top_p = 1, min_p = 0;
  uint64_t seed = 0;
  double presence_penalty = 0, frequency_penalty = 0, repetition_penalty = 1;
  int penalty_prompt = -1;
  StateTenant tenant = kLocalTenant;
  std::string cache_control = "auto";
  int cache_prefix_tokens = 0, shared_prefix_tokens = 0;
  std::vector<int> cache_breakpoints;
  int slot_context = 0;  // 0 => session default info_.context; >0 => explicit per-slot KV capacity
  int lookup = 0, lookup_min = 8;  // Optional batch-v1 prompt lookup.
  bool ablate = false;
  sampling::Phases phases;
  uint64_t pause_id = 0;  // slot_generation of the paused event that this request resumes; 0: not given
  int top_logprobs = 0;
  std::optional<ConstraintSpec> constraint;
  int constraint_from = -1;
  std::vector<RequestImage> images;
};

// Internal session event kind for live mid-generation LIFO pause (not a public C ABI constant).
inline constexpr int kEventPaused = 6;
// The request reached pause_at: it keeps its slot, KV rows and recurrent state until Append, ReleaseHold or Close.
inline constexpr int kEventHeld = 7;

struct Event {
  int kind = 0;
  uint64_t request_id = 0, slot_generation = 0;
  int token = -1;
  bool stopped = false;
  bool pool_limit = false;  // DONE ended cleanly with finish_reason="length" at hard KV pool ceiling.
  uint64_t prompt_tokens = 0, completion_tokens = 0, cached_tokens = 0;
  int slot_context = 0;
  double prefill_seconds = 0, decode_seconds = 0;
  bool has_draft = false;
  int64_t draft_proposed = 0, draft_accepted = 0, draft_steps = 0;
  size_t cache_bytes = 0;
  double capture_seconds = 0, restore_seconds = 0;
  std::string message;  // ERROR events or pause reason
  size_t slot_device_bytes = 0, slot_checkpoint_bytes = 0;
  std::vector<TokenLogprob> logprobs;
  std::optional<ConstraintCounts> constraint_counts;
};

inline void CopyDraftCounts(Event& event, const auto& request) {
  event.has_draft = request.has_draft;
  event.draft_proposed = request.draft_proposed;
  event.draft_accepted = request.draft_accepted;
  event.draft_steps = request.draft_steps;
}

using Events = std::vector<Event>;
using PartCallback = std::function<void(const Events&)>;

class SessionBackend {
 public:
  virtual ~SessionBackend() = default;
  virtual SessionInfo Info() const = 0;
  // True after a device failure: the state is uncertain and every later call must fail.
  virtual bool Poisoned() const = 0;
  virtual Events Open(uint64_t id, const OpenRequest& request) = 0;
  virtual bool SupportsFork() const { return false; }
  // Opens a request that repeats the prompt of the active request donor. The engine copies the slot of the donor when
  // that gives the state of a prefill of the same prompt, and else runs Open. The OPENED event counts the copied rows
  // as cached.
  virtual Events OpenFork(uint64_t id, const OpenRequest& request, uint64_t /*donor*/) { return Open(id, request); }
  virtual Events Prefill(uint64_t id, const std::vector<uint64_t>& decoders, int every, const PartCallback& part) = 0;
  // Row count of an interleaved Prefill (0: the engine grid), set only while an InterleaveRowsScope lives.
  // An engine that ignores it must reject `rows`.
  class InterleaveRowsScope {
   public:
    InterleaveRowsScope(SessionBackend& session, int rows) : session_(session) { session_.interleave_rows_ = rows; }
    ~InterleaveRowsScope() { session_.interleave_rows_ = 0; }
    InterleaveRowsScope(const InterleaveRowsScope&) = delete;
    InterleaveRowsScope& operator=(const InterleaveRowsScope&) = delete;

   private:
    SessionBackend& session_;
  };
  int InterleaveRows() const { return interleave_rows_; }
  // Multi-slot short-prefill batch; default falls back to sequential single-slot Prefill calls.
  virtual Events PrefillBatch(const std::vector<uint64_t>& ids) {
    Events all;
    for (const uint64_t id : ids) {
      auto ev = Prefill(id, {}, 0, {});
      all.insert(all.end(), std::make_move_iterator(ev.begin()), std::make_move_iterator(ev.end()));
    }
    return all;
  }
  virtual Events Step(const std::vector<uint64_t>& ids) = 0;
  virtual Events VerifyStep(const std::vector<uint64_t>& ids) = 0;
  virtual Events SpecStep(uint64_t id) = 0;
  // Live slot append. Only a held request (kEventHeld) accepts these calls. A refusal changes nothing: the request stays held.
  virtual bool SupportsAppend() const { return false; }
  // Reopens the held request in place. request.ids must repeat every committed row and the last output token, then add
  // at least one ID. All other fields mean what they mean in Open. The OPENED event counts the live rows as cached.
  virtual Events AppendTokens(uint64_t /*id*/, const OpenRequest& /*request*/) {
    throw Failure(CRUCIBLE_E_REFUSED, "append is not supported by this engine");
  }
  // Decodes on to max_tokens under the same request.
  virtual void ReleaseHold(uint64_t /*id*/) {
    throw Failure(CRUCIBLE_E_REFUSED, "append is not supported by this engine");
  }
  virtual void Settle() = 0;
  // Frees the slot of an active request. The C layer tracks the active requests and calls this only for one of them
  // (BatchSession::Close throws on an inactive request).
  virtual void Close(uint64_t id) = 0;
  // Optional live KV pool telemetry JSON object (empty on non-pooled backends). Non-blocking, zero GPU sync.
  virtual std::string KvPoolStatusJson() { return {}; }
  // Releases idle KV segments down to target_segments (runtime/kv_pool_release.h; empty on non-pooled backends).
  virtual std::string KvPoolReleaseJson(uint32_t /*target_segments*/) { return {}; }
  // Optional periodic maintenance hook (idle segment contraction, async spill completion drain).
  virtual void TickMaintenance() {}

 private:
  int interleave_rows_ = 0;
};

class EngineBackend {
 public:
  virtual ~EngineBackend() = default;
  virtual EngineInfo Info() const = 0;
  virtual std::unique_ptr<SessionBackend> CreateSession(const SessionConfig& config) = 0;
  // dst holds at least rows * vocab floats (checked by the caller).
  virtual void CopyLogits(int first_row, int rows, float* dst) = 0;
  // The rows that CopyLogits can read (first_row + rows must not pass it).
  virtual int LogitRows() const = 0;
};

std::unique_ptr<EngineBackend> LoadEngineBackend(const LoadConfig& config);

// Serve line (crucible_serve_*): the batch-v1 loop of "crucible serve CKPT --streams N ..." in process. Two
// implementations: the real one (engine_ffi.hip, BatchedServeLoop) and the test relay to a child process
// (serve_relay.cc, in the fake library).
struct ServeConfig {
  std::string checkpoint;
  std::vector<std::string> args;  // after "serve CKPT"
};

// One stdout line of the CLI, without its newline.
using LineSink = std::function<void(std::string_view line)>;

// The loop ended (or did not start) with the exit status that the CLI process would have had. Status(): the C status.
class ServeEnded : public Failure {
 public:
  ServeEnded(int32_t status, int exit_status, const std::string& message)
      : Failure(status, message), exit_status_(exit_status) {}
  int ExitStatus() const { return exit_status_; }

 private:
  int exit_status_;
};

// Plugin callers expect ServeEnded for invalid CLI arguments, not a C++ logic error.
inline int ParseServeDiskLimit(int (*parse)(std::string_view), std::string_view value) {
  try {
    return parse(value);
  } catch (const std::invalid_argument& e) {
    throw ServeEnded(CRUCIBLE_E_INVALID_ARGUMENT, 2, e.what());
  }
}

inline double ParseKvSeconds(std::string_view value, const char* error) {
  double seconds = 0;
  const auto end = value.data() + value.size();
  const auto parsed = std::from_chars(value.data(), end, seconds);
  if (parsed.ec != std::errc{} || parsed.ptr != end || !std::isfinite(seconds) || seconds < 0.0)
    throw ServeEnded(CRUCIBLE_E_INVALID_ARGUMENT, 2, error);
  return seconds;
}

inline double ParseKvIdleShrinkSeconds(std::string_view value) {
  return ParseKvSeconds(value, "--kv-idle-shrink-seconds must be finite and nonnegative");
}

inline double ParseKvColdMaxIdleSeconds(std::string_view value) {
  return ParseKvSeconds(value, "--kv-cold-max-idle-seconds must be finite and nonnegative");
}

// The age limit works only through idle contraction, so a delay of 0 leaves it without effect.
inline void CheckKvColdMaxIdle(double idle_shrink_seconds, double cold_max_idle_seconds) {
  if (cold_max_idle_seconds > 0.0 && idle_shrink_seconds == 0.0)
    throw ServeEnded(CRUCIBLE_E_INVALID_ARGUMENT, 2,
                     "--kv-cold-max-idle-seconds needs idle contraction (--kv-idle-shrink-seconds above 0)");
}

class ServeBackend {
 public:
  virtual ~ServeBackend() = default;
  // One command line (no newline). Returns the CLI's exit status when the loop ended after the command (a poisoned
  // session), else nullopt. Throws ServeEnded when an error ended the loop.
  virtual std::optional<int> Command(std::string_view line) = 0;
  // The end of input (the state disk flush). Returns the CLI's exit status; throws ServeEnded on a failure.
  virtual int Finish() = 0;
};

// Runs the start up to the ready event. The sink gets every line of the loop and must outlive the backend. A start
// failure throws ServeEnded (or a crucible::FatalError, which carries the exit status itself).
std::unique_ptr<ServeBackend> StartServeBackend(const ServeConfig& config, LineSink sink);

}  // namespace crucible::ffi
