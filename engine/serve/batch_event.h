// One event of the batched serve session and the JSON fields that the batch-v1 lines print from it.
#pragma once
#include "../exl3/head_screen_policy.h"
#include "../runtime/fatal.h"
#include "../runtime/phase_routing.h"
#include "../runtime/sampling_penalty.h"
#include "cache_status.h"
#include "draft_tally.h"
#include "serve_protocol.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace crucible {
// Only pre-device Open validation uses this type. All other failures keep fail-closed semantics.
class RecoverableOpenError : public std::invalid_argument {
 public:
  using std::invalid_argument::invalid_argument;
};
inline bool IsRecoverableBatchError(const std::exception& error, std::string_view op, bool poisoned) {
  // A failed capacity probe never owns a device slot.
  return !poisoned && (op == "pd_reserve" ||
                       ((op == "open" || op == "append") && dynamic_cast<const RecoverableOpenError*>(&error) != nullptr));
}

// A speculative request's draft counters over its whole life (BatchSpecDecoder): drafts proposed and accepted, and
// draft-and-verify steps. The done event carries them so the server can log them per turn.
struct BatchDraftStats {
  long proposed = 0, accepted = 0, steps = 0;
  std::optional<DraftTally> tally;  // counters by position and by token; unset: only the three above
};
// The same three counters during decode (crucible_decode, live drafts for a log reader): a speculative request's first token
// event of each spec_step or verify_step carries its counts after that step. Counters only, never token IDs.
struct BatchDraftCounts {
  long proposed = 0, accepted = 0, steps = 0;
};

// Y2: cumulative counts of the session's YaRN opens and of its Way A crossings (a YaRN
// open that ran a full prefill while a plain state of the same conversation was on a slot or in the host cache), with
// the plain tokens that those crossings prefilled again. Numbers only.
struct BatchRopeCounters {
  uint64_t yarn_opens = 0, crossings = 0, crossing_tokens = 0;
};
struct BatchEvent {
  uint64_t request_id = 0, slot_generation = 0;
  std::optional<int> token;
  bool done = false, stopped = false;
  size_t prompt_tokens = 0, completion_tokens = 0;
  double prefill_seconds = 0, decode_seconds = 0;
  size_t cached_tokens = 0, cache_bytes = 0;
  double restore_seconds = 0, capture_seconds = 0;
  bool cache_shared = false;
  int slot_context = 0;  // set on the opened event
  bool cache_tail = false;  // the restore was a previous turn's generated tail (session replay, G15)
  bool slot_resume = false; // that tail was still on the request's slot: no host restore
  bool checkpoint_resume = false;  // the restore was an in-slot checkpoint (slot_checkpoints.h)
  bool frontier_copy = false;  // the restore was a copy of another slot's Frontier point
  bool end_resume = false;  // the open resumed the whole prompt from an End point with outputs (re-send fix A)
  int tail_replay = 0;      // that tail's pending GDN rows (evidence for the replay gate)
  // Opened events of image requests: the prefill commands that run encoder slices before the first prompt chunk.
  std::optional<int> vision_slices;
  // A request that ended without a token because an input check failed after its open (an image file that changed).
  // The text is a fixed engine message; the request is closed and its slot is free.
  std::optional<std::string> error;
  // Done events only, when the status hook is set: this request's largest saved prompt frontier, its saved tail,
  // its last refused save, and the cache after the tail save (crucible_turn).
  size_t cache_saved_tokens = 0, cache_tail_tokens = 0, cache_entries = 0, cache_evictions = 0;
  std::string cache_save_refused;
  std::optional<uint64_t> host_available;
  std::optional<uint64_t> cache_pinned_bytes;  // the snapshot pool's pinned chunks, each once (soak memory rule)
  bool cache_reported = false;  // the fields above are set
  // The open's cache diagnosis (boards 364, 426): why it cached nothing, the state nearest to its prompt, and the
  // per-tier counters at the done event. `nullptr` words: not reported (an older worker).
  const char* cache_miss = nullptr;
  const char* closest_outcome = nullptr;
  size_t closest_tokens = 0;
  double closest_age_s = 0;
  BatchCacheCounters counters;
  bool counters_reported = false;
  // Done events: the request's RoPE mode and the session's rope counters, reported only by a process with a YaRN
  // word (rope_report), so the done line of a plain process keeps its bytes.
  RopeMode rope = RopeMode::Plain;
  bool rope_report = false;
  BatchRopeCounters rope_counters;
  // The miss ledger of the open (start plan B1a, miss_ledger.h): closed words and numbers only. `handover_drain_s`:
  // the seconds that the open waited for the disk writer to read a released slot (negative: no wait).
  BatchLedger ledger;
  bool ledger_reported = false;
  double handover_drain_s = -1;
  int slots_durable = -1;  // the slots whose tail or a point the disk held at the open (negative: no durable hook)
  std::optional<BatchDraftStats> draft;  // done events of speculative requests, when the spec hooks report them
  std::optional<BatchDraftCounts> step_draft;  // token events: the counts after this step (BatchDraftCounts)
  std::vector<TokenLogprob> logprobs;  // the first token's top-N, only when the request asked
  std::optional<ConstraintCounts> constraint;  // done events of constrained requests (structured output)
  // Unified dynamic KV pool events (batch-v1): mid-generation LIFO pause and single-session ceiling.
  bool paused = false;
  bool pool_limit = false;
  std::string pause_reason;
  bool forked = false;
  std::optional<double> tok_conf;
  bool held = false;  // the request reached its pause_at: the slot waits for an append or a close
};

// The done event's structured-output counters (numbers only); empty for a request with no constraint, so its done
// line stays byte-identical.
inline std::string BatchConstraintFields(const BatchEvent& event) {
  if (!event.done || !event.constraint) return {};
  return ",\"constraint\":" + ConstraintCountsJson(*event.constraint);
}
// The ready event's field: this engine takes the constraint and constraint_from request keys.
inline std::string BatchReadyConstraintField() { return ",\"constraint\":1"; }
inline std::string BatchReadyOutputSamplingField() {
  return R"(,"output_sampling":1,"tool_sampling":1,"thinking_dry":1,"think_moe_top_k_max":32)";
}

inline bool PhaseAllowsDraftLead(const sampling::Options& base, const sampling::Phases& phases,
                                 sampling::Phase verified, sampling::Phase next) {
  // The next pass binds the native router only after the current step returns.
  return phases.RouteK(verified, kTopK, kTopK) == phases.RouteK(next, kTopK, kTopK) &&
         phases.Active(base, next).GreedyProposal();
}

inline HeadScreenHint PhaseHeadScreenHint(const sampling::Options& base, const sampling::Phases& phases,
                                          sampling::Phase phase) {
  // A tool delimiter can switch the sampling law within the same verify span.
  if (phases.tool_sampling) return HeadScreenHint::kExact;
  auto hint = HeadScreenHint::kGreedy;
  phases.Reachable(base, phase, [&](const sampling::Options& o) {
    // CopyLogits can rebuild the full head if DRY becomes active during verification.
    // A penalty can expose a token outside the Q2 blocks, even on a later phase of this pass.
    if (!o.GreedyProposal()) hint = CombineHeadScreenHint(hint, !o.Penalized() && sampling::CanPenaltyShortlist(o)
        ? HeadScreenHint::kTopK : HeadScreenHint::kExact);
  });
  return hint;
}

// The done event's draft counters (JSON members with a leading comma); empty for a request without speculation, so
// its done line stays byte-identical.
inline std::string BatchDraftFields(const BatchEvent& event) {
  if (!event.done || !event.draft) return {};
  return ",\"draft_proposed\":" + std::to_string(event.draft->proposed) +
         ",\"draft_accepted\":" + std::to_string(event.draft->accepted) +
         ",\"spec_steps\":" + std::to_string(event.draft->steps) + (event.draft->tally ? event.draft->tally->Fields() : "");
}

// A token event's step counters (JSON members with a leading comma), with the done event's names; empty for every
// token event without them, so plain requests and the other tokens of a step keep their bytes.
inline std::string BatchStepDraftFields(const BatchEvent& event) {
  if (!event.token || !event.step_draft) return {};
  return ",\"draft_proposed\":" + std::to_string(event.step_draft->proposed) +
         ",\"draft_accepted\":" + std::to_string(event.step_draft->accepted) +
         ",\"spec_steps\":" + std::to_string(event.step_draft->steps);
}

// A fixed log word of the cache diagnosis: a lowercase identifier only, so no request text can reach the line.
inline bool BatchCacheWord(const char* word) {
  if (!word) return false;
  size_t length = 0;
  for (; word[length]; ++length)
    if (!((word[length] >= 'a' && word[length] <= 'z') || word[length] == '_') || length >= 24) return false;
  return length > 0;
}
// The done event's cache counters (JSON members with a leading comma). Empty without the status hook.
inline std::string BatchTierFields(const BatchCacheCounters& counters) {
  const auto pair = [](const char* tier, const BatchTierCounters& found) {
    return std::string(",\"cache_") + tier + "_lookups\":" + std::to_string(found.lookups) + ",\"cache_" + tier +
           "_hits\":" + std::to_string(found.hits) + ",\"cache_" + tier + "_tokens\":" + std::to_string(found.tokens);
  };
  return pair("slot", counters.slot) + pair("host", counters.host) + pair("disk", counters.disk);
}
// The done event's RoPE fields (JSON members with a leading comma); empty in a process without a YaRN word.
inline std::string BatchRopeFields(const BatchEvent& event) {
  if (!event.done || !event.rope_report) return {};
  return std::string(",\"rope\":\"") + RopeWord(event.rope) + "\",\"rope_yarn_opens\":" +
         std::to_string(event.rope_counters.yarn_opens) + ",\"rope_crossings\":" +
         std::to_string(event.rope_counters.crossings) + ",\"rope_crossing_tokens\":" +
         std::to_string(event.rope_counters.crossing_tokens);
}
// The done event's cache fields (JSON members with a leading comma); empty when the cache did not report.
inline std::string BatchCacheFields(const BatchEvent& event) {
  if (!event.done || !event.cache_reported) return {};
  std::string out = ",\"cache_saved_tokens\":" + std::to_string(event.cache_saved_tokens) +
                    ",\"cache_tail_tokens\":" + std::to_string(event.cache_tail_tokens) +
                    ",\"cache_entries\":" + std::to_string(event.cache_entries) +
                    ",\"cache_evictions\":" + std::to_string(event.cache_evictions);
  // Reasons are fixed identifiers (cache_status.h); anything else is not printed into the JSON line.
  if (!event.cache_save_refused.empty() &&
      std::all_of(event.cache_save_refused.begin(), event.cache_save_refused.end(),
                  [](char c) { return c >= 'a' && c <= 'z'; }))
    out += ",\"cache_save_refused\":\"" + event.cache_save_refused + "\"";
  if (event.host_available) out += ",\"host_free_mib\":" + std::to_string(*event.host_available >> 20);
  if (event.cache_pinned_bytes) out += ",\"cache_pinned_bytes\":" + std::to_string(*event.cache_pinned_bytes);
  if (event.slot_resume) out += ",\"slot_resume\":true";
  if (event.checkpoint_resume) out += ",\"checkpoint_resume\":true";
  if (event.frontier_copy) out += ",\"frontier_copy\":true";
  if (event.end_resume) out += ",\"end_resume\":true";
  // The cache diagnosis and the per-tier counters; fixed words and numbers only.
  if (BatchCacheWord(event.cache_miss)) out += ",\"miss_reason\":\"" + std::string(event.cache_miss) + "\"";
  if (BatchCacheWord(event.closest_outcome)) {
    out += ",\"closest_shared_tokens\":" + std::to_string(event.closest_tokens);
    // JSON has no word for inf or nan, and a cut number can end in a dot: the server would refuse the whole line.
    char age[32];
    const int length = std::isfinite(event.closest_age_s) ? std::snprintf(age, sizeof age, "%.3f", event.closest_age_s) : 0;
    if (length > 0 && size_t(length) < sizeof age) out += ",\"closest_age_s\":" + std::string(age);
    out += ",\"closest_outcome\":\"" + std::string(event.closest_outcome) + "\"";
  }
  if (event.counters_reported) out += BatchTierFields(event.counters);
  if (event.ledger_reported) {
    const BatchLedger& ledger = event.ledger;
    out += ",\"best_shared_tokens\":" + std::to_string(ledger.best_shared) + ",\"disk_shared_tokens\":" +
           std::to_string(ledger.disk_shared) + ",\"resume_gap_tokens\":" + std::to_string(ledger.resume_gap);
    const std::pair<const char*, const char*> words[] = {{"best_tier", ledger.best_tier}, {"lost_cause", ledger.lost_cause},
                                                         {"resume_tier", ledger.resume_tier},
                                                         {"resume_point", ledger.resume_point}};
    for (const auto& [name, word] : words)
      if (BatchCacheWord(word)) out += std::string(",\"") + name + "\":\"" + word + "\"";
  }
  if (event.slots_durable >= 0) out += ",\"slots_durable\":" + std::to_string(event.slots_durable);
  if (event.handover_drain_s >= 0) {
    char drain[32];
    std::snprintf(drain, sizeof drain, "%.6f", event.handover_drain_s);
    out += std::string(",\"handover_drain_s\":") + drain;
  }
  return out;
}
}  // namespace crucible
