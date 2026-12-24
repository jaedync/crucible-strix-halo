// One caller owns the engine. The frontend selects ready requests without blocking peers.
#pragma once
#include <atomic>
#include "../runtime/slot_checkpoints.h"
#include "../runtime/fork_point.h"
#include <cstdio>
#include "serve_protocol.h"
#include "draft_tally.h"
#include "../runtime/batch_spec_contract.h"
#include "cache_status.h"
#include "../runtime/prefill_interleave.h"
#include "../model/flashnext/prefill_launch.h"
#include "../layers/numerics.h"
#include "../runtime/draft_warmup.h"
#include "../runtime/packed_rows_option.h"
#include "../runtime/spec_span.h"
#include "../runtime/sampling_penalty.h"
#include "../exl3/head_screen_policy.h"
#include "../runtime/phase_routing.h"
#include "../runtime/fatal.h"
#include "../runtime/loop_pass_pool.h"
#include "../runtime/kv_pool_release.h"
#include "../runtime/prefill_checkpoints.h"
#include "../runtime/qwen4_kv_pool.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <limits>
#include <span>
#include <tuple>
#include <type_traits>
#include <utility>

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
         !phases.Active(base, next).HostDraw();
}

inline HeadScreenHint PhaseHeadScreenHint(const sampling::Options& base, const sampling::Phases& phases,
                                          sampling::Phase phase) {
  auto hint = HeadScreenHint::kGreedy;
  phases.Reachable(base, phase, [&](const sampling::Options& o) {
    if (o.HostDraw()) hint = CombineHeadScreenHint(hint, sampling::CanPenaltyShortlist(o)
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
    char age[32];
    std::snprintf(age, sizeof age, "%.3f", event.closest_age_s);
    out += ",\"closest_shared_tokens\":" + std::to_string(event.closest_tokens) + ",\"closest_age_s\":" + age +
           ",\"closest_outcome\":\"" + std::string(event.closest_outcome) + "\"";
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

// A restore result. `shared` marks a hit on a system-and-tools frontier (G7).
struct BatchRestore {
  std::shared_ptr<const PromptOutputs> pd_outputs;
  size_t tokens = 0;
  bool shared = false;
  // Session replay (G15): a generated tail can carry verified rows that still wait for GDN replay.
  int replay = 0;
  bool tail = false;
  bool slot = false;  // the slot already holds this state; nothing was copied
  bool guarded = false;  // the tail came from a guarded request (its output held reasoning)
  // The tier that served this restore, and the diagnosis of a miss. The restore hook fills
  // both; a slot resume or a slot checkpoint sets the tier itself and leaves the diagnosis at a hit.
  BatchCacheTier tier = BatchCacheTier::Slot;
  BatchCacheDiagnosis diag;
  BatchRestore(size_t tokens = 0, bool shared = false, int replay = 0, bool tail = false, bool slot = false,
               bool guarded = false)
      : tokens(tokens), shared(shared), replay(replay), tail(tail), slot(slot), guarded(guarded) {}
};
// The tail that a finished request left on its slot (session replay): its length, pending GDN rows, and whether
// its request was guarded.
struct BatchResident { size_t length = 0; int replay = 0; bool guarded = false; };
// A slot resume restores a host tail instead only when that tail is longer, or has the same tokens with other
// pending rows; otherwise the slot state is the state the restore would write.
inline bool HostTailFirst(size_t length, int replay, const BatchResident& resident) {
  return length > resident.length || (length == resident.length && replay != resident.replay);
}
// The miss ledger's word of a checkpoint kind (miss_ledger.h kResumePoints).
inline const char* CheckpointKindWord(CheckpointKind kind) {
  switch (kind) {
    case CheckpointKind::Start: return "start";
    case CheckpointKind::Grid: return "grid";
    case CheckpointKind::End: return "end";
    case CheckpointKind::Frontier: return "frontier";
    case CheckpointKind::Pre: return "pre";
  }
  return "none";
}
// The tokens that two keys share from the start.
inline size_t CommonTokens(std::span<const int> a, std::span<const int> b) {
  const size_t limit = std::min(a.size(), b.size());
  return size_t(std::mismatch(a.begin(), a.begin() + std::ptrdiff_t(limit), b.begin()).first - a.begin());
}
// The disk read for a request (state_disk.h): none (no longer state on disk, or no disk tier), reading, ready, or
// failed. `tokens`: the length of the disk state.
// `reason`: why a read did or did not start (BatchDiskTier::Stage, StageReason), for the server's turn line.
// Start plan B1a: `best_tokens`, the length of the best disk state also when the read was refused; `wait_cause`, what
// the read waits for (miss_ledger.h kStageWaitCauses).
struct BatchStage {
  std::string state = "none";
  size_t tokens = 0;
  std::string reason;
  uint64_t tag = 0;
  size_t best_tokens = 0;
  std::string wait_cause = "none";
};
// An earlier change: where a staging turn waits. `position`: its place among the server's waiting long turns (0: next in
// line); `read`: false for a turn behind the first, which only says that it waits and reports a read that it holds.
// `in_slot(key)`: `key` is a prefix of a state that a slot holds or runs (that session's points leave for a read only
// through the disk, BatchReadQueue::MayTakeFor).
struct BatchStageQueue {
  size_t position = 0;
  bool read = true;
  std::function<bool(std::span<const int> key)> in_slot;
  uint64_t job = 0;  // the server's tag of the turn (log lines only, fix 2 item 10)
};
// How a finished request started: from a previous tail (`replayed`), and whether that tail was guarded. `slot`: the
// slot that holds the finished state.
struct BatchTailSource { bool replayed = false, guarded = false; int slot = -1; };

// Minimum shared-prefix cut for paged KV (matches Rust prefix_admission_plan 256-token floor) so
// tiny system headers never pay a double prefill launch or churn the host checkpoint LRU.
inline constexpr size_t kPagedSharedMinTokens = 4 * kKvPageTokens;
// Match PrefillBatch's kShortPromptRows ceiling (1024) so short prompts <= 1024 tokens never split
// on tail_cut (preserving PrefillBatch batching and C=1 == C=2+ kernel parity).
inline constexpr size_t kPagedPreTailMinTokens = 1024;

// Returns a smaller bulk prefill row count when unified paged KV should end a chunk on a 64-token
// page boundary to persist a reusable GDN checkpoint (explicit cache_breakpoints, opt-in periodic
// checkpoints, an explicit/inferred shared prefix boundary >= 256 tokens, or a pre-tail page
// boundary on a non-page-aligned prompt with >= 1024 new page-aligned tokens). Always leaves
// > kMaxRows (8) trailing rows so the final chunk stays on bulk prefill kernels instead of
// flipping to small-row decode kernels, and never cuts inside an image span.
inline int PagedPrefillCut(size_t cursor, int rows, size_t prompt_len, int shared_prefix_tokens,
                           std::span<const ImageInput> images = std::span<const ImageInput>(),
                           std::span<const int> cache_breakpoints = std::span<const int>(),
                           int periodic_interval = 0,
                           std::string_view cache_control = "auto",
                           bool exact_mode = false) {
  if (rows <= 0 || cursor >= prompt_len || exact_mode || cache_control != "auto") return rows;
  const size_t chunk_end = cursor + size_t(rows);
  std::vector<ImageSpanDesc> spans;
  spans.reserve(images.size());
  for (const auto& img : images) {
    if (img.offset >= 0 && img.End() > img.offset) {
      ImageSpanDesc span;
      span.offset = img.offset;
      span.end = img.End();
      spans.push_back(span);
    }
  }
  PrefillCheckpointPlan plan;
  plan.range_start = cursor;
  plan.range_end = chunk_end;
  plan.prompt_len = prompt_len;
  plan.shared_prefix_tokens = shared_prefix_tokens;
  plan.shared_min_tokens = kPagedSharedMinTokens;
  plan.cache_breakpoints = cache_breakpoints;
  plan.periodic_interval = periodic_interval;
  plan.images = spans;
  plan.min_tail_rows = size_t(kMaxRows);
  plan.exact_mode = exact_mode;
  plan.cache_control = cache_control;
  plan.allow_range_end = false;
  const auto cuts = CollectPrefillCheckpoints(plan);
  if (!cuts.empty()) {
    return int(cuts.front() - cursor);
  }
  const auto straddles_image = [&](size_t pos) {
    for (const auto& img : images) {
      if (img.offset >= 0 && img.End() > img.offset && size_t(img.offset) < pos && pos < size_t(img.End()))
        return true;
    }
    return false;
  };
  if (chunk_end == prompt_len && (prompt_len % kKvPageTokens) != 0) {
    size_t tail_cut = (prompt_len / kKvPageTokens) * kKvPageTokens;
    if (prompt_len - tail_cut <= size_t(kMaxRows)) {
      tail_cut = tail_cut >= kKvPageTokens ? tail_cut - kKvPageTokens : 0;
    }
    if (tail_cut > cursor && tail_cut - cursor >= kPagedPreTailMinTokens &&
        prompt_len - tail_cut > size_t(kMaxRows) && !straddles_image(tail_cut)) {
      return int(tail_cut - cursor);
    }
  }
  return rows;
}

// Re-send fix B: the shortest prompt that ends a chunk at its final chunk's core cut, so that an
// extended prompt resumes there. Below it the extra launch is a larger share of the prefill.
inline constexpr size_t kPreEndMinTokens = 32768;

// Save points (CRUCIBLE_EXACT_RESUME=1 only). Each is saved by the one cut a launch
// takes (the x4-tail cut buffer), so no launch is added.
// - The Pre point sits `kPreEndMargin` rows before the prompt end, not 9 to 12: a chat template closes the user turn
//   about 23 rows before the end, and the next prompt diverges there, so a point 12 rows back is already past it.
//   If the nearest multiple of 4 cannot be a cut, up to `kPreMarginSlack` rows further back are tried.
// - The header point sits at the end of the shared system block (`shared_prefix_tokens`, rounded down to a multiple
//   of 4), if the block is at least `kHeaderMinRows` rows: a later prompt with the same block, and a different rest,
//   resumes there and not from row 0. A point lives in the slot that saved it, with the rows below it, so the next
//   chat on another slot (open, or busy) cannot load it (review H1 of Oct 28: it never restored). The first prefill
//   command of a cold request therefore copies the point from the slot that holds it (HeaderDonor, HeaderCopy), whatever slot the open chose and whether the donor slot is busy.
// - A free slot with such a point, whose resident tail is at most `kHeaderSlotTail` rows, is preferred to the slot
//   left longest ago (Affinity): the tail that the open overwrites costs at most that much to build again.
inline constexpr size_t kPreEndMargin = 64;
inline constexpr size_t kPreMarginSlack = 16;
// Row 6: a joined launch whose one cut saves a slot frontier ends at that frontier when the
// end Pre point lies at least this many rows past it, so the next launch takes the Pre point as its cut. The extra
// launch costs about 0.1 s (it reads the MoE weights once more); the next turn then
// resumes this many rows or more later (about 0.3 s at 130K).
inline constexpr size_t kSplitGainRows = 512;
inline constexpr size_t kHeaderMinRows = 64;
inline constexpr size_t kHeaderSlotTail = 2048;

// The output rows that an expected tail counts at most: the reserve stays near the usual tail, and a longer
// output pins its extra chunks at the save (about 300 rows per 8 MB chunk).
inline constexpr size_t kTailExpectRows = 4096;

// Worker-owned prefix cache callbacks (G2). Both run inside the device
// command of the request they serve, so a restore or capture never sits between a peer's launches.
struct BatchCacheHooks {
  // Restores the longest eligible prefix into the selected stream. Returns its length, 0 on a miss.
  std::function<BatchRestore(const ServeRequest&)> restore;
  // Runs after a non-final prompt chunk that ends at `cursor`. It may save that frontier.
  std::function<void(const ServeRequest&, size_t cursor)> capture;
  std::function<size_t()> bytes;
  // Session replay (G15, opt-in): runs on the finished request's selected stream at the end of the command that
  // published its last token, before any later command can reuse the slot. `source`: how the request started.
  // Returns the tail state that the slot now holds, if any.
  std::function<std::optional<BatchResident>(const ServeRequest&, std::span<const int> generated, int replay,
                                             BatchTailSource source)> tail;
  // Optional, with `tail`: the request on `slot` may save a tail of about `rows` rows when it ends (its open);
  // 0: no tail is due (after its tail save, or a close). No device work: the host pins the memory of that save while
  // the batch decodes, so the save on the device worker does not.
  std::function<void(const ServeRequest&, int slot, size_t rows)> expect;
  // Optional, with `tail`: the request repeats the tail that its slot still holds. Returns that slot state
  // (`slot` set, nothing copied) or a longer host state that it restored; both give the same output as a restore.
  std::function<BatchRestore(const ServeRequest&, BatchResident)> resume;
  // Optional, all three (slot_checkpoints.h): `checkpoint_save` copies the selected stream's fixed-size state into
  // buffer (slot, index); `checkpoint_load` writes it back over the slot, which still holds every row below it;
  // `peek` is the length that `restore` would give, without a change to the cache.
  std::function<void(int slot, int index)> checkpoint_save;
  std::function<void(int slot, int index, const SlotCheckpoint&)> checkpoint_load;
  std::function<size_t(const ServeRequest&)> peek;
  // Optional: a checkpoint resume left the slot's previous tail at `common` (the replay divergence line, counts only).
  std::function<void(size_t prompt, size_t restored, size_t tail, size_t common)> diverged;
  // Optional, with `resume`: the next request on `slot` overwrites the tail that the slot holds (`resumed`: it
  // continues from that tail). Runs on the selected slot before any write, so the host can save the state that
  // leaves the device ("One copy").
  std::function<void(int slot, bool resumed)> release;
  // Optional, the open resets `slot` and writes it from row 0 (no resume, no checkpoint). Runs on the
  // selected slot before the reset; a disk write that still reads the slot's old rows from the device ends there.
  std::function<void(int slot)> overwrite;
  // Optional, all five with the checkpoint hooks: slot frontiers.
  // `frontier`: the session frontier at `cursor` of a normal turn may stay in the slot instead of a host copy. The
  // hook calls `keep` with the frontier's metadata; it returns true when the slot kept it (no host capture there).
  std::function<bool(const ServeRequest&, size_t cursor, const std::function<bool(const SlotFrontier&)>& keep)> frontier;
  // `frontier_fits`: the host restore rule (Find: boundary, BatchRestoreLimit, prompt check) for a Frontier point.
  std::function<bool(const ServeRequest&, const SlotCheckpoint&)> frontier_fits;
  // `handover`: copies Frontier point (slot, index) to the host. Runs on the selected slot before an open writes it.
  std::function<void(int slot, int index, const SlotCheckpoint&)> handover;
  // Optional, both with the checkpoint hooks: the fork point. `fork_floor` gives the
  // length of the longest disk state of `tenant` whose key `key` starts (0: none). `fork_point` writes slot point
  // (slot, index) to disk beside the tail `tail` that `release` just gave up (a derived state: the tail's blocks). Runs
  // on the selected slot after `release` and before any write; at most once for each open (fork_point.h picks it).
  std::function<size_t(std::span<const int> key, const StateTenant& tenant)> fork_floor;
  std::function<void(int slot, int index, const SlotCheckpoint& point, std::span<const int> tail)> fork_point;
  // `drop`: the open resumes from the slot's own Frontier point, so the tail that the slot holds leaves unsaved.
  std::function<void(int slot)> drop;
  // `resume_host`: with `resume`, whether it would restore a host tail instead of the slot's tail (HostTailFirst).
  std::function<bool(const ServeRequest&, BatchResident)> resume_host;
  // Optional, with the slot frontier hooks: restores a transient host copy of
  // Frontier point (`from`, `index`) of another slot into the selected slot, or refuses (0) with a logged reason.
  // It may select the donor's stream; the session selects the target again on every exit.
  std::function<BatchRestore(const ServeRequest&, int from, int index, const SlotCheckpoint&)> frontier_copy;
  // Optional: the cache key of `tokens` (the request's prompt, or a prefix or extension of it). Slot resume and slot
  // checkpoints compare keys, not token IDs. Without the hook the key is RequestCacheKey: two images have the same
  // pad token IDs, so image tokens key by image (text keys equal the tokens).
  std::function<std::vector<int>(const ServeRequest&, std::span<const int> tokens)> key;
  // Optional, the disk tier (state_disk.h): start or report the read of a disk state longer than `floor` (what a
  // slot already holds for the prompt) and longer than the host cache's state. No device work.
  // `queue`: the turn's place in the server's queue and the slots' keys.
  std::function<BatchStage(const ServeRequest&, size_t floor, const BatchStageQueue& queue)> stage;
  // Optional (fix 2, cause.md item 6): from before an open guards its slot's Frontier points until after its restore,
  // the host cache keeps the entries that the open's prompt may restore (`request`); nullptr ends the hold.
  std::function<void(const ServeRequest* request)> hold;
  // Optional: the ID of the request whose open runs now (log tags of the restore and handover lines, item 10).
  std::function<void(uint64_t id)> request;
  // Optional, log lines only (re-send fix A and B): an open resumed the whole prompt (`tokens`) from an End point
  // with outputs; a prompt saved a Pre point at `tokens`.
  std::function<void(int slot, size_t tokens)> end_resumed;
  std::function<void(int slot, size_t tokens)> pre_saved;
  // Optional, log line only (save points): a prompt saved the shared-header point at `tokens`.
  std::function<void(int slot, size_t tokens)> header_saved;
  // Optional, with the checkpoint hooks (header-point): copies the rows and the fixed state of checkpoint (`from`, `index`)
  // of another slot, which may be busy, into the selected slot, which holds nothing yet. The point is a prefix of the
  // request; its donor slot keeps every row below it. Returns the point's length, or 0 when it copied nothing. It may
  // select the donor's stream; the session selects the target again on every exit.
  std::function<size_t(const ServeRequest&, int from, int index, const SlotCheckpoint&)> point_copy;
  // Optional, log line only (header-point): the first prefill command of a request copied the header point.
  std::function<void(int slot, int from, size_t tokens)> header_copied;
  // Optional, log line only (twin prompts): the first prefill command of a cold request copied the End or Pre point
  // (`kind`, `tokens` rows) of slot `from` (TwinCopy).
  std::function<void(int slot, int from, size_t tokens, CheckpointKind kind)> twin_copied;
  // Optional: totals and the latest save try. A capture or tail hook that tried a save raises `attempts`.
  std::function<BatchCacheStatus()> status;
  // Optional: a slot resume or a slot checkpoint served `tokens` (0: the slot held nothing for the
  // turn). The per-tier counters of the turn line count the slot tier only; the restore hook counts host and disk.
  std::function<void(size_t tokens)> slot_served;
  // Optional, with `capture`: the first position after `cursor` that capture may save, or SIZE_MAX. Bulk launches that merge
  // grid chunks end there (PrefillLaunchRows). Without it, a worker with `capture` never merges chunks.
  std::function<size_t(const ServeRequest&, size_t cursor)> next_capture;
  // Optional, x4-tail: a joined launch may pass one capture point. `cut_ready`:
  // the request may take a cut. `cut_prepare`: the device copies that put the selected slot's state at `position` in
  // the cut buffer during the launch (Engine::SetPrefillJoin); `window_start` is the start of the launch that ends at
  // `position` without joins, for the buffer's retained ledger. After the launch `cut_save` copies the cut buffer to
  // checkpoint buffer (slot, index), as checkpoint_save copies the slot, and `cut_capture` saves the host frontier
  // at `position` from it, as capture saves it from the slot.
  std::function<bool(const ServeRequest&)> cut_ready;
  std::function<std::vector<PrefillCutCopy>(size_t position, size_t window_start)> cut_prepare;
  std::function<void(int slot, int index)> cut_save;
  std::function<void(const ServeRequest&, size_t position)> cut_capture;
  // Optional, the miss ledger (start plan B1a): the nearest host entry, lost record and disk state of the request's
  // prompt, before its open writes any tier. `drained`: the seconds that the last release or handover waited for the
  // disk writer (negative: none); it resets. Both change nothing.
  std::function<LedgerTiers(const ServeRequest&)> ledger;
  std::function<double()> drained;
  // Optional (start plan B1a, slots_durable): the disk holds the state of this full key on `slot`. It changes nothing.
  std::function<bool(int slot, std::span<const int> key, const StateTenant&)> durable;
  // A successful import returns a restore operation owned by this Open only.
  // It releases its snapshot even when admission fails before device work.
  using PdRestore = std::function<BatchRestore(const ServeRequest&)>;
  std::function<PdRestore(const ServeRequest&)> pd_claim;
  std::shared_ptr<const std::atomic<bool>> pd_fenced;
  std::function<bool(const ServeRequest&, bool front)> pd_skip_stage;
  std::function<bool(const std::string&, size_t, bool)> pd_reserve;
  std::function<void(const std::string&)> pd_cancel;
  // Snapshot the device inside DeviceUpdate. The returned operation owns the completed
  // host snapshot and runs outside DeviceUpdate, where a transport failure is request-local.
  std::function<std::function<void()>(uint64_t, const ServeRequest&, int, std::vector<float>)> pd_export;
};

// Speculative decode callbacks (G6a). Each runs inside the command of the
// request it serves, after SelectStream, so per-request draft state never meets a peer's launches.
struct BatchSpecHooks {
  // Returns an empty string when this engine can decode the request's resolved policy exactly.
  std::function<std::string(const ServeRequest&)> check;
  std::function<void(uint64_t id, int slot, const ServeRequest&, size_t cached)> open;
  // Runs after each prompt chunk [start, start+rows); `bulk` marks the GEMM prefill path.
  // Optional: the request goes on in its slot with a longer prompt (BatchSession::Append). The rows below `live` are
  // unchanged. Without it the draft state starts again, as after a restore of `live` rows.
  std::function<void(uint64_t id, int slot, const ServeRequest&, size_t live)> extend;
  // Optional: request `id`, opened just now with its whole prompt cached, goes on from the prompt end of `donor`.
  std::function<void(uint64_t id, uint64_t donor)> fork;
  std::function<void(uint64_t id, size_t start, int rows, bool bulk)> chunk;
  // Optional: multi-slot prefill batch warm-up reading trunk stacks from the last PrefillBatch at `offset`.
  // When `skip_warm` is true (high-concurrency AR mode), only the final carry row is copied and MTP warm-up is skipped.
  std::function<void(uint64_t id, size_t start, int rows, int offset, bool skip_warm)> chunk_stacks;
  // Optional: the first row of chunk [start, start+rows) whose final trunk stacks `chunk` reads (rows if none).
  // The engine may skip the last layer's output for rows below it. Without it, every row is kept.
  std::function<int(uint64_t id, size_t start, int rows)> stacks;
  std::function<void(uint64_t id, int first)> first;
  // One solo draft-and-verify step. Returns the accepted tokens plus the correction (1 to 8 IDs).
  // `remaining` counts tokens still allowed; `position` is the absolute position of the next token (keyed law).
  std::function<std::vector<int>(uint64_t id, int last, size_t remaining, uint64_t position)> step;
  std::function<void(uint64_t id)> close;
  // Optional: the request's draft counters, read at its done event before `close` erases them.
  std::function<BatchDraftStats(uint64_t id)> stats;
  // Optional: the three scalar counters only (no tally copy), read after each speculative step (BatchDraftCounts).
  std::function<BatchDraftCounts(uint64_t id)> counts;
  // Target rows that still wait for GDN replay (session replay saves them with the tail).
  std::function<int(uint64_t id)> replay;
  // Load-adaptive decode (G6c): a speculative request may join a packed step. `commit` runs first on the
  // request's stream. When verified rows still wait for GDN replay, it runs one solo plain row and returns its
  // greedy ID, because a packed pass needs committed state. `packed` then sees each such request's row of the
  // pass with the token it emitted, so the draft model can catch up before the next solo step.
  std::function<std::optional<int>(uint64_t id, int last)> commit;
  std::function<void(const std::vector<uint64_t>& ids, const std::vector<int>& rows, const std::vector<int>& tokens)> packed;
  // Packed verification (G6d). `propose` drafts up to `cap` tokens on the request's stream and returns its verify
  // rows (the last token first) with its pending replay count. After one shared pass, `accept` verifies the
  // request's rows [first, first + rows) and returns the emitted tokens; `settle` then runs deferred draft work.
  std::function<VerifySpan(uint64_t id, int last, size_t remaining, uint64_t position, int cap)> propose;
  std::function<std::vector<int>(uint64_t id, int first, std::span<const int> greedy)> accept;
  // Optional: pass this request's shortlist packets from the current target pass, never a prior or draft pass.
  std::function<std::vector<int>(uint64_t id, int first, std::span<const int> greedy, sampling::ShortlistPackets)>
      accept_compact;
  std::function<void()> settle;
  // Optional: drafts a request could copy from its own history now (prompt lookup), 0 if none. VerifyStep gives
  // spare rows to such requests first (DraftCapsFor). Like a cap, it changes speed only.
  std::function<int(uint64_t id, int last)> want;
  // Optional: propose for several requests at once (grouped MTP passes). Same contract as `propose` per request;
  // `last`, `remaining`, `position` and `cap` are per request, in the order of `ids`.
  std::function<std::vector<VerifySpan>(const std::vector<uint64_t>& ids, const std::vector<int>& last,
                                        const std::vector<size_t>& remaining, const std::vector<uint64_t>& position,
                                        const std::vector<int>& cap)> propose_all;
};

// Spare rows of a packed verify pass, after one row per request, go to speculative requests in equal shares;
// `turn` rotates the remainder. A cap changes only how many drafts a request proposes, never its output. One span
// holds at most kMaxRows rows (SpecSpansError), so no cap exceeds kMaxRows - 1; that binds only above 8 rows.
inline std::vector<int> DraftCaps(const std::vector<bool>& speculative, int rows, uint64_t turn) {
  std::vector<int> caps(speculative.size(), 0);
  std::vector<size_t> order;
  for (size_t i = 0; i < speculative.size(); ++i) if (speculative[i]) order.push_back(i);
  const int spare = rows - int(speculative.size());
  if (order.empty() || spare <= 0) return caps;
  const int share = spare / int(order.size()), extra = spare % int(order.size());
  for (size_t k = 0; k < order.size(); ++k) {
    const size_t index = order[(k + turn) % order.size()];
    caps[index] = std::min(kMaxRows - 1, share + (int(k) < extra ? 1 : 0));
  }
  return caps;
}

// DraftCaps with priority: requests that want copy rows (want > 0) take spare rows first, longest want first
// (index order on ties), each up to its want. The rows left go to the other speculative requests as DraftCaps does.
inline std::vector<int> DraftCapsFor(const std::vector<bool>& speculative, const std::vector<int>& want, int rows,
                                     uint64_t turn) {
  std::vector<int> caps(speculative.size(), 0);
  int spare = rows - int(speculative.size());
  std::vector<size_t> order;
  for (size_t i = 0; i < speculative.size(); ++i) if (speculative[i] && want[i] > 0) order.push_back(i);
  std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return want[a] > want[b]; });
  // A suffix match can fail its first MTP check. In a wide batch, protect one
  // first draft per speculative stream before assigning extra rows to copies.
  int reserved = speculative.size() >= kBatchedMtpDecoders
                     ? int(std::count(speculative.begin(), speculative.end(), true)) : 0;
  if (reserved > spare) reserved = 0;
  for (const size_t i : order) {
    if (reserved > 0) --reserved;
    caps[i] = std::max(0, std::min({want[i], spare - reserved, kMaxRows - 1}));
    spare -= caps[i];
  }
  std::vector<bool> rest(speculative.size(), false);
  for (size_t i = 0; i < speculative.size(); ++i) rest[i] = speculative[i] && want[i] <= 0;
  // DraftCaps reserves one row per listed request; every request here already holds its row.
  const auto shared = DraftCaps(rest, std::max(0, spare) + int(rest.size()), turn);
  for (size_t i = 0; i < caps.size(); ++i) if (rest[i]) caps[i] = shared[i];
  return caps;
}

template <class E>
class BatchSession {
 public:
  BatchSession(E& engine, int slots, uint64_t cache_budget = 0, int short_slots = 0, int short_ctx = 0)
      : engine_(engine), slots_(slots) {
    if (slots < 1 || slots > kMaxStreams) throw std::invalid_argument("batch slots must be in [1,16]");
    if (short_slots < 0 || short_slots >= slots || (short_slots && (short_ctx < 1 || short_ctx >= engine.Context())))
      throw std::invalid_argument("short slots need 1..slots-1 slots and a context below the full context");
    // Live states and the whole cache budget share one admission check.
    engine_.ConfigureServeStreams(slots, cache_budget, short_slots, short_ctx);
    resident_.resize(size_t(slots));
    checkpoints_ = SlotCheckpoints(slots);
    // Y2: every slot starts in the process start mode (plain, or the forced test word's mode).
    slot_rope_.assign(size_t(slots), rope_setting_.start);
    slot_addons_.assign(size_t(slots), AddonSet::Stock());
    if constexpr (requires { engine_.LoopPassBanks(); }) {
      const int banks = engine_.LoopPassBanks();
      if (banks > 0) {
        int bank_ctx = engine_.Context();
        if constexpr (requires { engine_.LoopContext(); }) {
          if (engine_.LoopContext() > 0) bank_ctx = engine_.LoopContext();
        }
        loop_pool_.emplace(slots, banks, bank_ctx);
      }
    }
    for (int slot = 0; slot < slots; ++slot) {
      contexts_.push_back(slot < slots - short_slots ? engine.Context() : short_ctx);
      // Short slots may carry verification headroom beyond their admitted context.
      if (engine_.StreamCapacity(slot) < contexts_.back()) throw std::logic_error("slot capacity below its class");
    }
  }
  void SetSpecHooks(BatchSpecHooks hooks) { spec_ = std::move(hooks); }
  // Structured output: builds the grammar of a request with a constraint (none: such a request is refused).
  void SetConstraintFactory(ConstraintFactory factory) { constraint_factory_ = std::move(factory); }
  // Re-send fix A (always on with slot checkpoints): End points keep the prompt outputs; an identical prompt resumes
  // at its End point with no prompt row.
  // Re-send fix B: a prompt of at least `min_tokens` tokens ends a chunk at its final chunk's
  // core cut (`core_rows` past the chunk start, an existing cut of the GDN and QSA core parts) and keeps a Pre point
  // there. 0: off.
  void SetPreEnd(size_t min_tokens, int core_rows = kPrefillLaunchCoreRows) {
    if (core_rows <= kMaxRows) throw std::invalid_argument("a pre-end cut needs core parts of more than 8 rows");
    pre_end_min_ = min_tokens;
    core_rows_ = core_rows;
  }
  // the core-part size that decides which resume points run no small-row head (below).
  // The GDN and QSA prefill kernels cut each launch into parts of this many rows.
  void SetCoreRows(int core_rows) {
    if (core_rows <= kMaxRows) throw std::invalid_argument("core parts need more than 8 rows");
    core_rows_ = core_rows;
  }
  // a prompt that extends an old one resumes only from a point
  // that is a multiple of the QSA tile rows with more than 8 new rows, so its bulk rows and tiles are the cold
  // prefill's. A prompt of any length keeps a Pre point at its last multiple of 4 rows at least 9 rows below its end
  // (PreEndPoint), and BestPoint refuses an End or Pre point that does not fit, unless the new prompt repeats it
  // whole. Costs at most 20 rows of prefill, one small launch per prompt and no device memory.
  void SetExactResume(bool on) {
    exact_resume_ = on;
    if constexpr (requires { engine_.SetExactResume(on); }) engine_.SetExactResume(on);
  }
  // Part B: which slot point may go to disk beside a released tail (fork_point.h). Tests use
  // smaller values for their short prompts.
  void SetForkRule(ForkRule rule) { fork_rule_ = rule; }
  // Twin prompts (CRUCIBLE_TWIN; exact resume only): see TwinCopy.
  void SetTwin(bool on) { twin_ = on; }
  // Save points (exact resume only): the Pre point's distance from the prompt end (at most 9: the nearest multiple of
  // 4 that leaves more than 8 rows) and the shortest shared header that gets a point (0: no header point). The
  // defaults are kPreEndMargin and kHeaderMinRows; tests use smaller values for their short prompts.
  void SetSavePoints(size_t margin, size_t header_min) {
    pre_margin_ = margin;
    header_min_ = header_min;
  }
  const std::vector<int>& SlotContexts() const { return contexts_; }
  const AddonSet& SlotAddons(int slot) const { return slot_addons_.at(size_t(slot)); }
  void SetAddonBucketOptions(BucketPlannerOptions options) {
    if (options.max_rows_per_bucket < 0)
      throw std::invalid_argument("max_rows_per_bucket must be >= 0");
    addon_bucket_options_ = options;
  }
  const BucketPlannerOptions& AddonBucketOptions() const { return addon_bucket_options_; }
  std::vector<AddonBucket> PlanStepBuckets(const std::vector<uint64_t>& ids,
                                           const BucketPlannerOptions& options) const {
    std::map<std::pair<int, bool>, std::vector<BatchSlotAddon>> groups;
    std::map<int, const Request*> slot_to_req;
    for (uint64_t id : ids) {
      const Request& state = *active_.at(id);
      groups[state.Route(state.phase)].push_back({state.slot, 1, state.options.base_tenant, RequestAddons(state.options)});
      slot_to_req[state.slot] = &state;
    }
    std::vector<AddonBucket> buckets;
    for (const auto& [route, slots] : groups) {
      auto group = PlanAddonBuckets(slots, options);
      buckets.insert(buckets.end(), std::make_move_iterator(group.begin()), std::make_move_iterator(group.end()));
    }
    for (AddonBucket& bucket : buckets) {
      for (size_t i = 0; i < bucket.slot_ids.size(); ++i) {
        const Request& state = *slot_to_req.at(bucket.slot_ids[i]);
        if (state.options.addons.IsStock() && state.options.ablate == 0 && state.options.loop_passes == 0) {
          bucket.derived_tenants[i] = state.options.tenant;
        } else if (!rope_setting_.Forced()) {
          bucket.derived_tenants[i] = RopeTenant(bucket.derived_tenants[i], state.options.rope);
        }
      }
    }
    return buckets;
  }
  std::vector<AddonBucket> PlanStepBuckets(const std::vector<uint64_t>& ids) const {
    return PlanStepBuckets(ids, addon_bucket_options_);
  }
  void SetCacheHooks(BatchCacheHooks hooks) { cache_ = std::move(hooks); }
  void SetUnifiedKvPool(QsaUnifiedKvController* pool) { kv_pool_ = pool; }
  void SetPrefillCheckpointInterval(int interval) {
    CheckPrefillCheckpointInterval(interval, NumericsExact());
    if (interval > 0 && !kv_pool_)
      throw std::invalid_argument("--prefill-checkpoint-interval requires unified paged KV");
    prefill_checkpoint_interval_ = interval;
  }
  bool UnifiedKvPoolOn() const { return kv_pool_ != nullptr; }
  void TickMaintenance() {
    if (!kv_pool_ || poisoned_) return;
    try {
      kv_pool_->TickMaintenance();
    } catch (...) {
      poisoned_ = true;
      throw;
    }
  }
  std::string KvPoolStatusJson() {
    return kv_pool_ && !poisoned_ ? kv_pool_->KvPoolStatusJson()
                                  : std::string(R"({"object":"crucible.kv_pool","schema_version":1,"supported":false})");
  }
  std::string KvPoolReleaseJson(uint32_t target_segments) {
    if (!kv_pool_) return kKvPoolReleaseUnsupportedJson;
    return DeviceUpdate([&] { return kv_pool_->ReleaseSegmentsJson(target_segments); });
  }
  bool PdReserve(const std::string& ticket, size_t rows, bool mtp) const {
    if (!cache_.pd_reserve) throw std::runtime_error("PD queue is disabled");
    return cache_.pd_reserve(ticket, rows, mtp);
  }
  void PdCancel(const std::string& ticket) const {
    if (!cache_.pd_cancel) throw std::runtime_error("PD queue is disabled");
    cache_.pd_cancel(ticket);
  }
  size_t Active() const { return active_.size(); }
  // The prompt cursor after the last Prefill. The frontend ranks waiting turns by the rows that remain (SRPT).
  // An encoder slice moves no prompt row, so it leaves no cursor.
  std::optional<size_t> PrefillCursor() const { return prefill_cursor_; }
  // The prompt rows that the last Prefill copied from another slot before it ran a row (a twin or header copy in a
  // request's first command), or 0. The open reported them as not cached, so the frontend counts them as restored
  // progress, not as rows that ran in the command's time (twin unit, Nov 17: copies of 32K rows in about 15 ms raised
  // the server's prefill-rate estimate, every turn aged, and FIFO order prefilled the twins before their donor).
  size_t PrefillRestored() const { return prefill_restored_; }
  bool Poisoned() const { return poisoned_; }

  // `fork`: see BatchFork. A sibling whose donor cannot serve it opens here as any other request.
  std::vector<BatchEvent> Open(uint64_t id, const ServeRequest& submitted, bool deferred = false, BatchFork fork = {}) {
    SettlePrompt();
    if (cache_.pd_fenced && cache_.pd_fenced->load())
      throw RecoverableOpenError("USB4 group fenced");
    ValidateOpen(id, submitted);
    // Before the slot lease: a constraint that does not compile or replay refuses only this open.
    auto grammar = OpenConstraint(submitted);
    // Check room before consuming a single-use ticket. A missing snapshot must
    // not suppress the resident, checkpoint or host hits of the original job.
    int slot = FreeSlot(submitted);
    if (!cache_.pd_claim && !submitted.pd_ticket.empty()) {
      throw RecoverableOpenError("native PD is disabled");
    }
    AddonSet addons;
    try {
      addons = RequestAddons(submitted);
    } catch (const std::invalid_argument& error) {
      throw RecoverableOpenError(error.what());
    }
    if (fork.from && OpenFork(id, submitted, slot, addons, grammar, fork.from))
      return deferred ? std::vector<BatchEvent>{OpenedEvent(id)} : PrefillToFirstEvent(id);
    // Y2: a slot that last ran the other RoPE mode or a different AddonSet holds no state that this request may
    // resume: the open resets it, binds the mode/addons, then restores or prefills.
    LoopPassPool::ReclaimPlan loop_plan;
    auto plan_loop_reclaim = [&](int target_slot) {
      if (!loop_pool_) return;
      loop_plan = loop_pool_->PlanReclaim(target_slot, addons.loop_passes());
      if (loop_plan.status == LoopPassPool::Status::kImpossible)
        throw RecoverableOpenError("loop_passes exceeds available loop pass banks");
      if (loop_plan.status == LoopPassPool::Status::kBusy)
        throw RecoverableOpenError(kLoopBanksBusyMessage);
    };
    plan_loop_reclaim(slot);
    if (generations_[slot] == std::numeric_limits<uint64_t>::max())
      throw std::overflow_error("sequence slot generation limit reached; restart the worker");
    QsaOpenResult paged_open;
    double paged_restore_start = 0.0;
    struct PagedOpenGuard {
      QsaUnifiedKvController* pool = nullptr;
      int slot = -1;
      bool committed = false;
      void Release() {
        if (!committed && pool && slot >= 0) {
          try {
            pool->ReleaseSlot(slot, 0, /*keep_in_cache=*/false);
          } catch (...) {
          }
          pool = nullptr;
          slot = -1;
        }
      }
      ~PagedOpenGuard() { Release(); }
    } paged_guard;
    auto open_paged_slot = [&](int target_slot, const ServeRequest& req) {
      if (!kv_pool_) return;
      paged_restore_start = Clock();
      const auto img_spans = ToImageSpanDescs(req.images);
      const size_t max_safe_match = req.ids.size() > 1 ? req.ids.size() - 1 : 0;
      paged_open = kv_pool_->OpenRequest(id, target_slot, generations_[target_slot] + 1, req.tenant, req.ids,
                                         img_spans, req.cache_control, max_safe_match);
      if (!paged_open.ok) throw RecoverableOpenError(paged_open.error);
      paged_guard.pool = kv_pool_;
      paged_guard.slot = target_slot;
    };
    const bool pd_recv_ticket = cache_.pd_claim && !cache_.pd_export && !submitted.pd_ticket.empty();
    if (pd_recv_ticket) {
      // Check unified KV pool admission before claiming the single-use PD ticket so a kv_pool_busy
      // rejection leaves the ticket intact without evicting cold cached prefix pages before fallback.
      if (kv_pool_) {
        const auto check = kv_pool_->CanAdmitRequest(slot, submitted.ids.size());
        if (!check.ok) throw RecoverableOpenError(check.error);
      }
    } else {
      open_paged_slot(slot, submitted);
    }
    std::unique_ptr<ServeRequest> local;
    BatchCacheHooks::PdRestore pd_restore;
    if (cache_.pd_claim) {
      pd_restore = cache_.pd_claim(submitted);
      if (!pd_restore && !cache_.pd_export && !submitted.pd_ticket.empty()) {
        local = std::make_unique<ServeRequest>(submitted);
        local->pd_ticket.clear();
        local->cache_control = "auto";
        const int fallback_slot = FreeSlot(*local);
        if (fallback_slot != slot) {
          slot = fallback_slot;
          plan_loop_reclaim(slot);
          if (generations_[slot] == std::numeric_limits<uint64_t>::max())
            throw std::overflow_error("sequence slot generation limit reached; restart the worker");
        }
        open_paged_slot(slot, *local);
      } else if (pd_recv_ticket) {
        open_paged_slot(slot, submitted);
      }
    }
    const ServeRequest& request = local ? *local : submitted;
    const bool rope_change = slot_rope_[size_t(slot)] != request.rope;
    const bool addon_change = slot_addons_[size_t(slot)] != addons;
    const size_t plain_tokens = request.rope == RopeMode::Plain ? 0 : PlainStateTokens(request);
    auto state = std::make_unique<Request>(id, slot, ++generations_[slot], request, std::move(grammar));
    state->cold_plan = request.images.empty();
    state->fork_children = fork.children;
    std::optional<BatchResident> resident;
    const bool held = resident_[size_t(slot)].has_value();
    const std::vector<int> key = Key(request, request.ids);
    if (cache_.resume && !rope_change && !addon_change && Resumable(slot, request, key))
      resident = BatchResident{resident_[size_t(slot)]->key.size(), resident_[size_t(slot)]->replay,
                               resident_[size_t(slot)]->guarded};
    // frontier-copy: another slot's Frontier point that is longer than the host state and this slot's own point.
    // Exclude slots in loop_plan.victims: ReclaimLoopVictim wipes their checkpoints and detaches their loop banks
    // before CopyFrontier runs.
    const auto donor = resident ? std::nullopt : Donor(slot, request, key, loop_plan.victims);
    const auto point = resident || donor || rope_change || addon_change ? std::nullopt : Checkpoint(slot, request, key);
    const bool from_frontier = point && checkpoints_.At(slot, *point).kind == CheckpointKind::Frontier;
    // Where the prompt leaves the slot's previous tail, for the divergence line of a checkpoint resume.
    std::optional<std::pair<size_t, size_t>> left;
    if (point && resident_[size_t(slot)]) {
      const auto& tail = resident_[size_t(slot)]->key;
      const size_t limit = std::min(tail.size(), key.size());
      const size_t common = size_t(std::mismatch(tail.begin(), tail.begin() + std::ptrdiff_t(limit), key.begin()).first -
                                   tail.begin());
      if (common < tail.size()) left = {tail.size(), common};
    }
    // Start plan B1a: the nearest state of every tier, before this open writes the slot (the slot tails and points of
    // every slot of this tenant, then the host, lost and disk tiers of the hook).
    LedgerTiers ledger_tiers;
    const char* const point_kind = point ? CheckpointKindWord(checkpoints_.At(slot, *point).kind) : nullptr;
    if (cache_.ledger) {
      // A diagnostic must never stop a turn (L8, review): a failed allocation leaves the tiers empty.
      try {
        ledger_tiers = cache_.ledger(request);
      } catch (const std::bad_alloc&) {
        ledger_tiers = {};
      }
      for (int other = 0; other < slots_; ++other) {
        if (const auto& tail = resident_[size_t(other)]; tail && tail->tenant == request.tenant && tail->addons == addons) {
          const size_t shared = CommonTokens(tail->key, key);
          if (shared > ledger_tiers.slot.shared) ledger_tiers.slot = {shared, tail->key.size()};
        }
        checkpoints_.ForEach(other, [&](int, const SlotCheckpoint& saved) {
          if (saved.tenant != request.tenant || saved.addons != addons) return;
          const std::vector<int>& point_key = saved.key.empty() ? saved.hist : saved.key;
          const size_t shared = CommonTokens(point_key, key);
          if (shared > ledger_tiers.point.shared) ledger_tiers.point = {shared, point_key.size()};
        });
      }
    }
    const int slots_durable = cache_.durable ? SlotsDurable() : -1;
    // Part B (kv-fork): the tail that the release gives up, for the fork point after it.
    std::optional<Resident> released;
    if (held && cache_.fork_point && cache_.fork_floor) released = resident_[size_t(slot)];
    resident_[size_t(slot)].reset();  // this request writes the slot
    DeviceUpdate([&] {
      if (cache_.request) cache_.request(id);
      // The hold ends on every exit of this block, also on a throw (must cover victim reclaim releases too).
      if (cache_.hold) cache_.hold(&request);
      const struct Unhold {
        const BatchCacheHooks& hooks;
        ~Unhold() { if (hooks.hold) hooks.hold(nullptr); }
      } unhold{cache_};
      // Reclaim idle-resident loop pass banks from LRU victim slots before binding this slot.
      if (loop_pool_ && !loop_plan.victims.empty()) {
        for (const int victim : loop_plan.victims) ReclaimLoopVictim(victim);
      }
      engine_.SelectStream(slot);
      // a Frontier point that this open does not keep goes to the host before any write.
      GuardFrontiers(slot, request, resident, point);
      // HIGH-2: a resume from the slot's own Frontier point leaves the slot's tail, which the prompt does not repeat.
      if (held && from_frontier && cache_.drop) cache_.drop(slot);
      else if (held && cache_.release) {
        cache_.release(slot, resident.has_value());
        if (released) GuardForkPoint(slot, request, resident, point, *released);
      }
      if (loop_pool_) {
        const bool keep_same = (resident.has_value() || point.has_value()) && !addon_change;
        const auto bound = loop_pool_->BindSlot(slot, addons.loop_passes(), keep_same);
        if (!bound.reused) {
          if constexpr (requires { engine_.BindSlotLoopBanks(slot, bound.attached); })
            engine_.BindSlotLoopBanks(slot, bound.attached);
        }
      }
      if (!resident && !point) {
        if (cache_.overwrite) cache_.overwrite(slot);
        engine_.Reset();
      }
      BindSlotModes(slot, addons, request.rope);
      if (request.rope != RopeMode::Plain) ++rope_counters_.yarn_opens;
      Request& owned = *state;
      active_.emplace(id, std::move(state));
      if (cache_.drained) owned.handover_drain_s = cache_.drained();
      owned.slots_durable = slots_durable;
      if (kv_pool_) {
        if (pd_restore) {
          const double start = Clock();
          const BatchRestore hit = pd_restore(owned.options);
          if (hit.pd_outputs) owned.end_outputs = std::move(hit.pd_outputs);
          owned.cached = owned.cursor = hit.tokens;
          owned.cache_shared = hit.shared;
          owned.restore = Clock() - start;
        } else if (paged_open.matched_tokens > 0) {
          kv_pool_->RestoreSlotRecurrentCheckpoint(slot);
          if constexpr (requires { engine_.RestorePagedPrefixState(slot, std::span<const int>{}); }) {
            engine_.RestorePagedPrefixState(slot, std::span<const int>(owned.options.ids.data(), paged_open.matched_tokens));
          }
          owned.cached = owned.cursor = paged_open.matched_tokens;
          owned.cache_shared = true;
          owned.restore = Clock() - paged_restore_start;
        }
      } else if (cache_.restore) {
        const double start = Clock();
        BatchRestore hit;
        if (point) {
          const SlotCheckpoint& saved = checkpoints_.At(slot, *point);
          cache_.checkpoint_load(slot, *point, saved);
          if (saved.kind == CheckpointKind::Frontier) {
            // A host frontier hit at the same position (MEDIUM-1): no head forward; merged launches, captures and
            // no Start point, as after that hit.
            hit = BatchRestore{saved.hist.size()};
            checkpoints_.Confirm(slot, *point);
          } else {
            owned.grid_point = saved.kind == CheckpointKind::Grid;
            // a prompt-state point (End or Pre) with no pending GDN rows resumes as a cold prefill does:
            // bulk rows, no small-row head. On a core-part cut that was exact already (fix1). Off the cut the GDN
            // scan carries its lazy scale (gdn-split-inv), so a point is exact where the QSA union tiles keep their
            // 4-row grid and more than 8 rows follow (fewer run the small-row kernels).
            owned.core_point = (saved.kind == CheckpointKind::End || saved.kind == CheckpointKind::Pre) &&
                               saved.replay == 0 && BulkResumes(saved.hist.size(), owned.options.ids.size());
            hit = BatchRestore{saved.hist.size(), false, saved.replay, true, false, saved.guarded};
            // Fix A: the End point of this prompt (Best gives a point of the prompt's length only then).
            if (saved.hist.size() == owned.options.ids.size() && ResumesWhole(saved)) owned.end_outputs = saved.outputs;
          }
        } else {
          if (donor) hit = CopyFrontier(slot, owned.options, *donor);
          owned.frontier_copy = hit.tokens > 0;
          if (pd_restore) hit = pd_restore(owned.options);
          else if (!owned.frontier_copy)
            hit = resident ? cache_.resume(owned.options, *resident) : cache_.restore(owned.options);
        }
        // A host restore resets the stream itself; a miss after all must not keep the old slot state.
        if (resident && !hit.slot && !hit.tokens) {
          if (cache_.overwrite) cache_.overwrite(slot);
          engine_.Reset();
        }
        if (hit.slot && (!resident || hit.tokens != resident->length || !hit.tail))
          throw std::logic_error("slot resume must keep the resident tail");
        // Only a slot or checkpoint resume keeps the slot's rows (below the restored length).
        checkpoints_.Keep(slot, hit.slot || point ? hit.tokens : 0);
        owned.from_checkpoint = point.has_value();
        // Twin prompts: a cold open or a frontier restore (host, disk, slot point or copy) of a text prompt runs the
        // cold plan from here, and so does a resume from an End or Pre point that holds a cold state (as a core point,
        // or as the whole prompt). A tail, a Start or Grid point does not count.
        if (point && checkpoints_.At(slot, *point).kind != CheckpointKind::Frontier) {
          const SlotCheckpoint& saved = checkpoints_.At(slot, *point);
          owned.cold_plan = owned.cold_plan && saved.cold && saved.replay == 0 &&
                            (owned.core_point || owned.end_outputs != nullptr);
        } else {
          // A Frontier point of this slot or a copy of another slot's: only a cold point keeps the plan.
          const bool frontier_cold = point ? checkpoints_.At(slot, *point).cold
                                           : !owned.frontier_copy || checkpoints_.At(donor->first, donor->second).cold;
          owned.cold_plan = owned.cold_plan && !hit.tail && hit.replay == 0 && frontier_cold;
        }
        if (left && left->second > hit.tokens && cache_.diverged)
          cache_.diverged(owned.options.ids.size(), hit.tokens, left->first, left->second);
        if (hit.pd_outputs) owned.end_outputs = std::move(hit.pd_outputs);
        owned.cached = owned.cursor = hit.tokens;
        owned.cache_shared = hit.shared;
        owned.replay = hit.replay;
        owned.from_tail = hit.tail;
        owned.slot_resume = hit.slot;
        owned.tail_guarded = hit.tail && hit.guarded;
        owned.tail_replay = hit.tail ? hit.replay : 0;
        // An earlier change: the miss cause and the state nearest to the prompt, and the tier that served this open.
        owned.diag = hit.diag;
        if (hit.tokens) owned.diag.miss = "none";
        else if (!owned.diag.miss) owned.diag.miss = "unknown";
        // An earlier change: the open asks the slot tier first; the restore hook counts the host and disk tiers.
        const bool slot_served = point || donor || hit.slot || owned.frontier_copy;
        if (cache_.slot_served) cache_.slot_served(slot_served ? hit.tokens : 0);
        // Start plan B1a: what the open used, and the verdict against the best state of any tier.
        if (cache_.ledger) {
          const char* tier = "none";
          const char* kind = "none";
          if (hit.tokens) {
            if (point) tier = "point", kind = point_kind;
            else if (owned.frontier_copy) tier = "point", kind = "frontier";
            else if (hit.slot) tier = "slot", kind = "tail";
            else if (hit.tier == BatchCacheTier::Disk) tier = "disk", kind = hit.tail ? "tail" : "frontier";
            else tier = hit.shared ? "block" : "host", kind = hit.tail ? "tail" : "frontier";
          }
          owned.ledger_tiers = ledger_tiers;
          owned.ledger = LedgerVerdict(ledger_tiers, owned.options.ids.size(), hit.tokens, tier, kind);
          owned.ledger_set = true;
        }
        // The slot keeps the copied state as its own Frontier point: the host holds no copy of it (frontier-copy.md).
        if (owned.frontier_copy) KeepFrontier(owned);
        owned.restore = Clock() - start;
        if (request.rope != RopeMode::Plain && !owned.cached && plain_tokens) {
          ++rope_counters_.crossings;
          rope_counters_.crossing_tokens += plain_tokens;
        }
        // The last prompt row must run here: it produces the first token's logits. Fix A: an End point with outputs
        // holds that row's results.
        if (owned.cached >= owned.options.ids.size() && !(owned.end_outputs && owned.cached == owned.options.ids.size()))
          throw std::logic_error("prefix cache restored the whole prompt");
        owned.end_resumed = owned.end_outputs != nullptr;
        if (owned.end_resumed && cache_.end_resumed) cache_.end_resumed(slot, owned.cached);
        // A turn that starts on a tail can be retried or edited from here (an End resume is that point already).
        if (hit.tail && hit.tokens && !owned.end_outputs)
          SaveCheckpoint(owned, CheckpointKind::Start, hit.replay, owned.tail_guarded);
      }
      // On the selected slot, before any hook can select another stream.
      if (cache_.expect && CanSaveTail(owned.options))
        cache_.expect(owned.options, slot, owned.options.ids.size() +
                                           std::min(size_t(std::max(owned.options.max_tokens, 0)), kTailExpectRows));
      // Every open rebinds, so a text request never sees a previous request's images. The encoder work waits
      // for this request's prefill commands, so peers decode between its slices.
      BindRequestImages(owned);
      if (owned.spec) spec_.open(id, slot, owned.options, owned.cached);
    });
    paged_guard.committed = true;
    return deferred ? std::vector<BatchEvent>{OpenedEvent(id)} : PrefillToFirstEvent(id);
  }

  // Lets a held request decode on to its max_tokens. No row runs.
  void ReleaseHold(uint64_t id) {
    SettlePrompt();
    RequireHealthy();
    Request& state = HeldRequest(id);
    state.held = false;
    state.pause_at = 0;
    state.output.clear();
  }

  // Continues a held request in its slot with `request`, whose tokens are the prompt, the output so far, and more. The
  // live rows are those of a finished turn that the next prompt repeats (session replay), so the prefill of the other
  // rows starts as after a slot resume. The last output token has no row yet, so at least two rows are left to run.
  // Every refusal (RecoverableOpenError) comes before the first state change: the request stays held.
  std::vector<BatchEvent> Append(uint64_t id, const ServeRequest& request) {
    SettlePrompt();
    RequireHealthy();
    const Request& old = HeldRequest(id);
    const int slot = old.slot;
    const uint64_t generation = old.generation;
    const size_t prompt = old.options.ids.size(), live = prompt + old.count - 1;
    CheckAppend(old, request);
    ValidateRequest(request);
    if (!RequestFitsContext(request.ids.size(), request.max_tokens, contexts_[size_t(slot)]))
      throw RecoverableOpenError("append exceeds the context of the held slot");
    auto grammar = OpenConstraint(request);
    engine_.SelectStream(slot);
    if constexpr (requires { engine_.Length(); })
      if (size_t(engine_.Length()) != live) throw RecoverableOpenError("the held slot has rows after its last token");
    const int replay = old.spec && spec_.replay ? spec_.replay(id) : 0;
    const bool guarded = old.options.cache_tail == "guard", spec = old.spec;
    auto state = std::make_unique<Request>(id, slot, generation, request, std::move(grammar));
    state->cached = state->cursor = live;
    state->replay = state->tail_replay = replay;
    state->from_tail = true;
    state->append_bulk = (replay == 0);
    state->slot_resume = state->header_tried = true;
    state->cold_plan = false;
    state->tail_guarded = guarded;
    state->owner = --append_owner_;
    state->diag.miss = "none";
    const bool grown = DeviceUpdate([&] {
      if (kv_pool_ && !kv_pool_->ExtendPrompt(slot, std::span<const int>(request.ids).subspan(live))) return false;
      // The pool files the pages of the slot under the tenant of its open. The answer of a routed thought has another.
      if (kv_pool_ && request.tenant != old.options.tenant) kv_pool_->StopSharing(slot);
      if (cache_.request) cache_.request(id);
      Request& owned = *state;
      active_.at(id) = std::move(state);
      if (cache_.expect && CanSaveTail(owned.options))
        cache_.expect(owned.options, slot, owned.options.ids.size() +
                                           std::min(size_t(std::max(owned.options.max_tokens, 0)), kTailExpectRows));
      if constexpr (requires { engine_.BindImages(engine_.ActiveSequence(), owned.options.images, size_t{0}, true); }) {
        owned.vision = engine_.BindImages(engine_.ActiveSequence(), owned.options.images, live, true);
        owned.vision_slices = engine_.VisionSlicesLeft(engine_.ActiveSequence());
      }
      if (spec && owned.spec && spec_.extend) {
        spec_.extend(id, slot, owned.options, live);
      } else {
        if (spec) spec_.close(id);
        if (owned.spec) spec_.open(id, slot, owned.options, live);
      }
      return true;
    });
    if (!grown) throw RecoverableOpenError("kv_pool_busy: unified KV pool active pages full");
    BatchEvent opened{id, generation, {}, false, false, request.ids.size()};
    opened.slot_context = contexts_[size_t(slot)];
    opened.cached_tokens = live;
    return {opened};
  }

  // every Frontier point as (slot, buffer index, point), the longest of each slot first. A stopping engine
  // writes them to disk before the held tails (BatchPrefixCache::FlushToDisk).
  std::vector<std::tuple<int, int, SlotCheckpoint>> FrontierPoints() const {
    std::vector<std::tuple<int, int, SlotCheckpoint>> points;
    for (int slot = 0; slot < slots_; ++slot)
      for (const int index : checkpoints_.Frontiers(slot)) points.emplace_back(slot, index, checkpoints_.At(slot, index));
    return points;
  }

  // The disk tier: start the read of a disk state for `request` before its open, so the open restores from memory
  // and the device worker never waits for the disk. Reads no device state and changes no slot.
  BatchStage Stage(const ServeRequest& request, size_t position = 0, bool read = true, uint64_t job = 0) const {
    RequireHealthy();
    if (!cache_.stage || request.ids.size() < 2) return {};
    if (!request.pd_ticket.empty()) {
      if (!cache_.pd_skip_stage || request.cache_control != "refresh" ||
          cache_.pd_skip_stage(request, position == 0 && read)) return {};
      // Mirror Open on a missing claim. The ordinary scheduler polls this
      // asynchronous disk read without holding up other decode work.
      ServeRequest retry = request;
      retry.pd_ticket.clear();
      retry.cache_control = "auto";
      return Stage(retry, position, read, job);
    }
    if (request.cache_control != "auto") return {};
    const std::vector<int> key = Key(request, request.ids);
    size_t floor = 0;
    for (int slot = 0; slot < slots_; ++slot) {
      if (Resumable(slot, request, key)) floor = std::max(floor, resident_[size_t(slot)]->key.size());
      if (cache_.checkpoint_load)
        if (const auto best = BestPoint(slot, request, key)) floor = std::max(floor, checkpoints_.At(slot, *best).hist.size());
    }
    // The slots' keys, made only when a read must evict: the held states and the running requests' prompts.
    std::optional<std::vector<std::vector<int>>> slot_keys;
    const auto in_slot = [&](std::span<const int> prefix) {
      if (!slot_keys) {
        slot_keys.emplace();
        for (const auto& held : resident_) if (held) slot_keys->push_back(held->key);
        for (const auto& [id, state] : active_) slot_keys->push_back(Key(state->options, state->options.ids));
      }
      return std::any_of(slot_keys->begin(), slot_keys->end(), [&](const std::vector<int>& held) {
        return prefix.size() <= held.size() && std::equal(prefix.begin(), prefix.end(), held.begin());
      });
    };
    return cache_.stage(request, floor, BatchStageQueue{position, read, in_slot, job});
  }

  // Interleaved prefill: verify passes for `decoders` run between the layers of a bulk
  // chunk, every `every` layers; `part` receives each pass's events, tail saves done, before the chunk continues.
  // Decoders that finish drop out of later passes. A small-row chunk runs no pass.
  using PartSink = std::function<void(std::vector<BatchEvent>)>;
  std::vector<BatchEvent> Prefill(uint64_t id, const std::vector<uint64_t>& decoders = {}, int every = 0,
                                  const PartSink& part = {}) {
    SettlePrompt();
    RequireHealthy();
    if (!active_.contains(id) || active_.at(id)->last >= 0)
      throw std::invalid_argument("request is not waiting for prefill");
    if (!decoders.empty()) {
      if (every <= 0 || !part) throw std::invalid_argument("interleaved prefill needs a layer interval and a sink");
      if (std::find(decoders.begin(), decoders.end(), id) != decoders.end())
        throw std::invalid_argument("interleaved prefill cannot decode its own request");
      CheckVerify(decoders);
    }
    // The next image's pixels are read and checked on the host before any device work, outside DeviceUpdate: a file
    // that changed after the open ends only this request, and the session stays healthy (review F1).
    prefill_cursor_.reset();  // a command that ends early (below) names no cursor
    prefill_restored_ = 0;
    if constexpr (requires { engine_.PrepareVisionPixels(engine_.ActiveSequence()); }) {
      const Request& waiting = *active_.at(id);
      engine_.SelectStream(waiting.slot);
      // The longest chunk this command can run (a merged bulk launch, below, can pass the grid); a head chunk is
      // shorter, so at most it reads one chunk early.
      const size_t step = size_t(engine_.PrefillRows() > 0
                                     ? std::max(engine_.PrefillRows(), EngineLaunchRows(engine_) + EngineJoinRows(engine_))
                                     : kMaxRows);
      const size_t end = waiting.cursor + std::min(step, waiting.options.ids.size() - waiting.cursor);
      try {
        if (engine_.VisionSlicesBefore(engine_.ActiveSequence(), end) > 0)
          engine_.PrepareVisionPixels(engine_.ActiveSequence());
      }
      catch (const std::runtime_error& error) { return FailRequest(id, error.what()); }
      // The host buffer of one image (up to 12 MB) is the only allocation here; no state changed.
      catch (const std::bad_alloc&) { return FailRequest(id, ImageBufferError()); }
    }
    bool prefill_aborted = false;
    PrefillBetween between{every, [&] {
      std::vector<uint64_t> live;
      for (const uint64_t decoder : decoders)
        if (active_.contains(decoder) && !active_.at(decoder)->held) live.push_back(decoder);
      if (live.empty()) return;
      auto events = VerifyEvents(live, CheckVerify(live));
      SaveTails(&events);
      part(std::move(events));
      if (!active_.contains(id)) {
        prefill_aborted = true;
        return;
      }
      const auto& prompt = *active_.at(id);
      BindRoute(prompt, prompt.PromptPhase(prompt.cursor));
    }, &prefill_aborted};
    std::function<void()> send;
    auto events = DeviceUpdate([&]() -> std::vector<BatchEvent> {
    Request& state = *active_.at(id);
    engine_.SelectStream(state.slot);
    prefill_cursor_.reset();
    prefill_restored_ = 0;
    if (state.end_outputs) return ResumeEnd(state);
    // Header point: a cold request takes the shared header from the slot that holds it, before its first launch.
    // Twin prompts first: the End or Pre point of another slot's prompt with the same first rows (TwinCopy).
    if (!state.header_tried && state.cursor == 0) {
      state.header_tried = true;
      const size_t before = state.cached;
      // A longer cold Frontier point of another slot goes before a twin point.
      const auto twin = TwinDonor(state);
      const size_t twin_rows = twin ? checkpoints_.At(twin->first, twin->second).hist.size() : 0;
      if (state.cached == 0 && !SharedFrontierCopy(state, twin_rows) && !TwinCopy(state)) HeaderCopy(state);
      prefill_restored_ = state.cached - before;
      if (state.end_outputs) return ResumeEnd(state);
    }
    const int prefill = engine_.PrefillRows();
    const int step = prefill > 0 ? prefill : kMaxRows;
    const auto& ids = state.options.ids;
    // A restored tail first runs one small-row Forward (with its pending GDN rows, if any), as serial RunPrompt does.
    const int replay = state.replay;
    // A Grid checkpoint is a chunk end of a replayed turn, after its head: the resume continues that turn's chunk
    // schedule, so it gives the same rows. A second head would shift every later chunk end.
    // an End or Pre point on a core-part cut holds a bulk prompt state. It starts no head: the first 8 rows
    // would run the decode-path kernels, which no cold prefill does (extend-dump: bitwise equal to cold at s = 4,096
    // and 8,192 without it). A tail (session replay) keeps its head: its pending GDN rows depend on the spec and
    // packing schedule, so they must not choose the path.
    const bool head =
        replay || (state.from_tail && !state.append_bulk && state.cursor == state.cached && !state.grid_point &&
                   !state.core_point);
    const bool bulk = prefill > 0 && !head;
    int rows = int(std::min<size_t>(head ? std::min(step, kMaxRows) : step, ids.size() - state.cursor));
    // a core-point resume runs grid chunks from its point (no merge: it is a tail), so its
    // last piece can have 8 rows or fewer, which run the small-row kernels where cold runs bulk rows. That piece joins
    // this chunk when the launch buffers hold it; else this chunk ends a multiple of the QSA tile rows earlier.
    if (bulk && state.core_point) {
      // the launches end where the cold plan's bulk rows end (BulkEnd), also from a point off the grid, so a
      // small-row tail of the cold plan runs alone here too. This holds with exact resume off as well: a resume from
      // an End or Pre point 2,048 rows off the grid (6,144, then 8,196 rows) ran the tail as bulk rows.
      const size_t end = BulkEnd(ids.size());
      if (state.cursor < end) rows = int(std::min(size_t(rows), end - state.cursor));
      const size_t rest = state.cursor < end ? end - state.cursor - size_t(rows) : 0;
      // F3: when the cold plan of this prompt ends in the same small-row tail (the prompt is 4,096 k + rest rows), the
      // tail stays small-row here too: joining it would run it as bulk rows where cold runs the small-row kernels.
      const bool cold_small_tail = end == ids.size() && ids.size() % size_t(step) == rest;
      if (rest > 0 && rest <= size_t(kMaxRows) && !cold_small_tail) {
        const int cut = kQsaUnionTileRows * int((size_t(kMaxRows) + 1 - rest + kQsaUnionTileRows - 1) / kQsaUnionTileRows);
        if (size_t(rows) + rest <= size_t(std::max(step, EngineLaunchRows(engine_) + EngineJoinRows(engine_))))
          rows += int(rest);
        else if (rows - cut > kMaxRows)  // chunks of 16 rows or fewer (test engines) keep their plan
          rows -= cut;
      }
    }
    std::optional<JoinedLaunch> joined;
    bool capture_cut = true;  // row 6: false when this launch ends at its capture point (SplitAtCapture)
    size_t pre = bulk && !state.pre_done ? PreEndPoint(state, step) : 0;
    const size_t margin = bulk && !state.pre_done ? PreMarginPoint(state, step) : 0;
    const size_t header = bulk && !state.pre_done ? HeaderPoint(state, step) : 0;
    // The rows of this launch, and its joins, with `point` as a stop (0: none).
    const auto plan = [&](size_t point) {
      int planned = rows;
      std::optional<JoinedLaunch> join_plan;
      // Whole grid chunks merge into one launch when no capture point falls between them and the launch ends before
      // the MTP warm-up rows; a replayed turn keeps the grid (it saves a slot checkpoint at each chunk end). With
      // decoders waiting the grid stays: a merged layer is longer, so the decode gap grows (3 x 32K, interleave 10:
      // 0.75 s against 0.65 s) and the extra passes cancel the launch gain (TTFT 27.1 s against 27.0 s).
      if (bulk && (!state.from_tail || state.append_bulk) && decoders.empty() && EngineLaunchRows(engine_) > step &&
          (!cache_.capture || cache_.next_capture || state.append_bulk)) {
        size_t stop = (cache_.capture && !state.from_tail) ? cache_.next_capture(state.options, state.cursor) : SIZE_MAX;
        if (state.spec) {
          const size_t warm = DraftWarmupStart(ids.size(), state.options.mtp_prefix);
          stop = std::min(stop, PrefillWarmupStop(state.options.mtp_prefix, step, warm));
        }
        if (point && point > state.cursor) stop = std::min(stop, point);
        planned = PrefillLaunchRows(state.cursor, ids.size(), step, EngineLaunchRows(engine_), stop);
        // x4-tail: with join rows the prompt's last partial chunk joins the launch before it, and a launch may pass
        // one capture point (the cut). The engine gets the spec right before the launch (below).
        // Fix B: a join that reaches over the Pre point is dropped (the plain launch above ends at the point), and no
        // launch from the point on joins: the plan without joins has no ledger off the grid.
        if (EngineJoinRows(engine_) > 0 && !(point && state.cursor >= point)) {
          auto join = JoinLaunch(state, step, capture_cut && !state.from_tail);
          if (!(point > state.cursor && point < state.cursor + size_t(join.rows))) {
            planned = join.rows;
            join_plan = std::move(join);
          }
        }
      }
      // Fix B: the chunk that holds the Pre point ends there (a launch never passes it, above).
      if (point > state.cursor && point < state.cursor + size_t(planned)) planned = int(point - state.cursor);
      return std::pair{planned, std::move(join_plan)};
    };
    // the cut buffer saves the Pre point inside the launch that holds it, so the launch
    // does not end there (no extra launch of 9 to 12 rows). The launch is the one without a Pre point: the default
    // path's rows, plus a cut (PrefillPreCutValid keeps their bits).
    // Save points: a launch takes one cut. The header point wins a launch that holds it, unless a later launch holds
    // the end Pre point (the End save would then evict the header point from its two buffers, so the cut is not made).
    // The end Pre point is the margin point if it can be a cut, else the 9 to 12 row point of lever 2 (above).
    bool pre_cut = false, header_cut = false;
    if ((pre > state.cursor || margin > state.cursor || header > state.cursor) && PreCutReady(state, decoders.empty())) {
      auto [planned, join_plan] = plan(0);
      // Row 6: the frontier cut of this launch would take the cut of the end Pre point after it. The launch ends at
      // the frontier instead (the plan without the capture cut), and the next launch cuts at the Pre point.
      if (join_plan && SplitAtCapture(join_plan->cut, state.cursor + size_t(planned),
                                       margin > state.cursor ? margin : pre)) {
        capture_cut = false;
        std::tie(planned, join_plan) = plan(0);
      }
      const size_t launch_end = state.cursor + size_t(planned);
      const auto cuttable = [&](size_t at) {
        return at > state.cursor && at < launch_end && at % size_t(step) && !(join_plan && join_plan->cut) &&
               PrefillPreCutValid(state.cursor, planned, int(at - state.cursor), NumericsExact());
      };
      size_t cut = 0;
      if (cuttable(header) && std::max(margin, pre) < launch_end) {
        cut = header;
        header_cut = true;
      } else {
        for (size_t at = margin; at > state.cursor && margin - at <= kPreMarginSlack && !cut; at -= size_t(kQsaUnionTileRows))
          if (cuttable(at)) cut = at;
        if (!cut && cuttable(pre)) cut = pre;
      }
      if (cut) {
        rows = planned;
        joined = join_plan ? std::move(*join_plan) : JoinedLaunch{planned};
        joined->cut = cut;
        joined->cut_window = PreCutWindow(state, step, cut);
        joined->spec.cut = int(cut - state.cursor);
        joined->spec.pre = true;
        joined->spec.start = state.cursor;
        pre_cut = true;
      }
    }
    if (!pre_cut) {
      if (pre && PreEndExact(state, step)) pre = 0;
      std::tie(rows, joined) = plan(pre);
    }
    // A continuation can replay an earlier thinking prefix. Never join across its router boundary.
    const auto phase = state.PromptPhase(state.cursor);
    const int width = state.Route(phase).first;
    const int end = state.options.think_moe_end;
    const int phase_rows = [&]() -> int {
      if constexpr (requires { engine_.PhaseMoePrefillRows(width); }) {
        const int cap = engine_.PhaseMoePrefillRows(width);
        if (cap > 0) return cap;
      }
      return kPhaseMoePrefillRows;
    }();
    int limit = width && width != kTopK ? phase_rows : rows;
    if (width != kTopK && end > int64_t(state.cursor)) limit = std::min(limit, end - int(state.cursor));
    if (limit < rows) {
      rows = limit;
      joined.reset();
      pre_cut = header_cut = false;
    }
    // Unified paged KV pool: cut on a 64-token page boundary for a shared prefix or a non-page-aligned
    // prompt tail so SaveRecurrentCheckpointAt persists a reusable GDN checkpoint before the final tail.
    // Skip under CRUCIBLE_EXACT=1 so GDN materialization stays strictly on the cold anchor grid.
    if (kv_pool_ && bulk && state.options.cache_control == "auto" && !NumericsExact()) {
      const int cut_rows = PagedPrefillCut(
          state.cursor, rows, ids.size(), state.options.shared_prefix_tokens, state.options.images,
          state.options.cache_breakpoints, prefill_checkpoint_interval_, state.options.cache_control, NumericsExact());
      if (cut_rows < rows) {
        rows = cut_rows;
        joined.reset();
        pre_cut = header_cut = false;
      }
    }
    BindRoute(state, phase);
    const bool final = state.cursor + rows == ids.size();
    // The images that this chunk reads get their encoder slices first, one slice per command, so peers decode
    // between them; the embeddings of images behind the cursor are freed after the chunk.
    if constexpr (requires { engine_.VisionSlicesBefore(engine_.ActiveSequence(), size_t{0}); })
      if (engine_.VisionSlicesBefore(engine_.ActiveSequence(), state.cursor + size_t(rows)) > 0) {
        state.vision += engine_.EncodeVisionSlice(engine_.ActiveSequence());
        return {};
      }
    // The launch runs now: only here does the request take the cut. An encoder slice above ran no launch, and the
    // retry must take the same cut again (review, Oct 27: the flag was set before that return, so the retry saw a
    // request that had already taken its cut and saved no Pre point at all).
    if (pre_cut) {
      state.pre_done = true;
      // The request takes no other Pre point, so the old one is not saved either. A launch can end at the old Pre
      // point: saving it would take the second general buffer, and the End save then evicts the cut point (the older
      // one). The cut point is the better one: the End point is exact for an identical prompt, so the Pre point is
      // for a later turn, and the cut is nearer to where such a turn diverges.
      pre = 0;
    }
    const double start = Clock();
    const int keep = !state.spec ? rows : spec_.stacks ? spec_.stacks(id, state.cursor, rows) : 0;
    // The PLE rows of the next two chunks start their disk reads now (CRUCIBLE_PLE_HOST).
    if constexpr (requires { engine_.HintPle(ids, 0, 0); })
      if (bulk) engine_.HintPle(ids, state.cursor + rows, state.cursor + rows + 2 * size_t(step));
    if (joined) {
      if (joined->cut) {
        joined->spec.copies = cache_.cut_prepare(joined->cut, joined->cut_window);
        if (joined->spec.copies.empty()) throw std::logic_error("a prefill cut needs device copies");
      }
      if constexpr (requires { engine_.SetPrefillJoin(PrefillJoinSpec{}); }) engine_.SetPrefillJoin(joined->spec);
    }
    const auto prompt_hint = [&]() {
      if (!final) return crucible::HeadScreenHint::kGreedy;
      // The decoder draws from the entire saved row. Skip the shortlist pass
      // that CopyLogits would otherwise expand before the final MTP pairing.
      if (cache_.pd_export && state.options.pd_full_logits) return crucible::HeadScreenHint::kExact;
      if (cache_.checkpoint_save && state.options.cache_control != "bypass") return crucible::HeadScreenHint::kExact;
      return RequestHeadScreenHint(state);
    }();
    crucible::ScopedHeadScreenHint prompt_hs(engine_, prompt_hint);
    const auto output = bulk
        ? engine_.Prefill(ids.data() + state.cursor, rows, "", final, decoders.empty() ? nullptr : &between, keep)
        : engine_.Forward(ids.data() + state.cursor, rows, replay, rows);
    if (prefill_aborted || !active_.contains(id)) return {};
    state.replay = 0;
    // x4-tail: the frontier inside the launch is saved first, as the launch that ended there saved it.
    if (joined && joined->cut) {
      if (header_cut) SaveCutHeader(state, joined->cut);
      else if (joined->spec.pre) SaveCutPre(state, joined->cut);
      else SaveCut(state, joined->cut);
    }
    // A final chunk samples before the speculative hook: MTP pairing reuses the logits buffer, and serial
    // RunPrompt also reads the prompt logits before it pairs the MTP rows.
    if (final && output.empty()) throw std::runtime_error("engine returned no prompt prediction");
    const int row = bulk ? 0 : rows - 1;
    if (final) KeepForkOutputs(state, output.back(), row);
    // Fix A: the End point keeps the first token's greedy ID and logits row, copied before MTP pairing reuses the
    // buffer. The carry is the final chunk's MTP carry, which a speculative request warms before the End save.
    if (final && cache_.checkpoint_save && state.options.cache_control != "bypass")
      state.outputs = std::make_shared<const PromptOutputs>(PromptOutputs{
          output.back(), std::make_shared<const std::vector<float>>(engine_.CopyLogits(1, row)), state.spec});
    if (final && cache_.pd_export) {
      // Pairing can overwrite target logits. Retain the exact row first and
      // stop before First appends the emitted token to the pending draft pairs.
      auto scores = engine_.CopyLogits(1, row);
      if (state.spec) spec_.chunk(id, state.cursor, rows, bulk);
      send = cache_.pd_export(id, state.options, output.back(), std::move(scores));
      state.cursor += rows;
      prefill_cursor_ = state.cursor;
      if (kv_pool_) {
        kv_pool_->CanonicalizeCompleted(state.slot, state.cursor);
        if (state.cursor > 0 && state.cursor % kKvPageTokens == 0)
          kv_pool_->SaveRecurrentCheckpointAt(state.slot, state.cursor);
      }
      state.prefill += Clock() - start;
      return {};  // Router closes this request. Only the decoder may sample and publish.
    }
    const int token = final ? Sample(state, output.back(), row, state.SavedLogits()) : -1;
    // A first token that does not end its request is published before the rest of the prompt end:
    // SettlePrompt runs it before any later device work, in the old order. Outputs do not depend on drafts.
    if (final && !Ends(state, token)) {
      prompt_ends_.push_back(PromptEnd{id, state.cursor, rows, bulk, token, -1});
      state.cursor += rows;
      prefill_cursor_ = state.cursor;
      if (kv_pool_) {
        kv_pool_->CanonicalizeCompleted(state.slot, state.cursor);
        if (state.cursor > 0 && state.cursor % kKvPageTokens == 0)
          kv_pool_->SaveRecurrentCheckpointAt(state.slot, state.cursor);
      }
      // The MTP rows take token embeddings only (no image overlay), so the image rows go now.
      if constexpr (requires { engine_.ReleaseImageRows(engine_.ActiveSequence(), size_t{0}); })
        engine_.ReleaseImageRows(engine_.ActiveSequence(), state.cursor);
      state.prefill += Clock() - start;
      return Publish(id, token);
    }
    if (state.spec) spec_.chunk(id, state.cursor, rows, bulk);
    state.cursor += rows;
    prefill_cursor_ = state.cursor;
    if (kv_pool_) {
      kv_pool_->CanonicalizeCompleted(state.slot, state.cursor);
      if (state.cursor > 0 && state.cursor % kKvPageTokens == 0 && (final || !NumericsExact()))
        kv_pool_->SaveRecurrentCheckpointAt(state.slot, state.cursor);
    }
    if constexpr (requires { engine_.ReleaseImageRows(engine_.ActiveSequence(), size_t{0}); })
      engine_.ReleaseImageRows(engine_.ActiveSequence(), state.cursor);
    if (!final) {
      // A replayed turn saves no prompt frontiers (below), so its slot keeps the latest chunk boundary instead.
      // An exact-resume run from a core-grid point is no replayed turn: it saves its Pre point, not Grid points.
      if (state.from_tail && !(exact_resume_ && state.core_point)) SaveCheckpoint(state, CheckpointKind::Grid, 0, false);
      state.prefill += Clock() - start;
      // Fix B: the Pre point is not a grid point, so no host frontier or slot Frontier point is due there.
      if (state.cursor == pre) {
        if (SaveCheckpoint(state, CheckpointKind::Pre, 0, false) && cache_.pre_saved) cache_.pre_saved(state.slot, pre);
        // A point on the chunk grid (exact resume) is a grid frontier as well: the host capture below stays.
        if (pre % size_t(step)) return {};
      }
      // A replayed turn's rows follow a shifted chunk schedule, so its prompt frontiers are not default-path state.
      if (cache_.capture && !state.from_tail) {
        const double saved = Clock();
        const uint64_t tried = CacheAttempts();
        if (!KeepFrontier(state)) cache_.capture(state.options, state.cursor);
        NoteSave(tried, state.saved_tokens, state.refused);
        state.capture += Clock() - saved;
      }
      return {};
    }
    FinishPrompt(state, token);
    state.prefill += Clock() - start;
    return Publish(id, token);
    });
    if (send) {
      try {
        send();
      } catch (const std::exception& error) {
        std::fprintf(stderr, "pd_send failed: %s\n", error.what());
        prefill_cursor_.reset();
        if (cache_.pd_fenced && cache_.pd_fenced->load()) return FailRequest(id, "USB4 group fenced");
        return FailRequest(id, "PD transfer failed");
      }
    }
    return events;
  }

  // Multi-slot short-prefill batch: shares dense and MoE weight reads across >= 2 cold single-chunk short prompts
  // (<= 1024 tokens each, sum <= PrefillLaunchRows) while running per-slot PLE, QSA, GDN, and prefix-cache checks.
  // Any request that hits cache, needs vision, or is ineligible falls back cleanly to single-slot Prefill(id).
  std::vector<BatchEvent> PrefillBatch(const std::vector<uint64_t>& ids) {
    SettlePrompt();
    RequireHealthy();
    if (cache_.pd_export) throw std::invalid_argument("PD export requires single-request prefill");
    if (ids.empty() || ids.size() > size_t(slots_))
      throw std::invalid_argument("prefill_batch must contain one to sixteen active requests");
    std::set<uint64_t> unique;
    for (uint64_t id : ids) {
      if (!unique.insert(id).second || !active_.contains(id) || active_.at(id)->last >= 0)
        throw std::invalid_argument("prefill_batch contains a duplicate or non-prefilling request");
    }
    std::vector<BatchEvent> all_events;
    struct BatchKey {
      int ablate = 0;
      int route_k = 0;
      bool route_alpha = false;
      bool operator==(const BatchKey&) const = default;
    };
    struct BatchEntry {
      uint64_t id = 0;
      int rows = 0;
      bool predict = true;
      sampling::Phase phase = sampling::Phase::Output;
    };
    struct BatchBucket {
      BatchKey key;
      int budget = 0;
      int total_rows = 0;
      std::vector<BatchEntry> entries;
    };
    std::vector<BatchBucket> buckets;
    std::vector<uint64_t> fallback;
    constexpr size_t kShortPromptRows = 1024;
    const int prefill_budget = EngineLaunchRows(engine_);
    const bool engine_can_batch = [&]() -> bool {
      if constexpr (requires { engine_.CanPrefillBatch(); }) return engine_.CanPrefillBatch();
      else return false;
    }();
    // Phase 1: run per-slot prefix-cache copies first so twin/frontier/header hits are 100% preserved.
    // Return events from DeviceUpdate so SaveTails runs on any Phase 1 ResumeEnd done event.
    auto phase1_events = DeviceUpdate([&]() -> std::vector<BatchEvent> {
      std::vector<BatchEvent> phase1;
      for (uint64_t id : ids) {
        Request& state = *active_.at(id);
        engine_.SelectStream(state.slot);
        if (state.end_outputs) {
          auto ev = ResumeEnd(state);
          phase1.insert(phase1.end(), std::make_move_iterator(ev.begin()), std::make_move_iterator(ev.end()));
          continue;
        }
        if (!state.header_tried && state.cursor == 0) {
          state.header_tried = true;
          const auto twin = TwinDonor(state);
          const size_t twin_rows = twin ? checkpoints_.At(twin->first, twin->second).hist.size() : 0;
          if (state.cached == 0 && !SharedFrontierCopy(state, twin_rows) && !TwinCopy(state)) HeaderCopy(state);
          if (state.end_outputs) {
            auto ev = ResumeEnd(state);
            phase1.insert(phase1.end(), std::make_move_iterator(ev.begin()), std::make_move_iterator(ev.end()));
            continue;
          }
        }
        const size_t rem = state.options.ids.size() - state.cursor;
        bool has_vision = false;
        if constexpr (requires { engine_.VisionSlicesBefore(engine_.ActiveSequence(), size_t{0}); }) {
          has_vision = engine_.VisionSlicesBefore(engine_.ActiveSequence(), state.options.ids.size()) > 0;
        }
        const AddonSet addons = RequestAddons(state.options);
        const bool addons_ok = state.options.loop_passes == 0 && !addons.HasLoop() && !addons.HasLora() &&
                               !addons.HasSteer() && addons.ablate_id().empty();
        const auto phase = state.PromptPhase(state.cursor);
        const auto [route_k, route_alpha] = state.Route(phase);
        const int route_budget = [&]() -> int {
          if (route_k == 0 || route_k == kTopK) return prefill_budget;
          if constexpr (requires { engine_.PhaseMoePrefillRows(route_k); }) {
            const int cap = engine_.PhaseMoePrefillRows(route_k);
            if (cap > 0) return std::min(prefill_budget, cap);
          }
          return std::min(prefill_budget, kPhaseMoePrefillRows);
        }();
        int span_rows = int(std::min<size_t>(rem, kShortPromptRows + 1));
        bool predict = true;
        bool paged_cut = false;
        if (kv_pool_ && state.options.cache_control == "auto" && !NumericsExact()) {
          const int max_cut_probe = int(std::min<size_t>(rem, size_t(std::max(1, route_budget))));
          const int cut_rows = PagedPrefillCut(
              state.cursor, max_cut_probe, state.options.ids.size(),
              state.options.shared_prefix_tokens, state.options.images,
              state.options.cache_breakpoints, prefill_checkpoint_interval_,
              state.options.cache_control, NumericsExact());
          if (cut_rows < max_cut_probe) {
            span_rows = cut_rows;
            predict = false;
            paged_cut = true;
          }
        }
        const bool crosses_think_end =
            state.options.think_moe_top_k != 0 && state.options.think_moe_end > int64_t(state.cursor) &&
            state.options.think_moe_end < int64_t(state.cursor) + int64_t(span_rows);
        const bool eligible =
            engine_can_batch && prefill_budget > 0 && route_budget > 0 && addons_ok && !state.from_tail &&
            !crosses_think_end && !state.replay && !state.core_point && !has_vision &&
            span_rows > kMaxRows && size_t(span_rows) <= kShortPromptRows &&
            (!state.spec || bool(spec_.chunk_stacks)) &&
            (!cache_.capture || !cache_.next_capture ||
             cache_.next_capture(state.options, state.cursor) >= state.cursor + size_t(span_rows)) &&
            (predict || paged_cut);
        if (eligible) {
          const BatchKey key{addons.HasAblate() ? 1 : 0, route_k, route_alpha};
          auto it = std::find_if(buckets.begin(), buckets.end(),
                                 [&](const BatchBucket& b) { return b.key == key; });
          if (it == buckets.end()) {
            buckets.push_back(BatchBucket{key, route_budget, 0, {}});
            it = std::prev(buckets.end());
          }
          if (it->total_rows + span_rows <= it->budget) {
            it->entries.push_back(BatchEntry{id, span_rows, predict, phase});
            it->total_rows += span_rows;
          } else {
            fallback.push_back(id);
          }
        } else {
          fallback.push_back(id);
        }
      }
      return phase1;
    });
    all_events.insert(all_events.end(), std::make_move_iterator(phase1_events.begin()),
                      std::make_move_iterator(phase1_events.end()));
    std::vector<uint64_t> singletons;
    for (auto& bucket : buckets) {
      if (bucket.entries.size() < 2) {
        for (const auto& entry : bucket.entries) singletons.push_back(entry.id);
        bucket.entries.clear();
      }
    }
    if (!singletons.empty()) fallback.insert(fallback.begin(), singletons.begin(), singletons.end());
    for (const auto& bucket : buckets) {
      if (bucket.entries.size() < 2) continue;
      if constexpr (requires { typename E::PrefillSpan; }) {
        // Settle any deferred prompt_ends from an earlier bucket before PrefillBatch overwrites PrefillH.
        if (!prompt_ends_.empty()) SettlePrompt();
        std::vector<uint64_t> partial_fallback;
        auto run_batch = [&](auto& eng) -> std::vector<BatchEvent> {
          using Span = typename std::remove_reference_t<decltype(eng)>::PrefillSpan;
          const double start = Clock();
          std::vector<Span> spans;
          std::vector<int> offsets;
          spans.reserve(bucket.entries.size());
          offsets.reserve(bucket.entries.size());
          int off = 0;
          for (const auto& entry : bucket.entries) {
            const Request& state = *active_.at(entry.id);
            spans.push_back(Span{state.slot, state.options.ids.data() + state.cursor, entry.rows, entry.predict});
            offsets.push_back(off);
            off += entry.rows;
          }
          BindRoute(*active_.at(bucket.entries.front().id), bucket.entries.front().phase);
          const auto greedy = eng.PrefillBatch(spans);
          if (greedy.size() != bucket.entries.size())
            throw std::runtime_error("engine returned wrong prefill_batch width");
          // Sample all predicted spans before any MTP call can reuse logits_.
          std::vector<int> sampled(bucket.entries.size(), -1);
          std::vector<size_t> start_cursors(bucket.entries.size());
          for (size_t i = 0; i < bucket.entries.size(); ++i) {
            const auto& entry = bucket.entries[i];
            Request& state = *active_.at(entry.id);
            eng.SelectStream(state.slot);
            start_cursors[i] = state.cursor;
            if (!entry.predict) continue;
            if (cache_.checkpoint_save && state.options.cache_control != "bypass")
              state.outputs = std::make_shared<const PromptOutputs>(PromptOutputs{
                  greedy[i], std::make_shared<const std::vector<float>>(eng.CopyLogits(1, int(i))), state.spec});
            KeepForkOutputs(state, greedy[i], int(i));
            sampled[i] = Sample(state, greedy[i], int(i), state.SavedLogits());
          }
          const double elapsed = Clock() - start;
          int expected_decoders = 0;
          for (const auto& [aid, req] : active_)
            if (req->last >= 0) ++expected_decoders;
          for (size_t i = 0; i < bucket.entries.size(); ++i)
            if (bucket.entries[i].predict && !Ends(*active_.at(bucket.entries[i].id), sampled[i]))
              ++expected_decoders;
          std::vector<BatchEvent> events;
          for (size_t i = 0; i < bucket.entries.size(); ++i) {
            const auto& entry = bucket.entries[i];
            const uint64_t id = entry.id;
            Request& state = *active_.at(id);
            eng.SelectStream(state.slot);
            const int rows = spans[i].rows;
            state.cursor += size_t(rows);
            if (kv_pool_) {
              kv_pool_->CanonicalizeCompleted(state.slot, state.cursor);
              if (state.cursor > 0 && state.cursor % kKvPageTokens == 0 && (entry.predict || !NumericsExact()))
                kv_pool_->SaveRecurrentCheckpointAt(state.slot, state.cursor);
            }
            if constexpr (requires { eng.ReleaseImageRows(eng.ActiveSequence(), size_t{0}); })
              eng.ReleaseImageRows(eng.ActiveSequence(), state.cursor);
            state.prefill += elapsed;
            if (!entry.predict) {
              if (state.spec && !prompt_ends_.empty()) {
                SettlePromptInsideDevice(expected_decoders);
                eng.SelectStream(state.slot);
              }
              if (state.spec) spec_.chunk_stacks(id, start_cursors[i], rows, offsets[i], false);
              partial_fallback.push_back(id);
              continue;
            }
            const int token = sampled[i];
            if (!Ends(state, token)) {
              // Defer MTP warm-up and End checkpoint until SettlePrompt, after first tokens publish (TTFT).
              prompt_ends_.push_back(PromptEnd{id, start_cursors[i], rows, true, token, offsets[i]});
              auto pub = Publish(id, token);
              events.insert(events.end(), std::make_move_iterator(pub.begin()), std::make_move_iterator(pub.end()));
            } else {
              // Drain earlier deferred spans in ascending offset order before this span's chunk_stacks / MtpWarm
              // can overwrite PrefillH[0..pairs).
              if (state.spec && !prompt_ends_.empty()) {
                SettlePromptInsideDevice(expected_decoders);
                eng.SelectStream(state.slot);
              }
              if (state.spec) spec_.chunk_stacks(id, start_cursors[i], rows, offsets[i], false);
              FinishPrompt(state, token);
              auto pub = Publish(id, token);
              events.insert(events.end(), std::make_move_iterator(pub.begin()), std::make_move_iterator(pub.end()));
            }
          }
          return events;
        };
        auto batch_events = DeviceUpdate([&]() -> std::vector<BatchEvent> { return run_batch(engine_); });
        all_events.insert(all_events.end(), std::make_move_iterator(batch_events.begin()),
                          std::make_move_iterator(batch_events.end()));
        fallback.insert(fallback.end(), partial_fallback.begin(), partial_fallback.end());
      } else {
        for (const auto& entry : bucket.entries) fallback.push_back(entry.id);
      }
    }
    for (uint64_t id : fallback) {
      if (!active_.contains(id)) continue;
      auto ev = PrefillToFirstEvent(id);
      all_events.insert(all_events.end(), std::make_move_iterator(ev.begin()), std::make_move_iterator(ev.end()));
    }
    return all_events;
  }

  // The rest of a published prompt end: the final chunk's MTP warm-up, the draft start and the End
  // checkpoint. The serve loop calls it after each command's events; every command calls it first.
  void SettlePromptInsideDevice(int min_decoders = 0) {
    if (prompt_ends_.empty()) return;
    const auto ends = std::exchange(prompt_ends_, {});
    int active_decoders = 0;
    for (const auto& [id, req] : active_)
      if (req->last >= 0) ++active_decoders;
    // Skip sequential per-stream MtpWarm at C >= kArDecoders: prompts < 1024 tokens fall back to 8-row Mtp() loops
    // (~1.2 s stall across 12 streams); starting MTP fresh on step 1 eliminates the stall while keeping full batched drafting.
    const bool skip_batch_warm = wide_from_ > 0 && std::max(active_decoders, min_decoders) >= kArDecoders;
    for (const PromptEnd& end : ends) {
      if (!active_.contains(end.id)) continue;
      Request& state = *active_.at(end.id);
      const double start = Clock();
      engine_.SelectStream(state.slot);
      if (state.spec) {
        BindRoute(state, state.PromptPhase(end.start));
        if (end.batch_offset >= 0) spec_.chunk_stacks(end.id, end.start, end.rows, end.batch_offset, skip_batch_warm);
        else spec_.chunk(end.id, end.start, end.rows, end.bulk);
      }
      FinishPrompt(state, end.token);
      state.prefill += Clock() - start;
    }
  }
  void SettlePrompt() {
    if (prompt_ends_.empty()) return;
    DeviceUpdate([&] { SettlePromptInsideDevice(); });
  }
  // The serve loop's call after a command's boundary: the text of a failed prompt end (the session is then poisoned),
  // which the loop sends as an error event.
  std::optional<std::string> TrySettlePrompt() {
    try { SettlePrompt(); }
    // A FatalError exists only inside a C ABI call (runtime/fatal.h), where the CLI would have exited: the caller's C
    // layer maps it, so it must not become an error event.
    catch (const FatalError&) { throw; }
    catch (const std::exception& error) { return std::string(error.what()); }
    return std::nullopt;
  }

  std::vector<BatchEvent> Step(const std::vector<uint64_t>& ids) {
    SettlePrompt();
    RequireHealthy();
    if (ids.empty() || ids.size() > size_t(slots_))
      throw std::invalid_argument("batch step must contain one to sixteen active requests");
    std::set<uint64_t> unique;
    for (uint64_t id : ids) {
      if (!unique.insert(id).second || !active_.contains(id) || active_.at(id)->last < 0)
        throw std::invalid_argument("batch step contains a duplicate or inactive request");
      RequireNotHeld(id);
      if (active_.at(id)->spec && (!spec_.commit || !spec_.packed))
        throw std::invalid_argument("this worker decodes a speculative request only with spec_step");
    }
    return DeviceUpdate([&] {
    std::vector<BatchEvent> events;
    std::vector<uint64_t> batch;
    std::vector<int> tokens, slots;
    std::set<uint64_t> committed_ids;
    for (uint64_t id : ids) {
      if (!active_.contains(id)) continue;
      Request& state = *active_.at(id);
      if (!state.spec) continue;
      if (kv_pool_) kv_pool_->PrepareSlotForDecode(state.slot);
      engine_.SelectStream(state.slot);
      const double start = Clock();
      BindRoute(state);
      crucible::ScopedHeadScreenHint commit_hs(engine_, RequestHeadScreenHint(state));
      if (const auto greedy = spec_.commit(id, state.last)) {
        const int32_t committed_tok = state.last;
        const int token = Sample(state, *greedy, 0);
        spec_.packed({id}, {0}, {token});
        state.decode += Clock() - start;
        if (kv_pool_) {
          if (Ends(state, token) ||
              (state.options.grammar && state.options.grammar->DeadEnd() && token == state.options.grammar->StopToken())) {
            const auto one = Publish(id, token);
            events.insert(events.end(), one.begin(), one.end());
          } else {
            const auto cr = kv_pool_->CommitDecodeTokens(state.slot, std::span<const int32_t>(&committed_tok, 1));
            ApplyPausedSlots(cr.paused_slots, events);
            if (cr.outcome == QsaCommitOutcome::Ok) {
              if (CanSaveRecurrentCheckpoint(id, state.spec) &&
                  kv_pool_->SlotTokenCount(state.slot) % kKvPageTokens == 0) {
                kv_pool_->SaveRecurrentCheckpointAt(state.slot, kv_pool_->SlotTokenCount(state.slot));
              }
              const auto one = Publish(id, token);
              events.insert(events.end(), one.begin(), one.end());
            } else if (cr.outcome == QsaCommitOutcome::SingleSessionCeiling) {
              PublishPoolLimit(id, std::span<const int>(&token, 1), std::nullopt, events);
            }
          }
        } else {
          const auto one = Publish(id, token);
          events.insert(events.end(), one.begin(), one.end());
        }
        committed_ids.insert(id);
      }
    }
    for (uint64_t id : ids) {
      if (committed_ids.contains(id) || !active_.contains(id)) continue;
      Request& state = *active_.at(id);
      if (kv_pool_) kv_pool_->PrepareSlotForDecode(state.slot);
      batch.push_back(id);
      tokens.push_back(state.last);
      slots.push_back(state.slot);
    }
    if (batch.empty()) return events;
    std::map<uint64_t, int32_t> old_last;
    for (uint64_t id : batch) old_last[id] = active_.at(id)->last;
    const auto buckets = PlanStepBuckets(batch, addon_bucket_options_);
    std::map<int, uint64_t> slot_to_id;
    for (uint64_t id : batch) slot_to_id[active_.at(id)->slot] = id;
    std::map<uint64_t, int> sampled;
    std::map<uint64_t, double> elapsed_by_id;
    for (const AddonBucket& bucket : buckets) {
      std::vector<uint64_t> b_ids;
      std::vector<int> b_tokens, b_slots;
      b_ids.reserve(bucket.slot_ids.size());
      b_tokens.reserve(bucket.slot_ids.size());
      b_slots.reserve(bucket.slot_ids.size());
      for (int slot : bucket.slot_ids) {
        const uint64_t id = slot_to_id.at(slot);
        b_ids.push_back(id);
        b_tokens.push_back(active_.at(id)->last);
        b_slots.push_back(slot);
      }
      const double start = Clock();
      auto step_hint = crucible::HeadScreenHint::kGreedy;
      for (uint64_t bid : b_ids) step_hint = crucible::CombineHeadScreenHint(step_hint, RequestHeadScreenHint(*active_.at(bid)));
      crucible::ScopedHeadScreenHint step_hs(engine_, step_hint);
      BindRoute(*active_.at(b_ids.front()));
      const auto greedy = engine_.ForwardBatch(b_tokens, b_slots);
      if (greedy.size() != b_ids.size()) throw std::runtime_error("engine returned the wrong batch width");
      std::vector<int> output;
      output.reserve(b_ids.size());
      const auto packets = CollectBatchShortlistPackets(b_ids);
      for (size_t row = 0; row < b_ids.size(); ++row)
        output.push_back(Sample(*active_.at(b_ids[row]), greedy[row], int(row), nullptr, packets));
      // The draft catch-up reads the pass's rows, so it runs before any next bucket or publication can close a request.
      std::vector<uint64_t> spec_ids;
      std::vector<int> spec_rows, spec_tokens;
      for (size_t row = 0; row < b_ids.size(); ++row)
        if (active_.at(b_ids[row])->spec) {
          spec_ids.push_back(b_ids[row]); spec_rows.push_back(int(row)); spec_tokens.push_back(output[row]);
        }
      if (!spec_ids.empty()) spec_.packed(spec_ids, spec_rows, spec_tokens);
      const double elapsed = Clock() - start;
      for (size_t row = 0; row < b_ids.size(); ++row) {
        sampled[b_ids[row]] = output[row];
        elapsed_by_id[b_ids[row]] = elapsed;
      }
    }
    if (kv_pool_) {
      // Phase 2C: release naturally completing requests first so their pages become available to growing peers.
      std::vector<int> growing_slots;
      std::map<int, uint64_t> growing_slot_to_id;
      for (uint64_t id : batch) {
        if (!active_.contains(id)) continue;
        Request& state = *active_.at(id);
        const int tok = sampled.at(id);
        if (Ends(state, tok) || (state.options.grammar && state.options.grammar->DeadEnd() && tok == state.options.grammar->StopToken())) {
          state.decode += elapsed_by_id.at(id);
          const auto one = Publish(id, tok);
          events.insert(events.end(), one.begin(), one.end());
        } else {
          growing_slots.push_back(state.slot);
          growing_slot_to_id[state.slot] = id;
        }
      }
      const auto ordered_slots = kv_pool_->ActiveSlotsByAdmitOrder(growing_slots);
      for (const int slot : ordered_slots) {
        const uint64_t id = growing_slot_to_id.at(slot);
        if (!active_.contains(id)) continue;
        Request& state = *active_.at(id);
        state.decode += elapsed_by_id.at(id);
        const int32_t committed_tok = old_last.at(id);
        const auto cr = kv_pool_->CommitDecodeTokens(slot, std::span<const int32_t>(&committed_tok, 1));
        ApplyPausedSlots(cr.paused_slots, events);
        if (cr.outcome == QsaCommitOutcome::SelfPaused) continue;
        if (cr.outcome == QsaCommitOutcome::SingleSessionCeiling) {
          const int tok = sampled.at(id);
          PublishPoolLimit(id, std::span<const int>(&tok, 1), std::nullopt, events);
          continue;
        }
        if (CanSaveRecurrentCheckpoint(id, state.spec) && kv_pool_->SlotTokenCount(slot) % kKvPageTokens == 0)
          kv_pool_->SaveRecurrentCheckpointAt(slot, kv_pool_->SlotTokenCount(slot));
        const auto one = Publish(id, sampled.at(id));
        events.insert(events.end(), one.begin(), one.end());
      }
    } else {
      for (uint64_t id : batch) {
        active_.at(id)->decode += elapsed_by_id.at(id);
        const auto one = Publish(id, sampled.at(id));
        events.insert(events.end(), one.begin(), one.end());
      }
    }
    return events;
    });
  }

  // Rows of one packed verification pass (packed_rows_option.h): kMaxRows unless set. A fixed cap of 9 to 16 needs
  // an engine that runs such passes (Engine::MaxPassRows); else this refuses it. With wide_from > 0 (automatic),
  // a pass of fewer decoders uses kMaxRows, and the setting falls back to kMaxRows where a wide pass cannot run
  // (fewer slots than wide_from: then the engine is not asked, because its first MaxPassRows call builds the
  // 16-row plans). Speed only: the rows never change a request's output.
  void SetPassRows(int rows, int wide_from = 0) {
    static_assert(kMaxRows == 8 && kPackedRows == 32, "the messages name the limits");
    if (rows < kMaxRows || rows > kPackedRows || wide_from < 0) throw std::invalid_argument("packed verify rows must be 8 to 32");
    int engine_max = kPackedRows;
    if (wide_from && rows > kMaxRows) {
      if (slots_ < wide_from) {
        rows = kMaxRows;
      } else {
        engine_max = engine_.MaxPassRows();
        if (engine_max < rows) rows = kMaxRows;
      }
    } else if (!wide_from && rows > kMaxRows && rows > engine_.MaxPassRows()) {
      throw std::invalid_argument("this engine runs packed verify passes of at most 8 rows");
    }
    pass_rows_ = rows;
    wide_from_ = rows > kMaxRows ? wide_from : 0;
    engine_max_pass_rows_ = std::clamp(engine_max, kMaxRows, kPackedRows);
  }
  int PassRows() const { return pass_rows_; }
  int WideFrom() const { return wide_from_; }
  int PackedCap(int decoders) const {
    const int cap = PackedPassRowCap(pass_rows_, wide_from_, decoders);
    return wide_from_ > 0 ? std::min(engine_max_pass_rows_, cap) : cap;
  }

  // One packed verification pass over every listed request (G6d). Speculative requests propose drafts within
  // their row caps; plain requests take one row. Each request's output equals its solo steps.
  std::vector<BatchEvent> VerifyStep(const std::vector<uint64_t>& ids) {
    SettlePrompt();
    const auto speculative = CheckVerify(ids);
    return DeviceUpdate([&] { return VerifyEvents(ids, speculative); });
  }

 private:
  // Synchronous open and prefill_batch require a token or a terminal event for each slot.
  // Twin copies, replay boundaries and the 512-row expert limit can split short prompts.
  std::vector<BatchEvent> PrefillToFirstEvent(uint64_t id) {
    for (;;) {
      auto events = Prefill(id);
      if (!events.empty()) return events;
    }
  }

  std::vector<bool> CheckVerify(const std::vector<uint64_t>& ids) const {
    RequireHealthy();
    if (ids.empty() || ids.size() > size_t(slots_))
      throw std::invalid_argument("verify step must contain one to sixteen active requests");
    std::set<uint64_t> unique;
    std::vector<bool> speculative;
    for (uint64_t id : ids) {
      if (!unique.insert(id).second || !active_.contains(id) || active_.at(id)->last < 0)
        throw std::invalid_argument("verify step contains a duplicate or inactive request");
      RequireNotHeld(id);
      speculative.push_back(active_.at(id)->spec);
      if (speculative.back() && (!spec_.propose || !spec_.accept || !spec_.settle))
        throw std::invalid_argument("this worker has no packed verification");
    }
    return speculative;
  }
  std::vector<BatchEvent> VerifyEvents(const std::vector<uint64_t>& ids, const std::vector<bool>& speculative) {
    BucketPlannerOptions verify_opts = addon_bucket_options_;
    verify_opts.max_rows_per_bucket = 0;
    const auto buckets = PlanStepBuckets(ids, verify_opts);
    if (buckets.size() <= 1) return VerifyEventsBucket(ids, speculative);
    std::map<int, size_t> slot_to_index;
    for (size_t i = 0; i < ids.size(); ++i) slot_to_index[active_.at(ids[i])->slot] = i;
    std::map<uint64_t, std::vector<BatchEvent>> by_id;
    for (const AddonBucket& bucket : buckets) {
      std::vector<uint64_t> b_ids;
      std::vector<bool> b_spec;
      b_ids.reserve(bucket.slot_ids.size());
      b_spec.reserve(bucket.slot_ids.size());
      for (int slot : bucket.slot_ids) {
        const size_t idx = slot_to_index.at(slot);
        if (!active_.contains(ids[idx])) continue;
        b_ids.push_back(ids[idx]);
        b_spec.push_back(speculative[idx]);
      }
      if (b_ids.empty()) continue;
      auto part = VerifyEventsBucket(b_ids, b_spec);
      for (auto& event : part) by_id[event.request_id].push_back(std::move(event));
    }
    std::vector<BatchEvent> all_events;
    for (uint64_t id : ids) {
      auto it = by_id.find(id);
      if (it == by_id.end()) continue;
      all_events.insert(all_events.end(), std::make_move_iterator(it->second.begin()),
                        std::make_move_iterator(it->second.end()));
      by_id.erase(it);
    }
    for (auto& [_, rest] : by_id) {
      all_events.insert(all_events.end(), std::make_move_iterator(rest.begin()),
                        std::make_move_iterator(rest.end()));
    }
    return all_events;
  }
  std::vector<BatchEvent> VerifyEventsBucket(const std::vector<uint64_t>& ids, const std::vector<bool>& speculative) {
    const double start = Clock();
    BindRoute(*active_.at(ids.front()));
    const int cap_rows = PackedCap(int(ids.size()));
    std::vector<int> want(ids.size(), 0);
    if (spec_.want && cap_rows > int(ids.size()))
      for (size_t i = 0; i < ids.size(); ++i)
        if (speculative[i]) want[i] = spec_.want(ids[i], active_.at(ids[i])->last);
    const auto caps = DraftCapsFor(speculative, want, cap_rows, verify_turn_++);
    std::vector<VerifySpan> spans;
    std::vector<int> firsts;
    int rows = 0;
    std::map<uint64_t, VerifySpan> grouped;
    if (spec_.propose_all) {
      std::vector<uint64_t> group;
      std::vector<int> lasts, group_caps;
      std::vector<size_t> remaining;
      std::vector<uint64_t> positions;
      for (size_t i = 0; i < ids.size(); ++i) {
        const Request& state = *active_.at(ids[i]);
        if (!state.spec) continue;
        group.push_back(ids[i]);
        lasts.push_back(state.last);
        remaining.push_back(state.Remaining());
        positions.push_back(state.options.ids.size() + state.count);
        group_caps.push_back(caps[i]);
      }
      const auto proposed = spec_.propose_all(group, lasts, remaining, positions, group_caps);
      if (proposed.size() != group.size()) throw std::logic_error("grouped proposal count does not match");
      for (size_t k = 0; k < group.size(); ++k) grouped.emplace(group[k], proposed[k]);
    }
    std::vector<int32_t> old_lasts(ids.size(), 0);
    for (size_t i = 0; i < ids.size(); ++i) {
      Request& state = *active_.at(ids[i]);
      old_lasts[i] = state.last;
      if (kv_pool_) kv_pool_->PrepareSlotForDecode(state.slot);
      VerifySpan span{state.slot, {state.last}, 0, 1};
      if (state.spec && grouped.contains(ids[i])) {
        span = grouped.at(ids[i]);
        span.stream = state.slot;
        if (span.tokens.empty() || span.tokens.front() != state.last || span.tokens.size() > size_t(1 + caps[i]))
          throw std::logic_error("speculative proposal does not fit its row cap");
      } else if (state.spec) {
        engine_.SelectStream(state.slot);
        span = spec_.propose(ids[i], state.last, state.Remaining(),
                             state.options.ids.size() + state.count, caps[i]);
        span.stream = state.slot;
        if (span.tokens.empty() || span.tokens.front() != state.last || span.tokens.size() > size_t(1 + caps[i]))
          throw std::logic_error("speculative proposal does not fit its row cap");
      }
      firsts.push_back(rows);
      rows += int(span.tokens.size());
      spans.push_back(std::move(span));
    }
    auto verify_hint = check_ ? crucible::HeadScreenHint::kExact : crucible::HeadScreenHint::kGreedy;
    for (uint64_t vid : ids) verify_hint = crucible::CombineHeadScreenHint(verify_hint, RequestHeadScreenHint(*active_.at(vid)));
    crucible::ScopedHeadScreenHint verify_hs(engine_, verify_hint);
    const auto greedy = engine_.ForwardVerifySpans(spans);
    if (greedy.size() != size_t(rows)) throw std::runtime_error("engine returned the wrong verify width");
    // Check mode: copy every row now; draft proposals for the next step reuse the logits buffer.
    std::vector<std::vector<float>> checked;
    if (check_) for (int row = 0; row < rows; ++row) checked.push_back(engine_.CopyLogits(1, row));
    const auto packets = CollectVerifyShortlistPackets(ids, firsts, spans, rows);
    std::vector<std::vector<int>> outputs;
    for (size_t i = 0; i < ids.size(); ++i) {
      Request& state = *active_.at(ids[i]);
      const auto span = std::span<const int>(greedy).subspan(size_t(firsts[i]), spans[i].tokens.size());
      if (!state.spec) { outputs.push_back({Sample(state, span[0], firsts[i], nullptr, packets)}); continue; }
      if (!packets.empty() && spec_.accept_compact)
        outputs.push_back(spec_.accept_compact(ids[i], firsts[i], span,
                                               packets.subspan(size_t(firsts[i]), span.size())));
      else
        outputs.push_back(spec_.accept(ids[i], firsts[i], span));
      if (outputs.back().empty() || outputs.back().size() > spans[i].tokens.size())
        throw std::runtime_error("speculative acceptance returned no tokens");
    }
    if (std::find(speculative.begin(), speculative.end(), true) != speculative.end()) spec_.settle();
    if (check_) CheckRows(ids, spans, firsts, outputs, checked);
    const double elapsed = Clock() - start;
    std::vector<BatchEvent> events;
    if (kv_pool_) {
      std::vector<int> growing_slots;
      std::map<int, size_t> slot_to_idx;
      for (size_t i = 0; i < ids.size(); ++i) {
        if (!active_.contains(ids[i])) continue;
        Request& state = *active_.at(ids[i]);
        bool ends = false;
        size_t cnt = state.count;
        for (const int tok : outputs[i]) {
          if (tok < 0 || tok >= kVocab) throw std::runtime_error("engine returned an invalid token ID");
          if (Stops(state, tok) || cnt + 1 >= size_t(state.options.max_tokens) ||
              (state.options.grammar && state.options.grammar->DeadEnd() && tok == state.options.grammar->StopToken())) {
            ends = true;
            break;
          }
          ++cnt;
        }
        if (ends) {
          state.decode += elapsed;
          auto counts = speculative[i] ? StepCounts(ids[i]) : std::nullopt;
          for (const int token : outputs[i]) {
            auto one = Publish(ids[i], token);
            if (counts) one.front().step_draft = std::exchange(counts, std::nullopt);
            events.insert(events.end(), one.begin(), one.end());
            if (!active_.contains(ids[i])) break;
          }
        } else {
          growing_slots.push_back(state.slot);
          slot_to_idx[state.slot] = i;
        }
      }
      const auto ordered_slots = kv_pool_->ActiveSlotsByAdmitOrder(growing_slots);
      for (const int slot : ordered_slots) {
        const size_t i = slot_to_idx.at(slot);
        const uint64_t id = ids[i];
        if (!active_.contains(id)) continue;
        Request& state = *active_.at(id);
        state.decode += elapsed;
        auto counts = speculative[i] ? StepCounts(id) : std::nullopt;
        std::vector<int32_t> committed;
        committed.reserve(outputs[i].size());
        committed.push_back(old_lasts[i]);
        for (size_t k = 0; k + 1 < outputs[i].size(); ++k) committed.push_back(outputs[i][k]);
        const auto cr = kv_pool_->CommitDecodeTokens(slot, committed);
        ApplyPausedSlots(cr.paused_slots, events);
        if (cr.outcome == QsaCommitOutcome::SelfPaused) continue;
        if (cr.outcome == QsaCommitOutcome::SingleSessionCeiling) {
          PublishPoolLimit(id, outputs[i], std::move(counts), events);
          continue;
        }
        if (CanSaveRecurrentCheckpoint(id, state.spec) && kv_pool_->SlotTokenCount(slot) % kKvPageTokens == 0)
          kv_pool_->SaveRecurrentCheckpointAt(slot, kv_pool_->SlotTokenCount(slot));
        for (const int token : outputs[i]) {
          auto one = Publish(id, token);
          if (counts) one.front().step_draft = std::exchange(counts, std::nullopt);
          events.insert(events.end(), one.begin(), one.end());
          if (!active_.contains(id)) break;
        }
      }
    } else {
      for (size_t i = 0; i < ids.size(); ++i) {
        active_.at(ids[i])->decode += elapsed;
        // Read before Publish: a request that ends in this step loses its counters at its close.
        auto counts = speculative[i] ? StepCounts(ids[i]) : std::nullopt;
        for (const int token : outputs[i]) {
          if (token < 0 || token >= kVocab) throw std::runtime_error("engine returned an invalid token ID");
          auto one = Publish(ids[i], token);
          if (counts) one.front().step_draft = std::exchange(counts, std::nullopt);
          events.insert(events.end(), one.begin(), one.end());
          if (!active_.contains(ids[i])) break;
        }
      }
    }
    return events;
  }
  // Rows [0, n) of a span have fully accepted prefixes (row 0 reads the last token; row k the k-th accepted
  // draft), so their logits depend only on the request: equal keys across runs must hash equal.
  void CheckRows(const std::vector<uint64_t>& ids, const std::vector<VerifySpan>& spans, const std::vector<int>& firsts,
                 const std::vector<std::vector<int>>& outputs, const std::vector<std::vector<float>>& checked) {
    for (size_t i = 0; i < ids.size(); ++i) {
      const Request& state = *active_.at(ids[i]);
      const uint64_t prompt = Fnv1a(std::span<const int>(state.options.ids));
      const uint64_t position = state.options.ids.size() + state.count;
      for (size_t k = 0; k < outputs[i].size(); ++k) {
        const auto& row = checked.at(size_t(firsts[i]) + k);
        check_.Row(prompt, position + k, spans[i].tokens.at(k), Fnv1a(row.data(), row.size() * sizeof(float)));
      }
    }
  }

 public:
  std::vector<BatchEvent> SpecStep(uint64_t id) {
    SettlePrompt();
    RequireHealthy();
    if (!active_.contains(id) || active_.at(id)->last < 0 || !active_.at(id)->spec)
      throw std::invalid_argument("spec_step needs an active speculative request after prefill");
    RequireNotHeld(id);
    return DeviceUpdate([&] {
      Request& state = *active_.at(id);
      const int32_t old_last = state.last;
      if (kv_pool_) kv_pool_->PrepareSlotForDecode(state.slot);
      engine_.SelectStream(state.slot);
      const double start = Clock();
      BindRoute(state);
      const auto tokens = spec_.step(id, state.last, state.Remaining(),
                                     state.options.ids.size() + state.count);
      // A solo step verifies at most kSpecSpanMax rows (CRUCIBLE_SPEC_SPAN; kMaxRows on the trunk path).
      if (tokens.empty() || tokens.size() > size_t(crucible::kSpecSpanMax)) throw std::runtime_error("spec step returned no tokens");
      state.decode += Clock() - start;
      std::vector<BatchEvent> events;
      auto counts = StepCounts(id);  // before Publish, as in VerifyEvents
      if (kv_pool_) {
        bool ends = false;
        size_t cnt = state.count;
        for (const int tok : tokens) {
          if (tok < 0 || tok >= kVocab) throw std::runtime_error("engine returned an invalid token ID");
          if (Stops(state, tok) || cnt + 1 >= size_t(state.options.max_tokens) ||
              (state.options.grammar && state.options.grammar->DeadEnd() && tok == state.options.grammar->StopToken())) {
            ends = true;
            break;
          }
          ++cnt;
        }
        if (!ends) {
          std::vector<int32_t> committed;
          committed.reserve(tokens.size());
          committed.push_back(old_last);
          for (size_t k = 0; k + 1 < tokens.size(); ++k) committed.push_back(tokens[k]);
          const auto cr = kv_pool_->CommitDecodeTokens(state.slot, committed);
          ApplyPausedSlots(cr.paused_slots, events);
          if (cr.outcome == QsaCommitOutcome::SelfPaused) return events;
          if (cr.outcome == QsaCommitOutcome::SingleSessionCeiling) {
            PublishPoolLimit(id, tokens, std::move(counts), events);
            return events;
          }
          if (CanSaveRecurrentCheckpoint(id, state.spec) && kv_pool_->SlotTokenCount(state.slot) % kKvPageTokens == 0)
            kv_pool_->SaveRecurrentCheckpointAt(state.slot, kv_pool_->SlotTokenCount(state.slot));
        }
      }
      // Publish stops at the first stop ID or the token limit, as serial generation trims its window.
      for (const int token : tokens) {
        if (token < 0 || token >= kVocab) throw std::runtime_error("engine returned an invalid token ID");
        auto one = Publish(id, token);
        if (counts) one.front().step_draft = std::exchange(counts, std::nullopt);
        events.insert(events.end(), one.begin(), one.end());
        if (!active_.contains(id)) break;
      }
      return events;
    });
  }

  void Close(uint64_t id) {
    SettlePrompt();
    RequireHealthy();
    const auto found = active_.find(id);
    if (found == active_.end()) throw std::invalid_argument("request is not active");
    if (cache_.expect) cache_.expect(found->second->options, found->second->slot, 0);
    const int slot = found->second->slot;
    const size_t written = found->second->last >= 0
                               ? (kv_pool_ ? kv_pool_->SlotTokenCount(slot) : found->second->cursor)
                               : found->second->cursor;
    if (kv_pool_) kv_pool_->ReleaseSlot(slot, written, /*keep_in_cache=*/true);
    slot_used_[size_t(slot)] = ++resident_tick_;
    MarkSlotLoopIdle(slot);
    const bool spec = found->second->spec;
    active_.erase(found);
    if (spec) spec_.close(id);
  }

 private:
  struct Request;
  BatchEvent OpenedEvent(uint64_t id) const {
    const Request& state = *active_.at(id);
    BatchEvent opened{id, state.generation, {}, false, false, state.options.ids.size()};
    opened.slot_context = contexts_[size_t(state.slot)];
    opened.cached_tokens = state.cached;
    opened.cache_miss = state.diag.miss;
    opened.closest_tokens = state.diag.shared;
    opened.closest_age_s = state.diag.age_s;
    opened.closest_outcome = state.diag.outcome;
    if (!state.options.images.empty()) opened.vision_slices = state.vision_slices;
    return opened;
  }
  // Binds the canonical per-slot runtime addons and the RoPE mode (Y2) on a reset slot, or on a resume of the same ones
  // (a no-op), before any forward or restore.
  void BindSlotModes(int slot, const AddonSet& addons, RopeMode rope) {
    if constexpr (requires { engine_.SetStreamAddons(slot, addons); }) engine_.SetStreamAddons(slot, addons);
    if constexpr (requires { engine_.SetStreamAblate(slot, true); }) engine_.SetStreamAblate(slot, addons.ablate());
    if constexpr (requires { engine_.SetStreamLoop(slot, 0); }) engine_.SetStreamLoop(slot, addons.loop_passes());
    slot_addons_[size_t(slot)] = addons;
    SetSlotRope(slot, rope);
  }
  void BindRequestImages(Request& owned) {
    if constexpr (requires { engine_.BindImages(engine_.ActiveSequence(), owned.options.images, size_t{0}, true); }) {
      owned.vision = engine_.BindImages(engine_.ActiveSequence(), owned.options.images, owned.cached, true);
      owned.vision_slices = engine_.VisionSlicesLeft(engine_.ActiveSequence());
    }
  }
  // Slot forks need the paged pool, with none of the hooks that keep or move whole slot states.
  bool ForksOn() const {
    return kv_pool_ && !cache_.pd_claim && !cache_.pd_export && !cache_.restore && !cache_.checkpoint_save;
  }
  // A donor keeps its greedy ID and its full logits row for the siblings' first tokens. The copy comes before MTP
  // pairing, which reuses the buffer. The pass ran with the donor's own head hint, so the greedy ID is that of a run
  // without siblings; the row is exact also after a screened pass (CopyLogits).
  void KeepForkOutputs(Request& state, int greedy, int row) {
    if (!state.fork_children || !ForksOn() || state.options.cache_control != "auto") return;
    state.fork_outputs = std::make_shared<const PromptOutputs>(PromptOutputs{
        greedy, std::make_shared<const std::vector<float>>(engine_.CopyLogits(1, row)), state.spec});
  }
  // The rows of `donor` are those that a cold run of `request` would have: the same tokens, images, tenant, modes and
  // expert route, and the same settings that place the prefill cuts.
  static bool SamePromptRows(const ServeRequest& donor, const ServeRequest& request) {
    return request.ids == donor.ids && SameImages(request.images, donor.images) && request.tenant == donor.tenant &&
           request.wire_tenant == donor.wire_tenant && request.rope == donor.rope &&
           RequestAddons(request) == RequestAddons(donor) && request.cache_control == donor.cache_control &&
           request.shared_prefix_tokens == donor.shared_prefix_tokens && request.mtp_prefix == donor.mtp_prefix &&
           request.think_moe_top_k == donor.think_moe_top_k && request.think_moe_end == donor.think_moe_end &&
           request.think_moe_start == donor.think_moe_start &&
           request.think_moe_alpha_norm == donor.think_moe_alpha_norm && request.Initial() == donor.Initial();
  }
  // The request that sibling `state` can fork, or nullptr: it has its first token and has run no decode row.
  const Request* ForkDonor(uint64_t from, const Request& state) const {
    const auto found = active_.find(from);
    if (!ForksOn() || found == active_.end()) return nullptr;
    const Request& donor = *found->second;
    // One sibling with drafts and one without would have other prefill cuts and no draft state to go on from.
    if (!donor.fork_outputs || donor.count != 1 || donor.held || donor.cursor != donor.options.ids.size() ||
        donor.spec != state.spec || !SamePromptRows(donor.options, state.options))
      return nullptr;
    // The greedy ID of the prompt end comes from the donor's head pass. Another screen than that of a cold run can find
    // another ID.
    if (RequestHeadScreenHint(state.options, state.options.Initial()) !=
        RequestHeadScreenHint(donor.options, donor.options.Initial()))
      return nullptr;
    // Loop passes keep state in borrowed banks, and a PD ticket names a state of its own.
    if (RequestAddons(state.options).loop_passes() || !state.options.pd_ticket.empty() || !donor.options.pd_ticket.empty())
      return nullptr;
    return &donor;
  }
  // Opens `id` on free slot `slot` at the prompt end of request `from`: shared pages, a copy of the recurrent state and
  // the donor's prompt outputs. Its first prefill command then runs no row (ResumeEnd). Returns false when the donor
  // cannot serve it; the slot is then free, and the ordinary open resets it.
  bool OpenFork(uint64_t id, const ServeRequest& request, int slot, const AddonSet& addons,
                const std::shared_ptr<Constraint>& grammar, uint64_t from) {
    if (generations_[size_t(slot)] == std::numeric_limits<uint64_t>::max()) return false;
    auto state = std::make_unique<Request>(id, slot, generations_[size_t(slot)] + 1, request, grammar);
    const Request* const donor = ForkDonor(from, *state);
    if (!donor) return false;
    return DeviceUpdate([&] {
      const double start = Clock();
      engine_.SelectStream(slot);
      if (loop_pool_) {
        const auto bound = loop_pool_->BindSlot(slot, 0, false);
        if constexpr (requires { engine_.BindSlotLoopBanks(slot, bound.attached); })
          engine_.BindSlotLoopBanks(slot, bound.attached);
      }
      engine_.Reset();
      BindSlotModes(slot, addons, request.rope);
      if (!kv_pool_->ForkSlot(id, donor->slot, slot, state->generation)) {
        MarkSlotLoopIdle(slot);
        return false;
      }
      ++generations_[size_t(slot)];
      resident_[size_t(slot)].reset();
      if (request.rope != RopeMode::Plain) ++rope_counters_.yarn_opens;
      Request& owned = *state;
      active_.emplace(id, std::move(state));
      owned.cached = owned.cursor = owned.options.ids.size();
      owned.cache_shared = owned.header_tried = true;
      owned.end_outputs = donor->fork_outputs;
      owned.diag.miss = "none";
      BindRequestImages(owned);
      if (owned.spec) {
        spec_.open(id, slot, owned.options, owned.cached);
        if (spec_.fork) spec_.fork(id, from);
      }
      owned.restore = Clock() - start;
      return true;
    });
  }
  void MarkSlotLoopIdle(int slot) {
    if (loop_pool_) loop_pool_->MarkSlotIdle(slot);
  }
  void ReclaimLoopVictim(int victim) {
    engine_.SelectStream(victim);
    if (FrontiersOn()) {
      for (const int index : checkpoints_.Frontiers(victim))
        cache_.handover(victim, index, checkpoints_.At(victim, index));
    }
    const bool victim_held = resident_[size_t(victim)].has_value();
    resident_[size_t(victim)].reset();
    if (victim_held && cache_.release) cache_.release(victim, false);
    if (cache_.overwrite) cache_.overwrite(victim);
    checkpoints_.Keep(victim, 0);
    engine_.Reset();
    if constexpr (requires { engine_.DetachSlotLoopBanks(victim); }) engine_.DetachSlotLoopBanks(victim);
    if constexpr (requires { engine_.SetStreamAddons(victim, AddonSet::Stock()); })
      engine_.SetStreamAddons(victim, AddonSet::Stock());
    if constexpr (requires { engine_.SetStreamAblate(victim, false); }) engine_.SetStreamAblate(victim, false);
    if constexpr (requires { engine_.SetStreamLoop(victim, 0); }) engine_.SetStreamLoop(victim, 0);
    slot_addons_[size_t(victim)] = AddonSet::Stock();
    loop_pool_->ReclaimIdleSlot(victim);
  }
  // A request whose grammar has no legal token (constraint.h DeadEndToken): one error event in place of the stop
  // sentinel, then the slot is free, as Close. Its tokens so far are published; no done event, no tail is saved.
  std::vector<BatchEvent> EndDeadEnd(uint64_t id) {
    const Request& state = *active_.at(id);
    BatchEvent failed{id, state.generation};
    failed.error = kConstraintDeadEndMessage;
    if (cache_.expect) cache_.expect(state.options, state.slot, 0);
    const int slot = state.slot;
    const size_t written = state.last >= 0 ? (kv_pool_ ? kv_pool_->SlotTokenCount(slot) : state.cursor) : state.cursor;
    if (kv_pool_) kv_pool_->ReleaseSlot(slot, written, /*keep_in_cache=*/true);
    slot_used_[size_t(slot)] = ++resident_tick_;
    MarkSlotLoopIdle(slot);
    const bool spec = state.spec;
    active_.erase(id);
    if (spec) spec_.close(id);
    return {failed};
  }
  static std::vector<ImageSpanDesc> ToImageSpanDescs(const std::vector<ImageInput>& imgs) {
    std::vector<ImageSpanDesc> out;
    out.reserve(imgs.size());
    for (const auto& img : imgs) {
      ImageSpanDesc desc;
      desc.offset = img.offset;
      desc.end = img.End();
      desc.height = img.height;
      desc.width = img.width;
      if (auto parsed = ParseTenantHex(img.digest)) desc.digest = *parsed;
      out.push_back(desc);
    }
    return out;
  }
  bool CanSaveRecurrentCheckpoint(uint64_t id, bool spec) const {
    return !(spec && spec_.replay && spec_.replay(id) > 0);
  }
  void ApplyPausedSlots(const std::vector<QsaPausedSlot>& paused, std::vector<BatchEvent>& events) {
    for (const auto& p : paused) {
      const auto found = active_.find(p.request_id);
      if (found == active_.end()) continue;
      const int slot = found->second->slot;
      const bool spec = found->second->spec;
      if (cache_.expect) cache_.expect(found->second->options, slot, 0);
      slot_used_[size_t(slot)] = ++resident_tick_;
      MarkSlotLoopIdle(slot);
      active_.erase(found);
      if (spec) spec_.close(p.request_id);
      BatchEvent ev{p.request_id, p.slot_generation};
      ev.paused = true;
      ev.pause_reason = p.reason.empty() ? std::string("kv_pool_lifo") : p.reason;
      events.push_back(std::move(ev));
    }
  }
  void PublishPoolLimit(uint64_t id, std::span<const int> tokens, std::optional<BatchDraftCounts> counts,
                        std::vector<BatchEvent>& events) {
    active_.at(id)->pause_at = 0;  // the request ends here, so it cannot wait for an append
    for (const int token : tokens) {
      if (token < 0 || token >= kVocab) throw std::runtime_error("engine returned an invalid token ID");
      auto one = Publish(id, token);
      if (counts) one.front().step_draft = std::exchange(counts, std::nullopt);
      events.insert(events.end(), one.begin(), one.end());
      if (!active_.contains(id)) return;
    }
    if (!active_.contains(id)) return;
    Request& state = *active_.at(id);
    BatchEvent done{id, state.generation, {}, true, false, state.options.ids.size(), state.count,
                    state.prefill, state.decode, state.cached, kv_pool_ ? kv_pool_->CachedBytes() : 0,
                    state.restore, state.capture, state.cache_shared};
    done.slot_context = contexts_[size_t(state.slot)];
    done.pool_limit = true;
    done.rope = state.options.rope;
    done.rope_report = rope_setting_.allow != RopeMode::Plain;
    done.rope_counters = rope_counters_;
    const bool spec = state.spec;
    if (spec && spec_.stats) done.draft = spec_.stats(id);
    if (state.options.grammar) done.constraint = state.options.grammar->counts;
    events.push_back(std::move(done));
    const int slot = state.slot;
    if (kv_pool_) kv_pool_->ReleaseSlot(slot, kv_pool_->SlotTokenCount(slot), /*keep_in_cache=*/true);
    slot_used_[size_t(slot)] = ++resident_tick_;
    MarkSlotLoopIdle(slot);
    active_.erase(id);
    if (spec) spec_.close(id);
  }
  // Ends a request outside DeviceUpdate: one error event, then the slot is free.
  std::vector<BatchEvent> FailRequest(uint64_t id, const char* message) {
    BatchEvent failed{id, active_.at(id)->generation};
    failed.error = message;
    Close(id);
    return {failed};
  }
  struct Request {
    const uint64_t id;
    uint64_t owner = id;  // the owner of its slot points: an append gets its own, as a new request does
    const int slot;
    const uint64_t generation;
    const ServeRequest options;
    int last = -1;
    size_t count = 0, cursor = 0, cached = 0;
    bool cache_shared = false, from_tail = false, append_bulk = false, slot_resume = false, tail_guarded = false,
         from_checkpoint = false;
    bool frontier_copy = false;  // the open restored a copy of another slot's Frontier point
    bool grid_point = false;  // resumed from a Grid checkpoint
    bool core_point = false;  // resumed from an End or Pre checkpoint on a core-part cut, no pending rows
    bool pre_done = false;    // a Pre or header cut was taken: the request takes no other Pre point (save points)
    bool header_tried = false;  // the first prefill command looked for a header point on another slot (header-point)
    // Twin prompts: the prompt state below the cursor is the cold plan's (TwinDonor), and the request took a twin copy.
    bool cold_plan = true;
    bool twin = false;
    std::shared_ptr<const PromptOutputs> end_outputs;  // fix A: the End point's outputs; set until the first token
    std::shared_ptr<const PromptOutputs> outputs;      // fix A: this prompt's outputs, for its End point
    int fork_children = 0;                             // the siblings that will fork this request (BatchFork)
    std::shared_ptr<const PromptOutputs> fork_outputs;  // this prompt's outputs for them, until the first decode step
    std::shared_ptr<const std::vector<float>> SavedLogits() const {
      return outputs ? outputs->logits : fork_outputs ? fork_outputs->logits : nullptr;
    }
    bool end_resumed = false;  // fix A: the open restored the whole prompt (the event's end_resume)
    int tail_replay = 0;
    int replay = 0;
    std::vector<TokenLogprob> top;  // set by Sample for a scoring request
    size_t saved_tokens = 0;
    std::string refused;
    std::vector<int> generated;  // kept only when the tail hook is set
    size_t pause_at = size_t(options.pause_at);  // the output count that holds the request (0: none)
    bool held = false;
    std::vector<int> output;     // the output of a request with a pause: an append must repeat it
    // The tokens that a step may emit. Drafts stop at the pause too, so no verified row passes it.
    size_t Remaining() const { return (pause_at ? pause_at : size_t(options.max_tokens)) - count; }
    // The open's cache diagnosis: the miss word and the state nearest to the prompt.
    BatchCacheDiagnosis diag;
    // The miss ledger (start plan B1a): the tiers' nearest states before the open, and the open's verdict.
    LedgerTiers ledger_tiers;
    BatchLedger ledger;
    bool ledger_set = false;
    double handover_drain_s = -1;
    int slots_durable = -1;
    // Serial generation runs one plain step when a single token is requested; so does batch serving.
    const bool spec;
    double prefill = 0, decode = 0, restore = 0, capture = 0, vision = 0;
    int vision_slices = 0;
    // The prompt and the published tokens of a penalized request (sampling_penalty.h); inactive for neutral ones.
    sampling::PenaltyHistory penalties;
    sampling::Phase phase;
    const sampling::Options& ActiveSampling() const { return options.Active(options.sampling, phase); }
    // Zero selects the process settings, which may include a global expert override.
    std::pair<int, bool> Route(sampling::Phase p) const {
      return {options.RouteK(p, 0, kTopK), options.RouteAlpha(p, false)};
    }
    sampling::Phase PromptPhase(size_t at) const {
      return options.think_moe_end > int64_t(at) ? sampling::Phase::Thinking : options.Initial();
    }
    Request(uint64_t id, int slot, uint64_t generation, const ServeRequest& options,
            std::shared_ptr<Constraint> grammar = nullptr)
        : id(id), slot(slot), generation(generation), options(WithGrammar(options, std::move(grammar))),
          spec(options.spec > 0 && options.max_tokens > 1),
          penalties(sampling::RequestPenalties(options.ids, options.sampling, options, kVocab)),
          phase(options.Initial()) {}
    static ServeRequest WithGrammar(const ServeRequest& options, std::shared_ptr<Constraint> grammar) {
      ServeRequest copy = options;
      copy.grammar = std::move(grammar);
      return copy;
    }
  };
  void BindRoute(const Request& state, sampling::Phase phase) {
    if constexpr (requires { engine_.SetPhaseRouting(0, false); }) {
      const auto [k, alpha] = state.Route(phase);
      engine_.SetPhaseRouting(k, alpha);
    }
  }
  void BindRoute(const Request& state) { BindRoute(state, state.phase); }
  // A published first token whose prompt end waits for SettlePrompt; `start`: the final chunk's first row.
  // `batch_offset` >= 0 marks a span from PrefillBatch whose trunk stacks stay in PrefillH(R) at `batch_offset`.
  struct PromptEnd { uint64_t id; size_t start; int rows; bool bulk; int token; int batch_offset = -1; };
  void FinishPrompt(Request& state, int token) {
    if (state.spec) spec_.first(state.id, token);
    // The prompt end: a next prompt that leaves this request's output (a token split, dropped reasoning, a retry)
    // resumes here and prefills only the rest. With outputs (fix A) an identical prompt resumes here with no row.
    SaveCheckpoint(state, CheckpointKind::End, 0, false, std::exchange(state.outputs, nullptr));
  }
  // Fix A: the prompt end of an End resume. No engine call: the first token comes from the saved greedy ID, or from
  // the saved logits row by the keyed law (seed, prompt length), as the run that saved the point drew it. Then the
  // prompt end as after a final chunk with no rows: the draft start; the End point is on the slot already.
  std::vector<BatchEvent> ResumeEnd(Request& state) {
    const double start = Clock();
    const auto outputs = std::exchange(state.end_outputs, nullptr);
    // The bound image rows go now, as after a final chunk: no prompt row reads them.
    if constexpr (requires { engine_.ReleaseImageRows(engine_.ActiveSequence(), size_t{0}); })
      engine_.ReleaseImageRows(engine_.ActiveSequence(), state.cursor);
    const int token = Sample(state, outputs->greedy, 0, outputs->logits);
    // Twin prompts: the slot holds no End point of this prompt yet, so its End point keeps the copied outputs.
    if (state.twin) state.outputs = outputs;
    FinishPrompt(state, token);
    state.prefill += Clock() - start;
    return Publish(state.id, token);
  }
  // Fix B: the Pre point of a prompt, or 0. It is the existing core cut of the final chunk (`core_rows_` past the
  // chunk start on the zero-origin grid of `step` rows), so the cut does not change GDN or QSA arithmetic
  // Only on the default chunk schedule (no tail, a restore on the grid), and only when
  // both new pieces have more than 8 rows.
  // Exact resume (SetExactResume): any length, and the point is the last multiple of the QSA tile rows that leaves more
  // than 8 rows after it. The GDN scan carries its lazy scale across a cut
  // (gdn-split-inv) and the QSA union tiles keep their 4-row grid, so a cut there keeps the cold bits.
  // The engine anchor is on whenever `step` is a multiple of the core rows (checked below). A point that would leave 8
  // rows or fewer since the start of its chunk moves to that start: the piece before the cut must run bulk rows too.
  // It can be a chunk boundary (the host capture there stays) or a cut inside a chunk. A point within 8 rows of the
  // restore point is not new. A length that is a multiple of 4 whose last chunk piece has more than 8 rows saves no Pre
  // point (b-cut lever 1, PreEndExact): its End point is exact for an extension of more than 8 rows.
  size_t PreEndPoint(const Request& state, int step) const {
    const size_t length = state.options.ids.size();
    // A resume at a core-grid point (core_point) is a plain bulk prefill from there, so its run saves a Pre point too.
    if ((!pre_end_min_ && !exact_resume_) || !cache_.checkpoint_save || state.options.cache_control == "bypass" ||
        (state.from_tail && !(exact_resume_ && state.core_point)) || step <= core_rows_ || step % core_rows_ ||
        (exact_resume_ ? state.cached % size_t(core_rows_) && !state.core_point : state.cached % size_t(step) != 0))
      return 0;
    if (exact_resume_) {
      if (length <= size_t(kMaxRows)) return 0;
      // when the cold plan ends in a small-row tail, the Pre point is the tail start (a chunk end). A point
      // below it would end a launch there, and the next launch would run the tail as bulk rows.
      const size_t end = BulkEnd(length);
      if (end < length) return end > state.cached + size_t(kMaxRows) ? end : 0;
      constexpr size_t tile = size_t(kQsaUnionTileRows);
      size_t point = (length - size_t(kMaxRows) - 1) / tile * tile;
      if (point <= state.cached) return 0;
      const size_t chunk = state.cached + (point - state.cached) / size_t(step) * size_t(step);
      if (point - chunk <= size_t(kMaxRows)) point = chunk;
      return point > state.cached + size_t(kMaxRows) ? point : 0;
    }
    if (length < pre_end_min_) return 0;
    const size_t point = (length - 1) / size_t(step) * size_t(step) + size_t(core_rows_);
    return point < length && length - point > size_t(kMaxRows) ? point : 0;
  }
  // Save points: whether this request may save a point of its own choice (exact resume, a bulk run from a start that
  // the core grid, or a core point, allows; the same conditions as PreEndPoint).
  bool SavePointReady(const Request& state, int step) const {
    return exact_resume_ && cache_.checkpoint_save && state.options.cache_control != "bypass" &&
           (!state.from_tail || state.core_point) && step > core_rows_ && step % core_rows_ == 0 &&
           (state.cached % size_t(core_rows_) == 0 || state.core_point);
  }
  // Save points: the Pre point `pre_margin_` rows before the prompt end, rounded down to a multiple of the QSA tile
  // rows (0: none). Prefill takes it as a cut, with up to kPreMarginSlack rows less if the nearest one is no valid cut.
  size_t PreMarginPoint(const Request& state, int step) const {
    constexpr size_t tile = size_t(kQsaUnionTileRows);
    const size_t length = state.options.ids.size();
    if (pre_margin_ <= size_t(kMaxRows) + 1 || length <= pre_margin_ || !SavePointReady(state, step)) return 0;
    const size_t point = (length - pre_margin_) / tile * tile;
    return point > state.cursor + size_t(kMaxRows) ? point : 0;
  }
  // Save points: the end of the shared header block, rounded down to a multiple of the QSA tile rows (0: none). Only a
  // cold open (the header is then below the first grid chunk, and no saved state holds it): the block must be at
  // least `header_min_` rows, leave more than 8 rows after it, and no slot may hold that state already.
  size_t HeaderPoint(const Request& state, int step) const {
    constexpr size_t tile = size_t(kQsaUnionTileRows);
    const ServeRequest& request = state.options;
    const size_t shared = size_t(request.shared_prefix_tokens);
    if (!header_min_ || shared < header_min_ || state.cached != 0 || !request.images.empty() || !SavePointReady(state, step))
      return 0;
    const size_t point = shared / tile * tile;
    if (point <= state.cursor || point >= size_t(step) || request.ids.size() <= point + size_t(kMaxRows)) return 0;
    return checkpoints_.Holds(Key(request, std::span<const int>(request.ids.data(), point)), request.tenant,
                              RequestAddons(request))
               ? 0
               : point;
  }
  // Header point: the Pre point of another slot, `header_min_` rows or more, at most the
  // shared header of `request`, that a cold prompt resumes from as it resumes from its own slot's point (PointFits).
  // The longest wins, the lowest slot on a tie. The donor may be busy: the rows below its point never change.
  std::optional<std::pair<int, int>> HeaderDonor(const Request& state, int own) const {
    const ServeRequest& request = state.options;
    if (!exact_resume_ || !header_min_ || !cache_.point_copy || !cache_.checkpoint_save || request.cache_control != "auto" ||
        !request.images.empty() || request.shared_prefix_tokens < int(header_min_))
      return std::nullopt;
    const AddonSet addons = RequestAddons(request);
    const std::vector<int> key = Key(request, request.ids);
    std::optional<std::pair<int, int>> donor;
    size_t longest = 0;
    for (int from = 0; from < slots_; ++from) {
      if (from == own) continue;
      const auto best = checkpoints_.Best(from, key, request.tenant, [&](const SlotCheckpoint& point) {
        return point.addons == addons && point.kind == CheckpointKind::Pre && point.replay == 0 &&
               point.hist.size() >= header_min_ && point.hist.size() <= size_t(request.shared_prefix_tokens) &&
               PointFits(request, key, point);
      });
      if (best && checkpoints_.At(from, *best).hist.size() > longest)
        donor = {from, *best}, longest = checkpoints_.At(from, *best).hist.size();
    }
    return donor;
  }
  // Runs in the first prefill command of a cold request, on its selected slot. The request then starts as an open
  // that loaded the point from its own slot does (Open: core point, tail start), so its plan and its bits are the same.
  void HeaderCopy(Request& state) {
    const auto donor = HeaderDonor(state, state.slot);
    if (!donor) return;
    const auto [from, index] = *donor;
    const SlotCheckpoint& point = checkpoints_.At(from, index);
    if (point.tenant != state.options.tenant || point.addons != RequestAddons(state.options))
      throw std::logic_error("a header copy must restore the donor point");
    const double start = Clock();
    const size_t tokens = cache_.point_copy(state.options, from, index, point);
    engine_.SelectStream(state.slot);
    if (!tokens) return;
    if (tokens != point.hist.size()) throw std::logic_error("a header copy must restore the donor point");
    state.cached = state.cursor = tokens;
    state.cold_plan = false;
    state.from_checkpoint = true;
    state.from_tail = true;
    state.core_point = BulkResumes(tokens, state.options.ids.size());
    state.diag.miss = "none";
    if (state.ledger_set)
      state.ledger = LedgerVerdict(state.ledger_tiers, state.options.ids.size(), tokens, "point", "header");
    state.restore += Clock() - start;
    if (cache_.header_copied) cache_.header_copied(state.slot, from, tokens);
    // The draft state of the open assumed a cold start; a restored prefix starts a fresh MTP warm-up (Open's rule).
    if (state.spec) spec_.open(state.id, state.slot, state.options, state.cached);
  }
  // Twin prompts (CRUCIBLE_TWIN): the End or Pre point of another slot
  // that is a prefix of `state`'s prompt and that it resumes from as from its own slot's point (PointFits; an End point
  // of the whole prompt needs its outputs). The point must hold a cold state (SlotCheckpoint::cold: its request ran the
  // cold plan), so the copy is the cold state of those rows. The donor slot may be busy: the rows below a point never
  // change while it runs. The longest wins, the lowest slot on a tie.
  std::optional<std::pair<int, int>> TwinDonor(const Request& state) const {
    const ServeRequest& request = state.options;
    if (!twin_ || !exact_resume_ || !cache_.point_copy || !cache_.checkpoint_save || request.cache_control != "auto" ||
        !request.images.empty())
      return std::nullopt;
    const AddonSet addons = RequestAddons(request);
    const std::vector<int> key = Key(request, request.ids);
    std::optional<std::pair<int, int>> donor;
    size_t longest = 0;
    for (int from = 0; from < slots_; ++from) {
      if (from == state.slot) continue;
      const auto best = checkpoints_.Best(from, key, request.tenant, [&](const SlotCheckpoint& point) {
        return point.addons == addons && point.cold &&
               (point.kind == CheckpointKind::End || point.kind == CheckpointKind::Pre) &&
               point.replay == 0 && PointFits(request, key, point);
      });
      if (best && checkpoints_.At(from, *best).hist.size() > longest)
        donor = {from, *best}, longest = checkpoints_.At(from, *best).hist.size();
    }
    return donor;
  }
  // Runs in the first prefill command of a cold request, on its selected slot (no prompt row ran). The request then
  // starts as an open that loaded the point from its own slot does (Open: core point, tail start, an End resume with
  // the point's outputs), so its plan and its bits are the same. Returns whether it copied a point.
  bool TwinCopy(Request& state) {
    const auto donor = TwinDonor(state);
    if (!donor) return false;
    const auto [from, index] = *donor;
    const SlotCheckpoint& point = checkpoints_.At(from, index);
    if (point.tenant != state.options.tenant || point.addons != RequestAddons(state.options))
      throw std::logic_error("a twin copy must restore the donor point");
    const size_t length = state.options.ids.size();
    const double start = Clock();
    if (cache_.request) cache_.request(state.id);  // the log tag of the copy and end_resume lines
    const size_t tokens = cache_.point_copy(state.options, from, index, point);
    engine_.SelectStream(state.slot);
    if (!tokens) return false;
    if (tokens != point.hist.size() || (tokens == length && !ResumesWhole(point)))
      throw std::logic_error("a twin copy must restore the donor point");
    state.cached = state.cursor = tokens;
    state.from_checkpoint = true;
    state.from_tail = true;
    state.twin = true;
    state.core_point = BulkResumes(tokens, length);
    if (tokens == length) {
      state.end_outputs = point.outputs;
      state.end_resumed = true;
    }
    state.diag.miss = "none";
    if (state.ledger_set)
      state.ledger = LedgerVerdict(state.ledger_tiers, length, tokens, "point", CheckpointKindWord(point.kind));
    state.restore += Clock() - start;
    if (cache_.twin_copied) cache_.twin_copied(state.slot, from, tokens, point.kind);
    if (state.end_resumed && cache_.end_resumed) cache_.end_resumed(state.slot, tokens);
    // The draft state of the open assumed a cold start; a restored prefix starts a fresh MTP warm-up (Open's rule).
    if (state.spec) spec_.open(state.id, state.slot, state.options, state.cached);
    return true;
  }
  // Row 7: sessions that open at one moment with one new prefix and their own tails find
  // no Frontier point at their open, and no End or Pre point of another slot is a prefix of their prompts. So in the
  // first prefill command of such a cold request (twin prompts only), with no twin point, take the longest cold Frontier
  // point of another slot (the donor prefilled that prefix since the open). It is the open's frontier copy one command
  // later (Donor, CopyFrontier; the donor may be busy): the request then starts as an open with that copy starts, so its
  // plan and its bits are those of a frontier hit. A twin or header point that is as long or longer wins.
  // `over`: the length of the twin point (TwinDonor) that the request takes when this copy does not run.
  bool SharedFrontierCopy(Request& state, size_t over) {
    const ServeRequest& request = state.options;
    if (!twin_ || !exact_resume_ || !request.images.empty()) return false;
    const auto donor = Donor(state.slot, request, Key(request, request.ids));
    if (!donor) return false;
    const SlotCheckpoint& point = checkpoints_.At(donor->first, donor->second);
    const size_t tokens = point.hist.size();
    // Only the state that a cold prefill of these rows gives (a donor that began on a session tail gives none).
    if (!point.cold || point.addons != RequestAddons(request) || tokens <= over) return false;
    if (const auto header = HeaderDonor(state, state.slot);
        header && checkpoints_.At(header->first, header->second).hist.size() >= tokens)
      return false;
    const double start = Clock();
    if (cache_.request) cache_.request(state.id);  // the log tag of the copy line
    const BatchRestore hit = CopyFrontier(state.slot, request, *donor);
    if (!hit.tokens) return false;
    state.cached = state.cursor = hit.tokens;
    state.frontier_copy = true;
    state.diag.miss = "none";
    if (state.ledger_set)
      state.ledger = LedgerVerdict(state.ledger_tiers, request.ids.size(), hit.tokens, "point", "frontier");
    // The slot keeps the copied state as its own Frontier point, as after the open's copy (frontier-copy.md).
    KeepFrontier(state);
    state.restore += Clock() - start;
    // The draft state of the open assumed a cold start; a restored prefix starts a fresh MTP warm-up (Open's rule).
    if (state.spec) spec_.open(state.id, state.slot, request, state.cached);
    return true;
  }
  // b-cut lever 1 (exact resume): an End point on the tile grid whose last chunk piece has more than 8 rows (or is a
  // whole chunk) is exact for any extension of more than 8 rows (BestPoint), so the Pre launch of 9 to 12 rows is not
  // needed. Only an extension of 8 rows or fewer then loses (it resumes from an older point). Lever 2 (PreCutReady)
  // saves the Pre point inside the launch instead, where it can.
  bool PreEndExact(const Request& state, int step) const {
    constexpr size_t tile = size_t(kQsaUnionTileRows);
    const size_t length = state.options.ids.size();
    // an End point after a small-row tail is no bulk state (BestPoint), so the Pre point stays.
    if (!exact_resume_ || length % tile || state.cached % tile || BulkEnd(length) < length) return false;
    const size_t rest = (length - state.cached) % size_t(step);
    return rest == 0 || rest > size_t(kMaxRows);
  }
  // the cut buffer can take the Pre point of this request inside a launch: exact resume
  // only (the default path keeps its launches), an engine with joins, no decoders between the layers (the PLE ring
  // copy at the cut needs the launch alone), and a request that may take a cut (no MTP history).
  bool PreCutReady(const Request& state, bool alone) const {
    if constexpr (!requires { engine_.SetPrefillJoin(PrefillJoinSpec{}); }) return false;
    // The cut's exactness rests on the 4-row QSA union tiles (PrefillPreCutValid). CRUCIBLE_PF_QSA_ROWS=1 drops the
    // union list, so every part runs the per-row flash, which groups rows in 16-row dense blocks when the part ends at
    // or before row 2,048 and runs one row per block above that (prefill_qsa.h LaunchQsaFlashSplit). A cut piece can
    // land on the other side of that boundary than the whole part, and the two forms are not proven bitwise equal
    // (review, Oct 27). No cut with the switch on.
    if (NumericsOn("CRUCIBLE_PF_QSA_ROWS")) return false;
    return exact_resume_ && alone && EngineJoinRows(engine_) > 0 && cache_.cut_ready && cache_.cut_prepare &&
           cache_.cut_save && cache_.checkpoint_save && cache_.cut_ready(state.options);
  }
  // The retained ledger of a Pre cut: the start of the launch that ends at `pre` in the plan with the Pre stop, as the
  // Pre save after that launch records it.
  size_t PreCutWindow(const Request& state, int step, size_t pre) const {
    const ServeRequest& request = state.options;
    // The same branch as the merge in Prefill (decoders are none here: PreCutReady).
    if (state.from_tail || EngineLaunchRows(engine_) <= step || (cache_.capture && !cache_.next_capture))
      return state.cursor;
    const size_t warm = state.spec
        ? PrefillWarmupStop(request.mtp_prefix, step, DraftWarmupStart(request.ids.size(), request.mtp_prefix))
        : SIZE_MAX;
    const auto stop = [&](size_t at) {
      return std::min({cache_.capture ? cache_.next_capture(request, at) : SIZE_MAX, warm, pre});
    };
    return PrefillPlainStart(state.cursor, pre, request.ids.size(), step, EngineLaunchRows(engine_), stop);
  }
  bool Stops(const Request& state, int token) const {
    const auto& stops = state.options.stop_ids;
    return std::find(stops.begin(), stops.end(), token) != stops.end();
  }
  // Whether publishing `token` ends the request (Publish).
  bool Ends(const Request& state, int token) const {
    return Stops(state, token) || state.count + 1 >= size_t(state.options.max_tokens);
  }
  static double Clock() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
  }
  void RequireHealthy() const {
    if (poisoned_) throw std::runtime_error("batch worker state is uncertain; restart the worker");
  }
  template <class F>
  auto DeviceUpdate(F&& operation) {
    RequireHealthy();
    try {
      if constexpr (std::is_void_v<decltype(operation())>) { operation(); SaveTails(nullptr); }
      else if constexpr (std::is_same_v<decltype(operation()), std::vector<BatchEvent>>) {
        auto result = operation(); SaveTails(&result); return result;
      }
      else { auto result = operation(); SaveTails(nullptr); return result; }
    }
    catch (...) { poisoned_ = true; throw; }
  }
  struct FinishedTail {
    uint64_t id; int slot; ServeRequest options; std::vector<int> generated; int replay; BatchTailSource source;
  };
  // A slot's state after its request finished: the saved tail's tokens, until the next request on the slot.
  // `key`: the cache key of the held tail's tokens.
  // `tenant`: the tenant of the request that left the tail. Only that tenant resumes it.
  struct Resident {
    std::vector<int> key;
    int replay = 0;
    bool guarded = false;
    uint64_t used = 0;
    StateTenant tenant = kLocalTenant;
    AddonSet addons;
  };
  // Start plan B1a: the slots whose resident tail or one of whose points the disk holds (the durable hook). A slot
  // counts once. A failed allocation in the hook counts the slot as not durable: a diagnostic never stops a turn.
  int SlotsDurable() {
    int count = 0;
    for (int other = 0; other < slots_; ++other) {
      bool held = false;
      const auto probe = [&](std::span<const int> key, const StateTenant& tenant) {
        if (held || key.empty()) return;
        try {
          held = cache_.durable(other, key, tenant);
        } catch (const std::bad_alloc&) {
          held = false;
        }
      };
      if (const auto& tail = resident_[size_t(other)]) probe(tail->key, tail->tenant);
      // A point's cache key: `key`, or its tokens when the key is empty (slot_checkpoints.h).
      checkpoints_.ForEach(other, [&](int, const SlotCheckpoint& saved) {
        probe(saved.key.empty() ? saved.hist : saved.key, saved.tenant);
      });
      count += held;
    }
    return count;
  }
  // A generated tail can cross the route boundary at a different position from a later prompt.
  // Use the same condition for the pinned reserve, token history and final save.
  bool CanSaveTail(const ServeRequest& request) const {
    return cache_.tail && !request.think_moe_top_k && request.cache_control != "bypass";
  }
  // Runs after the command's last publication and draft settle, so every stream holds its final state.
  // The command's done events then report the tail saves and the cache they leave.
  void SaveTails(std::vector<BatchEvent>* events) {
    for (const auto& tail : tails_) {
      engine_.SelectStream(tail.slot);
      const uint64_t tried = CacheAttempts();
      // The tail is due now: the reserve helper must not pin a new share for this slot during its copy.
      if (cache_.expect) cache_.expect(tail.options, tail.slot, 0);
      const auto kept = cache_.tail(tail.options, tail.generated, tail.replay, tail.source);
      if (kept && kept->length >= tail.options.ids.size() &&
          kept->length - tail.options.ids.size() <= tail.generated.size()) {
        std::vector<int> tokens(tail.options.ids);
        tokens.insert(tokens.end(), tail.generated.begin(),
                      tail.generated.begin() + std::ptrdiff_t(kept->length - tail.options.ids.size()));
        resident_[size_t(tail.slot)] = Resident{Key(tail.options, tokens), kept->replay, kept->guarded, ++resident_tick_,
                                                tail.options.tenant, RequestAddons(tail.options)};
      }
      if (events)
        for (auto& event : *events)
          if (event.done && event.request_id == tail.id) NoteSave(tried, event.cache_tail_tokens, event.cache_save_refused);
    }
    tails_.clear();
    // Decode steps without a done event skip the status read (it reads /proc/meminfo).
    if (!events || !cache_.status ||
        std::none_of(events->begin(), events->end(), [](const BatchEvent& event) { return event.done; })) return;
    const auto status = cache_.status();
    for (auto& event : *events) {
      if (!event.done) continue;
      event.cache_entries = status.entries;
      event.cache_bytes = status.bytes;
      event.cache_evictions = status.evictions;
      event.host_available = status.host_available;
      event.cache_pinned_bytes = status.pinned_bytes;
      // A worker that counts the cache tiers reports them: with the slot hook, never a bare mock.
      event.counters = status.counters;
      event.counters_reported = bool(cache_.slot_served);
      event.cache_reported = true;
    }
  }
  // x4-tail: a bulk launch with joins at the request's cursor. `spec.ledger` is
  // the start of the last launch that the plan without joins runs in it, and `cut_window` the start of that plan's
  // launch that ends at the cut.
  struct JoinedLaunch {
    int rows = 0;
    size_t cut = 0, cut_window = 0;
    PrefillJoinSpec spec;
  };
  // Row 6 (kSplitGainRows): whether a launch that ends at `launch_end` and saves the frontier at `capture` by its cut
  // ends at the frontier instead, so that the next launch can cut at the end Pre point `point` (0: none). Only when
  // the point is a valid cut of a launch from the frontier to `launch_end` (PrefillPreCutValid).
  static bool SplitAtCapture(size_t capture, size_t launch_end, size_t point) {
    return capture && point >= capture + kSplitGainRows && point < launch_end &&
           PrefillPreCutValid(capture, int(launch_end - capture), int(point - capture), NumericsExact());
  }
  JoinedLaunch JoinLaunch(const Request& state, int step, bool capture_cut = true) const {
    const ServeRequest& request = state.options;
    const size_t end = request.ids.size();
    const int launch = EngineLaunchRows(engine_);
    const size_t raw_warm = state.spec ? DraftWarmupStart(end, request.mtp_prefix) : SIZE_MAX;
    const size_t warm = state.spec ? PrefillWarmupStop(request.mtp_prefix, step, raw_warm) : SIZE_MAX;
    const bool allow_capture = cache_.capture && !state.from_tail;
    const auto next = [&](size_t at) { return allow_capture ? cache_.next_capture(request, at) : SIZE_MAX; };
    // The stop of the plan without joins (above).
    const auto plain = [&](size_t at) { return std::min(next(at), warm); };
    PrefillJoinInput in;
    in.at = state.cursor;
    in.end = end;
    in.step = step;
    in.launch = launch;
    in.join = EngineJoinRows(engine_);
    in.first = next(state.cursor);
    in.second = in.first == SIZE_MAX ? SIZE_MAX : next(in.first);
    in.cut = capture_cut && allow_capture && cache_.cut_ready && cache_.cut_prepare && cache_.cut_capture &&
             cache_.cut_ready(request);
    // The same stop as `plain`: with a different one, the ledger and the cut window describe launches that the plan
    // without joins does not run.
    in.warm = warm;
    const auto plan = PrefillJoinPlan(in);
    JoinedLaunch out;
    out.rows = plan.rows;
    out.cut = plan.cut;
    out.spec.ledger = int(PrefillPlainStart(state.cursor, state.cursor + size_t(plan.rows), end, step, launch, plain) -
                          state.cursor);
    if (plan.cut) {
      out.spec.cut = int(plan.cut - state.cursor);
      out.cut_window = PrefillPlainStart(state.cursor, plan.cut, end, step, launch, plain);
    }
    return out;
  }
  // x4-tail: the frontier at `cut` (inside the launch that just ran) from the cut buffer: a slot frontier, or a host
  // frontier as the capture after a launch that ended there saves it.
  // the Pre point at `pre` (inside the launch that just ran) from the cut buffer.
  void SaveCutPre(Request& state, size_t pre) {
    if (SaveCheckpoint(state, CheckpointKind::Pre, 0, false, nullptr, pre) && cache_.pre_saved) cache_.pre_saved(state.slot, pre);
  }
  // Save points: the shared-header point at `point` (inside the launch that just ran) from the cut buffer.
  void SaveCutHeader(Request& state, size_t point) {
    if (SaveCheckpoint(state, CheckpointKind::Pre, 0, false, nullptr, point) && cache_.header_saved)
      cache_.header_saved(state.slot, point);
  }
  void SaveCut(Request& state, size_t cut) {
    const double saved = Clock();
    const uint64_t tried = CacheAttempts();
    if (!KeepFrontierAt(state, cut, true)) cache_.cut_capture(state.options, cut);
    NoteSave(tried, state.saved_tokens, state.refused);
    state.capture += Clock() - saved;
  }
  uint64_t CacheAttempts() const { return cache_.status ? cache_.status().attempts : 0; }
  // Records the save that a hook just tried, if it tried one.
  void NoteSave(uint64_t tried, size_t& tokens, std::string& refused) const {
    if (!cache_.status) return;
    const auto status = cache_.status();
    if (status.attempts == tried) return;
    if (status.last.saved) tokens = std::max(tokens, status.last.tokens);
    else refused = status.last.refused;
  }
  void ValidateOpen(uint64_t id, const ServeRequest& request) const {
    RequireHealthy();
    if (id == 0 || active_.contains(id)) throw std::invalid_argument("request ID must be unique and positive");
    if (active_.size() >= size_t(slots_)) throw std::invalid_argument("all sequence slots are in use");
    ValidateRequest(request);
  }
  Request& HeldRequest(uint64_t id) const {
    const auto found = active_.find(id);
    if (found == active_.end() || !found->second->held) throw RecoverableOpenError("append needs a held request");
    return *found->second;
  }
  void RequireNotHeld(uint64_t id) const {
    if (active_.at(id)->held) throw std::invalid_argument("the request is held; send append or close");
  }
  static bool SameImages(const std::vector<ImageInput>& a, const std::vector<ImageInput>& b) {
    return std::equal(a.begin(), a.end(), b.begin(), b.end(), [](const ImageInput& x, const ImageInput& y) {
      return x.digest == y.digest && x.offset == y.offset && x.height == y.height && x.width == y.width;
    });
  }
  // The held rows belong to the new request only when it repeats every token and every setting that shaped a row.
  static void CheckAppend(const Request& old, const ServeRequest& request) {
    const auto& ids = request.ids;
    const size_t prompt = old.options.ids.size();
    if (ids.size() <= prompt + old.output.size() || !std::equal(old.options.ids.begin(), old.options.ids.end(), ids.begin()) ||
        !std::equal(old.output.begin(), old.output.end(), ids.begin() + std::ptrdiff_t(prompt)))
      throw RecoverableOpenError("append must extend the tokens of the held request");
    // The tenant of a routed request names its phases (PhaseTenant), and the close of the thought changes them. The
    // route check below covers those, so the tenants of the two lines must match before that step.
    const bool routed = request.think_moe_top_k != 0, same_tenant = request.tenant == old.options.tenant;
    if (request.wire_tenant != old.options.wire_tenant || (!routed && !same_tenant) ||
        request.rope != old.options.rope || !request.pd_ticket.empty() ||
        request.cache_control != old.options.cache_control || RequestAddons(request) != RequestAddons(old.options) ||
        !SameImages(request.images, old.options.images))
      throw RecoverableOpenError("append cannot change the tenant, mode, addons, images or cache use of the held request");
    // The new request must name the expert route that each live row ran with. In the thinking phase, all of them had the
    // route of the thought. Later, only the same phases describe them, and a request that still thinks does not.
    const size_t live = prompt + old.output.size() - 1;
    const bool same_routes = old.phase == sampling::Phase::Thinking
                                 ? request.in_thinking || request.think_moe_end >= int64_t(live)
                                 : same_tenant && !request.in_thinking;
    if (request.think_moe_top_k != old.options.think_moe_top_k ||
        request.think_moe_alpha_norm != old.options.think_moe_alpha_norm || (routed && !same_routes))
      throw RecoverableOpenError("append cannot change the experts of the held request's rows");
  }
  void ValidateRequest(const ServeRequest& request) const {
    if (request.pause_at < 0 || (request.pause_at && request.pause_at >= request.max_tokens))
      throw RecoverableOpenError("pause_at must be positive and below max_tokens");
    // An append goes on from decode-written rows, and exact mode promises the bits of a cold prefill (ready.append).
    if (request.pause_at && NumericsExact()) throw RecoverableOpenError("pause_at needs the default numerics");
    // Y2: the mode and the state tenant agree (ParseServeRequest derives one from the other), so a restore that
    // matches the tenant always matches the mode.
    if (!rope_setting_.Forced() && RopeTenantMode(request.tenant) != request.rope)
      throw RecoverableOpenError("the request's RoPE mode does not match its state tenant");
    // Y2: an engine without per-stream RoPE modes serves plain requests only.
    if constexpr (!requires { engine_.SetStreamRope(0, RopeMode::Plain); })
      if (request.rope != RopeMode::Plain) throw RecoverableOpenError("this engine serves no YaRN requests");
    AddonSet addons;
    try {
      addons = RequestAddons(request);
    } catch (const std::invalid_argument& error) {
      throw RecoverableOpenError(error.what());
    }
    if (!addons.IsStock()) {
      const StateTenant expected_plain = DeriveAddonTenant(request.base_tenant, addons);
      const StateTenant expected_tenant =
          rope_setting_.Forced() ? expected_plain : RopeTenant(expected_plain, request.rope);
      if (request.tenant != expected_tenant)
        throw RecoverableOpenError("the request's addons do not match its state tenant");
      if constexpr (requires { engine_.SupportsAddons(addons); }) {
        if (!engine_.SupportsAddons(addons))
          throw RecoverableOpenError("this engine does not support the requested addons");
      }
      if constexpr (requires { engine_.SetStreamAddons(0, addons); }) {
        // Engine accepts first-class AddonSet binding.
      } else {
        if (addons.HasAblate()) {
          if constexpr (!requires { engine_.SetStreamAblate(0, true); })
            throw RecoverableOpenError("this engine serves no ablated requests");
          if (!addons.ablate_id().empty())
            throw RecoverableOpenError("this engine serves no named ablate_id addons");
        }
        if (addons.HasLoop()) {
          if constexpr (!requires { engine_.SetStreamLoop(0, 0); })
            throw RecoverableOpenError("this engine serves no looped requests");
          if (!addons.loop_id().empty())
            throw RecoverableOpenError("this engine serves no named loop_id addons");
        }
        if (!addons.lora_ids().empty() || addons.HasSteer())
          throw RecoverableOpenError("this engine serves no LoRA or steering addons");
      }
    }
    if (addons.IsLoopedRecurrent()) {
      int loop_ctx = 0;
      if constexpr (requires { engine_.LoopContext(); }) loop_ctx = engine_.LoopContext();
      if (loop_ctx > 0 && !RequestFitsContext(request.ids.size(), request.max_tokens, loop_ctx))
        throw RecoverableOpenError("looped prompt and max_tokens exceed the configured loop_ctx limit");
    }
    if (request.spec > 0 && request.max_tokens > 1) {
      const std::string error = spec_.check ? spec_.check(request) : "this batch worker has no speculative decoder";
      if (!error.empty()) throw RecoverableOpenError(error);
    }
    if (!ValidTokenIds(request.ids, kVocab) || !ValidTokenIds(request.stop_ids, kVocab) ||
        !RequestFitsContext(request.ids.size(), request.max_tokens, engine_.Context()) ||
        !request.sampling.Error(kVocab).empty() ||
        !request.Error(kVocab, 32).empty() || request.think_moe_end > int64_t(request.ids.size()) ||
        (request.HasSampling() && request.top_logprobs))
      throw RecoverableOpenError("invalid batch request sampling, token IDs, or context bounds");
    if (!request.images.empty()) {
      bool vision = false;
      if constexpr (requires { engine_.HasVision(); }) vision = engine_.HasVision();
      if (!vision) throw RecoverableOpenError("this engine runs without the vision tower; start serve with --vision 1");
      // The pixel files must exist before the open changes state; a slice reads one and checks its digest.
      for (const auto& image : request.images) {
        try { CheckImageFile(image); }
        catch (const std::runtime_error& error) { throw RecoverableOpenError(error.what()); }
      }
    }
  }
  // The smallest free slot class that holds the prompt and all requested tokens; the frontend mirrors this rule.
  // Within the class, a returning session takes the slot that still holds its tail, else its own older slot when the
  // prompt repeats almost all of that state; then an empty slot; then a slot that shares more than the system prompt
  // (its own older slot); else the slot left longest ago, so other sessions keep their states.
  // Y2: sets the RoPE mode of `slot` (the engine refuses a change on a sequence that holds a token).
  void SetSlotRope(int slot, RopeMode mode) {
    if constexpr (requires { engine_.SetStreamRope(slot, mode); }) engine_.SetStreamRope(slot, mode);
    else if (mode != RopeMode::Plain) throw std::logic_error("this engine serves no YaRN requests");
    slot_rope_[size_t(slot)] = mode;
  }
  // Y2, Way A count: the longest plain state of this YaRN request's conversation (its tenant before the mode) that a
  // slot tail or the host cache holds for its prompt. The open cannot use it: a crossing prefills it again.
  size_t PlainStateTokens(const ServeRequest& request) const {
    if (request.cache_control != "auto") return 0;
    ServeRequest plain = request;
    plain.rope = RopeMode::Plain;
    plain.tenant = request.plain_tenant;
    const std::vector<int> key = Key(plain, plain.ids);
    size_t best = 0;
    for (int slot = 0; slot < slots_; ++slot)
      if (slot_rope_[size_t(slot)] == RopeMode::Plain && Resumable(slot, plain, key))
        best = std::max(best, resident_[size_t(slot)]->key.size());
    if (cache_.peek) best = std::max(best, cache_.peek(plain));
    return best;
  }
  int FreeSlot(const ServeRequest& request) const {
    const std::vector<int> key = Key(request, request.ids);
    int best = -1;
    std::tuple<int, size_t, uint64_t> best_key{};
    for (int slot = 0; slot < slots_; ++slot) {
      bool used = false;
      for (const auto& [id, state] : active_) used |= state->slot == slot;
      if (used || !RequestFitsContext(request.ids.size(), request.max_tokens, contexts_[slot])) continue;
      const auto rank = Affinity(slot, request, key);
      if (best < 0 || contexts_[slot] < contexts_[best] || (contexts_[slot] == contexts_[best] && rank > best_key))
        best = slot, best_key = rank;
    }
    if (best < 0) throw RecoverableOpenError("no free sequence slot holds this request; retry after a close");
    return best;
  }
  std::vector<int> Key(const ServeRequest& request, std::span<const int> tokens) const {
    return cache_.key ? cache_.key(request, tokens) : RequestCacheKey(request, tokens);
  }
  // `key`: the request's prompt key. Only the tail's own tenant and matching addons resume it.
  bool Resumable(int slot, const ServeRequest& request, const std::vector<int>& key) const {
    const auto& held = resident_[size_t(slot)];
    return held && request.cache_control == "auto" && held->tenant == request.tenant &&
           held->addons == RequestAddons(request) && held->key.size() < key.size() &&
           std::equal(held->key.begin(), held->key.end(), key.begin());
  }
  std::tuple<int, size_t, uint64_t> Affinity(int slot, const ServeRequest& request, const std::vector<int>& key) const {
    const auto& held = resident_[size_t(slot)];
    if (held && Resumable(slot, request, key)) return {4, held->key.size(), 0};
    // A slot checkpoint that the prompt repeats is the session's own older state (with the pick rule of Checkpoint).
    const auto best = request.cache_control == "auto" ? BestPoint(slot, request, key) : std::nullopt;
    const size_t point = best ? checkpoints_.At(slot, *best).hist.size() : 0;
    // a tail of another tenant shares nothing with this prompt, so its slot ranks as the slot left longest ago.
    // merge-pen review L1: a bypass request uses no state, so it ranks as another tenant: an empty slot first, then
    // the smallest loss, then the oldest. It must not take the slot that holds the session's state.
    const bool checkpoint = point > size_t(request.shared_prefix_tokens);
    const uint64_t size_bonus = held ? std::min<uint64_t>(held->key.size() / 32768u, 8u) * 8u : 0;
    // Keep checkpoint and small-tail affinity. For size-protected tails, use the scheduler's half-length
    // rule: shared role tokens alone do not make a short helper a continuation of a large session.
    size_t common = 0;
    if (held && (checkpoint || !size_bonus || held->key.size() <= 2 * key.size()) &&
        request.cache_control != "bypass" && held->tenant == request.tenant && held->addons == RequestAddons(request))
      common = size_t(std::mismatch(held->key.begin(), held->key.end(), key.begin(), key.end()).first - held->key.begin());
    if (checkpoint) return {3, std::max(point, common), 0};
    // A shared header favors an empty slot or a small tail over losing a large resident.
    const bool header_point = exact_resume_ && header_min_ && point >= header_min_;
    // a slot that holds only a Frontier point is not empty (HIGH-1). Among the slots that other sessions
    // left, the smallest loss goes first (the Frontier point that the handover must copy), then the oldest.
    const size_t loss = checkpoints_.FrontierLength(slot);
    const size_t keep = std::numeric_limits<size_t>::max() - loss;
    if (!held) return loss ? std::tuple<int, size_t, uint64_t>{0, keep, std::numeric_limits<uint64_t>::max() - slot_used_[size_t(slot)]}
                           : std::tuple<int, size_t, uint64_t>{2, header_point ? point : 0, 0};
    if (common > size_t(request.shared_prefix_tokens) && common >= held->key.size() - held->key.size() / 16)
      return {3, common, 0};
    if (common > size_t(request.shared_prefix_tokens)) return {1, common, 0};
    if (header_point && held->key.size() <= kHeaderSlotTail) return {1, point, 0};
    const uint64_t eff_used = held->used + size_bonus;
    return {0, keep, std::numeric_limits<uint64_t>::max() - eff_used};
  }
  // The slot checkpoint to resume from, when it is longer than what the host cache would restore.
  // `key`: the request's prompt key.
  std::optional<int> Checkpoint(int slot, const ServeRequest& request, const std::vector<int>& key) const {
    if (!cache_.checkpoint_load || !cache_.restore || request.cache_control != "auto") return std::nullopt;
    const auto best = BestPoint(slot, request, key);
    if (!best || (cache_.peek && cache_.peek(request) >= checkpoints_.At(slot, *best).hist.size())) return std::nullopt;
    return best;
  }
  // the end of the bulk rows in the cold plan of a prompt of `length` rows. A prompt of 4,096 k + t rows
  // (k >= 1, t in 1..8) ends in a small-row launch of t rows (PrefillLaunchRows), which no bulk launch may take.
  size_t BulkEnd(size_t length) const {
    const int step = engine_.PrefillRows();
    if (step <= kPrefillJoinSmallRows || length <= size_t(step)) return length;
    const size_t tail = length % size_t(step);
    return tail >= 1 && tail <= size_t(kPrefillJoinSmallRows) ? length - tail : length;
  }
  // a prompt state at `point` resumes a prompt of `length` tokens as a cold prefill does (bulk rows, no
  // small-row head): on a core-part cut (fix1), or off it where the QSA union tiles keep their 4-row grid and more than
  // 8 rows follow (the GDN scan carries its lazy scale; fewer rows run the small-row
  // kernels).
  bool BulkResumes(size_t point, size_t length) const {
    return point % size_t(core_rows_) == 0 || (point % size_t(kQsaUnionTileRows) == 0 && length > point + size_t(kMaxRows));
  }
  // MEDIUM-2: a Frontier point resumes only where the host rule (Find) would restore a host frontier of its length,
  // so the slot and the host give the same restore for one prompt.
  std::optional<int> BestPoint(int slot, const ServeRequest& request, std::span<const int> key) const {
    const AddonSet addons = RequestAddons(request);
    return checkpoints_.Best(slot, key, request.tenant, [&](const SlotCheckpoint& point) {
      return point.addons == addons && PointFits(request, key, point);
    });
  }
  // The resume rules for one point of the prompt `key` (BestPoint, and the header donors of another slot).
  bool PointFits(const ServeRequest& request, std::span<const int> key, const SlotCheckpoint& point) const {
    if (point.addons != RequestAddons(request)) return false;
    // Exact resume: an End point off the core grid is not a prefill state of a longer prompt (resume-exact);
    // a prompt that repeats it whole still resumes there (fix A).
    // an End point that resumes as bulk rows (BulkResumes) is exact off the grid too.
    // a Pre point is off the grid now (PreEndPoint), and 8 new rows or fewer run the small-row kernels
    // where the cold prompt runs bulk rows (its own Pre cut leaves more than 8), so a point of either kind needs
    // a multiple of the QSA tile rows and more than 8 new rows; the next older point (a Pre point) serves.
    // the new rows before the cold plan's small-row tail (BulkEnd) must be more than 8, and an End point
    // must hold bulk rows only: a prompt of 8 rows or fewer, or one that ended in a small-row tail, ran those rows
    // with the small-row kernels, which a longer cold prompt runs as bulk rows.
    const size_t at = point.hist.size();
    // a core point (bulk rows, no head) that leaves 8 rows or fewer
    // before the end of the cold plan's bulk rows would run them with the small-row kernels where cold runs bulk
    // rows. The point is refused; the next older point or the host cache serves.
    if (!exact_resume_ && (point.kind == CheckpointKind::End || point.kind == CheckpointKind::Pre) &&
        point.replay == 0 && at < key.size() && BulkResumes(at, key.size()) && BulkEnd(key.size()) > at &&
        BulkEnd(key.size()) - at <= size_t(kMaxRows))
      return false;
    if (exact_resume_ && (point.kind == CheckpointKind::End || point.kind == CheckpointKind::Pre) &&
        at < key.size() &&
        !(point.replay == 0 && BulkEnd(key.size()) > at + size_t(kMaxRows) &&
          (point.kind == CheckpointKind::Pre ? at % size_t(kQsaUnionTileRows) == 0 : EndExtends(at))))
      return false;
    return point.kind != CheckpointKind::Frontier || (cache_.frontier_fits && cache_.frontier_fits(request, point));
  }
  // Exact resume: whether an End point of `at` rows can resume a longer prompt (PointFits): on the QSA tile grid,
  // more than 8 rows, and bulk rows only. Any other End point resumes only a prompt that repeats it (fix A).
  bool EndExtends(size_t at) const {
    return at % size_t(kQsaUnionTileRows) == 0 && at > size_t(kMaxRows) && BulkEnd(at) == at;
  }
  // frontier-copy: the longest Frontier point of another slot that the host rule
  // accepts for `request` (the lowest slot on a tie), when it is longer than the host state and this slot's own
  // point. Rows below a Frontier point never change while its slot decodes, so a busy slot can give it. Only a point of
  // the request's own tenant can be a donor.
  std::optional<std::pair<int, int>> Donor(int slot, const ServeRequest& request, const std::vector<int>& key,
                                           std::span<const int> excluded = {}) const {
    if (!cache_.frontier_copy || !cache_.peek || !cache_.restore || !FrontiersOn() || request.cache_control != "auto")
      return std::nullopt;
    const AddonSet addons = RequestAddons(request);
    const auto own = BestPoint(slot, request, key);
    size_t longest = std::max(cache_.peek(request), own ? checkpoints_.At(slot, *own).hist.size() : 0);
    std::optional<std::pair<int, int>> donor;
    for (int from = 0; from < slots_; ++from) {
      if (from == slot) continue;
      if (std::find(excluded.begin(), excluded.end(), from) != excluded.end()) continue;
      const auto best = checkpoints_.Best(from, key, request.tenant, [&](const SlotCheckpoint& point) {
        return point.addons == addons && point.kind == CheckpointKind::Frontier && cache_.frontier_fits(request, point);
      });
      if (best && checkpoints_.At(from, *best).hist.size() > longest)
        donor = {from, *best}, longest = checkpoints_.At(from, *best).hist.size();
    }
    return donor;
  }
  // Restores donor point (from, index) into `slot` with a slot-to-slot device copy (SlotCheckpointIO::CopyTo; no
  // host stage). A copy hit confirms a speculative point, as a Frontier hit does.
  BatchRestore CopyFrontier(int slot, const ServeRequest& request, std::pair<int, int> donor) {
    // the hook reads the donor's stream. The target is selected again on every exit, so the
    // fallback restore and an error never write the donor's slot.
    const struct Reselect { E& engine; int slot; ~Reselect() { engine.SelectStream(slot); } } reselect{engine_, slot};
    const auto [from, index] = donor;
    const SlotCheckpoint& point = checkpoints_.At(from, index);
    if (point.tenant != request.tenant || point.addons != RequestAddons(request))
      throw std::logic_error("a frontier copy must restore the donor point");
    const BatchRestore hit = cache_.frontier_copy(request, from, index, point);
    if (!hit.tokens) return hit;
    if (hit.tokens != point.hist.size() || hit.tail || hit.slot || hit.shared)
      throw std::logic_error("a frontier copy must restore the donor point");
    if (point.frontier.speculative) checkpoints_.Confirm(from, index);
    return hit;
  }
  bool FrontiersOn() const {
    return cache_.frontier && cache_.frontier_fits && cache_.handover && cache_.checkpoint_save &&
           cache_.checkpoint_load && (!cache_.resume || cache_.resume_host);
  }
  // the session frontier at the cursor stays in the slot (a Frontier point) when the slot has a buffer for it.
  bool KeepFrontier(Request& state) { return KeepFrontierAt(state, state.cursor, false); }
  // x4-tail: `from_cut`: the state at `cursor` is in the cut buffer (a joined launch passed it), not in the slot.
  bool KeepFrontierAt(Request& state, size_t cursor, bool from_cut) {
    if (!FrontiersOn() || state.options.cache_control == "bypass" || (from_cut && !cache_.cut_save)) return false;
    return cache_.frontier(state.options, cursor, [&](const SlotFrontier& meta) {
      const std::span<const int> below(state.options.ids.data(), cursor);
      auto key = Key(state.options, below);
      const AddonSet addons = RequestAddons(state.options);
      const auto pick = checkpoints_.FrontierVictim(state.slot, key, state.owner, state.options.tenant, addons);
      if (!pick.held && !pick.index) return false;
      if (pick.held) {
        // The slot holds this state already; a confirmed frontier confirms it (LOW-3).
        if (!meta.speculative) checkpoints_.Confirm(state.slot, *pick.index);
      } else {
        if (from_cut) cache_.cut_save(state.slot, *pick.index);
        else cache_.checkpoint_save(state.slot, *pick.index);
        checkpoints_.Store(state.slot, *pick.index, {std::vector<int>(below.begin(), below.end()), std::move(key), 0,
                                                     false, CheckpointKind::Frontier, state.owner, meta,
                                                     state.options.tenant, nullptr, state.cold_plan, addons});
      }
      state.saved_tokens = std::max(state.saved_tokens, cursor);
      return true;
    });
  }
  // HIGH-1: the Frontier points that this open would drop go to the host first, the longest first. The open keeps
  // them (Keep, below) only on a slot resume (every point lies below the tail), unless `resume` restores a host tail
  // instead, or on a checkpoint load at or above them. A reset, a host restore or another session keeps none.
  void GuardFrontiers(int slot, const ServeRequest& request, const std::optional<BatchResident>& resident,
                      std::optional<int> point) {
    if (!FrontiersOn()) return;
    size_t keep = 0;
    if (resident) keep = cache_.resume_host && cache_.resume_host(request, *resident) ? 0 : SIZE_MAX;
    else if (point) keep = checkpoints_.At(slot, *point).hist.size();
    for (const int index : checkpoints_.Frontiers(slot))
      if (checkpoints_.At(slot, index).hist.size() > keep) cache_.handover(slot, index, checkpoints_.At(slot, index));
  }
  // cache-thinkcap: the boundary below which a request's saves keep the newest point
  // (SlotCheckpoints::Victim), or 0. A client prompt ends a few rows past its stable boundary (cache_prefix_tokens: the
  // chat template's generation prompt, 3 to 7 rows), and a Pre point leaves more than 8 rows after it, so the
  // prompt's own Pre point lies below the boundary: the old rule (the shortest point leaves) keeps it, and such a
  // request keeps that rule. A prompt that passes its boundary by more is a server continuation job (a think cap: the
  // reasoning and a forced close follow the client's prompt). Its Pre and End points can lie past the boundary, and the
  // client's next prompt resumes below it.
  static size_t KeepBoundary(const Request& state) {
    const size_t boundary = size_t(std::max(state.options.cache_prefix_tokens, 0));
    return boundary && state.options.ids.size() > boundary + size_t(kMaxRows) ? boundary : 0;
  }
  // Part B: the open drops the slot's points above what it keeps (GuardFrontiers' rule). The
  // longest End, Pre or Grid point below the released tail `tail` that gains enough over the disk goes to disk. A fork
  // point is speed only: a fault in it (review M2) loses the point and must not poison the batch (DeviceUpdate).
  void GuardForkPoint(int slot, const ServeRequest& request, const std::optional<BatchResident>& resident,
                      std::optional<int> point, const Resident& tail) {
    size_t keep = 0;
    if (resident) keep = cache_.resume_host && cache_.resume_host(request, *resident) ? 0 : SIZE_MAX;
    else if (point) keep = checkpoints_.At(slot, *point).hist.size();
    const auto floor = [&](size_t rows) { return cache_.fork_floor(std::span<const int>(tail.key.data(), rows), tail.tenant); };
    try {
      if (const auto index = PickForkPoint(checkpoints_, slot, tail.key, tail.tenant, keep, floor, fork_rule_, tail.addons))
        cache_.fork_point(slot, *index, checkpoints_.At(slot, *index), tail.key);
    } catch (const std::exception& error) {
      std::fprintf(stderr, "batch fork_point lost slot=%d tokens=%zu error=%s\n", slot, tail.key.size(), error.what());
    }
  }
  // Returns whether it saved a point (false: no checkpoints, a bypass request, or the slot holds that state).
  // `cut`: the point is the cut buffer's state at that position (cut_save), not the slot's state at the cursor.
  bool SaveCheckpoint(Request& state, CheckpointKind kind, int replay, bool guarded,
                      std::shared_ptr<const PromptOutputs> outputs = nullptr, size_t cut = 0) {
    if (!cache_.checkpoint_save || state.options.cache_control == "bypass" || (cut && !cache_.cut_save)) return false;
    const std::span<const int> below(state.options.ids.data(), cut ? cut : state.cursor);
    const size_t boundary = KeepBoundary(state);
    // Review M1 (cache-thinkcap): a continuation's End point that does not extend (EndExtends) resumes only the
    // continuation prompt, which no client sends. Its save would take the buffer of the continuation's Pre point (the
    // first job's point below the boundary stays: Victim), and the client's next prompt with the reasoning resumes there.
    if (boundary && exact_resume_ && kind == CheckpointKind::End && !cut && !EndExtends(below.size())) return false;
    auto key = Key(state.options, below);
    const AddonSet addons = RequestAddons(state.options);
    const auto victim = checkpoints_.Victim(state.slot, key, kind, state.owner, state.options.tenant, boundary, addons);
    if (!victim) return false;
    // Row 6: with its own Pre point in the slot, a request's End point does not evict
    // another request's point (the point it resumed from: a branch point of the chat). The Pre point serves its next
    // turn and an identical re-send (64 rows more than the End point); the branch point serves an edit or a second
    // follow-up of the earlier prompt, which would else prefill the whole prompt.
    if (exact_resume_ && kind == CheckpointKind::End && !cut && checkpoints_.DisplacesBase(state.slot, *victim, state.owner))
      return false;
    if (cut) cache_.cut_save(state.slot, *victim);
    else cache_.checkpoint_save(state.slot, *victim);
    checkpoints_.Store(state.slot, *victim, {std::vector<int>(below.begin(), below.end()), std::move(key),
                                             replay, guarded, kind, state.owner, {}, state.options.tenant,
                                             std::move(outputs), state.cold_plan && replay == 0, addons});
    return true;
  }
  static crucible::HeadScreenHint RequestHeadScreenHint(const Request& s) {
    return RequestHeadScreenHint(s.options, s.phase);
  }
  static crucible::HeadScreenHint RequestHeadScreenHint(const ServeRequest& options, sampling::Phase phase) {
    if (options.grammar || options.top_logprobs) return crucible::HeadScreenHint::kExact;
    return PhaseHeadScreenHint(options.sampling, options, phase);
  }
  sampling::ShortlistPackets CollectBatchShortlistPackets(const std::vector<uint64_t>& ids) {
    if constexpr (requires { engine_.TargetShortlistPackets(int(ids.size()), 0, sampling::ShortlistRowSpecs{}); }) {
      static_assert(std::is_same_v<decltype(engine_.TargetShortlistPackets(int(ids.size()), 0,
                                                                           sampling::ShortlistRowSpecs{})),
                                   sampling::ShortlistPackets>);
      const int rows = int(ids.size());
      if (rows < 1 || rows > sampling::kShortlistMaxRows) return {};
      sampling::ShortlistRowSpecs specs{};
      bool any = false;
      for (int r = 0; r < rows; ++r) {
        const Request& s = *active_.at(ids[size_t(r)]);
        if (s.options.grammar || s.options.top_logprobs) continue;
        sampling::FillShortlistRowSpec(specs, r, s.ActiveSampling(), std::nullopt, false, &s.penalties);
        any |= specs.k[r] > 0;
      }
      if (!any) return {};
      auto packets = engine_.TargetShortlistPackets(rows, 0, specs);
      if (!packets.empty() && packets.size() != size_t(rows))
        throw std::runtime_error("incorrect shortlist packet width");
      return packets;
    }
    return {};
  }
  sampling::ShortlistPackets CollectVerifyShortlistPackets(const std::vector<uint64_t>& ids,
                                                           const std::vector<int>& firsts,
                                                           const std::vector<VerifySpan>& spans, int rows) {
    if constexpr (requires { engine_.TargetShortlistPackets(rows, 0, sampling::ShortlistRowSpecs{}); }) {
      static_assert(std::is_same_v<decltype(engine_.TargetShortlistPackets(rows, 0, sampling::ShortlistRowSpecs{})),
                                   sampling::ShortlistPackets>);
      if (rows < 1 || rows > sampling::kShortlistMaxRows) return {};
      sampling::ShortlistRowSpecs specs{};
      bool any = false;
      for (size_t i = 0; i < ids.size(); ++i) {
        const Request& s = *active_.at(ids[i]);
        if (s.options.grammar || s.options.top_logprobs) continue;
        const int first = firsts[i];
        const int len = int(spans[i].tokens.size());
        sampling::FillShortlistRowSpec(specs, first, s.ActiveSampling(), std::nullopt, false, &s.penalties);
        any |= specs.k[first] > 0;
        for (int r = 1; r < len; ++r) {
          const auto extra = std::span<const int>(spans[i].tokens).subspan(1, size_t(r));
          sampling::FillPhaseShortlist(specs, first + r, s.options.sampling, s.options, s.phase, &s.penalties, extra);
          any |= specs.k[first + r] > 0;
        }
      }
      if (!any) return {};
      auto packets = engine_.TargetShortlistPackets(rows, 0, specs);
      if (!packets.empty() && packets.size() != size_t(rows))
        throw std::runtime_error("incorrect shortlist packet width");
      return packets;
    }
    return {};
  }
  // `saved`: the row's logits, copied already (fix A); else they are copied from the engine's row `row`. An End
  // resume runs no row, so the engine's buffer then holds a later step's logits: the saved row is the only source.
  int Sample(Request& state, int greedy, int row, const std::shared_ptr<const std::vector<float>>& saved = nullptr,
             sampling::ShortlistPackets packets = {}) {
    if (state.options.grammar) return ConstrainedSample(state, greedy, row, saved);
    const sampling::Options& active = state.ActiveSampling();
    if (!active.HostDraw()) {
      if (greedy < 0 || greedy >= kVocab) throw std::runtime_error("engine returned an invalid token ID");
      if (state.options.top_logprobs) {
        // The row the sampler would copy. The token stays the device's greedy ID; the event carries both.
        state.top = TopLogprobs(saved ? *saved : engine_.CopyLogits(1, row), state.options.top_logprobs);
      }
      return greedy;
    }
    if (!saved && !packets.empty() && !state.options.top_logprobs && row >= 0 && size_t(row) < packets.size()) {
      if (auto dist = sampling::VerifyShortlistPacket(packets[size_t(row)], active, state.penalties))
        return dist->KeyedSample(active.seed, state.options.ids.size() + state.count);
    }
    const auto logits = saved ? *saved : engine_.CopyLogits(1, row);
    // A penalized scoring request: raw log-probabilities (as other engines's default), the penalized greedy token.
    if (state.options.top_logprobs) state.top = TopLogprobs(logits, state.options.top_logprobs);
    // Keyed law: the draw depends only on (seed, absolute position, token), as in serial generation. The penalties
    // see the prompt and the published tokens only, so the draw depends on the request alone.
    return sampling::Draw(logits, active, state.penalties,
                          state.options.ids.size() + state.count);
  }
  // Structured output: the masked target (constraint.h), committed to the request's grammar.
  int ConstrainedSample(Request& state, int greedy, int row, const std::shared_ptr<const std::vector<float>>& saved) {
    Constraint& grammar = *state.options.grammar;
    const sampling::Options& active = state.ActiveSampling();
    const auto copy = [&] { return saved ? *saved : engine_.CopyLogits(1, row); };
    // Penalized: the penalties first, then the grammar's choice (ChoosePenalized); neutral phases skip this.
    if (active.Penalized())
      return ChoosePenalized(grammar, copy(), active, state.penalties,
                             state.options.ids.size() + state.count);
    if (active.temperature == 0) {
      if (greedy < 0 || greedy >= kVocab) throw std::runtime_error("engine returned an invalid token ID");
      return ChooseGreedy(grammar, greedy, copy);
    }
    const auto logits = copy();
    return ChooseKeyed(grammar, logits, active, active.seed,
                       state.options.ids.size() + state.count);
  }
  // The open's grammar: compiled (or cached), then the output so far (constraint_from) replayed through it.
  std::shared_ptr<Constraint> OpenConstraint(const ServeRequest& request) const {
    if (!request.constraint) return nullptr;
    if (!constraint_factory_) throw RecoverableOpenError("constraint_unsupported: this engine has no structured output");
    if (request.top_logprobs) throw RecoverableOpenError("constraint_scoring: a constrained request has no top_logprobs");
    std::shared_ptr<Constraint> grammar;
    try {
      grammar = constraint_factory_(*request.constraint);
    } catch (const ConstraintError& error) {
      throw RecoverableOpenError(error.what());
    }
    if (!grammar) throw RecoverableOpenError("constraint_unsupported: this engine has no structured output");
    if (std::find(request.stop_ids.begin(), request.stop_ids.end(), grammar->StopToken()) == request.stop_ids.end() ||
        !grammar->ExcludeOtherStops(request.stop_ids))
      throw RecoverableOpenError("constraint_stop: a constrained request must stop on the grammar's stop token");
    const int from = request.constraint_from < 0 ? int(request.ids.size()) : request.constraint_from;
    if (size_t(from) > request.ids.size()) throw RecoverableOpenError("constraint_from: the output start is past the prompt");
    for (size_t i = size_t(from); i < request.ids.size(); ++i)
      if (!grammar->Accept(request.ids[i]))
        throw RecoverableOpenError("constraint_replay: the output so far breaks the constraint");
    // Review H1: an output so far that ends on the stop token leaves no legal token for the first sample.
    if (grammar->Terminated()) throw RecoverableOpenError("constraint_replay: the output so far is complete");
    return grammar;
  }
  std::optional<BatchDraftCounts> StepCounts(uint64_t id) const {
    if (!spec_.counts) return std::nullopt;
    return spec_.counts(id);
  }
  std::vector<BatchEvent> Publish(uint64_t id, int token) {
    Request& state = *active_.at(id);
    if (state.options.grammar && state.options.grammar->DeadEnd() && token == state.options.grammar->StopToken())
      return EndDeadEnd(id);
    state.last = token;
    if (++state.count > 1) state.fork_outputs.reset();  // a decode row ran: no sibling can fork this state
    if (state.penalties.Active()) state.penalties.Add(token);
    state.phase = state.options.Next(state.phase, token);
    const bool stopped = Stops(state, token);
    const BatchEvent event{id, state.generation, token, false, stopped, state.options.ids.size(), state.count,
                           state.prefill, state.decode, state.cached,
                           kv_pool_ ? kv_pool_->CachedBytes() : (cache_.bytes ? cache_.bytes() : 0),
                           state.restore, state.capture, state.cache_shared};
    std::vector<BatchEvent> events{event};
    events.back().cache_tail = state.from_tail;
    events.back().logprobs = std::move(state.top);
    events.back().tail_replay = state.tail_replay;
    events.back().slot_resume = state.slot_resume;
    events.back().checkpoint_resume = state.from_checkpoint;
    events.back().frontier_copy = state.frontier_copy;
    events.back().end_resume = state.end_resumed;
    if (CanSaveTail(state.options)) state.generated.push_back(token);
    if (state.pause_at) state.output.push_back(token);
    if (stopped || state.count >= size_t(state.options.max_tokens)) {
      BatchEvent done = events.front();
      done.token.reset();
      done.logprobs.clear();
      done.done = true;
      done.cache_saved_tokens = state.saved_tokens;
      done.cache_save_refused = state.refused;
      done.cache_miss = state.diag.miss;
      done.closest_tokens = state.diag.shared;
      done.closest_age_s = state.diag.age_s;
      done.closest_outcome = state.diag.outcome;
      done.ledger = state.ledger;
      done.ledger_reported = state.ledger_set;
      done.handover_drain_s = state.handover_drain_s;
      done.slots_durable = state.slots_durable;
      done.slot_context = contexts_[size_t(state.slot)];
      done.rope = state.options.rope;
      done.rope_report = rope_setting_.allow != RopeMode::Plain;
      done.rope_counters = rope_counters_;
      const bool spec = state.spec;
      if (spec && spec_.stats) done.draft = spec_.stats(id);
      if (state.options.grammar) done.constraint = state.options.grammar->counts;
      events.push_back(done);
      if (CanSaveTail(state.options))
        tails_.push_back({id, state.slot, state.options, std::move(state.generated),
                          spec && spec_.replay ? spec_.replay(id) : 0,
                          {state.from_tail && !state.from_checkpoint, state.tail_guarded, state.slot}});
      const int slot = state.slot;
      if (kv_pool_) kv_pool_->ReleaseSlot(slot, kv_pool_->SlotTokenCount(slot), /*keep_in_cache=*/true);
      slot_used_[size_t(slot)] = ++resident_tick_;
      MarkSlotLoopIdle(slot);
      active_.erase(id);
      if (spec) spec_.close(id);
    } else if (state.pause_at && state.count >= state.pause_at) {
      state.held = true;
      BatchEvent held{id, state.generation};
      held.held = true;
      events.push_back(std::move(held));
    }
    return events;
  }
  E& engine_;
  const int slots_;
  std::vector<int> contexts_;
  // Y2: the process RoPE setting (CRUCIBLE_ROPE_MODE), the mode that each slot's sequence holds, and the counters.
  const RopeSetting rope_setting_ = RopeSettingFromEnv();
  std::vector<RopeMode> slot_rope_;
  std::vector<AddonSet> slot_addons_;
  std::optional<LoopPassPool> loop_pool_;
  static constexpr bool kDefaultMaskedAblateWithStock = requires(E& e) { e.SetStreamAblate(0, true); };
  BucketPlannerOptions addon_bucket_options_{kMaxStreams, kDefaultMaskedAblateWithStock};
  BatchRopeCounters rope_counters_;
  bool poisoned_ = false;
  std::optional<size_t> prefill_cursor_;
  size_t prefill_restored_ = 0;
  std::vector<PromptEnd> prompt_ends_;
  InterleaveCheck check_;
  BatchCacheHooks cache_;
  QsaUnifiedKvController* kv_pool_ = nullptr;
  int prefill_checkpoint_interval_ = 0;
  BatchSpecHooks spec_;
  ConstraintFactory constraint_factory_;
  std::vector<FinishedTail> tails_;
  std::vector<std::optional<Resident>> resident_;
  SlotCheckpoints checkpoints_;
  uint64_t append_owner_ = 0;  // counts down from the top, so it meets no request ID
  uint64_t resident_tick_ = 0;
  std::array<uint64_t, kMaxStreams> slot_used_{};  // per slot: when its last request ended (Affinity)
  std::array<uint64_t, kMaxStreams> generations_{};
  uint64_t verify_turn_ = 0;
  size_t pre_end_min_ = 0;    // SetPreEnd (0: off)
  int core_rows_ = kPrefillLaunchCoreRows;
  bool exact_resume_ = false;  // SetExactResume
  ForkRule fork_rule_;  // SetForkRule
  bool twin_ = false;          // SetTwin
  size_t pre_margin_ = kPreEndMargin, header_min_ = kHeaderMinRows;  // SetSavePoints
  int pass_rows_ = kMaxRows;  // SetPassRows
  int wide_from_ = 0;         // SetPassRows: decoders from which a pass uses pass_rows_ (0: always)
  int engine_max_pass_rows_ = kPackedRows;  // SetPassRows: engine MaxPassRows ceiling in automatic mode
  std::map<uint64_t, std::unique_ptr<Request>> active_;
};
}  // namespace crucible
