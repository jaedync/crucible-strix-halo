// What a batched serve session asks of its caches and of its speculative decoder: the hook tables and their values.
#pragma once
#include "../runtime/batch_spec_contract.h"
#include "../runtime/prefix_links.h"
#include "../runtime/slot_checkpoints.h"
#include "../model/flashnext/prefill_launch.h"
#include "batch_event.h"
#include "cache_status.h"
#include "serve_protocol.h"
#include <algorithm>
#include <atomic>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace crucible {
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
  return CommonPrefix(a, b);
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
// `in_slot(key, tenant)`: `key` is a prefix of a state of `tenant` that a slot holds or runs (that session's points
// leave for a read only through the disk, BatchReadQueue::MayTakeFor).
struct BatchStageQueue {
  size_t position = 0;
  bool read = true;
  std::function<bool(std::span<const int> key, const StateTenant& tenant)> in_slot;
  uint64_t job = 0;  // the server's tag of the turn (log lines only, fix 2 item 10)
};
// How a finished request started: from a previous tail (`replayed`), and whether that tail was guarded. `slot`: the
// slot that holds the finished state.
struct BatchTailSource { bool replayed = false, guarded = false; int slot = -1; };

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
  // `key` returns the tokens of a request without images unchanged, so the session reads the prompt with no copy.
  bool text_key = false;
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
}  // namespace crucible
