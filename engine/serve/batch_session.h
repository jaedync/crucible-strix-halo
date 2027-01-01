// One caller owns the engine. The frontend selects ready requests without blocking peers.
#pragma once
#include "../exl3/head_screen_policy.h"
#include "../layers/numerics.h"
#include "../model/flashnext/prefill_launch.h"
#include "../runtime/batch_spec_contract.h"
#include "../runtime/draft_warmup.h"
#include "../runtime/fatal.h"
#include "../runtime/fork_point.h"
#include "../runtime/kv_pool_release.h"
#include "../runtime/loop_pass_pool.h"
#include "../runtime/packed_rows_option.h"
#include "../runtime/phase_routing.h"
#include "../runtime/prefill_checkpoints.h"
#include "../runtime/prefill_interleave.h"
#include "../runtime/qwen4_kv_pool.h"
#include "../runtime/sampling_penalty.h"
#include "../runtime/slot_checkpoints.h"
#include "../runtime/spec_span.h"
#include "batch_event.h"
#include "batch_session_hooks.h"
#include "cache_status.h"
#include "draft_caps.h"
#include "draft_tally.h"
#include "prefill_batch_plan.h"
#include "prompt_matches.h"
#include "serve_protocol.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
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
  std::vector<AddonBucket> PlanStepBuckets(const std::vector<uint64_t>& ids, const BucketPlannerOptions& options) const;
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
  // Mid-decode recurrent checkpoints default to 512 tokens (8 pages) instead of every 64-token page:
  // each 83-145 MiB host copy + GDN fold stalls GPU decode by 15-42 ms and evicts 8x more cache entries.
  // FinishTailPageBeforeRelease still saves any completed 64-token page once at turn end.
  static constexpr size_t kDefaultDecodeCheckpointInterval = 8 * kKvPageTokens;
  void SetDecodeCheckpointInterval(size_t interval) {
    if (interval != 0 && (interval % kKvPageTokens) != 0)
      throw std::invalid_argument("decode_checkpoint_interval must be 0 or a multiple of 64");
    if (interval > 0 && !kv_pool_)
      throw std::invalid_argument("decode_checkpoint_interval requires unified paged KV");
    decode_checkpoint_interval_ = interval;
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
  std::vector<BatchEvent> Open(uint64_t id, const ServeRequest& submitted, bool deferred = false, BatchFork fork = {});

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
  std::vector<BatchEvent> Append(uint64_t id, const ServeRequest& request);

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
  BatchStage Stage(const ServeRequest& request, size_t position = 0, bool read = true, uint64_t job = 0) const;

  // Interleaved prefill: verify passes for `decoders` run between the layers of a bulk
  // chunk, every `every` layers; `part` receives each pass's events, tail saves done, before the chunk continues.
  // Decoders that finish drop out of later passes. A small-row chunk runs no pass.
  using PartSink = std::function<void(std::vector<BatchEvent>)>;
  std::vector<BatchEvent> Prefill(uint64_t id, const std::vector<uint64_t>& decoders = {}, int every = 0,
                                  const PartSink& part = {});

  // Multi-slot short-prefill batch: shares dense and MoE weight reads across >= 2 cold single-chunk short prompts
  // (<= 1024 tokens each, sum <= PrefillLaunchRows) while running per-slot PLE, QSA, GDN, and prefix-cache checks.
  // Any request that hits cache, needs vision, or is ineligible falls back cleanly to single-slot Prefill(id).
  std::vector<BatchEvent> PrefillBatch(const std::vector<uint64_t>& ids);

  void RunPrefillBatchBucket(const PrefillBatchBucket& bucket, std::vector<BatchEvent>& all_events,
                             std::vector<uint64_t>& fallback);

  // The rest of a published prompt end: the final chunk's MTP warm-up, the draft start and the End
  // checkpoint. The serve loop calls it after each command's events; every command calls it first.
  void SettlePromptInsideDevice(int min_decoders = 0);
  void SettlePrompt() {
    if (prompt_ends_.empty()) return;
    DeviceUpdate([&] { SettlePromptInsideDevice(); });
  }
  // The serve loop's call after a command's boundary: the text of a failed prompt end (the session is then poisoned),
  // which the loop sends as an error event.
  std::optional<std::string> TrySettlePrompt();

  std::vector<BatchEvent> Step(const std::vector<uint64_t>& ids);

  // Rows of one packed verification pass (packed_rows_option.h): kMaxRows unless set. A fixed cap of 9 to 16 needs
  // an engine that runs such passes (Engine::MaxPassRows); else this refuses it. With wide_from > 0 (automatic),
  // a pass of fewer decoders uses kMaxRows, and the setting falls back to kMaxRows where a wide pass cannot run
  // (fewer slots than wide_from: then the engine is not asked, because its first MaxPassRows call builds the
  // 16-row plans). Speed only: the rows never change a request's output.
  void SetPassRows(int rows, int wide_from = 0);
  int PassRows() const { return pass_rows_; }
  int WideFrom() const { return wide_from_; }
  int PackedCap(int decoders) const {
    const int cap = PackedPassRowCap(pass_rows_, wide_from_, decoders);
    return wide_from_ > 0 ? std::min(engine_max_pass_rows_, cap) : cap;
  }
  // Largest packed verification pass width reachable for 1..slots_ active decoders (non-monotonic caps,
  // e.g. Qwen4 C=3 at 24 vs C=4 at 16, require scanning 1..slots_ rather than only PackedCap(slots_)).
  int MaxPackedCap() const {
    int cap = 0;
    for (int c = 1; c <= slots_; ++c) cap = std::max(cap, PackedCap(c));
    return std::max(pass_rows_, cap);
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
      if (!events.empty() || PromptSent(*active_.at(id))) return events;
    }
  }

 public:
  std::vector<BatchEvent> SpecStep(uint64_t id);

  void Close(uint64_t id);

 private:
  struct Request;
  // A PD sender publishes no first token, so a sent prompt still looks like a waiting one.
  static bool PromptSent(const Request& state) {
    return state.last < 0 && state.cursor >= state.options.ids.size() && !state.end_outputs;
  }
  // Slot forks need the paged pool, with none of the hooks that keep or move whole slot states.
  bool ForksOn() const {
    return kv_pool_ && !cache_.pd_claim && !cache_.pd_export && !cache_.restore && !cache_.checkpoint_save;
  }
  void MarkSlotLoopIdle(int slot) {
    if (loop_pool_) loop_pool_->MarkSlotIdle(slot);
  }
  bool CanSaveRecurrentCheckpoint(uint64_t id, bool spec) const {
    return !(spec && spec_.replay && spec_.replay(id) > 0);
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
    ServeRequest options;  // the end of the request moves it to its tail (FinishedTail); no other step changes it
    int last = -1;
    bool forked = false;
    double tok_conf = 0;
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
      if (int64_t(at) < options.think_moe_start) return sampling::Phase::Output;
      return options.think_moe_end > int64_t(at) ? sampling::Phase::Thinking : options.Initial();
    }
    // A native prompt's tenant deliberately omits the decode width. Its partial page must
    // never enter the prefix tree after even one routed row has been written to the tail.
    bool PrivateDecode() const { return options.NativePrompt() || Route(phase) != Route(options.Initial()); }
    // `penalties`: a history to use in place of a new one of the prompt (Append).
    Request(uint64_t id, int slot, uint64_t generation, const ServeRequest& options,
            std::shared_ptr<Constraint> grammar = nullptr, std::optional<sampling::PenaltyHistory> penalties = {})
        : id(id), slot(slot), generation(generation), options(WithGrammar(options, std::move(grammar))),
          spec(options.spec > 0 && options.max_tokens > 1),
          penalties(penalties ? std::move(*penalties)
                              : sampling::RequestPenalties(options.ids, options.sampling, options, kVocab)),
          phase(options.Initial()) {}
    static ServeRequest WithGrammar(const ServeRequest& options, std::shared_ptr<Constraint> grammar) {
      ServeRequest copy = options;
      copy.grammar = std::move(grammar);
      return copy;
    }
  };
  void BindRoute(const Request& state, sampling::Phase phase) {
    if constexpr (requires { engine_.SetServeConfidence(false); })
      engine_.SetServeConfidence(state.options.crucible_confidence);
    if constexpr (requires { engine_.SetPhaseRouting(0, false); }) {
      const auto [k, alpha] = state.Route(phase);
      engine_.SetPhaseRouting(k, alpha);
    }
  }
  void BindRoute(const Request& state) { BindRoute(state, state.phase); }
  // One pass can include unrelated jobs. Keep the head readout on if any target row needs it.
  template <class Entries, class Id>
  void BindScores(const Entries& entries, Id id) {
    if constexpr (requires { engine_.ServeConfidenceReady(); }) {
      if (engine_.ServeConfidenceReady())
        engine_.SetServeConfidence(std::any_of(entries.begin(), entries.end(), [&](const auto& entry) {
          return active_.at(id(entry))->options.crucible_confidence;
        }));
    }
  }
  // A published first token whose prompt end waits for SettlePrompt; `start`: the final chunk's first row.
  // `batch_offset` >= 0 marks a span from PrefillBatch whose trunk stacks stay in PrefillH(R) at `batch_offset`.
  struct PromptEnd { uint64_t id; size_t start; int rows; bool bulk; int token; int batch_offset = -1; };
  void FinishPrompt(Request& state, int token) {
    if (state.spec) spec_.first(state.id, token);
    // The prompt end: a next prompt that leaves this request's output (a token split, dropped reasoning, a retry)
    // resumes here and prefills only the rest. With outputs (fix A) an identical prompt resumes here with no row.
    SaveCheckpoint(state, CheckpointKind::End, 0, false, std::exchange(state.outputs, nullptr));
  }
  bool Stops(const Request& state, int token) const {
    const auto& stops = state.options.stop_ids;
    return std::find(stops.begin(), stops.end(), token) != stops.end();
  }
  // Whether publishing `token` ends the request (Publish).
  bool Ends(const Request& state, int token) const {
    return Stops(state, token) || state.count + 1 >= size_t(state.options.max_tokens);
  }
  // The stop token of a grammar that has no legal token left (EndDeadEnd).
  static bool DeadEnd(const Request& state, int token) {
    const auto& grammar = state.options.grammar;
    return grammar && grammar->DeadEnd() && token == grammar->StopToken();
  }
  static void CheckToken(int token) {
    if (token < 0 || token >= kVocab) throw std::runtime_error("engine returned an invalid token ID");
  }
  // Whether a request ends inside the tokens of one step.
  bool EndsWithin(const Request& state, std::span<const int> tokens) const {
    size_t count = state.count;
    for (const int token : tokens) {
      CheckToken(token);
      if (Stops(state, token) || ++count >= size_t(state.options.max_tokens) || DeadEnd(state, token)) return true;
    }
    return false;
  }
  static void AppendEvents(std::vector<BatchEvent>& to, std::vector<BatchEvent>&& from) {
    to.insert(to.end(), std::make_move_iterator(from.begin()), std::make_move_iterator(from.end()));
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
  // What one open chose, before its device work.
  struct OpenPlan {
    AddonSet addons;
    LoopPassPool::ReclaimPlan loop;
    bool rope_change = false, addon_change = false;
    size_t plain_tokens = 0;  // the plain state that a RoPE crossing cannot use
    bool held = false;        // the slot holds the tail of its last request
    // At most one of the three: the slot's tail, another slot's Frontier point (slot, index), a point of the slot.
    std::optional<BatchResident> resident;
    std::optional<std::pair<int, int>> donor;
    std::optional<int> point;
    const char* point_kind = nullptr;
    bool from_frontier = false;
    std::optional<std::pair<size_t, size_t>> left;  // the slot tail's length, and the part that the prompt repeats
    LedgerTiers ledger_tiers;
    int slots_durable = -1;
    std::optional<Resident> released;
  };
  // The paged slot of an open. An open that throws gives the slot back.
  struct PagedOpen {
    QsaOpenResult result;
    double start = 0;
    QsaUnifiedKvController* pool = nullptr;
    int slot = -1;
    bool committed = false;
    PagedOpen() = default;
    PagedOpen(const PagedOpen&) = delete;
    PagedOpen& operator=(const PagedOpen&) = delete;
    ~PagedOpen() {
      if (committed || !pool) return;
      try {
        pool->ReleaseSlot(slot, 0, /*keep_in_cache=*/false);
      } catch (...) {
      }
    }
  };
  // The tokens of one request from one decode pass. `speculative`: the pass counted its drafts.
  struct StepOutput {
    uint64_t id = 0;
    std::vector<int> tokens;
    double elapsed = 0;
    bool speculative = false;
  };
  // A generated tail can cross the route boundary at a different position from a later prompt.
  // Use the same condition for the pinned reserve, token history and final save.
  bool CanSaveTail(const ServeRequest& request) const {
    return cache_.tail && !request.think_moe_top_k && request.cache_control != "bypass";
  }
  // x4-tail: a bulk launch with joins at the request's cursor. `spec.ledger` is
  // the start of the last launch that the plan without joins runs in it, and `cut_window` the start of that plan's
  // launch that ends at the cut.
  struct JoinedLaunch {
    int rows = 0;
    size_t cut = 0, cut_window = 0;
    PrefillJoinSpec spec;
  };
  // One prefill launch: its rows, its joins and the save points in it.
  struct LaunchPlan {
    int step = 0, rows = 0;
    bool bulk = false, merged = false;  // merged: whole grid chunks can merge, here and in the launches after it
    std::optional<JoinedLaunch> joined;
    size_t pre = 0;  // the end Pre point that a chunk end can still save (0: none)
    bool pre_cut = false, header_cut = false;
    size_t paged_cut = 0;  // the page boundary inside the launch whose state the engine copies (PlanPagedCut; 0: none)
    // A shorter launch keeps no join and no cut.
    void Limit(int limit) {
      if (limit >= rows) return;
      rows = limit;
      joined.reset();
      pre_cut = header_cut = false;
      paged_cut = 0;
    }
  };
  // the Pre point at `pre` (inside the launch that just ran) from the cut buffer.
  void SaveCutPre(Request& state, size_t pre) {
    if (SaveCheckpoint(state, CheckpointKind::Pre, 0, false, nullptr, pre) && cache_.pre_saved)
      cache_.pre_saved(state.slot, pre);
  }
  // Save points: the shared-header point at `point` (inside the launch that just ran) from the cut buffer.
  void SaveCutHeader(Request& state, size_t point) {
    if (SaveCheckpoint(state, CheckpointKind::Pre, 0, false, nullptr, point) && cache_.header_saved)
      cache_.header_saved(state.slot, point);
  }
  // The prompt rows behind the cursor were read: their image embeddings go.
  void ReleaseReadImages(const Request& state) {
    if constexpr (requires { engine_.ReleaseImageRows(engine_.ActiveSequence(), size_t{0}); })
      engine_.ReleaseImageRows(engine_.ActiveSequence(), state.cursor);
  }
  // Reserves room for the tail that the request can leave.
  void ExpectTail(const Request& state) {
    if (!cache_.expect || !CanSaveTail(state.options)) return;
    const size_t output = size_t(std::max(state.options.max_tokens, 0));
    cache_.expect(state.options, state.slot, state.options.ids.size() + std::min(output, kTailExpectRows));
  }
  uint64_t CacheAttempts() const { return cache_.status ? cache_.status().attempts : 0; }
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
  // Y2: sets the RoPE mode of `slot` (the engine refuses a change on a sequence that holds a token).
  void SetSlotRope(int slot, RopeMode mode) {
    if constexpr (requires { engine_.SetStreamRope(slot, mode); }) engine_.SetStreamRope(slot, mode);
    else if (mode != RopeMode::Plain) throw std::logic_error("this engine serves no YaRN requests");
    slot_rope_[size_t(slot)] = mode;
  }
  std::vector<int> Key(const ServeRequest& request, std::span<const int> tokens) const {
    return cache_.key ? cache_.key(request, tokens) : RequestCacheKey(request, tokens);
  }
  // Whether the key of the request's tokens is the tokens themselves.
  bool TokensAreKey(const ServeRequest& request) const {
    return request.images.empty() && (!cache_.key || cache_.text_key);
  }
  // The whole prompt's key for one decision. `request` and the states of the slots must not change while it lives.
  PromptMatches Matches(const ServeRequest& request) const {
    if (TokensAreKey(request)) return PromptMatches(std::span<const int>(request.ids));
    return PromptMatches(Key(request, request.ids));
  }
  // a prompt state at `point` resumes a prompt of `length` tokens as a cold prefill does (bulk rows, no
  // small-row head): on a core-part cut (fix1), or off it where the QSA union tiles keep their 4-row grid and more than
  // 8 rows follow (the GDN scan carries its lazy scale; fewer rows run the small-row
  // kernels).
  bool BulkResumes(size_t point, size_t length) const {
    return point % size_t(core_rows_) == 0 || (point % size_t(kQsaUnionTileRows) == 0 && length > point + size_t(kMaxRows));
  }
  // Exact resume: whether an End point of `at` rows can resume a longer prompt (PointFits): on the QSA tile grid,
  // more than 8 rows, and bulk rows only. Any other End point resumes only a prompt that repeats it (fix A).
  bool EndExtends(size_t at) const {
    return at % size_t(kQsaUnionTileRows) == 0 && at > size_t(kMaxRows) && BulkEnd(at) == at;
  }
  bool FrontiersOn() const {
    return cache_.frontier && cache_.frontier_fits && cache_.handover && cache_.checkpoint_save &&
           cache_.checkpoint_load && (!cache_.resume || cache_.resume_host);
  }
  // the session frontier at the cursor stays in the slot (a Frontier point) when the slot has a buffer for it.
  bool KeepFrontier(Request& state) { return KeepFrontierAt(state, state.cursor, false); }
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
  static crucible::HeadScreenHint RequestHeadScreenHint(const Request& s) {
    return RequestHeadScreenHint(s.options, s.phase);
  }
  static crucible::HeadScreenHint RequestHeadScreenHint(const ServeRequest& options, sampling::Phase phase) {
    if (options.grammar || options.top_logprobs) return crucible::HeadScreenHint::kExact;
    return PhaseHeadScreenHint(options.sampling, options, phase);
  }
  std::optional<BatchDraftCounts> StepCounts(uint64_t id) const {
    if (!spec_.counts) return std::nullopt;
    return spec_.counts(id);
  }

  // batch_session_validate.h: the checks of an open or append, before any state changes
  void ValidateOpen(uint64_t id, const ServeRequest& request) const;
  static void CheckAppend(const Request& old, const ServeRequest& request);
  void ValidateRequest(const ServeRequest& request) const;
  std::shared_ptr<Constraint> OpenConstraint(const ServeRequest& request) const;

  // batch_session_open.h: the open of a request, its fork from a sibling, and the append to a held one
  void PlanLoopSlot(int slot, OpenPlan& plan) const;
  void OpenPagedSlot(uint64_t id, int slot, const ServeRequest& request, PagedOpen& paged);
  BatchCacheHooks::PdRestore ClaimPrompt(uint64_t id, const ServeRequest& submitted, int& slot, OpenPlan& plan,
                                         PagedOpen& paged, std::unique_ptr<ServeRequest>& local);
  void PlanResume(int slot, const ServeRequest& request, const PromptMatches& prompt, OpenPlan& plan);
  LedgerTiers NearestTiers(const ServeRequest& request, const AddonSet& addons, const PromptMatches& prompt) const;
  void OpenOnDevice(const ServeRequest& request, const OpenPlan& plan, const PagedOpen& paged,
                    const BatchCacheHooks::PdRestore& pd_restore, std::unique_ptr<Request>& state);
  void LeaveSlotState(int slot, const ServeRequest& request, const OpenPlan& plan);
  void RestorePaged(Request& owned, const PagedOpen& paged, const BatchCacheHooks::PdRestore& pd_restore);
  BatchRestore RestorePoint(Request& owned, int point);
  void RestoreFromTiers(Request& owned, const OpenPlan& plan, const BatchCacheHooks::PdRestore& pd_restore);
  bool RestoredColdPlan(const Request& owned, const OpenPlan& plan, const BatchRestore& hit) const;
  void ReportRestore(Request& owned, const OpenPlan& plan, const BatchRestore& hit);
  BatchEvent DeferredOpenEvent(uint64_t id) const;
  void BindSlotModes(int slot, const AddonSet& addons, RopeMode rope);
  void BindRequestImages(Request& owned);
  static bool SamePromptRows(const ServeRequest& donor, const ServeRequest& request);
  const Request* ForkDonor(uint64_t from, const Request& state) const;
  bool OpenFork(uint64_t id, const ServeRequest& request, int slot, const AddonSet& addons,
                const std::shared_ptr<Constraint>& grammar, uint64_t from);
  void ReclaimLoopVictim(int victim);
  static std::vector<ImageSpanDesc> ToImageSpanDescs(const std::vector<ImageInput>& imgs);
  int SlotsDurable();
  size_t PlainStateTokens(const ServeRequest& request) const;

  // batch_session_slots.h: the slot of a request and the states that a slot keeps
  int FreeSlot(const ServeRequest& request, const PromptMatches& prompt) const;
  bool Resumable(int slot, const ServeRequest& request, const PromptMatches& prompt) const;
  std::tuple<int, size_t, uint64_t> Affinity(int slot, const ServeRequest& request, const PromptMatches& prompt) const;
  std::optional<int> Checkpoint(int slot, const ServeRequest& request, const PromptMatches& prompt) const;
  size_t BulkEnd(size_t length) const;
  std::optional<int> BestPoint(int slot, const ServeRequest& request, const PromptMatches& prompt) const;
  template <class Accept>
  std::optional<int> BestPoint(int slot, const ServeRequest& request, const PromptMatches& prompt, Accept accept) const;
  bool PointFits(const ServeRequest& request, size_t length, const SlotCheckpoint& point) const;
  bool KeepFrontierAt(Request& state, size_t cursor, bool from_cut);
  void GuardFrontiers(int slot, const ServeRequest& request, const std::optional<BatchResident>& resident,
                      std::optional<int> point);
  void GuardForkPoint(int slot, const ServeRequest& request, const std::optional<BatchResident>& resident,
                      std::optional<int> point, const Resident& tail);
  bool SaveCheckpoint(Request& state, CheckpointKind kind, int replay, bool guarded,
                      std::shared_ptr<const PromptOutputs> outputs = nullptr, size_t cut = 0);

  // batch_session_copies.h: the points that a request copies from another slot
  std::optional<std::pair<int, int>> HeaderDonor(const Request& state, int own, const PromptMatches& prompt) const;
  void HeaderCopy(Request& state, const PromptMatches& prompt);
  std::optional<std::pair<int, int>> TwinDonor(const Request& state, const PromptMatches& prompt) const;
  bool TwinCopy(Request& state, std::optional<std::pair<int, int>> donor);
  bool SharedFrontierCopy(Request& state, size_t over, const PromptMatches& prompt);
  std::optional<std::pair<int, int>> Donor(int slot, const ServeRequest& request, const PromptMatches& prompt,
                                           std::span<const int> excluded = {}) const;
  BatchRestore CopyFrontier(int slot, const ServeRequest& request, std::pair<int, int> donor);

  // batch_session_launch.h: the rows, joins and save points of one prefill launch
  LaunchPlan PlanLaunch(const Request& state, bool alone) const;
  int CorePointRows(const Request& state, int step, int rows) const;
  bool MergesChunks(const Request& state, const LaunchPlan& launch, bool alone) const;
  std::pair<int, std::optional<JoinedLaunch>> PlanRows(const Request& state, const LaunchPlan& launch, bool alone,
                                                       size_t point, bool capture_cut) const;
  void PlanSavePoints(const Request& state, bool alone, LaunchPlan& launch) const;
  std::pair<size_t, bool> PickCut(const Request& state, const LaunchPlan& launch, int planned, size_t margin,
                                  size_t header) const;
  int PhaseRows(int width) const;
  void LimitPhaseRows(const Request& state, LaunchPlan& launch) const;
  size_t PreEndPoint(const Request& state, int step) const;
  bool SavePointReady(const Request& state, int step) const;
  size_t PreMarginPoint(const Request& state, int step) const;
  size_t HeaderPoint(const Request& state, int step) const;
  bool PreEndExact(const Request& state, int step) const;
  bool PreCutReady(const Request& state, bool alone) const;
  void PlanPagedCut(const Request& state, bool alone, LaunchPlan& launch) const;
  bool PagedCutReady(const Request& state, const LaunchPlan& launch, int cut, bool alone) const;
  size_t PreCutWindow(const Request& state, int step, size_t pre) const;
  static bool SplitAtCapture(size_t capture, size_t launch_end, size_t point);
  JoinedLaunch JoinLaunch(const Request& state, int step, bool capture_cut = true) const;

  // batch_session_prefill.h: prefill commands and the prompt end
  std::optional<std::vector<BatchEvent>> PrepareNextImage(uint64_t id);
  std::vector<BatchEvent> PrefillOnDevice(uint64_t id, PrefillBetween* between, const bool& aborted,
                                          std::function<void()>& send);
  void CopyFromPeers(Request& state);
  void PrepareLaunch(const Request& state, LaunchPlan& launch);
  HeadScreenHint PromptHint(const Request& state, bool final) const;
  void KeepPromptOutputs(Request& state, int greedy, int row);
  std::vector<BatchEvent> FinishLaunch(Request& state, const LaunchPlan& launch, int greedy, double start,
                                       std::function<void()>& send);
  void AdvancePrompt(Request& state, int rows, bool checkpoint);
  void KeepPagedPrompt(const Request& state, bool checkpoint);
  void SavePagedCut(const Request& state, const LaunchPlan& launch);
  void SaveChunkEnd(Request& state, const LaunchPlan& launch, double start);
  void KeepForkOutputs(Request& state, int greedy, int row);
  std::vector<BatchEvent> ResumeEnd(Request& state);
  void SaveCut(Request& state, size_t cut);

  // batch_session_decode.h: decode steps, packed verification and the token choice
  std::set<uint64_t> CommitPending(const std::vector<uint64_t>& ids, std::vector<BatchEvent>& events);
  void RunStepBucket(const AddonBucket& bucket, const std::map<int, uint64_t>& slot_to_id,
                     std::map<uint64_t, StepOutput>& outputs);
  HeadScreenHint PassHeadHint(const std::vector<uint64_t>& ids, HeadScreenHint hint) const;
  std::vector<bool> CheckVerify(const std::vector<uint64_t>& ids) const;
  std::vector<BatchEvent> VerifyEvents(const std::vector<uint64_t>& ids, const std::vector<bool>& speculative);
  std::vector<StepOutput> RunVerifyBucket(const std::vector<uint64_t>& ids, const std::vector<bool>& speculative);
  std::vector<VerifySpan> ProposeSpans(const std::vector<uint64_t>& ids, const std::vector<bool>& speculative);
  std::map<uint64_t, VerifySpan> ProposeGrouped(const std::vector<uint64_t>& ids, const std::vector<int>& caps);
  std::vector<std::vector<int>> AcceptSpans(const std::vector<uint64_t>& ids, const std::vector<VerifySpan>& spans,
                                            const std::vector<int>& firsts, std::span<const int> greedy);
  void CheckRows(const std::vector<uint64_t>& ids, const std::vector<VerifySpan>& spans, const std::vector<int>& firsts,
                 const std::vector<std::vector<int>>& outputs, const std::vector<std::vector<float>>& checked);
  sampling::ShortlistPackets CollectBatchShortlistPackets(const std::vector<uint64_t>& ids);
  sampling::ShortlistPackets CollectVerifyShortlistPackets(const std::vector<uint64_t>& ids,
                                                           const std::vector<int>& firsts,
                                                           const std::vector<VerifySpan>& spans, int rows);
  int Sample(Request& state, int greedy, int row, const std::shared_ptr<const std::vector<float>>& saved = nullptr,
             sampling::ShortlistPackets packets = {}, std::span<const uint32_t> prefilled_mask = {});
  int ConstrainedSample(Request& state, int greedy, int row, const std::shared_ptr<const std::vector<float>>& saved,
                        std::span<const uint32_t> prefilled_mask = {});

  // batch_session_publish.h: token publication and the end of a request
  void PublishOutputs(const std::vector<StepOutput>& outputs, std::vector<BatchEvent>& events);
  void MaybeSaveDecodeRecurrentCheckpoint(uint64_t id, int slot, bool spec, size_t prev_tokens,
                                          size_t committed_tokens, size_t live_tokens, bool turn_end = false);
  void FinishTailPageBeforeRelease(uint64_t id, std::span<const int> tokens);
  bool CommitRows(uint64_t id, std::span<const int> tokens, std::optional<BatchDraftCounts>& counts,
                  std::vector<BatchEvent>& events);
  void PublishTokens(uint64_t id, std::span<const int> tokens, std::optional<BatchDraftCounts>& counts,
                     std::vector<BatchEvent>& events);
  std::vector<BatchEvent> EndDeadEnd(uint64_t id);
  void ApplyPausedSlots(const std::vector<QsaPausedSlot>& paused, std::vector<BatchEvent>& events);
  void PublishPoolLimit(uint64_t id, std::span<const int> tokens, std::optional<BatchDraftCounts> counts,
                        std::vector<BatchEvent>& events);
  void SaveTails(std::vector<BatchEvent>* events);
  void NoteSave(uint64_t tried, size_t& tokens, std::string& refused) const;
  std::vector<BatchEvent> Publish(uint64_t id, int token);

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
  size_t decode_checkpoint_interval_ = kDefaultDecodeCheckpointInterval;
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

// The member definitions, one header for each concern. Each includes this file, so it also stands alone.
#include "batch_session_validate.h"
#include "batch_session_open.h"
#include "batch_session_slots.h"
#include "batch_session_copies.h"
#include "batch_session_launch.h"
#include "batch_session_prefill.h"
#include "batch_session_decode.h"
#include "batch_session_publish.h"
