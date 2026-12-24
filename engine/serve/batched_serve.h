// Opt-in protocol. Each command completes before the frontend sends another command.
#pragma once
#include "batch_session.h"
#include "batch_serve_loop.h"
#include "batched_serve_protocol.h"
#include "batched_serve_settings.h"
#include "serve_line.h"
#include "batch_conversation_cache.h"
#include "batch_state_disk.h"
#include "pd_native.h"
#include "batch_mtp_history.h"
#include "slot_base.h"
#include "draft_tally.h"
#include "handover_spill.h"
#include "state_stop.h"
#include <atomic>
#include <csignal>
#include <chrono>
#include <thread>
#include "../runtime/draft_accept.h"
#include "../runtime/draft_policy.h"
#include "../runtime/draft_stop.h"
#include "../runtime/draft_value.h"
#ifndef QWEN4_MODEL_TARGET
#include "../runtime/sampling_shortlist.h"
#endif
#include "../runtime/prefill_checkpoints.h"
#include "../runtime/prefill_rows.h"
#include "../switches.h"
#include "../runtime/constraint_vocab.h"
#include <numeric>
#include <tuple>

// The MTP side of full-window snapshots (BatchSpecDecoder). For each slot: its MTP
// pair buffers, and the MTP history that the slot's MTP cache and carry hold (batch_mtp_history.h).
struct BatchMtpSlots {
  // The floats of one slot's carry (Carry): one trunk stack row. A checkpoint's carry tail copies this many.
  static constexpr size_t kCarryFloats = size_t(kWide);
  virtual ~BatchMtpSlots() = default;
  virtual float* Stacks(int slot) = 0;
  virtual float* Carry(int slot) = 0;
  // A host restore or a checkpoint wrote the slot. `held`: the MTP history that the restore wrote (none: target only).
  virtual void Restored(int slot, std::optional<crucible::MtpHeld> held) = 0;
  // The prefilling request on `slot` after prompt row `cursor`: its MTP history, when it is the whole prefix.
  virtual std::optional<crucible::MtpHeld> Live(int slot, size_t cursor) const = 0;
  virtual crucible::MtpHeld Paired(uint64_t id, int slot, size_t cursor) const = 0;
  // The finished request on `slot` keeps a tail of `logical` rows: its pending pairs go through the MTP up to the
  // tail, and the slot then holds the returned MTP history (none: the request did not warm the whole prefix).
  virtual std::optional<crucible::MtpHeld> Settle(int slot, size_t logical) = 0;
};

// One worker-owned LRU for every slot. Snapshots hold target state; from a full-window request (mtp_prefix 0) they
// also hold the MTP rows of the whole prefix, so a full-window hit continues the MTP warm-up.
class BatchPrefixCache {
 public:
  // a direct spill leaves the tail's full blocks on the device when they cover at least this many bytes; the
  // disk writer's staging (io_threads x one 8 MiB chunk) is the host memory beyond the rest of the state.
  static constexpr size_t kLazyMinBytes = size_t(64) << 20, kLazyStagingBytes = size_t(64) << 20;
  using Entry = crucible::BatchConversationCache<ConversationSnapshot>::Entry;
  // `streams`: sessions that run at once, each with one protected resume point.
  // `checkpoints`: in-slot resume points (slot_checkpoints.h). Their device bytes come out of the cache budget, so
  // the admitted memory does not change; a budget under twice their size turns them off.
  // Re-send fix A: each buffer also holds the MTP carry, and the logits rows of the End points come out of the same
  // budget.
  BatchPrefixCache(Engine& engine, size_t budget, bool session_replay = false, int streams = kMaxRows,
                   bool slot_resume = true, bool checkpoints = false,
                   uint64_t host_reserve = crucible::kDefaultHostReserve,
                   std::optional<crucible::StateDiskOptions> disk = std::nullopt, bool probation = true,
                   int idle_minutes = 0, const crucible::pd::Options& pd = {})
      : engine_(engine), session_replay_(session_replay), slot_resume_(slot_resume),
        checkpoint_bytes_(session_replay && checkpoints ? CheckpointBytes(engine, streams, budget) : 0),
        cut_bytes_(CutBytes(engine, budget - checkpoint_bytes_)),
        pd_(pd), pd_reserve_(PdReserve(engine, budget - checkpoint_bytes_ - cut_bytes_, pd)),
        cache_(budget - checkpoint_bytes_ - cut_bytes_ - pd_reserve_.bytes, {}, size_t(std::max(streams, 1)), host_reserve, probation, 60.0 * idle_minutes),
        rows_(engine.PrefillRows() > 0 ? engine.PrefillRows() : kMaxRows),
        // The snapshot format carries request stacks. spec=0 never reads them, so one zeroed pair serves all slots.
        stk_(Zeros<float>(size_t(kMaxRows + 1) * kWide)), carry_(Zeros<float>(kWide)) {
    // Admission reserved the whole budget, so evicted snapshot chunks stay pinned for the next save, up to the cache's
    // own budget in all (the slot checkpoints are separate device memory).
    crucible::SnapshotChunkPool::Instance().SetPinnedLimit(cache_.Budget() + pd_reserve_.pinned);
    if (pd_reserve_.bytes) {
      std::fprintf(stderr, "pd_reserve rows=%zu budget=%zu pinned=%zu cache=%zu\n",
                   pd_reserve_.rows, pd_reserve_.bytes, pd_reserve_.pinned, cache_.Budget());
      ReserveExpected();
    }
    std::fprintf(stderr, "conversation cache: %zu bytes budget, host reserve %llu MiB\n", budget,
                 static_cast<unsigned long long>(host_reserve >> 20));
    if (disk && session_replay_) {
      OpenDisk(std::move(*disk), host_reserve);
      // A producer can spill prompt frontiers, but must never match a
      // generated tail or install replay hooks on an export-only session.
      if (pd_.role == "send" && !slot_resume && !checkpoints)
        session_replay_ = false;
    }
    // x4-tail: one cut buffer for the server (a joined launch uses it, and the worker saves it before the next one).
    if (cut_bytes_) {
      cut_ = std::make_unique<SlotCheckpointIO::Buffer>(cut_bytes_);
      std::fprintf(stderr, "prefill cut buffer: %zu bytes from the cache budget\n", cut_bytes_);
    }
    if (!checkpoint_bytes_) return;
    const size_t each = BufferBytes(engine);
    for (int index = 0; index < streams * crucible::kSlotCheckpoints; ++index)
      buffers_.push_back(std::make_unique<SlotCheckpointIO::Buffer>(each, kCarryBytes));
    std::fprintf(stderr, "slot checkpoints: %d per slot, %zu bytes each, %zu bytes from the cache budget\n",
                 crucible::kSlotCheckpoints, each, checkpoint_bytes_);
    std::fprintf(stderr, "slot checkpoints: end outputs, %zu bytes of logits rows in that budget\n", LogitsBytes(streams));
    // slot frontiers are on with the checkpoints and slot resume (Hooks); the host live count follows them.
    cache_.SetSlotFrontiers(session_replay_ && slot_resume_);
  }
  crucible::BatchCacheHooks Hooks() {
    crucible::BatchCacheHooks hooks{[this](const crucible::ServeRequest& r) { return Restore(r); },
                                    [this](const crucible::ServeRequest& r, size_t cursor) { Capture(r, cursor); },
                                    [this] { return cache_.Bytes(); }};
    if (!pd_.role.empty()) {
      if (pd_.role == "recv") {
        receiver_ = std::make_unique<crucible::pd::Receiver>(
            crucible::pd::LoadConfig(pd_), engine_.ActiveSequence(), rows_, pd_reserve_.bytes, pd_reserve_.rows,
            [this](std::span<const int> ids, const crucible::StateTenant& tenant) {
              return cache_.FindLongestPrefix(ids, Policy(tenant), crucible::kStateBlockRows);
            });
        hooks.pd_reserve = [this](const std::string& ticket, size_t rows, bool mtp) {
          return receiver_->ReserveTicket(ticket, rows, mtp);
        };
        hooks.pd_cancel = [this](const std::string& ticket) { receiver_->Cancel(ticket); };
        if (disk_)
          hooks.pd_skip_stage = [this](const crucible::ServeRequest& r, bool front) {
            return receiver_->SkipStage(r, front);
          };
      } else if (pd_.role == "send" && !session_replay_) {
        sender_ = crucible::pd::LoadConfig(pd_);
      } else throw std::invalid_argument("--pd-native send requires --session-replay 0 or a state directory with slot resume and checkpoints disabled");
      hooks.pd_claim = [this](const crucible::ServeRequest& r) -> crucible::BatchCacheHooks::PdRestore {
        if (receiver_ && r.pd_ticket.empty()) return {};
        if (r.ids.size() > pd_reserve_.rows)
          throw crucible::RecoverableOpenError("PD prompt exceeds reserved capacity");
        if (r.pd_ticket.empty() || (receiver_ && r.cache_control != "refresh"))
          throw crucible::RecoverableOpenError("PD requires a ticket and receiver refresh");
        try { crucible::pd::Check(r, pd_.mtp, pd_.sampled); }
        catch (const std::exception& ex) { throw crucible::RecoverableOpenError(ex.what()); }
        if (r.spec && !mtp_) throw crucible::RecoverableOpenError("PD speculation requires native MTP");
        if (receiver_) {
          auto item = receiver_->Claim(r);
          if (!item) return {};
          if (r.spec && !crucible::PdPromptHistory(r, item->snapshot->resume))
            throw crucible::RecoverableOpenError("PD prompt has incompatible MTP history");
          return [this, item = std::move(item)](const crucible::ServeRequest& request) {
            return Restore(request, item);
          };
        }
        return {};
      };
    }
    if (sender_) {
      crucible::pd::InstallExport(hooks, *sender_, [this](uint64_t id, const crucible::ServeRequest& r,
                               int greedy, std::vector<float> logits) {
        auto& seq = engine_.ActiveSequence();
        crucible::ConversationResume resume;
        resume.length = r.ids.size();
        resume.prompt_only = true;
        float* carry = carry_;
        if (r.spec) {
          const auto paired = mtp_->Paired(id, Slot(), resume.length);
          resume.have_carry = true;
          resume.mpos = paired.Mpos();
          carry = mtp_->Carry(Slot());
        }
        // No pending pairs before First. Keep unused stack rows zero rather than
        // transmitting stale draft scratch belonging to a previous request.
        const double start = crucible::GenerationNow();
        const auto snapshot = ConversationStateIO::Save(engine_, seq, resume, stk_, carry);
        const double saved = crucible::GenerationNow();
        std::fprintf(stderr, "pd_export rows=%zu save_ms=%.3f\n", r.ids.size(), (saved - start) * 1000);
        return [cfg = *sender_, r, snapshot, head = ConversationStateIO::HeadBytes(seq), rows = rows_,
                greedy, logits = std::move(logits)] {
          crucible::pd::Publish(cfg, r, *snapshot, head, rows, greedy, logits);
        };
      });
    }
    hooks.next_capture = [this](const crucible::ServeRequest& r, size_t cursor) { return NextCapture(r, cursor); };
    if (cut_) {
      // A full-window request saves its MTP rows with a host frontier; the cut buffer holds target state only.
      hooks.cut_ready = [this](const crucible::ServeRequest& r) { return r.cache_control != "bypass" && !MtpHistory(r); };
      hooks.cut_prepare = [this](size_t position, size_t window_start) { return CutPrepare(position, window_start); };
      hooks.cut_capture = [this](const crucible::ServeRequest& r, size_t position) { Capture(r, position, cut_.get()); };
    }
    hooks.status = [this] {
      auto status = cache_.Status();
      status.host_available = crucible::AvailableHostMemory();
      status.pinned_bytes = crucible::SnapshotChunkPool::Instance().PinnedBytes();
      status.counters = counters_;
      return status;
    };
    hooks.slot_served = [this](size_t tokens) { counters_.Count(crucible::BatchCacheTier::Slot, tokens); };
    if (session_replay_) {
      hooks.tail = [this](const crucible::ServeRequest& r, std::span<const int> generated, int replay,
                          crucible::BatchTailSource source) {
        return Tail(r, generated, replay, source);
      };
      hooks.expect = [this](const crucible::ServeRequest& r, int slot, size_t rows) { Expect(r, slot, rows); };
    }
    if (session_replay_ && slot_resume_) {
      hooks.resume = [this](const crucible::ServeRequest& r, crucible::BatchResident resident) {
        return Resume(r, resident);
      };
      hooks.release = [this](int slot, bool resumed) { Release(slot, resumed); };
      hooks.overwrite = [this](int slot) { LazyEnd(slot); };
    }
    hooks.key = [](const crucible::ServeRequest& r, std::span<const int> tokens) { return Key(r, tokens); };
    if (disk_)
      hooks.stage = [this](const crucible::ServeRequest& r, size_t floor, const crucible::BatchStageQueue& queue) {
        return Stage(r, floor, queue);
      };
    hooks.hold = [this](const crucible::ServeRequest* r) {
      if (!r || r->cache_control != "auto" || r->ids.size() < 2) cache_.Hold({});
      else cache_.Hold(Key(*r, r->ids));
    };
    hooks.request = [this](uint64_t id) { request_ = id; };
    // The miss ledger (start plan B1a): the nearest host, lost and disk states of the prompt before its open, and the
    // writer wait of the open's release or handover. Counters only; no decision of the cache changes.
    hooks.ledger = [this](const crucible::ServeRequest& r) -> crucible::LedgerTiers {
      if (r.cache_control != "auto" || r.ids.size() < 2) return {};
      const auto key = Key(r, r.ids);
      return disk_ ? disk_->Ledger(cache_, Query(r, key)) : cache_.LedgerOf(key, Policy(r.tenant));
    };
    hooks.drained = [this] {
      const double seconds = drained_;
      drained_ = -1;
      return seconds;
    };
    // slots_durable: the disk index holds this full key. One probe for each key until the disk changes (DurableMemo).
    hooks.durable = [this](int, std::span<const int> key, const crucible::StateTenant& tenant) {
      if (!disk_) return false;
      const auto stats = disk_->Disk().Stats();
      return durable_.Held(key, tenant, stats.written + stats.lazy_written, stats.evicted + stats.pruned + stats.failed,
                           [&] { return disk_->Disk().Present(key, Policy(tenant), disk_->Compact()); });
    };
    if (!buffers_.empty()) {
      hooks.checkpoint_save = [this](int slot, int index) {
        SlotCheckpointIO::Save(engine_.ActiveSequence(), Buffer(slot, index));
        // Fix A: the slot's MTP carry (the last prompt row's trunk stack at a prompt end); a point keeps it only
        // when its request warmed it (PromptOutputs::carry).
        if (mtp_) CopyCarry(Buffer(slot, index), slot, true);
      };
      if (cut_) hooks.cut_save = [this](int slot, int index) { CutSave(Buffer(slot, index)); };
      hooks.checkpoint_load = [this](int slot, int index, const crucible::SlotCheckpoint& point) {
        // A checkpoint holds target state only: a speculative request warms its MTP rows again.
        if (mtp_) mtp_->Restored(slot, std::nullopt);
        // A Frontier resume is a host frontier hit: a whole pool block and prefill chunk, no pending rows (LOW-2).
        if (point.kind == crucible::CheckpointKind::Frontier && !crucible::SlotFrontierGrid(point.hist.size(), rows_, point.replay))
          throw std::logic_error("slot frontier resume needs a grid point with no pending rows");
        // the restore writes the pool block of the point on the null stream, and the lazy disk reads use their own
        // stream: they end first, for the rows from the point's settled length up.
        LazyLimit(slot, point.hist.size() > size_t(std::max(point.replay, 0)) ? point.hist.size() - size_t(std::max(point.replay, 0)) : 0);
        SlotCheckpointIO::Restore(engine_.ActiveSequence(), Buffer(slot, index), point);
        if (mtp_ && point.outputs && point.outputs->carry) CopyCarry(Buffer(slot, index), slot, false);
        bases_.Limit(slot, point.hist.size(), point.replay);  // an earlier change
        // A Frontier hit copies nothing from the host: it keeps the session live. The point's key marks
        // what a host hit at the point would mark, and the session's shorter entries (LOW-4: no prompt key here).
        if (point.kind == crucible::CheckpointKind::Frontier) cache_.Touch(point.key, Policy(point.tenant));
        std::fprintf(stderr, "slot_checkpoint resume tokens=%zu replay=%d\n", point.hist.size(), point.replay);
      };
      hooks.point_copy = [this](const crucible::ServeRequest& r, int from, int index, const crucible::SlotCheckpoint& point) {
        return PointCopy(r, from, index, point);
      };
      hooks.header_copied = [](int slot, int from, size_t tokens) {
        std::fprintf(stderr, "slot_checkpoint header_copy tokens=%zu slot=%d from=%d\n", tokens, slot, from);
      };
      hooks.twin_copied = [this](int slot, int from, size_t tokens, crucible::CheckpointKind kind) {
        std::fprintf(stderr, "slot_checkpoint twin_copy tokens=%zu slot=%d from=%d kind=%s request=%llu\n", tokens, slot, from,
                     crucible::CheckpointKindWord(kind), static_cast<unsigned long long>(request_));
      };
      hooks.peek = [this](const crucible::ServeRequest& r) { return std::max(Peek(r), DiskPeek(r)); };
      // The effect lines of re-send fix A and fix B (the re-send proof reads them).
      hooks.end_resumed = [this](int slot, size_t tokens) {
        std::fprintf(stderr, "slot_checkpoint end_resume tokens=%zu slot=%d request=%llu\n", tokens, slot,
                     static_cast<unsigned long long>(request_));
      };
      hooks.pre_saved = [](int slot, size_t tokens) {
        std::fprintf(stderr, "slot_checkpoint pre_end tokens=%zu slot=%d\n", tokens, slot);
      };
      hooks.header_saved = [](int slot, size_t tokens) {
        std::fprintf(stderr, "slot_checkpoint header tokens=%zu slot=%d\n", tokens, slot);
      };
      hooks.diverged = [](size_t prompt, size_t restored, size_t tail, size_t common) {
        std::fputs(crucible::SessionReplayDivergenceLine(prompt, restored, {tail, common, prompt <= tail}).c_str(), stderr);
      };
      // slot frontiers, with slot resume.
      if (session_replay_ && slot_resume_) {
        hooks.frontier = [this](const crucible::ServeRequest& r, size_t cursor,
                                const std::function<bool(const crucible::SlotFrontier&)>& keep) {
          return KeepFrontier(r, cursor, keep);
        };
        hooks.frontier_fits = [this](const crucible::ServeRequest& r, const crucible::SlotCheckpoint& point) {
          return FrontierFits(r, point);
        };
        hooks.handover = [this](int slot, int index, const crucible::SlotCheckpoint& point) { Handover(slot, index, point); };
        hooks.drop = [this](int slot) { Drop(slot); };
        // Part B (serve --state-disk-fork 1): the fork point beside a released tail.
        if (disk_ && fork_points_) {
          hooks.fork_floor = [this](std::span<const int> key, const crucible::StateTenant& tenant) {
            return disk_->ForkFloor(key, Policy(tenant));
          };
          hooks.fork_point = [this](int slot, int index, const crucible::SlotCheckpoint& point, std::span<const int> tail) {
            ForkPoint(slot, index, point, tail);
          };
        }
        hooks.frontier_copy = [this](const crucible::ServeRequest& r, int from, int index,
                                     const crucible::SlotCheckpoint& point) { return FrontierCopy(r, from, index, point); };
        hooks.resume_host = [this](const crucible::ServeRequest& r, crucible::BatchResident resident) {
          return ResumeHost(r, resident);
        };
      }
    }
    return hooks;
  }
  // The reserve helper pins host memory through the HIP runtime: it ends before the server does.
  ~BatchPrefixCache() {
    receiver_.reset();
    crucible::SnapshotChunkPool::Instance().StopReserve();
  }
  // Part B (serve --state-disk-fork): fork points beside released tails. Set before Hooks().
  void SetForkPoints(bool on) { fork_points_ = on; }
  bool DiskOn() const { return disk_ != nullptr; }
  bool CheckpointsOn() const { return !buffers_.empty(); }
  // A stopping engine (stdin closed): each slot's Frontier points (`frontiers`: BatchSession::FrontierPoints)
  // and resident tail (the sessions in use now), then the host entries from the most recently used, go to disk, so
  // that the next start of this binary continues these sessions. The whole flush ends within `seconds`; the states
  // not written by then stay off the disk. Runs on the device worker after the last command.
  void FlushToDisk(double seconds, const std::vector<std::tuple<int, int, crucible::SlotCheckpoint>>& frontiers = {}) {
    if (!disk_) return;
    const double start = crucible::GenerationNow();
    const auto left = [&] { return std::max(0.0, seconds - (crucible::GenerationNow() - start)); };
    size_t slots = 0, skipped = 0, points = 0;
    // The Frontier points first: Pi's next turn resumes from them, not from the tail (LOW-4).
    for (const auto& [slot, index, point] : frontiers) {
      if (left() <= 0) break;
      engine_.SelectStream(slot);
      SequenceState& sequence = engine_.ActiveSequence();
      const auto state = crucible::BatchFrontierResume(point.hist.size(), point.frontier.boundary);
      if (!disk_->Skip(point.key, Policy(point.tenant), ConversationStateIO::BytesAt(engine_, sequence, state, point.hist.size(),
                                                                         stk_, carry_)).empty()) {
        ++skipped;
        continue;
      }
      try {
        const auto snapshot = SlotCheckpointIO::SaveFrom(engine_, sequence, Buffer(slot, index), point, state, stk_,
                                                         carry_, Base(slot));
        points += disk_->FlushOne(point.key, Policy(point.tenant), false, snapshot, left());
      } catch (const std::bad_alloc&) {
        std::fprintf(stderr, "state_disk flush slot=%d frontier=1 result=refused reason=memory\n", slot);
      }
    }
    for (int slot = 0; slot < kMaxStreams && left() > 0; ++slot) {
      const auto& held = held_.at(size_t(slot));
      if (!held || cache_.HoldsTail(held->key, Policy(held->tenant), held->state.replay)) continue;
      engine_.SelectStream(slot);
      SequenceState& sequence = engine_.ActiveSequence();
      // No device copy for a state whose file is on disk, or that the daily write budget refuses.
      const auto [stk, carry] = Pairs(held->state, slot);
      if (!disk_->Skip(held->key, Policy(held->tenant), ConversationStateIO::Bytes(engine_, sequence, held->state, stk, carry)).empty()) {
        ++skipped;
        continue;
      }
      try {
        const auto snapshot = SaveSlot(sequence, held->state, stk, carry, Base(slot));
        slots += disk_->FlushOne(held->key, Policy(held->tenant), held->guarded, snapshot, left());
      } catch (const std::bad_alloc&) {
        std::fprintf(stderr, "state_disk flush slot=%d result=refused reason=memory\n", slot);
      }
    }
    const size_t host = left() > 0 ? disk_->FlushHost(cache_) : 0;
    const bool drained = disk_->Drain(left());
    const auto stats = disk_->Disk().Stats();
    std::fprintf(stderr, "state_disk flush host=%zu slots=%zu skipped=%zu drained=%d seconds=%.3f written_bytes=%llu "
                 "read_bytes=%llu present=%llu refused_daily=%llu day_written=%llu frontiers=%zu\n", host, slots, skipped,
                 int(drained && disk_->Drain(0)), crucible::GenerationNow() - start,
                 static_cast<unsigned long long>(stats.written_bytes), static_cast<unsigned long long>(stats.read_bytes),
                 static_cast<unsigned long long>(stats.present), static_cast<unsigned long long>(stats.refused_daily),
                 static_cast<unsigned long long>(disk_->Disk().DayWritten()), points);
    // The miss ledger (start plan B1a): every state leaves with the process. Its record says whether its file is on
    // disk now (a state that the flush did not write is lost by the stop), and the list goes to the side folder that
    // the next start reads. Host work only, after the flush and outside its time limit (well under a second).
    // One state_release line for each slot state: on disk now, or lost by the stop.
    const auto stopped = [&](const char* kind, int slot, std::span<const int> key, const crucible::StateTenant& tenant,
                             size_t prompt) {
      const auto policy = Policy(tenant);
      const uint64_t lineage = cache_.LineageOf(key, policy);
      const bool durable = disk_->Disk().Present(key, policy, disk_->Compact());
      cache_.NoteStop(key, policy, prompt, lineage, durable);
      std::fputs(crucible::ReleaseLine(kind, slot, key.size(), durable ? "disk_queued" : "lost", durable ? "" : "stop", 0,
                                       crucible::GenerationNow() - start, lineage).c_str(), stderr);
    };
    for (const auto& [slot, index, point] : frontiers) stopped("stop_frontier", slot, point.key, point.tenant, point.hist.size());
    for (int slot = 0; slot < kMaxStreams; ++slot)
      if (const auto& held = held_.at(size_t(slot))) stopped("stop_tail", slot, held->key, held->tenant, held->state.length);
    disk_->NoteStop(cache_);
    disk_->SaveLedger(cache_);
  }
  // Set once, before the first request: full-window requests key, save and restore MTP history through it.
  void SetMtp(BatchMtpSlots* mtp) { mtp_ = mtp; }

 private:
  // The cache key of `tokens` (a prompt, a prefix or a generated tail of `r`). Text keys equal the token IDs; pad
  // tokens of two images must not match, so image tokens key by image digest.
  static std::vector<int> Key(const crucible::ServeRequest& r, std::span<const int> tokens) {
    return crucible::RequestCacheKey(r, tokens);
  }
  // Idle pool chunks are host memory that a save can take without the system.
  static uint64_t HostAvailable() {
    return crucible::AvailableHostMemory().value_or(0) + crucible::SnapshotChunkPool::Instance().IdleBytes();
  }
  // W1: every cache, slot and disk match takes the policy of one tenant. Each caller names its tenant source:
  // the request (r.tenant), the held tail (held->tenant) or the slot point (point.tenant).
  crucible::ConversationPolicy Policy(const crucible::StateTenant& tenant) const {
    crucible::ConversationPolicy policy;
    policy.prefill_rows = rows_;
    policy.tenant = tenant;
    return policy;
  }
  // A full-window request saves and continues MTP history (batch_mtp_history.h).
  bool MtpHistory(const crucible::ServeRequest& r) const { return mtp_ && crucible::BatchMtpHistory(r); }
  int Slot() const { return engine_.ActiveStream(); }
  // Writes `snapshot` to the active slot. Full MTP history goes to the slot's pair buffers; target state keeps the
  // shared zero pair, so those restores write the same bytes as before.
  void RestoreSnapshot(const std::shared_ptr<const ConversationSnapshot>& restored) {
    WriteSnapshot(*restored);
    bases_.Hold(Slot(), restored);
  }
  // RestoreSnapshot without the base hold (RestoreSnapshot holds it).
  void WriteSnapshot(const ConversationSnapshot& snapshot) {
    const auto held = mtp_ ? crucible::MtpHeldOf(snapshot.resume) : std::nullopt;
    const int slot = Slot();
    LazyEnd(slot);  // this write ends the lazy reads of the slot's rows
    if (held) ConversationStateIO::Restore(engine_, engine_.ActiveSequence(), snapshot, mtp_->Stacks(slot), mtp_->Carry(slot));
    else ConversationStateIO::Restore(engine_, engine_.ActiveSequence(), snapshot, stk_, carry_);
    if (mtp_) mtp_->Restored(slot, held);
  }
  // the lazy snapshots of a slot read its device rows when the disk writer walks them. A
  // snapshot reads rows [0, Rows()) of the slot, which a resumed request keeps while it runs. Every write that can change
  // those rows (a restore, a reset, a checkpoint resume below them, a frontier copy) ends the sources first: a writer
  // that walks an ended source refuses the write ("lost"). The end waits for the one 8 MiB read in progress, so the
  // slot is never written while a read of it runs. Used on the device worker only.
  void LazyTrack(int slot, const std::shared_ptr<crucible::LazySource>& source) {
    auto& list = lazy_.at(size_t(slot));
    std::erase_if(list, [](const auto& weak) { return weak.expired(); });
    list.push_back(source);
  }
  // The rows from `kept` up can change: the sources that read past `kept` end.
  void LazyLimit(int slot, size_t kept) {
    auto& list = lazy_.at(size_t(slot));
    bool ended = false;
    for (const auto& weak : list)
      if (const auto source = weak.lock(); source && source->Rows() > kept && source->Valid()) source->Invalidate(), ended = true;
    std::erase_if(list, [](const auto& weak) {
      const auto source = weak.lock();
      return !source || !source->Valid();
    });
    // The jobs that wait for the writer leave the queue now (review finding 7); the one in progress ends as "lost".
    if (ended && disk_) disk_->Disk().DropLost();
  }
  void LazyEnd(int slot) { LazyLimit(slot, 0); }
  SaveBase Base(int slot) const {
    auto base = bases_.Get(slot);
    return {std::move(base.snapshot), base.rows};
  }
  // A save of the active slot that shares the host chunks of `base`, the state that the slot holds. The slot
  // then holds the save. The caller keeps `base` from the admission to the save, so the shared chunks stay.
  std::shared_ptr<const ConversationSnapshot> SaveSlot(SequenceState& sequence, const crucible::ConversationResume& state,
                                                       float* stk, float* carry, const SaveBase& base) {
    auto snapshot = ConversationStateIO::Save(engine_, sequence, state, stk, carry, base);
    bases_.Hold(Slot(), snapshot);
    return snapshot;
  }
  // The admission of that save: its new host memory (its bytes less the chunks that it shares) and those chunks.
  static crucible::SharedSave Share(SequenceState& sequence, const crucible::ConversationResume& state, size_t bytes,
                                    const SaveBase& base) {
    const size_t rows = ConversationStateIO::Settled(state);
    const size_t shared = ConversationStateIO::SharedBytes(sequence, rows, base);
    if (!shared || shared >= bytes) return {};
    return {bytes - shared, ConversationStateIO::SharedOwners(sequence, rows, base)};
  }
  // The bytes that the save shares instead of a copy (the serve log's shared_bytes).
  static size_t SharedOf(const crucible::SharedSave& share, size_t bytes) {
    return share.host_bytes ? bytes - share.host_bytes : 0;
  }
  // The pair buffers that a save of `state` reads.
  std::pair<float*, float*> Pairs(const crucible::ConversationResume& state, int slot) const {
    if (mtp_ && crucible::MtpResumeHeld(state)) return {mtp_->Stacks(slot), mtp_->Carry(slot)};
    return {stk_, carry_};
  }
  crucible::BatchRestore Restore(const crucible::ServeRequest& r,
                                 const std::shared_ptr<crucible::pd::Ready>& item = {}) {
    // Every host restore writes the slot, so the slot's MTP history is gone unless the restore brings it back.
    if (mtp_) mtp_->Restored(Slot(), std::nullopt);
    bases_.Clear(Slot());  // the open reset the slot; a restore below sets the base again
    LazyEnd(Slot());
    if (item) {
      crucible::BatchRestore hit{r.ids.size()};
      hit.tier = crucible::BatchCacheTier::Host;
      hit.pd_outputs = std::make_shared<const crucible::PromptOutputs>(
          crucible::PromptOutputs{item->greedy,item->logits,r.spec > 0});
      const double start = crucible::GenerationNow();
      if (r.spec) {
        const auto held = crucible::PdPromptHistory(r, item->snapshot->resume);
        const int slot = Slot();
        ConversationStateIO::Restore(engine_, engine_.ActiveSequence(), *item->snapshot,
                                     mtp_->Stacks(slot), mtp_->Carry(slot));
        mtp_->Restored(slot, held);
        bases_.Hold(slot, item->snapshot);
      } else {
        RestoreSnapshot(item->snapshot);
      }
      std::fprintf(stderr, "PD restore rows=%zu ms=%.6f\n", r.ids.size(),
                   (crucible::GenerationNow() - start) * 1000);
      return hit;
    }
    crucible::BatchRestore miss;
    miss.tier = crucible::BatchCacheTier::Host;
    if (r.ids.size() < 2) {
      miss.diag.miss = "too_short";
      return miss;
    }
    const auto key = Key(r, r.ids);
    if (disk_) read_queue_.Opened(key);
    if (r.cache_control != "auto") {
      // The client asked for no cache (`cache_control` bypass or guard); the read-ahead queue still notes the open.
      crucible::BatchRestore skipped = MissedReadAhead(key, 0);
      skipped.tier = crucible::BatchCacheTier::Host;
      skipped.diag.miss = "bypass";
      return skipped;
    }
    std::shared_ptr<const Entry> entry;
    const crucible::BatchRestore restored = Lookup(r, key, entry);
    MissedReadAhead(key, restored.tokens);
    // A replay miss by the prompt's own tokens: counts only, so the line is safe on user traffic.
    if (session_replay_)
      if (const auto missed = cache_.MissedTail(key, Policy(r.tenant), entry.get()))
        std::fputs(crucible::SessionReplayDivergenceLine(r.ids.size(), restored.tokens, *missed).c_str(), stderr);
    return restored;
  }
  // `key`: the prompt's cache key, Key(r, r.ids).
  crucible::BatchRestore Lookup(const crucible::ServeRequest& r, const std::vector<int>& key,
                                std::shared_ptr<const Entry>& entry) {
    // A disk state that a stage step read, when it is longer than the host cache's state. The device copy is the
    // same as a host restore: the bytes are the bytes that Save wrote.
    if (disk_) {
      // The dedicated producer accepts one request at a time, with no HTTP
      // scheduler to issue read-ahead. Use the ordinary tier admission and
      // policy checks. A slow or failed disk read falls back to prefill.
      if (sender_) {
        using namespace std::chrono;
        const auto until = steady_clock::now() + seconds(1);
        while (Stage(r, 0, {}).state == "reading" && steady_clock::now() < until)
          std::this_thread::sleep_for(milliseconds(5));
      }
      const auto ready = disk_->Take(Query(r, key), Peek(r));
      if (ready.snapshot) {
        const double start = crucible::GenerationNow();
        RestoreSnapshot(ready.snapshot);
        disk_->Consume(ready);
        const auto& meta = ready.meta;
        std::fprintf(stderr, "state_disk restore tokens=%zu tail=%d bytes=%llu seconds=%.6f tag=%llu request=%llu\n",
                     meta.key.size(), int(!meta.resume.prompt_only), static_cast<unsigned long long>(meta.payload),
                     crucible::GenerationNow() - start, static_cast<unsigned long long>(read_queue_.Restored(meta.key)),
                     static_cast<unsigned long long>(request_));
        counters_.Count(crucible::BatchCacheTier::Disk, meta.key.size());
        crucible::BatchRestore hit = meta.resume.prompt_only
            ? crucible::BatchRestore{meta.key.size(), meta.shared}
            : crucible::BatchRestore{meta.key.size(), false, ready.snapshot->resume.replay, true, false, meta.guarded};
        hit.tier = crucible::BatchCacheTier::Disk;
        return hit;
      }
      counters_.Count(crucible::BatchCacheTier::Disk, 0);  // the disk tier held nothing longer than the host state
    }
    if (session_replay_)
      if (const auto tail = entry = cache_.FindTail(key, Policy(r.tenant))) {
        RestoreSnapshot(tail->snapshot);
        counters_.Count(crucible::BatchCacheTier::Host, tail->snapshot->hist.size());
        std::fprintf(stderr, "cache_lookup tier=host result=hit tokens=%zu tail=1 closest=0 age_s=0.000 request=%llu "
                     "reason=none\n", tail->snapshot->hist.size(), static_cast<unsigned long long>(request_));
        crucible::BatchRestore hit{tail->snapshot->hist.size(), false, tail->snapshot->resume.replay, true, false,
                                   tail->guarded};
        hit.tier = crucible::BatchCacheTier::Host;
        return hit;
      }
    // Stop one row early: the final prompt row must run to produce the first token's logits.
    // A bounded MTP window that restores past its warm-up start warms up from the restored length.
    entry = cache_.Find(key, Policy(r.tenant), size_t(r.cache_prefix_tokens), crucible::BatchRestoreLimit(r), rows_);
    if (entry) {
      const size_t tokens = entry->snapshot->hist.size();
      RestoreSnapshot(entry->snapshot);
      counters_.Count(crucible::BatchCacheTier::Host, tokens);
      std::fprintf(stderr, "cache_lookup tier=host result=hit tokens=%zu tail=0 closest=0 age_s=0.000 request=%llu "
                   "reason=none\n", tokens, static_cast<unsigned long long>(request_));
      crucible::BatchRestore hit{tokens, entry->retention == crucible::CacheRetention::Shared};
      hit.tier = crucible::BatchCacheTier::Host;
      return hit;
    }
    // The host held nothing for this prompt: name why, and count the lookup.
    counters_.Count(crucible::BatchCacheTier::Host, 0);
    const auto diag = cache_.Diagnose(key, Policy(r.tenant), size_t(r.cache_prefix_tokens), crucible::BatchRestoreLimit(r),
                                     rows_, session_replay_);
    std::fprintf(stderr, "cache_lookup tier=host result=miss tokens=0 tail=0 closest=%zu age_s=%.3f request=%llu "
                 "reason=%s\n", diag.shared, diag.age_s, static_cast<unsigned long long>(request_),
                 diag.miss ? diag.miss : "unknown");
    crucible::BatchRestore miss;
    miss.tier = crucible::BatchCacheTier::Host;
    miss.diag = diag;
    if (!miss.diag.miss) miss.diag.miss = "unknown";
    return miss;
  }
  // x4-tail: one slot checkpoint's bytes for the cut buffer when the engine joins (CRUCIBLE_PF_LAUNCH_ROWS "L+T"), else
  // 0: the default takes no byte from the budget.
  static size_t CutBytes(Engine& engine, size_t budget) {
    if (engine.PrefillJoinRows() <= 0) return 0;
    engine.SelectStream(0);
    const size_t bytes = SlotCheckpointIO::MaxBytes(
        engine.ActiveSequence(), engine.MaxSlotPooledExtraGdn(), engine.MaxSlotPooledExtraQsa());
    if (bytes * 2 > budget) {
      std::fprintf(stderr, "prefill cut off: its buffer needs %zu bytes, more than half of the cache budget\n", bytes);
      return 0;
    }
    return bytes;
  }
  // x4-tail: the copies that put the selected slot's spans at `position` into the
  // cut buffer in Save's layout, and the buffer's metadata as Save at `position` after a launch from `window_start`
  // would set it (the engine checks each source and runs each copy once).
  std::vector<crucible::PrefillCutCopy> CutPrepare(size_t position, size_t window_start) {
    std::vector<crucible::PrefillCutCopy> copies;
    size_t offset = 0;
    for (const auto& span : SlotCheckpointIO::Spans(engine_.ActiveSequence(), position)) {
      if (offset + span.bytes > cut_->bytes) throw std::logic_error("prefill cut buffer is too small");
      copies.push_back({span.pointer, cut_->device + offset, span.bytes});
      offset += span.bytes;
    }
    // any position; Spans lists the pool block of a position off the 128-position grid.
    if (!crucible::RetainedPrefix::FromFields({position, position, window_start, 0}, cut_->retained))
      throw std::logic_error("prefill cut needs a position after its window start");
    cut_->position = position;
    cut_->saved_bytes = offset;
    cut_->pool_bf16 = ConversationStateIO::StatePoolBf16(engine_.ActiveSequence());
    cut_->kv_layout = ConversationStateIO::StateKvLayout(engine_.ActiveSequence());
    return copies;
  }
  // x4-tail: a slot frontier from the cut buffer, the bytes that checkpoint_save would copy at the cut.
  void CutSave(SlotCheckpointIO::Buffer& buffer) {
    size_t used = 0;
    for (const auto& span : SlotCheckpointIO::Spans(engine_.ActiveSequence(), cut_->position)) used += span.bytes;
    if (used != cut_->saved_bytes || cut_->pool_bf16 != ConversationStateIO::StatePoolBf16(engine_.ActiveSequence()) ||
        cut_->kv_layout != ConversationStateIO::StateKvLayout(engine_.ActiveSequence()))
      throw std::runtime_error("snapshot state layout changed");
    if (used > buffer.bytes - buffer.tail) throw std::logic_error("slot checkpoint buffer is too small");
    buffer.saved_bytes = 0;
    HIP_OK(hipMemcpyAsync(buffer.device, cut_->device, used, hipMemcpyDeviceToDevice, 0));
    buffer.position = cut_->position;
    buffer.retained = cut_->retained;
    buffer.saved_bytes = used;
    buffer.pool_bf16 = cut_->pool_bf16;
    buffer.kv_layout = cut_->kv_layout;
  }
  // Fix A: the MTP carry of a point's last row sits after the spans (SlotCheckpointIO::Bytes is their largest size).
  static constexpr size_t kCarryBytes = BatchMtpSlots::kCarryFloats * sizeof(float);
  static_assert(kCarryBytes == BatchMtpSlots::kCarryFloats * sizeof(float) && kCarryBytes == size_t(kWide) * sizeof(float),
                "the checkpoint carry tail holds exactly one BatchMtpSlots::Carry row");
  static size_t BufferBytes(Engine& engine) {
    engine.SelectStream(0);
    return SlotCheckpointIO::MaxBytes(
        engine.ActiveSequence(), engine.MaxSlotPooledExtraGdn(), engine.MaxSlotPooledExtraQsa()) + kCarryBytes;
  }
  // Fix A: an End point's logits row is host memory, at most one per general buffer, plus a final chunk's row.
  static size_t LogitsBytes(int streams) {
    return crucible::EndLogitsBytes(streams, size_t(kVocab));
  }
  void CopyCarry(SlotCheckpointIO::Buffer& buffer, int slot, bool save) {
    // The buffers of fix A hold the carry in their tail (Buffer::tail == kCarryBytes): Save leaves it alone.
    uint8_t* const kept = buffer.device + buffer.bytes - kCarryBytes;
    float* const carry = mtp_->Carry(slot);
    HIP_OK(hipMemcpyAsync(save ? static_cast<void*>(kept) : static_cast<void*>(carry),
                          save ? static_cast<const void*>(carry) : static_cast<const void*>(kept), kCarryBytes,
                          hipMemcpyDeviceToDevice, 0));
  }
  static size_t CheckpointBytes(Engine& engine, int streams, size_t budget) {
    const size_t total = BufferBytes(engine) * size_t(streams) * crucible::kSlotCheckpoints + LogitsBytes(streams);
    if (total * 2 > budget) {
      std::fprintf(stderr, "slot checkpoints off: they need %zu bytes, more than half of the cache budget\n", total);
      return 0;
    }
    return total;
  }
  SlotCheckpointIO::Buffer& Buffer(int slot, int index) {
    return *buffers_.at(size_t(slot) * crucible::kSlotCheckpoints + size_t(index));
  }
  // The length that Restore would give this request, with no change to the cache (as Lookup).
  size_t Peek(const crucible::ServeRequest& r) const {
    if (r.cache_control != "auto" || r.ids.size() < 2) return 0;
    const auto key = Key(r, r.ids);
    if (session_replay_)
      if (const size_t tail = cache_.PeekTail(key, Policy(r.tenant))) return tail;
    return cache_.PeekFind(key, Policy(r.tenant), size_t(r.cache_prefix_tokens), crucible::BatchRestoreLimit(r), rows_);
  }
  // The disk tier. The identity of this process (binary, checkpoint, settings) names the directory, so another
  // build never reads these states. Spills only queue; the writer and reader threads do the disk work.
  void OpenDisk(crucible::StateDiskOptions options, uint64_t host_reserve) {
    engine_.SelectStream(0);
    // Spills wait in host memory below the host reserve: at most half of it.
    options.queue_bytes = std::min<uint64_t>(options.queue_bytes, host_reserve / 2);
    // The block plan's geometry: the snapshot bytes around the QSA layers.
    options.block_head_bytes = ConversationStateIO::HeadBytes(engine_.ActiveSequence());
    options.block_tail_bytes = ConversationStateIO::kTailBytes;
    options.qsa_pool_bf16 = ConversationStateIO::StatePoolBf16(engine_.ActiveSequence());
    options.kv_layout = ConversationStateIO::StateKvLayout(engine_.ActiveSequence());
    auto disk = std::make_unique<crucible::BatchDiskTier<ConversationSnapshot>>(std::move(options),
                                                                                engine_.ActiveSequence().compact_state);
    if (!disk->Enabled()) return;
    disk_ = std::move(disk);
    // Staged reads count in the cache budget: every save makes room for them too. so does
    // the writer's queue, which holds the evicted snapshots in pinned memory until their writes end (the part above the
    // spill slack, BatchConversationCache::SetQueued). A read does not count it: the read waits until the writer frees
    // its victims (ReadRoom Wait) before it allocates.
    cache_.SetOutside([this] { return size_t(disk_->Disk().StagedBytes()); });
    cache_.SetQueued([this] { return size_t(cache_.Reading() ? 0 : disk_->Disk().QueuedBytes()); });
    // one MemAvailable floor for the saves, the spills and the direct spills, as for the reads; and the
    // queue may pin only so many bytes beyond the budget while a save allocates beside it.
    cache_.SetHostFloor(crucible::kStageKeepFree);
    cache_.SetSpillSlack(crucible::kSpillSlack);
    cache_.SetDirectMargin(crucible::kDirectMargin);
    std::fprintf(stderr, "conversation cache: host floor %llu MiB, spill slack %llu MiB\n",
                 static_cast<unsigned long long>(cache_.HostReserve() >> 20),
                 static_cast<unsigned long long>(crucible::kSpillSlack >> 20));
    cache_.SetSpill([this](std::span<const int> key, const crucible::ConversationPolicy& policy,
                           const std::shared_ptr<const Entry>& entry, int, uint64_t room) {
      return disk_->Spill(key, policy, entry, room, cache_.Reading());
    });
    // The miss ledger: whether a spilled state reached the disk, the refusal word, and the lost list of the last stop.
    disk_->Attach(cache_);
  }
  crucible::DiskQuery Query(const crucible::ServeRequest& r, std::span<const int> key) const {
    return {key, Policy(r.tenant), size_t(r.cache_prefix_tokens), crucible::BatchRestoreLimit(r), rows_, session_replay_};
  }
  size_t DiskPeek(const crucible::ServeRequest& r) {
    if (!disk_ || r.cache_control != "auto" || r.ids.size() < 2) return 0;
    const auto key = Key(r, r.ids);
    return disk_->Peek(Query(r, key));
  }
  // A read larger than its usable entry budget uses temporary staging only. For smaller reads the host cache evicts
  // as for a client prompt's save; a live resume point leaves when the read queue lets it go
  // (BatchReadQueue::MayTakeFor: not the reader's own prefix; a point of a session in a slot only if the disk can hold
  // it, StateDisk::MinTokens). Victims go to disk, and a victim that the disk refuses stays. Then the read room (StageRoom) keeps MemAvailable at
  // kStageKeepFree or more. A turn behind the first (`queue.read` false) only says that it waits. Host work only: no
  // device copy, no slot change.
  crucible::BatchStage Stage(const crucible::ServeRequest& r, size_t floor, const crucible::BatchStageQueue& queue) {
    const auto key = Key(r, r.ids);
    const double now = crucible::GenerationNow();
    read_queue_.Saw(key, queue.position, now);
    const auto room_now = [&] {
      return crucible::StageRoom(disk_->Disk().StagedBytes(), HostAvailable(), cache_.HostReserve(),
                                 disk_->Disk().UnallocatedReadBytes());
    };
    uint64_t room = room_now();
    const size_t below = std::max(floor, Peek(r));
    const auto status = disk_->StageWith(Query(r, key), below, [&](const crucible::StateMeta& meta) {
      if (!queue.read) return crucible::StageAdmit{0, "queued"};
      const auto behind = [&](std::span<const int> point) {
        // Start plan B3: any live point (MayTake), not only one of a turn behind (Behind). b3-fix: a point of a session
        // in a slot too, through the disk, when it has the disk's minimum length (MayTakeFor).
        return read_queue_.MayTakeFor(point, key, queue.position, queue.in_slot && queue.in_slot(point),
                                      disk_->Disk().MinTokens());
      };
      // Fix 2 (cause.md items 7 and 8): a point leaves only when its state is on disk or queued (Took gives its tag);
      // a refused spill keeps the point in the cache (kept=1, no tag) and names the disk's reason.
      const auto taken = [&](std::span<const int> point, size_t bytes, bool spilled) {
        // cand-fri merge of W1 and fix 2: the evicted point's tenant is not in this callback, so the check uses the
        // local tenant (every state today). For another tenant's point the answer can only keep or drop a host copy;
        // a restore still matches the whole policy, so no state crosses tenants. Follow-up: pass the victim's policy.
        const bool out = spilled || disk_->Holds(point, Policy(crucible::kLocalTenant));
        const char* disk = spilled ? "queued" : out ? "present" : "refused";
        const uint64_t tag = out ? read_queue_.Took(point) : 0;
        std::fprintf(stderr, "state_disk host_evict tokens=%zu bytes=%zu reason=read_ahead disk=%s spill=%s kept=%d "
                     "tag=%llu position=%zu job=%llu\n", point.size(), bytes, disk,
                     crucible::StageReason(spilled ? "" : disk_->LastSpill()).c_str(), int(!out),
                     static_cast<unsigned long long>(tag), queue.position, static_cast<unsigned long long>(queue.job));
        return out;
      };
      // The eviction plans with the bytes that the disk writer will free (so a poll during the wait evicts no more)
      // and keeps kStageKeepFree; the guard then uses only memory that is free now (ReadRoom).
      auto& disk = disk_->Disk();
      const auto retention = meta.shared ? crucible::CacheRetention::Shared : crucible::CacheRetention::Session;
      if (!cache_.MakeRoom(meta.payload, HostAvailable() + disk.QueuedBytes(), behind, taken, crucible::kStageKeepFree,
                           retention)) {
        const std::string_view refused = cache_.LastRefusal();
        if (refused == "spill") return crucible::StageAdmit{0, SpillRefusal(disk_->LastSpill())};
        return crucible::StageAdmit{0, refused == "host" ? "room" : cache_.LastRefusal()};
      }
      switch (crucible::ReadRoom(disk.StagedBytes(), HostAvailable(), cache_.HostReserve(), disk.UnallocatedReadBytes(),
                                 disk.QueuedBytes(), meta.payload)) {
        case crucible::ReadRoomStep::Start: return crucible::StageAdmit{room = room_now()};
        case crucible::ReadRoomStep::Wait: return crucible::StageAdmit{room = room_now(), nullptr, true};
        case crucible::ReadRoomStep::Refuse: break;
      }
      return crucible::StageAdmit{room = room_now(), "room"};
    });
    std::fputs(crucible::StageLine(status, r.ids.size(), below, room, queue.job).c_str(), stderr);
    // `tag`: a read took this turn's host point earlier (host_evict tag=); the turn line carries it (state_disk_tag).
    // Start plan B1a: the best disk state's length also for a refused read, and what the read waits for.
    return {crucible::StageName(status.state), status.state == crucible::StageState::None ? 0 : status.tokens,
            crucible::StageReason(status.reason), read_queue_.TagOf(key), status.tokens, crucible::StageWaitCause(status)};
  }
  // The stage reason when the disk refused a read-ahead point (MakeRoom "spill"): a non-fault budget word of the
  // checker where one fits.
  static const char* SpillRefusal(std::string_view spill) {
    if (spill == "memory") return "room";
    if (spill == "busy") return "busy";
    if (spill == "daily") return "daily";
    return "spill";
  }
  // An open of `key` that did not restore its read-ahead point from disk (`restored`: what it restored). Counts only.
  crucible::BatchRestore MissedReadAhead(std::span<const int> key, size_t restored) {
    if (!disk_) return 0;
    if (const auto [tag, tokens] = read_queue_.Missed(key); tag)
      std::fprintf(stderr, "state_disk read_ahead_miss tag=%llu tokens=%zu restored=%zu\n",
                   static_cast<unsigned long long>(tag), tokens, restored);
    return 0;
  }
  // The slot still holds the tail `resident`, which this prompt repeats. The host cache restores only a longer tail
  // (or the same tokens with other pending rows); otherwise the slot state is the state a restore would write.
  crucible::BatchRestore Resume(const crucible::ServeRequest& r, crucible::BatchResident resident) {
    const auto key = Key(r, r.ids);
    if (const auto tail = cache_.FindTail(key, Policy(r.tenant))) {
      const auto& snapshot = *tail->snapshot;
      if (crucible::HostTailFirst(snapshot.hist.size(), snapshot.resume.replay, resident)) {
        RestoreSnapshot(tail->snapshot);
        return {snapshot.hist.size(), false, snapshot.resume.replay, true, false, tail->guarded};
      }
    } else {
      cache_.Touch(key, Policy(r.tenant));  // no host tail was hit: keep the session live
    }
    // The slot keeps its tail and the MTP history that Settle left with it.
    std::fprintf(stderr, "slot_resume tokens=%zu replay=%d\n", resident.length, resident.replay);
    return {resident.length, false, resident.replay, true, true, resident.guarded};
  }
  // The next request on `slot` overwrites its tail ("One copy"). The host saves that
  // state now unless it holds it already. The stream is unchanged since Tail truncated and kept it, so these are the
  // bytes that Tail would have saved. A request that continues from the tail repeats it: the save is trusted.
  void Release(int slot, bool resumed) {
    fork_base_ = -1;  // set below only when this release queues the tail to disk (ForkPoint's base, review M1)
    cache_.ClearResident(slot);
    auto held = std::move(held_.at(size_t(slot)));
    held_.at(size_t(slot)).reset();
    if (!held || cache_.HoldsTail(held->key, Policy(held->tenant), held->state.replay)) return;
    SequenceState& sequence = engine_.ActiveSequence();
    const double start = crucible::GenerationNow();
    const auto [stk, carry] = Pairs(held->state, slot);
    const size_t bytes = ConversationStateIO::Bytes(engine_, sequence, held->state, stk, carry) +
                         crucible::kConversationPolicyBytes;
    const size_t evictions = cache_.Evictions();
    const auto base = Base(slot);
    const auto share = Share(sequence, held->state, bytes, base);
    const bool saved = cache_.CaptureTail(held->key, Policy(held->tenant), bytes, HostAvailable(),
                                          [&] { return SaveSlot(sequence, held->state, stk, carry, base); },
                                          held->trusted || resumed, held->guarded, false, held->hist, share);
    if (!saved) cache_.NoteRefused(held->key, Policy(held->tenant), held->state.length);  // the tail's prompt is its turn's start
    const auto status = cache_.Status();
    std::fprintf(stderr, "session_replay spill slot=%d tokens=%zu replay=%d resumed=%d saved=%d refused=%s evicted=%zu "
                 "bytes=%zu cache_bytes=%zu copy_bytes=%zu shared_bytes=%zu seconds=%.6f\n", slot, held->state.length,
                 held->state.replay, int(resumed), int(saved), saved ? "-" : status.last.refused.c_str(),
                 cache_.Evictions() - evictions, bytes, cache_.Bytes(), cache_.CopyBytes(), SharedOf(share, bytes),
                 crucible::GenerationNow() - start);
    // Start plan B1a: one line for each state that leaves a slot, with where it went.
    const uint64_t lineage = cache_.LineageOf(held->key, Policy(held->tenant));
    const auto released = [&](const char* outcome) {
      std::fputs(crucible::ReleaseLine("tail", slot, held->state.length, outcome, saved ? "" : status.last.refused, bytes,
                                       crucible::GenerationNow() - start, lineage).c_str(), stderr);
    };
    if (saved) return released("host");
    // the full blocks of the tail stay on the device and the disk writer reads them in chunks. The host holds
    // the rest of the state only (about 250 MB at 128K tokens), not the 3 to 5 GB snapshot that the old direct spill
    // pinned until its write ended. this holds for
    // a handover too. The next request overwrites the slot at once, so the release waits (bounded) until the writer
    // has read the device rows (crucible::kHandoverDrainSeconds); when the bound passes, the write is lost as before.
    if (disk_) {
      const auto plan = ConversationStateIO::PlanLazy(sequence, held->state, disk_->Disk().BlockRows(),
                                                      disk_->Disk().BlockHeadBytes(), disk_->Disk().BlockTailBytes());
      const auto spill = crucible::PlanReleaseSpill(resumed, true, plan.bytes, kLazyMinBytes);
      if (spill.lazy) {
        const bool queued = Direct(slot, held->key, Policy(held->tenant), held->state.length, held->guarded, bytes, share,
                                   [&] { return SaveLazy(slot, sequence, held->state, stk, carry, plan); }, plan.bytes);
        if (queued) fork_base_ = slot;
        if (spill.drain_seconds > 0 && queued) {
          const double waited = crucible::GenerationNow();
          const bool drained = crucible::DrainHandover(spill, queued, [&](double seconds) { return disk_->Drain(seconds); });
          drained_ = std::max(drained_, 0.0) + (crucible::GenerationNow() - waited);
          std::fprintf(stderr, "state_disk handover_drain slot=%d tokens=%zu drained=%d seconds=%.6f\n", slot, held->state.length,
                       int(drained), crucible::GenerationNow() - waited);
        }
        return released(queued ? "disk_queued" : resumed ? "resident" : "lost");
      }
    }
    const bool queued = Direct(slot, held->key, Policy(held->tenant), held->state.length, held->guarded, bytes, share,
                               [&] { return SaveSlot(sequence, held->state, stk, carry, base); });
    if (queued) fork_base_ = slot;
    released(queued ? "disk_queued" : resumed ? "resident" : "lost");
  }
  // A save that leaves the full blocks on the device (ConversationStateIO::SaveLazy). The slot's base does not hold it.
  std::shared_ptr<const ConversationSnapshot> SaveLazy(int slot, SequenceState& sequence, const crucible::ConversationResume& state,
                                                       float* stk, float* carry,
                                                       const ConversationStateIO::LazyPlan& plan) {
    const auto source = std::make_shared<crucible::LazySource>(crucible::DeviceLazyReader(), plan.rows);
    auto snapshot = ConversationStateIO::SaveLazy(engine_, sequence, state, stk, carry, plan, source, lazy_shadow_);
    LazyTrack(slot, source);
    return snapshot;
  }
  // MEDIUM-5 (BatchDiskTier::SpillDirect): the host cache refused this slot state, so it goes straight to
  // disk when the disk tier is on and host memory above the reserve holds its new bytes. Else it is lost, as before.
  // `lazy`: the bytes of the snapshot that `save` leaves on the device (0: all of it is copied to the host).
  template<class Save>
  bool Direct(int slot, std::span<const int> key, const crucible::ConversationPolicy& policy, size_t tokens,
              bool guarded, size_t bytes, const crucible::SharedSave& share, Save save, size_t lazy = 0) {
    if (!disk_) return false;
    const size_t host = lazy ? bytes - lazy : share.host_bytes ? share.host_bytes : bytes;
    // Shadow mode (CRUCIBLE_LAZY_SHADOW) keeps an eager host copy of the lazy rows too: the room check counts it.
    const size_t need = lazy ? host + kLazyStagingBytes + (lazy_shadow_ ? lazy : 0) : host;
    const std::string refused = cache_.Status().last.refused;
    // the room is MemAvailable above the floor and the direct margin (DirectRoom), no budget cap.
    const auto result = disk_->SpillDirect(key, policy, guarded, refused, bytes, need, cache_.DirectRoom(HostAvailable()), save,
                                       lazy ? host : 0);
    cache_.NoteSpill(key, policy, result);  // the miss ledger: the record of the refused save learns the disk's answer
    if (result.empty()) return false;
    // Numbers and fixed words only (the key and the tenant never go to a log line).
    std::fprintf(stderr, "state_disk direct slot=%d tokens=%zu bytes=%zu need=%zu result=%s reason=%s lazy=%zu host=%zu\n",
                 slot, tokens, bytes, need, result == "queued" ? "queued" : "refused", result == "queued" ? "-" : result.c_str(), lazy,
                 host);
    return result == "queued";
  }
  // the session frontier at `cursor` stays in the slot. Shared frontiers stay
  // host copies (other sessions restore them). A full-window request that warmed its MTP rows keeps its host copy
  // with them (a checkpoint holds target state only; LOW-1).
  bool KeepFrontier(const crucible::ServeRequest& r, size_t cursor,
                    const std::function<bool(const crucible::SlotFrontier&)>& keep) {
    if (r.cache_control == "bypass") return false;
    for (const auto& frontier : crucible::BatchCacheFrontiers(r.ids.size(), size_t(r.cache_prefix_tokens), rows_,
                                                              size_t(r.shared_prefix_tokens))) {
      if (frontier.position != cursor) continue;
      // HIGH-1: off the 128-row grid (--prefill 0, or rows that are not a multiple of 128) the host
      // copy could not be made later, so the host copies it now.
      if (frontier.retention != crucible::CacheRetention::Session || !crucible::SlotFrontierGrid(cursor, rows_))
        return false;
      if (MtpHistory(r) && mtp_->Live(Slot(), cursor)) return false;
      const auto key = Key(r, r.ids);
      const std::span<const int> below(key.data(), cursor);
      // Asked before the marks below, as Capture asks it before Admit.
      const crucible::SlotFrontier meta{size_t(r.cache_prefix_tokens), frontier.speculative,
                                        cache_.ProvenBelow(below, Policy(r.tenant))};
      if (!keep(meta)) return false;
      cache_.KeepInSlot(below, Policy(r.tenant), frontier.speculative);
      std::fprintf(stderr, "slot_frontier keep slot=%d tokens=%zu speculative=%d\n", Slot(), cursor,
                   int(frontier.speculative));
      return true;
    }
    return false;
  }
  // MEDIUM-2: Find's rule for a host frontier of the point's length (Lookup), so the slot and the host restore the
  // same length for one prompt.
  bool FrontierFits(const crucible::ServeRequest& r, const crucible::SlotCheckpoint& point) const {
    if (r.cache_control != "auto" || r.ids.size() < 2) return false;
    return crucible::SlotFrontierFits(point.hist.size(), point.frontier.boundary, r.ids.size(),
                                      size_t(r.cache_prefix_tokens), crucible::BatchRestoreLimit(r), rows_);
  }
  // Whether Resume would restore a host tail instead of the slot's tail (FindTail and HostTailFirst, with no change
  // to the cache): then the open drops the slot's points, and the Frontier points go to the host first.
  bool ResumeHost(const crucible::ServeRequest& r, crucible::BatchResident resident) const {
    const auto [length, replay] = cache_.PeekTailState(Key(r, r.ids), Policy(r.tenant));
    return length && crucible::HostTailFirst(length, replay, resident);
  }
  // HIGH-1: an open writes over the slot's Frontier point (another session, a reset, a host restore): its host copy,
  // as a Capture at its position would save it, with its speculative and proven flags (MEDIUM-3). The rows below
  // the point are the slot's own and the fixed state is in the checkpoint buffer (SlotCheckpointIO::SaveFrom). A
  // refused copy loses the state (speed only); the open goes on.
  void Handover(int slot, int index, const crucible::SlotCheckpoint& point) {
    SequenceState& sequence = engine_.ActiveSequence();
    const double start = crucible::GenerationNow();
    const size_t length = point.hist.size();
    const auto state = crucible::BatchFrontierResume(length, point.frontier.boundary);
    const size_t bytes = ConversationStateIO::BytesAt(engine_, sequence, state, length, stk_, carry_) +
                         crucible::kConversationPolicyBytes;
    const size_t evictions = cache_.Evictions();
    const auto base = Base(slot);
    const auto share = Share(sequence, state, bytes, base);
    const crucible::CacheFrontier frontier{length, crucible::CacheRetention::Session, point.frontier.speculative};
    const auto save = [&] {
      auto snapshot = SlotCheckpointIO::SaveFrom(engine_, sequence, Buffer(slot, index), point, state, stk_, carry_, base);
      // The slot holds the snapshot's rows. A base with more rows stays: it shares more with the tail save next.
      if (!base.snapshot || base.rows <= length) bases_.Hold(slot, snapshot);
      return snapshot;
    };
    const bool saved = cache_.Capture(point.key, Policy(point.tenant), frontier, bytes, HostAvailable(), save, point.hist,
                                      share, point.frontier.proven);
    if (!saved) cache_.NoteRefused(point.key, Policy(point.tenant), point.hist.size());
    // Numeric fields only (a test script sums them). copy_bytes: the bytes that the device copied (not the cache's copy class).
    // `request`: the open that wrote over the point (fix 2, item 10).
    std::fprintf(stderr, "slot_frontier_handover slot=%d tokens=%zu speculative=%d saved=%d evicted=%zu bytes=%zu "
                 "copy_bytes=%zu shared_bytes=%zu cache_bytes=%zu seconds=%.6f request=%llu\n", slot, length,
                 int(point.frontier.speculative), int(saved), cache_.Evictions() - evictions, bytes,
                 saved ? bytes - SharedOf(share, bytes) : 0, saved ? SharedOf(share, bytes) : 0, cache_.Bytes(),
                 crucible::GenerationNow() - start, static_cast<unsigned long long>(request_));
    const bool queued = !saved && Direct(slot, point.key, Policy(point.tenant), length, false, bytes, share, save);
    std::fputs(crucible::ReleaseLine("frontier", slot, length, saved ? "host" : queued ? "disk_queued" : "lost",
                                     saved ? "" : cache_.Status().last.refused, bytes, crucible::GenerationNow() - start,
                                     cache_.LineageOf(point.key, Policy(point.tenant))).c_str(), stderr);
  }
  // Part B: another session's open drops the slot's points, and Release has just given up
  // the tail `tail`. The general point (slot, index) goes to disk as a derived state: its full trunk blocks are the
  // tail's (StateDisk::SpillDerived), so the host copies only the fixed state from the checkpoint buffer, the rows of
  // the open block and the stacks (about 152 to 260 MB). It restores as a tail does (contract A). A refusal or a fault
  // (any std::exception, review M2) loses only this point (speed only); the open goes on. Only a tail that this release
  // queued now is a base (review M1): a tail that was on disk before may hold the bytes of another computation.
  void ForkPoint(int slot, int index, const crucible::SlotCheckpoint& point, std::span<const int> tail) {
    if (!disk_) return;
    const bool base_now = fork_base_ == slot;
    fork_base_ = -1;
    const double start = crucible::GenerationNow();
    const size_t length = point.hist.size();
    std::string result;
    size_t need = 0;
    try {
      result = ForkSpill(slot, index, point, tail, base_now, need);
    } catch (const std::exception& error) {
      std::fprintf(stderr, "state_disk fork_fault slot=%d tokens=%zu error=%s\n", slot, length, error.what());
      result = "fault";
    }
    const bool queued = result == "queued";
    std::fputs(crucible::ReleaseLine("fork", slot, length, queued ? "disk_queued" : "lost", queued ? "" : result, need,
                                     crucible::GenerationNow() - start,
                                     cache_.LineageOf(point.key, Policy(point.tenant))).c_str(), stderr);
  }
  // ForkPoint's copy and spill: "queued" or the refusal word; `need` gets the host bytes that the copy takes.
  std::string ForkSpill(int slot, int index, const crucible::SlotCheckpoint& point, std::span<const int> tail, bool base_now,
                        size_t& need) {
    SequenceState& sequence = engine_.ActiveSequence();
    const size_t length = point.hist.size();
    crucible::ConversationResume state;  // a tail-class state with no pending rows and no MTP rows
    state.length = length;
    const size_t blocks = length / std::max<size_t>(disk_->Disk().BlockRows(), 1);
    const auto derived = ConversationStateIO::DerivedIntervals(sequence, state, disk_->Disk().BlockRows(),
                                                               disk_->Disk().BlockHeadBytes(),
                                                               disk_->Disk().BlockTailBytes(), blocks);
    const size_t bytes = ConversationStateIO::BytesAt(engine_, sequence, state, length, stk_, carry_) +
                         crucible::kConversationPolicyBytes;
    need = bytes - std::min<size_t>(bytes, crucible::RangeBytes(derived));
    if (derived.empty()) return "policy";
    return disk_->SpillFork(point.key, Policy(point.tenant), point.guarded, tail, base_now, blocks, need,
                            cache_.DirectRoom(HostAvailable()),
                            [&] { return SlotCheckpointIO::SaveDerived(engine_, sequence, Buffer(slot, index), point, state,
                                                                       stk_, carry_, derived); });
  }
  // frontier-copy: the open on the selected (target) slot missed the host, and
  // another slot holds Frontier point (from, index) for its prefix. SlotCheckpointIO::CopyTo writes the target the
  // device state that a host snapshot of that point (as Handover saves it) and its restore write, slot to slot (fc-d2d):
  // the host keeps no bytes, the copy needs no cache room and evicts nothing, and the target holds no base. A refusal
  // (0) leaves the open to the host restore.
  crucible::BatchRestore FrontierCopy(const crucible::ServeRequest& r, int from, int index,
                                      const crucible::SlotCheckpoint& point) {
    const int target = Slot();
    const double start = crucible::GenerationNow();
    // W1: only a point of the request's own tenant is copied (BatchSession::Donor picks no other). Checked
    // before any write; the open then takes the host path.
    if (point.tenant != r.tenant) return 0;
    // As a slot Frontier load (checkpoint_load): a host frontier hit is a whole pool block and prefill chunk with no
    // pending rows (design section 2). Checked before any write.
    if (!crucible::SlotFrontierGrid(point.hist.size(), rows_, point.replay))
      throw std::logic_error("slot frontier resume needs a grid point with no pending rows");
    // As Restore: every host restore writes the slot, so its MTP history and base are gone.
    if (mtp_) mtp_->Restored(target, std::nullopt);
    bases_.Clear(target);
    LazyEnd(target);
    // The session selects the target again on every exit; this guard covers the hook alone.
    const struct Reselect { Engine& engine; int slot; ~Reselect() { engine.SelectStream(slot); } } reselect{engine_, target};
    engine_.SelectStream(from);
    SequenceState& donor = engine_.ActiveSequence();
    engine_.SelectStream(target);
    SequenceState& sequence = engine_.ActiveSequence();
    const size_t length = point.hist.size();
    const auto state = crucible::BatchFrontierResume(length, point.frontier.boundary);
    const size_t bytes = ConversationStateIO::BytesAt(engine_, donor, state, length, stk_, carry_) +
                         crucible::kConversationPolicyBytes;
    const size_t evictions = cache_.Evictions();
    const char* reason = nullptr;
    const double copy = crucible::GenerationNow();
    // Only an allocation may fall back: CopyTo makes its host lists before its first write to the target. Any other
    // failure poisons the worker, as a failed host restore does.
    try {
      SlotCheckpointIO::CopyTo(engine_, donor, Buffer(from, index), point, state, stk_, carry_, sequence);
    } catch (const std::bad_alloc&) {
      reason = "memory";
    }
    const double copied = reason ? 0 : crucible::GenerationNow() - copy;
    // A Frontier hit keeps the session live, as a slot Frontier load does.
    if (!reason) cache_.Touch(point.key, Policy(point.tenant));
    // Fixed identifiers and numbers only; the fields of the host copy, so the parsers do not change. copy_bytes: the
    // snapshot bytes that the device copied slot to slot (shared_bytes 0: no host chunks).
    std::fprintf(stderr, "slot_frontier_copy slot=%d from=%d tokens=%zu speculative=%d result=%s reason=%s evicted=%zu "
                 "bytes=%zu copy_bytes=%zu shared_bytes=%zu cache_bytes=%zu pinned_bytes=%zu copy_seconds=%.6f "
                 "seconds=%.6f\n", target, from, length, int(point.frontier.speculative), reason ? "refused" : "hit",
                 reason ? reason : "none", cache_.Evictions() - evictions, bytes, reason ? 0 : bytes, size_t(0),
                 cache_.Bytes(), crucible::SnapshotChunkPool::Instance().PinnedBytes(), copied,
                 crucible::GenerationNow() - start);
    if (reason) return 0;
    return length;
  }
  // Header point: the first prefill command of a cold request on the selected (target) slot
  // copies checkpoint (from, index) of another slot, whose rows below the point stay as they are while it runs. Device to
  // device, no host stage and no cache room (SlotCheckpointIO::CopyPointTo). Returns the point's length, 0 for no copy.
  size_t PointCopy(const crucible::ServeRequest& r, int from, int index, const crucible::SlotCheckpoint& point) {
    const int target = Slot();
    // Twin prompts (CRUCIBLE_TWIN): an End point too, with the MTP carry that its outputs name (as checkpoint_load).
    const bool end = point.kind == crucible::CheckpointKind::End;
    if (point.tenant != r.tenant || (point.kind != crucible::CheckpointKind::Pre && !end) || point.replay != 0) return 0;
    if (target == from) return 0;
    // As a checkpoint load: a restore writes the slot, so its MTP history, base and lazy disk reads are gone.
    if (mtp_) mtp_->Restored(target, std::nullopt);
    bases_.Clear(target);
    LazyEnd(target);
    const struct Reselect { Engine& engine; int slot; ~Reselect() { engine.SelectStream(slot); } } reselect{engine_, target};
    engine_.SelectStream(from);
    SequenceState& donor = engine_.ActiveSequence();
    engine_.SelectStream(target);
    SequenceState& sequence = engine_.ActiveSequence();
    SlotCheckpointIO::CopyPointTo(donor, Buffer(from, index), point, sequence);
    if (end && mtp_ && point.outputs && point.outputs->carry) CopyCarry(Buffer(from, index), target, false);
    return point.hist.size();
  }
  // HIGH-2: the open resumes from the slot's own Frontier point. The slot's tail is the output that the prompt left
  // (Pi drops the reasoning), and the open writes over it: it leaves without a host copy.
  void Drop(int slot) {
    cache_.ClearResident(slot);
    auto held = std::move(held_.at(size_t(slot)));
    held_.at(size_t(slot)).reset();
    if (held) std::fprintf(stderr, "slot_frontier drop slot=%d tokens=%zu\n", slot, held->state.length);
  }
  // The first frontier after `cursor` that Capture may save (merged bulk launches end there).
  size_t NextCapture(const crucible::ServeRequest& r, size_t cursor) const {
    size_t next = SIZE_MAX;
    if (r.cache_control == "bypass") return next;
    for (const auto& frontier : crucible::BatchCacheFrontiers(r.ids.size(), size_t(r.cache_prefix_tokens), rows_,
                                                              size_t(r.shared_prefix_tokens)))
      if (frontier.position > cursor) next = std::min(next, frontier.position);
    return next;
  }
  // x4-tail: `from` (the cut buffer) holds the fixed state at `cursor` while the slot holds later rows.
  void Capture(const crucible::ServeRequest& r, size_t cursor, const SlotCheckpointIO::Buffer* from = nullptr) {
    if (r.cache_control == "bypass") return;
    for (const auto& frontier : crucible::BatchCacheFrontiers(r.ids.size(), size_t(r.cache_prefix_tokens), rows_,
                                                              size_t(r.shared_prefix_tokens))) {
      if (frontier.position != cursor) continue;
      auto state = crucible::BatchFrontierResume(cursor, size_t(r.cache_prefix_tokens));
      // A full-window request saves its MTP rows when it warmed the whole prefix (else target state, same key).
      const int slot = Slot();
      if (const auto held = MtpHistory(r) ? mtp_->Live(slot, cursor) : std::nullopt) {
        state.mpos = held->Mpos();
        state.have_carry = true;
      }
      const auto [stk, carry] = Pairs(state, slot);
      SequenceState& sequence = engine_.ActiveSequence();
      const size_t bytes = (from ? ConversationStateIO::BytesAt(engine_, sequence, state, cursor, stk, carry)
                                 : ConversationStateIO::Bytes(engine_, sequence, state, stk, carry)) +
                           crucible::kConversationPolicyBytes;
      const size_t evictions = cache_.Evictions(), superseded = cache_.SupersededEvictions();
      const auto base = Base(slot);
      const auto save = [&] {
        if (!from) return SaveSlot(sequence, state, stk, carry, base);
        // Handover's rule: the slot holds the snapshot's rows; a base with more rows stays.
        crucible::SlotCheckpoint point;
        point.hist.assign(r.ids.begin(), r.ids.begin() + std::ptrdiff_t(cursor));
        auto snapshot = SlotCheckpointIO::SaveFrom(engine_, sequence, *from, point, state, stk, carry, base);
        if (!base.snapshot || base.rows <= cursor) bases_.Hold(slot, snapshot);
        return snapshot;
      };
      const auto key = Key(r, r.ids);
      const auto share = Share(sequence, state, bytes, base);
      const bool saved = cache_.Capture(key, Policy(r.tenant), frontier, bytes, HostAvailable(), save, r.ids, share);
      if (!saved) {
        const auto prefix = std::span<const int>(key).first(cursor);
        cache_.NoteRefused(prefix, Policy(r.tenant));
        if (frontier.retention == crucible::CacheRetention::Session && !frontier.speculative)
          Direct(slot, prefix, Policy(r.tenant), cursor, false, bytes, share, save);
      }
      // Eviction trace for the retention policy check.
      std::fprintf(stderr, "cache_capture tokens=%zu class=%s saved=%d evicted=%zu superseded_evicted=%zu cache_bytes=%zu\n",
                   cursor, frontier.retention == crucible::CacheRetention::Shared ? "shared" : "session", int(saved),
                   cache_.Evictions() - evictions, cache_.SupersededEvictions() - superseded, cache_.Bytes());
    }
  }
  // Session replay (G15): save the finished request's state through its last published token but one. The rule is
  // ConversationTailState, shared with serial serve: a window cut by a stop or limit is truncated, not skipped.
  // A tail of a replayed turn is trusted: it replaces the older states of its branch. With a guard (reasoning, or a
  // continuation job) it is trusted only when the replayed tail was guarded too, which shows that this client sends
  // the reasoning back. Any other tail is speculative until a later prompt repeats it. Returns the tail state that
  // the slot keeps for the next turn, saved or not.
  std::optional<crucible::BatchResident> Tail(const crucible::ServeRequest& r, std::span<const int> generated,
                                              int pending, crucible::BatchTailSource source) {
    const auto kept = crucible::ConversationTailState(engine_.Length(), r.ids.size(), generated.size(), pending);
    if (!kept) {
      std::fprintf(stderr, "session_replay skip length=%zu generated=%zu replay=%d\n", size_t(engine_.Length()),
                   generated.size(), pending);
      return std::nullopt;
    }
    const size_t logical = kept->length;
    const int replay = kept->replay;
    if (engine_.Length() > logical) engine_.Truncate(logical);
    SequenceState& sequence = engine_.ActiveSequence();
    std::vector<int> hist(r.ids);
    hist.insert(hist.end(), generated.begin(), generated.end() - 1);
    crucible::ConversationResume state;
    state.length = logical;
    state.replay = replay;
    state.next_id = generated.back();
    const int slot = Slot();
    const double start = crucible::GenerationNow();
    // A full-window tail keeps the MTP history up to its last row (the slot keeps it too, for slot resume).
    if (const auto held = MtpHistory(r) ? mtp_->Settle(slot, logical) : std::nullopt) {
      state.mpos = held->Mpos();
      state.have_carry = true;
    } else if (mtp_ && !MtpHistory(r)) {
      mtp_->Restored(slot, std::nullopt);  // the slot's MTP rows no longer match its target rows
    }
    const auto [stk, carry] = Pairs(state, slot);
    const size_t bytes = ConversationStateIO::Bytes(engine_, sequence, state, stk, carry) +
                         crucible::kConversationPolicyBytes;
    const bool guarded = r.cache_tail == "guard";
    const bool trusted = source.replayed && (!guarded || source.guarded);
    // With slot resume the slot keeps this state, so the host copy takes only free room (Release saves it later).
    const bool resident = slot_resume_ && source.slot >= 0;
    const size_t evictions = cache_.Evictions();
    auto key = Key(r, hist);
    const auto base = Base(slot);
    const auto share = Share(sequence, state, bytes, base);
    const bool saved = cache_.CaptureTail(key, Policy(r.tenant), bytes, HostAvailable(),
                                          [&] { return SaveSlot(sequence, state, stk, carry, base); },
                                          trusted, guarded, resident, hist, share, r.ids.size());
    if (!saved) cache_.NoteRefused(key, Policy(r.tenant), r.ids.size());
    if (resident) {
      cache_.SetResident(source.slot, key, replay, Policy(r.tenant));
      held_.at(size_t(source.slot)) = Held{std::move(hist), std::move(key), state, trusted, guarded, r.tenant};
    }
    std::fprintf(stderr, "session_replay tail tokens=%zu replay=%d saved=%d trusted=%d evicted=%zu bytes=%zu "
                 "cache_bytes=%zu copy_bytes=%zu shared_bytes=%zu seconds=%.6f\n", logical, replay, int(saved),
                 int(trusted), cache_.Evictions() - evictions, bytes, cache_.Bytes(), cache_.CopyBytes(),
                 SharedOf(share, bytes), crucible::GenerationNow() - start);
    // A resident copy stays in its slot: Release saves it, or sends it to disk, when the slot needs the room.
    if (!saved && !resident)
      Direct(slot, key, Policy(r.tenant), logical, guarded, bytes, share,
             [&] { return SaveSlot(sequence, state, stk, carry, base); });
    return crucible::BatchResident{logical, replay, guarded};
  }
  // a tail save that pinned new chunks on the device worker stopped every decoder (0.19 s at 32K, 0.65 s at
  // 128K). The pool's helper pins the tails of the decoding slots while they decode, so the save takes idle chunks.
  // It stays inside the pinned limit (the cache budget) and leaves the host reserve free.
  void Expect(const crucible::ServeRequest& r, int slot, size_t rows) {
    // less the chunks that the save shares with the state that the slot holds now.
    const size_t whole = rows ? ConversationStateIO::SaveBytes(engine_.ActiveSequence(), rows, MtpHistory(r)) : 0;
    const size_t shared = rows ? ConversationStateIO::SharedBytes(engine_.ActiveSequence(), rows, Base(slot)) : 0;
    expected_.at(size_t(slot)) = whole > shared ? whole - shared : 0;
    ReserveExpected();
  }
  static crucible::pd::Reserve PdReserve(Engine& engine, size_t budget, const crucible::pd::Options& pd) {
    if (pd.role.empty()) return {};
    engine.SelectStream(0);
    return crucible::pd::Reserve::For(engine.ActiveSequence(), budget, pd.role == "recv", pd);
  }
  void ReserveExpected() {
    const uint64_t floor = cache_.HostReserve() + crucible::SnapshotChunkPool::kChunkBytes;
    crucible::SnapshotChunkPool::Instance().Reserve(std::accumulate(expected_.begin(), expected_.end(), pd_reserve_.pinned),
                                                    [floor] { return crucible::AvailableHostMemory().value_or(0) >= floor; },
                                                    pd_reserve_.receiver);
  }
  // The tail that a slot keeps after its request (slot resume), with what Release needs to save it.
  // `hist`: the tail's tokens; `key`: its cache key; `tenant`: its request's tenant, the policy of its saves.
  struct Held {
    std::vector<int> hist, key;
    crucible::ConversationResume state;
    bool trusted = false, guarded = false;
    crucible::StateTenant tenant = crucible::kLocalTenant;
  };
  std::optional<crucible::pd::Config> sender_;
  std::unique_ptr<crucible::pd::Receiver> receiver_;
  Engine& engine_;
  BatchMtpSlots* mtp_ = nullptr;
  bool session_replay_;
  const bool slot_resume_;
  const size_t checkpoint_bytes_;
  const size_t cut_bytes_;  // x4-tail: the cut buffer, 0 without joins
  const crucible::pd::Options pd_;
  const crucible::pd::Reserve pd_reserve_;
  std::vector<std::unique_ptr<SlotCheckpointIO::Buffer>> buffers_;
  std::unique_ptr<SlotCheckpointIO::Buffer> cut_;
  std::array<std::optional<Held>, kMaxStreams> held_;
  std::array<size_t, kMaxStreams> expected_{};  // per slot: the bytes of the tail that its request may save (Expect)
  crucible::SlotBases<ConversationSnapshot, kMaxStreams> bases_;  // an earlier change
  // CRUCIBLE_LAZY_SHADOW=1 (a soak check): a lazy spill keeps the eager copy and the writer compares its pieces with it.
  const bool lazy_shadow_ = [] { const char* on = crucible::SwitchText("CRUCIBLE_LAZY_SHADOW"); return on && on[0] == '1'; }();
  std::array<std::vector<std::weak_ptr<crucible::LazySource>>, kMaxStreams> lazy_;  // (LazyTrack)
  crucible::BatchConversationCache<ConversationSnapshot> cache_;
  // Declared after cache_: it is destroyed first, so no writer job outlives the entries that it holds.
  std::unique_ptr<crucible::BatchDiskTier<ConversationSnapshot>> disk_;
  bool fork_points_ = false;  // SetForkPoints
  int fork_base_ = -1;  // the slot whose Release queued its tail to disk in this open (ForkPoint's base), or -1
  crucible::BatchReadQueue read_queue_;  // the waiting turns and the points that reads took
  uint64_t request_ = 0;  // the request whose open runs now (the log tag of restore and handover lines)
  crucible::DurableMemo<crucible::StateTenant> durable_;  // the miss ledger's disk probes (hooks.durable)
  double drained_ = -1;   // the miss ledger: seconds that releases waited for the writer since the last open (hooks.drained)
  const int rows_;
  float* const stk_;
  float* const carry_;
  // Per-tier counters: Lookup counts the host and disk tiers, BatchSession the slot tier (slot_served).
  crucible::BatchCacheCounters counters_;
};

// Bridges native PD (--pd-native send/recv) onto the unified dynamic paged KV pool when use_paged_kv is active.
// Invariants:
// - pd::Receiver's background thread never touches QsaUnifiedKvController, KvPagePool, or HIP.
// - All 64-token page scatter/gather runs single-threaded on the engine loop (default HIP stream).
// - Host staging budget (pd_reserve_.bytes) is coordinated with QsaUnifiedKvController::reserve_bytes
//   and SnapshotChunkPool::SetPinnedLimit.
class PagedPdBridge {
 public:
  PagedPdBridge(Engine& engine, crucible::QsaUnifiedKvController& kv_pool, size_t budget,
                const crucible::pd::Options& pd)
      : engine_(engine),
        kv_pool_(kv_pool),
        pd_(pd),
        pd_reserve_(crucible::pd::Reserve::For(engine.ActiveSequence(), budget, pd.role == "recv", pd)),
        rows_(engine.PrefillRows() > 0 ? engine.PrefillRows() : kMaxRows),
        stk_(Zeros<float>(size_t(kMaxRows + 1) * kWide)),
        carry_(Zeros<float>(kWide)),
        base_cache_(pd.role == "recv" ? pd_reserve_.bytes / 2 : 0) {
    crucible::SnapshotChunkPool::Instance().SetPinnedLimit(pd_reserve_.pinned);
    if (pd_reserve_.bytes) {
      std::fprintf(stderr, "pd_reserve rows=%zu budget=%zu pinned=%zu cache=0\n",
                   pd_reserve_.rows, pd_reserve_.bytes, pd_reserve_.pinned);
    }
  }
  ~PagedPdBridge() {
    crucible::SnapshotChunkPool::Instance().StopReserve();
    receiver_.reset();
    base_cache_.Clear();
    if (stk_) HIP_OK_CLEANUP(hipFree(stk_));
    if (carry_) HIP_OK_CLEANUP(hipFree(carry_));
  }
  PagedPdBridge(const PagedPdBridge&) = delete;
  PagedPdBridge& operator=(const PagedPdBridge&) = delete;

  void SetMtp(BatchMtpSlots* mtp) { mtp_ = mtp; }
  const crucible::pd::Reserve& Reserve() const noexcept { return pd_reserve_; }

  crucible::BatchCacheHooks Hooks() {
    crucible::BatchCacheHooks hooks;
    if (pd_.role == "recv") {
      // Receiver's background thread reads only base_cache_ (immutable ConversationSnapshots
      // recorded on the engine loop after RestorePaged) and never touches KvPagePool or HIP.
      receiver_ = std::make_unique<crucible::pd::Receiver>(
          crucible::pd::LoadConfig(pd_), engine_.ActiveSequence(), rows_, pd_reserve_.bytes, pd_reserve_.rows,
          [this](std::span<const int> ids, const crucible::StateTenant& tenant) {
            return base_cache_.FindLongestPrefix(ids, tenant, crucible::kStateBlockRows);
          });
      hooks.pd_reserve = [this](const std::string& ticket, size_t rows, bool mtp) {
        if (receiver_->ReserveTicket(ticket, rows, mtp)) return true;
        while (true) {
          const size_t deficit = receiver_->ReserveDeficit(rows, mtp);
          if (deficit == 0) return receiver_->ReserveTicket(ticket, rows, mtp);
          if (base_cache_.Bytes() < deficit) return false;
          if (!base_cache_.EvictOldest()) return false;
          if (receiver_->ReserveTicket(ticket, rows, mtp)) return true;
        }
      };
      hooks.pd_cancel = [this](const std::string& ticket) { receiver_->Cancel(ticket); };
    } else if (pd_.role == "send") {
      sender_ = crucible::pd::LoadConfig(pd_);
    }
    hooks.pd_claim = [this](const crucible::ServeRequest& r) -> crucible::BatchCacheHooks::PdRestore {
      if (receiver_ && r.pd_ticket.empty()) return {};
      if (r.ids.size() > pd_reserve_.rows)
        throw crucible::RecoverableOpenError("PD prompt exceeds reserved capacity");
      if (r.pd_ticket.empty() || (receiver_ && r.cache_control != "refresh"))
        throw crucible::RecoverableOpenError("PD requires a ticket and receiver refresh");
      try {
        crucible::pd::Check(r, pd_.mtp, pd_.sampled);
      } catch (const std::exception& ex) {
        throw crucible::RecoverableOpenError(ex.what());
      }
      if (r.spec && !mtp_) throw crucible::RecoverableOpenError("PD speculation requires native MTP");
      if (receiver_) {
        auto item = receiver_->Claim(r);
        if (!item) return {};
        if (r.spec && !crucible::PdPromptHistory(r, item->snapshot->resume))
          throw crucible::RecoverableOpenError("PD prompt has incompatible MTP history");
        return [this, item = std::move(item)](const crucible::ServeRequest& request) {
          return Restore(request, item);
        };
      }
      return {};
    };
    if (sender_) {
      crucible::pd::InstallExport(hooks, *sender_, [this](uint64_t id, const crucible::ServeRequest& r,
                                                          int greedy, std::vector<float> logits) {
        auto& seq = engine_.ActiveSequence();
        const int slot = Slot();
        crucible::ConversationResume resume;
        resume.length = r.ids.size();
        resume.prompt_only = true;
        float* carry = carry_;
        if (r.spec) {
          const auto paired = mtp_->Paired(id, slot, resume.length);
          resume.have_carry = true;
          resume.mpos = paired.Mpos();
          carry = mtp_->Carry(slot);
        }
        const double start = crucible::GenerationNow();
        const auto snapshot = ConversationStateIO::SavePaged(engine_, seq, kv_pool_, slot, resume, stk_, carry);
        const double saved = crucible::GenerationNow();
        std::fprintf(stderr, "pd_export rows=%zu save_ms=%.3f\n", r.ids.size(), (saved - start) * 1000);
        return [cfg = *sender_, r, snapshot, head = ConversationStateIO::HeadBytes(seq), rows = rows_,
                greedy, logits = std::move(logits)] {
          crucible::pd::Publish(cfg, r, *snapshot, head, rows, greedy, logits);
        };
      });
    }
    return hooks;
  }

 private:
  int Slot() const { return engine_.ActiveStream(); }

  crucible::BatchRestore Restore(const crucible::ServeRequest& r, const std::shared_ptr<crucible::pd::Ready>& item) {
    const int slot = Slot();
    if (mtp_) mtp_->Restored(slot, std::nullopt);
    crucible::BatchRestore hit{r.ids.size()};
    hit.tier = crucible::BatchCacheTier::Host;
    hit.pd_outputs = std::make_shared<const crucible::PromptOutputs>(
        crucible::PromptOutputs{item->greedy, item->logits, r.spec > 0});
    const double start = crucible::GenerationNow();
    if (r.spec) {
      const auto held = crucible::PdPromptHistory(r, item->snapshot->resume);
      ConversationStateIO::RestorePaged(engine_, engine_.ActiveSequence(), kv_pool_, slot, *item->snapshot,
                                        mtp_->Stacks(slot), mtp_->Carry(slot));
      mtp_->Restored(slot, held);
    } else {
      ConversationStateIO::RestorePaged(engine_, engine_.ActiveSequence(), kv_pool_, slot, *item->snapshot,
                                        stk_, carry_);
    }
    base_cache_.Insert(r.tenant, item->snapshot);
    std::fprintf(stderr, "PD restore rows=%zu ms=%.6f\n", r.ids.size(),
                 (crucible::GenerationNow() - start) * 1000);
    return hit;
  }

  Engine& engine_;
  crucible::QsaUnifiedKvController& kv_pool_;
  crucible::pd::Options pd_;
  crucible::pd::Reserve pd_reserve_;
  int rows_ = 0;
  BatchMtpSlots* mtp_ = nullptr;
  float* stk_ = nullptr;
  float* carry_ = nullptr;
  crucible::pd::BaseCache base_cache_;
  std::unique_ptr<crucible::pd::Receiver> receiver_;
  std::optional<crucible::pd::Config> sender_;
};

// Solo speculative steps for batch serving (G6a). Prompt pairing mirrors RunPrompt and
// each step mirrors one greedy RunGen iteration with overlap and head_auto off. Draft state is per request.
class BatchSpecDecoder : public BatchMtpSlots {
 public:
  // blocks: the serve --draft-blocks selection; empty keeps the built-in 64K selection.
  explicit BatchSpecDecoder(Engine& engine, const std::vector<int>& blocks = {}) : engine_(engine) {
    for (int slot = 0; slot < kMaxStreams; ++slot) {
      stk_[slot] = Zeros<float>(size_t(stk_rows_) * kWide);
      carry_[slot] = Zeros<float>(kCarryFloats);
    }
    if (crucible::SpecSpanOn())
      std::fprintf(stderr, "verify span: %d rows for a solo step (CRUCIBLE_SPEC_SPAN=%d)\n", engine_.SpanRows(),
                   crucible::SpecSpanRows());
    // One head for every request in last-row mode (draft_q > 0), never adapted. It changes only the drafts.
    if (blocks.empty()) {
#ifdef QWEN4_MODEL_TARGET
      if (engine_.HasDFlash2()) {
        engine_.DraftHead({kDFlashDraftBlocks98k.begin(), kDFlashDraftBlocks98k.end()}, true, false, false);
      } else
#endif
      engine_.DraftHead({kDefaultDraftBlocks.begin(), kDefaultDraftBlocks.end()}, true, false, false);
    } else {
      engine_.DraftHead(blocks, true, false, false);
      std::fprintf(stderr, "%s\n", ServeDraftHeadLine((int)blocks.size(), (int)kDefaultDraftBlocks.size(),
                                                      engine_.DraftTokenBytes()).c_str());
    }
  }
  crucible::BatchSpecHooks Hooks() {
    crucible::BatchSpecHooks hooks;
    hooks.check = [](const crucible::ServeRequest& r) { return Check(r); };
    hooks.open = [this](uint64_t id, int slot, const crucible::ServeRequest& r, size_t cached) { Open(id, slot, r, cached); };
    hooks.extend = [this](uint64_t id, int slot, const crucible::ServeRequest& r, size_t live) { Extend(id, slot, r, live); };
    hooks.fork = [this](uint64_t id, uint64_t donor) { Fork(states_.at(id), states_.at(donor)); };
    hooks.chunk = [this](uint64_t id, size_t start, int rows, bool bulk) { Chunk(states_.at(id), start, rows, bulk); };
    hooks.chunk_stacks = [this](uint64_t id, size_t start, int rows, int offset, bool skip_warm) {
      ChunkFromPromptStacks(states_.at(id), start, rows, offset, skip_warm);
    };
    hooks.stacks = [this](uint64_t id, size_t start, int rows) {
      return DraftWarmupRow(start, rows, states_.at(id).mtp_start);
    };
    hooks.first = [this](uint64_t id, int token) { First(states_.at(id), token); };
    hooks.step = [this](uint64_t id, int last, size_t remaining, uint64_t position) {
      return Solo(states_.at(id), last, remaining, position);
    };
    hooks.replay = [this](uint64_t id) { return states_.at(id).replay; };
    // The done event's draft counters (crucible_turn draft_proposed, draft_accepted, spec_rounds).
    hooks.stats = [this](uint64_t id) {
      const State& s = states_.at(id);
      return crucible::BatchDraftStats{s.proposed, s.accepted, s.steps, s.tally};
    };
    // The same counters after each speculative step (crucible_decode); no tally copy.
    hooks.counts = [this](uint64_t id) {
      const State& s = states_.at(id);
      return crucible::BatchDraftCounts{s.proposed, s.accepted, s.steps};
    };
    hooks.close = [this](uint64_t id) {
      const State& s = states_.at(id);
      // The tail save (Settle) runs after the close and reads these pending pairs.
      closed_.at(size_t(s.slot)) = Closed{s.mpos, s.ctoks, s.Full()};
      // Opt-in draft statistics (G15 A/B: a tail restore starts the MTP warm-up at the restored length).
      if (crucible::SwitchText("CRUCIBLE_SPEC_STATS"))
        std::fprintf(stderr, "spec_stats id=%llu cached=%zu proposed=%ld accepted=%ld steps=%ld lookup_steps=%ld "
                     "lookup_proposed=%ld lookup_accepted=%ld mtp_origin=%zu mtp_continued=%d mtp_restarts=%d\n",
                     static_cast<unsigned long long>(id), s.cached, s.proposed, s.accepted, s.steps, s.lookup_steps,
                     s.lookup_proposed, s.lookup_accepted, s.origin, int(s.continued), s.mtp_restarts);
      // Draft catch-up counters: drafts after packed rows show whether the flushed MTP state still drafts well.
      if (s.packed_rows)
        std::fprintf(stderr, "spec_catchup id=%llu packed_rows=%d flushes=%d resumed_steps=%d resumed_proposed=%d "
                     "resumed_accepted=%d\n", static_cast<unsigned long long>(id), s.packed_rows, s.flushes,
                     s.resumed_steps, s.resumed_proposed, s.resumed_accepted);
      states_.erase(id);
    };
    hooks.commit = [this](uint64_t id, int last) { return Commit(states_.at(id), last); };
    // Grouped proposals only. Accept still applies each request's target sampling law.
    hooks.propose_all = [this](const std::vector<uint64_t>& ids, const std::vector<int>& last,
                               const std::vector<size_t>& remaining, const std::vector<uint64_t>& position,
                               const std::vector<int>& cap) { return ProposeAll(ids, last, remaining, position, cap); };
    hooks.want = [this](uint64_t id, int last) {
      const State& s = states_.at(id);
      if ((s.mtp_off && !s.dflash) || s.history.Empty() || s.history.Back() != last) return 0;
      // Packed spans hold kMaxRows rows, so a wide solo copy depth does not rank a request before the others.
      return int(Lookup(s, std::min(kMaxRows - 1, std::max(s.spec, s.lookup))).size());
    };
    hooks.propose = [this](uint64_t id, int last, size_t remaining, uint64_t position, int cap) {
      State& s = states_.at(id);
      const int replay = s.replay;
      return crucible::VerifySpan{s.slot, Propose(s, last, remaining, position, cap), replay, 1};
    };
    hooks.accept = [this](uint64_t id, int first, std::span<const int> greedy) {
      settle_.push_back(id);
      return Accept(states_.at(id), first, greedy, false, true);
    };
    hooks.accept_compact = [this](uint64_t id, int first, std::span<const int> greedy,
                                  sampling::ShortlistPackets rows) {
      settle_.push_back(id);
      return Accept(states_.at(id), first, greedy, false, true, rows);
    };
    hooks.settle = [this] {
#ifdef QWEN4_MODEL_TARGET
      if (!draft_commits_.empty()) {
        engine_.DFlashCommitPacked(draft_commits_);
        draft_commits_.clear();
      }
#endif
      // Flushes overwrite the residual rows, so they wait until every request has read its rows of the pass.
      for (const uint64_t id : settle_) Flush(states_.at(id));
      settle_.clear();
    };
    hooks.packed = [this](const std::vector<uint64_t>& ids, const std::vector<int>& rows, const std::vector<int>& tokens) {
      Packed(ids, rows, tokens);
    };
    return hooks;
  }
  static std::string Check(const crucible::ServeRequest& r) {
    if (r.draft_head != "64k" || r.draft_adapt != 0 || !(r.draft_q > 0))
      return "batch speculation needs draft_head 64k, draft_adapt 0, and draft_q > 0";
    return {};
  }
  float* Stacks(int slot) override { return stk_.at(size_t(slot)); }
  float* Carry(int slot) override { return carry_.at(size_t(slot)); }
  void Restored(int slot, std::optional<crucible::MtpHeld> held) override {
    held_.at(size_t(slot)) = held;
    closed_.at(size_t(slot)).reset();
  }
  std::optional<crucible::MtpHeld> Live(int slot, size_t cursor) const override {
    for (const auto& [id, s] : states_)
      if (s.slot == slot && s.Full() && s.have_carry && s.ctoks.empty() && cursor > 0 && s.mpos == int(cursor) - 1)
        return crucible::MtpHeld{cursor};
    return std::nullopt;
  }
  crucible::MtpHeld Paired(uint64_t id, int slot, size_t cursor) const override {
    const auto& s = states_.at(id);
    if (s.slot != slot || s.dflash || !s.have_carry || s.mtp_off || s.mtp_needs_reset || s.mtp_restarts ||
        !s.ctoks.empty() || s.replay || s.mpos < 0 || s.origin + size_t(s.mpos) + 1 != cursor)
      throw std::logic_error("PD requires settled MTP pairs and final carry");
    return {cursor, s.origin};
  }
  std::optional<crucible::MtpHeld> Settle(int slot, size_t logical) override {
    const auto closed = std::exchange(closed_.at(size_t(slot)), std::nullopt);
    held_.at(size_t(slot)).reset();
    if (!closed || !closed->full) return std::nullopt;
    const auto plan = crucible::MtpTailFlush(closed->mpos, closed->ctoks.size(), logical, kMaxRows,
                                             engine_.StreamMtpRows(slot));
    if (!plan) return std::nullopt;
    engine_.SelectStream(slot);
    if (plan->flush) engine_.Mtp(stk_[slot], closed->ctoks.data(), plan->flush, closed->mpos, false);
    Copy(carry_[slot], stk_[slot] + size_t(plan->carry) * kWide, kWide);
    held_.at(size_t(slot)) = crucible::MtpHeld{logical};
    return held_[slot];
  }

 private:
  // The verify rows of one step and what acceptance needs.
  struct Proposal {
    std::vector<int> input;  // the last emitted token, then the drafts
    size_t base = 0;         // stream length before the verify rows
    uint64_t next = 0;       // absolute position of the first verified token (keyed law)
    bool consumed = false;   // drafting fed the pending pairs to the MTP
    bool packed_draw = false;  // defer target logits until a verified row needs them
    bool lookup = false;     // the drafts are copied history tokens
  };
  struct State {
    int slot = 0, spec = 0, mpos = 0, replay = 0, lookup = 0, lookup_min = 8;
    float draft_q = 0;
    bool have_carry = false;
    bool dflash = false;
#ifdef QWEN4_MODEL_TARGET
    std::optional<qwen4::DFlashSelection> paired;
    crucible::DFlashBurstState dflash_burst;
    int dflash_block = qwen4::kDFlashBlock;
#endif
    // Set when the draft depth bound reaches zero: later steps are plain rows, and packed rows skip the catch-up.
    bool mtp_off = false;
    // Set when high-concurrency pure AR skipped MTP warm-up or Flush(); reset MTP cleanly before drafting resumes.
    bool mtp_needs_reset = false;
    bool ar_skip_flush = false;
    // Catch-up counters: rows appended by packed passes, MTP flushes, and drafts of the first solo steps after them.
    int packed_rows = 0, flushes = 0, resumed_steps = 0, resumed_proposed = 0, resumed_accepted = 0;
    long proposed = 0, accepted = 0;  // all drafts of this request (CRUCIBLE_SPEC_STATS)
    crucible::DraftTally tally;       // counters by position and by token (draft_tally.h)
    long steps = 0, lookup_steps = 0, lookup_proposed = 0, lookup_accepted = 0;
    size_t cached = 0;
    bool resumed = false;
    size_t mtp_start = 0;
    crucible::sampling::Options sampling;
    crucible::sampling::Phases phases;
    crucible::sampling::Phase phase{};
    const crucible::sampling::Options& ActiveSampling() const {
      return phases.Active(sampling, phase);
    }
    // The prompt and the emitted tokens of a penalized request (sampling_penalty.h); inactive for neutral ones.
    crucible::sampling::PenaltyHistory penalties;
    Proposal proposal;
    std::vector<int> ids, ctoks;
    std::vector<int> stops;      // the request's stop IDs: no draft follows one (draft_stop.h)
    crucible::LookupIndex history;  // prompt and emitted tokens (prompt lookup)
    crucible::CopySpan copy;     // the rule for `lookup`, the copy depth of the next step (spec_span.h)
    bool value = false;          // draft_value: chain length by expected tokens per ms
    crucible::DraftCalibration greedy_cal = crucible::DraftCalibration::ForTarget(),
                               sampled_cal = crucible::DraftCalibration::ForTarget();
    std::vector<int> buckets;    // margin buckets of the current proposal's drafts (value chains only)
    size_t origin = 0;           // the prompt row at MTP position 0
    bool continued = false;      // the warm-up continued restored MTP history (CRUCIBLE_SPEC_STATS)
    int mtp_restarts = 0;        // FitMtp restarts; the MTP history then starts after row 0
    // CRUCIBLE_DRAFT_CHAIN lead: the engine epoch of the first MTP pass launched for the next round (0: none), and
    // the state it was launched from; GreedyDrafts takes its choice only when the state still matches.
    uint64_t lead = 0;
    int lead_mpos = 0;
    size_t lead_base = 0;
    std::vector<int> lead_ctoks;
    // The MTP cache holds the pairs of every row from row 0 on (batch_mtp_history.h).
    bool Full() const { return origin == 0 && !mtp_off && mtp_restarts == 0 && !mtp_needs_reset; }
    // Structured output: the request's grammar (shared with the session), null for a request without one.
    std::shared_ptr<crucible::Constraint> grammar;
    crucible::StateTenant tenant = crucible::kLocalTenant;
  };
  // A closed request's MTP state, until its tail is saved or the slot opens again.
  struct Closed {
    int mpos = 0;
    std::vector<int> ctoks;
    bool full = false;
  };
  // The MTP history of a slot whose request goes on with a longer prompt. The carry is the trunk stack of the last row.
  struct Kept { int mpos = 0; size_t origin = 0; int restarts = 0; };
  // Every pending pair but the newest enters the MTP cache. The newest stack becomes the carry: the next prompt row is
  // the token that follows it, so the warm-up of the new rows continues the history as one more prompt chunk.
  void Extend(uint64_t id, int slot, const crucible::ServeRequest& r, size_t live) {
    State& s = states_.at(id);
    const bool same_tenant = (s.tenant == r.tenant);
    std::optional<Kept> kept;
    if (!s.dflash && !s.mtp_off && !s.mtp_needs_reset) {
      s.lead = 0;
      if (!s.ctoks.empty()) Trim(s, 1);
      Copy(carry_[slot], stk_[slot], kWide);
      kept = Kept{s.mpos, s.origin, s.mtp_restarts};
    }
    held_.at(size_t(slot)).reset();
    Open(id, slot, r, live, kept, true, same_tenant);
  }
  // A fork runs no prompt row, so the trunk stack that First pairs with its first token comes from the donor. The MTP
  // cache starts empty, as after a restore of the whole prompt. Drafts only: the output does not depend on it.
  void Fork(State& s, const State& donor) {
    if (s.dflash || !donor.have_carry) return;
    Copy(carry_[s.slot], carry_[donor.slot], kWide);
    s.have_carry = true;
  }
  void Open(uint64_t id, int slot, const crucible::ServeRequest& r, size_t cached,
            const std::optional<Kept>& kept = std::nullopt, bool extending = false, bool same_tenant = false) {
    State state;
    state.slot = slot; state.spec = r.spec; state.draft_q = float(r.draft_q); state.ids = r.ids; state.stops = r.stop_ids;
    state.sampling = r.sampling;
    state.phases = r;
    state.phase = r.Initial();
    state.penalties = crucible::sampling::RequestPenalties(r.ids, r.sampling, r, kVocab);
    // The serve default (7, server/backend.py LOOKUP_DEPTH) copies up to span - 1 tokens in a solo step.
    state.copy = crucible::CopySpan(r.lookup, engine_.SpanRows());
    state.lookup = state.copy.Depth(); state.lookup_min = r.lookup_min;
    state.value = r.draft_value != 0;
    state.tally.detail = r.draft_detail != 0;
    state.grammar = r.grammar;
    state.tenant = r.tenant;
    if (r.lookup) {
      state.history = crucible::LookupIndex(r.lookup_min);
      if constexpr (requires { engine_.TokenClasses(); }) {
        state.history.AppendPrompt(r.ids, &engine_.TokenClasses());
      } else {
        state.history.Append(r.ids);
      }
    }
#ifdef QWEN4_MODEL_TARGET
    if (engine_.HasDFlash2()) {
      // Checkpoints contain only the verified target. A fresh draft suffix cannot read a prior tenant's KV.
      // On a same-tenant Extend where the draft window ends right at `cached`, keep the existing DFlash2 KV.
      if (!extending || !same_tenant || !engine_.DFlashExtend(slot, int(r.ids.size()), int(cached))) {
        engine_.DFlashStart(slot, int(r.ids.size()));
      }
      state.dflash = true;
      state.spec = crucible::SpanDraftDepth(r.spec, crucible::NeuralSpanRows(engine_.SpanRows()));
      state.mtp_off = true;
      state.value = false;
      // HTTP API defaults omitted draft_q to kDefaultDraftQ (0.30, MTP default); route default DFlash2
      // requests through the calibrated Logistic Dinkelbach verify-width selector (kDFlashDefaultDraftQ).
      if (std::fabs(r.draft_q - double(crucible::kDefaultDraftQ)) < 1e-6) {
        state.draft_q = crucible::kDFlashDefaultDraftQ;
      }
      state.mtp_start = r.ids.size();
      state.cached = cached;
      states_[id] = std::move(state);
      return;
    }
#endif
    state.mtp_start = DraftWarmupStart(r.ids.size(), r.mtp_prefix);
    const auto held = std::exchange(held_.at(size_t(slot)), std::nullopt);
    closed_.at(size_t(slot)).reset();
    if (kept) {
      state.mpos = kept->mpos;
      state.origin = kept->origin;
      state.mtp_restarts = kept->restarts;
      state.have_carry = state.continued = true;
      state.mtp_start = std::min(state.mtp_start, cached);  // the warm-up window must not leave a gap in the history
    } else if (!r.pd_ticket.empty() && cached == r.ids.size()) {
      // A complete PD prompt resumes without another Chunk. First must see the
      // transferred last-row carry, even for a one-row bounded window.
      if (!held || held->length != cached || held->origin < state.mtp_start || held->origin >= cached)
        throw std::logic_error("missing paired MTP state for PD resume");
      state.mpos = held->Mpos();
      state.origin = held->origin;
      state.have_carry = true;
      state.continued = true;
    } else if (crucible::MtpContinues(r, cached, held)) {
      // The restore wrote the MTP history of the whole prefix and its carry: the warm-up continues from there.
      state.mpos = held->Mpos();
      state.have_carry = true;
      state.continued = true;
    } else {
      // A restored target-only prefix starts a fresh MTP warm-up, as RunGen does after a restore.
      if (cached) engine_.ResetMtp();
      state.origin = std::max(cached, state.mtp_start);
    }
    state.cached = cached;
    states_[id] = std::move(state);
  }
  void Copy(float* dst, const float* src, size_t count) {
    HIP_OK(hipMemcpyAsync(dst, src, count * sizeof(float), hipMemcpyDeviceToDevice, 0));
  }
  // x4-tail: a joined launch warms once per grid chunk, from the launch start, so
  // the MTP calls, positions and carry rows are those of the launches without joins (each held one grid chunk of
  // warm-up rows at most).
  void Chunk(State& s, size_t start, int rows, bool bulk) {
    if (s.dflash) return;
    if (!bulk || rows <= engine_.PrefillRows()) return ChunkRows(s, start, rows, bulk, 0);
    for (const auto& [offset, count] : crucible::PrefillGridPieces(rows, engine_.PrefillRows()))
      ChunkRows(s, start + size_t(offset), count, bulk, offset);
  }
  // `offset`: the rows of the launch before `start` (the bulk stacks hold the whole launch).
  void ChunkRows(State& s, size_t start, int rows, bool bulk, int offset) {
    const int start_row = DraftWarmupRow(start, rows, s.mtp_start);
    if (start_row >= rows) return;
    float* stk = stk_[s.slot];
    float* carry = carry_[s.slot];
    const int warm_rows = rows - start_row;
    float* source = engine_.H() + size_t(start_row) * kWide;
    if (bulk) {
      // A bulk chunk's stacks stay in the engine's padded buffer, not in H().
      if (warm_rows > engine_.PrefillRows()) std::abort();  // PromptStacks() holds one grid chunk
      engine_.CopyPrefillStacks(engine_.PromptStacks(), offset + start_row, warm_rows);
      source = engine_.PromptStacks();
    }
    const int pairs = warm_rows - 1 + int(s.have_carry);
    if (pairs > 0) FitMtp(s, pairs, 1);
    // A long warm-up (a large or full MTP window) runs in one bulk pass (mtp_bulk.h); the 8-row loop is skipped.
    const bool warmed = bulk && pairs > 0 &&
        engine_.MtpWarm(s.have_carry ? carry : nullptr, source, s.ids.data() + start + start_row + (s.have_carry ? 0 : 1),
                        pairs, s.mpos);
    if (warmed) s.mpos += pairs;
    for (int p = 0; p < pairs && !warmed; p += kMaxRows) {
      const int count = std::min(kMaxRows, pairs - p);
      const int first = p == 0 && s.have_carry ? 1 : 0;
      if (first) Copy(stk, carry, kWide);
      const int source_row = p - int(s.have_carry) + first;
      if (count > first) Copy(stk + size_t(first) * kWide, source + size_t(source_row) * kWide, size_t(count - first) * kWide);
      std::vector<int> tokens;
      for (int j = 0; j < count; ++j) tokens.push_back(s.ids[start + start_row + p + j + (s.have_carry ? 0 : 1)]);
      if (!bulk) Copy(carry, source + size_t(warm_rows - 1) * kWide, kWide);
      // Prompt warm-up populates only the MTP KV cache; no caller reads draft logits here.
      engine_.Mtp(stk, tokens.data(), count, s.mpos, false);
      s.mpos += count;
    }
    if (bulk || pairs == 0) Copy(carry, source + size_t(warm_rows - 1) * kWide, kWide);
    s.have_carry = true;
  }
  // Multi-slot prefill batch variant: copies only this span's warm_rows (<= 1024 <= PrefillRows()) from PrefillH(R).
  // When skip_warm is true (high-concurrency AR mode), copies only the final carry row and defers MTP reset until drafting resumes.
  void ChunkFromPromptStacks(State& s, size_t start, int rows, int offset, bool skip_warm) {
    if (s.dflash) return;
    if (skip_warm) {
      engine_.CopyPrefillStacks(carry_[s.slot], offset + rows - 1, 1);
      s.have_carry = true;
      if (!s.mtp_needs_reset) {
        s.mtp_needs_reset = true;
        ++s.mtp_restarts;
      }
      return;
    }
    const int start_row = DraftWarmupRow(start, rows, s.mtp_start);
    if (start_row >= rows) return;
    float* stk = stk_[s.slot];
    float* carry = carry_[s.slot];
    const int warm_rows = rows - start_row;
    if (warm_rows > engine_.PrefillRows()) std::abort();
    engine_.CopyPrefillStacks(engine_.PromptStacks(), offset + start_row, warm_rows);
    float* const source = engine_.PromptStacks();
    const int pairs = warm_rows - 1 + int(s.have_carry);
    if (pairs > 0) FitMtp(s, pairs, 1);
    const bool warmed = pairs > 0 &&
        engine_.MtpWarm(s.have_carry ? carry : nullptr, source, s.ids.data() + start + start_row + (s.have_carry ? 0 : 1),
                        pairs, s.mpos);
    if (warmed) s.mpos += pairs;
    for (int p = 0; p < pairs && !warmed; p += kMaxRows) {
      const int count = std::min(kMaxRows, pairs - p);
      const int first = p == 0 && s.have_carry ? 1 : 0;
      if (first) Copy(stk, carry, kWide);
      const int source_row = p - int(s.have_carry) + first;
      if (count > first) Copy(stk + size_t(first) * kWide, source + size_t(source_row) * kWide, size_t(count - first) * kWide);
      std::vector<int> tokens;
      for (int j = 0; j < count; ++j) tokens.push_back(s.ids[start + start_row + p + j + (s.have_carry ? 0 : 1)]);
      engine_.Mtp(stk, tokens.data(), count, s.mpos, false);
      s.mpos += count;
    }
    Copy(carry, source + size_t(warm_rows - 1) * kWide, kWide);
    s.have_carry = true;
  }
  void First(State& s, int token) {
    Emit(s, std::span<const int>(&token, 1));
    if (s.dflash) return;
    // Pending trunk stacks pair with the exact tokens that follow them.
    Copy(stk_[s.slot], carry_[s.slot], kWide);
    s.ctoks.clear();
    s.replay = 0;
  }
  // Pending draft pairs: stk rows [0, ctoks.size()) hold trunk stacks; ctoks[i] is the token that followed row i.
  // The last pending token is always the request's last emitted token.
  // a slot's MTP cache may hold fewer positions than its context (MtpSlotRows). A step that would pass them
  // restarts the MTP at position 0 (bounds.h MtpRestart); the pending pairs stay and start the new history.
  // Chunk fits one launch of prefill rows after a restart, so a bounded slot must hold more than one launch, or
  // MtpWarm exits the server.
  static_assert(crucible::kMtpSlotOutputRows > crucible::kMaxPrefillLaunchRows);
  void FitMtp(State& s, int catchup, int requested) {
    if (!crucible::MtpRestart(s.mpos, catchup, requested, engine_.StreamMtpRows(s.slot))) return;
    engine_.SelectStream(s.slot);
    engine_.ResetMtp();
    s.mpos = 0;
    ++s.mtp_restarts;
  }
  void Pending(State& s, int last) {
    if (s.mtp_off) return;
    if (s.ctoks.empty()) s.ctoks = {last};
    if (s.ctoks.back() != last || s.ctoks.size() > size_t(pend_cap_))
      throw std::logic_error("speculative draft state does not match the emitted tokens");
  }
  // Feeds the oldest pending pairs to the MTP in passes of at most kMaxRows rows until at most `keep` pairs are
  // pending, and moves the rest to rows 0.. of the stacks. The MTP takes kMaxRows rows per call; after a verify span
  // past kMaxRows rows (CRUCIBLE_SPEC_SPAN) more pairs are pending. Draft state only: the output does not change.
  void Trim(State& s, size_t keep) {
    if (s.mtp_off) return;
    float* stk = stk_[s.slot];
    for (const int n : crucible::SpanTrimPasses(int(s.ctoks.size()), int(keep))) {
      FitMtp(s, n, 1);
      engine_.SelectStream(s.slot);
      engine_.Mtp(stk, s.ctoks.data(), n, s.mpos, false);
      s.mpos += n;
      ++s.flushes;
      // Row by row, so a copy never overlaps its source (n >= 1).
      for (size_t i = 0; i + size_t(n) < s.ctoks.size(); ++i) Copy(stk + i * kWide, stk + (i + size_t(n)) * kWide, kWide);
      s.ctoks.erase(s.ctoks.begin(), s.ctoks.begin() + n);
    }
  }
  static crucible::HeadScreenHint StateHeadScreenHint(const State& s) {
    if (s.grammar) return crucible::HeadScreenHint::kExact;
    return crucible::PhaseHeadScreenHint(s.sampling, s.phases, s.phase);
  }
  std::optional<int> Commit(State& s, int last) {
    Pending(s, last);
    if (s.replay == 0) return std::nullopt;
    const int token = engine_.Forward(&last, 1, s.replay, 1)[0];
    s.replay = 0;
    return token;
  }
  // Each packed row adds one pending pair. Nine pairs flush eight through the MTP, so the next solo step drafts
  // from a current MTP cache; the newest pair stays pending as the draft input.
  void EnsureMtpReady(State& s) {
    if (!s.mtp_needs_reset) return;
    engine_.SelectStream(s.slot);
    engine_.ResetMtp();
    s.mpos = 0;
    s.mtp_needs_reset = false;
  }
  void Packed(const std::vector<uint64_t>& ids, const std::vector<int>& rows, const std::vector<int>& tokens) {
    const bool skip_flush = ids.size() >= size_t(crucible::kArDecoders);
    for (size_t i = 0; i < ids.size(); ++i) {
      State& s = states_.at(ids[i]);
      if (s.mtp_off) { Emit(s, std::span<const int>(&tokens[i], 1)); continue; }
      Emit(s, std::span<const int>(&tokens[i], 1));
      if (skip_flush || s.mtp_needs_reset) {
        CopyRows(engine_, stk_[s.slot], 0, rows[i], 1);
        s.ctoks = {tokens[i]};
        if (!s.mtp_needs_reset) {
          s.mtp_needs_reset = true;
          ++s.mtp_restarts;
        }
      } else {
        CopyRows(engine_, stk_[s.slot], int(s.ctoks.size()), rows[i], 1);
        s.ctoks.push_back(tokens[i]);
      }
      ++s.packed_rows;
      s.resumed = true;
    }
    if (!skip_flush) {
      // Flushes overwrite the residual rows, so they run after every row of the pass is copied.
      for (const uint64_t id : ids) Flush(states_.at(id));
    }
  }
  // Tokens the request emitted, in order. A stop inside a verified span only ends the request, so the extra
  // history entries are never read.
  static void Emit(State& s, std::span<const int> tokens) {
    if (s.lookup) s.history.Append(tokens);
    for (const int token : tokens) {
      if (s.penalties.Active()) s.penalties.Add(token);
      s.phase = s.phases.Next(s.phase, token);
    }
  }
  // The copied continuation of the longest earlier match of the history suffix (draft_policy.h).
  std::vector<int> Lookup(const State& s, int depth) const {
    if (!s.lookup || depth < 2) return {};
    return s.history.StackedDraft(std::min(s.lookup, depth));
  }
  void Flush(State& s) {
    if (s.mtp_off || s.ctoks.size() <= size_t(kMaxRows)) return;
    if (s.mtp_needs_reset) {
      // Avoid flushing into stale MTP KV that EnsureMtpReady will discard before drafting resumes.
      Copy(stk_[s.slot], stk_[s.slot] + (s.ctoks.size() - 1) * kWide, kWide);
      s.ctoks = {s.ctoks.back()};
      return;
    }
    // More than kMaxRows + 1 pairs only after a verify span past kMaxRows rows (CRUCIBLE_SPEC_SPAN).
    if (s.ctoks.size() > size_t(kMaxRows) + 1) return Trim(s, s.ctoks.size() - kMaxRows);
    FitMtp(s, kMaxRows, 1);
    engine_.SelectStream(s.slot);
    float* stk = stk_[s.slot];
    engine_.Mtp(stk, s.ctoks.data(), kMaxRows, s.mpos, false);
    s.mpos += kMaxRows;
    ++s.flushes;
    Copy(stk, stk + size_t(kMaxRows) * kWide, kWide);
    s.ctoks = {s.ctoks.back()};
  }
  // A solo step is one proposal, one verify pass of its own rows, and one acceptance (G6a). Packed verification
  // (G6d) runs the same Propose and Accept around one shared pass, so both apply the same policy.
  std::vector<int> Solo(State& s, int last, size_t remaining, uint64_t next) {
    const auto input = Propose(s, last, remaining, next, s.spec > 0 ? std::max(s.spec, s.lookup) : 0);
    // Keep single-stream verify spans (R = 1..SpanRows()) on the fast Engine::Forward path (A2-F4).
    engine_.SelectStream(s.slot);
    bool overlap = false;
#ifdef QWEN4_MODEL_TARGET
    [&]<class E>(const E& e) {
      if constexpr (requires { e.CanOverlapMtp(s.mpos, int(input.size())); }) {
        // TargetShortlistPackets / CopyLogits read TargetLogits() -> overlap_->Logits(), so sampled solo steps
        // overlap MTP KV catch-up with the target LM head identically to greedy solo steps.
        overlap = input.size() > 1 && !s.grammar && !s.mtp_off &&
                  !s.mtp_needs_reset && s.proposal.consumed && e.CanOverlapMtp(s.mpos, int(input.size()));
      }
    }(engine_);
#endif
    crucible::ScopedHeadScreenHint hs_scope(engine_, StateHeadScreenHint(s));
    const auto greedy = engine_.Forward(input.data(), int(input.size()), s.replay, 1, "", overlap ? s.mpos : -1);
    const auto verified_phase = s.phase;
    auto output = Accept(s, 0, greedy, overlap);
    if (s.resumed && s.proposal.consumed) {
      ++s.resumed_steps;
      s.resumed_proposed += int(input.size()) - 1;
      s.resumed_accepted += int(output.size()) - 1;
      if (s.resumed_steps % 8 == 0) s.resumed = false;
    }
    s.lead = 0;
    if (engine_.DraftLead() && crucible::PhaseAllowsDraftLead(s.sampling, s.phases, verified_phase, s.phase)) Lead(s);
    return output;
  }
  // CRUCIBLE_DRAFT_CHAIN lead: launches the first MTP pass of the next greedy Propose now (the step's tokens go to
  // the server while it runs). The same checks as Propose: Pending holds (ctoks end with the last token), FitMtp,
  // the depth bound. The pass writes the MTP cache rows of the pending pairs, as the next Propose would; its choice
  // and its last stack (stk row kMaxRows) wait for GreedyDrafts. A step that never comes leaves only those rows.
  void Lead(State& s) {
    if (s.mtp_off || s.mtp_needs_reset || s.spec <= 0 || !s.proposal.consumed ||
        s.ctoks.empty() || s.ctoks.size() > size_t(kMaxRows))
      return;
    const int rc = int(s.ctoks.size());
    FitMtp(s, rc, std::max(s.spec, s.lookup));
    const int bound = BoundedDraftDepth(std::max(s.spec, s.lookup), engine_.Context(), int(engine_.Length()), s.mpos,
                                        rc, engine_.StreamMtpRows(s.slot));
    if (bound <= 0) return;
    engine_.SelectStream(s.slot);
    float* stk = stk_[s.slot];
    engine_.Mtp(stk, s.ctoks.data(), rc, s.mpos, true, false, stk + size_t(kMaxRows) * kWide);
    s.lead = engine_.LeadEpoch();
    s.lead_mpos = s.mpos;
    s.lead_base = engine_.Length();
    s.lead_ctoks = s.ctoks;
  }
  // Draft head pass counters: the host time of one head call, where the call already returns host values
  // (the choice and the margin), so these reads add no wait. Counters only.
  static double HeadMs(std::chrono::steady_clock::time_point since) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - since).count();
  }
  template <class F>
  decltype(auto) Timed(State& s, F&& call) {
    struct Pass {
      crucible::DraftTally& tally; std::chrono::steady_clock::time_point since = std::chrono::steady_clock::now();
      ~Pass() { tally.Pass(HeadMs(since)); }
    } pass{s.tally};
    return call();
  }
  // One pass for several requests: each takes an equal share of its time, so the shares add up to the pass time.
  template <class Members, class F>
  decltype(auto) TimedShared(Members& members, size_t begin, size_t end, F&& call) {
    struct Pass {
      Members& members; size_t begin, end; std::chrono::steady_clock::time_point since = std::chrono::steady_clock::now();
      ~Pass() {
        const double share = HeadMs(since) / double(std::max<size_t>(end - begin, 1));
        for (size_t i = begin; i < end; ++i) Tally(members[i]).Pass(share);
      }
      static crucible::DraftTally& Tally(typename Members::value_type& m) {
        if constexpr (std::is_pointer_v<typename Members::value_type>) return m->s->tally; else return m.s->tally;
      }
    } pass{members, begin, end};
    return call();
  }
  template <class Members, class F>
  decltype(auto) TimedShared(Members& members, F&& call) { return TimedShared(members, 0, members.size(), call); }
#ifdef QWEN4_MODEL_TARGET
  // A two-row prefix suffices when the target has room for just one proposal.
  void PackDFlash(const std::vector<uint64_t>& ids, const std::vector<int>& last,
                  const std::vector<size_t>& remaining, const std::vector<int>& cap) {
    std::array<size_t, kMaxStreams> index{};
    std::array<int, kMaxStreams> budgets{};
    size_t count = 0;
    for (size_t i = 0; i < ids.size(); ++i) {
      State& s = states_.at(ids[i]);
      if (!s.dflash || !s.spec || remaining[i] < 2 || cap[i] < 1 || cap[i] >= qwen4::kDFlashHalf) continue;
      if (s.lookup && Lookup(s, std::min(cap[i], crucible::DraftRoom(remaining[i]))).size() > 1) continue;
      index[count] = i;
      budgets[count++] = cap[i];
    }
    auto run = [&]<int N>(size_t start) {
      std::array<int, N> slots, tokens;
      for (int j = 0; j < N; ++j) {
        const size_t i = index[start + j];
        slots[j] = states_.at(ids[i]).slot;
        tokens[j] = last[i];
      }
      const auto begin = std::chrono::steady_clock::now();
      const auto blocks = engine_.DFlashPacked<N>(slots, tokens);
      const double share = HeadMs(begin) / N;
      for (int j = 0; j < N; ++j) {
        State& s = states_.at(ids[index[start + j]]);
        s.tally.Pass(share);
        s.paired = blocks[j];
      }
    };
    for (size_t i = 0; i + 1 < count;) {
      const int n = qwen4::DFlashGroupSize(std::span(budgets).subspan(i, count - i));
      if (n == 4) run.template operator()<4>(i);
      else run.template operator()<2>(i);
      i += n;
    }
  }
  void ProposeDFlash(State& s, Proposal& p, int last, size_t remaining, int cap) {
    const auto paired = std::exchange(s.paired, std::nullopt);
    const int room = std::min({cap, crucible::DraftRoom(remaining), engine_.Context() - int(p.base) - 1});
    if (room <= 0) return;
    auto drafts = Lookup(s, std::min(s.lookup, room));
    p.lookup = drafts.size() > 1;
    if (!p.lookup) {
      if (!s.spec) return;
      const bool solo = !paired && cap > qwen4::kDFlashProposals;
      const int block_sz = paired ? qwen4::kDFlashBlock
                                  : s.dflash_burst.BlockSize(std::min(room + 1, crucible::NeuralSpanRows(engine_.SpanRows())), solo);
      s.dflash_block = block_sz;
      const auto block = paired ? *paired : Timed(s, [&] {
        return engine_.DFlashDraft(last, int(p.base), false, {}, block_sz);
      });
      const int max_props = std::min(int(block.tokens.size()), block_sz - 1);
      const int n = crucible::DFlashAdaptiveProposalCount(block.tokens.data(), block.margins.data(),
                                                         max_props, s.draft_q);
      drafts.assign(block.tokens.begin(), block.tokens.begin() + std::min({n, s.spec, room}));
    }
    crucible::TrimDrafts(drafts, s.stops, room);
    s.phases.LimitDrafts(drafts, s.phase, kTopK, s.buckets);
    if (s.grammar) CutConstrained(s, drafts);
    p.input.insert(p.input.end(), drafts.begin(), drafts.end());
  }
#endif
  // Drafts up to `cap` tokens (bounded as serial generation bounds them) and returns the verify rows: the
  // last emitted token, then the drafts. Mirrors one greedy RunGen iteration (lookup, overlap, and head_auto
  // off) or SampledGeneration::Serial and Step (without lookup or snapshots).
  std::vector<int> Propose(State& s, int last, size_t remaining, uint64_t next, int cap) {
    Pending(s, last);
    if (cap > 0) EnsureMtpReady(s);
    if (!s.mtp_needs_reset) Trim(s, kMaxRows);
    s.buckets.clear();
    Proposal p;
    p.input = {last};
    p.base = engine_.Length();
    p.next = next;
    s.ar_skip_flush = false;
#ifdef QWEN4_MODEL_TARGET
    if (s.dflash) ProposeDFlash(s, p, last, remaining, cap);
#endif
    if (!s.mtp_off) {
      // A penalized greedy request drafts as a sampled one: its target token comes from the host's row.
      const bool sampled = s.ActiveSampling().HostDraw();
      FitMtp(s, int(s.ctoks.size()), std::max(s.spec, s.lookup));
      const int bound = BoundedDraftDepth(std::max(s.spec, s.lookup), engine_.Context(), int(p.base), s.mpos,
                                          int(s.ctoks.size()), engine_.StreamMtpRows(s.slot));
      const int limit = sampled ? std::min(bound, int(remaining) - 1) : bound;
      // Greedy drafts stop at the token limit too: the step commits at most drafts + 1 tokens.
      const int room = crucible::DraftRoom(remaining);
      // One token left (a pause or the end) needs no draft, but a held request can go on after it.
      if (bound <= 0) s.mtp_off = true;
      else if (cap > 0 && limit > 0) {
        const int depth = std::min({s.spec, limit, cap, room});
        const int copy_depth = std::min({std::max(s.spec, s.lookup), limit, cap, room});
        if (s.lookup && (s.history.Empty() || s.history.Back() != last))
          throw std::logic_error("lookup history does not match the emitted tokens");
        auto drafts = s.history.StackedDraft(std::min(s.lookup, copy_depth));
        if (!drafts.empty()) {
          // A lead already in flight uses the same stream. The KV-only write supersedes it.
          s.lead = 0;
          const int rows = int(s.ctoks.size());
          engine_.Mtp(stk_[s.slot], s.ctoks.data(), rows, s.mpos, false);
          s.mpos += rows;
          p.lookup = true;
          crucible::TrimDrafts(drafts, s.stops, copy_depth);
        } else {
          drafts = sampled ? SampledDrafts(s, depth, copy_depth, next, p.lookup)
                           : GreedyDrafts(s, depth, copy_depth, p.lookup);
        }
        s.phases.LimitDrafts(drafts, s.phase, kTopK, s.buckets);
        if (s.grammar) CutConstrained(s, drafts);
        p.input.insert(p.input.end(), drafts.begin(), drafts.end());
        p.consumed = true;
      }
    }
    ++s.steps;
    if (p.lookup) { ++s.lookup_steps; s.lookup_proposed += int(p.input.size()) - 1; }
    s.proposal = p;
    return p.input;
  }
  // Group catch-up rows, then group each chain level. At wide concurrency (C >= kWideDecoders), sampled
  // requests join grouped MTP passes too: Flash-Next draws exact keyed drafts from one GPU shortlist pass,
  // while Qwen4 uses the device's greedy guesses. Only the target's keyed law and penalties emit tokens.
  std::vector<crucible::VerifySpan> ProposeAll(const std::vector<uint64_t>& ids, const std::vector<int>& last,
                                               const std::vector<size_t>& remaining,
                                               const std::vector<uint64_t>& position, const std::vector<int>& cap) {
    struct Chain {
      State* s; size_t index; int rc = 0, depth = 0, copy_depth = 0;
      std::vector<int> drafts; float margin = 0, q = 1; crucible::DraftValue value;
      bool open = true;
      sampling::Phase draft_phase{};
    };
    std::vector<crucible::VerifySpan> out(ids.size());
    // High-concurrency pure AR pass (C >= kArDecoders with zero draft budget): skip MTP catch-up and Flush().
    const bool pure_ar_skip = ids.size() >= size_t(crucible::kArDecoders) &&
        std::all_of(cap.begin(), cap.end(), [](int c) { return c <= 0; });
    if (pure_ar_skip) {
      for (size_t i = 0; i < ids.size(); ++i) {
        State& s = states_.at(ids[i]);
        engine_.SelectStream(s.slot);
        Pending(s, last[i]);
        s.buckets.clear();
        Proposal p;
        p.input = {last[i]};
        p.base = engine_.Length();
        p.next = position[i];
        p.consumed = false;
        s.proposal = p;
        s.ar_skip_flush = true;
        ++s.steps;
        out[i] = {s.slot, p.input, s.replay, 1};
      }
      return out;
    }
#ifdef QWEN4_MODEL_TARGET
    if (engine_.HasDFlash2()) PackDFlash(ids, last, remaining, cap);
#endif
    const bool group_draws = ids.size() >= size_t(crucible::kWideDecoders);
    std::vector<Chain> chains;
    for (size_t i = 0; i < ids.size(); ++i) {
      State& s = states_.at(ids[i]);
      engine_.SelectStream(s.slot);
      if ((!group_draws && s.ActiveSampling().HostDraw()) || s.mtp_off || cap[i] <= 0 || remaining[i] <= 1) {
        out[i] = {s.slot, Propose(s, last[i], remaining[i], position[i], cap[i]), s.replay, 1};
        continue;
      }
      Pending(s, last[i]);
      EnsureMtpReady(s);
      Trim(s, kMaxRows);
      s.ar_skip_flush = false;
      s.buckets.clear();
      Proposal p;
      p.input = {last[i]};
      p.base = engine_.Length();
      p.next = position[i];
      p.packed_draw = group_draws;
      s.proposal = p;
      FitMtp(s, int(s.ctoks.size()), std::max(s.spec, s.lookup));
      const int limit = BoundedDraftDepth(std::max(s.spec, s.lookup), engine_.Context(), int(p.base), s.mpos,
                                          int(s.ctoks.size()), engine_.StreamMtpRows(s.slot));
      if (limit <= 0) {
        s.mtp_off = true;
        ++s.steps;
        out[i] = {s.slot, p.input, s.replay, 1};
        continue;
      }
      if (s.lookup && (s.history.Empty() || s.history.Back() != last[i]))
        throw std::logic_error("lookup history does not match the emitted tokens");
      Chain c{&s, i};
      c.rc = int(s.ctoks.size());
      c.draft_phase = s.phase;
      const int room = crucible::DraftRoom(remaining[i]);
      c.depth = std::min({s.spec, limit, cap[i], room});
      c.copy_depth = std::min({std::max(s.spec, s.lookup), limit, cap[i], room});
      chains.push_back(std::move(c));
    }
    // Flash-Next grouped sampled drafts: collect per-row certified top-k packets in one GPU launch right
    // after MtpSpans and draw each stream's keyed draft with its provisional penalty history.
    // On Qwen4 C=16 (depth ~ 1), greedy guesses already reach ~74% acceptance and shortlist overhead costs net tok/s.
    const auto sample_grouped_drafts = [&](std::vector<DraftChoice>& choices, auto chain_at) {
#ifndef QWEN4_MODEL_TARGET
      sampling::ShortlistRowSpecs specs{};
      if constexpr (requires { engine_.MtpSpanShortlistPackets(0, specs); }) {
        bool any = false;
        for (size_t j = 0; j < choices.size(); ++j) {
          const Chain& c = chain_at(j);
          const State& s = *c.s;
          const auto& active = s.phases.Active(s.sampling, c.draft_phase);
          if (!active.HostDraw() || !sampling::CanPenaltyShortlist(active)) continue;
          specs.k[j] = uint8_t(active.top_k);
          specs.margin[j] = sampling::PenaltyShortlistMargin(active, s.penalties, c.drafts);
          any = true;
        }
        if (!any) return;
        const auto packets = engine_.MtpSpanShortlistPackets(int(choices.size()), specs);
        if (packets.size() != choices.size()) return;
        for (size_t j = 0; j < choices.size(); ++j) {
          if (!specs.k[j]) continue;
          Chain& c = chain_at(j);
          State& s = *c.s;
          const auto& active = s.phases.Active(s.sampling, c.draft_phase);
          sampling::ProvisionalTokens prov(s.penalties);
          for (int tok : c.drafts) prov.Add(tok);
          if (auto dist = sampling::VerifyShortlistPacket(packets[j], active, s.penalties))
            choices[j].token = dist->KeyedSample(active.seed, s.proposal.next + uint64_t(c.drafts.size()));
        }
      }
#else
      (void)choices;
      (void)chain_at;
#endif
    };
    // Catch-up rows, packed into passes up to MtpMaxRows (all 12-16 streams in one pass when supported).
    const int mtp_row_cap = [&]() {
      if constexpr (requires { engine_.MtpMaxRows(); }) return std::max(kMaxRows, engine_.MtpMaxRows());
      else return kMaxRows;
    }();
    for (size_t begin = 0; begin < chains.size();) {
      std::vector<Engine::MtpSpan> spans;
      size_t end = begin;
      int rows = 0;
      for (; end < chains.size() && spans.size() < size_t(kMaxStreams) && rows + chains[end].rc <= mtp_row_cap; ++end) {
        State& s = *chains[end].s;
        rows += chains[end].rc;
        spans.push_back({s.slot, stk_[s.slot], s.ctoks, s.mpos, true});
      }
      auto choices = TimedShared(chains, begin, end, [&] { return engine_.MtpSpans(spans); });
      sample_grouped_drafts(choices, [&](size_t j) -> Chain& { return chains[begin + j]; });
      for (size_t k = begin; k < end; ++k) {
        Chain& c = chains[k];
        c.drafts = {choices[k - begin].token};
        c.margin = choices[k - begin].margin;
        c.draft_phase = c.s->phases.Next(c.draft_phase, c.drafts.back());
        c.s->mpos += c.rc;
        // All spans score, so MtpSpans leaves one stack per chain in span order.
        if (c.depth > 1) CopyRows(engine_, stk_[c.s->slot], kMaxRows, int(k - begin), 1);
      }
      begin = end;
    }
    // First draft: lookup, then the chain policy decides whether the chain continues.
    // At high concurrency (C >= kArDecoders), a 2nd draft chain adds ~16% step time (R=24 -> R=32 verify + extra MTP
    // pass); only open it when expected marginal yield exceeds that cost (code ~0.32 passes -> R=32, prose ~0.19 stays R=24).
    const bool wide_batch = chains.size() >= size_t(crucible::kArDecoders);
    constexpr float kWideChainMinYield = 0.22f;
    for (Chain& c : chains) {
      State& s = *c.s;
      auto copied = s.history.Continue(std::min(s.lookup, c.copy_depth), c.drafts.front());
      Proposal& p = s.proposal;
      if (copied.size() > 1 && copied.front() == c.drafts.front()) {
        p.lookup = true;
        c.drafts = copied;
        crucible::TrimDrafts(c.drafts, s.stops, c.copy_depth);
        c.open = false;
      } else if (s.value) {
        const int bucket = crucible::DraftMarginBucket(c.margin);
        const auto& cal = s.ActiveSampling().HostDraw() ? s.sampled_cal : s.greedy_cal;
        const float pk = cal.P(bucket, 0);
        if (!c.value.Keep(costs_, pk)) { c.drafts.clear(); c.open = false; }
        else {
          c.value.Add(pk);
          s.buckets.push_back(bucket);
          const float mean = cal.NextMean(1);
          const bool wide_ok = !wide_batch || (c.value.q * mean >= kWideChainMinYield * c.value.e);
          c.open = c.depth > 1 && wide_ok && c.value.Try(costs_, mean);
        }
      } else {
#ifndef QWEN4_MODEL_TARGET
        const bool sampled_chain = s.ActiveSampling().HostDraw();
        c.q = sampled_chain ? SampledDepthConfidence(c.margin) : DraftAcceptProb(c.margin);
        const float next_q = c.q * (sampled_chain ? 0.75f : engine_.DraftPrior());
#else
        c.q = DraftAcceptProb(c.margin);
        const float next_q = c.q * engine_.DraftPrior();
#endif
        const bool wide_ok = !wide_batch || next_q >= 0.50f;
        c.open = c.depth > 1 && wide_ok && next_q >= s.draft_q;
      }
      // No chain call follows a stop ID.
      if (!p.lookup && !c.drafts.empty() && crucible::IsStopToken(s.stops, c.drafts.front())) c.open = false;
    }
    // Chain levels: pack up to min(mtp_row_cap, kMaxStreams) active streams into a single MtpSpans launch.
    const size_t level_cap = size_t(std::min(mtp_row_cap, kMaxStreams));
    for (int k = 1;; ++k) {
      std::vector<Chain*> level;
      std::vector<Engine::MtpSpan> spans;
      for (Chain& c : chains)
        if (c.open) {
          level.push_back(&c);
          spans.push_back({c.s->slot, stk_[c.s->slot] + size_t(kMaxRows) * kWide, {c.drafts.back()},
                           c.s->mpos + k - 1, true});
        }
      if (level.empty()) break;
      for (size_t base = 0; base < level.size(); base += level_cap) {
        const size_t end = std::min(level.size(), base + level_cap);
        std::vector<Chain*> chunk_level(level.begin() + ptrdiff_t(base), level.begin() + ptrdiff_t(end));
        std::vector<Engine::MtpSpan> chunk_spans(spans.begin() + ptrdiff_t(base), spans.begin() + ptrdiff_t(end));
        auto choices = TimedShared(chunk_level, [&] { return engine_.MtpSpans(chunk_spans); });
        sample_grouped_drafts(choices, [&](size_t j) -> Chain& { return *chunk_level[j]; });
        for (size_t j = 0; j < chunk_level.size(); ++j) {
          Chain& c = *chunk_level[j];
          State& s = *c.s;
          const int next = choices[j].token;
          const float margin = choices[j].margin;
          bool keep;
          if (s.value) {
            const int bucket = crucible::DraftMarginBucket(margin);
            const auto& cal = s.ActiveSampling().HostDraw() ? s.sampled_cal : s.greedy_cal;
            const float pk = cal.P(bucket, k);
            keep = c.value.Keep(costs_, pk);
            if (keep) {
              c.value.Add(pk);
              s.buckets.push_back(bucket);
            }
            const float mean = cal.NextMean(k + 1);
            const bool wide_ok = !wide_batch || (c.value.q * mean >= kWideChainMinYield * c.value.e);
            c.open = keep && k + 1 < c.depth && wide_ok && c.value.Try(costs_, mean);
          } else {
#ifndef QWEN4_MODEL_TARGET
            const bool sampled_chain = s.ActiveSampling().HostDraw();
            c.q *= sampled_chain ? SampledDepthConfidence(margin) : DraftAcceptProb(margin);
            keep = c.q >= s.draft_q;
            const float next_q = c.q * (sampled_chain ? 0.75f : engine_.DraftPrior());
#else
            c.q *= DraftAcceptProb(margin);
            keep = c.q >= s.draft_q;
            const float next_q = c.q * engine_.DraftPrior();
#endif
            const bool wide_ok = !wide_batch || next_q >= 0.50f;
            c.open = keep && k + 1 < c.depth && wide_ok && next_q >= s.draft_q;
          }
          if (keep) {
            c.drafts.push_back(next);
            c.draft_phase = s.phases.Next(c.draft_phase, next);
          } else c.open = false;
          if (keep && crucible::IsStopToken(s.stops, next)) c.open = false;
          if (c.open) CopyRows(engine_, stk_[s.slot], kMaxRows, int(j), 1);
        }
      }
    }
    for (Chain& c : chains) {
      State& s = *c.s;
      Proposal& p = s.proposal;
      s.phases.LimitDrafts(c.drafts, s.phase, kTopK, s.buckets);
      if (s.grammar) CutConstrained(s, c.drafts);
      p.input.insert(p.input.end(), c.drafts.begin(), c.drafts.end());
      p.consumed = true;
      ++s.steps;
      if (p.lookup) { ++s.lookup_steps; s.lookup_proposed += int(p.input.size()) - 1; }
      out[c.index] = {s.slot, p.input, s.replay, 1};
    }
    return out;
  }
  // As RunGen with --lookup: a copied chain replaces the MTP chain when the MTP's first draft agrees with it.
  std::vector<int> GreedyDrafts(State& s, int depth, int copy_depth, bool& lookup) {
    float* stk = stk_[s.slot];
    const int rc = int(s.ctoks.size());
    // CRUCIBLE_DRAFT_CHAIN lead: the pass already ran for this exact state; take its choice (and its kept stack).
    const uint64_t epoch = std::exchange(s.lead, 0);
    const bool led = epoch != 0 && epoch == engine_.LeadEpoch() && s.lead_mpos == s.mpos &&
                     s.lead_base == engine_.Length() && s.lead_ctoks == s.ctoks;
    std::vector<int> drafts{led ? Timed(s, [&] { return engine_.MtpLeadWait(epoch).token; })
                                : Timed(s, [&] { return engine_.Mtp(stk, s.ctoks.data(), rc, s.mpos, true, false); })[rc - 1]};
    s.mpos += rc;
    auto copied = s.history.Continue(std::min(s.lookup, copy_depth), drafts.front());
    if (copied.size() > 1) {
      lookup = true;
      crucible::TrimDrafts(copied, s.stops, copy_depth);
      return copied;
    }
    if (depth <= 0) return {};
    const auto chain = [&](int k, const int* previous) {
      const bool kept = led && k == 1;  // the lead copied its last stack to stk row kMaxRows; H() is scratch since
      if (!kept) CopyRows(engine_, stk, kMaxRows, k == 1 ? rc - 1 : 0, 1);
      return Timed(s, [&] { return engine_.Mtp(stk + size_t(kMaxRows) * kWide, previous, 1, s.mpos + k - 1, true, false); })[0];
    };
    if (s.value)
      return ValueChain(s, s.greedy_cal, drafts.front(), engine_.DraftMargin(), depth, [&](int k, int previous) {
        const int next = chain(k, &previous);
        return std::pair<int, float>{next, engine_.DraftMargin()};
      });
    float q = DraftAcceptProb(engine_.DraftMargin());
    for (int k = 1; k < depth; ++k) {
      if (q * engine_.DraftPrior() < s.draft_q || crucible::IsStopToken(s.stops, drafts.back())) break;
      const int next = chain(k, &drafts.back());
      q *= DraftAcceptProb(engine_.DraftMargin());
      if (q < s.draft_q) break;
      drafts.push_back(next);
    }
    return drafts;
  }
  // A copied chain replaces the MTP chain when the MTP's keyed first draw agrees with it, as for greedy. Keyed
  // acceptance emits the target's own draws, so the choice of drafts changes speed only (an unchecked copy was
  // 9% slower on sampled code).
  std::vector<int> SampledDrafts(State& s, int depth, int copy_depth, uint64_t next, bool& lookup) {
    float* stk = stk_[s.slot];
    const int rows = int(s.ctoks.size());
    const auto mtp_async_score = [&](const float* sptr, const int* toks, int count, int pos) {
      if constexpr (requires { engine_.Mtp(sptr, toks, count, pos, true, false, nullptr, false); }) {
        engine_.Mtp(sptr, toks, count, pos, true, false, nullptr, false);
      } else {
        engine_.Mtp(sptr, toks, count, pos, true);
      }
    };
    // A penalized draft sees the emitted tokens and the drafts before it, as its verify row does (chain.Add).
    crucible::sampling::ProvisionalTokens chain(s.penalties);
    auto draft_phase = s.phase;
    const auto draw = [&](int count, uint64_t position) {
      const auto& active = s.phases.Active(s.sampling, draft_phase);
      const auto pick = crucible::SampledDraftPick(engine_, count, active, s.penalties, position);
      draft_phase = s.phases.Next(draft_phase, pick.first);
      return pick;
    };
    const auto [first, margin] = Timed(s, [&] {
      mtp_async_score(stk, s.ctoks.data(), rows, s.mpos);
      return draw(rows, next);
    });
    s.mpos += rows;
    std::vector<int> drafts{first};
    auto copied = s.history.Continue(std::min(s.lookup, copy_depth), first);
    if (copied.size() > 1) {
      lookup = true;
      crucible::TrimDrafts(copied, s.stops, copy_depth);
      return copied;
    }
    if (s.value)
      return ValueChain(s, s.sampled_cal, first, margin, depth, [&](int k, int previous) {
        CopyRows(engine_, stk, kMaxRows, k == 1 ? rows - 1 : 0, 1);
        chain.Add(previous);
        return Timed(s, [&] {
          mtp_async_score(stk + size_t(kMaxRows) * kWide, &previous, 1, s.mpos + k - 1);
          return draw(1, next + uint64_t(k));
        });
      });
    float confidence = SampledDepthConfidence(margin);
    for (int k = 1; k < depth; ++k) {
      if (confidence * 0.75f < s.draft_q || crucible::IsStopToken(s.stops, drafts.back())) break;
      CopyRows(engine_, stk, kMaxRows, k == 1 ? rows - 1 : 0, 1);
      chain.Add(drafts.back());
      const auto [token, next_margin] = Timed(s, [&] {
        mtp_async_score(stk + size_t(kMaxRows) * kWide, &drafts.back(), 1, s.mpos + k - 1);
        return draw(1, next + drafts.size());
      });
      confidence *= SampledDepthConfidence(next_margin);
      if (confidence < s.draft_q) break;
      drafts.push_back(token);
    }
    return drafts;
  }
  // Value-aware chain (draft_value.h): keep each computed draft while it pays for its verify row, and compute the
  // next one while its expected acceptance (the request's recent mean) pays for the MTP call and the row.
  // `next(k, previous)` computes draft k from draft k - 1 and returns it with its MTP margin.
  template <class Next>
  std::vector<int> ValueChain(State& s, const crucible::DraftCalibration& cal, int first, float margin, int depth,
                              Next next) {
    crucible::DraftValue value;
    std::vector<int> drafts;
    int token = first;
    for (int k = 0;;) {
      const int bucket = crucible::DraftMarginBucket(margin);
      const float p = cal.P(bucket, k);
      if (!value.Keep(costs_, p)) break;
      value.Add(p);
      drafts.push_back(token);
      s.buckets.push_back(bucket);
      if (++k >= depth || crucible::IsStopToken(s.stops, token) || !value.Try(costs_, cal.NextMean(k))) break;
      std::tie(token, margin) = next(k, drafts.back());
    }
    return drafts;
  }
  // Structured output: a draft that the grammar refuses never equals a masked target, so the chain stops before it
  // (the pass has fewer rows; no output changes). A value chain's margin buckets follow its drafts.
  static void CutConstrained(State& s, std::vector<int>& drafts) {
    crucible::CutDrafts(*s.grammar, drafts);
    if (s.buckets.size() > drafts.size()) s.buckets.resize(drafts.size());
  }
#ifndef QWEN4_MODEL_TARGET
  // Only independent rows have one immutable sampling law for the entire span.
  // A rejected draft ends the span, so never copy a fallback row after it.
  std::vector<int> ShortlistVerify(const Proposal& p, int first, std::span<const int> greedy,
                                   const sampling::Options& o) {
    if (first < 0 || p.input.empty() || size_t(first) + p.input.size() > kPackedRows)
      throw std::runtime_error("invalid sampling logit rows");
    if (!shortlists_) shortlists_.reset(Scratch<sampling::Shortlist>(kPackedRows));
    const auto rows = sampling::CollectShortlists(engine_.logits() + size_t(first) * kVocab, kVocab,
                                                 greedy.first(p.input.size()), o, p.next, shortlists_.get());
    engine_.CheckLogitRead();
    return sampling::MatchAccept(std::span<const int>(p.input).subspan(1), nullptr, [&](size_t r) {
      if (auto token = sampling::ShortlistDraw(rows[r], o, p.next + r)) return *token;
      return sampling::KeyedDraw(engine_.CopyLogits(1, first + int(r)), o, p.next + r, {});
    });
  }
  struct FreeShortlists {
    void operator()(sampling::Shortlist* p) const noexcept { HIP_OK_CLEANUP(hipFree(p)); }
  };
  std::unique_ptr<sampling::Shortlist, FreeShortlists> shortlists_;
#endif

  // Verifies the proposal against its rows [first, first + rows) of the last pass. Greedy accepts the matching
  // prefix; sampled accepts a draft only when it equals the target's own keyed draw. The emitted tokens are
  // always the target's. A proposal without drafts appends its row as a pending pair (call Flush after the pass).
  std::vector<int> Accept(State& s, int first, std::span<const int> greedy, bool mtp_overlapped = false,
                          [[maybe_unused]] bool packed = false, sampling::ShortlistPackets packets = {}) {
    const Proposal& p = s.proposal;
    const int depth = int(p.input.size()) - 1;
    if (greedy.size() < p.input.size()) throw std::runtime_error("verify pass returned too few rows");
    std::vector<float> logits;
    const auto& o = s.ActiveSampling();
    const bool sampled = o.HostDraw();
    const bool independent = !s.grammar && !s.phases.HasSampling() && !o.Penalized() && o.temperature > 0;
    const size_t vocab = size_t(engine_.Vocabulary());
    const auto copy_row = [&](int row) { return engine_.CopyLogits(1, first + row); };
    std::vector<int> verified;
    bool row_eligible = false;
    s.phases.Reachable(s.sampling, s.phase, [&](const auto& opts) { row_eligible |= sampling::CanPenaltyShortlist(opts); });
    bool use_packets = !s.grammar && !packets.empty() && row_eligible;
    if (!use_packets && !s.grammar && depth + 1 <= sampling::kShortlistMaxRows) {
      if constexpr (requires { engine_.TargetShortlistPackets(depth + 1, first, sampling::ShortlistRowSpecs{}); }) {
        sampling::ShortlistRowSpecs specs{};
        sampling::FillShortlistRowSpec(specs, 0, o, std::nullopt, false, &s.penalties);
        bool any = specs.k[0] > 0;
        for (int r = 1; r <= depth; ++r) {
          const auto extra = std::span<const int>(p.input).subspan(1, size_t(r));
          sampling::FillPhaseShortlist(specs, r, s.sampling, s.phases, s.phase, &s.penalties, extra);
          any |= specs.k[r] > 0;
        }
        if (any) {
          packets = engine_.TargetShortlistPackets(depth + 1, first, specs);
          use_packets = !packets.empty();
        }
      }
    }
    if (!use_packets && independent && sampling::UseShortlist(o)) {
      auto compact = sampling::TargetCandidates(engine_, o, depth + 1, first);
      if (!compact.empty()) {
        verified = sampling::MatchAccept(std::span<const int>(p.input).subspan(1), nullptr, [&](size_t row) {
          return sampling::FromShortlist(std::move(compact[row]), o).KeyedSample(o.seed, p.next + row);
        });
      }
    }
#ifndef QWEN4_MODEL_TARGET
    else if (!use_packets && independent && o.top_k == 0 && !mtp_overlapped && vocab == kVocab && !NumericsExact()) {
      verified = ShortlistVerify(p, first, greedy, o);
    }
#endif
    // A rejected draft invalidates the rest of its span. Copy only rows that can change the winner.
    const bool lazy_penalties = p.packed_draw && !s.grammar && o.temperature == 0;
    if (sampled && !lazy_penalties && !use_packets && verified.empty()) logits = engine_.CopyLogits(depth + 1, first);
    if (s.grammar) {
      // Structured output: the masked targets (constraint.h), committed to the grammar.
      verified = crucible::AcceptRows(s.grammar.get(), p.input, greedy, s.sampling, p.next, logits, vocab,
                                      copy_row, &s.penalties, s.phases, s.phase);
    } else if (verified.empty()) {
      // The penalties of row r see the drafts before r (MatchAcceptPhased), as a run without drafts would see them.
      verified = crucible::sampling::MatchAcceptPhased(
          std::span<const int>(p.input).subspan(1), greedy, s.sampling, s.phases,
          s.phase, p.next, logits, vocab, copy_row, &s.penalties, lazy_penalties, packets);
    }
    const int accepted = int(verified.size()) - 1;
    engine_.SelectStream(s.slot);
    if (depth > 0) engine_.Truncate(p.base + accepted + 1);
#ifdef QWEN4_MODEL_TARGET
    // Forward already commits a solo one-row step. Packed taps start at this span's first row.
    if (s.dflash && packed) draft_commits_.push_back({s.slot, int(p.base), first, accepted + 1});
    else if (s.dflash && depth > 0) engine_.DFlashCommit(int(p.base), accepted + 1, first);
#endif
    s.replay = accepted;
    s.proposed += depth;
    s.accepted += accepted;
    s.tally.Round(std::span<const int>(p.input).subspan(1), accepted, verified.back(), p.lookup);
    if (p.lookup) {
      s.lookup_accepted += accepted;
      s.copy.Observe(s.history, depth, accepted);
      s.lookup = s.copy.Depth();
    }
#ifdef QWEN4_MODEL_TARGET
    if (s.dflash) {
      if (p.lookup) s.dflash_burst.Reset();
      else s.dflash_burst.Observe(s.dflash_block, depth, accepted, !packed);
    }
#endif
    if (s.value && !p.lookup && depth > 0) (sampled ? s.sampled_cal : s.greedy_cal).Observe(s.buckets, depth, accepted);
    Emit(s, verified);
    if (s.mtp_off) return verified;
    if (p.consumed) {
      if (mtp_overlapped) {
        s.mpos += accepted;
        CopyRows(engine_, stk_[s.slot], 0, first + accepted, 1);
        s.ctoks = {verified[size_t(accepted)]};
      } else {
        CopyRows(engine_, stk_[s.slot], 0, first, accepted + 1);
        s.ctoks = verified;
      }
    } else if (s.ar_skip_flush || s.mtp_needs_reset) {
      // High-concurrency AR fallback (or stale MTP cache awaiting reset): keep only the latest trunk stack and skip Flush().
      s.ar_skip_flush = false;
      CopyRows(engine_, stk_[s.slot], 0, first, 1);
      s.ctoks = {verified.front()};
      if (!s.mtp_needs_reset) {
        s.mtp_needs_reset = true;
        ++s.mtp_restarts;
      }
      ++s.packed_rows;
      s.resumed = true;
    } else {
      CopyRows(engine_, stk_[s.slot], int(s.ctoks.size()), first, 1);
      s.ctoks.push_back(verified.front());
      ++s.packed_rows;
      s.resumed = true;
    }
    return verified;
  }
  Engine& engine_;
  const crucible::DraftCosts costs_ = crucible::DraftCosts::ForTarget();
  // Pending pairs a slot may hold (Pending), and the rows of its stacks: kMaxRows pairs and the chain row on the
  // trunk path. With a verify span (CRUCIBLE_SPEC_SPAN) one solo step leaves up to span pairs, and a packed pass
  // adds one more before Flush, so the stacks hold kPackedRows pairs and the chain row.
  const int pend_cap_ = crucible::SpecSpanOn() ? crucible::kSpecSpanPendRows : kMaxRows;
  const int stk_rows_ = pend_cap_ + 1;
  std::array<float*, kMaxStreams> stk_{}, carry_{};
  // For each slot: the MTP history that its MTP cache and carry hold, and a closed request's pending pairs.
  std::array<std::optional<crucible::MtpHeld>, kMaxStreams> held_{};
  std::array<std::optional<Closed>, kMaxStreams> closed_{};
  std::map<uint64_t, State> states_;
  std::vector<uint64_t> settle_;
#ifdef QWEN4_MODEL_TARGET
  std::vector<qwen4::DFlashCommitSpan> draft_commits_;
#endif
};

// The disk tier's stop rule (kStateFlushSeconds, KeepRunningOnTerm): engine/serve/state_stop.h.
// The disk tier's options: the directory names the state epoch, the checkpoint and every state-changing setting.
inline crucible::StateDiskOptions BatchStateDiskOptions(const std::string& checkpoint, const std::string& dir, int gib,
                                                        int prefill_rows, bool vision, int write_gib_per_day, int max_temp_c,
                                                        int mtp_rows, int write_delay_ms = 0, bool ladder = false,
                                                        const std::string& lora_sha256 = {}) {
  // The state epoch (state_epoch.h): stamped into the binary by the build. An unstamped binary uses its own sha256.
  const std::string binary = crucible::FileSha256("/proc/self/exe");
  if (binary.empty()) throw std::runtime_error("state disk: cannot read the engine binary");
  bool stamped = false;
  const std::string epoch = crucible::StateEpoch(binary, &stamped);
  auto settings = crucible::BatchStateDiskSettings(checkpoint, prefill_rows, vision, mtp_rows,
                                                   crucible::SwitchEnvironment(),
                                                   crucible::QsaKvLayoutFromEnv());
  // The same-second proof's states have their own folder; the default identity does not change.
  if (write_delay_ms) settings.push_back("write_delay_ms=" + std::to_string(write_delay_ms));
  if (!lora_sha256.empty()) settings.push_back("lm_head_lora=" + lora_sha256);
  const auto identity = crucible::StateDiskIdentityFor(epoch, crucible::CheckpointSha256(checkpoint), settings);
  std::fprintf(stderr, "state_disk epoch source=%s epoch=%s\n", stamped ? "stamped" : "binary", epoch.substr(0, 16).c_str());
  crucible::StateDiskOptions options;
  options.root = dir;
  options.identity = identity.sha;
  options.directory = identity.directory;
  options.budget = uint64_t(gib) << 30;
  options.write_per_day = crucible::DailyWriteBytes(write_gib_per_day);
  options.thermal_pause_celsius = max_temp_c;
  options.write_delay_ms = unsigned(std::max(write_delay_ms, 0));
  options.ladder = ladder;
  return options;
}

// The ready event's "fit" object (memory stage 2): the step, the requested layout, the fitted cache budget and the
// measured memory. The fitted slot count and --ctx are the event's own "streams" and "context". Numbers only.
inline std::string BatchFitJson(const crucible::FitLayout& layout, int streams, int context, uint64_t cache_budget) {
  return std::string("{\"step\":\"") + crucible::FitStepName(layout.step) + "\",\"requested\":{\"streams\":" +
         std::to_string(streams) + ",\"context\":" + std::to_string(context) + ",\"cache_mib\":" +
         std::to_string(cache_budget >> 20) + "},\"cache_mib\":" + std::to_string(layout.cache_budget >> 20) +
         ",\"free_bytes\":" + std::to_string(layout.free_bytes) + ",\"need_bytes\":" + std::to_string(layout.need_bytes) +
         "}";
}

// The batched serve loop (batch-v1 over BatchSession<Engine>) in three parts, so that the CLI and an in-process host
// (the serve-line functions of the C ABI, engine/ffi/engine_ffi.hip) run the same code:
// - Start: the settings, the engine, the session and its hooks, and the ready event.
// - Handle: one command line in, its event lines out (crucible::BatchCommandLoop, batch_serve_loop.h).
// - Finish: at the end of input, the states that the next start of this binary can use go to the disk.
// The event lines go to a crucible::BatchServeOutput. Exceptions leave the parts as before; the caller maps them with
// crucible::BatchedServeGuard (the CLI: TryBatchedServeCommand).
class BatchedServeLoop {
 public:
  // args: the CLI arguments after "serve CKPT". cli: the CLI's process rules (KeepRunningOnTerm with a state disk:
  // SIGTERM and SIGINT do not end the process). Returns 0 and sets loop after the ready event, or the exit status of a
  // start failure whose text is on stderr.
  static int Start(const std::string& checkpoint, std::span<const std::string_view> args, crucible::BatchServeOutput& out,
                   bool cli, std::unique_ptr<BatchedServeLoop>& loop) {
    static_assert(kMaxStreams==crucible::kServeBatchSlots);
    const auto settings=crucible::ParseBatchedServeSettings(args);
    // Read and check the head file before the model loads, so a bad file costs no load time.
    std::vector<int> draft_blocks;
    if (!settings.draft_blocks.empty())
      draft_blocks=crucible::ReadServeDraftBlocks(settings.draft_blocks,crucible::kVocab/128);
    // Validate and load --lora on host before allocating GPU model weights so bad adapters fail immediately.
    std::optional<crucible::LmHeadLoraHost> lora_host;
    if (!settings.lora.empty()) {
      try {
        lora_host = crucible::LoadLmHeadLora(settings.lora, kHidden, kVocab);
      } catch (const std::exception& error) {
        std::fprintf(stderr, "serve error: --lora: %s\n", error.what());
        return 2;
      }
    }
    // --admission-reserve-mib, before the admission check runs.
    if (settings.admission_reserve_mib > 0)
      SetAdmissionReserveBytes(AdmissionReserveFromMib(uint64_t(settings.admission_reserve_mib)));
    std::unique_ptr<BatchedServeLoop> self(new BatchedServeLoop(out));
    if (const int status = self->Setup(checkpoint,settings.ctx,settings.streams,settings.prefill_rows,settings.cache_mib,
                        settings.short_streams,settings.short_ctx,settings.session_replay,settings.slot_resume,
                        settings.slot_checkpoints,settings.vision,settings.host_reserve_mib,settings.state_dir,
                        settings.state_disk_gib,settings.cache_probation,settings.state_write_gib_per_day,
                        settings.state_disk_max_temp_c,settings.cache_idle_minutes,settings.mtp_window,draft_blocks,settings.state_write_delay_ms,
                        settings.state_disk_ladder,settings.state_disk_fork,settings.fit,cli,
                        settings.dflash, settings.pd, settings.kv_min_segments, settings.kv_idle_shrink_seconds,
                        settings.kv_cold_max_idle_seconds, settings.prefill_checkpoint_interval,
                        lora_host ? &*lora_host : nullptr))
      return status;
    loop = std::move(self);
    return 0;
  }

  // One command line (oversized: it passed LineLimit()). Returns false when the session is poisoned: the engine stops,
  // and Finish must not run (the CLI exits 1).
  bool Handle(const std::string& line, bool oversized) { return commands_->Handle(line, oversized); }

  // End of input: the server stops this engine. Write the states that the next start of this binary can use.
  void Finish() {
    if (engine_ && engine_->PagedKvController()) engine_->PagedKvController()->FlushSpills();
    if (cache_) cache_->FlushToDisk(kStateFlushSeconds, session_->FrontierPoints());
  }

  // The serve line limit ("line_bytes" of the ready event): crucible::ServeLineBytes(Context()).
  size_t LineLimit() const { return line_limit_; }
  // The largest slot context after the memory fit (the "context" of the ready event).
  int Context() const { return context_; }

  ~BatchedServeLoop() {
    // The order of the old function's locals at its return: the hooks of the session point into spec_ and cache_.
    commands_.reset();
    spec_.reset();
    cache_.reset();
    session_.reset();
    engine_.reset();
  }
  BatchedServeLoop(const BatchedServeLoop&) = delete;
  BatchedServeLoop& operator=(const BatchedServeLoop&) = delete;

 private:
  explicit BatchedServeLoop(crucible::BatchServeOutput& out) : out_(out) {}

  int Setup(const std::string& checkpoint, int context, int streams, int prefill_rows, int cache_mib,
            int short_streams, int short_ctx, bool session_replay, bool slot_resume, bool slot_checkpoints,
            bool vision, int host_reserve_mib, const std::string& state_dir, int state_disk_gib,
            bool cache_probation, int state_write_gib_per_day, int state_disk_max_temp_c, int cache_idle_minutes, int mtp_window,
            const std::vector<int>& draft_blocks, int state_write_delay_ms, bool state_disk_ladder,
            bool state_disk_fork, bool fit, bool cli, const std::string& dflash, const crucible::pd::Options& pd,
            uint32_t kv_min_segments, double kv_idle_shrink_seconds, double kv_cold_max_idle_seconds,
            int prefill_checkpoint_interval = 0,
            const crucible::LmHeadLoraHost* lora_host = nullptr) {
  // Each slot's MTP cache holds the positions that the server's default window needs, not the context.
  int mtp_rows = crucible::MtpSlotRows(context, mtp_window);
  // A vision tower of plain HF tensors cannot run: say so before the model loads, not after.
  if (vision)
    if (const std::string fault = crucible::VisionTowerFault(checkpoint); !fault.empty()) {
      std::fprintf(stderr, "serve error: --vision: %s\n", fault.c_str());
      return 2;
    }
  const bool use_paged_kv = short_streams == 0 && !crucible::SwitchText("CRUCIBLE_LOOP_ADAPTER");
  engine_ = std::make_unique<Engine>(checkpoint, context, prefill_rows, mtp_rows, /*phase_routing=*/true,
                                     /*paged_kv=*/use_paged_kv);
  Engine& engine = *engine_;
  if (lora_host) engine.LoadLmHeadLora(*lora_host);
  if (vision) engine.EnableVision(checkpoint);
  if (!dflash.empty()) {
#ifdef QWEN4_MODEL_TARGET
    engine.LoadDFlash2(dflash, streams);
#else
    throw std::invalid_argument("--dflash is only supported on Qwen4 GPU builds");
#endif
  }
  size_t cache_budget = size_t(cache_mib) << 20;
  // The reserve that the memory fit and the admission check use (--admission-reserve-mib), also without a cache.
  std::fprintf(stderr, "%s\n", crucible::AdmissionReserveLine().c_str());
  // Memory stage 2: the layout that fits now. A layout that fits stays as requested, and the ready event is the same.
  std::string fit_json;
  if (fit && !use_paged_kv) {
    crucible::FitLayout layout = engine.FitServeLayout(streams, cache_budget, short_streams, short_ctx);
    if (layout.step != crucible::FitStep::kRequested) {
      bool measure_short = false;
      if (layout.context != context) {
        mtp_rows = crucible::MtpSlotRows(layout.context, mtp_window);
        engine.FitContext(layout.context, mtp_rows);
        const auto measured = engine.FitCacheAfterContext(layout.streams, cache_budget, layout.cache_budget,
                                                          short_streams, short_ctx);
        measure_short = !measured;
        if (measured) layout.cache_budget = *measured;
      }
      fit_json = BatchFitJson(layout, streams, context, cache_budget);
      engine.SetServeFitNote(crucible::FitRefusalNote(layout, streams, context, cache_budget, measure_short));
      streams = layout.streams;
      context = layout.context;
      cache_budget = layout.cache_budget;
    }
  }
  session_ = std::make_unique<crucible::BatchSession<Engine>>(
      engine, streams, use_paged_kv ? 0 : cache_budget, short_streams, short_ctx);
  crucible::BatchSession<Engine>& session = *session_;
  // Engine::AblPass supports per-row stock+ablate masking in one GPU pass; looped/LoRA/steer still isolate.
  session.SetAddonBucketOptions(crucible::BucketPlannerOptions{crucible::kMaxStreams, true});
  engine.EnsureServeMtpCaches(crucible::MtpCacheCaller::kBatchedServe);
  if (!pd.role.empty() && !cache_budget)
    throw std::invalid_argument("native PD requires a conversation cache");
  if (use_paged_kv) {
    const uint64_t page_bytes =
        crucible::QsaPagedPagePayloadBytes(kQsaTrunkLayers, engine.QsaKvLayout(), engine.QsaPoolBf16());
    const uint64_t seg_bytes = uint64_t(crucible::kQsaPagesPerSegment) * page_bytes;
    const uint64_t host_avail = crucible::AvailableHostMemoryForStart().value_or(0);
    const uint64_t pd_reserve_bytes =
        !pd.role.empty()
            ? uint64_t(crucible::pd::Reserve::For(engine.ActiveSequence(), cache_budget, pd.role == "recv", pd).bytes)
            : 0;
    const uint64_t reserve_bytes = (uint64_t(host_reserve_mib) << 20) + pd_reserve_bytes;
    const uint64_t headroom = host_avail > reserve_bytes ? (host_avail - reserve_bytes) : 0;
    uint32_t max_segments = static_cast<uint32_t>(std::min<uint64_t>(headroom / seg_bytes, crucible::kQsaMaxSegments));
    if (max_segments == 0) {
      if (host_avail >= seg_bytes + pd_reserve_bytes + (uint64_t(512) << 20)) max_segments = 1;
      else throw crucible::AdmissionRefused("unified KV pool: insufficient memory for minimum Qwen4 KV segment");
    }
    const uint32_t min_segments = std::min(kv_min_segments ? kv_min_segments : 2u, max_segments);
    crucible::QsaKvPoolOptions pool_opts;
    pool_opts.max_slots = streams;
    pool_opts.pages_per_segment = crucible::kQsaPagesPerSegment;
    pool_opts.min_segments = min_segments;
    pool_opts.max_segments = max_segments;
    pool_opts.reserve_bytes = reserve_bytes;
    pool_opts.cache_budget_bytes =
        cache_budget > 0
            ? (uint64_t(cache_budget) > pd_reserve_bytes ? uint64_t(cache_budget) - pd_reserve_bytes : uint64_t(0))
            : (uint64_t(2048) << 20);
    pool_opts.idle_shrink_seconds = kv_idle_shrink_seconds;
    pool_opts.cold_max_idle_seconds = kv_cold_max_idle_seconds;
    pool_opts.state_dir = state_dir;
    pool_opts.state_disk_gib = state_disk_gib;
    pool_opts.state_disk_write_gib_per_day = state_write_gib_per_day;
    pool_opts.state_disk_max_temp_c = state_disk_max_temp_c;
    pool_opts.state_disk_write_delay_ms = state_write_delay_ms;
    const uint64_t checkpoint_budget_bytes = pool_opts.cache_budget_bytes;
    pool_opts.runtime_identity_key = engine.PagedSpillIdentityKey(checkpoint, vision);
    engine.ConfigurePagedKvPool(std::move(pool_opts));
    session.SetUnifiedKvPool(engine.PagedKvController());
    session.SetPrefillCheckpointInterval(prefill_checkpoint_interval);
    if (prefill_checkpoint_interval > 0) {
      const std::string budget_warn = crucible::FormatPrefillCheckpointBudgetWarning(
          kModelArch, context, prefill_checkpoint_interval, engine.RecurrentCheckpointBytes(),
          checkpoint_budget_bytes);
      if (!budget_warn.empty()) std::fprintf(stderr, "%s\n", budget_warn.c_str());
    }
    std::fprintf(stderr, "unified kv pool: arch=%s page_bytes=%llu seg_bytes=%llu min_seg=%u max_seg=%u slots=%d state_dir=%s\n",
                 kModelArch, static_cast<unsigned long long>(page_bytes), static_cast<unsigned long long>(seg_bytes),
                 min_segments, max_segments, streams, state_dir.empty() ? "off" : "on");
    if (!pd.role.empty()) {
      paged_pd_ = std::make_unique<PagedPdBridge>(engine, *engine.PagedKvController(), cache_budget, pd);
      session.SetCacheHooks(paged_pd_->Hooks());
    }
  }
  if (!use_paged_kv && cache_budget) {
    std::optional<crucible::StateDiskOptions> disk;
    if (!state_dir.empty())
      disk = BatchStateDiskOptions(checkpoint, state_dir, state_disk_gib, engine.PrefillRows(), vision,
                                   state_write_gib_per_day, state_disk_max_temp_c, mtp_rows, state_write_delay_ms, state_disk_ladder,
                                   engine.LmHeadLoraSha256());
    cache_ = std::make_unique<BatchPrefixCache>(engine, cache_budget, session_replay, streams, slot_resume,
                                                slot_checkpoints, uint64_t(host_reserve_mib) << 20, std::move(disk),
                                                cache_probation, cache_idle_minutes, pd);
    cache_->SetForkPoints(state_disk_fork && cache_->DiskOn());
    session.SetCacheHooks(cache_->Hooks());
  }
  BatchPrefixCache* const cache = cache_.get();
  // Re-send fix A (End points keep the prompt outputs) and fix B (the Pre point) need slot checkpoints: the session
  // asks the checkpoint hooks. The line shows whether they run; there is no switch.
  const bool points = cache && cache->CheckpointsOn();
  if (points) session.SetPreEnd(crucible::kPreEndMinTokens);
  // CRUCIBLE_EXACT_RESUME=1 makes a longer prompt resume a slot checkpoint only at a
  // core-grid point, so its prefill equals the cold one (BatchSession::SetExactResume). Default off.
  const char* exact_text = crucible::SwitchText("CRUCIBLE_EXACT_RESUME");
  if (exact_text && *exact_text && std::string(exact_text) != "0" && std::string(exact_text) != "1") {
    std::fprintf(stderr, "serve: CRUCIBLE_EXACT_RESUME must be 0 or 1\n");
    return 2;
  }
  const bool exact_resume = points && exact_text && std::string(exact_text) == "1";
  session.SetExactResume(exact_resume);
  // Twin prompts: CRUCIBLE_TWIN=1 lets the first prefill command of a
  // cold request copy the End or Pre point of another slot's prompt (BatchSession::TwinCopy). Exact resume only. Default
  // off; the line is printed only when the switch is set, so the default output keeps its bytes.
  const char* twin_text = crucible::SwitchText("CRUCIBLE_TWIN");
  if (twin_text && *twin_text && std::string(twin_text) != "0" && std::string(twin_text) != "1") {
    std::fprintf(stderr, "serve: CRUCIBLE_TWIN must be 0 or 1\n");
    return 2;
  }
  const bool twin = exact_resume && twin_text && std::string(twin_text) == "1";
  session.SetTwin(twin);
  if (twin_text && *twin_text) std::fprintf(stderr, "slot_checkpoint twin=%d\n", int(twin));
  std::fprintf(stderr, "slot_checkpoint end_resume=%d pre_end=%d pre_end_min=%zu exact_resume=%d\n", int(points), int(points),
               points ? crucible::kPreEndMinTokens : size_t(0), int(exact_resume));
  spec_ = std::make_unique<BatchSpecDecoder>(engine, draft_blocks);
  BatchSpecDecoder& spec = *spec_;
  session.SetSpecHooks(spec.Hooks());
  // Structured output (struct-guard.md): the compile never runs on this loop. The
  // service's worker loads the vocabulary from the checkpoint's tokenizer.json at the first constrained request (a
  // server that sends none pays nothing) and compiles in the helper process; an open of a spec that still compiles
  // is refused as constraint_pending, and the server opens it again.
  session.SetConstraintFactory(crucible::ServeConstraintFactory(crucible::StartConstraintService(
      [path = checkpoint + "/tokenizer.json"] { return crucible::LoadConstraintVocab(path, crucible::kVocab, 248046); })));
  // CRUCIBLE_PACKED_ROWS: rows of one packed verify pass (default: automatic up to 32 from 4 decoders where
  // the engine runs them, else 8; a value 8 to 32 is a fixed cap).
  crucible::PackedRowsSetting pass_rows;
  try {
    pass_rows = crucible::PackedRowsOption(crucible::SwitchText("CRUCIBLE_PACKED_ROWS"));
    session.SetPassRows(pass_rows.rows, pass_rows.wide_from);
  } catch (const std::invalid_argument& error) {
    std::fprintf(stderr, "serve: %s\n", error.what());
    return 2;
  }
  std::fputs(crucible::PackedRowsNotice(pass_rows).c_str(), stderr);
  if (cache && dflash.empty()) cache->SetMtp(&spec);
  if (paged_pd_ && dflash.empty()) paged_pd_->SetMtp(&spec);
  engine.WarmPlans(std::max(session.PassRows(), session.PackedCap(streams)));
  HIP_OK(hipDeviceSynchronize());
  // `memory ready` comes before the slots and checkpoints; this is the headroom that the cache really has.
  Engine::ReportMemory("serve");
  std::string contexts;
  for (const int slot_context : session.SlotContexts()) contexts += (contexts.empty() ? "" : ",") + std::to_string(slot_context);
  const bool disk = (cache && cache->DiskOn()) ||
                    (engine.PagedKvController() && engine.PagedKvController()->SpillStore() != nullptr);
  // An in-process host owns its signals: it stops the loop with Finish (the C ABI's crucible_serve_stop).
  if (disk && cli) KeepRunningOnTerm();
  // "state_disk": the engine takes stage commands (the server sends them only then).
  // The line limit follows the largest slot context (serve_line.h); the server reads it from "line_bytes".
  context_ = context;
  line_limit_ = crucible::ServeLineBytes(context);
  crucible::BatchReadyFields ready;
  ready.context = context;
  ready.streams = streams;
  ready.prefill_rows = engine.PrefillRows();
  ready.slot_contexts = contexts;
  ready.line_bytes = line_limit_;
  ready.model = crucible::ReadyModelJson();
  ready.state_disk = cache && cache->DiskOn();
  ready.ablate_request = engine.AblateRequests();
  ready.prefill_batch = engine.CanPrefillBatch();
  ready.prefill_batch_rows = ready.prefill_batch ? engine.PrefillLaunchRows() : 0;
  ready.kv_pool = session.UnifiedKvPoolOn();
  // An append goes on from decode-written rows. Exact mode promises the bits of a cold prefill, so it starts a new job.
  ready.append = pd.role.empty() && !crucible::NumericsExact();
  // The fork shares the pages of the pool. It copies the state that a cold prefill leaves, so exact mode takes it too.
  ready.fork = session.UnifiedKvPoolOn() && pd.role.empty();
  if (engine.LoopRequests()) {
    ready.loop = ",\"loop_request\":1,\"loop_max_passes\":" + std::to_string(engine.LoopMaxPasses());
    if (engine.LoopPassBanks() > 0) ready.loop += ",\"loop_pass_banks\":" + std::to_string(engine.LoopPassBanks());
    if (engine.LoopContext() > 0) ready.loop += ",\"loop_ctx\":" + std::to_string(engine.LoopContext());
  }
  ready.constraint = crucible::BatchReadyConstraintField();
  ready.output_sampling = crucible::BatchReadyOutputSamplingField();
  ready.fit = fit_json;
  out_.Line(crucible::BatchReadyLine(ready));
  out_.Flush();
  commands_ = std::make_unique<crucible::BatchCommandLoop<Engine>>(engine, session, context, out_, mtp_window);
  return 0;
  }

  crucible::BatchServeOutput& out_;
  std::unique_ptr<Engine> engine_;
  std::unique_ptr<crucible::BatchSession<Engine>> session_;
  std::unique_ptr<BatchPrefixCache> cache_;
  std::unique_ptr<PagedPdBridge> paged_pd_;
  std::unique_ptr<BatchSpecDecoder> spec_;
  std::unique_ptr<crucible::BatchCommandLoop<Engine>> commands_;
  int context_ = 0;
  size_t line_limit_ = 0;
};

// The CLI: crucible serve CKPT --streams N ... reads one command per stdin line and writes the events to stdout.
inline std::optional<int> TryBatchedServeCommand(int argc, char** argv) {
  bool requested = false;
  for (int index = 3; index < argc; ++index) requested |= std::string(argv[index]) == "--streams";
  if (!requested) return std::nullopt;
  crucible::StdoutServeOutput out;
  return crucible::BatchedServeGuard(out, [&] {
    std::vector<std::string_view> args;
    for (int index=3;index<argc;++index) args.emplace_back(argv[index]);
    std::unique_ptr<BatchedServeLoop> loop;
    if (const int status = BatchedServeLoop::Start(argv[2], args, out, true, loop)) return status;
    // yarn-line: the line limit follows the largest slot context (serve_line.h), as the ready event reports it.
    const int context = loop->Context();
    crucible::ServeLineReader reader(0, crucible::ServeLineBytes(context));
    // Sampler or allocation failures can follow a state write. No retry is safe.
    if (!crucible::RunServeLines(reader, *loop)) return 1;
    loop->Finish();
    return 0;
  });
}
