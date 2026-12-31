// BatchPrefixCacheT: the hooks that BatchSession calls.
#pragma once
#include "batch_prefix_cache.h"

template <class E>
crucible::BatchCacheHooks BatchPrefixCacheT<E>::Hooks() {
  crucible::BatchCacheHooks hooks{[this](const crucible::ServeRequest& r) { return Restore(r); },
                                  [this](const crucible::ServeRequest& r, size_t cursor) { Capture(r, cursor); },
                                  [this] { return cache_.Bytes(); }};
  if (!pd_.role.empty()) InstallPdHooks(hooks);
  if (sender_)
    crucible::pd::InstallExport(hooks, *sender_, [this](uint64_t id, const crucible::ServeRequest& r, int greedy,
                                                        std::vector<float> logits) {
      return ExportPrompt(id, r, greedy, std::move(logits));
    });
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
    hooks.overwrite = [this](int slot) {
      LazyEnd(slot);
      if (mtp_) mtp_->Restored(slot, std::nullopt);
    };
  }
  hooks.key = [](const crucible::ServeRequest& r, std::span<const int> tokens) { return Key(r, tokens); };
  hooks.text_key = true;
  if (disk_)
    hooks.stage = [this](const crucible::ServeRequest& r, size_t floor, const crucible::BatchStageQueue& queue) {
      return Stage(r, floor, queue);
    };
  hooks.hold = [this](const crucible::ServeRequest* r) {
    if (!r || r->cache_control != "auto" || r->ids.size() < 2) cache_.Hold();
    else {
      std::vector<int> storage;
      cache_.Hold(crucible::BatchPromptKey(*r, r->ids.size(), storage), r->tenant);
    }
  };
  hooks.request = [this](uint64_t id) { request_ = id; };
  InstallLedgerHooks(hooks);
  if (!buffers_.empty()) {
    InstallCheckpointHooks(hooks);
    if (session_replay_ && slot_resume_) InstallFrontierHooks(hooks);  // slot frontiers, with slot resume
  }
  return hooks;
}

// Native PD: the receiver or the sender of this server, and the claim of a ticket.
template <class E>
void BatchPrefixCacheT<E>::InstallPdHooks(crucible::BatchCacheHooks& hooks) {
  auto load_pd_cfg = [&] {
    auto cfg = crucible::pd::LoadConfig(pd_);
    if constexpr (requires { engine_.PeftLoraSha256(); }) cfg.lora_sha256 = engine_.PeftLoraSha256();
    return cfg;
  };
  if (pd_.role == "recv") {
    receiver_ = std::make_unique<crucible::pd::Receiver>(
        load_pd_cfg(), engine_.ActiveSequence(), rows_, pd_reserve_.bytes, pd_reserve_.rows,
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
    sender_ = load_pd_cfg();
  } else throw std::invalid_argument("--pd-native send requires --session-replay 0 or a state directory with slot resume and checkpoints disabled");
  hooks.pd_claim = [this](const crucible::ServeRequest& r) { return ClaimPd(r); };
}

// The restore of a ticket that has arrived (none: the request has no ticket, or the prompt runs here).
template <class E>
crucible::BatchCacheHooks::PdRestore BatchPrefixCacheT<E>::ClaimPd(const crucible::ServeRequest& r) {
  if (receiver_ && r.pd_ticket.empty()) return {};
  if (r.ids.size() > pd_reserve_.rows)
    throw crucible::RecoverableOpenError("PD prompt exceeds reserved capacity");
  if (r.pd_ticket.empty() || (receiver_ && r.cache_control != "refresh"))
    throw crucible::RecoverableOpenError("PD requires a ticket and receiver refresh");
  try { crucible::pd::Check(r, pd_.mtp, pd_.sampled); }
  catch (const std::exception& ex) { throw crucible::RecoverableOpenError(ex.what()); }
  if (r.spec) {
    if (!mtp_) throw crucible::RecoverableOpenError("PD speculation requires native MTP");
    if (!crucible::PdMtpWarmupFits(r, engine_.StreamMtpRows(0)) || !mtp_->CanPairPd(0, r))
      throw crucible::RecoverableOpenError("PD prompt MTP warmup exceeds slot MTP capacity");
  }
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
}

// Saves the finished prompt for a PD peer. Returns the transfer, which runs after the device work.
template <class E>
std::function<void()> BatchPrefixCacheT<E>::ExportPrompt(uint64_t id, const crucible::ServeRequest& r, int greedy,
                                                         std::vector<float> logits) {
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
}

// The counters of the miss ledger.
template <class E>
void BatchPrefixCacheT<E>::InstallLedgerHooks(crucible::BatchCacheHooks& hooks) {
  // The miss ledger (start plan B1a): the nearest host, lost and disk states of the prompt before its open, and the
  // writer wait of the open's release or handover. Counters only; no decision of the cache changes.
  hooks.ledger = [this](const crucible::ServeRequest& r) -> crucible::LedgerTiers {
    if (r.cache_control != "auto" || r.ids.size() < 2) return {};
    std::vector<int> storage;
    const auto key = crucible::BatchPromptKey(r, r.ids.size(), storage);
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
}

// The in-slot resume points (slot_checkpoints.h) and their log lines.
template <class E>
void BatchPrefixCacheT<E>::InstallCheckpointHooks(crucible::BatchCacheHooks& hooks) {
  hooks.checkpoint_save = [this](int slot, int index) {
    SlotCheckpointIO::Save(engine_.ActiveSequence(), Buffer(slot, index));
    // Fix A: the slot's MTP carry (the last prompt row's trunk stack at a prompt end); a point keeps it only
    // when its request warmed it (PromptOutputs::carry).
    if (mtp_) {
      if (mtp_->HasCarry(slot)) CopyCarry(Buffer(slot, index), slot, true);
      else ZeroCarry(Buffer(slot, index));
    }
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
    if (mtp_ && point.outputs && point.outputs->carry) {
      CopyCarry(Buffer(slot, index), slot, false);
      mtp_->RestoredCarry(slot);
    }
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
}

// The session frontiers that stay in a slot.
template <class E>
void BatchPrefixCacheT<E>::InstallFrontierHooks(crucible::BatchCacheHooks& hooks) {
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
