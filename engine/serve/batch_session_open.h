// BatchSession: the open of a request, its fork from a sibling, and the append to a held one.
#pragma once
#include "batch_session.h"
#include "../model/flashnext/vision_slices.h"

namespace crucible {
template <class E>
std::vector<BatchEvent> BatchSession<E>::Open(uint64_t id, const ServeRequest& submitted, bool deferred,
                                              BatchFork fork) {
  SettlePrompt();
  if (cache_.pd_fenced && cache_.pd_fenced->load())
    throw RecoverableOpenError("USB4 group fenced");
  ValidateOpen(id, submitted);
  // Before the slot lease: a constraint that does not compile or replay refuses only this open.
  auto grammar = OpenConstraint(submitted);
  // Check room before consuming a single-use ticket. A missing snapshot must
  // not suppress the resident, checkpoint or host hits of the original job.
  // The choice of the slot and its resume compare the prompt with the same states: no step between them stores a state.
  const PromptMatches prompt = Matches(submitted);
  int slot = FreeSlot(submitted, prompt);
  if (!cache_.pd_claim && !submitted.pd_ticket.empty()) {
    throw RecoverableOpenError("native PD is disabled");
  }
  OpenPlan plan;
  try {
    plan.addons = RequestAddons(submitted);
  } catch (const std::invalid_argument& error) {
    throw RecoverableOpenError(error.what());
  }
  if (fork.from && OpenFork(id, submitted, slot, plan.addons, grammar, fork.from))
    return deferred ? std::vector<BatchEvent>{DeferredOpenEvent(id)} : PrefillToFirstEvent(id);
  PlanLoopSlot(slot, plan);
  // On a throw below, the state goes first, then the ticket's restore and the local request, then the paged slot.
  PagedOpen paged;
  std::unique_ptr<ServeRequest> local;
  const BatchCacheHooks::PdRestore pd_restore = ClaimPrompt(id, submitted, slot, plan, paged, local);
  const ServeRequest& request = local ? *local : submitted;
  // Y2: a slot that last ran the other RoPE mode or a different AddonSet holds no state that this request may
  // resume: the open resets it, binds the mode/addons, then restores or prefills.
  plan.rope_change = slot_rope_[size_t(slot)] != request.rope;
  plan.addon_change = slot_addons_[size_t(slot)] != plan.addons;
  plan.plain_tokens = request.rope == RopeMode::Plain ? 0 : PlainStateTokens(request);
  auto state = std::make_unique<Request>(id, slot, ++generations_[slot], request, std::move(grammar));
  state->cold_plan = request.images.empty();
  state->fork_children = fork.children;
  if (local) PlanResume(slot, request, Matches(request), plan);  // another request can have another key
  else PlanResume(slot, request, prompt, plan);
  resident_[size_t(slot)].reset();  // this request writes the slot
  DeviceUpdate([&] { OpenOnDevice(request, plan, paged, pd_restore, state); });
  paged.committed = true;
  return deferred ? std::vector<BatchEvent>{DeferredOpenEvent(id)} : PrefillToFirstEvent(id);
}

// The loop pass banks that the open of slot takes from idle slots, and the slot's generation limit.
template <class E>
void BatchSession<E>::PlanLoopSlot(int slot, OpenPlan& plan) const {
  if (loop_pool_) {
    plan.loop = loop_pool_->PlanReclaim(slot, plan.addons.loop_passes());
    if (plan.loop.status == LoopPassPool::Status::kImpossible)
      throw RecoverableOpenError("loop_passes exceeds available loop pass banks");
    if (plan.loop.status == LoopPassPool::Status::kBusy)
      throw RecoverableOpenError(kLoopBanksBusyMessage);
  }
  if (generations_[slot] == std::numeric_limits<uint64_t>::max())
    throw std::overflow_error("sequence slot generation limit reached; restart the worker");
}

template <class E>
void BatchSession<E>::OpenPagedSlot(uint64_t id, int slot, const ServeRequest& request, PagedOpen& paged) {
  if (!kv_pool_) return;
  paged.start = Clock();
  const auto img_spans = ToImageSpanDescs(request.images);
  const size_t max_safe_match = request.ids.size() > 1 ? request.ids.size() - 1 : 0;
  paged.result = kv_pool_->OpenRequest(id, slot, generations_[slot] + 1, request.tenant, request.ids, img_spans,
                                       request.cache_control, max_safe_match,
                                       PagedSharedStart(request.ids.size(), request.shared_prefix_tokens, img_spans),
                                       ClassifyPrefix(request.sampling.penalty_prompt, request.ids.size()));
  if (!paged.result.ok) throw RecoverableOpenError(paged.result.error);
  paged.pool = kv_pool_;
  paged.slot = slot;
}

// Claims the request's PD ticket and opens its paged slot. A receiver without the ticket's state serves the prompt
// as an ordinary request: local then holds that request, and slot is the slot that it takes.
template <class E>
BatchCacheHooks::PdRestore BatchSession<E>::ClaimPrompt(uint64_t id, const ServeRequest& submitted, int& slot,
                                                        OpenPlan& plan, PagedOpen& paged,
                                                        std::unique_ptr<ServeRequest>& local) {
  const bool pd_recv_ticket = cache_.pd_claim && !cache_.pd_export && !submitted.pd_ticket.empty();
  if (pd_recv_ticket) {
    // Check unified KV pool admission before claiming the single-use PD ticket so a kv_pool_busy
    // rejection leaves the ticket intact without evicting cold cached prefix pages before fallback.
    if (kv_pool_) {
      const auto check = kv_pool_->CanAdmitRequest(slot, submitted.ids.size());
      if (!check.ok) throw RecoverableOpenError(check.error);
    }
  } else {
    OpenPagedSlot(id, slot, submitted, paged);
  }
  if (!cache_.pd_claim) return {};
  BatchCacheHooks::PdRestore pd_restore = cache_.pd_claim(submitted);
  if (!pd_recv_ticket) return pd_restore;
  if (pd_restore) {
    OpenPagedSlot(id, slot, submitted, paged);
    return pd_restore;
  }
  local = std::make_unique<ServeRequest>(submitted);
  local->pd_ticket.clear();
  local->cache_control = "auto";
  const int fallback_slot = FreeSlot(*local, Matches(*local));
  if (fallback_slot != slot) {
    slot = fallback_slot;
    PlanLoopSlot(slot, plan);
  }
  OpenPagedSlot(id, slot, *local, paged);
  return pd_restore;
}

// The state that the open resumes: the slot's tail, a copy of another slot's Frontier point, or a point of the slot.
template <class E>
void BatchSession<E>::PlanResume(int slot, const ServeRequest& request, const PromptMatches& prompt, OpenPlan& plan) {
  const auto& tail = resident_[size_t(slot)];
  const bool rebind = plan.rope_change || plan.addon_change;
  plan.held = tail.has_value();
  if (cache_.resume && !rebind && Resumable(slot, request, prompt))
    plan.resident = BatchResident{tail->key.size(), tail->replay, tail->guarded};
  // frontier-copy: another slot's Frontier point that is longer than the host state and this slot's own point.
  // Exclude the reclaim victims: ReclaimLoopVictim wipes their checkpoints and detaches their loop banks
  // before CopyFrontier runs.
  if (!plan.resident) plan.donor = Donor(slot, request, prompt, plan.loop.victims);
  if (!plan.resident && !plan.donor && !rebind) plan.point = Checkpoint(slot, request, prompt);
  if (plan.point) {
    const CheckpointKind kind = checkpoints_.At(slot, *plan.point).kind;
    plan.from_frontier = kind == CheckpointKind::Frontier;
    plan.point_kind = CheckpointKindWord(kind);
  }
  // Where the prompt leaves the slot's previous tail, for the divergence line of a checkpoint resume.
  if (plan.point && tail) {
    const size_t common = prompt.Shared(tail->key);
    if (common < tail->key.size()) plan.left = {tail->key.size(), common};
  }
  if (cache_.ledger) plan.ledger_tiers = NearestTiers(request, plan.addons, prompt);
  if (cache_.durable) plan.slots_durable = SlotsDurable();
  // Part B (kv-fork): the tail that the release gives up, for the fork point after it.
  if (plan.held && cache_.fork_point && cache_.fork_floor) plan.released = tail;
}

// Start plan B1a: the nearest state of every tier, before this open writes the slot (the slot tails and points of
// every slot of this tenant, then the host, lost and disk tiers of the hook).
template <class E>
LedgerTiers BatchSession<E>::NearestTiers(const ServeRequest& request, const AddonSet& addons,
                                          const PromptMatches& prompt) const {
  LedgerTiers tiers;
  // A diagnostic must never stop a turn (L8, review): a failed allocation leaves the tiers empty.
  try {
    tiers = cache_.ledger(request);
  } catch (const std::bad_alloc&) {
    tiers = {};
  }
  for (int other = 0; other < slots_; ++other) {
    const auto& tail = resident_[size_t(other)];
    if (tail && tail->tenant == request.tenant && tail->addons == addons) {
      const size_t shared = prompt.Shared(tail->key);
      if (shared > tiers.slot.shared) tiers.slot = {shared, tail->key.size()};
    }
    checkpoints_.ForEach(other, [&](int, const SlotCheckpoint& saved) {
      if (saved.tenant != request.tenant || saved.addons != addons) return;
      const std::vector<int>& point_key = saved.key.empty() ? saved.hist : saved.key;
      const size_t shared = prompt.Shared(point_key);
      if (shared > tiers.point.shared) tiers.point = {shared, point_key.size()};
    });
  }
  return tiers;
}

// The device part of an open: gives up the slot's old state, binds the slot, restores, and starts the drafts.
template <class E>
void BatchSession<E>::OpenOnDevice(const ServeRequest& request, const OpenPlan& plan, const PagedOpen& paged,
                                   const BatchCacheHooks::PdRestore& pd_restore, std::unique_ptr<Request>& state) {
  const uint64_t id = state->id;
  const int slot = state->slot;
  if (cache_.request) cache_.request(id);
  // The hold ends on every exit of this function, also on a throw (must cover victim reclaim releases too).
  if (cache_.hold) cache_.hold(&request);
  const struct Unhold {
    const BatchCacheHooks& hooks;
    ~Unhold() { if (hooks.hold) hooks.hold(nullptr); }
  } unhold{cache_};
  LeaveSlotState(slot, request, plan);
  BindSlotModes(slot, plan.addons, request.rope);
  if (request.rope != RopeMode::Plain) ++rope_counters_.yarn_opens;
  Request& owned = *state;
  active_.emplace(id, std::move(state));
  if (cache_.drained) owned.handover_drain_s = cache_.drained();
  owned.slots_durable = plan.slots_durable;
  if (kv_pool_) RestorePaged(owned, paged, pd_restore);
  else if (cache_.restore) RestoreFromTiers(owned, plan, pd_restore);
  // On the selected slot, before any hook can select another stream.
  ExpectTail(owned);
  // Every open rebinds, so a text request never sees a previous request's images. The encoder work waits
  // for this request's prefill commands, so peers decode between its slices.
  BindRequestImages(owned);
  if (owned.spec) spec_.open(id, slot, owned.options, owned.cached);
}

// Saves or releases what the slot held before this open, then binds its loop banks. A slot with nothing to resume is
// reset.
template <class E>
void BatchSession<E>::LeaveSlotState(int slot, const ServeRequest& request, const OpenPlan& plan) {
  // Reclaim idle-resident loop pass banks from LRU victim slots before binding this slot.
  if (loop_pool_)
    for (const int victim : plan.loop.victims) ReclaimLoopVictim(victim);
  engine_.SelectStream(slot);
  // a Frontier point that this open does not keep goes to the host before any write.
  GuardFrontiers(slot, request, plan.resident, plan.point);
  // HIGH-2: a resume from the slot's own Frontier point leaves the slot's tail, which the prompt does not repeat.
  if (plan.held && plan.from_frontier && cache_.drop) cache_.drop(slot);
  else if (plan.held && cache_.release) {
    cache_.release(slot, plan.resident.has_value());
    if (plan.released) GuardForkPoint(slot, request, plan.resident, plan.point, *plan.released);
  }
  if (loop_pool_) {
    const bool keep_same = (plan.resident.has_value() || plan.point.has_value()) && !plan.addon_change;
    const auto bound = loop_pool_->BindSlot(slot, plan.addons.loop_passes(), keep_same);
    if (!bound.reused) {
      if constexpr (requires { engine_.BindSlotLoopBanks(slot, bound.attached); })
        engine_.BindSlotLoopBanks(slot, bound.attached);
    }
  }
  if (!plan.resident && !plan.point) {
    if (cache_.overwrite) cache_.overwrite(slot);
    engine_.Reset();
  }
}

// The paged pool's open: the state of a PD ticket, or the prefix pages that the pool matched.
template <class E>
void BatchSession<E>::RestorePaged(Request& owned, const PagedOpen& paged,
                                   const BatchCacheHooks::PdRestore& pd_restore) {
  if (pd_restore) {
    const double start = Clock();
    const BatchRestore hit = pd_restore(owned.options);
    if (hit.pd_outputs) owned.end_outputs = hit.pd_outputs;
    owned.cached = owned.cursor = hit.tokens;
    owned.cache_shared = hit.shared;
    owned.restore = Clock() - start;
  } else if (const size_t matched = paged.result.matched_tokens; matched > 0) {
    kv_pool_->RestoreSlotRecurrentCheckpoint(owned.slot);
    if constexpr (requires { engine_.RestorePagedPrefixState(owned.slot, std::span<const int>{}); })
      engine_.RestorePagedPrefixState(owned.slot, std::span<const int>(owned.options.ids.data(), matched));
    owned.cached = owned.cursor = matched;
    owned.cache_shared = true;
    owned.restore = Clock() - paged.start;
  }
}

// Loads point of the request's own slot into the live state.
template <class E>
BatchRestore BatchSession<E>::RestorePoint(Request& owned, int point) {
  const SlotCheckpoint& saved = checkpoints_.At(owned.slot, point);
  cache_.checkpoint_load(owned.slot, point, saved);
  if (saved.kind == CheckpointKind::Frontier) {
    // A host frontier hit at the same position (MEDIUM-1): no head forward; merged launches, captures and
    // no Start point, as after that hit.
    BatchRestore hit{saved.hist.size()};
    checkpoints_.Confirm(owned.slot, point);
    return hit;
  }
  owned.grid_point = saved.kind == CheckpointKind::Grid;
  // a prompt-state point (End or Pre) with no pending GDN rows resumes as a cold prefill does:
  // bulk rows, no small-row head. On a core-part cut that was exact already (fix1). Off the cut the GDN
  // scan carries its lazy scale (gdn-split-inv), so a point is exact where the QSA union tiles keep their
  // 4-row grid and more than 8 rows follow (fewer run the small-row kernels).
  owned.core_point = (saved.kind == CheckpointKind::End || saved.kind == CheckpointKind::Pre) &&
                     saved.replay == 0 && BulkResumes(saved.hist.size(), owned.options.ids.size());
  BatchRestore hit{saved.hist.size(), false, saved.replay, true, false, saved.guarded};
  // Fix A: the End point of this prompt (Best gives a point of the prompt's length only then).
  if (saved.hist.size() == owned.options.ids.size() && ResumesWhole(saved) &&
      (!owned.spec || saved.outputs->carry))
    owned.end_outputs = saved.outputs;
  return hit;
}

// The restore of an unpaged open, from the best tier: a point or the tail of the slot, a copy of another slot's
// point, a PD ticket, or the host and disk cache.
template <class E>
void BatchSession<E>::RestoreFromTiers(Request& owned, const OpenPlan& plan,
                                       const BatchCacheHooks::PdRestore& pd_restore) {
  const int slot = owned.slot;
  const auto& resident = plan.resident;
  const double start = Clock();
  BatchRestore hit;
  if (plan.point) {
    hit = RestorePoint(owned, *plan.point);
  } else {
    if (plan.donor) hit = CopyFrontier(slot, owned.options, *plan.donor);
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
  checkpoints_.Keep(slot, hit.slot || plan.point ? hit.tokens : 0);
  owned.from_checkpoint = plan.point.has_value();
  owned.cold_plan = owned.cold_plan && RestoredColdPlan(owned, plan, hit);
  if (plan.left && plan.left->second > hit.tokens && cache_.diverged)
    cache_.diverged(owned.options.ids.size(), hit.tokens, plan.left->first, plan.left->second);
  if (hit.pd_outputs) owned.end_outputs = std::move(hit.pd_outputs);
  owned.cached = owned.cursor = hit.tokens;
  owned.cache_shared = hit.shared;
  owned.replay = hit.replay;
  owned.from_tail = hit.tail;
  owned.slot_resume = hit.slot;
  owned.tail_guarded = hit.tail && hit.guarded;
  owned.tail_replay = hit.tail ? hit.replay : 0;
  ReportRestore(owned, plan, hit);
  // The slot keeps the copied state as its own Frontier point: the host holds no copy of it (frontier-copy.md).
  if (owned.frontier_copy) KeepFrontier(owned);
  owned.restore = Clock() - start;
  if (owned.options.rope != RopeMode::Plain && !owned.cached && plan.plain_tokens) {
    ++rope_counters_.crossings;
    rope_counters_.crossing_tokens += plan.plain_tokens;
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

// Twin prompts: a cold open or a frontier restore (host, disk, slot point or copy) of a text prompt runs the
// cold plan from here, and so does a resume from an End or Pre point that holds a cold state (as a core point,
// or as the whole prompt). A tail, a Start or Grid point does not count.
template <class E>
bool BatchSession<E>::RestoredColdPlan(const Request& owned, const OpenPlan& plan, const BatchRestore& hit) const {
  if (plan.point) {
    const SlotCheckpoint& saved = checkpoints_.At(owned.slot, *plan.point);
    if (saved.kind != CheckpointKind::Frontier)
      return saved.cold && saved.replay == 0 && (owned.core_point || owned.end_outputs != nullptr);
    return !hit.tail && hit.replay == 0 && saved.cold;
  }
  // A copy of another slot's Frontier point: only a cold point keeps the plan.
  return !hit.tail && hit.replay == 0 &&
         (!owned.frontier_copy || checkpoints_.At(plan.donor->first, plan.donor->second).cold);
}

// An earlier change: the miss cause and the state nearest to the prompt, and the tier that served this open.
template <class E>
void BatchSession<E>::ReportRestore(Request& owned, const OpenPlan& plan, const BatchRestore& hit) {
  owned.diag = hit.diag;
  if (hit.tokens) owned.diag.miss = "none";
  else if (!owned.diag.miss) owned.diag.miss = "unknown";
  // An earlier change: the open asks the slot tier first; the restore hook counts the host and disk tiers.
  const bool slot_served = plan.point || plan.donor || hit.slot || owned.frontier_copy;
  if (cache_.slot_served) cache_.slot_served(slot_served ? hit.tokens : 0);
  // Start plan B1a: what the open used, and the verdict against the best state of any tier.
  if (!cache_.ledger) return;
  const char* tier = "none";
  const char* kind = "none";
  if (hit.tokens) {
    if (plan.point) tier = "point", kind = plan.point_kind;
    else if (owned.frontier_copy) tier = "point", kind = "frontier";
    else if (hit.slot) tier = "slot", kind = "tail";
    else if (hit.tier == BatchCacheTier::Disk) tier = "disk", kind = hit.tail ? "tail" : "frontier";
    else tier = hit.shared ? "block" : "host", kind = hit.tail ? "tail" : "frontier";
  }
  owned.ledger_tiers = plan.ledger_tiers;
  owned.ledger = LedgerVerdict(plan.ledger_tiers, owned.options.ids.size(), hit.tokens, tier, kind);
  owned.ledger_set = true;
}

template <class E>
BatchEvent BatchSession<E>::DeferredOpenEvent(uint64_t id) const {
  const Request& state = *active_.at(id);
  BatchEvent opened{id, state.generation, {}, false, false, state.options.ids.size()};
  opened.slot_context = contexts_[size_t(state.slot)];
  opened.cached_tokens = state.cached;
  opened.forked = state.forked && state.options.crucible_confidence;
  opened.cache_miss = state.diag.miss;
  opened.closest_tokens = state.diag.shared;
  opened.closest_age_s = state.diag.age_s;
  opened.closest_outcome = state.diag.outcome;
  if (!state.options.images.empty()) opened.vision_slices = state.vision_slices;
  return opened;
}

// Binds the canonical per-slot runtime addons and the RoPE mode (Y2) on a reset slot, or on a resume of the same ones
// (a no-op), before any forward or restore.
template <class E>
void BatchSession<E>::BindSlotModes(int slot, const AddonSet& addons, RopeMode rope) {
  if constexpr (requires { engine_.SetStreamAddons(slot, addons); }) engine_.SetStreamAddons(slot, addons);
  if constexpr (requires { engine_.SetStreamAblate(slot, true); }) engine_.SetStreamAblate(slot, addons.ablate());
  if constexpr (requires { engine_.SetStreamLoop(slot, 0); }) engine_.SetStreamLoop(slot, addons.loop_passes());
  slot_addons_[size_t(slot)] = addons;
  SetSlotRope(slot, rope);
}

template <class E>
void BatchSession<E>::BindRequestImages(Request& owned) {
  if constexpr (requires { engine_.BindImages(engine_.ActiveSequence(), owned.options.images, size_t{0}, true); }) {
    const auto& request = owned.options;
    const auto images = BindVisionInputs(request.images, request.wire_tenant, request.cache_control, owned.cached);
    owned.vision = engine_.BindImages(engine_.ActiveSequence(), images, owned.cached, true);
    owned.vision_slices = engine_.VisionSlicesLeft(engine_.ActiveSequence());
  }
}

template <class E>
void BatchSession<E>::ReclaimLoopVictim(int victim) {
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

// Start plan B1a: the slots whose resident tail or one of whose points the disk holds (the durable hook). A slot
// counts once. A failed allocation in the hook counts the slot as not durable: a diagnostic never stops a turn.
template <class E>
int BatchSession<E>::SlotsDurable() {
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

// Y2, Way A count: the longest plain state of this YaRN request's conversation (its tenant before the mode) that a
// slot tail or the host cache holds for its prompt. The open cannot use it: a crossing prefills it again.
template <class E>
size_t BatchSession<E>::PlainStateTokens(const ServeRequest& request) const {
  if (request.cache_control != "auto") return 0;
  ServeRequest plain = request;
  plain.rope = RopeMode::Plain;
  plain.tenant = request.plain_tenant;
  const PromptMatches prompt = Matches(plain);
  size_t best = 0;
  for (int slot = 0; slot < slots_; ++slot)
    if (slot_rope_[size_t(slot)] == RopeMode::Plain && Resumable(slot, plain, prompt))
      best = std::max(best, resident_[size_t(slot)]->key.size());
  if (cache_.peek) best = std::max(best, cache_.peek(plain));
  return best;
}

template <class E>
std::vector<ImageSpanDesc> BatchSession<E>::ToImageSpanDescs(const std::vector<ImageInput>& imgs) {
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

// The rows of `donor` are those that a cold run of `request` would have: the same tokens, images, tenant, modes and
// expert route, and the same settings that place the prefill cuts.
template <class E>
bool BatchSession<E>::SamePromptRows(const ServeRequest& donor, const ServeRequest& request) {
  const bool same_experts = request.think_moe_top_k == donor.think_moe_top_k &&
                            request.think_moe_alpha_norm == donor.think_moe_alpha_norm;
  // With explicit native prefill, no row in either prompt used the private decode route.
  const bool native = request.NativePrompt() && donor.NativePrompt() && !request.spec && !donor.spec;
  return (same_experts || native) && request.ids == donor.ids && SameImages(request.images, donor.images) &&
         request.tenant == donor.tenant && request.wire_tenant == donor.wire_tenant && request.rope == donor.rope &&
         RequestAddons(request) == RequestAddons(donor) && request.cache_control == donor.cache_control &&
         request.shared_prefix_tokens == donor.shared_prefix_tokens && request.mtp_prefix == donor.mtp_prefix &&
         request.cache_breakpoints == donor.cache_breakpoints &&
         request.think_moe_end == donor.think_moe_end && request.think_moe_start == donor.think_moe_start &&
         request.crucible_confidence == donor.crucible_confidence && request.Initial() == donor.Initial();
}

// The request that sibling `state` can fork, or nullptr: it has its first token and has run no decode row.
template <class E>
const typename BatchSession<E>::Request* BatchSession<E>::ForkDonor(uint64_t from, const Request& state) const {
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
template <class E>
bool BatchSession<E>::OpenFork(uint64_t id, const ServeRequest& request, int slot, const AddonSet& addons,
                               const std::shared_ptr<Constraint>& grammar, uint64_t from) {
  if (generations_[size_t(slot)] == std::numeric_limits<uint64_t>::max()) return false;
  auto state = std::make_unique<Request>(id, slot, generations_[size_t(slot)] + 1, request, grammar);
  const Request* const donor = ForkDonor(from, *state);
  if (!donor || !kv_pool_->CanForkSlot(donor->slot, slot)) return false;
  return DeviceUpdate([&] {
    const double start = Clock();
    engine_.SelectStream(slot);
    const bool held = resident_[size_t(slot)].has_value();
    resident_[size_t(slot)].reset();
    if (held && cache_.release) cache_.release(slot, false);
    if (loop_pool_) {
      const auto bound = loop_pool_->BindSlot(slot, 0, false);
      if constexpr (requires { engine_.BindSlotLoopBanks(slot, bound.attached); })
        engine_.BindSlotLoopBanks(slot, bound.attached);
    }
    checkpoints_.Keep(slot, 0);
    if (cache_.overwrite) cache_.overwrite(slot);
    engine_.Reset();
    BindSlotModes(slot, addons, request.rope);
    if (!kv_pool_->ForkSlot(id, donor->slot, slot, state->generation)) {
      MarkSlotLoopIdle(slot);
      return false;
    }
    ++generations_[size_t(slot)];
    if (request.rope != RopeMode::Plain) ++rope_counters_.yarn_opens;
    Request& owned = *state;
    active_.emplace(id, std::move(state));
    owned.cached = owned.cursor = owned.options.ids.size();
    owned.cache_shared = owned.header_tried = true;
    owned.end_outputs = donor->fork_outputs;
    owned.forked = true;
    owned.tok_conf = donor->tok_conf;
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

template <class E>
std::vector<BatchEvent> BatchSession<E>::Append(uint64_t id, const ServeRequest& request) {
  SettlePrompt();
  RequireHealthy();
  Request& old = HeldRequest(id);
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
  // A penalty that counts the whole prompt goes on from the held request's history, which holds all but the new tokens.
  const auto suffix = std::span<const int>(request.ids).subspan(live + 1);
  const bool same_history =
      old.penalties.Active() && request.sampling.penalty_prompt < 0 && request.Penalized(request.sampling);
  if (same_history) old.penalties.PrepareExtend(suffix);
  auto state = std::make_unique<Request>(id, slot, generation, request, std::move(grammar),
                                         same_history ? std::optional(sampling::PenaltyHistory()) : std::nullopt);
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
    if (kv_pool_ && (old.options.NativePrompt() || request.tenant != old.options.tenant)) kv_pool_->StopSharing(slot);
    if (cache_.request) cache_.request(id);
    Request& owned = *state;
    if (same_history) {
      owned.penalties = std::move(old.penalties);
      owned.penalties.ExtendPrompt(suffix);
    }
    active_.at(id) = std::move(state);
    ExpectTail(owned);
    BindRequestImages(owned);  // its cached rows are the live ones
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
}  // namespace crucible
