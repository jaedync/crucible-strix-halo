// SPDX-License-Identifier: Apache-2.0
// Per-slot GLM-5.3-Flash MTP state machine, warm mask, draft budget, and pre-token commit helpers.
// Pure-host (zero HIP dependency): shared by engine/ffi/glm5next_ffi.hip and host ASan/UBSan tests.
#pragma once

#include "../model/glm5next/config.h"
#include "../model/glm5next/draft_chain.h"
#include "../model/glm5next/kv_pool_layout.h"
#include "glm5next_backend.h"
#include "glm5next_drafting.h"
#include "glm5next_paged_kv.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <span>
#include <utility>
#include <vector>

namespace crucible::ffi::glm5next {

enum class MtpState : uint8_t {
  Disabled = 0,
  Synced = 1,
  DraftDirty = 2,
  Reconciling = 3,
};

struct SlotMtpState {
  MtpState state = MtpState::Disabled;

  explicit constexpr SlotMtpState(bool enabled = false) noexcept
      : state(enabled ? MtpState::Synced : MtpState::Disabled) {}

  constexpr MtpState State() const noexcept { return state; }
  constexpr bool Enabled() const noexcept { return state != MtpState::Disabled; }
  constexpr bool ShouldWarm() const noexcept { return state == MtpState::Synced; }
  constexpr uint8_t WarmFlag() const noexcept { return ShouldWarm() ? uint8_t(1) : uint8_t(0); }

  constexpr int InitialWarmedPos(size_t matched_tokens) const noexcept {
    return (Enabled() && matched_tokens > 0) ? static_cast<int>(matched_tokens - 1) : 0;
  }

  constexpr bool NeedsPreWarm(int saved_pos, int mtp_warmed_pos) const noexcept {
    return ShouldWarm() && saved_pos > 0 && mtp_warmed_pos <= saved_pos - 1;
  }

  constexpr void BeginDraft() noexcept {
    if (state == MtpState::Synced) state = MtpState::DraftDirty;
  }

  constexpr void CancelDraft() noexcept {
    if (state == MtpState::DraftDirty) state = MtpState::Synced;
  }

  constexpr void BeginReconcile() noexcept {
    if (Enabled()) state = MtpState::Reconciling;
  }

  constexpr void MarkSynced() noexcept {
    if (Enabled()) state = MtpState::Synced;
  }

  constexpr bool IsSyncedForCache(int pos, int mtp_warmed_pos) const noexcept {
    if (!Enabled()) return true;
    return state == MtpState::Synced && mtp_warmed_pos + 1 >= pos;
  }

  constexpr int ShareableWrittenTokens(int pos, int mtp_warmed_pos) const noexcept {
    if (!Enabled()) return pos;
    if (state != MtpState::Synced) return 0;
    return std::min(pos, mtp_warmed_pos + 1);
  }
};

struct WarmMaskSummary {
  bool any = false;
  bool all = false;
};

template <class SlotMtpFn>
inline std::vector<uint8_t> BuildMtpWarmMask(std::span<const uint64_t> ids, SlotMtpFn&& slot_mtp) {
  std::vector<uint8_t> mask;
  mask.reserve(ids.size());
  for (uint64_t id : ids) mask.push_back(slot_mtp(id).WarmFlag());
  return mask;
}

inline WarmMaskSummary SummarizeWarmMask(std::span<const uint8_t> mask) noexcept {
  if (mask.empty()) return {};
  bool any = false;
  bool all = true;
  for (uint8_t v : mask) {
    if (v != 0) any = true;
    else all = false;
  }
  return {any, all};
}

struct CloseCachePolicy {
  bool keep_in_cache = false;
  bool capture_ckpt = false;
};

inline constexpr CloseCachePolicy ResolveCloseCachePolicy(bool poisoned, bool can_cache) noexcept {
  return {/*keep_in_cache=*/!poisoned && can_cache, /*capture_ckpt=*/!poisoned};
}

template <class CanonicalizeFn, class CaptureFn, class MetricsFn, class ReleaseSeqFn, class ReleaseSlotFn>
inline void ExecuteFinishRequest(bool poisoned, bool keep_in_cache, bool capture_ckpt, bool has_written_tokens,
                                 bool can_capture_ckpt, CanonicalizeFn&& canonicalize, CaptureFn&& capture,
                                 MetricsFn&& update_metrics, ReleaseSeqFn&& release_seq,
                                 ReleaseSlotFn&& release_slot) {
  const bool safe_keep = !poisoned && keep_in_cache;
  const bool safe_ckpt = !poisoned && capture_ckpt;
  if (safe_keep && has_written_tokens) {
    canonicalize();
    if (safe_ckpt && can_capture_ckpt) capture();
  }
  update_metrics();
  release_seq(safe_keep);
  release_slot();
}

template <class ClearLogitsFn, class PrepareFn>
inline void GuardPrepareDecodeSlots(bool& poisoned, ClearLogitsFn&& clear_logits, PrepareFn&& prepare_fn) {
  try {
    prepare_fn();
  } catch (...) {
    clear_logits();
    poisoned = true;
    throw;
  }
}

struct SurvivingCommitItem {
  uint64_t req_id = 0;
  size_t caller_order = 0;
  std::vector<int> committed_tokens;
  Events staged_events;
};

// Commits all surviving decode/verify tokens in ascending admit_order BEFORE emitting CRUCIBLE_EVENT_TOKEN
// for surviving peers, so any LIFO-preempted or self-paused peer emits ONLY kEventPaused (zero token-before-pause
// mismatch), while preserving Batch-v1 invariant C1 (TOKEN before DONE pool_limit:true) on SingleSessionCeiling.
template <class IsLiveFn, class AdmitOrderFn, class CommitFn, class OnCeilingFn, class OnOkFn>
inline void CommitSurvivingTokensOrdered(std::vector<SurvivingCommitItem>& items, Events& out, IsLiveFn&& is_live,
                                         AdmitOrderFn&& admit_order, CommitFn&& commit_fn, OnCeilingFn&& on_ceiling,
                                         OnOkFn&& on_ok) {
  if (items.empty()) return;
  std::sort(items.begin(), items.end(), [&](const SurvivingCommitItem& a, const SurvivingCommitItem& b) {
    const uint64_t oa = is_live(a.req_id) ? admit_order(a.req_id) : std::numeric_limits<uint64_t>::max();
    const uint64_t ob = is_live(b.req_id) ? admit_order(b.req_id) : std::numeric_limits<uint64_t>::max();
    return oa < ob;
  });
  std::vector<SurvivingCommitItem*> ok_items;
  ok_items.reserve(items.size());
  for (auto& item : items) {
    if (!is_live(item.req_id)) continue;
    const auto outcome = commit_fn(item.req_id, item.committed_tokens);
    if (outcome == Glm5NextPagedKvManager::CommitOutcome::SelfPaused || !is_live(item.req_id)) continue;
    if (outcome == Glm5NextPagedKvManager::CommitOutcome::SingleSessionCeiling) {
      out.insert(out.end(), std::make_move_iterator(item.staged_events.begin()),
                 std::make_move_iterator(item.staged_events.end()));
      on_ceiling(item.req_id, out);
    } else if (outcome == Glm5NextPagedKvManager::CommitOutcome::Ok) {
      on_ok(item.req_id, item.committed_tokens.size());
      ok_items.push_back(&item);
    }
  }
  std::sort(ok_items.begin(), ok_items.end(), [](const SurvivingCommitItem* a, const SurvivingCommitItem* b) {
    return a->caller_order < b->caller_order;
  });
  for (SurvivingCommitItem* item : ok_items) {
    if (!is_live(item->req_id)) continue;
    out.insert(out.end(), std::make_move_iterator(item->staged_events.begin()),
               std::make_move_iterator(item->staged_events.end()));
  }
}

struct SlotDraftCaps {
  int eff_room = 0;
  int k_cap = 0;
  int k_copy_cap = 0;
};

inline SlotDraftCaps ComputeSlotDraftCaps(int req_spec, int req_lookup, int remaining, int max_ctx, int pos,
                                          bool can_cache, bool has_spill_store, bool pool_tight,
                                          int page_remaining, int per_slot_ws, int max_copy_ws) noexcept {
  const int room_ctx = max_ctx - pos;
  const int page_room = pool_tight ? std::max(1, page_remaining) : room_ctx;
  int eff_room = std::min({room_ctx, page_room, int(crucible::glm5next::kGlm5NextKvPageTokens)});
  if (can_cache && has_spill_store) eff_room = std::min(eff_room, 512 - pos % 512);
  const int k_cap = std::min({req_spec, crucible::glm5next::Glm5NextAdaptiveDraftState::kMaxDepth, remaining - 1,
                              eff_room - 1, per_slot_ws});
  const int k_copy_cap = std::min({req_lookup, max_copy_ws, remaining - 1, eff_room - 1});
  return {eff_room, k_cap, k_copy_cap};
}

template <class IsStopFn>
inline std::vector<int> PruneDraftChain(std::span<const int> chain_tokens, std::span<float> chain_probs, int k_limit,
                                        int batch_size, int vocab, bool exact_mode, DraftFeedback& feedback,
                                        crucible::glm5next::Glm5NextAdaptiveDraftState& adaptive,
                                        IsStopFn&& is_stop) {
  const int avail_raw = std::min(k_limit, static_cast<int>(chain_tokens.size()));
  if (!exact_mode) feedback.Calibrate(chain_probs, adaptive);
  const int conf_keep = exact_mode ? avail_raw : adaptive.PruneByConfidence(chain_probs.data(), avail_raw, batch_size);
  std::vector<int> drafts;
  drafts.reserve(static_cast<size_t>(std::max(0, conf_keep)));
  for (int j = 0; j < conf_keep; ++j) {
    const int d = chain_tokens[static_cast<size_t>(j)];
    if (d < 0 || d >= vocab || is_stop(d)) break;
    drafts.push_back(d);
  }
  return drafts;
}

}  // namespace crucible::ffi::glm5next
