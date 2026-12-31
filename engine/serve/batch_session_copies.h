// BatchSession: the points that a request copies from another slot.
#pragma once
#include "batch_session.h"

namespace crucible {
// frontier-copy: the longest Frontier point of another slot that the host rule
// accepts for `request` (the lowest slot on a tie), when it is longer than the host state and this slot's own
// point. Rows below a Frontier point never change while its slot decodes, so a busy slot can give it. Only a point of
// the request's own tenant can be a donor.
template <class E>
std::optional<std::pair<int, int>> BatchSession<E>::Donor(int slot, const ServeRequest& request,
                                                          const PromptMatches& prompt,
                                                          std::span<const int> excluded) const {
  if (!cache_.frontier_copy || !cache_.peek || !cache_.restore || !FrontiersOn() || request.cache_control != "auto")
    return std::nullopt;
  const AddonSet addons = RequestAddons(request);
  const auto own = BestPoint(slot, request, prompt);
  size_t longest = std::max(cache_.peek(request), own ? checkpoints_.At(slot, *own).hist.size() : 0);
  std::optional<std::pair<int, int>> donor;
  for (int from = 0; from < slots_; ++from) {
    if (from == slot) continue;
    if (std::find(excluded.begin(), excluded.end(), from) != excluded.end()) continue;
    const auto best = BestPoint(from, request, prompt, [&](const SlotCheckpoint& point) {
      return point.addons == addons && point.kind == CheckpointKind::Frontier && cache_.frontier_fits(request, point);
    });
    if (best && checkpoints_.At(from, *best).hist.size() > longest)
      donor = {from, *best}, longest = checkpoints_.At(from, *best).hist.size();
  }
  return donor;
}

// Restores donor point (from, index) into `slot` with a slot-to-slot device copy (SlotCheckpointIO::CopyTo; no
// host stage). A copy hit confirms a speculative point, as a Frontier hit does.
template <class E>
BatchRestore BatchSession<E>::CopyFrontier(int slot, const ServeRequest& request, std::pair<int, int> donor) {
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

// Header point: the Pre point of another slot, `header_min_` rows or more, at most the
// shared header of `request`, that a cold prompt resumes from as it resumes from its own slot's point (PointFits).
// The longest wins, the lowest slot on a tie. The donor may be busy: the rows below its point never change.
template <class E>
std::optional<std::pair<int, int>> BatchSession<E>::HeaderDonor(const Request& state, int own,
                                                                const PromptMatches& prompt) const {
  const ServeRequest& request = state.options;
  if (!exact_resume_ || !header_min_ || !cache_.point_copy || !cache_.checkpoint_save || request.cache_control != "auto" ||
      !request.images.empty() || request.shared_prefix_tokens < int(header_min_))
    return std::nullopt;
  const AddonSet addons = RequestAddons(request);
  std::optional<std::pair<int, int>> donor;
  size_t longest = 0;
  for (int from = 0; from < slots_; ++from) {
    if (from == own) continue;
    const auto best = BestPoint(from, request, prompt, [&](const SlotCheckpoint& point) {
      return point.addons == addons && point.kind == CheckpointKind::Pre && point.replay == 0 &&
             point.hist.size() >= header_min_ && point.hist.size() <= size_t(request.shared_prefix_tokens) &&
             PointFits(request, prompt.Size(), point);
    });
    if (best && checkpoints_.At(from, *best).hist.size() > longest)
      donor = {from, *best}, longest = checkpoints_.At(from, *best).hist.size();
  }
  return donor;
}

// Runs in the first prefill command of a cold request, on its selected slot. The request then starts as an open
// that loaded the point from its own slot does (Open: core point, tail start), so its plan and its bits are the same.
template <class E>
void BatchSession<E>::HeaderCopy(Request& state, const PromptMatches& prompt) {
  const auto donor = HeaderDonor(state, state.slot, prompt);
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
template <class E>
std::optional<std::pair<int, int>> BatchSession<E>::TwinDonor(const Request& state,
                                                              const PromptMatches& prompt) const {
  const ServeRequest& request = state.options;
  if (!twin_ || !exact_resume_ || !cache_.point_copy || !cache_.checkpoint_save || request.cache_control != "auto" ||
      !request.images.empty())
    return std::nullopt;
  const AddonSet addons = RequestAddons(request);
  std::optional<std::pair<int, int>> donor;
  size_t longest = 0;
  for (int from = 0; from < slots_; ++from) {
    if (from == state.slot) continue;
    const auto best = BestPoint(from, request, prompt, [&](const SlotCheckpoint& point) {
      return point.addons == addons && point.cold &&
             (point.kind == CheckpointKind::End || point.kind == CheckpointKind::Pre) &&
             point.replay == 0 &&
             !(point.hist.size() == prompt.Size() && state.spec && !(point.outputs && point.outputs->carry)) &&
             PointFits(request, prompt.Size(), point);
    });
    if (best && checkpoints_.At(from, *best).hist.size() > longest)
      donor = {from, *best}, longest = checkpoints_.At(from, *best).hist.size();
  }
  return donor;
}

// Runs in the first prefill command of a cold request, on its selected slot (no prompt row ran). The request then
// starts as an open that loaded the point from its own slot does (Open: core point, tail start, an End resume with
// the point's outputs), so its plan and its bits are the same. Returns whether it copied a point. `donor`: TwinDonor's.
template <class E>
bool BatchSession<E>::TwinCopy(Request& state, std::optional<std::pair<int, int>> donor) {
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
  if (tokens != point.hist.size() ||
      (tokens == length && (!ResumesWhole(point) || (state.spec && !point.outputs->carry))))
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
template <class E>
bool BatchSession<E>::SharedFrontierCopy(Request& state, size_t over, const PromptMatches& prompt) {
  const ServeRequest& request = state.options;
  if (!twin_ || !exact_resume_ || !request.images.empty()) return false;
  const auto donor = Donor(state.slot, request, prompt);
  if (!donor) return false;
  const SlotCheckpoint& point = checkpoints_.At(donor->first, donor->second);
  const size_t tokens = point.hist.size();
  // Only the state that a cold prefill of these rows gives (a donor that began on a session tail gives none).
  if (!point.cold || point.addons != RequestAddons(request) || tokens <= over) return false;
  if (const auto header = HeaderDonor(state, state.slot, prompt);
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
}  // namespace crucible
