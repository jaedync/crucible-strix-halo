// One target mask per causal row, including the bonus row. A rejected draft makes the suffix unreachable.
#pragma once
#include "constraint.h"
#include "draft_stop.h"
#include <cstring>

namespace crucible {
inline constexpr int kSparseLegalLimit = 4096;

struct ConstraintRow {
  std::vector<uint32_t> mask;
  std::vector<int> ids;  // Ascending global IDs for complete, small supports only.
  std::vector<float> values;
  bool skipped = false;

  bool Forced() const { return ids.size() == 1; }
};

inline ConstraintRow LegalRow(Constraint& c) {
  ConstraintRow row;
  c.FillMask(row.mask);
  // Test 256 IDs at once. Bit counts do not depend on byte order. Enumerate the
  // original 32-bit words below to preserve global ID order on every host.
  constexpr size_t block = 8;
  const size_t n = row.mask.size();
  size_t first = n, last = 0;
  int count = 0;
  for (size_t i = 0; i < n; i += block) {
    uint64_t bits[4]{};
    if (i + block <= n) std::memcpy(bits, row.mask.data() + i, sizeof(bits));
    else std::memcpy(bits, row.mask.data() + i, (n - i) * sizeof(uint32_t));
    if (!(bits[0] | bits[1] | bits[2] | bits[3])) continue;
    first = std::min(first, i);
    last = std::min(n, i + block);
    for (uint64_t word : bits) count += __builtin_popcountll(word);
    if (count > kSparseLegalLimit) return row;
  }
  row.ids.reserve(size_t(count));
  for (size_t i = first; i < last; ++i)
    for (uint32_t bits = row.mask[i]; bits; bits &= bits - 1)
      row.ids.push_back(int(i * 32) + __builtin_ctz(bits));
  return row;
}

// Only a singleton token mask determines a continuation. Never retokenize a common byte prefix.
// Leave stop IDs as the final target, not as inputs to a redundant row after termination.
inline std::vector<ConstraintRow> PlanConstraint(Constraint& c, std::vector<int>& drafts, int room,
                                                 std::span<const int> stops, ConstraintRow first = {}) {
  const int cap = std::clamp(room, 0, kConstraintRollback);
  std::vector<ConstraintRow> rows;
  std::vector<int> prefix;
  rows.reserve(size_t(cap) + 1);
  prefix.reserve(size_t(cap));
  struct Restore {
    Constraint& c;
    int accepted = 0;
    ~Restore() { c.Rollback(accepted); }
  } restore{c};
  size_t kept = 0;
  for (;;) {
    auto& row = rows.emplace_back(rows.empty() && !first.mask.empty() ? std::move(first) : LegalRow(c));
    if (restore.accepted == cap || c.Terminated()) break;
    const bool matches = kept == prefix.size() && kept < drafts.size() && MaskAllows(row.mask, drafts[kept]);
    if (!matches && !row.Forced()) break;
    const int token = matches ? drafts[kept] : row.ids.front();
    if (token == c.StopToken() || IsStopToken(stops, token) || !c.Accept(token)) break;
    ++restore.accepted;
    if (c.Terminated()) break;
    prefix.push_back(token);
    if (matches) ++kept;
  }
  c.counts.cut_drafts += long(drafts.size() - kept);
  drafts = std::move(prefix);
  return rows;
}

// The complete legal support permits all penalties, including promotions. Preserve ID order for
// an unrestricted nucleus sum and rank order for top-k, even when k exceeds the legal count.
inline std::optional<int> DrawLegal(const ConstraintRow& row, const sampling::Options& o,
                                    const sampling::PenaltyHistory& history, uint64_t position) {
  if (row.ids.empty() || (o.Penalized() && !history.Active()) ||
      !o.Error(std::numeric_limits<int>::max()).empty()) return std::nullopt;
  if (row.skipped && row.Forced()) return row.ids.front();
  if (row.values.size() != row.ids.size() ||
      !std::all_of(row.values.begin(), row.values.end(), [](float v) { return std::isfinite(v); }))
    return std::nullopt;
  std::span<const float> values = row.values;
  std::vector<float> adjusted;
  if (o.Penalized()) {
    adjusted = row.values;
    history.Apply(adjusted, o, row.ids);
    values = adjusted;
  }
  // ChooseKeyed may normalize an unfiltered race over the full vocabulary first. Rebuild on close rates.
  if (o.temperature > 0 && !o.top_k && o.top_p == 1 && o.min_p == 0)
    return sampling::SparseRace(values, o, position, row.ids, *std::max_element(values.begin(), values.end()));
  return sampling::FromLogits(values, o, row.ids).KeyedSample(o.seed, position);
}

// Every history-dependent increase is confined to a listed ID. Include future draft IDs as a
// superset for all rows; the host applies only the penalties of the matched prefix.
inline std::vector<uint32_t> PromotionMask(const sampling::PenaltyHistory& history, std::span<const int> drafts,
                                           int vocab, bool include_prompt) {
  std::vector<uint32_t> required((size_t(vocab) + 31) / 32);
  const auto add = [&](int id) {
    if (id < 0 || id >= vocab) throw std::logic_error("penalty ID outside the target vocabulary");
    required[size_t(id) / 32] |= 1u << (id % 32);
  };
  for (int id : history.ListedTokens())
    if (history.Count(id) || (include_prompt && history.InPrompt(id))) add(id);
  for (int id : drafts) add(id);
  return required;
}

namespace sampling {
inline bool MayPromote(const Options& o) {
  return o.presence_penalty < 0 || o.frequency_penalty < 0 || o.repetition_penalty < 1;
}

// If every legal ID that can rise is present, all omitted values stay strictly below
// the raw cutoff. Recheck coverage here, not just the device flag, before using that bound.
inline std::optional<int> DrawCovered(const ShortlistPacket& packet, Options o, const PenaltyHistory& history,
                                       std::span<const uint32_t> mask, uint64_t position) {
  if (!history.Active() || !o.Error(std::numeric_limits<int>::max()).empty() || packet.invalid ||
      packet.count < 1 || packet.count > kShortlistCapacity) return std::nullopt;
  std::vector<uint32_t> covered(mask.size());
  ShortlistPacket adjusted{};
  adjusted.count = packet.count;
  adjusted.cutoff = packet.cutoff;
  for (int i = 0; i < packet.count; ++i) {
    const auto [id, v] = packet.items[i];
    if (!MaskAllows(mask, id)) return std::nullopt;
    covered[size_t(id) / 32] |= 1u << (id % 32);
    adjusted.items[i] = {id, history.Listed(id) ? history.Penalize(v, id, o) : v};
  }
  for (int id : history.ListedTokens()) {
    if (!history.Count(id) && !(o.repetition_penalty < 1 && history.InPrompt(id))) continue;
    if (MaskAllows(mask, id) && !MaskAllows(covered, id)) return std::nullopt;
  }
  o.presence_penalty = o.frequency_penalty = o.dry_multiplier = 0;
  o.repetition_penalty = 1;
  if (auto dist = VerifyShortlistPacket(adjusted, o, history)) return dist->KeyedSample(o.seed, position);
  return std::nullopt;
}

// The GPU includes all boundary ties. A greedy draw is a top-1 certificate with the same tie rule.
inline std::optional<int> DrawMaskedPacket(const ShortlistPacket& packet, const Options& o,
                                           const PenaltyHistory& history, std::span<const uint32_t> mask,
                                           uint64_t position) {
  if (packet.invalid || packet.count < 1 || packet.count > kShortlistCapacity) return std::nullopt;
  for (int i = 0; i < packet.count; ++i)
    if (!MaskAllows(mask, packet.items[i].token)) return std::nullopt;
  Options request = o;
  if (request.temperature == 0) {
    request.temperature = 1;
    request.top_k = 1;
  }
  if (MayPromote(request)) return DrawCovered(packet, request, history, mask, position);
  if (auto distribution = VerifyShortlistPacket(packet, request, history))
    return distribution->KeyedSample(o.seed, position);
  return std::nullopt;
}
}  // namespace sampling
}  // namespace crucible
