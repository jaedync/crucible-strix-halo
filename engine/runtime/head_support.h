// Certify the complete filtered support or request the original, unmodified head row.
#pragma once

#include "../exl3/head_support.h"
#include "constraint.h"

namespace crucible::sampling {

inline bool CanScreenSupport(const Options& o) {
  return o.temperature >= 0x1p-20 && o.temperature <= 0x1p20 && (o.top_k > 0 || o.top_p < 1 || o.min_p > 0) &&
         o.presence_penalty >= 0 && o.frequency_penalty >= 0 && o.repetition_penalty >= 1 && o.dry_multiplier >= 0;
}

// DeepSeek returns packed rows on the host. Retain the reference logits so that
// an overflow or an uncertain mass interval can use the original sampler.
inline HeadSupport ScreenHostHead(std::span<const float> logits, double temperature) {
  HeadSupport p{};
  p.temperature = temperature;
  p.peak = -std::numeric_limits<float>::infinity();
  for (float value : logits) {
    if (!(value < std::numeric_limits<float>::infinity())) {
      p.invalid = 1;
      return p;
    }
    p.peak = std::max(p.peak, value);
  }
  if (!std::isfinite(p.peak) || !(temperature > 0 && std::isfinite(temperature))) return p;
  const double inverse = 1 / temperature;
  for (size_t id = 0; id < logits.size(); ++id) {
    const double gap = (double(p.peak) - logits[id]) * inverse;
    if (gap < kSupportGap) {
      const unsigned slot = p.count++;
      if (slot == kSupportCapacity) return p;
      p.items[slot] = {int(id), logits[id]};
    } else if (gap < kSupportEnd) {
      p.tail[0] += SupportTailWeight(gap);
    }
  }
  return p;
}

// The staging buffer is live until the next device transfer. Lazily inspect
// only the accepted prefix and reuse the same scores on a failed certificate.
struct HostHeadRows {
  std::span<const float> logits;
  int width;
  double temperature;
  size_t size() const { return logits.size() / width; }
  bool empty() const { return logits.empty(); }
  std::span<const float> Row(size_t i) const { return logits.subspan(i * width, width); }
  HeadSupport operator[](size_t i) const { return ScreenHostHead(Row(i), temperature); }
  HeadSupport front() const { return (*this)[0]; }
};

inline std::optional<Distribution> VerifyHeadSupport(const HeadSupport& p, int vocab, const Options& o,
                                                      const PenaltyHistory& history,
                                                      std::span<const uint32_t> mask = {}) {
  if (vocab < 1 || vocab > 262144 || p.temperature != o.temperature || !CanScreenSupport(o) ||
      !o.Error(vocab).empty() || (o.Penalized() && !history.Active()) || p.invalid || !p.count ||
      p.count > kSupportCapacity || !std::isfinite(p.peak)) return std::nullopt;
  bool has_peak = false;
  std::array<int, kSupportCapacity> ids;
  std::vector<Candidate> high;
  high.reserve(p.count);
  for (unsigned i = 0; i < p.count; ++i) {
    const auto [id, raw] = p.items[i];
    if (id < 0 || id >= vocab || !std::isfinite(raw) || raw > p.peak) return std::nullopt;
    ids[i] = id;
    has_peak |= raw == p.peak;
    if (!mask.empty() && !MaskAllows(mask, id)) continue;
    const float value = o.Penalized() && history.Listed(id) ? history.Penalize(raw, id, o) : raw;
    high.push_back({id, value});
  }
  if (!has_peak || high.empty()) return std::nullopt;
  const auto end = ids.begin() + p.count;
  std::sort(ids.begin(), end);
  if (std::adjacent_find(ids.begin(), end) != end) return std::nullopt;
  const double peak = std::min_element(high.begin(), high.end(), Higher)->value;
  const double shift = (p.peak - peak) / o.temperature;
  constexpr double slack = 1e-8;  // Includes two differently ordered sums over <= 262144 terms.
  if (!(shift >= 0 && shift < kSupportGap - slack)) return std::nullopt;
  if (o.top_k > 0) {
    if (high.size() < size_t(o.top_k)) return std::nullopt;
    std::sort(high.begin(), high.end(), Higher);
    high.resize(size_t(o.top_k));
    if ((p.peak - high.back().value) / o.temperature >= kSupportGap - slack) return std::nullopt;
    return FromCandidates(std::move(high), o, true);
  }
  const double omitted = std::exp(shift - kSupportGap) * (1 + slack);
  if (o.top_p == 1) {
    if (o.min_p <= omitted) return std::nullopt;
    return FromCandidates(std::move(high), o);
  }
  double sum = 0, tail = 0;
  for (auto& item : high) {
    item.value = std::exp((item.value - peak) / o.temperature);
    sum += item.value;
  }
  for (const double mass : p.tail) {
    if (!(mass >= 0)) return std::nullopt;
    tail += mass;
  }
  // Penalties can only decrease omitted logits. A grammar may reject all of them.
  const double lo = sum + (o.Penalized() || !mask.empty() ? 0 : tail);
  const double hi = sum + (tail + vocab * std::exp(-kSupportEnd)) * std::exp(shift);
  return CertifiedDistribution(std::move(high), lo * (1 - slack), hi * (1 + slack), o, omitted);
}

// The mask must reflect this position, including any accepted tool delimiter.
// A failed certificate leaves the grammar untouched for the full-row draw.
inline std::optional<int> TryHeadDraw(const HeadSupport& p, int vocab, const Options& o,
                                      const PenaltyHistory& history, uint64_t position, Constraint* grammar) {
  if (p.temperature != o.temperature || !CanScreenSupport(o)) return std::nullopt;
  std::vector<uint32_t> mask;
  if (grammar && !grammar->Free()) grammar->FillMask(mask);
  const auto dist = VerifyHeadSupport(p, vocab, o, history, mask);
  if (!dist) return std::nullopt;
  const int token = dist->KeyedSample(o.seed, position);
  if (grammar && !grammar->Accept(token)) return std::nullopt;
  return token;
}

// Later rows see only matched drafts. A phase change can invalidate the packet,
// not the underlying native logits, which remain live for the whole walk.
template <class Packets, class CopyRow>
std::vector<int> MatchHeadRows(const Packets& packets, std::span<const int> input,
                               std::span<const int> greedy, int vocab, const Options& base, const Phases& phases,
                               Phase phase, uint64_t next, PenaltyHistory& history, Constraint* grammar,
                               CopyRow&& copy_row) {
  if (input.empty() || packets.size() != input.size() || greedy.size() < input.size())
    throw std::invalid_argument("incorrect head support span");
  ProvisionalTokens prefix(history);
  std::vector<int> out;
  const auto draw = [&](int row, int offset) {
    const auto& o = phases.Active(base, phase);
    const uint64_t pos = next + offset;
    if (auto tok = TryHeadDraw(packets[row], vocab, o, history, pos, grammar)) return *tok;
    const auto full = [&] {
      if constexpr (requires { packets.Row(row); }) return packets.Row(row);
      else return copy_row(row);
    };
    if (!grammar) return o.HostDraw() ? Draw(full(), o, history, pos) : greedy[row];
    if (o.Penalized()) return ChoosePenalized(*grammar, full(), o, history, pos);
    if (o.temperature > 0) return ChooseKeyed(*grammar, full(), o, o.seed, pos);
    return ChooseGreedy(*grammar, greedy[row], [&] { return copy_row(row); });
  };
  dflash::Walk(dflash::Linear{input.subspan(1)}, draw, [&](int token, bool matched) {
    out.push_back(token);
    if (grammar && (token == grammar->StopToken() || grammar->Terminated() || grammar->DeadEnd())) return true;
    if (matched) {
      prefix.Add(token);
      phase = phases.Next(phase, token);
    }
    return false;
  });
  return out;
}

}  // namespace crucible::sampling
