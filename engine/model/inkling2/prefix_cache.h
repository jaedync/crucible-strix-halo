// Bounded LRU cache of whole conversation states, and the packed snapshot of the host state.
//
// The short-convolution rings hold only the last three rows, and the sliding KV rings only the last window. A snapshot
// is therefore valid at its own length and at no shorter one. Find returns a snapshot only when the prompt repeats all
// of its rows and has at least one more token, which gives the next logits.
#pragma once

#include "arena_plan.h"
#include "geometry.h"
#include "mtp_cpu_forward.h"
#include "state.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <list>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace crucible::inkling2 {

// One KV row. The route belongs to the key: a reply that thinking routed to another expert count has other rows than a
// native prefill of the same tokens.
struct Inkling2CacheRow {
  int token = 0;
  Inkling2Route route;
  constexpr bool operator==(const Inkling2CacheRow&) const = default;
};

template <class Snapshot>
class Inkling2PrefixCache {
 public:
  using Tenant = std::array<uint8_t, 32>;

  explicit Inkling2PrefixCache(size_t max_bytes = 0) : max_bytes_(max_bytes) {}

  size_t MaxBytes() const noexcept { return max_bytes_; }
  size_t UsedBytes() const noexcept { return used_bytes_; }
  size_t Size() const noexcept { return entries_.size(); }

  // The bytes that Put charges for a snapshot of the given size.
  static size_t EntryBytes(size_t snapshot_bytes, size_t rows) {
    return CheckedAddBytes(snapshot_bytes, CheckedMulBytes(rows, sizeof(Inkling2CacheRow)));
  }

  // The longest usable snapshot, or null. The pointer is valid until the next Put.
  const Snapshot* Find(const Tenant& tenant, std::span<const Inkling2CacheRow> prompt) {
    auto best = entries_.end();
    for (auto it = entries_.begin(); it != entries_.end(); ++it) {
      if (it->tenant != tenant || it->rows.size() >= prompt.size()) continue;
      if (best != entries_.end() && it->rows.size() <= best->rows.size()) continue;
      if (std::equal(it->rows.begin(), it->rows.end(), prompt.begin())) best = it;
    }
    if (best == entries_.end()) return nullptr;
    entries_.splice(entries_.begin(), entries_, best);
    return &best->snapshot;
  }

  // Stores make() as the newest entry and evicts the oldest entries first, so the total never passes MaxBytes. An equal
  // entry stays, unless the caller refreshes it or brings more draft rows. make returns nullopt when the device has no
  // memory for the snapshot. False: nothing was stored.
  template <class Make>
  bool Put(const Tenant& tenant, const std::vector<Inkling2CacheRow>& rows, size_t snapshot_bytes, int draft_rows,
           bool refresh, const Make& make) {
    if (max_bytes_ == 0 || rows.empty()) return false;
    const size_t bytes = EntryBytes(snapshot_bytes, rows.size());
    const auto same = std::find_if(entries_.begin(), entries_.end(),
                                   [&](const Entry& e) { return e.tenant == tenant && e.rows == rows; });
    if (same != entries_.end()) {
      if (!refresh && (draft_rows <= same->draft_rows || bytes > max_bytes_)) {
        entries_.splice(entries_.begin(), entries_, same);
        return false;
      }
      Erase(same);
    }
    if (bytes > max_bytes_) return false;
    while (used_bytes_ > max_bytes_ - bytes) Erase(std::prev(entries_.end()));
    std::optional<Snapshot> snapshot = make();
    if (!snapshot) return false;
    entries_.push_front(Entry{tenant, rows, std::move(*snapshot), bytes, draft_rows});
    used_bytes_ += bytes;
    return true;
  }

 private:
  struct Entry {
    Tenant tenant{};
    std::vector<Inkling2CacheRow> rows;
    Snapshot snapshot;
    size_t bytes = 0;
    int draft_rows = 0;
  };

  void Erase(typename std::list<Entry>::iterator it) {
    used_bytes_ -= it->bytes;
    entries_.erase(it);
  }

  size_t max_bytes_ = 0;
  size_t used_bytes_ = 0;
  std::list<Entry> entries_;  // Newest first.
};

// Calls visit(values) for the live rows of a host state in a fixed order. A slot with a ring shorter than the window
// has a context of that length, so a ring wraps only at the full window and row indices match between slots.
template <class Slots, class Visit>
void VisitLiveKv(Slots& slots, int pos, const Visit& visit) {
  for (auto& slot : slots) {
    const size_t values = size_t(std::min(pos, slot.capacity)) * size_t(slot.kv_dim);
    visit(std::span(slot.k).first(values));
    visit(std::span(slot.v).first(values));
  }
}

template <class State, class Visit>
void VisitLiveTarget(State& st, const Visit& visit) {
  VisitLiveKv(st.kv, st.pos, visit);
  for (auto* rings : {&st.conv_k, &st.conv_v, &st.conv_attn, &st.conv_mlp}) {
    for (auto& ring : *rings) visit(std::span(ring.buf));
  }
}

template <class State, class Visit>
void VisitLiveMtp(State& st, const Visit& visit) {
  VisitLiveKv(st.kv, st.pos, visit);
  visit(std::span(st.f_rnn));
}

struct Inkling2HostSnapshot {
  int pos = 0;
  int mtp_pos = 0;
  std::vector<float> values;

  static size_t Bytes(const Inkling2State& st, const Inkling2MtpState* mtp) {
    size_t count = 0;
    const auto add = [&](std::span<const float> live) { count = CheckedAddBytes(count, live.size()); };
    VisitLiveTarget(st, add);
    if (mtp && mtp->pos > 0) VisitLiveMtp(*mtp, add);
    return CheckedMulBytes(count, sizeof(float));
  }

  static Inkling2HostSnapshot Save(const Inkling2State& st, const Inkling2MtpState* mtp) {
    Inkling2HostSnapshot out;
    out.pos = st.pos;
    out.values.reserve(Bytes(st, mtp) / sizeof(float));
    const auto copy = [&](std::span<const float> live) {
      out.values.insert(out.values.end(), live.begin(), live.end());
    };
    VisitLiveTarget(st, copy);
    if (mtp && mtp->pos > 0) {
      out.mtp_pos = mtp->pos;
      VisitLiveMtp(*mtp, copy);
    }
    return out;
  }

  // A snapshot without draft rows leaves mtp empty. Its positions are relative, so the next pass can warm it from there.
  void Restore(Inkling2State& st, Inkling2MtpState* mtp) const {
    if (st.pos != 0 || pos > st.max_ctx || (mtp && mtp->pos != 0)) {
      throw std::logic_error("inkling2: a snapshot needs an empty state with enough context");
    }
    size_t offset = 0;
    const auto copy = [&](std::span<float> live) {
      if (live.size() > values.size() - offset) throw std::logic_error("inkling2: snapshot layout mismatch");
      std::copy_n(values.data() + offset, live.size(), live.data());
      offset += live.size();
    };
    st.pos = pos;
    VisitLiveTarget(st, copy);
    if (mtp && mtp_pos > 0) {
      mtp->pos = mtp_pos;
      VisitLiveMtp(*mtp, copy);
    }
  }
};

}  // namespace crucible::inkling2
