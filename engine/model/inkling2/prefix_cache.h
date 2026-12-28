// Bounded cache of whole conversation states, and the packed snapshot of the host state.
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
#include <limits>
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

  // Stores make() as the newest entry and evicts in the order of Victim first, so the total never passes MaxBytes. An
  // equal entry stays, unless the caller refreshes it or brings more draft rows. make returns nullopt when the device has
  // no memory for the snapshot. prompt_rows: the rows of the request's prompt. The others are its reply. False: nothing
  // was stored.
  template <class Make>
  bool Put(const Tenant& tenant, const std::vector<Inkling2CacheRow>& rows, size_t snapshot_bytes, int draft_rows,
           bool refresh, const Make& make, size_t prompt_rows = std::numeric_limits<size_t>::max()) {
    if (max_bytes_ == 0 || rows.empty()) return false;
    const size_t bytes = EntryBytes(snapshot_bytes, rows.size());
    Text text{tenant, rows, std::min(prompt_rows, rows.size()), draft_rows};
    text.repeats = RepeatsReplies(text);
    const auto same = std::find_if(entries_.begin(), entries_.end(),
                                   [&](const Entry& e) { return e.tenant == tenant && e.rows == rows; });
    if (same != entries_.end()) {
      text.repeats = same->repeats = same->repeats || text.repeats;
      text.requests = ++same->requests;
      if (!refresh && (draft_rows <= same->draft_rows || bytes > max_bytes_)) {
        entries_.splice(entries_.begin(), entries_, same);
        return false;
      }
      Erase(same);
    } else if (IsStoredStart(text)) {
      ++text.requests;  // The conversation that went on from here came first, and this one is new or went back.
    }
    if (bytes > max_bytes_) return false;
    while (used_bytes_ > max_bytes_ - bytes) Erase(Victim(text));
    std::optional<Snapshot> snapshot = make();
    if (!snapshot) return false;
    entries_.push_front(
        Entry{tenant, rows, std::move(*snapshot), bytes, text.prompt_rows, draft_rows, text.repeats, text.requests});
    used_bytes_ += bytes;
    return true;
  }

 private:
  struct Entry {
    Tenant tenant{};
    std::vector<Inkling2CacheRow> rows;
    Snapshot snapshot;
    size_t bytes = 0;
    size_t prompt_rows = 0;
    int draft_rows = 0;
    bool repeats = false;
    size_t requests = 1;
  };
  using Rows = std::span<const Inkling2CacheRow>;
  // The text of an entry, stored or incoming.
  struct Text {
    const Tenant& tenant;
    Rows rows;
    size_t prompt_rows = 0;  // More rows than these are a reply.
    int draft_rows = 0;
    bool repeats = false;  // This client sends its replies back.
    size_t requests = 1;   // The requests that ended a prompt or a reply here. Two conversations can have the same start.

    // The rows that the next prompt of this client starts with, as far as the cache knows. Many clients do not send the
    // reasoning back, and then the next prompt continues the prompt but not the reply.
    Rows Sent() const { return repeats ? rows : rows.first(prompt_rows); }
    bool IsReply() const { return rows.size() > prompt_rows; }
  };
  static Text TextOf(const Entry& e) { return {e.tenant, e.rows, e.prompt_rows, e.draft_rows, e.repeats, e.requests}; }
  static size_t EqualRows(Rows a, Rows b) {
    return size_t(std::ranges::mismatch(a, b).in1 - a.begin());
  }

  bool IsStoredStart(const Text& text) const {
    return std::any_of(entries_.begin(), entries_.end(), [&](const Entry& e) {
      return e.tenant == text.tenant && e.rows.size() > text.rows.size() &&
             EqualRows(e.rows, text.rows) == text.rows.size();
    });
  }

  // A prompt that continues a stored reply shows it. The reply to that prompt inherits it.
  bool RepeatsReplies(const Text& text) const {
    return std::any_of(entries_.begin(), entries_.end(), [&](const Entry& entry) {
      const Text e = TextOf(entry);
      const bool shows = e.IsReply() || (e.repeats && text.IsReply() && e.rows.size() == text.prompt_rows);
      return shows && e.tenant == text.tenant && EqualRows(e.rows, text.rows.first(text.prompt_rows)) == e.rows.size();
    });
  }

  // Each entry is a full copy, so the one that costs least to lose leaves first. Pure LRU gives each turn of a busy
  // conversation the only entry of an idle one.
  enum class Loss : uint8_t {
    kNone,   // Its client went on: a longer entry continues the whole text, or the next prompt came without this reply.
    kReply,  // The entry of the prompt is stored too. A miss computes the reply again.
    kTwice,  // Two requests had this text and one conversation went on. The other request was a retry or another one.
    kText,   // The end of a text, or a start that two texts share.
  };
  Loss LossOf(const Text& e, const Text& incoming) const {
    std::optional<Inkling2CacheRow> next;
    bool forks = false, dropped = false, has_prompt = false;
    const auto see = [&](const Text& other) {
      if (other.tenant != e.tenant) return;
      const size_t common = EqualRows(other.rows, e.rows);
      const Rows sent = other.Sent();
      const size_t equal = std::min(common, sent.size());
      if (equal == e.rows.size() && equal < sent.size() && other.draft_rows >= e.draft_rows) {
        forks |= next && *next != sent[equal];
        next = sent[equal];
      }
      // A client that sends its replies back and has another reply here is another conversation.
      dropped |= !other.repeats && equal >= e.Sent().size() && equal < std::min(sent.size(), e.rows.size());
      has_prompt |= other.rows.size() == e.prompt_rows && common == e.prompt_rows;
    };
    see(incoming);
    for (const Entry& other : entries_) see(TextOf(other));
    if (dropped || (next && !forks && e.requests == 1)) return Loss::kNone;
    if (e.IsReply() && has_prompt) return Loss::kReply;
    return next && !forks ? Loss::kTwice : Loss::kText;
  }
  // Of equal losses, the least recently used entry leaves. The incoming entry counts as stored.
  typename std::list<Entry>::iterator Victim(const Text& incoming) {
    auto victim = std::prev(entries_.end());
    Loss least = LossOf(TextOf(*victim), incoming);
    for (auto it = victim; least != Loss::kNone && it != entries_.begin();) {
      const Loss loss = LossOf(TextOf(*--it), incoming);
      if (loss < least) victim = it, least = loss;
    }
    return victim;
  }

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
