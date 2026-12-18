#pragma once
#include "backend.h"
#include "../model/nemochonk/model.h"
#include <algorithm>
#include <list>

namespace crucible::nemochonk {
// All slots share one LRU and one byte budget. A resident prefix, unlike a
// host checkpoint, can only be used in the idle slot that still owns its KV.
class PrefixCache {
  struct Entry {
    StateTenant tenant;
    std::vector<int> ids;
    std::unique_ptr<uint8_t[]> bytes;
    size_t charge;
  };
 public:
  struct Resident {
    StateTenant tenant{};
    std::vector<int> ids;
    bool host = false, live = false;
    size_t Match(const ffi::OpenRequest& r) const {
      return live && r.cache_control=="auto" && tenant==r.tenant && Matches(ids,r.ids) ? ids.size() : 0;
    }
    void Append(std::span<const int> tokens) {
      if (live) ids.insert(ids.end(),tokens.begin(),tokens.end());
    }
  };
  PrefixCache(Model& model, int mib, bool resume, bool draft)
      : model_(model), budget_(size_t(mib)<<20), resume_(resume), draft_(draft) {}
  size_t Bytes() const { return used_; }
  int Open(Resident& slot, const ffi::OpenRequest& r) {
    size_t match = slot.Match(r);
    if (r.cache_control == "auto") {
      auto best = entries_.end(), shared = entries_.end(), prefix = entries_.end();
      for (auto it=entries_.begin();it!=entries_.end();++it) {
        const size_t n = it->ids.size();
        const bool boundary = n==size_t(r.cache_prefix_tokens) || n==size_t(r.shared_prefix_tokens);
        if ((!boundary && n<=match) || it->tenant!=r.tenant || !Matches(it->ids,r.ids)) continue;
        if (n==size_t(r.shared_prefix_tokens)) shared = it;
        if (n==size_t(r.cache_prefix_tokens)) prefix = it;
        if (n>match) {
          best = it;
          match = n;
        }
      }
      if (best!=entries_.end()) {
        model_.Transfer(int(match),best->bytes.get(),true,draft_);
        entries_.splice(entries_.begin(),entries_,best);
      }
      // A live continuation still uses the system prefix. Keep it ahead of
      // the previous prompt when only two host checkpoints fit.
      if (prefix!=entries_.end()) entries_.splice(entries_.begin(),entries_,prefix);
      if (shared!=entries_.end()) entries_.splice(entries_.begin(),entries_,shared);
    }
    slot.host = budget_ && r.cache_control!="bypass";
    slot.live = resume_ && r.cache_control!="bypass";
    slot.tenant = r.tenant;
    slot.ids.clear();
    if (slot.live) slot.ids.assign(r.ids.begin(),r.ids.begin()+match);
    return int(match);
  }
  void Finish(const Resident& slot, size_t prompt) {
    if (slot.ids.size()>prompt) model_.FinishTail(std::span(slot.ids).subspan(prompt),int(prompt),draft_);
  }
  void Capture(const Resident& slot, std::span<const int> ids, bool refresh) {
    const size_t bytes = model_.SnapshotBytes(int(ids.size()),draft_);
    const size_t charge = bytes + ids.size_bytes() + sizeof(Entry);
    if (charge>budget_) return;
    for (auto it=entries_.begin();it!=entries_.end();++it) {
      if (it->tenant==slot.tenant && it->ids.size()==ids.size() && Matches(it->ids,ids)) {
        entries_.splice(entries_.begin(),entries_,it);
        if (refresh) model_.Transfer(int(ids.size()),it->bytes.get(),false,draft_);
        return;
      }
    }
    while (used_+charge>budget_) {
      used_ -= entries_.back().charge;
      entries_.pop_back();
    }
    auto data = std::make_unique_for_overwrite<uint8_t[]>(bytes);
    model_.Transfer(int(ids.size()),data.get(),false,draft_);
    entries_.push_front({slot.tenant,{ids.begin(),ids.end()},std::move(data),charge});
    used_ += charge;
  }
 private:
  static bool Matches(std::span<const int> prefix, std::span<const int> ids) {
    return prefix.size()<=ids.size() && std::equal(prefix.begin(),prefix.end(),ids.begin());
  }
  Model& model_;
  size_t budget_, used_ = 0;
  bool resume_, draft_;
  std::list<Entry> entries_;
};
}  // namespace crucible::nemochonk
