#pragma once
#include "backend.h"
#include "../model/nemochonk/model.h"
#include <algorithm>
#include <list>

namespace crucible::nemochonk {
// One session owns both the live slot and its host checkpoints. Exact ID comparison
// makes a collision impossible. The smallest real checkpoint is over 30 MiB.
class PrefixCache {
  struct Entry {
    StateTenant tenant;
    std::vector<int> ids;
    std::unique_ptr<uint8_t[]> bytes;
    size_t charge;
  };
 public:
  PrefixCache(Model& model, int mib, bool resume, bool draft)
      : model_(model), budget_(size_t(mib)<<20), resume_(resume), draft_(draft) {}
  bool Host() const { return enabled_ && budget_; }
  bool Live() const { return enabled_ && resume_; }
  size_t Bytes() const { return used_; }
  int Open(const ffi::OpenRequest& r) {
    enabled_ = r.cache_control != "bypass";
    size_t match = 0;
    if (r.cache_control == "auto") {
      if (Live() && tenant_ == r.tenant && Matches(live_,r.ids)) match = live_.size();
      auto best = entries_.end(), shared = entries_.end();
      for (auto it=entries_.begin();it!=entries_.end();++it) {
        const size_t n = it->ids.size();
        const bool boundary = n==size_t(r.cache_prefix_tokens);
        if ((!boundary && n<=match) || it->tenant!=r.tenant || !Matches(it->ids,r.ids)) continue;
        if (boundary) shared = it;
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
      if (shared!=entries_.end()) entries_.splice(entries_.begin(),entries_,shared);
    }
    tenant_ = r.tenant;
    live_.clear();
    if (Live()) live_.assign(r.ids.begin(),r.ids.begin()+match);
    return int(match);
  }
  void Append(std::span<const int> ids) {
    if (Live()) live_.insert(live_.end(),ids.begin(),ids.end());
  }
  void Finish(size_t prompt) {
    if (live_.size()>prompt) model_.FinishTail(std::span(live_).subspan(prompt),int(prompt),draft_);
  }
  void Capture(std::span<const int> ids, bool refresh) {
    const size_t bytes = model_.SnapshotBytes(int(ids.size()),draft_);
    const size_t charge = bytes + ids.size_bytes() + sizeof(Entry);
    if (charge>budget_) return;
    for (auto it=entries_.begin();it!=entries_.end();++it) {
      if (it->tenant==tenant_ && it->ids.size()==ids.size() && Matches(it->ids,ids)) {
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
    entries_.push_front({tenant_,{ids.begin(),ids.end()},std::move(data),charge});
    used_ += charge;
  }
 private:
  static bool Matches(std::span<const int> prefix, std::span<const int> ids) {
    return prefix.size()<=ids.size() && std::equal(prefix.begin(),prefix.end(),ids.begin());
  }
  Model& model_;
  size_t budget_, used_ = 0;
  bool resume_, draft_, enabled_ = false;
  StateTenant tenant_{};
  std::vector<int> live_;
  std::list<Entry> entries_;
};
}  // namespace crucible::nemochonk
