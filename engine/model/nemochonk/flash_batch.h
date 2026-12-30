// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "flash_schema.h"
#include "model.h"

namespace crucible::nemochonk::flash {
// Only proposals change with load. The target always uses the single-row
// arithmetic, including when the combined verify pass has 16 or more rows.
struct Batch {
  static constexpr int kExtra=10;  // five simultaneous depth-three windows
  struct Window {
    int first=0, size=1, depth=0, kept=0, pages=0, feedback=-1;
    int ids[4]{};
    float* bank=nullptr;
    float* anchor=nullptr;
    float* spare=nullptr;
  };
  struct Row {
    int window, pos, capture;
    float* snapshot=nullptr;
    int previous=-1;
  };
  explicit Batch(std::span<const DecodeRow> inputs) : inputs(inputs) {
    Require(!inputs.empty() && inputs.size()<=kMaxSlots,"invalid Flash batch size");
    std::array<bool,kMaxSlots> used{};
    for (size_t i=0;i<inputs.size();i++) {
      const auto& r=inputs[i];
      Require(r.slot>=0 && r.slot<kMaxSlots && !used[r.slot],"invalid Flash batch slot");
      Require(r.depth>=0,"invalid Flash batch depth");
      used[r.slot]=true;
      windows[i].ids[0]=r.token;
      windows[i].depth=BatchProposeDepth(r.depth,int(inputs.size()),false);
    }
  }
  bool Wants(int i,int step) const { return step<windows[i].depth && windows[i].size==step+1; }
  void Append(int i,int token,float lead) {
    auto& w=windows[i];
    Require(w.size<=w.depth && token>=0 && token<kVocab,"invalid Flash proposal");
    const int step=w.size-1;
    // One more step touches up to 36*10 new experts per active slot.
    // Price the extra union more conservatively for concurrent requests.
    const float minimum=inputs.size()>1 ? 2.f+step : 1.f+step;
    w.ids[w.size++]=token;
    if (!(lead>=minimum)) w.depth=w.size-1;
  }
  void DraftStep(int step) {
    count=0;
    for (size_t i=0;i<inputs.size();i++) {
      if (!Wants(int(i),step)) continue;
      auto& w=windows[i];
      rows[count]={int(i),inputs[i].pos+step-1,-1,nullptr,w.feedback};
      tokens[count]=w.ids[step];
      w.feedback=count++;
    }
  }
  void Pack() {
    count=extra=0;
    for (size_t i=0;i<inputs.size();i++) {
      auto& w=windows[i];
      w.first=count;
      Require(count+w.size<=kPackedRows,"Flash verification panel overflow");
      for (int j=0;j<w.size;j++) {
        // The root uses the slot's existing rollback allocation. The last
        // row already has its state in the live bank.
        const int capture=j+1==w.size ? -1 : (j==0 ? -2 : extra++);
        rows[count]={int(i),inputs[i].pos+j,capture};
        tokens[count++]=w.ids[j];
      }
    }
    Require(extra<=kExtra,"Flash checkpoint overflow");
  }
  std::span<const int> Input(int i) const { return {tokens.data()+windows[i].first,size_t(windows[i].size)}; }
  void Keep(int i,int n) {
    Require(n>0 && n<=windows[i].size,"invalid committed Flash prefix");
    windows[i].kept=n;
  }
  std::span<const DecodeRow> inputs;
  std::array<Window,kMaxSlots> windows{};
  std::array<Row,kPackedRows> rows{};
  std::array<int,kPackedRows> tokens{};
  int count=0,extra=0;
};
}  // namespace crucible::nemochonk::flash
