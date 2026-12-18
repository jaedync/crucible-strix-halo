#pragma once
#include "schema.h"
#include "tree.h"
#include <functional>
#include <span>
#include <stdexcept>
#include <vector>

namespace crucible::nemochonk {
// The next proposal is useful only if the whole preceding chain survives.
// On 870 three-draft windows the second token cleared its marginal cost
// at a lead of two, the third at three. Use the weakest link so far.
inline bool ExtendDraft(int step, float minimum_lead) {
  return minimum_lead >= (step==0 ? 2.f : 3.f);
}

// At large widths the routed weight traffic from rejected tokens costs
// more than a serial step. Use the active batch, not the configured slots.
inline bool UseBatchDraft(int active, bool exact) {
  return exact || active<6;
}

// With several streams, a rejected row also costs routed expert reads.
// Require a larger lead on deeper steps, which depend on all prior draws.
enum class DraftAction { Discard, Last, Continue };
inline DraftAction PlanDraft(int step, float lead) {
  constexpr float first=2.f, continue_lead=3.f;
  if (!(lead>=first+step)) return DraftAction::Discard;
  return step==2 || lead<continue_lead ? DraftAction::Last : DraftAction::Continue;
}

inline constexpr int kLookupRows=8;
static_assert(TreeRows(kTreeDepth)<=kLookupRows);
inline constexpr int kPackedRows=kMaxSlots*4;

struct DecodeRow {
  int slot, token, pos, depth;
  bool mtp;
  std::span<const int> lookup{};
};
// Return one past the last physical target row on the committed path.
// This equals the committed length for linear windows. Only the callback
// can sample: it owns the per-request penalties and stop rules.
using AcceptRows = std::function<int(int index, int offset, std::span<const int> input, TreeFork fork)>;

// The model publishes new recurrent state only at Commit. Save/Rollback cover speculative GDP writes.
class Model {
 public:
  virtual ~Model() = default;
  virtual void Configure(int, bool) {}
  virtual void Select(int) {}
  virtual bool AblateRequestMode() const { return false; }
  virtual void SetAblate(bool) {}
  // The scalar oracle and one-slot engine finish a window before the next
  // one starts. The GPU override packs all windows into one target pass.
  virtual void DecodeBatch(std::span<const DecodeRow> rows, const AcceptRows& accept) {
    int index = 0;
    for (const auto& r : rows) {
      Select(r.slot);
      std::vector<int> input{r.token};
      if (!r.lookup.empty()) {
        input.insert(input.end(),r.lookup.begin(),r.lookup.end());
        Save();
      } else if (r.depth) {
        // Exact and CPU models keep the original three-step oracle.
        const int depth=std::min(r.depth,3);
        auto proposal = Propose(r.token,r.pos,depth);
        if (proposal.empty() || int(proposal.size())>depth) throw std::runtime_error("invalid MTP proposal length");
        input.insert(input.end(),proposal.begin(),proposal.end());
        Save();
      }
      Target(input,r.pos,int(input.size()));
      const int kept = accept(index++,0,input,{});
      if (kept<1 || kept>int(input.size())) throw std::runtime_error("invalid committed window");
      if (kept<int(input.size())) {
        input.resize(kept);
        Rollback(input,r.pos);
      }
      Commit(input,r.pos,r.mtp);
    }
  }
  virtual int PassRows() const { return kChunk; }
  virtual void Reset() = 0;
  virtual void SetRace(Race) {}
  virtual const Packet* Candidates(int) const { return nullptr; }
  virtual size_t SnapshotBytes(int rows, bool mtp) const = 0;
  virtual void Transfer(int rows, uint8_t* host, bool restore, bool mtp) = 0;
  virtual void Readout() = 0;
  virtual void Prefill(std::span<const int> ids, int pos, int logits, bool mtp) {
    Target(ids,pos,logits);
    Commit(ids,pos,mtp);
  }
  virtual bool HasVision() const { return false; }
  virtual std::vector<float> EncodeVisionImage(const uint8_t*, int, int) {
    throw std::runtime_error("NemoChonk: vision tower is not loaded");
  }
  virtual void PrefillWithOverrides(std::span<const int> ids, int pos, int logits, bool mtp,
                                    std::span<const int> local_rows, std::span<const float> flat_embeds) {
    if (local_rows.empty()) return Prefill(ids, pos, logits, mtp);
    (void)flat_embeds;
    throw std::runtime_error("NemoChonk: embedding overrides require vision support");
  }
  // Backends with different decode arithmetic rebase only the new tail before reuse.
  virtual bool NeedsRebase() const { return false; }
  virtual void SavePrompt() {}
  virtual void FinishTail(std::span<const int>, int, bool) {}
  virtual void Save() = 0;
  virtual void Rollback(std::span<const int> kept, int pos) = 0;
  virtual void Synchronize() = 0;
  // Return one to depth candidates. A close draft decision can shorten the pass.
  virtual std::vector<int> Propose(int token, int pos, int depth) = 0;
  virtual void Target(std::span<const int> tokens, int pos, int logit_rows) = 0;
  virtual void Commit(std::span<const int> tokens, int pos, bool mtp) = 0;
  virtual std::span<const float> Logits(int row) = 0;
  virtual std::span<const int> Greedy() const { return {}; }
};
}  // namespace crucible::nemochonk
