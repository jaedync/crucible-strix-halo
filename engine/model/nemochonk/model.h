#pragma once
#include "nemochonk_lora.h"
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

// Packed target rows of one verify pass. Each decoder uses 1 + depth rows.
inline constexpr int kPackedRows=32;

// Multi-slot MTP depth for the active batch. Exact mode keeps depth 3 through
// C=8 (8 * 4 = 32). Default mode keeps depth 3 through C=5, then degrades to
// MTP-2 at C=6..7 and MTP-1 at C=8 so the pass stays inside the 32-row cap
// (C=6: 18 rows, C=7: 21, C=8: 16). Use the active batch, not the configured slots.
inline int BatchDraftDepth(int active, bool exact) {
  if (active<=0 || active>8) return 0;
  if (exact || active<6) return 3;
  if (active<=7) return 2;
  return 1;
}

// True when the pass proposes batched MTP drafts.
inline bool UseBatchDraft(int active, bool exact) {
  return BatchDraftDepth(active, exact)>0;
}

// Depth ProposeBatch may emit for one row. Direct DecodeBatch callers can
// still pass depth 3; the active-batch cap degrades C=6..8 in default mode.
inline int BatchProposeDepth(int requested, int active, bool exact) {
  const int cap=BatchDraftDepth(active, exact);
  if (requested<=0 || cap<=0) return 0;
  return requested<cap ? requested : cap;
}

// Multi-slot DFlash2 depth per active decoder so active * (1 + depth) <= kPackedRows (32).
inline int BatchDFlashDepth(int active) {
  if (active <= 0 || active > 8) return 0;
  return std::min(dflash::kBlockRows - 1, kPackedRows / active - 1);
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

struct DecodeRow {
  int slot, token, pos, depth;
  bool mtp;
  std::span<const int> lookup{};
  MoeRoute route{};
  bool thinking = false;
};
struct LayerPause {
  int every = 0;
  std::function<void()> run;
};
constexpr bool NemoLayerMatch(int layer, int every) {
  constexpr int layers = int(kPattern.size());
  return every > 0 && layer >= 1 && layer + 1 < layers && (layer + 1 + every / 2) % every == 0;
}
// Defer scheduled pauses immediately before an 'E' layer by one layer so a_->shortcut is dead.
constexpr bool NemoInterleaveAfterLayer(int layer, int every) {
  constexpr int layers = int(kPattern.size());
  if (every <= 0 || layer < 1 || layer + 1 >= layers) return false;
  if (kPattern[size_t(layer) + 1] == 'E') return false;
  if (NemoLayerMatch(layer, every)) return true;
  return kPattern[size_t(layer)] == 'E' && NemoLayerMatch(layer - 1, every);
}
constexpr int NemoInterleavePasses(int every) {
  int passes = 0;
  for (int layer = 0; layer < int(kPattern.size()); ++layer)
    passes += NemoInterleaveAfterLayer(layer, every);
  return passes;
}
// Return one past the last physical target row on the committed path.
// This equals the committed length for linear windows. Only the callback
// can sample: it owns the per-request penalties and stop rules.
using AcceptRows = std::function<int(int index, int offset, std::span<const int> input, TreeFork fork)>;
using DFlashTreeFork = dflash::TreeFork<dflash::kBlockRows>;

// Converts a 16-row DFlash2 tree fork into the 8-row fast-mode target TreeFork, preserving Branched().
inline constexpr TreeFork NarrowDFlashFork(DFlashTreeFork fork) noexcept {
  TreeFork out{};
  if (!fork.branched) return out;
  out.branched = true;
  for (int i = 0; i < kTreeMaxRows; ++i) out.parent[i] = fork.parent[i];
  return out;
}
using AcceptWideRows = std::function<int(int index, int offset, std::span<const int> input, DFlashTreeFork fork)>;

struct DFlashKvSnapshot {
  int end = 0;
  int valid = 0;
  int layers = 0;
  int kv_dim = 0;
  std::array<int, 8> layer_rows = {};
  std::vector<uint16_t> k;
  std::vector<uint16_t> v;
  size_t Bytes() const noexcept { return (k.size() + v.size()) * sizeof(uint16_t); }
};

// The model publishes new recurrent state only at Commit. Save/Rollback cover speculative GDP writes.
class Model {
 public:
  virtual ~Model() = default;
  // Routes live only for the target pass. A draft, a cache rebase or an interleaved
  // slot must not inherit the previous target's policy, even after an exception.
  template<class F> void WithRoutes(std::span<const MoeRoute> routes, F run) {
    struct Restore {
      std::span<const MoeRoute>& current;
      std::span<const MoeRoute> saved;
      ~Restore() { current=saved; }
    } restore{routes_,routes_};
    for (const auto route : routes)
      if (route.top_k<1 || route.top_k>kMaxRouteK) throw std::invalid_argument("invalid NemoChonk route width");
    routes_=routes;
    run();
  }
  MoeRoute RouteAt(int row) const {
    return routes_.empty() ? MoeRoute{} : routes_[routes_.size()==1 ? 0 : row];
  }
  bool Routed() const { return !routes_.empty(); }
  // True when a pass needs per-row dynamic widths or mixed bias selection across rows.
  // Uniform top_k == kTop passes (including uniform thinking bias) stay on stock fast kernels.
  bool DynamicRouted(int rows) const {
    if (routes_.empty()) return false;
    if (routes_.size() == 1) return routes_[0].top_k != kTop;
    const int n = std::min(rows, int(routes_.size()));
    const bool first_bias = routes_[0].bias;
    for (int i = 0; i < n; ++i) {
      if (routes_[i].top_k != kTop || routes_[i].bias != first_bias) return true;
    }
    return false;
  }
  bool UniformBiased(int rows) const {
    if (routes_.empty()) return false;
    if (routes_.size() == 1) return routes_[0].bias;
    const int n = std::min(rows, int(routes_.size()));
    for (int i = 0; i < n; ++i) {
      if (!routes_[i].bias) return false;
    }
    return n > 0;
  }
  int RouteRows(int first,int remaining,int capacity) const {
    const auto route=RouteAt(first);
    const int limit=std::min(remaining,capacity/route.top_k);
    if (routes_.size()<=1) return limit;
    int rows=1;
    while (rows<limit && RouteAt(first+rows)==route) ++rows;
    return rows;
  }
  virtual void Configure(int, bool) {}
  virtual void Select(int) {}
  virtual void LoadDFlash(const std::string& /*dir*/, bool /*tree*/) {
    throw std::runtime_error("NemoChonk: DFlash2 is not supported by this model");
  }
  virtual bool HasDFlash() const { return false; }
  virtual int DFlashMaxSpec() const { return 0; }
  virtual bool DFlashTreeEnabled() const { return false; }
  virtual uint64_t DFlashKvBytesPerSlot() const { return 0; }
  virtual size_t DFlashExpectedSnapshotBytes(int /*slot*/) const { return 0; }
  virtual void ResetDFlash(int /*slot*/) {}
  virtual bool CopyDFlash(int /*dst_slot*/, int /*src_slot*/) { return false; }
  virtual bool RewindDFlash(int /*slot*/, int /*target_end*/) { return false; }
  virtual bool SaveDFlash(int /*slot*/, DFlashKvSnapshot& /*out*/) { return false; }
  virtual bool RestoreDFlash(int /*slot*/, const DFlashKvSnapshot& /*snap*/, int /*target_end*/) { return false; }
  virtual void DecodeBatchWide(std::span<const DecodeRow> rows, const AcceptWideRows& accept) {
    DecodeBatch(rows, [&](int idx, int offset, std::span<const int> input, TreeFork fork) {
      DFlashTreeFork wide{};
      wide.branched = fork.branched;
      for (int i = 0; i < kTreeMaxRows; ++i) wide.parent[i] = fork.parent[i];
      return accept(idx, offset, input, wide);
    });
  }
  virtual bool AblateRequestMode() const { return false; }
  virtual void SetAblate(bool) {}
  virtual void LoadLora(const std::string& /*dir*/, float /*scale*/ = 1.0f) {
    throw NemoLoraError("NemoChonk: --lora is not supported by this model");
  }
  virtual bool HasLora() const { return false; }
  virtual NemoLoraInfo LoraInfo() const { return {}; }
  // Part of every identity of cached state. Empty without an active module, where the results are the stock results.
  virtual std::string_view LoraRuntimeFingerprint() const { return {}; }
  virtual bool HasRouterBias() const { return false; }
  virtual std::string_view RouterBiasSha256() const { return {}; }
  virtual std::string_view NativePrefillTag() const { return {}; }
  virtual bool RouteDumpEnabled() const { return false; }
  virtual void SetDumpThinkingMask(uint64_t) {}
  virtual void BeginRouteDumpBuffer() {}
  virtual void FlushRouteDumpBuffer(std::span<const int>) {}
  virtual void DiscardRouteDumpBuffer() {}
  struct RouteDumpBufferScope {
    Model& model;
    bool active = false;
    RouteDumpBufferScope(Model& m, bool enable) : model(m), active(enable) {
      if (active) model.BeginRouteDumpBuffer();
    }
    RouteDumpBufferScope(const RouteDumpBufferScope&) = delete;
    RouteDumpBufferScope& operator=(const RouteDumpBufferScope&) = delete;
    void Flush(std::span<const int> committed_rows) {
      if (!active) return;
      active = false;
      model.FlushRouteDumpBuffer(committed_rows);
    }
    ~RouteDumpBufferScope() {
      if (active) model.DiscardRouteDumpBuffer();
    }
  };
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
      auto verify=[&] {
        RouteDumpBufferScope dump_scope(*this, RouteDumpEnabled() && input.size() > 1);
        Target(input,r.pos,int(input.size()));
        const int kept = accept(index++,0,input,{});
        if (kept<1 || kept>int(input.size())) throw std::runtime_error("invalid committed window");
        if (dump_scope.active) {
          std::vector<int> committed_rows(static_cast<size_t>(kept));
          for (int j = 0; j < kept; ++j) committed_rows[static_cast<size_t>(j)] = j;
          dump_scope.Flush(committed_rows);
        }
        if (kept<int(input.size())) {
          input.resize(kept);
          // The CPU oracle replays the accepted inputs with the target route.
          Rollback(input,r.pos);
        }
      };
      auto run_verify = [&] {
        if (!r.route.NonNative()) verify();
        else WithRoutes({&r.route,1},verify);
      };
      if (RouteDumpEnabled()) {
        struct RestoreMask {
          Model& m;
          ~RestoreMask() { m.SetDumpThinkingMask(0); }
        } restore{*this};
        SetDumpThinkingMask(r.thinking ? ~uint64_t(0) : 0ull);
        run_verify();
      } else {
        run_verify();
      }
      Commit(input,r.pos,r.mtp);
    }
  }
  virtual int PassRows() const { return kChunk; }
  virtual bool IsFlash() const { return false; }
  virtual bool SupportsLayerInterleave() const { return false; }
  template<class F> void WithLayerPause(LayerPause pause, F run) {
    struct Restore {
      LayerPause& current;
      LayerPause saved;
      ~Restore() { current = std::move(saved); }
    } restore{pause_, std::move(pause_)};
    pause_ = std::move(pause);
    run();
  }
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
  // True when committed decode state of a routed reply may back the next turn of the same route.
  // A cold prompt always runs native experts, so this reuse is a numerics choice, not a parity one.
  virtual bool ReusesRoutedReply() const { return false; }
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
  // Unified dynamic paged KV pool hooks (implemented by Network; no-op for unit-test fakes).
  virtual bool SupportsPagedKv() const { return false; }
  virtual std::string SpillIdentityKey(bool draft) const {
    return std::string("nemochonk-kv-v3|draft=") + (draft ? "1" : "0");
  }
  virtual uint32_t ConfigureKvPool(uint32_t /*requested_pages*/, int /*slots*/, bool /*resume*/) { return 0; }
  virtual uint32_t ConfigureDynamicKvPool(uint32_t pages_per_segment, uint32_t initial_segments,
                                          uint32_t /*max_segments*/, int slots, bool resume) {
    return ConfigureKvPool(pages_per_segment * initial_segments, slots, resume);
  }
  virtual void AllocateKvSegment(uint32_t /*seg_id*/) {}
  virtual bool TryAllocateKvSegment(uint32_t seg_id) {
    AllocateKvSegment(seg_id);
    return true;
  }
  virtual void FreeKvSegment(uint32_t /*seg_id*/) {}
  virtual void BindSlotPages(int /*slot*/, std::span<const int32_t> /*page_ids*/) {}
  virtual void CopyPageRows(int32_t /*dst_page*/, int /*dst_slot*/, int32_t /*src_page*/, int /*src_slot*/,
                            int /*count*/, bool /*include_draft*/) {}
  virtual void CopyOverflowToPage(int /*slot*/, int32_t /*dst_page*/, int /*count*/, bool /*include_draft*/) {}
  virtual void ExtractGdpCheckpoint(int /*slot*/, uint8_t* /*dst_host*/) {}
  // Extracts the prompt-end recurrent state saved by SavePrompt(). False when no saved prompt bank exists.
  virtual bool ExtractPromptGdpCheckpoint(int /*slot*/, uint8_t* /*dst_host*/) { return false; }
  virtual void RestoreGdpCheckpoint(int /*slot*/, const uint8_t* /*src_host*/) {}
  // Optional mid-pass GDP + anchor checkpoint during a single Prefill() span.
  virtual bool SupportsMidPassCheckpoint() const { return false; }
  virtual void SetMidPassCheckpointRow(int /*row*/) {}
  virtual void ExtractMidPassCheckpoint(int /*slot*/, uint8_t* /*dst_host*/) {}
  template<class F> void WithMidPassCheckpoint(int row, F run) {
    struct Reset { Model& m; ~Reset() { m.SetMidPassCheckpointRow(0); } } guard{*this};
    SetMidPassCheckpointRow(row);
    run();
  }
  // Copies the committed recurrent state between slots on the device. False: use the two host transfers above.
  virtual bool CopyGdpState(int /*dst_slot*/, int /*src_slot*/) { return false; }
  virtual void ExtractKvPage(int32_t /*page_id*/, uint8_t* /*dst_host*/) {}
  virtual void RestoreKvPage(int32_t /*page_id*/, const uint8_t* /*src_host*/) {}
  virtual void TransferPartialTail(int /*slot*/, int /*page_idx*/, int /*rem_tokens*/, uint8_t* /*host*/,
                                   bool /*restore*/, bool /*mtp*/) {}
 protected:
  const LayerPause& Pause() const { return pause_; }
  void ClearPause() { pause_ = {}; }
  void RestorePause(LayerPause pause) { pause_ = std::move(pause); }
  std::span<const MoeRoute> ActiveRoutes() const { return routes_; }
  void SetActiveRoutes(std::span<const MoeRoute> routes) { routes_ = routes; }
 private:
  std::span<const MoeRoute> routes_{};
  LayerPause pause_{};
};
}  // namespace crucible::nemochonk
