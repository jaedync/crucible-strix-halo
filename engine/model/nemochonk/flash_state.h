// SPDX-License-Identifier: Apache-2.0
// Host state of NemoChonk-Flash-422B: recurrent GDP banks, anchors and paged DSA rows for each slot.
// On the APU the kernels and host checkpoints use the same coherent buffers.
#pragma once

#include "loader.h"
#include "model.h"
#ifdef __HIPCC__
#include "../../gfx1151/common.h"
#endif

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <memory>
#include <new>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace crucible::nemochonk::flash {

class State : public Model {
 public:
  static constexpr int kGdpLayers = 40, kGdpHeads = 40;
  static constexpr int kDsaLayers = 12, kDraftLayer = kDsaLayers;
  static constexpr int kAnchorWidth = 5632;
  static constexpr int kPageRows = 64;
  // One GDP layer: FP32 [40,64,128], then three raw rows of Q 5120 | K 15360 | V 7680, oldest first.
  static constexpr int kGdpMatrix = kGdpHeads * 64 * 128;
  static constexpr int kGdpChannels = kGdpHeads * 128 + kGdpHeads * 3 * 128 + kGdpHeads * 3 * 64;
  static constexpr int kGdpFloats = kGdpMatrix + 3 * kGdpChannels;
  static constexpr size_t kGdpBankBytes = size_t(kGdpLayers) * kGdpFloats * sizeof(float);
  static constexpr size_t kAnchorBytes = size_t(kAnchorWidth) * sizeof(float);
  // A checkpoint is the GDP bank and then the anchor.
  static constexpr size_t kCheckpointBytes = kGdpBankBytes + kAnchorBytes;
  static_assert(kGdpChannels == 28160 && kCheckpointBytes == 65968128);

  static constexpr uint32_t kMaxSegments = 256, kOverflowSegment = kMaxSegments;
  static constexpr uint32_t kMaxPagesPerSegment = 1024;

  // Target rows hold FP8 K/V, draft rows hold BF16 K/V. Both end with the 132-byte index key.
  static constexpr size_t RowBytes(int layer) { return layer == kDraftLayer ? 1156 : 660; }
  static constexpr size_t PageBytes(bool draft) {
    return kPageRows * (kDsaLayers * RowBytes(0) + (draft ? RowBytes(kDraftLayer) : 0));
  }
  // Storage row 0 of the draft is never written: draft row j needs target hidden j and input j+1.
  static constexpr int FirstRow(int layer, int page_idx) { return layer == kDraftLayer && page_idx == 0 ? 1 : 0; }
  static constexpr size_t PartialTailBytes(int page_idx, int rows, bool draft) {
    return size_t(rows) * kDsaLayers * RowBytes(0) +
           (draft ? size_t(std::max(0, rows - FirstRow(kDraftLayer, page_idx))) * RowBytes(kDraftLayer) : 0);
  }

  State(int capacity, bool draft) : capacity_(capacity), draft_(draft) {
    Require(capacity > 0 && capacity <= kNemoContext, "context outside 1..1048576");
    for (auto& table : tables_) table.fill(nullptr);
    EnsureSlots(1);
  }
  State(const State&) = delete;
  State& operator=(const State&) = delete;

  int Capacity() const noexcept { return capacity_; }
  bool HasDraft() const noexcept { return draft_; }
  int SelectedSlot() const noexcept { return selected_; }
  int LogitRows() const noexcept { return logit_rows_; }

  // ---- Selected slot ----

  float* Gdp(int layer) {
    Require(layer >= 0 && layer < kGdpLayers, "invalid GDP layer");
    return reinterpret_cast<float*>(Current().live.get()) + size_t(layer) * kGdpFloats;
  }
  float* Anchor() { return AnchorOf(Current()); }
  // A packed window saves the first verified prefix, not the pre-pass
  // state. Select closes the scalar rollback window before this reuse.
  float* ReservePrefix() {
    auto& slot=Current();
    Require(!slot.saved_valid,"active Flash rollback window");
    if (!slot.saved) slot.saved=NewBytes(kCheckpointBytes);
    return reinterpret_cast<float*>(slot.saved.get());
  }
  // O(1) rollback when the kept prefix is already captured in slot.saved.
  bool TrySwapPrefix(const float* snapshot) {
    auto& slot=Current();
    if (slot.saved_valid || !slot.saved || reinterpret_cast<const float*>(slot.saved.get())!=snapshot) return false;
    std::swap(slot.live,slot.saved);
    return true;
  }
  // The row of one DSA position. Draft position p uses storage row p+1; callers pass p.
  // Rows of one page are contiguous. Rows after the bound pages are in the overflow page of the slot.
  uint8_t* Row(int layer, int position) {
    CheckLayer(layer);
    Require(position >= 0 && position < capacity_ - (layer == kDraftLayer), "KV position outside the context");
    return StorageRow(Current(), layer, position + (layer == kDraftLayer));
  }
  // The arguments of a paged DSA kernel: seg[id >> 10] + ((id & 1023) * 64 + row) * RowBytes(layer).
  // Both stay valid until the next bind or segment change.
  void* const* LayerSegments(int layer) const {
    CheckLayer(layer);
    return tables_[layer].data();
  }
  size_t BoundPageCount() const { return slots_[selected_]->pages.size(); }
  const int32_t* PageIds() const { return slots_[selected_]->pages.data(); }

  // ---- Lifecycle ----

  void Configure(int slots, bool /*resume*/) override {
    Require(slots >= 1 && slots <= kMaxSlots, "invalid slot count");
    if (Allocated()) {
      Require(slots <= pool_slots_, "more slots than the KV pool has overflow pages");
      return EnsureSlots(slots);
    }
    // A caller without a page pool gets fixed, disjoint pages for each slot.
    const uint32_t per_slot = uint32_t((capacity_ + kPageRows - 1) / kPageRows);
    ConfigureKvPool(per_slot * uint32_t(slots), slots, false);
    std::vector<int32_t> ids(per_slot);
    for (int i = 0; i < slots; ++i) {
      for (uint32_t p = 0; p < per_slot; ++p) ids[p] = int32_t(uint32_t(i) * per_slot + p);
      BindSlotPages(i, ids);
    }
  }
  void Select(int slot) override {
    SlotAt(slot);
    CloseWindow();
    if (slot != selected_) logit_rows_ = 0;
    selected_ = slot;
  }
  void Reset() override {
    if (!Allocated()) Configure(1, false);
    auto& s = Current();
    Synchronize();
    std::memset(s.live.get(), 0, kCheckpointBytes);
    StateReplaced(s);
    // Position zero overwrites each KV prefix before it can be read.
  }
  void Synchronize() override {
#ifdef __HIPCC__
    HIP_OK(hipStreamSynchronize(nullptr));
#endif
  }

  void Save() override {
    auto& s = Current();
    if (!s.saved) s.saved = NewBytes(kCheckpointBytes);
    Synchronize();
    CloseWindow();
    logit_rows_ = 0;
    std::memcpy(s.saved.get(), s.live.get(), kGdpBankBytes);
    saved_slot_ = selected_;
    s.saved_valid = true;
  }
  // Restores the GDP bank of the last Save and replays the kept inputs. KV rows need no copy: the replay writes
  // the kept rows again, and the next pass overwrites the rejected rows before it reads them.
  void Rollback(std::span<const int> kept, int pos) override {
    auto& s = Current();
    Require(s.saved_valid && saved_slot_ == selected_, "rollback without a saved state");
    Require(!kept.empty() && logit_rows_ > 0 && kept.size() <= size_t(logit_rows_), "invalid verification prefix");
    if (!RestoreCaptured(kept,pos)) {
      Synchronize();
      std::memcpy(s.live.get(), s.saved.get(), kGdpBankBytes);
      Target(kept, pos, 0);
    }
    logit_rows_ = int(kept.size());
    s.saved_valid = false;
    saved_slot_ = -1;
  }
  // Only a model with other decode arithmetic (NeedsRebase) keeps the prompt-end state.
  void SavePrompt() override {
    if (!NeedsRebase()) return;
    auto& s = Current();
    if (!s.prompt) s.prompt = NewBytes(kCheckpointBytes);
    Synchronize();
    std::memcpy(s.prompt.get(), s.live.get(), kCheckpointBytes);
    s.prompt_valid = true;
  }

  // ---- Flat snapshots (sessions without a page pool) ----

  size_t SnapshotBytes(int rows, bool mtp) const override {
    CheckRows(rows, mtp);
    return kCheckpointBytes + size_t(rows) * kDsaLayers * RowBytes(0) +
           (mtp ? size_t(std::max(0, rows - 1)) * RowBytes(kDraftLayer) : 0);
  }
  void Transfer(int rows, uint8_t* host, bool restore, bool mtp) override {
    CheckRows(rows, mtp);
    Require(host != nullptr, "null snapshot buffer");
    if (!Allocated()) Configure(1, false);
    auto& s = Current();
    Synchronize();
    Exchange(s.live.get(), host, kCheckpointBytes, restore);
    for (int l = 0; l < kDsaLayers + int(mtp); ++l) {
      for (int first = 0; first < rows; first += kPageRows)
        ExchangeRows(s, l, first / kPageRows, std::min(rows - first, kPageRows), host, restore);
    }
    if (restore) StateReplaced(s);
  }

  // ---- Page pool ----

  bool SupportsPagedKv() const override { return true; }
  // Pages and checkpoints on disk are valid only for the same weights, so a Network without an identity cannot spill.
  std::string SpillIdentityKey(bool draft) const override {
    return "nemochonk-flash-kv-v1|draft=" + std::string(draft ? "1" : "0") + "|page=" +
           std::to_string(PageBytes(draft)) + "|gdp=" + std::to_string(kCheckpointBytes) + "|" + CheckpointIdentity();
  }
  // Rounds the page count up to full segments.
  uint32_t ConfigureKvPool(uint32_t requested_pages, int slots, bool resume) override {
    Require(requested_pages > 0, "invalid KV pool size");
    const uint32_t per_segment = std::min(requested_pages, kMaxPagesPerSegment);
    const uint32_t segments = (requested_pages - 1) / per_segment + 1;
    return ConfigureDynamicKvPool(per_segment, segments, segments, slots, resume);
  }
  uint32_t ConfigureDynamicKvPool(uint32_t pages_per_segment, uint32_t initial_segments, uint32_t max_segments,
                                  int slots, bool /*resume*/) override {
    Require(!Allocated(), "KV pool already configured");
    Require(pages_per_segment >= 1 && pages_per_segment <= kMaxPagesPerSegment && initial_segments >= 1 &&
                initial_segments <= max_segments && max_segments <= kMaxSegments && slots >= 1 && slots <= kMaxSlots,
            "invalid dynamic KV pool");
    EnsureSlots(slots);
    Bytes overflow = NewBytes(size_t(slots) * PageBytes(draft_));
    pages_per_segment_ = pages_per_segment;
    max_segments_ = max_segments;
    for (uint32_t id = 0; id < initial_segments; ++id) {
      if (TryAllocateKvSegment(id)) continue;
      while (id > 0) FreeKvSegment(--id);
      pages_per_segment_ = max_segments_ = 0;
      throw std::bad_alloc();
    }
    overflow_ = std::move(overflow);
    pool_slots_ = slots;
    MapSegment(kOverflowSegment, overflow_.get(), size_t(slots));
    for (int i = 0; i < slots; ++i) BindSlotPages(i, {});
    return allocated_segments_ * pages_per_segment_;
  }
  void AllocateKvSegment(uint32_t id) override {
    Require(TryAllocateKvSegment(id), "cannot allocate the KV segment");
  }
  bool TryAllocateKvSegment(uint32_t id) override {
    if (id >= max_segments_ || segments_[id]) return false;
    segments_[id] = TryNewBytes(size_t(pages_per_segment_) * PageBytes(draft_));
    if (!segments_[id]) return false;
    MapSegment(id, segments_[id].get(), pages_per_segment_);
    ++allocated_segments_;
    return true;
  }
  void FreeKvSegment(uint32_t id) override {
    Require(id < max_segments_ && segments_[id], "KV segment is not allocated");
    Synchronize();
    for (auto& table : tables_) table[id] = nullptr;
    segments_[id].reset();
    --allocated_segments_;
  }
  void BindSlotPages(int slot, std::span<const int32_t> page_ids) override {
    auto& s = SlotAt(slot);
    Require(Allocated() && slot < pool_slots_, "KV pool not configured for this slot");
    Require(page_ids.size() <= size_t(kNemoContext) / kPageRows, "page table exceeds 1M context");
    std::vector<int32_t> ids;
    ids.reserve(page_ids.size() + 1);
    for (const int32_t id : page_ids) ids.push_back(EncodePage(id));
    ids.push_back(OverflowPage(slot));
    s.pages = std::move(ids);
  }
  // Copy-on-write and relocation. dst_row and src_row are the first rows inside the two pages.
  void CopyPageRows(int32_t dst_page, int dst_row, int32_t src_page, int src_row, int count,
                    bool include_draft) override {
    CopyRows(EncodePage(dst_page), dst_row, EncodePage(src_page), src_row, count, include_draft);
  }
  void CopyOverflowToPage(int slot, int32_t dst_page, int count, bool include_draft) override {
    Require(slot >= 0 && slot < pool_slots_, "invalid overflow slot");
    CopyRows(EncodePage(dst_page), 0, OverflowPage(slot), 0, count, include_draft);
  }
  // A page on the host is all 64 rows of layer 0, then of layer 1, up to the draft layer.
  void ExtractKvPage(int32_t page_id, uint8_t* dst) override { ExchangePage(page_id, dst, false); }
  void RestoreKvPage(int32_t page_id, const uint8_t* src) override {
    ExchangePage(page_id, const_cast<uint8_t*>(src), true);
  }
  void TransferPartialTail(int slot, int page_idx, int rows, uint8_t* host, bool restore, bool mtp) override {
    auto& s = SlotAt(slot);
    Require(page_idx >= 0 && size_t(page_idx) < s.pages.size() && rows > 0 && rows < kPageRows && host &&
            (!mtp || draft_), "invalid partial tail");
    Synchronize();
    for (int l = 0; l < kDsaLayers + int(mtp); ++l) ExchangeRows(s, l, page_idx, rows, host, restore);
  }

  // ---- Recurrent checkpoints ----

  void ExtractGdpCheckpoint(int slot, uint8_t* dst) override {
    Require(dst != nullptr, "null GDP checkpoint");
    Synchronize();
    std::memcpy(dst, SlotAt(slot).live.get(), kCheckpointBytes);
  }
  bool ExtractPromptGdpCheckpoint(int slot, uint8_t* dst) override {
    const auto& s = SlotAt(slot);
    if (!s.prompt_valid) return false;
    Require(dst != nullptr, "null GDP checkpoint");
    Synchronize();
    std::memcpy(dst, s.prompt.get(), kCheckpointBytes);
    return true;
  }
  void RestoreGdpCheckpoint(int slot, const uint8_t* src) override {
    Require(src != nullptr, "null GDP checkpoint");
    auto& s = SlotAt(slot);
    Synchronize();
    std::memcpy(s.live.get(), src, kCheckpointBytes);
    StateReplaced(s);
  }
  bool CopyGdpState(int dst_slot, int src_slot) override {
    Require(dst_slot != src_slot, "GDP copy needs two slots");
    auto& dst = SlotAt(dst_slot);
    Synchronize();
    std::memcpy(dst.live.get(), SlotAt(src_slot).live.get(), kCheckpointBytes);
    StateReplaced(dst);
    return true;
  }

 protected:
  // The execution workspace is shared even though each slot owns its GDP bank.
  virtual void DiscardPass() {}
  virtual bool RestoreCaptured(std::span<const int>, int) { return false; }
  void CloseWindow() {
    if (saved_slot_ >= 0) slots_[saved_slot_]->saved_valid = false;
    saved_slot_ = -1;
    DiscardPass();
  }
  void StoreAnchor(const float* hidden) {
    Synchronize();
    std::memcpy(AnchorOf(Current()), hidden, kAnchorBytes);
    CloseWindow();
  }
  // A digest of everything that changes KV or GDP values: weights, draft weights and numerics mode.
  virtual std::string CheckpointIdentity() const {
    throw std::logic_error("NemoChonk Flash: KV spill needs a checkpoint identity");
  }

  int logit_rows_ = 0;  // Target sets this when it writes logits.

 private:
  struct Free {
    void operator()(uint8_t* p) const noexcept {
#ifdef __HIPCC__
      HIP_OK_CLEANUP(hipHostFree(p));
#else
      ::operator delete(p, std::align_val_t{256});
#endif
    }
  };
  using Bytes = std::unique_ptr<uint8_t, Free>;
  static Bytes TryNewBytes(size_t n) noexcept {
#ifdef __HIPCC__
    void* host = nullptr;
    if (hipHostMalloc(&host,n,hipHostMallocMapped | hipHostMallocCoherent) != hipSuccess) {
      (void)hipGetLastError();
      return {};
    }
    Bytes data(static_cast<uint8_t*>(host));
    void* device = nullptr;
    if (hipHostGetDevicePointer(&device,host,0) != hipSuccess || host != device) return {};
    return data;
#else
    return Bytes(static_cast<uint8_t*>(::operator new(n, std::align_val_t{256}, std::nothrow)));
#endif
  }
  static Bytes NewBytes(size_t n) {
    auto data = TryNewBytes(n);
    if (!data) throw std::bad_alloc();
    return data;
  }

  struct Slot {
    Bytes live;    // GDP bank, then anchor
    Bytes saved;   // GDP bank before a speculative window
    Bytes prompt;  // checkpoint at the prompt end
    bool saved_valid = false, prompt_valid = false;
    std::vector<int32_t> pages;  // encoded ids of the bound pages, then the overflow page
  };

  bool Allocated() const noexcept { return pool_slots_ > 0; }
  Slot& Current() { return *slots_[selected_]; }
  Slot& SlotAt(int slot) {
    Require(slot >= 0 && slot < kMaxSlots && slots_[slot], "invalid model slot");
    return *slots_[slot];
  }
  static float* AnchorOf(Slot& s) { return reinterpret_cast<float*>(s.live.get() + kGdpBankBytes); }
  void EnsureSlots(int count) {
    for (int i = 0; i < count; ++i) {
      if (slots_[i]) continue;
      auto s = std::make_unique<Slot>();
      s->live = NewBytes(kCheckpointBytes);
      std::memset(s->live.get(), 0, kCheckpointBytes);
      slots_[i] = std::move(s);
    }
  }
  void StateReplaced(Slot& s) {
    CloseWindow();
    s.saved_valid = s.prompt_valid = false;
    logit_rows_ = 0;
  }

  void CheckLayer(int layer) const {
    Require(layer >= 0 && layer < kDsaLayers + int(draft_), "invalid DSA layer");
  }
  void CheckRows(int rows, bool mtp) const {
    Require(rows >= 0 && rows <= capacity_ && (!mtp || draft_), "invalid snapshot rows");
  }
  // A segment stores all pages of layer 0, then of layer 1, up to the draft layer.
  void MapSegment(uint32_t id, uint8_t* base, size_t pages) {
    for (int l = 0; l < kDsaLayers + int(draft_); ++l) {
      tables_[l][id] = base;
      base += pages * kPageRows * RowBytes(l);
    }
  }
  static int32_t OverflowPage(int slot) { return int32_t((kOverflowSegment << 10) | uint32_t(slot)); }
  int32_t EncodePage(int32_t id) const {
    Require(id >= 0 && uint32_t(id) < max_segments_ * pages_per_segment_, "invalid KV page");
    return int32_t(((uint32_t(id) / pages_per_segment_) << 10) | (uint32_t(id) % pages_per_segment_));
  }
  uint8_t* PageRow(int layer, int32_t encoded, int row) const {
    auto* base = static_cast<uint8_t*>(tables_[layer][uint32_t(encoded) >> 10]);
    Require(base != nullptr, "KV page in an unallocated segment");
    return base + (size_t(encoded & 1023) * kPageRows + size_t(row)) * RowBytes(layer);
  }
  uint8_t* StorageRow(const Slot& s, int layer, int row) const {
    const size_t page = size_t(row) / kPageRows;
    Require(page < s.pages.size(), "KV row after the overflow page");
    return PageRow(layer, s.pages[page], row % kPageRows);
  }
  void CopyRows(int32_t dst, int dst_row, int32_t src, int src_row, int count, bool include_draft) {
    Require(count >= 0 && dst_row >= 0 && src_row >= 0 && dst_row <= kPageRows - count &&
                src_row <= kPageRows - count && (!include_draft || draft_), "invalid KV row copy");
    Synchronize();
    for (int l = 0; l < kDsaLayers + int(include_draft); ++l)
      std::memmove(PageRow(l, dst, dst_row), PageRow(l, src, src_row), size_t(count) * RowBytes(l));
  }
  static void Exchange(uint8_t* state, uint8_t*& host, size_t bytes, bool restore) {
    std::memcpy(restore ? state : host, restore ? host : state, bytes);
    host += bytes;
  }
  // Moves the first rows of one logical page, without the unused draft row 0.
  void ExchangeRows(const Slot& s, int layer, int page_idx, int rows, uint8_t*& host, bool restore) const {
    const int first = FirstRow(layer, page_idx);
    if (rows <= first) return;
    Exchange(StorageRow(s, layer, page_idx * kPageRows + first), host, size_t(rows - first) * RowBytes(layer), restore);
  }
  void ExchangePage(int32_t page_id, uint8_t* host, bool restore) {
    Require(host != nullptr, "null KV page buffer");
    const int32_t page = EncodePage(page_id);
    Synchronize();
    for (int l = 0; l < kDsaLayers + int(draft_); ++l)
      Exchange(PageRow(l, page, 0), host, kPageRows * RowBytes(l), restore);
  }

  const int capacity_;
  const bool draft_;
  int selected_ = 0, saved_slot_ = -1;
  std::array<std::unique_ptr<Slot>, kMaxSlots> slots_;
  uint32_t pages_per_segment_ = 0, max_segments_ = 0, allocated_segments_ = 0;
  int pool_slots_ = 0;  // 0: no pool
  std::array<Bytes, kMaxSegments> segments_;
  Bytes overflow_;
  std::array<std::array<void*, kMaxSegments + 1>, kDsaLayers + 1> tables_;
};

static_assert(State::PageBytes(false) == 506880 && State::PageBytes(true) == 580864);

}  // namespace crucible::nemochonk::flash
