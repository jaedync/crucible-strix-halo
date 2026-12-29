// Fragment after class Engine: the fixed state of a slot of the paged KV pool, copied to a sibling slot
// (CopyPagedSlotState) and at a cut inside a launch (PagedCutCopies, SavePagedCut).

bool Engine::CopyPagedSlotState(int dst_slot, int src_slot) {
  if (dst_slot == src_slot) return false;
  SequenceState& dst = *sequences_.at(size_t(dst_slot));
  const SequenceState& src = *sequences_.at(size_t(src_slot));
  const auto rows = src.retained.Fields();
  if (rows[0] != rows[1] || rows[0] != src.hist.size() || src.hist.empty() || src.rope_mode != dst.rope_mode ||
      !src.borrowed_qsa_layers.empty() || !src.borrowed_gdn_layers.empty() || !dst.borrowed_qsa_layers.empty() ||
      !dst.borrowed_gdn_layers.empty() || !src.FixedSlabBytes() || src.FixedSlabBytes() != dst.FixedSlabBytes())
    return false;
  std::vector<std::pair<float*, const float*>> rings;
  for (const auto& [layer, cache] : src.qc) {
    if (QsaUnifiedKvSlab::TrunkQsaIndex(layer) < 0) continue;
    const auto found = dst.qc.find(layer);
    if (found == dst.qc.end() || cache.raw_slots != kQsaRawSlots || found->second.raw_slots != kQsaRawSlots) return false;
    rings.emplace_back(found->second.ik_raw, cache.ik_raw);
  }
  // Pre-allocate host history before any device write so host OOM leaves dst untouched.
  std::vector<int> hist(src.hist);
  HIP_OK(hipMemcpyAsync(const_cast<uint8_t*>(dst.FixedSlabBase()), src.FixedSlabBase(), src.FixedSlabBytes(),
                        hipMemcpyDeviceToDevice, 0));
  for (const auto& [to, from] : rings)
    HIP_OK(hipMemcpyAsync(to, from, size_t(kQsaRawSlots) * kQsaRawDim * sizeof(float), hipMemcpyDeviceToDevice, 0));
  dst.gdn_lazy = src.gdn_lazy;
  dst.gdn_bf16 = src.gdn_bf16;
  dst.gdn_bf16_unknown = src.gdn_bf16_unknown;
  dst.hist = std::move(hist);
  dst.retained = src.retained;
  return true;
}

// x4-tail with paged KV. A prompt whose last launch runs past its last page boundary leaves the state at that boundary
// in paged_cut_: the launch copies it at the cut, as it does for a Pre cut, and the pool saves the checkpoint of the
// boundary from there. The live state is already past the row, so the recurrent hook cannot give it (its fold count is
// negative). The buffer has the layout of a stream's fixed slab and serves one launch of one stream: PagedCutCopies
// seals it with the stream and the position, and SavePagedCut takes the seal.
// CRUCIBLE_PAGED_CUT=0 and exact numerics never cut there, so they hold no buffer, and without one the plan ends the
// launch at the boundary (PagedCutAvailable).
size_t Engine::PagedCutBytes() const {
  if (!PagedCutSwitchOn() || NumericsExact() || pf_join_rows_ <= 0 || sequences_.empty()) return 0;
  return sequences_[0]->FixedSlabBytes();
}

void Engine::AllocatePagedCut() {
  std::erase_if(buffers_, [&](const DeviceSpan& span) { return paged_cut_.ptr && span.pointer == paged_cut_.ptr; });
  paged_cut_ = {};
  paged_cut_owner_ = nullptr;
  paged_cut_pos_ = 0;
  const size_t bytes = PagedCutBytes();
  if (!bytes) return;
  // Zeros: no copy writes the alignment gaps of the slab, and a stream's own slab holds zeros there. paged_cut_ owns the
  // buffer; buffers_ lists its span, as it lists the slabs of the streams.
  paged_cut_ = crucible::ScopedFixedSlab(crucible::Zeros<uint8_t>(bytes), bytes, &SequenceState::ReleaseFixedSlab);
  buffers_.push_back({paged_cut_.ptr, bytes});
  std::fprintf(stderr, "paged cut buffer: %zu bytes (CRUCIBLE_PAGED_CUT)\n", bytes);
  ReportMemory("paged cut");
}

// Without side effects: the plan asks before it keeps a launch whole.
bool Engine::PagedCutAvailable() const {
  return paged_cut_.ptr && sequence_ && sequence_->borrowed_gdn_layers.empty() &&
         sequence_->FixedSlabBytes() == paged_cut_.bytes;
}

std::vector<crucible::PrefillCutCopy> Engine::PagedCutCopies(size_t token_pos) {
  paged_cut_owner_ = nullptr;
  paged_cut_pos_ = 0;
  if (!PagedCutAvailable() || token_pos == 0) return {};
  std::vector<crucible::PrefillCutCopy> copies;
  for (const auto& span : sequence_->FixedSpans()) {
    const size_t offset = size_t(static_cast<const uint8_t*>(span.pointer) - sequence_->FixedSlabBase());
    if (offset > paged_cut_.bytes || span.bytes > paged_cut_.bytes - offset) return {};  // a span outside the slab
    copies.push_back({span.pointer, paged_cut_.ptr + offset, span.bytes});
  }
  paged_cut_owner_ = sequence_;
  paged_cut_pos_ = token_pos;
  return copies;
}

bool Engine::SavePagedCut(int slot, uint8_t* host_buf, size_t token_pos) {
  const SequenceState& s = *sequences_.at(size_t(slot));
  const bool sealed = paged_cut_pos_ != 0 && paged_cut_pos_ == token_pos && paged_cut_owner_ == &s;
  paged_cut_owner_ = nullptr;
  paged_cut_pos_ = 0;  // one save per launch
  if (!sealed || !paged_cut_.ptr || s.FixedSlabBytes() != paged_cut_.bytes || !s.borrowed_gdn_layers.empty()) return false;
  // The launch ran, past the cut, and left no row that waits for replay.
  const auto rows = s.retained.Fields();
  if (rows[0] != rows[1] || rows[0] != s.hist.size() || rows[3] != 0 || token_pos >= rows[0]) return false;
  std::vector<float*> states;
  states.reserve(s.gstate.size());
  for (const auto& [layer, state] : s.gstate)
    states.push_back(reinterpret_cast<float*>(paged_cut_.ptr + (reinterpret_cast<const uint8_t*>(state) - s.FixedSlabBase())));
  // A launch can leave the lazy form at its cut (S and a scale for each head), and a restore reads S_true. s.gdn_lazy
  // tells the launch end, not the cut, so the copy always takes the multiply: a scale of 0 or 1 changes no bit.
  prefill::LaunchGdnMaterialize(states);
  HIP_OK(hipMemcpy(host_buf, paged_cut_.ptr, paged_cut_.bytes, hipMemcpyDeviceToHost));
  return true;
}
