// SPDX-License-Identifier: Apache-2.0
// Native lossless BF16 Huffman and MXFP8 TileProduct prefill schedule and stream overlap.
#pragma once
#include "kernels/native_expert_sparse.h"
#include "kernels/native_huffman_brief.h"
#include "kernels/native_route.h"
#include "kernels/native_scan_ring.h"

namespace crucible::nemochonk {
namespace native_prefill_detail {
struct EventTimer {
  double* bucket = nullptr;
  hipEvent_t start = nullptr, stop = nullptr;
  explicit EventTimer(double* dst) : bucket(dst) {
    if (!bucket) return;
    HIP_OK(hipEventCreate(&start));
    HIP_OK(hipEventCreate(&stop));
    HIP_OK(hipEventRecord(start, nullptr));
  }
  EventTimer(const EventTimer&) = delete;
  EventTimer& operator=(const EventTimer&) = delete;
  ~EventTimer() {
    if (!bucket) return;
    HIP_OK_CLEANUP(hipEventRecord(stop, nullptr));
    HIP_OK_CLEANUP(hipEventSynchronize(stop));
    float ms = 0.f;
    HIP_OK_CLEANUP(hipEventElapsedTime(&ms, start, stop));
    *bucket += double(ms);
    HIP_OK_CLEANUP(hipEventDestroy(start));
    HIP_OK_CLEANUP(hipEventDestroy(stop));
  }
};

// The BF16 update of a GDP or DSA layer. It stays while the next layer writes its own to the front of the buffer.
inline uint16_t* MixerUpdate(float* update, int m) { return reinterpret_cast<uint16_t*>(update) + size_t(m) * kWidth; }

constexpr size_t kTilesU16 = size_t(kernels::kGdpInput) * kWidth;
constexpr size_t kGdpWoTileOffset = size_t(kernels::kGdpLogits) * kWidth;
static_assert(kGdpWoTileOffset % 256 == 0);
static_assert(kGdpWoTileOffset + size_t(kWidth) * 1536 <= kTilesU16);

// Place DSA w.out (3072 x 4096 = 24 MiB) at the tail of Tiles() (108 MiB),
// leaving 84 MiB at the front strictly disjoint from every Attend scratch path.
constexpr size_t kDsaWoTileOffset = kTilesU16 - size_t(kWidth) * 4096;
constexpr size_t kDsaFrontBytes = kDsaWoTileOffset * sizeof(uint16_t);
static_assert(kDsaWoTileOffset % 256 == 0);
static_assert(kernels::dsa_detail::dsa_stream_select_bytes(
                  kernels::dsa_detail::kStreamMaxQueries, kernels::kDsaTopK,
                  kernels::dsa_detail::kStreamWindowF16) <= kDsaFrontBytes);
static_assert(kernels::native_select_stream::FilteredStreamScratchBytes(
                  kernels::native_select_stream::kFilteredMaxQueries, kernels::kDsaTopK,
                  kernels::native_select_stream::kFilteredWindowF16) <= kDsaFrontBytes);
static_assert(kernels::dsa_detail::dsa_mwg_select_bytes(
                  kernels::dsa_detail::kMwgMaxQueries, kNemoContext, kernels::kDsaTopK) <= kDsaFrontBytes);
static_assert(kernels::dsa_panel_scratch_panels(kernels::dsa_detail::kPanelLimit, kChunk) *
                  sizeof(kernels::dsa_detail::IndexPanelF16) <= kDsaFrontBytes);

// Place MoE up (4.5 MiB), shared w1 (24 MiB), and shared w2 (24 MiB) disjointly in Tiles()
// so sidecar_ stream can expand them concurrently with PanelExperts.
constexpr size_t kMoeUpTileOffset = 0;
constexpr size_t kMoeW1TileOffset = size_t(kWidth) * kLatent;
constexpr size_t kMoeW2TileOffset = kMoeW1TileOffset + size_t(kInner) * kWidth;
static_assert(kMoeW1TileOffset % 256 == 0 && kMoeW2TileOffset % 256 == 0);
static_assert(kMoeW2TileOffset + size_t(kWidth) * kInner <= kTilesU16);
}  // namespace native_prefill_detail

// The last rows of a prompt pass whose final hidden state has a reader: the anchor of the next pass, the
// logits and the context window of a loaded drafter. Zero means all rows: MTP feedback reads each of them.
inline int Network::FinalRows(int logits, bool mtp) const {
  if (mtp) return 0;
  const int window = dflash_gpu_ && !dflash_suppress_commit_ ? dflash_geom_.MaxLayerWindow() : 1;
  return std::max({1, logits, window});
}

inline bool Network::SupportsMidPassCheckpoint() const {
  return !exact_ && trunk::NativePrefillNeedsBf16(native_prefill_.mode);
}

inline void Network::SetMidPassCheckpointRow(int row) {
  mid_ckpt_.row = row > 0 ? row : 0;
  mid_ckpt_.copied_layers = 0;
  mid_ckpt_.valid = false;
}

inline void Network::ExtractMidPassCheckpoint(int slot, uint8_t* dst_host) {
  Require(slot >= 0 && slot < configured_slots_ && slots_[slot] && dst_host, "invalid mid-pass extract");
  Require(slot == selected_slot_ && mid_ckpt_.valid, "mid-pass checkpoint not captured");
  static_assert(kBank + kWidth * sizeof(float) <= gpu::kSnapshots);
  auto& s = *slots_[slot];
  pass_wait_.Sleep();
  Buffer::Fetch(dst_host, s.saved.Data(), kBank + kWidth * sizeof(float));
  mid_ckpt_.valid = false;
}

inline void Network::SaveMidPassAnchor(int m) {
  if (!prefill_ || exact_ || pass_ || verifying_ || fork_.Branched() || dflash_wide_verify_) return;
  if (mid_ckpt_.row <= 0 || mid_ckpt_.row >= m || mid_ckpt_.copied_layers != kGdp) return;
  Buffer::Copy(slot_->saved.Data() + kBank, a_->hidden + size_t(mid_ckpt_.row - 1) * kWidth, kWidth * sizeof(float));
  mid_ckpt_.valid = true;
}

// The leading rows of an m-row pass that need no output of the last recurrent layer and no last dense layer.
inline int Network::UnreadFinalRows(int m) const {
  if (!prefill_ || !final_rows_ || exact_ || pass_ || verifying_ || fork_.Branched()) return 0;
  if (!UseNativeMx8(m) || !UseNativeBf16(m)) return 0;
  return final_rows::Skipped(m, final_rows_, native_prefill_.mx8_tile_min, mid_ckpt_.row);
}

inline void Network::FinishTail(std::span<const int> ids, int pos, bool mtp) {
  if (exact_ || reuse_reply_) return;
  // WMMA prefill and GEMV decode round differently. The old KV rows
  // are immutable. Recompute only committed output rows in prompt order.
  struct SuppressDump {
    bool& flag;
    bool prev;
    bool& df_flag;
    bool df_prev;
    SuppressDump(bool& f, bool& df) : flag(f), prev(f), df_flag(df), df_prev(df) {
      flag = true;
      df_flag = true;
    }
    ~SuppressDump() {
      flag = prev;
      df_flag = df_prev;
    }
  } suppress{dump_suppressed_, dflash_suppress_commit_};
  Buffer::Copy(slot_->live.Data(), PromptBank(), kBank);
  slot_->gdp_map.Reset();
  Buffer::Copy(slot_->Anchor(), PromptBank() + kBank, kWidth * sizeof(float));
  while (!ids.empty()) {
    const auto part = ids.first(std::min(ids.size(), size_t(PassRows())));
    Prefill(part, pos, 0, mtp);
    pos += int(part.size());
    ids = ids.subspan(part.size());
  }
}

inline void Network::Prefill(std::span<const int> ids, int pos, int logits, bool mtp) {
  // Even a single appended row must use the cold prompt reduction order.
  struct PrefillScope {
    bool& flag;
    bool prev;
    bool& cap_flag;
    bool prev_cap;
    int& tap_off;
    int prev_off;
    int& final_rows;
    int prev_final;
    PrefillScope(bool& f, bool& cf, int& to, bool enable_cap, int& final_ref, int final_value)
        : flag(f), prev(f), cap_flag(cf), prev_cap(cf), tap_off(to), prev_off(to),
          final_rows(final_ref), prev_final(final_ref) {
      flag = true;
      final_rows = final_value;
      if (enable_cap) {
        cap_flag = true;
        tap_off = 0;
      }
    }
    ~PrefillScope() {
      flag = prev;
      cap_flag = prev_cap;
      tap_off = prev_off;
      final_rows = prev_final;
    }
  } scope(prefill_, dflash_capture_taps_, dflash_tap_row_offset_, dflash_gpu_ && !dflash_suppress_commit_,
          final_rows_, FinalRows(logits, mtp));
  Model::Prefill(ids,pos,logits,mtp);
  if (dflash_gpu_ && !dflash_suppress_commit_ && !ids.empty()) {
    dflash_gpu_->CommitCapturedLinear(selected_slot_, 0, int(ids.size()), pos);
  }
}

inline bool Network::NativeScopeActive() const noexcept {
  if (exact_ || native_prefill_.mode == trunk::NativePrefill::kOff) return false;
  if (pass_ || verifying_ || dflash_wide_verify_ || fork_.Branched()) return false;
  return prefill_ || native_prefill_.decode;
}

inline bool Network::UseNativeMx8(int m) const noexcept {
  (void)m;
  return NativeScopeActive() && trunk::NativePrefillNeedsMx8(native_prefill_.mode);
}

inline bool Network::UseNativeBf16(int m) const noexcept {
  (void)m;
  return NativeScopeActive() && trunk::NativePrefillNeedsBf16(native_prefill_.mode);
}

inline void Network::RunNativeGdpScan(const RecurrentWeights& w, kernels::GdpRows io, int m, int layer, bool compact,
                                      bool panel_out) {
  native_prefill_detail::EventTimer tm(native_prefill_.profile ? &native_prefill_.profile->fused_scan_ms : nullptr);
  const auto state = gpu::State(slot_->live.Data(), layer, false);
  auto run_seg = [&](kernels::GdpRows seg_io, int rows, int row_base, bool zero_tail) {
    if (!panel_out) {
      if (seg_io.key != nullptr) {
        HIP_OK(kernels::LaunchGdpPrefill(nullptr, rows, w.params, seg_io, state));
      } else if (compact) {
        HIP_OK(kernels::native_scan::LaunchScanFp32<true>(nullptr, rows, w.params, seg_io, state));
      } else {
        HIP_OK(kernels::native_scan::LaunchScanFp32<false>(nullptr, rows, w.params, seg_io, state));
      }
      return;
    }
    switch (final_rows::SelectNativeGdpScan(rows, seg_io.key != nullptr, compact, kernels::gdp_detail::kScanTile)) {
      case final_rows::NativeGdpScan::kRing: {
        auto* panel = reinterpret_cast<uint16_t*>(a_->gpu.prepared);
        // The panel path does not use the heads buffer, so the units of a head share their keys there.
        static_assert(sizeof(Workspace::heads) >= kernels::native_scan::ScanRing::kFloats * sizeof(float));
        static_assert(offsetof(Workspace, heads) % 128 == 0);
        HIP_OK(kernels::native_scan::LaunchScanRing<true>(nullptr, rows, w.params, seg_io, panel, state, a_->heads,
                                                          row_base, zero_tail));
        return;
      }
      case final_rows::NativeGdpScan::kPanel: {
        auto* panel = reinterpret_cast<uint16_t*>(a_->gpu.prepared);
        HIP_OK(kernels::native_scan::LaunchScanPanel<false>(nullptr, rows, w.params, seg_io, panel, state, row_base,
                                                            zero_tail));
        return;
      }
      case final_rows::NativeGdpScan::kParallelCompact:
        HIP_OK(kernels::LaunchGdpParallel<true>(nullptr, rows, w.params, seg_io, state));
        return;
      case final_rows::NativeGdpScan::kParallelFp32:
        HIP_OK(kernels::LaunchGdpParallel<false>(nullptr, rows, w.params, seg_io, state));
        return;
      case final_rows::NativeGdpScan::kPrefill:
        HIP_OK(kernels::LaunchGdpPrefill(nullptr, rows, w.params, seg_io, state));
        return;
    }
  };
  const int cut = (prefill_ && !exact_ && !pass_ && !verifying_ && !fork_.Branched() && !dflash_wide_verify_ &&
                   mid_ckpt_.row > 0 && mid_ckpt_.row < m)
                      ? mid_ckpt_.row
                      : 0;
  if (cut > 0) {
    run_seg(io, cut, 0, false);
    Buffer::Copy(slot_->saved.Data() + size_t(layer) * gdp_state_bytes(),
                 slot_->live.Data() + size_t(layer) * gdp_state_bytes(), gdp_state_bytes());
    ++mid_ckpt_.copied_layers;
    const auto tail_io = compact ? kernels::native_scan::detail::AdvanceGdpIo<true>(io, cut)
                                 : kernels::native_scan::detail::AdvanceGdpIo<false>(io, cut);
    run_seg(tail_io, m - cut, cut, true);
    return;
  }
  run_seg(io, m, 0, true);
}

inline kernels::native_wide::WideOutLayout Network::NativeWide(
    float* y, WideWeights r, WideWeights shortcut, int m, size_t i, bool allow_panel,
    kernels::native_wide::BufFormat update_fmt, int pos, kernels::native_wide::HeldUpdate* held) {
  namespace nw = kernels::native_wide;
  static_assert(sizeof(Workspace::x) >= 2 * size_t(kChunk) * kWidth * sizeof(uint16_t));
  static_assert(sizeof(Workspace::shortcut) >= size_t(kChunk) * kWidth * sizeof(uint16_t));
  static_assert(sizeof(gpu::Scratch::prepared) >= size_t(kChunk) * kWidth * sizeof(uint16_t));
  kernels::WideWrite write{};
  if (i) {
    const auto& previous = plan_.layers[i - 1];
    write = {a_->update, kPattern[i - 1] == 'E' ? a_->routed : nullptr, previous.write, previous.retention,
             LayerAblate(i - 1)};
  }
  kernels::WideRead second{};
  if (shortcut.read) second = {shortcut.read, shortcut.norm, a_->shortcut};
  if (FuseDecode(m) && i && i < kPattern.size() && kPattern[i] != 'M') {
    float* mx = kPattern[i] == '*' ? a_->gpu.prepared : y;
    float* mid = kPattern[i] == 'E' ? a_->expert_mid : nullptr;
    const int mid_slots = kPattern[i] == 'E' && DynamicRouted(m) ? MakeFusedPlan(m).Slots() : 0;
    gpu::WideDecode(a_->streams, {r.read, r.norm, y}, second, write, wide_[i - 1], mx, mid, m, mid_slots);
    return {};
  }
  if (!exact_ && i) {
    const bool bf16_ok = (update_fmt == nw::BufFormat::kBf16) && !pass_ && m > gpu::kMaxVerify &&
                         write.ablate.rank == 0;
    const bool panel_ok = final_rows::UseNativePanelPath(m, native_prefill_.mx8_tile_min);
    const bool gdp_panel = allow_panel &&
                           final_rows::UseGdpWidePanel(m, bf16_ok, panel_ok, UseNativeBf16(m), UsePanels(m)) &&
                           i < kPattern.size() && kPattern[i] == 'M' &&
                           (!plan_.layers[i].recurrent.sidecar.q || TrunkPanels(m) || UseNativeBf16(m));
    const bool prep_panel = bf16_ok && allow_panel && panel_ok && i < kPattern.size() &&
                            (kPattern[i] == 'E' || kPattern[i] == '-') && !shortcut.read &&
                            UseNativeMx8(m);
    const bool dsa_panel = bf16_ok && allow_panel && panel_ok && i < kPattern.size() &&
                           kPattern[i] == '*' && shortcut.read != nullptr &&
                           UseNativeMx8(m) && UseNativeBf16(m) &&
                           plan_.layers[i].attention.ik.lossless.words != nullptr &&
                           plan_.layers[i].attention.iw.lossless.words != nullptr;
    const nw::HeldUpdate before = held ? std::exchange(*held, {}) : nw::HeldUpdate{};
    const bool mixer = kPattern[i - 1] == 'M' || kPattern[i - 1] == '*';
    const uint16_t* u_bf16 = mixer ? native_prefill_detail::MixerUpdate(a_->update, m)
                                   : reinterpret_cast<const uint16_t*>(write.update);
    const auto* e_bf16 = reinterpret_cast<const uint16_t*>(write.extra);
    Require(!before.update || bf16_ok, "an FP32 update replaced the held wide update");
    if (before.update && !gdp_panel) HIP_OK(nw::ApplyHeld(nullptr, m, a_->packed_streams, before));
    if (dsa_panel) {
      const auto& aw = plan_.layers[i].attention;
      const bool do_q_norm = (pos + m > dsa_detail::topk);
      auto* x_prep = reinterpret_cast<uint16_t*>(y);
      auto* x_raw = x_prep + size_t(kernels::g64::PanelRows(m)) * kWidth;
      auto* sc_raw = reinterpret_cast<uint16_t*>(a_->shortcut);
      auto* qn_prep = do_q_norm ? reinterpret_cast<uint16_t*>(a_->gpu.prepared) : nullptr;
      nw::DsaPanelOutputs out{x_prep, x_raw, sc_raw, qn_prep,
                              do_q_norm ? aw.q_norm : nullptr, do_q_norm ? aw.q_bias : nullptr};
      HIP_OK((nw::ApplyWideDsaPanels<true, 2>(
          nullptr, m, a_->packed_streams, {r.read, r.norm, nullptr}, second,
          u_bf16, e_bf16, wide_[i - 1], out, do_q_norm)));
      return {nw::BufFormat::kPanelPrepared, nw::BufFormat::kPanelRaw, true, do_q_norm};
    }
    if (prep_panel) {
      // The next GDP pass reads and writes the streams again. It can apply this update with its own, so that this pass
      // does not write them. The update must stay in place until then: layer i writes to the other half if its update
      // is BF16, and over both halves if it is FP32.
      const bool hold = held && mixer && !e_bf16 && i + 1 < kPattern.size() && kPattern[i + 1] == 'M' &&
                        UseNativeBf16(m) && LayerAblate(i).rank == 0;
      if (hold) {
        HIP_OK(nw::ApplyWideHoldPanel(nullptr, m, a_->packed_streams, {r.read, r.norm, y}, u_bf16, wide_[i - 1]));
        *held = {u_bf16, wide_[i - 1]};
      } else {
        HIP_OK((nw::ApplyWideSinglePanel<true, true, 2, 2>(
            nullptr, m, a_->packed_streams, {r.read, r.norm, y}, u_bf16, e_bf16, wide_[i - 1])));
      }
      return {nw::BufFormat::kPanelPrepared, nw::BufFormat::kFp32};
    }
    if (bf16_ok) {
      if (gdp_panel) {
        if (before.update) {
          HIP_OK(nw::ApplyWideTwoUpdates(nullptr, m, a_->packed_streams, {r.read, r.norm, y}, second, u_bf16, e_bf16,
                                         wide_[i - 1], before));
        } else {
          HIP_OK((nw::ApplyWideBf16<true, 2>(nullptr, m, a_->packed_streams, {r.read, r.norm, y}, second, u_bf16,
                                             e_bf16, wide_[i - 1])));
        }
        return {nw::BufFormat::kPanelRaw, shortcut.read ? nw::BufFormat::kPanelRaw : nw::BufFormat::kFp32};
      }
      HIP_OK(nw::ApplyWideBf16<false>(nullptr, m, a_->packed_streams, {r.read, r.norm, y}, second,
                                      u_bf16, e_bf16, wide_[i - 1]));
      return {};
    }
    if (gdp_panel) {
      HIP_OK(kernels::ApplyWide<true>(nullptr, m, a_->packed_streams, {r.read, r.norm, y}, second, write,
                                      wide_[i - 1]));
      return {nw::BufFormat::kPanelRaw, shortcut.read ? nw::BufFormat::kPanelRaw : nw::BufFormat::kFp32};
    }
    if (!pass_ && m > gpu::kMaxVerify)
      HIP_OK(kernels::ApplyWide(nullptr, m, a_->packed_streams, {r.read, r.norm, y}, second, write, wide_[i - 1]));
    else
      HIP_OK(kernels::ApplyWide(nullptr, m, a_->streams, {r.read, r.norm, y}, second, write, wide_[i - 1]));
    return {};
  }
  if (write.ablate.rank > 0) {
    HIP_OK(kernels::LaunchNemoAblateInplace(nullptr, m, a_->update,
                                            kPattern[i - 1] == 'E' ? a_->routed : nullptr, write.ablate));
    write.extra = nullptr;
    write.ablate = {};
  }
  if (!exact_ && !pass_ && m > gpu::kMaxVerify)
    HIP_OK(kernels::LaunchWideResidual(nullptr, m, a_->packed_streams, {r.read, r.norm, y}, second, write, true));
  else
    HIP_OK(kernels::LaunchWideResidual(nullptr, m, a_->streams, {r.read, r.norm, y}, second, write, true));
  return {};
}

inline void Network::NativeRecurrentBrief(const RecurrentWeights& w, int m, int layer, bool compact,
                                          kernels::native_wide::BufFormat* out_fmt) {
  namespace np = kernels::native_prefill;
  namespace nw = kernels::native_wide;
  namespace nhb = kernels::native_huffman_brief;
  auto* prof = native_prefill_.profile;
  auto* x_bf16 = reinterpret_cast<uint16_t*>(a_->gpu.prepared);
  {
    native_prefill_detail::EventTimer tm(prof ? &prof->pack_input_ms : nullptr);
    HIP_OK(nhb::PackRowMajorBf16(a_->x, x_bf16, size_t(m) * kWidth));
  }
  {
    native_prefill_detail::EventTimer tm(prof ? &prof->tile_gdp_ms : nullptr);
    if (compact) {
      auto* dst = reinterpret_cast<uint16_t*>(a_->expert_mid);
      HIP_OK((nhb::ProjectBf16Input<3072, kernels::native_tile::Out::kBf16>(
          w.q, x_bf16, dst, m, int(np::kGdpQRows), kernels::kGdpInput, 0)));
      HIP_OK((nhb::ProjectBf16Input<3072, kernels::native_tile::Out::kBf16>(
          w.k, x_bf16, dst, m, int(np::kGdpKRows), kernels::kGdpInput, int(np::kGdpQRows))));
      HIP_OK((nhb::ProjectBf16Input<3072, kernels::native_tile::Out::kBf16>(
          w.v, x_bf16, dst, m, int(np::kGdpVRows), kernels::kGdpInput, int(np::kGdpVRowOffset))));
      HIP_OK((nhb::ProjectBf16Input<3072, kernels::native_tile::Out::kBf16>(
          w.gate, x_bf16, dst, m, int(np::kGdpGateRows), kernels::kGdpInput, int(np::kGdpGateRowOffset))));
    } else {
      HIP_OK((nhb::ProjectBf16Input<3072, kernels::native_tile::Out::kRounded>(
          w.q, x_bf16, a_->expert_mid, m, int(np::kGdpQRows), kernels::kGdpInput, 0)));
      HIP_OK((nhb::ProjectBf16Input<3072, kernels::native_tile::Out::kRounded>(
          w.k, x_bf16, a_->expert_mid, m, int(np::kGdpKRows), kernels::kGdpInput, int(np::kGdpQRows))));
      HIP_OK((nhb::ProjectBf16Input<3072, kernels::native_tile::Out::kRounded>(
          w.v, x_bf16, a_->expert_mid, m, int(np::kGdpVRows), kernels::kGdpInput, int(np::kGdpVRowOffset))));
      HIP_OK((nhb::ProjectBf16Input<3072, kernels::native_tile::Out::kRounded>(
          w.gate, x_bf16, a_->expert_mid, m, int(np::kGdpGateRows), kernels::kGdpInput, int(np::kGdpGateRowOffset))));
    }
    HIP_OK((nhb::ProjectBf16Input<3072, kernels::native_tile::Out::kRounded>(
        w.decay, x_bf16, a_->routing, m, 24, kernels::kGdpLogits, 0)));
    HIP_OK((nhb::ProjectBf16Input<3072, kernels::native_tile::Out::kRounded>(
        w.beta, x_bf16, a_->routing, m, 72, kernels::kGdpLogits, 24)));
  }
  const kernels::GdpRows io{a_->expert_mid, a_->routing, a_->heads, kernels::kGdpInput,
                            kernels::kGdpLogits, kernels::kGdpOutput, true};
  RunNativeGdpScan(w, io, m, layer, compact, /*panel_out=*/false);
  {
    native_prefill_detail::EventTimer tm(prof ? &prof->pack_input_ms : nullptr);
    HIP_OK(nhb::PackRowMajorBf16(a_->heads, x_bf16, size_t(m) * kernels::kGdpOutput));
  }
  {
    native_prefill_detail::EventTimer tm(prof ? &prof->tile_gdp_ms : nullptr);
    if (out_fmt) {
      HIP_OK((nhb::ProjectBf16Input<1536, kernels::native_tile::Out::kBf16>(
          w.out.lossless, x_bf16, native_prefill_detail::MixerUpdate(a_->update, m), m, kWidth)));
      *out_fmt = nw::BufFormat::kBf16;
    } else {
      HIP_OK((nhb::ProjectBf16Input<1536, kernels::native_tile::Out::kRounded>(
          w.out.lossless, x_bf16, a_->update, m, kWidth)));
    }
  }
}

inline void Network::NativeRecurrent(const RecurrentWeights& w, int m, int layer, bool input_panel,
                                     kernels::native_wide::BufFormat* out_fmt, int skipped) {
  namespace np = kernels::native_prefill;
  namespace nw = kernels::native_wide;
  if (out_fmt) *out_fmt = nw::BufFormat::kFp32;
  auto* prof = native_prefill_.profile;
  Require(w.q.words && w.k.words && w.v.words && w.gate.words && w.decay.words && w.beta.words && w.out.lossless.words,
          "native GDP BF16 Huffman weights not loaded");
  if (m <= 4) {
    gpu::ProjectLossless(&a_->gpu, w.q, a_->x, a_->q, m, kWidth);
    gpu::ProjectLossless(&a_->gpu, w.k, a_->x, a_->k, m, 9216);
    gpu::ProjectLossless(&a_->gpu, w.v, a_->x, a_->v, m, 4608);
    gpu::ProjectLossless(&a_->gpu, w.gate, a_->x, a_->gate, m, 1536);
    gpu::ProjectLossless(&a_->gpu, w.decay, a_->x, a_->decay, m, 24);
    gpu::ProjectLossless(&a_->gpu, w.beta, a_->x, a_->beta, m, 72);
    const kernels::GdpRows io{a_->q, a_->decay, a_->heads, kWidth, 24, 1536, true, a_->k, a_->v, a_->gate, a_->beta};
    RunNativeGdpScan(w, io, m, layer, false, /*panel_out=*/false);
    gpu::ProjectLossless(&a_->gpu, w.out.lossless, a_->heads, a_->update, m, kWidth, 1536);
    Ops::Round(a_->update, m * kWidth);
    return;
  }

  const bool compact = (native_prefill_.mode != trunk::NativePrefill::kAllFp32Gdp);
  if (!input_panel && skipped == 0 &&
      final_rows::UseHuffmanBrief(m, std::min(64, native_prefill_.mx8_tile_min - 1))) {
    NativeRecurrentBrief(w, m, layer, compact, out_fmt);
    return;
  }

  auto* packed = reinterpret_cast<uint16_t*>(input_panel ? a_->x : a_->gpu.prepared);
  if (!input_panel) {
    native_prefill_detail::EventTimer tm(prof ? &prof->pack_input_ms : nullptr);
    HIP_OK(kernels::g64::PackInput<kWidth>(a_->x, packed, m));
  }

  if (prof) {
    {
      native_prefill_detail::EventTimer tm(&prof->expand_huff_ms);
      HIP_OK(np::ExpandHuffman<3072>(w.q, Tiles()));
      HIP_OK(np::ExpandHuffman<3072>(w.k, Tiles() + np::kGdpQRows * 3072));
      HIP_OK(np::ExpandHuffman<3072>(w.v, Tiles() + np::kGdpVRowOffset * 3072));
      HIP_OK(np::ExpandHuffman<3072>(w.gate, Tiles() + np::kGdpGateRowOffset * 3072));
    }
    {
      native_prefill_detail::EventTimer tm(&prof->tile_gdp_ms);
      if (compact)
        HIP_OK((kernels::native_tile::Launch<kernels::native_tile::Out::kBf16>(
            packed, Tiles(), reinterpret_cast<uint16_t*>(a_->expert_mid), 18432, 3072, m)));
      else
        HIP_OK((kernels::native_tile::Launch<kernels::native_tile::Out::kRounded>(
            packed, Tiles(), a_->expert_mid, 18432, 3072, m)));
    }
  } else {
    HIP_OK(np::ExpandHuffman<3072>(w.q, Tiles()));
    HIP_OK(np::ExpandHuffman<3072>(w.k, Tiles() + np::kGdpQRows * 3072));
    HIP_OK(np::ExpandHuffman<3072>(w.v, Tiles() + np::kGdpVRowOffset * 3072));
    HIP_OK(np::ExpandHuffman<3072>(w.gate, Tiles() + np::kGdpGateRowOffset * 3072));
    if (compact)
      HIP_OK((kernels::native_tile::Launch<kernels::native_tile::Out::kBf16>(
          packed, Tiles(), reinterpret_cast<uint16_t*>(a_->expert_mid), 18432, 3072, m)));
    else
      HIP_OK((kernels::native_tile::Launch<kernels::native_tile::Out::kRounded>(
          packed, Tiles(), a_->expert_mid, 18432, 3072, m)));
  }

  const kernels::GdpRows io{a_->expert_mid, a_->routing, a_->heads, kernels::kGdpInput,
                            kernels::kGdpLogits, kernels::kGdpOutput, true};
  const bool overlap_wo = ((native_prefill_.overlap_mask & 1u) != 0) && !prof;
  uint16_t* wo_tile = Tiles() + native_prefill_detail::kGdpWoTileOffset;
  if (overlap_wo) {
    sidecar_.Run(
        [&](hipStream_t s) { HIP_OK(np::ExpandHuffman<1536>(w.out.lossless, wo_tile, s)); },
        [&] {
          HIP_OK(np::ProjectHuffmanLogits(w.decay, w.beta, packed, a_->routing, m, Tiles()));
          RunNativeGdpScan(w, io, m, layer, compact);
        });
  } else {
    if (prof) {
      {
        native_prefill_detail::EventTimer tm(&prof->expand_huff_ms);
        HIP_OK(kernels::huffman::ExpandRows(w.decay, 0, 24, Tiles(), nullptr));
        HIP_OK(kernels::huffman::ExpandRows(w.beta, 0, 72, Tiles() + size_t(24) * 3072, nullptr));
      }
      {
        native_prefill_detail::EventTimer tm(&prof->tile_gdp_ms);
        const dim3 grid(3, (m + 63) / 64);
        if (m % 64 == 0) np::LogitPanelBf16<true><<<grid, 64>>>(Tiles(), packed, a_->routing, m);
        else np::LogitPanelBf16<false><<<grid, 64>>>(Tiles(), packed, a_->routing, m);
        HIP_OK(hipGetLastError());
      }
    } else {
      HIP_OK(np::ProjectHuffmanLogits(w.decay, w.beta, packed, a_->routing, m, Tiles()));
    }
    RunNativeGdpScan(w, io, m, layer, compact);
    {
      native_prefill_detail::EventTimer tm(prof ? &prof->expand_huff_ms : nullptr);
      HIP_OK(np::ExpandHuffman<1536>(w.out.lossless, wo_tile));
    }
  }

  // The state covers all rows. The first `skipped` rows (whole panels) need no output.
  auto* out_packed = reinterpret_cast<uint16_t*>(a_->gpu.prepared);
  m -= skipped;
  out_packed += size_t(skipped) * 1536;
  {
    native_prefill_detail::EventTimer tm(prof ? &prof->tile_gdp_ms : nullptr);
    if (out_fmt) {
      HIP_OK((nw::ProjectHuffmanTilesBf16<1536>(
          w.out.lossless, out_packed, native_prefill_detail::MixerUpdate(a_->update, m), m, kWidth, wo_tile, true)));
      *out_fmt = nw::BufFormat::kBf16;
    } else {
      HIP_OK((np::ProjectHuffmanTiles<1536, true>(w.out.lossless, out_packed, a_->update, m, kWidth, wo_tile, true)));
    }
  }
}

inline void Network::NativeAttention(const AttentionWeights& w, int m, int pos, int layer,
                                     kernels::native_wide::WideOutLayout wide_out,
                                     kernels::native_wide::BufFormat* out_fmt) {
  namespace np = kernels::native_prefill;
  namespace nw = kernels::native_wide;
  if (out_fmt) *out_fmt = nw::BufFormat::kFp32;
  auto* prof = native_prefill_.profile;
  const bool use_mx8 = UseNativeMx8(m);
  const bool use_bf16 = UseNativeBf16(m);
  auto* packed = reinterpret_cast<uint16_t*>(a_->gpu.prepared);
  const uint16_t* dsa_x_prep = wide_out.dsa_fused ? reinterpret_cast<const uint16_t*>(a_->x) : nullptr;
  const uint16_t* dsa_x_raw =
      wide_out.dsa_fused ? (dsa_x_prep + size_t(kernels::g64::PanelRows(m)) * kWidth) : nullptr;
  const uint16_t* dsa_qn_prep = (wide_out.dsa_fused && wide_out.dsa_q_norm) ? packed : nullptr;

  if (use_mx8) {
    Require(w.q.mx.values && w.k.mx.values && w.v.mx.values && w.iq.mx.values && w.out.mx.values,
            "native DSA MXFP8 weights not loaded");
    if (m >= native_prefill_.mx8_tile_min) {
      if (prof) {
        constexpr size_t query = size_t(4096) * kWidth, narrow = size_t(256) * kWidth;
        const uint16_t* qkv_in = dsa_x_prep ? dsa_x_prep : packed;
        if (!dsa_x_prep) {
          native_prefill_detail::EventTimer tm(&prof->pack_input_ms);
          HIP_OK((kernels::g64::PackInput<kWidth, true>(a_->x, packed, m)));
        }
        {
          native_prefill_detail::EventTimer tm(&prof->expand_mx8_ms);
          HIP_OK(np::ExpandMx8(w.q.mx, Tiles()));
          HIP_OK(np::ExpandMx8(w.k.mx, Tiles() + query));
          HIP_OK(np::ExpandMx8(w.v.mx, Tiles() + query + narrow));
        }
        {
          native_prefill_detail::EventTimer tm(&prof->tile_dsa_ms);
          HIP_OK(kernels::native_tile::MultiplyAttention(qkv_in, Tiles(), a_->q, a_->k, a_->v, m));
        }
      } else if (dsa_x_prep) {
        HIP_OK(nw::ProjectMx8AttentionPrepared(w.q.mx, w.k.mx, w.v.mx, dsa_x_prep, a_->q, a_->k, a_->v, m, Tiles()));
      } else {
        HIP_OK(np::ProjectMx8Attention(w.q.mx, w.k.mx, w.v.mx, a_->x, a_->q, a_->k, a_->v, m, packed, Tiles()));
      }
    } else if (m > 8 && kernels::brief::DenseFits(m, kWidth)) {
      const auto* prepared = Prepare(a_->x, m * kWidth);
      HIP_OK(np::ProjectMx8Short(w.q.mx, prepared, a_->q, m));
      HIP_OK(np::ProjectMx8Short(w.k.mx, prepared, a_->k, m));
      HIP_OK(np::ProjectMx8Short(w.v.mx, prepared, a_->v, m));
    } else {
      const auto* prepared = Prepare(a_->x, m * kWidth);
      HIP_OK(kernels::Mx8Project<true>(w.q.mx, prepared, a_->q, m, 4096, true, nullptr));
      HIP_OK(kernels::Mx8Project<true>(w.k.mx, prepared, a_->k, m, 256, true, nullptr));
      HIP_OK(kernels::Mx8Project<true>(w.v.mx, prepared, a_->v, m, 256, true, nullptr));
    }
  } else {
    const auto* prepared = Prepare(a_->x, m * kWidth);
    if (!w.q.sidecar && UsePanels(m) && w.q.q8.bits == 6 && w.k.q8.bits == 6 && w.v.q8.bits == 6) {
      constexpr size_t query = size_t(4096) * kWidth, narrow = size_t(256) * kWidth;
      auto* tile = Tiles();
      auto* p = tile + query + 2 * narrow;
      HIP_OK(kernels::g64::PackInput<kWidth>(prepared, p, m));
      HIP_OK(kernels::g64::Expand(w.q.q8, tile));
      HIP_OK(kernels::g64::Expand(w.k.q8, tile + query));
      HIP_OK(kernels::g64::Expand(w.v.q8, tile + query + narrow));
      HIP_OK(kernels::g64::MultiplyAttention(p, tile, a_->q, a_->k, a_->v, m));
    } else if (w.q.sidecar && TrunkPanels(m)) {
      auto* p = Tiles() + size_t(4608) * kWidth;
      HIP_OK(kernels::g64::ProjectTrunk(*w.q.sidecar, prepared, a_->q, m, p, Tiles(), 4096, a_->k, a_->v));
    } else if (w.q.sidecar) {
      sidecar_.Run([&](hipStream_t s) {
        trunk::Project(*w.q.sidecar, prepared, a_->q, m, 4096, a_->k, a_->v, DecodeProjection(m), s);
      });
    } else {
      Mx(a_->q, prepared, w.q, m);
      Mx(a_->k, prepared, w.k, m);
      Mx(a_->v, prepared, w.v, m);
    }
  }

  const bool huff_brief = final_rows::UseHuffmanBrief(m, std::min(64, native_prefill_.mx8_tile_min - 1));
  if (use_bf16 && w.ik.lossless.words) {
    if (huff_brief && !dsa_x_raw) {
      HIP_OK(kernels::native_huffman_brief::PackRowMajorBf16(a_->x, packed, size_t(m) * kWidth));
      HIP_OK((kernels::native_huffman_brief::ProjectBf16Input<3072, kernels::native_tile::Out::kRounded>(
          w.ik.lossless, packed, a_->ik, m, 128)));
    } else if (m > 8) {
      const uint16_t* ik_in = dsa_x_raw ? dsa_x_raw : packed;
      if (!dsa_x_raw) {
        native_prefill_detail::EventTimer tm(prof ? &prof->pack_input_ms : nullptr);
        HIP_OK(kernels::g64::PackInput<kWidth>(a_->x, packed, m));
      }
      {
        native_prefill_detail::EventTimer tm(prof ? &prof->expand_huff_ms : nullptr);
        HIP_OK(np::ExpandHuffman<3072>(w.ik.lossless, Tiles()));
      }
      {
        native_prefill_detail::EventTimer tm(prof ? &prof->tile_dsa_ms : nullptr);
        HIP_OK((np::ProjectHuffmanTiles<3072, true>(w.ik.lossless, ik_in, a_->ik, m, 128, Tiles(), true)));
      }
    } else {
      gpu::ProjectLossless(&a_->gpu, w.ik.lossless, a_->x, a_->ik, m, 128, kWidth);
      Ops::Round(a_->ik, m * 128);
    }
  } else {
    Bf(a_->ik, a_->x, w.ik, m, 128);
  }
  {
    native_prefill_detail::EventTimer tm(prof ? &prof->other_ms : nullptr);
    Norm(a_->ik, a_->ik, w.k_norm, m, 128, w.k_bias);
  }

  const int context = pos + m;
  if (context > dsa_detail::topk) {
    if (!dsa_qn_prep) {
      native_prefill_detail::EventTimer tm(prof ? &prof->other_ms : nullptr);
      Norm(a_->temp, a_->x, w.q_norm, m, kWidth, w.q_bias);
    }
    if (use_mx8) {
      if (m >= native_prefill_.mx8_tile_min) {
        const uint16_t* iq_in = dsa_qn_prep ? dsa_qn_prep : packed;
        if (!dsa_qn_prep) {
          native_prefill_detail::EventTimer tm(prof ? &prof->pack_input_ms : nullptr);
          HIP_OK((kernels::g64::PackInput<kWidth, true>(a_->temp, packed, m)));
        }
        {
          native_prefill_detail::EventTimer tm(prof ? &prof->expand_mx8_ms : nullptr);
          HIP_OK(np::ExpandMx8(w.iq.mx, Tiles()));
        }
        {
          native_prefill_detail::EventTimer tm(prof ? &prof->tile_dsa_ms : nullptr);
          HIP_OK(np::ProjectMx8Tiles(w.iq.mx, iq_in, a_->iq, m, Tiles(), true));
        }
      } else if (m > 8 && kernels::brief::DenseFits(m, kWidth)) {
        HIP_OK(np::ProjectMx8Short(w.iq.mx, Prepare(a_->temp, m * kWidth), a_->iq, m));
      } else {
        HIP_OK(kernels::Mx8Project<true>(w.iq.mx, Prepare(a_->temp, m * kWidth), a_->iq, m, 512, true, nullptr));
      }
    } else {
      Mx(a_->iq, Prepare(a_->temp, m * kWidth), w.iq, m);
    }
    if (use_bf16 && w.iw.lossless.words) {
      if (m > 8) {
        native_prefill_detail::EventTimer tm(prof ? &prof->tile_dsa_ms : nullptr);
        if (dsa_x_raw) {
          HIP_OK(nw::ProjectHuffmanNarrowPanel(w.iw.lossless, dsa_x_raw, a_->iw, m, 4, Tiles()));
        } else {
          HIP_OK(np::ProjectHuffmanNarrow(w.iw.lossless, a_->x, a_->iw, m, 4, Tiles()));
        }
      } else {
        gpu::ProjectLossless(&a_->gpu, w.iw.lossless, a_->x, a_->iw, m, 4, kWidth);
        Ops::Round(a_->iw, m * 4);
      }
    } else {
      Bf(a_->iw, a_->x, w.iw, m, 4);
    }
  }

  const bool overlap_wo = use_mx8 && m >= native_prefill_.mx8_tile_min &&
                          ((native_prefill_.overlap_mask & 2u) != 0) && !prof;
  uint16_t* wo_tile = Tiles() + native_prefill_detail::kDsaWoTileOffset;
  if (overlap_wo) {
    sidecar_.Run(
        [&](hipStream_t s) { HIP_OK(np::ExpandMx8(w.out.mx, wo_tile, s)); },
        [&] {
          slot_->kv[layer].Attend(&a_->gpu.attention, a_->q, a_->k, a_->v, a_->iq, a_->ik, a_->iw, a_->heads,
                                  pos, m, layer == kDsa, exact_, prefill_, Tiles(),
                                  layer == kDsa ? draft_fork_ : fork_);
        });
    HIP_OK((kernels::g64::PackInput<4096, true>(a_->heads, packed, m)));
    if (out_fmt) {
      HIP_OK(nw::ProjectMx8TilesBf16(w.out.mx, packed, native_prefill_detail::MixerUpdate(a_->update, m), m,
                                     wo_tile, true));
      *out_fmt = nw::BufFormat::kBf16;
    } else {
      HIP_OK(np::ProjectMx8Tiles(w.out.mx, packed, a_->update, m, wo_tile, true));
    }
    return;
  }

  const bool native_attend = !exact_ && prefill_ && layer != kDsa && !fork_.Branched();
  const bool dsa_panel =
      native_attend && use_mx8 && final_rows::UseNativePanelPath(m, native_prefill_.mx8_tile_min);
  {
    native_prefill_detail::EventTimer tm(prof ? &prof->dsa_attend_ms : nullptr);
    if (native_attend) {
      slot_->kv[layer].AttendNative(&a_->gpu.attention, a_->q, a_->k, a_->v, a_->iq, a_->ik, a_->iw,
                                    a_->heads, dsa_panel ? reinterpret_cast<uint16_t*>(a_->heads) : nullptr,
                                    pos, m, Tiles(), 512);
    } else {
      slot_->kv[layer].Attend(&a_->gpu.attention, a_->q, a_->k, a_->v, a_->iq, a_->ik, a_->iw, a_->heads,
                              pos, m, layer == kDsa, exact_, prefill_, Tiles(),
                              layer == kDsa ? draft_fork_ : fork_);
    }
  }
  if (use_mx8) {
    if (m >= native_prefill_.mx8_tile_min) {
      auto* heads_packed = dsa_panel ? reinterpret_cast<uint16_t*>(a_->heads) : packed;
      if (!dsa_panel) {
        native_prefill_detail::EventTimer tm(prof ? &prof->pack_input_ms : nullptr);
        HIP_OK((kernels::g64::PackInput<4096, true>(a_->heads, packed, m)));
      }
      {
        native_prefill_detail::EventTimer tm(prof ? &prof->expand_mx8_ms : nullptr);
        HIP_OK(np::ExpandMx8(w.out.mx, Tiles()));
      }
      {
        native_prefill_detail::EventTimer tm(prof ? &prof->tile_dsa_ms : nullptr);
        if (out_fmt) {
          HIP_OK((kernels::native_tile::Launch<kernels::native_tile::Out::kBf16>(
              heads_packed, Tiles(), native_prefill_detail::MixerUpdate(a_->update, m), w.out.mx.n, w.out.mx.k, m)));
          *out_fmt = nw::BufFormat::kBf16;
        } else {
          HIP_OK((kernels::native_tile::Launch<kernels::native_tile::Out::kRounded>(
              heads_packed, Tiles(), a_->update, w.out.mx.n, w.out.mx.k, m)));
        }
      }
    } else if (m > 8 && kernels::brief::DenseFits(m, 4096)) {
      HIP_OK(np::ProjectMx8Short(w.out.mx, Prepare(a_->heads, m * 4096), a_->update, m));
    } else {
      HIP_OK(kernels::Mx8Project<true>(w.out.mx, Prepare(a_->heads, m * 4096), a_->update, m, kWidth, true, nullptr));
    }
    return;
  }
  if (w.out.sidecar && TrunkPanels(m)) {
    HIP_OK(kernels::g64::ProjectTrunk<true>(*w.out.sidecar, a_->heads, a_->update, m, packed, Tiles(), kWidth));
    return;
  }
  Mx(a_->update, Prepare(a_->heads, m * 4096), w.out, m);
}

inline void Network::NativeDense(const DenseWeights& w, int m, bool w1_pre, uint16_t* tw1,
                                 bool w2_pre, uint16_t* tw2, bool input_panel,
                                 kernels::native_wide::BufFormat* out_fmt) {
  namespace np = kernels::native_prefill;
  namespace nw = kernels::native_wide;
  if (out_fmt) *out_fmt = nw::BufFormat::kFp32;
  auto* prof = native_prefill_.profile;
  Require(w.w1.mx.values && w.w2.mx.values, "native dense/shared MXFP8 weights not loaded");
  if (m >= native_prefill_.mx8_tile_min) {
    auto* packed = reinterpret_cast<uint16_t*>(a_->gpu.prepared);
    const uint16_t* x_panel = input_panel ? reinterpret_cast<const uint16_t*>(a_->x) : packed;
    auto* mid = reinterpret_cast<uint16_t*>(a_->mid);
    uint16_t* tile1 = tw1 ? tw1 : Tiles();
    uint16_t* tile2 = tw2 ? tw2 : Tiles();
    if (prof) {
      if (!input_panel) {
        native_prefill_detail::EventTimer tm(&prof->pack_input_ms);
        HIP_OK((kernels::g64::PackInput<kWidth, true>(a_->x, packed, m)));
      }
      if (!w1_pre) {
        native_prefill_detail::EventTimer tm(&prof->expand_mx8_ms);
        HIP_OK(np::ExpandMx8(w.w1.mx, tile1));
      }
      {
        native_prefill_detail::EventTimer tm(&prof->tile_dense_ms);
        HIP_OK((kernels::g64::MultiplyTiles<128, true>(x_panel, tile1, mid, w.w1.mx.n, w.w1.mx.k, m,
                                                       a_->gpu.dense_activation)));
      }
      if (!w2_pre) {
        native_prefill_detail::EventTimer tm(&prof->expand_mx8_ms);
        HIP_OK(np::ExpandMx8(w.w2.mx, tile2));
      }
      {
        native_prefill_detail::EventTimer tm(&prof->tile_dense_ms);
        if (out_fmt) {
          HIP_OK(kernels::native_tile::MultiplyBf16(mid, tile2, reinterpret_cast<uint16_t*>(a_->update), w.w2.mx.n, w.w2.mx.k, m));
          *out_fmt = nw::BufFormat::kBf16;
        } else {
          HIP_OK(kernels::g64::MultiplyPanel<true>(mid, tile2, a_->update, w.w2.mx.n, w.w2.mx.k, m));
        }
      }
    } else if (input_panel) {
      HIP_OK(nw::ProjectMx8DensePairPrepared(w.w1.mx, w.w2.mx, x_panel, a_->update, out_fmt != nullptr, m,
                                             mid, tile1, tile2, a_->gpu.dense_activation, w1_pre, w2_pre));
      if (out_fmt) *out_fmt = nw::BufFormat::kBf16;
    } else if (out_fmt) {
      HIP_OK(nw::ProjectMx8DensePairBf16(w.w1.mx, w.w2.mx, a_->x, reinterpret_cast<uint16_t*>(a_->update), m, packed,
                                         mid, tile1, tile2, a_->gpu.dense_activation, w1_pre, w2_pre));
      *out_fmt = nw::BufFormat::kBf16;
    } else {
      HIP_OK(np::ProjectMx8DensePair(w.w1.mx, w.w2.mx, a_->x, a_->update, m, packed, mid, tile1, tile2,
                                     a_->gpu.dense_activation, w1_pre, w2_pre));
    }
    return;
  }
  const auto* prepared = Prepare(a_->x, m * kWidth);
  if (m > 8 && kernels::brief::DenseFits(m, kWidth)) {
    HIP_OK(np::ProjectMx8Short(w.w1.mx, prepared, a_->mid, m));
    const int count = m * w.w1.n;
    kernels::linear::InputKernel<true><<<count / 256, 256>>>(a_->mid, a_->gpu.prepared, count, true);
    HIP_OK(hipGetLastError());
    HIP_OK(np::ProjectMx8Short(w.w2.mx, a_->gpu.prepared, a_->update, m));
    return;
  }
  HIP_OK(kernels::Mx8Project<true>(w.w1.mx, prepared, a_->mid, m, w.w1.n, true, nullptr));
  const int count = m * w.w1.n;
  kernels::linear::InputKernel<true><<<count / 256, 256>>>(a_->mid, a_->gpu.prepared, count, true);
  HIP_OK(hipGetLastError());
  HIP_OK(kernels::Mx8Project<true>(w.w2.mx, a_->gpu.prepared, a_->update, m, kWidth, true, nullptr));
}

inline void Network::NativeMixture(const ExpertWeights& w, int m, bool shortcut_panel, bool input_panel,
                                   kernels::native_wide::BufFormat* out_fmt) {
  namespace np = kernels::native_prefill;
  namespace nw = kernels::native_wide;
  if (out_fmt) *out_fmt = nw::BufFormat::kFp32;
  auto* prof = native_prefill_.profile;
  const bool use_bf16 = UseNativeBf16(m);
  const bool use_mx8 = UseNativeMx8(m);
  const bool both_bf16 = (out_fmt != nullptr) && use_bf16 && m > 8 && use_mx8 && m >= native_prefill_.mx8_tile_min;
  const bool huff_brief = final_rows::UseHuffmanBrief(m, std::min(64, native_prefill_.mx8_tile_min - 1));

  if (use_bf16) {
    Require(w.gate.lossless.words && w.down.lossless.words && w.up.lossless.words,
            "native MoE wrapper BF16 Huffman weights not loaded");
    if (huff_brief && !shortcut_panel) {
      auto* x_bf16 = reinterpret_cast<uint16_t*>(a_->gpu.prepared);
      {
        native_prefill_detail::EventTimer tm(prof ? &prof->pack_input_ms : nullptr);
        HIP_OK(kernels::native_huffman_brief::PackRowMajorBf16(a_->shortcut, x_bf16, size_t(m) * kWidth));
      }
      {
        native_prefill_detail::EventTimer tm(prof ? &prof->tile_moe_wrap_ms : nullptr);
        HIP_OK((kernels::native_huffman_brief::ProjectBf16Input<3072, kernels::native_tile::Out::kFloat>(
            w.down.lossless, x_bf16, a_->down, m, kLatent)));
        HIP_OK((kernels::native_huffman_brief::ProjectBf16Input<3072, kernels::native_tile::Out::kFloat>(
            w.gate.lossless, x_bf16, a_->routing, m, kExperts)));
      }
    } else if (m > 8) {
      auto* packed = reinterpret_cast<uint16_t*>(shortcut_panel ? a_->shortcut : a_->gpu.prepared);
      if (!shortcut_panel) {
        native_prefill_detail::EventTimer tm(prof ? &prof->pack_input_ms : nullptr);
        HIP_OK(kernels::g64::PackInput<kWidth>(a_->shortcut, packed, m));
      }
      {
        native_prefill_detail::EventTimer tm(prof ? &prof->expand_huff_ms : nullptr);
        HIP_OK(np::ExpandHuffman<3072>(w.down.lossless, Tiles()));
      }
      {
        native_prefill_detail::EventTimer tm(prof ? &prof->tile_moe_wrap_ms : nullptr);
        HIP_OK((np::ProjectHuffmanTiles<3072, false>(w.down.lossless, packed, a_->down, m, kLatent, Tiles(), true)));
      }
      {
        native_prefill_detail::EventTimer tm(prof ? &prof->expand_huff_ms : nullptr);
        HIP_OK(np::ExpandHuffman<3072>(w.gate.lossless, Tiles()));
      }
      {
        native_prefill_detail::EventTimer tm(prof ? &prof->tile_moe_wrap_ms : nullptr);
        HIP_OK((np::ProjectHuffmanTiles<3072, false>(w.gate.lossless, packed, a_->routing, m, kExperts, Tiles(), true)));
      }
    } else {
      gpu::ProjectLossless(&a_->gpu, w.gate.lossless, a_->shortcut, a_->routing, m, kExperts, kWidth);
      gpu::ProjectLossless(&a_->gpu, w.down.lossless, a_->shortcut, a_->down, m, kLatent, kWidth);
    }
  } else if (UsePanels(m)) {
    auto* packed = reinterpret_cast<uint16_t*>(shortcut_panel ? a_->shortcut : a_->gpu.prepared);
    if (!shortcut_panel) HIP_OK(kernels::g64::PackInput<kWidth>(a_->shortcut, packed, m));
    HIP_OK(kernels::g64::ProjectGate<false>(w.down.q8, packed, a_->down, m));
    HIP_OK(kernels::g64::ProjectGate<false>(w.gate.q8, packed, a_->routing, m));
  } else {
    Bf(a_->routing, a_->shortcut, w.gate, m, kExperts, kWidth, false);
    Bf(a_->down, a_->shortcut, w.down, m, kLatent, kWidth, false);
  }

  const bool dyn = DynamicRouted(m);
  const bool ov_up = use_bf16 && m > 8 && !huff_brief && ((native_prefill_.overlap_mask & 4u) != 0) && !prof && !dyn;
  const bool ov_sh = use_mx8 && m >= native_prefill_.mx8_tile_min &&
                     ((native_prefill_.overlap_mask & 8u) != 0) && !prof && !dyn;
  uint16_t* up_tile = Tiles() + native_prefill_detail::kMoeUpTileOffset;
  uint16_t* w1_tile = Tiles() + native_prefill_detail::kMoeW1TileOffset;
  uint16_t* w2_tile = Tiles() + native_prefill_detail::kMoeW2TileOffset;

  const bool fast_bf16_experts = prefill_ && !exact_ && !dyn && use_bf16 && m > 8;
  auto run_experts = [&] {
    native_prefill_detail::EventTimer tm(prof ? &prof->experts_ms : nullptr);
    if (dyn) {
      RoutedMixture(w, m);
      return;
    }
    const float* bptr = UniformBiasPtr(w, m, false);
    auto* const expert_out = reinterpret_cast<uint16_t*>(a_->gpu.expert_out);
    if (fast_bf16_experts && m > kernels::linear::kShortPass) {
      HIP_OK(kernels::native_route::Launch(a_->routing, bptr, a_->down, a_->indices, a_->weights, expert_out, m));
    } else {
      gpu::RouteAndPrepare(a_->indices, a_->weights, a_->routing, bptr, a_->down, m);
    }
    if (RouteDumpActive()) DumpGpuIndices(w.moe_index, m, false);
    if (fast_bf16_experts) {
      HIP_OK(kernels::native_experts::PrefillExpertsAndMixPanel(
          w.table, a_->indices, a_->weights, w.norm, a_->down,
          reinterpret_cast<uint16_t*>(a_->expert_mid), expert_out,
          reinterpret_cast<uint16_t*>(a_->mixture),
          a_->gpu.activation, a_->gpu.tiles, a_->gpu.perm, a_->gpu.ordinal, m));
    } else {
      gpu::Experts(&a_->gpu, w.table, a_->indices, a_->down, a_->expert_mid, a_->gpu.expert_out, m,
                   false, prefill_, false);
      gpu::MixAndNormalize(a_->mixture, a_->gpu.expert_out, a_->weights, w.norm, m);
    }
  };

  if (ov_up || ov_sh) {
    sidecar_.Run(
        [&](hipStream_t s) {
          if (ov_up) HIP_OK(np::ExpandHuffman<768>(w.up.lossless, up_tile, s));
          if (ov_sh) {
            HIP_OK(np::ExpandMx8(w.shared.w1.mx, w1_tile, s));
            HIP_OK(np::ExpandMx8(w.shared.w2.mx, w2_tile, s));
          }
        },
        run_experts);
  } else {
    run_experts();
  }

  if (use_bf16) {
    if (huff_brief) {
      auto* mix_bf16 = reinterpret_cast<uint16_t*>(a_->gpu.prepared);
      {
        native_prefill_detail::EventTimer tm(prof ? &prof->pack_input_ms : nullptr);
        if (fast_bf16_experts) {
          HIP_OK(kernels::native_huffman_brief::UnpackPanelToRowMajorBf16<kLatent>(
              reinterpret_cast<const uint16_t*>(a_->mixture), mix_bf16, m));
        } else {
          HIP_OK(kernels::native_huffman_brief::PackRowMajorBf16(a_->mixture, mix_bf16, size_t(m) * kLatent));
        }
      }
      {
        native_prefill_detail::EventTimer tm(prof ? &prof->tile_moe_wrap_ms : nullptr);
        HIP_OK((kernels::native_huffman_brief::ProjectBf16Input<768, kernels::native_tile::Out::kRounded>(
            w.up.lossless, mix_bf16, a_->routed, m, kWidth)));
      }
    } else if (m > 8) {
      auto* packed = reinterpret_cast<uint16_t*>(fast_bf16_experts ? a_->mixture : a_->gpu.prepared);
      if (!fast_bf16_experts) {
        native_prefill_detail::EventTimer tm(prof ? &prof->pack_input_ms : nullptr);
        HIP_OK(kernels::g64::PackInput<kLatent>(a_->mixture, packed, m));
      }
      if (!ov_up) {
        native_prefill_detail::EventTimer tm(prof ? &prof->expand_huff_ms : nullptr);
        HIP_OK(np::ExpandHuffman<768>(w.up.lossless, up_tile));
      }
      {
        native_prefill_detail::EventTimer tm(prof ? &prof->tile_moe_wrap_ms : nullptr);
        if (both_bf16) {
          HIP_OK((nw::ProjectHuffmanTilesBf16<768>(
              w.up.lossless, packed, reinterpret_cast<uint16_t*>(a_->routed), m, kWidth, up_tile, true)));
        } else {
          HIP_OK((np::ProjectHuffmanTiles<768, true>(w.up.lossless, packed, a_->routed, m, kWidth, up_tile, true)));
        }
      }
    } else {
      gpu::ProjectLossless(&a_->gpu, w.up.lossless, a_->mixture, a_->routed, m, kWidth, kLatent);
      Ops::Round(a_->routed, m * kWidth);
    }
  } else {
    Bf(a_->routed, a_->mixture, w.up, m, kWidth, kLatent);
  }

  if (use_mx8) {
    NativeDense(w.shared, m, ov_sh, ov_sh ? w1_tile : nullptr, ov_sh, ov_sh ? w2_tile : nullptr,
                input_panel, both_bf16 ? out_fmt : nullptr);
  } else {
    Dense(w.shared, m);
  }
}

inline void Network::NativeHead(const float* h, int m, bool fetch) {
  dflash_wide_logits_ = false;
  screened_ = false;
  HIP_OK(kernels::huffman::Project(plan_.head, h, a_->logits, m, nullptr));
  if (!fetch) return;
  host_.resize(size_t(m) * kVocab);
  Buffer::Fetch(host_.data(), a_->logits, host_.size() * sizeof(float));
  logit_rows_ = m;
}
}  // namespace crucible::nemochonk
