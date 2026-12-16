// Compact portable prefix snapshot for deepseek_v41 (DeepseekV41ForCausalLM).
// Serializes only occupied rows up to `pos` (sliding window rings, optional DSpark MTP window rings,
// compressed KV latents, sparse indexer keys, partial-group FP32 compressor state, and Engram hash history).
// Pure host C++20 with zero HIP dependency; supports both DeepseekV41CpuState and Dsv41DeviceState via StateView.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

#include "arena_plan.h"
#include "config.h"
#include "cpu_ref.h"
#include "dspark.h"
#include "engram_reader.h"

namespace crucible::deepseekv41 {

// Pure-host StateView adapter for DeepseekV41CpuState + optional DeepseekV41DsparkCpuState.
struct Dsv41CpuStateView {
  const DeepseekV41Config& cfg;
  DeepseekV41CpuState& cpu;
  DeepseekV41DsparkCpuState* dspark = nullptr;
  std::vector<int> kv_src_ratios;

  Dsv41CpuStateView(const DeepseekV41Config& c, DeepseekV41CpuState& s, DeepseekV41DsparkCpuState* d = nullptr)
      : cfg(c), cpu(s), dspark(d) {
    kv_src_ratios.reserve(cfg.kv_source_layer_ids.size());
    for (int lid : cfg.kv_source_layer_ids) kv_src_ratios.push_back(std::max(1, cfg.CompressRatio(lid)));
  }

  int Pos() const noexcept { return cpu.pos; }
  int MtpPos() const noexcept { return dspark ? dspark->pos : 0; }
  int MaxSeqLen() const noexcept { return cpu.max_seq_len; }
  int NumLayers() const noexcept { return static_cast<int>(cpu.window_kv_cache.size()); }
  int NumKvSources() const noexcept { return static_cast<int>(kv_src_ratios.size()); }
  int NumMtpLayers() const noexcept {
    return dspark ? static_cast<int>(dspark->mtp_window_kv_cache.size()) : 0;
  }
  int SlidingWindow() const noexcept { return cfg.geom.sliding_window; }
  int HeadDim() const noexcept { return cfg.geom.head_dim; }
  int KvSrcRatio(int s) const noexcept { return kv_src_ratios[static_cast<size_t>(s)]; }
  bool Native() const noexcept { return false; }

  size_t WindowRowBytes() const noexcept { return static_cast<size_t>(cfg.geom.head_dim) * sizeof(float); }
  size_t CompressRowBytes() const noexcept { return static_cast<size_t>(cfg.geom.head_dim) * sizeof(float); }
  size_t IndexerRowBytes() const noexcept { return static_cast<size_t>(cfg.geom.index_head_dim) * sizeof(float); }

  void* WindowKvPtr(int l) const noexcept { return cpu.window_kv_cache[static_cast<size_t>(l)].data(); }
  void* MtpWindowKvPtr(int m) const noexcept { return dspark->mtp_window_kv_cache[static_cast<size_t>(m)].data(); }
  void* CompressKvPtr(int s) const noexcept { return cpu.compress_kv_cache[static_cast<size_t>(s)].data(); }
  void* IndexKPtr(int s) const noexcept { return cpu.index_k_cache[static_cast<size_t>(s)].data(); }
  void* CompKvStatePtr(int s) const noexcept {
    auto& v = cpu.comp_kv_state[static_cast<size_t>(s)];
    return v.empty() ? nullptr : v.data();
  }
  void* CompScoreStatePtr(int s) const noexcept {
    auto& v = cpu.comp_score_state[static_cast<size_t>(s)];
    return v.empty() ? nullptr : v.data();
  }

  const EngramHashState::History& EngramCache() const noexcept { return cpu.engram_hash.Cache(); }
  void RestoreEngramCache(const EngramHashState::History& h) const { cpu.engram_hash.RestoreCache(h); }

  void CopyToHost(void* dst, const void* src, size_t n) const {
    if (n > 0) std::memcpy(dst, src, n);
  }
  void CopyFromHost(void* dst, const void* src, size_t n) const {
    if (n > 0) std::memcpy(dst, src, n);
  }
  void ZeroState(void* dst, size_t n) const {
    if (n > 0) std::memset(dst, 0, n);
  }
  void Sync() const noexcept {}

  void SetRestoredMeta(int new_pos, int new_mtp_pos, bool dec_valid) const noexcept {
    cpu.pos = new_pos;
    cpu.decoder_window_valid = dec_valid;
    if (dspark) dspark->pos = new_mtp_pos;
  }
};

struct Dsv41PrefixSnapshot {
  int pos = 0;
  int mtp_pos = 0;
  int n_window_layers = 0;
  int n_mtp_layers = 0;
  int n_kv_sources = 0;
  bool decoder_window_valid = false;
  bool mtp_window_valid = false;
  bool exact_mode = false;
  bool native = true;
  size_t payload_bytes = 0;
  std::unique_ptr<uint8_t[]> data;
  EngramHashState::History engram_history;

  static int WindowLayersToSave(int total_layers, bool dec_valid) noexcept {
    if (dec_valid) return total_layers;
    return std::min(total_layers, Dsv41PrefillPlan::kDecoder);
  }

  template <class StateView, class Visit>
  static void VisitRegions(const StateView& view, int target_pos, int win_layers, int mtp_layers, Visit visit) {
    const int W = view.SlidingWindow();
    const size_t win_rows = static_cast<size_t>(std::min(target_pos, W));
    const size_t win_bytes = CheckedMul(win_rows, view.WindowRowBytes(), "snap_window_kv");
    for (int l = 0; l < win_layers; ++l) {
      if (win_bytes > 0) visit(view.WindowKvPtr(l), win_bytes);
    }
    for (int m = 0; m < mtp_layers; ++m) {
      if (win_bytes > 0) visit(view.MtpWindowKvPtr(m), win_bytes);
    }
    const int n_src = view.NumKvSources();
    const size_t hd = static_cast<size_t>(view.HeadDim());
    for (int s = 0; s < n_src; ++s) {
      const int r = view.KvSrcRatio(s);
      const size_t comp_rows = static_cast<size_t>(target_pos / std::max(1, r));
      const size_t comp_bytes = CheckedMul(comp_rows, view.CompressRowBytes(), "snap_compress_kv");
      const size_t idx_bytes = CheckedMul(comp_rows, view.IndexerRowBytes(), "snap_index_k");
      if (comp_bytes > 0) visit(view.CompressKvPtr(s), comp_bytes);
      if (idx_bytes > 0) visit(view.IndexKPtr(s), idx_bytes);
      if (r > 1) {
        const size_t st_bytes = CheckedMul(CheckedMul(static_cast<size_t>(r), hd, "snap_comp_hd"), sizeof(float),
                                           "snap_comp_state");
        if (void* kv_p = view.CompKvStatePtr(s)) visit(kv_p, st_bytes);
        if (void* sc_p = view.CompScoreStatePtr(s)) visit(sc_p, st_bytes);
      }
    }
  }

  template <class StateView>
  static size_t ComputePayloadBytes(const StateView& view, int target_pos, bool dec_valid, bool mtp_valid) {
    if (target_pos < 0 || target_pos > view.MaxSeqLen()) {
      throw std::out_of_range("deepseek_v41 prefix_snapshot: pos out of range");
    }
    const int win_layers = WindowLayersToSave(view.NumLayers(), dec_valid);
    const int mtp_layers = (mtp_valid && target_pos > 0) ? view.NumMtpLayers() : 0;
    uint64_t total = 0;
    VisitRegions(view, target_pos, win_layers, mtp_layers, [&](void*, size_t n) {
      total = CheckedAdd(total, static_cast<uint64_t>(n), "snap_payload");
    });
    if (total > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
      throw std::overflow_error("deepseek_v41 prefix_snapshot: payload exceeds size_t");
    }
    return static_cast<size_t>(total);
  }

  template <class StateView>
  static size_t EstimateBytes(const StateView& view, bool dec_valid, bool mtp_valid) {
    const int target_pos = view.Pos();
    const size_t payload = ComputePayloadBytes(view, target_pos, dec_valid, mtp_valid);
    const size_t eng_len = std::min(view.EngramCache().size(), static_cast<size_t>(std::max(0, target_pos)));
    const uint64_t eng_b = CheckedMul(static_cast<uint64_t>(eng_len), sizeof(int32_t), "snap_engram");
    const uint64_t total = CheckedAdd(CheckedAdd(static_cast<uint64_t>(payload), eng_b, "snap_total"),
                                      static_cast<uint64_t>(sizeof(Dsv41PrefixSnapshot)), "snap_struct");
    if (total > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
      throw std::overflow_error("deepseek_v41 prefix_snapshot: total bytes exceed size_t");
    }
    return static_cast<size_t>(total);
  }

  size_t Bytes() const {
    const uint64_t eng_b = CheckedMul(static_cast<uint64_t>(engram_history.size()), sizeof(int32_t), "snap_engram");
    const uint64_t total = CheckedAdd(CheckedAdd(static_cast<uint64_t>(payload_bytes), eng_b, "snap_total"),
                                      static_cast<uint64_t>(sizeof(Dsv41PrefixSnapshot)), "snap_struct");
    if (total > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
      throw std::overflow_error("deepseek_v41 prefix_snapshot: Bytes overflow");
    }
    return static_cast<size_t>(total);
  }

  template <class StateView>
  static Dsv41PrefixSnapshot Capture(const StateView& view, bool dec_valid, bool mtp_valid, bool exact) {
    const int target_pos = view.Pos();
    if (target_pos < 0 || target_pos > view.MaxSeqLen()) {
      throw std::out_of_range("deepseek_v41 prefix_snapshot: capture pos out of range");
    }
    const bool save_mtp = mtp_valid && view.NumMtpLayers() > 0 && (target_pos == 0 || view.MtpPos() == target_pos);
    const int win_layers = WindowLayersToSave(view.NumLayers(), dec_valid);
    const int mtp_layers = (save_mtp && target_pos > 0) ? view.NumMtpLayers() : 0;
    const size_t bytes = ComputePayloadBytes(view, target_pos, dec_valid, save_mtp);

    Dsv41PrefixSnapshot snap;
    snap.pos = target_pos;
    snap.mtp_pos = save_mtp ? target_pos : 0;
    snap.n_window_layers = win_layers;
    snap.n_mtp_layers = mtp_layers;
    snap.n_kv_sources = view.NumKvSources();
    snap.decoder_window_valid = dec_valid;
    snap.mtp_window_valid = save_mtp;
    snap.exact_mode = exact;
    snap.native = view.Native();
    snap.payload_bytes = bytes;
    if (bytes > 0) {
      snap.data = std::make_unique_for_overwrite<uint8_t[]>(bytes);
      uint8_t* dst = snap.data.get();
      VisitRegions(view, target_pos, win_layers, mtp_layers, [&](void* ptr, size_t n) {
        view.CopyToHost(dst, ptr, n);
        dst += n;
      });
      view.Sync();
    }
    const auto& eng = view.EngramCache();
    const size_t keep = std::min(eng.size(), static_cast<size_t>(target_pos));
    snap.engram_history.assign(eng.begin(), eng.begin() + static_cast<ptrdiff_t>(keep));
    return snap;
  }

  template <class StateView>
  void Restore(StateView& view) const {
    if (pos < 0 || pos > view.MaxSeqLen()) {
      throw std::out_of_range("deepseek_v41 prefix_snapshot: restore pos exceeds slot capacity");
    }
    if (native != view.Native() || n_kv_sources != view.NumKvSources() || n_window_layers < 0 || n_mtp_layers < 0 ||
        n_window_layers > view.NumLayers() || n_mtp_layers > view.NumMtpLayers()) {
      throw std::invalid_argument("deepseek_v41 prefix_snapshot: incompatible target state layout");
    }
    const size_t expected = ComputePayloadBytes(view, pos, decoder_window_valid, n_mtp_layers > 0);
    if (expected != payload_bytes) {
      throw std::invalid_argument("deepseek_v41 prefix_snapshot: payload byte mismatch");
    }
    if (payload_bytes > 0) {
      if (!data) throw std::invalid_argument("deepseek_v41 prefix_snapshot: null payload");
      const uint8_t* src = data.get();
      VisitRegions(view, pos, n_window_layers, n_mtp_layers, [&](void* ptr, size_t n) {
        view.CopyFromHost(ptr, src, n);
        src += n;
      });
    }
    // Zero unsaved ring tails and unsaved decoder/MTP window layers so restored memory has no stale residue.
    const int W = view.SlidingWindow();
    const size_t row_b = view.WindowRowBytes();
    const size_t full_win_b = CheckedMul(static_cast<size_t>(W), row_b, "snap_zero_win");
    if (pos < W) {
      const size_t off_b = CheckedMul(static_cast<size_t>(pos), row_b, "snap_zero_off");
      const size_t tail_b = full_win_b - off_b;
      for (int l = 0; l < n_window_layers; ++l) {
        view.ZeroState(static_cast<uint8_t*>(view.WindowKvPtr(l)) + off_b, tail_b);
      }
      for (int m = 0; m < n_mtp_layers; ++m) {
        view.ZeroState(static_cast<uint8_t*>(view.MtpWindowKvPtr(m)) + off_b, tail_b);
      }
    }
    for (int l = n_window_layers; l < view.NumLayers(); ++l) {
      view.ZeroState(view.WindowKvPtr(l), full_win_b);
    }
    for (int m = n_mtp_layers; m < view.NumMtpLayers(); ++m) {
      view.ZeroState(view.MtpWindowKvPtr(m), full_win_b);
    }
    view.Sync();
    view.RestoreEngramCache(engram_history);
    view.SetRestoredMeta(pos, mtp_window_valid ? mtp_pos : 0, decoder_window_valid);
  }
};

}  // namespace crucible::deepseekv41
