// Pure-host DSpark MTP speculative decode, DFlash allocation, tap collector, rollback and exact verify law
// for inkling2_loop (Inkling 2 Mini / Tiny).
// Rank 3 (model/inkling2): stays below runtime/ and uses callbacks for token draws and provisional penalty updates,
// matching Crucible's exact keyed sampling verify discipline (engine/runtime/sampling_penalty.h MatchAccept).
#pragma once

#include "../../runtime/dflash_accept.h"
#include "arena_plan.h"
#include "cpu_forward.h"
#include "dflash_geometry.h"
#include "geometry.h"
#include "mtp_cpu_forward.h"
#include "mtp_geometry.h"
#include "state.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace crucible::inkling2 {

inline constexpr int kInkling2MaxSpecDrafts = 16;

// Collects target trunk hidden-state taps at `mtp_geom.target_layer_ids` (1-based logical visit indices)
// into a flat [n_tokens, num_taps, hidden] FP32 buffer for WarmMtpContext / WarmMtpContextGpu.
class Inkling2TapCollector {
 public:
  Inkling2TapCollector(const Inkling2MtpGeometry& g, int n_tokens)
      : geom_(g), n_tokens_(n_tokens) {
    if (!g.IsValid()) throw std::invalid_argument("inkling2 spec: invalid MTP geometry for tap collector");
    if (n_tokens < 0) throw std::invalid_argument("inkling2 spec: negative token count for tap collector");
    app_mask_ = 0;
    for (int k = 0; k < g.num_taps; ++k) {
      const int app0 = g.target_layer_ids[size_t(k)] - 1;
      if (app0 >= 0 && app0 < 64) app_mask_ |= (uint64_t(1) << app0);
    }
    const size_t total = CheckedMul3(size_t(n_tokens), size_t(g.num_taps), size_t(g.hidden));
    buf_.assign(total, 0.0f);
  }

  uint64_t AppMask() const noexcept { return app_mask_; }
  int NumTokens() const noexcept { return n_tokens_; }
  const float* Data() const noexcept { return buf_.data(); }

  // Records a target `on_app(app_idx, [chunk_tokens * hidden])` slice starting at `token_offset`.
  void RecordApp(int app_idx, const std::vector<float>& h_chunk, int token_offset, int chunk_tokens) {
    int tap_k = -1;
    for (int k = 0; k < geom_.num_taps; ++k) {
      if (geom_.target_layer_ids[size_t(k)] - 1 == app_idx) {
        tap_k = k;
        break;
      }
    }
    if (tap_k < 0) return;
    const size_t d = size_t(geom_.hidden);
    if (token_offset < 0 || chunk_tokens < 0 || token_offset > n_tokens_ || chunk_tokens > n_tokens_ - token_offset) {
      throw std::out_of_range("inkling2 spec: tap collector token range out of bounds");
    }
    if (h_chunk.size() != size_t(chunk_tokens) * d) {
      throw std::invalid_argument("inkling2 spec: tap hidden vector size mismatch");
    }
    const size_t tok_stride = size_t(geom_.num_taps) * d;
    for (int t = 0; t < chunk_tokens; ++t) {
      float* dst = buf_.data() + size_t(token_offset + t) * tok_stride + size_t(tap_k) * d;
      std::copy_n(h_chunk.data() + size_t(t) * d, d, dst);
    }
  }

 private:
  Inkling2MtpGeometry geom_;
  int n_tokens_ = 0;
  uint64_t app_mask_ = 0;
  std::vector<float> buf_;
};

// Bit-exact rollback journal for Inkling2State across a speculative verify pass of R = 1 + depth tokens.
// Handles both sliding-window KV rings (including R > sliding_window wraparound) and 48x4 short-conv rings.
struct Inkling2RollbackLog {
  // One snapshot can authorize only one commit, even if the sequence later
  // reaches the same position with different tokens.
  Inkling2RollbackLog() = default;
  Inkling2RollbackLog(const Inkling2RollbackLog&) = delete;
  Inkling2RollbackLog& operator=(const Inkling2RollbackLog&) = delete;

  struct SlidingSlotJournal {
    int slot = 0;
    int cap = 0;
    int kv_dim = 0;
    std::vector<int> saved_indices;  // distinct pre-verify ring indices touched by [pos0 .. pos0 + R - 1]
    std::vector<float> saved_k;      // [saved_indices.size(), kv_dim]
    std::vector<float> saved_v;      // [saved_indices.size(), kv_dim]
    std::vector<float> step_k;       // [R, kv_dim] written at step j
    std::vector<float> step_v;       // [R, kv_dim] written at step j
  };

  struct StepConvSnapshot {
    std::vector<ConvRing> conv_k;
    std::vector<ConvRing> conv_v;
    std::vector<ConvRing> conv_attn;
    std::vector<ConvRing> conv_mlp;
  };

  int pos0 = 0;
  int verify_rows = 0;
  int recorded = 0;
  const Inkling2State* source = nullptr;
  std::vector<SlidingSlotJournal> sliding;
  std::vector<StepConvSnapshot> step_convs;

  void CapturePreVerify(const Inkling2State& st, int rows) {
    if (rows <= 0 || rows > kInkling2MaxSpecDrafts + 1) {
      throw std::invalid_argument("inkling2 spec: invalid verify row count");
    }
    if (st.pos < 0 || st.pos > st.max_ctx || rows > st.max_ctx - st.pos) {
      throw std::out_of_range("inkling2 spec: verify block exceeds context");
    }
    source = nullptr;
    pos0 = st.pos;
    verify_rows = rows;
    recorded = 0;
    sliding.clear();
    step_convs.clear();
    step_convs.resize(size_t(rows));

    for (size_t s = 0; s < st.kv.size(); ++s) {
      const AppKvCache& kv = st.kv[s];
      if (!kv.is_sliding) continue;
      SlidingSlotJournal j;
      j.slot = int(s);
      j.cap = kv.capacity;
      j.kv_dim = kv.kv_dim;
      const int n_save = std::min(rows, kv.capacity);
      j.saved_indices.reserve(size_t(n_save));
      j.saved_k.resize(size_t(n_save) * size_t(kv.kv_dim));
      j.saved_v.resize(size_t(n_save) * size_t(kv.kv_dim));
      j.step_k.resize(size_t(rows) * size_t(kv.kv_dim));
      j.step_v.resize(size_t(rows) * size_t(kv.kv_dim));
      for (int r = 0; r < n_save; ++r) {
        const int idx = (pos0 + r) % kv.capacity;
        j.saved_indices.push_back(idx);
        std::copy_n(kv.k.data() + size_t(idx) * size_t(kv.kv_dim), size_t(kv.kv_dim),
                    j.saved_k.data() + size_t(r) * size_t(kv.kv_dim));
        std::copy_n(kv.v.data() + size_t(idx) * size_t(kv.kv_dim), size_t(kv.kv_dim),
                    j.saved_v.data() + size_t(r) * size_t(kv.kv_dim));
      }
      sliding.push_back(std::move(j));
    }
    source = &st;
  }

  void RecordStep(const Inkling2State& st, int step_idx) {
    if (step_idx < 0 || step_idx >= verify_rows) {
      throw std::out_of_range("inkling2 spec: step_idx out of bounds");
    }
    if (source != &st || step_idx != recorded || st.pos != pos0 + step_idx + 1) {
      throw std::logic_error("inkling2 spec: verify steps must follow the captured state in order");
    }
    const int pos = pos0 + step_idx;
    for (SlidingSlotJournal& j : sliding) {
      const AppKvCache& kv = st.kv[size_t(j.slot)];
      const int idx = pos % j.cap;
      std::copy_n(kv.k.data() + size_t(idx) * size_t(j.kv_dim), size_t(j.kv_dim),
                  j.step_k.data() + size_t(step_idx) * size_t(j.kv_dim));
      std::copy_n(kv.v.data() + size_t(idx) * size_t(j.kv_dim), size_t(j.kv_dim),
                  j.step_v.data() + size_t(step_idx) * size_t(j.kv_dim));
    }
    StepConvSnapshot& snap = step_convs[size_t(step_idx)];
    snap.conv_k = st.conv_k;
    snap.conv_v = st.conv_v;
    snap.conv_attn = st.conv_attn;
    snap.conv_mlp = st.conv_mlp;
    ++recorded;
  }

  // Restores `st` to the exact bit-identical state after committing `n_commit` rows (1 <= n_commit <= verify_rows).
  void RollbackToCommitted(Inkling2State& st, int n_commit) {
    if (n_commit < 1 || n_commit > verify_rows) {
      throw std::out_of_range("inkling2 spec: n_commit out of verify_rows range");
    }
    if (source != &st || recorded != verify_rows || st.pos != pos0 + verify_rows) {
      throw std::logic_error("inkling2 spec: incomplete or stale rollback journal");
    }
    source = nullptr;
    if (n_commit == verify_rows) return;

    st.pos = pos0 + n_commit;
    const StepConvSnapshot& snap = step_convs[size_t(n_commit - 1)];
    st.conv_k = snap.conv_k;
    st.conv_v = snap.conv_v;
    st.conv_attn = snap.conv_attn;
    st.conv_mlp = snap.conv_mlp;

    // Sliding-window KV rings: restore pre-verify slots first, then replay accepted writes [0 .. n_commit - 1].
    for (const SlidingSlotJournal& j : sliding) {
      AppKvCache& kv = st.kv[size_t(j.slot)];
      for (size_t r = 0; r < j.saved_indices.size(); ++r) {
        const int idx = j.saved_indices[r];
        std::copy_n(j.saved_k.data() + r * size_t(j.kv_dim), size_t(j.kv_dim),
                    kv.k.data() + size_t(idx) * size_t(j.kv_dim));
        std::copy_n(j.saved_v.data() + r * size_t(j.kv_dim), size_t(j.kv_dim),
                    kv.v.data() + size_t(idx) * size_t(j.kv_dim));
      }
      for (int r = 0; r < n_commit; ++r) {
        const int idx = (pos0 + r) % j.cap;
        std::copy_n(j.step_k.data() + size_t(r) * size_t(j.kv_dim), size_t(j.kv_dim),
                    kv.k.data() + size_t(idx) * size_t(j.kv_dim));
        std::copy_n(j.step_v.data() + size_t(r) * size_t(j.kv_dim), size_t(j.kv_dim),
                    kv.v.data() + size_t(idx) * size_t(j.kv_dim));
      }
    }

    // Full-attention KV caches: zero rejected tail positions [pos0 + n_commit .. pos0 + verify_rows - 1].
    for (AppKvCache& kv : st.kv) {
      if (kv.is_sliding) continue;
      for (int r = n_commit; r < verify_rows; ++r) {
        const int pos = pos0 + r;
        if (pos >= 0 && pos < kv.capacity) {
          std::fill_n(kv.Row(pos, false), size_t(kv.kv_dim), 0.0f);
          std::fill_n(kv.Row(pos, true), size_t(kv.kv_dim), 0.0f);
        }
      }
    }
  }
};

struct SpecVerifyResult {
  std::vector<int> verified_tokens;  // Emitted tokens (length 1 .. drafts.size() + 1, truncated on stop/limit).
  int proposed = 0;                  // Number of draft tokens proposed in this step.
  int accepted_drafts = 0;           // Number of proposed draft tokens accepted by the target draw law.
  int committed_rows = 0;            // Number of verify input rows committed to target and MTP state.
  bool stopped = false;              // True if the last emitted token matched a stop token.
  bool done = false;                 // True if stopped or remaining_tokens reached.
};

// Exact Crucible keyed-match verification over R = drafts.size() + 1 target logit rows.
// Matches Qwen4's MatchAccept discipline: every emitted token equals the target's own draw at its position,
// with provisional penalty updates cleanly undone on return or exception.
template <class DrawRowFn, class AddProvisionalFn, class RemoveProvisionalFn, class IsStopFn>
SpecVerifyResult VerifyDraftRows(
    const std::vector<int>& drafts, const float* verify_logits, int unpadded_vocab, int remaining_tokens,
    DrawRowFn&& draw_row, AddProvisionalFn&& add_provisional, RemoveProvisionalFn&& remove_provisional,
    IsStopFn&& is_stop) {
  if (!verify_logits || unpadded_vocab <= 0) {
    throw std::invalid_argument("inkling2 spec: empty verify logits");
  }
  if (remaining_tokens <= 0) {
    throw std::invalid_argument("inkling2 spec: remaining_tokens must be positive");
  }
  if (drafts.size() > size_t(kInkling2MaxSpecDrafts)) {
    throw std::invalid_argument("inkling2 spec: draft depth exceeds maximum");
  }

  SpecVerifyResult res;
  res.proposed = int(drafts.size());
  res.verified_tokens.reserve(std::min(drafts.size() + 1, size_t(remaining_tokens)));

  std::vector<int> provisional_added;
  provisional_added.reserve(drafts.size());
  struct ProvisionalUndo {
    std::vector<int>& added;
    RemoveProvisionalFn& remove_fn;
    ~ProvisionalUndo() {
      for (size_t i = added.size(); i > 0; --i) remove_fn(added[i - 1]);
    }
  } undo{provisional_added, remove_provisional};

  dflash::Walk(dflash::Linear{drafts}, [&](int row, int) {
    return draw_row(size_t(row), verify_logits + size_t(row) * unpadded_vocab, unpadded_vocab);
  }, [&](int tok, bool matched) {
    res.verified_tokens.push_back(tok);
    res.stopped = is_stop(tok);
    res.done = res.stopped || int(res.verified_tokens.size()) >= remaining_tokens;
    if (matched) ++res.accepted_drafts;
    if (matched && !res.done) {
      add_provisional(tok);
      provisional_added.push_back(tok);
    }
    return res.done;
  });
  res.committed_rows = int(res.verified_tokens.size());
  return res;
}

// Trims proposed drafts to at most `max_drafts`, valid vocabulary IDs, and stops immediately after any stop token.
template <class IsStopFn>
std::vector<int> TrimSpecDrafts(const std::vector<int>& raw_drafts, int max_drafts, int unpadded_vocab,
                                IsStopFn&& is_stop) {
  std::vector<int> out;
  if (max_drafts <= 0) return out;
  const size_t cap = std::min(raw_drafts.size(), size_t(max_drafts));
  out.reserve(cap);
  for (size_t i = 0; i < cap; ++i) {
    const int tok = raw_drafts[i];
    if (tok < 0 || tok >= unpadded_vocab) break;
    out.push_back(tok);
    if (is_stop(tok)) break;
  }
  return out;
}

static_assert(kDFlashRtMaxBlock == kSplitVerifyMaxRows && kDFlashMaxSlotBatch == 8);

// Calibrate each request's conditional match odds by depth.
// Scale the current odds by observed / predicted match odds at this depth.
// One virtual hit and miss on both sides keep the cold correction neutral.
struct DraftCalibration {
  int hits[kDFlashRtMaxBlock - 1]{}, trials[kDFlashRtMaxBlock - 1]{};
  double expected[kDFlashRtMaxBlock - 1]{};

  double Predict(int i, double q) const {
    const double yes = q * (1 + hits[i]) * (1 + trials[i] - expected[i]);
    const double no = (1 - q) * (1 + trials[i] - hits[i]) * (1 + expected[i]);
    return yes / (yes + no);
  }

  void Observe(std::span<const float> verified, int accepted) {
    if (verified.size() >= kDFlashRtMaxBlock || accepted < 0 || size_t(accepted) > verified.size()) {
      throw std::invalid_argument("inkling2: inconsistent draft counts");
    }
    // The first mismatch is evidence. Later rows and the correction are not.
    for (int i = 0; i < int(verified.size()) && i <= accepted; ++i) {
      ++trials[i];
      hits[i] += i < accepted;
      expected[i] += verified[i];
    }
  }
};

// Estimated weight bytes per Mini SAGE step. K4 projections and experts,
// K6 head and BF16 draft. Below WMMA dispatch, each EXL3 chunk reads
// the projections and head again. Above 32 rows wo still uses 32-row tiles.
inline double DraftStepBytes(int rows, int top_k) {
  constexpr auto g = kInkling2Mini;
  constexpr auto d = kInkling2MiniDFlash;
  int reads = 1;
  if (rows < 16) {
    reads = 0;
    for (int left = rows; left; left -= Exl3ChunkRows(g.hidden, left, 8)) ++reads;
  }
  const double target = .5 * g.LogicalApps() * g.hidden *
      (reads * ((3 * g.q_heads + 2 * g.kv_heads) * g.head_dim + g.q_heads * g.d_rel) +
       (rows > 32 ? g.q_heads * g.head_dim : 0));
  const double draft = 2.0 * d.layers * d.hidden * (2 * d.QDim() + 2 * d.KvDim() + 3 * d.intermediate);
  // Independent uniform top-k routes estimate the number of distinct expert
  // matrices fetched once per visit. Real routing and cache reuse will differ.
  const double experts = g.n_experts * (1 - std::pow(1 - double(top_k) / g.n_experts, rows));
  const double moe = .5 * g.LogicalApps() * experts * 3 * g.hidden * g.moe_inter;
  return target + moe + draft + (1 + reads) * .75 * g.hidden * g.vocab;
}

struct PackedPlan {
  double prefix[kDFlashMaxSlotBatch][kDFlashRtMaxBlock]{};
  int slots = 0;

  void Include(const DraftCalibration& history, std::span<const float> confidence, bool ends_in_stop = false) {
    if (slots >= kDFlashMaxSlotBatch || confidence.size() >= kDFlashRtMaxBlock) {
      throw std::invalid_argument("inkling2: draft allocation exceeds batch or block capacity");
    }
    // The preceding row already draws STOP. Matching it cannot earn a bonus.
    const int count = int(confidence.size()) - int(ends_in_stop);
    double survival = 1;
    for (int i = 0; i < count; ++i) {
      const float q = confidence[i];
      if (!(q >= 0 && q <= 1)) break;
      survival *= history.Predict(i, q);
      prefix[slots][i] = survival;
    }
    ++slots;
  }

  PackedVerifyRows Choose(int top_k) const {
    if (slots < 2 || top_k < 1 || top_k > kInkling2Mini.MaxRouteK()) {
      throw std::invalid_argument("inkling2: invalid allocation batch or route");
    }
    std::array<int, kDFlashMaxSlotBatch> widths;
    widths.fill(1);  // One anchor guarantees a target draw for each lane.
    auto best = widths;
    double tokens = slots, rate = tokens / DraftStepBytes(slots, top_k);
    // Merge decreasing survival probabilities. Score every reachable total
    // because the next tiled launch can be cheaper than a shorter one.
    for (int n = slots + 1;; ++n) {
      int next = 0;
      for (int b = 1; b < slots; ++b) {
        if (prefix[b][widths[b] - 1] > prefix[next][widths[next] - 1]) next = b;
      }
      const double marginal = prefix[next][widths[next] - 1];
      if (!(marginal > 0)) return PackedVerifyRows(std::span(best).first(slots));
      ++widths[next];
      tokens += marginal;
      const double candidate = tokens / DraftStepBytes(n, top_k);
      if (candidate > rate) {
        rate = candidate;
        best = widths;
      }
    }
  }
};

// Proposes up to `max_drafts` tokens using the host DSpark MTP drafter without mutating `mtp_state`.
template <class IsStopFn>
std::vector<int> ProposeSpecDraftsCpu(
    const Inkling2Weights& target_w, const Inkling2MtpWeights& mtp_w, const Inkling2MtpState& mtp_state,
    int anchor_token_id, int max_drafts, IsStopFn&& is_stop) {
  if (max_drafts <= 0) return {};
  const auto& tg = target_w.geom;
  const auto& mg = mtp_w.geom;
  if (mg.block_size > mtp_state.max_ctx - mtp_state.pos) return {};

  auto embed_fn = [&](int tok) -> std::vector<float> {
    const size_t d = size_t(tg.hidden);
    const float* row = target_w.embed.data() + size_t(tok) * d;
    return std::vector<float>(row, row + d);
  };
  auto unembed_fn = [&](const std::vector<float>& h) -> std::vector<float> {
    std::vector<float> logits(size_t(tg.unpadded_vocab), 0.0f);
    ops::Linear(h.data(), target_w.unembed.data(), tg.unpadded_vocab, tg.hidden, logits.data());
    if (tg.final_logit_softcap > 0.0f) {
      for (float& v : logits) v = ops::Softcap(v, tg.final_logit_softcap);
    }
    return logits;
  };
  const MtpProposal prop = ProposeMtpBlock(mtp_w, mtp_state, anchor_token_id, embed_fn, unembed_fn);
  return TrimSpecDrafts(prop.draft_tokens, max_drafts, tg.unpadded_vocab, is_stop);
}

// Runs a full DSpark MTP speculative propose + target verify + exact rollback + MTP context warm step on CPU.
// Guarantees 100% bit-exact equivalence to serial spec=0 decode for both greedy and keyed sampled generation.
template <class DrawRowFn, class AddProvisionalFn, class RemoveProvisionalFn, class IsStopFn>
SpecVerifyResult SpeculativeStepCpu(
    const Inkling2Weights& target_w, const Inkling2MtpWeights* mtp_w, Inkling2State& target_state,
    Inkling2MtpState* mtp_state, int anchor_token_id, int spec_depth, int remaining_tokens,
    bool bf16_act_rounding, DrawRowFn&& draw_row, AddProvisionalFn&& add_provisional,
    RemoveProvisionalFn&& remove_provisional, IsStopFn&& is_stop,
    std::vector<float>* last_row_logits_out = nullptr,
    const std::vector<int>* override_drafts = nullptr) {
  if (remaining_tokens <= 0) throw std::invalid_argument("inkling2 spec: remaining_tokens must be positive");
  if (spec_depth < 0 || spec_depth > kInkling2MaxSpecDrafts) {
    throw std::invalid_argument("inkling2 spec: spec_depth out of range");
  }
  if (mtp_w && !ValidateMtpAgainstTarget(mtp_w->geom, target_w.geom)) {
    throw std::invalid_argument("inkling2 spec: MTP geometry incompatible with target geometry");
  }
  const int room_ctx = target_state.max_ctx - target_state.pos;
  if (room_ctx <= 0) throw std::out_of_range("inkling2 spec: target state has no remaining context room");

  int max_drafts = std::min({spec_depth, remaining_tokens - 1, room_ctx - 1});
  if (mtp_w && !override_drafts) {
    max_drafts = std::min(max_drafts, mtp_w->geom.block_size - 1);
  }
  if (max_drafts < 0) max_drafts = 0;

  std::vector<int> drafts;
  if (override_drafts && max_drafts > 0) {
    drafts = TrimSpecDrafts(*override_drafts, max_drafts, target_w.geom.unpadded_vocab, is_stop);
  } else if (mtp_w && mtp_state && max_drafts > 0) {
    drafts = ProposeSpecDraftsCpu(target_w, *mtp_w, *mtp_state, anchor_token_id, max_drafts, is_stop);
  }

  std::vector<int> verify_tokens;
  verify_tokens.reserve(1 + drafts.size());
  verify_tokens.push_back(anchor_token_id);
  verify_tokens.insert(verify_tokens.end(), drafts.begin(), drafts.end());
  const int rows = int(verify_tokens.size());

  const int vocab = target_w.geom.unpadded_vocab;
  std::vector<float> verify_logits(size_t(rows) * size_t(vocab), 0.0f);
  std::optional<Inkling2TapCollector> taps;
  if (mtp_w && mtp_state) {
    taps.emplace(mtp_w->geom, rows);
  }

  Inkling2RollbackLog rollback;
  rollback.CapturePreVerify(target_state, rows);

  for (int r = 0; r < rows; ++r) {
    std::function<void(int, const std::vector<float>&)> on_app_cb;
    if (taps) {
      on_app_cb = [&](int app_idx, const std::vector<float>& h) { taps->RecordApp(app_idx, h, r, 1); };
    }
    const std::vector<float> row_logits =
        ForwardTokens(target_w, std::vector<int>{verify_tokens[size_t(r)]}, &target_state, bf16_act_rounding, on_app_cb);
    std::copy_n(row_logits.data(), size_t(vocab), verify_logits.data() + size_t(r) * size_t(vocab));
    rollback.RecordStep(target_state, r);
  }

  const SpecVerifyResult res = VerifyDraftRows(
      drafts, verify_logits.data(), vocab, remaining_tokens,
      std::forward<DrawRowFn>(draw_row), std::forward<AddProvisionalFn>(add_provisional),
      std::forward<RemoveProvisionalFn>(remove_provisional), std::forward<IsStopFn>(is_stop));

  rollback.RollbackToCommitted(target_state, res.committed_rows);

  if (mtp_w && mtp_state && taps && res.committed_rows <= mtp_state->max_ctx - mtp_state->pos) {
    WarmMtpContext(*mtp_w, taps->Data(), res.committed_rows, mtp_state);
  }

  if (last_row_logits_out) {
    const float* last_row = verify_logits.data() + size_t(res.committed_rows - 1) * size_t(vocab);
    last_row_logits_out->assign(last_row, last_row + vocab);
  }
  return res;
}

}  // namespace crucible::inkling2
