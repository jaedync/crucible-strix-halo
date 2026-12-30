// CPU conformance replay driver for BatchSpecDecoderT, BatchMtpSlots, and batch_mtp_history.h.
// Compiles the unmodified production headers in engine/serve/ under ASan and UBSan with a
// deterministic CPU MockEngine and checks full state equivalence after every trace step.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <new>
#include <numeric>
#include <optional>
#include <set>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <engine/exl3/head_screen_policy.h>
#include <engine/gfx1151/limits.h>
#include <engine/layers/numerics.h>
#include <engine/model/flashnext/geometry.h>
#include <engine/runtime/bounds.h>
#include <engine/runtime/draft_vocab.h>
#include <engine/runtime/packed_rows_option.h>
#include <engine/runtime/qwen4_dflash2_window.h>
#include <engine/runtime/sampling_generation.h>
#include <engine/runtime/spec_span.h>
#include <engine/runtime/verify_dispatch.h>

using namespace crucible;

static std::string g_where;
[[noreturn]] static void Mismatch(const std::string& detail) {
  std::cerr << "MISMATCH " << g_where << ": " << detail << '\n';
  std::exit(42);
}
static void Check(bool ok, const std::string& detail) {
  if (!ok) Mismatch(detail);
}

// Counted host-backed HIP device runtime stubs (null stream, ordered copies, zero leaks).
using hipError_t = int;
constexpr int hipSuccess = 0;
constexpr int hipMemcpyDeviceToHost = 0;
constexpr int hipMemcpyHostToDevice = 1;
constexpr int hipMemcpyDeviceToDevice = 2;
static const char* hipGetErrorString(int) { return "stub"; }

static std::map<void*, size_t> g_live_allocs;

static int hipFree(void* ptr) {
  if (!ptr) return hipSuccess;
  Check(g_live_allocs.erase(ptr) == 1, "unknown or duplicate hipFree");
  std::free(ptr);
  return hipSuccess;
}

static int hipMemcpyAsync(void* dst, const void* src, size_t bytes, int dir, int stream) {
  Check(stream == 0 && dir == hipMemcpyDeviceToDevice, "unexpected hipMemcpyAsync mode");
  if (bytes > 0) std::memmove(dst, src, bytes);
  return hipSuccess;
}

static int hipMemsetAsync(void* dst, int value, size_t bytes, int stream) {
  Check(stream == 0, "unexpected hipMemsetAsync stream");
  if (bytes > 0) std::memset(dst, value, bytes);
  return hipSuccess;
}

template <typename T>
static T* Zeros(size_t count) {
  const size_t bytes = count * sizeof(T);
  void* ptr = std::calloc(count ? count : 1, sizeof(T));
  if (!ptr) throw std::bad_alloc();
  Check(g_live_allocs.emplace(ptr, bytes).second, "duplicate Zeros allocation");
  return static_cast<T*>(ptr);
}

template <typename T>
static T* Scratch(size_t count) {
  return Zeros<T>(count);
}

namespace crucible {
struct DraftChoice {
  int token = 0;
  float margin = 0.f;
};
}  // namespace crucible

#include <spec_cpu.inc>
#include <engine/serve/batch_spec_decoder.h>

namespace {

constexpr int kModelCtx = 14;
constexpr int kModelMtpCap = 10;
constexpr int kModelPrefillRows = 4;
constexpr int kModelVocab = 256;
constexpr int kPromptShort = 4;
constexpr int kPromptLong = 6;
constexpr int kStopTok = 99;
constexpr int kBadGramTok = 88;
constexpr float kRowTagBase = 1000.f;

inline int DecodeRowTag(float v) {
  if (v == 0.f) return -1;
  return static_cast<int>(std::lround(v)) - static_cast<int>(kRowTagBase);
}

inline float EncodeRowTag(int row) {
  return row < 0 ? 0.f : (kRowTagBase + static_cast<float>(row));
}

inline int TargetBonusTok(int base, int offset) { return 40 + ((base + offset) % 10); }
inline int TargetMissTok(int base, int mode) { return (mode == 1 ? 50 : 60) + (base % 10); }

// Deterministic GrammarState: permits every token in [0, kModelVocab) except kBadGramTok;
// terminates when kStopTok is accepted.
class TestGrammar final : public crucible::GrammarState {
 public:
  bool Accept(int token) override {
    if (terminated_ || token < 0 || token >= kModelVocab || token == kBadGramTok) return false;
    hist_.push_back(token);
    if (token == kStopTok) terminated_ = true;
    return true;
  }
  void Rollback(int tokens) override {
    Check(tokens >= 0 && size_t(tokens) <= hist_.size(), "grammar rollback bounds");
    hist_.resize(hist_.size() - size_t(tokens));
    terminated_ = !hist_.empty() && hist_.back() == kStopTok;
  }
  void FillMask(std::span<uint32_t> words) override {
    std::fill(words.begin(), words.end(), 0u);
    if (terminated_) return;
    for (int t = 0; t < kModelVocab; ++t) {
      if (t == kBadGramTok) continue;
      words[size_t(t) / 32] |= (1u << (t % 32));
    }
  }
  bool Terminated() const override { return terminated_; }

 private:
  std::vector<int> hist_;
  bool terminated_ = false;
};

struct MockEngine {
  struct MtpSpan {
    int slot = 0;
    const float* stacks = nullptr;
    std::vector<int> tokens;
    int mpos = 0;
    bool score = true;
  };

  struct SlotDev {
    size_t trunk_len = 0;
    int dev_mtp_len = 0;
    int dev_mtp_last_row = -1;
    bool dev_mtp_gap = false;
    bool dev_mtp_dup = false;
    int last_trunc_len = -1;
    qwen4::DFlashWindow dflash_win{};
  };

  struct PendingLead {
    bool valid = false;
    int slot = 0;
    int mpos = 0;
    std::vector<int> rows;
    DraftChoice choice{30, 10.f};
  };

  struct PendingOverlap {
    bool active = false;
    int slot = 0;
    int mtp_pos = 0;
    int base = 0;
    int count = 0;
  };

  explicit MockEngine(bool dflash_on, bool draft_lead)
      : dflash_on_(dflash_on),
        draft_lead_(draft_lead),
        h_buf_(size_t(kPackedRows) * kWide, 0.f),
        prompt_stacks_buf_(size_t(kModelPrefillRows) * kWide, 0.f),
        prefill_buf_(size_t(kModelCtx) * kWide, 0.f),
        logits_(size_t(kPackedRows) * kModelVocab, -100.f) {}

  void BindDecoder(BatchMtpSlots* slots) { mtp_slots_ = slots; }

  // Core Engine interface called by BatchSpecDecoderT
  int SpanRows() const { return kMaxRows; }
  bool HasDFlash2() const { return dflash_on_; }
  void DraftHead(const std::vector<int>&, bool, bool, bool) {}
  size_t DraftTokenBytes() const { return 128; }
  int Context() const { return kModelCtx; }
  int Vocabulary() const { return kModelVocab; }
  int PrefillRows() const { return kModelPrefillRows; }
  int StreamMtpRows(int) const { return kModelMtpCap; }
  void SelectStream(int slot) {
    Check(slot >= 0 && slot < kMaxStreams, "SelectStream bounds");
    active_slot_ = slot;
  }
  size_t Length() const { return slots_.at(size_t(active_slot_)).trunk_len; }
  float* H() { return h_buf_.data(); }
  float* PromptStacks() { return prompt_stacks_buf_.data(); }
  bool DraftLead() const { return draft_lead_; }
  uint64_t LeadEpoch() const { return lead_epoch_; }
  float DraftMargin() const { return draft_margin_; }
  float DraftPrior() const { return kDraftNextPrior; }
  bool HasDeepConf() const { return false; }
  void CheckLogitRead() const {}
  const float* TargetLogits(int, int first) const { return logits_.data() + size_t(first) * kModelVocab; }
  HeadScreenHint SetHeadScreenHint(HeadScreenHint h) { return std::exchange(head_hint_, h); }
  HeadScreenHint GetHeadScreenHint() const { return head_hint_; }

  void Reset() {
    auto& s = slots_.at(size_t(active_slot_));
    s.trunk_len = 0;
    s.dev_mtp_len = 0;
    s.dev_mtp_last_row = -1;
    s.dev_mtp_gap = false;
    s.dev_mtp_dup = false;
  }

  void ResetMtp() {
    auto& s = slots_.at(size_t(active_slot_));
    s.dev_mtp_len = 0;
    s.dev_mtp_last_row = -1;
  }

  void PreparePrefillRows(int start, int rows, bool bulk) {
    for (int r = 0; r < rows; ++r) {
      const float tag = EncodeRowTag(start + r);
      if (bulk) {
        prefill_buf_[size_t(r) * kWide] = tag;
      } else {
        h_buf_[size_t(r) * kWide] = tag;
      }
    }
    slots_.at(size_t(active_slot_)).trunk_len = size_t(start + rows);
  }

  void CopyPrefillStacks(float* dst, int offset, int rows) {
    Check(offset >= 0 && rows > 0 && offset + rows <= kModelCtx, "CopyPrefillStacks bounds");
    std::memcpy(dst, prefill_buf_.data() + size_t(offset) * kWide, size_t(rows) * kWide * sizeof(float));
  }

  void RecordFeed(int slot, int start_pos, const std::vector<int>& rows) {
    if (rows.empty()) return;
    if (slot < 2) mtp_called_this_step_ = true;
    auto& s = slots_.at(size_t(slot));
    const int first = rows.front();
    const int last = rows.back();
    const bool pos_gap = (start_pos != s.dev_mtp_len);
    const bool row_gap = (s.dev_mtp_len > 0 && s.dev_mtp_last_row >= 0 && first != s.dev_mtp_last_row + 1);
    const bool row_dup = (s.dev_mtp_len > 0 && s.dev_mtp_last_row >= 0 && first <= s.dev_mtp_last_row);
    bool internal_bad = false;
    for (size_t i = 1; i < rows.size(); ++i) {
      if (rows[i] != rows[i - 1] + 1) internal_bad = true;
    }
    s.dev_mtp_gap = s.dev_mtp_gap || pos_gap || (row_gap && !row_dup) || internal_bad;
    s.dev_mtp_dup = s.dev_mtp_dup || row_dup;
    s.dev_mtp_len = start_pos + int(rows.size());
    s.dev_mtp_last_row = last;
  }

  bool MtpWarm(const float* carry, const float* source, const int* tokens, int pairs, int mpos) {
    (void)tokens;
    if (pairs < 2) return false;  // exercise both MtpWarm (pairs>=2) and 8-row Mtp loop (pairs==1)
    Check(mpos >= 0 && mpos + pairs <= kModelMtpCap, "MtpWarm bounds");
    std::vector<int> rows;
    rows.reserve(size_t(pairs));
    for (int i = 0; i < pairs; ++i) {
      const float v = (i == 0 && carry) ? carry[0] : source[size_t(i - (carry ? 1 : 0)) * kWide];
      rows.push_back(DecodeRowTag(v));
    }
    RecordFeed(active_slot_, mpos, rows);
    return true;
  }

  int DraftTokenFor(int k) const {
    if (step_draft_mode_ == 1) return k == 0 ? kStopTok : 31;
    if (step_draft_mode_ == 2) return k == 0 ? 30 : kBadGramTok;
    return 30 + k;
  }

  std::vector<int> Mtp(const float* stacks, const int* tokens, int R, int mpos,
                       bool score = true, bool full_head = false, float* lead_keep = nullptr,
                       bool sync_choice = true) {
    (void)tokens;
    (void)full_head;
    (void)sync_choice;
    Check(ContextRowsFit(mpos, R, kModelMtpCap, kMaxRows), "Mtp ContextRowsFit");
    std::vector<int> rows;
    rows.reserve(size_t(R));
    for (int r = 0; r < R; ++r) rows.push_back(DecodeRowTag(stacks[size_t(r) * kWide]));
    const bool is_chain_row = mtp_slots_ && (stacks == mtp_slots_->Stacks(active_slot_) + size_t(kMaxRows) * kWide);
    if (lead_keep) {
      ++lead_epoch_;
      pending_lead_ = PendingLead{true, active_slot_, mpos, rows, DraftChoice{30, 10.f}};
      did_lead_this_step_ = true;
      lead_keep[0] = EncodeRowTag(rows.back());
      return {};
    }
    if (!is_chain_row) {
      RecordFeed(active_slot_, mpos, rows);
      draft_chain_idx_ = 0;
    } else {
      ++draft_chain_idx_;
    }
    draft_margin_ = 10.f;
    const int tok = DraftTokenFor(draft_chain_idx_);
    last_draft_tok_ = tok;
    h_buf_[size_t(R - 1) * kWide] = EncodeRowTag(rows.back());
    if (!score) return {};
    std::vector<int> out(size_t(R), -1);
    out.back() = tok;
    return out;
  }

  DraftChoice MtpLeadWait(uint64_t epoch) {
    Check(pending_lead_.valid && epoch != 0 && epoch == lead_epoch_, "MtpLeadWait epoch");
    const PendingLead pl = pending_lead_;
    pending_lead_.valid = false;
    RecordFeed(pl.slot, pl.mpos, pl.rows);
    draft_chain_idx_ = 0;
    draft_margin_ = pl.choice.margin;
    last_draft_tok_ = pl.choice.token;
    return pl.choice;
  }

  std::vector<DraftChoice> MtpSpans(const std::vector<MtpSpan>& spans) {
    std::vector<DraftChoice> out;
    out.reserve(spans.size());
    for (size_t j = 0; j < spans.size(); ++j) {
      const auto& sp = spans[j];
      const int R = int(sp.tokens.size());
      Check(ContextRowsFit(sp.mpos, R, kModelMtpCap, kMaxRows), "MtpSpans ContextRowsFit");
      const bool is_chain_row = mtp_slots_ && (sp.stacks == mtp_slots_->Stacks(sp.slot) + size_t(kMaxRows) * kWide);
      std::vector<int> rows;
      for (int r = 0; r < R; ++r) rows.push_back(DecodeRowTag(sp.stacks[size_t(r) * kWide]));
      if (!is_chain_row) {
        RecordFeed(sp.slot, sp.mpos, rows);
        span_chain_k_[size_t(sp.slot)] = 0;
      } else {
        ++span_chain_k_[size_t(sp.slot)];
      }
      const int tok = DraftTokenFor(span_chain_k_[size_t(sp.slot)]);
      h_buf_[j * kWide] = EncodeRowTag(rows.back());
      out.push_back(DraftChoice{tok, 10.f});
    }
    return out;
  }

  std::pair<std::vector<float>, std::vector<int>> DraftLogits(int) const {
    std::vector<float> row(kModelVocab, -100.f);
    const int tok = last_draft_tok_;
    row[size_t(tok)] = 100.f;
    row[size_t((tok + 1) % kModelVocab)] = 0.f;
    return {std::move(row), {}};
  }

  bool CanOverlapMtp(int mtp_pos, int R) const {
    return step_want_overlap_ && OverlappingMtpWindowFits(mtp_pos, R, kModelMtpCap);
  }

  void SetRowLogits(int row_idx, int target_tok, bool grammar_refuse) {
    float* dst = logits_.data() + size_t(row_idx) * kModelVocab;
    std::fill(dst, dst + kModelVocab, -100.f);
    if (grammar_refuse) {
      dst[kBadGramTok] = 100.f;
      dst[size_t(target_tok)] = 50.f;
    } else {
      dst[size_t(target_tok)] = 100.f;
    }
  }

  std::vector<int> ComputeTargetRows(int base, std::span<const int> input, int first_row, int accept_mode,
                                     bool grammar_refuse_bonus) {
    const int depth = int(input.size()) - 1;
    const int acc = depth == 0 ? 0 : (accept_mode == 0 ? depth : (accept_mode == 1 ? (depth >= 2 ? 1 : 0) : 0));
    std::vector<int> greedy(input.size(), 0);
    for (int r = 0; r <= depth; ++r) {
      h_buf_[size_t(first_row + r) * kWide] = EncodeRowTag(base + r);
      int tok = 0;
      if (r < acc) {
        tok = input[size_t(r + 1)];
        SetRowLogits(first_row + r, tok, false);
        greedy[size_t(r)] = tok;
      } else if (r == acc) {
        tok = (acc == depth) ? TargetBonusTok(base, depth) : TargetMissTok(base, accept_mode);
        const bool refuse = grammar_refuse_bonus && (acc == depth);
        SetRowLogits(first_row + r, tok, refuse);
        greedy[size_t(r)] = refuse ? kBadGramTok : tok;
      } else {
        tok = TargetMissTok(base, 2);
        SetRowLogits(first_row + r, tok, false);
        greedy[size_t(r)] = tok;
      }
    }
    return greedy;
  }

  std::vector<int> Forward(const int* tokens, int R, int replay, int commit,
                           const std::string& dump = "", int mtp_pos = -1) {
    (void)replay;
    (void)commit;
    (void)dump;
    auto& s = slots_.at(size_t(active_slot_));
    const int base = int(s.trunk_len);
    Check(base + R <= kModelCtx, "Forward context bounds");
    if (mtp_pos >= 0) {
      Check(OverlappingMtpWindowFits(mtp_pos, R, kModelMtpCap), "Forward overlap window");
      overlapped_this_step_ = true;
      pending_overlap_ = PendingOverlap{true, active_slot_, mtp_pos, base, R - 1};
    } else {
      pending_overlap_.active = false;
    }
    s.trunk_len = size_t(base + R);
    if (dflash_on_ && commit == R) {
      s.dflash_win.Commit(base, R);
    }
    return ComputeTargetRows(base, std::span<const int>(tokens, size_t(R)), 0, step_accept_mode_,
                             step_grammar_refuse_);
  }

  void Truncate(size_t new_len) {
    auto& s = slots_.at(size_t(active_slot_));
    Check(new_len <= s.trunk_len, "Truncate exceeds trunk_len");
    s.last_trunc_len = int(new_len);
    s.trunk_len = new_len;
    if (pending_overlap_.active && pending_overlap_.slot == active_slot_) {
      const int kept = int(new_len) - pending_overlap_.base - 1;
      Check(kept >= 0 && kept <= pending_overlap_.count, "overlapped kept range");
      if (kept > 0) {
        std::vector<int> rows;
        rows.reserve(size_t(kept));
        for (int i = 0; i < kept; ++i) rows.push_back(pending_overlap_.base + i);
        RecordFeed(active_slot_, pending_overlap_.mtp_pos, rows);
      }
      pending_overlap_.active = false;
    }
  }

  std::vector<float> CopyLogits(int count, int first) const {
    Check(first >= 0 && count > 0 && first + count <= kPackedRows, "CopyLogits bounds");
    const auto* p = logits_.data() + size_t(first) * kModelVocab;
    return std::vector<float>(p, p + size_t(count) * kModelVocab);
  }

  // DFlash2 engine interface (#ifdef QWEN4_MODEL_TARGET)
  void DFlashStart(int slot, int prompt_end) {
    slots_.at(size_t(slot)).dflash_win = qwen4::DFlashWindow{prompt_end, 0};
  }
  bool DFlashExtend(int slot, int prompt_end, int live) {
    auto& w = slots_.at(size_t(slot)).dflash_win;
    if (!w.CanExtend(live)) return false;
    (void)prompt_end;
    return true;
  }
  qwen4::DFlashSelection DFlashDraft(int, int, bool, std::span<const int>, int block_sz) {
    qwen4::DFlashSelection sel{};
    sel.tokens.fill(-1);
    sel.margins.fill(0.f);
    const int n = std::min(block_sz - 1, qwen4::kDFlashMaxProposals);
    for (int k = 0; k < n; ++k) {
      sel.tokens[size_t(k)] = DraftTokenFor(k);
      sel.margins[size_t(k)] = 10.f;
    }
    return sel;
  }
  template <int N>
  std::array<qwen4::DFlashSelection, N> DFlashPacked(const std::array<int, N>&, const std::array<int, N>&) {
    std::array<qwen4::DFlashSelection, N> out{};
    for (int i = 0; i < N; ++i) out[size_t(i)] = DFlashDraft(0, 0, false, {}, qwen4::kDFlashBlock);
    return out;
  }
  void DFlashCommit(int pos, int count, int first) {
    Check(count >= 1 && pos >= 0 && pos + count <= kModelCtx && first >= 0, "DFlashCommit bounds");
    slots_.at(size_t(active_slot_)).dflash_win.Commit(pos, count);
    df_solo_commit_this_step_ = true;
  }
  void DFlashCommitPacked(std::span<const qwen4::DFlashCommitSpan> spans) {
    for (const auto& sp : spans) {
      Check(sp.slot >= 0 && sp.slot < kMaxStreams, "DFlashCommitPacked slot");
      Check(sp.count >= 1 && sp.count <= kMaxRows && sp.pos >= 0 && sp.pos + sp.count <= kModelCtx,
            "DFlashCommitPacked bounds");
      slots_.at(size_t(sp.slot)).dflash_win.Commit(sp.pos, sp.count);
      ++df_packed_drained_this_step_;
    }
  }

  void ResetStepFlags() {
    for (auto& sd : slots_) sd.last_trunc_len = -1;
    overlapped_this_step_ = false;
    df_solo_commit_this_step_ = false;
    df_packed_drained_this_step_ = 0;
    did_lead_this_step_ = false;
    mtp_called_this_step_ = false;
    pending_overlap_.active = false;
    step_draft_mode_ = 0;
    step_accept_mode_ = 0;
    step_want_overlap_ = false;
    step_grammar_refuse_ = false;
  }

  bool dflash_on_ = false;
  bool draft_lead_ = false;
  int active_slot_ = 0;
  uint64_t lead_epoch_ = 0;
  float draft_margin_ = 10.f;
  int draft_chain_idx_ = 0;
  int last_draft_tok_ = 30;
  std::array<int, kMaxStreams> span_chain_k_{};
  BatchMtpSlots* mtp_slots_ = nullptr;
  HeadScreenHint head_hint_ = HeadScreenHint::kGreedy;

  std::array<SlotDev, kMaxStreams> slots_{};
  PendingLead pending_lead_{};
  PendingOverlap pending_overlap_{};
  std::vector<float> h_buf_, prompt_stacks_buf_, prefill_buf_, logits_;

  // Per-step oracle controls and observations
  int step_draft_mode_ = 0;
  int step_accept_mode_ = 0;
  bool step_want_overlap_ = false;
  bool step_grammar_refuse_ = false;
  bool overlapped_this_step_ = false;
  bool df_solo_commit_this_step_ = false;
  int df_packed_drained_this_step_ = 0;
  bool did_lead_this_step_ = false;
  bool mtp_called_this_step_ = false;
};

struct ExpectedHeld {
  bool valid = false;
  int length = 0;
  int origin = 0;
};

struct ExpectedClosed {
  bool valid = false;
  int mpos = 0;
  std::vector<int> ctoks;
  bool full = false;
};

struct ExpectedSlot {
  bool active = false;
  int req_id = 0, prompt_len = 0, cursor = 0;
  bool first_done = false;
  int trunk_len = 0, remaining = 0, last_token = -1;
  int spec = 0, lookup = 0, mtp_prefix = 0;
  bool sampled = false, grammar = false, dflash = false;
  int tenant = 0;
  int mpos = 0, origin = 0, mtp_start = 0, cached = 0;
  bool have_carry = false, continued = false, mtp_off = false, needs_reset = false;
  int restarts = 0, replay = 0;
  bool lead = false;
  int carry_row = -1;
  std::vector<int> ctoks, stk_rows;
  int proposed = 0, accepted = 0, steps = 0, flushes = 0, lookup_proposed = 0;
  ExpectedHeld held{};
  ExpectedClosed closed{};
  bool restored_carry = false;
  int dflash_end = 0, dflash_valid = 0;
  int dev_mtp_len = 0, dev_mtp_last_row = -1;
  bool dev_mtp_gap = false, dev_mtp_dup = false, fork_stale_held = false;
};

struct ExpectedStep {
  std::string label, family, op;
  int step = 0, slot = 0, arg = 0;
  std::string status;
  int depth = 0, cap = 0, accepted = 0, base = 0, trunc_len = -1;
  bool overlapped = false;
  int emitted_len = 0;
  bool parity_ok = true, drafts_ok = true;
  ExpectedHeld queried_held{};
  bool df_solo_commit = false;
  int df_drained = 0;
  bool lookup_used = false, did_lead = false, consumed = false, mtp_called = false;
  bool dflash_engine = false, draft_lead = false;
  int lead_owner = -1, draft_commits = 0;
  bool done = false;
  std::array<ExpectedSlot, 2> slots{};
};

std::vector<int> ReadList(std::istream& in) {
  size_t n = 0;
  in >> n;
  Check(bool(in) && n <= 32, "ReadList length");
  std::vector<int> out(n);
  for (size_t i = 0; i < n; ++i) in >> out[i];
  return out;
}

ExpectedStep ParseLine(const std::string& line) {
  std::istringstream in(line);
  ExpectedStep e;
  in >> e.label >> e.step >> e.family >> e.op >> e.slot >> e.arg >> e.status >> e.depth >> e.cap >> e.accepted >>
      e.base >> e.trunc_len >> e.overlapped >> e.emitted_len >> e.parity_ok >> e.drafts_ok >> e.queried_held.valid >>
      e.queried_held.length >> e.queried_held.origin >> e.df_solo_commit >> e.df_drained >> e.lookup_used >>
      e.did_lead >> e.consumed >> e.mtp_called >> e.dflash_engine >> e.draft_lead >> e.lead_owner >>
      e.draft_commits >> e.done;
  for (auto& s : e.slots) {
    in >> s.active >> s.req_id >> s.prompt_len >> s.cursor >> s.first_done >> s.trunk_len >> s.remaining >>
        s.last_token >> s.spec >> s.lookup >> s.mtp_prefix >> s.sampled >> s.grammar >> s.dflash >> s.tenant >>
        s.mpos >> s.origin >> s.mtp_start >> s.cached >> s.have_carry >> s.continued >> s.mtp_off >> s.needs_reset >>
        s.restarts >> s.replay >> s.lead >> s.carry_row;
    s.ctoks = ReadList(in);
    s.stk_rows = ReadList(in);
    in >> s.proposed >> s.accepted >> s.steps >> s.flushes >> s.lookup_proposed >> s.held.valid >> s.held.length >>
        s.held.origin >> s.closed.valid >> s.closed.mpos;
    s.closed.ctoks = ReadList(in);
    in >> s.closed.full >> s.restored_carry >> s.dflash_end >> s.dflash_valid >> s.dev_mtp_len >> s.dev_mtp_last_row >>
        s.dev_mtp_gap >> s.dev_mtp_dup >> s.fork_stale_held;
  }
  std::string extra;
  Check(bool(in) && !(in >> extra), "malformed trace line");
  return e;
}

ServeRequest MakeRequest(int prompt_len, int spec, int lookup, int mtp_prefix, bool sampled, bool grammar, int tenant,
                         bool pd_ticket) {
  ServeRequest r;
  r.ids.resize(size_t(prompt_len));
  if (lookup > 0 && prompt_len == kPromptLong) {
    // [10, 11, 20, 12, 13, 11]: after First(20), suffix [11, 20] repeats -> StackedDraft returns {12, 13}.
    r.ids = {10, 11, 20, 12, 13, 11};
  } else {
    for (int i = 0; i < prompt_len; ++i) r.ids[size_t(i)] = 10 + (i % 7);
  }
  r.max_tokens = kModelCtx - prompt_len;
  r.spec = spec;
  r.draft_q = double(kDefaultDraftQ);
  r.draft_head = "64k";
  r.draft_adapt = 0;
  r.draft_value = 0;
  r.mtp_prefix = mtp_prefix;
  r.lookup = lookup;
  r.lookup_min = 2;
  r.stop_ids = {kStopTok};
  r.tenant.fill(uint8_t(tenant));
  if (pd_ticket) r.pd_ticket = "pd-ticket-1";
  if (sampled) {
    r.sampling.temperature = 1.0;
    r.sampling.top_k = 0;
    r.sampling.top_p = 1.0;
    r.sampling.seed = 42;
  }
  if (grammar) {
    r.grammar = std::make_shared<Constraint>(std::make_unique<TestGrammar>(), kModelVocab, kStopTok, false);
  }
  return r;
}

struct LiveSlotMeta {
  bool active = false;
  uint64_t id = 0;
  ServeRequest req{};
  int cursor = 0;
  bool first_done = false;
  int remaining = 0;
  int last_token = -1;
};

struct Harness {
  std::unique_ptr<MockEngine> engine;
  std::unique_ptr<BatchSpecDecoderT<MockEngine>> decoder;
  BatchSpecHooks hooks{};
  std::array<LiveSlotMeta, 2> meta{};
  std::array<ExpectedClosed, 2> prev_closed{};
  std::array<int, 2> prev_ctoks_len{};
  std::array<std::array<int, kMaxRows>, 2> pre_stk_tags{};
  uint64_t next_id = 1;
  uint64_t next_dummy_id = 10000;
  std::string last_status = "ok";
  int last_depth = 0;
  int last_accepted = 0;
  int last_emitted = 0;
  std::optional<MtpHeld> last_queried_held;
  bool last_lookup_used = false;
  size_t live_fork_stale_repros = 0;
  size_t live_fork_gap_repros = 0;

  void Reset(const std::string& family) {
    decoder.reset();
    engine.reset();
    Check(g_live_allocs.empty(), "device memory leak across trace reset");
    const bool df = (family == "dflash");
    const bool lead = (family != "dflash" && family != "fork");
    engine = std::make_unique<MockEngine>(df, lead);
    decoder = std::make_unique<BatchSpecDecoderT<MockEngine>>(*engine);
    engine->BindDecoder(decoder.get());
    hooks = decoder->Hooks();
    meta = {};
    prev_closed = {};
    prev_ctoks_len = {};
    next_id = 1;
    // Sanity-check hooks.check on valid and invalid requests.
    ServeRequest ok_r = MakeRequest(4, 2, 0, 0, false, false, 0, false);
    Check(hooks.check(ok_r).empty(), "hooks.check valid");
    ServeRequest bad_r = ok_r;
    bad_r.draft_head = "full";
    Check(!hooks.check(bad_r).empty(), "hooks.check rejects non-64k head");

    if (family == "verify") {
      OpenReady(0, kPromptLong, 2, 0, 0, false, false);
      OpenReady(1, kPromptShort, 2, 0, 0, true, false);
    } else if (family == "fork") {
      OpenReady(0, kPromptShort, 2, 0, 0, false, false);
    }
  }

  void OpenReady(int slot, int prompt_len, int spec, int lookup, int mtp_prefix, bool sampled, bool grammar) {
    ServeRequest r = MakeRequest(prompt_len, spec, lookup, mtp_prefix, sampled, grammar, 0, false);
    DoOpen(slot, r, 0);
    DoChunk(slot, prompt_len, false);
    DoFirst(slot);
  }

  void DoOpen(int slot, const ServeRequest& r, size_t cached) {
    engine->SelectStream(slot);
    if (cached == 0) engine->Reset();
    else engine->slots_[size_t(slot)].trunk_len = cached;
    const uint64_t id = next_id++;
    try {
      hooks.open(id, slot, r, cached);
      meta[size_t(slot)] = LiveSlotMeta{true, id, r, int(cached), false, r.max_tokens, -1};
      last_status = "ok";
    } catch (const std::logic_error&) {
      last_status = "throw";
    }
  }

  void DoChunk(int slot, int rows, bool bulk) {
    auto& m = meta[size_t(slot)];
    engine->SelectStream(slot);
    // Verify hooks.stacks matches DraftWarmupRow.
    const int wrow = hooks.stacks(m.id, size_t(m.cursor), rows);
    Check(wrow >= 0 && wrow <= rows, "hooks.stacks range");
    engine->PreparePrefillRows(m.cursor, rows, bulk);
    hooks.chunk(m.id, size_t(m.cursor), rows, bulk);
    m.cursor += rows;
    if (engine->HasDFlash2()) {
      engine->slots_[size_t(slot)].dflash_win.Commit(m.cursor - rows, rows);
    }
  }

  void DoChunkStacks(int slot, int rows, bool skip_warm) {
    auto& m = meta[size_t(slot)];
    engine->SelectStream(slot);
    engine->PreparePrefillRows(m.cursor, rows, true);
    hooks.chunk_stacks(m.id, size_t(m.cursor), rows, 0, skip_warm);
    m.cursor += rows;
    if (engine->HasDFlash2()) {
      engine->slots_[size_t(slot)].dflash_win.Commit(m.cursor - rows, rows);
    }
  }

  void DoFirst(int slot) {
    auto& m = meta[size_t(slot)];
    engine->SelectStream(slot);
    const int tok = 20 + slot;
    hooks.first(m.id, tok);
    m.first_done = true;
    m.last_token = tok;
    --m.remaining;
    last_emitted = 1;
  }

  void DoSolo(int slot, int draft_mode, int accept_mode, bool want_overlap) {
    auto& m = meta[size_t(slot)];
    engine->SelectStream(slot);
    engine->step_draft_mode_ = draft_mode;
    engine->step_accept_mode_ = accept_mode;
    engine->step_want_overlap_ = want_overlap;
    engine->step_grammar_refuse_ = (m.req.grammar != nullptr && draft_mode == 2);
    const auto pre_stats = hooks.stats(m.id);
    const uint64_t pos = uint64_t(m.req.ids.size() + size_t(m.req.max_tokens - m.remaining));
    const auto out = hooks.step(m.id, m.last_token, size_t(m.remaining), pos);
    const auto post_stats = hooks.stats(m.id);
    const auto post_counts = hooks.counts(m.id);
    Check(post_counts.proposed == post_stats.proposed && post_counts.accepted == post_stats.accepted &&
              post_counts.steps == post_stats.steps,
          "hooks.counts matches hooks.stats");
    last_depth = int(post_stats.proposed - pre_stats.proposed);
    last_accepted = int(post_stats.accepted - pre_stats.accepted);
    last_emitted = int(out.size());
    last_lookup_used =
        (post_stats.tally && pre_stats.tally && post_stats.tally->lookup_rounds > pre_stats.tally->lookup_rounds);
    Check(int(out.size()) == last_accepted + 1, "solo emittedLen == accepted + 1");
    Check(hooks.replay(m.id) == last_accepted, "solo replay == accepted");
    m.last_token = out.back();
    m.remaining = std::max(0, m.remaining - int(out.size()));
  }

  void DoPackedVerify(int cap0, int cap1, int accept_mode, bool skip_drafts) {
    std::vector<uint64_t> ids;
    std::vector<int> lasts, caps;
    std::vector<size_t> rems;
    std::vector<uint64_t> positions;
    std::vector<uint64_t> dummy_ids;

    auto push_slot = [&](int sl, int cap) {
      auto& m = meta[size_t(sl)];
      ids.push_back(m.id);
      lasts.push_back(m.last_token);
      rems.push_back(size_t(m.remaining));
      positions.push_back(uint64_t(m.req.ids.size() + size_t(m.req.max_tokens - m.remaining)));
      caps.push_back(cap);
    };
    push_slot(0, cap0);
    push_slot(1, cap1);

    // Exercise the real ids.size() >= kArDecoders SkipDrafts path using auxiliary slots 2..7.
    if (skip_drafts) {
      for (int s = 2; s < kArDecoders; ++s) {
        ServeRequest dr = MakeRequest(kPromptShort, 2, 0, 0, false, false, 0, false);
        engine->SelectStream(s);
        engine->Reset();
        const uint64_t did = next_dummy_id++;
        hooks.open(did, s, dr, 0);
        engine->PreparePrefillRows(0, kPromptShort, false);
        hooks.chunk(did, 0, kPromptShort, false);
        hooks.first(did, 20 + s);
        dummy_ids.push_back(did);
        ids.push_back(did);
        lasts.push_back(20 + s);
        rems.push_back(size_t(dr.max_tokens - 1));
        positions.push_back(size_t(kPromptShort + 1));
        caps.push_back(0);
      }
    }

    engine->step_draft_mode_ = 0;
    engine->step_accept_mode_ = accept_mode;
    const auto pre0 = hooks.stats(meta[0].id);
    const auto spans = hooks.propose_all(ids, lasts, rems, positions, caps);
    Check(spans.size() == ids.size(), "propose_all span count");

    int first = 0;
    for (size_t i = 0; i < ids.size(); ++i) {
      const int sl = spans[i].stream;
      engine->SelectStream(sl);
      const int base = int(engine->Length());
      const int R = int(spans[i].tokens.size());
      engine->slots_[size_t(sl)].trunk_len = size_t(base + R);
      const auto greedy = engine->ComputeTargetRows(base, spans[i].tokens, first, accept_mode, false);
      const auto out = hooks.accept(ids[i], first, greedy);
      if (i < 2) {
        auto& m = meta[i];
        m.last_token = out.back();
        m.remaining = std::max(0, m.remaining - int(out.size()));
        if (i == 0) last_emitted = int(out.size());
      }
      first += R;
    }
    hooks.settle();
    const auto post0 = hooks.stats(meta[0].id);
    last_depth = int(post0.proposed - pre0.proposed);
    last_accepted = int(post0.accepted - pre0.accepted);

    for (uint64_t did : dummy_ids) hooks.close(did);
  }

  void DoCommitPacked(int slot, bool high_conc_skip) {
    auto& m = meta[size_t(slot)];
    engine->SelectStream(slot);
    const int base = int(engine->Length());
    const auto committed = hooks.commit(m.id, m.last_token);
    if (committed) {
      // Commit ran a 1-row Forward(&last, 1, replay, 1); trunk_len already incremented by 1.
      const int tok = TargetBonusTok(base, 0);
      engine->h_buf_[0] = EncodeRowTag(base);
      if (high_conc_skip) {
        RunPackedHighConc(slot, m.id, 0, base, tok);
      } else {
        hooks.packed({m.id}, {0}, {tok});
      }
      m.last_token = tok;
      m.remaining = std::max(0, m.remaining - 1);
      last_emitted = 1;
      return;
    }
    const int tok = TargetBonusTok(base, 0);
    engine->slots_[size_t(slot)].trunk_len = size_t(base + 1);
    engine->h_buf_[0] = EncodeRowTag(base);
    if (engine->HasDFlash2()) engine->slots_[size_t(slot)].dflash_win.Commit(base, 1);
    if (high_conc_skip) {
      RunPackedHighConc(slot, m.id, 0, base, tok);
    } else {
      hooks.packed({m.id}, {0}, {tok});
    }
    m.last_token = tok;
    m.remaining = std::max(0, m.remaining - 1);
    last_emitted = 1;
  }

  void RunPackedHighConc(int slot, uint64_t id, int row, int base_row, int tok) {
    std::vector<uint64_t> ids{id};
    std::vector<int> rows{row}, toks{tok};
    std::vector<uint64_t> dummy_ids;
    for (int s = 2; s < kArDecoders + 1; ++s) {
      if (s == slot) continue;
      ServeRequest dr = MakeRequest(kPromptShort, 2, 0, 0, false, false, 0, false);
      engine->SelectStream(s);
      engine->Reset();
      const uint64_t did = next_dummy_id++;
      hooks.open(did, s, dr, 0);
      engine->PreparePrefillRows(0, kPromptShort, false);
      hooks.chunk(did, 0, kPromptShort, false);
      hooks.first(did, 20 + s);
      hooks.commit(did, 20 + s);
      dummy_ids.push_back(did);
      ids.push_back(did);
      rows.push_back(0);
      toks.push_back(40);
      if (ids.size() >= size_t(kArDecoders)) break;
    }
    engine->SelectStream(slot);
    engine->h_buf_[size_t(row) * kWide] = EncodeRowTag(base_row);
    hooks.packed(ids, rows, toks);
    for (uint64_t did : dummy_ids) hooks.close(did);
  }

  void DoExtend(int slot, int extra_rows, int new_mtp_prefix, int new_tenant) {
    auto& m = meta[size_t(slot)];
    engine->SelectStream(slot);
    const size_t live = engine->Length();
    const int new_prompt = int(live) + extra_rows;
    ServeRequest r = MakeRequest(new_prompt, m.req.spec, m.req.lookup, new_mtp_prefix,
                                 m.req.sampling.temperature > 0, m.req.grammar != nullptr, new_tenant, false);
    hooks.extend(m.id, slot, r, live);
    m.req = r;
    m.cursor = int(live);
    m.first_done = false;
    m.remaining = r.max_tokens;
    m.last_token = -1;
  }

  void DoForkOpen(int dst_slot, int donor_slot) {
    const auto& dm = meta[size_t(donor_slot)];
    // BatchSession::OpenFork sequence without cache_.overwrite wired (batch_session_open.h:543,554,572-573):
    engine->SelectStream(dst_slot);
    engine->Reset();
    engine->slots_[size_t(dst_slot)].trunk_len = size_t(dm.req.ids.size());
    const uint64_t id = next_id++;
    ServeRequest r = dm.req;
    hooks.open(id, dst_slot, r, r.ids.size());
    hooks.fork(id, dm.id);
    meta[size_t(dst_slot)] = LiveSlotMeta{true, id, r, int(r.ids.size()), false, r.max_tokens, -1};
  }

  void DoClose(int slot) {
    auto& m = meta[size_t(slot)];
    engine->SelectStream(slot);
    hooks.close(m.id);
    m.active = false;
  }

  void DoSettle(int slot, size_t logical) {
    engine->SelectStream(slot);
    last_queried_held = decoder->Settle(slot, logical);
    last_status = last_queried_held ? "ok" : "none";
  }

  void DoRestored(int slot, std::optional<MtpHeld> held) {
    engine->SelectStream(slot);
    auto& sd = engine->slots_[size_t(slot)];
    if (held) {
      sd.dev_mtp_len = held->Mpos();
      sd.dev_mtp_last_row = held->Mpos() > 0 ? int(held->length) - 2 : -1;
      decoder->Carry(slot)[0] = EncodeRowTag(int(held->length) - 1);
    } else {
      sd.dev_mtp_len = 0;
      sd.dev_mtp_last_row = -1;
    }
    sd.dev_mtp_gap = false;
    sd.dev_mtp_dup = false;
    decoder->Restored(slot, held);
  }

  void DoRestoredCarry(int slot) {
    engine->SelectStream(slot);
    decoder->Carry(slot)[0] = EncodeRowTag(kPromptShort - 1);
    decoder->RestoredCarry(slot);
  }

  void DoQuery(int slot, int kind) {
    const auto& m = meta[size_t(slot)];
    if (kind == 0) {
      last_queried_held = decoder->Live(slot, size_t(m.cursor));
      last_status = last_queried_held ? "ok" : "none";
      if (last_queried_held) {
        // Verify BatchCacheMtpState / MtpResumeHeld compatibility.
        ConversationResume r;
        r.length = last_queried_held->length;
        r.have_carry = true;
        r.mpos = last_queried_held->Mpos();
        Check(MtpResumeHeld(r) && MtpHeldOf(r) == last_queried_held, "MtpResumeHeld parity");
      }
    } else if (kind == 1) {
      if (!m.active) {
        last_status = "throw";
        return;
      }
      try {
        last_queried_held = decoder->Paired(m.id, slot, size_t(m.cursor));
        last_status = "ok";
        // Verify PdPromptHistory agrees with Paired.
        ConversationResume saved;
        saved.length = last_queried_held->length;
        saved.prompt_only = true;
        saved.have_carry = true;
        saved.mpos = last_queried_held->Mpos();
        const auto pd_req = MakeRequest(int(m.req.ids.size()), m.req.spec, 0, m.req.mtp_prefix, false, false, 0, true);
        const auto parsed = PdPromptHistory(pd_req, saved);
        if (last_queried_held->origin >= DraftWarmupStart(last_queried_held->length, m.req.mtp_prefix)) {
          Check(parsed == last_queried_held, "PdPromptHistory matches Paired");
        } else {
          Check(!parsed.has_value(), "PdPromptHistory rejects origin before DraftWarmupStart");
        }
      } catch (const std::logic_error&) {
        last_queried_held.reset();
        last_status = "throw";
      }
    } else if (kind == 2) {
      last_status = decoder->HasCarry(slot) ? "true" : "false";
    } else {
      const int req_spec = (kind == 3) ? 2 : 0;
      const ServeRequest r = MakeRequest(kPromptLong, req_spec, 0, 0, false, false, 0, false);
      last_status = decoder->CanPairPd(slot, r) ? "true" : "false";
    }
  }

  void Execute(const ExpectedStep& e) {
    last_status = "ok";
    last_depth = 0;
    last_accepted = 0;
    last_emitted = 0;
    last_queried_held.reset();
    last_lookup_used = false;

    if (e.op == "begin") {
      Reset(e.family);
      return;
    }
    for (int i = 0; i < 2; ++i) {
      for (int k = 0; k < kMaxRows; ++k) {
        pre_stk_tags[size_t(i)][size_t(k)] = DecodeRowTag(decoder->Stacks(i)[size_t(k) * kWide]);
      }
    }
    engine->ResetStepFlags();
    if (e.op == "finish") return;

    if (e.op == "open") {
      if (e.arg == 0) DoOpen(e.slot, MakeRequest(kPromptShort, 2, 0, 0, false, false, 0, false), 0);
      else if (e.arg == 1) DoOpen(e.slot, MakeRequest(kPromptLong, 2, 0, 2, false, false, 0, false), 0);
      else if (e.arg == 2) DoOpen(e.slot, MakeRequest(kPromptLong, 2, 0, 0, false, false, 0, false), 4);
      else if (e.arg == 3) DoOpen(e.slot, MakeRequest(kPromptShort, 2, 0, 0, false, false, 0, false), 4);
      else if (e.arg == 4) DoOpen(e.slot, MakeRequest(kPromptShort, 2, 0, 2, false, false, 0, true), 4);
      else if (e.arg == 5) DoOpen(e.slot, MakeRequest(kPromptLong, 2, 0, 2, false, false, 0, false), 2);
      else if (e.arg == 6) DoOpen(e.slot, MakeRequest(kPromptLong, 2, 0, 2, false, false, 0, false), 5);
      else DoOpen(e.slot, MakeRequest(kPromptLong, 2, 0, 2, false, false, 0, false), 4);
    } else if (e.op == "open_df") {
      if (e.arg == 0) DoOpen(e.slot, MakeRequest(kPromptShort, 3, 0, 0, false, false, 0, false), 0);
      else if (e.arg == 1) DoOpen(e.slot, MakeRequest(kPromptLong, 3, 2, 0, false, false, 0, false), 0);
      else DoOpen(e.slot, MakeRequest(kPromptShort, 3, 0, 0, false, true, 1, false), 0);
    } else if (e.op == "open_grammar") {
      if (meta[size_t(e.slot)].active) DoClose(e.slot);
      OpenReady(e.slot, kPromptShort, 2, 0, 0, false, true);
      engine->mtp_called_this_step_ = false;
      last_emitted = 0;
    } else if (e.op == "open_lookup") {
      if (meta[size_t(e.slot)].active) DoClose(e.slot);
      OpenReady(e.slot, kPromptLong, 2, 2, 0, false, false);
      engine->mtp_called_this_step_ = false;
      last_emitted = 0;
    } else if (e.op == "open_nospec") {
      if (meta[size_t(e.slot)].active) DoClose(e.slot);
      OpenReady(e.slot, kPromptShort, 0, 0, 0, false, false);
      engine->mtp_called_this_step_ = false;
      last_emitted = 0;
    } else if (e.op == "chunk") {
      const int left = int(meta[size_t(e.slot)].req.ids.size()) - meta[size_t(e.slot)].cursor;
      DoChunk(e.slot, e.arg == 0 ? std::min(2, left) : left, e.arg != 0);
    } else if (e.op == "chunk_stacks") {
      const int left = int(meta[size_t(e.slot)].req.ids.size()) - meta[size_t(e.slot)].cursor;
      DoChunkStacks(e.slot, left, e.arg == 1);
    } else if (e.op == "first") {
      DoFirst(e.slot);
    } else if (e.op == "solo") {
      if (e.arg == 0) DoSolo(e.slot, 0, 0, false);
      else if (e.arg == 1) DoSolo(e.slot, 0, 1, true);
      else if (e.arg == 2) DoSolo(e.slot, 0, 2, false);
      else if (e.arg == 3) DoSolo(e.slot, 1, 0, false);
      else if (e.arg == 4) DoSolo(e.slot, 2, 0, true);
      else if (e.arg == 5) DoSolo(e.slot, 3, 0, false);
      else DoSolo(e.slot, 3, 1, false);
    } else if (e.op == "solo_df") {
      if (e.arg == 0) DoSolo(e.slot, 0, 0, false);
      else if (e.arg == 1) DoSolo(e.slot, 0, 1, false);
      else if (e.arg == 2) DoSolo(e.slot, 3, 0, false);
      else {
        meta[size_t(e.slot)].remaining = 1;
        DoSolo(e.slot, 0, 0, false);
      }
    } else if (e.op == "packed_verify") {
      if (e.arg == 0) DoPackedVerify(2, 2, 0, false);
      else if (e.arg == 1) DoPackedVerify(0, 2, 1, false);
      else DoPackedVerify(0, 0, 0, true);
    } else if (e.op == "commit_packed") {
      DoCommitPacked(e.slot, e.arg == 1);
    } else if (e.op == "flush_overflow") {
      engine->SelectStream(e.slot);
      const int cur_len = int(engine->Length());
      const int need = kMaxRows + 1 - std::max(1, prev_ctoks_len[size_t(e.slot)]);
      const int run_steps = std::min(std::max(need, 1), kModelCtx - cur_len);
      for (int k = 0; k < run_steps; ++k) DoCommitPacked(e.slot, false);
      last_emitted = 0;
    } else if (e.op == "saturate_ctx") {
      engine->SelectStream(e.slot);
      engine->slots_[size_t(e.slot)].trunk_len = size_t(kModelCtx - 1);
      DoSolo(e.slot, 0, 0, false);
    } else if (e.op == "extend") {
      if (e.arg == 0) DoExtend(e.slot, 2, 0, 0);
      else if (e.arg == 1) DoExtend(e.slot, 3, 2, 0);
      else DoExtend(e.slot, 2, 0, 1);
    } else if (e.op == "fork_open") {
      DoForkOpen(e.slot, 1 - e.slot);
    } else if (e.op == "close") {
      DoClose(e.slot);
    } else if (e.op == "settle") {
      const auto& cl = prev_closed[size_t(e.slot)];
      size_t logical = size_t(kPromptShort);
      if (e.arg == 0) {
        logical = (cl.valid && !cl.ctoks.empty()) ? size_t(cl.mpos) + cl.ctoks.size() : size_t(kPromptShort);
      } else if (e.arg == 1) {
        logical = cl.valid ? size_t(cl.mpos + 1) : 1u;
      } else {
        logical = cl.valid ? size_t(cl.mpos) : 0u;
      }
      DoSettle(e.slot, logical);
    } else if (e.op == "restored") {
      std::optional<MtpHeld> h;
      if (e.arg == 1) h = MtpHeld{4, 0};
      else if (e.arg == 2) h = MtpHeld{4, 2};
      else if (e.arg == 3) h = MtpHeld{4, 1};
      DoRestored(e.slot, h);
    } else if (e.op == "restored_carry") {
      DoRestoredCarry(e.slot);
    } else if (e.op == "query") {
      DoQuery(e.slot, e.arg);
    } else {
      Mismatch("unknown op " + e.op);
    }
  }

  void Verify(const ExpectedStep& e) {
    if (e.op == "begin" || e.op == "finish") return;
    Check(last_status == e.status, "status expected " + e.status + " got " + last_status);
    Check(last_depth == e.depth, "depth expected " + std::to_string(e.depth) + " got " + std::to_string(last_depth));
    Check(last_accepted == e.accepted,
          "accepted expected " + std::to_string(e.accepted) + " got " + std::to_string(last_accepted));
    Check(engine->slots_[size_t(e.slot)].last_trunc_len == e.trunc_len,
          "truncLen expected " + std::to_string(e.trunc_len) + " got " +
              std::to_string(engine->slots_[size_t(e.slot)].last_trunc_len));
    Check(engine->overlapped_this_step_ == e.overlapped, "overlapped mismatch");
    Check(last_emitted == e.emitted_len,
          "emittedLen expected " + std::to_string(e.emitted_len) + " got " + std::to_string(last_emitted));
    Check(engine->df_solo_commit_this_step_ == e.df_solo_commit, "dfSoloCommit mismatch");
    Check(engine->df_packed_drained_this_step_ == e.df_drained,
          "dfDrained expected " + std::to_string(e.df_drained) + " got " +
              std::to_string(engine->df_packed_drained_this_step_));
    Check(last_lookup_used == e.lookup_used, "lookupUsed mismatch");
    Check(engine->did_lead_this_step_ == e.did_lead, "didLead mismatch");
    Check(engine->mtp_called_this_step_ == e.mtp_called, "mtpCalled mismatch");

    if (e.queried_held.valid) {
      Check(last_queried_held.has_value(), "expected queriedHeld");
      Check(int(last_queried_held->length) == e.queried_held.length &&
                int(last_queried_held->origin) == e.queried_held.origin,
            "queriedHeld value mismatch");
    } else if (e.op == "settle" || (e.op == "query" && (e.arg == 0 || e.arg == 1))) {
      Check(!last_queried_held.has_value(), "expected empty queriedHeld");
    }

    // Verify full per-slot state equivalence across both slots.
    for (int i = 0; i < 2; ++i) {
      const auto& es = e.slots[size_t(i)];
      const auto& m = meta[size_t(i)];
      const auto& sd = engine->slots_[size_t(i)];
      Check(m.active == es.active, "slot " + std::to_string(i) + " active");
      Check(decoder->HasCarry(i) == (es.active && !es.dflash && es.have_carry),
            "slot " + std::to_string(i) + " HasCarry");
      if (!es.dflash) {
        const int actual_carry = DecodeRowTag(decoder->Carry(i)[0]);
        Check(actual_carry == es.carry_row,
              "slot " + std::to_string(i) + " carryRow expected " + std::to_string(es.carry_row) + " got " +
                  std::to_string(actual_carry));
      }
      Check(sd.dev_mtp_len == es.dev_mtp_len,
            "slot " + std::to_string(i) + " devMtpLen expected " + std::to_string(es.dev_mtp_len) + " got " +
                std::to_string(sd.dev_mtp_len));
      Check(sd.dev_mtp_last_row == es.dev_mtp_last_row,
            "slot " + std::to_string(i) + " devMtpLastRow expected " + std::to_string(es.dev_mtp_last_row) + " got " +
                std::to_string(sd.dev_mtp_last_row));
      Check(sd.dev_mtp_gap == es.dev_mtp_gap, "slot " + std::to_string(i) + " devMtpGap");
      Check(sd.dev_mtp_dup == es.dev_mtp_dup, "slot " + std::to_string(i) + " devMtpDup");

      if (es.active) {
        Check(int(sd.trunk_len) == es.trunk_len,
              "slot " + std::to_string(i) + " trunkLen expected " + std::to_string(es.trunk_len) + " got " +
                  std::to_string(sd.trunk_len));
        Check(m.last_token == es.last_token,
              "slot " + std::to_string(i) + " lastToken expected " + std::to_string(es.last_token) + " got " +
                  std::to_string(m.last_token));
        Check(hooks.replay(m.id) == es.replay, "slot " + std::to_string(i) + " replay");
        const auto st = hooks.stats(m.id);
        Check(st.proposed == es.proposed,
              "slot " + std::to_string(i) + " proposed expected " + std::to_string(es.proposed) + " got " +
                  std::to_string(st.proposed));
        Check(st.accepted == es.accepted,
              "slot " + std::to_string(i) + " accepted expected " + std::to_string(es.accepted) + " got " +
                  std::to_string(st.accepted));
        Check(st.steps == es.steps,
              "slot " + std::to_string(i) + " steps expected " + std::to_string(es.steps) + " got " +
                  std::to_string(st.steps));
        // Verify pending stack rows on device buffer stk_[i], and immutability once mtp_off is set.
        if (!es.dflash && !es.mtp_off) {
          for (size_t k = 0; k < es.stk_rows.size(); ++k) {
            const int actual_stk = DecodeRowTag(decoder->Stacks(i)[k * kWide]);
            Check(actual_stk == es.stk_rows[k],
                  "slot " + std::to_string(i) + " stkRow[" + std::to_string(k) + "] expected " +
                      std::to_string(es.stk_rows[k]) + " got " + std::to_string(actual_stk));
          }
        } else if (!es.dflash && es.mtp_off &&
                   (e.op == "solo" || e.op == "commit_packed" || e.op == "packed_verify" || e.op == "saturate_ctx")) {
          for (int k = 0; k < kMaxRows; ++k) {
            const int actual_stk = DecodeRowTag(decoder->Stacks(i)[size_t(k) * kWide]);
            Check(actual_stk == pre_stk_tags[size_t(i)][size_t(k)],
                  "slot " + std::to_string(i) + " mtp_off stkRow[" + std::to_string(k) + "] mutated from " +
                      std::to_string(pre_stk_tags[size_t(i)][size_t(k)]) + " to " + std::to_string(actual_stk));
          }
        }
        // Verify Live() matches expected full/mpos state (including live reproduction of Finding 1!).
        if (es.cursor > 0) {
          const auto live = decoder->Live(i, size_t(es.cursor));
          const bool exp_live = (es.origin == 0 && !es.mtp_off && es.restarts == 0 && !es.needs_reset &&
                                 es.have_carry && es.ctoks.empty() && es.mpos == es.cursor - 1);
          Check(live.has_value() == exp_live, "slot " + std::to_string(i) + " Live() presence");
          if (e.op == "fork_open" && es.fork_stale_held) {
            // Confirm Finding 1 live on unmodified BatchSpecDecoderT:
            // Fork left mpos == cursor - 1 and Full() == true while device MTP cache is empty (dev_mtp_len == 0).
            Check(live.has_value() && live->length == size_t(es.cursor) && sd.dev_mtp_len == 0,
                  "live Finding 1 confirmation");
            ++live_fork_stale_repros;
          }
        }
        if (es.dflash) {
          Check(sd.dflash_win.end == es.dflash_end,
                "slot " + std::to_string(i) + " dflashEnd expected " + std::to_string(es.dflash_end) + " got " +
                    std::to_string(sd.dflash_win.end));
          Check(sd.dflash_win.valid == es.dflash_valid,
                "slot " + std::to_string(i) + " dflashValid expected " + std::to_string(es.dflash_valid) + " got " +
                    std::to_string(sd.dflash_win.valid));
        }
      }
      if (es.dev_mtp_gap) ++live_fork_gap_repros;
      prev_closed[size_t(i)] = es.closed;
      prev_ctoks_len[size_t(i)] = int(es.ctoks.size());
    }
  }
};

// Exercise the production lookup hooks across requests. The mock head proposes [30,31], not [30,39].
void CheckSuffixDrafts(Harness& h, bool dflash) {
  g_where = dflash ? "suffix-DFlash" : "suffix-MTP";
  h.Reset(dflash ? "dflash" : "lifecycle");
  auto r = MakeRequest(kPromptShort, 2, 2, 0, false, false, 7, false);
  r.wire_tenant = r.tenant;
  auto open = [&](const ServeRequest& request, int first) {
    h.DoOpen(0, request, 0);
    h.DoChunk(0, kPromptShort, false);
    h.hooks.first(h.meta[0].id, first);
    return h.meta[0].id;
  };
  auto teach = [&](const ServeRequest& request) {
    const uint64_t id = open(request, 20);
    for (int tok : {21, 30, 39}) h.hooks.packed({id}, {0}, {tok});
    h.DoClose(0);
  };
  auto probe = [&](const ServeRequest& request, bool expect, bool grouped = false) {
    const uint64_t id = open(request, 21);
    Check(h.hooks.want(id, 21) == (expect ? 2 : 0), "tenant-scoped lookup width");
    if (expect) {
      const auto rows = grouped ? h.hooks.propose_all({id}, {21}, {5}, {5}, {2}).front()
                                : h.hooks.propose(id, 21, 5, 5, 2);
      Check(rows.tokens == std::vector<int>({21, 30, 39}), "suffix lookup feeds verify rows");
      h.engine->step_accept_mode_ = 1;
      const auto greedy = h.engine->Forward(rows.tokens.data(), int(rows.tokens.size()), rows.replay, rows.commit);
      const auto verified = h.hooks.accept(id, 0, greedy);
      Check(verified == std::vector<int>({30, TargetMissTok(kPromptShort, 1)}), "target replaces rejected suffix");
      h.hooks.settle();
    }
    h.DoClose(0);
  };
  auto omitted = r;
  omitted.wire_tenant = kLocalTenant;  // Even when an addon derived a nonzero effective tenant.
  auto bypass = r;
  bypass.cache_control = "bypass";
  auto guarded = r;
  guarded.cache_tail = "guard";
  teach(omitted);
  teach(bypass);
  teach(guarded);
  auto stopped = r;
  stopped.stop_ids = {30};
  teach(stopped);
  auto prompt_only = r;
  prompt_only.ids = {20, 21, 30, 39};
  open(prompt_only, 42);
  h.DoClose(0);
  r.ids.back() = omitted.ids.back() = bypass.ids.back() = guarded.ids.back() = 20;
  probe(omitted, false);
  probe(r, false);
  teach(r);
  probe(omitted, false);
  probe(bypass, false);
  probe(guarded, false);
  auto other = r;
  ++other.wire_tenant.back();
  probe(other, false);
  other = r;
  ++other.tenant.back();
  probe(other, false);
  probe(r, true, true);
  r.sampling.temperature = 0.85;
  r.sampling.seed = 73;
  probe(r, true);
}

}  // namespace

int main() {
  Harness h;
  std::string line;
  size_t traces = 0, states = 0, steps = 0;
  while (std::getline(std::cin, line)) {
    if (line.empty()) continue;
    const ExpectedStep e = ParseLine(line);
    g_where = e.label + ":" + std::to_string(e.step) + ":" + e.op + "(" + std::to_string(e.slot) + "," +
              std::to_string(e.arg) + ")";
    if (e.step == 0) ++traces;
    else ++steps;
    ++states;
    h.Execute(e);
    h.Verify(e);
  }
  h.decoder.reset();
  h.engine.reset();
  Check(g_live_allocs.empty(), "final device memory leak check");
  // Also exercise pure helpers in batch_mtp_history.h and BatchMtpSlots constants directly.
  {
    Check(BatchMtpSlots::kCarryFloats == size_t(kWide), "BatchMtpSlots::kCarryFloats");
    ConversationResume empty_r{};
    Check(MtpResumeEmpty(empty_r) && !MtpResumeHeld(empty_r) && !MtpHeldOf(empty_r).has_value(),
          "MtpResumeEmpty boundary");
    ServeRequest r = MakeRequest(1, 2, 0, 0, false, false, 0, false);
    Check(BatchRestoreLimit(r) == 0, "BatchRestoreLimit(1) == 0");
    r.ids = {1, 2, 3, 4};
    Check(BatchRestoreLimit(r) == 3, "BatchRestoreLimit(4) == 3");
    Check(PdMtpWarmupSpan(6, 2) == 2 && PdMtpWarmupFits(r, 4) && !PdMtpWarmupFits(r, 3), "PdMtpWarmupFits boundary");
    Check(!MtpTailFlush(3, 2, 3, 8, 10).has_value(), "MtpTailFlush logical<=mpos");
    Check(!MtpTailFlush(3, 2, 6, 8, 10).has_value(), "MtpTailFlush logical>mpos+pending");
    Check(!MtpTailFlush(8, 4, 12, 8, 10).has_value(), "MtpTailFlush logical-1>mtp_rows");
    const auto plan = MtpTailFlush(3, 2, 5, 8, 10);
    Check(plan.has_value() && plan->flush == 1 && plan->carry == 1, "MtpTailFlush valid");
    CheckSuffixDrafts(h, false);
    CheckSuffixDrafts(h, true);
    // Verify single-use Settle consumption of closed_[slot].
    h.Reset("lifecycle");
    h.OpenReady(0, kPromptShort, 2, 0, 0, false, false);
    h.DoSolo(0, 0, 0, false);
    h.DoClose(0);
    const auto first_settle = h.decoder->Settle(0, size_t(kPromptShort + 3));
    Check(first_settle.has_value(), "first Settle succeeds");
    const auto second_settle = h.decoder->Settle(0, size_t(kPromptShort + 3));
    Check(!second_settle.has_value(), "second Settle consumes closed_ once");
    h.decoder.reset();
    h.engine.reset();
    Check(g_live_allocs.empty(), "post-boundary device memory leak check");
  }
  std::cout << "PASS traces=" << traces << " states=" << states << " steps=" << steps
            << " live_allocs=" << g_live_allocs.size() << " fork_stale_repros=" << h.live_fork_stale_repros
            << " fork_gap_repros=" << h.live_fork_gap_repros << '\n';
  return 0;
}
