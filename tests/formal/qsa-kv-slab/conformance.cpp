// Conformance replay harness for Formal Verification #4 (qsa-kv-slab).
// Replays ITF traces from qsaKvSlab.qnt step-by-step against the REAL C++ headers:
//   - engine/model/flashnext/fixed_state.h (PlanFixedStateSlab, PendingGdnFoldRowsForCheckpoint,
//     FoldFixedSlabPendingGdn)
//   - engine/layers/gdn_pend.h (SpanPendRow)
//   - engine/runtime/retained_prefix.h (RetainedPrefix)
//   - engine/runtime/spec_span.h (PleSideKeep, GdnSideKeep, QsaRawSideKeep)
//   - engine/runtime/kv_page_pool*.h (KvPagePool)
//   - engine/runtime/qsa_kv_slab.h (QsaUnifiedKvSlab, through hip_host.h)
//   - engine/runtime/qwen4_kv_pool.h (QsaUnifiedKvController, QsaOverflowRowsToPromote)
//   - engine/runtime/kv_spill_policy.h (KvSpillWriter, WaitForAdmissionSpills)
//   - engine/serve/prefill_batch_plan.h (PagedPrefillCut)
//   - engine/runtime/sampling.h (sampling::Options::LimitDrafts)
// Built and invoked by replay.py and code_mutants.py (CPU-only, ASan+UBSan).
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <iterator>
#include <limits>
#include <list>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

// Include real headers via -I <engine> so code_mutants.py can substitute a mutated copy of engine/.
#define private public
#include <gfx1151/limits.h>
#include <layers/cache_storage.h>
#include <layers/gdn_pend.h>
#include <model/flashnext/fixed_state.h>
#include <runtime/kv_page_pool.h>
#include <runtime/kv_spill_policy.h>
#include <runtime/qwen4_kv_pool.h>
#include <runtime/retained_prefix.h>
#include <runtime/sampling.h>
#include <runtime/spec_span.h>
#include <serve/prefill_batch_plan.h>
#include <qsa_kv_slab_host.h>
#undef private

using namespace crucible;

namespace {

std::string g_where = "init";

[[noreturn]] void Fail(const std::string& msg) {
  std::cerr << "MISMATCH " << g_where << ": " << msg << "\n";
  std::exit(1);
}

#define CONF_CHECK(cond, msg)                                                                      \
  do {                                                                                             \
    if (!(cond)) Fail(msg);                                                                        \
  } while (0)

template <class T>
void ExpectEq(const char* what, const T& model, const T& code) {
  if (model == code) return;
  std::ostringstream os;
  os << what << ": model=" << model << " code=" << code;
  Fail(os.str());
}

int BlockTokenTag(int branch, int block_idx) {
  return (branch == 1 && block_idx == 0) ? 0 : branch;
}

int PosTokenTag(int branch, size_t pos) {
  return BlockTokenTag(branch, static_cast<int>(pos / kKvPageTokens));
}

int PackEntry(size_t pos, int tag) {
  return static_cast<int>(pos) * 8 + (tag + 1);
}

uint32_t RowTag(int branch, size_t pos) { return uint32_t(PackEntry(pos, PosTokenTag(branch, pos))); }

int32_t TokenAt(int branch, size_t pos) {
  return static_cast<int32_t>((PosTokenTag(branch, pos) + 1) * 1000 + static_cast<int>(pos % kKvPageTokens));
}

std::vector<int32_t> MakePrefixTokens(int branch, size_t count) {
  std::vector<int32_t> out(count);
  for (size_t i = 0; i < count; ++i) out[i] = TokenAt(branch, i);
  return out;
}

std::vector<int32_t> MakeTokenSlice(int branch, size_t start, size_t count) {
  std::vector<int32_t> out(count);
  for (size_t i = 0; i < count; ++i) out[i] = TokenAt(branch, start + i);
  return out;
}

StateTenant MakeTenant(int base_tenant) {
  StateTenant t = kLocalTenant;
  if (base_tenant != 0) t[0] = static_cast<uint8_t>(base_tenant);
  return t;
}

std::string FormatIntList(const std::vector<int32_t>& xs) {
  if (xs.empty()) return "-";
  std::ostringstream os;
  for (size_t i = 0; i < xs.size(); ++i) {
    if (i) os << ',';
    os << xs[i];
  }
  return os.str();
}

// The checkpoint store in the order of last use: id, position, the id that it links to, and the saves since its last use.
std::string FormatCheckpoints(const QsaUnifiedKvController& ctrl) {
  std::ostringstream os;
  for (const uint64_t cid : ctrl.ckpt_lru_) {
    const auto& entry = ctrl.ckpt_store_.at(cid);
    os << (os.tellp() ? "," : "") << cid << ':' << entry.token_pos << ':' << entry.before << ':' << ctrl.ckpt_saves_ - entry.last_use;
  }
  return os.tellp() ? os.str() : "-";
}

// The cold pages by page number, and the pages of the two eviction lists in order. A use counts the released sequences, and
// the model has its rank. A stranded page has the use 0.
std::string FormatColdPages(const KvPagePool& pool) {
  std::set<uint64_t> uses;
  for (const auto& page : pool.pages_)
    if (page.state == PageState::ColdCached && pool.nodes_[page.tree_node].last_use) uses.insert(pool.nodes_[page.tree_node].last_use);
  std::ostringstream os;
  for (size_t pid = 0; pid < pool.pages_.size(); ++pid) {
    const auto& page = pool.pages_[pid];
    if (page.state != PageState::ColdCached) continue;
    const auto& node = pool.nodes_[page.tree_node];
    int depth = 0;
    for (uint32_t up = node.parent; up != kInvalidTreeNode; up = pool.nodes_[up].parent) ++depth;
    os << (os.tellp() ? "," : "") << pid << ':' << int(node.key.tenant[0]) << ':' << depth << ':' << node.tokens[0] / 1000 - 1
       << ':' << page.expired << ':' << node.proven << ':'
       << (node.last_use ? 1 + std::distance(uses.begin(), uses.find(node.last_use)) : 0);
  }
  return os.tellp() ? os.str() : "-";
}

std::string FormatEvictionLists(const KvPagePool& pool) {
  const auto pages = [&](const std::list<uint32_t>& leaves) {
    std::vector<int32_t> out;
    for (const uint32_t id : leaves) out.push_back(pool.nodes_[id].page_id);
    return FormatIntList(out);
  };
  return pages(pool.probation_leaves_) + "/" + pages(pool.protected_leaves_);
}

struct CkptBlob {
  size_t token_pos = 0;
  int branch = -1;
  size_t folded_len = 0;
  std::array<int, 16> ple_ring{};
  std::array<int, 16> ghist{};
};

struct SlotRecurrentState {
  int branch = 0;
  bool exact_mode = false;
  bool spec_enabled = false;
  std::string cache_ctrl = "auto";
  size_t prompt_len = 0;
  size_t hist_len = 0;
  int replay = 0;
  size_t gstate_len = 0;
  RetainedPrefix retained;
  std::array<int, 16> ple_ring{};
  std::array<int, 16> ghist{};
  std::array<int, 16> gpend{};

  void Reset() {
    branch = 0;
    exact_mode = false;
    spec_enabled = false;
    cache_ctrl = "auto";
    prompt_len = 0;
    hist_len = 0;
    replay = 0;
    gstate_len = 0;
    retained.Reset();
    ple_ring.fill(-1);
    ghist.fill(-1);
    gpend.fill(-1);
  }
};

struct SideBuffer {
  int stream = -1;
  size_t pos0 = 0;
  int rows = 0;
  std::array<int, 8> ple{};
  std::array<int, 3> gdn{};
  void Reset() {
    stream = -1;
    pos0 = 0;
    rows = 0;
    ple.fill(-1);
    gdn.fill(-1);
  }
};

bool PleWindowValid(const std::array<int, 16>& ring, size_t token_pos, int branch) {
  for (size_t k = 1; k <= 9; ++k) {
    if (token_pos < k) continue;
    const size_t src = token_pos - k;
    if (ring[src & 15] != PackEntry(src, PosTokenTag(branch, src))) return false;
  }
  return true;
}

bool GhistWindowValid(const std::array<int, 16>& ring, size_t token_pos, int branch) {
  for (size_t k = 1; k <= 3; ++k) {
    if (token_pos < k) continue;
    const size_t src = token_pos - k;
    if (ring[src & 15] != PackEntry(src, PosTokenTag(branch, src))) return false;
  }
  return true;
}

// The pages are in the real slab class. The recurrent state is a model of the engine's sequence state, because the engine
// keeps it outside the slab.
class FoldingQsaKvSlab final : public QsaKvSlabBackend {
 public:
  explicit FoldingQsaKvSlab(int max_slots)
      : pages_(kQsaKvLayoutFp16, /*pool_bf16=*/true, /*max_context=*/1024, {}),
        plan16_(PlanFixedStateSlab(std::vector<int>{0},
                                   size_t(kSpecSpanMax) * kGdnHeads * kGdnPendFloats * sizeof(float))),
        rec_(size_t(max_slots)),
        bound_(size_t(max_slots)),
        overflow_attached_(size_t(max_slots), false) {
    for (auto& r : rec_) r.Reset();
    side_.Reset();
    scratch_slab_.assign(plan16_.total_bytes, 0);
  }

  void ConfigureDynamic(uint32_t pages_per_seg, uint32_t initial_segs, uint32_t max_segs, int max_slots) override {
    pages_.ConfigureDynamic(pages_per_seg, initial_segs, max_segs, max_slots);
  }

  bool TryAllocateKvSegment(uint32_t seg_id) override { return pages_.TryAllocateKvSegment(seg_id); }

  void FreeKvSegment(uint32_t seg_id) override {
    CONF_CHECK(synced_, "FreeKvSegment called before Synchronize");
    pages_.FreeKvSegment(seg_id);
  }

  void BindSlotPages(int slot, std::span<const int32_t> pool_pids, bool attach_overflow) override {
    if (fail_next_bind) {
      fail_next_bind = false;
      throw std::runtime_error("injected BindSlotPages failure");
    }
    pages_.BindSlotPages(slot, pool_pids, attach_overflow);
    bound_.at(size_t(slot)).assign(pool_pids.begin(), pool_pids.end());
    overflow_attached_.at(size_t(slot)) = attach_overflow;
  }

  void CopyPageRows(int32_t dst_pid, int dst_slot, int32_t src_pid, int src_slot, int count) override {
    CONF_CHECK(count > 0 && count <= int(kKvPageTokens), "invalid CopyPageRows count");
    pages_.CopyPageRows(dst_pid, dst_slot, src_pid, src_slot, count);
    synced_ = false;
  }

  void CopyFromOverflow(int32_t dst_pid, int slot, int count) override {
    CONF_CHECK(count > 0 && count <= int(kKvPageTokens), "invalid CopyFromOverflow count");
    pages_.CopyFromOverflow(dst_pid, slot, count);
    synced_ = false;
    ++overflow_promote_calls;
  }

  void ExtractKvPage(int32_t pid, uint8_t* dst) override { pages_.ExtractKvPage(pid, dst); }

  void RestoreKvPage(int32_t pid, const uint8_t* src) override { pages_.RestoreKvPage(pid, src); }

  bool SupportsPendingCheckpointFold() const noexcept override { return true; }

  bool SaveRecurrentCheckpoint(int slot, uint8_t* dst) override {
    return SaveRecurrentCheckpointAtPos(slot, dst, 0);
  }

  bool SaveRecurrentCheckpointAtPos(int slot, uint8_t* dst, size_t token_pos) override {
    SettlePleSide();
    auto& r = rec_.at(size_t(slot));
    const int fold_rows = PendingGdnFoldRowsForCheckpoint(
        r.retained.Fields(), r.hist_len, token_pos, kSpecSpanMax, kKvPageTokens);
    if (fold_rows < 0) return false;

    // Verify every folded pending row tag and exercise real FoldFixedSlabPendingGdn on a real 1-layer slab.
    CONF_CHECK(r.gstate_len == r.retained.Fields()[1], "gstate_len != retCommitted during fold");
    for (int i = 0; i < fold_rows; ++i) {
      const size_t pos = r.retained.Fields()[1] + size_t(i);
      CONF_CHECK(r.gpend[size_t(i)] == PackEntry(pos, PosTokenTag(r.branch, pos)),
                 "folded gpend entry disagrees with committed token");
    }
    if (fold_rows > 0) {
      // Exercise real FoldFixedSlabPendingGdn bounds & two-bank SpanPendRow on scratch_slab_.
      std::fill(scratch_slab_.begin(), scratch_slab_.end(), 0);
      CONF_CHECK(FoldFixedSlabPendingGdn(scratch_slab_.data(), scratch_slab_.size(), plan16_, fold_rows, false),
                 "FoldFixedSlabPendingGdn failed");
    }
    CONF_CHECK(PleWindowValid(r.ple_ring, token_pos, r.branch), "PLE ring window corrupted at checkpoint");
    CONF_CHECK(GhistWindowValid(r.ghist, token_pos, r.branch), "GDN ghist window corrupted at checkpoint");

    CkptBlob blob{};
    blob.token_pos = token_pos;
    blob.branch = r.branch;
    blob.folded_len = r.gstate_len + size_t(fold_rows);
    blob.ple_ring = r.ple_ring;
    blob.ghist = r.ghist;
    CONF_CHECK(blob.folded_len == token_pos, "folded checkpoint length disagrees with token_pos");
    std::memcpy(dst, &blob, sizeof(CkptBlob));
    return true;
  }

  void RestoreRecurrentCheckpoint(int slot, const uint8_t* src) override {
    CkptBlob blob{};
    std::memcpy(&blob, src, sizeof(CkptBlob));
    auto& r = rec_.at(size_t(slot));
    CONF_CHECK(blob.folded_len == blob.token_pos, "restored ckpt folded_len mismatch");
    CONF_CHECK(PleWindowValid(blob.ple_ring, blob.token_pos, r.branch), "restored PLE ring invalid");
    CONF_CHECK(GhistWindowValid(blob.ghist, blob.token_pos, r.branch), "restored ghist invalid");
    r.hist_len = blob.token_pos;
    r.gstate_len = blob.folded_len;
    r.replay = 0;
    r.ple_ring = blob.ple_ring;
    r.ghist = blob.ghist;
    r.gpend.fill(-1);
    CONF_CHECK(RetainedPrefix::FromFields({blob.token_pos, blob.token_pos, blob.token_pos, 0}, r.retained),
               "FromFields failed on restored checkpoint");
  }

  bool CopyRecurrentState(int dst_slot, int src_slot) override {
    SettlePleSide();
    const auto& src = rec_.at(size_t(src_slot));
    const auto f = src.retained.Fields();
    if (f[0] != f[1] || f[0] != src.hist_len || src.hist_len == 0) return false;
    rec_.at(size_t(dst_slot)) = src;
    return true;
  }

  void Synchronize() override { synced_ = true; }

  void SettlePleSide() {
    if (side_.stream < 0) return;
    const SideBuffer sb = side_;
    side_.Reset();
    auto& r = rec_.at(size_t(sb.stream));
    const long kept_raw = static_cast<long>(r.hist_len) - static_cast<long>(sb.pos0);
    const int clamped_kept = static_cast<int>(std::clamp<long>(kept_raw, 0, sb.rows));
    const int ple_keep = PleSideKeep(sb.rows, clamped_kept);
    for (int j = 0; j < ple_keep; ++j) {
      const size_t p = sb.pos0 + size_t(kMaxRows) + size_t(j);
      r.ple_ring[p & 15] = sb.ple[size_t(j)];
    }
    const int gdn_keep = GdnSideKeep(sb.rows, clamped_kept);
    for (int j = 0; j < gdn_keep; ++j) {
      const size_t p = sb.pos0 + size_t(kGdnRingSafeRows) + size_t(j);
      r.ghist[p & 15] = sb.gdn[size_t(j)];
    }
  }

  // Writes the tag of row `pos` where a kernel writes that row: through the device page table of the slot. A position past
  // the last page is in the overflow page.
  void StampRow(int slot, size_t pos, uint32_t tag) {
    for (int layer : {0, kQsaTrunkLayers - 1})
      for (uint32_t* word : RowWords(slot, pos, layer))
        if (word) *word = tag;
  }
  bool RowHas(int slot, size_t pos, uint32_t tag) const {
    for (int layer : {0, kQsaTrunkLayers - 1})
      for (const uint32_t* word : RowWords(slot, pos, layer))
        if (word && *word != tag) return false;
    return true;
  }
  // True when a page holds the 64 rows of one block. The tag names the text of the block.
  bool PageHas(int32_t pid, int block, int tag) const {
    for (int layer : {0, kQsaTrunkLayers - 1})
      for (size_t row = 0; row < kKvPageTokens; ++row)
        for (const uint32_t* word : PageWords(uint32_t(pages_.EncodeGpuPageId(pid)), row, layer))
          if (word && *word != uint32_t(PackEntry(size_t(block) * kKvPageTokens + row, tag))) return false;
    return true;
  }
  size_t PagePayloadBytes() const { return pages_.PagePayloadBytes(); }

  SlotRecurrentState& Rec(int slot) { return rec_.at(size_t(slot)); }
  SideBuffer& Side() { return side_; }
  const std::vector<int32_t>& BoundPages(int slot) const { return bound_.at(size_t(slot)); }
  bool OverflowAttached(int slot) const { return overflow_attached_.at(size_t(slot)); }

  bool fail_next_bind = false;
  int overflow_promote_calls = 0;

 private:
  // The last word of the K row, of the V row and of the index entry. Only the first row of 4 has an index entry.
  std::array<uint32_t*, 3> RowWords(int slot, size_t pos, int layer) const {
    return PageWords(uint32_t(pages_.SlotPageIdsPtr(slot)[pos / kKvPageTokens]), pos % kKvPageTokens, layer);
  }
  std::array<uint32_t*, 3> PageWords(uint32_t page, size_t row, int layer) const {
    const size_t seg = page >> kQsaSegShift, in_seg = page & kQsaSegMask;
    const QsaPagedLayerSegs& segs = *pages_.LayerSegsPtr(layer);
    CONF_CHECK(segs.k[seg] && segs.v[seg] && segs.pool[seg], "the page table names a segment that is not there");
    const auto last = [&](uint8_t* base, size_t row_bytes) {
      return reinterpret_cast<uint32_t*>(base + (in_seg * kKvPageTokens + row + 1) * row_bytes) - 1;
    };
    auto* const index = reinterpret_cast<uint32_t*>(segs.pool[seg] + in_seg * pages_.pool_page_bytes_);
    return {last(segs.k[seg], pages_.k_pos_bytes_), last(segs.v[seg], pages_.v_pos_bytes_),
            row % 4 ? nullptr : index + (kIdxDim / 2 - 1) * 16 + row / 4};
  }

  QsaUnifiedKvSlab pages_;
  FixedStateSlabPlan plan16_;
  std::vector<uint8_t> scratch_slab_;
  std::vector<SlotRecurrentState> rec_;
  SideBuffer side_;
  std::vector<std::vector<int32_t>> bound_;
  std::vector<bool> overflow_attached_;
  bool synced_ = true;
};

void MaybeSaveDecodeCkpt(QsaUnifiedKvController& ctrl, FoldingQsaKvSlab& slab, int slot,
                         size_t prev_tokens, size_t committed_tokens, size_t live_tokens) {
  if (committed_tokens < kKvPageTokens) return;
  const size_t boundary = (committed_tokens / kKvPageTokens) * kKvPageTokens;
  if (boundary <= prev_tokens) return;
  const auto& r = slab.Rec(slot);
  const bool can_exact = (live_tokens == boundary) && !(r.spec_enabled && r.replay > 0);
  if (can_exact) {
    ctrl.SaveRecurrentCheckpointAt(slot, boundary);
  } else if (!r.exact_mode && ctrl.SupportsPendingCheckpointFold()) {
    ctrl.SaveRecurrentCheckpointAt(slot, boundary);
  }
}

void CheckStateMatchesModel(QsaUnifiedKvController& ctrl, FoldingQsaKvSlab& slab,
                            int num_slots, std::istream& exp_stream) {
  ctrl.Pool().CheckInvariants();

  uint32_t exp_alloc_segs = 0;
  int exp_retiring = -1;
  uint32_t exp_free = 0, exp_active = 0, exp_cold = 0, exp_spilling = 0;
  std::string exp_ckpts, exp_cold_pages, exp_lists;
  int exp_ceiling = 0;
  exp_stream >> exp_alloc_segs >> exp_retiring >> exp_free >> exp_active >> exp_cold >> exp_spilling
      >> exp_ckpts >> exp_cold_pages >> exp_lists >> exp_ceiling;

  const auto counts = ctrl.Pool().Counts();
  ExpectEq("allocSegs", exp_alloc_segs, ctrl.Pool().AllocatedSegments());
  ExpectEq("hasRetiring", exp_retiring >= 0, ctrl.Pool().HasRetiringSegment());
  ExpectEq("freePages", exp_free, counts.free_pages);
  ExpectEq("activePages", exp_active, counts.active_unique_pages);
  ExpectEq("coldPages", exp_cold, counts.cold_cached_pages);
  ExpectEq("spillingPages", exp_spilling, counts.spilling_pages);
  ExpectEq("checkpoints", exp_ckpts, FormatCheckpoints(ctrl));
  ExpectEq("ckptStoreSize", ctrl.ckpt_lru_.size(), ctrl.ckpt_store_.size());
  ExpectEq("cold pages", exp_cold_pages, FormatColdPages(ctrl.Pool()));
  ExpectEq("eviction lists", exp_lists, FormatEvictionLists(ctrl.Pool()));
  // A cached page keeps its rows, also after a move.
  std::istringstream cold(exp_cold_pages == "-" ? "" : exp_cold_pages);
  int pid = 0, tenant = 0, block = 0, tag = 0, expired = 0, proven = 0, use = 0;
  char sep = 0;
  while (cold >> pid >> sep >> tenant >> sep >> block >> sep >> tag >> sep >> expired >> sep >> proven >> sep >> use) {
    CONF_CHECK(slab.PageHas(pid, block, tag), "cold page " + std::to_string(pid) + " has wrong rows");
    cold >> sep;
  }

  for (int s = 0; s < num_slots; ++s) {
    int exp_act = 0;
    size_t exp_tok = 0, exp_written = 0, exp_partial = 0;
    std::string exp_pids_str, exp_bound_str;
    size_t exp_rl = 0, exp_rc = 0, exp_rw = 0, exp_rp = 0;
    int exp_sharing = 0;
    size_t exp_matched = 0;
    exp_stream >> exp_act >> exp_tok >> exp_written >> exp_partial >> exp_pids_str >> exp_bound_str
        >> exp_rl >> exp_rc >> exp_rw >> exp_rp >> exp_sharing >> exp_matched;
    CONF_CHECK(bool(exp_stream), "the expected state is too short");

    ExpectEq("slot.active", exp_act != 0, ctrl.SlotActive(s));
    if (exp_act != 0) {
      ExpectEq("slot.tokenCount", exp_tok, ctrl.SlotTokenCount(s));
      ExpectEq("slot.writtenTokens", exp_written, ctrl.slots_[size_t(s)].written_tokens);
      ExpectEq("slot.sharing", exp_sharing, int(ctrl.slots_[size_t(s)].sharing));
      ExpectEq("slot.matchedTokens", exp_matched, ctrl.slots_[size_t(s)].matched_tokens);
      ExpectEq("slot.pageIds", exp_pids_str, FormatIntList(ctrl.SlotPages(s)));
      ExpectEq("slot.boundPages", exp_bound_str, FormatIntList(slab.BoundPages(s)));
      ExpectEq("slot.overflowAttached", true, slab.OverflowAttached(s));
      for (size_t p = 0; p < exp_written; ++p)
        CONF_CHECK(slab.RowHas(s, p, RowTag(slab.Rec(s).branch, p)), "slot " + std::to_string(s) + " reads a wrong row " + std::to_string(p));
      const auto f = slab.Rec(s).retained.Fields();
      ExpectEq("slot.retLen", exp_rl, f[0]);
      ExpectEq("slot.retCommitted", exp_rc, f[1]);
      ExpectEq("slot.retWindowStart", exp_rw, f[2]);
      ExpectEq("slot.retPending", exp_rp, f[3]);
      RetainedPrefix saved;
      CONF_CHECK(RetainedPrefix::FromFields(f, saved) && saved.Fields() == f, "a saved state does not load again");
    } else {
      ExpectEq("inactive.boundPages", std::string("-"), FormatIntList(slab.BoundPages(s)));
      ExpectEq("inactive.overflowAttached", false, slab.OverflowAttached(s));
    }
  }
}

constexpr double kAgeLimit = 1e6;  // seconds. The clock of a trace is the number of its steps.

// Replays every trace from stdin against the real QsaUnifiedKvController + KvPagePool + FoldingQsaKvSlab.
void ReplayTracesFromStdin() {
  std::string line;
  size_t total_traces = 0;
  size_t total_steps = 0;
  std::map<std::string, size_t> action_counts;

  while (std::getline(std::cin, line)) {
    if (line.empty()) continue;
    std::istringstream hdr(line);
    std::string kind;
    hdr >> kind;
    CONF_CHECK(kind == "TRACE", "expected TRACE header, got: " + kind);
    int trace_idx = 0, num_slots = 0;
    uint32_t pps = 0, min_segs = 0, max_segs = 0;
    std::string label;
    hdr >> trace_idx >> label >> num_slots >> pps >> min_segs >> max_segs;

    FoldingQsaKvSlab slab(num_slots);
    QsaKvPoolOptions opts;
    opts.max_slots = num_slots;
    opts.pages_per_segment = pps;
    opts.min_segments = min_segs;
    opts.max_segments = max_segs;
    opts.page_payload_bytes = opts.page_budget_bytes = slab.PagePayloadBytes();
    opts.recurrent_checkpoint_bytes = sizeof(CkptBlob);
    opts.cache_budget_bytes = 4 * sizeof(CkptBlob);  // cap = std::max(4, 4) = 4
    opts.idle_shrink_seconds = 1e9;                  // disable wall-clock idle shrink during deterministic replay
    opts.cold_max_idle_seconds = kAgeLimit;
    QsaUnifiedKvController ctrl(slab, opts);
    // A release runs the scans for expired pages by the clock of the machine. Here a scan runs only in a step that names it.
    constexpr double kNever = std::numeric_limits<double>::infinity();
    KvPagePool& pool = ctrl.Pool();
    pool.last_expire_scan_s_ = pool.last_stranded_scan_s_ = kNever;
    const auto scan_ages = [&](double now_s) {
      pool.last_expire_scan_s_ = -kNever;
      pool.ExpireColdPages(now_s);
      pool.last_expire_scan_s_ = kNever;
    };
    // Keep pressure healthy and deterministic (no background host-RAM jitter).
    nemochonk::HostPressureSample healthy{};
    healthy.host_available_bytes = uint64_t(128) << 30;
    ctrl.SetHostPressureOverrideForTest(healthy);

    uint64_t req_nonce = 0;
    std::vector<uint8_t> spill_buf(slab.PagePayloadBytes(), 0);

    while (std::getline(std::cin, line)) {
      if (line == "ENDTRACE") break;
      const size_t bar = line.find(" | ");
      CONF_CHECK(bar != std::string::npos, "missing | delimiter");
      std::istringstream lhs(line.substr(0, bar));
      std::istringstream rhs(line.substr(bar + 3));

      std::string step_kw, action;
      int step_i = 0, argc = 0;
      lhs >> step_kw >> step_i >> action >> argc;
      g_where = label + " step " + std::to_string(step_i) + " (" + action + ")";
      ++total_steps;
      ++action_counts[action];

      if (action == "openReq") {
        int slot = 0, branch = 0, prompt_len = 0, base_tenant = 0;
        std::string cache_ctrl;
        int exact_i = 0, spec_i = 0, fail_i = 0;
        lhs >> slot >> branch >> prompt_len >> base_tenant >> cache_ctrl >> exact_i >> spec_i >> fail_i;
        const auto tokens = MakePrefixTokens(branch, size_t(prompt_len));
        const StateTenant tenant = MakeTenant(base_tenant);
        slab.Rec(slot).Reset();
        slab.Rec(slot).branch = branch;
        slab.Rec(slot).exact_mode = (exact_i != 0);
        slab.Rec(slot).spec_enabled = (spec_i != 0);
        slab.Rec(slot).cache_ctrl = cache_ctrl;
        slab.Rec(slot).prompt_len = size_t(prompt_len);
        if (fail_i != 0) slab.fail_next_bind = true;
        try {
          const auto res = ctrl.OpenRequest(++req_nonce, slot, 1, tenant, tokens, {}, cache_ctrl,
                                            size_t(prompt_len > 0 ? prompt_len - 1 : 0));
          if (!res.ok) slab.Rec(slot).Reset();
          else ctrl.RestoreSlotRecurrentCheckpoint(slot);
        } catch (const std::runtime_error&) {
          CONF_CHECK(fail_i != 0, "unexpected OpenRequest exception");
          slab.Rec(slot).Reset();
        }
        slab.fail_next_bind = false;  // a refused open binds no page table
      } else if (action == "prefillChunk") {
        int slot = 0;
        lhs >> slot;
        slab.SettlePleSide();
        auto& r = slab.Rec(slot);
        const size_t cursor = ctrl.slots_[size_t(slot)].written_tokens;
        const int left = static_cast<int>(r.prompt_len - cursor);
        const int cut_rows = PagedPrefillCut(cursor, left, r.prompt_len, 0, {}, {}, 0,
                                             r.cache_ctrl, r.exact_mode, kKvPageTokens);
        const size_t new_cursor = cursor + size_t(cut_rows);
        const bool is_final = (new_cursor == r.prompt_len);

        // Verify conv ring reads at cursor if resuming from checkpoint.
        if (cursor > 0) {
          CONF_CHECK(PleWindowValid(r.ple_ring, cursor, r.branch), "prefill PLE read bad");
          CONF_CHECK(GhistWindowValid(r.ghist, cursor, r.branch), "prefill ghist read bad");
        }
        CONF_CHECK(r.retained.Forward(cut_rows, 0, cut_rows).empty(), "RetainedPrefix::Forward failed on prefill");
        r.hist_len = new_cursor;
        r.gstate_len = new_cursor;
        r.replay = 0;
        for (size_t p = cursor; p < new_cursor; ++p) {
          r.ple_ring[p & 15] = PackEntry(p, PosTokenTag(r.branch, p));
          r.ghist[p & 15] = PackEntry(p, PosTokenTag(r.branch, p));
        }
        // Stamp KV pages through bound page table.
        for (size_t p = cursor; p < new_cursor; ++p) slab.StampRow(slot, p, RowTag(r.branch, p));
        ctrl.CanonicalizeCompleted(slot, new_cursor);
        if ((is_final || !r.exact_mode) && new_cursor > 0 && (new_cursor % kKvPageTokens) == 0) {
          ctrl.SaveRecurrentCheckpointAt(slot, new_cursor);
        }
      } else if (action == "specDecode") {
        int slot = 0, rows = 0, accepted = 0, fin_i = 0;
        lhs >> slot >> rows >> accepted >> fin_i;
        slab.SettlePleSide();
        auto& r = slab.Rec(slot);
        const size_t pos0 = r.hist_len;
        const size_t prev_tokens = ctrl.SlotTokenCount(slot);
        CONF_CHECK(PleWindowValid(r.ple_ring, pos0, r.branch), "specDecode PLE read bad");
        CONF_CHECK(GhistWindowValid(r.ghist, pos0, r.branch), "specDecode ghist read bad");
        CONF_CHECK(r.retained.Forward(rows, r.replay, 1).empty(), "RetainedPrefix::Forward failed on decode");
        const size_t live_len = pos0 + size_t(accepted) + 1;
        CONF_CHECK(r.retained.Truncate(live_len).empty(), "RetainedPrefix::Truncate failed");

        // Update ple_ring / ple_side, ghist / gdn_side, gpend.
        const int ple_direct = std::min(rows, kMaxRows);
        for (int i = 0; i < ple_direct; ++i) {
          const size_t p = pos0 + size_t(i);
          r.ple_ring[p & 15] = PackEntry(p, i <= accepted ? PosTokenTag(r.branch, p) : -1);
        }
        const int gdn_direct = std::min(rows, kGdnRingSafeRows);
        for (int i = 0; i < gdn_direct; ++i) {
          const size_t p = pos0 + size_t(i);
          r.ghist[p & 15] = PackEntry(p, i <= accepted ? PosTokenTag(r.branch, p) : -1);
        }
        if (rows > kMaxRows) {
          auto& sb = slab.Side();
          sb.stream = slot;
          sb.pos0 = pos0;
          sb.rows = rows;
          sb.ple.fill(-1);
          sb.gdn.fill(-1);
          for (int i = kMaxRows; i < rows; ++i) {
            const size_t p = pos0 + size_t(i);
            sb.ple[size_t(i - kMaxRows)] = PackEntry(p, i <= accepted ? PosTokenTag(r.branch, p) : -1);
          }
          for (int i = kGdnRingSafeRows; i < rows; ++i) {
            const size_t p = pos0 + size_t(i);
            sb.gdn[size_t(i - kGdnRingSafeRows)] = PackEntry(p, i <= accepted ? PosTokenTag(r.branch, p) : -1);
          }
        }
        for (int i = 1; i < rows; ++i) {
          const size_t p = pos0 + size_t(i);
          r.gpend[size_t(i - 1)] = PackEntry(p, i <= accepted ? PosTokenTag(r.branch, p) : -1);
        }
        r.hist_len = live_len;
        r.gstate_len = pos0 + 1;
        r.replay = accepted;
        if (rows > 1) slab.SettlePleSide();

        // Stamp newly generated KV rows into bound tail page / overflow page.
        const size_t prev_pages = KvPagePool::PagesForTokens(prev_tokens);
        const size_t boundary_pos = prev_pages * kKvPageTokens;
        const size_t commit_all = size_t(accepted) + 1;
        for (size_t p = prev_tokens; p < prev_tokens + commit_all; ++p) slab.StampRow(slot, p, RowTag(r.branch, p));

        if (fin_i != 0) {
          // FinishTailPageBeforeRelease + ReleaseSlot
          const size_t need_rows = boundary_pos - prev_tokens;
          if (ctrl.PagesNeededForSlotAppend(slot, need_rows) == 0) {
            const auto tail_toks = MakeTokenSlice(r.branch, prev_tokens, need_rows);
            const auto cr = ctrl.CommitDecodeTokens(slot, tail_toks, /*allow_preempt=*/false);
            CONF_CHECK(cr.outcome == QsaCommitOutcome::Ok, "FinishTailPageBeforeRelease commit failed");
            MaybeSaveDecodeCkpt(ctrl, slab, slot, prev_tokens, ctrl.SlotTokenCount(slot), live_len);
            ctrl.ReleaseSlot(slot, boundary_pos, true);
          } else {
            ctrl.ReleaseSlot(slot, prev_tokens, true);
          }
          slab.Rec(slot).Reset();
        } else {
          const auto toks = MakeTokenSlice(r.branch, prev_tokens, commit_all);
          const auto cr = ctrl.CommitDecodeTokens(slot, toks, /*allow_preempt=*/true);
          for (const auto& ps : cr.paused_slots) {
            slab.Rec(ps.slot).Reset();
          }
          if (cr.outcome == QsaCommitOutcome::SelfPaused) {
            slab.Rec(slot).Reset();
          } else if (cr.outcome == QsaCommitOutcome::SingleSessionCeiling) {
            ctrl.ReleaseSlot(slot, prev_tokens, true);
            slab.Rec(slot).Reset();
          } else {
            // Verify overflow promotion wrote real KV rows when crossing a page boundary!
            for (size_t p = boundary_pos; p < prev_tokens + commit_all; ++p)
              CONF_CHECK(slab.RowHas(slot, p, RowTag(r.branch, p)), "overflow promotion lost KV row");
            MaybeSaveDecodeCkpt(ctrl, slab, slot, prev_tokens, ctrl.SlotTokenCount(slot), live_len);
          }
        }
      } else if (action == "forkSlot") {
        int src_slot = 0, dst_slot = 0;
        lhs >> src_slot >> dst_slot;
        const bool ok = ctrl.ForkSlot(++req_nonce, src_slot, dst_slot, 1);
        if (!ok) slab.Rec(dst_slot).Reset();
      } else if (action == "releaseSlot") {
        int slot = 0, keep_i = 0;
        lhs >> slot >> keep_i;
        if (slab.Side().stream == slot) slab.SettlePleSide();
        const size_t written = ctrl.slots_[size_t(slot)].written_tokens;
        ctrl.ReleaseSlot(slot, written, keep_i != 0);
        slab.Rec(slot).Reset();
      } else if (action == "spillCold") {
        int throw_i = 0;
        lhs >> throw_i;
        CONF_CHECK(throw_i == 0, "unexpected throw flag in normal trace");
        const PoolClock clk{1.0, 1, 40.0};
        const auto ev = ctrl.Pool().EvictOneColdLeaf(clk, /*allow_spill=*/true);
        CONF_CHECK(ev.evicted, "expected cold leaf to evict");
        for (const auto& item : ctrl.Pool().DrainEnqueuedSpills()) {
          slab.ExtractKvPage(item.page_id, spill_buf.data());
        }
        ctrl.ReclaimEvictedCheckpoints();
      } else if (action == "completeSpill") {
        int pid = 0;
        lhs >> pid;
        CONF_CHECK(ctrl.Pool().CompleteSpill(pid, true), "CompleteSpill returned false");
        if (ctrl.Pool().HasRetiringSegment()) {
          (void)ctrl.TryFinalizeRetiringSegment();
        }
      } else if (action == "shrinkTail") {
        int idle_i = 0, allow_spill_i = 0, throw_i = 0;
        lhs >> idle_i >> allow_spill_i >> throw_i;
        CONF_CHECK(throw_i == 0, "unexpected throw flag in normal trace");
        if (allow_spill_i == 0) {
          // Pressure and a manual call have the same rules, so the steps take turns.
          const ShrinkReason reason = idle_i ? ShrinkReason::Idle : step_i % 2 ? ShrinkReason::Pressure : ShrinkReason::Manual;
          (void)ctrl.ExecuteShrinkTailSegment(/*allow_spill_cold=*/false, reason);
        } else {
          const PoolClock clk{1.0, 1, 40.0};
          const auto sr = ctrl.Pool().BeginShrinkTailSegment(clk, /*allow_spill_cold=*/true, ShrinkReason::Manual);
          CONF_CHECK(sr.started, "BeginShrinkTailSegment failed");
          for (const auto& rel : sr.relocations) {
            slab.CopyPageRows(rel.dst_page_id, 0, rel.src_page_id, 0, static_cast<int>(rel.rows));
          }
          for (uint64_t seq_id : sr.remapped_seq_ids) {
            for (int i = 0; i < num_slots; ++i) {
              if (ctrl.slots_[size_t(i)].active && ctrl.slots_[size_t(i)].pool_seq_id == seq_id) {
                ctrl.PrepareSlotForDecode(i);
                break;
              }
            }
          }
          for (const auto& item : ctrl.Pool().DrainEnqueuedSpills()) {
            slab.ExtractKvPage(item.page_id, spill_buf.data());
          }
          ctrl.ReclaimEvictedCheckpoints();
          if (sr.ready_to_finalize) (void)ctrl.TryFinalizeRetiringSegment();
        }
      } else if (action == "expireStranded") {
        pool.last_stranded_scan_s_ = -kNever;
        ctrl.MaybeContractSegments();
        pool.last_stranded_scan_s_ = kNever;
      } else if (action == "expireAged") {
        // The age limit takes each page that is as old as the newest page of the uses up to this one.
        uint64_t up_to = 0;
        lhs >> up_to;
        std::set<uint64_t> uses;
        for (const auto& page : pool.pages_)
          if (page.state == PageState::ColdCached && pool.nodes_[page.tree_node].last_use) uses.insert(pool.nodes_[page.tree_node].last_use);
        CONF_CHECK(up_to >= 1 && up_to <= uses.size(), "the model names a use that the pool does not have");
        const uint64_t last = *std::next(uses.begin(), std::ptrdiff_t(up_to - 1));
        double since = -1.0;
        for (const auto& page : pool.pages_)
          if (page.state == PageState::ColdCached && pool.nodes_[page.tree_node].last_use == last) since = std::max(since, page.cold_since_s);
        CONF_CHECK(since >= 0.0, "a cold page has no age");
        scan_ages(since + kAgeLimit);
      } else if (action == "stopSharing" || action == "promotePd") {
        int slot = 0;
        lhs >> slot;
        if (action == "stopSharing") ctrl.StopSharing(slot);
        else ctrl.PromotePdRestoredSlot(slot);
      } else if (action == "rest") {
        // No-op stutter step.
      } else {
        Fail("unknown action: " + action);
      }

      scan_ages(double(step_i));  // a new cold page gets its age, and no page expires
      CheckStateMatchesModel(ctrl, slab, num_slots, rhs);
    }
    ++total_traces;
  }

  CONF_CHECK(total_traces >= 100, "too few traces replayed");
  std::cout << "traces: " << total_traces << " replayed, " << total_steps << " steps, 100% state agreement\n ";
  for (const auto& [act, cnt] : action_counts) std::cout << " " << act << "=" << cnt;
  std::cout << "\n";
}

// Focused conformance checks exercising exact header guards targeted by code_mutants.py.
void RunTargetedGuardChecks() {
  // 1. fixed_state.h: PLE safe tail off-by-one, fold_rows > pending, two-bank required_pend_bytes, BF16 rounding.
  g_where = "guard:fixed_state";
  {
    // pos0=56, R=16, accepted=15 -> length=72, committed=57, window_start=56, pending=15 -> ple_end=72, 72-64=8 > 7 -> MUST refuse!
    CONF_CHECK(PendingGdnFoldRowsForCheckpoint({72, 57, 56, 15}, 72, 64, kSpecSpanMax, kKvPageTokens) == -1,
               "PLE off-by-one failed to refuse ple_end - token_pos == 8");
    // fold_rows=5 > pending=4 -> MUST refuse!
    CONF_CHECK(PendingGdnFoldRowsForCheckpoint({64, 59, 58, 4}, 64, 64, kSpecSpanMax, kKvPageTokens) == -1,
               "failed to refuse fold_rows > pending");
    // Two-bank SpanPendRow OOB check: 9 rows on an 8-row pend_bytes slab -> MUST return false!
    const size_t pend8 = size_t(kMaxRows) * kGdnHeads * kGdnPendFloats * sizeof(float);
    const FixedStateSlabPlan plan8 = PlanFixedStateSlab(std::vector<int>{0}, pend8);
    std::vector<uint8_t> buf8(plan8.total_bytes, 0);
    CONF_CHECK(!FoldFixedSlabPendingGdn(buf8.data(), buf8.size(), plan8, 9, false),
               "FoldFixedSlabPendingGdn allowed 9-row two-bank read on 8-row slab");
    // BF16 rounding check: 1.0f + 1e-4f rounds differently in FP32 vs BF16!
    const FixedStateSlabPlan plan1 = PlanFixedStateSlab(std::vector<int>{0}, pend8);
    std::vector<uint8_t> buf_bf16(plan1.total_bytes, 0);
    auto* gs = reinterpret_cast<float*>(buf_bf16.data() + plan1.layers[0].gstate);
    auto* gp = reinterpret_cast<float*>(buf_bf16.data() + plan1.layers[0].gpend);
    gs[0] = 1.0f;
    gp[0] = 1.0f;            // k[0] = 1
    gp[kGdnDim] = 1.0005f;   // v[0] = 1.0005
    gp[2 * kGdnDim] = 1.0f;  // decay = 1.0f
    gp[2 * kGdnDim + 1] = 1.0f;
    CONF_CHECK(FoldFixedSlabPendingGdn(buf_bf16.data(), buf_bf16.size(), plan1, 1, /*round_bf16=*/true), "BF16 fold failed");
    CONF_CHECK(gs[0] == RoundBf16RneHost(1.0005f) && gs[0] != 1.0005f, "BF16 rounding was skipped");
  }

  // 2. retained_prefix.h: commit >= 1, replay == length - committed, Truncate >= committed.
  g_where = "guard:retained_prefix";
  {
    RetainedPrefix r;
    CONF_CHECK(!r.Forward(8, 0, 0).empty(), "RetainedPrefix allowed commit == 0");
    CONF_CHECK(r.Forward(4, 0, 4).empty(), "valid prefill failed");
    CONF_CHECK(r.Forward(4, 0, 1).empty(), "valid verify failed");
    CONF_CHECK(r.Truncate(7).empty(), "valid truncate failed");  // length=7, committed=5 -> replay must be 2
    CONF_CHECK(!r.Forward(2, 1, 1).empty(), "RetainedPrefix allowed replay < length - committed");
    RetainedPrefix r2;
    CONF_CHECK(r2.Forward(4, 0, 4).empty(), "valid prefill failed");
    CONF_CHECK(r2.Forward(4, 0, 2).empty(), "valid commit=2 failed");  // window_start=4, committed=6, length=8
    CONF_CHECK(!r2.Truncate(5).empty(), "RetainedPrefix allowed Truncate past committed");
  }

  // 3. spec_span.h: PleSideKeep / GdnSideKeep exact thresholds.
  g_where = "guard:spec_span";
  {
    CONF_CHECK(PleSideKeep(9, 9) == 1 && PleSideKeep(16, 9) == 1, "PleSideKeep off-by-one");
    CONF_CHECK(GdnSideKeep(14, 14) == 1 && GdnSideKeep(16, 14) == 1, "GdnSideKeep off-by-one");
  }

  // 4. prefill_batch_plan.h: exact_mode suppression and <= kMaxRows step-back.
  g_where = "guard:prefill_batch_plan";
  {
    CONF_CHECK(PagedPrefillCut(0, 140, 140, 0, {}, {}, 0, "auto", /*exact=*/true, 64) == 140,
               "PagedPrefillCut cut under exact_mode");
    // prompt_len = 136 -> raw_cut = 128 leaves 8 == kMaxRows -> MUST step back to 64!
    CONF_CHECK(PagedPrefillCut(0, 136, 136, 0, {}, {}, 0, "auto", /*exact=*/false, 64) == 64,
               "PagedPrefillCut left <= kMaxRows (8) trailing rows");
  }

  // 5. kv_page_pool.h: CanAdmitPlan cold_matched, CanShrinkTailSegment spilling_outside,
  //    ForkSequence deferred guard, CanIdleShrinkTailSegment, RestoreColdPageAfter pin_parent.
  g_where = "guard:kv_page_pool";
  {
    // CanAdmitPlan must subtract plan.cold_matched_pages from cold_cached_pages.
    KvPagePoolConfig cfg{};
    cfg.pages_per_segment = 2;
    cfg.min_segments = cfg.initial_segments = cfg.max_segments = 1;
    cfg.total_pages = 2;
    cfg.page_bytes = 64;
    cfg.max_active_sequences = 2;
    KvPagePool pool(cfg);
    const PoolClock clk{1.0, 1, 40.0};
    CONF_CHECK(pool.OpenSequence(1, kLocalTenant, MakePrefixTokens(0, 64), {}, clk, 1, nullptr, 0, true), "open 1");
    pool.ReleaseSequence(1, true);  // 1 cold (blk0), 1 free
    // Occupy the 1 free page with another active seq -> now 1 active, 1 cold (blk0), 0 free.
    CONF_CHECK(pool.OpenSequence(2, kLocalTenant, MakePrefixTokens(2, 64), {}, clk, 2, nullptr, 0, false), "open 2");
    // Plan matching cold blk0 (cold_matched=1) + needing 1 new page (128 tok) -> free(0) + (cold(1) - matched(1)) = 0 < 1!
    const PrefixPlan p = pool.PlanPrefix(kLocalTenant, MakePrefixTokens(0, 128), {}, 64);
    CONF_CHECK(p.cold_matched_pages == 1 && p.new_pages_needed == 1, "unexpected plan");
    CONF_CHECK(!pool.CanAdmitPlan(p), "CanAdmitPlan over-counted cold_matched_pages as evictable");

    // ForkSequence must refuse uncanonicalized full blocks (deferred-block guard).
    CONF_CHECK(!pool.ForkSequence(2, 3, 3), "ForkSequence allowed uncanonicalized full block");
  }
  {
    // CanShrinkTailSegment must include spilling_outside_tail.
    KvPagePoolConfig cfg{};
    cfg.pages_per_segment = 2;
    cfg.min_segments = cfg.initial_segments = 1;
    cfg.max_segments = 2;
    cfg.total_pages = 2;
    cfg.page_bytes = 64;
    cfg.max_active_sequences = 2;
    KvPagePool pool(cfg);
    CONF_CHECK(pool.ExpandSegment().has_value(), "expand");
    const PoolClock clk{1.0, 1, 40.0};
    // Put 1 cold page in seg 0 (pid 0) and spill it -> spilling_outside_tail = 1.
    CONF_CHECK(pool.OpenSequence(1, kLocalTenant, MakePrefixTokens(0, 64), {}, clk, 1, nullptr, 0, true), "open s1");
    pool.ReleaseSequence(1, true);
    CONF_CHECK(pool.EvictOneColdLeaf(clk, /*allow_spill=*/true).evicted, "spill pid 0");
    // Open 2 active pages (pid 1 in seg 0, pid 2 in seg 1) -> active(2) + spilling_outside(1) = 3 > remaining(2)!
    CONF_CHECK(pool.OpenSequence(2, kLocalTenant, MakePrefixTokens(2, 64), {}, clk, 2, nullptr, 0, true), "open s2");
    CONF_CHECK(pool.OpenSequence(3, kLocalTenant, MakePrefixTokens(3, 64), {}, clk, 3, nullptr, 0, true), "open s3");
    CONF_CHECK(!pool.CanShrinkTailSegment(), "CanShrinkTailSegment ignored spilling_outside_tail");
    // Leave one cold page, in the tail segment, and a write in each other page: the pool is under the idle cap, but the cold
    // page has no room.
    pool.ReleaseSequence(2, true);
    CONF_CHECK(pool.EvictOneColdLeaf(clk, /*allow_spill=*/true).page_id == 1, "spill pid 1");
    pool.ReleaseSequence(3, true);
    CONF_CHECK(pool.Counts().cold_cached_pages == 1 && pool.WithinIdleShrinkCap(), "expected one cold tail page");
    CONF_CHECK(!pool.CanIdleShrinkTailSegment() && !pool.BeginShrinkTailSegment(clk, false, ShrinkReason::Idle).started,
               "an idle shrink started without room for a usable cold page");
    // After one write, the page has room. It moves and stays in the cache.
    CONF_CHECK(pool.CompleteSpill(1, true), "write of pid 1");
    const auto moved = pool.BeginShrinkTailSegment(clk, false, ShrinkReason::Idle);
    CONF_CHECK(moved.started && moved.ready_to_finalize && moved.cold_pages_evicted == 0 && moved.relocations.size() == 1 &&
                   moved.relocations[0].src_page_id == 2 && moved.relocations[0].dst_page_id == 1,
               "an idle shrink did not move the cold page of the tail");
    CONF_CHECK(pool.PlanPrefix(kLocalTenant, MakePrefixTokens(3, 64), {}, 64).matched_page_ids == std::vector<int32_t>{1},
               "a moved cold page has no node");
    pool.CheckInvariants();
  }
  {
    // RestoreColdPageAfter must pin parent so evicting a leaf cannot drop parent under child!
    KvPagePoolConfig cfg{};
    cfg.pages_per_segment = 2;
    cfg.min_segments = cfg.initial_segments = cfg.max_segments = 1;
    cfg.total_pages = 2;
    cfg.page_bytes = 64;
    cfg.max_active_sequences = 1;
    KvPagePool pool(cfg);
    const PoolClock clk{1.0, 1, 40.0};
    const auto toks = MakePrefixTokens(0, 128);
    // Branch 2 is a proven cold page, because two requests used it.
    for (const uint64_t seq : {2, 3}) {
      CONF_CHECK(pool.OpenSequence(seq, kLocalTenant, MakePrefixTokens(2, 64), {}, clk, seq, nullptr, 0, true), "open br2");
      pool.ReleaseSequence(seq, true);
    }
    // Insert block 0 as an unproven cold page, then restore block 1 after block 0 while pool has only 2 pages (0 free).
    CONF_CHECK(pool.OpenSequence(1, kLocalTenant, MakePrefixTokens(0, 64), {}, clk, 1, nullptr, 0, true), "open blk0");
    pool.ReleaseSequence(1, true);
    const auto plan0 = pool.PlanPrefix(kLocalTenant, toks, {}, 64);
    CONF_CHECK(plan0.matched_nodes.size() == 1, "blk0 matched");
    const uint32_t parent_nid = plan0.matched_nodes[0];
    CONF_CHECK(pool.probation_leaves_.size() == 1 && pool.protected_leaves_.size() == 1 && pool.AllocatableFreePages() == 0,
               "blk0 is not the only unproven cold leaf of a full pool");
    // An allocation takes the unproven blk0 first, although it has the newest use. RestoreColdPageAfter(parent_nid, ...)
    // MUST pin parent_nid, so that the new page takes the place of br2 and not of parent_nid itself!
    const auto blk1 = std::span<const int32_t>(toks).subspan(64, 64);
    PageKey child_key{};
    child_key.tenant = kLocalTenant;
    child_key.prefix_block_hash =
        ComputePrefixBlockHash(kLocalTenant, pool.nodes_[parent_nid].key.prefix_block_hash, blk1, {});
    uint32_t parent_inout = parent_nid;
    int32_t restored_pid = kInvalidPageId;
    const bool restored_ok = pool.RestoreColdPageAfter(
        parent_inout, child_key, blk1, clk, [](int32_t) {}, &restored_pid);
    CONF_CHECK(restored_ok && restored_pid != kInvalidPageId, "RestoreColdPageAfter failed");
    CONF_CHECK(pool.nodes_[parent_nid].alive, "RestoreColdPageAfter evicted its own parent");
    pool.CheckInvariants();
  }

  // 6. qwen4_kv_pool.h: Grow must NOT canonicalize before CopyFromOverflow, must pick newest LIFO victim,
  //    and ForkSlot must make open partial tail private.
  g_where = "guard:qwen4_kv_pool";
  {
    // Verify CopyFromOverflow happens BEFORE CanonicalizeCompletedBlocks (Grow canonicalize_completed=false):
    // Track whether a page is already canonicalized when CopyFromOverflow runs!
    struct OrderCheckSlab final : public QsaKvSlabBackend {
      KvPagePool* pool_ptr = nullptr;
      bool saw_canon_before_overflow = false;
      bool overflow_called = false;
      void ConfigureDynamic(uint32_t, uint32_t, uint32_t, int) override {}
      bool TryAllocateKvSegment(uint32_t) override { return true; }
      void FreeKvSegment(uint32_t) override {}
      void BindSlotPages(int, std::span<const int32_t>, bool) override {}
      void CopyPageRows(int32_t, int, int32_t, int, int) override {}
      void CopyFromOverflow(int32_t dst_pid, int, int) override {
        overflow_called = true;
        // At CopyFromOverflow time, the newly completed block (page 0) must NOT yet be canonicalized!
        if (pool_ptr && pool_ptr->pages_[0].tree_node != kInvalidTreeNode) {
          saw_canon_before_overflow = true;
        }
        (void)dst_pid;
      }
      void ExtractKvPage(int32_t, uint8_t*) override {}
      void RestoreKvPage(int32_t, const uint8_t*) override {}
      bool SaveRecurrentCheckpoint(int, uint8_t*) override { return true; }
      void RestoreRecurrentCheckpoint(int, const uint8_t*) override {}
      void Synchronize() override {}
    };
    OrderCheckSlab oslab;
    QsaKvPoolOptions opts;
    opts.max_slots = 1;
    opts.pages_per_segment = 4;
    opts.min_segments = opts.max_segments = 1;
    opts.page_payload_bytes = opts.page_budget_bytes = 64;
    QsaUnifiedKvController ctrl(oslab, opts);
    oslab.pool_ptr = &ctrl.Pool();
    CONF_CHECK(ctrl.OpenRequest(1, 0, 1, kLocalTenant, MakePrefixTokens(0, 62), {}, "auto").ok, "open 62");
    const auto cr = ctrl.CommitDecodeTokens(0, MakeTokenSlice(0, 62, 4), true);  // crosses 64 -> 66 (2 overflow rows)
    CONF_CHECK(cr.outcome == QsaCommitOutcome::Ok, "cross-page commit failed");
    CONF_CHECK(oslab.overflow_called, "CopyFromOverflow was not called");
    CONF_CHECK(!oslab.saw_canon_before_overflow, "Grow canonicalized before CopyFromOverflow");
  }
  {
    // LIFO victim order with 3 active slots: slot 0 (oldest), slot 1 (middle), slot 2 (newest).
    FoldingQsaKvSlab slab(3);
    QsaKvPoolOptions opts;
    opts.max_slots = 3;
    opts.pages_per_segment = 3;
    opts.min_segments = opts.max_segments = 1;
    opts.page_payload_bytes = opts.page_budget_bytes = 64;
    QsaUnifiedKvController ctrl(slab, opts);
    CONF_CHECK(ctrl.OpenRequest(1, 0, 1, kLocalTenant, MakePrefixTokens(0, 64), {}, "auto").ok, "open s0");
    CONF_CHECK(ctrl.OpenRequest(2, 1, 1, kLocalTenant, MakePrefixTokens(2, 64), {}, "auto").ok, "open s1");
    CONF_CHECK(ctrl.OpenRequest(3, 2, 1, kLocalTenant, MakeTokenSlice(1, 64, 64), {}, "auto").ok, "open s2");
    const auto cr = ctrl.CommitDecodeTokens(0, MakeTokenSlice(0, 64, 1), true);
    CONF_CHECK(cr.outcome == QsaCommitOutcome::Ok && cr.paused_slots.size() == 1 && cr.paused_slots[0].slot == 2,
               "Grow did not pause newest active slot (slot 2) in strict LIFO order");
  }
  {
    // ForkSlot must make open partial tail private (ref == 1).
    FoldingQsaKvSlab slab(2);
    QsaKvPoolOptions opts;
    opts.max_slots = 2;
    opts.pages_per_segment = 4;
    opts.min_segments = opts.max_segments = 1;
    opts.page_payload_bytes = opts.page_budget_bytes = 64;
    QsaUnifiedKvController ctrl(slab, opts);
    CONF_CHECK(ctrl.OpenRequest(1, 0, 1, kLocalTenant, MakePrefixTokens(0, 70), {}, "auto").ok, "open 70");
    ctrl.CanonicalizeCompleted(0, 70);
    slab.Rec(0).hist_len = 70;
    CONF_CHECK(slab.Rec(0).retained.Forward(70, 0, 70).empty(), "ret fwd 70");
    CONF_CHECK(ctrl.ForkSlot(2, 0, 1, 1), "ForkSlot failed");
    const auto p0 = ctrl.SlotPages(0);
    const auto p1 = ctrl.SlotPages(1);
    CONF_CHECK(p0.size() == 2 && p1.size() == 2 && p0[0] == p1[0] && p0[1] != p1[1],
               "ForkSlot failed to CoW partial tail page");
  }

  // 7. sampling.h: LimitDrafts strips think_end_id and the drafts after it when the router changes there.
  g_where = "guard:sampling";
  {
    sampling::Phases opt;
    opt.in_thinking = true;
    opt.think_end_id = 99;
    opt.think_moe_top_k = 4;  // != native 8
    std::vector<int> drafts{10, 99, 11, 12};
    std::vector<int> buckets{0, 0, 0, 0};
    opt.LimitDrafts(drafts, sampling::Phase::Thinking, /*native=*/8, buckets);
    CONF_CHECK(drafts.size() == 1 && drafts[0] == 10, "LimitDrafts failed to strip think_end_id and following drafts");
    opt.think_moe_top_k = 8;
    opt.think_moe_alpha_norm = true;  // the router ignores the normalization at the native width
    drafts = {10, 99, 11, 12};
    opt.LimitDrafts(drafts, sampling::Phase::Thinking, /*native=*/8, buckets);
    CONF_CHECK(drafts.size() == 4, "LimitDrafts dropped drafts at the native width");
  }

  // 8. Scout 3 adversarial guards: ckpt overwrite cid reuse, BindIfChanged after dedup,
  //    ReleaseSequence reverse order, OpenSequence pin-before-alloc, RelocateActivePage node.page_id,
  //    PopLowestFreePage retiring-segment skip.
  g_where = "guard:adversarial";
  {
    // M3: SaveRecurrentCheckpointAt reusing existing cid (no orphaned ckpt_store_ leak).
    FoldingQsaKvSlab slab(2);
    QsaKvPoolOptions opts;
    opts.max_slots = 2;
    opts.pages_per_segment = 4;
    opts.min_segments = opts.max_segments = 1;
    opts.page_payload_bytes = opts.page_budget_bytes = 64;
    opts.recurrent_checkpoint_bytes = sizeof(CkptBlob);
    opts.cache_budget_bytes = 4 * sizeof(CkptBlob);
    QsaUnifiedKvController ctrl(slab, opts);
    CONF_CHECK(ctrl.OpenRequest(1, 0, 1, kLocalTenant, MakePrefixTokens(0, 64), {}, "auto").ok, "m3 open0");
    slab.Rec(0).branch = 0;
    slab.Rec(0).hist_len = slab.Rec(0).gstate_len = 64;
    CONF_CHECK(slab.Rec(0).retained.Forward(64, 0, 64).empty(), "m3 fwd0");
    for (size_t p = 0; p < 64; ++p) {
      slab.Rec(0).ple_ring[p & 15] = PackEntry(p, PosTokenTag(0, p));
      slab.Rec(0).ghist[p & 15] = PackEntry(p, PosTokenTag(0, p));
    }
    ctrl.CanonicalizeCompleted(0, 64);
    ctrl.SaveRecurrentCheckpointAt(0, 64);
    CONF_CHECK(ctrl.ckpt_store_.size() == 1, "m3 save0");
    ctrl.ReleaseSlot(0, 64, true);
    // Open with max_safe_match=63 -> recomputes block 0, dedups onto existing node, overwrites ckpt!
    CONF_CHECK(ctrl.OpenRequest(2, 1, 1, kLocalTenant, MakePrefixTokens(0, 64), {}, "auto", 63).ok, "m3 open1");
    slab.Rec(1).branch = 0;
    slab.Rec(1).hist_len = slab.Rec(1).gstate_len = 64;
    CONF_CHECK(slab.Rec(1).retained.Forward(64, 0, 64).empty(), "m3 fwd1");
    for (size_t p = 0; p < 64; ++p) {
      slab.Rec(1).ple_ring[p & 15] = PackEntry(p, PosTokenTag(0, p));
      slab.Rec(1).ghist[p & 15] = PackEntry(p, PosTokenTag(0, p));
    }
    ctrl.CanonicalizeCompleted(1, 64);
    ctrl.SaveRecurrentCheckpointAt(1, 64);
    CONF_CHECK(ctrl.ckpt_store_.size() == 1 && ctrl.ckpt_lru_.size() == 1,
               "SaveRecurrentCheckpointAt leaked orphaned checkpoint id on overwrite");

    // M4: Grow must call BindIfChanged AFTER CanonicalizeCompletedBlocks on dedup!
    ctrl.ReleaseSlot(1, 64, true);  // block 0 cold at pid0
    const int32_t cold_pid0 = ctrl.Pool().PlanPrefix(kLocalTenant, MakePrefixTokens(0, 64), {}, 64).matched_page_ids[0];
    CONF_CHECK(ctrl.OpenRequest(3, 0, 1, kLocalTenant, MakePrefixTokens(0, 62), {}, "auto").ok, "m4 open");
    const auto cr = ctrl.CommitDecodeTokens(0, MakeTokenSlice(0, 62, 2), true);  // completes block 0 -> dedups to cold_pid0!
    CONF_CHECK(cr.outcome == QsaCommitOutcome::Ok, "m4 commit");
    CONF_CHECK(ctrl.SlotPages(0)[0] == cold_pid0, "m4 expected dedup to cold_pid0");
    CONF_CHECK(slab.BoundPages(0) == ctrl.SlotPages(0),
               "Grow called BindIfChanged before CanonicalizeCompletedBlocks dedup");
    ctrl.ReleaseSlot(0, 64, false);

    // M5: ReleaseSequence must iterate in reverse so keep_in_cache=false frees ALL blocks!
    CONF_CHECK(ctrl.OpenRequest(4, 0, 1, kLocalTenant, MakePrefixTokens(2, 128), {}, "auto").ok, "m5 open");
    ctrl.CanonicalizeCompleted(0, 128);
    ctrl.ReleaseSlot(0, 128, /*keep_in_cache=*/false);
    CONF_CHECK(ctrl.Pool().Counts().cold_cached_pages == 0,
               "ReleaseSequence(keep=false) left parent block ColdCached instead of freeing in reverse");
  }
  {
    // M6: OpenSequence must pin matched prefix BEFORE AllocateUrgentPages (matched leaf at front of probation)!
    KvPagePoolConfig cfg{};
    cfg.pages_per_segment = 2;
    cfg.min_segments = cfg.initial_segments = cfg.max_segments = 1;
    cfg.total_pages = 2;
    cfg.page_bytes = 64;
    cfg.max_active_sequences = 1;
    KvPagePool pool(cfg);
    const PoolClock clk{1.0, 1, 40.0};
    CONF_CHECK(pool.OpenSequence(1, kLocalTenant, MakePrefixTokens(0, 64), {}, clk, 1, nullptr, 0, true), "m6 a");
    pool.ReleaseSequence(1, true);  // A at front of probation_leaves_
    CONF_CHECK(pool.OpenSequence(2, kLocalTenant, MakePrefixTokens(2, 64), {}, clk, 2, nullptr, 0, true), "m6 b");
    pool.ReleaseSequence(2, true);  // B behind A; free_pages == 0
    CONF_CHECK(pool.OpenSequence(3, kLocalTenant, MakePrefixTokens(0, 128), {}, clk, 3, nullptr, 64, false),
               "m6 OpenSequence evicted its own matched prefix before pinning it");
    pool.CheckInvariants();
  }
  {
    // M7b + PopLowestFreePage retiring-seg guard: RelocateActivePage updates nodes_[dst].page_id,
    // and PopLowestFreePage skips retiring segment!
    KvPagePoolConfig cfg{};
    cfg.pages_per_segment = 2;
    cfg.min_segments = cfg.initial_segments = 1;
    cfg.max_segments = 2;
    cfg.total_pages = 2;
    cfg.page_bytes = 64;
    cfg.max_active_sequences = 2;
    KvPagePool pool(cfg);
    CONF_CHECK(pool.ExpandSegment().has_value(), "m7 expand");
    const PoolClock clk{1.0, 1, 40.0};
    // Fill seg 0 (pids 0,1) with seq 1, seg 1 (pids 2,3) with seq 2 (64-tok canonicalized on pid 2, 64-tok cold on pid 3).
    CONF_CHECK(pool.OpenSequence(1, kLocalTenant, MakePrefixTokens(2, 128), {}, clk, 1, nullptr, 0, true), "m7 s1");
    CONF_CHECK(pool.OpenSequence(2, kLocalTenant, MakePrefixTokens(0, 128), {}, clk, 2, nullptr, 0, true), "m7 s2");
    pool.ReleaseSequence(1, false);  // seg 0 free (pids 0,1)
    pool.ReleaseSequence(2, true);   // pids 2,3 cold in seg 1
    // Re-open seq 3 matching block 0 (pid 2 active in seg 1), leaving pid 3 cold in seg 1 and pids 0,1 free in seg 0.
    CONF_CHECK(pool.OpenSequence(3, kLocalTenant, MakePrefixTokens(0, 64), {}, clk, 3, nullptr, 64, true), "m7 s3");
    const auto sr = pool.BeginShrinkTailSegment(clk, /*allow_spill_cold=*/true, ShrinkReason::Manual);
    CONF_CHECK(sr.started && sr.relocations.size() == 1 && pool.HasRetiringSegment(), "m7 shrink start");
    pool.CheckInvariants();
    // Verify PopLowestFreePage skips retiring seg 1 even while seg 1 has a free page (pid 2)!
    CONF_CHECK(pool.OpenSequence(4, kLocalTenant, MakePrefixTokens(2, 64), {}, clk, 4, nullptr, 0, false), "m7 s4");
    const auto s4_view = pool.GetPageTableView(4);
    CONF_CHECK(s4_view.num_pages == 1 && s4_view.page_ids[0] < 2,
               "PopLowestFreePage allocated from retiring tail segment");
    pool.CheckInvariants();
    // Release seq 3 to cold and verify re-matching finds relocated pid < 2!
    pool.ReleaseSequence(3, true);
    const auto plan_after = pool.PlanPrefix(kLocalTenant, MakePrefixTokens(0, 64), {}, 64);
    CONF_CHECK(plan_after.matched_page_ids.size() == 1 && plan_after.matched_page_ids[0] < 2,
               "RelocateActivePage failed to update TreeNode::page_id");
    pool.CheckInvariants();
  }

  // 9. qsa_kv_slab.h: the slab keeps no page table and no address of memory that it gave back.
  g_where = "guard:real_slab";
  {
    int layer = 0;
    while (QsaUnifiedKvSlab::TrunkQsaIndex(layer) != 0) ++layer;
    QsaUnifiedKvSlab slab(kQsaKvLayoutFp16, /*pool_bf16=*/true, /*max_context=*/256, {});
    const int32_t page = 1;
    const auto configure = [&] { slab.ConfigureDynamic(/*pages_per_seg=*/2, 1, 2, /*max_slots=*/1); };
    configure();
    slab.BindSlotPages(0, {&page, 1}, true);
    CONF_CHECK(slab.FlatPrefix(0, layer, 64).first != nullptr, "FlatPrefix refused a bound page");
    configure();
    CONF_CHECK(slab.FlatPrefix(0, layer, 64).first == nullptr, "a new configuration kept an old page table");
    slab.BindSlotPages(0, {&page, 1}, true);
    host_hip::refuse_bytes = 2 * slab.PagePayloadBytes();  // the first segment
    bool failed = false;
    try { configure(); } catch (const std::runtime_error&) { failed = true; }
    host_hip::refuse_bytes = 0;
    CONF_CHECK(failed && slab.FlatPrefix(0, layer, 64).first == nullptr, "FlatPrefix gave an address of freed memory");
    bool refused = false;
    try { slab.BindSlotPages(0, {&page, 1}, true); } catch (const std::out_of_range&) { refused = true; }
    CONF_CHECK(refused, "BindSlotPages wrote through a freed page table");
    configure();
    slab.BindSlotPages(0, {&page, 1}, true);
    CONF_CHECK(slab.FlatPrefix(0, layer, 64).first != nullptr, "the slab did not work after a failed configuration");
  }

  // 10. kv_page_pool_segments.h: a checkpoint protects the blocks before it only while the host has its payload.
  g_where = "guard:stranded_pages";
  {
    KvPagePoolConfig cfg{};
    cfg.pages_per_segment = 4;
    cfg.min_segments = cfg.initial_segments = cfg.max_segments = 1;
    cfg.total_pages = 4;
    cfg.page_bytes = 64;
    cfg.max_active_sequences = 1;
    KvPagePool pool(cfg);
    const PoolClock clk{1.0, 1, 40.0};
    CONF_CHECK(pool.OpenSequence(1, kLocalTenant, MakePrefixTokens(0, 192), {}, clk, 1, nullptr, 0, true), "open 192");
    const auto key = pool.SequenceBlockKey(1, 1);
    CONF_CHECK(key && pool.AttachGdpCheckpointByKey(*key, 128, 7), "checkpoint at 128");
    pool.ReleaseSequence(1, true);
    const auto expired = [&] {
      std::string out;
      for (const auto& page : pool.pages_) out += page.expired ? '1' : '0';
      return out;
    };
    CONF_CHECK(pool.ExpireStrandedPages(1.0, {}, [](uint64_t id) { return id == 7; }) == 1 && expired() == "0010",
               "the scan did not take exactly the page after the last stored checkpoint");
    CONF_CHECK(pool.ExpireStrandedPages(1.5, {}, [](uint64_t) { return false; }) == 0, "two scans in one second");
    CONF_CHECK(pool.ExpireStrandedPages(2.0, {}, [](uint64_t) { return false; }) == 2 && expired() == "1110",
               "a checkpoint without its payload protects a page");
    pool.CheckInvariants();
  }
  {
    // The store holds four checkpoints. After five prompts, the scan of the controller takes the page of the one that left.
    FoldingQsaKvSlab slab(1);
    QsaKvPoolOptions opts;
    opts.max_slots = 1;
    opts.pages_per_segment = 8;
    opts.min_segments = 1;
    opts.max_segments = 2;
    opts.page_payload_bytes = opts.page_budget_bytes = 64;
    opts.recurrent_checkpoint_bytes = sizeof(CkptBlob);
    opts.cache_budget_bytes = 4 * sizeof(CkptBlob);
    opts.idle_shrink_seconds = 1e9;
    QsaUnifiedKvController ctrl(slab, opts);
    nemochonk::HostPressureSample healthy{};
    healthy.host_available_bytes = uint64_t(128) << 30;
    ctrl.SetHostPressureOverrideForTest(healthy);
    ctrl.Pool().last_stranded_scan_s_ = std::numeric_limits<double>::infinity();
    uint64_t request = 0;
    for (const int branch : {0, 2, 3, 4, 5}) {
      CONF_CHECK(ctrl.OpenRequest(++request, 0, 1, kLocalTenant, MakePrefixTokens(branch, 64), {}, "auto").ok, "open 64");
      auto& r = slab.Rec(0);
      r.Reset();
      r.branch = branch;
      r.hist_len = r.gstate_len = 64;
      CONF_CHECK(r.retained.Forward(64, 0, 64).empty(), "fwd 64");
      for (size_t p = 0; p < 64; ++p) r.ple_ring[p & 15] = r.ghist[p & 15] = PackEntry(p, PosTokenTag(branch, p));
      ctrl.CanonicalizeCompleted(0, 64);
      ctrl.SaveRecurrentCheckpointAt(0, 64);
      ctrl.ReleaseSlot(0, 64, true);
    }
    CONF_CHECK(ctrl.ckpt_store_.size() == 4 && ctrl.Pool().ExpiredColdPages() == 0, "expected four of five checkpoints");
    ctrl.Pool().last_stranded_scan_s_ = -std::numeric_limits<double>::infinity();
    ctrl.MaybeContractSegments();
    CONF_CHECK(ctrl.Pool().ExpiredColdPages() == 1, "the controller did not strand exactly the page without a stored checkpoint");
    ctrl.Pool().CheckInvariants();
  }

  std::cout << "guards: all 10 header guard groups passed\n";
}

}  // namespace

int main(int argc, char** argv) {
  (void)argc;
  (void)argv;
  ReplayTracesFromStdin();
  RunTargetedGuardChecks();
  return 0;
}
