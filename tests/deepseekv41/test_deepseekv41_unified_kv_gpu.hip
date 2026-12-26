// gfx1151 paged-vs-flat bit parity for the DeepSeek-V4.1 unified paged KV pool.
// The paged slot keeps its compressed and indexer rows in scattered pool pages across several segments
// (pages_per_segment = 2) that hold stale rows from an earlier sequence, and grows through the per-slot
// overflow page exactly as Dsv41PagedKvManager::CommitDecodeTokens does. Every logit must match the flat
// fixed-slot layout bit for bit:
//   1. Chunked prefill (fast prefill above 140 tokens) and 80 decode steps across page boundaries.
//   2. Cross-slot batched decode with one flat and one paged slot.
//   3. DSpark verify, rollback across a page boundary, and continued decode.
//   4. Dsv41PagedKvManager with Dsv41GpuPagedStorage: a turn, then a grid turn checkpoint hit on another slot
//      and an off-grid hit (partial tail page) on a dirty slot. The restored continuation matches flat.
//   5. The real serve session (LoadEngineBackend, DeepseekV41GpuSession) with the pool on and off runs the same
//      multi-turn script: prefix hits, cross-slot batched decode and DSpark verify, close mid-decode and reopen,
//      cache bypass. Every sampled logits row, token and cached_tokens count must match the flat session.
// Runs for the native FP4/FP8 tier and the BF16 tier, in default and CRUCIBLE_EXACT=1 numerics.
#ifndef MODULAR_BUILD
#define MODULAR_BUILD 1
#endif
#ifndef MODULAR_SKIP_SHARED_GLOBALS
#define MODULAR_SKIP_SHARED_GLOBALS 1
#endif

#include "../../engine/ffi/deepseekv41_backend.h"
#include "../../engine/ffi/deepseekv41_gpu_paged_storage.h"
#include "../../engine/layers/numerics.h"
#include "../../engine/model/deepseekv41/dspark.h"
#include "../../engine/model/deepseekv41/gpu_state.h"
#include "../../engine/model/deepseekv41/gpu_weights.h"
#include "../../engine/model/deepseekv41/kv_pool_layout.h"
#include "synthetic_ckpt.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <random>
#include <span>
#include <string>
#include <unistd.h>
#include <vector>

namespace crucible::deepseekv41 {
class DeepseekV41GpuModel;
struct Dsv41VisionGpuWorkspace;
DeepseekV41GpuModel* CreateDsv41GpuModelTu(const Dsv41DeviceWeights* weights, int max_batch_rows, int max_seq_len,
                                           bool simulate_act_quant);
void DestroyDsv41GpuModelTu(DeepseekV41GpuModel* model) noexcept;
std::vector<float> RunDsv41ForwardTu(DeepseekV41GpuModel& model, const std::vector<int>& input_ids,
                                     Dsv41DeviceState& st, bool full_logits, bool exact_mode, hipStream_t stream,
                                     const std::vector<uint8_t>* image_mask = nullptr,
                                     bool capture_dspark_taps = false, Dsv41VerifyRollback* rb = nullptr,
                                     bool compute_logits = true,
                                     crucible::HeadScreenHint hint = crucible::HeadScreenHint::kExact,
                                     int prompt_tokens = 0, Dsv41MoeRoute moe_route = {},
                                     Dsv41VisionGpuWorkspace* vision_ws = nullptr,
                                     const std::vector<int>* override_rows = nullptr,
                                     const std::vector<float>* override_embeds = nullptr);
void RunDsv41RestoreVerifyStepTu(const DeepseekV41GpuModel& model, Dsv41DeviceState& st, const Dsv41VerifyRollback& rb,
                                 int keep_steps, hipStream_t stream);
void RunDsv41UpdateDsparkKvTu(DeepseekV41GpuModel& model, Dsv41DeviceState& st, int n_rows, bool exact_mode,
                              hipStream_t stream);
std::vector<std::vector<float>> RunDsv41BatchedForwardTu(DeepseekV41GpuModel& model,
                                                         const std::vector<Dsv41GpuBatchSlot>& slots, bool full_logits,
                                                         bool exact_mode, hipStream_t stream,
                                                         crucible::HeadScreenHint hint = crucible::HeadScreenHint::kExact);
const void* Dsv41KernelTableAnchor() noexcept;
}  // namespace crucible::deepseekv41

namespace fs = std::filesystem;
using namespace crucible::deepseekv41;

static int g_failures = 0;
static uint64_t g_logits_checked = 0;

#define CHECK(cond)                                                        \
  do {                                                                     \
    if (!(cond)) {                                                         \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      ++g_failures;                                                        \
    }                                                                      \
  } while (0)

struct GpuModelGuard {
  DeepseekV41GpuModel* p = nullptr;
  ~GpuModelGuard() { DestroyDsv41GpuModelTu(p); }
};

static constexpr int kCtx = 512;
static constexpr uint32_t kPps = 2;

static std::vector<int> MakePrompt(int len, int vocab, uint32_t seed) {
  std::mt19937 rng(seed);
  std::vector<int> out(static_cast<size_t>(len));
  for (int i = 0; i < len; ++i) out[static_cast<size_t>(i)] = static_cast<int>(rng() % uint32_t(vocab - 4)) + 3;
  return out;
}

static int Argmax(const std::vector<float>& v, size_t off, int n) {
  int best = 0;
  for (int i = 1; i < n; ++i) {
    if (v[off + size_t(i)] > v[off + size_t(best)]) best = i;
  }
  return best;
}

static void CheckBits(const std::vector<float>& got, const std::vector<float>& ref, const char* tag) {
  CHECK(got.size() == ref.size());
  if (got.size() != ref.size() || got.empty()) return;
  size_t mismatches = 0;
  for (size_t i = 0; i < got.size(); ++i) {
    if (std::memcmp(&got[i], &ref[i], sizeof(float)) != 0) ++mismatches;
  }
  g_logits_checked += got.size();
  if (mismatches) {
    std::fprintf(stderr, "FAIL %s: %zu of %zu logits differ\n", tag, mismatches, got.size());
    ++g_failures;
  }
}

// Emulates the pool manager for one paged slot: prompt pages bound at open, decode rows past the last bound
// page land in the overflow page and move into a fresh page after the step.
struct PagedSlot {
  Dsv41UnifiedKvSlab& slab;
  Dsv41DeviceState& st;
  int slot = 0;
  std::vector<int32_t> free_pids;  // pool page IDs in allocation order (deliberately scattered)
  std::vector<int32_t> bound;      // GPU page IDs
  hipStream_t stream = nullptr;

  int32_t Overflow() const { return Dsv41OverflowGpuPageId(slot); }

  void Open(int prompt_tokens) {
    bound.clear();
    const int pages = (prompt_tokens + 63) / 64;
    for (int i = 0; i < pages; ++i) bound.push_back(EncodeDsv41GpuPageId(free_pids[size_t(i)], kPps));
    st.BindPageTable(bound, Overflow(), stream);
  }

  void Commit() {
    const int n = st.pos;
    while (n > int(bound.size()) * 64) {
      const int tokens = std::min(64, n - int(bound.size()) * 64);
      const int32_t pid = EncodeDsv41GpuPageId(free_pids[bound.size()], kPps);
      slab.CopyTokens(pid, 0, Overflow(), 0, tokens, stream);
      bound.push_back(pid);
      st.BindPageTable(bound, Overflow(), stream);
    }
  }
};

static void Prefill(DeepseekV41GpuModel& m, const std::vector<int>& prompt, Dsv41DeviceState& st, bool exact,
                    hipStream_t stream, std::vector<float>& logits) {
  const int total = int(prompt.size());
  const int split = std::min(total, 100);
  std::vector<int> a(prompt.begin(), prompt.begin() + split);
  logits = RunDsv41ForwardTu(m, a, st, false, exact, stream, nullptr, false, nullptr, split == total,
                             crucible::HeadScreenHint::kExact, total);
  if (split < total) {
    std::vector<int> b(prompt.begin() + split, prompt.end());
    logits = RunDsv41ForwardTu(m, b, st, false, exact, stream, nullptr, false, nullptr, true,
                               crucible::HeadScreenHint::kExact, total);
  }
}

static std::vector<int32_t> Scatter(int base_seg, int count) {
  // pages_per_segment = 2: interleave the pages of three segments in reverse order.
  std::vector<int32_t> out;
  for (int i = 0; i < count; ++i) out.push_back(int32_t((base_seg + 2 - (i % 3)) * int(kPps) + ((i / 3) % 2)));
  return out;
}

static void TestSingleSlotPrefillDecode(DeepseekV41GpuModel& m, const Dsv41DeviceWeights& w, Dsv41UnifiedKvSlab& slab,
                                        bool native, bool exact, hipStream_t stream) {
  const auto& cfg = w.cfg;
  const int V = cfg.geom.vocab_size;
  Dsv41DeviceState flat, paged;
  flat.Init(cfg, kCtx, true, w.engram_token_map, native);
  paged.InitPaged(cfg, kCtx, true, slab.device, Dsv41OverflowGpuPageId(0), w.engram_token_map, native);
  PagedSlot ps{slab, paged, 0, Scatter(0, 6), {}, stream};
  // Remapping can change a prefix without changing its length. Shrinking must clear the entire suffix.
  const auto* host_ids = paged.host_page_ids.data();
  std::vector<int32_t> actual(paged.page_table_entries);
  for (const auto& ids : std::vector<std::vector<int32_t>>{{0, 1}, {1, 0}, {1}, {}}) {
    paged.BindPageTable(ids, ps.Overflow(), stream);
    CHECK(host_ids == paged.host_page_ids.data());
    HIP_OK(hipMemcpyWithStream(actual.data(), paged.d_page_ids, actual.size() * sizeof(int32_t),
                               hipMemcpyDeviceToHost, stream));
    for (size_t i = 0; i < actual.size(); ++i) CHECK(actual[i] == (i < ids.size() ? ids[i] : ps.Overflow()));
  }

  // Dirty the pages with an unrelated sequence first, as a reused pool page would be.
  {
    const auto dirty = MakePrompt(190, V, 999u);
    ps.Open(190);
    std::vector<float> lg;
    Prefill(m, dirty, paged, exact, stream, lg);
    paged.Reset(stream);
  }

  const auto prompt = MakePrompt(150, V, 4242u);
  ps.Open(150);
  std::vector<float> lf, lp;
  Prefill(m, prompt, flat, exact, stream, lf);
  Prefill(m, prompt, paged, exact, stream, lp);
  CheckBits(lp, lf, "prefill");
  int tok = Argmax(lf, 0, V);
  for (int step = 0; step < 80; ++step) {
    const auto f = RunDsv41ForwardTu(m, {tok}, flat, false, exact, stream);
    const auto p = RunDsv41ForwardTu(m, {tok}, paged, false, exact, stream);
    ps.Commit();
    CheckBits(p, f, "decode");
    tok = Argmax(f, 0, V);
  }
  CHECK(flat.pos == 230 && paged.pos == 230);
  CHECK(ps.bound.size() == 4u);
}

static void TestBatchedDecode(DeepseekV41GpuModel& m, const Dsv41DeviceWeights& w, Dsv41UnifiedKvSlab& slab,
                              bool native, bool exact, hipStream_t stream) {
  const auto& cfg = w.cfg;
  const int V = cfg.geom.vocab_size;
  Dsv41DeviceState fa, fb, fa2, pb;
  fa.Init(cfg, kCtx, true, w.engram_token_map, native);
  fb.Init(cfg, kCtx, true, w.engram_token_map, native);
  fa2.Init(cfg, kCtx, true, w.engram_token_map, native);
  pb.InitPaged(cfg, kCtx, true, slab.device, Dsv41OverflowGpuPageId(1), w.engram_token_map, native);
  PagedSlot ps{slab, pb, 1, Scatter(3, 6), {}, stream};
  const auto pa = MakePrompt(70, V, 77u), pbp = MakePrompt(122, V, 88u);
  std::vector<float> l1, l2, l3, l4;
  Prefill(m, pa, fa, exact, stream, l1);
  Prefill(m, pa, fa2, exact, stream, l3);
  Prefill(m, pbp, fb, exact, stream, l2);
  ps.Open(122);
  Prefill(m, pbp, pb, exact, stream, l4);
  CheckBits(l4, l2, "batched_prefill");
  int ta = Argmax(l1, 0, V), tb = Argmax(l2, 0, V);
  for (int step = 0; step < 70; ++step) {
    std::vector<Dsv41GpuBatchSlot> ref(2), got(2);
    ref[0].state = &fa;
    ref[1].state = &fb;
    got[0].state = &fa2;
    got[1].state = &pb;
    ref[0].input_ids = got[0].input_ids = {ta};
    ref[1].input_ids = got[1].input_ids = {tb};
    const auto r = RunDsv41BatchedForwardTu(m, ref, false, exact, stream);
    const auto g = RunDsv41BatchedForwardTu(m, got, false, exact, stream);
    ps.Commit();
    CheckBits(g[0], r[0], "batched_flat_peer");
    CheckBits(g[1], r[1], "batched_paged");
    ta = Argmax(r[0], 0, V);
    tb = Argmax(r[1], 0, V);
  }
  CHECK(pb.pos == 192 && ps.bound.size() == 3u);
}

static void TestVerifyRollbackAcrossPage(DeepseekV41GpuModel& m, const Dsv41DeviceWeights& w, Dsv41UnifiedKvSlab& slab,
                                         bool native, bool exact, hipStream_t stream) {
  const auto& cfg = w.cfg;
  if (cfg.geom.dspark_block_size <= 0) return;
  const int V = cfg.geom.vocab_size;
  const int max_verify = cfg.geom.dspark_block_size + 1;
  Dsv41DeviceState flat, paged;
  Dsv41VerifyRollback rf, rp;
  flat.Init(cfg, kCtx, true, w.engram_token_map, native);
  paged.InitPaged(cfg, kCtx, true, slab.device, Dsv41OverflowGpuPageId(2), w.engram_token_map, native);
  rf.Init(cfg, max_verify, native);
  rp.Init(cfg, max_verify, native);
  PagedSlot ps{slab, paged, 2, Scatter(6, 6), {}, stream};
  const auto prompt = MakePrompt(61, V, 1313u);
  ps.Open(61);
  std::vector<float> lf = RunDsv41ForwardTu(m, prompt, flat, false, exact, stream);
  std::vector<float> lp = RunDsv41ForwardTu(m, prompt, paged, false, exact, stream);
  RunDsv41UpdateDsparkKvTu(m, flat, 61, exact, stream);
  RunDsv41UpdateDsparkKvTu(m, paged, 61, exact, stream);
  CheckBits(lp, lf, "verify_prefill");
  int tok = Argmax(lf, 0, V);
  for (int round = 0; round < 4; ++round) {
    const int kd = std::min(5, max_verify - 1);
    std::vector<int> ids{tok};
    for (int i = 0; i < kd; ++i) ids.push_back((tok + 31 * (i + 1) + round) % (V - 4) + 3);
    const auto vf = RunDsv41ForwardTu(m, ids, flat, true, exact, stream, nullptr, true, &rf);
    const auto vp = RunDsv41ForwardTu(m, ids, paged, true, exact, stream, nullptr, true, &rp);
    CheckBits(vp, vf, "verify_rows");
    const int keep = 1 + (round % 3);
    RunDsv41RestoreVerifyStepTu(m, flat, rf, keep, stream);
    RunDsv41RestoreVerifyStepTu(m, paged, rp, keep, stream);
    RunDsv41UpdateDsparkKvTu(m, flat, keep, exact, stream);
    RunDsv41UpdateDsparkKvTu(m, paged, keep, exact, stream);
    ps.Commit();
    CHECK(flat.pos == paged.pos);
    tok = Argmax(vf, size_t(keep - 1) * size_t(V), V);
  }
  for (int step = 0; step < 12; ++step) {
    const auto f = RunDsv41ForwardTu(m, {tok}, flat, false, exact, stream);
    const auto p = RunDsv41ForwardTu(m, {tok}, paged, false, exact, stream);
    ps.Commit();
    CheckBits(p, f, "post_rollback_decode");
    tok = Argmax(f, 0, V);
  }
  CHECK(ps.bound.size() >= 2u);
}

// The real pool manager drives the device: prompt pages at open, decode growth through the overflow page,
static std::vector<uint8_t> D2H(const void* p, size_t n, hipStream_t stream) {
  std::vector<uint8_t> out(n);
  if (n) HIP_OK(hipMemcpyWithStream(out.data(), p, n, hipMemcpyDeviceToHost, stream));
  return out;
}

// Review M1: logits alone can miss a wrong restored row (the synthetic indexer picks 3 of ~78 compressed rows).
// After FinishRestore, the paged slot must hold the flat reference state byte for byte: window rings, DSpark
// windows, compressor groups, the Engram tail, and every complete compressed and indexer row below pos.
static void CheckRestoredState(Dsv41DeviceState& got, Dsv41DeviceState& ref, const Dsv41UnifiedKvSlab& slab,
                               std::span<const int32_t> pool_pages, uint32_t pps, int engram_tail,
                               hipStream_t stream, const char* tag) {
  HIP_OK(hipStreamSynchronize(stream));
  size_t bad = 0, checked = 0;
  auto same = [&](const std::vector<uint8_t>& a, const std::vector<uint8_t>& b, const char* what, int i) {
    ++checked;
    if (a != b) {
      if (bad < 4) std::fprintf(stderr, "FAIL %s: %s[%d] differs\n", tag, what, i);
      ++bad;
    }
  };
  CHECK(got.pos == ref.pos);
  const size_t win = size_t(ref.sliding_window) * size_t(ref.row_bytes.window_pos_bytes);
  for (size_t l = 0; l < ref.window_kv.size(); ++l)
    same(D2H(got.window_kv[l], win, stream), D2H(ref.window_kv[l], win, stream), "window_kv", int(l));
  for (size_t l = 0; l < ref.mtp_window_kv.size(); ++l)
    same(D2H(got.mtp_window_kv[l], win, stream), D2H(ref.mtp_window_kv[l], win, stream), "mtp_window_kv", int(l));
  for (int s = 0; s < ref.n_kv_sources; ++s) {
    const int r = std::max(1, ref.kv_src_ratios[size_t(s)]);
    if (r > 1) {
      const size_t n = size_t(r) * size_t(ref.head_dim) * sizeof(float);
      same(D2H(got.comp_kv_state[size_t(s)], n, stream), D2H(ref.comp_kv_state[size_t(s)], n, stream), "comp_kv", s);
      same(D2H(got.comp_score_state[size_t(s)], n, stream), D2H(ref.comp_score_state[size_t(s)], n, stream),
           "comp_score", s);
    }
    CHECK(size_t(ref.row_bytes.compress_pos_bytes) == slab.geom.comp_row_bytes);
    CHECK(size_t(ref.row_bytes.indexer_pos_bytes) == slab.geom.index_row_bytes);
    const int rpp = slab.geom.rows_per_page[size_t(s)];
    for (int j = 0; j < ref.pos / r; ++j) {
      const int32_t gpu = EncodeDsv41GpuPageId(pool_pages[size_t(j / rpp)], pps);
      const size_t c = slab.geom.comp_row_bytes, x = slab.geom.index_row_bytes;
      same(D2H(slab.CompPage(s, gpu) + size_t(j % rpp) * c, c, stream),
           D2H(ref.compress_kv[size_t(s)] + size_t(j) * c, c, stream), "comp_row", s * 100000 + j);
      same(D2H(slab.IndexPage(s, gpu) + size_t(j % rpp) * x, x, stream),
           D2H(ref.index_k[size_t(s)] + size_t(j) * x, x, stream), "index_row", s * 100000 + j);
    }
  }
  const auto& gc = got.engram_hash.Cache();
  const auto& rc = ref.engram_hash.Cache();
  CHECK(gc.size() == rc.size());
  for (int i = 1; i <= engram_tail && size_t(i) <= std::min(gc.size(), rc.size()); ++i) CHECK(gc[gc.size() - i] == rc[rc.size() - i]);
  if (bad) {
    std::fprintf(stderr, "FAIL %s: %zu of %zu restored buffers differ\n", tag, bad, checked);
    ++g_failures;
  }
  std::printf("    %s: %zu restored buffers byte-identical to flat\n", tag, checked - bad);
}

// O(1) turn checkpoints, and prefix hits that restore a checkpoint into another, dirty slot.
static void TestManagerTurnCheckpoints(DeepseekV41GpuModel& m, const Dsv41DeviceWeights& w, bool native, bool exact,
                                       hipStream_t stream) {
  namespace dff = crucible::ffi::deepseekv41;
  const auto& cfg = w.cfg;
  const int V = cfg.geom.vocab_size;
  const auto tier = native ? KvPrecisionTier::kNativeFp4Fp8 : KvPrecisionTier::kBf16;
  const auto geom = ComputeDsv41PagedKvGeometry(cfg, true, tier);
  constexpr uint32_t pps = 4;
  Dsv41UnifiedKvSlab slab;
  slab.Init(geom, pps, 2);
  CHECK(slab.TryAllocateSegment(0) && slab.TryAllocateSegment(1));
  dff::Dsv41GpuPagedStorage storage(cfg, slab, 2, stream);
  const Dsv41UnifiedKvSlab& storage_slab = slab;
  Dsv41DeviceState s0, s1;
  s0.InitPaged(cfg, kCtx, true, slab.device, Dsv41OverflowGpuPageId(0), w.engram_token_map, native);
  s1.InitPaged(cfg, kCtx, true, slab.device, Dsv41OverflowGpuPageId(1), w.engram_token_map, native);
  storage.AttachSlot(0, &s0);
  storage.AttachSlot(1, &s1);
  CHECK(storage.TurnCheckpointBytes(s0) == geom.checkpoint_bytes);
  dff::Dsv41PagedKvOptions o;
  o.pages_per_segment = pps;
  o.initial_segments = 2;
  o.min_segments = 1;
  o.max_segments = 6;
  o.max_slots = 2;
  o.reserve_bytes = 1ULL << 20;
  o.idle_shrink_seconds = 1e9;
  o.mtp_enabled = true;
  o.tier = tier;
  o.cache_budget_bytes = 64ULL << 20;
  dff::Dsv41PagedKvManager mgr(cfg, storage, o);
  mgr.SetHostPressureOverrideForTest(crucible::nemochonk::HostPressureSample{100ULL << 30, 0.1, true});
  const std::vector<Dsv41ImageInput> no_images;
  auto coherent = [](size_t n) {
    dff::Dsv41CheckpointState c;
    c.tokens = n;
    c.written_tokens = n;
    c.pos = int(n);
    c.decoder_window_valid = true;
    return c;
  };
  auto commit = [&](int slot, uint64_t seq, int tok, Dsv41DeviceState& st) {
    CHECK(mgr.CommitDecodeTokens(slot, seq, std::span<const int>(&tok, 1), true, false, [](uint64_t) {}) ==
          dff::Dsv41PagedKvManager::CommitOutcome::Ok);
    mgr.MarkWrittenTokens(seq, size_t(st.pos));
  };

  // Turn 1 on slot 0: 151-token prompt (odd, so a ratio-2 compressor group is open at the checkpoint), then 41
  // decode steps to a 192-token page boundary.
  const auto prompt = MakePrompt(151, V, 5150u);
  Dsv41DeviceState ref;
  ref.Init(cfg, kCtx, true, w.engram_token_map, native);
  std::vector<float> lf, lp;
  Prefill(m, prompt, ref, exact, stream, lf);
  const auto o1 = mgr.OpenSequence(0, 1, 1, crucible::kLocalTenant, "", prompt, no_images, false, "auto", true);
  CHECK(o1.admitted && o1.matched_tokens == 0);
  Prefill(m, prompt, s0, exact, stream, lp);
  CheckBits(lp, lf, "mgr_prefill");
  mgr.MarkWrittenTokens(1, prompt.size());
  mgr.CanonicalizeCompletedBlocks(0, 1, prompt.size() / 64);
  CHECK(mgr.CaptureCheckpoint(0, 1, o1.effective_tenant, prompt, no_images, coherent(prompt.size()), false));
  std::vector<int> hist = prompt;
  int tok = Argmax(lf, 0, V);
  for (int step = 0; step < 41; ++step) {
    const auto f = RunDsv41ForwardTu(m, {tok}, ref, false, exact, stream);
    const auto g = RunDsv41ForwardTu(m, {tok}, s0, false, exact, stream);
    commit(0, 1, tok, s0);
    CheckBits(g, f, "mgr_decode");
    hist.push_back(tok);
    tok = Argmax(f, 0, V);
  }
  CHECK(hist.size() == 192u && mgr.SequencePoolTokenCount(1) == 192u);
  mgr.CanonicalizeCompletedBlocks(0, 1, 3);
  CHECK(mgr.CaptureCheckpoint(0, 1, o1.effective_tenant, hist, no_images, coherent(hist.size()), false));
  mgr.ReleaseSequence(0, 1, true);

  // Turn 2 on slot 1 (dirty window, compressor and Engram state): grid hit at 192 tokens.
  {
    std::vector<float> junk;
    Prefill(m, MakePrompt(30, V, 31u), s1, exact, stream, junk);
  }
  std::vector<int> fresh{tok};
  for (int i = 0; i < 9; ++i) fresh.push_back((tok + 17 * (i + 1)) % (V - 4) + 3);
  std::vector<int> p2 = hist;
  p2.insert(p2.end(), fresh.begin(), fresh.end());
  const auto o2 = mgr.OpenSequence(1, 2, 2, crucible::kLocalTenant, "", p2, no_images, false, "auto", true);
  CHECK(o2.admitted && o2.matched_tokens == 192u);
  storage.FinishRestore(1, o2.matched_tokens, o2.matched_mtp_valid, o2.matched_decoder_valid);
  {
    const auto pages = mgr.PageSpan(2);
    const std::vector<int32_t> pids(pages.begin(), pages.end());
    CheckRestoredState(s1, ref, storage_slab, pids, pps, geom.engram_tail_tokens, stream, "mgr_grid_restored_state");
  }
  const auto f2 = RunDsv41ForwardTu(m, fresh, ref, false, exact, stream);
  const auto g2 = RunDsv41ForwardTu(m, fresh, s1, false, exact, stream);
  mgr.MarkWrittenTokens(2, size_t(s1.pos));
  CheckBits(g2, f2, "mgr_grid_restore");
  tok = Argmax(f2, 0, V);
  for (int step = 0; step < 12; ++step) {
    const auto f = RunDsv41ForwardTu(m, {tok}, ref, false, exact, stream);
    const auto g = RunDsv41ForwardTu(m, {tok}, s1, false, exact, stream);
    commit(1, 2, tok, s1);
    CheckBits(g, f, "mgr_grid_decode");
    tok = Argmax(f, 0, V);
  }
  mgr.ReleaseSequence(1, 2, true);

  // Turn 3 on slot 0 (still holds turn 1 state): off-grid hit at 151 tokens restores a 23-token tail page.
  std::vector<int> p3 = prompt;
  for (int i = 0; i < 6; ++i) p3.push_back((7 * i + 11) % (V - 4) + 3);
  const std::vector<int> suffix(p3.begin() + 151, p3.end());
  Dsv41DeviceState ref3;
  ref3.Init(cfg, kCtx, true, w.engram_token_map, native);
  std::vector<float> l3;
  Prefill(m, prompt, ref3, exact, stream, l3);
  const auto o3 = mgr.OpenSequence(0, 3, 3, crucible::kLocalTenant, "", p3, no_images, false, "auto", true);
  CHECK(o3.admitted && o3.matched_tokens == 151u);
  storage.FinishRestore(0, o3.matched_tokens, o3.matched_mtp_valid, o3.matched_decoder_valid);
  {
    const auto pages = mgr.PageSpan(3);
    const std::vector<int32_t> pids(pages.begin(), pages.end());
    CheckRestoredState(s0, ref3, storage_slab, pids, pps, geom.engram_tail_tokens, stream, "mgr_offgrid_restored_state");
  }
  const auto f3 = RunDsv41ForwardTu(m, suffix, ref3, false, exact, stream);
  const auto g3 = RunDsv41ForwardTu(m, suffix, s0, false, exact, stream);
  CheckBits(g3, f3, "mgr_offgrid_restore");
  mgr.ReleaseSequence(0, 3, false);
  CHECK(mgr.Pool().Counts().Conserved());
}

// ---- 5. Serve session: unified paged KV pool vs flat slots -------------------------------------------------
struct SessionTurnLog {
  std::vector<int> tokens;
  std::vector<float> logits;
  uint64_t cached = 0;
  bool done = false;
  bool stopped = false;
  bool pool_limit = false;
  bool paused = false;
  std::string pause_reason;
  int64_t draft_proposed = 0, draft_accepted = 0;
};
using SessionLogs = std::map<uint64_t, SessionTurnLog>;

static void DrainEvents(SessionLogs& logs, const crucible::ffi::Events& evs) {
  for (const auto& ev : evs) {
    auto& t = logs[ev.request_id];
    if (ev.kind == CRUCIBLE_EVENT_OPENED) t.cached = ev.cached_tokens;
    if (ev.kind == CRUCIBLE_EVENT_TOKEN) t.tokens.push_back(ev.token);
    if (ev.kind == crucible::ffi::kEventPaused) {
      t.paused = true;
      t.pause_reason = ev.message;
    }
    if (ev.kind == CRUCIBLE_EVENT_DONE) {
      t.done = true;
      t.stopped = ev.stopped;
      t.pool_limit = ev.pool_limit;
      t.draft_proposed = ev.draft_proposed;
      t.draft_accepted = ev.draft_accepted;
    }
    if (ev.kind == CRUCIBLE_EVENT_ERROR) {
      std::fprintf(stderr, "FAIL session error on request %llu: %s\n", (unsigned long long)ev.request_id,
                   ev.message.c_str());
      ++g_failures;
      t.done = true;
    }
  }
}

// Drives one serve session the way the batch loop does, and taps every sampled logits row.
struct SessionDriver {
  crucible::ffi::SessionBackend& s;
  crucible::ffi::deepseekv41::DeepseekV41Session& dsv;
  SessionLogs& logs;
  int V;

  SessionDriver(crucible::ffi::SessionBackend& sb, int vocab, SessionLogs& l)
      : s(sb), dsv(dynamic_cast<crucible::ffi::deepseekv41::DeepseekV41Session&>(sb)), logs(l), V(vocab) {
    dsv.SetDraftConfidenceForTest(0.0f);  // The synthetic confidence head is untrained: verify every draft.
    dsv.SetLogitsTapForTest([this](uint64_t id, std::span<const float> row) {
      auto& v = logs[id].logits;
      v.insert(v.end(), row.begin(), row.end());
    });
  }
  void Open(uint64_t id, const std::vector<int>& ids, int max_tokens, int spec, const char* cc = "auto",
            bool default_stop = true) {
    crucible::ffi::OpenRequest r;
    r.ids = ids;
    r.max_tokens = max_tokens;
    r.spec = spec;
    r.default_stop = default_stop;
    r.temperature = 0;
    r.cache_control = cc;
    DrainEvents(logs, s.Open(id, r));
  }
  void Prefill(uint64_t id, size_t n) {
    size_t cursor = 0;
    do {
      DrainEvents(logs, dsv.PrefillChunk(id, cursor));
    } while (cursor < n && !logs[id].done && !logs[id].paused);
  }
  void Run(std::vector<uint64_t> ids, bool verify, int max_steps = 1 << 20) {
    for (int step = 0; step < max_steps; ++step) {
      std::vector<uint64_t> live;
      for (uint64_t id : ids) {
        if (!logs[id].done && !logs[id].paused) live.push_back(id);
      }
      if (live.empty()) return;
      DrainEvents(logs, verify ? s.VerifyStep(live) : s.Step(live));
    }
  }
  std::vector<int> History(const std::vector<int>& prompt, uint64_t id) {
    std::vector<int> h = prompt;
    h.insert(h.end(), logs[id].tokens.begin(), logs[id].tokens.end());
    return h;
  }
  std::vector<int> Fresh(std::vector<int> h, int n, int salt) const {
    for (int i = 0; i < n; ++i) h.push_back((salt + 13 * i) % (V - 4) + 3);
    return h;
  }
};

// The main multi-turn conversation script.
static void ConversationScript(SessionDriver& d) {
  // Turn 1: AR decode. Turn 2: two slots, batched DSpark verify (one continues turn 1, one is new).
  const auto p1 = MakePrompt(151, d.V, 7001u);
  d.Open(1, p1, 41, 0);
  d.Prefill(1, p1.size());
  d.Run({1}, false);
  const auto p2 = d.Fresh(d.History(p1, 1), 9, 11);
  const auto p3 = MakePrompt(90, d.V, 7003u);
  d.Open(2, p2, 24, 3);
  d.Open(3, p3, 24, 3);
  d.Prefill(2, p2.size());
  d.Prefill(3, p3.size());
  d.Run({2, 3}, true);
  // Turn 3: off-grid prefix of turn 1 with single-slot DSpark verify (spec_step path).
  const auto p4 = d.Fresh(p1, 6, 17);
  d.Open(4, p4, 12, 3);
  d.Prefill(4, p4.size());
  d.Run({4}, true);
  // Turn 4: batched AR decode with a fresh request, then close one request mid-decode and reopen it.
  const auto p5 = d.Fresh(d.History(p2, 2), 5, 19);
  const auto p6 = MakePrompt(70, d.V, 7006u);
  d.Open(5, p5, 20, 0);
  d.Open(6, p6, 9, 0);
  d.Prefill(5, p5.size());
  d.Prefill(6, p6.size());
  d.Run({5, 6}, false, 6);
  d.s.Close(5);
  d.logs[5].done = true;
  d.Run({6}, false);
  const auto p7 = d.Fresh(d.History(p5, 5), 4, 23);
  d.Open(7, p7, 10, 3);
  d.Prefill(7, p7.size());
  d.Run({7}, true);
  // Turn 5: cache bypass never hits.
  const auto p8 = d.Fresh(p1, 3, 29);
  d.Open(8, p8, 5, 0, "bypass");
  d.Prefill(8, p8.size());
  d.Run({8}, false);
}

// Isolation probes: each runs on fresh flat and paged sessions.
static void ProbeRestoreThenVerify(SessionDriver& d) {
  const auto p1 = MakePrompt(151, d.V, 7001u);
  d.Open(1, p1, 41, 0);
  d.Prefill(1, p1.size());
  d.Run({1}, false);
  const auto p2 = d.Fresh(d.History(p1, 1), 9, 11);
  d.Open(2, p2, 24, 3);
  d.Prefill(2, p2.size());
  d.Run({2}, true);
}
static void ProbeRestoreThenAr(SessionDriver& d) {
  const auto p1 = MakePrompt(151, d.V, 7001u);
  d.Open(1, p1, 41, 0);
  d.Prefill(1, p1.size());
  d.Run({1}, false);
  const auto p2 = d.Fresh(d.History(p1, 1), 9, 11);
  d.Open(2, p2, 24, 0);
  d.Prefill(2, p2.size());
  d.Run({2}, false);
}
// Multi-slot DSpark verify with 2+ rows per slot (the case that the 4-byte batched argument arrays fix).
static void ProbeBatchedVerify(SessionDriver& d) {
  const auto p2 = MakePrompt(201, d.V, 7002u);
  const auto p3 = MakePrompt(90, d.V, 7003u);
  d.Open(2, p2, 24, 3);
  d.Open(3, p3, 24, 3);
  d.Prefill(2, p2.size());
  d.Prefill(3, p3.size());
  d.Run({2, 3}, true);
}
static void ProbeBatchedArLong(SessionDriver& d) {
  const auto p2 = MakePrompt(201, d.V, 7002u);
  const auto p3 = MakePrompt(90, d.V, 7003u);
  d.Open(2, p2, 24, 0);
  d.Open(3, p3, 24, 0);
  d.Prefill(2, p2.size());
  d.Prefill(3, p3.size());
  d.Run({2, 3}, false);
}
static void ProbeSingleVerifyFresh(SessionDriver& d) {
  const auto p2 = MakePrompt(201, d.V, 7002u);
  d.Open(2, p2, 24, 3);
  d.Prefill(2, p2.size());
  d.Run({2}, true);
}

static void TestServeSessionPagedVsFlat(const fs::path& ckpt, int V, bool exact) {
  namespace ff = crucible::ffi;
  ff::LoadConfig lc;
  lc.checkpoint = ckpt.string();
  lc.context = 1024;
  auto engine = ff::LoadEngineBackend(lc);
  ff::SessionConfig flat_cfg;
  flat_cfg.slots = 2;
  flat_cfg.slot_contexts = {1024, 1024};
  flat_cfg.cache_mib = 256;
  flat_cfg.kv_pool_enabled = false;
  // Default SessionConfig (no --kv-* flags) enables the unified paged KV pool automatically.
  {
    ff::SessionConfig def_cfg;
    def_cfg.slots = 2;
    def_cfg.slot_contexts = {1024, 1024};
    auto def_sess = engine->CreateSession(def_cfg);
    CHECK(dynamic_cast<ff::deepseekv41::DeepseekV41Session&>(*def_sess).UsesUnifiedKv());
    CHECK(!def_sess->KvPoolStatusJson().empty());
  }
  ff::SessionConfig paged_cfg = flat_cfg;
  paged_cfg.kv_pool_enabled = true;
  paged_cfg.kv_pages_per_segment = 4;  // 256 tokens per segment: every conversation spans several segments
  paged_cfg.kv_min_segments = 2;
  paged_cfg.kv_max_segments = 24;

  ff::SessionConfig big_page_cfg = flat_cfg;
  big_page_cfg.kv_pool_enabled = true;
  big_page_cfg.kv_pages_per_segment = 64;
  big_page_cfg.kv_min_segments = 1;
  big_page_cfg.kv_max_segments = 4;
  const ff::SessionConfig* pcfg = &paged_cfg;
  auto compare = [&](const char* name, void (*script)(SessionDriver&), SessionLogs& flat_logs,
                     SessionLogs& paged_logs) -> uint64_t {
    const ff::SessionConfig& paged_cfg = *pcfg;
    std::string flat_status, paged_status;
    {
      auto flat = engine->CreateSession(flat_cfg);
      CHECK(!dynamic_cast<ff::deepseekv41::DeepseekV41Session&>(*flat).UsesUnifiedKv());
      SessionDriver d(*flat, V, flat_logs);
      script(d);
      flat_status = flat->KvPoolStatusJson();
    }
    {
      auto paged = engine->CreateSession(paged_cfg);
      CHECK(dynamic_cast<ff::deepseekv41::DeepseekV41Session&>(*paged).UsesUnifiedKv() ==
            ff::deepseekv41::UseDsv41UnifiedKv(paged_cfg));
      SessionDriver d(*paged, V, paged_logs);
      script(d);
      paged_status = paged->KvPoolStatusJson();
      paged->TickMaintenance();
      CHECK(!paged->Poisoned());
    }
    CHECK(flat_status.empty());
    CHECK(paged_status.empty() != ff::deepseekv41::UseDsv41UnifiedKv(paged_cfg));
    CHECK(flat_logs.size() == paged_logs.size());
    uint64_t rows = 0;
    for (const auto& [id, f] : flat_logs) {
      const auto& p = paged_logs[id];
      char tag[96];
      std::snprintf(tag, sizeof(tag), "%s_req%llu", name, (unsigned long long)id);
      if (f.tokens != p.tokens || f.cached != p.cached || p.pool_limit) {
        std::fprintf(stderr, "FAIL %s: tokens %zu/%zu cached flat=%llu paged=%llu pool_limit=%d\n", tag,
                     f.tokens.size(), p.tokens.size(), (unsigned long long)f.cached, (unsigned long long)p.cached,
                     p.pool_limit ? 1 : 0);
        ++g_failures;
      }
      if (p.logits != f.logits && p.logits.size() == f.logits.size()) {
        // Row mask: '.' identical, 'x' differs; plus the largest absolute difference.
        std::string mask;
        float maxd = 0;
        for (size_t r0 = 0; r0 < f.logits.size(); r0 += size_t(V)) {
          const bool same = std::memcmp(&p.logits[r0], &f.logits[r0], size_t(V) * sizeof(float)) == 0;
          mask += same ? '.' : 'x';
          for (size_t i = r0; i < r0 + size_t(V); ++i) maxd = std::max(maxd, std::fabs(p.logits[i] - f.logits[i]));
        }
        std::fprintf(stderr, "FAIL %s rows %s max_abs=%.3g drafts flat=%lld/%lld paged=%lld/%lld\n", tag,
                     mask.c_str(), double(maxd), (long long)f.draft_accepted, (long long)f.draft_proposed,
                     (long long)p.draft_accepted, (long long)p.draft_proposed);
      }
      CheckBits(p.logits, f.logits, tag);
      rows += f.logits.size() / size_t(V);
      std::printf("    %s: cached=%llu tokens=%zu drafts=%lld/%lld\n", tag, (unsigned long long)p.cached,
                  p.tokens.size(), (long long)p.draft_accepted, (long long)p.draft_proposed);
    }
    return rows;
  };

  const int before = g_failures;
  uint64_t rows = 0;
  {
    SessionLogs f, p;
    rows += compare("probe_restore_verify", ProbeRestoreThenVerify, f, p);
  }
  {
    SessionLogs f, p;
    rows += compare("probe_restore_ar", ProbeRestoreThenAr, f, p);
  }
  {
    SessionLogs f, p;
    rows += compare("probe_single_verify", ProbeSingleVerifyFresh, f, p);
  }
  {
    SessionLogs f, p;
    rows += compare("probe_batched_ar", ProbeBatchedArLong, f, p);
  }
  {
    // Determinism control: two flat sessions must agree before paged vs flat means anything.
    SessionLogs f, p;
    pcfg = &flat_cfg;
    rows += compare("probe_flat_vs_flat_batched_verify", ProbeBatchedVerify, f, p);
    pcfg = &paged_cfg;
  }
  {
    SessionLogs f, p;
    rows += compare("probe_batched_verify", ProbeBatchedVerify, f, p);
  }
  {
    SessionLogs f, p;
    pcfg = &big_page_cfg;
    rows += compare("probe_batched_verify_1seg", ProbeBatchedVerify, f, p);
    pcfg = &paged_cfg;
  }
  {
    SessionLogs f, p;
    pcfg = &big_page_cfg;
    rows += compare("probe_batched_ar_1seg", ProbeBatchedArLong, f, p);
    pcfg = &paged_cfg;
  }
  SessionLogs flat_logs, paged_logs;
  rows += compare("session", ConversationScript, flat_logs, paged_logs);
  // Prefix hits happened (turn-end, prompt-end and close checkpoints) and bypass never hits.
  CHECK(paged_logs[2].cached > 0 && paged_logs[5].cached > 0 && paged_logs[7].cached > 0);
  CHECK(paged_logs[8].cached == 0);
  std::printf("  [%s] serve session paged vs flat exact=%d: %llu sampled rows\n", g_failures != before ? "FAIL" : "OK",
              exact ? 1 : 0, (unsigned long long)rows);
}

// Live GPU-session H3 preemption + single-session pool_limit ceiling test on a 2-page fixed pool.
static void TestServeSessionLifoPreemptionAndPoolLimit(const fs::path& ckpt, int V, bool exact) {
  namespace ff = crucible::ffi;
  const int before = g_failures;
  ff::LoadConfig lc;
  lc.checkpoint = ckpt.string();
  lc.context = 1024;
  auto engine = ff::LoadEngineBackend(lc);

  // 1. Two concurrent streams on a 2-page pool (max_segments=1): both AR Step and DSpark VerifyStep
  // must LIFO-pause the newer sequence (req 2) so the older sequence (req 1) finishes cleanly.
  for (bool verify : {false, true}) {
    ff::SessionConfig sc;
    sc.slots = 2;
    sc.slot_contexts = {1024, 1024};
    sc.kv_pool_pages = 2;
    auto sess = engine->CreateSession(sc);
    SessionLogs logs;
    SessionDriver d(*sess, V, logs);
    const auto p1 = MakePrompt(64, V, verify ? 9101u : 9001u);
    const auto p2 = MakePrompt(64, V, verify ? 9102u : 9002u);
    const int spec = verify ? 3 : 0;
    d.Open(1, p1, 12, spec, "auto", /*default_stop=*/false);
    d.Open(2, p2, 12, spec, "auto", /*default_stop=*/false);
    d.Prefill(1, p1.size());
    d.Prefill(2, p2.size());
    d.Run({1, 2}, verify);
    CHECK(logs[2].paused && logs[2].pause_reason == "kv_pool_lifo" && !logs[2].done);
    CHECK(logs[1].done && !logs[1].paused && !logs[1].pool_limit && logs[1].tokens.size() == 12u);
    CHECK(!sess->Poisoned());
  }

  // 2. Single-sequence session on a 2-page pool hits SingleSessionCeiling and terminates cleanly
  // with CRUCIBLE_EVENT_DONE, pool_limit=true, stopped=false, and zero session poisoning.
  {
    ff::SessionConfig sc;
    sc.slots = 1;
    sc.slot_contexts = {1024};
    sc.kv_pool_pages = 2;
    auto sess = engine->CreateSession(sc);
    SessionLogs logs;
    SessionDriver d(*sess, V, logs);
    const auto p128 = MakePrompt(128, V, 9201u);
    d.Open(1, p128, 8, 0, "auto", /*default_stop=*/false);
    d.Prefill(1, p128.size());
    d.Run({1}, false);
    CHECK(logs[1].done && logs[1].pool_limit && !logs[1].stopped && logs[1].tokens.size() == 2u);
    CHECK(!sess->Poisoned());
  }
  std::printf("  [%s] serve session LIFO preemption + pool_limit exact=%d\n",
              g_failures != before ? "FAIL" : "OK", exact ? 1 : 0);
}

static void TestSlabHostOps(Dsv41UnifiedKvSlab& slab, hipStream_t stream) {
  const auto& g = slab.geom;
  std::vector<uint8_t> a(g.page_payload_bytes), b(g.page_payload_bytes, 0);
  for (size_t i = 0; i < a.size(); ++i) a[i] = uint8_t(i * 13 + 7);
  const int32_t p0 = EncodeDsv41GpuPageId(10, kPps), p1 = EncodeDsv41GpuPageId(13, kPps);
  slab.RestorePage(p0, a.data(), stream);
  slab.CopyTokens(p1, 0, p0, 0, 64, stream);
  slab.ExtractPage(p1, b.data(), stream);
  CHECK(a == b);
  std::vector<uint8_t> tail(g.PartialTailBytes(37)), back(g.PartialTailBytes(37));
  slab.TransferTail(p1, 37, tail.data(), false, stream);
  slab.TransferTail(p0, 37, tail.data(), true, stream);
  slab.TransferTail(p0, 37, back.data(), false, stream);
  CHECK(tail == back);
  // Non-fatal segment allocation and in-place table updates.
  CHECK(!slab.TryAllocateSegment(0));
  CHECK(slab.TryAllocateSegment(20));
  slab.FreeSegment(20);
  CHECK(!slab.HasSegment(20));
}

static void TestFlashPause(crucible::ffi::EngineBackend& engine, const std::vector<int>& token_map) {
  // Three pages for the older request and five for its victim leave no decode page.
  crucible::ffi::SessionConfig cfg;
  cfg.slots = 2;
  cfg.slot_contexts = {kCtx, kCtx};
  cfg.kv_pool_pages = 8;
  auto session = engine.CreateSession(cfg);
  SessionLogs logs;
  SessionDriver d(*session, engine.Info().vocab, logs);
  if (!token_map.empty()) d.dsv.SetEngramTokenMap(token_map);
  const auto older = MakePrompt(192, d.V, 9001);
  const auto victim = MakePrompt(300, d.V, 9002);
  d.Open(1, older, 3, 0, "auto", false);
  d.Open(2, victim, 3, 0, "auto", false);
  d.Prefill(1, older.size());
  size_t cursor = 0;
  DrainEvents(logs, d.dsv.PrefillChunk(2, cursor));
  CHECK(cursor == 128);
  d.Run({1}, false);
  CHECK(logs[2].paused && logs[1].done);
  for (int rid : {3, 4}) {
    d.Open(rid, victim, 3, 0, rid == 3 ? "auto" : "bypass", false);
    d.Prefill(rid, victim.size());
    d.Run({uint64_t(rid)}, false);
  }
  std::printf("  Flash paused=%zu matched_tokens=%zu\n", cursor, size_t(logs[3].cached));
  CHECK(logs[3].cached == cursor && !logs[4].cached);
  CHECK(logs[3].tokens.size() == 3 && logs[3].tokens == logs[4].tokens);
  CHECK(logs[3].logits.size() == 3 * size_t(d.V));
  CheckBits(logs[3].logits, logs[4].logits, "Flash resume vs cold");
}

static void CheckFlashBranch(SessionDriver& d, const crucible::ffi::OpenRequest& seed, bool exact, int id,
                             int prefix, int tail, int spec) {
  auto ids = seed.ids;
  ids.resize(prefix + tail);
  ids[prefix] = (ids[prefix] + id) % d.V;
  // Leave room for the prefill token, all requested drafts and the verifier's next token.
  const int count = std::max(3, spec + 2);
  for (int rid : {id, id + 1}) {
    if (!exact && tail >= Dsv41PrefillPlan::kTail && seed.shared_prefix_tokens) {
      // Fast GEMV and WMMA differ. Recompute the same splits in a fresh tenant, including the
      // restored cursor's next chunk boundary (225 for the off-grid hit at 97).
      auto request = seed;
      request.ids = ids;
      request.max_tokens = count;
      request.spec = spec;
      request.default_stop = false;
      request.cache_prefix_tokens = prefix + 128;
      if (rid != id) request.tenant[0] ^= uint8_t(rid);
      DrainEvents(d.logs, d.s.Open(rid, request));
    } else {
      d.Open(rid, ids, count, spec, rid == id ? "auto" : "bypass", false);
    }
    d.Prefill(rid, ids.size());
    d.Run({uint64_t(rid)}, spec > 0);
  }
  const auto& warm = d.logs.at(id);
  const auto& cold = d.logs.at(id + 1);
  std::printf("  Flash exact=%d prefix=%d tail=%d spec=%d matched_tokens=%zu logits=%zu drafts=%lld\n",
              int(exact), prefix, tail, spec, size_t(warm.cached), warm.logits.size(), (long long)warm.draft_proposed);
  CHECK(warm.cached == (exact || tail >= Dsv41PrefillPlan::kTail ? size_t(prefix) : 0u));
  CHECK(!cold.cached && warm.tokens.size() == size_t(count) && warm.tokens == cold.tokens);
  CHECK(warm.draft_proposed >= spec && cold.draft_proposed >= spec);
  CHECK(warm.logits.size() == size_t(count) * d.V && warm.logits.size() == cold.logits.size());
  if (exact) CheckBits(warm.logits, cold.logits, "Flash exact vs unsplit cold");
  else CheckBits(warm.logits, cold.logits, "Flash fast vs same-split cold");
}

static void TestFlashMidPrompt(const fs::path& path, bool exact, const std::vector<int>& token_map = {}) {
  namespace ff = crucible::ffi;
  ff::LoadConfig lc;
  lc.checkpoint = path.string();
  lc.context = kCtx;
  lc.prefill_rows = 128;
  auto engine = ff::LoadEngineBackend(lc);
  CHECK(engine->Info().layers == 40);
  TestFlashPause(*engine, token_map);
  ff::SessionConfig cfg;
  cfg.slot_contexts = {kCtx};
  cfg.cache_mib = 64;
  cfg.kv_pool_pages = 32;
  auto session = engine->CreateSession(cfg);
  SessionLogs logs;
  SessionDriver d(*session, engine->Info().vocab, logs);
  if (!token_map.empty()) d.dsv.SetEngramTokenMap(token_map);
  CHECK(d.dsv.UsesUnifiedKv());
  ff::OpenRequest seed;
  seed.ids = MakePrompt(300, d.V, 721);
  seed.cache_breakpoints = {128};
  // On real weights, keep the fast GEMM widths identical for a bitwise cold reference.
  const bool same_split = !token_map.empty() && !exact;
  if (!same_split) {
    seed.cache_breakpoints = {64, 128};
    seed.shared_prefix_tokens = 97;
  }
  seed.temperature = 0;
  seed.max_tokens = 2;
  DrainEvents(logs, session->Open(1, seed));
  d.Prefill(1, seed.ids.size());
  d.Run({1}, false);
  CHECK(logs[1].done && !logs[1].cached);
  CheckFlashBranch(d, seed, exact, 2, 128, 140, 0);
  CheckFlashBranch(d, seed, exact, 4, 128, 140, 3);
  if (!same_split) CheckFlashBranch(d, seed, exact, 6, 97, 149, 0);
  // Use the first saved prefix so a shorter eligible checkpoint cannot mask a miss.
  const int first = seed.cache_breakpoints.front();
  CheckFlashBranch(d, seed, exact, 8, first, 139, 0);
  CheckFlashBranch(d, seed, exact, 10, first, 139, 3);
}

int main(int argc, char** argv) {
  const bool exact = crucible::NumericsExact();
  std::printf("test_deepseekv41_unified_kv_gpu: exact_mode=%d\n", exact ? 1 : 0);
  if (argc > 1 && std::string_view(argv[1]) == "--flash-checkpoint") {
    if (argc != 4) throw std::runtime_error("expected --flash-checkpoint DIR ENGRAM_MAP");
    std::ifstream input(argv[3]);
    std::vector<int> token_map;
    for (int id; input >> id;) token_map.push_back(id);
    if (!input.eof() || token_map.empty()) throw std::runtime_error("invalid Engram token map");
    TestFlashMidPrompt(argv[2], exact, token_map);
    std::printf("  Flash real: logits_checked=%llu failures=%d\n", (unsigned long long)g_logits_checked, g_failures);
    return g_failures ? 1 : 0;
  }
  crucible::deepseekv41::EngramIdentityMapForTest() = true;  // synthetic checkpoints have no tokenizer.json
  (void)Dsv41KernelTableAnchor();
  const fs::path base = fs::current_path() / ("dsv41_unified_kv_gpu_" + std::to_string(::getpid()));
  fs::remove_all(base);
  test_util::SyntheticCkptOptions opt;
  opt.use_exl3 = true;
  opt.expert_k = 15;
  opt.shared_k = 2;
  opt.attn_k = 4;
  opt.wo_slice_k = 5;
  opt.head_k = 6;
  opt.include_dspark = true;
  opt.include_engram = true;
  opt.seed = 20261219u;
  opt.flash_depth = true;
  test_util::BuildSyntheticCheckpoint(base, opt);
  TestFlashMidPrompt(base, exact);
  opt.flash_depth = false;
  if (argc == 2 && std::string_view(argv[1]) == "--flash-only") {
    fs::remove_all(base);
    return g_failures ? 1 : 0;
  }
  test_util::BuildSyntheticCheckpoint(base, opt);
  Dsv41DeviceWeights w = LoadDeepseekV41GpuWeights(base.string(), true);
  hipStream_t stream = nullptr;
  HIP_OK(hipStreamCreate(&stream));
  for (bool native : {true, false}) {
    const auto geom = ComputeDsv41PagedKvGeometry(w.cfg, true,
        native ? KvPrecisionTier::kNativeFp4Fp8 : KvPrecisionTier::kBf16);
    Dsv41UnifiedKvSlab slab;
    slab.Init(geom, kPps, 4);
    for (uint32_t s = 0; s < 9; ++s) CHECK(slab.TryAllocateSegment(s));
    GpuModelGuard gm{CreateDsv41GpuModelTu(&w, 128, kCtx, native)};
    TestSingleSlotPrefillDecode(*gm.p, w, slab, native, exact, stream);
    TestBatchedDecode(*gm.p, w, slab, native, exact, stream);
    TestVerifyRollbackAcrossPage(*gm.p, w, slab, native, exact, stream);
    TestSlabHostOps(slab, stream);
    TestManagerTurnCheckpoints(*gm.p, w, native, exact, stream);
    HIP_OK(hipStreamSynchronize(stream));
    std::printf("  [%s] native=%d page_bytes=%zu logits_checked=%llu\n", g_failures ? "FAIL" : "OK", native ? 1 : 0,
                geom.page_payload_bytes, static_cast<unsigned long long>(g_logits_checked));
  }
  HIP_OK(hipStreamDestroy(stream));
  TestServeSessionPagedVsFlat(base, w.cfg.geom.vocab_size, exact);
  TestServeSessionLifoPreemptionAndPoolLimit(base, w.cfg.geom.vocab_size, exact);
  fs::remove_all(base);
  if (g_failures) {
    std::fprintf(stderr, "test_deepseekv41_unified_kv_gpu: %d failures\n", g_failures);
    return 1;
  }
  std::printf("test_deepseekv41_unified_kv_gpu: all suites passed, %llu logits bit-identical\n",
              static_cast<unsigned long long>(g_logits_checked));
  return 0;
}
