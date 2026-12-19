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
// Runs for the native FP4/FP8 tier and the BF16 tier, in default and CRUCIBLE_EXACT=1 numerics.
#ifndef MODULAR_BUILD
#define MODULAR_BUILD 1
#endif
#ifndef MODULAR_SKIP_SHARED_GLOBALS
#define MODULAR_SKIP_SHARED_GLOBALS 1
#endif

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
#include <cstring>
#include <filesystem>
#include <random>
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
  storage.FinishRestore(1, o2.matched_tokens, o2.matched_mtp_valid);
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
  const auto f3 = RunDsv41ForwardTu(m, suffix, ref3, false, exact, stream);
  const auto o3 = mgr.OpenSequence(0, 3, 3, crucible::kLocalTenant, "", p3, no_images, false, "auto", true);
  CHECK(o3.admitted && o3.matched_tokens == 151u);
  storage.FinishRestore(0, o3.matched_tokens, o3.matched_mtp_valid);
  const auto g3 = RunDsv41ForwardTu(m, suffix, s0, false, exact, stream);
  CheckBits(g3, f3, "mgr_offgrid_restore");
  mgr.ReleaseSequence(0, 3, false);
  CHECK(mgr.Pool().Counts().Conserved());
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

int main() {
  const bool exact = crucible::NumericsExact();
  std::printf("test_deepseekv41_unified_kv_gpu: exact_mode=%d\n", exact ? 1 : 0);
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
  fs::remove_all(base);
  if (g_failures) {
    std::fprintf(stderr, "test_deepseekv41_unified_kv_gpu: %d failures\n", g_failures);
    return 1;
  }
  std::printf("test_deepseekv41_unified_kv_gpu: all suites passed, %llu logits bit-identical\n",
              static_cast<unsigned long long>(g_logits_checked));
  return 0;
}
