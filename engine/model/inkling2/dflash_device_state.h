// Host-visible device structures for the Inkling 2 Mini DFlash 2 drafter runtime: device weights, per-request
// BF16 sliding-window K/V ring, per-stream workspace, the target embedding + unembed view, propose options, and the
// callable wrappers that engine/model/inkling2/gpu_kernels_tu.hip defines. HIP runtime API only, zero __global__.
#pragma once

#include "dflash_pack.h"
#include "gpu_arena.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace crucible::inkling2 {

struct Inkling2DeviceWorkspace;

inline constexpr int kDFlashRtMaxBlock = 8;       // == kDFlashLinRows in gpu_dflash_kernels.h
inline constexpr int kDFlashRtMaxHidden = 2304;   // == kDFlashMaxHidden
inline constexpr int kDFlashRtMaxRank = 256;      // lattice: one thread per rank entry
inline constexpr int kDFlashRtTopKChunks = 32;    // == kDFlashTopKChunks

// Shapes that the gfx1151 kernels accept (vector loads, per-thread register arrays, one wave per head).
inline constexpr bool DFlashKernelShapesSupported(const Inkling2DFlashGeometry& g) noexcept {
  if (!g.IsValid()) return false;
  if (g.block_size > kDFlashRtMaxBlock || g.hidden > kDFlashRtMaxHidden || g.selector_rank > kDFlashRtMaxRank) return false;
  if (g.head_dim % 32 != 0 || g.head_dim > 128) return false;
  if (g.hidden % 8 != 0 || g.intermediate % 8 != 0 || g.QDim() % 8 != 0 || g.FeatureWidth() % 8 != 0) return false;
  return g.selector_top_k <= kDFlashMaxTopK;
}

struct Inkling2DFlashDeviceLayer {
  const uint16_t *attn_conv_base = nullptr, *attn_conv_proj = nullptr, *input_norm = nullptr;
  const uint16_t *down_proj = nullptr, *gate_proj = nullptr, *up_proj = nullptr;
  const uint16_t *mlp_conv_base = nullptr, *mlp_conv_proj = nullptr, *post_attn_norm = nullptr;
  const uint16_t *k_norm = nullptr, *k_proj = nullptr, *o_proj = nullptr, *q_norm = nullptr, *q_proj = nullptr;
  const uint16_t* v_proj = nullptr;
};

// Raw BF16 weights in one device arena (990 MB for Inkling 2 Mini).
struct Inkling2DFlashDeviceWeights {
  Inkling2DFlashGeometry geom;
  DeviceArena arena;
  const uint16_t *sel_hidden_proj = nullptr, *sel_pred = nullptr, *sel_succ = nullptr;
  const uint16_t *fc = nullptr, *hidden_norm = nullptr, *norm = nullptr;
  std::vector<Inkling2DFlashDeviceLayer> layers;
};

inline std::unique_ptr<Inkling2DFlashDeviceWeights> UploadDFlashWeights(const Inkling2DFlashWeights& h) {
  const auto& g = h.geom;
  if (!DFlashKernelShapesSupported(g)) throw std::invalid_argument("inkling2 dflash: geometry unsupported by kernels");
  if (h.layers.size() != size_t(g.layers)) throw std::invalid_argument("inkling2 dflash: layer count mismatch");
  std::vector<const std::vector<uint16_t>*> src = {&h.sel_hidden_proj, &h.sel_pred, &h.sel_succ, &h.fc,
                                                   &h.hidden_norm};
  for (const auto& L : h.layers) {
    for (const auto* p : {&L.attn_conv_base, &L.attn_conv_proj, &L.input_norm, &L.down_proj, &L.gate_proj,
                          &L.up_proj, &L.mlp_conv_base, &L.mlp_conv_proj, &L.post_attn_norm, &L.k_norm, &L.k_proj,
                          &L.o_proj, &L.q_norm, &L.q_proj, &L.v_proj}) {
      src.push_back(p);
    }
  }
  src.push_back(&h.norm);
  const auto manifest = DFlashTensorManifest(g);
  if (manifest.size() != src.size()) throw std::logic_error("inkling2 dflash: upload table drift");
  size_t total = 0;
  for (size_t i = 0; i < src.size(); ++i) {
    if (src[i]->size() != size_t(DFlashElems(manifest[i].shape))) {
      throw std::invalid_argument("inkling2 dflash: host tensor size mismatch on " + manifest[i].name);
    }
    total += Align256(src[i]->size() * sizeof(uint16_t));
  }
  auto w = std::make_unique<Inkling2DFlashDeviceWeights>();
  w->geom = g;
  w->arena = DeviceArena(total);
  std::vector<const uint16_t*> dst;
  dst.reserve(src.size());
  for (const auto* v : src) dst.push_back(w->arena.UploadVector(*v));
  size_t i = 0;
  w->sel_hidden_proj = dst[i++];
  w->sel_pred = dst[i++];
  w->sel_succ = dst[i++];
  w->fc = dst[i++];
  w->hidden_norm = dst[i++];
  w->layers.resize(size_t(g.layers));
  for (auto& L : w->layers) {
    for (const uint16_t** p : {&L.attn_conv_base, &L.attn_conv_proj, &L.input_norm, &L.down_proj, &L.gate_proj,
                               &L.up_proj, &L.mlp_conv_base, &L.mlp_conv_proj, &L.post_attn_norm, &L.k_norm,
                               &L.k_proj, &L.o_proj, &L.q_norm, &L.q_proj, &L.v_proj}) {
      *p = dst[i++];
    }
  }
  w->norm = dst[i++];
  return w;
}

// Parses <dir>/config.json against the target and loads <dir>/model.safetensors (fail closed).
inline std::unique_ptr<Inkling2DFlashDeviceWeights> LoadDFlashDeviceWeights(const std::string& dir,
                                                                           const Inkling2Geometry& target) {
  const Inkling2DFlashGeometry g = ParseDFlashConfigJson(dir + "/config.json", target);
  return UploadDFlashWeights(LoadDFlashWeights(dir + "/model.safetensors", g));
}

// Per-request draft context: BF16 K and V rings [layers][window][kv_dim]. Rows [end - valid, end) are valid.
struct Inkling2DFlashDeviceState {
  Inkling2DFlashGeometry geom;
  DeviceArena arena;
  uint16_t* k = nullptr;
  uint16_t* v = nullptr;
  int end = 0;
  int valid = 0;
  // Deferred tap staging for B>=3 batched AR bursts: avoids running fc/k/v projections every step,
  // flushing in a single batched CommitDFlashContextTu if the slot returns to solo B<=2 or fills.
  // Pre-allocated in the constructor arena so OOM fails cleanly at Open() admission, never mid-Step.
  static constexpr int kPendingCap = 256;
  float* pending_taps = nullptr;
  int pending_pos0 = 0;
  int pending_count = 0;

  explicit Inkling2DFlashDeviceState(const Inkling2DFlashGeometry& g) : geom(g) {
    if (!DFlashKernelShapesSupported(g)) throw std::invalid_argument("inkling2 dflash: geometry unsupported");
    const size_t kv_bytes = size_t(g.layers) * size_t(g.sliding_window) * size_t(g.KvDim()) * sizeof(uint16_t);
    const size_t pending_bytes = size_t(kPendingCap) * size_t(g.FeatureWidth()) * sizeof(float);
    arena = DeviceArena(2 * Align256(kv_bytes) + Align256(pending_bytes));
    k = reinterpret_cast<uint16_t*>(arena.AllocBytes(kv_bytes));
    v = reinterpret_cast<uint16_t*>(arena.AllocBytes(kv_bytes));
    pending_taps = reinterpret_cast<float*>(arena.AllocBytes(pending_bytes));
    HIP_OK(hipMemset(arena.base, 0, arena.capacity));
  }
  uint16_t* KRing(int layer) const noexcept { return k + size_t(layer) * size_t(geom.sliding_window) * geom.KvDim(); }
  uint16_t* VRing(int layer) const noexcept { return v + size_t(layer) * size_t(geom.sliding_window) * geom.KvDim(); }
  int RowsAt(int pos) const noexcept { return end == pos ? valid : 0; }
  void Reset() noexcept { end = valid = pending_pos0 = pending_count = 0; }
  float* EnsurePendingRow(int pos) {
    if (pending_count >= kPendingCap) {
      throw std::logic_error("inkling2 dflash: pending tap buffer overflow");
    }
    if (pending_count == 0) pending_pos0 = pos;
    float* row = pending_taps + size_t(pending_count) * size_t(geom.FeatureWidth());
    ++pending_count;
    return row;
  }
  void ClearPending() noexcept { pending_pos0 = pending_count = 0; }
  void Commit(int pos0, int n) noexcept {
    valid = std::min(geom.sliding_window, RowsAt(pos0) + n);
    end = pos0 + n;
  }
};

// Per-stream scratch. One workspace serves one in-flight draft step at a time.
struct Inkling2DFlashDeviceWorkspace {
  Inkling2DFlashGeometry geom;
  int max_commit_rows = 0;
  int max_batch = 1;
  int logits_stride_cap = 0;
  DeviceArena arena;
  float *ctx_taps = nullptr, *ctx_proj = nullptr, *ctx_hidden = nullptr, *ctx_k = nullptr, *ctx_v = nullptr;
  int* tokens = nullptr;
  float *res = nullptr, *h = nullptr, *y = nullptr, *m = nullptr, *cp = nullptr, *mp = nullptr;
  float *q = nullptr, *kb = nullptr, *vb = nullptr, *att = nullptr, *gate = nullptr, *up = nullptr, *hid = nullptr;
  float* logits = nullptr;
  int* tmp_ids = nullptr;
  float* tmp_vals = nullptr;
  int* cand = nullptr;
  float *unary = nullptr, *hproj = nullptr, *lattice = nullptr, *qrows = nullptr;
  int *path = nullptr, *out_tokens = nullptr;
  int *commit_src_row = nullptr, *commit_dst_slot = nullptr, *commit_dst_pos = nullptr;
  std::array<int, kDFlashRtMaxBlock * kDFlashMaxSlotBatch> host_tokens{};
  std::array<int, kDFlashRtMaxBlock * kDFlashMaxSlotBatch> host_commit_src{};
  std::array<int, kDFlashRtMaxBlock * kDFlashMaxSlotBatch> host_commit_slot{};
  std::array<int, kDFlashRtMaxBlock * kDFlashMaxSlotBatch> host_commit_pos{};

  explicit Inkling2DFlashDeviceWorkspace(const Inkling2DFlashGeometry& g, int commit_rows = 256, int batch = 1)
      : geom(g) {
    if (!DFlashKernelShapesSupported(g)) throw std::invalid_argument("inkling2 dflash: geometry unsupported");
    if (commit_rows < 1) throw std::invalid_argument("inkling2 dflash: commit_rows must be positive");
    if (batch < 1 || batch > kDFlashMaxSlotBatch) throw std::invalid_argument("inkling2 dflash: invalid batch size");
    max_commit_rows = commit_rows;
    max_batch = batch;
    // The EXL3 head stores complete 128-column tiles, including the padded tail.
    logits_stride_cap = CheckedIntSize(CheckedAlignUp(size_t(g.vocab), 128));
    const size_t B = size_t(batch);
    const size_t Bk = size_t(g.block_size) * B, P = size_t(g.Proposals()) * B, D = size_t(g.hidden),
                 K = size_t(g.selector_top_k);
    const size_t C = size_t(commit_rows);
    const size_t batch_commit = size_t(kDFlashRtMaxBlock * kDFlashMaxSlotBatch);
    const std::vector<size_t> f32 = {
        batch_commit * size_t(g.FeatureWidth()), C * D, C * D, C * g.KvDim(), C * g.KvDim(),  // ctx
        Bk * D, Bk * D, Bk * D, Bk * D, Bk * g.ConvProjOut(), Bk * g.ConvProjOut(),           // res h y m cp mp
        Bk * g.QDim(), Bk * g.KvDim(), Bk * g.KvDim(), Bk * g.QDim(),                         // q kb vb att
        Bk * g.intermediate, Bk * g.intermediate, P * D,                                      // gate up hid
        P * size_t(logits_stride_cap), P * kDFlashRtTopKChunks * K,                           // logits tmp_vals
        P * K, P * g.selector_rank, P * K * K, P * K};                                        // unary hproj lattice q
    const std::vector<size_t> i32 = {Bk, P * kDFlashRtTopKChunks * K, P * K, P, P,
                                     batch_commit, batch_commit, batch_commit};
    size_t total = 0;
    for (size_t n : f32) total += Align256(n * sizeof(float) + 16);
    for (size_t n : i32) total += Align256(n * sizeof(int) + 16);
    arena = DeviceArena(total);
    HIP_OK(hipMemset(arena.base, 0, arena.capacity));
    size_t fi = 0;
    auto F = [&]() { return reinterpret_cast<float*>(arena.AllocBytes(f32[fi++] * sizeof(float) + 16)); };
    size_t ii = 0;
    auto I = [&]() { return reinterpret_cast<int*>(arena.AllocBytes(i32[ii++] * sizeof(int) + 16)); };
    ctx_taps = F(); ctx_proj = F(); ctx_hidden = F(); ctx_k = F(); ctx_v = F();
    res = F(); h = F(); y = F(); m = F(); cp = F(); mp = F();
    q = F(); kb = F(); vb = F(); att = F();
    gate = F(); up = F(); hid = F();
    logits = F(); tmp_vals = F();
    unary = F(); hproj = F(); lattice = F(); qrows = F();
    tokens = I(); tmp_ids = I(); cand = I(); path = I(); out_tokens = I();
    commit_src_row = I(); commit_dst_slot = I(); commit_dst_pos = I();
  }
};

// The target pieces the drafter shares: embed_norm(embed_tokens(id)) and the (unsoftcapped) unembed.
struct DFlashTargetHead {
  bool quant_embed = false;
  int embed_k = 0;
  int embed_groups = 0;
  const uint16_t* embed_trellis = nullptr;
  const float* embed_signs = nullptr;
  const float* dense_embed = nullptr;
  const float* embed_norm = nullptr;
  float eps = 0.0f;
  Inkling2LinearRef unembed;
};

inline DFlashTargetHead DFlashTargetHeadFrom(const Inkling2DeviceWeights& t) {
  DFlashTargetHead h;
  h.quant_embed = t.quant_embed;
  h.embed_k = t.embed_k;
  h.embed_groups = t.embed_groups;
  h.embed_trellis = t.embed_trellis;
  h.embed_signs = t.embed_signs;
  h.dense_embed = t.dense_embed;
  h.embed_norm = t.embed_norm;
  h.eps = t.geom.rms_norm_eps;
  h.unembed = t.unembed;
  return h;
}

struct DFlashProposeOptions {
  float temperature = 0.0f;              // <= 0: greedy walk
  uint64_t seed = 0;
  int max_tokens = kDFlashRtMaxBlock - 1;  // clamped to Proposals()
  std::vector<float>* q_rows = nullptr;  // out [Proposals(), K]: the walk distribution of each slot
  std::vector<int>* cand_ids = nullptr;  // out [Proposals(), K]
  std::vector<float>* hidden = nullptr;  // out [Proposals(), D]: final-norm proposal rows (tests, audits)
};

// Defined in engine/model/inkling2/gpu_kernels_tu.hip.
void CommitDFlashContextTu(const Inkling2DFlashDeviceWeights& w, const float* d_taps, int n, int pos0,
                           Inkling2DFlashDeviceState& st, Inkling2DFlashDeviceWorkspace& ws, hipStream_t stream);
void ScatterDFlashTapsSlotsTu(const float* d_src_taps, const std::vector<float*>& dst_rows, int feat_width,
                              hipStream_t stream);
std::vector<int> ProposeDFlashBlockTu(const Inkling2DFlashDeviceWeights& w, const DFlashTargetHead& head,
                                      Inkling2DeviceWorkspace* target_ws, const Inkling2DFlashDeviceState& st,
                                      Inkling2DFlashDeviceWorkspace& ws, int anchor_token, int pos,
                                      const DFlashProposeOptions& opt, hipStream_t stream);

struct DFlashBatchSlotReq {
  const Inkling2DFlashDeviceState* state = nullptr;
  int anchor_token = 0;
  int pos = 0;
  float temperature = 0.0f;
  uint64_t seed = 0;
  int max_tokens = kDFlashRtMaxBlock - 1;
};

struct DFlashBatchCommitReq {
  Inkling2DFlashDeviceState* state = nullptr;
  int src_row0 = 0;
  int pos0 = 0;
  int count = 0;
};

std::vector<std::vector<int>> ProposeDFlashBatchTu(
    const Inkling2DFlashDeviceWeights& w, const DFlashTargetHead& head,
    Inkling2DeviceWorkspace* target_ws, const std::vector<DFlashBatchSlotReq>& reqs,
    Inkling2DFlashDeviceWorkspace& ws, hipStream_t stream);

void CommitDFlashContextBatchTu(
    const Inkling2DFlashDeviceWeights& w, const float* d_src_taps,
    const std::vector<DFlashBatchCommitReq>& reqs,
    Inkling2DFlashDeviceWorkspace& ws, hipStream_t stream);

}  // namespace crucible::inkling2
