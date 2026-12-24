// Standalone gfx1151 HIP plugin backend for libcrucible_glm5next.so (crucible_plugin_v1 family "glm5next").
// Links independently of engine/engine.hip (zero changes to Flash-Next, Qwen4, or Inkling 2 binaries).
// Streams real EXL3 mul1 (K=2..8 + half-integer K2.5/K3.5 routed experts) and dense checkpoints into 3 GPU arenas,
// runs the full multimodal text + vision + 1-layer MTP speculative runtime, and serves live batch-v1 streaming.
#ifndef MODULAR_BUILD
#define MODULAR_BUILD 1
#endif
#ifndef MODULAR_SKIP_SHARED_GLOBALS
#define MODULAR_SKIP_SHARED_GLOBALS 1
#endif
#define MODULAR_ABLATION_INPLACE_DECL_ONLY 1

#include "../gfx1151/runtime_memory_policy.h"
#include "../layers/ablation_inplace_device.h"
#include "../layers/moe_routing_config.h"
#include "../layers/numerics.h"
#include "../model/glm5next/gpu_state.h"
#include "../model/glm5next/gpu_weights.h"
#include "glm5next_reserved_frontiers.h"
#include "../runtime/batch_admission.h"
#include "../runtime/draft_policy.h"
#include "../runtime/prefill_checkpoints.h"
#include "../runtime/sampling_topk_gpu.h"
#include "../serve/batch_conversation_cache.h"
#include "glm5next_backend.h"
#include "glm5next_drafting.h"
#include "glm5next_paged_kv.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace crucible::glm5next {

struct Glm5NextMtpWarmSlot {
  Glm5NextDeviceState* state = nullptr;
  const float* d_prev_hidden = nullptr;
  const float* d_trunk_hidden = nullptr;
  std::vector<int> tokens;
  int anchor_token = -1;
  int mtp_pos0 = 0;
  bool set_exact_watermark = true;
};

std::vector<float> RunGlm5NextForwardTu(const Glm5NextDeviceWeights& dw, const std::vector<int>& tokens,
                                        const std::vector<float>* image_embeds, const std::vector<int>* image_slot_map,
                                        Glm5NextDeviceState& st, Glm5NextDeviceWorkspace& ws, bool last_row_only,
                                        bool warm_mtp, hipStream_t stream,
                                        const Glm5NextKdaRollbackBuffer* verify_snap = nullptr,
                                        crucible::FamilyAblationPass abl = {});

std::vector<int> RunGlm5NextForwardArgmaxTu(const Glm5NextDeviceWeights& dw, const std::vector<int>& tokens,
                                            const std::vector<float>* image_embeds,
                                            const std::vector<int>* image_slot_map, Glm5NextDeviceState& st,
                                            Glm5NextDeviceWorkspace& ws, bool last_row_only, bool warm_mtp,
                                            hipStream_t stream,
                                            const Glm5NextKdaRollbackBuffer* verify_snap = nullptr,
                                            crucible::FamilyAblationPass abl = {});

std::vector<float> RunGlm5NextBatchedDecodeTu(const Glm5NextDeviceWeights& dw,
                                              const std::vector<Glm5NextDeviceState*>& states,
                                              const std::vector<int>& tokens, Glm5NextDeviceWorkspace& ws,
                                              bool warm_mtp, hipStream_t stream,
                                              crucible::FamilyAblationPass abl = {});

std::vector<int> RunGlm5NextBatchedDecodeArgmaxTu(const Glm5NextDeviceWeights& dw,
                                                  const std::vector<Glm5NextDeviceState*>& states,
                                                  const std::vector<int>& tokens, Glm5NextDeviceWorkspace& ws,
                                                  bool warm_mtp, hipStream_t stream,
                                                  crucible::FamilyAblationPass abl = {});

std::vector<float> RunGlm5NextBatchedVerifyTu(
    const Glm5NextDeviceWeights& dw, const std::vector<Glm5NextDeviceState*>& states,
    const std::vector<std::vector<int>>& tokens_per_slot,
    const std::vector<const Glm5NextKdaRollbackBuffer*>& verify_snaps, Glm5NextDeviceWorkspace& ws,
    hipStream_t stream, crucible::FamilyAblationPass abl = {});

std::vector<int> RunGlm5NextBatchedVerifyArgmaxTu(
    const Glm5NextDeviceWeights& dw, const std::vector<Glm5NextDeviceState*>& states,
    const std::vector<std::vector<int>>& tokens_per_slot,
    const std::vector<const Glm5NextKdaRollbackBuffer*>& verify_snaps, Glm5NextDeviceWorkspace& ws,
    hipStream_t stream, crucible::FamilyAblationPass abl = {});

std::vector<float> RunGlm5NextVisionTu(const Glm5NextDeviceWeights& dw, const float* h_pixels_cthw, int grid_h,
                                       int grid_w, Glm5NextDeviceWorkspace& ws, hipStream_t stream);

Glm5NextMtpDraftResult RunGlm5NextMtpDraftTu(const Glm5NextDeviceWeights& dw, Glm5NextDeviceState& st,
                                            int anchor_token, Glm5NextDeviceWorkspace& ws, hipStream_t stream);

std::vector<int> RunGlm5NextMtpDraftChainTu(const Glm5NextDeviceWeights& dw, Glm5NextDeviceState& st,
                                            int anchor_token, int max_drafts, Glm5NextDeviceWorkspace& ws,
                                            hipStream_t stream);

Glm5NextMtpDraftChainResult RunGlm5NextMtpDraftChainProbsTu(const Glm5NextDeviceWeights& dw, Glm5NextDeviceState& st,
                                                            int anchor_token, int max_drafts,
                                                            Glm5NextDeviceWorkspace& ws, bool compute_probs,
                                                            hipStream_t stream, DraftSelector* selector,
                                                            const float* early_stop_floors = nullptr);

std::vector<std::vector<int>> RunGlm5NextMtpDraftBatchChainTu(
    const Glm5NextDeviceWeights& dw, const std::vector<Glm5NextDeviceState*>& states,
    const std::vector<int>& anchor_tokens, int max_drafts, Glm5NextDeviceWorkspace& ws, hipStream_t stream);

Glm5NextMtpDraftBatchChainResult RunGlm5NextMtpDraftBatchChainProbsTu(
    const Glm5NextDeviceWeights& dw, const std::vector<Glm5NextDeviceState*>& states,
    const std::vector<int>& anchor_tokens, int max_drafts, Glm5NextDeviceWorkspace& ws, bool compute_probs,
    hipStream_t stream, DraftSelectors selectors);

void RunGlm5NextWarmAcceptedMtpTu(const Glm5NextDeviceWeights& dw, Glm5NextDeviceState& st, int accepted_tok,
                                  int mtp_pos, Glm5NextDeviceWorkspace& ws, hipStream_t stream);

void RunGlm5NextWarmAcceptedMtpBatchTu(const Glm5NextDeviceWeights& dw, Glm5NextDeviceState& st,
                                       const int* accepted_toks, int count, int mtp_pos0,
                                       Glm5NextDeviceWorkspace& ws, hipStream_t stream, int anchor_tok,
                                       int trunk_row_offset = 0);

void RunGlm5NextWarmAcceptedMtpMultiSlotTu(const Glm5NextDeviceWeights& dw,
                                           const std::vector<Glm5NextMtpWarmSlot>& slots, Glm5NextDeviceWorkspace& ws,
                                           hipStream_t stream, bool sync_stream = false);

void RunGlm5NextWarmMtpFromLastHiddenTu(const Glm5NextDeviceWeights& dw, Glm5NextDeviceState& st, int next_tok,
                                       int mtp_pos, Glm5NextDeviceWorkspace& ws, hipStream_t stream);

void RunGlm5NextRestoreVerifyStepTu(const Glm5NextKdaRollbackBuffer& rb, int step_idx, Glm5NextDeviceState& st,
                                   const float* trunk_h_at_step, hipStream_t stream);

void RunGlm5NextInitDraftHeadQ2Tu(Glm5NextDeviceWeights& dw, size_t host_free, hipStream_t stream);

void RunGlm5NextCopyKvPageRowsTu(const Glm5NextUnifiedKvSlab& slab, int32_t dst_pid, int dst_slot,
                                 int32_t src_pid, int src_slot, int row_count, bool include_mtp,
                                 hipStream_t stream);

void RunGlm5NextSerializeKvPageTu(const Glm5NextUnifiedKvSlab& slab, int32_t gpu_pid, uint8_t* flat_dev_buf,
                                  bool load_from_flat, hipStream_t stream);

const void* Glm5NextKernelTableAnchor() noexcept;

}  // namespace crucible::glm5next

namespace crucible::ffi {
namespace {

struct Glm5NextGpuLogitView {
  std::vector<float> host_logits;
  const float* gpu_logits = nullptr;
  std::vector<int> gpu_row_indices;
  std::vector<uint64_t> row_request_ids;

  void Clear() noexcept {
    host_logits.clear();
    gpu_logits = nullptr;
    gpu_row_indices.clear();
    row_request_ids.clear();
  }
  void SetHost(std::vector<float> h, std::vector<uint64_t> req_ids = {}) {
    gpu_logits = nullptr;
    gpu_row_indices.clear();
    host_logits = std::move(h);
    row_request_ids = std::move(req_ids);
  }
  void SetGpu(const float* d_ptr, std::vector<int> rows, std::vector<uint64_t> req_ids = {}) {
    host_logits.clear();
    gpu_logits = d_ptr;
    gpu_row_indices = std::move(rows);
    row_request_ids = std::move(req_ids);
  }
  size_t RowCount(size_t vocab) const noexcept {
    if (!host_logits.empty()) return (vocab > 0) ? (host_logits.size() / vocab) : 0u;
    if (gpu_logits != nullptr) return gpu_row_indices.size();
    return 0u;
  }
  void CopyRows(size_t first, size_t rows, size_t vocab, float* dst) const {
    if (!host_logits.empty()) {
      std::copy_n(host_logits.data() + first * vocab, rows * vocab, dst);
      return;
    }
    for (size_t r = 0; r < rows; ++r) {
      const size_t row = size_t(gpu_row_indices.at(first + r));
      HIP_OK(hipMemcpy(dst + r * vocab, gpu_logits + row * vocab, vocab * sizeof(float), hipMemcpyDeviceToHost));
    }
  }
  void ClearIfGpu(const float* d_ptr) noexcept {
    if (gpu_logits == d_ptr) {
      gpu_logits = nullptr;
      gpu_row_indices.clear();
      row_request_ids.clear();
    }
  }
};

std::string BuildGlm5NextSpillIdentity(const std::string& checkpoint_dir,
                                       const crucible::glm5next::Glm5NextConfig& cfg, bool mtp_enabled,
                                       bool vision_enabled, const std::optional<crucible::FamilyDeviceAblation>& abl) {
  crucible::Sha256 sha;
  auto feed = [&](std::string_view sv) {
    sha.Update(reinterpret_cast<const uint8_t*>(sv.data()), sv.size());
    const uint8_t sep = 0x1Fu;
    sha.Update(&sep, 1);
  };
  feed("glm5next-spill-v1");
  namespace fs = std::filesystem;
  const fs::path ckpt(checkpoint_dir);
  std::ifstream cfg_in(ckpt / "config.json", std::ios::binary);
  if (cfg_in) {
    std::string cfg_bytes((std::istreambuf_iterator<char>(cfg_in)), std::istreambuf_iterator<char>());
    feed(cfg_bytes);
  } else {
    feed(ckpt.filename().string());
  }
  std::error_code ec;
  const auto idx_path = ckpt / "model.safetensors.index.json";
  const auto idx_sz = fs::file_size(idx_path, ec);
  if (!ec) {
    feed(std::to_string(idx_sz));
    const auto mtime = fs::last_write_time(idx_path, ec).time_since_epoch().count();
    if (!ec) feed(std::to_string(mtime));
  }
  feed(crucible::NumericsExact() ? "exact=1" : "exact=0");
  feed(mtp_enabled ? "mtp=1" : "mtp=0");
  feed(vision_enabled ? "vision=1" : "vision=0");
  feed("topk=" + std::to_string(cfg.geom.num_experts_per_tok));
  feed(cfg.geom.moe_alpha_norm ? "alpha=1" : "alpha=0");
  if (abl.has_value()) {
    feed(abl->request_mode ? "abl=request" : "abl=global");
    feed(abl->sha256);
  } else {
    feed("abl=none");
  }
  const auto digest = sha.Digest();
  static constexpr char kHex[] = "0123456789abcdef";
  std::string hex;
  hex.reserve(64);
  for (uint8_t b : digest) {
    hex.push_back(kHex[b >> 4]);
    hex.push_back(kHex[b & 0x0Fu]);
  }
  return hex;
}

StateTenant EffectiveGlm5NextTenant(const OpenRequest& req, bool mtp_enabled) {
  StateTenant t = crucible::PhaseTenant(req.tenant, req.phases);
  if (req.ablate) t = crucible::AblatedTenant(t);
  if (mtp_enabled && req.spec == 0) {
    // Domain-separate non-MTP requests so spec==0 pays zero MTP warming cost and never collides with spec>0 pages.
    static constexpr char kNoMtpTag[] = "crucible-glm5next-nomtp-v1";
    crucible::Sha256 sha;
    sha.Update(reinterpret_cast<const uint8_t*>(kNoMtpTag), sizeof(kNoMtpTag) - 1);
    sha.Update(t.data(), t.size());
    t = sha.Digest();
  }
  return t;
}

class Glm5NextGpuPagedStorage final : public glm5next::Glm5NextPagedStorage {
 public:
  Glm5NextGpuPagedStorage(const crucible::glm5next::Glm5NextConfig& cfg, const std::vector<int>& slot_contexts,
                          int pages_per_segment, int initial_segments, int max_segments)
      : slab_(cfg, pages_per_segment, max_segments, static_cast<int>(slot_contexts.size())),
        slot_busy_(slot_contexts.size(), false) {
    for (int seg = 0; seg < initial_segments; ++seg) {
      if (!slab_.TryAllocateSegment(seg)) {
        throw std::bad_alloc();
      }
    }
    slots_.reserve(slot_contexts.size());
    for (size_t s = 0; s < slot_contexts.size(); ++s) {
      slots_.push_back(std::make_unique<crucible::glm5next::Glm5NextDeviceState>(
          cfg, slot_contexts[s], &slab_, static_cast<int>(s)));
    }
  }

  int AcquireFreeSlot(int req_ctx) noexcept {
    int best = -1;
    int best_ctx = std::numeric_limits<int>::max();
    for (size_t s = 0; s < slots_.size(); ++s) {
      if (slot_busy_[s]) continue;
      const int c = slots_[s]->max_ctx;
      if (c >= req_ctx && c < best_ctx) {
        best = static_cast<int>(s);
        best_ctx = c;
      }
    }
    if (best >= 0) slot_busy_[static_cast<size_t>(best)] = true;
    return best;
  }

  void ReleaseSlot(int s) noexcept {
    if (s >= 0 && static_cast<size_t>(s) < slot_busy_.size()) {
      slot_busy_[static_cast<size_t>(s)] = false;
    }
  }

  crucible::glm5next::Glm5NextDeviceState& SlotState(int s) { return *slots_.at(static_cast<size_t>(s)); }
  const crucible::glm5next::Glm5NextDeviceState& SlotState(int s) const { return *slots_.at(static_cast<size_t>(s)); }
  const crucible::glm5next::Glm5NextUnifiedKvSlab& Slab() const noexcept { return slab_; }
  size_t FixedSlotsBytes() const noexcept {
    size_t total = slab_.overflow_bytes + slab_.geom.page_payload_bytes;
    for (const auto& s : slots_) total += s->total_bytes;
    return total;
  }

  bool TryAllocateSegment(uint32_t seg_id) override { return slab_.TryAllocateSegment(static_cast<int>(seg_id)); }
  void FreeSegment(uint32_t seg_id) override { slab_.FreeSegment(static_cast<int>(seg_id)); }
  void Synchronize() override { HIP_OK(hipDeviceSynchronize()); }

  void BindSlotPages(int slot_idx, std::span<const int32_t> pool_pages) override {
    if (slot_idx < 0 || static_cast<size_t>(slot_idx) >= slots_.size()) return;
    slots_[static_cast<size_t>(slot_idx)]->BindPages(pool_pages, nullptr);
  }

  void CopyPageRows(int32_t dst_pool_pid, int dst_slot, int32_t src_pool_pid, int src_slot, int count,
                    bool include_mtp) override {
    if (count <= 0) return;
    const uint32_t pps = static_cast<uint32_t>(slab_.pages_per_segment);
    const int32_t d_pid = crucible::glm5next::EncodeGlm5NextGpuPageId(dst_pool_pid, pps);
    const int32_t s_pid = crucible::glm5next::EncodeGlm5NextGpuPageId(src_pool_pid, pps);
    crucible::glm5next::RunGlm5NextCopyKvPageRowsTu(slab_, d_pid, dst_slot, s_pid, src_slot, count, include_mtp,
                                                    nullptr);
    HIP_OK(hipStreamSynchronize(nullptr));
  }

  void CopyOverflowToPage(int slot_idx, int32_t dst_pool_pid, int rows, bool include_mtp) override {
    if (rows <= 0) return;
    const uint32_t pps = static_cast<uint32_t>(slab_.pages_per_segment);
    const int32_t d_pid = crucible::glm5next::EncodeGlm5NextGpuPageId(dst_pool_pid, pps);
    const int32_t s_pid = crucible::glm5next::Glm5NextOverflowGpuPageId(slot_idx);
    crucible::glm5next::RunGlm5NextCopyKvPageRowsTu(slab_, d_pid, 0, s_pid, 0, rows, include_mtp, nullptr);
    HIP_OK(hipStreamSynchronize(nullptr));
  }

  void ExtractKvPage(int32_t pool_pid, uint8_t* dst_host) override {
    const uint32_t pps = static_cast<uint32_t>(slab_.pages_per_segment);
    const int32_t pid = crucible::glm5next::EncodeGlm5NextGpuPageId(pool_pid, pps);
    crucible::glm5next::RunGlm5NextSerializeKvPageTu(slab_, pid, slab_.stage_page_dev, /*load_from_flat=*/false,
                                                    nullptr);
    HIP_OK(hipMemcpy(dst_host, slab_.stage_page_dev, slab_.geom.page_payload_bytes, hipMemcpyDeviceToHost));
  }

  void RestoreKvPage(int32_t pool_pid, const uint8_t* src_host) override {
    const uint32_t pps = static_cast<uint32_t>(slab_.pages_per_segment);
    const int32_t pid = crucible::glm5next::EncodeGlm5NextGpuPageId(pool_pid, pps);
    HIP_OK(hipMemcpy(slab_.stage_page_dev, src_host, slab_.geom.page_payload_bytes, hipMemcpyHostToDevice));
    crucible::glm5next::RunGlm5NextSerializeKvPageTu(slab_, pid, slab_.stage_page_dev, /*load_from_flat=*/true,
                                                    nullptr);
    HIP_OK(hipStreamSynchronize(nullptr));
  }

  void ExtractKdaCheckpoint(int slot_idx, uint8_t* dst_host) override {
    slots_.at(static_cast<size_t>(slot_idx))
        ->TransferKdaCheckpoint(dst_host, slab_.geom.kda_checkpoint_bytes, /*restore=*/false, nullptr);
  }

  void RestoreKdaCheckpoint(int slot_idx, const uint8_t* src_host) override {
    slots_.at(static_cast<size_t>(slot_idx))
        ->TransferKdaCheckpoint(const_cast<uint8_t*>(src_host), slab_.geom.kda_checkpoint_bytes, /*restore=*/true,
                                nullptr);
  }

  void TransferPartialTail(int slot_idx, int page_idx, int rem, uint8_t* host_buf, bool restore,
                           bool include_mtp) override {
    if (rem <= 0 || rem >= static_cast<int>(crucible::glm5next::kGlm5NextKvPageTokens) || !host_buf) return;
    const auto& st = *slots_.at(static_cast<size_t>(slot_idx));
    if (page_idx < 0 || static_cast<size_t>(page_idx) >= st.host_page_ids.size()) return;
    const uint32_t pid = static_cast<uint32_t>(st.host_page_ids[static_cast<size_t>(page_idx)]);
    const uint32_t seg = pid >> crucible::glm5next::kGlm5NextKvSegShift;
    const uint32_t loc = pid & crucible::glm5next::kGlm5NextKvSegMask;
    const size_t tok0 = static_cast<size_t>(loc) << crucible::glm5next::kGlm5NextKvPageShift;
    const auto& g = slab_.cfg.geom;
    const size_t r = static_cast<size_t>(rem);
    const size_t blks = crucible::glm5next::CeilDiv(r, static_cast<size_t>(g.index_kpool));
    const size_t fp8_b = r * static_cast<size_t>(g.kv_lora_rank);
    const size_t sc_b = r * sizeof(float);
    const size_t kp_b = blks * static_cast<size_t>(g.index_head_dim) * sizeof(uint16_t);
    const hipMemcpyKind kind = restore ? hipMemcpyHostToDevice : hipMemcpyDeviceToHost;

    size_t off = 0;
    auto xfer = [&](void* dev, size_t sz) {
      if (sz == 0) return;
      if (restore) HIP_OK(hipMemcpyAsync(dev, host_buf + off, sz, kind, nullptr));
      else HIP_OK(hipMemcpyAsync(host_buf + off, dev, sz, kind, nullptr));
      off += sz;
    };

    for (int l = 0; l < slab_.num_mla; ++l) {
      xfer(slab_.host_tables.mla_fp8[l][seg] + tok0 * static_cast<size_t>(g.kv_lora_rank), fp8_b);
      xfer(slab_.host_tables.mla_scale[l][seg] + tok0, sc_b);
      if (kp_b > 0 && slab_.host_tables.mla_kpool[l][seg]) {
        const size_t blk0 = static_cast<size_t>(loc) * static_cast<size_t>(slab_.kpool_blocks_per_page);
        xfer(slab_.host_tables.mla_kpool[l][seg] + blk0 * static_cast<size_t>(g.index_head_dim), kp_b);
      }
    }
    if (include_mtp && slab_.num_mtp > 0) {
      const size_t mtp_start = (page_idx == 0) ? 1u : 0u;
      const size_t mtp_rows = (page_idx == 0) ? (r > 0 ? r - 1u : 0u) : r;
      const size_t mtp_blk_start = (page_idx == 0) ? 1u : 0u;
      const size_t mtp_blks =
          slab_.has_mtp_kpool
              ? (page_idx == 0
                     ? std::min(size_t(slab_.kpool_blocks_per_page > 0 ? slab_.kpool_blocks_per_page - 1 : 0),
                                crucible::glm5next::CeilDiv(mtp_rows, static_cast<size_t>(g.index_kpool)))
                     : std::min(size_t(slab_.kpool_blocks_per_page),
                                size_t(1) + (r > 1u ? crucible::glm5next::CeilDiv(r - 1u, static_cast<size_t>(g.index_kpool))
                                                    : 0u)))
              : 0u;
      const size_t m_fp8_b = mtp_rows * static_cast<size_t>(g.kv_lora_rank);
      const size_t m_sc_b = mtp_rows * sizeof(float);
      const size_t m_kp_b = mtp_blks * static_cast<size_t>(g.index_head_dim) * sizeof(uint16_t);
      for (int m = 0; m < slab_.num_mtp; ++m) {
        xfer(slab_.host_tables.mtp_fp8[m][seg] + (tok0 + mtp_start) * static_cast<size_t>(g.kv_lora_rank), m_fp8_b);
        xfer(slab_.host_tables.mtp_scale[m][seg] + (tok0 + mtp_start), m_sc_b);
        if (m_kp_b > 0 && slab_.host_tables.mtp_kpool[m][seg]) {
          const size_t blk0 =
              static_cast<size_t>(loc) * static_cast<size_t>(slab_.kpool_blocks_per_page) + mtp_blk_start;
          xfer(slab_.host_tables.mtp_kpool[m][seg] + blk0 * static_cast<size_t>(g.index_head_dim), m_kp_b);
        }
      }
    }
    HIP_OK(hipStreamSynchronize(nullptr));
  }

 private:
  crucible::glm5next::Glm5NextUnifiedKvSlab slab_;
  std::vector<std::unique_ptr<crucible::glm5next::Glm5NextDeviceState>> slots_;
  std::vector<bool> slot_busy_;
};

struct Glm5NextGpuRequest {
  StateTenant eff_tenant{};
  uint64_t id = 0;
  uint64_t slot_generation = 0;
  uint64_t pool_seq_id = 0;
  int slot_idx = -1;
  OpenRequest req;
  glm5next::SamplingState sampling_opts;
  glm5next::SharedRows shared_rows;
  crucible::sampling::PenaltyHistory penalties;
  crucible::glm5next::Glm5NextDeviceState* state = nullptr;
  crucible::glm5next::Glm5NextAdaptiveDraftState adaptive_draft;
  glm5next::DraftFeedback draft_feedback;
  std::vector<glm5next::Glm5NextImageInput> images;
  std::vector<ImageSpanDesc> image_spans;
  std::vector<int> image_cache_key;  // Empty when images.empty() for zero text-only overhead.
  std::vector<glm5next::Glm5NextCachedImageMeta> image_meta;
  std::vector<glm5next::Glm5NextStagedImage> staged_images;
  std::vector<glm5next::Glm5NextEncodedImageSpan> encoded_spans;
  std::vector<uint8_t> encoded_image_flags;
  std::vector<int> committed_tokens;  // Cache-key tokens committed in KV (size == state->pos after prefill).
  std::optional<LookupIndex> history;

  crucible::glm5next::Glm5NextDeviceState& State() noexcept { return *state; }
  const crucible::glm5next::Glm5NextDeviceState& State() const noexcept { return *state; }

  std::span<const int> CacheKey() const noexcept {
    return image_cache_key.empty() ? std::span<const int>(req.ids) : std::span<const int>(image_cache_key);
  }

  void ClearImageBuffers() noexcept {
    staged_images.clear();
    encoded_spans.clear();
    encoded_image_flags.clear();
  }

  // Never put unverified proposals in the suffix index. Plain steps, mixed batches
  // and speculative steps all append through this function.
  void Record(int token, const crucible::glm5next::Glm5NextGeometry& geom) {
    last_token = token;
    sampling_opts.Record(token);
    shared_rows.Note(sampling_opts, geom, size_t(NextPosition()));
    ++generated;
    if (history) history->Append({&token, 1});
  }

  std::vector<int> CopyDraft(int limit, const crucible::glm5next::Glm5NextConfig& cfg) const {
    if (!history || limit < 2) return {};
    auto copy = history->StackedDraft(std::min(req.lookup, limit));
    for (size_t i = 0; i < copy.size(); ++i) {
      const int token = copy[i];
      if ((req.default_stop && glm5next::IsGlm5NextEos(cfg, token)) ||
          std::find(req.stop_ids.begin(), req.stop_ids.end(), token) != req.stop_ids.end()) {
        copy.resize(i);
        break;
      }
    }
    return copy;
  }
  int generated = 0;
  int last_token = 0;
  bool prefill_started = false;
  bool prefilled = false;
  bool can_cache = true;
  bool warm_mtp = false;
  double open_time_s = 0.0;
  double prefill_seconds = 0.0;
  double decode_seconds = 0.0;
  bool has_draft = false;
  int64_t draft_proposed = 0;
  int64_t draft_accepted = 0;
  int64_t draft_steps = 0;

  int cached_tokens = 0;
  size_t cache_bytes = 0, device_bytes = 0, checkpoint_bytes = 0;
  double capture_seconds = 0, restore_seconds = 0;

  uint64_t NextPosition() const { return uint64_t(req.ids.size()) + uint64_t(generated); }

  std::unique_ptr<glm5next::DraftSampler> NewSampler(int k_draft) {
    if (sampling_opts.base.temperature <= 0 && !sampling_opts.phases.HasSampling()) return nullptr;
    auto sampler = std::make_unique<glm5next::DraftSampler>(sampling_opts, penalties, NextPosition(), draft_feedback,
                                                           size_t(k_draft));
    if (!sampler->Enabled()) return nullptr;
    return sampler;
  }

  glm5next::VerifiedDraft Verify(std::span<const int> drafts, int offset, int vocab,
                                std::span<const int> greedy, std::span<const float> logits,
                                sampling::CandidateRows& candidates, bool copied, auto stop) {
    const glm5next::TargetRows rows{size_t(offset), vocab, greedy, logits, candidates};
    auto result = rows.Verify(drafts, req.max_tokens - generated, penalties, sampling_opts, NextPosition(), stop);
    if (!copied) draft_feedback.Observe(drafts, result.emitted);
    return result;
  }

  void SetDoneMetrics(Event& event) const {
    event.prefill_seconds = prefill_seconds;
    event.decode_seconds = decode_seconds;
    event.cached_tokens = cached_tokens;
    event.cache_bytes = cache_bytes;
    event.slot_device_bytes = device_bytes;
    event.slot_checkpoint_bytes = checkpoint_bytes;
    event.capture_seconds = capture_seconds;
    event.restore_seconds = restore_seconds;
  }

  Glm5NextGpuRequest(uint64_t req_id, uint64_t gen, uint64_t seq_id, int slot, StateTenant tenant, OpenRequest r,
                     const crucible::glm5next::Glm5NextConfig& cfg, crucible::glm5next::Glm5NextDeviceState* st,
                     bool mtp_on)
      : eff_tenant(tenant),
        id(req_id),
        slot_generation(gen),
        pool_seq_id(seq_id),
        slot_idx(slot),
        req(std::move(r)),
        sampling_opts(glm5next::SamplingOptionsFromRequest(req), req.phases),
        penalties(crucible::sampling::RequestPenalties(req.ids, sampling_opts.base, req.phases, cfg.geom.vocab_size)),
        state(st),
        can_cache(req.cache_control != "bypass"),
        warm_mtp(mtp_on && req.spec > 0),
        open_time_s(glm5next::SteadyNowSeconds()) {
    if (req.spec > 0 && req.lookup > 1) {
      history.emplace(req.lookup_min);
      history->Append(req.ids);
    }
  }
};

class Glm5NextGpuSession final : public glm5next::Glm5NextSessionBase {
 public:
  static std::vector<std::unique_ptr<crucible::glm5next::Glm5NextKdaRollbackBuffer>> MakeConcRollbacks(
      const crucible::glm5next::Glm5NextConfig& cfg, int slots, bool enabled) {
    std::vector<std::unique_ptr<crucible::glm5next::Glm5NextKdaRollbackBuffer>> out;
    if (!enabled || slots <= 1) return out;
    out.reserve(static_cast<size_t>(slots - 1));
    for (int i = 1; i < slots; ++i) {
      out.push_back(std::make_unique<crucible::glm5next::Glm5NextKdaRollbackBuffer>(cfg));
    }
    return out;
  }

  Glm5NextGpuSession(const crucible::glm5next::Glm5NextDeviceWeights& dw, int slots, int context, int prefill_rows,
                     bool mtp_enabled, Glm5NextGpuLogitView* logit_view, const SessionConfig& settings,
                     const crucible::FamilyDeviceAblation* abl = nullptr, std::string spill_identity = {})
      : Glm5NextSessionBase(slots, settings),
        dw_(dw),
        abl_(abl),
        ws_(dw.cfg, crucible::glm5next::Glm5NextWorkspaceRows(slots, prefill_rows), context, dw.max_kda_rank,
            crucible::glm5next::Glm5NextLogitRows(slots)),
        rollback_(mtp_enabled && !dw.mtp_layers.empty() ?
                      std::make_unique<crucible::glm5next::Glm5NextKdaRollbackBuffer>(dw.cfg) : nullptr),
        conc_rollbacks_(MakeConcRollbacks(dw.cfg, slots, mtp_enabled && !dw.mtp_layers.empty())),
        info_{slots, context, prefill_rows},
        mtp_enabled_(mtp_enabled && !dw.mtp_layers.empty()),
        prefill_checkpoint_interval_(settings.prefill_checkpoint_interval),
        logit_view_(logit_view) {
    try {
      crucible::CheckPrefillCheckpointInterval(prefill_checkpoint_interval_, crucible::NumericsExact());
    } catch (const std::invalid_argument& e) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, std::string("glm5next gpu session: ") + e.what());
    }
    const std::vector<int> slot_ctxs =
        settings.slot_contexts.empty() ? std::vector<int>(static_cast<size_t>(slots), context) : settings.slot_contexts;
    const auto geom = crucible::glm5next::ComputeGlm5NextPagedKvGeometry(dw.cfg);

    uint32_t pps = crucible::glm5next::kGlm5NextKvDefaultPagesPerSegment;
    uint32_t min_segs = crucible::glm5next::kGlm5NextKvDefaultMinSegments;
    uint32_t max_segs = crucible::glm5next::kGlm5NextKvDefaultMinSegments;
    if (settings.kv_pages_per_segment > 0) {
      pps = std::clamp<uint32_t>(settings.kv_pages_per_segment, 1u, crucible::glm5next::kGlm5NextKvMaxPagesPerSeg);
    } else if (settings.kv_pool_pages > 0) {
      pps = std::clamp<uint32_t>(settings.kv_pool_pages, 1u, crucible::glm5next::kGlm5NextKvMaxPagesPerSeg);
    }

    const uint64_t seg_bytes = std::max<uint64_t>(1u, geom.SegmentAllocBytes(pps));
    const uint64_t reserve_bytes = uint64_t(std::max(1024, settings.host_reserve_mib)) << 20;
    const uint64_t fixed_est = uint64_t(slots) * geom.fixed_slot_bytes +
                               uint64_t(slots) * geom.page_payload_bytes + geom.page_payload_bytes;
    const uint64_t avail_now = AvailableHostMemoryForStart().value_or(0);
    const uint64_t headroom = (avail_now > reserve_bytes + fixed_est) ? (avail_now - reserve_bytes - fixed_est) : 0u;
    const uint32_t fit_segs = static_cast<uint32_t>(
        std::min<uint64_t>(crucible::glm5next::kGlm5NextKvMaxSegments, headroom / seg_bytes));

    if (settings.kv_max_segments > 0) {
      max_segs = std::clamp<uint32_t>(settings.kv_max_segments, 1u, crucible::glm5next::kGlm5NextKvMaxSegments);
    } else if (settings.kv_pool_pages > 0 && settings.kv_pages_per_segment == 0) {
      max_segs = 1u;
    } else {
      max_segs = std::max<uint32_t>(1u, fit_segs);
    }
    if (settings.kv_min_segments > 0) {
      min_segs = std::clamp<uint32_t>(settings.kv_min_segments, 1u, max_segs);
    } else if (settings.kv_pool_pages > 0 && settings.kv_pages_per_segment == 0) {
      min_segs = 1u;
    } else {
      min_segs = std::min<uint32_t>(crucible::glm5next::kGlm5NextKvDefaultMinSegments, max_segs);
    }

    storage_ = std::make_unique<Glm5NextGpuPagedStorage>(dw.cfg, slot_ctxs, static_cast<int>(pps),
                                                         static_cast<int>(min_segs), static_cast<int>(max_segs));

    glm5next::Glm5NextPagedKvOptions kopts;
    kopts.pages_per_segment = pps;
    kopts.min_segments = min_segs;
    kopts.initial_segments = min_segs;
    kopts.max_segments = max_segs;
    kopts.max_slots = static_cast<uint32_t>(slots);
    kopts.reserve_bytes = reserve_bytes;
    kopts.cache_budget_bytes =
        settings.cache_mib > 0 ? (size_t(settings.cache_mib) << 20) : std::max<size_t>(size_t(512) << 20, 4u * geom.kda_checkpoint_bytes);
    kopts.idle_shrink_seconds = settings.kv_idle_shrink_seconds;
    kopts.cold_max_idle_seconds = settings.kv_cold_max_idle_seconds;
    kopts.mtp_enabled = mtp_enabled_;
    kopts.state_dir = settings.state_dir;
    kopts.state_disk_gib = settings.state_disk_gib;
    kopts.state_disk_write_gib_per_day = settings.state_disk_write_gib_per_day;
    kopts.state_disk_max_temp_c = settings.state_disk_max_temp_c;
    kopts.state_disk_write_delay_ms = settings.state_disk_write_delay_ms;
    kopts.spill_identity = std::move(spill_identity);
    const uint64_t checkpoint_budget_bytes = kopts.cache_budget_bytes;
    kv_mgr_ = std::make_unique<glm5next::Glm5NextPagedKvManager>(dw.cfg, *storage_, std::move(kopts));
    if (prefill_checkpoint_interval_ > 0) {
      const std::string budget_warn = crucible::FormatPrefillCheckpointBudgetWarning(
          "glm-5.3-flash", context, prefill_checkpoint_interval_, geom.kda_checkpoint_bytes, checkpoint_budget_bytes);
      if (!budget_warn.empty()) std::fprintf(stderr, "%s\n", budget_warn.c_str());
    }

    std::fprintf(stderr,
                 "glm5next unified kv pool: pps=%u segs=%u..%u seg_mib=%.2f fixed_slots_mib=%.2f spill=%s\n",
                 pps, min_segs, max_segs, double(seg_bytes) / double(1u << 20),
                 double(storage_->FixedSlotsBytes()) / double(1u << 20),
                 settings.state_dir.empty() ? "off" : "on");
  }

  ~Glm5NextGpuSession() override {
    if (logit_view_) logit_view_->ClearIfGpu(ws_.logits);
  }

  SessionInfo Info() const override { return info_; }
  bool Poisoned() const override { return poisoned_; }
  uint64_t VisionImagesEncoded() const noexcept override { return vision_images_encoded_; }

  void TickMaintenance() override {
    if (!kv_mgr_ || poisoned_) return;
    try {
      kv_mgr_->TickMaintenance();
    } catch (...) {
      poisoned_ = true;
      throw;
    }
  }

  std::string KvPoolReleaseJson(uint32_t target_segments) override {
    if (!kv_mgr_ || poisoned_) return {};
    try {
      return kv_mgr_->ReleaseSegmentsJson(target_segments);
    } catch (...) {
      poisoned_ = true;
      throw;
    }
  }

  std::string KvPoolStatusJson() override {
    if (!kv_mgr_ || poisoned_) return {};
    const double now_s = glm5next::SteadyNowSeconds();
    std::vector<glm5next::Glm5NextSessionTelemetryItem> items;
    items.reserve(requests_.size());
    for (const auto& [id, r] : requests_) {
      glm5next::Glm5NextSessionTelemetryItem item;
      item.request_id = id;
      item.pool_seq_id = r.pool_seq_id;
      item.state = r.prefilled ? "decode" : "prefill";
      item.prompt_tokens = r.req.ids.size();
      item.generated_tokens = static_cast<uint64_t>(r.generated);
      item.spilled_pages = 0;
      item.age_s = std::max(0.0, now_s - r.open_time_s);
      items.push_back(item);
    }
    return kv_mgr_->StatusJson("glm-5.3-flash", items, items.size());
  }

  // Legacy two-step multimodal attachment; production serve uses OpenWithImages atomically.
  void AttachImages(uint64_t id, std::vector<glm5next::Glm5NextImageInput> images) override {
    if (poisoned_) throw Failure(CRUCIBLE_E_POISONED, "glm5next GPU session: session is poisoned");
    auto it = requests_.find(id);
    if (it == requests_.end()) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "glm5next GPU session: unknown request id for AttachImages");
    }
    if (it->second.prefilled || it->second.prefill_started) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "glm5next GPU session: cannot attach images after prefill starts");
    }
    if (!it->second.images.empty()) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "glm5next GPU session: images already attached to request");
    }
    if (images.empty()) return;
    if (!dw_.vision.loaded) {
      throw Failure(CRUCIBLE_E_REFUSED, "glm5next GPU session: checkpoint has no loaded vision tower");
    }
    auto& r = it->second;
    try {
      glm5next::ValidateGlm5NextImages(images, r.req.ids, dw_.cfg);
    } catch (const std::exception& e) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, e.what());
    }

    std::vector<int> image_cache_key = glm5next::BuildGlm5NextCacheKey(r.req.ids, images, dw_.cfg.vision);
    std::vector<glm5next::Glm5NextCachedImageMeta> req_image_meta =
        glm5next::ExtractGlm5NextCachedImageMeta(images, dw_.cfg.vision, r.req.ids.size());
    const size_t planned_restored =
        kv_mgr_->PeekMatchLength(r.eff_tenant, image_cache_key, images, r.req.cache_control);

    std::vector<glm5next::Glm5NextStagedImage> staged_images(images.size());
    std::vector<glm5next::Glm5NextEncodedImageSpan> encoded_spans(images.size());
    std::vector<uint8_t> encoded_image_flags(images.size(), 0u);
    const auto need_encode = glm5next::Glm5NextImagesToEncode(images, dw_.cfg.vision, planned_restored);
    try {
      size_t staged_bytes = 0;
      for (size_t idx : need_encode) {
        const size_t nbytes = images[idx].Bytes();
        const bool keep_rgb = (staged_bytes + nbytes <= glm5next::kGlm5NextStagedRgbBudgetBytes);
        staged_images[idx] = glm5next::VerifyAndStageGlm5NextImage(images[idx], keep_rgb);
        if (keep_rgb) staged_bytes += nbytes;
      }
    } catch (const std::exception& e) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, e.what());
    }

    const double start = glm5next::SteadyNowSeconds();
    const uint64_t new_seq_id = ++next_pool_seq_id_;
    const int slot_idx = r.slot_idx;
    bool old_released = false;
    try {
      auto reopen_res = kv_mgr_->ReopenSequence(
          slot_idx, r.id, r.pool_seq_id, new_seq_id, r.eff_tenant, image_cache_key, images,
          static_cast<uint32_t>(std::max(0, r.req.max_tokens)), r.req.cache_control, /*allow_hit=*/true,
          [&]() {
            old_released = true;
            r.State().Reset(nullptr);
          });
      if (!reopen_res.admitted) {
        if (reopen_res.old_released) {
          requests_.erase(id);
          storage_->ReleaseSlot(slot_idx);
        }
        throw Failure(CRUCIBLE_E_REFUSED, reopen_res.error);
      }
      r.pool_seq_id = new_seq_id;
      r.image_spans = std::move(reopen_res.image_spans);
      r.State().pos = static_cast<int>(reopen_res.matched_tokens);
      r.State().mtp_warmed_pos =
          (reopen_res.matched_tokens > 0 && r.warm_mtp) ? static_cast<int>(reopen_res.matched_tokens - 1) : 0;
      r.cached_tokens = static_cast<int>(reopen_res.matched_tokens);
      r.restore_seconds = r.cached_tokens ? (glm5next::SteadyNowSeconds() - start) : 0.0;
    } catch (const Failure&) {
      throw;
    } catch (...) {
      if (old_released) {
        requests_.erase(id);
        storage_->ReleaseSlot(slot_idx);
      }
      poisoned_ = true;
      throw;
    }
    r.images = std::move(images);
    r.image_cache_key = std::move(image_cache_key);
    r.image_meta = std::move(req_image_meta);
    r.staged_images = std::move(staged_images);
    r.encoded_spans = std::move(encoded_spans);
    r.encoded_image_flags = std::move(encoded_image_flags);
    r.committed_tokens.assign(r.CacheKey().begin(), r.CacheKey().end());
  }

  Events Open(uint64_t id, const OpenRequest& request) override { return OpenWithImages(id, request, {}); }

  Events OpenWithImages(uint64_t id, const OpenRequest& request,
                        std::vector<glm5next::Glm5NextImageInput> images) override {
    if (poisoned_) throw Failure(CRUCIBLE_E_POISONED, "glm5next GPU session: session is poisoned");
    if (int(requests_.size()) >= info_.slots) {
      throw Failure(CRUCIBLE_E_REFUSED, "glm5next GPU session: all slots are busy");
    }
    const int slot_ctx = glm5next::ResolveSlotContext(request, info_.context);
    glm5next::ValidateOpenRequest(request, dw_.cfg.geom, slot_ctx);
    if (request.ablate && (!abl_ || !abl_->request_mode)) {
      throw Failure(CRUCIBLE_E_REFUSED,
                    "glm5next GPU session: ablate=1 requires CRUCIBLE_ABLATE=FILE and CRUCIBLE_ABLATE_MODE=request");
    }
    if (requests_.contains(id)) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "glm5next GPU session: duplicate request id");
    }
    if (!images.empty()) {
      if (!dw_.vision.loaded) {
        throw Failure(CRUCIBLE_E_REFUSED, "glm5next GPU session: checkpoint has no loaded vision tower");
      }
      try {
        glm5next::ValidateGlm5NextImages(images, request.ids, dw_.cfg);
      } catch (const std::exception& e) {
        throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, e.what());
      }
    }

    const StateTenant eff_tenant = EffectiveGlm5NextTenant(request, mtp_enabled_);
    std::vector<int> image_cache_key;
    std::vector<glm5next::Glm5NextCachedImageMeta> req_image_meta;
    if (!images.empty()) {
      image_cache_key = glm5next::BuildGlm5NextCacheKey(request.ids, images, dw_.cfg.vision);
      req_image_meta = glm5next::ExtractGlm5NextCachedImageMeta(images, dw_.cfg.vision, request.ids.size());
    }
    const std::span<const int> cache_key =
        image_cache_key.empty() ? std::span<const int>(request.ids) : std::span<const int>(image_cache_key);

    std::vector<glm5next::Glm5NextStagedImage> staged_images;
    std::vector<glm5next::Glm5NextEncodedImageSpan> encoded_spans;
    std::vector<uint8_t> encoded_image_flags;
    if (!images.empty()) {
      const size_t planned_restored =
          kv_mgr_->PeekMatchLength(eff_tenant, cache_key, images, request.cache_control);
      staged_images.resize(images.size());
      encoded_spans.resize(images.size());
      encoded_image_flags.assign(images.size(), 0u);
      const auto need_encode = glm5next::Glm5NextImagesToEncode(images, dw_.cfg.vision, planned_restored);
      try {
        size_t staged_bytes = 0;
        for (size_t idx : need_encode) {
          const size_t nbytes = images[idx].Bytes();
          const bool keep_rgb = (staged_bytes + nbytes <= glm5next::kGlm5NextStagedRgbBudgetBytes);
          staged_images[idx] = glm5next::VerifyAndStageGlm5NextImage(images[idx], keep_rgb);
          if (keep_rgb) staged_bytes += nbytes;
        }
      } catch (const std::exception& e) {
        throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, e.what());
      }
    }

    const int slot_idx = storage_->AcquireFreeSlot(slot_ctx);
    if (slot_idx < 0) {
      throw Failure(CRUCIBLE_E_REFUSED, "glm5next GPU session: all slots are busy");
    }

    const uint64_t gen = next_generation_++;
    const uint64_t seq_id = ++next_pool_seq_id_;
    const double start = glm5next::SteadyNowSeconds();
    // H4: RAII rollback guard guarantees zero leaked slots, requests, or KvPagePool sequences on any failure.
    bool committed = false;
    bool seq_opened = false;
    struct OpenSlotGuard {
      Glm5NextGpuSession* self;
      uint64_t req_id;
      int slot_idx;
      uint64_t seq_id;
      bool* committed;
      bool* seq_opened;
      ~OpenSlotGuard() {
        if (*committed) return;
        self->requests_.erase(req_id);
        if (*seq_opened && self->kv_mgr_) {
          try {
            self->kv_mgr_->ReleaseSequence(slot_idx, seq_id, /*keep_in_cache=*/false);
          } catch (...) {
          }
        }
        if (self->storage_ && slot_idx >= 0) {
          self->storage_->ReleaseSlot(slot_idx);
        }
      }
    } open_guard{this, id, slot_idx, seq_id, &committed, &seq_opened};
    try {
      auto& st = storage_->SlotState(slot_idx);
      st.Reset(nullptr);
      auto open_res = kv_mgr_->OpenSequence(slot_idx, id, seq_id, eff_tenant, cache_key, images,
                                            static_cast<uint32_t>(std::max(0, request.max_tokens)),
                                            request.cache_control, /*allow_hit=*/true);
      if (!open_res.admitted) {
        throw Failure(CRUCIBLE_E_REFUSED, open_res.error);
      }
      seq_opened = true;
      const bool warm_req_mtp = (mtp_enabled_ && request.spec > 0);
      st.pos = static_cast<int>(open_res.matched_tokens);
      st.mtp_warmed_pos = (open_res.matched_tokens > 0 && warm_req_mtp) ? static_cast<int>(open_res.matched_tokens - 1) : 0;

      auto& r = requests_.try_emplace(id, id, gen, seq_id, slot_idx, eff_tenant, request, dw_.cfg, &st, mtp_enabled_)
                    .first->second;
      r.cached_tokens = static_cast<int>(open_res.matched_tokens);
      r.image_spans = std::move(open_res.image_spans);
      if (r.cached_tokens) r.restore_seconds = glm5next::SteadyNowSeconds() - start;
      if (!images.empty()) {
        r.images = std::move(images);
        r.image_cache_key = std::move(image_cache_key);
        r.image_meta = std::move(req_image_meta);
        r.staged_images = std::move(staged_images);
        r.encoded_spans = std::move(encoded_spans);
        r.encoded_image_flags = std::move(encoded_image_flags);
      }
      r.committed_tokens.assign(r.CacheKey().begin(), r.CacheKey().end());
      committed = true;
    } catch (const Failure&) {
      throw;
    } catch (const crucible::FatalError&) {
      poisoned_ = true;
      throw;
    } catch (...) {
      throw;
    }
    Event ev;
    ev.kind = CRUCIBLE_EVENT_OPENED;
    ev.request_id = id;
    ev.slot_generation = gen;
    ev.slot_context = slot_ctx;
    ev.cached_tokens = requests_.at(id).cached_tokens;
    return {ev};
  }

  Events Prefill(uint64_t id, const std::vector<uint64_t>& decoders, int /*every*/,
                 const PartCallback& /*part*/) override {
    if (poisoned_) throw Failure(CRUCIBLE_E_POISONED, "glm5next GPU session: session is poisoned");
    if (!decoders.empty()) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT,
                    "glm5next GPU session: interleaved prefill decoders are not supported");
    }
    auto it = requests_.find(id);
    if (it == requests_.end()) throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "glm5next GPU session: unknown request");
    Glm5NextGpuRequest& r = it->second;
    if (r.prefilled) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "glm5next GPU session: request already prefilled");
    }
    r.prefill_started = true;

    const double t0 = glm5next::SteadyNowSeconds();
    const int vocab = dw_.cfg.geom.vocab_size;
    const int chunk = std::max(1, info_.pass_rows);
    if (!r.images.empty() && !dw_.vision.loaded) {
      return FailRequestRecoverable(r, "glm5next GPU session: checkpoint has no loaded vision tower");
    }

    const bool greedy = !r.sampling_opts.Active().HostDraw();
    const bool warm_req_mtp = r.warm_mtp;
    std::vector<float> logits;
    int greedy_tok = -1;
    bool mutated = false;
    try {
      const bool exact_mode = crucible::NumericsExact();
      std::vector<CacheFrontier> frontiers;
      if (r.can_cache && !exact_mode && r.req.ids.size() > 1) {
        const size_t limit = r.req.ids.size() - 1;
        const size_t boundary = r.req.cache_prefix_tokens ? std::min(size_t(r.req.cache_prefix_tokens), limit) : limit;
        frontiers = glm5next::Glm5NextCacheFrontiers(r.req.ids.size(), boundary, chunk,
                                                     size_t(r.req.shared_prefix_tokens), r.images, dw_.cfg.vision);
      }
      const size_t yield_at = std::min(r.req.ids.size(), size_t(r.State().pos) + size_t(chunk));
      while (size_t(r.State().pos) < r.req.ids.size()) {
        const size_t off = size_t(r.State().pos);
        const auto pass = r.sampling_opts.Prefill(dw_.cfg.geom, off, r.req.ids.size(), size_t(chunk));
        ws_.moe_route = pass.moe;
        const size_t next_capture = r.can_cache
            ? kv_mgr_->NextPrefillCapture(off, r.req.ids.size(), size_t(r.req.cache_prefix_tokens),
                                          size_t(r.req.shared_prefix_tokens), r.req.cache_breakpoints,
                                          prefill_checkpoint_interval_, r.image_spans, exact_mode, r.req.cache_control)
            : r.req.ids.size();
        const auto step = glm5next::PlanGlm5NextPrefillStep(
            off, r.req.ids.size(), pass.rows, yield_at, next_capture, !r.images.empty());
        const size_t n = step.rows;
        std::vector<float> chunk_embeds;
        std::vector<int> chunk_slots;
        if (!r.images.empty()) {
          std::vector<PreparedChunkImage> prepared;
          try {
            prepared = PrepareChunkImages(r, off, off + n);
          } catch (const crucible::FatalError&) {
            poisoned_ = true;
            throw;
          } catch (const std::exception& e) {
            if (logit_view_) logit_view_->ClearIfGpu(ws_.logits);
            return FailRequestRecoverable(r, e.what(), mutated);
          }
          if (!prepared.empty()) {
            mutated = true;
            EncodePreparedChunkImages(r, prepared);
          }
          glm5next::CollectGlm5NextChunkImageEmbeds(r.encoded_spans, off, n, dw_.cfg.geom.hidden_size, chunk_embeds,
                                                    chunk_slots);
        }
        std::vector<int> slice(r.req.ids.begin() + std::ptrdiff_t(off), r.req.ids.begin() + std::ptrdiff_t(off + n));
        mutated = true;
        const bool is_last = (off + n >= r.req.ids.size());
        const crucible::FamilyAblationPass abl_pass = crucible::MakeSingleRowAblationPass(abl_, r.req.ablate);
        if (greedy || !is_last) {
          const std::vector<int> am = crucible::glm5next::RunGlm5NextForwardArgmaxTu(
              dw_, slice, chunk_embeds.empty() ? nullptr : &chunk_embeds,
              chunk_slots.empty() ? nullptr : &chunk_slots, r.State(), ws_,
              /*last_row_only=*/true, /*warm_mtp=*/warm_req_mtp, nullptr, nullptr, abl_pass);
          if (is_last) {
            if (am.size() != 1u || am[0] < 0) throw std::invalid_argument("nonfinite model logits");
            greedy_tok = am[0];
          }
        } else {
          logits = crucible::glm5next::RunGlm5NextForwardTu(
              dw_, slice, chunk_embeds.empty() ? nullptr : &chunk_embeds,
              chunk_slots.empty() ? nullptr : &chunk_slots, r.State(), ws_,
              /*last_row_only=*/true, /*warm_mtp=*/warm_req_mtp, nullptr, nullptr, abl_pass);
        }
        if (size_t(r.State().pos) != off + n) throw std::runtime_error("glm5next: unexpected forward position");
        kv_mgr_->MarkWrittenTokens(r.pool_seq_id, size_t(r.State().pos));
        if (!r.images.empty()) ReleaseConsumedImageSpans(r, off + n);

        if (r.can_cache && r.State().pos > r.cached_tokens) {
          CanonicalizeSlotBlocks(r);
          const bool refresh = (r.req.cache_control == "refresh");
          const bool at_frontier = off + n == next_capture || std::any_of(
              frontiers.begin(), frontiers.end(), [&](const auto& f) { return f.position == off + n; });
          if (at_frontier && (is_last || !exact_mode)) {
            const double c0 = glm5next::SteadyNowSeconds();
            kv_mgr_->CaptureCheckpoint(r.slot_idx, r.pool_seq_id, r.eff_tenant, r.CacheKey().first(off + n), r.images,
                                       refresh);
            r.capture_seconds += glm5next::SteadyNowSeconds() - c0;
          }
        }
        if (step.should_yield_after) {
          if (logit_view_) logit_view_->ClearIfGpu(ws_.logits);
          r.prefill_seconds += std::max(0.0, glm5next::SteadyNowSeconds() - t0);
          return YieldPrefill(size_t(r.State().pos));
        }
      }
      UpdateRequestPoolMetrics(r);
      r.prefill_seconds += std::max(0.0, glm5next::SteadyNowSeconds() - t0);
      r.prefilled = true;
      r.ClearImageBuffers();
      if (greedy) {
        if (logit_view_) logit_view_->SetGpu(ws_.logits, {0}, {id});
        return EmitGreedyToken(r, greedy_tok);
      }
      if (logits.size() != size_t(vocab)) {
        throw std::runtime_error("glm5next GPU prefill: unexpected last-row logits size");
      }
      if (logit_view_) logit_view_->SetHost(logits, {id});
      return EmitSampled(r, logits.data(), vocab);
    } catch (...) {
      if (logit_view_) logit_view_->ClearIfGpu(ws_.logits);
      if (mutated) poisoned_ = true;
      throw;
    }
  }

  Events Step(const std::vector<uint64_t>& ids) override {
    if (poisoned_) throw Failure(CRUCIBLE_E_POISONED, "glm5next GPU session: session is poisoned");
    ValidateStepIds(ids);

    Events out;
    std::vector<uint64_t> live_ids = ids;
    PrepareDecodeSlots(live_ids, out);
    if (live_ids.empty()) {
      if (logit_view_) logit_view_->Clear();
      return out;
    }

    const auto route = BatchRoute(live_ids);
    if (!route) {
      Events split_ev = SplitStep(live_ids, false);
      out.insert(out.end(), std::make_move_iterator(split_ev.begin()), std::make_move_iterator(split_ev.end()));
      return out;
    }
    ws_.moe_route = route->moe;
    ScopedHeadScreenHint head(ws_, BatchTarget(live_ids).hint);
    const int vocab = dw_.cfg.geom.vocab_size;
    bool mutated = false;
    try {
      if (live_ids.size() >= 2 && int(live_ids.size()) <= ws_.max_logit_rows && int(live_ids.size()) <= ws_.max_r) {
        std::vector<crucible::glm5next::Glm5NextDeviceState*> states;
        std::vector<int> toks;
        std::vector<bool> row_ablate;
        states.reserve(live_ids.size());
        toks.reserve(live_ids.size());
        row_ablate.reserve(live_ids.size());
        bool all_greedy = true;
        bool any_warm_mtp = false;
        for (uint64_t id : live_ids) {
          Glm5NextGpuRequest& r = requests_.at(id);
          states.push_back(&r.State());
          toks.push_back(r.last_token);
          row_ablate.push_back(r.req.ablate);
          if (r.sampling_opts.Active().HostDraw()) all_greedy = false;
          if (r.warm_mtp) any_warm_mtp = true;
        }
        const crucible::FamilyAblationPass abl_pass = crucible::MakeBatchAblationPass(abl_, row_ablate);
        const double t0 = glm5next::SteadyNowSeconds();
        mutated = true;
        if (all_greedy) {
          const std::vector<int> batch_argmax = crucible::glm5next::RunGlm5NextBatchedDecodeArgmaxTu(
              dw_, states, toks, ws_, /*warm_mtp=*/any_warm_mtp, nullptr, abl_pass);
          const double dt = std::max(0.0, glm5next::SteadyNowSeconds() - t0);
          std::vector<int> gpu_rows(live_ids.size(), 0);
          std::vector<std::pair<uint64_t, int>> post_commits;
          post_commits.reserve(live_ids.size());
          for (size_t i = 0; i < live_ids.size(); ++i) {
            if (batch_argmax[i] < 0) throw std::invalid_argument("nonfinite model logits");
            gpu_rows[i] = static_cast<int>(i);
            const uint64_t req_id = live_ids[i];
            const int prev_tok = toks[i];
            Glm5NextGpuRequest& r = requests_.at(req_id);
            r.decode_seconds += dt;
            r.committed_tokens.push_back(prev_tok);
            const bool done_now = WillFinishOnToken(r, batch_argmax[i]);
            if (done_now) {
              CommitAndFinishDecode(r, {&prev_tok, 1}, /*capture_ckpt=*/true);
              Events evs = EmitGreedyTokenNoErase(r, batch_argmax[i]);
              out.insert(out.end(), evs.begin(), evs.end());
              requests_.erase(req_id);
            } else {
              Events evs = EmitGreedyTokenNoErase(r, batch_argmax[i]);
              out.insert(out.end(), evs.begin(), evs.end());
              post_commits.emplace_back(req_id, prev_tok);
            }
          }
          CommitSurvivingDecodeTokens(post_commits, out);
          if (logit_view_) logit_view_->SetGpu(ws_.logits, std::move(gpu_rows), live_ids);
          return out;
        }
        const std::vector<float> batch_logits = crucible::glm5next::RunGlm5NextBatchedDecodeTu(
            dw_, states, toks, ws_, /*warm_mtp=*/any_warm_mtp, nullptr, abl_pass);
        const double dt = std::max(0.0, glm5next::SteadyNowSeconds() - t0);
        std::vector<std::pair<uint64_t, int>> post_commits;
        post_commits.reserve(live_ids.size());
        for (size_t i = 0; i < live_ids.size(); ++i) {
          const uint64_t req_id = live_ids[i];
          const int prev_tok = toks[i];
          Glm5NextGpuRequest& r = requests_.at(req_id);
          r.decode_seconds += dt;
          r.committed_tokens.push_back(prev_tok);
          const int sampled = glm5next::SampleGlm5NextToken(batch_logits.data() + i * size_t(vocab), vocab,
                                                            r.sampling_opts.Active(), r.penalties, r.NextPosition());
          const bool done_now = WillFinishOnToken(r, sampled);
          if (done_now) {
            CommitAndFinishDecode(r, {&prev_tok, 1}, /*capture_ckpt=*/true);
            Events evs = EmitGreedyTokenNoErase(r, sampled);
            out.insert(out.end(), evs.begin(), evs.end());
            requests_.erase(req_id);
          } else {
            Events evs = EmitGreedyTokenNoErase(r, sampled);
            out.insert(out.end(), evs.begin(), evs.end());
            post_commits.emplace_back(req_id, prev_tok);
          }
        }
        CommitSurvivingDecodeTokens(post_commits, out);
        if (logit_view_) logit_view_->SetHost(batch_logits, live_ids);
        return out;
      }

      if (live_ids.size() == 1) {
        const uint64_t req_id = live_ids[0];
        Glm5NextGpuRequest& r = requests_.at(req_id);
        const int prev_tok = r.last_token;
        if (!r.sampling_opts.Active().HostDraw()) {
          const double t0 = glm5next::SteadyNowSeconds();
          mutated = true;
          const std::vector<int> am = crucible::glm5next::RunGlm5NextForwardArgmaxTu(
              dw_, std::vector<int>{prev_tok}, nullptr, nullptr, r.State(), ws_, /*last_row_only=*/true,
              /*warm_mtp=*/r.warm_mtp, nullptr, nullptr,
              crucible::MakeSingleRowAblationPass(abl_, r.req.ablate));
          r.decode_seconds += std::max(0.0, glm5next::SteadyNowSeconds() - t0);
          if (am.size() != 1u || am[0] < 0) throw std::invalid_argument("nonfinite model logits");
          r.committed_tokens.push_back(prev_tok);
          if (logit_view_) logit_view_->SetGpu(ws_.logits, {0}, {req_id});
          if (WillFinishOnToken(r, am[0])) {
            CommitAndFinishDecode(r, {&prev_tok, 1}, /*capture_ckpt=*/true);
            Events evs = EmitGreedyTokenNoErase(r, am[0]);
            out.insert(out.end(), evs.begin(), evs.end());
            requests_.erase(req_id);
          } else {
            Events evs = EmitGreedyTokenNoErase(r, am[0]);
            out.insert(out.end(), evs.begin(), evs.end());
            CommitSurvivingDecodeTokens({{req_id, prev_tok}}, out);
          }
          return out;
        }
      }

      std::vector<float> step_logits;
      step_logits.reserve(live_ids.size() * size_t(vocab));
      std::vector<uint64_t> stepped_ids;
      stepped_ids.reserve(live_ids.size());
      std::vector<std::pair<uint64_t, int>> post_commits;
      for (uint64_t req_id : live_ids) {
        if (!requests_.contains(req_id)) continue;
        Glm5NextGpuRequest& r = requests_.at(req_id);
        const int prev_tok = r.last_token;
        const double t0 = glm5next::SteadyNowSeconds();
        mutated = true;
        const std::vector<float> logits = crucible::glm5next::RunGlm5NextForwardTu(
            dw_, std::vector<int>{prev_tok}, nullptr, nullptr, r.State(), ws_, /*last_row_only=*/true,
            /*warm_mtp=*/r.warm_mtp, nullptr, nullptr,
            crucible::MakeSingleRowAblationPass(abl_, r.req.ablate));
        r.decode_seconds += std::max(0.0, glm5next::SteadyNowSeconds() - t0);
        step_logits.insert(step_logits.end(), logits.begin(), logits.end());
        stepped_ids.push_back(req_id);
        r.committed_tokens.push_back(prev_tok);
        const int sampled = glm5next::SampleGlm5NextToken(logits.data(), vocab, r.sampling_opts.Active(), r.penalties,
                                                          r.NextPosition());
        if (WillFinishOnToken(r, sampled)) {
          CommitAndFinishDecode(r, {&prev_tok, 1}, /*capture_ckpt=*/true);
          Events evs = EmitGreedyTokenNoErase(r, sampled);
          out.insert(out.end(), evs.begin(), evs.end());
          requests_.erase(req_id);
        } else {
          Events evs = EmitGreedyTokenNoErase(r, sampled);
          out.insert(out.end(), evs.begin(), evs.end());
          post_commits.emplace_back(req_id, prev_tok);
        }
      }
      CommitSurvivingDecodeTokens(post_commits, out);
      if (logit_view_) logit_view_->SetHost(std::move(step_logits), std::move(stepped_ids));
      return out;
    } catch (...) {
      if (logit_view_) logit_view_->ClearIfGpu(ws_.logits);
      if (mutated) poisoned_ = true;
      throw;
    }
  }

  Events VerifyStep(const std::vector<uint64_t>& ids) override {
    if (poisoned_) throw Failure(CRUCIBLE_E_POISONED, "glm5next GPU session: session is poisoned");
    ValidateStepIds(ids);
    if (!mtp_enabled_ || !rollback_) return Step(ids);
    if (ids.size() == 1) {
      auto it = requests_.find(ids[0]);
      if (it == requests_.end()) return {};
      return (it->second.req.spec > 0) ? SpecStep(ids[0]) : Step(ids);
    }

    Events pre_events;
    std::vector<uint64_t> live_ids = ids;
    PrepareDecodeSlots(live_ids, pre_events);
    if (live_ids.empty()) {
      if (logit_view_) logit_view_->Clear();
      return pre_events;
    }
    if (live_ids.size() == 1) {
      auto it = requests_.find(live_ids[0]);
      Events ev = (it != requests_.end() && it->second.req.spec > 0) ? SpecStep(live_ids[0]) : Step(live_ids);
      pre_events.insert(pre_events.end(), std::make_move_iterator(ev.begin()), std::make_move_iterator(ev.end()));
      return pre_events;
    }

    const auto route = BatchRoute(live_ids);
    if (!route) {
      Events ev = SplitStep(live_ids, true);
      pre_events.insert(pre_events.end(), std::make_move_iterator(ev.begin()), std::make_move_iterator(ev.end()));
      return pre_events;
    }
    if (route->single_step) {
      Events ev = Step(live_ids);
      pre_events.insert(pre_events.end(), std::make_move_iterator(ev.begin()), std::make_move_iterator(ev.end()));
      return pre_events;
    }
    ws_.moe_route = route->moe;
    const auto plan = BatchTarget(live_ids);
    ScopedHeadScreenHint head(ws_, plan.hint);
    const int B = static_cast<int>(live_ids.size());
    const int vocab = dw_.cfg.geom.vocab_size;
    const int H = dw_.cfg.geom.hidden_size;
    const bool exact_mode = crucible::NumericsExact();

    if (B > ws_.max_r || B > ws_.max_logit_rows || B > crucible::glm5next::kGlm5NextDsaScoreBatch ||
        !dw_.cfg.geom.index_kpool_always_select_tail || dw_.cfg.geom.qk_rope_head_dim > 0) {
      Events ev = SplitStep(live_ids, true, /*single=*/true);
      pre_events.insert(pre_events.end(), std::make_move_iterator(ev.begin()), std::make_move_iterator(ev.end()));
      return pre_events;
    }

    while (static_cast<int>(conc_rollbacks_.size()) + 1 < B) {
      conc_rollbacks_.push_back(std::make_unique<crucible::glm5next::Glm5NextKdaRollbackBuffer>(dw_.cfg));
    }
    auto get_rb = [&](int b) -> crucible::glm5next::Glm5NextKdaRollbackBuffer* {
      return (b == 0) ? rollback_.get() : conc_rollbacks_[static_cast<size_t>(b - 1)].get();
    };

    const double t0 = glm5next::SteadyNowSeconds();
    bool mutated = false;
    try {
      std::vector<crucible::glm5next::Glm5NextDeviceState*> states(static_cast<size_t>(B), nullptr);
      std::vector<std::vector<int>> tokens_per_slot(static_cast<size_t>(B));
      std::vector<std::vector<int>> drafts_per_slot(static_cast<size_t>(B));
      std::vector<const crucible::glm5next::Glm5NextKdaRollbackBuffer*> snaps(static_cast<size_t>(B), nullptr);
      std::vector<int> saved_pos(static_cast<size_t>(B), 0);
      std::vector<int> row_off(static_cast<size_t>(B), 0);
      int total_rows = 0;

      std::vector<int> spec_k_cap(static_cast<size_t>(B), 0);
      std::vector<int> spec_k_draft(static_cast<size_t>(B), 0);
      std::vector<int> slot_to_di(static_cast<size_t>(B), -1);
      std::vector<int> draft_slots;
      std::vector<crucible::glm5next::Glm5NextDeviceState*> draft_states;
      std::vector<int> draft_anchors;
      int max_k_batch = 0;
      std::vector<bool> copied(B, false);
      std::vector<std::vector<int>> copy_cands(static_cast<size_t>(B));
      std::vector<int> copy_keep(static_cast<size_t>(B), 0);
      const int ws_budget = std::min(ws_.max_r, ws_.max_logit_rows);
      const int per_slot_ws = std::max(0, (ws_budget / B) - 1);
      const int max_copy_any = std::max(0, std::min(crucible::glm5next::Glm5NextKdaRollbackBuffer::kMaxDraftTokens,
                                                    ws_budget - B));
      const bool pool_tight = kv_mgr_->IsPoolTight();
      int used_draft_rows = 0;
      for (int b = 0; b < B; ++b) {
        Glm5NextGpuRequest& r = requests_.at(live_ids[static_cast<size_t>(b)]);
        states[static_cast<size_t>(b)] = &r.State();
        saved_pos[static_cast<size_t>(b)] = r.State().pos;
        const int remaining = r.req.max_tokens - r.generated;
        const int room_ctx = r.State().max_ctx - r.State().pos;
        const int page_room =
            pool_tight ? std::max(1, kv_mgr_->SequenceRemainingInCurrentPage(r.pool_seq_id)) : room_ctx;
        int eff_room = std::min({room_ctx, page_room, int(crucible::glm5next::kGlm5NextKvPageTokens)});
        if (r.can_cache && kv_mgr_->SpillStore()) eff_room = std::min(eff_room, 512 - r.State().pos % 512);
        const int k_cap = std::min({r.req.spec, crucible::glm5next::Glm5NextAdaptiveDraftState::kMaxDepth,
                                    remaining - 1, eff_room - 1, per_slot_ws});
        const int k_copy_room = std::min({r.req.lookup, max_copy_any, remaining - 1, eff_room - 1});
        if (r.req.spec > 0 && k_copy_room > 0) {
          auto copy = r.CopyDraft(k_copy_room, dw_.cfg);
          if (!copy.empty()) {
            const int avail_draft = std::max(0, (ws_budget - B) - used_draft_rows);
            const int base_keep = std::min({static_cast<int>(copy.size()), std::max(1, per_slot_ws), avail_draft});
            if (base_keep > 0) {
              copied[b] = true;
              copy_keep[static_cast<size_t>(b)] = base_keep;
              copy_cands[static_cast<size_t>(b)] = std::move(copy);
              used_draft_rows += base_keep;
              continue;
            }
          }
        }
        if (r.req.spec > 0 && k_cap > 0) {
          spec_k_cap[static_cast<size_t>(b)] = k_cap;
          const int k_draft = exact_mode ? k_cap : r.adaptive_draft.ChooseDraftDepth(k_cap, B);
          spec_k_draft[static_cast<size_t>(b)] = k_draft;
          used_draft_rows += k_draft;
          if (k_draft > 0) {
            get_rb(b)->CaptureMtpOnly(r.State(), nullptr);
            mutated = true;
            slot_to_di[static_cast<size_t>(b)] = static_cast<int>(draft_slots.size());
            draft_slots.push_back(b);
            draft_states.push_back(&r.State());
            draft_anchors.push_back(r.last_token);
            if (k_draft > max_k_batch) max_k_batch = k_draft;
          }
        }
      }
      int slack = (ws_budget - B) - used_draft_rows;
      for (bool grew = true; slack > 0 && grew;) {
        grew = false;
        for (int b = 0; b < B && slack > 0; ++b) {
          if (copied[b] && copy_keep[static_cast<size_t>(b)] < static_cast<int>(copy_cands[static_cast<size_t>(b)].size())) {
            ++copy_keep[static_cast<size_t>(b)];
            --slack;
            grew = true;
          }
        }
      }
      for (int b = 0; b < B; ++b) {
        if (!copied[b]) continue;
        Glm5NextGpuRequest& r = requests_.at(live_ids[static_cast<size_t>(b)]);
        auto& copy = copy_cands[static_cast<size_t>(b)];
        copy.resize(static_cast<size_t>(copy_keep[static_cast<size_t>(b)]));
        get_rb(b)->CaptureMtpOnly(r.State(), nullptr);
        mutated = true;
        tokens_per_slot[b] = {r.last_token};
        tokens_per_slot[b].insert(tokens_per_slot[b].end(), copy.begin(), copy.end());
        drafts_per_slot[b] = std::move(copy);
        snaps[b] = get_rb(b);
      }

      crucible::glm5next::Glm5NextMtpDraftBatchChainResult batch_chain;
      if (!draft_slots.empty() && max_k_batch > 0) {
        std::vector<std::unique_ptr<glm5next::DraftSampler>> samplers;
        std::vector<crucible::glm5next::DraftSelector*> selectors;
        for (int b : draft_slots) {
          samplers.push_back(requests_.at(live_ids[size_t(b)]).NewSampler(spec_k_draft[size_t(b)]));
          selectors.push_back(samplers.back().get());
        }
        if (std::none_of(selectors.begin(), selectors.end(), [](auto* s) { return s != nullptr; })) selectors.clear();
        batch_chain = crucible::glm5next::RunGlm5NextMtpDraftBatchChainProbsTu(
            dw_, draft_states, draft_anchors, max_k_batch, ws_, /*compute_probs=*/!exact_mode, nullptr, selectors);
      }

      for (size_t di = 0; di < draft_slots.size(); ++di) {
        const int b = draft_slots[di];
        Glm5NextGpuRequest& r = requests_.at(live_ids[static_cast<size_t>(b)]);
        auto is_stop = [&](int tok) -> bool {
          const bool hit_eos = r.req.default_stop && glm5next::IsGlm5NextEos(dw_.cfg, tok);
          const bool hit_id = std::find(r.req.stop_ids.begin(), r.req.stop_ids.end(), tok) != r.req.stop_ids.end();
          return hit_eos || hit_id;
        };
        const int k_draft = spec_k_draft[static_cast<size_t>(b)];
        const int avail_raw = std::min(k_draft, static_cast<int>(batch_chain.tokens[di].size()));
        if (!exact_mode) r.draft_feedback.Calibrate(batch_chain.probs[di], r.adaptive_draft);
        const int conf_keep =
            exact_mode ? avail_raw : r.adaptive_draft.PruneByConfidence(batch_chain.probs[di].data(), avail_raw, B);
        std::vector<int> drafts;
        drafts.reserve(static_cast<size_t>(conf_keep));
        for (int j = 0; j < conf_keep; ++j) {
          const int d = batch_chain.tokens[di][static_cast<size_t>(j)];
          if (d < 0 || d >= vocab || is_stop(d)) break;
          drafts.push_back(d);
        }
        if (drafts.empty()) {
          get_rb(b)->RestoreMtpOnly(r.State(), nullptr);
          tokens_per_slot[static_cast<size_t>(b)] = {r.last_token};
        } else {
          tokens_per_slot[static_cast<size_t>(b)].reserve(drafts.size() + 1u);
          tokens_per_slot[static_cast<size_t>(b)].push_back(r.last_token);
          tokens_per_slot[static_cast<size_t>(b)].insert(tokens_per_slot[static_cast<size_t>(b)].end(),
                                                         drafts.begin(), drafts.end());
          drafts_per_slot[static_cast<size_t>(b)] = std::move(drafts);
          snaps[static_cast<size_t>(b)] = get_rb(b);
        }
      }

      // Reserve/ensure page capacity for the full speculative batch length (1 + k per slot) BEFORE verify forward.
      // Expand non-preemptively if headroom permits; at hard ceiling clamp newest slots' drafts to fit available pages.
      {
        uint32_t total_spec_pages = 0;
        uint32_t total_base_pages = 0;
        for (int b = 0; b < B; ++b) {
          const auto& r = requests_.at(live_ids[static_cast<size_t>(b)]);
          const size_t vlen = std::max<size_t>(1u, 1u + drafts_per_slot[static_cast<size_t>(b)].size());
          total_base_pages += kv_mgr_->PagesNeededToAppend(r.pool_seq_id, 1);
          total_spec_pages += kv_mgr_->PagesNeededToAppend(r.pool_seq_id, vlen);
        }
        if (total_spec_pages > total_base_pages) {
          kv_mgr_->TryExpandForSpeculativePages(total_spec_pages);
        }
        const uint64_t avail_now = kv_mgr_->AllocatableAndEvictablePages();
        uint64_t avail_extra = (avail_now > total_base_pages) ? (avail_now - total_base_pages) : 0u;
        std::vector<int> slot_order(static_cast<size_t>(B));
        for (int b = 0; b < B; ++b) slot_order[static_cast<size_t>(b)] = b;
        std::sort(slot_order.begin(), slot_order.end(), [&](int a, int b) {
          return kv_mgr_->SequenceAdmitOrder(requests_.at(live_ids[static_cast<size_t>(a)]).pool_seq_id) <
                 kv_mgr_->SequenceAdmitOrder(requests_.at(live_ids[static_cast<size_t>(b)]).pool_seq_id);
        });
        for (int b : slot_order) {
          auto& ds = drafts_per_slot[static_cast<size_t>(b)];
          if (ds.empty()) continue;
          Glm5NextGpuRequest& r = requests_.at(live_ids[static_cast<size_t>(b)]);
          const int keep = kv_mgr_->ClampSpeculativeDraftsToCapacity(r.pool_seq_id, static_cast<int>(ds.size()),
                                                                     avail_extra);
          if (keep < static_cast<int>(ds.size())) {
            ds.resize(static_cast<size_t>(keep));
            tokens_per_slot[static_cast<size_t>(b)].resize(static_cast<size_t>(1 + keep));
            if (ds.empty()) {
              get_rb(b)->RestoreMtpOnly(r.State(), nullptr);
              snaps[static_cast<size_t>(b)] = nullptr;
            }
          }
        }
      }

      std::vector<crucible::glm5next::Glm5NextMtpWarmSlot> pre_warm_slots;
      for (int b = 0; b < B; ++b) {
        Glm5NextGpuRequest& r = requests_.at(live_ids[static_cast<size_t>(b)]);
        if (tokens_per_slot[static_cast<size_t>(b)].empty()) {
          tokens_per_slot[static_cast<size_t>(b)] = {r.last_token};
        }
        if (drafts_per_slot[b].empty() && r.warm_mtp && !dw_.mtp_layers.empty() &&
            !r.State().mtp_mla.empty() && saved_pos[static_cast<size_t>(b)] > 0 &&
            r.State().mtp_warmed_pos <= saved_pos[static_cast<size_t>(b)] - 1) {
          mutated = true;
          crucible::glm5next::Glm5NextMtpWarmSlot ws_slot;
          ws_slot.state = &r.State();
          ws_slot.d_trunk_hidden = r.State().last_hidden;
          ws_slot.tokens = {r.last_token};
          ws_slot.mtp_pos0 = saved_pos[static_cast<size_t>(b)] - 1;
          ws_slot.set_exact_watermark = false;
          pre_warm_slots.push_back(std::move(ws_slot));
        }
        row_off[static_cast<size_t>(b)] = total_rows;
        total_rows += static_cast<int>(tokens_per_slot[static_cast<size_t>(b)].size());
      }
      if (!pre_warm_slots.empty()) {
        crucible::glm5next::RunGlm5NextWarmAcceptedMtpMultiSlotTu(dw_, pre_warm_slots, ws_, nullptr,
                                                                  /*sync_stream=*/false);
      }

      mutated = true;
      std::vector<bool> verify_row_ablate;
      verify_row_ablate.reserve(static_cast<size_t>(total_rows));
      for (int b = 0; b < B; ++b) {
        const bool is_abl = requests_.at(live_ids[static_cast<size_t>(b)]).req.ablate;
        verify_row_ablate.insert(verify_row_ablate.end(), tokens_per_slot[static_cast<size_t>(b)].size(), is_abl);
      }
      const crucible::FamilyAblationPass abl_pass = crucible::MakeBatchAblationPass(abl_, verify_row_ablate);
      std::vector<float> vlogits;
      std::vector<int> vargmax;
      sampling::CandidateRows candidates;
      if (plan.can_compact) {
        vargmax = crucible::glm5next::RunGlm5NextBatchedVerifyArgmaxTu(dw_, states, tokens_per_slot, snaps, ws_,
                                                                       nullptr, abl_pass);
        if (!plan.all_greedy) candidates = ReadShortlist(total_rows, plan.max_top_k, vlogits);
      } else {
        vlogits =
            crucible::glm5next::RunGlm5NextBatchedVerifyTu(dw_, states, tokens_per_slot, snaps, ws_, nullptr, abl_pass);
      }

      const bool device_tail = plan.all_greedy || !candidates.empty();
      Events out = std::move(pre_events);
      std::vector<float> agg_logits;
      std::vector<int> gpu_tail_rows;
      if (device_tail) {
        gpu_tail_rows.reserve(static_cast<size_t>(B));
      } else {
        agg_logits.reserve(static_cast<size_t>(B) * static_cast<size_t>(vocab));
      }
      const double dt = std::max(0.0, glm5next::SteadyNowSeconds() - t0);
      std::vector<crucible::glm5next::Glm5NextMtpWarmSlot> post_warm_slots;
      post_warm_slots.reserve(static_cast<size_t>(B));
      std::vector<std::pair<uint64_t, std::vector<int>>> surviving_commits;
      surviving_commits.reserve(static_cast<size_t>(B));

      for (int b = 0; b < B; ++b) {
        const uint64_t req_id = live_ids[static_cast<size_t>(b)];
        Glm5NextGpuRequest& r = requests_.at(req_id);
        const int prev_last_tok = r.last_token;
        auto is_stop = [&](int tok) -> bool {
          const bool hit_eos = r.req.default_stop && glm5next::IsGlm5NextEos(dw_.cfg, tok);
          const bool hit_id = std::find(r.req.stop_ids.begin(), r.req.stop_ids.end(), tok) != r.req.stop_ids.end();
          return hit_eos || hit_id;
        };

        const auto& drafts = drafts_per_slot[static_cast<size_t>(b)];
        const int k = static_cast<int>(drafts.size());
        const int r_off = row_off[static_cast<size_t>(b)];
        auto [emitted, n_accepted, stopped, done] = r.Verify(drafts, r_off, vocab, vargmax, vlogits, candidates, copied[b], is_stop);

        if (copied[b]) r.history->ObserveCopy(k, n_accepted);
        if (!exact_mode && spec_k_cap[static_cast<size_t>(b)] > 0) {
          const int di = slot_to_di[static_cast<size_t>(b)];
          const int k_drafted =
              (di >= 0) ? std::min(spec_k_draft[static_cast<size_t>(b)],
                                   static_cast<int>(batch_chain.tokens[static_cast<size_t>(di)].size()))
                        : 0;
          const float* probs_ptr =
              (di >= 0 && k_drafted > 0 &&
               static_cast<int>(batch_chain.probs[static_cast<size_t>(di)].size()) >= k_drafted)
                  ? batch_chain.probs[static_cast<size_t>(di)].data()
                  : nullptr;
          r.adaptive_draft.Observe(k_drafted, k, n_accepted, probs_ptr, spec_k_cap[static_cast<size_t>(b)]);
        }

        if (!done && k > 0) {
          auto* rb = get_rb(b);
          float* prev_h_b = ws_.prev_last_hidden + static_cast<size_t>(b) * static_cast<size_t>(H);
          if (n_accepted < k) {
            crucible::glm5next::RunGlm5NextRestoreVerifyStepTu(
                *rb, n_accepted, r.State(),
                ws_.mtp_trunk_h + static_cast<size_t>(r_off + n_accepted) * static_cast<size_t>(H), nullptr);
          }
          int anchor_rebuild = -1;
          if (rb->save_mtp_idx || copied[b]) {
            rb->RestoreMtpIdxAndPrevHidden(r.State(), prev_h_b, nullptr);
            anchor_rebuild = prev_last_tok;
          }
          crucible::glm5next::Glm5NextMtpWarmSlot ws_slot;
          ws_slot.state = &r.State();
          ws_slot.d_prev_hidden = prev_h_b;
          ws_slot.d_trunk_hidden = ws_.mtp_trunk_h + static_cast<size_t>(r_off) * static_cast<size_t>(H);
          ws_slot.tokens.assign(emitted.begin(), emitted.begin() + n_accepted);
          ws_slot.anchor_token = anchor_rebuild;
          ws_slot.mtp_pos0 = saved_pos[static_cast<size_t>(b)];
          ws_slot.set_exact_watermark = true;
          post_warm_slots.push_back(std::move(ws_slot));
        }

        r.decode_seconds += dt;
        const size_t tail_idx = static_cast<size_t>(r_off) + (emitted.size() - 1u);
        if (device_tail) {
          gpu_tail_rows.push_back(static_cast<int>(tail_idx));
        } else {
          const float* tail_row = vlogits.data() + tail_idx * static_cast<size_t>(vocab);
          agg_logits.insert(agg_logits.end(), tail_row, tail_row + vocab);
        }

        if (k > 0) {
          r.has_draft = true;
          r.draft_proposed += k;
          r.draft_accepted += n_accepted;
          r.draft_steps += 1;
        }

        std::vector<int> committed_kv;
        committed_kv.reserve(static_cast<size_t>(1 + n_accepted));
        committed_kv.push_back(prev_last_tok);
        for (int ai = 0; ai < n_accepted; ++ai) committed_kv.push_back(emitted[static_cast<size_t>(ai)]);
        r.committed_tokens.insert(r.committed_tokens.end(), committed_kv.begin(), committed_kv.end());

        for (int tok : emitted) {
          r.Record(tok, dw_.cfg.geom);
          Event ev;
          ev.kind = CRUCIBLE_EVENT_TOKEN;
          ev.request_id = r.id;
          ev.slot_generation = r.slot_generation;
          ev.token = tok;
          ev.prompt_tokens = r.req.ids.size();
          ev.completion_tokens = uint64_t(r.generated);
          ev.slot_context = r.State().max_ctx;
          out.push_back(ev);
        }
        if (done) {
          const bool exact_kda = (k == 0 || n_accepted == k);
          CommitAndFinishDecode(r, committed_kv, /*capture_ckpt=*/exact_kda);
          Event d;
          d.kind = CRUCIBLE_EVENT_DONE;
          d.request_id = r.id;
          d.slot_generation = r.slot_generation;
          d.stopped = stopped;
          d.prompt_tokens = r.req.ids.size();
          d.completion_tokens = uint64_t(r.generated);
          d.slot_context = r.State().max_ctx;
          r.SetDoneMetrics(d);
          d.has_draft = r.has_draft;
          d.draft_proposed = r.draft_proposed;
          d.draft_accepted = r.draft_accepted;
          d.draft_steps = r.draft_steps;
          out.push_back(d);
          requests_.erase(r.id);
        } else {
          surviving_commits.emplace_back(req_id, std::move(committed_kv));
        }
      }
      if (!post_warm_slots.empty()) {
        crucible::glm5next::RunGlm5NextWarmAcceptedMtpMultiSlotTu(dw_, post_warm_slots, ws_, nullptr,
                                                                  /*sync_stream=*/false);
      }
      CommitSurvivingVerifyTokens(surviving_commits, out);
      if (logit_view_) {
        if (device_tail) {
          logit_view_->SetGpu(ws_.logits, std::move(gpu_tail_rows), live_ids);
        } else {
          logit_view_->SetHost(std::move(agg_logits), live_ids);
        }
      }
      return out;
    } catch (...) {
      if (logit_view_) logit_view_->ClearIfGpu(ws_.logits);
      if (mutated) poisoned_ = true;
      throw;
    }
  }

  Events SpecStep(uint64_t id) override {
    if (poisoned_) throw Failure(CRUCIBLE_E_POISONED, "glm5next GPU session: session is poisoned");
    auto it = requests_.find(id);
    if (it == requests_.end()) throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "glm5next GPU session: unknown request");
    if (!it->second.prefilled) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "glm5next GPU session: request not prefilled");
    }

    Events pre_events;
    std::vector<uint64_t> live_ids = {id};
    PrepareDecodeSlots(live_ids, pre_events);
    if (live_ids.empty()) {
      if (logit_view_) logit_view_->Clear();
      return pre_events;
    }

    Glm5NextGpuRequest& r = requests_.at(id);
    const int remaining = r.req.max_tokens - r.generated;
    const int room_ctx = r.State().max_ctx - r.State().pos;
    const auto route = r.sampling_opts.Route(dw_.cfg.geom);
    if (!mtp_enabled_ || !rollback_ || r.req.spec <= 0 || remaining <= 1 || room_ctx <= 1 || route.single_step) {
      Events ev = Step({id});
      pre_events.insert(pre_events.end(), std::make_move_iterator(ev.begin()), std::make_move_iterator(ev.end()));
      return pre_events;
    }
    ws_.moe_route = route.moe;

    auto is_stop = [&](int tok) -> bool {
      const bool hit_eos = r.req.default_stop && glm5next::IsGlm5NextEos(dw_.cfg, tok);
      const bool hit_id = std::find(r.req.stop_ids.begin(), r.req.stop_ids.end(), tok) != r.req.stop_ids.end();
      return hit_eos || hit_id;
    };

    const int vocab = dw_.cfg.geom.vocab_size;
    const bool exact_mode = crucible::NumericsExact();
    const int max_ws_drafts = std::min(ws_.max_r, ws_.max_logit_rows) - 1;
    const bool pool_tight = kv_mgr_->IsPoolTight();
    const int page_room =
        pool_tight ? std::max(1, kv_mgr_->SequenceRemainingInCurrentPage(r.pool_seq_id)) : room_ctx;
    int eff_room = std::min({room_ctx, page_room, int(crucible::glm5next::kGlm5NextKvPageTokens)});
    if (r.can_cache && kv_mgr_->SpillStore()) eff_room = std::min(eff_room, 512 - r.State().pos % 512);
    const int k_copy_cap = std::min({r.req.lookup, crucible::glm5next::Glm5NextKdaRollbackBuffer::kMaxDraftTokens,
                                     remaining - 1, eff_room - 1, max_ws_drafts});
    const int k_cap = std::min({r.req.spec, crucible::glm5next::Glm5NextAdaptiveDraftState::kMaxDepth, remaining - 1,
                                eff_room - 1, max_ws_drafts});
    if (k_copy_cap <= 0 && k_cap <= 0) {
      Events ev = Step({id});
      pre_events.insert(pre_events.end(), std::make_move_iterator(ev.begin()), std::make_move_iterator(ev.end()));
      return pre_events;
    }

    auto drafts = (k_copy_cap > 0) ? r.CopyDraft(k_copy_cap, dw_.cfg) : std::vector<int>{};
    const bool copied = !drafts.empty();
    const int k_draft = exact_mode ? k_cap : r.adaptive_draft.ChooseDraftDepth(k_cap, 1);
    if (!copied && k_draft <= 0) {
      r.adaptive_draft.Observe(0, 0, 0, nullptr, k_cap);
      Events ev = Step({id});
      pre_events.insert(pre_events.end(), std::make_move_iterator(ev.begin()), std::make_move_iterator(ev.end()));
      return pre_events;
    }

    const double t0 = glm5next::SteadyNowSeconds();
    bool mutated = false;
    try {
      const int saved_pos = r.State().pos;
      const int prev_last_tok = r.last_token;
      rollback_->CaptureMtpOnly(r.State(), nullptr);
      mutated = true;

      crucible::glm5next::Glm5NextMtpDraftChainResult chain;
      if (!copied) {
        {
          auto sampler = r.NewSampler(k_draft);
          float early_floors[crucible::glm5next::Glm5NextAdaptiveDraftState::kMaxDepth]{};
          const float* early_ptr = nullptr;
          if (!exact_mode && !sampler && !r.adaptive_draft.ProbeDue() && k_draft > 1) {
            for (int j = 0; j < crucible::glm5next::Glm5NextAdaptiveDraftState::kMaxDepth; ++j) {
              early_floors[j] = crucible::glm5next::Glm5NextAdaptiveDraftState::VerifyConfidenceFloor(j, 1);
            }
            early_ptr = early_floors;
          }
          chain = crucible::glm5next::RunGlm5NextMtpDraftChainProbsTu(
              dw_, r.State(), prev_last_tok, k_draft, ws_, /*compute_probs=*/!exact_mode, nullptr, sampler.get(),
              early_ptr);
        }
        if (!exact_mode) r.draft_feedback.Calibrate(chain.probs, r.adaptive_draft);
        const int avail_raw = static_cast<int>(chain.tokens.size());
        const int conf_keep =
            exact_mode ? avail_raw : r.adaptive_draft.PruneByConfidence(chain.probs.data(), avail_raw, 1);
        drafts.reserve(static_cast<size_t>(conf_keep));
        for (int j = 0; j < conf_keep; ++j) {
          const int d = chain.tokens[static_cast<size_t>(j)];
          if (d < 0 || d >= vocab || is_stop(d)) break;
          drafts.push_back(d);
        }
      }
      if (drafts.empty()) {
        rollback_->RestoreMtpOnly(r.State(), nullptr);
        if (!exact_mode) r.adaptive_draft.Observe(static_cast<int>(chain.tokens.size()), 0, 0, chain.probs.data(), k_cap);
        mutated = false;
        Events ev = Step({id});
        pre_events.insert(pre_events.end(), std::make_move_iterator(ev.begin()), std::make_move_iterator(ev.end()));
        return pre_events;
      }

      // Reserve/ensure page capacity for the full speculative length (1 + k) BEFORE launching verify forward.
      {
        const uint32_t base_need = kv_mgr_->PagesNeededToAppend(r.pool_seq_id, 1);
        const uint32_t spec_need = kv_mgr_->PagesNeededToAppend(r.pool_seq_id, 1u + drafts.size());
        if (spec_need > base_need) {
          kv_mgr_->TryExpandForSpeculativePages(spec_need);
        }
        const uint64_t avail_now = kv_mgr_->AllocatableAndEvictablePages();
        uint64_t avail_extra = (avail_now > base_need) ? (avail_now - base_need) : 0u;
        const int keep = kv_mgr_->ClampSpeculativeDraftsToCapacity(r.pool_seq_id, static_cast<int>(drafts.size()),
                                                                   avail_extra);
        if (keep < static_cast<int>(drafts.size())) {
          drafts.resize(static_cast<size_t>(keep));
        }
      }
      if (drafts.empty()) {
        rollback_->RestoreMtpOnly(r.State(), nullptr);
        mutated = false;
        Events ev = Step({id});
        pre_events.insert(pre_events.end(), std::make_move_iterator(ev.begin()), std::make_move_iterator(ev.end()));
        return pre_events;
      }

      const int k = static_cast<int>(drafts.size());
      std::vector<int> verify_toks;
      verify_toks.reserve(static_cast<size_t>(k + 1));
      verify_toks.push_back(prev_last_tok);
      verify_toks.insert(verify_toks.end(), drafts.begin(), drafts.end());

      const auto plan = BatchTarget({&id, 1});
      ScopedHeadScreenHint head(ws_, plan.hint);
      sampling::CandidateRows candidates;
      std::vector<float> vlogits;
      std::vector<int> vargmax;
      const crucible::FamilyAblationPass abl_pass = crucible::MakeSingleRowAblationPass(abl_, r.req.ablate);
      if (plan.can_compact) {
        vargmax = crucible::glm5next::RunGlm5NextForwardArgmaxTu(
            dw_, verify_toks, nullptr, nullptr, r.State(), ws_, /*last_row_only=*/false, /*warm_mtp=*/false, nullptr,
            rollback_.get(), abl_pass);
        if (!plan.all_greedy) candidates = ReadShortlist(k + 1, plan.max_top_k, vlogits);
      } else {
        vlogits = crucible::glm5next::RunGlm5NextForwardTu(
            dw_, verify_toks, nullptr, nullptr, r.State(), ws_, /*last_row_only=*/false, /*warm_mtp=*/false, nullptr,
            rollback_.get(), abl_pass);
      }

      auto [emitted, n_accepted, stopped, done] = r.Verify(drafts, 0, vocab, vargmax, vlogits, candidates, copied, is_stop);

      if (copied) r.history->ObserveCopy(k, n_accepted);
      else if (!exact_mode) {
        r.adaptive_draft.Observe(static_cast<int>(chain.tokens.size()), k, n_accepted, chain.probs.data(), k_cap);
      }

      if (!done) {
        const int H = dw_.cfg.geom.hidden_size;
        if (n_accepted < k) {
          crucible::glm5next::RunGlm5NextRestoreVerifyStepTu(
              *rollback_, n_accepted, r.State(),
              ws_.mtp_trunk_h + static_cast<size_t>(n_accepted) * static_cast<size_t>(H), nullptr);
        }
        int anchor_rebuild = -1;
        if (rollback_->save_mtp_idx || copied) {
          rollback_->RestoreMtpIdxAndPrevHidden(r.State(), ws_.prev_last_hidden, nullptr);
          anchor_rebuild = prev_last_tok;
        }
        crucible::glm5next::Glm5NextMtpWarmSlot ws_slot;
        ws_slot.state = &r.State();
        ws_slot.d_prev_hidden = ws_.prev_last_hidden;
        ws_slot.d_trunk_hidden = ws_.mtp_trunk_h;
        ws_slot.tokens.assign(emitted.begin(), emitted.begin() + n_accepted);
        ws_slot.anchor_token = anchor_rebuild;
        ws_slot.mtp_pos0 = saved_pos;
        ws_slot.set_exact_watermark = true;
        crucible::glm5next::RunGlm5NextWarmAcceptedMtpMultiSlotTu(dw_, {std::move(ws_slot)}, ws_, nullptr,
                                                                  /*sync_stream=*/false);
      }

      r.decode_seconds += std::max(0.0, glm5next::SteadyNowSeconds() - t0);
      const size_t tail_idx = emitted.size() - 1u;
      if (logit_view_) {
        if (plan.all_greedy || !candidates.empty()) {
          logit_view_->SetGpu(ws_.logits, {static_cast<int>(tail_idx)}, {r.id});
        } else {
          const float* tail_row = vlogits.data() + tail_idx * static_cast<size_t>(vocab);
          logit_view_->SetHost(std::vector<float>(tail_row, tail_row + vocab), {r.id});
        }
      }

      r.has_draft = true;
      r.draft_proposed += k;
      r.draft_accepted += n_accepted;
      r.draft_steps += 1;

      std::vector<int> committed_kv;
      committed_kv.reserve(static_cast<size_t>(1 + n_accepted));
      committed_kv.push_back(prev_last_tok);
      for (int ai = 0; ai < n_accepted; ++ai) committed_kv.push_back(emitted[static_cast<size_t>(ai)]);
      r.committed_tokens.insert(r.committed_tokens.end(), committed_kv.begin(), committed_kv.end());

      Events out = std::move(pre_events);
      out.reserve(out.size() + emitted.size() + (done ? 1 : 0));
      for (int tok : emitted) {
        r.Record(tok, dw_.cfg.geom);
        Event ev;
        ev.kind = CRUCIBLE_EVENT_TOKEN;
        ev.request_id = r.id;
        ev.slot_generation = r.slot_generation;
        ev.token = tok;
        ev.prompt_tokens = r.req.ids.size();
        ev.completion_tokens = uint64_t(r.generated);
        ev.slot_context = r.State().max_ctx;
        out.push_back(ev);
      }
      if (done) {
        CommitAndFinishDecode(r, committed_kv, /*capture_ckpt=*/(n_accepted == k));
        Event d;
        d.kind = CRUCIBLE_EVENT_DONE;
        d.request_id = r.id;
        d.slot_generation = r.slot_generation;
        d.stopped = stopped;
        d.prompt_tokens = r.req.ids.size();
        d.completion_tokens = uint64_t(r.generated);
        d.slot_context = r.State().max_ctx;
        r.SetDoneMetrics(d);
        d.has_draft = r.has_draft;
        d.draft_proposed = r.draft_proposed;
        d.draft_accepted = r.draft_accepted;
        d.draft_steps = r.draft_steps;
        out.push_back(d);
        requests_.erase(r.id);
      } else {
        std::vector<std::pair<uint64_t, std::vector<int>>> one;
        one.emplace_back(r.id, std::move(committed_kv));
        CommitSurvivingVerifyTokens(one, out);
      }
      return out;
    } catch (...) {
      if (logit_view_) logit_view_->ClearIfGpu(ws_.logits);
      if (mutated) poisoned_ = true;
      throw;
    }
  }

  void Settle() override { HIP_OK(hipDeviceSynchronize()); }

  void Close(uint64_t id) override {
    auto it = requests_.find(id);
    if (it == requests_.end()) return;
    FinishRequest(it->second, /*keep_in_cache=*/it->second.can_cache, /*capture_ckpt=*/true);
    requests_.erase(it);
  }

 private:
  // Whether the tenant of the request may reuse the state at its position: every row ran with the experts that the tenant
  // names, and the MTP rows are complete.
  static bool CanShareState(const Glm5NextGpuRequest& r) {
    return r.can_cache && r.shared_rows.Cover(r.State().pos) && (!r.warm_mtp || r.State().mtp_warmed_pos + 1 >= r.State().pos);
  }

  void CanonicalizeSlotBlocks(Glm5NextGpuRequest& r) {
    if (!r.can_cache || !kv_mgr_) return;
    const int written = r.warm_mtp ? std::min(r.State().pos, r.State().mtp_warmed_pos + 1) : r.State().pos;
    const size_t blocks = r.shared_rows.Clamp(std::max(0, written)) / crucible::glm5next::kGlm5NextKvPageTokens;
    if (blocks) kv_mgr_->CanonicalizeCompletedBlocks(r.slot_idx, r.pool_seq_id, blocks);
  }

  void UpdateRequestPoolMetrics(Glm5NextGpuRequest& r) const {
    if (!kv_mgr_ || !storage_) return;
    const auto counts = kv_mgr_->Pool().Counts();
    r.cache_bytes = uint64_t(counts.cold_cached_pages) * kv_mgr_->Geom().page_payload_bytes;
    r.device_bytes = uint64_t(kv_mgr_->Pool().AllocatedSegments()) *
                         kv_mgr_->Geom().SegmentAllocBytes(kv_mgr_->Pool().PagesPerSegment()) +
                     storage_->FixedSlotsBytes();
    r.checkpoint_bytes = kv_mgr_->Geom().kda_checkpoint_bytes;
  }

  void FinishRequest(Glm5NextGpuRequest& r, bool keep_in_cache, bool capture_ckpt) {
    if (kv_mgr_) {
      if (keep_in_cache && r.State().pos > 0) {
        CanonicalizeSlotBlocks(r);
        if (capture_ckpt && r.State().pos > r.cached_tokens &&
            size_t(r.State().pos) == kv_mgr_->SequencePoolTokenCount(r.pool_seq_id) &&
            size_t(r.State().pos) <= r.committed_tokens.size() && CanShareState(r)) {
          kv_mgr_->CaptureCheckpoint(r.slot_idx, r.pool_seq_id, r.eff_tenant,
                                     std::span<const int>(r.committed_tokens).first(size_t(r.State().pos)),
                                     r.images, r.req.cache_control == "refresh");
        }
      }
      UpdateRequestPoolMetrics(r);
      kv_mgr_->ReleaseSequence(r.slot_idx, r.pool_seq_id, keep_in_cache);
    }
    if (storage_ && r.slot_idx >= 0) {
      storage_->ReleaseSlot(r.slot_idx);
      r.slot_idx = -1;
    }
  }

  void CommitAndFinishDecode(Glm5NextGpuRequest& r, std::span<const int> committed, bool capture_ckpt) {
    bool commit_ok = true;
    if (kv_mgr_ && !committed.empty() && r.can_cache) {
      const auto res = kv_mgr_->CommitDecodeTokens(r.slot_idx, r.pool_seq_id, committed, CanShareState(r),
                                                   /*allow_preempt=*/false, [](uint64_t) {});
      commit_ok = (res == glm5next::Glm5NextPagedKvManager::CommitOutcome::Ok);
    }
    FinishRequest(r, r.can_cache, capture_ckpt && commit_ok);
  }

  void PauseVictimBySeq(uint64_t victim_seq_id, Events& out) {
    uint64_t victim_req_id = 0;
    for (const auto& [rid, req] : requests_) {
      if (req.pool_seq_id == victim_seq_id) {
        victim_req_id = rid;
        break;
      }
    }
    if (victim_req_id == 0) return;
    Glm5NextGpuRequest& v = requests_.at(victim_req_id);
    if (v.can_cache && v.State().pos > 0 && size_t(v.State().pos) <= v.committed_tokens.size()) {
      CanonicalizeSlotBlocks(v);
      // Only capture a checkpoint when GPU state and KvPagePool are synchronized (never mid-overflow-commit)
      // and at least one token was computed beyond the restored prefix (replay > 0).
      if (v.State().pos > v.cached_tokens &&
          size_t(v.State().pos) == kv_mgr_->SequencePoolTokenCount(v.pool_seq_id) && CanShareState(v)) {
        kv_mgr_->CaptureCheckpoint(v.slot_idx, v.pool_seq_id, v.eff_tenant,
                                   std::span<const int>(v.committed_tokens).first(size_t(v.State().pos)),
                                   v.images, /*refresh=*/true);
      }
    }
    kv_mgr_->PauseSequence(v.slot_idx, v.pool_seq_id, /*keep_in_cache=*/v.can_cache);
    storage_->ReleaseSlot(v.slot_idx);
    v.slot_idx = -1;

    Event pev;
    pev.kind = kEventPaused;
    pev.request_id = v.id;
    pev.slot_generation = v.slot_generation;
    pev.message = "kv_pool_lifo";
    out.push_back(std::move(pev));
    requests_.erase(victim_req_id);
  }

  Event MakePoolLimitDoneEvent(Glm5NextGpuRequest& r) {
    UpdateRequestPoolMetrics(r);
    Event d;
    d.kind = CRUCIBLE_EVENT_DONE;
    d.request_id = r.id;
    d.slot_generation = r.slot_generation;
    d.stopped = false;
    d.pool_limit = true;
    d.prompt_tokens = r.req.ids.size();
    d.completion_tokens = uint64_t(r.generated);
    d.slot_context = r.State().max_ctx;
    r.SetDoneMetrics(d);
    d.has_draft = r.has_draft;
    d.draft_proposed = r.draft_proposed;
    d.draft_accepted = r.draft_accepted;
    d.draft_steps = r.draft_steps;
    return d;
  }

  void PrepareDecodeSlots(std::vector<uint64_t>& live_ids, Events& out) {
    if (!kv_mgr_ || live_ids.empty()) return;
    std::vector<uint64_t> ordered = live_ids;
    std::sort(ordered.begin(), ordered.end(), [&](uint64_t a, uint64_t b) {
      return kv_mgr_->SequenceAdmitOrder(requests_.at(a).pool_seq_id) <
             kv_mgr_->SequenceAdmitOrder(requests_.at(b).pool_seq_id);
    });
    uint32_t reserved_pages = 0;
    for (uint64_t id : ordered) {
      auto it = requests_.find(id);
      if (it == requests_.end()) continue;
      Glm5NextGpuRequest& r = it->second;
      const uint32_t need_here = kv_mgr_->PagesNeededToAppend(r.pool_seq_id, 1);
      const auto outcome = kv_mgr_->EnsureCapacityForStep(
          r.pool_seq_id, 1, /*allow_preempt=*/true,
          [&](uint64_t victim_seq) { PauseVictimBySeq(victim_seq, out); }, reserved_pages);
      if (outcome == glm5next::Glm5NextPagedKvManager::CommitOutcome::Ok) {
        reserved_pages += need_here;
      }
      // C1: Never emit a zero-token `done` on SingleSessionCeiling here (batch-v1 requires a `token` event
      // before `done`). Leave the sole surviving sequence in `live_ids` so 1-token forward writes into its
      // private overflow page, emits its `token` event, and lets CommitSurvivingDecodeTokens/VerifyTokens
      // emit `done` (`pool_limit: true`) immediately after the token event!
    }
    live_ids.erase(std::remove_if(live_ids.begin(), live_ids.end(),
                                  [&](uint64_t id) { return !requests_.contains(id); }),
                   live_ids.end());
  }

  void CommitSurvivingDecodeTokens(const std::vector<std::pair<uint64_t, int>>& commits, Events& out) {
    if (commits.empty() || !kv_mgr_) return;
    std::vector<std::pair<uint64_t, int>> ordered = commits;
    std::sort(ordered.begin(), ordered.end(), [&](const auto& a, const auto& b) {
      const uint64_t oa = requests_.contains(a.first) ? kv_mgr_->SequenceAdmitOrder(requests_.at(a.first).pool_seq_id) : UINT64_MAX;
      const uint64_t ob = requests_.contains(b.first) ? kv_mgr_->SequenceAdmitOrder(requests_.at(b.first).pool_seq_id) : UINT64_MAX;
      return oa < ob;
    });
    for (const auto& [req_id, tok] : ordered) {
      auto it = requests_.find(req_id);
      if (it == requests_.end()) continue;
      Glm5NextGpuRequest& r = it->second;
      const auto outcome = kv_mgr_->CommitDecodeTokens(
          r.slot_idx, r.pool_seq_id, std::span<const int>(&tok, 1), CanShareState(r), /*allow_preempt=*/true,
          [&](uint64_t victim_seq) { PauseVictimBySeq(victim_seq, out); });
      if (outcome == glm5next::Glm5NextPagedKvManager::CommitOutcome::SingleSessionCeiling) {
        if (requests_.contains(req_id)) {
          Glm5NextGpuRequest& rr = requests_.at(req_id);
          FinishRequest(rr, rr.can_cache, /*capture_ckpt=*/false);
          out.push_back(MakePoolLimitDoneEvent(rr));
          requests_.erase(req_id);
        }
      } else if (outcome == glm5next::Glm5NextPagedKvManager::CommitOutcome::Ok && CanShareState(r)) {
        const int new_pos = r.State().pos;
        const int prev_pos = new_pos - 1;
        if (new_pos > 0 && prev_pos >= 0 && (prev_pos / 512) < (new_pos / 512) &&
            size_t(new_pos) == kv_mgr_->SequencePoolTokenCount(r.pool_seq_id) &&
            size_t(new_pos) <= r.committed_tokens.size()) {
          kv_mgr_->CaptureCheckpoint(r.slot_idx, r.pool_seq_id, r.eff_tenant,
                                     std::span<const int>(r.committed_tokens).first(size_t(new_pos)),
                                     r.images, /*refresh=*/false);
        }
      }
    }
  }

  void CommitSurvivingVerifyTokens(std::vector<std::pair<uint64_t, std::vector<int>>>& commits, Events& out) {
    if (commits.empty() || !kv_mgr_) return;
    std::sort(commits.begin(), commits.end(), [&](const auto& a, const auto& b) {
      const uint64_t oa = requests_.contains(a.first) ? kv_mgr_->SequenceAdmitOrder(requests_.at(a.first).pool_seq_id) : UINT64_MAX;
      const uint64_t ob = requests_.contains(b.first) ? kv_mgr_->SequenceAdmitOrder(requests_.at(b.first).pool_seq_id) : UINT64_MAX;
      return oa < ob;
    });
    for (const auto& [req_id, toks] : commits) {
      auto it = requests_.find(req_id);
      if (it == requests_.end()) continue;
      Glm5NextGpuRequest& r = it->second;
      const auto outcome = kv_mgr_->CommitDecodeTokens(
          r.slot_idx, r.pool_seq_id, toks, CanShareState(r), /*allow_preempt=*/true,
          [&](uint64_t victim_seq) { PauseVictimBySeq(victim_seq, out); });
      if (outcome == glm5next::Glm5NextPagedKvManager::CommitOutcome::SingleSessionCeiling) {
        if (requests_.contains(req_id)) {
          Glm5NextGpuRequest& rr = requests_.at(req_id);
          FinishRequest(rr, rr.can_cache, /*capture_ckpt=*/false);
          out.push_back(MakePoolLimitDoneEvent(rr));
          requests_.erase(req_id);
        }
      } else if (outcome == glm5next::Glm5NextPagedKvManager::CommitOutcome::Ok && CanShareState(r)) {
        const int new_pos = r.State().pos;
        const int prev_pos = new_pos - static_cast<int>(toks.size());
        if (new_pos > 0 && prev_pos >= 0 && (prev_pos / 512) < (new_pos / 512) &&
            size_t(new_pos) == kv_mgr_->SequencePoolTokenCount(r.pool_seq_id) &&
            size_t(new_pos) <= r.committed_tokens.size()) {
          kv_mgr_->CaptureCheckpoint(r.slot_idx, r.pool_seq_id, r.eff_tenant,
                                     std::span<const int>(r.committed_tokens).first(size_t(new_pos)),
                                     r.images, /*refresh=*/false);
        }
      }
    }
  }

  bool WillFinishOnToken(const Glm5NextGpuRequest& r, int tok) const noexcept {
    if (r.req.max_tokens <= 0) return true;
    const bool hit_eos = r.req.default_stop && glm5next::IsGlm5NextEos(dw_.cfg, tok);
    const bool hit_stop = std::find(r.req.stop_ids.begin(), r.req.stop_ids.end(), tok) != r.req.stop_ids.end();
    return hit_eos || hit_stop || (r.generated + 1 >= r.req.max_tokens);
  }

  Events FailRequestRecoverable(Glm5NextGpuRequest& r, std::string msg, bool /*truncate_slot*/ = false) {
    Event ev;
    ev.kind = CRUCIBLE_EVENT_ERROR;
    ev.request_id = r.id;
    ev.slot_generation = r.slot_generation;
    ev.message = std::move(msg);
    const uint64_t rid = r.id;
    FinishRequest(r, /*keep_in_cache=*/false, /*capture_ckpt=*/false);
    requests_.erase(rid);
    return {ev};
  }

  glm5next::TargetPlan BatchTarget(std::span<const uint64_t> ids) const {
    glm5next::TargetPlan plan;
    for (const auto id : ids) plan.Include(requests_.at(id).sampling_opts);
    if (!dw_.FrontQ2() || abl_ || NumericsExact()) plan.hint = HeadScreenHint::kExact;
    return plan;
  }

  std::optional<glm5next::StepRoute> BatchRoute(std::span<const uint64_t> ids) const {
    const auto route = requests_.at(ids.front()).sampling_opts.Route(dw_.cfg.geom);
    for (const auto id : ids.subspan(1)) {
      if (requests_.at(id).sampling_opts.Route(dw_.cfg.geom) != route) return std::nullopt;
    }
    return route;
  }

  Events SplitStep(const std::vector<uint64_t>& ids, bool verify, bool single = false) {
    const size_t vocab = size_t(dw_.cfg.geom.vocab_size);
    std::vector<float> agg(logit_view_ ? ids.size() * vocab : 0);
    auto route = [&](uint64_t id) { return requests_.at(id).sampling_opts.Route(dw_.cfg.geom); };
    auto is_live = [&](uint64_t id) { return requests_.contains(id); };
    try {
      auto out = glm5next::SplitStepsLive(ids, single, route, is_live, [&](const auto& live_group, auto index) {
        if (logit_view_) logit_view_->Clear();
        Events events = verify ? VerifyStep(live_group) : Step(live_group);
        // The next group can overwrite the same device workspace; copy only rows actually produced.
        if (logit_view_) {
          const size_t n_rows = logit_view_->RowCount(vocab);
          const auto& row_ids = logit_view_->row_request_ids;
          const size_t count = std::min(n_rows, row_ids.size());
          for (size_t i = 0; i < count; ++i) {
            const size_t dst_idx = index(row_ids[i]);
            if (dst_idx < ids.size()) {
              logit_view_->CopyRows(i, 1, vocab, agg.data() + dst_idx * vocab);
            }
          }
        }
        return events;
      });
      if (logit_view_) logit_view_->SetHost(std::move(agg), ids);
      return out;
    } catch (...) {
      // An earlier slot may already have advanced, even if the failing call did not start its pass.
      poisoned_ = true;
      throw;
    }
  }

  struct PreparedChunkImage {
    size_t index = 0;
    int grid_h = 0;
    int grid_w = 0;
    std::vector<float> cthw;
  };

  std::vector<PreparedChunkImage> PrepareChunkImages(Glm5NextGpuRequest& r, size_t chunk_off, size_t chunk_end) const {
    const auto& v = dw_.cfg.vision;
    std::vector<PreparedChunkImage> out;
    for (size_t i = 0; i < r.images.size(); ++i) {
      const auto& img = r.images[i];
      const size_t img_s = static_cast<size_t>(img.offset);
      const size_t img_e = static_cast<size_t>(img.End(v));
      if (img_s < chunk_end && img_e > chunk_off && r.encoded_image_flags[i] == 0u) {
        const std::vector<uint8_t> rgb =
            (i < r.staged_images.size()) ? glm5next::ConsumeGlm5NextStagedImage(r.staged_images[i], img)
                                         : glm5next::ReadGlm5NextImageRgb(img);
        std::vector<float> cthw =
            glm5next::NormalizeGlm5NextRgbToCthw(rgb, img.height, img.width, v.temporal_patch_size);
        out.push_back({i, img.height / v.patch_size, img.width / v.patch_size, std::move(cthw)});
      }
    }
    return out;
  }

  void EncodePreparedChunkImages(Glm5NextGpuRequest& r, const std::vector<PreparedChunkImage>& prepared) {
    const auto& v = dw_.cfg.vision;
    for (const auto& item : prepared) {
      const auto& img = r.images[item.index];
      std::vector<float> emb =
          crucible::glm5next::RunGlm5NextVisionTu(dw_, item.cthw.data(), item.grid_h, item.grid_w, ws_, nullptr);
      r.encoded_spans[item.index] = {img.offset, img.End(v), std::move(emb)};
      r.encoded_image_flags[item.index] = 1u;
      ++vision_images_encoded_;
    }
  }

  static void ReleaseConsumedImageSpans(Glm5NextGpuRequest& r, size_t cursor_end) noexcept {
    for (size_t i = 0; i < r.encoded_spans.size(); ++i) {
      if (r.encoded_image_flags[i] == 1u && static_cast<size_t>(r.encoded_spans[i].end) <= cursor_end) {
        r.encoded_spans[i].embeds.clear();
        r.encoded_spans[i].embeds.shrink_to_fit();
        r.encoded_image_flags[i] = 2u;
      }
    }
  }

  void ValidateStepIds(const std::vector<uint64_t>& ids) const {
    if (ids.empty()) throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "glm5next GPU session: empty step request_ids");
    std::set<uint64_t> seen;
    for (uint64_t id : ids) {
      if (!seen.insert(id).second) {
        throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "glm5next GPU session: duplicate request id in step");
      }
      auto it = requests_.find(id);
      if (it == requests_.end()) throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "glm5next GPU session: unknown request");
      if (!it->second.prefilled) {
        throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "glm5next GPU session: request not prefilled");
      }
    }
  }

  // A common maximum k is safe for mixed requests. Each row sorts by the
  // original tie rule and cuts to its own k before normalization.
  sampling::CandidateRows ReadShortlist(int rows, int k, std::vector<float>& full) {
    const int vocab = dw_.cfg.geom.vocab_size;
    auto result = shortlist_.Select(ws_.logits, rows, vocab, vocab, k);
    if (result.empty()) {
      full.resize(size_t(rows) * vocab);
      HIP_OK(hipMemcpy(full.data(), ws_.logits, full.size() * sizeof(float), hipMemcpyDeviceToHost));
    }
    return result;
  }

  Events EmitGreedyTokenNoErase(Glm5NextGpuRequest& r, int tok) {
    Events out;
    if (r.req.max_tokens <= 0) {
      Event done;
      done.kind = CRUCIBLE_EVENT_DONE;
      done.request_id = r.id;
      done.slot_generation = r.slot_generation;
      done.prompt_tokens = r.req.ids.size();
      done.completion_tokens = 0;
      done.slot_context = r.State().max_ctx;
      r.SetDoneMetrics(done);
      out.push_back(done);
      return out;
    }
    if (r.penalties.Active()) r.penalties.Add(tok);
    r.Record(tok, dw_.cfg.geom);
    const bool hit_eos = r.req.default_stop && glm5next::IsGlm5NextEos(dw_.cfg, tok);
    const bool hit_stop = std::find(r.req.stop_ids.begin(), r.req.stop_ids.end(), tok) != r.req.stop_ids.end();
    const bool stopped = hit_eos || hit_stop;

    Event tok_ev;
    tok_ev.kind = CRUCIBLE_EVENT_TOKEN;
    tok_ev.request_id = r.id;
    tok_ev.slot_generation = r.slot_generation;
    tok_ev.token = tok;
    tok_ev.prompt_tokens = r.req.ids.size();
    tok_ev.completion_tokens = uint64_t(r.generated);
    tok_ev.slot_context = r.State().max_ctx;
    out.push_back(tok_ev);

    if (stopped || r.generated >= r.req.max_tokens) {
      Event done;
      done.kind = CRUCIBLE_EVENT_DONE;
      done.request_id = r.id;
      done.slot_generation = r.slot_generation;
      done.stopped = stopped;
      done.prompt_tokens = r.req.ids.size();
      done.completion_tokens = uint64_t(r.generated);
      done.slot_context = r.State().max_ctx;
      r.SetDoneMetrics(done);
      done.has_draft = r.has_draft;
      done.draft_proposed = r.draft_proposed;
      done.draft_accepted = r.draft_accepted;
      done.draft_steps = r.draft_steps;
      out.push_back(done);
    }
    return out;
  }

  Events EmitGreedyToken(Glm5NextGpuRequest& r, int tok) {
    const uint64_t rid = r.id;
    const bool done_now = WillFinishOnToken(r, tok);
    if (done_now) FinishRequest(r, r.can_cache, /*capture_ckpt=*/true);
    Events out = EmitGreedyTokenNoErase(r, tok);
    if (done_now) requests_.erase(rid);
    return out;
  }

  Events EmitSampled(Glm5NextGpuRequest& r, const float* row_logits, int vocab) {
    if (r.req.max_tokens <= 0) return EmitGreedyToken(r, 0);
    const uint64_t draw_pos = r.NextPosition();
    const int tok = glm5next::SampleGlm5NextToken(row_logits, vocab, r.sampling_opts.Active(), r.penalties, draw_pos);
    return EmitGreedyToken(r, tok);
  }

  const crucible::glm5next::Glm5NextDeviceWeights& dw_;
  const crucible::FamilyDeviceAblation* abl_ = nullptr;
  crucible::glm5next::Glm5NextDeviceWorkspace ws_;
  sampling::GpuShortlist shortlist_;
  std::unique_ptr<crucible::glm5next::Glm5NextKdaRollbackBuffer> rollback_;
  std::vector<std::unique_ptr<crucible::glm5next::Glm5NextKdaRollbackBuffer>> conc_rollbacks_;
  SessionInfo info_;
  bool mtp_enabled_ = false;
  int prefill_checkpoint_interval_ = 0;
  Glm5NextGpuLogitView* logit_view_ = nullptr;
  std::unique_ptr<Glm5NextGpuPagedStorage> storage_;
  std::unique_ptr<glm5next::Glm5NextPagedKvManager> kv_mgr_;
  uint64_t next_generation_ = 1;
  uint64_t next_pool_seq_id_ = 0;
  uint64_t vision_images_encoded_ = 0;
  bool poisoned_ = false;
  std::map<uint64_t, Glm5NextGpuRequest> requests_;
};

class Glm5NextGpuEngine final : public EngineBackend {
 public:
  explicit Glm5NextGpuEngine(const LoadConfig& config, bool batch_serve = false)
      : cfg_(glm5next::LoadValidatedConfig(config.checkpoint)),
        checkpoint_path_(config.checkpoint),
        mtp_enabled_(config.mtp_window != 0),
        vision_enabled_(config.vision) {
    if (cfg_.geom.n_routed_experts > 0 && cfg_.geom.num_experts_per_tok > 0) {
      const int group_cap = (cfg_.geom.n_group > 0)
                                ? (cfg_.geom.n_routed_experts / cfg_.geom.n_group) * cfg_.geom.topk_group
                                : cfg_.geom.n_routed_experts;
      const int max_top_k = std::min({cfg_.geom.n_routed_experts, group_cap, crucible::kMaxRuntimeMoeTopK});
      try {
        const auto moe_cfg = crucible::MoeRoutingConfigFromEnv(
            cfg_.geom.num_experts_per_tok, cfg_.geom.n_routed_experts, max_top_k);
        cfg_.geom.native_num_experts_per_tok = cfg_.geom.num_experts_per_tok;
        cfg_.geom.num_experts_per_tok = moe_cfg.top_k;
        cfg_.geom.moe_alpha_norm = moe_cfg.alpha_norm;
        if (moe_cfg.IsOverride() || moe_cfg.alpha_norm) {
          std::fprintf(stderr, "glm5next moe routing: top_k=%d (native=%d) alpha_norm=%d\n",
                       cfg_.geom.num_experts_per_tok, cfg_.geom.native_num_experts_per_tok,
                       cfg_.geom.moe_alpha_norm ? 1 : 0);
        }
      } catch (const std::invalid_argument& e) {
        throw Failure(CRUCIBLE_E_CONFIG, e.what());
      }
    }
    const int ctx = config.context > 0 ? config.context : cfg_.geom.max_position_embeddings;
    if (ctx <= 0 || ctx > cfg_.geom.max_position_embeddings) {
      throw Failure(CRUCIBLE_E_CONFIG, "glm5next GPU plugin: requested context exceeds max_position_embeddings");
    }
    const int prefill = config.prefill_rows > 0 ? config.prefill_rows : std::min(2048, ctx);

    namespace fs = std::filesystem;
    const fs::path dir(config.checkpoint);
    // Only batch-v1 consumes token IDs exclusively. The raw engine API can call CopyLogits after any step.
    bool screen, forced = false;
    try {
      screen = HeadScreenFromEnv(&forced) && batch_serve;
    } catch (const std::invalid_argument& e) {
      throw Failure(CRUCIBLE_E_CONFIG, e.what());
    }
    const bool has_weights = fs::exists(dir / "model.safetensors.index.json");
    if (has_weights) {
      try {
        device_weights_ = std::make_unique<crucible::glm5next::Glm5NextDeviceWeights>(
            crucible::glm5next::LoadGlm5NextGpuWeightsFromCheckpoint(config.checkpoint, cfg_));
        if ((mtp_enabled_ || screen) && !NumericsExact()) {
          using Mode = crucible::glm5next::Glm5NextHeadMode;
          if (screen) device_weights_->head_mode = forced ? Mode::kOn : Mode::kAuto;
          crucible::glm5next::RunGlm5NextInitDraftHeadQ2Tu(*device_weights_, AvailableHostMemoryForStart().value_or(0), nullptr);
          if (!device_weights_->draft_head_q2_vocab) device_weights_->head_mode = Mode::kOff;
        }
      } catch (const Failure&) {
        throw;
      } catch (const crucible::FatalError&) {
        throw;
      } catch (const std::bad_alloc&) {
        throw;
      } catch (const std::exception& e) {
        throw Failure(CRUCIBLE_E_ENGINE, e.what());
      }
    }

    try {
      const crucible::AblationGeometry abl_geom{cfg_.geom.num_hidden_layers, cfg_.geom.hidden_size, 0, false,
                                                "glm5next"};
      ablation_ = crucible::LoadFamilyDeviceAblationFromEnv(abl_geom);
    } catch (const std::exception& e) {
      throw Failure(CRUCIBLE_E_CONFIG, std::string("CRUCIBLE_ABLATE error: ") + e.what());
    }

    info_.vocab = cfg_.geom.vocab_size;
    info_.context = ctx;
    info_.prefill_rows = prefill;
    info_.eos = cfg_.PrimaryEos();
    info_.layers = cfg_.geom.num_hidden_layers;
    info_.hidden = cfg_.geom.hidden_size;
    info_.fake = false;
    info_.ablate_request = ablation_.has_value() && ablation_->request_mode;
  }

  EngineInfo Info() const override { return info_; }

  std::unique_ptr<SessionBackend> CreateSession(const SessionConfig& config) override {
    const int slots = config.slots > 0 ? config.slots : 1;
    if (!device_weights_) {
      return std::make_unique<glm5next::Glm5NextHostSession>(cfg_, slots, info_.context, config);
    }
    const std::string spill_id =
        BuildGlm5NextSpillIdentity(checkpoint_path_, cfg_, mtp_enabled_, vision_enabled_, ablation_);
    return std::make_unique<Glm5NextGpuSession>(*device_weights_, slots, info_.context, info_.prefill_rows,
                                                mtp_enabled_, &logit_view_, config,
                                                ablation_ ? &(*ablation_) : nullptr, spill_id);
  }

  void CopyLogits(int first_row, int rows, float* dst) override {
    const int avail = LogitRows();
    if (first_row < 0 || rows < 0 || first_row > avail || rows > avail - first_row || (rows > 0 && !dst)) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "glm5next GPU plugin: CopyLogits row range out of bounds");
    }
    if (rows == 0) return;
    logit_view_.CopyRows(size_t(first_row), size_t(rows), size_t(info_.vocab), dst);
  }

  int LogitRows() const override {
    if (info_.vocab <= 0) return 0;
    if (!logit_view_.host_logits.empty()) return int(logit_view_.host_logits.size() / size_t(info_.vocab));
    if (logit_view_.gpu_logits != nullptr) return int(logit_view_.gpu_row_indices.size());
    return 0;
  }

 private:
  crucible::glm5next::Glm5NextConfig cfg_;
  std::string checkpoint_path_;
  bool mtp_enabled_ = true;
  bool vision_enabled_ = false;
  std::unique_ptr<crucible::glm5next::Glm5NextDeviceWeights> device_weights_;
  std::optional<crucible::FamilyDeviceAblation> ablation_;
  EngineInfo info_;
  Glm5NextGpuLogitView logit_view_;
};

}  // namespace

std::unique_ptr<EngineBackend> LoadEngineBackend(const LoadConfig& config) {
  if (!crucible::SetRuntimeMemoryDefaults()) {
    throw Failure(CRUCIBLE_E_ENGINE, "cannot set the HIP host allocation policy");
  }
  (void)crucible::glm5next::Glm5NextKernelTableAnchor();
  return std::make_unique<Glm5NextGpuEngine>(config);
}

std::unique_ptr<ServeBackend> StartServeBackend(const ServeConfig& config, LineSink sink) {
  if (!crucible::SetRuntimeMemoryDefaults()) {
    throw Failure(CRUCIBLE_E_ENGINE, "cannot set the HIP host allocation policy");
  }
  (void)crucible::glm5next::Glm5NextKernelTableAnchor();
  return std::make_unique<glm5next::Glm5NextHostServe>(
      config, std::move(sink), [](const LoadConfig& lc) {
        return std::make_unique<Glm5NextGpuEngine>(lc, /*batch_serve=*/true);
      });
}

}  // namespace crucible::ffi
