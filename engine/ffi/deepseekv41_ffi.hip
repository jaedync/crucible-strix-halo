// Standalone gfx1151 HIP plugin backend for libcrucible_deepseekv41.so (crucible_plugin_v1 family "deepseekv41").
// Links independently of engine/engine.hip alongside deepseekv41_kernels_tu.hip (zero edits to other families).
#ifndef MODULAR_BUILD
#define MODULAR_BUILD 1
#endif
#ifndef MODULAR_SKIP_SHARED_GLOBALS
#define MODULAR_SKIP_SHARED_GLOBALS 1
#endif

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "../gfx1151/common.h"
#include "../gfx1151/runtime_memory_policy.h"
#include "../layers/numerics.h"
#include "../runtime/prefill_checkpoints.h"
#include "../model/deepseekv41/dspark.h"
#include "../model/deepseekv41/gpu_state.h"
#include "../model/deepseekv41/gpu_weights.h"
#include "../model/deepseekv41/vision_gpu.h"
#include "deepseekv41_backend.h"
#include "deepseekv41_decode_ckpt.h"
#include "deepseekv41_gpu_paged_storage.h"

namespace crucible::deepseekv41 {

class DeepseekV41GpuModel;

// External TU entry points implemented in engine/model/deepseekv41/deepseekv41_kernels_tu.hip.
// Keeping all __global__ kernel instantiations inside deepseekv41_kernels_tu.hip guarantees a single .kd
// symbol per kernel with zero -fgpu-rdc.
DeepseekV41GpuModel* CreateDsv41GpuModelTu(const Dsv41DeviceWeights* weights, int max_batch_rows, int max_seq_len,
                                           bool simulate_act_quant);
void DestroyDsv41GpuModelTu(DeepseekV41GpuModel* model) noexcept;
std::vector<float> RunDsv41ForwardTu(DeepseekV41GpuModel& model, const std::vector<int>& input_ids,
                                     Dsv41DeviceState& st, bool full_logits, bool exact_mode, hipStream_t stream,
                                     const std::vector<uint8_t>* image_mask, bool capture_dspark_taps,
                                     Dsv41VerifyRollback* rb, bool compute_logits, HeadScreenHint hint,
                                     int prompt_tokens = 0, Dsv41MoeRoute moe_route = {},
                                     Dsv41VisionGpuWorkspace* vision_ws = nullptr,
                                     const std::vector<int>* override_rows = nullptr,
                                     const std::vector<float>* override_embeds = nullptr);
Dsv41VerifyReadout RunDsv41VerifyTu(DeepseekV41GpuModel& model, const std::vector<int>& ids, Dsv41DeviceState& st,
                                     bool exact, hipStream_t stream, Dsv41VerifyRollback& rollback, HeadScreenHint hint,
                                     Dsv41MoeRoute route, double temperature);
void RunDsv41RestoreVerifyStepTu(const DeepseekV41GpuModel& model, Dsv41DeviceState& st, const Dsv41VerifyRollback& rb,
                                 int keep_steps, hipStream_t stream);
void RunDsv41UpdateDsparkKvTu(DeepseekV41GpuModel& model, Dsv41DeviceState& st, int n_rows, bool exact_mode,
                              hipStream_t stream);
DsparkProposal RunDsv41ProposeDsparkTu(DeepseekV41GpuModel& model, int seed_token, const Dsv41DeviceState& st,
                                       int max_drafts, float conf_threshold, bool exact_mode, hipStream_t stream,
                                       HeadScreenHint hint);
std::vector<std::vector<float>> RunDsv41BatchedForwardTu(DeepseekV41GpuModel& model,
                                                         const std::vector<Dsv41GpuBatchSlot>& slots, bool full_logits,
                                                         bool exact_mode, hipStream_t stream, HeadScreenHint hint);
void RunDsv41UpdateDsparkKvBatchedTu(DeepseekV41GpuModel& model, const std::vector<Dsv41GpuDsparkUpdateSlot>& slots,
                                     bool exact_mode, hipStream_t stream);
std::vector<DsparkProposal> RunDsv41ProposeDsparkBatchTu(DeepseekV41GpuModel& model,
                                                         const std::vector<int>& seed_tokens,
                                                         const std::vector<const Dsv41DeviceState*>& states,
                                                         const std::vector<int>& max_drafts, float conf_threshold,
                                                         bool exact_mode, hipStream_t stream, HeadScreenHint hint);
const void* Dsv41KernelTableAnchor() noexcept;

struct Dsv41GpuModelDeleter {
  void operator()(DeepseekV41GpuModel* p) const noexcept { DestroyDsv41GpuModelTu(p); }
};
using Dsv41GpuModelPtr = std::unique_ptr<DeepseekV41GpuModel, Dsv41GpuModelDeleter>;

}  // namespace crucible::deepseekv41

namespace crucible::ffi::deepseekv41 {

namespace {

// RAII HIP stream wrapper with HIP_OK_CLEANUP teardown (zero HIP_OK in destructors).
struct Dsv41HipStream {
  hipStream_t handle = nullptr;
  Dsv41HipStream() { HIP_OK(hipStreamCreate(&handle)); }
  ~Dsv41HipStream() {
    if (handle != nullptr) {
      HIP_OK_CLEANUP(hipStreamDestroy(handle));
      handle = nullptr;
    }
  }
  Dsv41HipStream(const Dsv41HipStream&) = delete;
  Dsv41HipStream& operator=(const Dsv41HipStream&) = delete;
};

class DeepseekV41GpuSession final : public DeepseekV41Session {
 public:
  struct Slot {
    bool active = false;
    uint64_t request_id = 0;
    uint64_t generation = 0;
    uint64_t last_used_tick = 0;
    int capacity = 0;
    OpenRequest req;
    crucible::ConversationPolicy policy;
    bool exact_mode = false;
    size_t prefill_cursor = 0;
    size_t cached_tokens = 0;
    int decoder_contiguous_rows = 0;
    int mtp_contiguous_rows = 0;
    int last_token = -1;
    uint64_t emitted = 0;
    double prefill_s = 0.0;
    double decode_s = 0.0;
    double restore_s = 0.0;
    double capture_s = 0.0;
    bool has_draft = false;
    int64_t draft_proposed = 0;
    int64_t draft_accepted = 0;
    int64_t draft_steps = 0;
    std::vector<int> history;
    std::vector<int> cache_key;
    std::vector<int> full_cache_key;
    std::vector<crucible::deepseekv41::Dsv41ImageInput> images;
    std::vector<crucible::deepseekv41::Dsv41StagedImage> staged_images;
    std::vector<crucible::deepseekv41::Dsv41EncodedImageSpan> encoded_spans;
    std::vector<uint8_t> encoded_image_flags;
    bool resident_valid = false;
    std::vector<int> resident_history;
    std::vector<int> resident_cache_key;
    std::vector<crucible::deepseekv41::Dsv41CachedImageMeta> resident_images;
    crucible::ConversationPolicy resident_policy;
    bool resident_exact = false;
    bool resident_decoder_valid = false;
    bool resident_mtp_valid = false;
    crucible::deepseekv41::Dsv41DeviceState dev_state;
    crucible::deepseekv41::Dsv41VerifyRollback rollback;
    std::vector<float> pending_logits;
    Dsv41Sampler sampler;
    std::shared_ptr<crucible::Constraint> grammar;
    // Unified paged KV pool bookkeeping (paged sessions only).
    uint64_t pool_seq_id = 0;
    crucible::StateTenant pool_tenant{};
    bool pool_open = false;
    bool pool_limited = false;
    double open_time_s = 0.0;
  };

  DeepseekV41GpuSession(const crucible::deepseekv41::DeepseekV41Config& cfg,
                        std::shared_ptr<const crucible::deepseekv41::Dsv41DeviceWeights> weights,
                        std::shared_ptr<crucible::deepseekv41::DeepseekV41GpuModel> model,
                        std::shared_ptr<const crucible::deepseekv41::Dsv41DeviceVisionWeights> vision_weights,
                        std::shared_ptr<crucible::deepseekv41::Dsv41VisionGpuWorkspace> vision_ws,
                        std::shared_ptr<std::mutex> model_mu, std::shared_ptr<Dsv41HipStream> stream, int default_ctx,
                        int prefill_rows, bool enable_dspark, const SessionConfig& sc,
                        std::shared_ptr<Dsv41ConstraintBundle> constraints = nullptr, std::string spill_identity = {},
                        uint64_t expert_cache_bytes = 0)
      : cfg_(cfg),
        weights_(std::move(weights)),
        model_(std::move(model)),
        vision_weights_(std::move(vision_weights)),
        vision_ws_(std::move(vision_ws)),
        model_mu_(std::move(model_mu)),
        stream_(std::move(stream)),
        constraints_(std::move(constraints)),
        session_cfg_(sc),
        prefill_rows_(std::max(1, prefill_rows)),
        prefill_checkpoint_interval_(sc.prefill_checkpoint_interval),
        dspark_enabled_(enable_dspark && weights_ && weights_->dspark.loaded),
        slot_resume_(sc.slot_resume),
        cache_(MakeDsv41HostCache(sc)) {
    if (sc.slots <= 0 || sc.slots > kDsv41MaxServeStreams) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "deepseekv41 gpu session: invalid slot count");
    }
    if (!sc.slot_contexts.empty() && static_cast<int>(sc.slot_contexts.size()) != sc.slots) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "deepseekv41 gpu session: slot_contexts size must match slots");
    }
    info_.slots = sc.slots;
    info_.context = default_ctx;
    info_.pass_rows = 1;
    slots_.resize(static_cast<size_t>(sc.slots));
    const int max_verify = std::max(1, cfg_.geom.dspark_block_size) + 1;
    paged_ = UseDsv41UnifiedKv(sc);
    try {
      crucible::CheckPrefillCheckpointInterval(prefill_checkpoint_interval_, crucible::NumericsExact());
    } catch (const std::invalid_argument& e) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, std::string("deepseekv41 gpu session: ") + e.what());
    }
    if (prefill_checkpoint_interval_ > 0 && !paged_) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT,
                    "deepseekv41 gpu session: --prefill-checkpoint-interval requires unified paged KV");
    }
    std::optional<Dsv41PagedKvOptions> pool_opts;
    if (paged_) {
      // The pool keeps prefixes as shared pages and O(1) turn checkpoints, so the flat host cache and the
      // in-slot resume stay off.
      slot_resume_ = false;
      cache_.reset();
      const auto geom = crucible::deepseekv41::ComputeDsv41PagedKvGeometry(cfg_, dspark_enabled_, kPagedTier);
      pool_opts = PlanDsv41PagedKvOptions(sc, geom, sc.slots, dspark_enabled_, kPagedTier,
                                          AvailableHostMemoryForStart().value_or(0), std::move(spill_identity),
                                          crucible::nemochonk::HostPressureReader::ProbeDrm(), expert_cache_bytes);
      if (prefill_checkpoint_interval_ > 0) {
        const std::string budget_warn = crucible::FormatPrefillCheckpointBudgetWarning(
            "deepseek-v4.1", default_ctx, prefill_checkpoint_interval_, geom.checkpoint_bytes,
            pool_opts->cache_budget_bytes);
        if (!budget_warn.empty()) std::fprintf(stderr, "%s\n", budget_warn.c_str());
      }
      slab_ = std::make_unique<crucible::deepseekv41::Dsv41UnifiedKvSlab>();
      slab_->Init(geom, pool_opts->pages_per_segment, sc.slots);
      for (uint32_t s = 0; s < pool_opts->initial_segments; ++s) {
        if (!slab_->TryAllocateSegment(s)) {
          throw Failure(CRUCIBLE_E_REFUSED, "deepseekv41 gpu session: unified KV pool segment allocation failed");
        }
      }
      storage_ = std::make_unique<Dsv41GpuPagedStorage>(cfg_, *slab_, sc.slots, stream_->handle);
    }
    for (int i = 0; i < sc.slots; ++i) {
      const int cap = sc.slot_contexts.empty() ? default_ctx : sc.slot_contexts[static_cast<size_t>(i)];
      if (cap <= 0 || cap > default_ctx || cap > cfg_.geom.max_position_embeddings) {
        throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "deepseekv41 gpu session: slot capacity out of range");
      }
      Slot& sl = slots_[static_cast<size_t>(i)];
      sl.capacity = cap;
      if (paged_) {
        sl.dev_state.InitPaged(cfg_, cap, dspark_enabled_, slab_->device,
                               crucible::deepseekv41::Dsv41OverflowGpuPageId(i), weights_->engram_token_map);
        storage_->AttachSlot(i, &sl.dev_state);
      } else {
        sl.dev_state.Init(cfg_, cap, dspark_enabled_, weights_->engram_token_map);
      }
      if (dspark_enabled_) sl.rollback.Init(cfg_, max_verify);
    }
    if (paged_) kv_mgr_ = std::make_unique<Dsv41PagedKvManager>(cfg_, *storage_, std::move(*pool_opts));
  }

  ~DeepseekV41GpuSession() override {
    if (stream_ && stream_->handle != nullptr) {
      std::lock_guard<std::mutex> model_lk(*model_mu_);
      HIP_OK_CLEANUP(hipStreamSynchronize(stream_->handle));
    }
  }

  SessionInfo Info() const override { return info_; }
  bool Poisoned() const override { return poisoned_; }
  bool HasVisionLoaded() const noexcept override {
    return vision_weights_ != nullptr && vision_weights_->loaded && vision_ws_ != nullptr;
  }
  uint64_t VisionImagesEncoded() const noexcept override { return vision_images_encoded_; }

  void SetEngramTokenMap(std::vector<int> token_map) override {
    std::lock_guard<std::mutex> model_lk(*model_mu_);
    CheckNotPoisoned();
    if (token_map.size() != static_cast<size_t>(cfg_.geom.vocab_size)) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT,
                    "deepseekv41 gpu set_engram_token_map: map length must equal vocab_size");
    }
    const int cvocab = cfg_.geom.engram_compressed_vocab_size;
    for (int cid : token_map) {
      if (cid < 0 || cid >= cvocab) {
        throw Failure(CRUCIBLE_E_INVALID_ARGUMENT,
                      "deepseekv41 gpu set_engram_token_map: compressed token id out of range");
      }
    }
    for (const Slot& sl : slots_) {
      if (sl.active) {
        throw Failure(CRUCIBLE_E_INVALID_ARGUMENT,
                      "deepseekv41 gpu set_engram_token_map: cannot update while requests are active");
      }
    }
    engram_token_map_ = std::move(token_map);
    engram_map_gen_ = HashDsv41EngramTokenMap(engram_token_map_);
    // A paged pool keys every page and checkpoint by the policy tenant, which hashes engram_map_gen_.
    if (!paged_) cache_ = MakeDsv41HostCache(session_cfg_);
    for (Slot& sl : slots_) {
      sl.resident_valid = false;
      sl.resident_history.clear();
      sl.resident_cache_key.clear();
      sl.resident_images.clear();
      sl.dev_state.engram_hash.Init(cfg_, engram_token_map_);
    }
  }

  Events Open(uint64_t id, const OpenRequest& request) override { return OpenWithImages(id, request, {}); }

  Events OpenWithImages(uint64_t id, const OpenRequest& request,
                        std::vector<crucible::deepseekv41::Dsv41ImageInput> images) override {
    std::lock_guard<std::mutex> model_lk(*model_mu_);
    CheckNotPoisoned();
    if (request.ids.empty()) throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "deepseekv41 open: empty prompt ids");
    if (request.max_tokens <= 0) throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "deepseekv41 open: max_tokens must be positive");
    if (request.spec < 0 || request.spec > 16) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "deepseekv41 open: spec must be in [0, 16]");
    }
    if (request.slot_context < 0) throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "deepseekv41 open: negative slot_context");
    for (int tok : request.ids) {
      if (tok < 0 || tok >= cfg_.geom.vocab_size) {
        throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "deepseekv41 open: prompt token id out of vocab range");
      }
    }
    for (int sid : request.stop_ids) {
      if (sid < 0 || sid >= cfg_.geom.vocab_size) {
        throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "deepseekv41 open: stop_id out of vocab range");
      }
    }
    const auto opt = ValidateSampling(request, cfg_.geom.vocab_size, cfg_.geom.MaxRouteK());
    if (!images.empty()) {
      if (!HasVisionLoaded()) {
        throw Failure(CRUCIBLE_E_INVALID_ARGUMENT,
                      "this engine runs without the vision tower; start serve with --vision 1");
      }
      try {
        crucible::deepseekv41::CheckDsv41Images(images, request.ids, cfg_);
      } catch (const std::exception& e) {
        throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, e.what());
      }
    }
    auto grammar = OpenDsv41Constraint(request, cfg_, constraints_);
    for (const Slot& sl : slots_) {
      if (sl.active && sl.request_id == id) {
        throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "deepseekv41 open: duplicate active request_id");
      }
    }
    const uint64_t prompt_len = static_cast<uint64_t>(request.ids.size());
    const uint64_t max_tok = static_cast<uint64_t>(request.max_tokens);
    const uint64_t extra_kv = max_tok > 0 ? (max_tok - 1u) : 0u;
    const uint64_t need_ctx = (extra_kv > std::numeric_limits<uint64_t>::max() - prompt_len)
                                  ? std::numeric_limits<uint64_t>::max()
                                  : (prompt_len + extra_kv);

    if (!slots_.empty()) CheckDsv41EngramReady(slots_.front().dev_state.engram_hash);
    const bool exact_mode = crucible::NumericsExact();
    const bool needs_mtp = (dspark_enabled_ && request.spec > 0);
    const auto policy = Dsv41ConversationPolicy(request, exact_mode, engram_map_gen_, weights_ ? weights_->draft_overlay_sha256 : std::string_view{});
    const bool reuse = (cache_ && cache_->Budget() > 0 && request.cache_control == "auto" && request.ids.size() > 1);
    std::vector<int> req_cache_key = crucible::deepseekv41::BuildDsv41CacheKey(request.ids, images, cfg_.vision);
    if (paged_) {
      return OpenPaged(id, request, std::move(images), std::move(grammar), Dsv41Sampler(request, opt, cfg_.geom.vocab_size),
                       need_ctx, exact_mode, needs_mtp, policy, std::move(req_cache_key));
    }

    Slot* in_slot_hit = nullptr;
    size_t in_slot_len = 0;
    Slot* fallback = nullptr;
    for (Slot& sl : slots_) {
      const uint64_t cap = static_cast<uint64_t>(sl.capacity);
      if (sl.active || (request.slot_context != 0 && sl.capacity != request.slot_context) || cap < need_ctx) continue;
      if (reuse && slot_resume_ && sl.resident_valid && sl.resident_policy == policy &&
          sl.resident_exact == exact_mode && sl.resident_cache_key.size() == sl.resident_history.size() &&
          sl.resident_cache_key.size() < req_cache_key.size() && sl.resident_cache_key.size() > in_slot_len &&
          Dsv41SnapshotEligible(cfg_, sl.resident_history.size(), sl.resident_exact, sl.resident_decoder_valid,
                                sl.resident_mtp_valid, request.ids.size(), exact_mode, needs_mtp) &&
          std::equal(sl.resident_cache_key.begin(), sl.resident_cache_key.end(), req_cache_key.begin()) &&
          crucible::deepseekv41::Dsv41ImagesPrefixMatch(sl.resident_images, images, cfg_.vision,
                                                        sl.resident_history.size())) {
        in_slot_hit = &sl;
        in_slot_len = sl.resident_history.size();
      }
      if (!fallback || sl.capacity < fallback->capacity ||
          (sl.capacity == fallback->capacity &&
           ((!sl.resident_valid && fallback->resident_valid) ||
            (sl.resident_valid == fallback->resident_valid && sl.last_used_tick < fallback->last_used_tick)))) {
        fallback = &sl;
      }
    }
    if (!in_slot_hit && !fallback) {
      throw Failure(CRUCIBLE_E_REFUSED, "deepseekv41 open: no free slot with sufficient capacity");
    }

    // Only consult (and update LRU/probation in) the host cache when a free slot exists and a host snapshot can
    // strictly beat any in-slot resident hit.
    std::shared_ptr<const Dsv41ConversationCache::Entry> host_hit;
    if (reuse) {
      host_hit = cache_->FindMatching(req_cache_key, policy, req_cache_key.size() - 1, [&](const auto& entry) {
        const auto& snap = entry.snapshot->snap;
        return entry.snapshot->hist.size() > in_slot_len &&
               Dsv41SnapshotEligible(cfg_, entry.snapshot->hist.size(), snap.exact_mode, snap.decoder_window_valid,
                                     snap.mtp_window_valid, request.ids.size(), exact_mode, needs_mtp) &&
               crucible::deepseekv41::Dsv41ImagesPrefixMatch(entry.snapshot->images, images, cfg_.vision,
                                                             entry.snapshot->hist.size());
      });
    }
    const bool use_host_hit = (host_hit != nullptr);
    const size_t planned_restored = use_host_hit ? host_hit->snapshot->hist.size() : (in_slot_hit ? in_slot_len : 0u);
    std::vector<crucible::deepseekv41::Dsv41StagedImage> staged_images(images.size());
    if (!images.empty()) {
      const auto need_encode = crucible::deepseekv41::Dsv41ImagesToEncode(images, cfg_.vision, planned_restored);
      try {
        size_t staged_bytes = 0;
        for (size_t idx : need_encode) {
          const size_t nbytes = images[idx].Bytes();
          const bool keep_rgb = (staged_bytes + nbytes <= crucible::deepseekv41::kDsv41StagedRgbBudgetBytes);
          staged_images[idx] = crucible::deepseekv41::VerifyAndStageDsv41Image(images[idx], keep_rgb);
          if (keep_rgb) staged_bytes += nbytes;
        }
      } catch (const std::exception& e) {
        throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, e.what());
      }
    }
    Slot* chosen = use_host_hit ? (fallback ? fallback : in_slot_hit) : (in_slot_hit ? in_slot_hit : fallback);

    Dsv41Sampler sampler(request, opt, cfg_.geom.vocab_size);
    const int W = std::max(1, cfg_.geom.sliding_window);
    size_t restored_tokens = 0;
    double restore_s = 0.0;
    int dec_rows = 0;
    int mtp_rows = 0;
    std::vector<int> restored_hist;
    std::vector<int> restored_cache_key;
    try {
      if (!use_host_hit && in_slot_hit) {
        restored_tokens = in_slot_len;
        restored_hist = chosen->resident_history;
        restored_cache_key = chosen->resident_cache_key;
        dec_rows = chosen->resident_decoder_valid ? std::min<int>(static_cast<int>(restored_tokens), W) : 0;
        mtp_rows = chosen->resident_mtp_valid ? std::min<int>(static_cast<int>(restored_tokens), W) : 0;
        if (cache_) cache_->Touch(restored_cache_key, policy);
      } else if (use_host_hit) {
        const double t0 = SteadyNowSeconds();
        crucible::deepseekv41::Dsv41GpuStateView view(chosen->dev_state, stream_->handle);
        host_hit->snapshot->snap.Restore(view);
        restore_s = std::max(0.0, SteadyNowSeconds() - t0);
        restored_tokens = host_hit->snapshot->hist.size();
        restored_hist = host_hit->snapshot->hist;
        restored_cache_key = host_hit->snapshot->cache_key;
        dec_rows =
            host_hit->snapshot->snap.decoder_window_valid ? std::min<int>(static_cast<int>(restored_tokens), W) : 0;
        mtp_rows = host_hit->snapshot->snap.mtp_window_valid ? std::min<int>(static_cast<int>(restored_tokens), W) : 0;
      } else {
        chosen->dev_state.Reset(stream_->handle);
      }
    } catch (...) {
      poisoned_ = true;
      throw;
    }

    SlotStart start;
    start.restored_tokens = restored_tokens;
    start.restore_s = restore_s;
    start.dec_rows = dec_rows;
    start.mtp_rows = mtp_rows;
    start.history = std::move(restored_hist);
    start.cache_key = std::move(restored_cache_key);
    return ActivateSlot(*chosen, id, request, policy, exact_mode, std::move(start), std::move(req_cache_key),
                        std::move(images), std::move(staged_images), std::move(sampler), std::move(grammar));
  }

 private:
  // Host state of a slot at open: the restored prefix (0 tokens on a miss) and its window continuity.
  struct SlotStart {
    size_t restored_tokens = 0;
    double restore_s = 0.0;
    int dec_rows = 0;
    int mtp_rows = 0;
    std::vector<int> history;
    std::vector<int> cache_key;
  };

  Events ActivateSlot(Slot& chosen, uint64_t id, const OpenRequest& request,
                      const crucible::ConversationPolicy& policy, bool exact_mode, SlotStart start,
                      std::vector<int> req_cache_key, std::vector<crucible::deepseekv41::Dsv41ImageInput> images,
                      std::vector<crucible::deepseekv41::Dsv41StagedImage> staged_images, Dsv41Sampler sampler,
                      std::shared_ptr<crucible::Constraint> grammar) {
    chosen.resident_valid = false;
    chosen.resident_history.clear();
    chosen.resident_cache_key.clear();
    chosen.resident_images.clear();
    chosen.active = true;
    chosen.request_id = id;
    chosen.generation = ++next_gen_;
    chosen.last_used_tick = ++slot_tick_;
    chosen.req = request;
    chosen.policy = policy;
    chosen.exact_mode = exact_mode;
    chosen.prefill_cursor = start.restored_tokens;
    chosen.cached_tokens = start.restored_tokens;
    chosen.decoder_contiguous_rows = start.dec_rows;
    chosen.mtp_contiguous_rows = start.mtp_rows;
    chosen.last_token = -1;
    chosen.emitted = 0;
    chosen.prefill_s = 0.0;
    chosen.decode_s = 0.0;
    chosen.restore_s = start.restore_s;
    chosen.capture_s = 0.0;
    chosen.has_draft = false;
    chosen.draft_proposed = 0;
    chosen.draft_accepted = 0;
    chosen.draft_steps = 0;
    chosen.history = std::move(start.history);
    chosen.cache_key = std::move(start.cache_key);
    chosen.full_cache_key = std::move(req_cache_key);
    chosen.images = std::move(images);
    chosen.staged_images = std::move(staged_images);
    chosen.encoded_spans.assign(chosen.images.size(), crucible::deepseekv41::Dsv41EncodedImageSpan{});
    chosen.encoded_image_flags.assign(chosen.images.size(), 0u);
    chosen.pending_logits.clear();
    chosen.sampler = std::move(sampler);
    chosen.grammar = std::move(grammar);

    Event ev;
    ev.kind = CRUCIBLE_EVENT_OPENED;
    ev.request_id = id;
    ev.slot_generation = chosen.generation;
    ev.slot_context = chosen.capacity;
    ev.cached_tokens = start.restored_tokens;
    return {ev};
  }

  // Paged open: the pool admits the request, binds its pages and restores the longest coherent turn
  // checkpoint (grid or off-grid) into the slot. Device errors after admission poison the session.
  Events OpenPaged(uint64_t id, const OpenRequest& request, std::vector<crucible::deepseekv41::Dsv41ImageInput> images,
                   std::shared_ptr<crucible::Constraint> grammar, Dsv41Sampler sampler, uint64_t need_ctx,
                   bool exact_mode, bool needs_mtp, const crucible::ConversationPolicy& policy,
                   std::vector<int> req_cache_key) {
    int slot_idx = -1;
    for (int i = 0; i < static_cast<int>(slots_.size()); ++i) {
      const Slot& sl = slots_[static_cast<size_t>(i)];
      if (sl.active || (request.slot_context != 0 && sl.capacity != request.slot_context) ||
          static_cast<uint64_t>(sl.capacity) < need_ctx) {
        continue;
      }
      const Slot* best = slot_idx < 0 ? nullptr : &slots_[static_cast<size_t>(slot_idx)];
      if (!best || sl.capacity < best->capacity ||
          (sl.capacity == best->capacity && sl.last_used_tick < best->last_used_tick)) {
        slot_idx = i;
      }
    }
    if (slot_idx < 0) throw Failure(CRUCIBLE_E_REFUSED, "deepseekv41 open: no free slot with sufficient capacity");
    Slot& chosen = slots_[static_cast<size_t>(slot_idx)];
    const std::string_view policy_key = PagedPolicyKey(exact_mode);

    size_t planned_restored = 0;
    std::vector<crucible::deepseekv41::Dsv41StagedImage> staged_images(images.size());
    if (!images.empty()) {
      planned_restored = kv_mgr_->PeekMatchTokens(policy.tenant, policy_key, req_cache_key, images, needs_mtp,
                                                  request.cache_control);
      const auto need_encode = crucible::deepseekv41::Dsv41ImagesToEncode(images, cfg_.vision, planned_restored);
      try {
        size_t staged_bytes = 0;
        for (size_t idx : need_encode) {
          const size_t nbytes = images[idx].Bytes();
          const bool keep_rgb = (staged_bytes + nbytes <= crucible::deepseekv41::kDsv41StagedRgbBudgetBytes);
          staged_images[idx] = crucible::deepseekv41::VerifyAndStageDsv41Image(images[idx], keep_rgb);
          if (keep_rgb) staged_bytes += nbytes;
        }
      } catch (const std::exception& e) {
        throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, e.what());
      }
    }

    const uint64_t seq_id = ++next_pool_seq_id_;
    const double t0 = SteadyNowSeconds();
    Dsv41PagedOpenResult res;
    try {
      chosen.dev_state.Reset(stream_->handle);
      res = kv_mgr_->OpenSequence(slot_idx, id, seq_id, policy.tenant, policy_key, req_cache_key, images, needs_mtp,
                                  request.cache_control, /*allow_hit=*/true);
    } catch (...) {
      poisoned_ = true;
      throw;
    }
    if (!res.admitted) {
      throw Failure(CRUCIBLE_E_REFUSED,
                    res.error.empty() ? "deepseekv41 open: unified KV pool refused the request" : res.error);
    }
    const size_t matched = res.matched_tokens;
    const bool mtp_valid = matched > 0 && res.matched_mtp_valid;
    if (!images.empty() && matched < planned_restored) {
      try {
        StageDsv41MissedImages(images, cfg_.vision, matched, planned_restored, staged_images);
      } catch (const std::exception& e) {
        // Keep pre-existing matched prefix pages in ColdCached; unwritten private pages still free.
        kv_mgr_->ReleaseSequence(slot_idx, seq_id, /*keep_in_cache=*/true);
        throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, e.what());
      }
    }
    try {
      if (matched > 0) storage_->FinishRestore(slot_idx, matched, mtp_valid, res.matched_decoder_valid);
    } catch (...) {
      poisoned_ = true;
      throw;
    }

    const int W = std::max(1, cfg_.geom.sliding_window);
    SlotStart start;
    start.restored_tokens = matched;
    start.restore_s = matched > 0 ? std::max(0.0, SteadyNowSeconds() - t0) : 0.0;
    start.dec_rows = res.matched_decoder_valid ? std::min<int>(static_cast<int>(matched), W) : 0;
    start.mtp_rows = mtp_valid ? std::min<int>(static_cast<int>(matched), W) : 0;
    start.history.assign(request.ids.begin(), request.ids.begin() + static_cast<ptrdiff_t>(matched));
    start.cache_key.assign(req_cache_key.begin(), req_cache_key.begin() + static_cast<ptrdiff_t>(matched));
    chosen.pool_seq_id = seq_id;
    chosen.pool_tenant = res.effective_tenant;
    chosen.pool_open = true;
    chosen.pool_limited = false;
    chosen.open_time_s = t0;
    return ActivateSlot(chosen, id, request, policy, exact_mode, std::move(start), std::move(req_cache_key),
                        std::move(images), std::move(staged_images), std::move(sampler), std::move(grammar));
  }

 public:

  static HeadScreenHint ScreenHint(const Slot& sl, bool exact, std::span<const int> drafts = {}) {
    if (sl.req.top_logprobs > 0 || sl.grammar || sl.req.phases.tool_sampling) return HeadScreenHint::kExact;
    auto hint = HeadScreenHint::kGreedy;
    sl.req.phases.Reachable(sl.sampler.base, sl.sampler.Phase(), [&](const sampling::Options& opt) {
      const bool penalized = opt.Penalized() && !sl.sampler.history.GreedySpan(opt, drafts);
      const auto next = crucible::deepseekv41::Dsv41ScreenHint(exact, opt.temperature, opt.top_k, opt.top_p, penalized);
      hint = CombineHeadScreenHint(hint, next);
    });
    return hint;
  }

  Events PrefillChunk(uint64_t id, size_t& cursor) override {
    std::lock_guard<std::mutex> model_lk(*model_mu_);
    CheckNotPoisoned();
    Slot& sl = FindSlot(id);
    if (sl.prefill_cursor == sl.req.ids.size()) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "deepseekv41 prefill: request already prefilled");
    }
    const double t0 = SteadyNowSeconds();
    const bool exact_mode = sl.exact_mode;
    const size_t total = sl.req.ids.size();
    const size_t chunk = Dsv41ChunkLimit(static_cast<size_t>(prefill_rows_), exact_mode);
    const size_t chunk_end = std::min(total, sl.prefill_cursor + chunk);
    const bool use_dspark = dspark_enabled_ && sl.req.spec > 0;
    const bool can_cache = (cache_ && cache_->Budget() > 0 && sl.req.cache_control != "bypass");
    const bool paged_capture = paged_ && sl.req.cache_control != "bypass";
    const int W = std::max(1, cfg_.geom.sliding_window);
    std::vector<Dsv41CapturePoint> points;
    if (can_cache || paged_capture) {
      const auto img_spans = ToDsv41ImageSpanDescs(sl.images, cfg_.vision);
      points = Dsv41ChunkCapturePoints(sl.prefill_cursor, chunk_end, total, sl.req.shared_prefix_tokens,
                                       sl.req.cache_prefix_tokens, sl.req.cache_breakpoints,
                                       paged_ ? prefill_checkpoint_interval_ : 0, img_spans, exact_mode,
                                       sl.req.cache_control);
    }
    bool device_mutated = false;
    try {
      size_t sub_off = sl.prefill_cursor;
      size_t pt_idx = 0;
      const int64_t moe_end_i64 = sl.req.phases.think_moe_end;
      const size_t moe_split =
          (sl.req.phases.think_moe_top_k > 0 && moe_end_i64 > 0) ? static_cast<size_t>(moe_end_i64) : 0u;
      while (sub_off < chunk_end) {
        size_t sub_end = chunk_end;
        bool has_capture = false;
        Dsv41CapturePoint cap_pt;
        if (pt_idx < points.size() && points[pt_idx].pos <= chunk_end) {
          sub_end = points[pt_idx].pos;
          has_capture = true;
        }
        if (moe_split > sub_off && moe_split < sub_end) {
          sub_end = moe_split;
          has_capture = false;
        }
        const auto plan_peek = crucible::deepseekv41::ResolveDsv41PrefillPlan(
            cfg_, static_cast<int>(total), exact_mode, /*full_logits=*/false, /*compute_logits=*/(sub_end >= total),
            sl.dev_state.pos, sl.dev_state.pending_decoder_begin, sl.dev_state.decoder_window_valid);
        const size_t tap_cap = static_cast<size_t>(
            std::max(crucible::deepseekv41::kDsv41DsparkTapCapRows, std::max(0, cfg_.geom.dspark_block_size) + 1));
        if (use_dspark && plan_peek.begin == 0 && (sub_end - sub_off) > tap_cap) {
          sub_end = sub_off + tap_cap;
          has_capture = false;
        }
        if (has_capture) cap_pt = points[pt_idx++];
        const size_t sub_n = sub_end - sub_off;
        const bool is_last_sub = (sub_end >= total);
        const sampling::Phase p_phase =
            (moe_end_i64 > static_cast<int64_t>(sub_off)) ? sampling::Phase::Thinking : sl.req.phases.Initial();
        const auto route = Dsv41RouteForPhase(cfg_, sl.req.phases, p_phase);
        std::vector<uint8_t> chunk_img_mask;
        std::vector<int> override_rows;
        std::vector<float> override_embeds;
        if (!sl.images.empty()) {
          EnsureChunkImagesEncoded(sl, sub_off, sub_end, exact_mode, device_mutated);
          chunk_img_mask = crucible::deepseekv41::BuildDsv41ChunkImageMask(sl.images, cfg_.vision, sub_off, sub_n);
          crucible::deepseekv41::CollectDsv41ChunkOverrides(sl.encoded_spans, sub_off, sub_n, cfg_.geom.hidden_size,
                                                            override_rows, override_embeds);
        }
        const auto plan = crucible::deepseekv41::ResolveDsv41PrefillPlan(
            cfg_, static_cast<int>(total), exact_mode, /*full_logits=*/false, /*compute_logits=*/is_last_sub,
            sl.dev_state.pos, sl.dev_state.pending_decoder_begin, sl.dev_state.decoder_window_valid);
        const int skip = plan.Skip(static_cast<int>(sub_off), static_cast<int>(sub_n));
        const int dec_n = static_cast<int>(sub_n) - skip;
        // Populate DSpark taps on all decoder tail rows when fast-prefill skips, or on every row when plan.begin == 0.
        const bool need_dspark_kv = use_dspark && (plan.begin > 0 ? (dec_n > 0) : true);
        std::vector<int> slice(sl.req.ids.begin() + static_cast<ptrdiff_t>(sub_off),
                               sl.req.ids.begin() + static_cast<ptrdiff_t>(sub_end));
        CheckPagedWriteRoom(sl, slice.size());
        device_mutated = true;
        std::vector<float> chunk_logits = crucible::deepseekv41::RunDsv41ForwardTu(
            *model_, slice, sl.dev_state, /*full_logits=*/false, exact_mode, stream_->handle,
            chunk_img_mask.empty() ? nullptr : &chunk_img_mask, /*capture_dspark_taps=*/need_dspark_kv, nullptr,
            /*compute_logits=*/is_last_sub, ScreenHint(sl, exact_mode), static_cast<int>(total), route,
            vision_ws_.get(), override_rows.empty() ? nullptr : &override_rows,
            override_embeds.empty() ? nullptr : &override_embeds);
        if (is_last_sub) sl.pending_logits = std::move(chunk_logits);
        if (need_dspark_kv && dec_n > 0) {
          sl.dev_state.mtp_pos = static_cast<int>(sub_off) + skip;
          crucible::deepseekv41::RunDsv41UpdateDsparkKvTu(*model_, sl.dev_state, dec_n, exact_mode, stream_->handle);
          // Ring writes follow the forward pass. Include them in the completed sub-chunk.
          HIP_OK(hipStreamSynchronize(stream_->handle));
        }
        const auto cont = Dsv41AdvanceWindowContinuity(
            plan, static_cast<int>(sub_off), static_cast<int>(sub_n), W, sl.decoder_contiguous_rows,
            sl.mtp_contiguous_rows, sl.dev_state.decoder_window_valid, use_dspark, need_dspark_kv,
            sl.dev_state.mtp_pos);
        sl.decoder_contiguous_rows = cont.decoder_rows;
        sl.mtp_contiguous_rows = cont.mtp_rows;
        sl.history.insert(sl.history.end(), slice.begin(), slice.end());
        sl.cache_key.insert(sl.cache_key.end(), sl.full_cache_key.begin() + static_cast<ptrdiff_t>(sub_off),
                            sl.full_cache_key.begin() + static_cast<ptrdiff_t>(sub_end));
        ReleaseConsumedImageSpans(sl, sub_end);
        sub_off = sub_end;
        sl.prefill_cursor = sub_end;
        if (paged_) {
          CommitPagedPrefill(sl, has_capture && paged_capture, cont.dec_valid, cont.mtp_valid);
        }
        if (has_capture && can_cache) {
          crucible::deepseekv41::Dsv41GpuStateView view(sl.dev_state, stream_->handle);
          Dsv41CaptureFrontier(*cache_, view, sl.req.ids, sl.policy, cap_pt, cont.dec_valid, cont.mtp_valid, exact_mode,
                               sl.capture_s, sl.full_cache_key, sl.images, cfg_.has_vision ? &cfg_.vision : nullptr);
        }
      }
      sl.prefill_s += SteadyNowSeconds() - t0;
      cursor = sl.prefill_cursor;
      if (cursor < total) return {};
      return EmitNextToken(sl);
    } catch (...) {
      if (device_mutated) poisoned_ = true;
      throw;
    }
  }

  Events Step(const std::vector<uint64_t>& ids) override {
    std::lock_guard<std::mutex> model_lk(*model_mu_);
    CheckNotPoisoned();
    return StepLocked(ids);
  }

  Events VerifyStep(const std::vector<uint64_t>& ids) override {
    std::lock_guard<std::mutex> model_lk(*model_mu_);
    CheckNotPoisoned();
    if (ids.empty()) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "deepseekv41 verify_step: empty request_ids");
    }
    std::set<uint64_t> seen;
    for (uint64_t id : ids) {
      if (!seen.insert(id).second) {
        throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "deepseekv41 verify_step: duplicate request_id in batch");
      }
      const Slot& sl = FindSlot(id);
      if (sl.prefill_cursor != sl.req.ids.size()) {
        throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "deepseekv41 verify_step: request not prefilled");
      }
    }
    if (ids.size() == 1u) {
      return SpecStepLocked(ids[0]);
    }

    Events pre_events;
    std::vector<uint64_t> live_ids = ids;
    if (paged_) {
      PrepareDecodeSlots(live_ids, pre_events);
      if (live_ids.empty()) return pre_events;
      if (live_ids.size() == 1u) {
        Events evs = SpecStepLocked(live_ids[0], /*already_prepared=*/true);
        pre_events.insert(pre_events.end(), std::make_move_iterator(evs.begin()), std::make_move_iterator(evs.end()));
        return pre_events;
      }
    }

    const size_t B = live_ids.size();
    const int V = cfg_.geom.vocab_size;
    const int W = std::max(1, cfg_.geom.sliding_window);
    const int blk_cap = std::max(1, cfg_.geom.dspark_block_size);
    const int ws_row_cap = std::min(std::max(prefill_rows_, std::max(0, cfg_.geom.dspark_block_size) + 1), 64);
    const double t0 = SteadyNowSeconds();

    std::vector<Slot*> slot_ptrs(B, nullptr);
    std::vector<int> k_max_per_slot(B, 0);
    std::vector<size_t> draft_fast;
    std::vector<size_t> draft_exact;
    for (size_t b = 0; b < B; ++b) {
      Slot& sl = FindSlot(live_ids[b]);
      slot_ptrs[b] = &sl;
      const int rem_tok = sl.req.max_tokens - static_cast<int>(sl.emitted);
      const int kv_used = static_cast<int>(sl.req.ids.size() + sl.emitted) - 1;
      const int rem_ctx = sl.capacity - kv_used;
      const int rem = std::min(rem_tok, rem_ctx);
      if (dspark_enabled_ && sl.req.spec > 0 && rem > 1) {
        const int req_cap = std::min(sl.req.spec, blk_cap);
        k_max_per_slot[b] = std::min(req_cap, rem - 1);
        if (k_max_per_slot[b] > 0) {
          if (sl.exact_mode) draft_exact.push_back(b);
          else draft_fast.push_back(b);
        }
      }
    }

    bool mutated = false;
    try {
      // Phase 1: Batched DSpark block proposal across all drafting slots (partitioned by exact_mode).
      std::vector<std::vector<int>> drafts_per_slot(B);
      auto run_propose_group = [&](const std::vector<size_t>& group, bool exact_mode) {
        if (group.empty()) return;
        mutated = true;
        std::vector<crucible::deepseekv41::DsparkProposal> props;
        if (group.size() == 1u) {
          const size_t b = group[0];
          Slot& sl = *slot_ptrs[b];
          props.push_back(crucible::deepseekv41::RunDsv41ProposeDsparkTu(*model_, sl.last_token, sl.dev_state,
                                                                         k_max_per_slot[b],
                                                                         draft_confidence_,
                                                                         exact_mode, stream_->handle,
                                                                         ScreenHint(sl, exact_mode)));
        } else {
          std::vector<int> seeds(group.size());
          std::vector<const crucible::deepseekv41::Dsv41DeviceState*> states(group.size());
          std::vector<int> max_drafts(group.size());
          HeadScreenHint batch_hint = HeadScreenHint::kGreedy;
          for (size_t i = 0; i < group.size(); ++i) {
            const size_t b = group[i];
            seeds[i] = slot_ptrs[b]->last_token;
            states[i] = &slot_ptrs[b]->dev_state;
            max_drafts[i] = k_max_per_slot[b];
            batch_hint = CombineHeadScreenHint(batch_hint, ScreenHint(*slot_ptrs[b], exact_mode));
          }
          props = crucible::deepseekv41::RunDsv41ProposeDsparkBatchTu(
              *model_, seeds, states, max_drafts, draft_confidence_, exact_mode,
              stream_->handle, batch_hint);
        }
        std::vector<int> no_buckets;
        for (size_t i = 0; i < group.size(); ++i) {
          const size_t b = group[i];
          Slot& sl = *slot_ptrs[b];
          const int keep_d = std::min(k_max_per_slot[b], props[i].confidence_keep_len);
          std::vector<int> drafts(props[i].draft_tokens.begin(), props[i].draft_tokens.begin() + keep_d);
          sl.req.phases.LimitDrafts(drafts, sl.sampler.Phase(), cfg_.geom.num_experts_per_tok, no_buckets);
          if (sl.grammar) crucible::CutDrafts(*sl.grammar, drafts);
          drafts_per_slot[b] = std::move(drafts);
        }
      };
      run_propose_group(draft_fast, false);
      run_propose_group(draft_exact, true);

      // Reserve/ensure page capacity for the full speculative batch length (1 + k per slot) BEFORE verify forward.
      // Expand non-preemptively if headroom permits; at hard ceiling clamp newest slots' drafts to fit available pages.
      if (paged_ && kv_mgr_) {
        uint32_t total_spec_pages = 0;
        uint32_t total_base_pages = 0;
        for (size_t b = 0; b < B; ++b) {
          const Slot& sl = *slot_ptrs[b];
          const size_t vlen = std::max<size_t>(1u, 1u + drafts_per_slot[b].size());
          total_base_pages += kv_mgr_->PagesNeededToAppend(sl.pool_seq_id, 1);
          total_spec_pages += kv_mgr_->PagesNeededToAppend(sl.pool_seq_id, vlen);
        }
        if (total_spec_pages > total_base_pages) {
          kv_mgr_->TryExpandForSpeculativePages(total_spec_pages);
        }
        const uint64_t avail_now = kv_mgr_->AllocatableAndEvictablePages();
        uint64_t avail_extra = (avail_now > total_base_pages) ? (avail_now - total_base_pages) : 0u;
        std::vector<size_t> slot_order(B);
        for (size_t b = 0; b < B; ++b) slot_order[b] = b;
        std::sort(slot_order.begin(), slot_order.end(), [&](size_t a, size_t b) {
          return kv_mgr_->SequenceAdmitOrder(slot_ptrs[a]->pool_seq_id) <
                 kv_mgr_->SequenceAdmitOrder(slot_ptrs[b]->pool_seq_id);
        });
        for (size_t b : slot_order) {
          auto& ds = drafts_per_slot[b];
          if (ds.empty()) continue;
          const int keep =
              kv_mgr_->ClampSpeculativeDraftsToCapacity(slot_ptrs[b]->pool_seq_id, static_cast<int>(ds.size()), avail_extra);
          if (keep < static_cast<int>(ds.size())) ds.resize(static_cast<size_t>(keep));
        }
      }

      // Phase 2: Unified cross-slot batched forward + per-sub-batch verify/rollback/DSpark KV update.
      std::vector<bool> is_spec(B, false);
      std::vector<bool> need_taps(B, false);
      std::vector<std::vector<int>> verify_ids(B);
      std::vector<Events> slot_events(B);
      std::vector<int> slot_accepted(B, 0);
      std::vector<int> slot_keep(B, 1);
      std::vector<bool> slot_finished(B, false);
      std::vector<bool> slot_finished_stop(B, false);
      std::vector<bool> slot_dead_end(B, false);
      std::vector<size_t> fwd_fast;
      std::vector<size_t> fwd_exact;
      for (size_t b = 0; b < B; ++b) {
        Slot& sl = *slot_ptrs[b];
        const int k_draft = static_cast<int>(drafts_per_slot[b].size());
        is_spec[b] = (k_draft > 0);
        need_taps[b] = (dspark_enabled_ && sl.req.spec > 0);
        verify_ids[b].reserve(static_cast<size_t>(k_draft + 1));
        verify_ids[b].push_back(sl.last_token);
        for (int i = 0; i < k_draft; ++i) verify_ids[b].push_back(drafts_per_slot[b][static_cast<size_t>(i)]);
        if (sl.exact_mode) fwd_exact.push_back(b);
        else fwd_fast.push_back(b);
      }

      auto run_verify_group = [&](const std::vector<size_t>& group, bool exact_mode) {
        size_t pos = 0;
        while (pos < group.size()) {
          std::vector<size_t> sub;
          int sub_rows = 0;
          while (pos < group.size() && static_cast<int>(sub.size()) < kDsv41MaxServeStreams) {
            const int r_b = static_cast<int>(verify_ids[group[pos]].size());
            if (!sub.empty() && sub_rows + r_b > ws_row_cap) break;
            sub.push_back(group[pos++]);
            sub_rows += r_b;
          }
          mutated = true;
          const size_t S = sub.size();
          std::vector<int> sub_row_off(S, 0);
          std::vector<std::vector<float>> sub_logits;
          if (S == 1u) {
            const size_t b = sub[0];
            Slot& sl = *slot_ptrs[b];
            const auto route = Dsv41RouteForPhase(cfg_, sl.req.phases, sl.sampler.Phase());
            CheckPagedWriteRoom(sl, verify_ids[b].size());
            sub_logits.push_back(crucible::deepseekv41::RunDsv41ForwardTu(
                *model_, verify_ids[b], sl.dev_state, /*full_logits=*/is_spec[b], exact_mode, stream_->handle, nullptr,
                /*capture_dspark_taps=*/need_taps[b], is_spec[b] ? &sl.rollback : nullptr, /*compute_logits=*/true,
                ScreenHint(sl, exact_mode, drafts_per_slot[b]), 0, route));
          } else {
            std::vector<crucible::deepseekv41::Dsv41GpuBatchSlot> bslots(S);
            HeadScreenHint batch_hint = HeadScreenHint::kGreedy;
            int off = 0;
            for (size_t i = 0; i < S; ++i) {
              const size_t b = sub[i];
              Slot& sl = *slot_ptrs[b];
              sub_row_off[i] = off;
              off += static_cast<int>(verify_ids[b].size());
              CheckPagedWriteRoom(sl, verify_ids[b].size());
              bslots[i].state = &sl.dev_state;
              bslots[i].input_ids = verify_ids[b];
              bslots[i].capture_dspark_taps = need_taps[b];
              bslots[i].rb = is_spec[b] ? &sl.rollback : nullptr;
              bslots[i].moe_route = Dsv41RouteForPhase(cfg_, sl.req.phases, sl.sampler.Phase());
              batch_hint = CombineHeadScreenHint(batch_hint, ScreenHint(sl, exact_mode, drafts_per_slot[b]));
            }
            sub_logits = crucible::deepseekv41::RunDsv41BatchedForwardTu(*model_, bslots, /*full_logits=*/true,
                                                                         exact_mode, stream_->handle, batch_hint);
          }

          std::vector<crucible::deepseekv41::Dsv41GpuDsparkUpdateSlot> upd_slots;
          upd_slots.reserve(S);
          for (size_t i = 0; i < S; ++i) {
            const size_t b = sub[i];
            Slot& sl = *slot_ptrs[b];
            if (!is_spec[b]) {
              sl.pending_logits = std::move(sub_logits[i]);
              if (need_taps[b]) upd_slots.push_back({&sl.dev_state, sub_row_off[i], 1});
              continue;
            }
            const int k_draft = static_cast<int>(drafts_per_slot[b].size());
            int accepted = 0;
            int keep_steps = 1;
            bool finished = false;
            bool finished_stop = false;
            bool dead_end = false;
            for (int r = 0; r <= k_draft; ++r) {
              auto row_logits = std::span(sub_logits[i]).subspan(size_t(r) * V, V);
              TapLogits(sl.request_id, row_logits);
              const int tok = sl.sampler.Draw(sl.req, row_logits, sl.emitted, sl.grammar.get(), nullptr);
              if (sl.grammar && sl.grammar->DeadEnd()) {
                dead_end = true;
                keep_steps = std::max(1, r);
                Event err;
                err.kind = CRUCIBLE_EVENT_ERROR;
                err.request_id = sl.request_id;
                err.slot_generation = sl.generation;
                err.message = crucible::kConstraintDeadEndMessage;
                slot_events[b].push_back(std::move(err));
                break;
              }
              slot_events[b].push_back(CommitTarget(sl, tok));

              const bool matched_draft = (r < k_draft && tok == drafts_per_slot[b][static_cast<size_t>(r)]);
              if (matched_draft) ++accepted;
              const bool is_stop =
                  (sl.req.default_stop && IsDsv41Eos(cfg_, tok)) ||
                  (std::find(sl.req.stop_ids.begin(), sl.req.stop_ids.end(), tok) != sl.req.stop_ids.end()) ||
                  (sl.grammar && sl.grammar->Terminated());
              const bool hit_limit = (static_cast<int>(sl.emitted) >= sl.req.max_tokens) ||
                                     (static_cast<int>(sl.req.ids.size() + sl.emitted) - 1 >= sl.capacity);
              if (is_stop || hit_limit) {
                finished = true;
                finished_stop = is_stop;
                keep_steps = r + 1;
                break;
              }
              if (matched_draft) {
                keep_steps = accepted + 1;
              } else {
                keep_steps = accepted + 1;
                break;
              }
            }
            crucible::deepseekv41::RunDsv41RestoreVerifyStepTu(*model_, sl.dev_state, sl.rollback, keep_steps,
                                                               stream_->handle);
            slot_accepted[b] = accepted;
            slot_keep[b] = keep_steps;
            slot_finished[b] = finished;
            slot_finished_stop[b] = finished_stop;
            slot_dead_end[b] = dead_end;
            if (!dead_end) upd_slots.push_back({&sl.dev_state, sub_row_off[i], keep_steps});
          }
          if (!upd_slots.empty()) {
            crucible::deepseekv41::RunDsv41UpdateDsparkKvBatchedTu(*model_, upd_slots, exact_mode, stream_->handle);
          }
        }
      };
      run_verify_group(fwd_fast, false);
      run_verify_group(fwd_exact, true);

      // Phase 3: Update host slot state, finalize completed slots, commit surviving slots with LIFO preemption,
      // and emit events in exact `live_ids` order.
      const double step_dt = SteadyNowSeconds() - t0;
      Events out = std::move(pre_events);
      std::vector<std::pair<uint64_t, std::vector<int>>> surviving_commits;
      surviving_commits.reserve(B);
      for (size_t b = 0; b < B; ++b) {
        Slot& sl = *slot_ptrs[b];
        if (!is_spec[b]) {
          const int prev_tok = sl.last_token;
          sl.history.push_back(prev_tok);
          sl.cache_key.push_back(prev_tok);
          sl.decoder_contiguous_rows = std::min(W, sl.decoder_contiguous_rows + 1);
          if (need_taps[b]) sl.mtp_contiguous_rows = std::min(W, sl.mtp_contiguous_rows + 1);
          else sl.mtp_contiguous_rows = 0;
          sl.decode_s += step_dt;
          bool survived = false;
          Events evs = EmitNextToken(sl, std::span<const int>(&prev_tok, 1), &survived);
          out.insert(out.end(), std::make_move_iterator(evs.begin()), std::make_move_iterator(evs.end()));
          if (survived && paged_) surviving_commits.emplace_back(sl.request_id, std::vector<int>{prev_tok});
          continue;
        }
        if (slot_dead_end[b]) {
          ClosePagedSequence(sl, /*capture=*/false);
          ClearSlotAfterDeactivate(sl);
          out.insert(out.end(), std::make_move_iterator(slot_events[b].begin()),
                     std::make_move_iterator(slot_events[b].end()));
          continue;
        }
        const int keep_steps = slot_keep[b];
        sl.history.insert(sl.history.end(), verify_ids[b].begin(), verify_ids[b].begin() + keep_steps);
        sl.cache_key.insert(sl.cache_key.end(), verify_ids[b].begin(), verify_ids[b].begin() + keep_steps);
        sl.decoder_contiguous_rows = std::min(W, sl.decoder_contiguous_rows + keep_steps);
        sl.mtp_contiguous_rows = std::min(W, sl.mtp_contiguous_rows + keep_steps);
        sl.has_draft = true;
        sl.draft_proposed += static_cast<int64_t>(drafts_per_slot[b].size());
        sl.draft_accepted += slot_accepted[b];
        ++sl.draft_steps;
        sl.decode_s += step_dt;
        out.insert(out.end(), std::make_move_iterator(slot_events[b].begin()),
                   std::make_move_iterator(slot_events[b].end()));
        const auto kept_span = std::span<const int>(verify_ids[b].data(), static_cast<size_t>(keep_steps));
        if (slot_finished[b]) {
          if (paged_) CommitAndFinishPagedDecode(sl, kept_span, /*capture=*/true);
          else FinalizeCompletedSlot(sl);
          out.push_back(MakeDoneEvent(sl, slot_finished_stop[b]));
          sl.active = false;
          sl.grammar.reset();
        } else if (paged_) {
          surviving_commits.emplace_back(sl.request_id, std::vector<int>(kept_span.begin(), kept_span.end()));
        }
      }
      if (paged_) CommitSurvivingPagedTokens(surviving_commits, out);
      return out;
    } catch (...) {
      if (mutated) poisoned_ = true;
      throw;
    }
  }

  Events SpecStep(uint64_t id) override {
    std::lock_guard<std::mutex> model_lk(*model_mu_);
    CheckNotPoisoned();
    return SpecStepLocked(id);
  }

 private:
  Events StepLocked(const std::vector<uint64_t>& ids, bool already_prepared = false) {
    if (ids.empty()) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "deepseekv41 step: empty request_ids");
    }
    std::set<uint64_t> seen;
    for (uint64_t id : ids) {
      if (!seen.insert(id).second) {
        throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "deepseekv41 step: duplicate request_id in batch");
      }
      const Slot& sl = FindSlot(id);
      if (sl.prefill_cursor != sl.req.ids.size()) {
        throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "deepseekv41 step: request not prefilled");
      }
    }
    Events out;
    std::vector<uint64_t> live_ids = ids;
    if (!already_prepared && paged_) {
      PrepareDecodeSlots(live_ids, out);
      if (live_ids.empty()) return out;
    }
    const int W = std::max(1, cfg_.geom.sliding_window);
    bool mutated = false;
    try {
      if (live_ids.size() == 1u) {
        Slot& sl = FindSlot(live_ids[0]);
        const bool exact_mode = sl.exact_mode;
        const double t0 = SteadyNowSeconds();
        mutated = true;
        const bool use_dspark = dspark_enabled_ && sl.req.spec > 0;
        const auto route = Dsv41RouteForPhase(cfg_, sl.req.phases, sl.sampler.Phase());
        const int prev_tok = sl.last_token;
        CheckPagedWriteRoom(sl, 1);
        sl.pending_logits = crucible::deepseekv41::RunDsv41ForwardTu(
            *model_, {prev_tok}, sl.dev_state, /*full_logits=*/false, exact_mode, stream_->handle, nullptr,
            /*capture_dspark_taps=*/use_dspark, nullptr, /*compute_logits=*/true, ScreenHint(sl, exact_mode), 0, route);
        sl.history.push_back(prev_tok);
        sl.cache_key.push_back(prev_tok);
        sl.decoder_contiguous_rows = std::min(W, sl.decoder_contiguous_rows + 1);
        if (use_dspark) {
          crucible::deepseekv41::RunDsv41UpdateDsparkKvTu(*model_, sl.dev_state, 1, exact_mode, stream_->handle);
          sl.mtp_contiguous_rows = std::min(W, sl.mtp_contiguous_rows + 1);
        } else {
          sl.mtp_contiguous_rows = 0;
        }
        sl.decode_s += (SteadyNowSeconds() - t0);
        bool survived = false;
        Events evs = EmitNextToken(sl, std::span<const int>(&prev_tok, 1), &survived);
        out.insert(out.end(), std::make_move_iterator(evs.begin()), std::make_move_iterator(evs.end()));
        if (survived && paged_) {
          std::vector<std::pair<uint64_t, std::vector<int>>> one;
          one.emplace_back(sl.request_id, std::vector<int>{prev_tok});
          CommitSurvivingPagedTokens(one, out);
        }
        return out;
      }

      const size_t B = live_ids.size();
      const int max_sub = std::min(kDsv41MaxServeStreams, std::max(prefill_rows_, 1));
      const double t0 = SteadyNowSeconds();
      std::vector<Slot*> slot_ptrs(B, nullptr);
      std::vector<int> prev_toks(B, -1);
      std::vector<bool> use_dspark(B, false);
      std::vector<size_t> fast_idx;
      std::vector<size_t> exact_idx;
      for (size_t b = 0; b < B; ++b) {
        Slot& sl = FindSlot(live_ids[b]);
        slot_ptrs[b] = &sl;
        prev_toks[b] = sl.last_token;
        use_dspark[b] = (dspark_enabled_ && sl.req.spec > 0);
        if (sl.exact_mode) exact_idx.push_back(b);
        else fast_idx.push_back(b);
      }

      auto run_step_group = [&](const std::vector<size_t>& group, bool exact_mode) {
        for (size_t pos = 0; pos < group.size(); pos += static_cast<size_t>(max_sub)) {
          const size_t S = std::min<size_t>(static_cast<size_t>(max_sub), group.size() - pos);
          mutated = true;
          if (S == 1u) {
            const size_t b = group[pos];
            Slot& sl = *slot_ptrs[b];
            const auto route = Dsv41RouteForPhase(cfg_, sl.req.phases, sl.sampler.Phase());
            CheckPagedWriteRoom(sl, 1);
            sl.pending_logits = crucible::deepseekv41::RunDsv41ForwardTu(
                *model_, {prev_toks[b]}, sl.dev_state, /*full_logits=*/false, exact_mode, stream_->handle, nullptr,
                /*capture_dspark_taps=*/use_dspark[b], nullptr, /*compute_logits=*/true, ScreenHint(sl, exact_mode), 0,
                route);
            if (use_dspark[b]) {
              crucible::deepseekv41::RunDsv41UpdateDsparkKvTu(*model_, sl.dev_state, 1, exact_mode, stream_->handle);
            }
            continue;
          }
          std::vector<crucible::deepseekv41::Dsv41GpuBatchSlot> bslots(S);
          HeadScreenHint batch_hint = HeadScreenHint::kGreedy;
          for (size_t i = 0; i < S; ++i) {
            const size_t b = group[pos + i];
            Slot& sl = *slot_ptrs[b];
            CheckPagedWriteRoom(sl, 1);
            bslots[i].state = &sl.dev_state;
            bslots[i].input_ids = {prev_toks[b]};
            bslots[i].capture_dspark_taps = use_dspark[b];
            bslots[i].moe_route = Dsv41RouteForPhase(cfg_, sl.req.phases, sl.sampler.Phase());
            batch_hint = CombineHeadScreenHint(batch_hint, ScreenHint(sl, exact_mode));
          }
          std::vector<std::vector<float>> sub_logits = crucible::deepseekv41::RunDsv41BatchedForwardTu(
              *model_, bslots, /*full_logits=*/false, exact_mode, stream_->handle, batch_hint);
          std::vector<crucible::deepseekv41::Dsv41GpuDsparkUpdateSlot> upd_slots;
          upd_slots.reserve(S);
          for (size_t i = 0; i < S; ++i) {
            const size_t b = group[pos + i];
            slot_ptrs[b]->pending_logits = std::move(sub_logits[i]);
            if (use_dspark[b]) {
              upd_slots.push_back({&slot_ptrs[b]->dev_state, static_cast<int>(i), 1});
            }
          }
          if (!upd_slots.empty()) {
            crucible::deepseekv41::RunDsv41UpdateDsparkKvBatchedTu(*model_, upd_slots, exact_mode, stream_->handle);
          }
        }
      };
      run_step_group(fast_idx, false);
      run_step_group(exact_idx, true);

      const double step_dt = SteadyNowSeconds() - t0;
      std::vector<std::pair<uint64_t, std::vector<int>>> surviving_commits;
      surviving_commits.reserve(B);
      for (size_t b = 0; b < B; ++b) {
        Slot& sl = *slot_ptrs[b];
        sl.history.push_back(prev_toks[b]);
        sl.cache_key.push_back(prev_toks[b]);
        sl.decoder_contiguous_rows = std::min(W, sl.decoder_contiguous_rows + 1);
        if (use_dspark[b]) sl.mtp_contiguous_rows = std::min(W, sl.mtp_contiguous_rows + 1);
        else sl.mtp_contiguous_rows = 0;
        sl.decode_s += step_dt;
        bool survived = false;
        Events evs = EmitNextToken(sl, std::span<const int>(&prev_toks[b], 1), &survived);
        out.insert(out.end(), std::make_move_iterator(evs.begin()), std::make_move_iterator(evs.end()));
        if (survived && paged_) surviving_commits.emplace_back(sl.request_id, std::vector<int>{prev_toks[b]});
      }
      if (paged_) CommitSurvivingPagedTokens(surviving_commits, out);
    } catch (...) {
      if (mutated) poisoned_ = true;
      throw;
    }
    return out;
  }

  Events SpecStepLocked(uint64_t id, bool already_prepared = false) {
    Slot& sl = FindSlot(id);
    if (sl.prefill_cursor != sl.req.ids.size()) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "deepseekv41 spec_step: request not prefilled");
    }
    Events pre_events;
    if (!already_prepared && paged_) {
      std::vector<uint64_t> live_ids = {id};
      PrepareDecodeSlots(live_ids, pre_events);
      if (live_ids.empty()) return pre_events;
    }
    const int rem_tok = sl.req.max_tokens - static_cast<int>(sl.emitted);
    const int kv_used = static_cast<int>(sl.req.ids.size() + sl.emitted) - 1;
    const int rem = std::min(rem_tok, sl.capacity - kv_used);
    auto plain = [&] {
      Events evs = StepLocked({id}, /*already_prepared=*/true);
      pre_events.insert(pre_events.end(), std::make_move_iterator(evs.begin()), std::make_move_iterator(evs.end()));
      return std::move(pre_events);
    };
    if (!dspark_enabled_ || sl.req.spec <= 0 || rem <= 1) return plain();

    const double t0 = SteadyNowSeconds();
    const bool exact_mode = sl.exact_mode;
    const int blk_cap = std::max(1, cfg_.geom.dspark_block_size);
    const int k_max = std::min({sl.req.spec, blk_cap, rem - 1});

    crucible::deepseekv41::DsparkProposal prop;
    try {
      prop = crucible::deepseekv41::RunDsv41ProposeDsparkTu(*model_, sl.last_token, sl.dev_state, k_max,
                                                            draft_confidence_, exact_mode,
                                                            stream_->handle,
                                                            ScreenHint(sl, exact_mode));
    } catch (...) {
      poisoned_ = true;
      throw;
    }
    int k_draft = std::min(k_max, prop.confidence_keep_len);
    std::vector<int> drafts(prop.draft_tokens.begin(), prop.draft_tokens.begin() + k_draft);
    std::vector<int> no_buckets;
    sl.req.phases.LimitDrafts(drafts, sl.sampler.Phase(), cfg_.geom.num_experts_per_tok, no_buckets);
    if (sl.grammar) crucible::CutDrafts(*sl.grammar, drafts);
    if (paged_ && kv_mgr_ && !drafts.empty()) {
      const uint32_t base_need = kv_mgr_->PagesNeededToAppend(sl.pool_seq_id, 1);
      const uint32_t spec_need = kv_mgr_->PagesNeededToAppend(sl.pool_seq_id, 1u + drafts.size());
      if (spec_need > base_need) kv_mgr_->TryExpandForSpeculativePages(spec_need);
      const uint64_t avail_now = kv_mgr_->AllocatableAndEvictablePages();
      uint64_t avail_extra = (avail_now > base_need) ? (avail_now - base_need) : 0u;
      const int keep =
          kv_mgr_->ClampSpeculativeDraftsToCapacity(sl.pool_seq_id, static_cast<int>(drafts.size()), avail_extra);
      if (keep < static_cast<int>(drafts.size())) drafts.resize(static_cast<size_t>(keep));
    }
    k_draft = static_cast<int>(drafts.size());
    if (k_draft <= 0) return plain();

    std::vector<int> verify_ids{sl.last_token};
    verify_ids.insert(verify_ids.end(), drafts.begin(), drafts.end());

    bool mutated = false;
    try {
      mutated = true;
      const auto route = Dsv41RouteForPhase(cfg_, sl.req.phases, sl.sampler.Phase());
      CheckPagedWriteRoom(sl, verify_ids.size());
      const auto& active = sl.req.phases.Active(sl.sampler.base, sl.sampler.Phase());
      const auto hint = ScreenHint(sl, exact_mode, drafts);
      const bool compact = !exact_mode && !logits_tap_ && !sl.req.top_logprobs && hint == HeadScreenHint::kExact &&
                           sampling::CanScreenSupport(active) && HeadScreenFromEnv();
      auto readout = crucible::deepseekv41::RunDsv41VerifyTu(*model_, verify_ids, sl.dev_state, exact_mode,
          stream_->handle, sl.rollback, hint, route, compact ? active.temperature : 0);

      const int V = cfg_.geom.vocab_size;
      const int W = std::max(1, cfg_.geom.sliding_window);
      Events out = std::move(pre_events);
      int accepted = 0;
      int keep_steps = 1;
      bool finished = false;
      bool finished_stop = false;
      bool dead_end = false;
      for (int i = 0; i <= k_draft; ++i) {
        auto token = readout.packets.empty() ? std::nullopt :
            sl.sampler.DrawSupport(sl.req, readout.packets[i], V, sl.emitted, sl.grammar.get());
        if (!token) {
          auto row = readout.Row(i, V, stream_->handle);
          TapLogits(sl.request_id, row);
          token = sl.sampler.DrawFull(sl.req, row, sl.emitted, sl.grammar.get());
        }
        const int tok = *token;
        if (sl.grammar && sl.grammar->DeadEnd()) {
          dead_end = true;
          keep_steps = std::max(1, i);
          Event err;
          err.kind = CRUCIBLE_EVENT_ERROR;
          err.request_id = sl.request_id;
          err.slot_generation = sl.generation;
          err.message = crucible::kConstraintDeadEndMessage;
          out.push_back(std::move(err));
          break;
        }
        out.push_back(CommitTarget(sl, tok));

        const bool matched_draft = (i < k_draft && tok == drafts[static_cast<size_t>(i)]);
        if (matched_draft) ++accepted;
        const bool is_stop =
            (sl.req.default_stop && IsDsv41Eos(cfg_, tok)) ||
            (std::find(sl.req.stop_ids.begin(), sl.req.stop_ids.end(), tok) != sl.req.stop_ids.end()) ||
            (sl.grammar && sl.grammar->Terminated());
        const bool hit_limit = (static_cast<int>(sl.emitted) >= sl.req.max_tokens) ||
                               (static_cast<int>(sl.req.ids.size() + sl.emitted) - 1 >= sl.capacity);
        if (is_stop || hit_limit) {
          finished = true;
          finished_stop = is_stop;
          keep_steps = i + 1;
          break;
        }
        keep_steps = accepted + 1;
        if (!matched_draft) break;
      }

      crucible::deepseekv41::RunDsv41RestoreVerifyStepTu(*model_, sl.dev_state, sl.rollback, keep_steps,
                                                         stream_->handle);
      if (dead_end) {
        ClosePagedSequence(sl, /*capture=*/false);
        ClearSlotAfterDeactivate(sl);
        return out;
      }
      // Always update DSpark KV for kept rows, including on the final turn, so end-of-turn snapshots stay coherent.
      crucible::deepseekv41::RunDsv41UpdateDsparkKvTu(*model_, sl.dev_state, keep_steps, exact_mode, stream_->handle);
      sl.history.insert(sl.history.end(), verify_ids.begin(), verify_ids.begin() + keep_steps);
      sl.cache_key.insert(sl.cache_key.end(), verify_ids.begin(), verify_ids.begin() + keep_steps);
      sl.decoder_contiguous_rows = std::min(W, sl.decoder_contiguous_rows + keep_steps);
      sl.mtp_contiguous_rows = std::min(W, sl.mtp_contiguous_rows + keep_steps);
      sl.has_draft = true;
      sl.draft_proposed += k_draft;
      sl.draft_accepted += accepted;
      ++sl.draft_steps;
      sl.decode_s += (SteadyNowSeconds() - t0);
      const auto kept_span = std::span<const int>(verify_ids.data(), static_cast<size_t>(keep_steps));
      if (finished) {
        if (paged_) CommitAndFinishPagedDecode(sl, kept_span, /*capture=*/true);
        else FinalizeCompletedSlot(sl);
        out.push_back(MakeDoneEvent(sl, finished_stop));
        sl.active = false;
        sl.grammar.reset();
      } else if (paged_) {
        std::vector<std::pair<uint64_t, std::vector<int>>> one;
        one.emplace_back(sl.request_id, std::vector<int>(kept_span.begin(), kept_span.end()));
        CommitSurvivingPagedTokens(one, out);
      }
      return out;
    } catch (...) {
      if (mutated) poisoned_ = true;
      throw;
    }
  }

 public:
  void Settle() override {
    std::lock_guard<std::mutex> model_lk(*model_mu_);
    CheckNotPoisoned();
    if (stream_ && stream_->handle != nullptr) {
      try {
        HIP_OK(hipStreamSynchronize(stream_->handle));
      } catch (...) {
        poisoned_ = true;
        throw;
      }
    }
  }

  void Close(uint64_t id) override {
    std::lock_guard<std::mutex> model_lk(*model_mu_);
    for (Slot& sl : slots_) {
      if (!sl.active || sl.request_id != id) continue;
      std::exception_ptr err;
      bool keep_resident = false;
      if (paged_) {
        // A closed request keeps its written pages; a complete prefill also leaves a turn checkpoint.
        try {
          ClosePagedSequence(sl, /*capture=*/!poisoned_ && sl.prefill_cursor == sl.req.ids.size());
        } catch (...) {
          poisoned_ = true;
          err = std::current_exception();
        }
      } else if (!poisoned_ && sl.prefill_cursor == sl.req.ids.size() && sl.req.cache_control != "bypass" &&
                 sl.dev_state.pending_decoder_begin == 0) {
        try {
          FinalizeCompletedSlot(sl);
          keep_resident = true;
        } catch (...) {
          poisoned_ = true;
          err = std::current_exception();
        }
      }
      ClearSlotAfterDeactivate(sl, !keep_resident);
      if (err) std::rethrow_exception(err);
      return;
    }
  }

  bool UsesUnifiedKv() const noexcept override { return paged_; }

  void TickMaintenance() override {
    std::lock_guard<std::mutex> model_lk(*model_mu_);
    if (!kv_mgr_ || poisoned_) return;
    try {
      kv_mgr_->TickMaintenance();
    } catch (...) {
      poisoned_ = true;
      throw;
    }
  }

  std::string KvPoolReleaseJson(uint32_t target_segments) override {
    std::lock_guard<std::mutex> model_lk(*model_mu_);
    if (!kv_mgr_ || poisoned_) return {};
    try {
      return kv_mgr_->ReleaseSegmentsJson(target_segments);
    } catch (...) {
      poisoned_ = true;
      throw;
    }
  }

  std::string KvPoolStatusJson() override {
    std::lock_guard<std::mutex> model_lk(*model_mu_);
    if (!kv_mgr_ || poisoned_) return {};
    const double now_s = SteadyNowSeconds();
    std::vector<Dsv41SessionTelemetryItem> items;
    for (const Slot& sl : slots_) {
      if (!sl.active || !sl.pool_open) continue;
      Dsv41SessionTelemetryItem item;
      item.request_id = sl.request_id;
      item.pool_seq_id = sl.pool_seq_id;
      item.state = sl.prefill_cursor < sl.req.ids.size() ? "prefill" : "decode";
      item.prompt_tokens = sl.req.ids.size();
      item.generated_tokens = sl.emitted;
      item.age_s = std::max(0.0, now_s - sl.open_time_s);
      items.push_back(item);
    }
    return kv_mgr_->StatusJson("deepseek-v4.1-flash", items, items.size());
  }

 private:
  static constexpr auto kPagedTier = crucible::deepseekv41::KvPrecisionTier::kNativeFp4Fp8;

  // Fast and exact numerics produce different rows, so their pages and checkpoints never mix.
  static std::string_view PagedPolicyKey(bool exact_mode) noexcept { return exact_mode ? "exact" : "fast"; }

  int SlotIndex(const Slot& sl) const noexcept { return static_cast<int>(&sl - slots_.data()); }

  // A forward pass of rows tokens writes rows [pos, pos + rows). Rows past the bound pages land in the slot's
  // single overflow page, so they must end inside it; otherwise they would wrap onto earlier overflow rows.
  void CheckPagedWriteRoom(const Slot& sl, size_t rows) const {
    if (!paged_ || !sl.pool_open) return;
    const size_t bound = kv_mgr_->PageSpan(sl.pool_seq_id).size();
    if (static_cast<size_t>(std::max(0, sl.dev_state.pos)) + rows > (bound + 1) * kKvPageTokens) {
      throw std::logic_error("deepseekv41 paged session: forward pass would write past the slot overflow page");
    }
  }

  Dsv41CheckpointState PagedCheckpointState(const Slot& sl, bool dec_valid, bool mtp_valid, int think_top_k) const {
    Dsv41CheckpointState st;
    st.tokens = sl.cache_key.size();
    st.written_tokens = static_cast<size_t>(std::max(0, sl.dev_state.pos));
    st.pos = sl.dev_state.pos;
    st.pending_decoder_begin = sl.dev_state.pending_decoder_begin;
    st.mtp_pos = sl.dev_state.mtp_pos;
    st.decoder_window_valid = dec_valid && sl.dev_state.decoder_window_valid;
    st.mtp_window_valid = mtp_valid;
    st.think_moe_top_k = think_top_k;
    return st;
  }

  void CapturePagedCheckpoint(Slot& sl, bool dec_valid, bool mtp_valid, int think_top_k) {
    const double t0 = SteadyNowSeconds();
    (void)kv_mgr_->CaptureCheckpoint(SlotIndex(sl), sl.pool_seq_id, sl.pool_tenant, sl.cache_key, sl.images,
                                     PagedCheckpointState(sl, dec_valid, mtp_valid, think_top_k),
                                     sl.req.cache_control == "refresh");
    sl.capture_s += std::max(0.0, SteadyNowSeconds() - t0);
  }

  // After a prefill sub-chunk: the device holds rows for every token below pos. Completed pages may become
  // shared prefix pages, and a capture point stores an O(1) turn checkpoint when the state is coherent.
  void CommitPagedPrefill(Slot& sl, bool capture, bool dec_valid, bool mtp_valid) {
    if (!sl.pool_open) return;
    const size_t pos = static_cast<size_t>(std::max(0, sl.dev_state.pos));
    kv_mgr_->MarkWrittenTokens(sl.pool_seq_id, pos);
    if (sl.req.cache_control == "bypass") return;
    kv_mgr_->CanonicalizeCompletedBlocks(SlotIndex(sl), sl.pool_seq_id, pos / kKvPageTokens);
    if (capture) CapturePagedCheckpoint(sl, dec_valid, mtp_valid, /*think_top_k=*/0);
  }

  void ClearSlotAfterDeactivate(Slot& sl, bool clear_resident = true) noexcept {
    if (clear_resident) {
      sl.resident_valid = false;
      sl.resident_history.clear();
      sl.resident_cache_key.clear();
      sl.resident_images.clear();
    }
    sl.active = false;
    sl.request_id = 0;
    sl.pool_open = false;
    sl.pool_seq_id = 0;
    sl.pool_limited = false;
    sl.pending_logits.clear();
    sl.grammar.reset();
    sl.images.clear();
    sl.staged_images.clear();
    sl.encoded_spans.clear();
    sl.encoded_image_flags.clear();
    sl.full_cache_key.clear();
    sl.cache_key.clear();
  }

  Slot* FindActiveSlotPtr(uint64_t id) noexcept {
    for (Slot& sl : slots_) {
      if (sl.active && sl.request_id == id) return &sl;
    }
    return nullptr;
  }

  void PauseVictimBySeq(uint64_t victim_seq_id, Events& out) {
    Slot* victim = nullptr;
    for (Slot& sl : slots_) {
      if (sl.active && sl.pool_open && sl.pool_seq_id == victim_seq_id) {
        victim = &sl;
        break;
      }
    }
    if (!victim) return;
    Slot& sl = *victim;
    const uint64_t req_id = sl.request_id;
    const uint64_t gen = sl.generation;
    const int idx = SlotIndex(sl);
    const bool keep = sl.req.cache_control != "bypass" && !poisoned_;
    if (keep && !sl.pool_limited) {
      const int pos = sl.dev_state.pos;
      const int W = std::max(1, cfg_.geom.sliding_window);
      // Open reserves the whole prompt. Only written rows are safe, including during an overflow commit.
      if (pos > 0 && sl.history.size() == static_cast<size_t>(pos) && sl.cache_key.size() == sl.history.size() &&
          kv_mgr_->WrittenTokens(sl.pool_seq_id) >= static_cast<size_t>(pos)) {
        const bool dec_ok = sl.dev_state.decoder_window_valid && sl.decoder_contiguous_rows >= std::min(pos, W);
        const bool mtp_ok = dec_ok && dspark_enabled_ && sl.req.spec > 0 &&
                            sl.mtp_contiguous_rows >= std::min(pos, W) && sl.dev_state.mtp_pos == pos;
        const size_t canon_blocks =
            Dsv41CloseCanonicalizeBlocks(static_cast<size_t>(pos), sl.req.ids.size(), sl.req.phases.think_moe_top_k);
        kv_mgr_->CanonicalizeCompletedBlocks(idx, sl.pool_seq_id, canon_blocks);
        if (static_cast<size_t>(pos) > sl.cached_tokens) {
          CapturePagedCheckpoint(sl, dec_ok, mtp_ok, sl.req.phases.think_moe_top_k);
        }
      }
    }
    sl.pool_open = false;
    kv_mgr_->PauseSequence(idx, sl.pool_seq_id, keep);
    ClearSlotAfterDeactivate(sl);
    Event pev;
    pev.kind = kEventPaused;
    pev.request_id = req_id;
    pev.slot_generation = gen;
    pev.message = "kv_pool_lifo";
    out.push_back(std::move(pev));
  }

  void PrepareDecodeSlots(std::vector<uint64_t>& live_ids, Events& out) {
    if (!paged_ || !kv_mgr_ || live_ids.empty()) return;
    std::vector<uint64_t> ordered = live_ids;
    std::sort(ordered.begin(), ordered.end(), [&](uint64_t a, uint64_t b) {
      return kv_mgr_->SequenceAdmitOrder(FindSlot(a).pool_seq_id) <
             kv_mgr_->SequenceAdmitOrder(FindSlot(b).pool_seq_id);
    });
    uint32_t reserved_pages = 0;
    for (uint64_t id : ordered) {
      Slot* sl = FindActiveSlotPtr(id);
      if (!sl || !sl->pool_open) continue;
      const uint32_t need_here = kv_mgr_->PagesNeededToAppend(sl->pool_seq_id, 1);
      const auto outcome = kv_mgr_->EnsureCapacityForStep(
          sl->pool_seq_id, 1, /*allow_preempt=*/true,
          [&](uint64_t victim_seq) { PauseVictimBySeq(victim_seq, out); }, reserved_pages);
      if (outcome == Dsv41PagedKvManager::CommitOutcome::Ok) {
        reserved_pages += need_here;
      }
      // Never emit a zero-token done on SingleSessionCeiling here (batch-v1 requires a token before done):
      // the sole surviving sequence runs 1-token forward into its private overflow page, emits its token,
      // and CommitSurvivingPagedTokens then emits done (pool_limit: true).
    }
    live_ids.erase(std::remove_if(live_ids.begin(), live_ids.end(),
                                  [&](uint64_t id) { return FindActiveSlotPtr(id) == nullptr; }),
                   live_ids.end());
  }

  void CommitAndFinishPagedDecode(Slot& sl, std::span<const int> tokens, bool capture) {
    bool commit_ok = true;
    if (paged_ && sl.pool_open && !tokens.empty() && sl.req.cache_control != "bypass") {
      const bool can_canon = Dsv41CanCanonicalizeDecode(sl.req.cache_control, sl.req.phases.think_moe_top_k);
      const auto outcome = kv_mgr_->CommitDecodeTokens(SlotIndex(sl), sl.pool_seq_id, tokens, can_canon,
                                                       /*allow_preempt=*/false, [](uint64_t) {});
      commit_ok = (outcome == Dsv41PagedKvManager::CommitOutcome::Ok);
      if (commit_ok) kv_mgr_->MarkWrittenTokens(sl.pool_seq_id, static_cast<size_t>(std::max(0, sl.dev_state.pos)));
    }
    sl.staged_images.clear();
    sl.encoded_spans.clear();
    sl.encoded_image_flags.clear();
    ClosePagedSequence(sl, capture && commit_ok);
    sl.resident_valid = false;
    sl.images.clear();
  }

  // Commits tokens whose rows the last forward pass wrote (rows past the bound pages sit in the slot overflow
  // page until this call moves them). Commits in ascending admit order with live LIFO preemption so older
  // sequences finish cleanly; at a single-session hard ceiling the surviving request ends with pool_limit.
  void CommitSurvivingPagedTokens(const std::vector<std::pair<uint64_t, std::vector<int>>>& commits, Events& out) {
    if (!paged_ || !kv_mgr_ || commits.empty()) return;
    std::vector<size_t> order(commits.size());
    for (size_t i = 0; i < commits.size(); ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
      const Slot* sa = FindActiveSlotPtr(commits[a].first);
      const Slot* sb = FindActiveSlotPtr(commits[b].first);
      const uint64_t oa = (sa && sa->pool_open) ? kv_mgr_->SequenceAdmitOrder(sa->pool_seq_id) : UINT64_MAX;
      const uint64_t ob = (sb && sb->pool_open) ? kv_mgr_->SequenceAdmitOrder(sb->pool_seq_id) : UINT64_MAX;
      return oa < ob;
    });
    for (size_t idx : order) {
      const uint64_t req_id = commits[idx].first;
      const auto& tokens = commits[idx].second;
      Slot* sl = FindActiveSlotPtr(req_id);
      if (!sl || !sl->pool_open || sl->pool_limited || tokens.empty()) continue;
      const bool can_cache = sl->req.cache_control != "bypass" && !poisoned_;
      const bool can_canon = Dsv41CanCanonicalizeDecode(sl->req.cache_control, sl->req.phases.think_moe_top_k);
      const auto outcome = kv_mgr_->CommitDecodeTokens(
          SlotIndex(*sl), sl->pool_seq_id, tokens, can_canon, /*allow_preempt=*/true,
          [&](uint64_t victim_seq) { PauseVictimBySeq(victim_seq, out); });
      if (outcome == Dsv41PagedKvManager::CommitOutcome::Ok) {
        const int new_pos = sl->dev_state.pos;
        kv_mgr_->MarkWrittenTokens(sl->pool_seq_id, static_cast<size_t>(std::max(0, new_pos)));
        if (sl->dev_state.pending_decoder_begin == 0 && new_pos > 0 &&
            tokens.size() <= static_cast<size_t>(new_pos) &&
            sl->history.size() == static_cast<size_t>(new_pos) &&
            ShouldCaptureDsv41PeriodicDecodeCheckpoint(new_pos - static_cast<int>(tokens.size()), new_pos, can_cache,
                                                       can_canon, kv_mgr_->SequencePoolTokenCount(sl->pool_seq_id),
                                                       sl->cache_key.size())) {
          const int W = std::max(1, cfg_.geom.sliding_window);
          const bool dec_ok = sl->dev_state.decoder_window_valid && sl->decoder_contiguous_rows >= std::min(new_pos, W);
          const bool mtp_ok = dec_ok && dspark_enabled_ && sl->req.spec > 0 &&
                              sl->mtp_contiguous_rows >= std::min(new_pos, W) && sl->dev_state.mtp_pos == new_pos;
          const double t0 = SteadyNowSeconds();
          (void)MaybeCaptureDsv41PeriodicDecodeCheckpoint(
              *kv_mgr_, SlotIndex(*sl), sl->pool_seq_id, sl->pool_tenant, sl->cache_key, sl->images,
              PagedCheckpointState(*sl, dec_ok, mtp_ok, sl->req.phases.think_moe_top_k),
              static_cast<int>(tokens.size()), can_cache, can_canon, sl->req.cache_control == "refresh");
          sl->capture_s += std::max(0.0, SteadyNowSeconds() - t0);
        }
      } else if (outcome == Dsv41PagedKvManager::CommitOutcome::SingleSessionCeiling) {
        Slot* cur = FindActiveSlotPtr(req_id);
        if (cur) {
          cur->pool_limited = true;
          FinalizeCompletedSlot(*cur);
          out.push_back(MakeDoneEvent(*cur, /*stopped=*/false));
          ClearSlotAfterDeactivate(*cur);
        }
      }
    }
  }

  // Ends the pool sequence of a slot. With capture, a coherent end of turn stores a turn checkpoint first, so
  // the next turn of the conversation restores it. Pages stay cached unless the request bypassed the cache.
  void ClosePagedSequence(Slot& sl, bool capture) {
    if (!paged_ || !sl.pool_open) return;
    sl.pool_open = false;
    const int idx = SlotIndex(sl);
    const bool keep = sl.req.cache_control != "bypass" && !poisoned_;
    if (capture && keep && !sl.pool_limited) {
      const int pos = sl.dev_state.pos;
      const int W = std::max(1, cfg_.geom.sliding_window);
      if (pos > 0 && sl.dev_state.pending_decoder_begin == 0 && sl.history.size() == static_cast<size_t>(pos) &&
          sl.cache_key.size() == static_cast<size_t>(pos) &&
          kv_mgr_->SequencePoolTokenCount(sl.pool_seq_id) == static_cast<size_t>(pos)) {
        const bool dec_ok = sl.dev_state.decoder_window_valid && sl.decoder_contiguous_rows >= std::min(pos, W);
        const bool mtp_ok = dec_ok && dspark_enabled_ && sl.req.spec > 0 &&
                            sl.mtp_contiguous_rows >= std::min(pos, W) && sl.dev_state.mtp_pos == pos;
        const size_t canon_blocks =
            Dsv41CloseCanonicalizeBlocks(static_cast<size_t>(pos), sl.req.ids.size(), sl.req.phases.think_moe_top_k);
        kv_mgr_->CanonicalizeCompletedBlocks(idx, sl.pool_seq_id, canon_blocks);
        CapturePagedCheckpoint(sl, dec_ok, mtp_ok, sl.req.phases.think_moe_top_k);
      }
    }
    kv_mgr_->ReleaseSequence(idx, sl.pool_seq_id, keep);
  }

  void EnsureChunkImagesEncoded(Slot& sl, size_t sub_off, size_t sub_end, bool exact_mode, bool& device_mutated) {
    for (size_t i = 0; i < sl.images.size(); ++i) {
      const auto& img = sl.images[i];
      const size_t img_s = static_cast<size_t>(img.offset);
      const size_t img_e = static_cast<size_t>(img.End(cfg_.vision));
      if (img_s < sub_end && img_e > sub_off && sl.encoded_image_flags[i] == 0u) {
        const std::vector<uint8_t> rgb =
            (i < sl.staged_images.size())
                ? crucible::deepseekv41::ConsumeDsv41StagedImage(sl.staged_images[i], img)
                : crucible::deepseekv41::ReadDsv41ImagePixels(img);
        crucible::deepseekv41::Dsv41EncodedImageSpan span;
        span.offset = img.offset;
        span.end = img.End(cfg_.vision);
        const int n_tok = img.Tokens(cfg_.vision);
        span.embeds.resize(static_cast<size_t>(n_tok) * static_cast<size_t>(cfg_.geom.hidden_size));
        device_mutated = true;
        crucible::deepseekv41::RunDsv41VisionEncodeSpanTu(*vision_weights_, *vision_ws_, rgb.data(), img.height,
                                                          img.width, /*round_bf16=*/true, exact_mode,
                                                          span.embeds.data(), stream_->handle);
        sl.encoded_spans[i] = std::move(span);
        sl.encoded_image_flags[i] = 1u;
        ++vision_images_encoded_;
      }
    }
  }

  void ReleaseConsumedImageSpans(Slot& sl, size_t cursor_end) noexcept {
    for (size_t i = 0; i < sl.encoded_spans.size(); ++i) {
      if (sl.encoded_image_flags[i] == 1u && static_cast<size_t>(sl.encoded_spans[i].end) <= cursor_end) {
        sl.encoded_spans[i].embeds.clear();
        sl.encoded_spans[i].embeds.shrink_to_fit();
        sl.encoded_image_flags[i] = 2u;
      }
    }
  }

  void FinalizeCompletedSlot(Slot& sl) {
    sl.staged_images.clear();
    sl.encoded_spans.clear();
    sl.encoded_image_flags.clear();
    if (paged_) {
      ClosePagedSequence(sl, /*capture=*/true);
      sl.resident_valid = false;
      sl.images.clear();
      return;
    }
    // Routed thinking turns may cross </think> and switch expert widths mid-generation, so never save generated tails.
    if (!cache_ || cache_->Budget() == 0 || sl.req.cache_control == "bypass" ||
        sl.req.phases.think_moe_top_k > 0) {
      sl.resident_valid = false;
      sl.resident_history.clear();
      sl.resident_cache_key.clear();
      sl.resident_images.clear();
      sl.images.clear();
      return;
    }
    const int pos = sl.dev_state.pos;
    if (pos <= 0 || sl.dev_state.pending_decoder_begin != 0 || sl.history.size() != static_cast<size_t>(pos) ||
        sl.cache_key.size() != static_cast<size_t>(pos)) {
      sl.resident_valid = false;
      sl.resident_history.clear();
      sl.resident_cache_key.clear();
      sl.resident_images.clear();
      sl.images.clear();
      return;
    }
    const int W = std::max(1, cfg_.geom.sliding_window);
    const bool dec_ok = sl.dev_state.decoder_window_valid && (sl.decoder_contiguous_rows >= std::min(pos, W));
    const bool mtp_ok = dec_ok && (dspark_enabled_ && sl.req.spec > 0) &&
                        (sl.mtp_contiguous_rows >= std::min(pos, W)) && (sl.dev_state.mtp_pos == pos);
    sl.resident_valid = true;
    sl.resident_history = sl.history;
    sl.resident_cache_key = sl.cache_key;
    sl.resident_images =
        cfg_.has_vision ? crucible::deepseekv41::ExtractDsv41CachedImageMeta(sl.images, cfg_.vision, sl.history.size())
                        : std::vector<crucible::deepseekv41::Dsv41CachedImageMeta>{};
    sl.resident_policy = sl.policy;
    sl.resident_exact = sl.exact_mode;
    sl.resident_decoder_valid = dec_ok;
    sl.resident_mtp_valid = mtp_ok;
    if (sl.history.size() > sl.req.ids.size()) {
      crucible::deepseekv41::Dsv41GpuStateView view(sl.dev_state, stream_->handle);
      Dsv41CaptureTail(*cache_, view, sl.history, sl.policy, dec_ok, mtp_ok, sl.exact_mode,
                       /*trusted=*/sl.cached_tokens > 0, sl.req.ids.size(), sl.capture_s, sl.cache_key, sl.images,
                       cfg_.has_vision ? &cfg_.vision : nullptr);
    }
    sl.images.clear();
  }
  void CheckNotPoisoned() const {
    if (poisoned_) {
      throw Failure(CRUCIBLE_E_POISONED, "deepseekv41 gpu session: session is poisoned after prior device error");
    }
  }

  Slot& FindSlot(uint64_t id) {
    for (Slot& sl : slots_) {
      if (sl.active && sl.request_id == id) return sl;
    }
    throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "deepseekv41 gpu session: unknown request_id");
  }

  Events EmitNextToken(Slot& sl, std::span<const int> decode_tokens = {}, bool* survived_out = nullptr) {
    Events out;
    if (survived_out) *survived_out = false;
    if (sl.req.max_tokens <= 0) {
      if (paged_ && !decode_tokens.empty()) CommitAndFinishPagedDecode(sl, decode_tokens, /*capture=*/true);
      else FinalizeCompletedSlot(sl);
      out.push_back(MakeDoneEvent(sl, /*stopped=*/false));
      sl.active = false;
      sl.grammar.reset();
      return out;
    }
    std::vector<crucible::TokenLogprob> logprobs;
    TapLogits(sl.request_id, sl.pending_logits);
    const int tok = sl.sampler.Draw(sl.req, sl.pending_logits, sl.emitted, sl.grammar.get(), &logprobs);
    if (sl.grammar && sl.grammar->DeadEnd()) {
      ClosePagedSequence(sl, /*capture=*/false);
      Event err;
      err.kind = CRUCIBLE_EVENT_ERROR;
      err.request_id = sl.request_id;
      err.slot_generation = sl.generation;
      err.message = crucible::kConstraintDeadEndMessage;
      out.push_back(std::move(err));
      ClearSlotAfterDeactivate(sl);
      return out;
    }
    Event tok_ev = CommitTarget(sl, tok);
    tok_ev.logprobs = std::move(logprobs);
    out.push_back(std::move(tok_ev));

    const bool is_stop =
        (sl.req.default_stop && IsDsv41Eos(cfg_, tok)) ||
        (std::find(sl.req.stop_ids.begin(), sl.req.stop_ids.end(), tok) != sl.req.stop_ids.end()) ||
        (sl.grammar && sl.grammar->Terminated());
    const bool hit_limit = (static_cast<int>(sl.emitted) >= sl.req.max_tokens) ||
                           (static_cast<int>(sl.req.ids.size() + sl.emitted) - 1 >= sl.capacity) || sl.pool_limited;
    if (is_stop || hit_limit) {
      if (paged_ && !decode_tokens.empty()) CommitAndFinishPagedDecode(sl, decode_tokens, /*capture=*/true);
      else FinalizeCompletedSlot(sl);
      out.push_back(MakeDoneEvent(sl, is_stop));
      sl.active = false;
      sl.grammar.reset();
    } else if (survived_out) {
      *survived_out = true;
    }
    return out;
  }

  Event MakeDoneEvent(const Slot& sl, bool stopped) const {
    Event ev;
    ev.kind = CRUCIBLE_EVENT_DONE;
    ev.request_id = sl.request_id;
    ev.slot_generation = sl.generation;
    ev.stopped = stopped;
    ev.prompt_tokens = sl.req.ids.size();
    ev.completion_tokens = sl.emitted;
    ev.cached_tokens = sl.cached_tokens;
    ev.slot_context = sl.capacity;
    ev.prefill_seconds = sl.prefill_s;
    ev.decode_seconds = sl.decode_s;
    ev.cache_bytes = kv_mgr_ ? kv_mgr_->CachedBytes() : (cache_ ? cache_->Bytes() : 0u);
    ev.pool_limit = sl.pool_limited && !stopped;
    ev.restore_seconds = sl.restore_s;
    ev.capture_seconds = sl.capture_s;
    ev.has_draft = sl.has_draft;
    ev.draft_proposed = sl.draft_proposed;
    ev.draft_accepted = sl.draft_accepted;
    ev.draft_steps = sl.draft_steps;
    if (sl.grammar) ev.constraint_counts = sl.grammar->counts;
    return ev;
  }

  crucible::deepseekv41::DeepseekV41Config cfg_;
  std::shared_ptr<const crucible::deepseekv41::Dsv41DeviceWeights> weights_;
  std::shared_ptr<crucible::deepseekv41::DeepseekV41GpuModel> model_;
  std::shared_ptr<const crucible::deepseekv41::Dsv41DeviceVisionWeights> vision_weights_;
  std::shared_ptr<crucible::deepseekv41::Dsv41VisionGpuWorkspace> vision_ws_;
  std::shared_ptr<std::mutex> model_mu_;
  // Shared engine-wide HIP stream serialized by model_mu_ so sibling sessions never race on model_->ws_.
  std::shared_ptr<Dsv41HipStream> stream_;
  std::shared_ptr<Dsv41ConstraintBundle> constraints_;
  SessionConfig session_cfg_;
  int prefill_rows_ = crucible::deepseekv41::kDsv41DefaultPrefillRows;
  int prefill_checkpoint_interval_ = 0;
  bool dspark_enabled_ = false;
  bool slot_resume_ = true;
  bool poisoned_ = false;
  std::unique_ptr<Dsv41ConversationCache> cache_;
  SessionInfo info_;
  std::vector<Slot> slots_;
  std::vector<int> engram_token_map_;
  uint64_t engram_map_gen_ = 0;
  uint64_t next_gen_ = 0;
  uint64_t slot_tick_ = 0;
  uint64_t vision_images_encoded_ = 0;
  // Unified paged KV pool (paged sessions only). Destroyed first: the manager uses the storage, which uses the slab.
  bool paged_ = false;
  uint64_t next_pool_seq_id_ = 0;
  std::unique_ptr<crucible::deepseekv41::Dsv41UnifiedKvSlab> slab_;
  std::unique_ptr<Dsv41GpuPagedStorage> storage_;
  std::unique_ptr<Dsv41PagedKvManager> kv_mgr_;
};

class DeepseekV41GpuEngine final : public EngineBackend {
 public:
  explicit DeepseekV41GpuEngine(const LoadConfig& config, bool enable_vision = false)
      : cfg_(LoadValidatedConfig(config.checkpoint)) {
    (void)crucible::deepseekv41::Dsv41KernelTableAnchor();
    (void)crucible::deepseekv41::Dsv41VisionKernelTableAnchor();
    const int req_ctx = config.context > 0 ? config.context : std::min(262144, cfg_.geom.max_position_embeddings);
    if (req_ctx <= 0 || req_ctx > cfg_.geom.max_position_embeddings) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "deepseekv41 gpu engine: context exceeds max_position_embeddings");
    }
    if (enable_vision && (!cfg_.has_vision || !cfg_.vision.IsValid())) {
      throw Failure(CRUCIBLE_E_CONFIG, "deepseekv41 gpu engine: --vision 1 requested but checkpoint has no vision_config");
    }
    if (config.dsv41_expert_cache_mib > 1048576 ||
        (config.dsv41_expert_cache_mib != 0 && config.dsv41_expert_cache_mib < 512)) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT,
                    "deepseekv41 gpu engine: --dsv41-expert-cache must be 0 or >= 512 MiB");
    }
    if (config.dsv41_expert_cache_mib == 0 &&
        (!config.dsv41_expert_store.empty() || config.dsv41_expert_trace)) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT,
                    "deepseekv41 gpu engine: --dsv41-expert-store/--dsv41-expert-trace need --dsv41-expert-cache > 0");
    }
    const int prefill_rows = config.prefill_rows > 0
                                 ? config.prefill_rows
                                 : std::min(crucible::deepseekv41::kDsv41DefaultPrefillRows, req_ctx);
    info_.vocab = cfg_.geom.vocab_size;
    info_.context = req_ctx;
    info_.prefill_rows = prefill_rows;
    info_.eos = cfg_.PrimaryEos();
    info_.layers = cfg_.geom.num_hidden_layers;
    info_.hidden = cfg_.geom.hidden_size;
    info_.fake = false;
    enable_dspark_ = (config.mtp_window != 0 && cfg_.geom.num_nextn_predict_layers > 0);
    expert_cache_bytes_ = config.dsv41_expert_cache_mib * 1024ull * 1024ull;

    checkpoint_ = config.checkpoint;
    const std::filesystem::path root(config.checkpoint);
    const bool has_index = std::filesystem::exists(root / "model.safetensors.index.json");
    if (config.dsv41_expert_cache_mib > 0 && !has_index)
      throw Failure(CRUCIBLE_E_CONFIG, "deepseekv41 gpu engine: --dsv41-expert-cache requires model.safetensors.index.json");
    if (!has_index && (!config.draft_overlay.empty() || !config.draft_overlay_sha256.empty())) {
      try { (void)crucible::deepseekv41::Dsv41DraftOverlay(cfg_, config.mtp_window != 0, config.draft_overlay, config.draft_overlay_sha256); }
      catch (const std::invalid_argument& e) { throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, e.what()); }
      catch (const std::exception& e) { throw Failure(CRUCIBLE_E_CONFIG, e.what()); }
    }
    if (has_index) {
      try {
        crucible::deepseekv41::Dsv41ExpertStreamSettings expert_stream;
        if (config.dsv41_expert_cache_mib > 0) {
          expert_stream.enabled = true;
          expert_stream.cache_bytes = static_cast<size_t>(config.dsv41_expert_cache_mib) * 1024ull * 1024ull;
          expert_stream.store_dir = config.dsv41_expert_store.empty() ? crucible::deepseekv41::Dsv41DefaultExpertStoreDir(config.checkpoint) : config.dsv41_expert_store;
          expert_stream.trace = config.dsv41_expert_trace;
          expert_stream.expected_fingerprint = config.dsv41_expert_fingerprint;
        }
        auto loaded = std::make_shared<crucible::deepseekv41::Dsv41DeviceWeights>(
            crucible::deepseekv41::LoadDeepseekV41GpuWeights(config.checkpoint, enable_dspark_,
                crucible::deepseekv41::Dsv41StreamConfig{}, std::move(expert_stream),
                config.draft_overlay, config.draft_overlay_sha256));
        crucible::deepseekv41::Dsv41GpuModelPtr raw(crucible::deepseekv41::CreateDsv41GpuModelTu(
            loaded.get(), prefill_rows, req_ctx, /*simulate_act_quant=*/true));
        gpu_model_ = std::shared_ptr<crucible::deepseekv41::DeepseekV41GpuModel>(
            raw.release(), crucible::deepseekv41::Dsv41GpuModelDeleter{});
        gpu_weights_ = std::move(loaded);
        if (enable_vision) {
          vision_weights_ = std::make_shared<crucible::deepseekv41::Dsv41DeviceVisionWeights>(
              crucible::deepseekv41::LoadDeepseekV41GpuVisionWeights(config.checkpoint, cfg_));
          vision_ws_ = std::make_shared<crucible::deepseekv41::Dsv41VisionGpuWorkspace>();
          vision_ws_->Init(cfg_);
        }
        shared_stream_ = std::make_shared<Dsv41HipStream>();
      } catch (const crucible::FatalError&) { throw; } catch (const std::bad_alloc&) { throw; }
      catch (const Failure&) { throw; }
      catch (const std::invalid_argument& e) { throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, e.what()); }
      catch (const std::exception& e) { throw Failure(CRUCIBLE_E_CONFIG, e.what()); }
    }
    constraints_ = MakeDsv41ConstraintBundle(config.checkpoint, cfg_);
  }

  EngineInfo Info() const override { return info_; }

  void CopyLogits(int first_row, int rows, float* dst) override {
    if (first_row < 0 || rows < 0 || !dst || rows > 0) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "deepseekv41 gpu engine: no cached logit rows available");
    }
  }

  int LogitRows() const override { return 0; }

  std::unique_ptr<SessionBackend> CreateSession(const SessionConfig& config) override {
    if (gpu_weights_ && gpu_model_ && shared_stream_) {
      const std::string spill_identity = config.state_dir.empty()
          ? std::string{}
          : Dsv41SpillIdentity(checkpoint_, cfg_.geom.num_hidden_layers, enable_dspark_, gpu_weights_->draft_overlay_sha256);
      return std::make_unique<DeepseekV41GpuSession>(cfg_, gpu_weights_, gpu_model_, vision_weights_, vision_ws_,
                                                     model_mu_, shared_stream_, info_.context, info_.prefill_rows,
                                                     enable_dspark_, config, constraints_, spill_identity,
                                                     expert_cache_bytes_);
    }
    return std::make_unique<DeepseekV41HostSession>(cfg_, nullptr, nullptr, info_.context, config, info_.prefill_rows,
                                                    constraints_);
  }

 private:
  crucible::deepseekv41::DeepseekV41Config cfg_;
  std::shared_ptr<const crucible::deepseekv41::Dsv41DeviceWeights> gpu_weights_;
  std::shared_ptr<crucible::deepseekv41::DeepseekV41GpuModel> gpu_model_;
  std::shared_ptr<const crucible::deepseekv41::Dsv41DeviceVisionWeights> vision_weights_;
  std::shared_ptr<crucible::deepseekv41::Dsv41VisionGpuWorkspace> vision_ws_;
  std::shared_ptr<std::mutex> model_mu_ = std::make_shared<std::mutex>();
  std::shared_ptr<Dsv41HipStream> shared_stream_;
  std::shared_ptr<Dsv41ConstraintBundle> constraints_;
  bool enable_dspark_ = false;
  uint64_t expert_cache_bytes_ = 0;
  EngineInfo info_;
  std::string checkpoint_;
};

}  // namespace

}  // namespace crucible::ffi::deepseekv41

namespace crucible::ffi {

std::unique_ptr<EngineBackend> LoadEngineBackend(const LoadConfig& config) {
  if (!crucible::SetRuntimeMemoryDefaults())
    throw Failure(CRUCIBLE_E_CONFIG, "cannot set the HIP host allocation policy");
  (void)crucible::deepseekv41::Dsv41KernelTableAnchor();
  (void)crucible::deepseekv41::Dsv41VisionKernelTableAnchor();
  return std::make_unique<deepseekv41::DeepseekV41GpuEngine>(config);
}

std::unique_ptr<ServeBackend> StartServeBackend(const ServeConfig& config, LineSink sink) {
  if (!crucible::SetRuntimeMemoryDefaults())
    throw Failure(CRUCIBLE_E_CONFIG, "cannot set the HIP host allocation policy");
  (void)crucible::deepseekv41::Dsv41KernelTableAnchor();
  (void)crucible::deepseekv41::Dsv41VisionKernelTableAnchor();
  auto gpu_factory = [](const LoadConfig& lc, bool enable_vision) -> std::unique_ptr<EngineBackend> {
    return std::make_unique<deepseekv41::DeepseekV41GpuEngine>(lc, enable_vision);
  };
  auto gpu_slot_bytes = [](const crucible::deepseekv41::DeepseekV41Config& cfg, int ctx, bool include_mtp) -> uint64_t {
    return crucible::deepseekv41::Dsv41DeviceState::DeviceBytes(cfg, ctx, include_mtp);
  };
  return std::make_unique<deepseekv41::DeepseekV41HostServe>(config, std::move(sink), std::move(gpu_factory),
                                                             std::move(gpu_slot_bytes));
}

}  // namespace crucible::ffi
