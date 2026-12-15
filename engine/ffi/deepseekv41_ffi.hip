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
#include <filesystem>
#include <limits>
#include <memory>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "../gfx1151/common.h"
#include "../gfx1151/runtime_memory_policy.h"
#include "../layers/numerics.h"
#include "../model/deepseekv41/dspark.h"
#include "../model/deepseekv41/gpu_state.h"
#include "../model/deepseekv41/gpu_weights.h"
#include "deepseekv41_backend.h"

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
                                     Dsv41VerifyRollback* rb, bool compute_logits, HeadScreenHint hint);
void RunDsv41RestoreVerifyStepTu(const DeepseekV41GpuModel& model, Dsv41DeviceState& st, const Dsv41VerifyRollback& rb,
                                 int keep_steps, hipStream_t stream);
void RunDsv41UpdateDsparkKvTu(DeepseekV41GpuModel& model, Dsv41DeviceState& st, int n_rows, bool exact_mode,
                              hipStream_t stream);
DsparkProposal RunDsv41ProposeDsparkTu(DeepseekV41GpuModel& model, int seed_token, const Dsv41DeviceState& st,
                                       int max_drafts, float conf_threshold, bool exact_mode, hipStream_t stream,
                                       HeadScreenHint hint);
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
    int capacity = 0;
    OpenRequest req;
    size_t prefill_cursor = 0;
    int last_token = -1;
    uint64_t emitted = 0;
    double prefill_s = 0.0;
    double decode_s = 0.0;
    bool has_draft = false;
    int64_t draft_proposed = 0;
    int64_t draft_accepted = 0;
    int64_t draft_steps = 0;
    crucible::deepseekv41::Dsv41DeviceState dev_state;
    crucible::deepseekv41::Dsv41VerifyRollback rollback;
    std::vector<float> pending_logits;
    crucible::sampling::PenaltyHistory penalty;
  };

  DeepseekV41GpuSession(const crucible::deepseekv41::DeepseekV41Config& cfg,
                        std::shared_ptr<const crucible::deepseekv41::Dsv41DeviceWeights> weights,
                        std::shared_ptr<crucible::deepseekv41::DeepseekV41GpuModel> model,
                        std::shared_ptr<std::mutex> model_mu, std::shared_ptr<Dsv41HipStream> stream, int default_ctx,
                        int prefill_rows, bool enable_dspark, const SessionConfig& sc)
      : cfg_(cfg),
        weights_(std::move(weights)),
        model_(std::move(model)),
        model_mu_(std::move(model_mu)),
        stream_(std::move(stream)),
        prefill_rows_(std::max(1, prefill_rows)),
        dspark_enabled_(enable_dspark && weights_ && weights_->dspark.loaded) {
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
    for (int i = 0; i < sc.slots; ++i) {
      const int cap = sc.slot_contexts.empty() ? default_ctx : sc.slot_contexts[static_cast<size_t>(i)];
      if (cap <= 0 || cap > default_ctx || cap > cfg_.geom.max_position_embeddings) {
        throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "deepseekv41 gpu session: slot capacity out of range");
      }
      slots_[static_cast<size_t>(i)].capacity = cap;
      slots_[static_cast<size_t>(i)].dev_state.Init(cfg_, cap, dspark_enabled_, weights_->engram_token_map);
      if (dspark_enabled_) slots_[static_cast<size_t>(i)].rollback.Init(cfg_, max_verify);
    }
  }

  ~DeepseekV41GpuSession() override {
    if (stream_ && stream_->handle != nullptr) {
      std::lock_guard<std::mutex> model_lk(*model_mu_);
      HIP_OK_CLEANUP(hipStreamSynchronize(stream_->handle));
    }
  }

  SessionInfo Info() const override { return info_; }
  bool Poisoned() const override { return poisoned_; }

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
    for (Slot& sl : slots_) {
      sl.dev_state.engram_hash.Init(cfg_, engram_token_map_);
    }
  }

  Events Open(uint64_t id, const OpenRequest& request) override {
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
    const crucible::sampling::Options opt = SamplingOptionsFromRequest(request);
    if (const std::string err = opt.Error(cfg_.geom.vocab_size); !err.empty()) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "deepseekv41 open: " + err);
    }
    if (request.penalty_prompt > static_cast<int64_t>(request.ids.size())) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "deepseekv41 open: penalty_prompt exceeds prompt length");
    }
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
    Slot* chosen = nullptr;
    for (Slot& sl : slots_) {
      const uint64_t cap = static_cast<uint64_t>(sl.capacity);
      if (!sl.active && (request.slot_context == 0 || sl.capacity == request.slot_context) && cap >= need_ctx) {
        if (!chosen || sl.capacity < chosen->capacity) chosen = &sl;
      }
    }
    if (!chosen) {
      throw Failure(CRUCIBLE_E_REFUSED, "deepseekv41 open: no free slot with sufficient capacity");
    }
    auto pen = crucible::sampling::RequestPenalties(request.ids, opt, cfg_.geom.vocab_size);
    try {
      std::lock_guard<std::mutex> model_lk(*model_mu_);
      chosen->dev_state.Reset(stream_->handle);
    } catch (...) {
      poisoned_ = true;
      throw;
    }
    chosen->active = true;
    chosen->request_id = id;
    chosen->generation = ++next_gen_;
    chosen->req = request;
    chosen->prefill_cursor = 0;
    chosen->last_token = -1;
    chosen->emitted = 0;
    chosen->prefill_s = 0.0;
    chosen->decode_s = 0.0;
    chosen->has_draft = false;
    chosen->draft_proposed = 0;
    chosen->draft_accepted = 0;
    chosen->draft_steps = 0;
    chosen->pending_logits.clear();
    chosen->penalty = std::move(pen);

    Event ev;
    ev.kind = CRUCIBLE_EVENT_OPENED;
    ev.request_id = id;
    ev.slot_generation = chosen->generation;
    ev.slot_context = chosen->capacity;
    ev.cached_tokens = 0;
    return {ev};
  }

  static crucible::HeadScreenHint ScreenHint(const Slot& sl, bool exact) {
    const auto opt = SamplingOptionsFromRequest(sl.req);
    return crucible::deepseekv41::Dsv41ScreenHint(exact, opt.temperature, opt.top_k, opt.top_p, opt.Penalized());
  }

  Events PrefillChunk(uint64_t id, size_t& cursor) override {
    std::lock_guard<std::mutex> model_lk(*model_mu_);
    CheckNotPoisoned();
    Slot& sl = FindSlot(id);
    if (sl.prefill_cursor == sl.req.ids.size()) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "deepseekv41 prefill: request already prefilled");
    }
    const double t0 = SteadyNowSeconds();
    const bool exact_mode = crucible::NumericsExact();
    const size_t total = sl.req.ids.size();
    const size_t chunk = Dsv41ChunkLimit(static_cast<size_t>(prefill_rows_), exact_mode);
    const size_t off = sl.prefill_cursor;
    try {
      const bool use_dspark = dspark_enabled_ && sl.req.spec > 0;
      const size_t dspark_win = static_cast<size_t>(std::max(1, cfg_.geom.sliding_window));
      const size_t n = std::min(chunk, total - off);
      const bool is_last_chunk = (off + n >= total);
      // DSpark MTP only retains the trailing sliding_window (128) tokens; earlier chunks just advance mtp_pos.
      const bool need_dspark_kv = use_dspark && (off + n + dspark_win > total);
      std::vector<int> slice(sl.req.ids.begin() + static_cast<ptrdiff_t>(off),
                             sl.req.ids.begin() + static_cast<ptrdiff_t>(off + n));
      std::vector<float> chunk_logits = crucible::deepseekv41::RunDsv41ForwardTu(
          *model_, slice, sl.dev_state, /*full_logits=*/false, exact_mode, stream_->handle, nullptr,
          /*capture_dspark_taps=*/need_dspark_kv, nullptr, /*compute_logits=*/is_last_chunk, ScreenHint(sl, exact_mode));
      if (is_last_chunk) sl.pending_logits = std::move(chunk_logits);
      if (need_dspark_kv) {
        crucible::deepseekv41::RunDsv41UpdateDsparkKvTu(*model_, sl.dev_state, static_cast<int>(n), exact_mode,
                                                        stream_->handle);
        // Ring writes follow the forward pass. Include them in the completed chunk.
        HIP_OK(hipStreamSynchronize(stream_->handle));
      } else if (use_dspark) {
        sl.dev_state.mtp_pos += static_cast<int>(n);
      }
      sl.prefill_s += SteadyNowSeconds() - t0;
      sl.prefill_cursor += n;
      cursor = sl.prefill_cursor;
      if (!is_last_chunk) return {};
      return EmitNextToken(sl);
    } catch (...) {
      poisoned_ = true;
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
    Events out;
    for (uint64_t id : ids) {
      Events evs = SpecStepLocked(id);
      out.insert(out.end(), std::make_move_iterator(evs.begin()), std::make_move_iterator(evs.end()));
    }
    return out;
  }

  Events SpecStep(uint64_t id) override {
    std::lock_guard<std::mutex> model_lk(*model_mu_);
    CheckNotPoisoned();
    return SpecStepLocked(id);
  }

 private:
  Events StepLocked(const std::vector<uint64_t>& ids) {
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
    const bool exact_mode = crucible::NumericsExact();
    bool mutated = false;
    try {
      for (uint64_t id : ids) {
        Slot& sl = FindSlot(id);
        const double t0 = SteadyNowSeconds();
        mutated = true;
        const bool use_dspark = dspark_enabled_ && sl.req.spec > 0;
        sl.pending_logits = crucible::deepseekv41::RunDsv41ForwardTu(
            *model_, {sl.last_token}, sl.dev_state, /*full_logits=*/false, exact_mode, stream_->handle, nullptr,
            /*capture_dspark_taps=*/use_dspark, nullptr, /*compute_logits=*/true, ScreenHint(sl, exact_mode));
        if (use_dspark) {
          crucible::deepseekv41::RunDsv41UpdateDsparkKvTu(*model_, sl.dev_state, 1, exact_mode, stream_->handle);
        }
        sl.decode_s += (SteadyNowSeconds() - t0);
        Events evs = EmitNextToken(sl);
        out.insert(out.end(), std::make_move_iterator(evs.begin()), std::make_move_iterator(evs.end()));
      }
    } catch (...) {
      if (mutated) poisoned_ = true;
      throw;
    }
    return out;
  }

  Events SpecStepLocked(uint64_t id) {
    Slot& sl = FindSlot(id);
    if (sl.prefill_cursor != sl.req.ids.size()) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "deepseekv41 spec_step: request not prefilled");
    }
    const int rem_tok = sl.req.max_tokens - static_cast<int>(sl.emitted);
    const int kv_used = static_cast<int>(sl.req.ids.size() + sl.emitted) - 1;
    const int rem_ctx = sl.capacity - kv_used;
    const int rem = std::min(rem_tok, rem_ctx);
    if (!dspark_enabled_ || sl.req.spec <= 0 || rem <= 1) {
      return StepLocked({id});
    }

    const double t0 = SteadyNowSeconds();
    const bool exact_mode = crucible::NumericsExact();
    const int blk_cap = std::max(1, cfg_.geom.dspark_block_size);
    const int req_cap = std::min(sl.req.spec, blk_cap);
    const int k_max = std::min(req_cap, rem - 1);

    crucible::deepseekv41::DsparkProposal prop;
    try {
      prop = crucible::deepseekv41::RunDsv41ProposeDsparkTu(*model_, sl.last_token, sl.dev_state, k_max,
                                                            /*conf_threshold=*/0.0f, exact_mode, stream_->handle,
                                                            ScreenHint(sl, exact_mode));
    } catch (...) {
      poisoned_ = true;
      throw;
    }
    const int k_draft = std::min(k_max, prop.confidence_keep_len);
    if (k_draft <= 0) {
      return StepLocked({id});
    }

    std::vector<int> verify_ids;
    verify_ids.reserve(static_cast<size_t>(k_draft + 1));
    verify_ids.push_back(sl.last_token);
    for (int i = 0; i < k_draft; ++i) verify_ids.push_back(prop.draft_tokens[static_cast<size_t>(i)]);

    bool mutated = false;
    try {
      mutated = true;
      const std::vector<float> all_logits = crucible::deepseekv41::RunDsv41ForwardTu(
          *model_, verify_ids, sl.dev_state, /*full_logits=*/true, exact_mode, stream_->handle, nullptr,
          /*capture_dspark_taps=*/true, &sl.rollback, true, ScreenHint(sl, exact_mode));

      const int V = cfg_.geom.vocab_size;
      const crucible::sampling::Options opt = SamplingOptionsFromRequest(sl.req);
      Events out;
      int accepted = 0;
      int keep_steps = 1;
      bool finished = false;
      for (int i = 0; i <= k_draft; ++i) {
        std::vector<float> row_logits(all_logits.begin() + static_cast<ptrdiff_t>(i) * V,
                                      all_logits.begin() + static_cast<ptrdiff_t>(i + 1) * V);
        if (sl.penalty.Active()) sl.penalty.Apply(row_logits, opt);
        const uint64_t pos = static_cast<uint64_t>(sl.req.ids.size() + sl.emitted);
        const int tok = crucible::sampling::FromLogits(row_logits, opt).KeyedSample(opt.seed, pos);
        sl.last_token = tok;
        ++sl.emitted;
        if (sl.penalty.Active() && tok >= 0 && tok < V) sl.penalty.Add(tok);

        Event tev;
        tev.kind = CRUCIBLE_EVENT_TOKEN;
        tev.request_id = sl.request_id;
        tev.slot_generation = sl.generation;
        tev.token = tok;
        out.push_back(tev);

        const bool matched_draft = (i < k_draft && tok == prop.draft_tokens[static_cast<size_t>(i)]);
        if (matched_draft) ++accepted;
        const bool is_stop =
            (sl.req.default_stop && IsDsv41Eos(cfg_, tok)) ||
            (std::find(sl.req.stop_ids.begin(), sl.req.stop_ids.end(), tok) != sl.req.stop_ids.end());
        const bool hit_limit = (static_cast<int>(sl.emitted) >= sl.req.max_tokens) ||
                               (static_cast<int>(sl.req.ids.size() + sl.emitted) - 1 >= sl.capacity);
        if (is_stop || hit_limit) {
          sl.has_draft = true;
          sl.draft_proposed += k_draft;
          sl.draft_accepted += accepted;
          ++sl.draft_steps;
          sl.decode_s += (SteadyNowSeconds() - t0);
          out.push_back(MakeDoneEvent(sl, is_stop));
          sl.active = false;
          finished = true;
          keep_steps = i + 1;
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
      if (!finished) {
        crucible::deepseekv41::RunDsv41UpdateDsparkKvTu(*model_, sl.dev_state, keep_steps, exact_mode, stream_->handle);
        sl.has_draft = true;
        sl.draft_proposed += k_draft;
        sl.draft_accepted += accepted;
        ++sl.draft_steps;
        sl.decode_s += (SteadyNowSeconds() - t0);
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
    for (Slot& sl : slots_) {
      if (sl.active && sl.request_id == id) {
        sl.active = false;
        sl.request_id = 0;
        sl.pending_logits.clear();
        return;
      }
    }
  }

 private:
  void CheckNotPoisoned() const {
    if (poisoned_) {
      throw Failure(CRUCIBLE_E_ENGINE, "deepseekv41 gpu session: session is poisoned after prior device error");
    }
  }

  Slot& FindSlot(uint64_t id) {
    for (Slot& sl : slots_) {
      if (sl.active && sl.request_id == id) return sl;
    }
    throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "deepseekv41 gpu session: unknown request_id");
  }

  Events EmitNextToken(Slot& sl) {
    Events out;
    if (sl.req.max_tokens <= 0) {
      out.push_back(MakeDoneEvent(sl, /*stopped=*/false));
      sl.active = false;
      return out;
    }
    const crucible::sampling::Options opt = SamplingOptionsFromRequest(sl.req);
    if (sl.penalty.Active()) sl.penalty.Apply(sl.pending_logits, opt);
    const uint64_t pos = static_cast<uint64_t>(sl.req.ids.size() + sl.emitted);
    const int tok = crucible::sampling::FromLogits(sl.pending_logits, opt).KeyedSample(opt.seed, pos);
    sl.last_token = tok;
    ++sl.emitted;
    if (sl.penalty.Active() && tok >= 0 && tok < cfg_.geom.vocab_size) sl.penalty.Add(tok);

    Event tev;
    tev.kind = CRUCIBLE_EVENT_TOKEN;
    tev.request_id = sl.request_id;
    tev.slot_generation = sl.generation;
    tev.token = tok;
    out.push_back(tev);

    const bool is_stop =
        (sl.req.default_stop && IsDsv41Eos(cfg_, tok)) ||
        (std::find(sl.req.stop_ids.begin(), sl.req.stop_ids.end(), tok) != sl.req.stop_ids.end());
    const bool hit_limit = (static_cast<int>(sl.emitted) >= sl.req.max_tokens) ||
                           (static_cast<int>(sl.req.ids.size() + sl.emitted) - 1 >= sl.capacity);
    if (is_stop || hit_limit) {
      out.push_back(MakeDoneEvent(sl, is_stop));
      sl.active = false;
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
    ev.cached_tokens = 0;
    ev.slot_context = sl.capacity;
    ev.prefill_seconds = sl.prefill_s;
    ev.decode_seconds = sl.decode_s;
    ev.has_draft = sl.has_draft;
    ev.draft_proposed = sl.draft_proposed;
    ev.draft_accepted = sl.draft_accepted;
    ev.draft_steps = sl.draft_steps;
    return ev;
  }

  crucible::deepseekv41::DeepseekV41Config cfg_;
  std::shared_ptr<const crucible::deepseekv41::Dsv41DeviceWeights> weights_;
  std::shared_ptr<crucible::deepseekv41::DeepseekV41GpuModel> model_;
  std::shared_ptr<std::mutex> model_mu_;
  // Shared engine-wide HIP stream serialized by model_mu_ so sibling sessions never race on model_->ws_.
  std::shared_ptr<Dsv41HipStream> stream_;
  int prefill_rows_ = 256;
  bool dspark_enabled_ = false;
  bool poisoned_ = false;
  SessionInfo info_;
  std::vector<Slot> slots_;
  std::vector<int> engram_token_map_;
  uint64_t next_gen_ = 0;
};

class DeepseekV41GpuEngine final : public EngineBackend {
 public:
  explicit DeepseekV41GpuEngine(const LoadConfig& config) : cfg_(LoadValidatedConfig(config.checkpoint)) {
    (void)crucible::deepseekv41::Dsv41KernelTableAnchor();
    const int req_ctx = config.context > 0 ? config.context : std::min(262144, cfg_.geom.max_position_embeddings);
    if (req_ctx <= 0 || req_ctx > cfg_.geom.max_position_embeddings) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "deepseekv41 gpu engine: context exceeds max_position_embeddings");
    }
    const int prefill_rows = config.prefill_rows > 0 ? config.prefill_rows : 256;
    info_.vocab = cfg_.geom.vocab_size;
    info_.context = req_ctx;
    info_.prefill_rows = prefill_rows;
    info_.eos = cfg_.PrimaryEos();
    info_.layers = cfg_.geom.num_hidden_layers;
    info_.hidden = cfg_.geom.hidden_size;
    info_.fake = false;
    enable_dspark_ = (config.mtp_window != 0 && cfg_.geom.num_nextn_predict_layers > 0);

    const std::filesystem::path root(config.checkpoint);
    if (std::filesystem::exists(root / "model.safetensors.index.json")) {
      auto loaded = std::make_shared<crucible::deepseekv41::Dsv41DeviceWeights>(
          crucible::deepseekv41::LoadDeepseekV41GpuWeights(config.checkpoint, enable_dspark_));
      crucible::deepseekv41::Dsv41GpuModelPtr raw(crucible::deepseekv41::CreateDsv41GpuModelTu(
          loaded.get(), prefill_rows, req_ctx, /*simulate_act_quant=*/true));
      gpu_model_ = std::shared_ptr<crucible::deepseekv41::DeepseekV41GpuModel>(
          raw.release(), crucible::deepseekv41::Dsv41GpuModelDeleter{});
      gpu_weights_ = std::move(loaded);
      shared_stream_ = std::make_shared<Dsv41HipStream>();
    }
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
      return std::make_unique<DeepseekV41GpuSession>(cfg_, gpu_weights_, gpu_model_, model_mu_, shared_stream_,
                                                     info_.context, info_.prefill_rows, enable_dspark_, config);
    }
    return std::make_unique<DeepseekV41HostSession>(cfg_, nullptr, nullptr, info_.context, config, info_.prefill_rows);
  }

 private:
  crucible::deepseekv41::DeepseekV41Config cfg_;
  std::shared_ptr<const crucible::deepseekv41::Dsv41DeviceWeights> gpu_weights_;
  std::shared_ptr<crucible::deepseekv41::DeepseekV41GpuModel> gpu_model_;
  std::shared_ptr<std::mutex> model_mu_ = std::make_shared<std::mutex>();
  std::shared_ptr<Dsv41HipStream> shared_stream_;
  bool enable_dspark_ = false;
  EngineInfo info_;
};

}  // namespace

}  // namespace crucible::ffi::deepseekv41

namespace crucible::ffi {

std::unique_ptr<EngineBackend> LoadEngineBackend(const LoadConfig& config) {
  crucible::SetRuntimeMemoryDefaults();
  (void)crucible::deepseekv41::Dsv41KernelTableAnchor();
  return std::make_unique<deepseekv41::DeepseekV41GpuEngine>(config);
}

std::unique_ptr<ServeBackend> StartServeBackend(const ServeConfig& config, LineSink sink) {
  crucible::SetRuntimeMemoryDefaults();
  (void)crucible::deepseekv41::Dsv41KernelTableAnchor();
  auto gpu_factory = [](const LoadConfig& lc) -> std::unique_ptr<EngineBackend> {
    return std::make_unique<deepseekv41::DeepseekV41GpuEngine>(lc);
  };
  auto gpu_slot_bytes = [](const crucible::deepseekv41::DeepseekV41Config& cfg, int ctx, bool include_mtp) -> uint64_t {
    return crucible::deepseekv41::Dsv41DeviceState::DeviceBytes(cfg, ctx, include_mtp);
  };
  return std::make_unique<deepseekv41::DeepseekV41HostServe>(config, std::move(sink), std::move(gpu_factory),
                                                             std::move(gpu_slot_bytes));
}

}  // namespace crucible::ffi
