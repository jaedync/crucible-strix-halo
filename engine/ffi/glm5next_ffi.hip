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

#include "../model/glm5next/gpu_state.h"
#include "../model/glm5next/gpu_weights.h"
#include "../model/glm5next/prefix_snapshot.h"
#include "../runtime/batch_admission.h"
#include "../serve/batch_conversation_cache.h"
#include "glm5next_backend.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <filesystem>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace crucible::glm5next {

struct Glm5NextMtpDraftResult {
  int draft_token = 0;
  std::vector<float> logits;
};

std::vector<float> RunGlm5NextForwardTu(const Glm5NextDeviceWeights& dw, const std::vector<int>& tokens,
                                        const std::vector<float>* image_embeds, const std::vector<int>* image_slot_map,
                                        Glm5NextDeviceState& st, Glm5NextDeviceWorkspace& ws, bool last_row_only,
                                        bool warm_mtp, hipStream_t stream,
                                        const Glm5NextKdaRollbackBuffer* verify_snap = nullptr);

std::vector<float> RunGlm5NextBatchedDecodeTu(const Glm5NextDeviceWeights& dw,
                                              const std::vector<Glm5NextDeviceState*>& states,
                                              const std::vector<int>& tokens, Glm5NextDeviceWorkspace& ws,
                                              bool warm_mtp, hipStream_t stream);

std::vector<float> RunGlm5NextBatchedVerifyTu(
    const Glm5NextDeviceWeights& dw, const std::vector<Glm5NextDeviceState*>& states,
    const std::vector<std::vector<int>>& tokens_per_slot,
    const std::vector<const Glm5NextKdaRollbackBuffer*>& verify_snaps, Glm5NextDeviceWorkspace& ws,
    hipStream_t stream);

std::vector<float> RunGlm5NextVisionTu(const Glm5NextDeviceWeights& dw, const float* h_pixels_cthw, int grid_h,
                                       int grid_w, Glm5NextDeviceWorkspace& ws, hipStream_t stream);

Glm5NextMtpDraftResult RunGlm5NextMtpDraftTu(const Glm5NextDeviceWeights& dw, Glm5NextDeviceState& st,
                                            int anchor_token, Glm5NextDeviceWorkspace& ws, hipStream_t stream);

std::vector<int> RunGlm5NextMtpDraftChainTu(const Glm5NextDeviceWeights& dw, Glm5NextDeviceState& st,
                                            int anchor_token, int max_drafts, Glm5NextDeviceWorkspace& ws,
                                            hipStream_t stream);

std::vector<std::vector<int>> RunGlm5NextMtpDraftBatchChainTu(
    const Glm5NextDeviceWeights& dw, const std::vector<Glm5NextDeviceState*>& states,
    const std::vector<int>& anchor_tokens, int max_drafts, Glm5NextDeviceWorkspace& ws, hipStream_t stream);

void RunGlm5NextWarmAcceptedMtpTu(const Glm5NextDeviceWeights& dw, Glm5NextDeviceState& st, int accepted_tok,
                                  int mtp_pos, Glm5NextDeviceWorkspace& ws, hipStream_t stream);

void RunGlm5NextWarmAcceptedMtpBatchTu(const Glm5NextDeviceWeights& dw, Glm5NextDeviceState& st,
                                       const int* accepted_toks, int count, int mtp_pos0,
                                       Glm5NextDeviceWorkspace& ws, hipStream_t stream, int anchor_tok,
                                       int trunk_row_offset = 0);

void RunGlm5NextWarmMtpFromLastHiddenTu(const Glm5NextDeviceWeights& dw, Glm5NextDeviceState& st, int next_tok,
                                       int mtp_pos, Glm5NextDeviceWorkspace& ws, hipStream_t stream);

const void* Glm5NextKernelTableAnchor() noexcept;

}  // namespace crucible::glm5next

namespace crucible::ffi {
namespace {

struct Glm5NextCacheEntry {
  std::vector<int> hist;
  ConversationResume resume;
  crucible::glm5next::PrefixSnapshot state;
};

struct Glm5NextGpuRequest {
  ConversationPolicy cache_policy;
  uint64_t id = 0;
  uint64_t slot_generation = 0;
  OpenRequest req;
  crucible::sampling::Options sampling_opts;
  crucible::sampling::PenaltyHistory penalties;
  crucible::glm5next::Glm5NextDeviceState state;
  std::vector<glm5next::Glm5NextImageInput> images;
  int generated = 0;
  int last_token = 0;
  bool prefilled = false;
  double prefill_seconds = 0.0;
  double decode_seconds = 0.0;
  bool has_draft = false;
  int64_t draft_proposed = 0;
  int64_t draft_accepted = 0;
  int64_t draft_steps = 0;

  int cached_tokens = 0;
  size_t cache_bytes = 0;
  double capture_seconds = 0, restore_seconds = 0;

  void SetDoneMetrics(Event& event) const {
    event.prefill_seconds = prefill_seconds;
    event.decode_seconds = decode_seconds;
    event.cached_tokens = cached_tokens;
    event.cache_bytes = cache_bytes;
    event.capture_seconds = capture_seconds;
    event.restore_seconds = restore_seconds;
  }

  Glm5NextGpuRequest(uint64_t req_id, uint64_t gen, OpenRequest r, const crucible::glm5next::Glm5NextConfig& cfg,
                     int ctx)
      : id(req_id),
        slot_generation(gen),
        req(std::move(r)),
        sampling_opts(glm5next::SamplingOptionsFromRequest(req)),
        penalties(crucible::sampling::RequestPenalties(req.ids, sampling_opts, cfg.geom.vocab_size)),
        state(cfg, ctx) {}
};

class Glm5NextGpuSession final : public glm5next::Glm5NextSessionBase {
 public:
  Glm5NextGpuSession(const crucible::glm5next::Glm5NextDeviceWeights& dw, int slots, int context, int prefill_rows,
                     bool mtp_enabled, std::vector<float>* last_logits, const SessionConfig& settings)
      : dw_(dw),
        ws_(dw.cfg, std::max({16, prefill_rows, std::min(slots, 8) * 4}), context, dw.max_kda_rank,
            std::max(4, std::min(slots, 8) * 4)),
        info_{slots, context, prefill_rows},
        mtp_enabled_(mtp_enabled && !dw.mtp_layers.empty()),
        last_logits_(last_logits),
        cache_(size_t(settings.cache_mib) << 20, {}, slots, uint64_t(settings.host_reserve_mib) << 20,
               settings.cache_probation, 60.0 * settings.cache_idle_minutes) {
    if (mtp_enabled_) {
      rollback_ = std::make_unique<crucible::glm5next::Glm5NextKdaRollbackBuffer>(dw_.cfg);
    }
  }

  SessionInfo Info() const override { return info_; }
  bool Poisoned() const override { return poisoned_; }

  void AttachImages(uint64_t id, std::vector<glm5next::Glm5NextImageInput> images) override {
    auto it = requests_.find(id);
    if (it == requests_.end()) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "glm5next GPU session: unknown request id for AttachImages");
    }
    if (it->second.prefilled) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "glm5next GPU session: cannot attach images after prefill");
    }
    it->second.images = std::move(images);
  }

  Events Open(uint64_t id, const OpenRequest& request) override {
    if (poisoned_) throw Failure(CRUCIBLE_E_POISONED, "glm5next GPU session: session is poisoned");
    if (int(requests_.size()) >= info_.slots) {
      throw Failure(CRUCIBLE_E_REFUSED, "glm5next GPU session: all slots are busy");
    }
    const int slot_ctx = glm5next::ResolveSlotContext(request, info_.context);
    glm5next::ValidateOpenRequest(request, dw_.cfg.geom.vocab_size, slot_ctx);
    if (requests_.contains(id)) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "glm5next GPU session: duplicate request id");
    }
    const uint64_t gen = next_generation_++;
    auto& r = requests_.try_emplace(id, id, gen, request, dw_.cfg, slot_ctx).first->second;
    r.cache_policy.prefill_rows = info_.pass_rows;
    r.cache_policy.tenant = request.tenant;
    if (cache_.Budget() && request.cache_control == "auto") {
      // Always leave a suffix to produce logits and sample using this request's own options.
      if (auto hit = cache_.Find(request.ids, r.cache_policy, 0, request.ids.size() - 1, info_.pass_rows)) {
        const double start = glm5next::SteadyNowSeconds();
        try {
          hit->snapshot->state.Restore(r.state);
        } catch (...) {
          requests_.erase(id);
          poisoned_ = true;
          throw;
        }
        r.cached_tokens = r.state.pos;
        r.restore_seconds = glm5next::SteadyNowSeconds() - start;
      }
    }
    Event ev;
    ev.kind = CRUCIBLE_EVENT_OPENED;
    ev.request_id = id;
    ev.slot_generation = gen;
    ev.slot_context = slot_ctx;
    ev.cached_tokens = r.cached_tokens;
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

    const double t0 = glm5next::SteadyNowSeconds();
    const int vocab = dw_.cfg.geom.vocab_size;
    const int chunk = std::max(1, info_.pass_rows);
    std::vector<float> image_embeds;
    std::vector<int> full_image_slots;
    if (!r.images.empty()) {
      if (!dw_.vision.loaded) {
        return FailRequestRecoverable(r, "glm5next GPU session: checkpoint has no loaded vision tower");
      }
      const auto& v = dw_.cfg.vision;
      const int unit = v.patch_size * v.spatial_merge_size;
      full_image_slots.assign(r.req.ids.size(), -1);
      int next_slot = 0;
      for (const auto& img : r.images) {
        std::vector<uint8_t> rgb;
        try {
          rgb = glm5next::ReadGlm5NextImageRgb(img);
        } catch (const std::exception& e) {
          return FailRequestRecoverable(r, e.what());
        }
        const std::vector<float> cthw =
            glm5next::NormalizeGlm5NextRgbToCthw(rgb, img.height, img.width, v.temporal_patch_size);
        const int grid_h = img.height / v.patch_size;
        const int grid_w = img.width / v.patch_size;
        const std::vector<float> emb =
            crucible::glm5next::RunGlm5NextVisionTu(dw_, cthw.data(), grid_h, grid_w, ws_, nullptr);
        image_embeds.insert(image_embeds.end(), emb.begin(), emb.end());
        const int n_tok = (img.height / unit) * (img.width / unit);
        for (int k = 0; k < n_tok; ++k) {
          full_image_slots[static_cast<size_t>(img.offset + k)] = next_slot++;
        }
      }
    }

    std::vector<float> logits;
    bool mutated = false;
    try {
      // Capture only at a natural boundary of the cold chunk schedule. In particular an
      // exact repeat still executes its final chunk with the same shape as the cold path.
      std::vector<CacheFrontier> frontiers;
      if (cache_.Budget() && r.req.cache_control != "bypass" && r.images.empty() && r.req.ids.size() > 1) {
        const size_t limit = r.req.ids.size() - 1;
        const size_t boundary = r.req.cache_prefix_tokens ? std::min(size_t(r.req.cache_prefix_tokens), limit) : limit;
        frontiers = BatchCacheFrontiers(r.req.ids.size(), boundary, chunk, size_t(r.req.shared_prefix_tokens));
      }
      for (size_t off = size_t(r.cached_tokens); off < r.req.ids.size(); off += size_t(chunk)) {
        const size_t n = std::min(size_t(chunk), r.req.ids.size() - off);
        std::vector<int> slice(r.req.ids.begin() + std::ptrdiff_t(off), r.req.ids.begin() + std::ptrdiff_t(off + n));
        std::vector<int> slot_slice;
        const std::vector<int>* slot_ptr = nullptr;
        if (!full_image_slots.empty()) {
          slot_slice.assign(full_image_slots.begin() + std::ptrdiff_t(off),
                            full_image_slots.begin() + std::ptrdiff_t(off + n));
          slot_ptr = &slot_slice;
        }
        mutated = true;
        logits = crucible::glm5next::RunGlm5NextForwardTu(
            dw_, slice, image_embeds.empty() ? nullptr : &image_embeds, slot_ptr, r.state, ws_,
            /*last_row_only=*/true, /*warm_mtp=*/mtp_enabled_, nullptr);
        for (const auto& frontier : frontiers) {
          if (off + n == frontier.position) SavePrefix(r, frontier);
        }
      }
      r.cache_bytes = cache_.Bytes();
      r.prefill_seconds = std::max(0.0, glm5next::SteadyNowSeconds() - t0);
      if (logits.size() != size_t(vocab)) {
        throw std::runtime_error("glm5next GPU prefill: unexpected last-row logits size");
      }
      last_logits_->assign(logits.begin(), logits.end());
      r.prefilled = true;
      r.images.clear();
      return EmitSampled(r, logits.data(), vocab);
    } catch (...) {
      if (mutated) poisoned_ = true;
      throw;
    }
  }

  Events Step(const std::vector<uint64_t>& ids) override {
    if (poisoned_) throw Failure(CRUCIBLE_E_POISONED, "glm5next GPU session: session is poisoned");
    ValidateStepIds(ids);
    Events out;
    const int vocab = dw_.cfg.geom.vocab_size;
    bool mutated = false;
    try {
      if (ids.size() >= 2 && int(ids.size()) <= ws_.max_logit_rows && int(ids.size()) <= ws_.max_r) {
        // Batched multi-slot decode: share all 101.3 GiB weight reads across active streams in one GPU pass!
        std::vector<crucible::glm5next::Glm5NextDeviceState*> states;
        std::vector<int> toks;
        states.reserve(ids.size());
        toks.reserve(ids.size());
        for (uint64_t id : ids) {
          Glm5NextGpuRequest& r = requests_.at(id);
          states.push_back(&r.state);
          toks.push_back(r.last_token);
        }
        const double t0 = glm5next::SteadyNowSeconds();
        mutated = true;
        const std::vector<float> batch_logits =
            crucible::glm5next::RunGlm5NextBatchedDecodeTu(dw_, states, toks, ws_, /*warm_mtp=*/mtp_enabled_, nullptr);
        const double dt = std::max(0.0, glm5next::SteadyNowSeconds() - t0);
        for (size_t i = 0; i < ids.size(); ++i) {
          Glm5NextGpuRequest& r = requests_.at(ids[i]);
          r.decode_seconds += dt;
          Events evs = EmitSampled(r, batch_logits.data() + i * size_t(vocab), vocab);
          out.insert(out.end(), evs.begin(), evs.end());
        }
        *last_logits_ = batch_logits;
        return out;
      }

      std::vector<float> step_logits;
      step_logits.reserve(ids.size() * size_t(vocab));
      for (uint64_t id : ids) {
        Glm5NextGpuRequest& r = requests_.at(id);
        const double t0 = glm5next::SteadyNowSeconds();
        mutated = true;
        const std::vector<float> logits = crucible::glm5next::RunGlm5NextForwardTu(
            dw_, std::vector<int>{r.last_token}, nullptr, nullptr, r.state, ws_, /*last_row_only=*/true,
            /*warm_mtp=*/mtp_enabled_, nullptr);
        r.decode_seconds += std::max(0.0, glm5next::SteadyNowSeconds() - t0);
        step_logits.insert(step_logits.end(), logits.begin(), logits.end());
        Events evs = EmitSampled(r, logits.data(), vocab);
        out.insert(out.end(), evs.begin(), evs.end());
      }
      *last_logits_ = std::move(step_logits);
      return out;
    } catch (...) {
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

    // Batched concurrent speculative verify across C = 2..8 streams in ONE shared-weight trunk pass!
    const int B = static_cast<int>(ids.size());
    const int vocab = dw_.cfg.geom.vocab_size;
    const int H = dw_.cfg.geom.hidden_size;

    // Safe per-slot fallback BEFORE any state mutation if B exceeds workspace bounds or unsupported config mode.
    if (B > ws_.max_r || B > ws_.max_logit_rows || B > crucible::glm5next::kGlm5NextDsaScoreBatch ||
        !dw_.cfg.geom.index_kpool_always_select_tail || dw_.cfg.geom.qk_rope_head_dim > 0) {
      Events out;
      std::vector<float> agg;
      agg.reserve(static_cast<size_t>(B) * static_cast<size_t>(vocab));
      for (uint64_t id : ids) {
        auto it = requests_.find(id);
        Events evs = (it != requests_.end() && it->second.req.spec > 0) ? SpecStep(id) : Step({id});
        out.insert(out.end(), evs.begin(), evs.end());
        agg.insert(agg.end(), last_logits_->begin(), last_logits_->end());
      }
      *last_logits_ = std::move(agg);
      return out;
    }

    // Ensure rollback buffers exist for each slot in the batch (lazily allocated on first concurrent VerifyStep).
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

      // Batch MTP drafting across all eligible concurrent streams (reads Layer-45 + 475 MB lm_head ONCE per step!).
      std::vector<int> spec_k_cap(static_cast<size_t>(B), 0);
      std::vector<int> draft_slots;
      std::vector<crucible::glm5next::Glm5NextDeviceState*> draft_states;
      std::vector<int> draft_anchors;
      int max_k_batch = 0;
      for (int b = 0; b < B; ++b) {
        Glm5NextGpuRequest& r = requests_.at(ids[static_cast<size_t>(b)]);
        states[static_cast<size_t>(b)] = &r.state;
        saved_pos[static_cast<size_t>(b)] = r.state.pos;
        const int remaining = r.req.max_tokens - r.generated;
        const int room_ctx = r.state.max_ctx - r.state.pos;
        const int per_slot_ws = std::max(0, (std::min(ws_.max_r, ws_.max_logit_rows) / B) - 1);
        const int k_max = std::min({r.req.spec, 3, remaining - 1, room_ctx - 1, per_slot_ws});
        if (r.req.spec > 0 && k_max > 0) {
          get_rb(b)->CaptureMtpOnly(r.state, nullptr);
          mutated = true;
          spec_k_cap[static_cast<size_t>(b)] = k_max;
          draft_slots.push_back(b);
          draft_states.push_back(&r.state);
          draft_anchors.push_back(r.last_token);
          if (k_max > max_k_batch) max_k_batch = k_max;
        }
      }

      std::vector<std::vector<int>> batch_raw_drafts;
      if (!draft_slots.empty() && max_k_batch > 0) {
        batch_raw_drafts = crucible::glm5next::RunGlm5NextMtpDraftBatchChainTu(dw_, draft_states, draft_anchors,
                                                                               max_k_batch, ws_, nullptr);
      }

      for (size_t di = 0; di < draft_slots.size(); ++di) {
        const int b = draft_slots[di];
        Glm5NextGpuRequest& r = requests_.at(ids[static_cast<size_t>(b)]);
        auto is_stop = [&](int tok) -> bool {
          const bool hit_eos = r.req.default_stop && glm5next::IsGlm5NextEos(dw_.cfg, tok);
          const bool hit_id = std::find(r.req.stop_ids.begin(), r.req.stop_ids.end(), tok) != r.req.stop_ids.end();
          return hit_eos || hit_id;
        };
        const int k_cap = spec_k_cap[static_cast<size_t>(b)];
        std::vector<int> drafts;
        drafts.reserve(static_cast<size_t>(k_cap));
        for (int j = 0; j < k_cap && j < static_cast<int>(batch_raw_drafts[di].size()); ++j) {
          const int d = batch_raw_drafts[di][static_cast<size_t>(j)];
          if (d < 0 || d >= vocab || is_stop(d)) break;
          drafts.push_back(d);
        }
        if (drafts.empty()) {
          get_rb(b)->RestoreMtpOnly(r.state, nullptr);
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
      for (int b = 0; b < B; ++b) {
        Glm5NextGpuRequest& r = requests_.at(ids[static_cast<size_t>(b)]);
        if (tokens_per_slot[static_cast<size_t>(b)].empty()) {
          tokens_per_slot[static_cast<size_t>(b)] = {r.last_token};
        }
        // C2: Warm mtp_mla[0] at saved_pos[b] - 1 BEFORE batched verify overwrites r.state.last_hidden for any
        // k == 0 slot (spec == 0, per_slot_ws == 0, or EOS drafted at j == 0 after rollback restore)!
        if (drafts_per_slot[static_cast<size_t>(b)].empty() && !dw_.mtp_layers.empty() && !r.state.mtp_mla.empty() &&
            saved_pos[static_cast<size_t>(b)] > 0 && r.state.mtp_warmed_pos <= saved_pos[static_cast<size_t>(b)] - 1) {
          mutated = true;
          crucible::glm5next::RunGlm5NextWarmMtpFromLastHiddenTu(dw_, r.state, r.last_token,
                                                                 saved_pos[static_cast<size_t>(b)] - 1, ws_, nullptr);
        }
        row_off[static_cast<size_t>(b)] = total_rows;
        total_rows += static_cast<int>(tokens_per_slot[static_cast<size_t>(b)].size());
      }

      mutated = true;
      const std::vector<float> vlogits =
          crucible::glm5next::RunGlm5NextBatchedVerifyTu(dw_, states, tokens_per_slot, snaps, ws_, nullptr);

      Events out;
      std::vector<float> agg_logits;
      agg_logits.reserve(static_cast<size_t>(B) * static_cast<size_t>(vocab));
      const double dt = std::max(0.0, glm5next::SteadyNowSeconds() - t0);

      for (int b = 0; b < B; ++b) {
        const uint64_t req_id = ids[static_cast<size_t>(b)];
        Glm5NextGpuRequest& r = requests_.at(req_id);
        auto is_stop = [&](int tok) -> bool {
          const bool hit_eos = r.req.default_stop && glm5next::IsGlm5NextEos(dw_.cfg, tok);
          const bool hit_id = std::find(r.req.stop_ids.begin(), r.req.stop_ids.end(), tok) != r.req.stop_ids.end();
          return hit_eos || hit_id;
        };

        const auto& drafts = drafts_per_slot[static_cast<size_t>(b)];
        const int k = static_cast<int>(drafts.size());
        const int r_off = row_off[static_cast<size_t>(b)];
        const int remaining = r.req.max_tokens - r.generated;
        const uint64_t base_pos = uint64_t(r.req.ids.size()) + uint64_t(r.generated);

        std::vector<int> emitted;
        emitted.reserve(static_cast<size_t>(k + 1));
        int n_accepted = 0;
        bool stopped = false;
        bool done = false;

        for (int j = 0; j <= k; ++j) {
          const float* row = vlogits.data() + static_cast<size_t>(r_off + j) * static_cast<size_t>(vocab);
          const int tok_j =
              glm5next::SampleGlm5NextToken(row, vocab, r.sampling_opts, r.penalties, base_pos + uint64_t(j));
          emitted.push_back(tok_j);
          if (r.penalties.Active()) r.penalties.Add(tok_j);
          stopped = is_stop(tok_j);
          done = stopped || (int(emitted.size()) >= remaining);
          if (done) {
            if (j < k && tok_j == drafts[static_cast<size_t>(j)]) ++n_accepted;
            break;
          }
          if (j < k) {
            if (tok_j == drafts[static_cast<size_t>(j)]) {
              ++n_accepted;
            } else {
              break;
            }
          }
        }

        if (!done && k > 0) {
          auto* rb = get_rb(b);
          if (n_accepted == k) {
            int anchor_rebuild = -1;
            if (rb->save_mtp_idx) {
              rb->RestoreMtpIdxAndPrevHidden(r.state, ws_.prev_last_hidden, nullptr);
              anchor_rebuild = r.last_token;
            }
            crucible::glm5next::RunGlm5NextWarmAcceptedMtpBatchTu(dw_, r.state, emitted.data(), k,
                                                                  saved_pos[static_cast<size_t>(b)], ws_, nullptr,
                                                                  anchor_rebuild, r_off);
          } else {
            rb->RestoreVerifyStep(n_accepted, r.state,
                                  ws_.mtp_trunk_h + static_cast<size_t>(r_off + n_accepted) * static_cast<size_t>(H),
                                  nullptr);
            if (rb->save_mtp_idx) {
              rb->RestoreMtpIdxAndPrevHidden(r.state, ws_.prev_last_hidden, nullptr);
              crucible::glm5next::RunGlm5NextWarmAcceptedMtpBatchTu(
                  dw_, r.state, n_accepted > 0 ? emitted.data() : nullptr, n_accepted,
                  saved_pos[static_cast<size_t>(b)], ws_, nullptr, r.last_token, r_off);
            } else if (n_accepted > 0) {
              crucible::glm5next::RunGlm5NextWarmAcceptedMtpBatchTu(dw_, r.state, emitted.data(), n_accepted,
                                                                    saved_pos[static_cast<size_t>(b)], ws_, nullptr,
                                                                    -1, r_off);
            } else {
              r.state.mtp_warmed_pos = saved_pos[static_cast<size_t>(b)];
            }
          }
        }

        r.decode_seconds += dt;
        const size_t tail_idx = static_cast<size_t>(r_off) + (emitted.size() - 1u);
        const float* tail_row = vlogits.data() + tail_idx * static_cast<size_t>(vocab);
        agg_logits.insert(agg_logits.end(), tail_row, tail_row + vocab);

        if (k > 0) {
          r.has_draft = true;
          r.draft_proposed += k;
          r.draft_accepted += n_accepted;
          r.draft_steps += 1;
        }

        for (int tok : emitted) {
          r.last_token = tok;
          ++r.generated;
          Event ev;
          ev.kind = CRUCIBLE_EVENT_TOKEN;
          ev.request_id = r.id;
          ev.slot_generation = r.slot_generation;
          ev.token = tok;
          ev.prompt_tokens = r.req.ids.size();
          ev.completion_tokens = uint64_t(r.generated);
          ev.slot_context = r.state.max_ctx;
          out.push_back(ev);
        }
        if (done) {
          Event d;
          d.kind = CRUCIBLE_EVENT_DONE;
          d.request_id = r.id;
          d.slot_generation = r.slot_generation;
          d.stopped = stopped;
          d.prompt_tokens = r.req.ids.size();
          d.completion_tokens = uint64_t(r.generated);
          d.slot_context = r.state.max_ctx;
          r.SetDoneMetrics(d);
          d.has_draft = r.has_draft;
          d.draft_proposed = r.draft_proposed;
          d.draft_accepted = r.draft_accepted;
          d.draft_steps = r.draft_steps;
          out.push_back(d);
          requests_.erase(r.id);
        }
      }
      *last_logits_ = std::move(agg_logits);
      return out;
    } catch (...) {
      if (mutated) poisoned_ = true;
      throw;
    }
  }

  Events SpecStep(uint64_t id) override {
    if (poisoned_) throw Failure(CRUCIBLE_E_POISONED, "glm5next GPU session: session is poisoned");
    auto it = requests_.find(id);
    if (it == requests_.end()) throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "glm5next GPU session: unknown request");
    Glm5NextGpuRequest& r = it->second;
    if (!r.prefilled) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "glm5next GPU session: request not prefilled");
    }
    const int remaining = r.req.max_tokens - r.generated;
    const int room_ctx = r.state.max_ctx - r.state.pos;
    if (!mtp_enabled_ || !rollback_ || r.req.spec <= 0 || remaining <= 1 || room_ctx <= 1) {
      return Step({id});
    }

    auto is_stop = [&](int tok) -> bool {
      const bool hit_eos = r.req.default_stop && glm5next::IsGlm5NextEos(dw_.cfg, tok);
      const bool hit_id = std::find(r.req.stop_ids.begin(), r.req.stop_ids.end(), tok) != r.req.stop_ids.end();
      return hit_eos || hit_id;
    };

    const int vocab = dw_.cfg.geom.vocab_size;
    const int k_max = std::min({r.req.spec, 3, remaining - 1, room_ctx - 1, ws_.max_r - 1, ws_.max_logit_rows - 1});
    if (k_max <= 0) return Step({id});

    const double t0 = glm5next::SteadyNowSeconds();
    bool mutated = false;
    try {
      const int saved_pos = r.state.pos;
      rollback_->CaptureMtpOnly(r.state, nullptr);
      mutated = true;

      const std::vector<int> raw_drafts =
          crucible::glm5next::RunGlm5NextMtpDraftChainTu(dw_, r.state, r.last_token, k_max, ws_, nullptr);
      std::vector<int> drafts;
      drafts.reserve(raw_drafts.size());
      for (int d : raw_drafts) {
        if (d < 0 || d >= vocab || is_stop(d)) break;
        drafts.push_back(d);
      }
      if (drafts.empty()) {
        rollback_->RestoreMtpOnly(r.state, nullptr);
        mutated = false;
        return Step({id});
      }

      const int k = static_cast<int>(drafts.size());
      std::vector<int> verify_toks;
      verify_toks.reserve(static_cast<size_t>(k + 1));
      verify_toks.push_back(r.last_token);
      verify_toks.insert(verify_toks.end(), drafts.begin(), drafts.end());

      const std::vector<float> vlogits = crucible::glm5next::RunGlm5NextForwardTu(
          dw_, verify_toks, nullptr, nullptr, r.state, ws_, /*last_row_only=*/false, /*warm_mtp=*/false, nullptr,
          rollback_.get());

      const uint64_t base_pos = uint64_t(r.req.ids.size()) + uint64_t(r.generated);
      std::vector<int> emitted;
      emitted.reserve(static_cast<size_t>(k + 1));
      int n_accepted = 0;
      bool stopped = false;
      bool done = false;

      for (int j = 0; j <= k; ++j) {
        const float* row = vlogits.data() + static_cast<size_t>(j) * static_cast<size_t>(vocab);
        const int tok_j = glm5next::SampleGlm5NextToken(row, vocab, r.sampling_opts, r.penalties, base_pos + uint64_t(j));
        emitted.push_back(tok_j);
        if (r.penalties.Active()) r.penalties.Add(tok_j);
        stopped = is_stop(tok_j);
        done = stopped || (int(emitted.size()) >= remaining);
        if (done) {
          if (j < k && tok_j == drafts[static_cast<size_t>(j)]) ++n_accepted;
          break;
        }
        if (j < k) {
          if (tok_j == drafts[static_cast<size_t>(j)]) {
            ++n_accepted;
          } else {
            break;
          }
        }
      }

      if (!done) {
        const int H = dw_.cfg.geom.hidden_size;
        if (n_accepted == k) {
          // ALL k drafts accepted! Trunk state is already at saved_pos + k + 1 with exact ws_.mtp_trunk_h[0..k-1].
          // When MTP has its own unshared indexer (!share_mtp_idx), restore pre-draft tail/kpool + rebuild saved_pos-1
          // first so speculative draft j>=1 tokens never contaminate rolling tail/kpool rows across block boundaries!
          int anchor_rebuild = -1;
          if (rollback_->save_mtp_idx) {
            rollback_->RestoreMtpIdxAndPrevHidden(r.state, ws_.prev_last_hidden, nullptr);
            anchor_rebuild = r.last_token;
          }
          crucible::glm5next::RunGlm5NextWarmAcceptedMtpBatchTu(dw_, r.state, emitted.data(), k, saved_pos, ws_,
                                                                nullptr, anchor_rebuild);
        } else {
          // ZERO-REPLAY partial rejection at draft n_accepted (0 <= n_accepted < k):
          // Restore exact post-step-(n_accepted) KDA + MLA + last_hidden snapshot (< 1 ms D2D, ZERO trunk replay!).
          rollback_->RestoreVerifyStep(n_accepted, r.state,
                                       ws_.mtp_trunk_h + static_cast<size_t>(n_accepted) * static_cast<size_t>(H),
                                       nullptr);
          if (rollback_->save_mtp_idx) {
            rollback_->RestoreMtpIdxAndPrevHidden(r.state, ws_.prev_last_hidden, nullptr);
            crucible::glm5next::RunGlm5NextWarmAcceptedMtpBatchTu(
                dw_, r.state, n_accepted > 0 ? emitted.data() : nullptr, n_accepted, saved_pos, ws_, nullptr,
                r.last_token);
          } else if (n_accepted > 0) {
            crucible::glm5next::RunGlm5NextWarmAcceptedMtpBatchTu(dw_, r.state, emitted.data(), n_accepted, saved_pos,
                                                                  ws_, nullptr, -1);
          } else {
            // Shared MTP indexer + n_accepted == 0: Layer-45 KV at saved_pos - 1 was already warmed from exact
            // (saved_last_hidden, r.last_token) at draft step j=0! Just clamp watermark to saved_pos.
            r.state.mtp_warmed_pos = saved_pos;
          }
        }
      }

      r.decode_seconds += std::max(0.0, glm5next::SteadyNowSeconds() - t0);
      const size_t tail_idx = emitted.size() - 1u;
      const float* tail_row = vlogits.data() + tail_idx * static_cast<size_t>(vocab);
      last_logits_->assign(tail_row, tail_row + vocab);

      r.has_draft = true;
      r.draft_proposed += k;
      r.draft_accepted += n_accepted;
      r.draft_steps += 1;

      Events out;
      out.reserve(emitted.size() + (done ? 1 : 0));
      for (int tok : emitted) {
        r.last_token = tok;
        ++r.generated;
        Event ev;
        ev.kind = CRUCIBLE_EVENT_TOKEN;
        ev.request_id = r.id;
        ev.slot_generation = r.slot_generation;
        ev.token = tok;
        ev.prompt_tokens = r.req.ids.size();
        ev.completion_tokens = uint64_t(r.generated);
        ev.slot_context = r.state.max_ctx;
        out.push_back(ev);
      }
      if (done) {
        Event d;
        d.kind = CRUCIBLE_EVENT_DONE;
        d.request_id = r.id;
        d.slot_generation = r.slot_generation;
        d.stopped = stopped;
        d.prompt_tokens = r.req.ids.size();
        d.completion_tokens = uint64_t(r.generated);
        d.slot_context = r.state.max_ctx;
        r.SetDoneMetrics(d);
        d.has_draft = r.has_draft;
        d.draft_proposed = r.draft_proposed;
        d.draft_accepted = r.draft_accepted;
        d.draft_steps = r.draft_steps;
        out.push_back(d);
        requests_.erase(r.id);
      }
      return out;
    } catch (...) {
      if (mutated) poisoned_ = true;
      throw;
    }
  }

  void Settle() override { HIP_OK(hipDeviceSynchronize()); }
  void Close(uint64_t id) override { requests_.erase(id); }

 private:
  Events FailRequestRecoverable(Glm5NextGpuRequest& r, std::string msg) {
    Event ev;
    ev.kind = CRUCIBLE_EVENT_ERROR;
    ev.request_id = r.id;
    ev.slot_generation = r.slot_generation;
    ev.message = std::move(msg);
    requests_.erase(r.id);
    return {ev};
  }

  void SavePrefix(Glm5NextGpuRequest& r, const CacheFrontier& frontier) {
    const double start = glm5next::SteadyNowSeconds();
    const auto ids = std::span<const int>(r.req.ids).first(frontier.position);
    const size_t payload = crucible::glm5next::PrefixSnapshot::Bytes(r.state);
    // Both the cache index and immutable snapshot keep the token key.
    const size_t charge = payload + 2 * ids.size_bytes() + sizeof(Glm5NextCacheEntry) + sizeof(ConversationPolicy);
    cache_.Capture(r.req.ids, r.cache_policy, frontier, charge, AvailableHostMemory().value_or(0), [&] {
      auto resume = BatchFrontierResume(frontier.position, 0);
      if (mtp_enabled_) {
        resume.have_carry = true;
        resume.mpos = r.state.mtp_warmed_pos;
      }
      return std::make_shared<Glm5NextCacheEntry>(Glm5NextCacheEntry{
          {ids.begin(), ids.end()}, std::move(resume), {r.state, payload}});
    });
    r.capture_seconds += glm5next::SteadyNowSeconds() - start;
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

  Events EmitSampled(Glm5NextGpuRequest& r, const float* row_logits, int vocab) {
    Events out;
    if (r.req.max_tokens <= 0) {
      Event done;
      done.kind = CRUCIBLE_EVENT_DONE;
      done.request_id = r.id;
      done.slot_generation = r.slot_generation;
      done.prompt_tokens = r.req.ids.size();
      done.completion_tokens = 0;
      done.slot_context = r.state.max_ctx;
      r.SetDoneMetrics(done);
      out.push_back(done);
      requests_.erase(r.id);
      return out;
    }
    const uint64_t draw_pos = uint64_t(r.req.ids.size()) + uint64_t(r.generated);
    const int tok = glm5next::SampleGlm5NextToken(row_logits, vocab, r.sampling_opts, r.penalties, draw_pos);
    if (r.penalties.Active()) r.penalties.Add(tok);
    r.last_token = tok;
    ++r.generated;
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
    tok_ev.slot_context = r.state.max_ctx;
    out.push_back(tok_ev);

    if (stopped || r.generated >= r.req.max_tokens) {
      Event done;
      done.kind = CRUCIBLE_EVENT_DONE;
      done.request_id = r.id;
      done.slot_generation = r.slot_generation;
      done.stopped = stopped;
      done.prompt_tokens = r.req.ids.size();
      done.completion_tokens = uint64_t(r.generated);
      done.slot_context = r.state.max_ctx;
      r.SetDoneMetrics(done);
      done.has_draft = r.has_draft;
      done.draft_proposed = r.draft_proposed;
      done.draft_accepted = r.draft_accepted;
      done.draft_steps = r.draft_steps;
      out.push_back(done);
      requests_.erase(r.id);
    }
    return out;
  }

  const crucible::glm5next::Glm5NextDeviceWeights& dw_;
  crucible::glm5next::Glm5NextDeviceWorkspace ws_;
  std::unique_ptr<crucible::glm5next::Glm5NextKdaRollbackBuffer> rollback_;
  std::vector<std::unique_ptr<crucible::glm5next::Glm5NextKdaRollbackBuffer>> conc_rollbacks_;
  SessionInfo info_;
  bool mtp_enabled_ = false;
  std::vector<float>* last_logits_ = nullptr;
  BatchConversationCache<Glm5NextCacheEntry> cache_;
  uint64_t next_generation_ = 1;
  bool poisoned_ = false;
  std::map<uint64_t, Glm5NextGpuRequest> requests_;
};

class Glm5NextGpuEngine final : public EngineBackend {
 public:
  explicit Glm5NextGpuEngine(const LoadConfig& config)
      : cfg_(glm5next::LoadValidatedConfig(config.checkpoint)), mtp_enabled_(config.mtp_window != 0) {
    const int ctx = config.context > 0 ? config.context : cfg_.geom.max_position_embeddings;
    if (ctx <= 0 || ctx > cfg_.geom.max_position_embeddings) {
      throw Failure(CRUCIBLE_E_CONFIG, "glm5next GPU plugin: requested context exceeds max_position_embeddings");
    }
    const int prefill = config.prefill_rows > 0 ? config.prefill_rows : std::min(2048, ctx);

    namespace fs = std::filesystem;
    const fs::path dir(config.checkpoint);
    const bool has_weights = fs::exists(dir / "model.safetensors.index.json");
    if (has_weights) {
      try {
        device_weights_ = std::make_unique<crucible::glm5next::Glm5NextDeviceWeights>(
            crucible::glm5next::LoadGlm5NextGpuWeightsFromCheckpoint(config.checkpoint, cfg_));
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

    info_.vocab = cfg_.geom.vocab_size;
    info_.context = ctx;
    info_.prefill_rows = prefill;
    info_.eos = cfg_.PrimaryEos();
    info_.layers = cfg_.geom.num_hidden_layers;
    info_.hidden = cfg_.geom.hidden_size;
    info_.fake = false;
  }

  EngineInfo Info() const override { return info_; }

  std::unique_ptr<SessionBackend> CreateSession(const SessionConfig& config) override {
    const int slots = config.slots > 0 ? config.slots : 1;
    if (!device_weights_) {
      return std::make_unique<glm5next::Glm5NextHostSession>(cfg_, slots, info_.context);
    }
    return std::make_unique<Glm5NextGpuSession>(*device_weights_, slots, info_.context, info_.prefill_rows,
                                                mtp_enabled_, &last_logits_, config);
  }

  void CopyLogits(int first_row, int rows, float* dst) override {
    const int avail = LogitRows();
    if (first_row < 0 || rows < 0 || first_row > avail || rows > avail - first_row || (rows > 0 && !dst)) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "glm5next GPU plugin: CopyLogits row range out of bounds");
    }
    const size_t vocab = size_t(info_.vocab);
    std::copy_n(last_logits_.data() + size_t(first_row) * vocab, size_t(rows) * vocab, dst);
  }

  int LogitRows() const override {
    return info_.vocab > 0 ? int(last_logits_.size() / size_t(info_.vocab)) : 0;
  }

 private:
  crucible::glm5next::Glm5NextConfig cfg_;
  bool mtp_enabled_ = true;
  std::unique_ptr<crucible::glm5next::Glm5NextDeviceWeights> device_weights_;
  EngineInfo info_;
  std::vector<float> last_logits_;
};

}  // namespace

std::unique_ptr<EngineBackend> LoadEngineBackend(const LoadConfig& config) {
  (void)crucible::glm5next::Glm5NextKernelTableAnchor();
  return std::make_unique<Glm5NextGpuEngine>(config);
}

std::unique_ptr<ServeBackend> StartServeBackend(const ServeConfig& config, LineSink sink) {
  (void)crucible::glm5next::Glm5NextKernelTableAnchor();
  return std::make_unique<glm5next::Glm5NextHostServe>(
      config, std::move(sink), [](const LoadConfig& lc) { return LoadEngineBackend(lc); });
}

}  // namespace crucible::ffi
