// Pure-host DeepSeek-V4.1-Flash (deepseek_v41) backend and batch-v1 serve loop for the Crucible C ABI
// (backend.h / crucible_plugin_v1.h). Validates config.json fail-closed through LoadDeepseekV41Config and runs
// exact DeepseekV41CpuModel inference on synthetic checkpoints (or deterministic ABI skeleton on config-only dirs).
#pragma once

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "../exl3/safetensors.h"
#include "../layers/numerics.h"
#include "../model/deepseekv41/arena_plan.h"
#include "../model/deepseekv41/config.h"
#include "../model/deepseekv41/cpu_ref.h"
#include "../model/deepseekv41/dspark.h"
#include "../model/deepseekv41/geometry.h"
#include "../runtime/fatal.h"
#include "../runtime/sampling.h"
#include "../runtime/sampling_penalty.h"
#include "../serve/phase_protocol.h"
#include "backend.h"

namespace crucible::ffi::deepseekv41 {

inline constexpr int kDsv41MaxServeStreams = 8;
inline constexpr int kDsv41MaxPrefillRows = 4096;
inline constexpr int kDsv41MaxHostSimLayers = 12;
inline constexpr int kDsv41MaxHostSimHidden = 512;
inline constexpr int kDsv41ServeLineBytes = 16 * 1024 * 1024;
// The target and DSpark workspaces use the router widths from the checkpoint.
inline constexpr int kDsv41MaxThinkMoeTopK = 0;

// Exact mode uses ascending GEMV at prefill widths. At 24 rows/s a 2K
// command exceeds the 50-second watchdog. Keep the advertised grid as a
// maximum and report the actual progress through the cursor.
inline size_t Dsv41ChunkLimit(size_t grid, bool exact_mode) {
  constexpr size_t exact_limit = 256;
  return exact_mode ? std::min(grid, exact_limit) : grid;
}

inline double SteadyNowSeconds() noexcept {
  using Clock = std::chrono::steady_clock;
  return std::chrono::duration<double>(Clock::now().time_since_epoch()).count();
}

inline std::string JsonQuote(std::string_view value) {
  std::string out = "\"";
  out.reserve(value.size() + 2);
  for (unsigned char c : value) {
    if (c == '"' || c == '\\') {
      out += '\\';
      out += static_cast<char>(c);
    } else if (c < 32) {
      char escaped[7];
      std::snprintf(escaped, sizeof(escaped), "\\u%04x", c);
      out += escaped;
    } else {
      out += static_cast<char>(c);
    }
  }
  out += '"';
  return out;
}

inline int ParseStrictIntArg(std::string_view sv, int min_v, int max_v, const char* flag_name) {
  if (sv.empty()) {
    throw ServeEnded(CRUCIBLE_E_INVALID_ARGUMENT, 2, std::string("deepseekv41 serve: empty value for ") + flag_name);
  }
  int value = 0;
  const auto res = std::from_chars(sv.data(), sv.data() + sv.size(), value);
  if (res.ec != std::errc{} || res.ptr != sv.data() + sv.size() || value < min_v || value > max_v) {
    throw ServeEnded(CRUCIBLE_E_INVALID_ARGUMENT, 2,
                     std::string("deepseekv41 serve: invalid ") + flag_name + " value (expected " +
                         std::to_string(min_v) + ".." + std::to_string(max_v) + ")");
  }
  return value;
}

inline crucible::deepseekv41::DeepseekV41Config LoadValidatedConfig(const std::string& dir) {
  if (!crucible::deepseekv41::IsDeepseekV41Checkpoint(dir)) {
    throw Failure(CRUCIBLE_E_CONFIG, "deepseekv41 plugin: checkpoint is not model_type \"deepseek_v41\": " + dir);
  }
  try {
    return crucible::deepseekv41::LoadDeepseekV41Config(dir);
  } catch (const std::exception& e) {
    throw Failure(CRUCIBLE_E_CONFIG, e.what());
  }
}

inline bool IsDsv41Eos(const crucible::deepseekv41::DeepseekV41Config& cfg, int tok) noexcept {
  if (cfg.eos_token_ids.empty()) return tok == cfg.PrimaryEos();
  return std::find(cfg.eos_token_ids.begin(), cfg.eos_token_ids.end(), tok) != cfg.eos_token_ids.end();
}

inline crucible::sampling::Options SamplingOptionsFromRequest(const OpenRequest& req) {
  crucible::sampling::Options o;
  o.temperature = req.temperature;
  o.top_k = req.top_k;
  o.top_p = req.top_p;
  o.min_p = req.min_p;
  o.seed = req.seed;
  o.presence_penalty = req.presence_penalty;
  o.frequency_penalty = req.frequency_penalty;
  o.repetition_penalty = req.repetition_penalty;
  o.penalty_prompt = req.penalty_prompt;
  return o;
}

inline sampling::Options ValidateSampling(const OpenRequest& req, int vocab) {
  const auto base = SamplingOptionsFromRequest(req);
  if (const auto err = base.Error(vocab); !err.empty()) {
    throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "deepseekv41 open: " + err);
  }
  if (const auto err = req.phases.Error(vocab, kDsv41MaxThinkMoeTopK); !err.empty()) {
    throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "deepseekv41 open: " + err);
  }
  if (req.penalty_prompt > static_cast<int64_t>(req.ids.size())) {
    throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "deepseekv41 open: penalty_prompt exceeds prompt length");
  }
  return base;
}

struct Dsv41Sampler {
  sampling::Options base;
  sampling::Phase phase = sampling::Phase::Output;
  sampling::PenaltyHistory history;

  Dsv41Sampler() = default;
  Dsv41Sampler(const OpenRequest& req, const sampling::Options& options, int vocab)
      : base(options), phase(req.phases.Initial()),
        history(sampling::RequestPenalties(req.ids, base, req.phases, vocab)) {}

  int Draw(const OpenRequest& req, std::span<float> logits, uint64_t emitted) const {
    const auto& opt = req.phases.Active(base, phase);
    if (opt.Penalized()) history.Apply(logits, opt);
    return sampling::FromLogits(logits, opt).KeyedSample(opt.seed, req.ids.size() + emitted);
  }

  void Commit(const sampling::Phases& phases, int token) {
    if (history.Active()) history.Add(token);
    phase = phases.Next(phase, token);
  }
};

// The batch protocol needs the cursor even when the last token releases the slot.
// Keep this detail out of the cross-family C ABI.
class DeepseekV41Session : public SessionBackend {
 public:
  Events Prefill(uint64_t id, const std::vector<uint64_t>&, int, const PartCallback&) final {
    size_t cursor = 0;
    return PrefillChunk(id, cursor);
  }
  virtual Events PrefillChunk(uint64_t id, size_t& cursor) = 0;
  virtual void SetEngramTokenMap(std::vector<int> token_map) = 0;

 protected:
  // Verify commits each target token through the first mismatch. Drafts and discarded rows never change the phase.
  template <class Slot>
  static Event CommitTarget(Slot& sl, int token) {
    sl.last_token = token;
    ++sl.emitted;
    sl.sampler.Commit(sl.req.phases, token);
    Event event;
    event.kind = CRUCIBLE_EVENT_TOKEN;
    event.request_id = sl.request_id;
    event.slot_generation = sl.generation;
    event.token = token;
    return event;
  }
};

class DeepseekV41HostSession final : public DeepseekV41Session {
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
    crucible::deepseekv41::DeepseekV41CpuState cpu_state;
    crucible::deepseekv41::DeepseekV41DsparkCpuState dspark_state;
    std::vector<float> pending_logits;
    Dsv41Sampler sampler;
  };

  DeepseekV41HostSession(const crucible::deepseekv41::DeepseekV41Config& cfg,
                         std::shared_ptr<const crucible::deepseekv41::DeepseekV41CpuModel> model,
                         std::shared_ptr<const crucible::deepseekv41::DeepseekV41DsparkCpuModel> dspark, int default_ctx,
                         const SessionConfig& sc, int prefill_rows)
      : cfg_(cfg), model_(std::move(model)), dspark_(std::move(dspark)), prefill_rows_(std::max(1, prefill_rows)) {
    if (sc.slots <= 0 || sc.slots > kDsv41MaxServeStreams) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "deepseekv41 session: invalid slot count");
    }
    if (!sc.slot_contexts.empty() && static_cast<int>(sc.slot_contexts.size()) != sc.slots) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "deepseekv41 session: slot_contexts size must match slots");
    }
    info_.slots = sc.slots;
    info_.context = default_ctx;
    info_.pass_rows = 1;
    slots_.resize(static_cast<size_t>(sc.slots));
    for (int i = 0; i < sc.slots; ++i) {
      const int cap = sc.slot_contexts.empty() ? default_ctx : sc.slot_contexts[static_cast<size_t>(i)];
      if (cap <= 0 || cap > default_ctx || cap > cfg_.geom.max_position_embeddings) {
        throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "deepseekv41 session: slot capacity out of range");
      }
      slots_[static_cast<size_t>(i)].capacity = cap;
      if (model_) slots_[static_cast<size_t>(i)].cpu_state = model_->CreateState();
      if (dspark_) slots_[static_cast<size_t>(i)].dspark_state = dspark_->CreateState();
    }
  }

  SessionInfo Info() const override { return info_; }
  bool Poisoned() const override { return false; }

  void SetEngramTokenMap(std::vector<int> token_map) override {
    if (token_map.size() != static_cast<size_t>(cfg_.geom.vocab_size)) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT,
                    "deepseekv41 set_engram_token_map: map length must equal vocab_size");
    }
    const int cvocab = cfg_.geom.engram_compressed_vocab_size;
    for (int cid : token_map) {
      if (cid < 0 || cid >= cvocab) {
        throw Failure(CRUCIBLE_E_INVALID_ARGUMENT,
                      "deepseekv41 set_engram_token_map: compressed token id out of range");
      }
    }
    for (const Slot& sl : slots_) {
      if (sl.active) {
        throw Failure(CRUCIBLE_E_INVALID_ARGUMENT,
                      "deepseekv41 set_engram_token_map: cannot update while requests are active");
      }
    }
    engram_token_map_ = std::move(token_map);
    for (Slot& sl : slots_) {
      if (model_) sl.cpu_state.engram_hash.Init(cfg_, engram_token_map_);
    }
  }

  Events Open(uint64_t id, const OpenRequest& request) override {
    if (request.ids.empty()) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "deepseekv41 open: empty prompt ids");
    }
    if (request.max_tokens <= 0) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "deepseekv41 open: max_tokens must be positive");
    }
    if (request.spec < 0 || request.spec > 16) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "deepseekv41 open: spec must be in [0, 16]");
    }
    if (request.slot_context < 0) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "deepseekv41 open: negative slot_context");
    }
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
    const auto opt = ValidateSampling(request, cfg_.geom.vocab_size);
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
    Dsv41Sampler sampler(request, opt, cfg_.geom.vocab_size);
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
    if (model_) chosen->cpu_state.Reset();
    if (dspark_) chosen->dspark_state.Reset();
    chosen->sampler = std::move(sampler);

    Event ev;
    ev.kind = CRUCIBLE_EVENT_OPENED;
    ev.request_id = id;
    ev.slot_generation = chosen->generation;
    ev.slot_context = chosen->capacity;
    ev.cached_tokens = 0;
    return {ev};
  }

  Events PrefillChunk(uint64_t id, size_t& cursor) override {
    Slot& sl = FindSlot(id);
    if (sl.prefill_cursor == sl.req.ids.size()) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "deepseekv41 prefill: request already prefilled");
    }
    const double t0 = SteadyNowSeconds();
    const size_t limit = Dsv41ChunkLimit(prefill_rows_, crucible::NumericsExact());
    const size_t n = std::min(limit, sl.req.ids.size() - sl.prefill_cursor);
    if (model_) {
      const auto first = sl.req.ids.begin() + static_cast<ptrdiff_t>(sl.prefill_cursor);
      std::vector<int> slice(first, first + static_cast<ptrdiff_t>(n));
      std::vector<float> taps;
      sl.pending_logits = model_->Forward(slice, sl.cpu_state, /*full_logits=*/false, nullptr,
                                          dspark_ ? &taps : nullptr, nullptr);
      if (dspark_ && !taps.empty()) dspark_->UpdateKvFromTarget(taps, static_cast<int>(n), sl.dspark_state);
    }
    sl.prefill_s += SteadyNowSeconds() - t0;
    sl.prefill_cursor += n;
    cursor = sl.prefill_cursor;
    if (cursor < sl.req.ids.size()) return {};
    return EmitNextToken(sl, /*is_first=*/true);
  }

  Events Step(const std::vector<uint64_t>& ids) override {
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
    for (uint64_t id : ids) {
      Slot& sl = FindSlot(id);
      const double t0 = SteadyNowSeconds();
      if (model_) {
        std::vector<float> taps;
        sl.pending_logits = model_->Forward({sl.last_token}, sl.cpu_state, /*full_logits=*/false, nullptr,
                                            dspark_ ? &taps : nullptr, nullptr);
        if (dspark_ && !taps.empty()) dspark_->UpdateKvFromTarget(taps, 1, sl.dspark_state);
      }
      sl.decode_s += (SteadyNowSeconds() - t0);
      Events evs = EmitNextToken(sl, /*is_first=*/false);
      out.insert(out.end(), std::make_move_iterator(evs.begin()), std::make_move_iterator(evs.end()));
    }
    return out;
  }

  Events VerifyStep(const std::vector<uint64_t>& ids) override {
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
      Events evs = SpecStep(id);
      out.insert(out.end(), std::make_move_iterator(evs.begin()), std::make_move_iterator(evs.end()));
    }
    return out;
  }

  Events SpecStep(uint64_t id) override {
    Slot& sl = FindSlot(id);
    if (sl.prefill_cursor != sl.req.ids.size()) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "deepseekv41 spec_step: request not prefilled");
    }
    const int rem_tok = sl.req.max_tokens - static_cast<int>(sl.emitted);
    const int kv_used = static_cast<int>(sl.req.ids.size() + sl.emitted) - 1;
    const int rem_ctx = sl.capacity - kv_used;
    const int rem = std::min(rem_tok, rem_ctx);
    if (!model_ || !dspark_ || sl.req.spec <= 0 || rem <= 1) {
      return Step({id});
    }
    const double t0 = SteadyNowSeconds();
    const bool exact_mode = crucible::NumericsExact();
    const int blk_cap = std::max(1, cfg_.geom.dspark_block_size);
    const int req_cap = std::min(sl.req.spec, blk_cap);
    const int k_max = std::min(req_cap, rem - 1);
    const auto prop =
        dspark_->ProposeBlock(sl.last_token, sl.dspark_state, k_max, /*conf_threshold=*/0.0f, exact_mode);
    const int k_draft = std::min(k_max, prop.confidence_keep_len);
    if (k_draft <= 0) {
      return Step({id});
    }
    std::vector<int> verify_ids;
    verify_ids.reserve(static_cast<size_t>(k_draft + 1));
    verify_ids.push_back(sl.last_token);
    for (int i = 0; i < k_draft; ++i) verify_ids.push_back(prop.draft_tokens[static_cast<size_t>(i)]);

    std::vector<float> taps;
    crucible::deepseekv41::DeepseekV41CpuState::VerifyStepTrace trace;
    const std::vector<float> all_logits =
        model_->Forward(verify_ids, sl.cpu_state, /*full_logits=*/true, nullptr, &taps, &trace);

    const int V = cfg_.geom.vocab_size;
    Events out;
    int accepted = 0;
    int keep_steps = 1;
    bool finished = false;
    for (int i = 0; i <= k_draft; ++i) {
      std::vector<float> row_logits(all_logits.begin() + static_cast<ptrdiff_t>(i) * V,
                                    all_logits.begin() + static_cast<ptrdiff_t>(i + 1) * V);
      const int tok = sl.sampler.Draw(sl.req, row_logits, sl.emitted);
      out.push_back(CommitTarget(sl, tok));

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
    sl.cpu_state.RestoreVerifyStep(trace, keep_steps, cfg_);
    if (!taps.empty()) dspark_->UpdateKvFromTarget(taps, keep_steps, sl.dspark_state);
    if (!finished) {
      sl.has_draft = true;
      sl.draft_proposed += k_draft;
      sl.draft_accepted += accepted;
      ++sl.draft_steps;
      sl.decode_s += (SteadyNowSeconds() - t0);
    }
    return out;
  }

  void Settle() override {}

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
  Slot& FindSlot(uint64_t id) {
    for (Slot& sl : slots_) {
      if (sl.active && sl.request_id == id) return sl;
    }
    throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "deepseekv41 session: unknown request_id");
  }

  int PickToken(Slot& sl) {
    if (model_ && !sl.pending_logits.empty()) {
      return sl.sampler.Draw(sl.req, sl.pending_logits, sl.emitted);
    }
    // Config-only ABI smoke mode: deterministic token in [0, vocab_size).
    const int base = sl.req.ids.empty() ? 3 : sl.req.ids.back();
    const int next = (base + static_cast<int>(sl.emitted) + 1) % std::max(1, cfg_.geom.vocab_size);
    return (next == cfg_.PrimaryEos() && sl.emitted == 0 && cfg_.geom.vocab_size > 4) ? ((next + 1) % cfg_.geom.vocab_size)
                                                                                     : next;
  }

  Events EmitNextToken(Slot& sl, bool) {
    Events out;
    if (sl.req.max_tokens <= 0) {
      out.push_back(MakeDoneEvent(sl, /*stopped=*/false));
      sl.active = false;
      return out;
    }
    const int tok = PickToken(sl);
    out.push_back(CommitTarget(sl, tok));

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
  std::shared_ptr<const crucible::deepseekv41::DeepseekV41CpuModel> model_;
  std::shared_ptr<const crucible::deepseekv41::DeepseekV41DsparkCpuModel> dspark_;
  size_t prefill_rows_;
  SessionInfo info_;
  std::vector<Slot> slots_;
  std::vector<int> engram_token_map_;
  uint64_t next_gen_ = 0;
};

class DeepseekV41HostEngine final : public EngineBackend {
 public:
  explicit DeepseekV41HostEngine(const LoadConfig& config) : cfg_(LoadValidatedConfig(config.checkpoint)) {
    const int req_ctx = config.context > 0 ? config.context : std::min(262144, cfg_.geom.max_position_embeddings);
    if (req_ctx <= 0 || req_ctx > cfg_.geom.max_position_embeddings) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "deepseekv41 engine: context exceeds max_position_embeddings");
    }
    info_.vocab = cfg_.geom.vocab_size;
    info_.context = req_ctx;
    info_.prefill_rows = config.prefill_rows > 0 ? config.prefill_rows : 256;
    info_.eos = cfg_.PrimaryEos();
    info_.layers = cfg_.geom.num_hidden_layers;
    info_.hidden = cfg_.geom.hidden_size;
    info_.fake = false;

    // Load weights into host reference model when small synthetic sharded weights exist alongside config.json.
    const std::filesystem::path root(config.checkpoint);
    const bool has_weights = std::filesystem::exists(root / "model.safetensors.index.json");
    if (has_weights && cfg_.geom.num_hidden_layers <= kDsv41MaxHostSimLayers &&
        cfg_.geom.hidden_size <= kDsv41MaxHostSimHidden) {
      auto weights = crucible::deepseekv41::LoadDeepseekV41HostCheckpoint(config.checkpoint);
      model_ = std::make_shared<crucible::deepseekv41::DeepseekV41CpuModel>(std::move(weights), req_ctx);
      if (config.mtp_window != 0 && cfg_.geom.num_nextn_predict_layers > 0) {
        auto dspark_w = crucible::deepseekv41::LoadHostDsparkWeightsFromDir(config.checkpoint, cfg_);
        if (dspark_w.loaded) {
          dspark_ = std::make_shared<crucible::deepseekv41::DeepseekV41DsparkCpuModel>(
              *model_, std::move(dspark_w));
        }
      }
    }
  }

  EngineInfo Info() const override { return info_; }

  void CopyLogits(int first_row, int rows, float* dst) override {
    if (first_row < 0 || rows < 0 || !dst || rows > 0) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "deepseekv41 engine: no cached logit rows available");
    }
  }

  int LogitRows() const override { return 0; }

  std::unique_ptr<SessionBackend> CreateSession(const SessionConfig& config) override {
    return std::make_unique<DeepseekV41HostSession>(cfg_, model_, dspark_, info_.context, config, info_.prefill_rows);
  }

 private:
  crucible::deepseekv41::DeepseekV41Config cfg_;
  std::shared_ptr<const crucible::deepseekv41::DeepseekV41CpuModel> model_;
  std::shared_ptr<const crucible::deepseekv41::DeepseekV41DsparkCpuModel> dspark_;
  EngineInfo info_;
};

// Fail-closed batch-v1 JSON-line serve loop matching Crucible's plugin ABI contract.
// Accepts an optional EngineFactory so both libcrucible_deepseekv41_host.so and libcrucible_deepseekv41.so share it.
class DeepseekV41HostServe final : public ServeBackend {
 public:
  using EngineFactory = std::function<std::unique_ptr<EngineBackend>(const LoadConfig&)>;
  using SlotBytesFn = std::function<uint64_t(const crucible::deepseekv41::DeepseekV41Config&, int, bool)>;

  DeepseekV41HostServe(const ServeConfig& config, LineSink sink, EngineFactory factory = {},
                       SlotBytesFn slot_bytes_fn = {})
      : sink_(std::move(sink)) {
    try {
      cfg_ = LoadValidatedConfig(config.checkpoint);
    } catch (const Failure& f) {
      throw ServeEnded(f.Status(), 1, f.what());
    }
    int ctx = std::min(262144, cfg_.geom.max_position_embeddings);
    int streams = 1;
    int prefill_rows = 0;  // Resolve the omitted value after --ctx, as in UMA admission.
    int short_streams = 0;
    int short_ctx = 0;
    int mtp_window = -1;
    bool no_mtp = false;
    for (size_t i = 0; i < config.args.size(); ++i) {
      const std::string& a = config.args[i];
      auto need = [&](const char* f) -> std::string_view {
        if (i + 1 >= config.args.size()) {
          throw ServeEnded(CRUCIBLE_E_INVALID_ARGUMENT, 2, std::string("deepseekv41 serve: missing value for ") + f);
        }
        return config.args[++i];
      };
      if (a == "--ctx") ctx = ParseStrictIntArg(need("--ctx"), 1, cfg_.geom.max_position_embeddings, "--ctx");
      else if (a == "--streams") streams = ParseStrictIntArg(need("--streams"), 1, kDsv41MaxServeStreams, "--streams");
      else if (a == "--short-streams") short_streams = ParseStrictIntArg(need("--short-streams"), 0, kDsv41MaxServeStreams - 1, "--short-streams");
      else if (a == "--short-ctx") short_ctx = ParseStrictIntArg(need("--short-ctx"), 1, cfg_.geom.max_position_embeddings, "--short-ctx");
      else if (a == "--prefill") prefill_rows = ParseStrictIntArg(need("--prefill"), 0, kDsv41MaxPrefillRows, "--prefill");
      else if (a == "--vision") (void)ParseStrictIntArg(need("--vision"), 0, 1, "--vision");
      else if (a == "--session-replay") (void)ParseStrictIntArg(need("--session-replay"), 0, 1, "--session-replay");
      else if (a == "--slot-resume") (void)ParseStrictIntArg(need("--slot-resume"), 0, 1, "--slot-resume");
      else if (a == "--slot-checkpoints") (void)ParseStrictIntArg(need("--slot-checkpoints"), 0, 1, "--slot-checkpoints");
      else if (a == "--cache-probation") (void)ParseStrictIntArg(need("--cache-probation"), 0, 1, "--cache-probation");
      else if (a == "--cache-idle-minutes") (void)ParseStrictIntArg(need("--cache-idle-minutes"), 1, 10080, "--cache-idle-minutes");
      else if (a == "--state-disk-gib") (void)ParseStrictIntArg(need("--state-disk-gib"), 1, 65536, "--state-disk-gib");
      else if (a == "--state-disk-write-gib-per-day") (void)ParseStrictIntArg(need("--state-disk-write-gib-per-day"), 0, 65536, "--state-disk-write-gib-per-day");
      else if (a == "--state-disk-write-delay-ms") (void)ParseStrictIntArg(need("--state-disk-write-delay-ms"), 0, 60000, "--state-disk-write-delay-ms");
      else if (a == "--mtp-window") mtp_window = ParseStrictIntArg(need("--mtp-window"), 0, 262144, "--mtp-window");
      else if (a == "--conversation-cache-mib") (void)ParseStrictIntArg(need("--conversation-cache-mib"), 0, 131072, "--conversation-cache-mib");
      else if (a == "--host-reserve-mib") (void)ParseStrictIntArg(need("--host-reserve-mib"), 1024, 131072, "--host-reserve-mib");
      else if (a == "--state-dir" || a == "--fit") (void)need(a.c_str());
      else if (a == "--batch" || a == "--batched") continue;
      else if (a == "--no-mtp") no_mtp = true;
      else throw ServeEnded(CRUCIBLE_E_INVALID_ARGUMENT, 2, "deepseekv41 serve: unsupported flag " + a);
    }
    if (short_streams > 0 && short_streams >= streams) {
      throw ServeEnded(CRUCIBLE_E_INVALID_ARGUMENT, 2, "deepseekv41 serve: --short-streams must be < --streams");
    }
    if (short_ctx > 0 && short_streams == 0) {
      throw ServeEnded(CRUCIBLE_E_INVALID_ARGUMENT, 2, "deepseekv41 serve: --short-ctx requires --short-streams > 0");
    }
    if (short_streams > 0 && (short_ctx <= 0 || short_ctx >= ctx)) {
      throw ServeEnded(CRUCIBLE_E_INVALID_ARGUMENT, 2, "deepseekv41 serve: --short-ctx must be in 1..ctx-1");
    }
    if (prefill_rows <= 0) prefill_rows = std::min(256, std::max(1, ctx));

    LoadConfig lc;
    lc.checkpoint = config.checkpoint;
    lc.context = ctx;
    lc.prefill_rows = prefill_rows;
    lc.mtp_window = no_mtp ? 0 : mtp_window;
    engine_ = factory ? factory(lc) : std::make_unique<DeepseekV41HostEngine>(lc);
    SessionConfig sc;
    sc.slots = streams;
    sc.slot_contexts.assign(size_t(streams), ctx);
    if (short_streams > 0) std::fill_n(sc.slot_contexts.end() - short_streams, short_streams, short_ctx);
    session_ = engine_->CreateSession(sc);

    const EngineInfo ei = engine_->Info();
    const SessionInfo si = session_->Info();
    std::string slot_ctxs = "[";
    for (int i = 0; i < si.slots; ++i) {
      if (i > 0) slot_ctxs += ',';
      slot_ctxs += std::to_string(sc.slot_contexts[size_t(i)]);
    }
    slot_ctxs += ']';
    const bool include_mtp = (!no_mtp && mtp_window != 0 && cfg_.geom.num_nextn_predict_layers > 0);
    const uint64_t slot_bytes =
        slot_bytes_fn ? slot_bytes_fn(cfg_, si.context, include_mtp)
                      : crucible::deepseekv41::PlanDeepseekV41SlotBytes(cfg_, si.context, include_mtp).total_bytes;
    Emit(std::string(R"({"event":"ready","protocol":"batch-v1","family":"deepseekv41","vocab":)") +
         std::to_string(ei.vocab) + R"(,"context":)" + std::to_string(si.context) + R"(,"eos":)" +
         std::to_string(ei.eos) + R"(,"layers":)" + std::to_string(ei.layers) + R"(,"streams":)" +
         std::to_string(si.slots) + R"(,"prefill_rows":)" + std::to_string(ei.prefill_rows) +
         R"(,"slot_contexts":)" + slot_ctxs + R"(,"slot_bytes":)" + std::to_string(slot_bytes) +
         R"(,"output_sampling":1,"tool_sampling":1,"think_moe_top_k_max":)" + std::to_string(kDsv41MaxThinkMoeTopK) +
         R"(,"has_vision":false,"ping":true,"engram_token_map":true,"cache_tail":false,"prefill_interleave":false,"line_bytes":)" +
         std::to_string(kDsv41ServeLineBytes) + R"(,"model":{"arch":"deepseek_v41","vocab":)" +
         std::to_string(ei.vocab) + R"(,"eos":)" + std::to_string(ei.eos) + R"(,"layers":)" +
         std::to_string(ei.layers) + R"(,"hidden":)" + std::to_string(ei.hidden) + "}}");
  }

  std::optional<int> Command(std::string_view line) override {
    if (stopped_) return std::nullopt;
    const double t0 = SteadyNowSeconds();
    std::string op;
    uint64_t req_id = 0;
    std::vector<uint64_t> req_ids;
    std::vector<int> token_map_ids;
    bool has_token_map_ids = false;
    OpenRequest open_req;
    open_req.max_tokens = 32;
    bool has_open = false;

    auto read_i32 = [](int64_t v, const char* what) -> int {
      if (v < std::numeric_limits<int>::min() || v > std::numeric_limits<int>::max()) {
        throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, std::string("deepseekv41 serve: ") + what + " out of int32 range");
      }
      return static_cast<int>(v);
    };
    auto read_bool = [](st::Scanner& sc, const char* what) -> bool {
      sc.Ws();
      if (sc.Peek('t')) {
        sc.Skip();
        return true;
      }
      if (sc.Peek('f')) {
        sc.Skip();
        return false;
      }
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, std::string("deepseekv41 serve: ") + what + " must be a boolean");
    };
    std::optional<size_t> cursor;
    auto emit_end = [&](const std::string& end_op) {
      char sec[64];
      std::snprintf(sec, sizeof(sec), "%.6f", std::max(0.0, SteadyNowSeconds() - t0));
      Emit("{\"event\":\"batch_end\",\"op\":" + JsonQuote(end_op.empty() ? std::string("invalid") : end_op) +
           (cursor ? ",\"cursor\":" + std::to_string(*cursor) : "") + ",\"engine_s\":" + sec + "}");
    };

    bool open_recoverable = false;
    try {
      if (line.size() > static_cast<size_t>(kDsv41ServeLineBytes)) {
        throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "deepseekv41 serve: request exceeds serve JSON-line limit");
      }
      st::Scanner s(line, "batch-v1", /*recover=*/true);
      s.Expect('{');
      while (!s.Peek('}')) {
        const std::string k = s.Str();
        s.Expect(':');
        if (k == "op") op = s.Str();
        else if (k == "request_id") req_id = s.Uint();
        else if (k == "request_ids") {
          s.Expect('[');
          while (!s.Peek(']')) {
            req_ids.push_back(s.Uint());
            s.Separator(']');
          }
          s.Expect(']');
        } else if (k == "ids") {
          has_token_map_ids = true;
          const auto arr = s.IntArray();
          token_map_ids.clear();
          token_map_ids.reserve(arr.size());
          for (int64_t v : arr) token_map_ids.push_back(read_i32(v, "ids"));
        } else if (k == "request") {
          has_open = true;
          bool explicit_default_stop = false;
          crucible::PhaseParser phases;
          std::set<std::string> req_fields;
          s.Expect('{');
          while (!s.Peek('}')) {
            const std::string rk = s.Str();
            if (!req_fields.insert(rk).second && rk != "tenant") {
              throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "deepseekv41 serve: duplicate request field \"" + rk + "\"");
            }
            s.Expect(':');
            if (rk == "ids") {
              const auto arr = s.IntArray();
              open_req.ids.clear();
              open_req.ids.reserve(arr.size());
              for (int64_t v : arr) open_req.ids.push_back(read_i32(v, "ids"));
            } else if (rk == "max_tokens") open_req.max_tokens = read_i32(s.Int(), "max_tokens");
            else if (rk == "spec") open_req.spec = read_i32(s.Int(), "spec");
            else if (rk == "slot_context") open_req.slot_context = read_i32(s.Int(), "slot_context");
            else if (rk == "temperature") open_req.temperature = s.Real();
            else if (rk == "top_k") open_req.top_k = read_i32(s.Int(), "top_k");
            else if (rk == "top_p") open_req.top_p = s.Real();
            else if (rk == "min_p") open_req.min_p = s.Real();
            else if (rk == "presence_penalty") open_req.presence_penalty = s.Real();
            else if (rk == "frequency_penalty") open_req.frequency_penalty = s.Real();
            else if (rk == "repetition_penalty") open_req.repetition_penalty = s.Real();
            else if (rk == "penalty_prompt") open_req.penalty_prompt = read_i32(s.Int(), "penalty_prompt");
            else if (rk == "seed") open_req.seed = s.Uint();
            else if (rk == "default_stop") {
              open_req.default_stop = read_bool(s, "default_stop");
              explicit_default_stop = true;
            } else if (rk == "stop_ids") {
              if (!explicit_default_stop) open_req.default_stop = false;
              const auto arr = s.IntArray();
              open_req.stop_ids.clear();
              open_req.stop_ids.reserve(arr.size());
              for (int64_t v : arr) open_req.stop_ids.push_back(read_i32(v, "stop_ids"));
            } else if (rk == "cache_control") {
              const std::string v = s.Str();
              if (v != "auto" && v != "bypass" && v != "refresh") {
                throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "deepseekv41 serve: invalid cache_control");
              }
              open_req.cache_control = v;
            } else if (rk == "cache_tail") {
              const std::string v = s.Str();
              if (v != "auto" && v != "guard") {
                throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "deepseekv41 serve: invalid cache_tail");
              }
            } else if (rk == "cache_prefix_tokens" || rk == "shared_prefix_tokens") {
              const int v = read_i32(s.Int(), rk.c_str());
              if (v < 0) throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "deepseekv41 serve: negative " + rk);
              if (rk == "cache_prefix_tokens") open_req.cache_prefix_tokens = v;
              else open_req.shared_prefix_tokens = v;
            } else if (rk == "lookup") {
              open_req.lookup = read_i32(s.Int(), "lookup");
            } else if (rk == "lookup_min") {
              open_req.lookup_min = read_i32(s.Int(), "lookup_min");
            } else if (rk == "mtp_prefix" || rk == "draft_adapt" || rk == "draft_detail") {
              (void)read_i32(s.Int(), rk.c_str());
            } else if (rk == "draft_q") {
              (void)s.Real();
            } else if (rk == "draft_head" || rk == "rope" || rk == "tenant") {
              (void)s.Str();
            } else if (phases.Read(rk, s)) {
              // Apply the overrides after reading the base sampler.
            } else if (rk == "constraint" || rk == "constraint_from" || rk == "top_logprobs" || rk == "images" ||
                       rk == "ablate" || rk == "ablate_id" || rk == "loop_passes" || rk == "loop_id" ||
                       rk == "lora_ids" || rk == "steer_ids") {
              s.Skip();
              throw Failure(CRUCIBLE_E_INVALID_ARGUMENT,
                            "deepseekv41 serve: request feature \"" + rk + "\" is not supported");
            } else {
              throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "deepseekv41 serve: unknown request field \"" + rk + "\"");
            }
            s.Separator('}');
          }
          s.Expect('}');
          phases.Apply(open_req.phases, SamplingOptionsFromRequest(open_req), cfg_.geom.vocab_size,
                       kDsv41MaxThinkMoeTopK);
        } else {
          s.Skip();
        }
        s.Separator('}');
      }
      s.Expect('}');
      s.Finish();

      if (op == "ping") {
        emit_end(op);
        return std::nullopt;
      }
      if (op == "set_engram_token_map") {
        if (!has_token_map_ids) {
          throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "deepseekv41 serve: set_engram_token_map requires ids");
        }
        auto* target = dynamic_cast<DeepseekV41Session*>(session_.get());
        if (!target) {
          throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "deepseekv41 serve: session does not support set_engram_token_map");
        }
        target->SetEngramTokenMap(std::move(token_map_ids));
      } else if (op == "shutdown") {
        stopped_ = true;
        emit_end(op);
        return std::nullopt;
      } else if (op == "open") {
        open_recoverable = true;
        if (!has_open || req_id == 0) throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "deepseekv41 serve: invalid open");
        EmitEvents(session_->Open(req_id, open_req));
      } else if (op == "prefill") {
        size_t position = 0;
        auto events = dynamic_cast<DeepseekV41Session&>(*session_).PrefillChunk(req_id, position);
        EmitEvents(events);
        cursor = position;
      } else if (op == "step") {
        EmitEvents(session_->Step(req_ids));
      } else if (op == "verify_step") {
        EmitEvents(session_->VerifyStep(req_ids));
      } else if (op == "spec_step") {
        EmitEvents(session_->SpecStep(req_id));
      } else if (op == "close") {
        session_->Close(req_id);
      } else {
        throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "deepseekv41 serve: unknown op " + op);
      }
    } catch (const crucible::FatalError&) {
      throw;
    } catch (const std::exception& err) {
      if (op.empty() && has_open) op = "open";
      const bool recoverable = (open_recoverable || op == "open") && (!session_ || !session_->Poisoned());
      Emit("{\"event\":\"error\",\"error\":" + JsonQuote(err.what()) + ",\"recoverable\":" +
           (recoverable ? "true" : "false") + "}");
    }
    emit_end(op);
    if (session_ && session_->Poisoned()) {
      stopped_ = true;
      return 1;
    }
    return std::nullopt;
  }

  int Finish() override {
    stopped_ = true;
    if (session_ && !session_->Poisoned()) {
      try {
        session_->Settle();
      } catch (...) {
        return 1;
      }
    }
    return (session_ && session_->Poisoned()) ? 1 : 0;
  }

 private:
  void Emit(const std::string& json) {
    if (sink_) sink_(json);
  }

  void EmitEvents(const Events& evs) {
    for (const Event& ev : evs) {
      const auto id = static_cast<unsigned long long>(ev.request_id);
      const auto gen = static_cast<unsigned long long>(ev.slot_generation);
      if (ev.kind == CRUCIBLE_EVENT_OPENED) {
        Emit("{\"event\":\"opened\",\"request_id\":" + std::to_string(id) +
             ",\"slot_generation\":" + std::to_string(gen) + ",\"slot_context\":" + std::to_string(ev.slot_context) +
             ",\"cached_tokens\":0}");
      } else if (ev.kind == CRUCIBLE_EVENT_TOKEN) {
        Emit("{\"event\":\"token\",\"request_id\":" + std::to_string(id) +
             ",\"slot_generation\":" + std::to_string(gen) + ",\"id\":" + std::to_string(ev.token) + "}");
      } else if (ev.kind == CRUCIBLE_EVENT_DONE) {
        char pf_s[64];
        char dc_s[64];
        std::snprintf(pf_s, sizeof(pf_s), "%.9f",
                      std::isfinite(ev.prefill_seconds) ? std::max(0.0, ev.prefill_seconds) : 0.0);
        std::snprintf(dc_s, sizeof(dc_s), "%.9f",
                      std::isfinite(ev.decode_seconds) ? std::max(0.0, ev.decode_seconds) : 0.0);
        std::string extra;
        if (ev.has_draft) {
          extra = ",\"draft_proposed\":" + std::to_string(ev.draft_proposed) +
                  ",\"draft_accepted\":" + std::to_string(ev.draft_accepted) +
                  ",\"spec_steps\":" + std::to_string(ev.draft_steps);
        }
        Emit("{\"event\":\"done\",\"request_id\":" + std::to_string(id) +
             ",\"slot_generation\":" + std::to_string(gen) + ",\"prompt_tokens\":" + std::to_string(ev.prompt_tokens) +
             ",\"completion_tokens\":" + std::to_string(ev.completion_tokens) + ",\"finish_reason\":\"" +
             (ev.stopped ? "stop" : "length") + "\",\"prefill_seconds\":" + pf_s + ",\"decode_seconds\":" + dc_s +
             ",\"cache_hit\":false,\"cached_tokens\":" + std::to_string(ev.cached_tokens) +
             ",\"prefill_tokens\":" + std::to_string(ev.prompt_tokens) +
             ",\"slot_context\":" + std::to_string(ev.slot_context) + extra + "}");
      } else {
        Emit("{\"event\":\"error\",\"request_id\":" + std::to_string(id) + ",\"error\":" + JsonQuote(ev.message) +
             ",\"recoverable\":true}");
      }
    }
  }

  crucible::deepseekv41::DeepseekV41Config cfg_;
  LineSink sink_;
  std::unique_ptr<EngineBackend> engine_;
  std::unique_ptr<SessionBackend> session_;
  bool stopped_ = false;
};

}  // namespace crucible::ffi::deepseekv41
