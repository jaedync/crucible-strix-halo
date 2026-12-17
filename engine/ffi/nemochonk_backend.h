#pragma once
#include "backend.h"
#include "../model/nemochonk/model.h"
#include "../model/nemochonk/schema.h"
#include "../runtime/sampling_penalty.h"
#include "../gfx1151/runtime_memory_policy.h"
#ifdef __HIPCC__
#include "../runtime/batch_admission.h"
#include "../model/nemochonk/weights.h"
#endif
#include <algorithm>
#include <atomic>
#include <chrono>
#include <span>

namespace crucible::nemochonk {
inline bool FitsNano(uint64_t need, uint64_t available, int reserve_mib) {
  return reserve_mib >= 0 && available >= need && available-need >= (uint64_t(reserve_mib) << 20);
}

class NemoSession final : public ffi::SessionBackend {
  using Clock = std::chrono::steady_clock;
  using Events = ffi::Events;
  using Event = ffi::Event;
 public:
  NemoSession(Model& model, int capacity, bool draft) : model_(model), capacity_(capacity), draft_(draft) {}
  ffi::SessionInfo Info() const override { return {1,capacity_,model_.PassRows()}; }
  bool Poisoned() const override { return poisoned_; }
  void Settle() override {
    Guard([&] { model_.Synchronize(); return Events{}; });
  }
  void Close(uint64_t id) override {
    Check(id_ == id && id, "unknown request");
    Settle();
    id_ = 0;
  }
  Events Open(uint64_t id, const ffi::OpenRequest& r) override {
    CheckHealthy();
    Check(!id_ && id, "one active request per session");
    Check(r.slot_context >= 0 && r.slot_context <= capacity_, "invalid slot context");
    int cap = r.slot_context ? r.slot_context : capacity_;
    Check(!r.ids.empty() && r.ids.size() <= size_t(cap) && r.max_tokens >= 0 &&
          r.max_tokens <= cap - int(r.ids.size()) + 1, "request exceeds context");
    Check(std::all_of(r.ids.begin(), r.ids.end(), Valid) &&
          std::all_of(r.stop_ids.begin(), r.stop_ids.end(), Valid), "invalid token ID");
    Check(r.spec >= 0 && r.spec <= 3 && (!r.spec || draft_), "MTP depth must be enabled and at most three");
    Check(!r.ablate && !r.constraint && !r.lookup && !r.phases.think_moe_top_k,
          "unsupported request option");
    Check(r.top_logprobs >= 0 && r.top_logprobs <= kMaxTopLogprobs, "invalid logprob count");
    sampling::Options o{r.temperature,r.top_k,r.top_p,r.min_p,r.seed,r.presence_penalty,
                        r.frequency_penalty,r.repetition_penalty,r.penalty_prompt};
    Check(o.Error(kVocab).empty() && o.penalty_prompt <= int(r.ids.size()), "invalid sampling parameters");
    if (r.phases.output_sampling) Check(r.phases.output_sampling->Error(kVocab).empty(), "invalid output sampling");
    if (r.phases.tool_sampling) Check(r.phases.tool_sampling->Error(kVocab).empty(), "invalid tool sampling");
    history_ = sampling::RequestPenalties(r.ids,o,r.phases,kVocab);
    request_ = r;
    options_ = o;
    phase_ = r.phases.InitialState();
    progress_ = {};
    progress_.slot_context = cap;
    progress_.prompt_tokens = r.ids.size();
    progress_.has_draft = r.spec > 0;
    progress_.slot_generation = ++generation_;
    progress_.request_id = id;
    progress_.kind = CRUCIBLE_EVENT_OPENED;
    id_ = id;
    cursor_ = 0;
    return {progress_};
  }
  Events PrefillBatch(const std::vector<uint64_t>& ids) override {
    // Validate the entire batch before changing state or producing a completion.
    Check(ids.size() == 1, "NemoChonk supports one prefill slot");
    return Prefill(ids[0],{},0,{});
  }
  Events Prefill(uint64_t id, const std::vector<uint64_t>& decoders, int,
                 const ffi::PartCallback&) override {
    Check(id_ && id == id_ && !progress_.completion_tokens && decoders.empty(), "invalid prefill");
    return Guard([&]() -> Events {
      auto start = Clock::now();
      if (!cursor_) model_.Reset();
      auto prompt = std::span<const int>(request_.ids);
      int n = std::min(model_.PassRows(), int(prompt.size()) - cursor_);
      auto chunk = prompt.subspan(cursor_,n);
      bool final = cursor_ + n == int(prompt.size());
      model_.Target(chunk,cursor_, final && request_.max_tokens ? 1 : 0);
      Commit(chunk);
      Events out;
      if (final && request_.max_tokens) Emit(out,0);
      progress_.prefill_seconds += Seconds(start);
      if (final) Finish(out);
      return out;
    });
  }
  Events Step(const std::vector<uint64_t>& ids) override { return Decode(ids,0); }
  Events VerifyStep(const std::vector<uint64_t>& ids) override { return Decode(ids,request_.spec); }
  Events SpecStep(uint64_t id) override { return VerifyStep({id}); }

 private:
  static bool Valid(int token) { return token >= 0 && token < kVocab; }
  static void Check(bool ok, const char* reason) {
    if (!ok) throw ffi::Failure(CRUCIBLE_E_REFUSED, reason);
  }
  static double Seconds(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now()-start).count();
  }
  void CheckHealthy() const {
    if (poisoned_) throw ffi::Failure(CRUCIBLE_E_POISONED,"session state is uncertain");
  }
  template<class F> Events Guard(F run) {
    CheckHealthy();
    try { return run(); } catch (...) { poisoned_ = true; throw; }
  }
  void Commit(std::span<const int> ids) {
    model_.Commit(ids,cursor_,request_.spec > 0);
    cursor_ += int(ids.size());
  }
  void Emit(Events& out, int row) {
    const auto& active = request_.phases.Active(options_,phase_.phase);
    const auto greedy = model_.Greedy();
    if (!active.HostDraw() && !greedy.empty()) {
      // Rejected rows never reach this point. Only a committed row can fail the request.
      sampling::RequireFiniteHeadIds(greedy.subspan(row,1));
      last_ = greedy[row];
    } else {
      last_ = sampling::Draw(model_.Logits(row),active,history_,request_.ids.size()+progress_.completion_tokens);
    }
    if (history_.Active()) history_.Add(last_);
    phase_ = request_.phases.Step(phase_,last_);
    auto& stops = request_.stop_ids;
    progress_.stopped = (request_.default_stop && last_ == 2) ||
                        std::find(stops.begin(),stops.end(),last_) != stops.end();
    ++progress_.completion_tokens;
    auto event = progress_;
    event.kind = CRUCIBLE_EVENT_TOKEN;
    event.token = last_;
    if (request_.top_logprobs) event.logprobs = TopLogprobs(model_.Logits(row),request_.top_logprobs);
    out.push_back(std::move(event));
  }
  void Finish(Events& out) {
    if (!progress_.stopped && progress_.completion_tokens < uint64_t(request_.max_tokens)) return;
    // An MTP cache write can still be in flight after the final target logit download.
    model_.Synchronize();
    progress_.kind = CRUCIBLE_EVENT_DONE;
    out.push_back(progress_);
    id_ = 0;
  }
  Events Decode(const std::vector<uint64_t>& ids, int depth) {
    Check(id_ && ids.size() == 1 && ids[0] == id_ && progress_.completion_tokens, "invalid decode");
    return Guard([&] {
      auto start = Clock::now();
      depth = std::min(depth,request_.max_tokens-int(progress_.completion_tokens)-1);
      std::vector<int> input{last_};
      if (depth) {
        auto draft = model_.Propose(last_,cursor_,depth);
        input.insert(input.end(),draft.begin(),draft.end());
        progress_.draft_proposed += depth;
        ++progress_.draft_steps;
        model_.Save();
      }
      model_.Target(input,cursor_,int(input.size()));
      Events out;
      for (int i = 0; i <= depth; ++i) {
        Emit(out,i);
        if (i == depth || input[i+1] != last_) break;
        ++progress_.draft_accepted;
        if (progress_.stopped) break;
      }
      input.resize(out.size());
      if (int(input.size()) <= depth) {
        model_.Rollback(input,cursor_);
      }
      Commit(input);
      progress_.decode_seconds += Seconds(start);
      Finish(out);
      return out;
    });
  }
  Model& model_;
  int capacity_, cursor_ = 0, last_ = 0;
  bool draft_, poisoned_ = false;
  uint64_t id_ = 0, generation_ = 0;
  Event progress_;
  ffi::OpenRequest request_;
  sampling::Options options_;
  sampling::PhaseState phase_;
  sampling::PenaltyHistory history_;
};
class NemoClaim {
 public:
  NemoClaim() {
    if (loaded_.test_and_set()) throw ffi::Failure(CRUCIBLE_E_BUSY,"free the loaded engine first");
#ifdef __HIPCC__
    if (!SetRuntimeMemoryDefaults()) {
      loaded_.clear();
      throw ffi::Failure(CRUCIBLE_E_CONFIG,"cannot set ROCm memory defaults");
    }
#endif
  }
  ~NemoClaim() { loaded_.clear(); }
  NemoClaim(const NemoClaim&) = delete;
  NemoClaim& operator=(const NemoClaim&) = delete;
 private:
  inline static std::atomic_flag loaded_{};
};

template<class Network> class NemoEngine final : public ffi::EngineBackend {
 public:
  explicit NemoEngine(const ffi::LoadConfig& cfg)
      : context_(AdmitContext(cfg.context,cfg.host_reserve_mib)), draft_(cfg.mtp_window != 0), network_(cfg.checkpoint,context_) {}
  ffi::EngineInfo Info() const override { return {kVocab,context_,kPrefillGrid,2,72,kWidth}; }
  std::unique_ptr<ffi::SessionBackend> CreateSession(const ffi::SessionConfig& cfg) override {
    if (created_) throw ffi::Failure(CRUCIBLE_E_BUSY,"reload the engine before creating another session");
    if (cfg.slots != 1 || cfg.slot_contexts.size() > 1)
      throw ffi::Failure(CRUCIBLE_E_REFUSED,"NemoChonk supports one stream");
    const int cap = cfg.slot_contexts.empty() ? context_ : cfg.slot_contexts[0];
    if (cap < 1 || cap > context_) throw ffi::Failure(CRUCIBLE_E_REFUSED,"invalid session capacity");
    auto session = std::make_unique<NemoSession>(network_,cap,draft_);
    created_ = true;
    return session;
  }
  int LogitRows() const override { return network_.LogitRows(); }
  void CopyLogits(int first, int rows, float* dst) override {
    for (int r=0; r<rows; ++r) {
      auto row = network_.Logits(first+r);
      std::copy(row.begin(),row.end(),dst+r*kVocab);
    }
  }
 private:
  static int AdmitContext(int context, [[maybe_unused]] int reserve_mib) {
#ifdef __HIPCC__
    // Check the process claim first. A duplicate load must report BUSY even if memory is low.
    if (!FitsNano(Reservation(context),AvailableHostMemory().value_or(0),reserve_mib))
      throw ffi::Failure(CRUCIBLE_E_REFUSED,"NemoChonk needs more free host memory for this context");
#endif
    return context;
  }
  NemoClaim claim_;  // Release only after all device buffers are free.
  bool created_ = false;
  int context_;
  bool draft_;
  Network network_;
};
}  // namespace crucible::nemochonk
