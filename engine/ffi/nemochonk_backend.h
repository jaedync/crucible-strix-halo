#pragma once
#include "nemochonk_cache.h"
#include "../model/nemochonk/model.h"
#include "../model/nemochonk/schema.h"
#include "../runtime/ablate_request.h"
#include "../runtime/constraint_vocab.h"
#include "../runtime/sampling_penalty.h"
#include "../runtime/draft_policy.h"
#include "../serve/serve_settings.h"
#include "../gfx1151/runtime_memory_policy.h"
#ifdef __HIPCC__
#include "../layers/numerics.h"
#include "../runtime/batch_admission.h"
#include "../model/nemochonk/weights.h"
#endif
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <iterator>
#include <span>

namespace crucible::nemochonk {
inline constexpr int kEos = 2, kToolCalls = 9, kArgs = 32, kThinkStart = 34, kThinkEnd = 35;

inline bool FitsNano(uint64_t need, uint64_t available, int reserve_mib) {
  return reserve_mib >= 0 && available >= need && available-need >= (uint64_t(reserve_mib) << 20);
}

inline bool FitsSession(uint64_t extra, int cache_mib, uint64_t host, uint64_t device, int reserve_mib) {
  const uint64_t cache=uint64_t(cache_mib)<<20;
  return cache_mib>=0 && host>=cache && device>=extra && FitsNano(extra,host-cache,reserve_mib);
}

class NemoSession final : public ffi::SessionBackend {
  using Clock = std::chrono::steady_clock;
  using Events = ffi::Events;
  using Event = ffi::Event;
  struct Slot {
    int index = 0, cursor = 0, last = 0;
    uint64_t id = 0;
    Event progress;
    ffi::OpenRequest request;
    sampling::Options options;
    sampling::PhaseState phase;
    sampling::PenaltyHistory history;
    PrefixCache::Resident cache;
    std::optional<LookupIndex> lookup;
    std::shared_ptr<Constraint> grammar;
    bool dead_end = false;
    std::vector<ImageInput> images;
    std::vector<StagedImage> staged_images;
    std::vector<EncodedImageSpan> encoded_images;
  };
 public:
  NemoSession(Model& model, int capacity, bool draft, int cache_mib=0, bool resume=false, int slots=1,
              ConstraintFactory constraints={})
      : model_(model), cache_(model,cache_mib,resume,draft), capacity_(capacity), draft_(draft),
        constraints_(std::move(constraints)) {
    Check(slots>=1 && slots<=kMaxSlots, "invalid slot count");
    slots_.resize(slots);
    for (int i=0;i<slots;++i) slots_[i].index = i;
    model_.Configure(slots,resume);
  }
  ffi::SessionInfo Info() const override {
    const int rows = model_.PassRows();
    return {int(slots_.size()),capacity_,slots_.size()==1 ? rows : std::min(rows,512),rows};
  }
  bool Poisoned() const override { return poisoned_; }
  void Settle() override {
    Guard([&] { model_.Synchronize(); return Events{}; });
  }
  void Close(uint64_t id) override {
    auto& s = Find(id);
    Guard([&] { Release(s); return Events{}; });
  }
  Events Open(uint64_t id, const ffi::OpenRequest& r) override {
    CheckHealthy();
    Check(r.slot_context >= 0 && r.slot_context <= capacity_, "invalid slot context");
    int cap = r.slot_context ? r.slot_context : capacity_;
    Check(!r.ids.empty() && r.ids.size() <= size_t(cap) && r.max_tokens >= 0 &&
          r.max_tokens <= cap - int(r.ids.size()) + 1, "request exceeds context");
    Check(std::all_of(r.ids.begin(), r.ids.end(), Valid) &&
          std::all_of(r.stop_ids.begin(), r.stop_ids.end(), Valid), "invalid token ID");
    Check(r.spec >= 0 && r.spec <= kTreeDepth && (!r.spec || draft_), "MTP depth must be enabled and at most five");
    Check(r.cache_control=="auto" || r.cache_control=="refresh" || r.cache_control=="bypass", "invalid cache policy");
    Check(r.cache_prefix_tokens >= 0 && size_t(r.cache_prefix_tokens) <= r.ids.size() &&
          r.shared_prefix_tokens >= 0 && size_t(r.shared_prefix_tokens) <= r.ids.size(), "invalid cache prefix");
    Check(r.lookup>=0 && r.lookup<kLookupRows && r.lookup_min>=1 && r.lookup_min<=32,
          "lookup must be in [0,7] and lookup_min in [1,32]");
    Check(!r.phases.think_moe_top_k, "unsupported request option");
    Check(!r.ablate || model_.AblateRequestMode(), "ablate needs an engine started with CRUCIBLE_ABLATE_MODE=request");
    Check(r.top_logprobs >= 0 && r.top_logprobs <= kMaxTopLogprobs, "invalid logprob count");
    if (r.top_logprobs > 0) {
      Check(!r.constraint, "constraint_scoring: a constrained request has no top_logprobs");
    }
    Check(r.constraint_from >= -1 &&
          (r.constraint_from < 0 || (r.constraint && size_t(r.constraint_from) <= r.ids.size())),
          "constraint_from: the output start is past the prompt");
    sampling::Options o{r.temperature,r.top_k,r.top_p,r.min_p,r.seed,r.presence_penalty,
                        r.frequency_penalty,r.repetition_penalty,r.penalty_prompt};
    Check(o.Error(kVocab).empty() && o.penalty_prompt <= int(r.ids.size()), "invalid sampling parameters");
    if (r.phases.output_sampling) Check(r.phases.output_sampling->Error(kVocab).empty(), "invalid output sampling");
    if (r.phases.tool_sampling) Check(r.phases.tool_sampling->Error(kVocab).empty(), "invalid tool sampling");
    std::shared_ptr<Constraint> grammar;
    if (r.constraint) {
      if (!constraints_)
        throw ffi::Failure(CRUCIBLE_E_REFUSED, "constraint_unsupported: this engine has no structured output");
      try {
        grammar = constraints_(*r.constraint);
      } catch (const ConstraintError& e) {
        throw ffi::Failure(CRUCIBLE_E_REFUSED, e.what());
      }
      const int stop_tok = grammar->StopToken();
      const bool has_stop = (r.default_stop && stop_tok == kEos) ||
                            std::find(r.stop_ids.begin(), r.stop_ids.end(), stop_tok) != r.stop_ids.end();
      Check(has_stop, "constraint_stop: a constrained request must stop on the grammar's stop token");
      const size_t from = r.constraint_from < 0 ? r.ids.size() : size_t(r.constraint_from);
      for (size_t i = from; i < r.ids.size(); ++i) {
        Check(grammar->Accept(r.ids[i]), "constraint_replay: the output so far breaks the constraint");
      }
      Check(!grammar->Terminated(), "constraint_replay: the output so far is complete");
    }
    std::vector<ImageInput> imgs = ToImageInputs(r.images);
    if (!imgs.empty()) {
      Check(model_.HasVision(), "this engine runs without the vision tower; start serve with --vision 1");
      try {
        ValidateImages(imgs, r.ids);
      } catch (const std::runtime_error& e) {
        throw ffi::Failure(CRUCIBLE_E_REFUSED, e.what());
      }
    }
    ffi::OpenRequest eff = r;
    if (eff.ablate) eff.tenant = crucible::AblatedTenant(eff.tenant);
    auto& s = Choose(id,eff,imgs);
    std::vector<StagedImage> staged(imgs.size());
    if (!imgs.empty()) {
      const size_t planned = cache_.PlannedMatch(s.cache, eff, imgs);
      const auto need = ImagesToEncode(imgs, planned);
      size_t kept_bytes = 0;
      try {
        for (size_t idx : need) {
          const size_t bytes = imgs[idx].Bytes();
          const bool keep = kept_bytes + bytes <= kVisionStagedRgbBudget;
          staged[idx] = VerifyAndStageImage(imgs[idx], keep);
          if (keep) kept_bytes += bytes;
        }
      } catch (const std::runtime_error& e) {
        throw ffi::Failure(CRUCIBLE_E_REFUSED, e.what());
      }
    }
    s.history = sampling::RequestPenalties(eff.ids,o,eff.phases,kVocab);
    s.request = eff;
    s.options = o;
    s.phase = r.phases.InitialState();
    s.grammar = std::move(grammar);
    s.dead_end = false;
    s.images = std::move(imgs);
    s.staged_images = std::move(staged);
    s.encoded_images.assign(s.images.size(), {});
    s.progress = {};
    s.progress.slot_context = cap;
    s.progress.prompt_tokens = r.ids.size();
    s.progress.has_draft = r.spec > 0 || r.lookup > 0;
    s.lookup.reset();
    if (r.lookup) {
      // A copied span may start anywhere in the prompt, even after a prefix hit.
      s.lookup.emplace(r.lookup_min,r.ids.size()+size_t(r.max_tokens));
      s.lookup->Append(r.ids);
    }
    s.progress.slot_generation = ++generation_;
    s.progress.request_id = id;
    s.progress.kind = CRUCIBLE_EVENT_OPENED;
    return Guard([&]() -> Events {
      auto start = Clock::now();
      model_.Select(s.index);
      model_.SetAblate(s.request.ablate);
      // The compact path needs one unpenalized min-p filter for every row.
      // Constrained sampled requests need full exact logits before filtering.
      Race race{};
      if (!s.grammar && o.temperature>0 && o.top_k==0 && o.top_p==1 && o.min_p>0 && !o.Penalized() && !s.request.phases.HasSampling()) {
        // Round outward. The host repeats the exact min-p comparison.
        race = {o.temperature,o.temperature*(std::log(o.min_p)-1e-6),o.seed};
      }
      race.screen=!s.request.top_logprobs && !s.request.phases.HasSampling() && (!o.HostDraw() || race.temperature>0);
      model_.SetRace(race);
      s.cursor = cache_.Open(s.cache,s.request,s.images);
      s.progress.cached_tokens = s.cursor;
      if (s.cursor) s.progress.restore_seconds = Seconds(start);
      s.id = id;
      return {s.progress};
    });
  }
  Events PrefillBatch(const std::vector<uint64_t>& ids) override {
    auto batch = Resolve(ids,false);
    return Guard([&] {
      Events out;
      const int chunk_rows = Info().pass_rows;
      for (size_t i=0;i<ids.size();++i) PrefillOne(*batch[i],out,chunk_rows);
      return out;
    });
  }
  Events Prefill(uint64_t id, const std::vector<uint64_t>& decoders, int every,
                 const ffi::PartCallback& part) override {
    auto& s = Find(id);
    Check(!s.progress.completion_tokens, "invalid prefill");
    // Choose chunk size before part() so a decoder finishing inside VerifyStep
    // cannot desynchronize NemoSession and NemoServe on this chunk.
    const int chunk_rows = PrefillChunkRows(id, !decoders.empty());
    // The native prefill pass is indivisible. Run one complete verification
    // before each bounded chunk, never between target and commit.
    if (!decoders.empty()) {
      Check(every>0 && part, "interleaved prefill needs a callback and interval");
      part(VerifyStep(decoders));
    }
    return Guard([&] {
      Events out;
      PrefillOne(s,out,chunk_rows);
      return out;
    });
  }
  Events Step(const std::vector<uint64_t>& ids) override { return Decode(ids,false); }
  Events VerifyStep(const std::vector<uint64_t>& ids) override { return Decode(ids,true); }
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
  Slot& Choose(uint64_t id, const ffi::OpenRequest& r, const std::vector<ImageInput>& imgs) {
    Slot* best = nullptr;
    size_t longest = 0;
    // Prefer the longest matching live continuation. Break ties by using
    // an empty slot first, then the oldest idle slot.
    auto age = [](const Slot& s) { return s.cache.ids.empty() ? 0 : s.progress.slot_generation; };
    for (auto& s : slots_) {
      Check(id && s.id!=id,"invalid or duplicate request ID");
      if (s.id) continue;
      const size_t match = s.cache.Match(r,imgs);
      if (!best || match>longest || (match==longest && age(s)<age(*best))) {
        best = &s;
        longest = match;
      }
    }
    Check(best,"no free slot");
    return *best;
  }
  Slot& Find(uint64_t id) {
    CheckHealthy();
    for (auto& s : slots_) if (id && s.id==id) return s;
    throw ffi::Failure(CRUCIBLE_E_REFUSED,"unknown request");
  }
  // Validate every request before changing state or producing a completion.
  std::array<Slot*,kMaxSlots> Resolve(const std::vector<uint64_t>& ids, bool decoding) {
    CheckHealthy();
    Check(!ids.empty() && ids.size()<=slots_.size(),"invalid batch size");
    std::array<Slot*,kMaxSlots> batch{};
    std::array<bool,kMaxSlots> seen{};
    for (size_t i=0;i<ids.size();++i) {
      auto& s = Find(ids[i]);
      Check(!seen[s.index] && bool(s.progress.completion_tokens)==decoding,"duplicate or unready request");
      seen[s.index] = true;
      batch[i] = &s;
    }
    return batch;
  }
  bool HasActiveDecoder(uint64_t exclude_id) const {
    for (const auto& s : slots_) {
      if (s.id && s.id != exclude_id && s.progress.completion_tokens > 0) return true;
    }
    return false;
  }
  int PrefillChunkRows(uint64_t id, bool has_decoders) const {
    const auto info = Info();
    return (has_decoders || HasActiveDecoder(id)) ? info.pass_rows : info.full_pass_rows;
  }
  void PrefillOne(Slot& s, Events& out, int chunk_rows) {
    auto start = Clock::now();
    model_.Select(s.index);
    if (!s.cursor) model_.Reset();
    auto prompt = std::span<const int>(s.request.ids);
    const int end = std::min(s.cursor+chunk_rows,int(prompt.size()));
    const bool final = end==int(prompt.size());
    if (s.cache.host) {
      // A capture can split the pass, but the externally reported cursor
      // must advance by a whole chunk even if two frontiers lie inside it.
      int a = s.request.cache_prefix_tokens, b = s.request.shared_prefix_tokens;
      if (a>b) std::swap(a,b);
      for (int prefix : {a,b}) {
        if (s.cursor<prefix && prefix<end) PrefillTo(s,prompt,prefix,false);
      }
    }
    PrefillTo(s,prompt,end,final);
    if (final && s.cache.live && s.request.max_tokens>1) model_.SavePrompt();
    if (final && s.request.max_tokens) Emit(s,out,0);
    s.progress.prefill_seconds += Seconds(start);
    if (final) Finish(s,out);
  }
  void PrefillTo(Slot& s, std::span<const int> prompt, int end, bool final) {
    if (s.cursor<end) {
      auto chunk = prompt.subspan(s.cursor,end-s.cursor);
      const bool want_mtp = draft_ && (s.request.spec || s.cache.host || s.cache.live);
      const int want_logits = final && s.request.max_tokens ? 1 : 0;
      if (!s.images.empty()) {
        for (size_t i = 0; i < s.images.size(); ++i) {
          const auto& img = s.images[i];
          if (img.offset < end && img.End() > s.cursor && s.encoded_images[i].embeds.empty()) {
            auto rgb = ConsumeStagedImage(s.staged_images[i], img);
            auto embeds = model_.EncodeVisionImage(rgb.data(), img.height, img.width);
            s.encoded_images[i] = {img.offset, img.End(), img.GridH(), img.GridW(), std::move(embeds)};
          }
        }
      }
      auto run_span = [&](std::span<const int> span, int span_pos, int span_logits) {
        if (!s.images.empty()) {
          std::vector<int> local_rows;
          std::vector<float> flat_embeds;
          CollectChunkOverrides(s.encoded_images, span_pos, int(span.size()), local_rows, flat_embeds);
          if (!local_rows.empty()) {
            model_.PrefillWithOverrides(span, span_pos, span_logits, want_mtp, local_rows, flat_embeds);
            return;
          }
        }
        // A later request can enable MTP on a prefix produced with spec=0.
        model_.Prefill(span, span_pos, span_logits, want_mtp);
      };
      const size_t aligned = (chunk.size() / 512) * 512;
      if (model_.PassRows() >= 512 && chunk.size() > 512 && aligned != chunk.size()) {
        run_span(chunk.first(aligned), s.cursor, 0);
        run_span(chunk.subspan(aligned), s.cursor + int(aligned), want_logits);
      } else {
        run_span(chunk, s.cursor, want_logits);
      }
      if (!s.images.empty()) {
        for (size_t i = 0; i < s.images.size(); ++i) {
          if (end >= s.images[i].End() && !s.encoded_images[i].embeds.empty()) {
            s.encoded_images[i].embeds.clear();
            s.encoded_images[i].embeds.shrink_to_fit();
          }
        }
      }
      s.cache.Append(chunk);
      s.cache.RememberImages(s.images, size_t(end));
      s.cursor = end;
    } else if (s.request.max_tokens) model_.Readout();
    if (s.cache.host && (final || end==s.request.cache_prefix_tokens || end==s.request.shared_prefix_tokens)) {
      auto start = Clock::now();
      cache_.Capture(s.cache,prompt.first(end),s.images,s.request.cache_control=="refresh");
      s.progress.capture_seconds += Seconds(start);
    }
  }
  void Release(Slot& s) {
    const auto start = Clock::now();
    model_.Select(s.index);
    // A disconnect must not block the other slots for a full tail replay.
    // Further committed tokens stay in the client transcript. The next
    // turn prefills them under the usual interleave policy.
    if (s.cache.live && ClampCachedTokens(s.cursor, s.images) != s.cursor) {
      // A cancelled prefill that stopped mid-image leaves partial visual KV/GDP state.
      // Invalidate the live slot so no later request can match across a split image span.
      s.cache.live = false;
      s.cache.ids.clear();
      s.cache.images.clear();
    }
    const size_t prompt=s.request.ids.size();
    if (slots_.size()>1 && model_.NeedsRebase() && s.cache.ids.size()>prompt+Info().pass_rows)
      s.cache.ids.resize(prompt+Info().pass_rows);
    cache_.Finish(s.cache,prompt);
    model_.Synchronize();
    if (s.cache.live && size_t(s.cursor)>s.request.ids.size()) s.progress.capture_seconds += Seconds(start);
    s.images.clear();
    s.staged_images.clear();
    s.encoded_images.clear();
    s.lookup.reset();
    s.grammar.reset();
    s.dead_end = false;
    s.id = 0;
  }
  int Draw(Slot& s, int row, const sampling::Options& active) {
    const auto position = s.request.ids.size()+s.progress.completion_tokens;
    const Packet* p = model_.Candidates(row);
    if (p && p->count>0 && p->count<=Packet::capacity) {
      std::vector<sampling::Candidate> candidates;
      candidates.reserve(p->count);
      for (int i=0;i<p->count;++i) candidates.push_back({p->items[i].id,p->items[i].value});
      return sampling::FromCandidates(std::move(candidates),active).KeyedSample(active.seed,position);
    }
    return sampling::Draw(model_.Logits(row),active,s.history,position);
  }
  void Emit(Slot& s, Events& out, int row) {
    const auto& active = s.request.phases.Active(s.options,s.phase.phase);
    const auto greedy = model_.Greedy();
    if (s.grammar) {
      const auto position = s.request.ids.size() + s.progress.completion_tokens;
      if (active.Penalized() && s.history.Active()) {
        s.last = ChoosePenalized(*s.grammar,model_.Logits(row),active,s.history,position);
      } else if (active.temperature > 0) {
        s.last = ChooseKeyed(*s.grammar,model_.Logits(row),active,active.seed,position);
      } else {
        int g = -2;
        if (!greedy.empty() && greedy[row] != -2) {
          sampling::RequireFiniteHeadIds(greedy.subspan(row,1));
          g = greedy[row];
        } else {
          g = sampling::FromLogits(model_.Logits(row),active).KeyedSample(active.seed,position);
        }
        s.last = ChooseGreedy(*s.grammar,g,[&] {
          auto lg = model_.Logits(row);
          return std::vector<float>(lg.begin(),lg.end());
        });
      }
      if (s.grammar->DeadEnd()) {
        s.dead_end = true;
        auto event = s.progress;
        event.kind = CRUCIBLE_EVENT_ERROR;
        event.message = kConstraintDeadEndMessage;
        out.push_back(std::move(event));
        return;
      }
    } else if (!active.HostDraw() && !greedy.empty() && greedy[row]!=-2) {
      // Rejected rows never reach this point. Only a committed row can fail the request.
      sampling::RequireFiniteHeadIds(greedy.subspan(row,1));
      s.last = greedy[row];
    } else {
      s.last = Draw(s,row,active);
    }
    // Rejected proposals must never become suffix matches on a later pass.
    if (s.lookup) s.lookup->Append({&s.last,1});
    if (s.history.Active()) s.history.Add(s.last);
    s.phase = s.request.phases.Step(s.phase,s.last);
    auto& stops = s.request.stop_ids;
    s.progress.stopped = (s.request.default_stop && s.last == kEos) ||
                         std::find(stops.begin(),stops.end(),s.last) != stops.end();
    ++s.progress.completion_tokens;
    auto event = s.progress;
    event.kind = CRUCIBLE_EVENT_TOKEN;
    event.token = s.last;
    if (s.request.top_logprobs) event.logprobs = TopLogprobs(model_.Logits(row),s.request.top_logprobs);
    out.push_back(std::move(event));
  }
  void Finish(Slot& s, Events& out) {
    if (s.dead_end) {
      Release(s);
      return;
    }
    if (!s.progress.stopped && s.progress.completion_tokens<uint64_t(s.request.max_tokens)) return;
    if (s.grammar) s.progress.constraint_counts = s.grammar->counts;
    Release(s);
    s.progress.cache_bytes = cache_.Bytes();
    s.progress.kind = CRUCIBLE_EVENT_DONE;
    out.push_back(s.progress);
  }
  int Accept(Slot& s, Events& out, int offset, std::span<const int> input, TreeFork fork) {
    if (input.size()>1) {
      s.progress.draft_proposed += int(input.size())-1;
      ++s.progress.draft_steps;
    }
    int row=0;
    for (;;) {
      Emit(s,out,offset+row);
      if (s.dead_end) break;
      const int next=fork.Child(input,row,s.last);
      if (next<0) break;
      ++s.progress.draft_accepted;
      if (s.progress.stopped || (s.grammar && s.grammar->Terminated())) break;
      row=next;
    }
    // The last emitted token is the next input, not part of this commit.
    // Append every accepted ancestor along the chosen tree path in root order.
    int8_t path[kTreeMaxRows];
    const int depth = fork.Path(row, path);
    if (fork.Lateral(row)) {
      for (int d = 0; d <= depth; ++d) s.cache.Append(input.subspan(path[d], 1));
    } else s.cache.Append(input.first(row + 1));
    s.cursor += depth + 1;
    return row + 1;
  }
  Events Decode(const std::vector<uint64_t>& ids, bool verify) {
    auto batch = Resolve(ids,true);
    return Guard([&] {
      auto start = Clock::now();
      std::array<DecodeRow,kMaxSlots> rows;
      std::array<std::vector<int>,kMaxSlots> matches;
      const int limit=kPackedRows/int(ids.size())-1;
      std::array<Events,kMaxSlots> events;
      for (size_t i=0;i<ids.size();++i) {
        const auto& s = *batch[i];
        const int remaining = s.request.max_tokens-int(s.progress.completion_tokens);
        const int depth = verify ? std::min({s.request.spec,remaining-1,slots_.size()==1 ? kTreeDepth : 3}) : 0;
        if (verify && s.lookup) matches[i]=s.lookup->Draft(std::min({limit,s.request.lookup,remaining-1}));
        rows[i] = {s.index,s.last,s.cursor,matches[i].empty() ? depth : 0,
                   draft_ && (s.request.spec || s.cache.live),matches[i]};
      }
      model_.DecodeBatch(std::span(rows).first(ids.size()),[&](int i, int offset, std::span<const int> input, TreeFork fork) {
        return Accept(*batch[i],events[i],offset,input,fork);
      });
      // Releasing a slot can rebase its live tail and overwrite the shared
      // workspace. Wait until every slot has sampled and committed its rows.
      const double seconds = Seconds(start);
      for (size_t i=0;i<ids.size();++i) {
        batch[i]->progress.decode_seconds += seconds;
        Finish(*batch[i],events[i]);
        if (i) events[0].insert(events[0].end(),std::make_move_iterator(events[i].begin()),
                                std::make_move_iterator(events[i].end()));
      }
      return std::move(events[0]);
    });
  }
  Model& model_;
  PrefixCache cache_;
  int capacity_;
  bool draft_, poisoned_ = false;
  ConstraintFactory constraints_;
  uint64_t generation_ = 0;
  std::vector<Slot> slots_;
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
      : context_(AdmitContext(cfg.context,cfg.host_reserve_mib,cfg.vision)), reserve_mib_(cfg.host_reserve_mib),
        draft_(cfg.mtp_window != 0),
        constraints_(StartConstraintService([ckpt = cfg.checkpoint] {
          return LoadTekkenConstraintVocab(ckpt + "/tekken.json", kVocab, kEos, {kToolCalls, kArgs});
        })),
        network_(cfg.checkpoint,context_,cfg.vision) {}
  ffi::EngineInfo Info() const override {
    return {kVocab,context_,kPrefillGrid,2,72,kWidth,false,network_.AblateRequestMode(),network_.HasVision()};
  }
  std::unique_ptr<ffi::SessionBackend> CreateSession(const ffi::SessionConfig& cfg) override {
    if (created_) throw ffi::Failure(CRUCIBLE_E_BUSY,"reload the engine before creating another session");
    if (cfg.cache_mib < 0 || cfg.cache_mib > kServeMaxCacheMib)
      throw ffi::Failure(CRUCIBLE_E_REFUSED,"invalid conversation cache budget");
    if (cfg.slots<1 || cfg.slots>kMaxSlots ||
        (!cfg.slot_contexts.empty() && cfg.slot_contexts.size()!=size_t(cfg.slots)))
      throw ffi::Failure(CRUCIBLE_E_REFUSED,"NemoChonk needs one to eight slots");
    const int cap = cfg.slot_contexts.empty() ? context_ : cfg.slot_contexts[0];
    if (cap<1 || cap>context_ || !std::all_of(cfg.slot_contexts.begin(),cfg.slot_contexts.end(),
                                             [cap](int n) { return n==cap; }))
      throw ffi::Failure(CRUCIBLE_E_REFUSED,"invalid or unequal session capacities");
#ifdef __HIPCC__
    const auto need = AdditionalReservation(context_,cfg.slots,cfg.slot_resume,0);
    size_t available=0, total=0;
    if (need) HIP_OK(hipMemGetInfo(&available,&total));
    if (!FitsSession(need,cfg.cache_mib,AvailableHostMemory().value_or(0),available,reserve_mib_))
      throw ffi::Failure(CRUCIBLE_E_REFUSED,"NemoChonk needs more free memory for these slots and cache");
#endif
    auto session = std::make_unique<NemoSession>(
        network_,cap,draft_,cfg.cache_mib,cfg.slot_resume,cfg.slots,
        ServeConstraintFactory(constraints_,kThinkEnd,kThinkStart));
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
  static int AdmitContext(int context, [[maybe_unused]] int reserve_mib, [[maybe_unused]] bool vision) {
#ifdef __HIPCC__
    // Check the process claim first. A duplicate load must report BUSY even if memory is low.
    if (!FitsNano(Reservation(context, NumericsExact(), vision),AvailableHostMemory().value_or(0),reserve_mib))
      throw ffi::Failure(CRUCIBLE_E_REFUSED,"NemoChonk needs more free host memory for this context");
#endif
    return context;
  }
  NemoClaim claim_;  // Release only after all device buffers are free.
  bool created_ = false;
  int context_, reserve_mib_;
  bool draft_;
  std::shared_ptr<ConstraintService> constraints_;
  Network network_;
};
}  // namespace crucible::nemochonk
