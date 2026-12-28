// Random event orders of the batched serve session against a reference model of each request.
//
// A case opens, prefills, decodes, drafts, forks, holds, appends, cancels and faults requests in one BatchSession over a
// small paged KV pool. Every published token must equal the token of one plain, uninterrupted run of the same request
// (serve_protocol_fuzz_rig.h), so speculation, pauses, resumes, prefix hits and forks change no output. After each
// command the pool, the session and the draft states must describe the same live requests, and an idle session must hold
// no page. Each seed runs twice and must give the same events.
//
//   CRUCIBLE_FUZZ_SEEDS=N   the number of seeds (default 1024)
//   serve_protocol_fuzz_test SEED   one seed
#include "serve_protocol_fuzz_rig.h"

#include <filesystem>
#include <set>
#include <thread>

using namespace protocol_fuzz;

namespace {
constexpr int kContext = 1024;
constexpr size_t kLongestPrompt = 480;
constexpr uint64_t kDefaultSeeds = 1024;
bool trace = false;  // one seed prints its events

struct Totals {
  long tokens = 0, steps = 0, opens = 0, busy = 0, pauses = 0, resumes = 0, limits = 0, holds = 0, appends = 0,
       refused_appends = 0, forks = 0, hits = 0, invalid = 0, poisoned = 0, survived = 0, rejected = 0, accepted = 0,
       rollbacks = 0, phase_changes = 0, prefill_cancels = 0, paused_prefills = 0, cuts = 0;
  Totals& operator+=(const Totals& o) {
    for (const auto field : {&Totals::tokens, &Totals::steps, &Totals::opens, &Totals::busy, &Totals::pauses,
                             &Totals::resumes, &Totals::limits, &Totals::holds, &Totals::appends, &Totals::refused_appends,
                             &Totals::forks, &Totals::hits, &Totals::invalid, &Totals::poisoned, &Totals::survived,
                             &Totals::rejected, &Totals::accepted, &Totals::rollbacks, &Totals::phase_changes,
                             &Totals::prefill_cancels, &Totals::paused_prefills, &Totals::cuts})
      this->*field += o.*field;
    return *this;
  }
};

struct Job {
  ServeRequest request;     // this leg: a resume or an append starts another
  Model model;
  size_t prompt = 0;        // the penalty boundary: the prompt of the first leg
  std::vector<int> output;  // this leg's tokens
  size_t record = 0;        // its rows in written
  uint64_t admitted = 0;
  bool held = false, ending = false;
  int children = 0;
};
struct Waiting { ServeRequest request; Model model; size_t prompt; };

class Case {
 public:
  Case(uint64_t seed, Totals& totals, const std::string& disk = {}, bool replay = false)
      : rng_(seed * 0x9E3779B97F4A7C15ull + 1), totals_(totals), disk_(!disk.empty()), replay_(replay), slots_(2 + Pick(4)),
        pool_(std::make_unique<QsaUnifiedKvController>(slab_, Options(disk))), session_(Bind(), slots_) {
    pool_->SetHostPressureOverrideForTest(nemochonk::HostPressureSample{64ULL << 30, 0.0, true});
    session_.SetSpecHooks(drafts_.Hooks());
    session_.SetUnifiedKvPool(pool_.get());
    session_.SetPrefillCheckpointInterval(64 * Pick(3));
    for (auto& base : bases_)
      for (int i = 0; i < 330; ++i) base.push_back(Pick(kIds));
  }

  // The digest of every event.
  uint32_t Run() {
    const int commands = 20 + Pick(40), fault = Chance(12) ? Pick(commands) : commands;
    for (int i = 0; i < commands && !session_.Poisoned(); ++i) {
      i < fault ? Command() : Inject();
      Check();
    }
    if (!session_.Poisoned()) {
      if (Chance(75)) Drain();
      else while (!live_.empty()) Cancel();
      CheckIdle();
    }
    totals_.accepted += drafts_.accepted, totals_.rejected += drafts_.rejected;
    totals_.rollbacks += drafts_.rollbacks_on_throw;
    totals_.cuts += slab_.cut_saves;
    return digest_;
  }

 private:
  int Pick(int n) { return int(rng_() % uint64_t(n)); }
  bool Chance(int percent) { return Pick(100) < percent; }
  QsaKvPoolOptions Options(const std::string& disk) {
    QsaKvPoolOptions opts;
    opts.max_slots = slots_;
    opts.pages_per_segment = uint32_t(4 + Pick(4));
    opts.min_segments = 1;
    opts.max_segments = uint32_t(Chance(50) ? 1 : 2 + Pick(2));
    opts.page_payload_bytes = opts.page_budget_bytes = kPageBytes;
    opts.recurrent_checkpoint_bytes = kStateBytes;
    opts.cache_budget_bytes = uint64_t(4 + Pick(60)) * kStateBytes;
    if (Chance(30)) opts.idle_shrink_seconds = 0;
    opts.state_dir = disk;
    if (!disk.empty()) opts.runtime_identity_key = "serve-protocol-fuzz";
    return opts;
  }
  Engine& Bind() {
    engine_.slab = &slab_;
    engine_.context = kContext;
    engine_.prefill_rows = 64 << Pick(3);
    // x4-tail: two seeds in three give the engine join rows, and three of those in four a buffer for the state at a
    // page cut (PlanPagedCut). The seed decides and not the generator, so a seed's commands start as before.
    engine_.join_rows = current_seed % 3 ? 64 : 0;
    engine_.cut_buffer = current_seed % 4 != 1;
    engine_.bad_token = Chance(50) ? kVocab : -1;
    for (int slot = 0; slot < slots_; ++slot) engine_.rows[slot] = 0;
    slab_.on_copy = [this](int dst, int src) { engine_.rows[dst] = engine_.rows[src]; };
    return engine_;
  }

  // ---- Requests ----
  sampling::Options Draws(bool penalized) {
    sampling::Options o;
    if (Chance(65)) o.temperature = .8;
    if (Chance(30)) o.top_k = 5;
    if (Chance(30)) o.top_p = .9;
    o.seed = uint64_t(Pick(1000));
    if (!penalized || Chance(30)) return o;
    if (Chance(60)) o = DryPatch{.4 + Pick(3), 1.75, 1 + Pick(3), 8 << Pick(4), 12.}.Apply(o);
    if (Chance(40)) o.presence_penalty = .5;
    if (Chance(40)) o.frequency_penalty = Chance(50) ? .3 : -.3;
    if (Chance(30)) o.repetition_penalty = 1.3;
    return o;
  }
  static ServeRequest Tenanted(ServeRequest r) {
    r.tenant = r.base_tenant = r.plain_tenant = PhaseTenant(r.wire_tenant, r);
    return r;
  }
  void Phases(ServeRequest& r, bool penalized) {
    r.think_end_id = kEndThink;
    r.in_thinking = Chance(80);
    if (Chance(60)) r.thinking_sampling = Draws(penalized);
    if (Chance(40)) r.output_sampling = Draws(penalized);
    if (Chance(50)) r.tool_sampling = Draws(penalized), r.tool_start_id = kToolStart, r.tool_end_id = kToolEnd;
    if (Chance(40)) r.think_moe_top_k = Chance(50) ? 4 : 12, r.think_moe_alpha_norm = Chance(50);
  }
  std::vector<int> Prompt() {
    const auto& base = bases_[size_t(Pick(2))];
    const int length = Chance(20) ? 1 + Pick(9) : Chance(50) ? 64 * (1 + Pick(4)) + Pick(11) - 5 : 1 + Pick(300);
    std::vector<int> ids(base.begin(), base.begin() + length);
    for (int tail = Chance(50) ? Pick(20) : 0; tail > 0; --tail) ids.push_back(Pick(kIds));
    return ids;
  }
  // A new conversation, or the next turn of a finished one with the phases and the tenant of its last turn.
  ServeRequest Fresh() {
    ServeRequest r = Request(0, 1 + Pick(Chance(25) ? 100 : 30));
    const bool penalized = Chance(25);
    if (!turns_.empty() && Chance(45)) {
      const ServeRequest& turn = turns_[size_t(Pick(int(turns_.size())))];
      static_cast<sampling::Phases&>(r) = turn;
      r.ids = turn.ids, r.wire_tenant = turn.wire_tenant;
      if (r.ids.size() > kLongestPrompt) r.ids.resize(kLongestPrompt);
      for (int more = 1 + Pick(20); more > 0; --more) r.ids.push_back(Pick(kIds));
    } else {
      r.ids = Prompt();
      if (Chance(25)) r.wire_tenant.fill(7);
      if (Chance(65)) Phases(r, penalized);
    }
    r.sampling = Draws(penalized);
    if (Chance(50)) r.stop_ids = {kStop};
    if (Chance(50)) r.spec = 1 + Pick(7);
    if (r.max_tokens > 1 && Chance(25)) r.pause_at = 1 + Pick(r.max_tokens - 1);
    if (Chance(12)) r.cache_control = Chance(50) ? "bypass" : "refresh";
    const int size = int(r.ids.size());
    if (Chance(20)) r.shared_prefix_tokens = Pick(size + 1);
    std::set<int> breakpoints;
    if (Chance(40)) for (int i = 1 + Pick(4); i > 0; --i) breakpoints.insert(1 + Pick(size));
    r.cache_breakpoints.assign(breakpoints.begin(), breakpoints.end());
    return Tenanted(r);
  }
  static size_t Boundary(const ServeRequest& r) {
    return r.sampling.penalty_prompt < 0 ? r.ids.size() : size_t(r.sampling.penalty_prompt);
  }
  // The rest of a paused request, as the server resumes it (payload.rs with_resumed_tokens).
  static ServeRequest Rest(const Job& job) {
    ServeRequest r = job.request;
    r.ids.insert(r.ids.end(), job.output.begin(), job.output.end());
    r.max_tokens -= int(job.output.size());
    r.pause_at = 0;
    r.sampling.penalty_prompt = int(job.prompt);
    r.in_thinking = job.model.phase == sampling::Phase::Thinking;
    r.in_tool_call = job.model.phase == sampling::Phase::ToolCall;
    if (r.think_moe_top_k && job.request.in_thinking && !r.in_thinking) {
      const auto end = std::find(job.output.begin(), job.output.end(), kEndThink);
      r.think_moe_end = int(job.request.ids.size()) + int(end - job.output.begin());
    }
    return Tenanted(r);
  }

  // ---- Commands ----
  void Command() {
    ++totals_.steps;
    if (!Some(AtFork, true).empty() && Chance(60)) return Fork();
    switch (Pick(20)) {
      case 0: case 1: case 2: return New();
      case 3: return Resume();
      case 4: return Chance(60) ? Refuse() : Misuse();
      case 5: return Chance(40) ? Cancel() : Fork();
      case 6: return Chance(50) ? Maintain() : Continue();
      case 7: case 8: return Continue();
      case 9: case 10: case 11: case 12: return Prefill();
      default: return Decode();
    }
  }
  template <class Keep>
  std::vector<uint64_t> Some(Keep&& keep, bool all = false) {
    std::vector<uint64_t> ids;
    for (const auto& [id, job] : live_) if (keep(job) && (all || Chance(70))) ids.push_back(id);
    std::shuffle(ids.begin(), ids.end(), rng_);
    return ids;
  }
  static bool Prefilling(const Job& job) { return job.output.empty(); }
  static bool AtFork(const Job& job) { return job.children > 0 && job.output.size() == 1 && !job.held; }
  static bool Decoding(const Job& job) { return !job.output.empty() && !job.held; }

  // Returns false when the pool has no room. The session is then as it was.
  bool Open(ServeRequest r, Model model, size_t prompt, BatchFork fork = {}) {
    const uint64_t id = ++last_id_;
    const auto before = Leases();
    const bool deferred = fork.children || Chance(85);
    // The first event of an open that is not deferred is already a token, so the job is there first.
    Job job{r, std::move(model), prompt, {}, Record(r), id, false, false, fork.children};
    live_.emplace(id, std::move(job));
    std::vector<BatchEvent> events;
    try {
      events = session_.Open(id, r, deferred, fork);
    } catch (const RecoverableOpenError& error) {
      live_.erase(id);
      const std::string text = error.what();
      CHECK(text.starts_with("kv_pool_busy") || text == "request exceeds unified KV pool capacity");
      // A pool without a lease serves every prompt that fits it.
      CHECK(!live_.empty() || KvPagePool::PagesForTokens(r.ids.size()) > pool_->Pool().MaxTotalPages());
      CHECK(Leases() == before);
      ++totals_.busy;
      return false;
    }
    ++totals_.opens;
    if (!deferred) return Note(events), true;
    CHECK(events.size() == 1 && events[0].request_id == id && events[0].prompt_tokens == r.ids.size());
    CheckHit(r, events[0].cached_tokens, live_.at(id).record, fork);
    Digest(id), Digest(disk_ ? 0 : events[0].cached_tokens);
    return true;
  }
  void New() {
    if (live_.size() >= size_t(slots_)) return;
    const ServeRequest r = Fresh();
    Open(r, Model(r), r.ids.size(), {.children = Chance(30) ? 1 + Pick(3) : 0});
  }
  // A sibling of any live request. The session forks it only at the donor's prompt end; else it is an ordinary open.
  void Fork() {
    if (live_.size() >= size_t(slots_) || live_.empty()) return;
    auto donors = Some(AtFork, true);
    if (donors.empty()) donors = Some([](const Job&) { return true; }, true);
    const Job& donor = live_.at(donors[0]);
    ServeRequest r = donor.request;
    r.sampling.seed += 1 + uint64_t(Pick(50));
    if (Chance(10)) r.spec = r.spec ? 0 : 3;
    if (Chance(5)) r.ids.push_back(Pick(kIds)), r = Tenanted(r);
    Open(r, Model(r), Boundary(r), {.from = donors[0]});
  }
  void Resume() {
    if (waiting_.empty() || live_.size() >= size_t(slots_)) return;
    Waiting next = std::move(waiting_.front());
    waiting_.erase(waiting_.begin());
    const bool fits = KvPagePool::PagesForTokens(next.request.ids.size()) <= pool_->Pool().MaxTotalPages();
    if (Open(next.request, next.model, next.prompt)) ++totals_.resumes;
    else if (fits) waiting_.insert(waiting_.begin(), std::move(next));
  }
  void Prefill() {
    const auto ids = Some(Prefilling);
    if (ids.empty()) return;
    const auto peers = Some(Decoding);
    if (ids.size() > 1 && Chance(60)) return Note(session_.PrefillBatch(ids));
    if (peers.empty() || Chance(40)) return Note(session_.Prefill(ids[0]));
    Note(session_.Prefill(ids[0], peers, 4, [this](std::vector<BatchEvent> events) { Note(events); }));
  }
  void Decode(bool all = false) {
    const auto ids = Some(Decoding, all);
    if (ids.empty()) return Prefill();
    if (Chance(35)) return Note(session_.Step(ids));
    if (Chance(50)) return Note(session_.VerifyStep(ids));
    for (const uint64_t id : ids) {
      if (!live_.contains(id)) continue;  // a peer's rows took its pages
      Note(live_.at(id).request.spec > 0 && live_.at(id).request.max_tokens > 1 ? session_.SpecStep(id) : session_.Step({id}));
    }
  }
  // A held request goes on: to its limit, or with a longer prompt.
  void Continue() {
    const auto ids = Some([](const Job& job) { return job.held; }, true);
    if (ids.empty()) return Decode();
    Job& job = live_.at(ids[0]);
    if (Chance(25)) {
      session_.ReleaseHold(ids[0]);
      job.held = false, job.request.pause_at = 0;
      return;
    }
    ServeRequest r = Longer(job);
    // The rows of a routed thought that the model closed itself have two routes, and no request names both.
    const bool mixed = r.think_moe_top_k && job.request.in_thinking && job.model.phase != sampling::Phase::Thinking;
    const auto before = Leases();
    std::vector<BatchEvent> events;
    try {
      events = session_.Append(ids[0], r);
    } catch (const RecoverableOpenError& error) {
      CHECK(std::string(error.what()).starts_with(mixed ? "append cannot change the" : "kv_pool_busy"));
      CHECK(Leases() == before && !session_.Poisoned());
      ++totals_.refused_appends;
      session_.ReleaseHold(ids[0]);
      job.held = false, job.request.pause_at = 0;
      return;
    }
    CHECK(!mixed && events.size() == 1 && events[0].cached_tokens == job.request.ids.size() + job.output.size() - 1);
    ++totals_.appends;
    const uint64_t admitted = job.admitted;
    job = Job{r, Model(r), Boundary(r), {}, Record(r), admitted, false, false, 0};
  }
  ServeRequest Longer(const Job& job) {
    ServeRequest r = job.request;
    r.ids.insert(r.ids.end(), job.output.begin(), job.output.end());
    r.max_tokens = 1 + Pick(40), r.pause_at = 0;
    if (r.max_tokens > 1 && Chance(30)) r.pause_at = 1 + Pick(r.max_tokens - 1);
    if (Chance(50)) r.sampling = Draws(Chance(35));
    r.sampling.penalty_prompt = Chance(50) ? int(job.prompt) : -1;
    if (job.model.phase == sampling::Phase::Thinking && Chance(60)) {  // the server closes the thought
      r.in_thinking = false;
      if (r.think_moe_top_k) r.think_moe_end = int(r.ids.size());
      r.ids.push_back(kEndThink);
    } else if (!r.think_moe_top_k) {
      r.in_thinking = job.model.phase == sampling::Phase::Thinking;
      r.in_tool_call = job.model.phase == sampling::Phase::ToolCall;
    }
    for (int more = 1 + Pick(Chance(20) ? 90 : 6); more > 0; --more) r.ids.push_back(Pick(kIds));
    return Tenanted(r);
  }
  void Cancel() {
    if (live_.empty()) return;
    const auto ids = Some([](const Job&) { return true; }, true);
    totals_.prefill_cancels += Prefilling(live_.at(ids[0]));
    Digest(ids[0]);
    session_.Close(ids[0]);
    live_.erase(ids[0]);
  }
  void Maintain() {
    session_.TickMaintenance();
    if (Chance(30)) (void)session_.KvPoolReleaseJson(uint32_t(1 + Pick(2)));
    if (Chance(30)) (void)pool_->ShrinkTailSegmentNow(false);
  }

  // ---- Faults ----
  template <class Error, class F>
  void Throws(F&& f) {
    try {
      f();
    } catch (const Error&) {
      ++totals_.invalid;
      return;
    }
    CHECK(!"the command was accepted");
  }
  // A request line that no engine can run changes nothing.
  void Refuse() {
    if (live_.size() >= size_t(slots_)) return;
    ServeRequest r = Fresh();
    int& any = r.ids[size_t(Pick(int(r.ids.size())))];
    switch (Pick(9)) {
      case 0: any = kVocab + Pick(3); break;
      case 1: any = -1 - Pick(3); break;
      case 2: r.stop_ids = {1, kVocab}; break;
      case 3: r.stop_ids = {-1}; break;
      case 4: r.max_tokens = kContext + 1; break;
      case 5: r.sampling.temperature = -1; break;
      case 6: r.pause_at = r.max_tokens; break;
      case 7: r.think_end_id = kVocab; break;
      default: r.ids.clear(); break;
    }
    const auto before = Leases();
    const long rows = engine_.rows_run;
    Throws<RecoverableOpenError>([&] { session_.Open(last_id_ + 1, r, true); });
    CHECK(Leases() == before && rows == engine_.rows_run && !session_.Poisoned());
  }
  // Commands that name a wrong request or a request in another phase.
  void Misuse() {
    const long rows = engine_.rows_run;
    const uint64_t unknown = last_id_ + 100;
    Throws<std::invalid_argument>([&] { session_.Close(unknown); });
    Throws<std::invalid_argument>([&] { session_.Step({unknown}); });
    Throws<std::invalid_argument>([&] { session_.Prefill(unknown); });
    for (const auto& [id, job] : live_) {
      Throws<std::invalid_argument>([&] { session_.Open(id, job.request, true); });
      Throws<std::invalid_argument>([&] { session_.Step({id, id}); });
      if (Prefilling(job)) Throws<std::invalid_argument>([&] { session_.VerifyStep({id}); });
      else Throws<std::invalid_argument>([&] { session_.Prefill(id); });
      if (job.held) Throws<std::invalid_argument>([&] { session_.Step({id}); });
      else Throws<std::invalid_argument>([&] { session_.ReleaseHold(id); });
    }
    CHECK(rows == engine_.rows_run && !session_.Poisoned());
  }
  // The engine returns an ID outside the vocabulary or a logits row that is not a number. A row that a draw reads stops
  // the session, and every later command refuses. A pass whose bad values nobody reads changes no token.
  void Inject() {
    if (Some(Decoding, true).empty()) return;
    engine_.fault = Chance(50) ? Fault::BadToken : Fault::NanLogits;
    try {
      Decode();
    } catch (const std::exception&) {
      CHECK(session_.Poisoned());
    }
    engine_.fault = Fault::None;
    if (!session_.Poisoned()) return void(++totals_.survived);
    ++totals_.poisoned;
    const uint64_t id = live_.begin()->first;
    Throws<std::runtime_error>([&] { session_.Step({id}); });
    Throws<std::runtime_error>([&] { session_.Close(id); });
    Throws<std::runtime_error>([&] { session_.Open(last_id_ + 1, Request(1), true); });
  }

  // ---- Checks ----
  void Digest(uint64_t value) { digest_ = Mix(digest_, uint32_t(value)); }
  std::array<size_t, 4> Leases() const {
    return {session_.Active(), pool_->Pool().ActiveSequenceCount(), pool_->Pool().Counts().active_unique_pages,
            drafts_.states.size()};
  }
  // The rows of an "auto" request can serve later prompts of its tenant.
  size_t Record(const ServeRequest& r) {
    if (r.cache_control != "auto") return SIZE_MAX;
    written_[r.tenant].push_back(r.ids);
    return written_[r.tenant].size() - 1;
  }
  void CheckHit(const ServeRequest& r, size_t cached, size_t record, BatchFork fork) {
    if (!cached) return;
    CHECK(r.cache_control == "auto");
    CHECK(fork.from ? cached <= r.ids.size() : cached < r.ids.size() && cached % kKvPageTokens == 0);
    size_t longest = 0;
    const auto& rows = written_.at(r.tenant);
    for (size_t i = 0; i < rows.size(); ++i) if (i != record) longest = std::max(longest, CommonTokens(rows[i], r.ids));
    CHECK(cached <= longest);
    ++(cached == r.ids.size() ? totals_.forks : totals_.hits);
  }
  void Token(Job& job, const BatchEvent& event) {
    const int token = *event.token;
    CHECK(!job.held && !job.ending);
    if (token != job.model.Expect())
      std::fprintf(stderr, "request %llu: token %zu is %d, not %d (prompt %zu, spec %d, experts %d, thinking %d, end %d, %s)\n",
                   static_cast<unsigned long long>(event.request_id), job.output.size(), token, job.model.Expect(),
                   job.request.ids.size(), job.request.spec, job.request.think_moe_top_k, int(job.request.in_thinking),
                   job.request.think_moe_end, job.request.cache_control.c_str());
    CHECK(token == job.model.Expect());
    const auto phase = job.model.phase;
    job.model.Take(token);
    job.output.push_back(token);
    if (job.record != SIZE_MAX) written_.at(job.request.tenant)[job.record].push_back(token);
    totals_.phase_changes += job.model.phase != phase;
    ++totals_.tokens;
    const bool stop = std::ranges::find(job.request.stop_ids, token) != job.request.stop_ids.end();
    CHECK(event.stopped == stop && event.completion_tokens == job.output.size());
    job.ending = stop || job.output.size() == size_t(job.request.max_tokens);
  }
  void Note(const std::vector<BatchEvent>& events) {
    if (trace) std::fprintf(stderr, "events of one pass:\n");
    for (const BatchEvent& event : events) {
      const uint64_t id = event.request_id;
      if (trace)
        std::fprintf(stderr, "%zu live: request %lu token %d%s%s%s %s\n", live_.size(), static_cast<unsigned long>(id),
                     event.token.value_or(-1), event.held ? " held" : "", event.done ? " done" : "",
                     event.pool_limit ? " limit" : "", event.pause_reason.c_str());
      CHECK(!event.error && live_.contains(id));
      Job& job = live_.at(id);
      Digest(id), Digest(uint64_t(event.done) | uint64_t(event.held) << 1 | uint64_t(event.paused) << 2);
      if (event.token) Token(job, event), Digest(uint64_t(*event.token));
      if (event.held) {
        CHECK(job.request.pause_at && job.output.size() == size_t(job.request.pause_at) && !job.ending);
        job.held = true, ++totals_.holds;
      }
      if (event.paused) Paused(id, event);
      if (event.done) {
        CHECK(job.ending != event.pool_limit && event.completion_tokens == job.output.size());
        CHECK(!event.pool_limit || live_.size() == 1 || OutgrewPool(job));
        totals_.limits += event.pool_limit;
        ServeRequest turn = job.request;
        turn.ids.insert(turn.ids.end(), job.output.begin(), job.output.end());
        if (turns_.size() < 12) turns_.push_back(std::move(turn));
        live_.erase(id);
      }
    }
    for (const auto& [id, job] : live_) {
      CHECK(!job.ending);
      CHECK(job.held || !job.request.pause_at || job.output.size() < size_t(job.request.pause_at));
    }
  }
  // The full pool cannot hold the rows of the request: each token but the newest one.
  bool OutgrewPool(const Job& job) const {
    const size_t rows = job.request.ids.size() + job.output.size() - 1;
    return KvPagePool::PagesForTokens(rows) > pool_->Pool().MaxTotalPages();
  }
  // A full pool pauses the newest request. The requests that end in a pass leave first, so their pages serve the others.
  void Paused(uint64_t id, const BatchEvent& event) {
    const Job& job = live_.at(id);
    CHECK(event.pause_reason == "kv_pool_lifo" && live_.size() > 1);
    for (const auto& [other, peer] : live_) CHECK(other == id || peer.admitted < job.admitted);
    ++totals_.pauses, totals_.paused_prefills += Prefilling(job);
    waiting_.push_back({Rest(job), job.model, job.prompt});
    live_.erase(id);
  }
  void Check() {
    if (session_.Poisoned() || replay_) return;  // the first run of the seed made these checks
    pool_->Pool().CheckInvariants();
    const auto counts = pool_->Pool().Counts();
    CHECK(counts.Conserved() && counts.total_pages == slab_.segments.size() * slab_.per_segment);
    CHECK(session_.Active() == live_.size() && pool_->Pool().ActiveSequenceCount() == live_.size());
    size_t slots = 0, speculative = 0;
    for (int slot = 0; slot < slots_; ++slot) slots += pool_->SlotActive(slot);
    CHECK(slots == live_.size());
    for (const auto& [id, job] : live_) {
      const bool spec = job.request.spec > 0 && job.request.max_tokens > 1;
      speculative += spec;
      if (!spec) continue;
      const auto& state = drafts_.states.at(id);
      if (job.output.size() < 2) continue;  // the prompt end runs with the next command
      CHECK(state.phase == job.model.phase && state.position == job.model.position);
      CHECK(Fingerprint(state.history, job.request) == Fingerprint(job.model.history, job.request));
    }
    CHECK(drafts_.states.size() == speculative);
  }
  void Drain() {
    for (int i = 0; !live_.empty() || !waiting_.empty(); ++i) {
      CHECK(i < 20000);
      if (live_.empty() || Chance(10)) Resume();
      if (Chance(30) || Some(Decoding, true).empty()) {
        if (!Some(Prefilling, true).empty()) Prefill();
        else if (!live_.empty()) Continue();
      } else {
        Decode(true);
      }
      Check();
    }
  }
  void CheckIdle() {
    Check();
    CHECK((Leases() == std::array<size_t, 4>{}));
    pool_->TickMaintenance();
    if (!disk_) CHECK(pool_->Pool().Counts().spilling_pages == 0);
    // Every slot is free again, and the pool still serves a prompt on each of them.
    waiting_.clear();
    const ServeRequest probe = [] { auto r = Request(3, 2); r.ids = {3, 1, 4}; return r; }();
    const int fits = std::min(slots_, int(pool_->Pool().MaxTotalPages()));
    for (int i = 0; i < fits; ++i) CHECK(Open(probe, Model(probe), 3));
    while (!live_.empty()) Prefill(), Decode(true);
    CHECK((Leases() == std::array<size_t, 4>{}));
  }

  std::mt19937_64 rng_;
  Totals& totals_;
  bool disk_, replay_;
  int slots_;
  Slab slab_;
  std::unique_ptr<QsaUnifiedKvController> pool_;
  Engine engine_;
  Drafts drafts_{engine_, std::mt19937(uint32_t(rng_())), {}};
  BatchSession<Engine> session_;
  std::array<std::vector<int>, 2> bases_;
  std::map<uint64_t, Job> live_;
  std::vector<Waiting> waiting_;
  std::vector<ServeRequest> turns_;
  std::map<StateTenant, std::vector<std::vector<int>>> written_;
  uint64_t last_id_ = 0;
  uint32_t digest_ = kSeed;
};

void RunSeed(uint64_t seed, Totals& totals) {
  current_seed = seed;
  // One case in 64 also writes cold pages to a disk tier. Its writer thread can change a later hit, not a token.
  if (seed % 64 == 63) {
    std::string path = (std::filesystem::temp_directory_path() / "serve-protocol-fuzz-XXXXXX").string();
    CHECK(mkdtemp(path.data()));
    Case(seed, totals, path).Run();
    std::filesystem::remove_all(path);
    return;
  }
  const uint32_t first = Case(seed, totals).Run();
  Totals again;
  CHECK(Case(seed, again, {}, /*replay=*/true).Run() == first);
}

// Each case owns its session, its pool and its random numbers, so the workers share nothing.
Totals RunSeeds(uint64_t seeds) {
  std::vector<Totals> parts(std::clamp(std::thread::hardware_concurrency(), 1u, 4u));
  std::vector<std::thread> workers;
  for (size_t w = 0; w < parts.size(); ++w)
    workers.emplace_back([&, w] { for (uint64_t seed = w; seed < seeds; seed += parts.size()) RunSeed(seed, parts[w]); });
  for (auto& worker : workers) worker.join();
  Totals sum;
  for (const Totals& part : parts) sum += part;
  return sum;
}

void Print(const Totals& t) {
  std::printf("steps %ld, tokens %ld, opens %ld, busy %ld, hits %ld, forks %ld, drafts +%ld -%ld\n", t.steps, t.tokens,
              t.opens, t.busy, t.hits, t.forks, t.accepted, t.rejected);
  std::printf("pauses %ld (%ld in prefill), resumes %ld, pool limits %ld, holds %ld, appends %ld (%ld refused)\n", t.pauses,
              t.paused_prefills, t.resumes, t.limits, t.holds, t.appends, t.refused_appends);
  std::printf("phase changes %ld, prefill cancels %ld, refused commands %ld, faults %ld (%ld unread), rollbacks %ld\n",
              t.phase_changes, t.prefill_cancels, t.invalid, t.poisoned, t.survived, t.rollbacks);
  std::printf("checkpoints from a cut inside a launch %ld\n", t.cuts);
}
}  // namespace

int main(int argc, char** argv) {
  Totals totals;
  if (argc > 1) {
    trace = true;
    RunSeed(std::strtoull(argv[1], nullptr, 10), totals);
    return Print(totals), 0;
  }
  const char* const text = std::getenv("CRUCIBLE_FUZZ_SEEDS");
  const uint64_t seeds = text ? std::strtoull(text, nullptr, 10) : kDefaultSeeds;
  totals = RunSeeds(seeds);
  Print(totals);
  std::fflush(stdout);
  // The generator must keep reaching each part of the protocol.
  if (seeds >= kDefaultSeeds)
    for (const long reached : {totals.hits, totals.forks, totals.pauses, totals.paused_prefills, totals.resumes, totals.limits,
                               totals.appends, totals.refused_appends, totals.poisoned, totals.rollbacks,
                               totals.prefill_cancels, totals.busy, totals.cuts})
      CHECK(reached >= 3);
  std::printf("PASS %llu seeds\n", static_cast<unsigned long long>(seeds));
  return 0;
}
