// Replays the traces of samplingPhaseConstraint.qnt on the production headers. Each trace runs on six lanes. A lane has its
// own Phases cursor, PenaltyHistory and Constraint, and it takes the tokens of a pass through another production path. All
// lanes must agree with the model after each step. A difference prints MISMATCH and exits with 42.
#include <engine/ffi/deepseekv41_sampling.h>
#include <engine/runtime/constraint_forced.h>
#include <engine/runtime/draft_stop.h>
#include <engine/runtime/head_support.h>

#include <unistd.h>

#include <csignal>
#include <iostream>
#include <map>
#include <random>
#include <sstream>

namespace {
using namespace crucible;
using sampling::Options;
using sampling::PenaltyHistory;
using sampling::Phase;
using sampling::PhaseState;
using sampling::Phases;

// The tokens of the model, in the same order. The IDs are in different words of a mask.
enum Token { kNone, kEos, kThinkStart, kThinkEnd, kCallStart, kCallEnd, kArgument, kTextA, kTextB, kTokens };
constexpr int kIds[kTokens] = {-1, 2, 34, 35, 40, 41, 64, 70, 95};
constexpr int kVocab = 100;
constexpr float kFiller = -50.f;  // an ID that the model does not have never wins
constexpr int kNativeRouter = 12, kThinkRouter = 4, kMaxDrafts = 2;
enum Family { kPlain, kLong, kArmed, kReason, kOptional, kCalls, kFirst, kAnswer, kBoth, kObject };
enum Action { kInit, kPropose, kVerify, kEmit, kCloseThought };
enum Mode { kIdle, kVerifying, kEmitting, kDone };
enum GrammarPhase { kPending, kThink, kArmedPhase, kInCall };
enum Lane { kGreedy, kDevice, kSampled, kHead, kCompact, kSerial, kLanes };
constexpr const char* kLaneNames[kLanes] = {"greedy", "device", "sampled", "head", "compact", "serial"};

std::string where;
[[noreturn]] void Mismatch(const std::string& field) {
  std::cerr << "MISMATCH " << where << ": " << field << std::endl;
  std::_Exit(42);
}
void Expect(bool ok, const std::string& field) {
  if (!ok) Mismatch(field);
}
std::vector<int> Ids(const std::vector<int>& tokens) {
  std::vector<int> ids;
  for (const int t : tokens) ids.push_back(kIds[t]);
  return ids;
}

// The grammars of the model (follow in samplingPhaseConstraint.qnt).
constexpr int kRefused = -1, kTerminated = 9;
int Follow(Family family, int s, int t) {
  if (family == kArmed || family == kReason || family == kOptional || family == kObject) {
    if (s == 0) return t == kTextA ? 1 : kRefused;
    if (s == 1) return t == kTextA ? 2 : t == kTextB ? 3 : t == kArgument ? 4 : kRefused;
    if (s == 2) return t == kTextB ? 3 : kRefused;
    return s == 3 && t == kEos ? kTerminated : kRefused;
  }
  if (family == kAnswer) {
    if (s == 0) return t == kTextB ? 1 : t == kCallStart || t == kArgument || t == kTextA ? 0 : kRefused;
    return s == 1 && t == kEos ? kTerminated : s == 1 && t == kTextA ? 0 : kRefused;
  }
  if (s == 0) return t == kCallStart ? 1 : t == kArgument || t == kTextA || t == kTextB ? 0 : t == kEos ? kTerminated : kRefused;
  if (s == 1) return t == kArgument ? 2 : kRefused;
  if (s == 2) return t == kArgument ? 3 : t == kCallEnd ? 0 : kRefused;
  return s == 3 && t == kCallEnd ? 0 : kRefused;
}
class TableGrammar final : public GrammarState {
 public:
  explicit TableGrammar(Family family) : family_(family) {}
  bool Accept(int id) override {
    const auto at = std::find(kIds + 1, kIds + kTokens, id);
    const int to = at == kIds + kTokens || Terminated() ? kRefused : Follow(family_, states_.back(), int(at - kIds));
    if (to != kRefused) states_.push_back(to);
    return to != kRefused;
  }
  void Rollback(int tokens) override {
    Expect(tokens >= 0 && tokens <= kConstraintRollback, "a rollback past the window of the grammar");
    Expect(size_t(tokens) < states_.size(), "a rollback of tokens that the grammar does not have");
    states_.resize(states_.size() - size_t(tokens));
  }
  void FillMask(std::span<uint32_t> words) override {
    for (int t = 1; t < kTokens; ++t)
      if (Follow(family_, states_.back(), t) != kRefused) words[size_t(kIds[t]) / 32] |= 1u << (kIds[t] % 32);
  }
  bool Terminated() const override { return states_.back() == kTerminated; }

 private:
  Family family_;
  std::vector<int> states_{0};
};

// The configurations of the model (config in samplingPhaseConstraint.qnt).
struct Setup {
  Family family = kPlain;
  bool grammar = false, think = true, optional = false, calls = false, routed = true, tool = true, ends = true;
  bool text = false;
  int first = 0, limit = 5;
  std::vector<int> open{kCallStart}, close{kCallEnd};
};
Setup Config(int family) {
  Setup k;
  k.family = Family(family);
  k.grammar = family >= kArmed;
  if (family == kPlain || family == kBoth || family == kObject) k.limit = 4;
  if (family == kLong) k.open = {kTextA, kTextA, kTextB}, k.close = {kTextB, kTextA}, k.limit = 6;
  if (family == kArmed) k.think = k.routed = false;
  if (family == kReason) k.first = kIds[kArgument];
  if (family == kReason || family == kOptional || family == kAnswer || family == kObject) k.tool = k.ends = false;
  if (family == kOptional || family == kFirst) k.optional = true;
  if (family == kFirst) k.routed = false;
  if (family == kCalls || family == kFirst || family == kBoth || family == kObject) k.calls = true;
  k.text = family == kAnswer || family == kBoth;
  return k;
}
// The think start of these is in the prompt, and the constraint can open a new thought. The prompt token goes through Accept.
bool ThoughtInPrompt(const Setup& k) { return k.calls && !k.optional; }

std::unique_ptr<Constraint> NewConstraint(const Setup& k, bool answering) {
  std::shared_ptr<std::vector<uint32_t>> text;
  if (k.text) {
    text = std::make_shared<std::vector<uint32_t>>((kVocab + 31) / 32, 0u);
    for (const int t : {kArgument, kTextA, kTextB}) (*text)[size_t(kIds[t]) / 32] |= 1u << (kIds[t] % 32);
  }
  const bool reasoning = k.think && !answering;
  auto c = std::make_unique<Constraint>(std::make_unique<TableGrammar>(k.family), kVocab, kIds[kEos], reasoning,
                                        kIds[kThinkEnd], k.optional || k.calls ? kIds[kThinkStart] : -1, k.first, text);
  if (k.calls) c->OnlyCalls(kIds[kCallStart], [family = k.family] { return std::make_unique<TableGrammar>(family); });
  if (reasoning && ThoughtInPrompt(k)) Expect(c->Accept(kIds[kThinkStart]), "the think start of the prompt");
  return c;
}

Options Penalties(int presence, int frequency, bool halve, bool dry, bool sampled) {
  Options o;
  o.presence_penalty = presence;
  o.frequency_penalty = frequency;
  o.repetition_penalty = halve ? 2 : 1;
  o.dry_multiplier = dry ? 10 : 0;
  o.dry_base = 2;
  o.dry_allowed_length = 1;
  if (sampled) o.temperature = 1, o.top_k = 1;  // the keyed draw of one candidate
  return o;
}

struct Expected {
  int step = 0, action = 0, family = 0, planner = 0, want = 0, counted = 0, mode = 0, phase = 0, match = 0, prompt = 0;
  std::vector<int> asked, said, out, seq;
  int grammar = 0, kinds = 0, tokens = 0, ended = 0, dead = 0, legal = 0;
  std::vector<int> drafts, masks, verified;
};

// One production path with its own state.
struct Runner {
  Setup k;
  Lane lane;
  bool answering = false;
  std::vector<int> prompt{kIds[kTextB]}, ids = prompt;  // prompt: the request's IDs. ids: with the emitted tokens
  size_t counted = prompt.size();  // the penalties and the constraint count the IDs from here on as output
  std::unique_ptr<Constraint> grammar;
  ffi::OpenRequest request;
  ffi::deepseekv41::Dsv41Sampler sampler;  // base options, phase cursor and penalty history
  std::vector<int> drafts;
  std::vector<ConstraintRow> masks;

  Runner(const Setup& setup, Lane l) : k(setup), lane(l) {
    if (k.grammar) grammar = NewConstraint(k, false);
    Phases& p = request.phases;
    const bool sampled = lane == kSampled || lane == kHead || lane == kCompact || (lane == kSerial && k.family % 2);
    const bool plain_output = k.family == kAnswer, plain_thought = k.family == kReason || k.family == kLong;
    const Options output = plain_output ? Penalties(0, 0, false, false, sampled) : Penalties(2, 1, true, false, sampled);
    p.thinking_sampling = Penalties(0, 0, false, !plain_thought, sampled);
    if (k.tool) p.tool_sampling = Penalties(0, 0, false, false, sampled);
    Options base = output;
    if (sampled) p.output_sampling = output, base = Penalties(1, 0, false, true, true);  // the base is then never active
    p.think_end_id = kIds[kThinkEnd];
    p.in_thinking = k.think;
    if (k.open.size() > 1) p.tool_start_ids = Ids(k.open), p.tool_end_ids = Ids(k.close);
    else p.tool_start_id = kIds[k.open[0]], p.tool_end_id = kIds[k.close[0]];
    p.tool_start_closes_thinking = p.think_end_closes_tool = k.ends;
    if (!k.tool) p.think_end_closes_tool = true;
    p.think_moe_top_k = k.routed ? kThinkRouter : 0;
    Expect(p.Error(kVocab, 32, true).empty(), "the phase settings: " + p.Error(kVocab, 32, true));
    request.ids = prompt;
    sampler = ffi::deepseekv41::Dsv41Sampler(request, base, kVocab);
  }
  const Phases& Rules() const { return request.phases; }
  // The multi-token delimiters have only the serial sampler: the batch sessions refuse them (batch_session_validate.h).
  bool Batched() const { return lane != kSerial && k.family != kLong; }
  std::string Name(const std::string& field) const { return std::string(kLaneNames[lane]) + " " + field; }

  void Propose(const Expected& e);
  void Pass(const Expected& e, const std::vector<int>& wants);
  void Emit(const Expected& e, const std::vector<int>& wants);
  void CloseThought(const Expected& e);
  void Check(const Expected& e);
  void CheckHistory(std::span<const int> output, const std::string& at);
  void CheckConstraint(const Expected& e);
  void Commit(int id);
};

std::vector<float> Row(int want) {
  std::vector<float> row(kVocab, kFiller);
  for (int t = 1; t < kTokens; ++t) row[size_t(kIds[t])] = t == want ? 13.5f : 0.5f + float(t) / 2;
  return row;
}

std::vector<uint32_t> Mask(Constraint& c) {
  std::vector<uint32_t> mask;
  c.FillMask(mask);
  return mask;
}
int ModelBits(std::span<const uint32_t> mask) {
  int bits = 0;
  for (int t = 1; t < kTokens; ++t) bits |= int(MaskAllows(mask, kIds[t])) << t;
  return bits;
}

// The steps of BatchSpecDecoderT::Propose and PlanTargetsWithContext on these headers. Without the planner: the steps of
// the backends that have only CutDrafts.
void Runner::Propose(const Expected& e) {
  drafts = Ids(e.asked);
  masks.clear();
  const std::vector<int> stops{kIds[kEos]};
  const int room = std::min(kMaxDrafts, DraftRoom(size_t(k.limit) - (ids.size() - prompt.size())));
  if (Batched() || k.family == kLong) {
    TrimDrafts(drafts, stops, room);
    std::vector<int> buckets(drafts.size(), 1);
    Rules().LimitDrafts(drafts, sampler.Phase(), kNativeRouter, buckets);
    Expect(buckets.size() == drafts.size(), Name("one margin bucket for each draft"));
  } else {
    drafts.clear();
  }
  if (grammar && Batched()) {
    if (grammar->Free() || !e.planner) {
      CutDrafts(*grammar, drafts);
    } else {
      masks = PlanConstraint(*grammar, drafts, room, stops, lane == kDevice ? LegalRow(*grammar) : ConstraintRow{});
      std::vector<int> buckets;
      Rules().LimitDrafts(drafts, sampler.Phase(), kNativeRouter, buckets);
      masks.resize(drafts.size() + 1);
    }
  }
  if (!Batched() && k.family != kLong) return;
  Expect(drafts == Ids(e.drafts), Name("drafts"));
  Expect(masks.size() == e.masks.size(), Name("planned rows"));
  for (size_t r = 0; r < masks.size(); ++r) {
    Expect(ModelBits(masks[r].mask) == e.masks[r], Name("mask of row " + std::to_string(r)));
    int legal = 0;
    for (const uint32_t word : masks[r].mask) legal += std::popcount(word);
    Expect(int(masks[r].ids.size()) == legal, Name("legal IDs of row " + std::to_string(r)));
    for (const int id : masks[r].ids) Expect(MaskAllows(masks[r].mask, id), Name("a legal ID outside the mask"));
  }
}

// One verify pass. Each row callback also compares the options and the history that the row sees.
void Runner::Pass(const Expected& e, const std::vector<int>& wants) {
  if (!Batched()) return;
  const Options& base = sampler.base;
  std::vector<int> input{prompt.back()};
  input.insert(input.end(), drafts.begin(), drafts.end());
  std::vector<int> greedy;
  std::vector<std::vector<float>> rows;
  std::vector<float> all;
  for (size_t r = 0; r < input.size(); ++r) {
    const int want = r < wants.size() ? wants[r] : int(kTextA);
    rows.push_back(Row(want));
    greedy.push_back(kIds[want]);
    all.insert(all.end(), rows.back().begin(), rows.back().end());
  }
  const std::vector<int> before(ids.begin() + ptrdiff_t(prompt.size()), ids.end());
  const std::vector<int> verified = Ids(e.verified);
  const auto probe = [&](int row) {
    Expect(size_t(row) < verified.size(), Name("a row after the end of the pass"));
    std::vector<int> seen = before;
    seen.insert(seen.end(), verified.begin(), verified.begin() + row);
    CheckHistory(seen, "history of row " + std::to_string(row));
  };
  const auto copy_row = [&](int row) {
    probe(row);
    return rows[size_t(row)];
  };
  const bool full = lane == kGreedy || lane == kSampled;
  const std::span<const float> logits = full ? std::span<const float>(all) : std::span<const float>();
  const uint64_t next = ids.size();
  const Phase phase = sampler.Phase();
  std::vector<int> got;
  if (lane == kHead) {
    std::vector<sampling::HeadSupport> packets;
    for (const auto& row : rows) packets.push_back(sampling::ScreenHostHead(row, 1));
    got = sampling::MatchHeadRows(packets, input, greedy, kVocab, base, Rules(), phase, next, sampler.history, grammar.get(), copy_row);
  } else if (grammar) {
    // The rows that a device gives for a planned mask: nothing for a forced row, the legal values, or a packet.
    for (size_t r = 0; r < masks.size() && !full; ++r) {
      masks[r].skipped = masks[r].Forced();
      if (!masks[r].skipped && (r + ids.size()) % 2)
        for (const int id : masks[r].ids) masks[r].values.push_back(rows[r][size_t(id)]);
    }
    const auto compact = [&](int row, const Options& active) -> std::optional<int> {
      probe(row);
      if (masks.empty() || full) return std::nullopt;
      const auto& plan = masks[size_t(row)];
      if (plan.skipped || !plan.values.empty()) return DrawLegal(plan, active, sampler.history, next + uint64_t(row));
      if (!active.HostDraw() && MaskAllows(plan.mask, greedy[size_t(row)])) return greedy[size_t(row)];
      auto packet = std::make_unique<sampling::ShortlistPacket>();
      packet->cutoff = -std::numeric_limits<float>::infinity();
      for (const int id : plan.ids) packet->items[packet->count++] = {id, rows[size_t(row)][size_t(id)]};
      return sampling::DrawMaskedPacket(*packet, active, sampler.history, plan.mask, next + uint64_t(row));
    };
    got = AcceptRows(grammar.get(), input, greedy, base, next, logits, kVocab, copy_row, &sampler.history, Rules(), phase, compact);
  } else {
    std::vector<sampling::ShortlistPacket> packets(lane == kCompact ? rows.size() : 0);
    for (size_t r = 0; r < packets.size(); ++r) {
      packets[r].count = kTokens - 1;
      packets[r].invalid = 0;
      packets[r].cutoff = 1.f;
      for (int t = 1; t < kTokens; ++t) packets[r].items[t - 1] = {kIds[t], rows[r][size_t(kIds[t])]};
    }
    got = sampling::MatchAcceptPhased(std::span<const int>(input).subspan(1), greedy, base, Rules(), phase, next, logits, kVocab,
                                      copy_row, &sampler.history, lane == kDevice, packets);
  }
  Expect(got == verified, Name("verified tokens"));
  CheckHistory(before, "history after the pass");
  CheckConstraint(e);
}

void Runner::Commit(int id) {
  // The backend of an optional thought does this before the first Step (engine/ffi/nemochonk_backend.h:1315-1324).
  if (k.optional && ids.size() == prompt.size() && sampler.Phase() == Phase::Thinking && id != kIds[kThinkStart])
    sampler.state = {Phase::Output, 0};
  sampler.Commit(Rules(), id);
  ids.push_back(id);
}

void Runner::Emit(const Expected& e, const std::vector<int>& wants) {
  if (Batched()) {
    for (size_t i = ids.size() - prompt.size(); i < e.out.size(); ++i) Commit(kIds[e.out[i]]);
    return;
  }
  // No drafts: one draw for each token.
  for (const int want : wants) {
    auto row = Row(want);
    const size_t at = ids.size() - prompt.size();
    Expect(sampler.Draw(request, row, at, grammar.get()) == kIds[e.out[at]], Name("token " + std::to_string(at)));
    Commit(kIds[e.out[at]]);
  }
}

// BatchSession::Append with the end of the thought. Counted: the steps for a line with penalty_prompt and constraint_from.
// Else the history goes on, and the constraint starts at the answer.
void Runner::CloseThought(const Expected& e) {
  const std::vector<int> suffix{kIds[kThinkEnd]};
  k.limit -= int(ids.size() - prompt.size());
  ids.push_back(kIds[kThinkEnd]);
  prompt = request.ids = ids;
  answering = true;
  request.phases.in_thinking = false;
  if (e.counted) {
    Options base = sampler.base;
    base.penalty_prompt = int(counted);
    sampler = ffi::deepseekv41::Dsv41Sampler(request, base, kVocab);
  } else {
    counted = ids.size();
    sampler.history.PrepareExtend(suffix);
    sampler.history.ExtendPrompt(suffix);
    sampler.state = Rules().InitialState();
    const PenaltyHistory fresh = sampling::RequestPenalties(ids, sampler.base, Rules(), kVocab);
    Expect(std::ranges::equal(sampler.history.ListedTokens(), fresh.ListedTokens()), Name("listed tokens of the longer prompt"));
  }
  if (!k.grammar) return;
  grammar = NewConstraint(k, !e.counted);
  for (size_t i = counted; i < ids.size(); ++i) Expect(grammar->Accept(ids[i]), Name("a refused token of the closed thought"));
}

// The history equals a new one with the same output, also in the order that DRY reads.
void Runner::CheckHistory(std::span<const int> output, const std::string& at) {
  PenaltyHistory fresh(prompt, counted, kVocab);
  for (const int id : output) fresh.Add(id);
  const Options one = Penalties(0, 0, false, true, false);
  Options longer = one;
  longer.dry_allowed_length = 2;
  for (int t = 1; t < kTokens; ++t) {
    Expect(sampler.history.Count(kIds[t]) == fresh.Count(kIds[t]), Name(at + ": count"));
    Expect(sampler.history.InPrompt(kIds[t]) == fresh.InPrompt(kIds[t]), Name(at + ": prompt flag"));
  }
  // The options of the request come first and last, so that this check reads the DRY cache that the last pass left.
  for (const Options& o : {one, longer, one})
    for (int t = 1; t < kTokens; ++t)
      Expect(sampler.history.DryPenalty(kIds[t], o) == fresh.DryPenalty(kIds[t], o), Name(at + ": DRY penalty"));
}

void Runner::CheckConstraint(const Expected& e) {
  if (!grammar) return;
  auto& c = *grammar;
  Expect(c.DeadEnd() == bool(e.dead), Name("dead end"));
  Expect(c.Armed() == (e.grammar == kArmedPhase), Name("armed"));
  Expect(c.Free() == (e.grammar == kThink && !k.text && (k.calls || !k.first)), Name("free"));
  Expect(c.counts.tokens == e.tokens, Name("counted tokens"));
  Expect(c.Terminated() == bool(e.ended), Name("terminated"));
  const auto mask = Mask(c);
  Expect(ModelBits(mask) == e.legal, Name("mask"));
  for (int id = 0; id < kVocab; ++id) {
    const bool legal = MaskAllows(mask, id);
    Expect(c.Allows(id) == legal, Name("Allows of ID " + std::to_string(id)));
    Expect(c.WalkDrafts(std::vector<int>{id}) == int(legal), Name("Accept of ID " + std::to_string(id)));
    if (c.Free()) Expect(legal, Name("a refused token in a free thought"));
  }
  Expect(!c.Allows(-1) && !c.Allows(kVocab), Name("an ID outside the vocabulary"));
  Expect(Mask(c) == mask && c.counts.tokens == e.tokens, Name("the state after Allows"));
  if (e.dead) return;
  // Take all counted tokens back, then accept them again.
  std::vector<int> output(ids.begin() + ptrdiff_t(counted), ids.end());
  if (e.mode == kEmitting) for (const int t : e.verified) output.push_back(kIds[t]);
  Expect(int(output.size()) == e.kinds, Name("accepted tokens"));
  c.Rollback(e.kinds);
  auto fresh = NewConstraint(k, answering && e.said.empty());
  for (size_t i = 0; i <= output.size(); ++i) {
    Expect(Mask(c) == Mask(*fresh) && c.Armed() == fresh->Armed() && c.Free() == fresh->Free() &&
           c.Terminated() == fresh->Terminated() && c.counts.tokens == fresh->counts.tokens, Name("the state after a rollback"));
    if (i < output.size()) Expect(c.Accept(output[i]) && fresh->Accept(output[i]), Name("an emitted token that the grammar refuses"));
  }
}

void Runner::Check(const Expected& e) {
  Expect(int(sampler.state.phase) == e.phase && sampler.state.match_len == e.match, Name("phase cursor"));
  std::vector<int> output(ids.begin() + ptrdiff_t(prompt.size()), ids.end());
  Expect(output == Ids(e.out), Name("output"));
  if (e.mode == kIdle || e.mode == kDone) {
    Expect(std::vector<int>(ids.begin() + ptrdiff_t(counted), ids.end()) == Ids(e.seq), Name("counted output"));
    for (int t = 1; t < kTokens; ++t) Expect(sampler.history.InPrompt(kIds[t]) == bool(e.prompt >> t & 1), Name("prompt tokens"));
    CheckHistory(output, "history");
  }
  if (e.mode == kIdle || e.mode == kDone) CheckConstraint(e);
}

std::vector<int> List(std::istream& in) {
  size_t n = 0;
  in >> n;
  if (n > 64) throw std::runtime_error("bad list on the wire");
  std::vector<int> values(n);
  for (int& v : values) in >> v;
  return values;
}
Expected Parse(std::istream& in) {
  Expected e;
  in >> e.step >> e.action >> e.family;
  e.asked = List(in);
  in >> e.planner >> e.want >> e.counted >> e.mode;
  e.said = List(in);
  e.out = List(in);
  in >> e.phase >> e.match >> e.prompt;
  e.seq = List(in);
  in >> e.grammar >> e.kinds >> e.tokens >> e.ended >> e.dead >> e.legal;
  e.drafts = List(in);
  e.masks = List(in);
  e.verified = List(in);
  if (!in) throw std::runtime_error("bad line on the wire");
  return e;
}

// The real windows are longer than a trace: 32 tokens of rollback, 128 entries of history and 32 closed thought calls.
long LongRuns() {
  long steps = 0;
  for (const int family : {kCalls, kFirst, kAnswer, kBoth}) {
    const Setup k = Config(family);
    for (uint64_t seed = 0; seed < 12; ++seed) {
      where = "long run " + std::to_string(family) + "/" + std::to_string(seed);
      std::mt19937_64 random(seed * 9 + uint64_t(family));
      const auto pick = [&](size_t n) { return size_t(random() % n); };
      auto c = NewConstraint(k, false);
      std::vector<int> output;
      size_t window = 0;  // the tokens that a rollback can still take back
      while (output.size() < 260) {
        size_t taken = 0;
        for (size_t want = 1 + pick(kConstraintRollback); taken < want; ++taken) {
          const auto mask = Mask(*c);
          std::vector<int> legal;
          for (int t = kThinkStart; t < kTokens; ++t) if (MaskAllows(mask, kIds[t])) legal.push_back(kIds[t]);
          Expect(!legal.empty(), "a state without a legal token");
          // Half of the walks open and drop thought calls again and again.
          int id = legal[pick(legal.size())];
          const int next = kIds[c->Free() ? kCallStart : c->Armed() || !taken ? kThinkStart : kThinkEnd];
          if (seed % 2 && output.size() < 200 && MaskAllows(mask, next)) id = next;
          Expect(c->Accept(id), "a legal token that Accept refuses");
          output.push_back(id);
          ++steps;
        }
        window = std::min(window + taken, size_t(kConstraintRollback));
        const size_t undo = pick(window + 1);
        window -= undo;
        c->Rollback(int(undo));
        output.resize(output.size() - undo);
        auto fresh = NewConstraint(k, false);
        for (const int id : output) Expect(fresh->Accept(id), "a new constraint refuses the output");
        Expect(Mask(*c) == Mask(*fresh) && c->Armed() == fresh->Armed() && c->Free() == fresh->Free() &&
               c->Terminated() == fresh->Terminated() && c->counts.tokens == fresh->counts.tokens,
               "the state after a rollback of " + std::to_string(undo));
      }
    }
  }
  return steps;
}

int Replay() {
  std::string line, label;
  std::vector<std::unique_ptr<Runner>> lanes;
  std::vector<int> wants;
  long traces = 0, states = 0, rows = 0;
  std::map<int, int> families;
  while (std::getline(std::cin, line)) {
    std::istringstream in(line);
    in >> label;
    const Expected e = Parse(in);
    where = label + ":" + std::to_string(e.step);
    ++states;
    if (e.action == kInit) {
      ++traces;
      ++families[e.family];
      lanes.clear();
      wants.clear();
      for (int l = 0; l < kLanes; ++l) lanes.push_back(std::make_unique<Runner>(Config(e.family), Lane(l)));
    }
    if (e.action == kVerify) {
      wants.push_back(e.want);
      ++rows;
    }
    for (auto& lane : lanes) {
      if (e.action == kPropose) lane->Propose(e);
      if (e.action == kVerify && e.mode == kEmitting) lane->Pass(e, wants);
      if (e.action == kEmit) lane->Emit(e, wants);
      if (e.action == kCloseThought) lane->CloseThought(e);
      if (lane->Batched() || lane->lane == kSerial) lane->Check(e);
    }
    if (e.action == kEmit) wants.clear();
  }
  if (families.size() != kObject + 1) throw std::runtime_error("a configuration without a trace");
  const long steps = LongRuns();
  std::cout << "PASS " << traces << " traces, " << states << " states, " << rows << " verify rows on " << int(kLanes)
            << " lanes; long runs: " << steps << " tokens\n";
  return 0;
}
}  // namespace

// A failed check of the standard library aborts, for example back() of an empty vector. The handler uses only calls that
// are safe in a signal. code_mutants.py reads the text.
extern "C" void OnAbort(int) {
  static constexpr char kText[] = "MISMATCH abort\n";
  [[maybe_unused]] const ssize_t written = write(STDERR_FILENO, kText, sizeof kText - 1);
  std::_Exit(42);
}

int main() try {
  std::signal(SIGABRT, OnAbort);
  return Replay();
} catch (const std::exception& error) {
  Mismatch(std::string("exception: ") + error.what());
}
