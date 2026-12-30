// Compare the mask walk and compact decisions with the existing dense verifier.
#include "../engine/runtime/constraint_forced.h"
#include <cassert>
#include <numeric>
#include <random>

using namespace crucible;

namespace {
using Rows = std::vector<std::vector<int>>;

class Trace final : public GrammarState {
 public:
  explicit Trace(Rows allowed) : allowed_(std::move(allowed)) {}
  bool Accept(int t) override {
    if (Terminated()) return false;
    const auto& ids = allowed_[pos_];
    if (std::find(ids.begin(), ids.end(), t) == ids.end()) return false;
    ++pos_;
    return true;
  }
  void Rollback(int n) override { assert(size_t(n) <= pos_); pos_ -= n; }
  void FillMask(std::span<uint32_t> bits) override {
    if (Terminated()) return;
    for (int t : allowed_[pos_]) bits[size_t(t) / 32] |= 1u << (t % 32);
  }
  bool Terminated() const override { return pos_ == allowed_.size(); }
 private:
  Rows allowed_;
  size_t pos_ = 0;
};

constexpr int V = 259, stop = V - 1;
Constraint Make(Rows rows) { return Constraint(std::make_unique<Trace>(std::move(rows)), V, stop, false); }

void Walk() {
  // Two spellings of the same bytes are still two choices. Stop before a stop input.
  auto c = Make({{1, 128}, {256}, {0}, {31}, {stop}});
  std::vector<int> d;
  auto rows = PlanConstraint(c, d, 6, {});
  assert(d.empty() && rows.size() == 1 && rows[0].ids.size() == 2);
  d = {128, 7, 2};
  rows = PlanConstraint(c, d, 6, {});
  assert((d == std::vector<int>{128, 256, 0, 31}));
  assert(rows.size() == 5 && rows.back().Forced() && rows.back().ids.front() == stop);
  assert(c.counts.tokens == 0 && c.counts.cut_drafts == 2 && !c.Terminated());
  d = {1};
  rows = PlanConstraint(c, d, 2, {});
  assert((d == std::vector<int>{1, 256}) && rows.size() == 3);
  const int other[] = {0};
  d = {1, 256, 0, 31};
  rows = PlanConstraint(c, d, 6, other);
  assert((d == std::vector<int>{1, 256}) && rows.size() == 3);
  assert(c.Accept(128) && c.Accept(256) && c.Accept(0) && c.Accept(31) && c.Accept(stop));
  assert(c.Terminated());
}

void Boundaries() {
  std::vector<int> d;
  auto dead = Make({{}});
  const auto empty = PlanConstraint(dead, d, 7, {});
  assert(d.empty() && empty.size() == 1 && !empty.front().Forced());
  auto long_run = Make(Rows(80, {33}));
  auto bounded = PlanConstraint(long_run, d, 70, {});
  assert(d.size() == kConstraintRollback && bounded.size() == d.size() + 1);
  assert(long_run.counts.tokens == 0 && long_run.Accept(33));
  // Tekken sentinel/control IDs are in the raw matcher mask, but not the visible-text mask.
  auto visible = std::make_shared<std::vector<uint32_t>>((V + 31) / 32, 0);
  (*visible)[1] = 1;
  Constraint text(std::make_unique<Trace>(Rows{{32, 256}, {stop}}), V, stop, false, 4, -1, 0, visible);
  d.clear();
  auto masked = PlanConstraint(text, d, 7, {});
  assert((d == std::vector<int>{32}) && masked.back().ids.front() == stop);
  assert(!text.Accept(256) && text.Accept(32));
  // An optional think-start is also legal. Never force the answer across this branch.
  Constraint pending(std::make_unique<Trace>(Rows{{32}, {stop}}), V, stop, true, 4, 17);
  d.clear();
  auto options = PlanConstraint(pending, d, 4, {});
  assert(d.empty() && !options.front().Forced() && pending.Accept(17));
  std::vector<int> many(4097);
  std::iota(many.begin(), many.end(), 0);
  auto few = many;
  few.pop_back();
  Constraint edge(std::make_unique<Trace>(Rows{few, many}), 4099, 4098, false);
  d = {0};
  const auto threshold = PlanConstraint(edge, d, 2, {});
  assert(threshold.size() == 2 && threshold[0].ids == few && threshold[1].ids.empty());
  assert(MaskAllows(threshold[1].mask, 4096));
}

void WideMasks() {
  std::mt19937 random(7281);
  for (int n : {1, 31, 32, 33, 255, 256, 257, 4097, 248320, 262143}) {
    for (int count : {0, 1, 23, kSparseLegalLimit, kSparseLegalLimit + 1}) {
      std::vector<int> ids(n);
      std::iota(ids.begin(), ids.end(), 0);
      std::shuffle(ids.begin(), ids.end(), random);
      ids.resize(std::min(n, count));
      std::sort(ids.begin(), ids.end());
      Constraint c(std::make_unique<Trace>(Rows{ids}), n, n - 1, false);
      const auto row = LegalRow(c);
      assert(row.ids == (ids.size() > kSparseLegalLimit ? std::vector<int>() : ids));
      for (const int id : ids) assert(MaskAllows(row.mask, id));
    }
    for (int first : {0, 1, 31, 32, 33, n}) {
      Constraint c(std::make_unique<Trace>(Rows{{0}}), n, n - 1, true, 0, -1, first);
      const auto row = LegalRow(c);
      for (int id = 0; id < int(row.mask.size()) * 32; ++id)
        assert(MaskAllows(row.mask, id) == (id == 0 || (id >= first && id < n)));
    }
  }
}

void PromotedDraft() {
  sampling::PenaltyHistory history({}, 0, V);
  sampling::Options o;
  o.frequency_penalty = -2;
  o.top_k = 1;
  o.temperature = .7;
  const int draft[] = {128};
  const auto required = PromotionMask(history, draft, V, false);
  assert(MaskAllows(required, 128) && !MaskAllows(required, 127));
  const sampling::PenaltyHistory prompt_only(draft, 1, V);
  assert(!MaskAllows(PromotionMask(prompt_only, {}, V, false), 128));
  assert(MaskAllows(PromotionMask(prompt_only, {}, V, true), 128));
  auto c = Make({{1, 128}});
  auto row = LegalRow(c);
  sampling::ShortlistPacket p{};
  p.count = 1;
  p.items[0] = {1, 4.f};
  p.cutoff = 3.9f;
  sampling::ProvisionalTokens pending(history);
  pending.Add(128);
  assert(!sampling::DrawMaskedPacket(p, o, history, row.mask, 21));
  p.count = 2;
  p.items[1] = {128, 3.f};
  assert(sampling::DrawMaskedPacket(p, o, history, row.mask, 21) == 128);
}

// Stress non-monotone penalties with changing prefixes. An omitted legal listed ID must
// invalidate the packet even when that token could not win in this particular draw.
void PromotionProperty() {
  std::mt19937 random(34102);
  const std::vector<int> prompt{3, 7, 27, 42};
  sampling::PenaltyHistory history(prompt, prompt.size(), V);
  for (int run = 0; run < 500; ++run) {
    sampling::ProvisionalTokens drafts(history);
    for (int j = 0; j < run % 13; ++j) drafts.Add(int(random() % 48));
    std::vector<float> logits(V);
    std::vector<uint32_t> bits((V + 31) / 32);
    sampling::ShortlistPacket p{};
    p.cutoff = -3;
    int missing = -1;
    for (int id = 0; id < V; ++id) {
      logits[id] = -float(random() % 27) / 2;
      if (random() % 4 == 0) continue;
      bits[id / 32] |= 1u << (id % 32);
      if (logits[id] < p.cutoff && !history.Listed(id)) continue;
      if (history.Count(id) || history.InPrompt(id)) missing = p.count;
      p.items[p.count++] = {id, logits[id]};
    }
    sampling::Options o;
    o.seed = random();
    o.top_k = 1 + int(random() % 10);
    o.temperature = run % 3 ? .85 : 0;
    o.top_p = .93;
    o.presence_penalty = -.5;
    o.frequency_penalty = -.25;
    o.repetition_penalty = .8;
    history.Apply(logits, o);
    const auto expected = MaskedKeyedDraw(logits, o, bits, o.seed, run);
    assert(sampling::DrawMaskedPacket(p, o, history, bits, run) == expected);
    if (missing < 0) continue;
    --p.count;
    p.items[missing] = p.items[p.count];
    assert(!sampling::DrawMaskedPacket(p, o, history, bits, run));
  }
}

void Differential() {
  std::mt19937 rng(478);
  for (int trial = 0; trial < 800; ++trial) {
    Rows legal;
    std::vector<int> d;
    for (int r = 0; r < 9; ++r) {
      auto& ids = legal.emplace_back();
      int count = rng() % 2 ? 1 : 2 + int(rng() % 40);
      while (count--) ids.push_back(int(rng() % stop));
      if (r < 3) d.push_back(rng() % 4 ? ids.front() : int(rng() % stop));
    }
    auto ref = Make(legal), c = Make(legal);
    auto rows = PlanConstraint(c, d, 7, {});
    assert(c.counts.tokens == 0 && rows.size() == d.size() + 1 && rows.size() <= 8);
    std::vector<int> input{1}, greedy;
    input.insert(input.end(), d.begin(), d.end());
    std::vector<float> logits;
    for (auto& row : rows) {
      const size_t begin = logits.size();
      for (int i = 0; i < V; ++i) logits.push_back(float(int(rng() % 9) - 4));
      logits[begin] = std::numeric_limits<float>::denorm_min();
      const auto first = logits.begin() + ptrdiff_t(begin);
      greedy.push_back(int(std::max_element(first, logits.end()) - first));
      for (int id : row.ids) row.values.push_back(logits[begin + id]);
    }
    sampling::Options o;
    o.seed = rng();
    o.temperature = trial % 3 ? 0.7 : 0;
    o.top_k = trial % 4 ? 7 : 0;
    o.top_p = trial % 5 ? .93 : 1;
    o.min_p = trial % 7 ? .01 : 0;
    o.presence_penalty = float(trial % 5 - 2) * .5;
    o.frequency_penalty = trial % 2 ? .3 : -.2;
    o.repetition_penalty = trial % 2 ? 1.2 : .8;
    o.dry_multiplier = trial % 2;
    o.dry_allowed_length = 1;
    const std::vector<int> history{1, 1, 5, 1, 8, 3, 4, 1};
    sampling::PenaltyHistory h(history, 1, V);
    sampling::Phases phases;
    phases.tool_start_id = legal.front().front();
    phases.tool_sampling = sampling::Options{};
    const auto fail = [](int) { assert(false); return std::vector<float>(); };
    const auto expected = AcceptRows(&ref, input, greedy, o, 27, logits, V, fail, &h, phases);
    const auto actual = AcceptRows(&c, input, greedy, o, 27, {}, V, fail, &h, phases, sampling::Phase::Output,
        [&](int r, const sampling::Options& active) { return DrawLegal(rows[r], active, h, 27 + r); });
    assert(expected == actual && c.counts.tokens == ref.counts.tokens && h.Count(1) == 3);
    rows.front().values.front() = INFINITY;
    assert(!DrawLegal(rows.front(), o, h, 27));
  }
}
}  // namespace

int main() {
  Walk();
  Boundaries();
  WideMasks();
  PromotedDraft();
  PromotionProperty();
  Differential();
}
