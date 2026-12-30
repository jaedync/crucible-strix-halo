// Compare every retained probability with the full head, not just the winning token.
#include "../engine/runtime/head_support.h"
#include "../engine/serve/batch_event.h"
#include <cassert>
#include <cstdio>
#include <random>

using namespace crucible;
using namespace crucible::sampling;

static HeadSupport Packet(std::span<const float> row, double temperature) {
  HeadSupport packet{};
  packet.temperature = temperature;
  packet.peak = *std::max_element(row.begin(), row.end());
  for (size_t i = 0; i < row.size(); ++i) {
    const double gap = (double(packet.peak) - row[i]) / temperature;
    if (gap < kSupportGap) {
      const unsigned at = packet.count++;
      if (at < kSupportCapacity) packet.items[at] = {int(i), row[i]};
    } else if (gap < kSupportEnd) {
      packet.tail[i % kSupportBlocks] += SupportTailWeight(gap);
    }
  }
  return packet;
}

static void Same(const Distribution& actual, const Distribution& expected) {
  assert(actual.Ids() == expected.Ids());
  assert(actual.Probabilities() == expected.Probabilities());
}

static void Edges() {
  Options o{.temperature = 1, .top_p = .95};
  std::vector<float> row(129280, -30.f);
  row[3] = 1;
  row[4] = row[5] = 0;
  const PenaltyHistory none;
  auto packet = Packet(row, 1);
  auto check = [&] { return VerifyHeadSupport(packet, int(row.size()), o, none); };
  Same(check().value(), FromLogits(row, o));
  o.temperature = 10;
  assert(!check());  // A phase change invalidates the tail calculation.
  o.temperature = 1;
  packet.invalid = 1;
  assert(!check());
  packet.invalid = 0;
  packet.count = kSupportCapacity + 1;
  assert(!check());
  packet.count = 0;
  assert(!check());
  packet = Packet(row, 1);
  packet.tail[2] = NAN;
  assert(!check());
  packet = Packet(row, 1);
  packet.items[0].token = int(row.size());
  assert(!check());
  // Malformed packets can otherwise move the crossing token without changing the peak value.
  row.assign(row.size(), -INFINITY);
  row[0] = 0;
  row[1] = -.5f;
  row[2] = -1;
  row[3] = -9;
  o.top_p = .5;
  packet = Packet(row, 1);
  packet.items[3] = packet.items[2];
  assert(!check());
  packet = Packet(row, 1);
  packet.peak = 1;
  assert(!check());
  o.top_p = .95;
  // A small mass in every omitted token can move the crossing beyond all retained tokens.
  row.assign(row.size(), -12.f);
  row[0] = 0;
  packet = Packet(row, 1);
  assert(!check());
  o.top_p = 1;
  o.min_p = .01;
  Same(check().value(), FromLogits(row, o));
  o.min_p = 0;
  assert(!check());
  row.assign(row.size(), -INFINITY);
  row[2] = row[3] = 0;
  packet = Packet(row, 1);
  o.top_p = .5;
  assert(!check());  // Rounding interval straddles the boundary.
  o.top_p = .49;
  Same(check().value(), FromLogits(row, o));
  o.top_p = .51;
  Same(check().value(), FromLogits(row, o));
}

static void Fuzz() {
  std::mt19937 gen(58823);
  constexpr int n = 4096;
  std::vector<float> row(n);
  const int prompt[] = {0, 1, 2, 3};
  PenaltyHistory hist(prompt, 4, n);
  std::vector<int> seen;
  unsigned hits = 0;
  for (int trial = 0; trial < 600; ++trial) {
    if (!seen.empty() && gen() % 3 == 0) {
      hist.Remove(seen.back());
      seen.pop_back();
    } else {
      seen.push_back(int(gen() % 32));
      hist.Add(seen.back());
    }
    Options o{.temperature = .35 + .01 * (gen() % 130), .top_p = trial % 3 ? .95 : 1.,
              .min_p = trial % 3 ? 0. : .005, .seed = gen()};
    if (trial % 5 == 1) o.top_k = 2;
    if (trial % 2) o.repetition_penalty = 1.12;
    if (trial % 4 == 3) o.frequency_penalty = .05;
    for (float& x : row) x = -18.f - float(gen() % 8192) / 256.f;
    for (int i = 0; i < 32; ++i) row[i] = float(gen() % 40) / 4 - 3;
    auto packet = ScreenHostHead(row, o.temperature);
    const auto reference = Packet(row, o.temperature);
    assert(packet.peak == reference.peak && packet.count == reference.count);
    std::shuffle(packet.items, packet.items + packet.count, gen);
    auto exact = row;
    if (o.Penalized()) hist.Apply(exact, o);
    std::vector<uint32_t> mask;
    if (trial % 7 == 0) {
      mask.resize(n / 32, 0x55555555);
      for (int i = 1; i < n; i += 2) exact[i] = -INFINITY;
    }
    if (auto result = VerifyHeadSupport(packet, n, o, hist, mask)) {
      ++hits;
      Same(*result, FromLogits(exact, o));
    }
    o.repetition_penalty = .8;
    assert(!VerifyHeadSupport(packet, n, o, hist, mask));
  }
  assert(hits > 500);
}

// Mimic a tool call whose allowed token changes at each committed position.
class ToolGrammar final : public GrammarState {
 public:
  bool Accept(int id) override {
    if (Terminated() || id != next) return false;
    ++next;
    return true;
  }
  void Rollback(int n) override { next -= n; }
  void FillMask(std::span<uint32_t> words) override { words[0] = 1u << next; }
  bool Terminated() const override { return next > 3; }
  int next = 1;
};

static void ToolCall() {
  constexpr int vocab = 256;
  Constraint grammar(std::make_unique<ToolGrammar>(), vocab, 3, false);
  Options o{.temperature = 1., .top_p = .95, .repetition_penalty = 1.25};
  const int prompt[] = {1};
  PenaltyHistory history(prompt, 1, vocab);
  std::vector<float> row(vocab, -32);
  row[0] = 5;
  row[1] = 4;
  row[3] = 2;
  const auto packet = Packet(row, 1);
  auto draw = [&] { return TryHeadDraw(packet, vocab, o, history, 0, &grammar); };
  assert(draw() == 1 && grammar.counts.tokens == 1);
  assert(!draw() && grammar.counts.tokens == 1);
  assert(ChoosePenalized(grammar, row, o, history, 1) == 2);
  assert(draw() == 3 && grammar.Terminated());
}

static void VerifySpan() {
  constexpr int n = 2048;
  std::vector<float> row(n, -50);
  row[1] = row[2] = row[3] = 0;
  std::vector<HeadSupport> support(4, Packet(row, 1));
  const int input[] = {0, 1, 2, 3};
  const int greedy[] = {1, 1, 1, 1};
  Options base{.temperature = 1., .top_p = .95, .repetition_penalty = 1.2};
  Phases phases;
  phases.tool_sampling = Options{.temperature = .5, .top_p = .9};
  phases.tool_start_id = 1;
  phases.tool_end_id = 2;
  PenaltyHistory history({}, 0, n);
  Constraint grammar(std::make_unique<ToolGrammar>(), n, 3, false);
  std::vector<int> copies;
  const auto copy = [&](int r) {
    copies.push_back(r);
    assert(history.Count(1) == 1);
    return row;
  };
  const auto out = MatchHeadRows(support, input, greedy, n, base, phases, Phase::Output, 1, history, &grammar, copy);
  assert((out == std::vector<int>{1, 2, 3}));
  assert(copies == std::vector<int>{1});
  assert(grammar.Terminated() && grammar.counts.tokens == 3);
  for (int id : input) assert(!history.Count(id));
  // A mismatch must not copy or draw the later rows. The first row uses the full sampler on overflow.
  support[0].count = kSupportCapacity + 1;
  const int mismatch[] = {0, 4, 5, 6};
  const auto plain = MatchHeadRows(support, mismatch, greedy, n, base, phases, Phase::Output, 1, history, nullptr,
                                   [&](int i) { assert(i == 0); return row; });
  assert(plain == std::vector<int>{Draw(row, base, history, 1)});
  std::vector<float> packed;
  for (int i = 0; i < 4; ++i) packed.insert(packed.end(), row.begin(), row.end());
  const HostHeadRows host{packed, n, 1};
  Constraint host_grammar(std::make_unique<ToolGrammar>(), n, 3, false);
  // The second row changes temperature. Its fallback must use the original staging buffer.
  const auto from_host = MatchHeadRows(host, input, greedy, n, base, phases, Phase::Output, 1, history,
                                       &host_grammar, [&](int) { assert(false); return row; });
  assert(from_host == out && host_grammar.Terminated());
  assert(packed[1] == 0 && !history.Count(1));
}

static void ToolPhase() {
  Options base{.temperature = 0};
  Phases phases;
  phases.tool_start_id = 9;
  phases.tool_end_id = 10;
  phases.tool_sampling = Options{.temperature = .8, .top_k = 20, .top_p = .9, .repetition_penalty = 1.1};
  // A proposal can cross a delimiter. The next target row must still have all its logits.
  assert(PhaseHeadScreenHint(base, phases, Phase::Output) == HeadScreenHint::kExact);
  assert(PhaseHeadScreenHint(base, phases, Phase::ToolCall) == HeadScreenHint::kExact);
}

int main() {
  ToolPhase();
  ToolCall();
  VerifySpan();
  for (int i = 0; i <= 100000; ++i) {
    const double gap = kSupportGap + (kSupportEnd - kSupportGap) * i / 100000.;
    assert(std::abs(SupportTailWeight(gap) / std::exp(-gap) - 1) < 1e-9);
  }
  for (float invalid : {NAN, INFINITY}) {
    std::vector<float> row(2048, -15.f);
    row.back() = invalid;
    assert(ScreenHostHead(row, 1).invalid);
  }
  Edges();
  Fuzz();
  std::puts("head_support_test: PASS");
}
