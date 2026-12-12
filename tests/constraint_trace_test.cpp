// Host-only sampling oracle: one legal byte at a time, including the bytes inside UTF-8 scalars.
#include "../engine/runtime/constraint.h"
#include <cassert>
#include <cstdio>

namespace {
using namespace crucible;
constexpr int kStop = 256, kClose = 257, kTokens = 258;

// A singleton language keeps the expected output independent of sampling and grammar compilation.
class Literal final : public GrammarState {
 public:
  explicit Literal(std::string text) : text_(std::move(text)) {}
  bool Accept(int id) override {
    if (Terminated() || id != Next()) return false;
    ++at_;
    return true;
  }
  bool Terminated() const override { return at_ > text_.size(); }
  void Rollback(int n) override {
    assert(n >= 0 && size_t(n) <= at_ && n <= kConstraintRollback);
    at_ -= n;
  }
  void FillMask(std::span<uint32_t> mask) override {
    const int id = Next();
    mask[id / 32] |= 1u << (id % 32);
    mask.back() |= ~3u;  // Padding is outside the vocabulary, even if a backend sets it.
  }
 private:
  int Next() const { return at_ == text_.size() ? kStop : int(uint8_t(text_.at(at_))); }
  size_t at_ = 0;
  std::string text_;
};

void Probe(Constraint& c, int id, int64_t count) {
  std::vector<uint32_t> before, after;
  c.FillMask(before);
  const bool armed = c.Armed(), done = c.Terminated();
  assert((before.back() & ~3u) == 0 && c.counts.tokens == count);
  assert(c.Allows(id) == MaskAllows(before, id));
  const int draft[] = {id, 'x', -1};
  const int n = c.WalkDrafts(draft);
  assert((n > 0) == MaskAllows(before, id) && n <= 2);
  c.FillMask(after);
  assert(before == after && c.counts.tokens == count && c.Armed() == armed && c.Terminated() == done);
}

// constraint.h:84-137. Enumerate every length-six word of accept, reject, arm, stop and rollback actions.
void Trace(unsigned word) {
  Constraint c(std::make_unique<Literal>("{}"), kTokens, kStop, true, kClose);
  const int choices[] = {kClose, '{', '}', 'x', kStop};
  std::vector<int> committed;
  for (int step = 0; step < 6; ++step, word /= 6) {
    const auto arm = std::find(committed.begin(), committed.end(), kClose);
    const bool armed = arm != committed.end();
    const auto n = armed ? committed.end() - arm - 1 : 0;
    assert(c.Armed() == armed && c.Terminated() == (n == 3));
    const int op = word % 6;
    if (op == 5) {
      if (!committed.empty()) { c.Rollback(1); committed.pop_back(); }
    } else {
      const int id = choices[op];
      const int grammar[] = {'{', '}', kStop};
      const bool legal = !armed || (n < 3 && grammar[n] == id);
      Probe(c, id, n);
      assert(c.Accept(id) == legal);
      if (legal) committed.push_back(id);
    }
  }
  c.Rollback(int(committed.size()));
  assert(!c.Armed() && c.counts.tokens == 0);
}

// AcceptRows stops at the first mismatch or terminal token. Compare with byte-at-a-time decoding.
void Chunks(const std::string& json, int width, int miss, bool sampled) {
  Constraint c(std::make_unique<Literal>(json), kTokens, kStop, false);
  sampling::Options options;
  if (sampled) { options.temperature = 0.7; options.top_k = 4; options.seed = 123; }
  std::vector<int> bytes;
  for (unsigned char byte : json) bytes.push_back(byte);
  bytes.push_back(kStop);
  std::vector<float> logits(width * kTokens, 0);
  std::vector<int> greedy(width, kClose), input(width);
  size_t pos = 0;
  while (pos < bytes.size()) {
    Probe(c, bytes[pos], pos);
    for (int r = 0; r < width; ++r) {
      logits[r * kTokens + kClose] = 10;
      input[r] = r && r != miss && pos + r <= bytes.size() ? bytes[pos + r - 1] : kClose;
    }
    const auto actual = AcceptRows(&c, input, greedy, options, pos, logits, kTokens,
                                   [](int) -> std::vector<float> { throw std::logic_error("unexpected copy"); });
    assert(actual.size() == std::min(bytes.size() - pos, size_t(miss ? miss : width)));
    assert(std::equal(actual.begin(), actual.end(), bytes.begin() + pos));
    pos += actual.size();
    assert(!c.DeadEnd() && c.counts.tokens == long(pos));
  }
  assert(c.Terminated());
  Probe(c, kStop, pos);
  c.Rollback(1);
  assert(!c.Terminated() && c.Accept(kStop));
}
}  // namespace

int main() {
  for (unsigned i = 0; i < 46656; ++i) Trace(i);
  const std::string json = R"({"rows":["雪🧪",{"tag":"<think>\\</think>"}],"n":2})";
  for (int width = 1; width <= 8; ++width)
    for (int miss = 0; miss < width; ++miss)
      for (bool sampled : {false, true}) Chunks(json, width, miss, sampled);
  Chunks("{\"s\":\"" + std::string(65536, 'x') + "\"}", 8, 0, false);
  std::puts("constraint traces: 46656; JSON schedules: 73 passed");
}
