// A producer captures the target logits before the final MTP chunk clobbers them.
// Only the consumer publishes the first token and pending carry.
#include <algorithm>
#include "batch_mock_engine.h"
#include "../engine/serve/batch_mtp_history.h"
using namespace crucible;
int main() {
  MockEngine e;
  e.prefill_rows = 4;
  BatchSession<MockEngine> s(e, 1);
  auto r = Request(3, 2);
  r.ids = {1, 2, 3, 4, 5, 6};
  r.spec = 4;
  r.pd_ticket = std::string(64, 'e');
  std::vector<int> steps;
  BatchSpecHooks h;
  h.check = [](const auto&) { return std::string(); };
  h.open = [&](auto, auto, const auto&, size_t cached) { steps.push_back(cached ? 10 : 1); };
  h.chunk = [&](auto, size_t start, int rows, bool) {
    steps.push_back(start + rows);
    // Overwrite every row as a real pairing pass would. Keep the buffer
    // valid so a late copy reads the wrong logits deterministically.
    if (start == 4) std::fill(e.last.begin(), e.last.end(), 0);
  };
  h.first = [&](auto, int token) {
    assert(token == 7);
    steps.push_back(11);
  };
  h.close = [](auto) {};
  h.step = [](auto, int, size_t, uint64_t) { return std::vector<int>{2}; };
  h.propose = [](uint64_t, int last, size_t, uint64_t, int cap) {
    assert(cap >= 2);
    // One matching draft and a wrong one. The third row must not be published.
    return VerifySpan{0, {last, (last + 1) % 16, (last + 3) % 16}, 0, 3};
  };
  h.accept = [](uint64_t, int, std::span<const int> greedy) { return std::vector<int>{greedy[0], greedy[1]}; };
  h.settle = [&] { e.last.clear(); };
  s.SetSpecHooks(h);
  BatchCacheHooks c;
  c.pd_claim = [&](const auto&) { return c.restore; };
  c.pd_export = [&](auto, const auto&, int greedy, std::vector<float> scores) {
    assert(scores.at(7) == 0 && greedy == 7);
    steps.push_back(7);
    return [&]() { steps.push_back(8); };
  };
  s.SetCacheHooks(c);
  s.Open(1, r, true);
  assert(s.Prefill(1).empty());
  assert(s.Prefill(1).empty());
  s.Close(1);
  assert((steps == std::vector<int>{1, 4, 6, 7, 8}));
  r.max_tokens = 16;
  c.pd_export = {};
  c.restore = [](const ServeRequest& r) {
    BatchRestore b{r.ids.size()};
    auto scores = std::make_shared<std::vector<float>>(16);
    (*scores)[7] = 10;
    b.pd_outputs = std::make_shared<const PromptOutputs>(PromptOutputs{7, scores, true});
    return b;
  };
  s.SetCacheHooks(c);
  s.Open(2, r, true);
  auto ev = s.Prefill(2);
  assert(ev.at(0).token == 7 && steps.back() == 11 && steps[5] == 10);
  std::vector<int> emitted{7};
  while (s.Active()) {
    for (auto& event : s.VerifyStep({2}))
      if (event.token) emitted.push_back(*event.token);
  }
  assert(emitted.size() == 16);
  for (size_t i = 0; i < emitted.size(); ++i) assert(emitted[i] == int((7 + i) % 16));
  assert(e.pass_widths == std::vector<int>(8, 3));
  ConversationResume state;
  state.prompt_only = state.have_carry = true;
  state.length = 6;
  for (int n = 0; n <= 6; ++n) {
    r.mtp_prefix = n;
    state.mpos = n ? n - 1 : 5;
    auto held = PdPromptHistory(r, state);
    assert(held && held->Mpos() == state.mpos && held->origin == size_t(n ? 6 - n : 0));
    ++state.mpos;
    assert(!PdPromptHistory(r, state));
  }
}
