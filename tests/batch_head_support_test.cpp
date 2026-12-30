#include "batch_mock_engine.h"
#include "../engine/runtime/head_support.h"
#include <cstdlib>

using namespace crucible;

struct ScreenEngine : MockEngine {
  int screens = 0;
  int Vocabulary() const { return 16; }
  std::vector<sampling::HeadSupport> TargetHeadSupport(int rows, int first, double temperature) {
    assert(rows == 1);
    auto src = MockEngine::CopyLogits(1, first);
    --copied_logits;
    std::vector<sampling::HeadSupport> packets(1);
    auto& p = packets.front();
    p.temperature = temperature;
    p.peak = 0;
    for (int id = 0; id < Vocabulary(); ++id) p.items[p.count++] = {id, src[id]};
    // Force every second token through the full row.
    if (++screens % 2 == 0) p.invalid = 1;
    return packets;
  }
};

int main() {
  for (const char* exact : {"0", "1"}) {
    assert(setenv("CRUCIBLE_EXACT", exact, 1) == 0);
    for (const char* enabled : {"0", "1"}) {
      assert(setenv("CRUCIBLE_HEAD_SCREEN", enabled, 1) == 0);
      auto req = Request(4, 12, 1., 28);
      req.sampling.top_p = .95;
      req.sampling.repetition_penalty = 1.1;
      req.cache_control = "bypass";
      MockEngine ref;
      ScreenEngine engine;
      BatchSession<MockEngine> full(ref, 1);
      BatchSession<ScreenEngine> screened(engine, 1);
      assert(Complete(screened, 1, req) == Complete(full, 1, req));
      const bool active = *exact == '0' && *enabled == '1';
      assert(engine.screens == (active ? 12 : 0));
      assert(engine.copied_logits == (active ? 6 : 12));
    }
  }
}
