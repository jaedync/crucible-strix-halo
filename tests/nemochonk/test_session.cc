#include "../../engine/ffi/nemochonk_backend.h"
#include <array>
#include <cassert>
#include <random>
using namespace crucible::ffi;
using namespace crucible::nemochonk;

// The rolling checksum changes on every input, including rejected draft rows.
struct Fake final : Model {
  Fake() = default;
  Fake(const std::string& root, int) { if (root.empty()) throw std::runtime_error("bad checkpoint"); }
  int LogitRows() const { return 0; }
  uint32_t state = 0, saved = 0;
  int end = 0, rollbacks = 0, limit = 0, committed = 0, waits = 0;
  bool fail_sync = false;
  void Synchronize() override {
    ++waits;
    if (fail_sync) throw Failure(CRUCIBLE_E_DEVICE,"deferred device error");
  }
  std::vector<float> scores = std::vector<float>(4*32);
  std::array<int,4> greedy{};
  int fetched=0;
  std::span<const int> Greedy() const override { return greedy; }
  void Reset() override { end = 0; state = 0; }
  void Save() override { saved = state; }
  void Rollback(std::span<const int> kept, int pos) override {
    state = saved;
    committed = int(kept.size());
    ++rollbacks;
    Target(kept,pos,0);
  }
  static int Next(uint32_t& s, int id) { s = s*17u + id; return 3+(s%29); }
  std::vector<int> Propose(int id, int pos, int depth) override {
    assert(pos == end);
    auto s = state;
    std::vector<int> proposals;
    for (int i=0; i<depth; ++i) {
      id = Next(s, id);
      if (i == limit) id = 0;
      proposals.push_back(id);
    }
    return proposals;
  }
  void Target(std::span<const int> ids, int pos, int rows) override {
    assert(pos == end && rows <= int(ids.size()));
    if (committed) {
      assert(rows == 0 && int(ids.size()) == committed);
      committed = 0;
    }
    std::fill(scores.begin(), scores.end(), -100.f);
    int skip = int(ids.size()) - rows;
    for (int token : ids) {
      int top = Next(state,token);
      if (skip <= 0) {
        scores[-skip*32 + top] = 100.f;
        greedy[-skip]=top;
      }
      --skip;
    }
  }
  void Commit(std::span<const int> ids, int pos, bool) override {
    assert(pos == end);
    end += static_cast<int>(ids.size());
  }
  std::span<const float> Logits(int row) override { ++fetched; return {scores.data() + row*32,32}; }
};
void CheckOwnership() {
  LoadConfig cfg{"fixture",96,16,0};
  using Engine = NemoEngine<Fake>;
  try { Engine invalid(LoadConfig{"",96,16,0}); assert(false); }
  catch (const std::runtime_error&) {}
  {
    Engine first(cfg);
    try { Engine other(cfg); assert(false); }
    catch (const Failure& e) { assert(e.Status()==CRUCIBLE_E_BUSY); }
    SessionConfig bad;
    bad.slots = 2;
    try { first.CreateSession(bad); assert(false); }
    catch (const Failure& e) { assert(e.Status()==CRUCIBLE_E_REFUSED); }
    auto session = first.CreateSession({});
    session.reset();
    try { first.CreateSession({}); assert(false); }
    catch (const Failure& e) { assert(e.Status()==CRUCIBLE_E_BUSY); }
  }
  Engine after_free(cfg);
  assert(after_free.CreateSession({})->Info().context == 96);
}
int main() {
  CheckOwnership();
  Fake model;
  NemoSession session(model, 2*kChunk+1, true);
  assert(session.Info().pass_rows >= 128);
  OpenRequest long_prompt;
  long_prompt.ids.assign(2*kChunk+1, 4);
  long_prompt.max_tokens = 1;
  session.Open(10,long_prompt);
  bool rejected = false;
  try { session.PrefillBatch({10,11}); } catch (const Failure& e) { rejected = e.Status()==CRUCIBLE_E_REFUSED; }
  assert(rejected && model.end == 0);
  assert(session.Prefill(10,{},0,{}).empty() && model.end == kChunk);
  assert(session.PrefillBatch({10}).empty() && model.end == 2*kChunk);
  assert(session.PrefillBatch({10}).back().kind == CRUCIBLE_EVENT_DONE && model.end == 2*kChunk+1);
  assert(model.fetched==0);
  std::mt19937 rng(241);
  for (int trial=1;trial<=500;++trial) {
    OpenRequest req;
    req.spec = trial%4;
    req.max_tokens = rng()%40;
    req.ids.resize(1 + rng()%48);
    for (auto& v : req.ids) v = rng()%32;
    model.limit = rng()%4;
    if (trial%3==0) req.stop_ids = {6,10};
    if (trial%7==0) req.presence_penalty = .75;
    if (trial%9==0) req.temperature = .6;
    model.fetched=0;
    auto opened = session.Open(trial,req);
    assert(opened.size()==1 && opened[0].kind==CRUCIBLE_EVENT_OPENED);
    uint32_t state = 0;
    int next = 0, count = 0;
    for (int t : req.ids) next = Fake::Next(state,t);
    Events ev;
    do { ev = session.Prefill(trial,{},16,{}); } while (ev.empty());
    bool done = false;
    while (!done) {
      assert(!ev.empty());
      for (const auto& e : ev) {
        assert(!done && e.request_id==uint64_t(trial));
        if (e.kind==CRUCIBLE_EVENT_DONE) {
          assert(e.completion_tokens==uint64_t(count));
          assert(e.stopped || count == req.max_tokens);
          done = true;
        } else {
          assert(e.kind==CRUCIBLE_EVENT_TOKEN && e.token==next);
          assert(++count <= req.max_tokens);
          next = Fake::Next(state,next);
        }
      }
      if (done) break;
      if (rng()%19==0) { session.Close(trial); break; }
      ev = rng()%3 ? session.SpecStep(trial) : session.Step({uint64_t(trial)});
    }
    assert(model.fetched==((req.temperature>0 || req.presence_penalty) ? count : 0));
  }
  assert(model.rollbacks > 30 && !session.Poisoned() && model.waits >= 500);
  model.fail_sync = true;
  try { session.Settle(); assert(false); }
  catch (const Failure& e) { assert(e.Status() == CRUCIBLE_E_DEVICE); }
  assert(session.Poisoned());
  try { session.Open(501, long_prompt); assert(false); }
  catch (const Failure& e) { assert(e.Status() == CRUCIBLE_E_POISONED); }
  constexpr uint64_t need = 66966697216ULL;
  assert(FitsNano(need, need+(8ULL<<30), 8192));
  assert(!FitsNano(need, need+(8ULL<<30)-1, 8192));
  assert(!FitsNano(need, 42, 8192));
}
