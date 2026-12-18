#include "../../engine/ffi/nemochonk_backend.h"
#include <array>
#include <cassert>
#include <cstring>
#include <cstdio>
#include <random>
using namespace crucible::ffi;
using namespace crucible::nemochonk;

// The rolling checksum changes on every input, including rejected draft rows.
struct Fake : Model {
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
  int fetched=0, draft_limit=3, proposed=0;
  std::span<const int> Greedy() const override { return greedy; }
  void Reset() override { end = 0; state = 0; }
  size_t SnapshotBytes(int, bool) const override { return sizeof(state); }
  void Transfer(int n, uint8_t* data, bool restore, bool) override {
    if (restore) {
      end = n;
      std::memcpy(&state,data,sizeof(state));
    } else {
      assert(end == n);
      std::memcpy(data,&state,sizeof(state));
    }
  }
  void Readout() override {
    std::fill(scores.begin(),scores.end(),-100.f);
    greedy[0] = 3+state%29;
    scores[greedy[0]] = 100.f;
  }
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
    depth=std::min(depth,draft_limit);
    proposed+=depth;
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
void CheckCache() {
  Fake model;
  NemoSession session(model, 1024, true, 1, true);
  OpenRequest r;
  r.max_tokens = 6;
  r.default_stop = false;
  r.spec = 3;
  r.cache_prefix_tokens = 3;
  r.ids = {10,11,12,13,14};
  auto run = [&](size_t hit) {
    const auto opened = session.Open(1,r).front();
    assert(opened.cached_tokens == hit);
    uint32_t state = 0;
    int next = 0;
    for (int id : r.ids) next = Fake::Next(state,id);
    std::vector<int> out;
    auto events = session.PrefillBatch({1});
    for (;;) {
      for (const auto& event : events) {
        if (event.kind == CRUCIBLE_EVENT_DONE) {
          assert(event.cached_tokens == hit && out.size() == size_t(r.max_tokens));
          return out;
        }
        assert(event.token == next);
        out.push_back(next);
        next = Fake::Next(state,next);
      }
      events = session.SpecStep(1);
    }
  };
  auto reply = run(0);
  r.ids.insert(r.ids.end(),reply.begin(),reply.end());
  r.ids.push_back(42);
  run(10);  // The last emitted ID has not passed through the target yet.
  r.ids = {10,11,12,99};
  run(3);
  r.ids = {10,11,12,13,14};
  r.spec = 0;
  assert(run(5) == reply);
  r.tenant[0] = 1;
  run(0);
  r.cache_control = "refresh";
  run(0);
  r.cache_control = "bypass";
  r.ids.push_back(100);
  run(0);
  r.cache_control = "auto";
  run(5);
  std::mt19937 rng(11);
  for (int i=0;i<100;++i) {
    r.ids.resize(3);
    r.ids.push_back(1000+i);
    r.spec = rng()%4;
    r.max_tokens = 1+rng()%12;
    run(3);
    if (rng()%2) {
      assert(session.Open(1,r).front().cached_tokens == 4);
      session.PrefillBatch({1});
      if (r.max_tokens>1) session.Close(1);
    }
  }
}
void CheckBoundedCache() {
  struct Large : Fake {
    size_t SnapshotBytes(int, bool) const override { return 400*1024; }
  } model;
  // Two entries fit. A series of live continuations should not displace the
  // still relevant system prefix when it replaces the previous prompt.
  NemoSession cache(model,1024,true,1,true);
  OpenRequest r;
  r.ids={11,12,13};
  r.cache_prefix_tokens=2;
  r.max_tokens=1;
  for (int i=0;i<6;++i) {
    assert(cache.Open(1,r).front().cached_tokens==(i?r.ids.size()-1:0));
    auto done=cache.PrefillBatch({1}).back();
    assert(done.cache_bytes<=1024*1024 && done.cache_bytes>=800*1024);
    r.ids.push_back(20+i);
  }
  r.ids={11,12,123};
  assert(cache.Open(1,r).front().cached_tokens==2);
  cache.Close(1);
  // A request that ends exactly at the live cursor also needs a host
  // checkpoint. A later branch replaces the slot before the retry.
  NemoSession exact(model,1024,true,2,true);
  r.ids={21,22,23};
  r.cache_prefix_tokens=0;
  r.max_tokens=2;
  assert(!exact.Open(1,r).front().cached_tokens);
  const int token=exact.PrefillBatch({1}).front().token;
  exact.Step({1});
  r.ids.push_back(token);
  r.max_tokens=1;
  assert(exact.Open(2,r).front().cached_tokens==4);
  exact.PrefillBatch({2});
  r.ids[0]=24;
  exact.Open(3,r);
  exact.PrefillBatch({3});
  r.ids[0]=21;
  assert(exact.Open(4,r).front().cached_tokens==4);
  exact.Close(4);
  for (bool resume : {false,true}) {
    NemoSession slot(model,1024,true,0,resume);
    r.ids.assign(kChunk+1,33);
    assert(slot.Open(1,r).front().cached_tokens==0);
    assert(slot.PrefillBatch({1}).empty());
    slot.Close(1);
    assert(slot.Open(2,r).front().cached_tokens==(resume?kChunk:0));
    slot.Close(2);
  }
}

// The draft misses one target token and puts mass on an impossible one.
// Both rejection and acceptance must produce the serial target draw.
struct Sampled final : Fake {
  static constexpr std::array<float,5> target{0.f,-1.f,-2.f,-9.f,-10.f};
  static constexpr std::array<float,5> draft{0.f,-1.5f,-8.f,-1.f,-10.f};
  Race race{};
  Packet packet{};
  void SetRace(Race r) override { race=r; }
  const Packet* Candidates(int) const override { return &packet; }
  void Target(std::span<const int>, int, int) override {}
  void Rollback(std::span<const int>, int) override {}
  std::span<const float> Logits(int) override { return target; }
  std::vector<int> Propose(int, int pos, int depth) override {
    assert(depth==1 && race.temperature==1);
    crucible::sampling::Options o{1,0,1,.005,race.seed};
    return {crucible::sampling::FromLogits(draft,o).KeyedSample(o.seed,pos+1)};
  }
};
void CheckSampling() {
  Sampled model;
  NemoSession session(model,64,true);
  OpenRequest r;
  r.ids={1};
  r.default_stop=false;
  r.temperature=1;
  r.min_p=.005;
  r.max_tokens=3;
  r.spec=1;
  // Device arrival order differs from vocabulary order.
  model.packet.count=3;
  model.packet.items[0]={2,-2.f};
  model.packet.items[1]={0,0.f};
  model.packet.items[2]={1,-1.f};
  auto p = crucible::sampling::FromLogits(model.target,{1,0,1,.005});
  constexpr int draws=100000;
  std::array<int,5> count{};
  int accepted=0;
  for (int i=0;i<draws;++i) {
    r.seed=i;
    session.Open(1,r);
    session.PrefillBatch({1});
    auto events=session.SpecStep(1);
    const int token=events.front().token;
    assert(token==p.KeyedSample(i,2));
    ++count[token];
    if (events.back().kind!=CRUCIBLE_EVENT_DONE) events=session.Step({1});
    accepted+=int(events.back().draft_accepted);
  }
  double tv=0;
  for (int i=0;i<5;++i) tv+=std::abs(double(count[i])/draws-p.Probability(i))*.5;
  std::printf("draws=%d accepted=%d TVD=%.8f\n",draws,accepted,tv);
  assert(tv<.006 && accepted>50000 && accepted<95000 && !count[3] && !count[4]);
}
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
  CheckCache();
  CheckBoundedCache();
  CheckSampling();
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
    model.draft_limit = 1+rng()%3;
    model.proposed = 0;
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
          assert(e.draft_proposed==model.proposed);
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
