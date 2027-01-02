#include "../../engine/ffi/nemochonk_backend.h"
#include "../../engine/model/nemochonk/trunk_pack.h"
#include "../spill_test_helpers.h"

#include <numeric>
#include <array>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cstring>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <map>
#include <random>
#include <thread>
#include <tuple>
#include <unistd.h>
using namespace crucible::ffi;
using namespace crucible::nemochonk;

// The rolling checksum changes on every input, including rejected draft rows.
struct Fake : Model {
  Fake() = default;
  Fake(const std::string& root, int, bool = false, const std::string& = {}, const std::string& = {}) {
    if (root.empty()) throw std::runtime_error("bad checkpoint");
  }
  int LogitRows() const { return 0; }
  uint32_t state = 0, saved = 0;
  int end = 0, rollbacks = 0, limit = 0, committed = 0, waits = 0;
  bool fail_sync = false, competing = false;
  void Synchronize() override {
    ++waits;
    if (fail_sync) throw Failure(CRUCIBLE_E_DEVICE,"deferred device error");
  }
  std::vector<float> scores = std::vector<float>(8*32);
  std::array<int,8> greedy{};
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
  void Score(int row, int top) {
    greedy[row] = top;
    scores[row*32+top] = 100.f;
    if (competing) scores[row*32+(top+1)%32] = 99.75f;
  }
  void Readout() override {
    std::fill(scores.begin(),scores.end(),-100.f);
    Score(0,3+state%29);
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
      if (skip <= 0) Score(-skip,top);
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
  // Screening depends on the active phase, not on overrides in later phases.
  auto screen=[&](OpenRequest request,bool expected) {
    session.Open(1,request);
    assert(model.race.screen==expected);
    session.Close(1);
  };
  screen(r,true);
  auto request=r;
  request.temperature=0;
  screen(request,true);
  request.presence_penalty=1;
  screen(request,false);
  request=r; request.presence_penalty=-1; screen(request,false);
  request=r; request.frequency_penalty=.25; screen(request,false);
  request=r; request.repetition_penalty=1.1; screen(request,false);
  request=r; request.min_p=0; screen(request,false);
  request=r; request.top_k=5; screen(request,false);
  request=r; request.top_p=.9; screen(request,false);
  request=r; request.top_logprobs=1; screen(request,false);
  request=r; request.phases.output_sampling=crucible::sampling::Options{}; screen(request,true);
  request.phases.output_sampling->top_p=.9;
  request.phases.output_sampling->temperature=1;
  screen(request,false);
  request=r; request.phases.tool_sampling=crucible::sampling::Options{};
  request.phases.tool_start_id=7; request.phases.tool_end_id=8; screen(request,true);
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
// Every target row depends on all its ancestors. The drafter reverses the
// two likely IDs and gives an impossible ID some mass. Compare every draw
// and the committed checksum, not just the marginal distribution of token 1.
struct TreeSample : Fake {
  Race race{};
  int branches[2]{}, lateral[2]{}, misses=0, doubles=0, second_hits=0;
  uint64_t sibling_seed[2]{};
  void SetRace(Race r) override { race=r; }
  void DecodeBatch(std::span<const DecodeRow> rows,const AcceptRows& accept) override {
    const auto r=rows.front();
    if (!r.depth) return Model::DecodeBatch(rows,accept);
    assert(r.depth==5 && end==r.pos && race.temperature>0);
    auto draft=state;
    auto w=PlanTree(r.token,[&](int step,int token) {
      const int top=Next(draft,token);
      Packet p;
      p.count=3;
      p.items[0]={(top+2)%32,97.f};
      p.items[1]={top,99.f};
      p.items[2]={(top+1)%32,100.f};
      return RankDraft(p,race,r.pos+step+1,step);
    },r.depth,8);
    const auto input=w.Input();
    assert(w.Valid());
    int lat_count = 0;
    if (w.fork.Branched()) {
      for (int r = 1; r < int(input.size()); ++r) {
        if (w.fork.Lateral(r)) {
          ++lat_count;
          if (w.fork.Parent(r) < 2) ++branches[w.fork.Parent(r)];
        }
      }
    }
    if (lat_count >= 2) ++doubles;
    std::fill(scores.begin(),scores.end(),-100.f);
    uint32_t path[8];
    for (int j=0;j<int(input.size());++j) {
      path[j]=j ? path[w.fork.Parent(j)] : state;
      Score(j,Next(path[j],input[j]));
    }
    const int last=accept(0,0,input,w.fork)-1;
    assert(last>=0 && last<int(input.size()));
    if (last==0) ++misses;
    if (w.fork.Lateral(last)) {
      const int p = w.fork.Parent(last);
      if (lat_count >= 2 && last == int(input.size()) - 1) ++second_hits;
      if (p < 2) {
        ++lateral[p];
        sibling_seed[p]=race.seed;
      }
    }
    state=path[last];
    end+=w.fork.Depth(last)+1;
  }
};
void CheckTreeSampling() {
  const DraftPair close{7,8,.55f,.4f}, strong{7,-1,1.f,0.f}, diffuse{7,8,.1f,.1f};
  auto plan=[](DraftPair first,DraftPair second) {
    return PlanTree(6,[&](int j,int token) { assert(token==(j ? 7 : 6)); return j ? second : first; });
  };
  auto root=plan(close,strong), child=plan(strong,close), short_tree=plan(close,diffuse);
  assert(root.fork.Parent(3)==0 && root.fork.Lateral(3) && root.Input()[3]==8);
  assert(child.fork.Parent(3)==1 && child.fork.Lateral(3) && child.Input()[3]==8);
  assert(short_tree.fork.Parent(2)==0 && short_tree.fork.Lateral(2) && short_tree.Input()[2]==8);
  assert(plan(strong,strong).Input().size()==4 && plan(diffuse,strong).Input().size()==1);
  // Both races are close. Use the more probable *path*, not just the
  // higher conditional probability, for the single free lateral row.
  assert(plan({7,8,.65f,.28f},close).fork.Parent(3)==0);
  assert(plan({7,8,.7f,.25f},close).fork.Parent(3)==1);
  const auto switch_path=PlanTree(6,[&](int j,int) {
    if (!j) return DraftPair{7,8,.7f,.27f};
    return j==1 ? strong : diffuse;
  });
  assert(switch_path.fork.Parent(3)==0 && switch_path.fork.Lateral(3));
  assert(root.fork.Child(root.Input(),0,8)==3 && root.fork.Child(root.Input(),1,8)==-1);
  assert(child.fork.Child(child.Input(),0,8)==-1 && child.fork.Child(child.Input(),1,8)==3);
  // Rejected siblings must never appear in an attention tile, even as holes.
  assert(root.fork.Key(3,0)==0 && root.fork.Key(3,1)==3 && root.fork.Key(3,2)==-1);
  assert(child.fork.Key(3,1)==1 && child.fork.Key(3,2)==3 && child.fork.Key(3,3)==-1);
  // Exercise PlanTree2 with a 2-step secondary branch [0->1->2->3, 0->4->5] (R=6).
  {
    int pair_calls = 0;
    auto w2 = PlanTree2(6,
        [&](int j, int) {
          if (j == 0) return DraftPair{7, 8, .55f, .38f};
          return strong;
        },
        [&](int t0, int t1) -> std::pair<DraftPair, DraftPair> {
          ++pair_calls;
          assert(t0 == 7 && t1 == 8);
          return {DraftPair{9, 10, .85f, .10f}, DraftPair{11, 12, .85f, .10f}};
        }, 3, 6, true);
    assert(pair_calls == 1 && w2.Valid() && w2.count == 6);
    const int alt_row = w2.fork.Child(w2.Input(), 0, 8);
    assert(alt_row == 4);
    const int alt_child = w2.fork.Child(w2.Input(), alt_row, 11);
    assert(alt_child == 5 && w2.fork.Depth(alt_child) == 2);
    assert(w2.fork.Key(5, 0) == 0 && w2.fork.Key(5, 1) == 4 && w2.fork.Key(5, 2) == 5 && w2.fork.Key(5, 3) == -1);
    int h0, h1, h2;
    w2.fork.HistorySlots(5, h0, h1, h2);
    assert(h0 == 2 && h1 == 6 && h2 == 7);
  }
  const auto spine=PlanTree(6,[&](int,int) { return strong; },5,8);
  assert(spine.Valid() && spine.count==6 && !spine.fork.Branched());
  // Exercise all three wider budgets. Both siblings are likely enough
  // to keep, but neither can evict a stronger step from the spine.
  for (int budget:{6,7,8}) {
    auto wide=PlanTree(6,[&](int j,int) {
      if (!j) return DraftPair{7,8,.75f,.25f};
      if (j==1) return DraftPair{9,10,.68f,.32f};
      return strong;
    },5,budget);
    assert(wide.Valid() && wide.count==budget && wide.fork.Depth(5)==5);
    if (budget>=7) assert(wide.fork.Child(wide.Input(),0,8)==6);
    if (budget==8) assert(wide.fork.Child(wide.Input(),1,10)==7);
  }
  const auto greedy=RankDraft(Packet{3,{{5,1.f},{3,1.f},{4,0.f}}},{},77,0);
  assert(greedy.first==3 && greedy.second==5 && greedy.primary==greedy.alternate);
  TreeWindow both{{1,2,3,4,5,6,7,8},8,TreeFork::Legacy(1,6,0)};
  assert(both.Valid());
  auto f=both.fork;
  assert(f.Child(both.Input(),0,8)==7 && f.Child(both.Input(),1,7)==6);
  assert(f.Child(both.Input(),5,7)==-1 && f.Child(both.Input(),6,8)==-1);
  assert(f.Child(both.Input(),1,8)==-1 && f.Child(both.Input(),0,7)==-1);
  assert(f.Key(6,2)==6 && f.Key(7,1)==7 && f.Key(6,3)==-1 && f.Key(7,2)==-1);
  assert(f.Depth(6)==2 && f.Depth(7)==1);
  both.fork.parent[7]=7;
  assert(!both.Valid());
  TreeSample model;
  model.competing=true;
  NemoSession session(model,64,true);
  OpenRequest r;
  r.ids={1}; r.default_stop=false; r.temperature=1; r.min_p=.005; r.max_tokens=7; r.spec=5;
  constexpr int draws=100000;
  std::array<int,32> count{};
  for (int seed=0;seed<draws;++seed) {
    r.seed=seed;
    session.Open(1,r);
    auto first=session.PrefillBatch({1});
    uint32_t ref=0;
    int top=Fake::Next(ref,1);
    int position=1;
    auto check=[&](const Event& e) {
      std::array<float,32> logits;
      logits.fill(-100.f);
      logits[top]=100.f; logits[(top+1)%32]=99.75f;
      auto p=crucible::sampling::FromLogits(logits,{1,0,1,.005});
      assert(e.token==p.KeyedSample(seed,position));
      if (position==2) ++count[(e.token-top+32)%32];
      if (position<7) top=Fake::Next(ref,e.token);
      ++position;
    };
    check(first.front());
    auto events=session.SpecStep(1);
    for (;;) {
      for (const auto& e:events) if (e.kind==CRUCIBLE_EVENT_TOKEN) check(e);
      if (events.back().kind==CRUCIBLE_EVENT_DONE) break;
      events=session.Step({1});
    }
    assert(position==8 && model.state==ref && model.end==7);
  }
  const double tv=std::abs(double(count[0])/draws-1/(1+std::exp(-.25)));
  assert(count[0]+count[1]==draws && tv<.006 && model.misses>0);
  assert(model.lateral[0]>0 && model.lateral[1]>0 && model.doubles>0 && model.second_hits>0);
  // Cancel immediately after each lateral commit. Reopening that exact
  // path must reuse the sibling, not its rejected neighbor or the bonus ID.
  for (int parent:{0,1}) {
    TreeSample live;
    live.competing=true;
    NemoSession resume(live,64,true,0,true);
    r.ids={1}; r.seed=model.sibling_seed[parent];
    resume.Open(1,r);
    const int first=resume.PrefillBatch({1}).front().token;
    auto out=resume.SpecStep(1);
    assert(out.size()==size_t(parent+2) && live.lateral[parent]==1);
    resume.Close(1);
    r.ids.push_back(first);
    for (size_t j=0;j+1<out.size();++j) r.ids.push_back(out[j].token);
    assert(resume.Open(2,r).front().cached_tokens==r.ids.size());
    resume.Close(2);
  }
  std::printf("tree draws=%d forks=%d/%d lateral=%d/%d double=%d second=%d misses=%d TVD=%.8f\n",draws,
      model.branches[0],model.branches[1],model.lateral[0],model.lateral[1],model.doubles,model.second_hits,model.misses,tv);
  // Verify PlanTree2 2-step secondary branch [r0->d1->..., r0->d1_alt->d2b] preserves exact
  // target marginal distribution P(X=x) and bit-exact G6b parity across 50,000 sampled draws.
  struct TwoBranchSample : Fake {
    Race race{};
    int pair_calls = 0, alt_depth2_hits = 0;
    uint64_t alt_depth2_seed = 0;
    void SetRace(Race r) override { race = r; }
    void DecodeBatch(std::span<const DecodeRow> rows, const AcceptRows& accept) override {
      const auto r = rows.front();
      if (!r.depth) return Model::DecodeBatch(rows, accept);
      uint32_t s_cur = state, s0 = state;
      auto make_pkt = [](int top) {
        Packet p;
        p.count = 3;
        p.items[0] = {(top + 2) % 32, 97.f};
        p.items[1] = {top, 99.f};
        p.items[2] = {(top + 1) % 32, 100.f};
        return p;
      };
      auto w = PlanTree2(r.token,
          [&](int step, int token) {
            if (step == 0) {
              s0 = state;
              const int top = Next(s0, token);
              s_cur = s0;
              return RankDraft(make_pkt(top), race, r.pos + 1, 0);
            }
            const int top = Next(s_cur, token);
            return RankDraft(make_pkt(top), race, r.pos + step + 1, step);
          },
          [&](int t0, int t1) -> std::pair<DraftPair, DraftPair> {
            ++pair_calls;
            uint32_t sa = s0, sb = s0;
            const int top_a = Next(sa, t0);
            const int top_b = Next(sb, t1);
            s_cur = sa;
            return {RankDraft(make_pkt(top_a), race, r.pos + 2, 1),
                    RankDraft(make_pkt(top_b), race, r.pos + 2, 1)};
          }, r.depth, TreeRows(r.depth), true);
      const auto input = w.Input();
      assert(w.Valid());
      std::fill(scores.begin(), scores.end(), -100.f);
      uint32_t path[8];
      for (int j = 0; j < int(input.size()); ++j) {
        path[j] = j ? path[w.fork.Parent(j)] : state;
        Score(j, Next(path[j], input[j]));
      }
      const int last = accept(0, 0, input, w.fork) - 1;
      assert(last >= 0 && last < int(input.size()));
      if (w.fork.Lateral(last) && w.fork.Depth(last) >= 2) {
        ++alt_depth2_hits;
        alt_depth2_seed = race.seed;
      }
      state = path[last];
      end += w.fork.Depth(last) + 1;
    }
  };
  TwoBranchSample m2;
  m2.competing = true;
  NemoSession s2(m2, 64, true);
  OpenRequest r2 = r;
  r2.ids = {1};
  r2.spec = 3;
  r2.max_tokens = 6;
  constexpr int draws2 = 50000;
  std::array<int, 32> count2{};
  for (int seed = 0; seed < draws2; ++seed) {
    r2.seed = seed;
    s2.Open(1, r2);
    auto first = s2.PrefillBatch({1});
    uint32_t ref = 0;
    int top = Fake::Next(ref, 1);
    int position = 1;
    auto check2 = [&](const Event& e) {
      std::array<float, 32> logits;
      logits.fill(-100.f);
      logits[top] = 100.f; logits[(top + 1) % 32] = 99.75f;
      auto p = crucible::sampling::FromLogits(logits, {1, 0, 1, .005});
      assert(e.token == p.KeyedSample(seed, position));
      if (position == 2) ++count2[(e.token - top + 32) % 32];
      if (position < 6) top = Fake::Next(ref, e.token);
      ++position;
    };
    check2(first.front());
    auto events = s2.SpecStep(1);
    for (;;) {
      for (const auto& e : events) if (e.kind == CRUCIBLE_EVENT_TOKEN) check2(e);
      if (events.back().kind == CRUCIBLE_EVENT_DONE) break;
      events = s2.Step({1});
    }
    assert(position == 7 && m2.state == ref && m2.end == 6);
  }
  const double tv2 = std::abs(double(count2[0]) / draws2 - 1 / (1 + std::exp(-.25)));
  assert(count2[0] + count2[1] == draws2 && tv2 < .008 && m2.pair_calls > 0 && m2.alt_depth2_hits > 0);
  // Verify live-slot resume immediately after a depth-2 secondary-branch commit.
  {
    TwoBranchSample live2;
    live2.competing = true;
    NemoSession resume2(live2, 64, true, 0, true);
    r2.ids = {1}; r2.seed = m2.alt_depth2_seed;
    resume2.Open(1, r2);
    const int first = resume2.PrefillBatch({1}).front().token;
    auto out = resume2.SpecStep(1);
    assert(out.size() == 3 && live2.alt_depth2_hits == 1);
    resume2.Close(1);
    r2.ids.push_back(first);
    for (size_t j = 0; j + 1 < out.size(); ++j) r2.ids.push_back(out[j].token);
    assert(resume2.Open(2, r2).front().cached_tokens == r2.ids.size());
    resume2.Close(2);
  }
  std::printf("two-branch tree draws=%d pair_calls=%d alt_depth2_hits=%d TVD=%.8f\n",
      draws2, m2.pair_calls, m2.alt_depth2_hits, tv2);
}
template<class F> void Refused(F run) {
  try { run(); assert(false); }
  catch (const Failure& e) { assert(e.Status()==CRUCIBLE_E_REFUSED); }
}
void CheckOwnership() {
  LoadConfig cfg;
  cfg.checkpoint = "fixture";
  cfg.context = 96;
  cfg.prefill_rows = 16;
  cfg.mtp_window = 0;
  using Engine = NemoEngine<Fake>;
  struct FlashStub final : Fake {
    FlashStub(int, bool, const std::string&, bool, const std::string&, const std::string&) { assert(false); }
  };
  for (bool path : {false, true}) {
    auto invalid = cfg;
    if (path) invalid.lora_dir = "adapter";
    else invalid.lora_scale = 0.5f;
    try { NemoEngine<FlashStub, true> bad(invalid); assert(false); }
    catch (const Failure& e) { assert(e.Status() == CRUCIBLE_E_CONFIG); }
  }
  for (float scale : {0.f, -1.f, 0.5f, 65.f, std::numeric_limits<float>::infinity()}) {
    auto invalid = cfg;
    invalid.lora_scale = scale;
    try { Engine bad(invalid); assert(false); }
    catch (const Failure& e) { assert(e.Status() == CRUCIBLE_E_CONFIG); }
  }
  auto no_checkpoint = cfg;
  no_checkpoint.checkpoint.clear();
  try { Engine invalid(no_checkpoint); assert(false); }
  catch (const std::runtime_error&) {}
  {
    Engine first(cfg);
    try { Engine other(cfg); assert(false); }
    catch (const Failure& e) { assert(e.Status()==CRUCIBLE_E_BUSY); }
    SessionConfig sc;
    for (int n : {-1,0,17}) {
      sc.slots = n;
      Refused([&] { first.CreateSession(sc); });
    }
    sc.slots = 2;
    for (const auto& caps : std::vector<std::vector<int>>{{32},{32,0},{32,64},{97,97},{32,32,32}}) {
      sc.slot_contexts = caps;
      Refused([&] { first.CreateSession(sc); });
    }
    sc.slots = 8;
    sc.slot_contexts.assign(sc.slots,64);
    auto session = first.CreateSession(sc);
    assert(session->Info().slots == 8 && session->Info().context == 64);
    session.reset();
    try { first.CreateSession({}); assert(false); }
    catch (const Failure& e) { assert(e.Status()==CRUCIBLE_E_BUSY); }
  }
  Engine after_free(cfg);
  assert(after_free.CreateSession({})->Info().context == 96);
}
// Each bank has its own checksum. Pack all target rows before sampling any
// of them, then apply every rollback before the session can retire a slot.
struct Packed : Fake {
  struct Bank : Fake {
    uint32_t prompt = 0;
    int prompt_end = 0;
    Race race{};
    int kept = 0;
  };
  std::array<Bank,kMaxSlots> banks;
  std::array<int,kMaxSlots*4> packed{};
  int selected = -1, slots = 0, batches = 0, restores = 0;
  bool decoding = false, resume = false;
  int PassRows() const override { return 2048; }
  void Configure(int n, bool live) override {
    assert(!slots && n>=1 && n<=kMaxSlots);
    slots = n;
    resume = live;
    scores.resize(packed.size()*32);
  }
  void Select(int index) override {
    assert(!decoding && index>=0 && index<slots);
    selected = index;
  }
  void SetRace(Race r) override { banks[selected].race = r; }
  void Reset() override { banks[selected].Reset(); }
  void Prefill(std::span<const int> ids, int pos, int rows, bool mtp) override {
    banks[selected].Prefill(ids,pos,rows,mtp);
  }
  void Readout() override { banks[selected].Readout(); }
  void SavePrompt() override {
    assert(resume);
    banks[selected].prompt = banks[selected].state;
    banks[selected].prompt_end = banks[selected].end;
  }
  void FinishTail(std::span<const int> tail, int pos, bool) override {
    auto& b = banks[selected];
    assert(!decoding && resume && b.end==pos+int(tail.size()));
    auto expected = b.prompt;
    for (int token : tail) Next(expected,token);
    assert(expected==b.state);
  }
  void Transfer(int n, uint8_t* data, bool restore, bool draft) override {
    restores += restore;
    banks[selected].Transfer(n,data,restore,draft);
  }
  void Synchronize() override { assert(!decoding); Fake::Synchronize(); }
  std::span<const int> Greedy() const override {
    if (decoding) return packed;
    return banks[selected].Greedy();
  }
  std::span<const float> Logits(int row) override {
    return decoding ? Fake::Logits(row) : banks[selected].Logits(row);
  }
  void DecodeBatch(std::span<const DecodeRow> rows, const AcceptRows& accept) override {
    assert(!rows.empty() && rows.size()<=size_t(slots));
    ++batches;
    decoding = true;
    std::vector<std::vector<int>> windows;
    int offset = 0;
    for (auto r : rows) {
      auto& b = banks[r.slot];
      auto& input = windows.emplace_back(1,r.token);
      if (r.depth) {
        assert(r.mtp);
        auto drafts = b.Propose(r.token,r.pos,r.depth);
        input.insert(input.end(),drafts.begin(),drafts.end());
      }
      b.Save();
      b.Target(input,r.pos,int(input.size()));
      for (size_t i=0;i<input.size();++i) {
        // A mixed batch can lack a device argmax, even for a greedy row.
        packed[offset] = r.slot%2 ? -2 : b.greedy[i];
        std::copy_n(b.scores.data()+i*32,32,scores.data()+offset*32);
        ++offset;
      }
    }
    offset = 0;
    for (size_t i=0;i<rows.size();++i) {
      auto& b = banks[rows[i].slot];
      b.kept = accept(int(i),offset,windows[i],{});
      assert(b.kept>=1 && b.kept<=int(windows[i].size()));
      offset += int(windows[i].size());
    }
    for (size_t i=0;i<rows.size();++i) {
      auto r = rows[i];
      auto& b = banks[r.slot];
      auto kept = std::span(windows[i]).first(b.kept);
      if (kept.size()!=windows[i].size()) b.Rollback(kept,r.pos);
      b.Commit(kept,r.pos,r.mtp);
    }
    decoding = false;
  }
};
void CheckPacked() {
  Packed model;
  NemoSession session(model,2048,true,1,true,4);
  assert(session.Info().slots==4 && session.Info().pass_rows==512);
  OpenRequest r;
  r.ids = {10,11,12};
  r.spec = 3;
  r.max_tokens = 5;
  constexpr int accepted[]{3,0,2,1};
  for (int i=0;i<4;++i) {
    r.ids.back() = 12+i;
    r.seed = i+100;
    r.temperature = (i==2 ? 1 : 0);
    r.min_p = .005;
    session.Open(i+1,r);
    assert(model.selected==i && model.banks[i].race.temperature==r.temperature);
    if (i==2) assert(model.banks[i].race.seed==r.seed);
    model.banks[i].limit = accepted[i];
  }
  Refused([&] { session.Open(5,r); });
  Refused([&] { session.PrefillBatch({1,2,1}); });
  Refused([&] { session.PrefillBatch({1,2,5}); });
  Refused([&] { session.Step({1}); });
  assert(model.banks[0].end==0);
  auto prefill = session.PrefillBatch({1,2,3,4});
  assert(prefill.size()==4);
  Refused([&] { session.VerifyStep({3,4,1,4}); });
  Refused([&] { session.Step({3,4,5}); });
  assert(!session.Poisoned() && !model.batches);
  auto events = session.VerifyStep({1,2,3,4});
  assert(model.batches==1);
  size_t event = 0;
  for (int i=0;i<4;++i) {
    const auto& b = model.banks[i];
    assert(b.kept==1+accepted[i] && b.rollbacks==int(i!=0));
    uint32_t state = 0;
    for (int id : {10,11,12+i}) Fake::Next(state,id);
    int next = prefill[i].token;
    for (int j=0;j<b.kept;++j) {
      const auto& e = events.at(event++);
      next = Fake::Next(state,next);
      assert(e.kind==CRUCIBLE_EVENT_TOKEN && e.request_id==uint64_t(i+1) && e.token==next);
    }
    if (i==0) {
      const auto& done = events.at(event++);
      assert(done.kind==CRUCIBLE_EVENT_DONE && done.request_id==1 && done.draft_steps==1);
      assert(done.draft_proposed==3 && done.draft_accepted==3);
    }
    assert(state==b.state);
  }
  assert(event==events.size());
  session.Close(2);
  Refused([&] { session.Close(2); });
  Refused([&] { session.Open(3,r); });
  Refused([&] { session.VerifyStep({3,2}); });
  // Slot zero is free. Resume the longer live state in slot one instead.
  r.ids = {10,11,13,prefill[1].token,29};
  const int restores = model.restores;
  auto reopened = session.Open(2,r).front();
  assert(reopened.cached_tokens==4 && reopened.slot_generation>prefill[1].slot_generation);
  assert(model.selected==1 && model.restores==restores);
  session.PrefillBatch({2});
  session.Step({4,2,3});
  session.Close(2);
  session.Close(4);
  assert(!session.Poisoned());
}
void CheckInterleave() {
  Packed model;
  NemoSession session(model,2048,true,0,true,3);
  OpenRequest r;
  r.ids = {5};
  r.spec = 3;
  r.max_tokens = 2;
  session.Open(1,r);
  r.max_tokens = 4;
  session.Open(2,r);
  session.PrefillBatch({1,2});
  r.ids.assign(1025,25);
  r.max_tokens = 1;
  session.Open(3,r);
  int calls = 0;
  auto part = [&](const Events& ev) {
    ++calls;
    if (calls==1) {
      assert(ev.size()==3 && ev[0].request_id==1 && ev[1].kind==CRUCIBLE_EVENT_DONE);
    } else assert(ev.size()==size_t(calls==3 ? 2 : 1));
    assert(ev.back().request_id==2 && (ev.back().kind==CRUCIBLE_EVENT_DONE)==(calls==3));
  };
  Refused([&] { session.Prefill(3,{2,3},10,part); });
  Refused([&] { session.Prefill(3,{2,1},10,{}); });
  assert(!calls && !model.batches && !model.banks[2].end);
  assert(session.Prefill(3,{1,2},10,part).empty() && model.banks[2].end==512);
  assert(session.Prefill(3,{2},10,part).empty() && model.banks[2].end==1024);
  assert(session.Prefill(3,{2},10,part).back().kind==CRUCIBLE_EVENT_DONE);
  assert(calls==3 && model.batches==3 && model.banks[2].end==1025);
}
void CheckLayerBoundaryInterleave() {
  // 1. Schedule invariants: never pause before 'E' (a_->shortcut live), never at 0 or 71,
  //    and total passes never exceed the raw 72-layer InterleavePasses(every, 72) budget.
  for (int every = 1; every <= 71; ++every) {
    int raw = 0;
    for (int l = 0; l < int(kPattern.size()); ++l) {
      raw += NemoLayerMatch(l, every);
      if (NemoInterleaveAfterLayer(l, every)) {
        assert(l >= 1 && l + 1 < int(kPattern.size()));
        assert(kPattern[size_t(l) + 1] != 'E');
      }
    }
    assert(NemoInterleavePasses(every) <= raw);
  }
  assert(NemoInterleavePasses(8) == 9);
  std::vector<int> at8;
  for (int l = 0; l < int(kPattern.size()); ++l)
    if (NemoInterleaveAfterLayer(l, 8)) at8.push_back(l);
  assert((at8 == std::vector<int>{3, 11, 19, 28, 35, 44, 51, 60, 67}));

  struct LayerInterleaveModel : Packed {
    int pause_callbacks = 0;
    int max_rebase_len = 0;
    int PassRows() const override { return 4096; }
    bool SupportsLayerInterleave() const override { return true; }
    bool NeedsRebase() const override { return true; }
    void FinishTail(std::span<const int> tail, int pos, bool) override {
      max_rebase_len = std::max(max_rebase_len, int(tail.size()));
      auto& b = banks[selected];
      b.state = b.prompt;
      b.end = pos;
      b.Prefill(tail, pos, 0, true);
    }
    void Prefill(std::span<const int> ids, int pos, int rows, bool mtp) override {
      const int prefill_slot = selected;
      if (Pause().run && int(ids.size()) >= 256) {
        const int every = Pause().every;
        for (int layer = 0; layer < int(kPattern.size()); ++layer) {
          if (NemoInterleaveAfterLayer(layer, every)) {
            LayerPause saved = Pause();
            ClearPause();
            ++pause_callbacks;
            saved.run();
            assert(selected == prefill_slot);
            RestorePause(std::move(saved));
          }
        }
      }
      Packed::Prefill(ids, pos, rows, mtp);
    }
  };

  // 2. Multi-slot Info() advertises 2048 contended / 4096 full; 1-slot stays 4096.
  {
    LayerInterleaveModel m1;
    NemoSession s1(m1, 8192, true, 0, true, 1);
    assert(s1.Info().pass_rows == 4096 && s1.Info().full_pass_rows == 4096);
  }
  LayerInterleaveModel model;
  NemoSession session(model, 8192, true, 1, true, 4);
  assert(session.Info().pass_rows == 2048 && session.Info().full_pass_rows == 4096);

  // 3. Contended 2048-row chunk runs 9 layer-boundary passes, prunes decoder 1 when it finishes
  //    on pass 1, and steps only decoder 2 for passes 2..9 while keeping exact prefill state.
  OpenRequest d1;
  d1.ids = {5, 6};
  d1.spec = 3;
  d1.max_tokens = 2;
  d1.default_stop = false;
  session.Open(1, d1);
  OpenRequest d2 = d1;
  d2.ids = {7, 8};
  d2.max_tokens = 64;
  session.Open(2, d2);
  session.PrefillBatch({1, 2});

  OpenRequest pf;
  pf.ids.assign(2176, 17);
  pf.max_tokens = 1;
  pf.default_stop = false;
  session.Open(3, pf);

  int part_calls = 0;
  int d1_done_pass = 0;
  int d2_passes = 0;
  auto part = [&](const Events& ev) {
    ++part_calls;
    bool saw_d1 = false, saw_d2 = false;
    for (const auto& e : ev) {
      if (e.request_id == 1) {
        saw_d1 = true;
        if (e.kind == CRUCIBLE_EVENT_DONE) d1_done_pass = part_calls;
      }
      if (e.request_id == 2 && e.kind == CRUCIBLE_EVENT_TOKEN) saw_d2 = true;
    }
    if (part_calls == 1) assert(saw_d1 && d1_done_pass == 1 && saw_d2);
    else assert(!saw_d1 && saw_d2);
    ++d2_passes;
  };
  // Invalid decoder list must be rejected before any prefill work.
  Refused([&] { session.Prefill(3, {2, 3}, 8, part); });
  assert(part_calls == 0 && model.pause_callbacks == 0 && model.banks[2].end == 0);

  // Chunk 1: 2048 rows -> 9 mid-chunk layer-boundary passes.
  assert(session.Prefill(3, {1, 2}, 8, part).empty());
  assert(model.banks[2].end == 2048 && part_calls == 9 && model.pause_callbacks == 9 && d2_passes == 9);

  // Chunk 2: remaining 128 rows (< 256) -> single pre-chunk VerifyStep fallback (no layer pauses).
  const int callbacks_before_tail = model.pause_callbacks;
  const auto final_ev = session.Prefill(3, {2}, 8, part);
  assert(final_ev.size() == 2 && final_ev.back().kind == CRUCIBLE_EVENT_DONE);
  assert(model.banks[2].end == 2176 && part_calls == 10 && model.pause_callbacks == callbacks_before_tail);
  uint32_t expected_state = 0;
  int expected_tok = 0;
  for (int tok : pf.ids) expected_tok = Fake::Next(expected_state, tok);
  assert(final_ev.front().token == expected_tok && model.banks[2].state == expected_state);

  // 4. Split sub-spans inside a 2048-row chunk (cache_prefix_tokens = 1024) stay within budget.
  OpenRequest split_req;
  split_req.ids.assign(2048, 19);
  split_req.cache_prefix_tokens = 1024;
  split_req.max_tokens = 1;
  split_req.default_stop = false;
  session.Open(4, split_req);
  int split_parts = 0;
  const auto split_ev = session.Prefill(4, {2}, 8, [&](const Events&) { ++split_parts; });
  assert(split_ev.size() == 2 && split_ev.back().kind == CRUCIBLE_EVENT_DONE);
  assert(split_parts >= 1 && split_parts <= NemoInterleavePasses(8));

  // 4b. M1 regression: split sub-spans ALL <256 rows (400 split at 200) must still yield once
  //     via the M1 fallback (zero mid-layer pause callbacks) and emit the exact final token.
  OpenRequest small_split;
  small_split.ids.assign(400, 23);
  small_split.cache_prefix_tokens = 200;
  small_split.max_tokens = 1;
  small_split.default_stop = false;
  session.Open(6, small_split);
  const int callbacks_before_small_split = model.pause_callbacks;
  int small_split_parts = 0;
  const auto small_split_ev = session.Prefill(6, {2}, 8, [&](const Events&) { ++small_split_parts; });
  assert(small_split_ev.size() == 2 && small_split_ev.back().kind == CRUCIBLE_EVENT_DONE);
  assert(small_split_parts == 1 && model.pause_callbacks == callbacks_before_small_split);
  uint32_t ss_state = 0;
  int ss_tok = 0;
  for (int tok : small_split.ids) ss_tok = Fake::Next(ss_state, tok);
  assert(small_split_ev.front().token == ss_tok);

  // 4c. M2 regression: contended prefill WITHOUT interleave decoders (e.g., --prefill-interleave 0
  //     or backpressured decoders) must stay at 512-row chunks, not 2048.
  OpenRequest unint;
  unint.ids.assign(1025, 29);
  unint.max_tokens = 1;
  unint.default_stop = false;
  session.Open(7, unint);
  const int slot7 = model.selected;
  assert(session.Prefill(7, {}, 0, {}).empty() && model.banks[slot7].end == 512);
  assert(session.Prefill(7, {}, 0, {}).empty() && model.banks[slot7].end == 1024);
  assert(session.Prefill(7, {}, 0, {}).back().kind == CRUCIBLE_EVENT_DONE && model.banks[slot7].end == 1025);

  // 5. Release() rebase cap stays bounded at 512 even though Info().pass_rows == 2048.
  OpenRequest long_reply;
  long_reply.ids = {1, 2, 3};
  long_reply.max_tokens = 1024;
  long_reply.default_stop = false;
  session.Open(5, long_reply);
  session.PrefillBatch({5});
  for (int i = 0; i < 600; ++i) session.Step({5});
  session.Close(5);
  assert(model.max_rebase_len == 512);
  session.Close(2);
  std::puts("NemoChonk layer-boundary interleave test passed");
}
void CheckUncontendedMultiSlotPrefill() {
  struct Wide : Packed {
    int PassRows() const override { return 4096; }
  } model;
  const int full = model.PassRows();
  NemoSession session(model,8192,true,0,true,4);
  const auto info = session.Info();
  assert(info.PrefillChunkRows(false)==4096 && info.PrefillChunkRows(true)==512);
  // The scheduler's row count applies only to an interleaved chunk, and never grows it.
  assert(info.PrefillChunkRows(true,true,512)==512 && info.PrefillChunkRows(true,true,8192)==info.pass_rows);
  assert(info.PrefillChunkRows(true,false,768)==512 && info.PrefillChunkRows(false,false,768)==4096);
  const SessionInfo exact{4,8192,256};
  assert(exact.PrefillChunkRows(false)==256 && exact.PrefillChunkRows(true)==256);
  // 1. No active decoders: a multi-slot session must advance by full PassRows() chunks.
  OpenRequest big;
  big.ids.assign(full+500,25);
  big.max_tokens = 34;
  big.default_stop = false;
  session.Open(1,big);
  assert(session.Prefill(1,{},0,{}).empty() && model.banks[0].end==full);
  assert(session.Prefill(1,{},0,{}).front().kind==CRUCIBLE_EVENT_TOKEN && model.banks[0].end==full+500);
  // 2. Slot 1 is now actively decoding. Slot 2 prefill must drop back to 512-row chunks
  // even when the caller passes an empty decoders vector.
  OpenRequest second;
  second.ids.assign(1025,26);
  second.max_tokens = 1;
  session.Open(2,second);
  for (int i=0; i<32; ++i) {
    auto ev = session.VerifyStep({1});
    assert(ev.size()==1 && ev.front().kind==CRUCIBLE_EVENT_TOKEN && !model.banks[1].end);
  }
  assert(session.Prefill(2,{},0,{}).empty() && model.banks[1].end==512);
  // 3. Even if the last active decoder finishes inside the interleaved part callback,
  // this chunk must stay at 512 rows so NemoServe and NemoSession stay in lockstep.
  int part_calls = 0;
  auto part = [&](const Events& ev) {
    ++part_calls;
    assert(ev.back().request_id==1 && ev.back().kind==CRUCIBLE_EVENT_DONE);
  };
  assert(session.Prefill(2,{1},10,part).empty() && part_calls==1 && model.banks[1].end==1024);
  // 4. Now slot 1 is closed (idle): a fresh long prompt on slot 3 uses full PassRows() chunks again.
  assert(session.Prefill(2,{},0,{}).back().kind==CRUCIBLE_EVENT_DONE && model.banks[1].end==1025);
  OpenRequest third;
  third.ids.assign(full+150,27);
  third.max_tokens = 1;
  session.Open(3,third);
  assert(session.Prefill(3,{},0,{}).empty() && model.banks[model.selected].end==full);
  assert(session.Prefill(3,{},0,{}).back().kind==CRUCIBLE_EVENT_DONE && model.banks[model.selected].end==full+150);
}
void CheckBoundedClose() {
  struct Replay : Packed {
    bool NeedsRebase() const override { return true; }
    void FinishTail(std::span<const int> tail,int pos,bool) override {
      auto& b=banks[selected];
      b.state=b.prompt;
      b.end=pos;
      b.Prefill(tail,pos,0,true);
    }
  } model;
  NemoSession session(model,2048,true,0,true,2);
  OpenRequest r;
  r.default_stop=false;
  r.ids={1,2,3};
  r.max_tokens=1024;
  session.Open(1,r);
  r.ids[1]=7;
  session.Open(2,r);
  r.ids[1]=2;
  r.ids.push_back(session.PrefillBatch({1,2})[0].token);
  for (int i=0;i<600;++i) r.ids.push_back(session.Step({1})[0].token);
  session.Close(1);
  const size_t saved=3+session.Info().pass_rows;
  assert(model.banks[0].end==int(saved));
  assert(session.Open(3,r).front().cached_tokens==saved);
  uint32_t state=0;
  int next=0;
  for (int token:r.ids) next=Fake::Next(state,token);
  assert(session.PrefillBatch({3})[0].token==next);
  assert(session.Step({2})[0].completion_tokens==2);
  session.Close(2);
  session.Close(3);
}
void CheckLiveChoice() {
  Packed model;
  NemoSession session(model,128,true,0,true,3);
  OpenRequest r;
  r.max_tokens = 1;
  r.ids = {7,8};
  session.Open(1,r);
  r.ids.push_back(9);
  session.Open(2,r);
  r.ids.push_back(10);
  r.tenant[0] = 1;
  session.Open(3,r);
  session.PrefillBatch({1,2,3});
  r.ids.push_back(11);
  r.tenant[0] = 0;
  assert(session.Open(4,r).front().cached_tokens==3 && model.selected==1);
  // Slot one is now busy. Do not reuse its state or another tenant's.
  assert(session.Open(5,r).front().cached_tokens==2 && model.selected==0);
  r.tenant[0] = 1;
  assert(session.Open(6,r).front().cached_tokens==4 && model.selected==2);
  assert(!model.restores);
  auto events = session.PrefillBatch({6,5,4});
  assert(events.size()==6 && events[0].token==events[2].token && events[2].token==events[4].token);
}
void CheckSharedCache() {
  struct Large : Packed {
    size_t SnapshotBytes(int, bool) const override { return 400*1024; }
  } model;
  NemoSession session(model,1024,true,1,false,3);
  OpenRequest r;
  r.ids={17,18,19};
  r.shared_prefix_tokens=2;
  r.max_tokens=5;
  session.Open(1,r);
  session.PrefillBatch({1});
  // A second slot branches from a checkpoint while the producer decodes.
  r.ids.back()=20;
  assert(session.Open(2,r).front().cached_tokens==2 && model.restores==1);
  session.PrefillBatch({2});
  r.tenant[0]=1;
  assert(!session.Open(3,r).front().cached_tokens);
  session.Close(3);
  r.tenant[0]=0;
  r.ids.back()=19;
  assert(session.Open(3,r).front().cached_tokens==2);  // slot 1's full prompt was LRU
  session.PrefillBatch({3});
  auto events = session.Step({3,2,1});
  assert(events.size()==3 && events[0].token==events[2].token);
  session.Close(3);
  session.Close(2);
  session.Close(1);
  r.cache_control="bypass";
  assert(!session.Open(3,r).front().cached_tokens);
  session.PrefillBatch({3});
  session.Close(3);
  r.cache_control="auto";
  assert(session.Open(1,r).front().cached_tokens==3);
  session.Close(1);
}
// Compare every packed token and logprob to an uncached scalar AR run.
// A close discards only the unread suffix of that client's reference.
Events Scalar(const OpenRequest& r) {
  Fake model;
  model.competing = true;
  NemoSession session(model,128,true);
  session.Open(1,r);
  Events expected = session.PrefillBatch({1});
  while (expected.back().kind!=CRUCIBLE_EVENT_DONE) {
    auto step = session.Step({1});
    expected.insert(expected.end(),step.begin(),step.end());
  }
  return expected;
}
void FuzzPacked() {
  Packed model;
  for (auto& b : model.banks) b.competing = true;
  NemoSession session(model,128,true,1,true,kMaxSlots);
  struct Client {
    Events expected;
    uint64_t generation = 0;
    size_t cursor = 0;
    bool active = false;
  };
  std::array<Client,kMaxSlots> clients;
  int finished = 0, cancelled = 0, hits = 0;
  auto check = [&](const std::vector<uint64_t>& ids, const Events& events) {
    size_t offset = 0;
    for (auto id : ids) {
      auto& c = clients[id-1];
      assert(offset<events.size() && events[offset].request_id==id);
      while (offset<events.size() && events[offset].request_id==id) {
        const auto& e = events[offset++];
        const auto& ref = c.expected.at(c.cursor++);
        assert(c.active && e.slot_generation==c.generation && e.kind==ref.kind);
        assert(e.completion_tokens==ref.completion_tokens && e.stopped==ref.stopped && e.token==ref.token);
        assert(e.logprobs.size()==ref.logprobs.size());
        for (size_t i=0;i<e.logprobs.size();++i) {
          assert(e.logprobs[i].id==ref.logprobs[i].id && e.logprobs[i].logprob==ref.logprobs[i].logprob);
        }
        if (e.kind==CRUCIBLE_EVENT_DONE) {
          assert(e.draft_proposed>=e.draft_accepted && c.cursor==c.expected.size());
          c.active = false;
          ++finished;
        }
      }
    }
    assert(offset==events.size());
  };
  std::mt19937 rng(2408);
  for (int trial=0;trial<384;++trial) {
    std::vector<uint64_t> pending, active;
    for (size_t i=0;i<clients.size();++i) {
      auto& c = clients[i];
      if (c.active) continue;
      OpenRequest r;
      r.ids = {12,13,14,int(rng()%32)};
      r.cache_prefix_tokens = 3;
      r.tenant[0] = rng()%2;
      if (rng()%5==0) r.cache_control = rng()%2 ? "refresh" : "bypass";
      r.max_tokens = rng()%18;
      r.spec = rng()%4;
      r.stop_ids = {6,12};
      r.seed = rng();
      r.temperature = rng()%2 ? .7 : 0;
      r.min_p = .005;
      r.top_logprobs = 2;
      if (rng()%4==0) r.presence_penalty = .5;
      if (rng()%3==0) {
        r.phases.in_thinking = true;
        r.phases.think_end_id = 10;
        r.phases.think_moe_top_k = 1 + rng()%32;
        r.phases.think_moe_alpha_norm = rng()%2;
        r.phases.output_sampling = crucible::sampling::Options{1,0,1,.005,rng()};
      }
      c.expected = Scalar(r);
      const auto opened = session.Open(i+1,r).front();
      assert(opened.slot_generation>c.generation && opened.cached_tokens<=r.ids.size());
      if (r.cache_control!="auto") assert(!opened.cached_tokens);
      hits += opened.cached_tokens>0;
      c.generation = opened.slot_generation;
      c.cursor = 0;
      c.active = true;
      pending.push_back(i+1);
    }
    std::shuffle(pending.begin(),pending.end(),rng);
    if (!pending.empty()) check(pending,session.PrefillBatch(pending));
    for (size_t i=0;i<clients.size();++i) {
      if (!clients[i].active) continue;
      if (rng()%17==0) {
        session.Close(i+1);
        clients[i].active = false;
        ++cancelled;
      } else active.push_back(i+1);
    }
    if (active.empty()) continue;
    for (auto& b : model.banks) {
      b.limit = rng()%4;
      b.draft_limit = 1+rng()%3;
    }
    std::shuffle(active.begin(),active.end(),rng);
    if (rng()%3==0) active.resize(1+rng()%active.size());
    check(active,rng()%4 ? session.VerifyStep(active) : session.Step(active));
  }
  for (size_t i=0;i<clients.size();++i) if (clients[i].active) session.Close(i+1);
  assert(finished>200 && cancelled>50 && hits>200 && !session.Poisoned());
}
// A miss must keep the full requested tree depth and the greedy screen.
void CheckLookupDispatch() {
  struct Constant : Fake {
    Race race{};
    std::vector<int> depths;
    void SetRace(Race r) override { race=r; }
    void Target(std::span<const int> ids,int pos,int rows) override {
      Fake::Target(ids,pos,rows);
      greedy.fill(3);
    }
    std::vector<int> Propose(int,int,int depth) override { return std::vector<int>(depth,3); }
    void DecodeBatch(std::span<const DecodeRow> rows,const AcceptRows& accept) override {
      assert(rows.size()==1 && rows.front().mtp && race.screen && race.temperature==0);
      const auto& r=rows.front();
      depths.push_back(r.lookup.empty() ? r.depth : -int(r.lookup.size()));
      Model::DecodeBatch(rows,accept);
    }
  } model;
  NemoSession session(model,1024,true);
  for (int spec:{3,5}) for (int lookup:{0,7}) for (bool repeat:{false,true}) {
    OpenRequest r;
    r.spec=spec;
    r.lookup=lookup;
    r.lookup_min=8;
    r.cache_control="bypass";
    r.max_tokens=7;
    r.ids={4,5,6,7,8,9,10,3,3,3,3,3,3,2,4,5,6,7,8,9,10};
    if (!repeat) r.ids[7]=42;
    model.depths.clear();
    session.Open(1,r);
    auto events=session.PrefillBatch({1});
    while (events.back().kind!=CRUCIBLE_EVENT_DONE) events=session.SpecStep(1);
    assert(events.back().completion_tokens==7);
    if (lookup && repeat) assert(model.depths==std::vector<int>{-5});
    else assert((model.depths==std::vector<int>{spec,1}));
  }
  // Eight prompt IDs plus the prefill draw are just enough for one overlapping match.
  for (int n:{7,8}) {
    OpenRequest r;
    r.ids.assign(n,3);
    r.max_tokens=3;
    r.lookup=7;
    r.spec=5;
    r.cache_control="bypass";
    model.depths.clear();
    session.Open(1,r);
    session.PrefillBatch({1});
    assert(session.SpecStep(1).back().kind==CRUCIBLE_EVENT_DONE);
    assert(model.depths==std::vector<int>{n==8 ? -1 : 1});
  }
}

// Force the same suffix with all eight possible rollback frontiers. The
// checksum includes all committed inputs, even when the output repeats.
void CheckLookup() {
  struct Copy : Fake {
    int prompt=10;
    void Target(std::span<const int> ids,int pos,int rows) override {
      Fake::Target(ids,pos,rows);
      for (int i=0;i<rows;++i) greedy[i]=pos+int(ids.size())-rows+i==prompt-1 ? 31 : 3;
    }
  } model;
  NemoSession session(model,65536,true);
  std::mt19937 rng(632);
  for (int trial=0;trial<128;++trial) {
    OpenRequest r;
    r.lookup=7;
    r.lookup_min=1;
    r.spec=trial%2 ? 3 : 0;
    r.max_tokens=10+rng()%12;
    r.cache_control="bypass";
    r.default_stop=false;
    r.ids={31,3,3,3,3,3,3,3,10,11};
    // Retrieve the only occurrence even if it precedes a long intervening file.
    if (trial>=120) r.ids.resize(32791,11);
    model.prompt=int(r.ids.size());
    const int match=trial%8;
    if (match<7) r.ids[1+match]=17;
    session.Open(1,r);
    Events start;
    do { start=session.PrefillBatch({1}); } while (start.empty());
    assert(start.front().token==31);
    auto events=session.SpecStep(1);
    assert(events.front().draft_proposed==7 && int(events.size())==1+match);
    int n=1;
    for (;;) {
      for (const auto& e:events) {
        if (e.kind==CRUCIBLE_EVENT_DONE) break;
        assert(e.token==3);
        ++n;
      }
      if (events.back().kind==CRUCIBLE_EVENT_DONE) break;
      events=session.SpecStep(1);
    }
    uint32_t sum=0;
    for (int id:r.ids) Fake::Next(sum,id);
    Fake::Next(sum,31);
    for (int i=2;i<n;++i) Fake::Next(sum,3);
    assert(n==r.max_tokens && model.state==sum);
  }
}
// A paged mock with dynamic segments for the decode hot-path tests (issue #168).
struct HotPathPagedMock : Packed {
  int alloc_calls = 0, extract_kv_calls = 0;
  bool SupportsPagedKv() const override { return true; }
  uint32_t ConfigureKvPool(uint32_t req, int n, bool live) override {
    Configure(n, live);
    return req;
  }
  uint32_t ConfigureDynamicKvPool(uint32_t pps, uint32_t init, uint32_t, int n, bool live) override {
    Configure(n, live);
    return pps * init;
  }
  void AllocateKvSegment(uint32_t) override { ++alloc_calls; }
  bool TryAllocateKvSegment(uint32_t seg) override {
    AllocateKvSegment(seg);
    return true;
  }
  void FreeKvSegment(uint32_t) override {}
  void CopyPageRows(int32_t, int, int32_t, int, int, bool) override {}
  void BindSlotPages(int, std::span<const int32_t>) override {}
  void CopyOverflowToPage(int, int32_t, int, bool) override {}
  void ExtractGdpCheckpoint(int slot, uint8_t* dst) override {
    // CapturePagedCheckpoint zero-initializes the 31.67 MiB buffer; avoid re-faulting all pages on every mock capture.
    std::memcpy(dst, &banks[slot].state, sizeof(uint32_t));
    std::memcpy(dst + 4, &banks[slot].end, sizeof(int));
  }
  bool ExtractPromptGdpCheckpoint(int slot, uint8_t* dst) override {
    std::memcpy(dst, &banks[slot].prompt, sizeof(uint32_t));
    std::memcpy(dst + 4, &banks[slot].prompt_end, sizeof(int));
    return true;
  }
  void RestoreGdpCheckpoint(int slot, const uint8_t* src) override {
    std::memcpy(&banks[slot].state, src, sizeof(uint32_t));
    std::memcpy(&banks[slot].end, src + 4, sizeof(int));
  }
  void ExtractKvPage(int32_t, uint8_t* dst) override {
    ++extract_kv_calls;
    std::memset(dst, 0x5A, crucible::kNemoPagePayloadBytes);
  }
  void RestoreKvPage(int32_t, const uint8_t*) override {}
  void TransferPartialTail(int, int, int, uint8_t*, bool, bool) override {}
};

// H1 regression: paged KV pool 2*N+2 pool_room guard and pinned prefill exclusion in LIFO.
void CheckPagedLayerInterleavePinning() {
  struct PagedLayerMock : HotPathPagedMock {
    int pause_callbacks = 0;
    int PassRows() const override { return 4096; }
    bool SupportsLayerInterleave() const override { return true; }
    void Prefill(std::span<const int> ids, int pos, int rows, bool mtp) override {
      const int prefill_slot = selected;
      if (Pause().run && int(ids.size()) >= 256) {
        const int every = Pause().every;
        for (int layer = 0; layer < int(kPattern.size()); ++layer) {
          if (NemoInterleaveAfterLayer(layer, every)) {
            LayerPause saved = Pause();
            ClearPause();
            ++pause_callbacks;
            saved.run();
            assert(selected == prefill_slot);
            RestorePause(std::move(saved));
          }
        }
      }
      HotPathPagedMock::Prefill(ids, pos, rows, mtp);
    }
  };
  auto run_paged_case = [](uint32_t extra_free, bool expect_mid_chunk) {
    PagedLayerMock pm;
    NemoPagedOptions opts;
    // 3 decoders (1 page each after open) + 512-token prefiller (8 pages) = 11 active pages + extra_free.
    opts.kv_pool_pages = 11 + extra_free;
    opts.kv_pages_per_segment = 11 + extra_free;
    opts.kv_min_segments = 1;
    opts.kv_max_segments = 1;
    NemoSession ps(pm, 4096, true, 0, true, 4, {}, opts);
    OpenRequest dec;
    dec.ids.assign(62, 11);
    dec.spec = 3;
    dec.max_tokens = 32;
    dec.default_stop = false;
    for (uint64_t id = 1; id <= 3; ++id) {
      dec.ids[0] = int(100 + id);
      ps.Open(id, dec);
      ps.PrefillBatch({id});
    }
    OpenRequest pre;
    pre.ids.assign(512, 42);
    pre.max_tokens = 1;
    pre.default_stop = false;
    ps.Open(4, pre);
    bool saw_pool_limit = false;
    int parts = 0;
    ps.Prefill(4, {1, 2, 3}, 8, [&](const Events& ev) {
      ++parts;
      for (const auto& e : ev) {
        if (e.pool_limit) saw_pool_limit = true;
      }
    });
    assert(!saw_pool_limit);
    assert(parts >= 1);
    if (expect_mid_chunk) assert(pm.pause_callbacks >= 1);
    else assert(pm.pause_callbacks == 0);
  };
  run_paged_case(5, false);  // Old N+2=5 threshold: now safely falls back to pre-chunk.
  run_paged_case(7, false);  // Still < 2*N+2=8: falls back to pre-chunk.
  run_paged_case(8, true);   // Exactly 2*N+2=8: enters mid-chunk layer interleave cleanly.

  // Direct KvPagePool::NewestActiveSequence(pinned_seq) check: excluding newest prefiller P
  // selects newer decoder D3 -> D2 -> D1 in strict LIFO order without breaking.
  crucible::KvPagePoolConfig pool_cfg;
  pool_cfg.total_pages = 32;
  crucible::KvPagePool pool(pool_cfg);
  const crucible::StateTenant ten{};
  const std::vector<int> t1(64, 1), t2(64, 2), t3(64, 3), tp(64, 4);
  assert(pool.OpenSequence(11, ten, t1, {}, {1, 1}, 1));
  assert(pool.OpenSequence(12, ten, t2, {}, {2, 2}, 2));
  assert(pool.OpenSequence(13, ten, t3, {}, {3, 3}, 3));
  assert(pool.OpenSequence(14, ten, tp, {}, {4, 4}, 4));
  assert(pool.NewestActiveSequence(0) == std::optional<uint64_t>(14));
  assert(pool.NewestActiveSequence(14) == std::optional<uint64_t>(13));
  pool.ReleaseSequence(13, false);
  assert(pool.NewestActiveSequence(14) == std::optional<uint64_t>(12));
  pool.ReleaseSequence(12, false);
  assert(pool.NewestActiveSequence(14) == std::optional<uint64_t>(11));
  std::puts("NemoChonk paged layer-boundary interleave pinning test passed");
}

static void WriteSmallFile(const std::filesystem::path& p, const std::string& s) {
  std::ofstream f(p);
  f << s;
}

// Issue #168: with --state-dir, every decode step read NVMe hwmon sysfs (a temp*_input read is a
// SMART admin command to the drive) and /proc pressure files on the GPU submission thread.
// gpu_busy fell to 57%. The decode path must do no sysfs or procfs reads; a sampler thread
// refreshes the temperature, and segment contraction runs only on the maintenance path.
void CheckDecodeHotPathDoesNoHostProbes() {
  namespace fs = std::filesystem;
  const fs::path root = fs::path("/tmp") / ("crucible-nemo-hotpath-" + std::to_string(::getpid()));
  fs::remove_all(root);
  const fs::path hw = root / "hwmon";
  fs::create_directories(hw / "hwmon0");
  WriteSmallFile(hw / "hwmon0/name", "nvme\n");
  WriteSmallFile(hw / "hwmon0/temp1_label", "Composite\n");
  WriteSmallFile(hw / "hwmon0/temp1_input", "41000\n");
  {
    HotPathPagedMock model;
    NemoPagedOptions opts;
    opts.kv_pages_per_segment = 4;
    opts.kv_min_segments = 1;
    opts.kv_max_segments = 4;
    opts.reserve_bytes = 1ULL << 30;
    opts.state_dir = (root / "state").string();
    opts.state_disk_gib = 1;
    opts.state_disk_max_temp_c = 73;
    opts.state_disk_write_gib_per_day = 10;
    NemoSession session(model, 1024, true, 64, true, 2, {}, opts);
    std::atomic<int> pressure_probes{0};
    session.SetHostPressureProbeForTest([&] {
      ++pressure_probes;
      return HostPressureSample{64ULL << 30, 0.0, true, {}, false, {}};
    });
    auto& thermal = session.ThermalReaderForTest();
    thermal.SetHwmonRootForTest(hw);
    thermal.SetSamplePeriodForTest(std::chrono::milliseconds(0));
    assert(thermal.RefreshNow() == 41.0);

    // Leave 2 segments with cold pages so a contraction check is possible on every step.
    OpenRequest big;
    big.ids.resize(320);
    for (int i = 0; i < 320; ++i) big.ids[i] = 7000 + i;
    big.max_tokens = 2;
    big.default_stop = false;
    session.Open(1, big);
    session.PrefillBatch({1});
    session.Close(1);
    assert(session.PagePool()->AllocatedSegments() == 2);
    assert(session.PagePool()->CanShrinkTailSegment());

    OpenRequest r;
    r.ids.resize(60);
    for (int i = 0; i < 60; ++i) r.ids[i] = 300 + i;
    r.max_tokens = 40;  // crosses the 64-token page boundary, needs no new segment
    r.default_stop = false;
    const auto ev = session.Open(2, r);
    assert(ev.front().kind == CRUCIBLE_EVENT_OPENED);
    session.PrefillBatch({2});

    const uint64_t thread_probes = NvmeThermalReader::SysfsProbesOnThisThread();
    const uint64_t drm_probes = HostPressureReader::DrmProbesOnThisThread();
    const int pressure_before = pressure_probes.load();
    const uint32_t expands_before = uint32_t(session.PagePool()->Stats().segment_expands);
    // Stop before the last token: request completion (Release) may contract, by design.
    for (int step = 0; step < 30; ++step) {
      for (const auto& e : session.Step({2})) assert(e.kind != CRUCIBLE_EVENT_DONE);
    }
    assert(uint32_t(session.PagePool()->Stats().segment_expands) == expands_before);
    assert(pressure_probes.load() == pressure_before);
    assert(NvmeThermalReader::SysfsProbesOnThisThread() == thread_probes);
    assert(HostPressureReader::DrmProbesOnThisThread() == drm_probes);
    // The 1 Hz kv-pool status poll reports the temperature without a sysfs probe.
    assert(session.KvPoolStatusJson().find("\"nvme_temp_c\":41.0") != std::string::npos);
    assert(NvmeThermalReader::SysfsProbesOnThisThread() == thread_probes);

    // The sampler thread still publishes fresh readings for the spill thermal gate. It reads the
    // resolved temp*_input paths and does not scan the hwmon root again, so a missing name file
    // does not matter now.
    std::filesystem::remove(hw / "hwmon0/name");
    // Replace the file atomically: the 1 ms sampler must not read it half-written.
    WriteSmallFile(hw / "hwmon0/temp1_input.new", "52000\n");
    std::filesystem::rename(hw / "hwmon0/temp1_input.new", hw / "hwmon0/temp1_input");
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (thermal.CachedCelsius() != 52.0 && std::chrono::steady_clock::now() < deadline) std::this_thread::yield();
    assert(thermal.CachedCelsius() == 52.0);
    assert(NvmeThermalReader::SysfsProbesOnThisThread() == thread_probes);

    // The maintenance path still contracts segments. The GPU counters refresh on their own thread.
    session.TickMaintenance();
    assert(pressure_probes.load() > pressure_before);
    assert(HostPressureReader::DrmProbesOnThisThread() == drm_probes);
  }
  fs::remove_all(root);
  std::puts("NemoChonk decode hot path does no sysfs or procfs probes (#168) passed");
}
// Review of #168: the gate failed open after hot removal. 87 C, then the device went away (inf),
// then the next scan found no NVMe and published the nominal 40 C of a host without NVMe; when
// the drive came back at 87 C the reader kept the empty layout for up to 60 s. A device that was
// seen and then lost must keep the gate closed until discovery finds it again, and a reading that
// the sampler failed to refresh must expire.
void CheckThermalGateStaysClosedAfterDeviceLoss() {
  namespace fs = std::filesystem;
  const fs::path hw = fs::path("/tmp") / ("crucible-nemo-hwmon-loss-" + std::to_string(::getpid()));
  fs::remove_all(hw);
  fs::create_directories(hw);
  auto attach = [&](const char* milli_c) {
    fs::create_directories(hw / "hwmon0");
    WriteSmallFile(hw / "hwmon0/name", "nvme\n");
    WriteSmallFile(hw / "hwmon0/temp1_label", "Composite\n");
    WriteSmallFile(hw / "hwmon0/temp1_input", milli_c);
  };
  NvmeThermalReader reader;
  reader.SetHwmonRootForTest(hw);
  // A host that never had an NVMe device keeps the nominal reading.
  assert(reader.RefreshNow() == 40.0);
  attach("87000\n");
  assert(reader.RefreshNow() == 87.0);  // no NVMe before: every sample retries discovery
  fs::remove_all(hw / "hwmon0");
  assert(std::isinf(reader.RefreshNow()));
  assert(std::isinf(reader.RefreshNow()));
  assert(std::isinf(reader.CachedCelsius()));
  attach("87000\n");
  assert(reader.RefreshNow() == 87.0);
  // A reading older than the maximum age reads as +inf, so a stalled sampler closes the gate.
  reader.SetMaxReadingAgeForTest(std::chrono::milliseconds(1));
  std::this_thread::sleep_for(std::chrono::milliseconds(5));
  assert(std::isinf(reader.CachedCelsius()));
  reader.SetMaxReadingAgeForTest(std::chrono::seconds(5));
  assert(reader.CachedCelsius() == 87.0);
  fs::remove_all(hw);
  std::puts("NemoChonk thermal gate stays closed after NVMe device loss passed");
}

// Live traffic showed cold_evictions 168 with segment_expands 0 and 64 GiB free RAM: the pool
// evicted cached pages of active conversations although it could grow. It must grow a segment
// while host headroom permits, and evict cold pages only at the host or GTT ceiling.
void CheckExpandBeforeEvictingColdPages() {
  auto run = [](HostPressureSample sample) {
    HotPathPagedMock model;
    NemoPagedOptions opts;
    opts.kv_pages_per_segment = 4;
    opts.kv_min_segments = 1;
    opts.kv_max_segments = 4;
    opts.reserve_bytes = 8ULL << 30;
    NemoSession session(model, 1024, true, 64, true, 2, {}, opts);
    session.SetHostPressureOverrideForTest(sample);
    OpenRequest a;
    a.ids.resize(192);
    for (int i = 0; i < 192; ++i) a.ids[i] = 100 + i;
    a.max_tokens = 2;
    a.default_stop = false;
    session.Open(1, a);
    session.PrefillBatch({1});
    session.Close(1);
    assert(session.PagePool()->Counts().cold_cached_pages == 3);
    OpenRequest b = a;
    for (int i = 0; i < 192; ++i) b.ids[i] = 9000 + i;
    session.Open(2, b);
    session.PrefillBatch({2});
    session.Close(2);
    session.PagePool()->CheckInvariants();
    // No --state-dir: no thermal sampler, so the status reports no temperature.
    assert(session.KvPoolStatusJson().find("\"nvme_temp_c\":null") != std::string::npos);
    return std::pair{session.PagePool()->Stats().segment_expands, session.PagePool()->Stats().cold_evictions};
  };
  const auto [roomy_expands, roomy_evictions] = run(HostPressureSample{64ULL << 30, 0.0, true, {}, false, {}});
  assert(roomy_expands >= 1);
  assert(roomy_evictions == 0);
  // At the host ceiling (available RAM below the reserve) cold pages are the only source.
  const auto [tight_expands, tight_evictions] = run(HostPressureSample{4ULL << 30, 0.0, true, {}, false, {}});
  assert(tight_expands == 0);
  assert(tight_evictions >= 1);
  // Inside an LXC container MemAvailable shows the host total and misses GPU allocations. The
  // GTT counters near their total must stop the expansion.
  HostPressureSample lxc{120ULL << 30, 0.0, true, {}, false, {}};
  lxc.gpu = GpuMemCounters{/*gtt_used=*/99ULL << 30, /*gtt_total=*/100ULL << 30, /*vram_used=*/0, /*vram_total=*/0,
                           /*pool_bytes_at_sample=*/0};
  const auto [gtt_expands, gtt_evictions] = run(lxc);
  assert(gtt_expands == 0);
  assert(gtt_evictions >= 1);
  // The same counters with room to spare do not block it.
  lxc.gpu->gtt_used = 40ULL << 30;
  const auto [gtt_ok_expands, gtt_ok_evictions] = run(lxc);
  assert(gtt_ok_expands >= 1);
  assert(gtt_ok_evictions == 0);

  // The amdgpu counters come from the card with the largest GTT; connectors are skipped. The
  // reader keeps the last reading and the pool size at that time for later decisions.
  {
    namespace fs = std::filesystem;
    const fs::path drm = fs::path("/tmp") / ("crucible-drm-test-" + std::to_string(::getpid()));
    fs::remove_all(drm);
    assert(!HostPressureReader::ProbeDrm(drm).has_value());
    fs::create_directories(drm / "card0/device");
    fs::create_directories(drm / "card0-DP-1/device");
    fs::create_directories(drm / "card1/device");
    WriteSmallFile(drm / "card0/device/mem_info_gtt_total", "107374182400\n");
    WriteSmallFile(drm / "card0/device/mem_info_gtt_used", "53687091200\n");
    WriteSmallFile(drm / "card0/device/mem_info_vram_total", "536870912\n");
    WriteSmallFile(drm / "card0/device/mem_info_vram_used", "268435456\n");
    WriteSmallFile(drm / "card0-DP-1/device/mem_info_gtt_total", "999999999999\n");
    WriteSmallFile(drm / "card0-DP-1/device/mem_info_gtt_used", "0\n");
    WriteSmallFile(drm / "card1/device/mem_info_gtt_total", "1073741824\n");
    WriteSmallFile(drm / "card1/device/mem_info_gtt_used", "0\n");
    const auto g = HostPressureReader::ProbeDrm(drm);
    assert(g.has_value() && g->gtt_total == (100ULL << 30) && g->gtt_used == (50ULL << 30));
    assert(g->vram_total == (512ULL << 20) && g->vram_used == (256ULL << 20));
    HostPressureReader reader;
    reader.SetDrmRootForTest(drm);
    reader.SetProbeHookForTest([] { return HostPressureSample{120ULL << 30, 0.0, true, {}, false, {}}; });
    assert(!reader.ReadFresh().gpu.has_value());
    reader.RefreshGpuMem(/*pool_bytes=*/10ULL << 30);
    const auto s = reader.ReadFresh();
    assert(s.gpu.has_value() && s.gpu->pool_bytes_at_sample == (10ULL << 30));
    // 100 GiB GTT + 0.5 GiB VRAM, 50.25 GiB used, 8 GiB reserve: a 40 GiB segment fits, until the
    // pool itself grows by 10 GiB after the reading.
    assert(GpuMemHasRoomForSegment(s, 10ULL << 30, 40ULL << 30, 8ULL << 30));
    assert(!GpuMemHasRoomForSegment(s, 20ULL << 30, 40ULL << 30, 8ULL << 30));
    fs::remove_all(drm);
  }
  std::puts("NemoChonk expands segments before it evicts cold pages passed");
}
// #207: the two-page prefix spans the last two segments and fits exactly at the idle cap.
static void CheckIdleContraction(double seconds, bool cache) {
  HotPathPagedMock model;
  NemoPagedOptions opts;
  opts.kv_pages_per_segment = 2;
  opts.kv_min_segments = 2;
  opts.kv_max_segments = 3;
  opts.idle_shrink_seconds = seconds;
  NemoSession session(model, 1024, true, 64, true, 2, {}, opts);
  session.SetHostPressureOverrideForTest(crucible::nemochonk::HostPressureSample{64ULL << 30, 0.0, true, {}, false, {}});
  OpenRequest pin;
  pin.ids.assign(192, 11);
  pin.max_tokens = 2;
  pin.default_stop = false;
  OpenRequest prefix = pin;
  prefix.ids.assign(128, 22);
  session.Open(1, pin);
  session.Open(2, prefix);
  if (cache) session.PrefillBatch({2});
  session.Close(2);
  session.Close(1);
  const auto& pool = *session.PagePool();
  assert(pool.AllocatedSegments() == 3);
  assert(pool.Counts().cold_cached_pages == (cache ? 2u : 0u));
  assert(pool.SegmentSnapshots().back().pages_cold == (cache ? 1u : 0u));
  session.AdvanceTimeForTest(std::chrono::seconds(3600));
  session.TickMaintenance();
  assert(pool.AllocatedSegments() == (seconds == 0.0 ? 3u : 2u));  // A usable cold page of the tail moves.
  assert(pool.Stats().cold_evictions == 0);
  if (cache) {
    prefix.ids.push_back(42);
    assert(session.Open(3, prefix).front().cached_tokens == 128);
    session.Close(3);
  }
  pin.ids.assign(1, 91);
  session.Open(4, pin);
  session.SetHostPressureOverrideForTest(crucible::nemochonk::HostPressureSample{opts.reserve_bytes, 10.0, true, {}, false, {}});
  session.TickMaintenance();
  assert(pool.AllocatedSegments() == 2);
  assert(pool.Counts().active_unique_pages == 1);
  assert(pool.Stats().cold_evictions == 0);  // Each page has room in the other segments.
  const auto json = session.KvPoolStatusJson();
  assert(json.find(R"("idle_shrink_evicted_pages":0)") != std::string::npos);
  assert(json.find(R"("pressure_shrink_evicted_pages":0)") != std::string::npos);
  session.Close(4);
  pool.CheckInvariants();
}

// #297: with an age limit, one tick releases every segment that only expired cold pages keep.
static void CheckColdMaxIdle(double limit) {
  HotPathPagedMock model;
  NemoPagedOptions opts;
  opts.kv_pages_per_segment = 2;
  opts.kv_min_segments = 1;
  opts.kv_max_segments = 3;
  opts.idle_shrink_seconds = 45.0;
  opts.cold_max_idle_seconds = limit;
  NemoSession session(model, 1024, true, 64, true, 2, {}, opts);
  session.SetHostPressureOverrideForTest(crucible::nemochonk::HostPressureSample{64ULL << 30, 0.0, true, {}, false, {}});
  OpenRequest pin;
  pin.ids.assign(192, 11);
  pin.max_tokens = 2;
  pin.default_stop = false;
  OpenRequest prefix = pin;
  prefix.ids.assign(192, 22);
  session.Open(1, pin);
  session.Open(2, prefix);
  session.PrefillBatch({2});
  session.Close(2);
  session.Close(1);
  const auto& pool = *session.PagePool();
  assert(pool.AllocatedSegments() == 3);
  assert(pool.Counts().cold_cached_pages == 3u);
  assert(pool.SegmentSnapshots().back().pages_cold == 2u);
  session.TickMaintenance();
  session.AdvanceTimeForTest(std::chrono::seconds(590));
  session.TickMaintenance();
  assert(pool.AllocatedSegments() == 3 && pool.Stats().cold_evictions == 0);
  // A hit restarts the age.
  prefix.ids.push_back(42);
  assert(session.Open(3, prefix).front().cached_tokens == 192);
  session.Close(3);
  session.AdvanceTimeForTest(std::chrono::seconds(2));
  session.TickMaintenance();
  session.AdvanceTimeForTest(std::chrono::seconds(590));
  session.TickMaintenance();
  assert(pool.AllocatedSegments() == 3 && pool.Stats().cold_evictions == 0);
  session.AdvanceTimeForTest(std::chrono::seconds(46));
  session.TickMaintenance();
  assert(pool.AllocatedSegments() == (limit > 0.0 ? 1u : 3u));
  assert(pool.Stats().idle_shrink_evicted_pages == (limit > 0.0 ? 3u : 0u));
  assert(pool.Stats().pressure_shrink_evicted_pages == 0);
  pool.CheckInvariants();
}

// #334: maintenance can move pages, so an exception in it leaves the session state uncertain.
static void CheckFailedMaintenancePoisons() {
  HotPathPagedMock model;
  NemoPagedOptions opts;
  opts.kv_pages_per_segment = 2;
  opts.kv_min_segments = 1;
  opts.kv_max_segments = 3;
  NemoSession session(model, 1024, true, 64, true, 2, {}, opts);
  session.SetHostPressureOverrideForTest(crucible::nemochonk::HostPressureSample{64ULL << 30, 0.0, true, {}, false, {}});
  OpenRequest request;
  request.ids.assign(192, 11);
  request.max_tokens = 2;
  request.default_stop = false;
  session.Open(1, request);
  session.Close(1);
  assert(session.PagePool()->AllocatedSegments() == 2 && !session.KvPoolStatusJson().empty());
  int probes = 0;
  session.SetHostPressureOverrideForTest(std::nullopt);
  session.SetHostPressureProbeForTest([&]() -> crucible::nemochonk::HostPressureSample {
    ++probes;
    throw std::runtime_error("injected maintenance failure");
  });
  bool threw = false;
  try { session.TickMaintenance(); } catch (const std::runtime_error&) { threw = true; }
  assert(threw && probes == 1 && session.Poisoned());
  // A poisoned session leaves the pool alone and reports no pool.
  session.TickMaintenance();
  assert(session.KvPoolStatusJson().empty() && probes == 1);
}

// Field report (v0.49.0, 4 sessions at 85K-210K tokens): the pool stayed at 8 of 121 segments and
// evicted each session's cached tail with about 60 GB free, so the hit rate fell from 93-100% to 80%.
// Four sessions that grow past the allocated segments must expand, not evict, while headroom remains.
void CheckFourSessionsExpandWithoutEvicting() {
  HotPathPagedMock model;
  NemoPagedOptions opts;
  opts.kv_pages_per_segment = 4;
  opts.kv_min_segments = 1;
  opts.kv_max_segments = 32;
  opts.reserve_bytes = 8ULL << 30;
  NemoSession session(model, 4096, true, 4096, true, 4, {}, opts);
  session.SetHostPressureOverrideForTest(HostPressureSample{64ULL << 30, 0.0, true, {}, false, {}});
  std::array<OpenRequest, 4> conv;
  for (int c = 0; c < 4; ++c) {
    conv[c].ids.resize(150);
    for (int i = 0; i < 150; ++i) conv[c].ids[i] = 1000 * (c + 1) + i;
    conv[c].max_tokens = 6;
    conv[c].default_stop = false;
  }
  for (int turn = 0; turn < 3; ++turn) {
    // All 4 sessions are live together, as in multi-agent traffic.
    for (int c = 0; c < 4; ++c) {
      const auto ev = session.Open(uint64_t(1000 + 100 * turn + c), conv[c]);
      assert(ev.front().kind == CRUCIBLE_EVENT_OPENED);
      if (turn > 0) assert(ev.front().cached_tokens > 0);
    }
    std::vector<uint64_t> ids;
    for (int c = 0; c < 4; ++c) ids.push_back(uint64_t(1000 + 100 * turn + c));
    std::array<std::vector<int>, 4> gen;
    auto collect = [&](const Events& evs) {
      for (const auto& e : evs) {
        if (e.kind != CRUCIBLE_EVENT_TOKEN) continue;
        for (int c = 0; c < 4; ++c) if (e.request_id == uint64_t(1000 + 100 * turn + c)) gen[c].push_back(e.token);
      }
    };
    collect(session.PrefillBatch(ids));
    for (int step = 0; step < 16; ++step) {
      std::vector<uint64_t> live;
      for (int c = 0; c < 4; ++c) if (int(gen[c].size()) < conv[c].max_tokens) live.push_back(ids[c]);
      if (live.empty()) break;
      collect(session.Step(live));
    }
    for (int c = 0; c < 4; ++c) {
      conv[c].ids.insert(conv[c].ids.end(), gen[c].begin(), gen[c].end());
      for (int i = 0; i < 90; ++i) conv[c].ids.push_back(50000 + 1000 * c + 100 * turn + i);
    }
  }
  session.PagePool()->CheckInvariants();
  assert(session.PagePool()->Stats().segment_expands > 0);
  assert(session.PagePool()->Stats().cold_evictions == 0);
  std::puts("NemoChonk 4 growing sessions expand without evicting passed");
}

// Runs one turn to completion and returns the generated tokens.
static std::vector<int> RunTurn(NemoSession& session, uint64_t id, const OpenRequest& r, int* cached = nullptr) {
  const auto opened = session.Open(id, r);
  assert(opened.front().kind == CRUCIBLE_EVENT_OPENED);
  if (cached) *cached = opened.front().cached_tokens;
  std::vector<int> out;
  bool done = false;
  for (const auto& e : session.PrefillBatch({id})) {
    if (e.kind == CRUCIBLE_EVENT_TOKEN) out.push_back(e.token);
    done = done || e.kind == CRUCIBLE_EVENT_DONE;
  }
  while (!done) {
    for (const auto& e : session.Step({id})) {
      if (e.kind == CRUCIBLE_EVENT_TOKEN) out.push_back(e.token);
      done = done || e.kind == CRUCIBLE_EVENT_DONE;
    }
  }
  return out;
}

// Live traffic grew by about 60 MiB per turn: each turn added 2 off-grid checkpoints (prompt end
// and turn end) with a 30 MiB GDP state, and the older ones on the same conversation stayed.
void CheckOffGridCheckpointsSupersededAndPruned() {
  HotPathPagedMock model;
  NemoPagedOptions opts;
  opts.kv_pool_pages = 64;
  NemoSession session(model, 4096, true, 4096, true, 2, {}, opts);
  OpenRequest r;
  r.ids.resize(100);
  for (int i = 0; i < 100; ++i) r.ids[i] = 200 + i;
  r.default_stop = false;
  OpenRequest last_prompt;
  size_t prev_turn_end = 0;
  for (int turn = 0; turn < 5; ++turn) {
    // Direct reuse must keep committed rows past the multi-slot rebase limit.
    r.max_tokens = turn == 0 ? 601 : 9;
    int cached = 0;
    last_prompt = r;
    const auto gen = RunTurn(session, uint64_t(10 + turn), r, &cached);
    // Each turn resumes from the previous turn end (prompt + generated tokens except the last).
    assert(size_t(cached) == prev_turn_end);
    uint32_t state = 0;
    int next = 0;
    for (int token : r.ids) next = Fake::Next(state, token);
    assert(gen.front() == next);
    prev_turn_end = r.ids.size() + gen.size() - 1;
    // Prompt end and turn end of the newest turn only, not 2 more per turn.
    assert(session.OffGridCheckpointCountForTest() == 2);
    r.ids.insert(r.ids.end(), gen.begin(), gen.end());
    for (int i = 0; i < 13; ++i) r.ids.push_back(5000 + 31 * turn + i);
  }
  // A regenerate of the last turn still resumes from its prompt-end checkpoint.
  int regen_cached = 0;
  RunTurn(session, 99, last_prompt, &regen_cached);
  assert(size_t(regen_cached) == last_prompt.ids.size());

  // Once the pages under the checkpoints are evicted (no spill tier), maintenance drops them.
  assert(session.OffGridCheckpointCountForTest() > 0);
  session.SpillColdPages(1000);
  assert(session.PagePool()->Counts().cold_cached_pages == 0);
  session.TickMaintenance();
  assert(session.OffGridCheckpointCountForTest() == 0);
  assert(session.OffGridCheckpointBytesForTest() == 0);

  // A shared_prefix_tokens checkpoint (a system prompt that other conversations reuse) stays.
  {
    HotPathPagedMock shared_model;
    NemoSession shared_session(shared_model, 4096, true, 4096, true, 2, {}, opts);
    OpenRequest s = r;
    s.ids.resize(100);
    s.shared_prefix_tokens = 70;
    for (int turn = 0; turn < 3; ++turn) {
      const auto gen = RunTurn(shared_session, uint64_t(200 + turn), s);
      assert(shared_session.OffGridCheckpointCountForTest() == 3);
      for (const auto& c : shared_session.CheckpointsForTest().OffGrid())
        assert((c.record.shared_use != 0) == (c.TokenCount() == 70));
      s.ids.insert(s.ids.end(), gen.begin(), gen.end());
      for (int i = 0; i < 13; ++i) s.ids.push_back(7000 + 31 * turn + i);
    }
    OpenRequest other = s;
    other.ids.resize(70);
    for (int i = 0; i < 20; ++i) other.ids.push_back(9100 + i);
    const auto hit = shared_session.Open(300, other);
    assert(hit.front().cached_tokens == 70);
    shared_session.Close(300);
  }
  std::puts("NemoChonk off-grid checkpoints superseded and pruned passed");
}

// Issue #375: a busy conversation saves a grid checkpoint and a turn end in each turn. The store holds 8. The idle
// conversation keeps its checkpoint, so its next turn computes only the new tokens.
void CheckIdleConversationKeepsItsCheckpoint() {
  HotPathPagedMock model;
  NemoPagedOptions opts;
  opts.kv_pool_pages = 128;
  NemoSession session(model, 4096, true, 256, true, 2, {}, opts);
  const auto turn = [&](std::vector<int>& ids, uint64_t id) {
    OpenRequest r;
    r.ids = ids;
    r.max_tokens = 1;
    r.default_stop = false;
    int cached = 0;
    RunTurn(session, id, r, &cached);
    assert(session.HostCheckpointBytesForTest() <= size_t(256) << 20);
    return size_t(cached);
  };
  const auto add = [](std::vector<int>& ids, size_t tokens, int seed) {
    for (size_t i = 0; i < tokens; ++i) ids.push_back(seed + int(i));
  };
  std::vector<int> idle, busy;
  add(idle, 384, 1000);
  assert(turn(idle, 1) == 0);
  for (int t = 0; t < 14; ++t) {
    add(busy, 128, 20000 + 200 * t);
    assert(turn(busy, uint64_t(10 + t)) + 128 == busy.size());
  }
  assert(session.PagePool()->Stats().cold_evictions == 0);
  add(idle, 20, 9000);
  assert(turn(idle, 100) == 384);
  std::puts("NemoChonk idle conversation keeps its checkpoint passed");
}

// Review of the supersede rule: it dropped explicit branch points. The test_cache.cc n=83
// sequence (prompt with cache_prefix_tokens=76, a follow-up turn, then a branch at 76) resumed
// from 76 on main and from 0 with the rule. A checkpoint that a later request marks as shared must
// gain the same protection, even when that request restores past the boundary and never captures.
void CheckBranchCheckpointsSurviveSupersede() {
  NemoPagedOptions opts;
  opts.kv_pool_pages = 64;
  {
    HotPathPagedMock model;
    NemoSession session(model, 4096, true, 4096, true, 2, {}, opts);
    OpenRequest first;
    first.ids = {1, 17};
    for (int i = 2; i < 83 - 8; ++i) first.ids.push_back(1000 + (i * 719) % 13000);
    first.ids.insert(first.ids.end(), {18, 3, 14603, 1460, 1032, 1050, 1063, 4});
    first.max_tokens = 9;
    first.default_stop = false;
    first.cache_prefix_tokens = 83 - 7;
    const auto reply = RunTurn(session, 1, first);
    OpenRequest append = first;
    append.ids.insert(append.ids.end(), reply.begin(), reply.end());
    append.ids.insert(append.ids.end(), {2, 3, 110870, 4});
    int append_cached = 0;
    RunTurn(session, 2, append, &append_cached);
    assert(append_cached == 83 + 9 - 1);
    OpenRequest branch = first;
    branch.ids.resize(size_t(first.cache_prefix_tokens));
    branch.ids.insert(branch.ids.end(), {3, 1032, 4});
    int branch_cached = 0;
    RunTurn(session, 3, branch, &branch_cached);
    assert(branch_cached == 76);
  }
  {
    HotPathPagedMock model;
    NemoSession session(model, 4096, true, 4096, true, 2, {}, opts);
    OpenRequest first;
    first.ids.resize(70);
    for (int i = 0; i < 70; ++i) first.ids[i] = 400 + i;
    first.max_tokens = 5;
    first.default_stop = false;
    const auto gen = RunTurn(session, 10, first);
    // The second turn names the first prompt as shared after the fact.
    OpenRequest second = first;
    second.ids.insert(second.ids.end(), gen.begin(), gen.end());
    for (int i = 0; i < 13; ++i) second.ids.push_back(6000 + i);
    second.shared_prefix_tokens = 70;
    int second_cached = 0;
    RunTurn(session, 11, second, &second_cached);
    assert(second_cached > second.shared_prefix_tokens);
    const auto& tails = session.CheckpointsForTest().OffGrid();
    assert(std::ranges::any_of(tails, [](const auto& c) { return c.TokenCount() == 70 && c.record.shared_use; }));
    OpenRequest other = first;
    for (int i = 0; i < 20; ++i) other.ids.push_back(9200 + i);
    int other_cached = 0;
    RunTurn(session, 12, other, &other_cached);
    assert(other_cached == 70);
  }
  {
    HotPathPagedMock model;
    NemoSession session(model, 4096, true, 256, true, 2, {}, opts);
    OpenRequest r;
    r.ids.assign(128, 55);
    r.max_tokens = 1;
    r.default_stop = false;
    r.shared_prefix_tokens = 64;
    RunTurn(session, 20, r);
    const auto start = [&] {
      const auto& entries = session.CheckpointsForTest().Grid();
      for (const auto& [id, entry] : entries) {
        const auto meta = session.PagePool()->GetNodeGdpCheckpoint(entry.node);
        if (meta && meta->checkpoint_id == id && meta->token_pos == 64) return entry.record.shared_use;
      }
      return uint64_t(0);
    };
    const auto first_hint = start();
    assert(first_hint);
    r.ids.push_back(56);
    const auto opened = session.Open(21, r);
    assert(opened.front().cached_tokens == 128 && start() > first_hint);
    session.Close(21);
  }
  std::puts("NemoChonk branch checkpoints survive supersede passed");
}

// Review of orphan pruning: a page under a checkpoint can be on its way to SSD (queued or being
// written) with its tree node already gone. HasPage() is false until the write ends, so pruning
// dropped the checkpoint (a shared one too), and the next request reloaded the page from SSD but
// could not resume from the checkpoint.
void CheckOrphanPruneWaitsForPendingSpills() {
  namespace fs = std::filesystem;
  const fs::path dir = fs::path("/tmp") / ("crucible-nemo-prune-pending-" + std::to_string(::getpid()));
  fs::remove_all(dir);
  {
    HotPathPagedMock model;
    NemoPagedOptions opts;
    opts.kv_pool_pages = 64;
    opts.state_dir = dir.string();
    opts.state_disk_gib = 1;
    opts.state_disk_write_gib_per_day = 10;
    opts.state_disk_write_delay_ms = 250;
    NemoSession session(model, 4096, true, 4096, true, 2, {}, opts);
    session.SetNvmeTempOverrideForTest(45.0);
    session.SetHostPressureOverrideForTest(HostPressureSample{64ULL << 30, 0.0, true, {}, false, {}});
    OpenRequest s;
    s.ids.resize(100);
    for (int i = 0; i < 100; ++i) s.ids[i] = 800 + i;
    s.shared_prefix_tokens = 70;
    s.max_tokens = 5;
    s.default_stop = false;
    RunTurn(session, 1, s);
    session.FlushSpills();  // write-throughs from Close
    const size_t before = session.OffGridCheckpointCountForTest();
    assert(before > 0);
    assert(session.SpillColdPages(1000) > 0);
    session.TickMaintenance();  // the spill writes are still queued (250 ms each)
    assert(session.OffGridCheckpointCountForTest() == before);
    session.FlushSpills();
    session.TickMaintenance();
    assert(session.OffGridCheckpointCountForTest() == before);
    OpenRequest other = s;
    other.ids.resize(70);
    for (int i = 0; i < 20; ++i) other.ids.push_back(9300 + i);
    int cached = 0;
    RunTurn(session, 2, other, &cached);
    assert(cached == 70);
  }
  fs::remove_all(dir);
  std::puts("NemoChonk orphan prune waits for pending spills passed");
}

// Review of the GTT check: the pool adds its own growth since the last reading, but other processes
// can allocate GPU memory during long decode, and the counters were read only at open and tick.
// They must refresh on a background thread, an expired reading must block growth once counters
// were readable, and VRAM counts only when both of its counters are readable.
void CheckGpuCountersRefreshInBackground() {
  namespace fs = std::filesystem;
  const fs::path drm = fs::path("/tmp") / ("crucible-drm-bg-" + std::to_string(::getpid()));
  fs::remove_all(drm);
  fs::create_directories(drm / "card0/device");
  auto put = [&](const char* name, uint64_t gib) {
    WriteSmallFile(drm / "card0/device" / (std::string(name) + ".new"), std::to_string(gib << 30) + "\n");
    fs::rename(drm / "card0/device" / (std::string(name) + ".new"), drm / "card0/device" / name);
  };
  put("mem_info_gtt_total", 100);
  put("mem_info_gtt_used", 90);
  constexpr uint64_t kSeg = 1ULL << 30, kReserve = 8ULL << 30, kPool = 10ULL << 30;
  {
    HostPressureReader reader;
    reader.SetDrmRootForTest(drm);
    reader.SetProbeHookForTest([] { return HostPressureSample{120ULL << 30, 0.0, true, {}, false, {}}; });
    reader.NotePoolBytes(kPool);
    reader.StartGpuSampler(std::chrono::milliseconds(1));
    assert(GpuMemHasRoomForSegment(reader.ReadFresh(), kPool, kSeg, kReserve));
    // Another process allocates 2 GiB; the pool itself does not grow.
    put("mem_info_gtt_used", 92);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (std::chrono::steady_clock::now() < deadline) {
      const auto s = reader.ReadFresh();
      if (s.gpu.has_value() && s.gpu->gtt_used == (92ULL << 30)) break;
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    assert(!GpuMemHasRoomForSegment(reader.ReadFresh(), kPool, kSeg, kReserve));
    // Counters that were readable and are now gone block growth.
    put("mem_info_gtt_used", 50);
    reader.StopGpuSampler();
    reader.SetGpuMaxAgeForTest(std::chrono::milliseconds(1));
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
    assert(reader.ReadFresh().gpu_stale);
    assert(!GpuMemHasRoomForSegment(reader.ReadFresh(), kPool, kSeg, kReserve));
  }
  // VRAM total without VRAM used must not add capacity.
  put("mem_info_gtt_used", 92);
  put("mem_info_vram_total", 16);
  const auto g = HostPressureReader::ProbeDrm(drm);
  assert(g.has_value() && g->vram_total == 0 && g->vram_used == 0);
  put("mem_info_vram_used", 16);
  const auto both = HostPressureReader::ProbeDrm(drm);
  assert(both.has_value() && both->vram_total == (16ULL << 30) && both->vram_used == (16ULL << 30));
  fs::remove_all(drm);
  std::puts("NemoChonk GPU counters refresh in the background passed");
}
void CheckRouteSpans() {
  Fake model;
  assert(!model.Routed());
  const MoeRoute wide{32,true};
  model.WithRoutes({&wide,1},[&] {
    assert(model.RouteRows(0,4096,40960)==1280);
    assert(model.RouteRows(3840,256,40960)==256);
    const MoeRoute mixed[]={{8,false},{8,false},{8,true},{10,false},{10,false},{12,true}};
    model.WithRoutes(mixed,[&] {
      assert(model.RouteRows(0,6,20480)==2);
      assert(model.RouteRows(2,4,20480)==1);
      assert(model.RouteRows(3,3,20480)==2);
      assert(model.RouteAt(5).top_k==12);
    });
    assert(model.RouteAt(0)==wide);
  });
  assert(!model.Routed());
}

void CheckThinkingRoutes() {
  struct Trace : Fake {
    std::vector<int> widths;
    std::vector<int> Propose(int id,int pos,int depth) override {
      auto result=Fake::Propose(id,pos,depth);
      if (pos==2) result.front()=35;  // The route alone must stop a matching draft.
      return result;
    }
    void Target(std::span<const int> ids, int pos, int rows) override {
      Fake::Target(ids,pos,rows);
      const auto route=RouteAt(0);
      assert(route.alpha_norm==(route.top_k!=kTop));
      widths.insert(widths.end(),ids.size(),route.top_k);
      if (pos==0 && rows) greedy[0]=9;
      if (pos==2 && rows) greedy[0]=35;
    }
  } model;
  NemoSession session(model,1024,true,1,true);
  OpenRequest r;
  r.ids={1,34};
  r.max_tokens=8;
  r.spec=3;
  r.phases.in_thinking=true;
  r.phases.think_end_id=35;
  r.phases.think_moe_alpha_norm=true;
  for (int k : {-1,0,33}) {
    r.phases.think_moe_top_k=k;
    Refused([&] { session.Open(1,r); });
  }
  r.phases.think_moe_top_k=12;
  session.Open(1,r);
  session.PrefillBatch({1});
  const auto close=session.VerifyStep({1});
  assert(close.size()==1 && close.front().token==35);
  // Four tentative rows, then one replayed root. Replay must also use the thinking route.
  assert(model.proposed==3 && model.widths==std::vector<int>({10,10,12,12,12,12,12}));
  session.VerifyStep({1});
  assert(model.proposed==6 && model.rollbacks==2);
  assert(std::all_of(model.widths.begin()+7,model.widths.end(),[](int k){return k==kTop;}));
  session.Close(1);
  r.ids={1,34,9,35,7};
  r.phases.in_thinking=false;
  r.phases.think_moe_end=6;
  Refused([&] { session.Open(1,r); });
  r.phases.think_moe_end=3;
  r.phases.think_moe_start=4;
  Refused([&] { session.Open(1,r); });
  r.phases.think_moe_start=2;
  model.widths.clear();
  assert(session.Open(1,r).front().cached_tokens==2);
  session.PrefillBatch({1});
  assert(model.widths==std::vector<int>({12,10,10}));
  session.Close(1);
  r.phases={};
  assert(session.Open(1,r).front().cached_tokens==2);
  session.Close(1);
}

// Every draft matches, including the delimiters. A pass that commits one row too
// many will use the old route or the old packet on the next input.
struct PhaseTrace : Fake {
  static constexpr std::array script{31,16,15,7,9,16,2,4,5};
  static constexpr int prompt=script.size()+1;
  struct Trace {
    Race race{};
    std::vector<MoeRoute> routes;
    std::vector<Race> races;
    int first_window=0;
  } traces[4];
  int slot=0;
  void Select(int i) override { slot=i; }
  void SetRace(Race race) override { traces[slot].race=race; }
  std::vector<int> Propose(int,int pos,int depth) override {
    assert(!Routed());
    auto first=script.begin()+(pos-prompt+1);
    return {first,first+depth};
  }
  void Target(std::span<const int> input,int pos,int rows) override {
    auto& t=traces[slot];
    if (pos==prompt && rows) t.first_window=rows;
    std::fill(scores.begin(),scores.end(),-100.f);
    for (int i=0;i<rows;++i) {
      const int n=pos+int(input.size())-rows+i-prompt+1;
      Score(i,script.at(n));
      if (n==5 && slot==2) scores[32*i+17]=99.5f;
    }
    t.routes.resize(pos);
    t.races.resize(pos);
    for (size_t i=0;i<input.size();++i) {
      t.routes.push_back(RouteAt(i));
      t.races.push_back(t.race);
    }
  }
  void Rollback(std::span<const int> kept,int pos) override { Target(kept,pos,0); }
  void Commit(std::span<const int>,int,bool) override {}
};

static auto PhaseRun(int slots,int spec,int lookup) {
  PhaseTrace model;
  NemoSession session(model,128,true,0,false,slots);
  const auto& script=PhaseTrace::script;
  std::array<std::vector<int>,4> tokens;
  std::vector<uint64_t> ids;
  constexpr int widths[]={12,10,32,32};
  for (int i=0;i<slots;++i) {
    OpenRequest r;
    r.ids.assign(script.begin(),script.end());
    r.ids.push_back(1);
    r.max_tokens=script.size();
    r.default_stop=false;
    r.spec=spec;
    r.lookup=lookup;
    r.lookup_min=1;
    r.temperature=.6; r.min_p=.005; r.seed=42;
    auto& p=r.phases;
    p.in_thinking=true; p.think_end_id=15; p.think_moe_top_k=widths[i];
    p.think_moe_alpha_norm=i==3;
    p.tool_start_id=9; p.tool_end_id=2;
    p.output_sampling=crucible::sampling::Options{};
    p.tool_sampling=crucible::sampling::Options{1,0,1,.005,42};
    if (i==2) { p.tool_sampling->temperature=0; p.tool_sampling->presence_penalty=1; }
    if (i==3) p.tool_sampling->top_k=1;
    ids.push_back(i+1);
    session.Open(i+1,r);
  }
  auto events=session.PrefillBatch(ids);
  for (;;) {
    for (const auto& e:events) {
      if (e.kind==CRUCIBLE_EVENT_TOKEN) tokens[e.request_id-1].push_back(e.token);
      else { assert(e.kind==CRUCIBLE_EVENT_DONE); std::erase(ids,e.request_id); }
    }
    if (ids.empty()) break;
    events=session.VerifyStep(ids);
  }
  for (int i=0;i<slots;++i) {
    const auto& t=model.traces[i];
    assert(t.first_window==(lookup ? 8 : 1+std::min(3,spec)));
    assert(t.routes.size()==PhaseTrace::prompt+script.size()-1);
    for (size_t j=0;j<t.routes.size();++j) {
      const int n=int(j)-PhaseTrace::prompt+1;
      const bool thinking=n<=2, tool=n==5 || n==6;
      const MoeRoute expected=n>0 && thinking ? MoeRoute{widths[i],i==3} : MoeRoute{};
      assert(t.routes[j]==expected);
      const auto& race=t.races[j];
      assert(race.screen==(!tool || i<2));
      assert(race.temperature==(thinking ? .6 : tool && i<2 ? 1. : 0.));
      if (race.temperature) assert(race.seed==42);
    }
    auto expected=script;
    if (i==2) expected[5]=17;  // Presence penalty includes token 16 from thinking.
    assert(std::ranges::equal(tokens[i],expected));
  }
  return tokens;
}

void CheckOptionalThinking() {
  struct Direct : Fake {
    Race race{};
    int first=0;
    bool resumed=false;
    void SetRace(Race r) override { race=r; }
    void Target(std::span<const int> ids,int pos,int rows) override {
      Fake::Target(ids,pos,rows);
      if (!pos || (resumed && pos==3)) {
        assert(RouteAt(0).top_k==(pos ? 12 : kTop));
        if (rows) greedy[0]=first;
      } else {
        const bool thinking=resumed || first==kThinkStart;
        assert(RouteAt(0).top_k==(thinking ? 12 : kTop));
        assert(race.temperature==(thinking ? 0 : first==kToolCalls ? .7 : .5));
      }
    }
  } model;
  NemoSession session(model,64,true);
  for (int last:{4,8}) for (int first:{kThinkStart,kToolCalls,1234}) {
    OpenRequest r;
    r.max_tokens=2;
    r.phases.in_thinking=true; r.phases.think_end_id=kThinkEnd; r.phases.think_moe_top_k=12;
    r.phases.output_sampling=crucible::sampling::Options{.5,0,1,.005,42};
    r.phases.tool_sampling=crucible::sampling::Options{.7,0,1,.005,42};
    r.phases.tool_start_id=kToolCalls; r.phases.tool_end_id=kEos;
    model.first=first;
    // A replay may end on either optional opening marker without starting a new turn.
    for (auto [boundary,start] : {std::pair{-1,-1}, {2,-1}, {3,-1}, {-1,3}, {3,3}}) {
      model.resumed=boundary==3 || start==3;
      r.phases.think_moe_start=start;
      if (model.resumed) r.ids={1,3,4,kThinkStart,123,last};
      else r.ids={1,last};
      r.penalty_prompt=boundary;
      session.Open(1,r);
      assert(session.PrefillBatch({1}).front().token==first);
      session.Step({1});
    }
  }
}

void CheckPhaseSpeculation() {
  for (int slots:{1,4}) {
    const auto teacher=PhaseRun(slots,0,0);
    for (int spec:{0,3,5}) {
      assert(PhaseRun(slots,spec,7)==teacher);
      if (spec) assert(PhaseRun(slots,spec,0)==teacher);
    }
  }
}

// Unlike the general paging mock, include every routing decision in the recurrent
// state. Keep both halves in the logits so equal predictions cannot hide a mismatch.
struct RoutedModel : HotPathPagedMock {
  bool paged = true, rebase = false, ablated = false;
  int close_at = -1;
  std::vector<std::array<float, 40>> logits;
  bool SupportsPagedKv() const override { return paged; }
  bool NeedsRebase() const override { return rebase; }
  bool AblateRequestMode() const override { return true; }
  void SetAblate(bool value) override { ablated = value; }
  static uint32_t Advance(uint32_t state, int token, MoeRoute route, bool ablate) {
    const uint32_t mode = route.top_k + 64u * route.alpha_norm + 128u * ablate + 256u * route.bias;
    return (state ^ (mode * 1000003u + token)) * 16777619u;
  }
  static auto Head(uint32_t state, bool close, int close_token = kThinkEnd) {
    std::array<float, 40> scores{};
    scores[0] = float(state >> 16);
    scores[1] = float(state & 65535);
    scores[close ? close_token : 10 + state % 20] = 65536;
    return scores;
  }
  void Readout() override {
    auto& b = banks[selected];
    const auto& scores = logits.emplace_back(Head(b.state, b.end == close_at));
    b.greedy[0] = int(std::max_element(scores.begin(), scores.end()) - scores.begin());
  }
  std::span<const float> Logits(int row) override { assert(row == 0); return logits.back(); }
  void Prefill(std::span<const int> ids, int pos, int rows, bool mtp) override {
    Model::Prefill(ids, pos, rows, mtp);
  }
  void DecodeBatch(std::span<const DecodeRow> rows, const AcceptRows& accept) override {
    Model::DecodeBatch(rows, accept);
  }
  void Target(std::span<const int> ids, int pos, int rows) override {
    auto& b = banks[selected];
    assert(b.end == pos && rows <= 1);
    for (int token : ids) {
      b.state = Advance(b.state, token, RouteAt(0), ablated);
      ++b.end;
    }
    if (rows) Readout();
  }
  void Commit(std::span<const int>, int, bool) override {}
  void FinishTail(std::span<const int>, int, bool) override { assert(false && "routed tail replay"); }
};

// Compute the cold result independently of session chunking, phase changes and snapshots.
static int CheckRouteTurn(NemoSession& session, RoutedModel& model, const OpenRequest& r) {
  model.logits.clear();
  int cached = -1;
  const auto reply = RunTurn(session, 1, r, &cached);
  assert(reply.size() == size_t(r.max_tokens) && model.logits.size() == reply.size());
  const int k = r.phases.think_moe_top_k;
  const MoeRoute thinking{k, k != kTop && r.phases.think_moe_alpha_norm};
  const auto& p = r.phases;
  const int start = p.think_moe_start >= 0 ? int(p.think_moe_start) : p.think_moe_end > 0 ? 0 : int(r.ids.size());
  const int split = p.in_thinking ? int(r.ids.size()) : p.think_moe_end;
  if (k != kTop) assert(cached <= start);
  if (r.cache_control != "auto") assert(cached == 0);
  uint32_t state = 0;
  for (int i = 0; i < int(r.ids.size()); ++i)
    state = RoutedModel::Advance(state, r.ids[i], start <= i && i < split ? thinking : MoeRoute{}, r.ablate);
  bool active = r.phases.in_thinking;
  for (int i = 0; i < r.max_tokens; ++i) {
    const auto head = RoutedModel::Head(state, int(r.ids.size()) + i == model.close_at);
    assert(model.logits[i] == head);
    assert(reply[i] == std::max_element(head.begin(), head.end()) - head.begin());
    if (reply[i] == kThinkEnd) active = false;
    if (i + 1 < r.max_tokens)
      state = RoutedModel::Advance(state, reply[i], active ? thinking : MoeRoute{}, r.ablate);
  }
  assert(model.banks[model.selected].state == state);
  return cached;
}

static OpenRequest RoutedPrompt(int n, int k = 12) {
  OpenRequest r;
  r.ids.resize(n);
  std::iota(r.ids.begin(), r.ids.end(), 100);
  r.max_tokens = 1;
  r.default_stop = false;
  r.phases.in_thinking = true;
  r.phases.think_end_id = kThinkEnd;
  r.phases.think_moe_top_k = k;
  return r;
}

static void CheckLoraIsolation(bool paged) {
  struct AdapterModel final : RoutedModel {
    std::string fp;
    std::string_view LoraRuntimeFingerprint() const override { return fp; }
    std::string_view NativePrefillTag() const override { return "all"; }
  } model;
  model.paged = paged;
  NemoSession session(model, 1024, false, paged ? 320 : 1, true);
  auto r = RoutedPrompt(128);
  const auto stock = NemoNativePrefillTenant(r.tenant, "all");
  assert(NemoLoraTenant(stock, {}) == stock);
  // Simulate restarts with a different adapter, scale, and inactive adapter,
  // while deliberately retaining every resident page and host checkpoint.
  const std::array fingerprints{std::string{}, std::string(64, 'a'), std::string(64, 'b'), std::string(64, 'c')};
  for (const auto& fp : fingerprints) {
    model.fp = fp;
    for (bool ablate : {false, true}) {
      r.ablate = ablate;
      assert(CheckRouteTurn(session, model, r) == 0);
      assert(CheckRouteTurn(session, model, r) == 128);
    }
  }
  for (const auto& fp : fingerprints) {
    model.fp = fp;
    for (bool ablate : {false, true}) {
      r.ablate = ablate;
      assert(CheckRouteTurn(session, model, r) == 128);
    }
  }
  r.tenant[0] = 1;
  assert(CheckRouteTurn(session, model, r) == 0);
}

static void CheckRouteIsolation(bool paged) {
  RoutedModel model;
  model.paged = paged;
  NemoSession session(model, 1024, false, paged ? 320 : 1, true);
  auto base = RoutedPrompt(128);
  auto alpha = base, ablated = base, other = base;
  alpha.phases.think_moe_alpha_norm = true;
  ablated.ablate = true;
  other.tenant[0] = 1;
  const std::array cases{RoutedPrompt(128, kTop), base, RoutedPrompt(128, 16), alpha, ablated, other};
  // Width and normalization affect decode, but ablation and tenancy still isolate prompts.
  for (size_t i = 0; i < cases.size(); ++i)
    assert(CheckRouteTurn(session, model, cases[i]) == (i >= 1 && i <= 3 ? 128 : 0));
  for (const auto& r : cases) assert(CheckRouteTurn(session, model, r) == 128);
  if (paged) {
    const auto admitted = session.SubmitFifo(100, ablated);
    assert(admitted.status == crucible::AdmitStatus::Admitted && admitted.matched_prefix_tokens == 128);
    session.AdmissionController()->CompleteSequence(100, {});
  }
  auto output = base;
  output.phases.in_thinking = false;
  assert(CheckRouteTurn(session, model, output) == 128);
  assert(CheckRouteTurn(session, model, base) == 128);
  auto split = output;
  split.phases.think_moe_end = 77;
  split.cache_prefix_tokens = 31;
  split.shared_prefix_tokens = 109;
  assert(CheckRouteTurn(session, model, split) == 0);
  assert(CheckRouteTurn(session, model, split) == 0);  // Legacy replay starts at zero.
  split.phases.think_moe_start = 71;
  assert(CheckRouteTurn(session, model, split) == 0);
  assert(CheckRouteTurn(session, model, split) == 71);
  assert(CheckRouteTurn(session, model, base) == 128);
  auto branch = RoutedPrompt(160);
  branch.ids[31]++;
  assert(CheckRouteTurn(session, model, branch) == 31);
  branch.cache_control = "bypass";
  branch.ids[0]++;
  assert(CheckRouteTurn(session, model, branch) == 0);
  branch.cache_control = "auto";
  assert(CheckRouteTurn(session, model, branch) == 0);
  branch.cache_control = "refresh";
  branch.ids[0]++;
  assert(CheckRouteTurn(session, model, branch) == 0);
  branch.cache_control = "auto";
  assert(CheckRouteTurn(session, model, branch) == 160);
}

static void CheckRoutedFifo() {
  RoutedModel model;
  NemoSession session(model, 1024, false, 128, true, 1);
  auto r = RoutedPrompt(128);
  assert(CheckRouteTurn(session, model, r) == 0);
  auto invalid = r;
  for (int64_t start : {-2LL, 129LL, 1LL << 32}) {
    invalid.phases.think_moe_start = start;
    Refused([&] { session.Open(1, invalid); });
    Refused([&] { session.SubmitFifo(100, invalid); });
  }
  invalid.phases.think_moe_start = -1;
  invalid.phases.think_moe_top_k += 256;
  Refused([&] { session.SubmitFifo(100, invalid); });
  auto submit = [&](int match) {
    auto admitted = session.SubmitFifo(100, r);
    assert(admitted.status == crucible::AdmitStatus::Admitted);
    assert(int(admitted.matched_prefix_tokens) == match);
    session.AdmissionController()->CompleteSequence(100, {});
    assert(session.PagePool()->Counts().cold_cached_pages == 2);
  };
  r.phases.in_thinking = false;
  submit(128);
  r.phases.think_moe_end = 77;
  submit(0);
  r.phases.think_moe_start = 70;
  submit(64);
  r.phases.think_moe_start = 128;
  r.phases.think_moe_end = 128;
  submit(128);
  r.cache_control = "refresh";
  submit(0);
  r.cache_control = "bypass";
  submit(0);
  r.cache_control = "auto";
  r.ids[0]++;
  submit(0);  // Admission alone must not publish unwritten pages.

  auto warm = RoutedPrompt(128);
  assert(session.SubmitFifo(101, r).status == crucible::AdmitStatus::Admitted);
  warm.phases.in_thinking = false;
  warm.phases.think_moe_start = 70;
  warm.phases.think_moe_end = 77;
  assert(session.SubmitFifo(102, warm).status == crucible::AdmitStatus::Queued);
  assert(session.SubmitFifo(102, warm).status == crucible::AdmitStatus::RejectedDuplicate);
  auto& fifo = *session.AdmissionController();
  assert(session.SubmitFifo(103, r).status == crucible::AdmitStatus::Queued);
  assert(fifo.CancelSequence(103, {}).empty());
  assert(fifo.QueueSize() == 1 && !fifo.IsQueued(103));
  assert(fifo.CompleteSequence(101, {}) == std::vector<uint64_t>{102});
  assert(session.PagePool()->GetSequenceView(102)->token_count == 128);
  assert(session.PagePool()->SequenceBlockKey(102, 0));
  assert(!session.PagePool()->SequenceBlockKey(102, 1));
  fifo.CompleteSequence(102, {});
  fifo.CheckInvariants();
}

static void CheckRouteTail(bool paged, bool rebase) {
  namespace fs = std::filesystem;
  NemoPagedOptions opts;
  opts.kv_pool_pages = 20;
  opts.state_dir = (fs::temp_directory_path() / ("nemo-tail-" + std::to_string(::getpid()))).string();
  {
    RoutedModel model;
    model.paged = paged;
    model.rebase = rebase;
    model.close_at = 450;
    NemoSession session(model, 1024, false, 192, true, 1, {}, opts);
    session.SetNvmeTempOverrideForTest(40);
    auto r = RoutedPrompt(447);
    r.max_tokens = 140;
    const auto reply = RunTurn(session, 1, r);
    assert(reply.size() == 140 && reply[3] == kThinkEnd);
    if (paged) {
      assert(session.PagePool()->Counts().cold_cached_pages == 6);
      assert(session.GdpCheckpointCountForTest() == 1 && session.OffGridCheckpointCountForTest() == 1);
      assert(session.SpillColdPages(20) == 6);
      session.FlushSpills();
      assert(session.SpillStore()->SpilledPagesOnDisk() == 6);
      assert(session.SpillStore()->DiskFileCount() == 7);
    }
    r.ids.insert(r.ids.end(), reply.begin(), reply.end());
    r.max_tokens = 2;
    assert(CheckRouteTurn(session, model, r) == 447);
  }
  if (paged) fs::remove_all(opts.state_dir);
}

static void CheckReplayParity(bool paged) {
  RoutedModel model;
  model.paged = paged;
  model.close_at = 69;
  NemoSession session(model, 1024, false, 192, true);
  auto r = RoutedPrompt(65, 14);
  r.phases.think_moe_alpha_norm = true;
  r.max_tokens = 80;
  const auto tokens = RunTurn(session, 1, r);
  const auto logits = model.logits;
  assert(tokens[4] == kThinkEnd);
  for (int pause : {3, 5, 72}) {
    auto replay = r;
    replay.ids.insert(replay.ids.end(), tokens.begin(), tokens.begin() + pause);
    replay.max_tokens -= pause;
    replay.phases.think_moe_start = 65;
    if (pause > 4) {
      replay.phases.in_thinking = false;
      replay.phases.think_moe_end = 69;
    }
    // A refresh crosses both boundaries in one chunk, including a private branch and a full page.
    replay.shared_prefix_tokens = int(replay.ids.size()) - 1;
    for (bool refresh : {true, false}) {
      replay.cache_control = refresh ? "refresh" : "auto";
      model.logits.clear();
      int cached = -1;
      const auto tail = RunTurn(session, 1, replay, &cached);
      assert(cached == (refresh ? 0 : 65));
      assert(std::ranges::equal(tail, std::span(tokens).subspan(pause)));
      assert(std::ranges::equal(model.logits, std::span(logits).subspan(pause)));
      if (paged) assert(session.PagePool()->Counts().cold_cached_pages == 1);
    }
    replay.phases = {};
    assert(session.Open(2, replay).front().cached_tokens == 65);
    session.Close(2);
  }
}

static void CheckRoutedPause(int close_at) {
  RoutedModel model;
  model.close_at = close_at;
  NemoPagedOptions opts;
  opts.kv_pool_pages = 5;
  NemoSession session(model, 1024, false, 192, true, 2, {}, opts);
  auto r = RoutedPrompt(65, 14);
  r.max_tokens = 200;
  r.cache_control = "bypass";
  const auto expected = RunTurn(session, 1, r);
  const auto logits = model.logits;
  model.logits.clear();

  // Reserve two pages so the newer request pauses on its fourth page.
  session.Open(2, RoutedPrompt(128, 16));
  r.cache_control = "auto";
  session.Open(1, r);
  auto events = session.PrefillBatch({1});
  for (;;) {
    assert(events.front().kind == CRUCIBLE_EVENT_TOKEN);
    r.ids.push_back(events.front().token);
    if (events.back().kind == kEventPaused) break;
    events = session.Step({1});
  }
  assert(r.ids.size() > 192);
  session.Close(2);
  assert(session.PagePool()->Counts().cold_cached_pages == 1);
  r.max_tokens -= int(r.ids.size()) - 65;
  r.phases.think_moe_start = 65;
  if (close_at < int(r.ids.size())) {
    assert(r.ids[close_at] == kThinkEnd);
    r.phases.in_thinking = false;
    r.phases.think_moe_end = close_at;
  }
  int cached = -1;
  auto tail = RunTurn(session, 1, r, &cached);
  assert(cached == 65 && session.PagePool()->Counts().cold_cached_pages == 1);
  r.ids.insert(r.ids.end(), tail.begin(), tail.end());
  assert(std::ranges::equal(std::span(r.ids).subspan(65), expected));
  assert(model.logits == logits);
}

static void CheckReplayChunks() {
  struct Trace : RoutedModel {
    int PassRows() const override { return 64; }
    std::vector<int> widths;
    void Target(std::span<const int> ids, int pos, int rows) override {
      widths.insert(widths.end(), ids.size(), RouteAt(0).top_k);
      RoutedModel::Target(ids, pos, rows);
    }
  } model;
  model.paged = false;
  NemoSession session(model, 1024, false, 1, true);
  for (int start : {0, 63, 64, 65}) {
    for (int end : {start, 127, 128, 129, 160}) {
      auto replay = RoutedPrompt(160, 14);
      replay.cache_control = "refresh";
      replay.phases.in_thinking = false;
      replay.phases.think_moe_start = start;
      replay.phases.think_moe_end = end;
      model.widths.clear();
      model.logits.clear();
      session.Open(1, replay);
      assert(session.PrefillBatch({1}).empty());
      assert(session.PrefillBatch({1}).empty());
      assert(model.logits.empty());
      assert(session.PrefillBatch({1}).front().kind == CRUCIBLE_EVENT_TOKEN);
      assert(model.logits.size() == 1 && model.widths.size() == replay.ids.size());
      for (int i = 0; i < 160; ++i) assert(model.widths[i] == (start <= i && i < end ? 14 : kTop));
    }
  }
}

static void CheckRandomRouteTurns() {
  std::mt19937 rng(0x7a11);
  RoutedModel model;
  model.paged = false;
  NemoSession session(model, 1024, false, 1, true);
  int hits = 0;
  auto r = RoutedPrompt(128);
  for (int turn = 0; turn < 2048; ++turn) {
    if (turn % 8 == 0) r = RoutedPrompt(64 + rng() % 96);
    if (rng() % 3 == 0) {
      r.ids.resize(32 + rng() % (r.ids.size() - 31));
      r.ids.push_back(1000 + rng() % 4);
    }
    auto& p = r.phases;
    if (rng() % 2) {
      p.think_moe_top_k = rng() % 2 ? 12 : 16;
      p.think_moe_alpha_norm = rng() % 2;
      r.ablate = rng() % 2;
      r.tenant[0] = rng() % 3;
    }
    p.in_thinking = rng() % 3 != 0;
    p.think_moe_end = p.in_thinking || rng() % 4 == 0 ? -1 : int(rng() % (r.ids.size() + 1));
    const auto limit = p.think_moe_end < 0 ? r.ids.size() : size_t(p.think_moe_end);
    p.think_moe_start = rng() % 3 ? int(rng() % (limit + 1)) : -1;
    r.cache_prefix_tokens = 31;
    r.shared_prefix_tokens = rng() % (r.ids.size() + 1);
    r.cache_control = rng() % 5 ? "auto" : rng() % 2 ? "bypass" : "refresh";
    r.max_tokens = 1 + rng() % 9;
    model.close_at = int(r.ids.size()) + int(rng() % 7);
    hits += CheckRouteTurn(session, model, r) > 0;
    if (rng() % 2) {
      for (const auto& head : model.logits)
        r.ids.push_back(int(std::max_element(head.begin(), head.end()) - head.begin()));
    }
  }
  assert(hits > 500);
}

// Keep the working set small enough for eight real 30 MiB GDP snapshots.
// Change the transcript periodically so reuse and replacement both occur.
static void CheckRandomPagedRouteTurns() {
  std::mt19937 rng(0x512);
  RoutedModel model;
  NemoPagedOptions opts;
  opts.kv_pool_pages = 160;  // Keep all 16 transcripts and four tenant/ablation pairs resident.
  NemoSession session(model, 1024, true, 256, false, 1, {}, opts);
  std::array<bool, 4> stored{};
  int hits = 0;
  for (int turn = 0; turn < 2048; ++turn) {
    if (turn % 128 == 0) stored.fill(false);
    const int policy = rng() % 8;
    auto r = RoutedPrompt(64, policy == 0 ? kTop : policy == 1 ? 16 : 12);
    r.ids[0] += turn / 128;
    r.tenant[0] = policy / 4;
    r.ablate = (policy & 2) != 0;
    r.phases.think_moe_alpha_norm = policy & 1;
    if (policy && rng() % 2) {
      r.phases.in_thinking = false;
      r.phases.think_moe_start = rng() % 4 ? 64 : 0;
      r.phases.think_moe_end = 64;
      r.ids.resize(65 + rng() % 128, 314);
    }
    r.max_tokens = 1 + rng() % 6;
    model.close_at = int(r.ids.size()) + int(rng() % 4);
    if (rng() % 8 == 0) r.cache_control = (policy && rng() % 2) ? "refresh" : "bypass";
    const bool reusable = r.phases.think_moe_start != 0 && r.cache_control != "bypass";
    const bool expect = reusable && stored[policy / 2] && r.cache_control == "auto";
    assert(CheckRouteTurn(session, model, r) == (expect ? 64 : 0));
    if (reusable) stored[policy / 2] = true;
    hits += expect;
    session.PagePool()->CheckInvariants();
  }
  assert(hits > 1200 && session.PagePool()->Stats().cold_evictions == 0);
}

static void CheckRoutedRestart() {
  namespace fs = std::filesystem;
  NemoPagedOptions opts;
  opts.kv_pool_pages = 16;
  opts.state_dir = (fs::temp_directory_path() / ("nemo-route-" + std::to_string(::getpid()))).string();
  auto r = RoutedPrompt(192);
  int cold = -1, warm = -1, disk = -1;
  {
    RoutedModel model;
    NemoSession session(model, 1024, true, 128, true, 1, {}, opts);
    session.SetNvmeTempOverrideForTest(40);
    cold = CheckRouteTurn(session, model, r);
    warm = CheckRouteTurn(session, model, r);
    session.FlushSpills();
  }
  {
    RoutedModel model;
    NemoSession session(model, 1024, true, 128, true, 1, {}, opts);
    auto alpha = r, ablated = r;
    alpha.phases.think_moe_alpha_norm = true;
    ablated.ablate = true;
    assert(session.Open(2, ablated).front().cached_tokens == 0);
    session.Close(2);
    auto split = r;
    split.phases.in_thinking = false;
    split.phases.think_moe_end = 77;
    assert(session.Open(2, split).front().cached_tokens == 0);
    assert(session.SpillStore()->PagesReloadedTotal() == 0);
    session.Close(2);
    disk = CheckRouteTurn(session, model, RoutedPrompt(192, kTop));
    for (const auto& other : {RoutedPrompt(192, 16), alpha, r})
      assert(CheckRouteTurn(session, model, other) == 192);
    std::fprintf(stderr, "k=12 cached tokens: cold=%d RAM=%d restart=%d\n", cold, warm, disk);
    assert(cold == 0 && warm == 192 && disk == 192);
    assert(session.SpillStore()->PagesReloadedTotal() == 3);
  }
  fs::remove_all(opts.state_dir);
}

void CheckRoutedPages() {
  HotPathPagedMock model;
  NemoPagedOptions opts;
  opts.kv_pages_per_segment=4;
  opts.kv_min_segments=1;
  opts.kv_max_segments=4;
  NemoSession session(model,1024,false,64,true,2,{},opts);
  OpenRequest r;
  r.ids.assign(127,34);
  r.max_tokens=5;
  r.phases.in_thinking=true;
  r.phases.think_end_id=35;
  r.phases.think_moe_top_k=8;
  session.Open(1,r);
  const int first=session.PrefillBatch({1}).front().token;
  session.VerifyStep({1});
  session.Close(1);
  assert(session.GdpCheckpointCountForTest()==1 && session.OffGridCheckpointCountForTest()==1);
  assert(session.PagePool()->Counts().cold_cached_pages==1);
  r.ids.push_back(first);
  r.phases={};
  assert(session.Open(2,r).front().cached_tokens==127);
  session.PrefillBatch({2});
  session.Close(2);
  r.phases.think_moe_top_k=10;
  r.phases.think_moe_alpha_norm=true;
  assert(session.Open(3,r).front().cached_tokens==128);
  session.Close(3);
  r.phases.think_moe_top_k=16;
  r.phases.in_thinking=true;
  r.phases.think_end_id=35;
  assert(session.Open(4,r).front().cached_tokens==128);
  session.Close(4);
}

static void CheckSpillRestart() {
  namespace fs = std::filesystem;
  using namespace crucible::spill_test;
  const auto dir = fs::temp_directory_path() / ("nemo-restart-" + std::to_string(::getpid()));
  NemoPagedOptions opts;
  opts.kv_pool_pages = 16;
  opts.state_disk_gib = 1;
  opts.state_disk_max_temp_c = 73;
  opts.state_disk_write_gib_per_day = 10;
  OpenRequest r;
  r.max_tokens = 1;
  r.default_stop = false;
  r.ids.resize(200);
  std::iota(r.ids.begin(), r.ids.end(), 100);
  for (bool shutdown : {false, true}) {
    opts.state_dir = (dir / (shutdown ? "stop" : "eager")).string();
    {
      HotPathPagedMock model;
      NemoSession session(model, 1024, true, 256, true, 2, {}, opts);
      session.SetNvmeTempOverrideForTest(shutdown ? 75 : 40);
      RunTurn(session, 1, r);
      int cached = 0;
      RunTurn(session, 2, r, &cached);
      assert(cached == 200);
      if (shutdown) {
        assert(session.SpillStore()->SpilledPagesOnDisk() == 0);
        session.SetNvmeTempOverrideForTest(40);
        session.FlushSpills();
      } else {
        session.SpillStore()->Flush();
      }
      assert(session.SpillStore()->SpilledPagesOnDisk() == 3);
      assert(session.SpillStore()->DiskFileCount() == 4);
      assert(session.SpillStore()->HasGdpCheckpoint(BlockKey(r.ids, 3)));
    }
    HotPathPagedMock model;
    NemoSession restart(model, 1024, true, 256, true, 2, {}, opts);
    assert(restart.Open(3, r).front().cached_tokens == 192);
    assert(model.banks[model.selected].end == 192);
    assert(restart.SpillStore()->PagesReloadedTotal() == 3);
    assert(RanksGridAt(restart.CheckpointsForTest(), 192));
    restart.Close(3);
  }
  r.ids.resize(257, 9);
  for (int expected : {0, 128}) {
    opts.state_dir = (dir / std::to_string(expected)).string();
    {
      HotPathPagedMock model;
      NemoSession session(model, 1024, true, 256, true, 2, {}, opts);
      SeedFourPages(*session.SpillStore(), r.ids, crucible::kNemoPagePayloadBytes,
                    expected ? crucible::kNemoGdpCheckpointBytes : 0);
    }
    HotPathPagedMock model;
    NemoSession restart(model, 1024, true, 256, true, 2, {}, opts);
    assert(restart.Open(3, r).front().cached_tokens == uint64_t(expected));
    assert(restart.SpillStore()->PagesReloadedTotal() == size_t(expected / 64));
    assert(!expected || RanksGridAt(restart.CheckpointsForTest(), 128));
    restart.Close(3);
  }
  fs::remove_all(dir);
}

static void CheckMaintenanceCompletesProvenPrefix() {
  namespace fs = std::filesystem;
  const auto dir = fs::temp_directory_path() / ("nemo-maintenance-" + std::to_string(::getpid()));
  NemoPagedOptions opts;
  opts.kv_pool_pages = 96;
  opts.state_dir = dir.string();
  opts.state_disk_gib = 1;
  opts.state_disk_write_gib_per_day = 10;
  OpenRequest r;
  r.ids.resize(66 * 64 + 8, 13);
  r.max_tokens = 1;
  r.default_stop = false;
  {
    HotPathPagedMock model;
    NemoSession session(model, 8192, true, 256, true, 1, {}, opts);
    session.SetNvmeTempOverrideForTest(40);
    session.Open(1, r);
    for (size_t pos = 0; pos < r.ids.size(); pos += session.Info().pass_rows) session.PrefillBatch({1});
    RunTurn(session, 2, r);
    session.SpillStore()->Flush();
    assert(session.SpillStore()->SpilledPagesOnDisk() == 64);
    session.TickMaintenance();
    session.SpillStore()->Flush();
    assert(session.SpillStore()->SpilledPagesOnDisk() == 66);
    assert(session.SpillStore()->HasGdpCheckpoint(crucible::spill_test::BlockKey(r.ids, 66)));
  }
  fs::remove_all(dir);
}

static void CheckGridAtChunkEnd(int resume) {
  HotPathPagedMock model;
  NemoPagedOptions opts;
  opts.kv_pool_pages = 16;
  NemoSession session(model, 1024, true, 256, true, 2, {}, opts);
  OpenRequest r;
  const int chunk = session.Info().pass_rows;
  r.ids.resize(resume + chunk + 4, 19);
  r.max_tokens = 1;
  r.default_stop = false;
  if (resume) {
    auto prefix = r;
    prefix.ids.resize(resume);
    RunTurn(session, 10, prefix);
  }
  assert(session.Open(1, r).front().cached_tokens == uint64_t(resume));
  session.PrefillBatch({1});
  session.PrefillBatch({1});
  r.ids.back() = 20;
  assert(session.Open(2, r).front().cached_tokens == r.ids.size() / 64 * 64);
  session.Close(2);
}

static void CheckDecodeGridCapture() {
  namespace fs = std::filesystem;
  struct RebaseMock : HotPathPagedMock {
    bool NeedsRebase() const override { return true; }
    void FinishTail(std::span<const int> ids, int pos, bool mtp) override {
      auto& bank = banks[selected];
      bank.state = bank.prompt;
      bank.end = pos;
      Prefill(ids, pos, 0, mtp);
    }
  };
  const auto dir = fs::temp_directory_path() / ("nemo-decode-grid-" + std::to_string(::getpid()));
  NemoPagedOptions opts;
  opts.kv_pool_pages = 16;
  opts.state_dir = dir.string();
  opts.state_disk_gib = 1;
  opts.state_disk_write_gib_per_day = 10;
  for (bool rebase : {true, false}) {
    RebaseMock replay;
    HotPathPagedMock live;
    opts.state_dir = (dir / (rebase ? "replay" : "live")).string();
    HotPathPagedMock& model = rebase ? replay : live;
    NemoSession session(model, 1024, true, 256, true, 2, {}, opts);
    session.SetNvmeTempOverrideForTest(40);
    OpenRequest r;
    r.ids.resize(455, 17);
    r.default_stop = false;
    r.max_tokens = 80;
    const auto reply = RunTurn(session, 1, r);
    r.ids.insert(r.ids.end(), reply.begin(), reply.end());
    r.ids.resize(513);
    r.ids.back() = 999;
    assert(session.Open(2, r).front().cached_tokens == 512);
    assert(model.banks[model.selected].end == 512);
    session.Close(2);
  }
  fs::remove_all(dir);
}

// With no spare pages under pressure, a later open must consider expansion before skipping disk.
// A busy open blocks retries until a different request finishes. A spill can free
// the last page while that request is still decoding.
static void CheckOpenDuringSpill() {
  namespace fs = std::filesystem;
  const auto dir = fs::temp_directory_path() / ("nemo-open-spill-" + std::to_string(::getpid()));
  {
    HotPathPagedMock model;
    NemoPagedOptions opts;
    opts.kv_pool_pages = 2;
    opts.state_dir = dir.string();
    opts.state_disk_write_delay_ms = 250;
    NemoSession session(model, 1024, false, 0, false, 2, {}, opts);
    session.SetNvmeTempOverrideForTest(45.0);
    OpenRequest request;
    request.max_tokens = 4;
    request.default_stop = false;
    for (int id : {1, 2}) {
      request.ids.assign(64, 20 + id);
      session.Open(id, request);
      session.PrefillBatch({uint64_t(id)});
    }
    session.Close(2);
    const auto& pool = *session.PagePool();
    assert(pool.Counts().spilling_pages == 1 && pool.ActiveSequenceCount() == 1);
    request.ids.assign(64, 23);
    assert(session.Open(3, request).front().kind == CRUCIBLE_EVENT_OPENED);
    assert(pool.ActiveSequenceCount() == 2 && !pool.Counts().spilling_pages);
    session.Close(3);
    session.Close(1);
    pool.CheckInvariants();
  }
  fs::remove_all(dir);
}

static void CheckFullPoolReload() {
  namespace fs = std::filesystem;
  const auto dir = fs::temp_directory_path() / ("nemo-expand-reload-" + std::to_string(::getpid()));
  {
    HotPathPagedMock model;
    NemoPagedOptions opts;
    opts.kv_pages_per_segment = 4;
    opts.kv_min_segments = 1;
    opts.kv_max_segments = 3;
    opts.state_dir = dir.string();
    opts.state_disk_gib = 1;
    opts.state_disk_write_gib_per_day = 10;
    NemoSession session(model, 1024, true, 256, true, 2, {}, opts);
    OpenRequest r;
    r.max_tokens = 2;
    r.default_stop = false;
    r.ids.assign(257, 7);
    crucible::spill_test::SeedFourPages(*session.SpillStore(), r.ids, crucible::kNemoPagePayloadBytes,
                                        crucible::kNemoGdpCheckpointBytes);
    OpenRequest pin = r;
    pin.ids.assign(256, 11);
    session.SetHostPressureOverrideForTest(HostPressureSample{0, 0.0, true, {}, false, {}});
    session.Open(1, pin);
    const auto& pool = *session.PagePool();
    assert(pool.Counts().free_pages == 0 && pool.Counts().cold_cached_pages == 0 && pool.CanExpandSegment());
    session.SetHostPressureOverrideForTest(HostPressureSample{64ULL << 30, 0.0, true, {}, false, {}});
    assert(session.Open(2, r).front().cached_tokens == 128);
    assert(session.SpillStore()->PagesReloadedTotal() == 2);
    crucible::spill_test::CheckResidentCounters(session.KvPoolStatusJson(), pool);
    session.Close(2);
    session.Close(1);
    pool.CheckInvariants();
  }
  fs::remove_all(dir);
}

// Record how every row was produced. A recurrent state and a KV row both name a node of this trie,
// so a test can prove which route wrote each token that a request reads, on pages and in state.
struct ProvenanceModel : RoutedModel {
  struct Row { int parent, token; uint32_t mode, hash; };
  std::vector<Row> rows{{-1, -1, 0, 0}};
  std::map<std::tuple<int, int, uint32_t>, int> interned;
  std::vector<std::array<int, 64>> kv;
  std::array<std::vector<int32_t>, kMaxSlots> bound;
  std::array<std::map<int, int>, kMaxSlots> overflow;
  std::array<uint32_t, kMaxSlots> own{};  // the only route besides native that this slot may read
  std::array<bool, kMaxSlots> slot_ablate{};
  bool reuse = true, close_by_hash = false;
  // Generate the same text for every history, as a real model often does. Only then can two histories compete
  // for one page.
  bool text_by_position = false;
  int think_at = -1;  // the row where the model generates [THINK] itself, as the chat template expects
  int close_token = kThinkEnd;  // the token at close_at

  bool ReusesRoutedReply() const override { return reuse && !rebase; }
  void SetAblate(bool value) override { slot_ablate[selected] = value; }
  static uint32_t Mode(MoeRoute route, bool ablate) { return route.top_k + 64u * route.alpha_norm + 128u * ablate; }
  static uint32_t Mode(const OpenRequest& r) {
    const int k = r.phases.think_moe_top_k ? r.phases.think_moe_top_k : kTop;
    return Mode({k, k != kTop && r.phases.think_moe_alpha_norm}, r.ablate);
  }
  int Intern(int parent, int token, uint32_t mode) {
    const auto [it, fresh] = interned.try_emplace({parent, token, mode}, int(rows.size()));
    if (fresh) rows.push_back({parent, token, mode, (rows[parent].hash ^ (mode * 1000003u + token)) * 16777619u});
    return it->second;
  }
  void CheckMode(uint32_t mode) const { assert(mode == Mode({}, slot_ablate[selected]) || mode == own[selected]); }
  // Leave ids empty to check only the route of every token that built this state.
  void CheckState(std::span<const int> ids) const {
    int node = int(banks[selected].state);
    for (int i = banks[selected].end; i-- > 0; node = rows[node].parent) {
      CheckMode(rows[node].mode);
      if (!ids.empty()) assert(rows[node].token == ids[i]);
    }
    assert(node == 0);
  }
  void CheckKv() const {
    int node = int(banks[selected].state);
    for (int i = banks[selected].end; i-- > 0; node = rows[node].parent) {
      const auto& pages = bound[selected];
      assert(size_t(i / 64) < pages.size());
      const int row = kv[pages[i / 64]][i % 64];
      assert(row == node);  // The same tokens and the same route in every earlier row.
    }
  }
  // Call after Open. A miss leaves the state of the last request in the slot until prefill resets it.
  void CheckOpened(const OpenRequest& r, int cached) {
    own[selected] = Mode(r);
    if (!cached) return;
    assert(banks[selected].end == cached);
    CheckState(std::span(r.ids).first(cached));
    CheckKv();
  }
  // Every greedy token after `from` must follow from the state before it. A resume that read an old reply
  // on another route fails here.
  void CheckReplay(std::span<const int> ids, int from) const {
    assert(banks[selected].end == int(ids.size()));
    int node = rows[int(banks[selected].state)].parent;
    for (int i = int(ids.size()) - 1; i >= from; --i, node = rows[node].parent) assert(Next(node, i) == ids[i]);
  }
  auto Scores(int node, int end) const {
    const uint32_t hash = text_by_position ? uint32_t(end) * 16777619u : rows[node].hash;
    return Head(hash, end == close_at || (close_by_hash && hash % 11 == 0), close_token);
  }
  int Next(int node, int end) const {
    const auto scores = Scores(node, end);
    return int(std::max_element(scores.begin(), scores.end()) - scores.begin());
  }
  uint32_t ConfigureKvPool(uint32_t pages, int n, bool live) override {
    kv.resize(pages);
    return RoutedModel::ConfigureKvPool(pages, n, live);
  }
  void BindSlotPages(int slot, std::span<const int32_t> pages) override { bound[slot].assign(pages.begin(), pages.end()); }
  void CopyPageRows(int32_t dst, int, int32_t src, int, int count, bool) override {
    std::copy_n(kv[src].begin(), count, kv[dst].begin());
  }
  void CopyOverflowToPage(int slot, int32_t dst, int count, bool) override {
    assert(overflow[slot].size() == size_t(count));
    for (const auto& [row, node] : overflow[slot]) kv[dst][row] = node;
    overflow[slot].clear();
  }
  void ExtractKvPage(int32_t page, uint8_t* dst) override {
    std::memset(dst, 0, crucible::kNemoPagePayloadBytes);
    std::memcpy(dst, kv[page].data(), sizeof(kv[page]));
  }
  void RestoreKvPage(int32_t page, const uint8_t* src) override { std::memcpy(kv[page].data(), src, sizeof(kv[page])); }
  void TransferPartialTail(int slot, int page, int count, uint8_t* host, bool restore, bool) override {
    int* data = kv[bound[slot].at(page)].data();
    if (restore) std::memcpy(data, host, count * sizeof(int));
    else std::memcpy(host, data, count * sizeof(int));
  }
  void Readout() override {
    auto& b = banks[selected];
    auto& scores = logits.emplace_back(Scores(int(b.state), b.end));
    if (b.end == think_at) scores[kThinkStart] = 70000;
    b.greedy[0] = int(std::max_element(scores.begin(), scores.end()) - scores.begin());
  }
  void Target(std::span<const int> ids, int pos, int count) override {
    auto& b = banks[selected];
    assert(b.end == pos && count <= 1);
    CheckState({});
    CheckKv();
    for (int token : ids) {
      const int node = Intern(int(b.state), token, Mode(RouteAt(0), slot_ablate[selected]));
      CheckMode(rows[node].mode);
      const size_t page = b.end / 64;
      if (page < bound[selected].size()) kv[bound[selected][page]][b.end % 64] = node;
      else overflow[selected][b.end % 64] = node;
      b.state = node;
      ++b.end;
    }
    if (count) Readout();
  }
  void FinishTail(std::span<const int>, int, bool) override { assert(!rebase); }  // no-op, as on the GPU
};

static std::vector<int> ProvenTurn(NemoSession& session, ProvenanceModel& model, const OpenRequest& r, int* cached) {
  *cached = session.Open(1, r).front().cached_tokens;
  model.CheckOpened(r, *cached);
  std::vector<int> reply;
  for (auto events = session.PrefillBatch({1});; events = session.Step({1})) {
    for (const auto& e : events) if (e.kind == CRUCIBLE_EVENT_TOKEN) reply.push_back(e.token);
    if (!events.empty() && events.back().kind == CRUCIBLE_EVENT_DONE) break;
  }
  auto ids = r.ids;
  ids.insert(ids.end(), reply.begin(), reply.end() - 1);
  model.CheckState(ids);
  session.PagePool()->CheckInvariants();
  return reply;
}

static void AppendTurn(OpenRequest& r, const std::vector<int>& reply, int user, int first) {
  r.ids.insert(r.ids.end(), reply.begin(), reply.end());
  for (int i = 0; i < user; ++i) r.ids.push_back(first + i);
}

// Reuse the whole reply over several turns, whether the first prompt was cold or a native hit.
static void CheckRoutedReplyTurns(int prompt, int reply_len, int warm, bool ablate, bool alpha, bool draft) {
  ProvenanceModel model;
  NemoPagedOptions opts;
  opts.kv_pool_pages = 96;
  NemoSession session(model, 2048, draft, 512, true, 2, {}, opts);
  auto r = RoutedPrompt(prompt, 14);
  r.ablate = ablate;
  r.phases.think_moe_alpha_norm = alpha;
  r.max_tokens = reply_len;
  model.close_at = prompt + reply_len / 2;
  int cached = -1;
  if (warm) {
    auto stock = r;
    stock.phases = {};
    stock.max_tokens = 1;
    stock.ids.resize(warm);
    ProvenTurn(session, model, stock, &cached);
    assert(cached == 0);
  }
  auto reply = ProvenTurn(session, model, r, &cached);
  assert(cached == warm);
  for (int turn = 0; turn < 4; ++turn) {
    const auto before = r;
    const int committed = int(r.ids.size() + reply.size()) - 1;
    AppendTurn(r, reply, 3 + 29 * turn, 1000 * (turn + 1));
    // Only the matching route may see the reply. Everyone else stops at the shared native prompt.
    auto probe = [&](auto change, int expect) {
      auto other = r;
      change(other);
      other.max_tokens = 1;
      other.cache_control = "auto";
      const int got = session.Open(7, other).front().cached_tokens;
      model.CheckOpened(other, got);
      assert(got == expect);
      session.Close(7);
    };
    probe([](auto& o) { o.phases = {}; }, prompt);
    probe([](auto& o) { o.phases.think_moe_top_k = 12; }, prompt);
    probe([](auto& o) { o.phases.think_moe_alpha_norm = !o.phases.think_moe_alpha_norm; }, prompt);
    probe([](auto& o) { o.ablate = !o.ablate; }, 0);
    probe([](auto& o) { o.tenant[0] = 9; }, 0);
    probe([&](auto& o) { o.ids = before.ids; }, int(before.ids.size()));  // regenerate the last turn
    model.close_at = int(r.ids.size()) + 5;
    reply = ProvenTurn(session, model, r, &cached);
    assert(cached == committed);
  }
  assert(session.OffGridCheckpointCountForTest() <= 5);  // Superseded turns do not accumulate.
}

static void CheckRoutedReplyGates() {
  enum Gate { Reuse, Rebase, Exact, NoResume, Bypass, Refresh, LegacyReplay };
  for (Gate gate : {Reuse, Rebase, Exact, NoResume, Bypass, Refresh, LegacyReplay}) {
    struct Quiet : ProvenanceModel {
      void SavePrompt() override {}
      void FinishTail(std::span<const int>, int, bool) override { assert(false && "routed tail replay"); }
    } model;
    model.rebase = gate == Rebase;
    model.reuse = gate != Exact;
    NemoSession session(model, 2048, false, 256, gate != NoResume);
    auto r = RoutedPrompt(100, 14);
    r.max_tokens = 90;
    if (gate == Bypass) r.cache_control = "bypass";
    if (gate == Refresh) r.cache_control = "refresh";
    if (gate == LegacyReplay) {
      r.phases.in_thinking = false;
      r.phases.think_moe_end = 80;  // No start: the caller asked for routed rows from token zero.
    }
    int cached = -1;
    const auto reply = ProvenTurn(session, model, r, &cached);
    assert(cached == 0);
    AppendTurn(r, reply, 5, 1000);
    r.cache_control = "auto";
    r.phases.in_thinking = true;
    r.phases.think_moe_end = -1;
    ProvenTurn(session, model, r, &cached);
    const int expect = gate == Reuse || gate == Refresh ? 189 : gate == Bypass || gate == LegacyReplay ? 0 : 100;
    assert(cached == expect);
  }
}

// One request ends its prompt at 65 and generates the rest of the page. Another has the same tokens as a prompt
// up to 127. Their pages and states must not mix.
static void CheckRouteBoundaryInOnePage(int reply_len) {
  ProvenanceModel model;
  NemoSession session(model, 1024, false, 512, true, 2);
  auto a = RoutedPrompt(65, 14);
  a.max_tokens = 64;
  model.close_at = 127;
  int cached = -1;
  const auto first = ProvenTurn(session, model, a, &cached);
  auto b = a;
  b.ids.insert(b.ids.end(), first.begin(), first.begin() + 62);
  b.max_tokens = reply_len;
  const auto second = ProvenTurn(session, model, b, &cached);
  assert(second[0] == first[62]);
  const int committed = int(b.ids.size() + second.size()) - 1;
  AppendTurn(b, second, 3, 4000);
  ProvenTurn(session, model, b, &cached);
  assert(cached == committed);
  a.ids.insert(a.ids.end(), first.begin(), first.end());
  a.max_tokens = 1;
  ProvenTurn(session, model, a, &cached);
  assert(cached == 128);
}

// Two replies with the same text start at different rows of one page. Each follow-up must get KV and state from
// one of them, never a mix.
static void CheckTwoStartsInOnePage(int second_start) {
  ProvenanceModel model;
  model.text_by_position = true;
  NemoSession session(model, 1024, false, 512, true, 2);
  auto a = RoutedPrompt(65, 14);
  a.max_tokens = 200;
  int cached = -1;
  const auto text = ProvenTurn(session, model, a, &cached);
  auto b = a;
  b.ids.insert(b.ids.end(), text.begin(), text.begin() + (second_start - 65));
  b.max_tokens = 220 - (second_start - 65);  // The longer reply wins the next lookup.
  b.cache_control = "refresh";
  const auto rest = ProvenTurn(session, model, b, &cached);
  assert(std::equal(text.begin() + (second_start - 65), text.end(), rest.begin()));
  AppendTurn(b, rest, 3, 4000);
  b.cache_control = "auto";
  for (int turn = 0; turn < 2; ++turn) {
    b.max_tokens = 1;
    ProvenTurn(session, model, b, &cached);
    assert(cached == (turn ? 288 : 284));
  }
}

// Two replays of the same tokens route different spans of one page. The next turn must read one of them whole.
static void CheckTwoReplaysInOnePage(std::pair<int, int> first, std::pair<int, int> second) {
  ProvenanceModel model;
  NemoSession session(model, 1024, false, 512, true, 2);
  auto r = RoutedPrompt(195, 14);
  int cached = -1;
  for (auto [start, end] : {first, second}) {
    r.phases.in_thinking = false;
    r.phases.think_moe_start = start;
    r.phases.think_moe_end = end;
    ProvenTurn(session, model, r, &cached);
  }
  r.phases = RoutedPrompt(1, 14).phases;
  ProvenTurn(session, model, r, &cached);
  assert(cached == 195);
}

// A longer native hit in memory must not lose its pages to a shorter routed reply on disk.
static void CheckHotNativeBeatsSpilledReply(int pages) {
  namespace fs = std::filesystem;
  const auto dir = fs::temp_directory_path() / ("nemo-routed-tier-" + std::to_string(::getpid()));
  {
    ProvenanceModel model;
    NemoPagedOptions opts;
    opts.kv_pool_pages = pages;
    opts.state_dir = dir.string();
    NemoSession session(model, 1024, false, 384, true, 1, {}, opts);
    session.SetNvmeTempOverrideForTest(40);
    auto r = RoutedPrompt(64, 14);
    r.max_tokens = 193;
    int cached = -1;
    AppendTurn(r, ProvenTurn(session, model, r, &cached), 63, 1500);
    session.SpillColdPages(8);
    session.FlushSpills();
    r.max_tokens = 1;
    auto stock = r;
    stock.phases = {};
    ProvenTurn(session, model, stock, &cached);
    const auto reads = session.SpillStore()->PagesReloadedTotal();
    assert(session.Open(1, r).front().cached_tokens == 320);
    model.CheckOpened(r, 320);
    session.Close(1);
    assert(session.SpillStore()->PagesReloadedTotal() == reads);
  }
  fs::remove_all(dir);
}

// A pause in a turn that started from a routed reply must resume with that history and replay the same tokens,
// also when other requests evicted the reply or stored a native state for the whole prompt.
enum class PausedPeer { None, Evict, NativePrompt };
static void CheckRoutedReplyPause(int close_after, PausedPeer peer = PausedPeer::None) {
  std::vector<int> expected;
  for (bool pause : {false, true}) {
    ProvenanceModel model;
    NemoPagedOptions opts;
    opts.kv_pool_pages = pause ? 8 : 64;
    NemoSession session(model, 1024, false, 320, true, 2, {}, opts);
    auto r = RoutedPrompt(65, 14);
    r.max_tokens = 100;
    int cached = -1;
    AppendTurn(r, ProvenTurn(session, model, r, &cached), 20, 1000);
    const int prompt = int(r.ids.size());
    model.close_at = prompt + close_after;
    r.max_tokens = 200;
    std::vector<int> all;
    if (pause) {
      auto holder = RoutedPrompt(192, 16);
      holder.ids[0] = 9;
      session.Open(2, holder);
      assert(session.Open(1, r).front().cached_tokens == 164);
      model.CheckOpened(r, 164);
      for (auto events = session.PrefillBatch({1});; events = session.Step({1})) {
        all.push_back(events.front().token);
        if (events.back().kind == kEventPaused) break;
        assert(events.back().kind == CRUCIBLE_EVENT_TOKEN);
      }
      session.Close(2);
      if (peer == PausedPeer::Evict) {
        auto other = RoutedPrompt(512, kTop);
        other.ids[0] = 77;
        session.Open(9, other);
        session.Close(9);
      } else if (peer == PausedPeer::NativePrompt) {
        auto other = r;
        other.phases = {};
        other.max_tokens = 1;
        ProvenTurn(session, model, other, &cached);
      }
      r.ids.insert(r.ids.end(), all.begin(), all.end());
      r.max_tokens -= int(all.size());
      r.phases.think_moe_start = prompt;
      if (model.close_at < int(r.ids.size())) {
        r.phases.in_thinking = false;
        r.phases.think_moe_end = model.close_at;
      }
    }
    const auto tail = ProvenTurn(session, model, r, &cached);
    if (!pause || peer != PausedPeer::Evict) assert(cached == (pause ? prompt : 164));
    all.insert(all.end(), tail.begin(), tail.end());
    if (!pause) expected = all;
    assert(all == expected);
    // The replayed reply backs the next turn too.
    r.ids.insert(r.ids.end(), tail.begin(), tail.end());
    r.ids.push_back(2000);
    r.phases = RoutedPrompt(1, 14).phases;
    r.max_tokens = 1;
    ProvenTurn(session, model, r, &cached);
    assert(cached == prompt + 199);
  }
}

// Two requests share a prompt and their first token, but one read a routed reply and the other read it again on the
// native route. Each resume must follow its own history, also when the other request was cancelled.
static void CheckPausesWithEqualTokens(bool cancel_first, bool swap, bool rotate = false) {
  ProvenanceModel model;
  model.text_by_position = true;
  NemoPagedOptions opts;
  opts.kv_pool_pages = 11;
  NemoSession session(model, 1024, false, 512, true, 3, {}, opts);
  auto prompt = RoutedPrompt(65, 14);
  prompt.max_tokens = 100;
  int cached = -1;
  AppendTurn(prompt, ProvenTurn(session, model, prompt, &cached), 20, 1000);
  std::array<uint64_t, 2> generations{};
  auto admit = [&](uint64_t id, const OpenRequest& r) {
    const auto opened = session.Open(id, r).front();
    if (id == 20 || id == 21) generations[id - 20] = opened.slot_generation;
    model.CheckOpened(r, opened.cached_tokens);
    Events out;
    while ((out = session.PrefillBatch({id})).empty()) {}
    return std::pair{out[0].token, int(model.banks[model.selected].state)};
  };
  auto holder = RoutedPrompt(320, kTop);
  holder.ids[0] = 77;
  holder.max_tokens = 300;
  admit(10, holder);
  std::array<OpenRequest, 2> r{prompt, prompt};
  std::array<int, 2> states{};
  for (int i = 0; i < 2; ++i) {
    r[i].cache_control = i ? "refresh" : "auto";  // The refresh reads the whole prompt again.
    const auto [token, state] = admit(20 + i, r[i]);
    r[i].ids.push_back(token);
    r[i].phases.think_moe_start = int(prompt.ids.size());
    r[i].penalty_prompt = int(prompt.ids.size());
    r[i].max_tokens = 2;
    states[i] = state;
  }
  assert(states[0] != states[1] && r[0].ids == r[1].ids);
  if (rotate) {
    for (int i = 0; i < 2; ++i) {
      session.Close(20 + i);
      r[i].pause_id = generations[i];
    }
    // More than 32 parked replies can have exactly the same token IDs. They still
    // need the route of their own generation when the scheduler returns to them.
    for (uint64_t peer = 100; peer < 132; ++peer) {
      admit(peer, prompt);
      session.Close(peer);
    }
  } else {
    for (int paused = 0; paused < 2;)
      for (const auto& e : session.Step({10}))
        if (e.kind == kEventPaused) r[e.request_id - 20].pause_id = e.slot_generation, ++paused;
  }
  session.Close(10);
  for (int i : swap ? std::array{1, 0} : std::array{0, 1}) {
    if (cancel_first && i == int(swap)) continue;
    r[i].cache_control = "auto";
    const auto [token, state] = admit(30 + i, r[i]);
    assert(model.rows[state].parent == states[i]);
    session.Close(30 + i);
  }
}

// A restart loses the histories. The lookup must find a reply whose [THINK] the model generated, as the server's
// template expects, and one whose [THINK] ended the prompt. A tool call can end the thought (tool_start_closes_thinking).
static void CheckRestartFindsReply(bool generated, int close_token) {
  namespace fs = std::filesystem;
  const auto dir = fs::temp_directory_path() / ("nemo-routed-restart-" + std::to_string(::getpid()));
  NemoPagedOptions opts;
  opts.kv_pool_pages = 32;
  opts.state_dir = dir.string();
  ProvenanceModel model;
  model.close_at = 200;
  auto r = RoutedPrompt(100, 14);
  r.ids.back() = generated ? kEndInst : kThinkStart;
  if (generated) model.think_at = 100;
  model.close_token = close_token;
  r.phases.tool_start_id = kToolCalls;
  r.phases.tool_start_closes_thinking = true;
  r.max_tokens = 450;
  int cached = -1;
  {
    NemoSession session(model, 1024, false, 384, true, 1, {}, opts);
    session.SetNvmeTempOverrideForTest(40);
    AppendTurn(r, ProvenTurn(session, model, r, &cached), 5, 3000);
    assert((r.ids[100] == kThinkStart) == generated && r.ids[200] == close_token);
    while (session.PagePool()->Counts().cold_cached_pages) {
      session.SpillColdPages(8);
      session.FlushSpills();
    }
  }
  model.slots = 0;
  r.max_tokens = 1;
  NemoSession restart(model, 1024, false, 384, true, 1, {}, opts);
  restart.SetNvmeTempOverrideForTest(40);
  ProvenTurn(restart, model, r, &cached);
  assert(cached == 512);
  fs::remove_all(dir);
}

// The state of a shorter native hit is on disk and the longer routed state is in memory. Reading the native state
// could evict the routed one, so the lookup must not touch it.
static void CheckLosingStateStaysOnDisk(int cache_mib) {
  namespace fs = std::filesystem;
  const auto dir = fs::temp_directory_path() / ("nemo-routed-state-" + std::to_string(::getpid()));
  {
    ProvenanceModel model;
    model.text_by_position = true;
    NemoPagedOptions opts;
    opts.kv_pool_pages = 32;
    opts.state_dir = dir.string();
    NemoSession session(model, 1024, false, cache_mib, true, 1, {}, opts);
    session.SetNvmeTempOverrideForTest(40);
    auto r = RoutedPrompt(10, 14);
    r.max_tokens = 91;
    auto native = r;
    native.phases = {};
    int cached = -1;
    for (int i = 10; i < 64; ++i) native.ids.push_back(model.Next(0, i));
    native.max_tokens = 1;
    ProvenTurn(session, model, native, &cached);
    session.SpillColdPages(4);
    session.FlushSpills();
    native.cache_control = "refresh";  // Bring back the page, not its state.
    native.ids.resize(128, 55);
    ProvenTurn(session, model, native, &cached);
    AppendTurn(r, ProvenTurn(session, model, r, &cached), 2, 770);
    assert(std::equal(r.ids.begin(), r.ids.begin() + 64, native.ids.begin()));
    for (int i = 0; i < 2; ++i) {
      auto other = RoutedPrompt(10, kTop);
      other.ids[0] = 321 + i;
      ProvenTurn(session, model, other, &cached);
    }
    const size_t states = session.GdpCheckpointCountForTest();
    r.max_tokens = 1;
    assert(session.Open(1, r).front().cached_tokens == 100);
    model.CheckOpened(r, 100);
    assert(session.GdpCheckpointCountForTest() == states);
    session.Close(1);
  }
  fs::remove_all(dir);
}

static void CheckRoutedReplySpill() {
  namespace fs = std::filesystem;
  const auto dir = fs::temp_directory_path() / ("nemo-routed-reply-" + std::to_string(::getpid()));
  NemoPagedOptions opts;
  opts.kv_pool_pages = 48;
  opts.state_dir = dir.string();
  ProvenanceModel model;  // The trie outlives the first session, like the weights of a restarted server.
  auto r = RoutedPrompt(100, 14);
  r.ids.back() = kThinkStart;  // A restart finds a reply by its reasoning markers.
  r.max_tokens = 700;
  int cached = -1;
  auto stock = [&] {
    auto native = r;
    native.phases = {};
    return native;
  };
  // Look up only. A prefill would publish these tokens under the native route.
  auto probe = [&](NemoSession& session, const OpenRequest& request, int expect) {
    const int got = session.Open(7, request).front().cached_tokens;
    model.CheckOpened(request, got);
    assert(got == expect);
    session.Close(7);
  };
  {
    NemoSession session(model, 2048, true, 320, true, 1, {}, opts);
    session.SetNvmeTempOverrideForTest(40);
    AppendTurn(r, ProvenTurn(session, model, r, &cached), 9, 1000);
    while (session.PagePool()->Counts().cold_cached_pages) {
      session.SpillColdPages(8);
      session.FlushSpills();
    }
    session.TickMaintenance();
    // The state of the reply stays in RAM. Its pages come back from both tenants on disk.
    r.max_tokens = 1;
    ProvenTurn(session, model, r, &cached);
    assert(cached == 799 && session.SpillStore()->PagesReloadedTotal() == 12);
    probe(session, stock(), 100);
    while (session.PagePool()->Counts().cold_cached_pages) {
      session.SpillColdPages(8);
      session.FlushSpills();
    }
  }
  model.slots = 0;
  NemoSession restart(model, 2048, true, 320, true, 1, {}, opts);
  restart.SetNvmeTempOverrideForTest(40);
  auto other = r;
  other.phases.think_moe_top_k = 12;
  probe(restart, other, 64);  // The off-grid prompt state was only in RAM.
  probe(restart, stock(), 64);
  ProvenTurn(restart, model, r, &cached);
  assert(cached == 512);  // The periodic reply checkpoint, as on the native route.
  restart.PagePool()->CheckInvariants();
  fs::remove_all(dir);
}

// Mix routes, ablation, tenants, chunked decode, LIFO pauses, evictions and cache policies in random order.
// ProvenanceModel fails on the first token that any request reads from a route other than its own.
static void CheckRandomRoutedReplies(uint32_t seed, bool spill, int events) {
  namespace fs = std::filesystem;
  std::mt19937 rng(seed);
  const auto dir = fs::temp_directory_path() / ("nemo-routed-fuzz-" + std::to_string(::getpid()));
  int reused = 0, pauses = 0, turns = 0, refused = 0;
  {
    ProvenanceModel model;
    model.close_by_hash = true;
    model.text_by_position = seed % 2;
    NemoPagedOptions opts;
    opts.kv_pool_pages = 15;
    if (spill) opts.state_dir = dir.string();
    NemoSession session(model, 1024, true, 384, true, 3, {}, opts);
    session.SetNvmeTempOverrideForTest(40);
    struct Chat {
      OpenRequest r;
      size_t prompt = 0;     // where the current reply starts
      size_t committed = 0;  // tokens of a finished routed reply that a follow-up may reuse
      size_t native = 0;     // the longest native prompt that this chat could share
      int slot = -1;
      bool open = false, started = false, paused = false;
    };
    std::array<Chat, 7> chats;
    auto reset = [&](Chat& c) {
      constexpr std::array widths{kTop, 14, 14, 12};
      c = {};
      c.r = RoutedPrompt(60 + rng() % 80, widths[rng() % widths.size()]);
      c.r.ids[40] += rng() % 2;
      c.r.phases.think_moe_alpha_norm = c.r.phases.think_moe_top_k == 14 && rng() % 4 == 0;
      c.r.ablate = rng() % 4 == 0;
      c.r.tenant[0] = rng() % 5 == 0;
    };
    auto consume = [&](const Events& out) {
      for (const auto& e : out) {
        auto& c = chats.at(e.request_id - 1);
        if (e.kind == CRUCIBLE_EVENT_TOKEN) {
          c.r.ids.push_back(e.token);
          --c.r.max_tokens;
          c.started = true;
          if (c.r.phases.in_thinking && e.token == kThinkEnd) {
            c.r.phases.in_thinking = false;
            if (c.r.phases.think_moe_top_k != kTop) c.r.phases.think_moe_end = int(c.r.ids.size()) - 1;
          }
        } else {
          c.open = c.started = false;
          c.paused = e.kind == kEventPaused;
          c.r.pause_id = c.paused ? e.slot_generation : 0;
          pauses += c.paused;
          if (!c.paused) c.committed = c.r.ids.size() - 1;
        }
      }
    };
    for (auto& c : chats) reset(c);
    // The speed of the disk decides which pages are free, and so how often a chat pauses. A run with few pauses goes on.
    constexpr int kMinPauses = 6;
    for (int event = 0; event < events || (pauses < kMinPauses && event < 20 * events); ++event) {
      const size_t index = rng() % chats.size();
      auto& c = chats[index];
      const uint64_t id = index + 1;
      const int action = rng() % 16;
      if (action == 0) {
        session.SpillColdPages(1 + rng() % 12);
      } else if (action == 1) {
        session.TickMaintenance();
        if (spill && rng() % 2) session.SpillStore()->Flush();
      } else if (action == 2 && c.open) {
        session.Close(id);
        reset(c);
      } else if (!c.open) {
        if (!c.paused) {
          if (c.r.ids.size() > 420) reset(c);
          const int user = 1 + rng() % 30;
          for (int i = 0; i < user; ++i) c.r.ids.push_back(3000 + rng() % 3);
          if (rng() % 2) c.r.ids.push_back(kThinkStart);
          const bool alpha = c.r.phases.think_moe_alpha_norm;
          c.r.phases = RoutedPrompt(1, c.r.phases.think_moe_top_k).phases;
          c.r.phases.think_moe_alpha_norm = alpha;
          c.prompt = c.r.ids.size();
          if (rng() % 2) c.r.phases.think_moe_start = c.prompt;
          c.r.max_tokens = 1 + rng() % 130;
          c.r.cache_control = rng() % 8 ? "auto" : rng() % 2 ? "refresh" : "bypass";
          c.r.shared_prefix_tokens = rng() % 3 ? 0 : 50;
        } else {
          c.r.phases.think_moe_start = c.r.phases.think_moe_top_k == kTop ? -1 : int(c.prompt);
        }
        try {
          const int cached = session.Open(id, c.r).front().cached_tokens;
          model.CheckOpened(c.r, cached);
          c.open = true;
          ++turns;
          if (c.r.phases.think_moe_top_k != kTop) {
            assert(size_t(cached) <= c.prompt);
            reused += c.committed && size_t(cached) == c.committed;
          }
          c.paused = false;
        } catch (const Failure& e) {
          ++refused;  // No free slot or no free page. Another chat must finish first.
        }
      } else if (!c.started) {
        const auto out = session.PrefillBatch({id});
        if (!out.empty() && c.r.phases.think_moe_top_k != kTop) model.CheckReplay(c.r.ids, int(c.prompt));
        consume(out);
      } else {
        std::vector<uint64_t> batch;
        for (size_t i = 0; i < chats.size(); ++i) if (chats[i].open && chats[i].started) batch.push_back(i + 1);
        for (int step = rng() % 40; step >= 0 && !batch.empty(); --step) {
          consume(session.Step(batch));
          std::erase_if(batch, [&](uint64_t i) { return !chats[i - 1].open; });
        }
      }
      session.PagePool()->CheckInvariants();
      assert(session.HostCheckpointBytesForTest() <= size_t(384) << 20);
    }
    for (size_t i = 0; i < chats.size(); ++i) if (chats[i].open) session.Close(i + 1);
    assert(session.PagePool()->Counts().active_unique_pages == 0);
  }
  std::fprintf(stderr, "routed reply fuzz: spill=%d turns=%d reply hits=%d pauses=%d refused=%d\n",
               spill, turns, reused, pauses, refused);
  assert(reused > turns / 20 && pauses > 5);
  if (spill) fs::remove_all(dir);
}

static void CheckRoutedReplies() {
  for (int prompt : {40, 65, 128, 150})
    for (int warm : {0, 30, 64, 70})
      if (warm <= prompt) CheckRoutedReplyTurns(prompt, 90, warm, false, false, true);
  CheckRoutedReplyTurns(65, 10, 0, false, false, false);  // The reply ends in the page of the prompt.
  CheckRoutedReplyTurns(100, 92, 64, false, true, false);
  CheckRoutedReplyTurns(100, 93, 0, true, false, true);   // The committed reply ends on a page boundary.
  CheckRoutedReplyGates();
  CheckRouteBoundaryInOnePage(2);
  CheckRouteBoundaryInOnePage(5);
  for (int start : {66, 100, 127, 128, 190}) CheckTwoStartsInOnePage(start);
  CheckTwoReplaysInOnePage({65, 90}, {65, 178});
  CheckTwoReplaysInOnePage({65, 170}, {75, 170});
  for (int pages : {6, 10}) CheckHotNativeBeatsSpilledReply(pages);
  for (int close_after : {7, 500})
    for (auto peer : {PausedPeer::None, PausedPeer::Evict, PausedPeer::NativePrompt})
      CheckRoutedReplyPause(close_after, peer);
  for (bool cancel : {false, true}) for (bool swap : {false, true}) {
    CheckPausesWithEqualTokens(cancel, swap);
    CheckPausesWithEqualTokens(cancel, swap, true);
  }
  for (bool generated : {false, true})
    for (int close_token : {kThinkEnd, kToolCalls}) CheckRestartFindsReply(generated, close_token);
  for (int cache_mib : {128, 256}) CheckLosingStateStaysOnDisk(cache_mib);
  CheckRoutedReplySpill();
  for (uint32_t seed : {1u, 2u, 3u}) CheckRandomRoutedReplies(seed, false, 1500);
  CheckRandomRoutedReplies(4, true, 1000);
}

// Prefills a request completely and closes it, so that its pages are cold.
static void PrefillAndClose(NemoSession& session, uint64_t id, const OpenRequest& r) {
  session.Open(id, r);
  for (bool ready = false; !ready;) {
    for (const auto& e : session.PrefillBatch({id})) ready = ready || e.kind == CRUCIBLE_EVENT_TOKEN;
  }
  session.Close(id);
}

// Stock and routed turns in one session. The release of a stock turn calls FinishTail, which has no rebase here.
struct AppendRouted : RoutedModel {
  void FinishTail(std::span<const int>, int, bool) override {}
};

// A held request takes more tokens in its slot and gives the same output as a cold prefill of the whole list.
struct HeldRun {
  std::vector<int> tokens;
  bool held = false, done = false;
  void Add(uint64_t id, const Events& events) {
    for (const auto& e : events) {
      if (e.request_id != id) continue;
      assert(!held && !done);
      if (e.kind == CRUCIBLE_EVENT_TOKEN) tokens.push_back(e.token);
      else if (e.kind == kEventHeld) held = true;
      else if (e.kind == CRUCIBLE_EVENT_DONE) done = true;
      else assert(false && "unexpected event");
    }
  }
};

static HeldRun RunToHold(NemoSession& session, uint64_t id, std::mt19937& rng, bool draft) {
  HeldRun run;
  while (run.tokens.empty() && !run.done) run.Add(id, session.PrefillBatch({id}));
  while (!run.held && !run.done) {
    const auto pick = rng() % 3;
    run.Add(id, draft && pick == 0 ? session.SpecStep(id) : pick == 1 ? session.VerifyStep({id}) : session.Step({id}));
  }
  return run;
}

template <class M>
static std::vector<int> ColdTurn(const OpenRequest& r, bool draft, std::mt19937& rng) {
  M model;
  NemoSession session(model, 1024, draft, 0, false, 2);
  auto cold = r;
  cold.pause_at = 0;
  assert(session.Open(1, cold).front().cached_tokens == 0);
  return RunToHold(session, 1, rng, draft).tokens;
}

template <class M>
static void CheckAppendParity(uint32_t seed, bool resume, int cache_mib, int trials) {
  constexpr bool routed = std::is_same_v<M, AppendRouted>;
  const bool draft = !routed;
  std::mt19937 rng(seed);
  M model;
  NemoSession session(model, 1024, draft, cache_mib, resume, 2);
  assert(session.SupportsAppend());
  uint64_t id = 100;
  for (int trial = 0; trial < trials; ++trial) {
    auto first = RoutedPrompt(1 + int(rng() % 150), routed && trial % 4 ? 12 : kTop);
    if (!routed) first.phases = {};
    for (auto& v : first.ids) v = int(rng() % 32);
    first.ids.back() = 20;  // [/INST] at the end would let the first draw skip the thinking phase
    if (!routed) {
      first.spec = int(rng() % 4);
      first.lookup = rng() % 3 ? 0 : 3;
      first.lookup_min = 1 + int(rng() % 3);
      if (trial % 3 == 0) { first.temperature = .7; first.seed = trial; }
      if (trial % 5 == 0) first.presence_penalty = .75;
      if (trial % 7 == 0) first.repetition_penalty = 1.2;
    }
    if (trial % 6 == 5) first.cache_control = "bypass";
    const int pause = 1 + int(rng() % 90);
    first.max_tokens = pause + 1 + int(rng() % 40);
    auto capped = first;
    capped.max_tokens = pause;
    first.pause_at = pause;

    const uint64_t other = rng() % 2 ? ++id : 0;
    OpenRequest peer = RoutedPrompt(40, kTop);
    peer.phases = {};
    peer.max_tokens = 300;
    HeldRun peer_run;
    if (other) {
      session.Open(other, peer);
      peer_run.Add(other, session.PrefillBatch({other}));
    }
    ++id;
    session.Open(id, first);
    auto run = RunToHold(session, id, rng, draft);
    assert(run.held && int(run.tokens.size()) == pause && run.tokens == ColdTurn<M>(capped, draft, rng));
    Refused([&] { session.Step({id}); });
    Refused([&] { session.PrefillBatch({id}); });
    if (other) for (int i = 0; i < 3; ++i) peer_run.Add(other, session.Step({other}));

    const int action = int(rng() % 8);
    if (action == 0) {
      session.Close(id);
    } else if (action == 1) {
      session.ReleaseHold(id);
      Refused([&] { session.ReleaseHold(id); });
      while (!run.done) {
        run.held = false;
        run.Add(id, session.Step({id}));
      }
      assert(run.tokens == ColdTurn<M>(first, draft, rng));
    } else {
      auto next = first;
      next.pause_at = 0;
      next.ids.insert(next.ids.end(), run.tokens.begin(), run.tokens.end());
      const int tail = 1 + int(rng() % 130);
      for (int i = 0; i < tail; ++i) next.ids.push_back(int(rng() % 32));
      next.max_tokens = 1 + int(rng() % 30);
      if (first.phases.think_moe_top_k != kTop && routed) {
        next.phases.in_thinking = false;
        next.phases.think_moe_start = int64_t(first.ids.size());
        next.phases.think_moe_end = int(next.ids.size());
      }
      auto wrong = next;
      wrong.ids[first.ids.size()] ^= 1;
      Refused([&] { session.AppendTokens(id, wrong); });
      wrong = next;
      wrong.ids.resize(first.ids.size() + size_t(pause));
      Refused([&] { session.AppendTokens(id, wrong); });
      wrong = next;
      wrong.max_tokens = 1024 - int(next.ids.size()) + 2;
      Refused([&] { session.AppendTokens(id, wrong); });
      wrong = next;
      wrong.tenant[0] ^= 1;
      Refused([&] { session.AppendTokens(id, wrong); });
      wrong = next;
      wrong.cache_control = "refresh";
      Refused([&] { session.AppendTokens(id, wrong); });
      const auto opened = session.AppendTokens(id, next);
      assert(opened.size() == 1 && opened[0].kind == CRUCIBLE_EVENT_OPENED && opened[0].request_id == id);
      assert(opened[0].cached_tokens == first.ids.size() + size_t(pause) - 1);
      assert(opened[0].prompt_tokens == next.ids.size() && opened[0].completion_tokens == 0);
      Refused([&] { session.AppendTokens(id, next); });
      const auto reply = RunToHold(session, id, rng, draft);
      assert(reply.done && reply.tokens == ColdTurn<M>(next, draft, rng));
      // The state that the release keeps must also be right for the next turn.
      next.ids.insert(next.ids.end(), reply.tokens.begin(), reply.tokens.end());
      next.ids.push_back(7);
      next.max_tokens = 4;
      if (next.phases.think_moe_end > 0) next.phases.in_thinking = false;
      session.Open(++id, next);
      assert(RunToHold(session, id, rng, draft).tokens == ColdTurn<M>(next, draft, rng));
    }
    if (other) {
      for (int i = 0; i < 3; ++i) peer_run.Add(other, session.Step({other}));
      session.Close(other);
      peer.max_tokens = int(peer_run.tokens.size());
      assert(peer_run.tokens == ColdTurn<M>(peer, draft, rng));
    }
    if (session.PagePool()) {
      session.PagePool()->CheckInvariants();
      assert(session.PagePool()->ActiveSequenceCount() == 0);
    }
  }
  assert(!session.Poisoned());
}

// A router bias sidecar routes the thought of every request, also without think_moe_top_k.
struct AppendBiased final : AppendRouted {
  std::vector<std::pair<int, bool>> rows;  // each row that ran: its position and its bias
  bool HasRouterBias() const override { return true; }
  std::string_view RouterBiasSha256() const override { return "test bias sidecar"; }
  void Target(std::span<const int> ids, int pos, int out) override {
    for (int row = 0; row < int(ids.size()); ++row) rows.emplace_back(pos + row, RouteAt(0).bias);
    AppendRouted::Target(ids, pos, out);
  }
};

static void CheckAppendRouterBias() {
  std::mt19937 rng(8);
  for (const int pause : {1, 10, 70}) {
    AppendBiased model;
    NemoSession session(model, 1024, false, 128, true, 2);
    auto first = RoutedPrompt(128, kTop);
    first.max_tokens = 100;
    first.pause_at = pause;
    session.Open(1, first);
    const auto thought = RunToHold(session, 1, rng, false);
    assert(thought.held);
    auto next = first;
    next.pause_at = 0;
    next.ids.insert(next.ids.end(), thought.tokens.begin(), thought.tokens.end());
    next.ids.insert(next.ids.end(), {5, 6});
    const int end = int(next.ids.size());
    next.ids.insert(next.ids.end(), {kThinkEnd, 7});
    next.phases.in_thinking = false;
    // Without the boundaries, the held rows would count as native.
    Refused([&] { session.AppendTokens(1, next); });
    next.phases.think_moe_start = 128;
    next.phases.think_moe_end = end;
    assert(session.AppendTokens(1, next).front().cached_tokens == size_t(128 + pause - 1));
    const auto answer = RunToHold(session, 1, rng, false);
    assert(answer.done && answer.tokens == ColdTurn<AppendBiased>(next, false, rng));
    // Each row ran once. The bias covers the thought and the text before the close token, and no answer row.
    assert(model.rows.size() == next.ids.size() + answer.tokens.size() - 1);
    for (size_t i = 0; i < model.rows.size(); ++i)
      assert(model.rows[i].first == int(i) && model.rows[i].second == (int(i) >= 128 && int(i) < end));
    // A stock request with the same tokens takes the native prompt pages only.
    model.rows.clear();
    auto stock = next;
    stock.phases = {};
    stock.ids.insert(stock.ids.end(), answer.tokens.begin(), answer.tokens.end());
    stock.max_tokens = 5;
    assert(session.Open(2, stock).front().cached_tokens <= 128);
    assert(RunToHold(session, 2, rng, false).tokens == ColdTurn<AppendBiased>(stock, false, rng));
    assert(std::none_of(model.rows.begin(), model.rows.end(), [](const auto& row) { return row.second; }));
    session.PagePool()->CheckInvariants();
  }
  std::puts("NemoChonk append with a router bias test passed");
}

// The spill of a cold page is a page that an append can wait for, as an open does.
static void CheckAppendDuringSpill() {
  namespace fs = std::filesystem;
  const auto dir = fs::temp_directory_path() / ("nemo-append-spill-" + std::to_string(::getpid()));
  {
    HotPathPagedMock model;
    NemoPagedOptions opts;
    opts.kv_pool_pages = 2;
    opts.state_dir = dir.string();
    opts.state_disk_write_delay_ms = 250;
    NemoSession session(model, 1024, false, 0, false, 2, {}, opts);
    session.SetNvmeTempOverrideForTest(45.0);
    std::mt19937 rng(9);
    OpenRequest held;
    held.default_stop = false;
    held.max_tokens = 8;
    held.pause_at = 2;
    held.ids.assign(60, 21);
    session.Open(1, held);
    const auto thought = RunToHold(session, 1, rng, false);
    OpenRequest peer;
    peer.default_stop = false;
    peer.max_tokens = 4;
    peer.ids.assign(64, 22);
    session.Open(2, peer);
    session.PrefillBatch({2});
    session.Close(2);
    const auto& pool = *session.PagePool();
    assert(pool.Counts().spilling_pages == 1);
    auto next = held;
    next.pause_at = 0;
    next.ids.insert(next.ids.end(), thought.tokens.begin(), thought.tokens.end());
    next.ids.resize(100, 5);
    session.AppendTokens(1, next);
    assert(!pool.Counts().spilling_pages);
    assert(RunToHold(session, 1, rng, false).tokens == ColdTurn<HotPathPagedMock>(next, false, rng));
    pool.CheckInvariants();
  }
  fs::remove_all(dir);
  std::puts("NemoChonk append during a spill test passed");
}

static void CheckAppend() {
  for (uint32_t seed : {1, 2, 3}) {
    for (bool resume : {false, true}) {
      for (int cache_mib : {0, 128}) {
        // Paged mocks with cache_mib > 0 allocate 31.67 MiB GDP checkpoints per capture; keep full
        // matrix coverage across all seeds/modes while capping ASan/UBSan wall time well below CI limits.
        const int paged_trials = cache_mib > 0 ? 20 : 60;
        CheckAppendParity<Packed>(seed, resume, cache_mib, 60);
        CheckAppendParity<HotPathPagedMock>(seed, resume, cache_mib, paged_trials);
        CheckAppendParity<AppendRouted>(seed, resume, cache_mib, paged_trials);
      }
    }
  }
  OpenRequest r = RoutedPrompt(63, kTop);
  r.phases = {};
  r.max_tokens = 8;
  {
    // The fast order with a rebase replays the reply at the end of a turn, so it has no append.
    RoutedModel model;
    model.rebase = true;
    NemoSession session(model, 512, false, 0, true, 2);
    assert(!session.SupportsAppend());
    r.pause_at = 2;
    Refused([&] { session.Open(1, r); });
  }
  {
    // A stop token before the pause ends the request. A pause on the last token is a request error.
    HotPathPagedMock model;
    NemoSession session(model, 512, true, 0, false, 2);
    for (int pause : {-1, 8, 9}) {
      r.pause_at = pause;
      Refused([&] { session.Open(1, r); });
    }
    r.pause_at = 4;
    std::mt19937 rng(5);
    session.Open(1, r);
    const auto held = RunToHold(session, 1, rng, true);
    assert(held.held);
    session.Close(1);
    r.stop_ids = {held.tokens[3]};
    session.Open(2, r);
    const auto stopped = RunToHold(session, 2, rng, true);
    assert(stopped.done && !stopped.held && stopped.tokens.back() == held.tokens[3]);
    r.stop_ids.clear();
  }
  {
    // The slot keeps the context of its open, also when the append names no context.
    HotPathPagedMock model;
    NemoSession session(model, 1024, true, 0, false, 2);
    std::mt19937 rng(10);
    auto small = r;
    small.pause_at = 3;
    small.slot_context = 128;
    session.Open(1, small);
    const auto held = RunToHold(session, 1, rng, true);
    auto next = small;
    next.pause_at = next.slot_context = 0;
    next.ids.insert(next.ids.end(), held.tokens.begin(), held.tokens.end());
    next.ids.resize(120, 5);
    next.max_tokens = 10;
    Refused([&] { session.AppendTokens(1, next); });
    next.max_tokens = 9;
    session.AppendTokens(1, next);
    assert(RunToHold(session, 1, rng, true).tokens == ColdTurn<HotPathPagedMock>(next, true, rng));
  }
  {
    // A full pool refuses the append and keeps the held slot. The append succeeds after the peer closes.
    HotPathPagedMock model;
    NemoPagedOptions opts;
    opts.kv_pool_pages = 4;
    NemoSession session(model, 256, true, 0, false, 2, {}, opts);
    std::mt19937 rng(6);
    r.pause_at = 3;
    session.Open(1, r);
    const auto held = RunToHold(session, 1, rng, true);
    auto peer = r;
    peer.pause_at = 0;
    peer.ids.assign(100, 9);
    session.Open(2, peer);
    auto next = r;
    next.pause_at = 0;
    next.ids.insert(next.ids.end(), held.tokens.begin(), held.tokens.end());
    next.ids.resize(150, 5);
    Refused([&] { session.AppendTokens(1, next); });
    session.PagePool()->CheckInvariants();
    session.Close(2);
    session.AppendTokens(1, next);
    assert(RunToHold(session, 1, rng, true).tokens == ColdTurn<Packed>(next, true, rng));
    session.PagePool()->CheckInvariants();
  }
  {
    // A decoder that reaches its pause in an interleaved pass takes no part in the next pass of that chunk.
    struct Layered : HotPathPagedMock {
      bool SupportsLayerInterleave() const override { return true; }
      void Prefill(std::span<const int> ids, int pos, int rows, bool mtp) override {
        const int slot = selected;
        if (const auto pause = Pause(); pause.run) {
          ClearPause();
          for (int i = 0; i < 4; ++i) pause.run();
          assert(selected == slot);
        }
        HotPathPagedMock::Prefill(ids, pos, rows, mtp);
      }
    } model;
    NemoSession session(model, 1024, true, 0, false, 2);
    std::mt19937 rng(7);
    r.pause_at = 2;
    session.Open(1, r);
    HeldRun run;
    run.Add(1, session.PrefillBatch({1}));
    auto peer = r;
    peer.pause_at = 0;
    peer.ids.assign(600, 9);
    session.Open(2, peer);
    session.Prefill(2, {1}, 8, [&](const Events& events) { run.Add(1, events); });
    assert(run.held && !session.Poisoned());
    session.Close(1);
    session.Close(2);
  }
  std::puts("NemoChonk held-slot append test passed");
}

// Every row records who wrote it, for the target and for the draft, and each slot records its logits. A fork that
// shares a page that a sibling still writes, or that copies too few rows, fails in CheckKv or CheckDraft.
struct ForkModel : ProvenanceModel {
  std::vector<std::array<int, 64>> draft_kv;
  std::array<std::map<int, int>, kMaxSlots> draft_overflow;
  std::array<std::vector<std::array<float, 40>>, kMaxSlots> seen;
  int target_rows = 0, relocated = 0, state_copies = 0;
  bool native_copy = true, fail_copy = false;
  std::array<bool, kMaxSlots> check_draft{};  // the slots whose request needs draft rows

  void Resize(uint32_t pages) {
    kv.resize(pages);
    draft_kv.resize(pages);
  }
  uint32_t ConfigureKvPool(uint32_t pages, int n, bool live) override {
    Resize(pages);
    return ProvenanceModel::ConfigureKvPool(pages, n, live);
  }
  uint32_t ConfigureDynamicKvPool(uint32_t pps, uint32_t init, uint32_t most, int n, bool live) override {
    Resize(pps * most);
    return ProvenanceModel::ConfigureDynamicKvPool(pps, init, most, n, live);
  }
  bool CopyGdpState(int dst, int src) override {
    if (fail_copy) throw Failure(CRUCIBLE_E_DEVICE, "copy failed");
    if (!native_copy) return false;
    ++state_copies;
    banks[dst].state = banks[src].state;
    banks[dst].end = banks[src].end;
    return true;
  }
  void CopyPageRows(int32_t dst, int a, int32_t src, int b, int count, bool draft) override {
    ProvenanceModel::CopyPageRows(dst, a, src, b, count, draft);
    if (draft) std::copy_n(draft_kv[src].begin(), count, draft_kv[dst].begin());
    relocated += count == 64;
  }
  void CopyOverflowToPage(int slot, int32_t dst, int count, bool draft) override {
    ProvenanceModel::CopyOverflowToPage(slot, dst, count, draft);
    if (draft) for (const auto& [row, node] : draft_overflow[slot]) draft_kv[dst][row] = node;
    draft_overflow[slot].clear();
  }
  void TransferPartialTail(int slot, int page, int count, uint8_t* host, bool restore, bool draft) override {
    ProvenanceModel::TransferPartialTail(slot, page, count, host, restore, draft);
    if (!draft) return;
    int* rows = draft_kv[bound[slot].at(page)].data();
    host += count * sizeof(int);
    if (restore) std::memcpy(rows, host, count * sizeof(int));
    else std::memcpy(host, rows, count * sizeof(int));
  }
  void Readout() override {
    auto& b = banks[selected];
    auto scores = Scores(int(b.state), b.end);
    // Close runners-up, so that each seed gives its own text.
    const int top = int(std::max_element(scores.begin(), scores.end()) - scores.begin());
    if (top >= 10 && top < 30) {
      scores[10 + (top - 9) % 20] = 65535.5f;
      scores[10 + (top - 8) % 20] = 65535.f;
    }
    logits.push_back(scores);
    seen[selected].push_back(scores);
    b.greedy[0] = top;
  }
  void CheckDraft() const {
    int node = int(banks[selected].state);
    for (int i = banks[selected].end; i-- > 1;) {
      assert(draft_kv[bound[selected].at(i / 64)][i % 64] == node);
      node = rows[node].parent;
    }
  }
  void Target(std::span<const int> ids, int pos, int count) override {
    if (check_draft[selected]) CheckDraft();
    target_rows += int(ids.size());
    ProvenanceModel::Target(ids, pos, count);
  }
  void Commit(std::span<const int> ids, int pos, bool mtp) override {
    if (!mtp) return;
    int node = int(banks[selected].state);
    for (int i = pos + int(ids.size()); i-- > std::max(pos, 1); node = rows[node].parent) {
      const size_t page = i / 64;
      if (page < bound[selected].size()) draft_kv[bound[selected][page]][i % 64] = node;
      else draft_overflow[selected][i % 64] = node;
    }
  }
};

struct ForkSetup {
  bool draft = false, resume = false;
  int cache_mib = 0, slots = 4;
  NemoPagedOptions paged{};
};

// Runs requests in one session and compares each of them with a run on its own.
struct ForkRig {
  struct Stream {
    OpenRequest request;
    int slot = -1, cached = -1;
    std::vector<int> tokens;
    std::vector<std::array<float, 40>> logits;
    bool done = false, paused = false, closed = false;
  };
  ForkSetup setup;
  ForkModel model;
  NemoSession session;
  std::map<uint64_t, Stream> streams;

  explicit ForkRig(ForkSetup s)
      : setup(s), session(model, 1024, s.draft, s.cache_mib, s.resume, s.slots, {}, s.paged) {}
  int Open(uint64_t id, const OpenRequest& r, uint64_t donor = 0) {
    const size_t sequences = session.PagePool()->ActiveSequenceCount();
    const auto events = donor ? session.OpenFork(id, r, donor) : session.Open(id, r);
    assert(events.size() == 1 && events[0].kind == CRUCIBLE_EVENT_OPENED && events[0].request_id == id);
    assert(events[0].prompt_tokens == r.ids.size() && events[0].completion_tokens == 0);
    const int cached = int(events[0].cached_tokens);
    model.CheckOpened(r, cached);
    model.seen[model.selected].clear();
    model.check_draft[model.selected] = setup.draft && (setup.resume || setup.cache_mib) && r.cache_control != "bypass";
    streams[id] = {.request = r, .slot = model.selected, .cached = cached, .tokens = {}, .logits = {}};
    session.PagePool()->CheckInvariants();
    assert(session.PagePool()->ActiveSequenceCount() == sequences + 1);
    return cached;
  }
  void Take(const Events& events) {
    for (const auto& e : events) {
      auto& s = streams.at(e.request_id);
      assert(!s.done && !s.paused);
      if (e.kind == CRUCIBLE_EVENT_TOKEN) s.tokens.push_back(e.token);
      s.done = e.kind == CRUCIBLE_EVENT_DONE;
      s.paused = e.kind == kEventPaused;
      s.logits = model.seen[s.slot];
    }
    session.PagePool()->CheckInvariants();
  }
  void Prefill(uint64_t id) {
    while (streams.at(id).tokens.empty() && !streams.at(id).done) Take(session.Prefill(id, {}, 0, {}));
  }
  std::vector<uint64_t> Active() const {
    std::vector<uint64_t> ids;
    for (const auto& [id, s] : streams) if (!s.done && !s.paused && !s.tokens.empty()) ids.push_back(id);
    return ids;
  }
  void Step(int passes = 1) {
    for (; passes-- > 0 && !Active().empty();) Take(session.Step(Active()));
  }
  void Close(uint64_t id) {
    session.Close(id);
    streams.at(id).done = streams.at(id).closed = true;
    session.PagePool()->CheckInvariants();
  }
  void Finish() { while (!Active().empty()) Step(); }
  // Each stream gives a prefix of its own cold run: all of it, unless the test closed or paused it.
  void Check() const {
    for (const auto& [id, s] : streams) {
      ForkSetup alone{.draft = setup.draft, .slots = 2};
      ForkRig cold(alone);
      cold.model.close_at = model.close_at;
      auto r = s.request;
      r.cache_control = "auto";
      assert(cold.Open(1, r) == 0);
      cold.Prefill(1);
      cold.Finish();
      const auto& want = cold.streams.at(1);
      const auto starts = [](const auto& all, const auto& part) {
        return part.size() <= all.size() && std::equal(part.begin(), part.end(), all.begin());
      };
      assert(!s.tokens.empty() && starts(want.tokens, s.tokens));
      if (s.done && !s.closed) assert(s.tokens == want.tokens);
      assert(s.logits.size() >= s.tokens.size() && starts(want.logits, s.logits));
    }
  }
};

static OpenRequest ForkPrompt(int n, int max_tokens, uint64_t seed) {
  auto r = RoutedPrompt(n, kTop);
  r.phases = {};
  r.max_tokens = max_tokens;
  r.temperature = 1;
  r.seed = seed;
  return r;
}

static OpenRequest Sibling(OpenRequest r, uint64_t child) {
  r.seed += child;
  return r;
}

// One prompt, one to three children, on page edges and inside a page, for a stock and an ablated tenant.
static void CheckForkParity() {
  std::mt19937 rng(17);
  for (const int prompt : {1, 40, 63, 64, 65, 100, 128, 300}) {
    for (const int children : {1, 2, 3}) {
      for (const int mode : {0, 1, 2, 3}) {
        ForkRig rig({.draft = mode % 2 == 1, .resume = mode >= 1, .cache_mib = mode == 3 ? 128 : 0});
        rig.model.native_copy = mode != 2;
        auto r = ForkPrompt(prompt, 90, 1000 * prompt);
        r.ablate = children == 2;
        if (r.ablate) r.tenant[3] = 7;
        assert(rig.Open(1, r) == 0);
        rig.Prefill(1);
        const auto& pool = *rig.session.PagePool();
        const int rows = rig.model.target_rows;
        for (int c = 1; c <= children; ++c) {
          const uint32_t before = pool.Counts().active_unique_pages;
          assert(rig.Open(1 + c, Sibling(r, c), 1) == prompt);
          assert(pool.Counts().active_unique_pages == before + (prompt % 64 ? 1 : 0));
        }
        assert(rig.model.state_copies == (rig.model.native_copy ? children : 0));
        // The donor and the first children can decode before the last child emits its first token.
        for (int c = 1; c <= children; ++c) {
          const int ran = rig.model.target_rows;
          rig.Prefill(1 + c);
          assert(rig.model.target_rows == ran);
          rig.Step(int(rng() % 4));
        }
        assert(rows == prompt);
        rig.Finish();
        rig.Check();
        for (int c = 1; c <= children; ++c) assert(rig.streams.at(1 + c).tokens != rig.streams.at(1).tokens);
        assert(pool.ActiveSequenceCount() == 0 && !rig.session.Poisoned());
      }
    }
  }
  std::puts("NemoChonk fork parity test passed");
}

static void CheckForkLifetimes() {
  for (const int prompt : {128, 150}) {
    for (const bool resume : {false, true}) {
      for (const int close_after : {0, 1, 70}) {
        // The donor leaves first. Its pages and its slot serve another request while the children decode.
        ForkRig rig({.draft = resume, .resume = resume, .cache_mib = resume ? 128 : 0});
        const auto r = ForkPrompt(prompt, 100, 5);
        rig.Open(1, r);
        rig.Prefill(1);
        for (uint64_t c : {2, 3}) assert(rig.Open(c, Sibling(r, c), 1) == prompt);
        if (!close_after) rig.Close(1);
        for (uint64_t c : {2, 3}) rig.Prefill(c);
        rig.Step(close_after);
        if (close_after) rig.Close(1);
        auto other = ForkPrompt(200, 60, 9);
        other.ids[0] = 9;
        rig.Open(4, other);
        rig.Prefill(4);
        rig.Step(5);
        rig.Close(3);
        rig.Finish();
        rig.Check();
        assert(rig.session.PagePool()->ActiveSequenceCount() == 0);
      }
    }
  }
  {
    // A child that ends on its first token, and a donor that ends before the fork.
    ForkRig rig({});
    auto r = ForkPrompt(70, 1, 5);
    rig.Open(1, r);
    rig.Prefill(1);
    assert(rig.streams.at(1).done && rig.Open(2, r, 1) == 0);
    rig.Close(2);
    r.max_tokens = 20;
    rig.Open(3, r);
    rig.Prefill(3);
    auto once = Sibling(r, 1);
    once.max_tokens = 1;
    assert(rig.Open(4, once, 3) == 70);
    rig.Prefill(4);
    assert(rig.streams.at(4).done);
    rig.Finish();
    rig.streams.erase(2);
    rig.Check();
  }
  std::puts("NemoChonk fork lifetime test passed");
}

static void CheckForkPool() {
  for (const bool resume : {false, true}) {
    // LIFO: a full pool pauses the newest child, then the older child, then the donor. The oldest request survives.
    ForkSetup setup{.draft = resume, .resume = resume};
    setup.paged.kv_pool_pages = 8;
    ForkRig rig(setup);
    auto old = ForkPrompt(100, 400, 3);
    old.ids[0] = 9;
    rig.Open(1, old);
    rig.Prefill(1);
    const auto r = ForkPrompt(100, 300, 4);
    rig.Open(2, r);
    rig.Prefill(2);
    for (uint64_t c : {3, 4}) assert(rig.Open(c, Sibling(r, c), 2) == 100);
    for (uint64_t c : {3, 4}) rig.Prefill(c);
    std::vector<uint64_t> paused;
    while (!rig.Active().empty()) {
      rig.Step();
      for (uint64_t c : {4, 3, 2})
        if (rig.streams.at(c).paused && std::find(paused.begin(), paused.end(), c) == paused.end()) paused.push_back(c);
    }
    assert((paused == std::vector<uint64_t>{4, 3, 2}) && rig.streams.at(1).done);
    rig.Check();
    // A paused child resumes as an ordinary request with its tokens so far.
    auto again = rig.streams.at(4).request;
    const auto part = rig.streams.at(4).tokens;
    again.ids.insert(again.ids.end(), part.begin(), part.end());
    again.max_tokens -= int(part.size());
    rig.streams.clear();
    rig.Open(5, again);
    rig.Prefill(5);
    rig.Finish();
    rig.Check();
  }
  {
    // Contraction moves shared pages while two children decode on them.
    ForkSetup setup{.draft = true, .resume = true, .slots = 5};
    setup.paged.kv_pages_per_segment = 8;
    setup.paged.kv_min_segments = 1;
    setup.paged.kv_max_segments = 6;
    setup.paged.reserve_bytes = 1ULL << 30;
    ForkRig rig(setup);
    rig.session.SetHostPressureOverrideForTest(HostPressureSample{64ULL << 30, 0.0, true, {}, false, {}});
    auto big = ForkPrompt(900, 40, 3);
    big.ids[0] = 9;
    big.cache_control = "bypass";
    rig.Open(1, big);
    rig.Prefill(1);
    const auto r = ForkPrompt(150, 60, 4);
    rig.Open(2, r);
    rig.Prefill(2);
    for (uint64_t c : {3, 4}) assert(rig.Open(c, Sibling(r, c), 2) == 150);
    for (uint64_t c : {3, 4}) rig.Prefill(c);
    rig.Step(3);
    rig.Close(1);
    rig.Close(2);
    const auto& pool = *rig.session.PagePool();
    const uint32_t before = pool.AllocatedSegments();
    const int moved = rig.model.relocated;
    while (pool.CanShrinkTailSegment() && rig.session.ShrinkTailSegmentNow(false)) rig.Step();
    assert(pool.AllocatedSegments() < before && rig.model.relocated > moved);
    rig.Finish();
    rig.Check();
  }
  {
    // Without a page for its own tail, the child is an ordinary open, and that open finds the pool full.
    ForkSetup setup;
    setup.paged.kv_pool_pages = 2;
    ForkRig rig(setup);
    const auto r = ForkPrompt(100, 20, 4);
    rig.Open(1, r);
    rig.Prefill(1);
    try { rig.session.OpenFork(2, Sibling(r, 1), 1); assert(false); }
    catch (const Failure& e) { assert(std::string_view(e.what()).starts_with("kv_pool_busy")); }
    const auto& pool = *rig.session.PagePool();
    pool.CheckInvariants();
    assert(pool.ActiveSequenceCount() == 1 && !rig.session.Poisoned());
    rig.Finish();
    rig.Check();
  }
  {
    // On a page edge the fork needs no page.
    ForkSetup setup;
    setup.paged.kv_pool_pages = 2;
    ForkRig rig(setup);
    const auto r = ForkPrompt(128, 1, 4);
    auto donor = r;
    donor.max_tokens = 2;
    rig.Open(1, donor);
    rig.Prefill(1);
    assert(rig.Open(2, Sibling(r, 1), 1) == 128);
    rig.Prefill(2);
    rig.Check();
  }
  std::puts("NemoChonk fork under pool pressure test passed");
}

// Without a cache, every fallback opens cold, so cached_tokens tells which path ran.
static void CheckForkFallback() {
  const auto base = ForkPrompt(100, 20, 4);
  const auto expect = [&](bool fork, const OpenRequest& donor, const OpenRequest& child, auto before, bool draft = false) {
    ForkRig rig({.draft = draft});
    rig.Open(1, donor);
    rig.Prefill(1);
    before(rig);
    assert(rig.Open(2, child, 1) == (fork ? int(donor.ids.size()) : 0));
    rig.Prefill(2);
    if (child.spec) return;  // This model checks rows, not proposals.
    rig.Finish();
    rig.Check();
  };
  const auto none = [](ForkRig&) {};
  const auto changed = [&](auto change, bool draft = false) {
    auto child = base;
    change(child);
    expect(false, base, child, none, draft);
  };
  expect(true, base, base, none);
  changed([](auto& r) { r.ids[50] ^= 1; });
  changed([](auto& r) { r.ids.pop_back(); });
  changed([](auto& r) { r.ids.push_back(5); });
  changed([](auto& r) { r.tenant[0] ^= 1; });
  changed([](auto& r) { r.ablate = true; });
  changed([](auto& r) { r.cache_control = "refresh"; });
  changed([](auto& r) { r.cache_control = "bypass"; });
  changed([](auto& r) { r.phases = RoutedPrompt(1, 14).phases; });
  {
    // The draft rows of a donor without speculation do not exist, and its full blocks stay private.
    expect(false, base, base, none, true);
    auto donor = base;
    donor.ids.resize(50);
    expect(true, donor, donor, none, true);
    auto child = donor;
    child.spec = 2;
    expect(false, donor, child, none, true);
  }
  expect(false, base, base, [](ForkRig& rig) { rig.Step(); });  // The donor decoded.
  expect(false, base, base, [](ForkRig& rig) { rig.Close(1); });
  // Sampling, limits and stops belong to the child.
  auto child = base;
  child.temperature = 0;
  child.presence_penalty = 1.5;
  child.max_tokens = 50;
  child.stop_ids = {11};
  expect(true, base, child, none);
  // Only "auto" shares rows, for each prompt length.
  for (const char* policy : {"bypass", "refresh"}) {
    auto r = base;
    r.cache_control = policy;
    expect(false, r, r, none);
    r.ids.resize(50);
    expect(false, r, r, none);
  }
  auto held = base;
  held.pause_at = 1;
  {
    ForkRig rig({});
    rig.Open(1, held);
    Events first = rig.session.Prefill(1, {}, 0, {});
    assert(first.back().kind == kEventHeld);
    auto next = base;
    next.pause_at = 0;
    assert(rig.Open(2, next, 1) == 0);
    rig.Close(2);
    // An append ran decode rows as prefill rows, so the slot is no copy of a cold prompt.
    next.ids.push_back(first.front().token);
    next.ids.push_back(5);
    rig.session.AppendTokens(1, next);
    rig.session.Prefill(1, {}, 0, {});
    assert(rig.Open(3, next, 1) == 0);
    rig.Close(3);
    // The donor has not run its prompt.
    rig.Open(4, base);
    assert(rig.Open(5, base, 4) == 0);
    for (uint64_t bad : {0, 6, 99}) {
      rig.Close(5);
      rig.session.OpenFork(6, base, bad);
      rig.session.Close(6);
      rig.Open(5, base);
    }
    Refused([&] { rig.session.OpenFork(5, base, 1); });
    Refused([&] { auto r = base; r.max_tokens = 5000; rig.session.OpenFork(6, r, 1); });
  }
  {
    // No free slot, and a request that waits in the FIFO queue: the ordinary refusals.
    ForkSetup setup{.slots = 2};
    setup.paged.kv_pool_pages = 4;
    ForkRig rig(setup);
    rig.Open(1, base);
    rig.Prefill(1);
    auto big = base;
    big.ids.assign(250, 9);
    assert(rig.session.SubmitFifo(77, big).status != crucible::AdmitStatus::Admitted);
    Refused([&] { rig.session.OpenFork(2, base, 1); });
    rig.session.AdmissionController()->CancelSequence(77, {});
    assert(rig.Open(2, base, 1) == 100);
    Refused([&] { rig.session.OpenFork(3, base, 1); });
    rig.session.PagePool()->CheckInvariants();
  }
  {
    // A flat slot has no pages to share.
    RoutedModel flat;
    flat.paged = false;
    NemoSession session(flat, 1024, false, 0, false, 2);
    assert(!session.SupportsFork());
    session.Open(1, base);
    session.PrefillBatch({1});
    assert(session.OpenFork(2, base, 1).front().cached_tokens == 0);
  }
  std::puts("NemoChonk fork fallback test passed");
}

static void CheckForkFailures() {
  ForkRig rig({});
  const auto r = ForkPrompt(100, 20, 4);
  rig.Open(1, r);
  rig.Prefill(1);
  auto constrained = r;
  constrained.constraint = crucible::ConstraintSpec{"json_schema", "{}", false};
  Refused([&] { rig.session.OpenFork(2, constrained, 1); });
  const auto& pool = *rig.session.PagePool();
  assert(pool.ActiveSequenceCount() == 1 && !rig.session.Poisoned());
  // A device failure leaves no child sequence, and the session ends as after a failed open.
  rig.model.fail_copy = true;
  try { rig.session.OpenFork(2, r, 1); assert(false); }
  catch (const Failure& e) { assert(e.Status() == CRUCIBLE_E_DEVICE); }
  assert(pool.ActiveSequenceCount() == 1 && rig.session.Poisoned());
  pool.CheckInvariants();
  std::puts("NemoChonk fork failure test passed");
}

// Reasoning on other experts. Routed rows in the prompt tail fork with it. Private routed blocks fall back.
static void CheckForkRoutes() {
  for (const bool resume : {false, true}) {
    for (const bool reuse : {false, true}) {
      for (const int start : {-1, 64, 90, 100, 20}) {
        ForkSetup setup{.resume = resume, .cache_mib = resume ? 320 : 0};
        ForkRig rig(setup);
        rig.model.reuse = reuse;
        auto r = ForkPrompt(100, 80, 6);
        r.phases = RoutedPrompt(1, 14).phases;
        r.phases.think_moe_start = start;
        rig.model.close_at = 130;
        rig.Open(1, r);
        rig.Prefill(1);
        auto other = Sibling(r, 1);
        other.phases.think_moe_alpha_norm = true;
        const int fallback = !resume ? 0 : start < 0 ? 100 : start;
        assert(rig.Open(2, other, 1) == fallback);
        rig.Close(2);
        rig.streams.erase(2);
        const int cached = rig.Open(3, Sibling(r, 2), 1);
        assert(cached == (start == 20 ? fallback : 100));
        rig.Open(4, Sibling(r, 3), 1);
        for (uint64_t c : {3, 4}) rig.Prefill(c);
        rig.Finish();
        rig.Check();
        // The reply of a child backs its own next turn.
        auto next = rig.streams.at(3).request;
        const auto reply = rig.streams.at(3).tokens;
        AppendTurn(next, reply, 5, 200);
        next.phases.think_moe_start = -1;
        const int hit = rig.Open(5, next);
        if (resume && reuse && start < 0) assert(hit == 100 + int(reply.size()) - 1);
        rig.Close(5);
      }
    }
  }
  std::puts("NemoChonk fork with routed experts test passed");
}

struct ForkVision final : HotPathPagedMock {
  int encoded = 0;
  bool HasVision() const override { return true; }
  std::vector<float> EncodeVisionImage(const uint8_t*, int h, int w) override {
    ++encoded;
    return std::vector<float>(size_t(h / kVisionUnit) * (w / kVisionUnit) * kWidth);
  }
  void PrefillWithOverrides(std::span<const int> ids, int pos, int logits, bool mtp, std::span<const int>,
                            std::span<const float>) override { Prefill(ids, pos, logits, mtp); }
};

static void CheckForkImages() {
  std::array<std::string, 2> path, digest;
  for (int i = 0; i < 2; ++i) {
    path[i] = "/tmp/nemochonk_test_fork" + std::to_string(i) + "_" + std::to_string(getpid()) + ".rgb";
    const std::vector<uint8_t> rgb(28u * 56u * 3u, uint8_t(40 + i));
    std::ofstream(path[i], std::ios::binary).write(reinterpret_cast<const char*>(rgb.data()), std::streamsize(rgb.size()));
    digest[i] = ComputeImageDigest(28, 56, rgb.data(), rgb.size());
  }
  ForkVision model;
  NemoSession session(model, 256, false, 0, false, 4);
  OpenRequest r;
  r.ids = {1, 3, 10, 10, 13, 4};
  r.ids.resize(90, 7);
  r.max_tokens = 9;
  r.default_stop = false;
  r.images = {{2, 28, 56, digest[0], path[0]}};
  session.Open(1, r);
  const int first = session.PrefillBatch({1}).front().token;
  assert(session.OpenFork(2, r, 1).front().cached_tokens == 90);
  assert(session.PrefillBatch({2}).front().token == first && model.encoded == 1);
  auto other = r;
  other.images[0].digest = digest[1];
  other.images[0].path = path[1];
  assert(session.OpenFork(3, other, 1).front().cached_tokens == 0);
  session.PrefillBatch({3});
  assert(model.encoded == 2);
  for (const auto& p : path) std::remove(p.c_str());
  std::puts("NemoChonk fork with images test passed");
}

// Close logits, so that sampled children differ, with real proposals and with the rebase at the end of a turn.
struct ForkSpec : HotPathPagedMock {
  bool rebase = false;
  ForkSpec() { for (auto& b : banks) b.competing = true; }
  bool NeedsRebase() const override { return rebase; }
};

static void CheckForkSpeculation() {
  std::mt19937 rng(23);
  for (int trial = 0; trial < 400; ++trial) {
    ForkSpec model;
    model.rebase = trial % 2;
    NemoSession session(model, 1024, true, trial % 3 ? 0 : 128, trial % 4 < 2, 4);
    OpenRequest r = ForkPrompt(1 + int(rng() % 150), 1 + int(rng() % 90), trial);
    for (auto& v : r.ids) v = int(rng() % 32);
    r.temperature = trial % 5 ? .8 : 0;
    r.spec = int(rng() % 4);
    if (trial % 7 == 0) r.presence_penalty = .75;
    if (trial % 6 == 0) r.lookup = 3;
    std::array<OpenRequest, 5> requests;
    std::array<HeldRun, 5> runs;
    const auto add = [&](const Events& events) {
      for (uint64_t id = 1; id <= 4; ++id) runs[id].Add(id, events);
    };
    requests[1] = r;
    session.Open(1, r);
    while (runs[1].tokens.empty()) add(session.PrefillBatch({1}));
    const int children = 1 + int(rng() % 3);
    for (int c = 2; c <= 1 + children; ++c) {
      auto child = Sibling(r, c);
      if (child.spec) child.spec = 1 + int(rng() % 3);
      requests[c] = child;
      const bool published = r.ids.size() < 64 || r.spec || trial % 4 < 2 || trial % 3 == 0;
      const bool forks = !runs[1].done && published;
      const auto cached = session.OpenFork(c, child, 1).front().cached_tokens;
      if (forks) assert(cached == r.ids.size());
    }
    for (int c = 2; c <= 1 + children; ++c) while (runs[c].tokens.empty()) add(session.PrefillBatch({uint64_t(c)}));
    for (;;) {
      std::vector<uint64_t> ids;
      for (uint64_t id = 1; id <= uint64_t(1 + children); ++id) if (!runs[id].done) ids.push_back(id);
      if (ids.empty()) break;
      add(rng() % 3 ? session.VerifyStep(ids) : session.Step(ids));
    }
    for (int id = 1; id <= 1 + children; ++id)
      assert(runs[id].tokens == ColdTurn<ForkSpec>(requests[id], true, rng));
    session.PagePool()->CheckInvariants();
    assert(session.PagePool()->ActiveSequenceCount() == 0 && !session.Poisoned());
  }
  std::puts("NemoChonk fork with speculation test passed");
}

static void CheckFork() {
  CheckForkParity();
  CheckForkLifetimes();
  CheckForkPool();
  CheckForkFallback();
  CheckForkFailures();
  CheckForkRoutes();
  CheckForkImages();
  CheckForkSpeculation();
}

int main(int argc,char** argv) {
  {
    HotPathPagedMock model;
    NemoSession session(model, 4096, false, 0, false, 4);
    assert(session.PagePool()->TotalPages() == crucible::kKvDefaultPagesPerSegment);
    HotPathPagedMock wide;
    NemoSession large(wide, 131072, false, 0, false, 4);
    assert(large.PagePool()->TotalPages() == 131072 / crucible::kKvPageTokens);
  }
  if (argc==2 && std::string_view(argv[1])=="--lookup-stats") {
    CheckLookupDispatch();
    return 0;
  }
  if (argc==2 && std::string_view(argv[1])=="--fork") {
    CheckFork();
    return 0;
  }
  CheckFork();
  CheckAppend();
  CheckAppendRouterBias();
  CheckAppendDuringSpill();
  CheckRoutedReplies();
  for (bool paged : {false, true}) {
    RoutedModel model;
    model.paged = paged;
    NemoSession session(model, 1024, false, 128, true);
    const auto stock = RoutedPrompt(64, kTop);
    assert(CheckRouteTurn(session, model, stock) == 0);
    assert(CheckRouteTurn(session, model, RoutedPrompt(128, 14)) == 64);
    assert(CheckRouteTurn(session, model, RoutedPrompt(128, kTop)) == 128);
  }
  CheckRoutedRestart();
  for (bool paged : {false, true}) {
    CheckLoraIsolation(paged);
    CheckRouteIsolation(paged);
    CheckReplayParity(paged);
    for (bool rebase : {false, true}) CheckRouteTail(paged, rebase);
  }
  CheckRoutedPause(67);
  CheckRoutedPause(210);
  CheckReplayChunks();
  CheckRandomRouteTurns();
  CheckRandomPagedRouteTurns();
  CheckRoutedFifo();
  CheckOpenDuringSpill();
  CheckFullPoolReload();
  CheckGridAtChunkEnd(0);
  CheckGridAtChunkEnd(200);
  CheckMaintenanceCompletesProvenPrefix();
  CheckDecodeGridCapture();
  CheckSpillRestart();
  CheckRouteSpans();
  CheckThinkingRoutes();
  CheckOptionalThinking();
  CheckPhaseSpeculation();
  CheckRoutedPages();
  CheckLookupDispatch();
  CheckLookup();
  for (int width=1;width<=kMaxSlots;++width) {
    assert(UseBatchDraft(width,true)==(width<=8));
    assert(UseBatchDraft(width,false)==(width<=8));
    assert(BatchDraftDepth(width,true)==(width<=8 ? 3 : 0));
    const int depth = BatchDraftDepth(width,false);
    if (width<6) assert(depth==3);
    else if (width<=7) assert(depth==2);
    else if (width==8) assert(depth==1);
    else assert(depth==0);
    if (depth>0) assert(width*(1+depth)<=kPackedRows);
  }
  assert(BatchDraftDepth(0,false)==0);
  // Direct DecodeBatch callers may still request depth 3. ProposeBatch caps
  // each row to BatchDraftDepth so C=6..8 default mode stays degraded.
  for (int width=1;width<=kMaxSlots;++width) {
    for (int requested=0;requested<=3;++requested) {
      const int exact_steps=BatchProposeDepth(requested,width,true);
      const int default_steps=BatchProposeDepth(requested,width,false);
      if (width<=8) assert(exact_steps==requested);
      else assert(exact_steps==0);
      if (width<6) assert(default_steps==requested);
      else if (width<=7) assert(default_steps==(requested<2 ? requested : 2));
      else if (width==8) assert(default_steps==(requested<1 ? requested : 1));
      else assert(default_steps==0);
      if (default_steps>0) assert(width*(1+default_steps)<=kPackedRows);
    }
  }
  assert(BatchProposeDepth(3,0,false)==0);
  assert(BatchProposeDepth(-1,4,false)==0);
  assert(!ExtendDraft(0,1.99f) && ExtendDraft(0,2.f));
  assert(!ExtendDraft(1,2.99f) && ExtendDraft(1,3.f));
  assert(!ExtendDraft(1,NAN));
  // Batched proposals are optional. A near tie must not buy a target
  // row merely to find out that the next draft token is uncertain.
  assert(PlanDraft(0,1.99f)==DraftAction::Discard);
  assert(PlanDraft(0,2.f)==DraftAction::Last);
  assert(PlanDraft(0,3.f)==DraftAction::Continue);
  assert(PlanDraft(1,2.99f)==DraftAction::Discard);
  assert(PlanDraft(1,3.f)==DraftAction::Continue);
  assert(PlanDraft(2,3.99f)==DraftAction::Discard);
  assert(PlanDraft(2,4.f)==DraftAction::Last);
  CheckOwnership();
  CheckPacked();
  FuzzPacked();
  CheckInterleave();
  CheckLayerBoundaryInterleave();
  CheckPagedLayerInterleavePinning();
  CheckUncontendedMultiSlotPrefill();
  CheckBoundedClose();
  CheckLiveChoice();
  CheckSharedCache();
  CheckCache();
  CheckBoundedCache();
  CheckSampling();
  CheckTreeSampling();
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
  assert(FitsSession(need, 2048, need+(10240ULL<<20), need, 8192));
  assert(!FitsSession(need, 2048, need+(10240ULL<<20), need-1, 8192));
  assert(!FitsSession(need, 2048, need+(10240ULL<<20)-1, need, 8192));

  // Split only at cache frontiers, not at projection tile boundaries.
  {
    struct RecordingFake : Fake {
      struct Call { int pos, size, logits; };
      std::vector<Call> calls;
      int PassRows() const override { return 4096; }
      void Prefill(std::span<const int> ids, int pos, int logits, bool mtp) override {
        calls.push_back({pos, int(ids.size()), logits});
        Model::Prefill(ids, pos, logits, mtp);
      }
    } rec;
    NemoSession s(rec, 4096, true, 16, true, 1);
    OpenRequest r;
    r.ids.assign(2903, 7);
    r.max_tokens = 1;
    r.default_stop = false;
    s.Open(1, r);
    auto ev = s.Prefill(1, {}, 16, {});
    assert(ev.size() == 2 && ev[0].kind == CRUCIBLE_EVENT_TOKEN && ev[1].kind == CRUCIBLE_EVENT_DONE);
    assert(rec.calls.size() == 1);
    assert(rec.calls[0].pos == 0 && rec.calls[0].size == 2903 && rec.calls[0].logits == 1);

    // Only the cache prefix needs an intermediate state.
    rec.calls.clear();
    r.cache_control = "refresh";
    r.cache_prefix_tokens = 1500;
    s.Open(2, r);
    ev = s.Prefill(2, {}, 16, {});
    assert(ev.size() == 2 && ev[1].kind == CRUCIBLE_EVENT_DONE);
    assert(rec.calls.size() == 2);
    assert(rec.calls[0].pos == 0 && rec.calls[0].size == 1500 && rec.calls[0].logits == 0);
    assert(rec.calls[1].pos == 1500 && rec.calls[1].size == 1403 && rec.calls[1].logits == 1);

    r.cache_control = "bypass";
    r.cache_prefix_tokens = 0;
    for (int n : {1,17,63,64,65,127,128,129,255,256,448,511,512,513,1984,2047,2048,2049,4095,4096}) {
      rec.calls.clear();
      r.ids.assign(n, 9);
      s.Open(n+2, r);
      ev = s.Prefill(n+2, {}, 16, {});
      assert(ev.size() == 2 && rec.calls.size() == 1);
      assert(rec.calls[0].pos == 0 && rec.calls[0].size == n && rec.calls[0].logits == 1);
    }
  }

  // A checkpoint belongs to the last complete page, even when its
  // projection was a partial tile. The remaining rows need a second pass.
  for (int n : {511, 512, 513, 1984, 2047, 2048, 2049}) {
    struct PagedTrace : HotPathPagedMock {
      std::vector<int> lengths, checkpoints;
      int PassRows() const override { return 4096; }
      void Prefill(std::span<const int> ids, int pos, int rows, bool mtp) override {
        assert(pos == banks[selected].end);
        lengths.push_back(int(ids.size()));
        Packed::Prefill(ids, pos, rows, mtp);
      }
      void ExtractGdpCheckpoint(int slot, uint8_t* dst) override {
        checkpoints.push_back(banks[slot].end);
        HotPathPagedMock::ExtractGdpCheckpoint(slot, dst);
      }
    } model;
    NemoPagedOptions opts;
    opts.kv_pool_pages = 64;
    NemoSession s(model, 4096, true, 128, false, 1, {}, opts);
    OpenRequest r;
    r.ids.assign(n, 9);
    r.max_tokens = 1;
    r.default_stop = false;
    s.Open(1, r);
    const auto events = s.Prefill(1, {}, 16, {});
    assert(events.size() == 2 && events.back().prompt_tokens == size_t(n));
    std::vector<int> spans{n - n % 64}, checkpoints{n - n % 64};
    if (n % 64) {
      spans.push_back(n % 64);
      checkpoints.push_back(n);
    }
    assert(model.lengths == spans && model.checkpoints == checkpoints);
    assert(s.Open(2, r).front().cached_tokens == size_t(n));
    s.Close(2);
  }

  // Verify Tekken v15 xgrammar structured output: optional [THINK]/[/THINK], token-ID tool calls,
  // rollback across all phases, greedy refusal fallback, and MTP-3 speculative verification.
  {
    const std::string path = "/tmp/nemochonk_test_tekken_" + std::to_string(getpid()) + ".json";
    {
      auto b64 = [](uint8_t byte) {
        static constexpr char kA[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        std::string out(4, '=');
        out[0] = kA[byte >> 2];
        out[1] = kA[(byte & 3) << 4];
        return out;
      };
      FILE* f = std::fopen(path.c_str(), "wb");
      assert(f);
      std::fprintf(f, "{\"config\":{\"version\":\"v15\",\"default_vocab_size\":192,\"default_num_special_tokens\":64},\"special_tokens\":[");
      for (int i = 0; i < 64; ++i) {
        const char* s = i == 2 ? "</s>" : i == 9 ? "[TOOL_CALLS]" : i == 32 ? "[ARGS]" : i == 34 ? "[THINK]" : i == 35 ? "[/THINK]" : "<sp>";
        std::fprintf(f, "%s{\"rank\":%d,\"token_str\":\"%s\",\"is_control\":%s}",
                     i ? "," : "", i, s, (i == 34 || i == 35) ? "false" : "true");
      }
      std::fprintf(f, "],\"vocab\":[");
      for (int b = 0; b < 128; ++b) {
        auto enc = b64(uint8_t(b));
        std::fprintf(f, "%s{\"rank\":%d,\"token_bytes\":\"%s\"}", b ? "," : "", b, enc.c_str());
      }
      std::fprintf(f, "]}");
      std::fclose(f);
    }
    auto vocab = crucible::LoadTekkenConstraintVocab(path, 192, kEos, {kToolCalls, kArgs});
    std::remove(path.c_str());

    const auto tok = [](char c) { return 64 + int(static_cast<unsigned char>(c)); };
    const crucible::ConstraintSpec json_spec{
        "json_schema",
        R"({"type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"],"additionalProperties":false})",
        true};
    // Native control tokens disappear from the answer. A control between VERD and ICT must not
    // hide the first marker from the grammar and permit a conflicting second verdict.
    const std::string verdict =
        R"({"type":"structural_tag","format":{"type":"sequence","elements":[)"
        R"({"type":"any_text","excludes":["VERDICT: "]},{"type":"const_string","value":"VERDICT: "},)"
        R"({"type":"or","elements":[{"type":"const_string","value":"PASS"},{"type":"const_string","value":"FAIL"}]}]}})";
    for (int phase : {0, 1, 2}) {
      auto answer = crucible::MakeConstraint(*vocab, {"structural_tag", verdict, phase != 0, true}, kThinkEnd, kThinkStart);
      std::vector<uint32_t> mask;
      const auto check_controls = [&] {
        answer->FillMask(mask);
        for (int id : {kToolCalls, kArgs}) {
          assert(!answer->Accept(id) && !answer->Allows(id) && !crucible::MaskAllows(mask, id));
          assert(answer->WalkDrafts(std::vector<int>{id, tok('I')}) == 0);
        }
      };
      check_controls();
      if (phase == 2) {
        assert(answer->Accept(kThinkStart) && answer->Accept(tok('x')));
        check_controls();
        assert(answer->Accept(kThinkEnd));
        check_controls();
      }
      for (char ch : std::string("Notes\nVERD")) assert(answer->Accept(tok(ch)));
      check_controls();
      for (char ch : std::string("ICT: FA")) assert(answer->Accept(tok(ch)));
      check_controls();
      assert(answer->Accept(tok('I')) && answer->Accept(tok('L')));
      answer->FillMask(mask);
      assert(crucible::MaskAllows(mask, kEos) && answer->Accept(kEos) && answer->Terminated());
    }

    // Path A: optional [THINK] -> masked reasoning (control tokens 0..63 except [/THINK] rejected) -> [/THINK] -> JSON -> EOS.
    auto c = crucible::MakeConstraint(*vocab, json_spec, kThinkEnd, kThinkStart);
    assert(!c->Armed() && !c->Free());
    assert(c->Allows(kThinkStart) && c->Allows(tok('{')) && !c->Allows(tok('x')));
    assert(c->Accept(kThinkStart));
    // Tekken v15 masks control tokens (< specials) during kInThink, so Free() is false.
    assert(!c->Free() && !c->Armed());
    // High #1 regression: [TOOL_CALLS] (9), </s> (2), [ARGS] (32), [THINK] (34), and illegal specials (10) are rejected in kInThink.
    for (int forbidden : {kEos, kToolCalls, 10, kArgs, kThinkStart}) {
      assert(!c->Allows(forbidden));
      assert(!c->Accept(forbidden));
    }
    {
      std::vector<uint32_t> mask;
      c->FillMask(mask);
      for (int forbidden : {kEos, kToolCalls, 10, kArgs, kThinkStart}) assert(!crucible::MaskAllows(mask, forbidden));
      assert(crucible::MaskAllows(mask, kThinkEnd));
      assert(crucible::MaskAllows(mask, tok('!')));
      // ChooseGreedy and ChooseKeyed (with and without top_k/min_p) must never emit control tokens in kInThink.
      std::vector<float> logits(192, -10.f);
      logits[kToolCalls] = 30.f;
      logits[kEos] = 29.f;
      logits[10] = 28.f;
      logits[tok('a')] = 15.f;
      auto cg = crucible::MakeConstraint(*vocab, json_spec, kThinkEnd, kThinkStart);
      assert(cg->Accept(kThinkStart));
      const int chosen_g = crucible::ChooseGreedy(*cg, kToolCalls, [&] { return logits; });
      assert(chosen_g == tok('a'));
      auto ck = crucible::MakeConstraint(*vocab, json_spec, kThinkEnd, kThinkStart);
      assert(ck->Accept(kThinkStart));
      crucible::sampling::Options opts;
      opts.temperature = 0.7;
      opts.top_k = 4;
      opts.min_p = 0.05;
      opts.seed = 7;
      const int chosen_k = crucible::ChooseKeyed(*ck, logits, opts, 7, 1);
      assert(chosen_k == tok('a'));
    }
    c->Rollback(1);
    assert(!c->Free() && !c->Armed() && c->Allows(kThinkStart));
    assert(c->Accept(kThinkStart));
    assert(c->Accept(tok('!')));  // arbitrary reasoning token
    assert(c->Accept(kThinkEnd));
    assert(c->Armed());
    c->Rollback(2);
    assert(!c->Free() && !c->Armed() && !c->Allows(kToolCalls) && c->Allows(kThinkEnd));
    assert(c->Accept(tok('a')) && c->Accept(kThinkEnd) && c->Armed());
    assert(!c->Accept(kThinkStart));  // [THINK] forbidden once armed
    assert(!c->Accept(kToolCalls));   // [TOOL_CALLS] forbidden inside json_schema
    for (char ch : std::string(R"({"ok":true})")) assert(c->Accept(tok(ch)));
    assert(c->Accept(kEos) && c->Terminated());

    // Path B: skip [THINK] directly into JSON.
    auto c2 = crucible::MakeConstraint(*vocab, json_spec, kThinkEnd, kThinkStart);
    assert(c2->Accept(tok('{')) && c2->Armed());
    c2->Rollback(1);
    assert(!c2->Armed() && !c2->Free() && c2->Allows(kThinkStart));

    // Path C: reasoning=false forbids [THINK] at step 0.
    auto c3 = crucible::MakeConstraint(*vocab, {"json_schema", json_spec.spec, false}, kThinkEnd, kThinkStart);
    assert(c3->Armed() && !c3->Allows(kThinkStart) && c3->Allows(tok('{')));

    // Path D: structural_tag with BOTH json_schema and native token-ID tool call.
    const std::string combo = R"({"type":"structural_tag","format":{"type":"or","elements":[)"
                              R"({"type":"json_schema","json_schema":{"type":"object","properties":{"a":{"type":"string"}},"required":["a"],"additionalProperties":false},"max_whitespace_cnt":16},)"
                              R"({"type":"sequence","elements":[{"type":"token","token":9},{"type":"const_string","value":"fn"},{"type":"token","token":32},{"type":"json_schema","json_schema":{"type":"object","properties":{"x":{"type":"integer"}},"required":["x"],"additionalProperties":false},"max_whitespace_cnt":16}]}]}})";
    auto c4 = crucible::MakeConstraint(*vocab, {"structural_tag", combo, true}, kThinkEnd, kThinkStart);
    // Token 9 ([TOOL_CALLS]) is accepted as tool call trigger, followed by fn [ARGS] {"x":1} </s>.
    assert(c4->Accept(kToolCalls));
    assert(c4->Accept(tok('f')) && c4->Accept(tok('n')) && c4->Accept(kArgs));
    for (char ch : std::string(R"({"x":1})")) assert(c4->Accept(tok(ch)));
    assert(c4->Accept(kEos) && c4->Terminated());

    // Token 9 ([TOOL_CALLS]) is NEVER accepted inside a JSON string value!
    auto c5 = crucible::MakeConstraint(*vocab, {"structural_tag", combo, false}, kThinkEnd, kThinkStart);
    for (char ch : std::string(R"({"a":")")) assert(c5->Accept(tok(ch)));
    assert(!c5->Accept(kToolCalls) && !c5->Accept(kArgs));
    for (char ch : std::string(R"(hi"})")) assert(c5->Accept(tok(ch)));
    assert(c5->Accept(kEos) && c5->Terminated());

    // Path E (Medium #5a): token_dispatch (tool_choice: "auto" + strict tool) with reasoning=false and reasoning=true.
    const std::string auto_dispatch =
        R"({"type":"structural_tag","format":{"type":"token_dispatch","rules":[[9,{"type":"sequence","elements":[)"
        R"({"type":"const_string","value":"fn"},{"type":"token","token":32},)"
        R"({"type":"json_schema","json_schema":{"type":"object","properties":{"x":{"type":"integer"}},"required":["x"],"additionalProperties":false},"max_whitespace_cnt":16}]}]],)"
        R"("loop":false,"exclude_tokens":[32]}})";
    for (bool reasoning : {false, true}) {
      auto td = crucible::MakeConstraint(*vocab, {"structural_tag", auto_dispatch, reasoning}, kThinkEnd, kThinkStart);
      if (reasoning) {
        assert(td->Accept(kThinkStart));
        assert(!td->Accept(kToolCalls) && !td->Accept(kEos) && !td->Accept(10));
        assert(td->Accept(tok('p')) && td->Accept(kThinkEnd));
      } else {
        assert(!td->Accept(kThinkStart));
      }
      assert(td->Accept(tok('h')) && td->Accept(tok('i')));
      assert(!td->Accept(kArgs));  // stray [ARGS] forbidden in prose
      assert(td->Accept(kToolCalls));
      assert(td->Accept(tok('f')) && td->Accept(tok('n')) && td->Accept(kArgs));
      for (char ch : std::string(R"({"x":7})")) assert(td->Accept(tok(ch)));
      assert(td->Accept(kEos) && td->Terminated());

      // Pure prose ending in </s> is also allowed in auto mode.
      auto td_prose = crucible::MakeConstraint(*vocab, {"structural_tag", auto_dispatch, reasoning}, kThinkEnd, kThinkStart);
      assert(td_prose->Accept(tok('o')) && td_prose->Accept(tok('k')) && td_prose->Accept(kEos) && td_prose->Terminated());
    }

    // Path F (Issue #233): tool_choice: "none" uses any_tokens excluding [TOOL_CALLS] (9) and [ARGS] (32).
    const std::string forbid_tools =
        R"({"type":"structural_tag","format":{"type":"any_tokens","exclude_tokens":[9,32]}})";
    for (bool reasoning : {false, true}) {
      auto nc = crucible::MakeConstraint(*vocab, {"structural_tag", forbid_tools, reasoning}, kThinkEnd, kThinkStart);
      if (reasoning) {
        assert(!nc->Armed() && nc->Allows(kThinkStart) && nc->Allows(tok('{')) && nc->Allows(kEos));
        assert(!nc->Allows(kToolCalls) && !nc->Allows(kArgs) && !nc->Allows(kThinkEnd) && !nc->Allows(10));
        assert(nc->Accept(kThinkStart));
        assert(!nc->Allows(kToolCalls) && !nc->Allows(kArgs) && !nc->Allows(kEos) && !nc->Allows(10));
        assert(nc->Accept(tok('p')) && nc->Accept(kThinkEnd) && nc->Armed());
        nc->Rollback(2);
        assert(!nc->Armed() && !nc->Allows(kToolCalls) && nc->Allows(kThinkEnd));
        assert(nc->Accept(tok('p')) && nc->Accept(kThinkEnd) && nc->Armed());
      } else {
        assert(nc->Armed() && !nc->Allows(kThinkStart));
      }
      assert(!nc->Allows(kToolCalls) && !nc->Allows(kArgs) && !nc->Allows(kThinkStart) && !nc->Allows(kThinkEnd) &&
             !nc->Allows(10));
      std::vector<uint32_t> mask;
      nc->FillMask(mask);
      for (int forbidden : {kToolCalls, kArgs, kThinkStart, kThinkEnd, 10}) assert(!crucible::MaskAllows(mask, forbidden));
      assert(crucible::MaskAllows(mask, kEos) && crucible::MaskAllows(mask, tok('{')) && crucible::MaskAllows(mask, tok('a')));
      // Greedy and sampled selection must skip [TOOL_CALLS] and [ARGS] even when their logits win.
      std::vector<float> logits(192, -10.f);
      logits[kToolCalls] = 30.f;
      logits[kArgs] = 29.f;
      logits[tok('{')] = 15.f;
      assert(crucible::ChooseGreedy(*nc, kToolCalls, [&] { return logits; }) == tok('{'));
      crucible::sampling::Options opts;
      opts.temperature = 0.7;
      opts.top_k = 4;
      opts.min_p = 0.05;
      opts.seed = 11;
      assert(crucible::ChooseKeyed(*nc, logits, opts, 11, 1) == tok('{'));
      for (char ch : std::string(R"({"action":"ls"})")) assert(nc->Accept(tok(ch)));
      assert(!nc->Accept(kToolCalls) && !nc->Accept(kArgs));
      assert(nc->Accept(kEos) && nc->Terminated());
    }

    // End-to-end NemoSession with constraint + MTP-3 verification (greedy + sampled).
    struct ConstrainedFake : Model {
      Race race{};
      void SetRace(Race r) override { race=r; }
      std::vector<int> want;
      std::vector<float> logits = std::vector<float>(8 * 192, -10.f);
      std::array<int, 8> greedy{};
      int prompt_len = 4;
      void Reset() override {}
      size_t SnapshotBytes(int, bool) const override { return 4; }
      void Transfer(int, uint8_t*, bool, bool) override {}
      void Readout() override {}
      void Save() override {}
      void Rollback(std::span<const int>, int) override {}
      void Synchronize() override {}
      std::span<const int> Greedy() const override { return greedy; }
      std::span<const float> Logits(int row) override { return {logits.data() + row * 192, 192}; }
      std::vector<int> Propose(int, int pos, int depth) override {
        std::vector<int> out;
        for (int i = 0; i < depth; ++i) {
          size_t idx = size_t(std::max(0, pos - prompt_len + 1 + i));
          out.push_back(idx < want.size() ? want[idx] : 64 + 'Z');
        }
        return out;
      }
      void Target(std::span<const int> ids, int pos, int rows) override {
        std::fill(logits.begin(), logits.end(), -10.f);
        const int first_out = pos + int(ids.size()) - rows;
        for (int r = 0; r < rows; ++r) {
          size_t idx = size_t(std::max(0, first_out + r - prompt_len + 1));
          // On row 0 deliberately put an illegal token ('Z') highest so ChooseGreedy must mask it!
          int legal = idx < want.size() ? want[idx] : kEos;
          logits[r * 192 + legal] = 20.f;
          if (r == 0 && legal != kEos) {
            logits[r * 192 + 64 + 'Z'] = 30.f;
            greedy[r] = 64 + 'Z';
          } else {
            greedy[r] = legal;
          }
        }
      }
      void Commit(std::span<const int>, int, bool) override {}
    } cf;
    std::string target_str = R"({"ok":true})";
    for (char ch : target_str) cf.want.push_back(tok(ch));
    cf.want.push_back(kEos);

    NemoSession cs(cf, 256, true, 0, false, 1, [vocab](const crucible::ConstraintSpec& s) {
      return crucible::MakeConstraint(*vocab, s, kThinkEnd, kThinkStart);
    });
    for (double temp : {0.0, 0.7}) {
      OpenRequest req;
      req.ids = {1, 3, 64 + 'a', 4};
      req.max_tokens = 32;
      req.spec = 3;
      req.temperature = temp;
      req.top_k = temp > 0 ? 16 : 0;
      req.seed = 42;
      req.constraint = crucible::ConstraintSpec{"json_schema", json_spec.spec, false};
      // Compact min-p screens on GPU and certifies against grammar/DRY; masked maxima fall back lazily.
      req.phases.output_sampling=crucible::sampling::Options{temp,0,1,.005,42};
      cs.Open(1, req);
      assert(cf.race.screen && cf.race.temperature==temp);
      std::string got;
      bool done = false;
      auto ev = cs.Prefill(1, {}, 16, {});
      while (!done) {
        for (const auto& e : ev) {
          if (e.kind == CRUCIBLE_EVENT_TOKEN && e.token != kEos) got.push_back(char(e.token - 64));
          if (e.kind == CRUCIBLE_EVENT_DONE) {
            assert(e.stopped && e.constraint_counts.has_value());
            done = true;
          }
        }
        if (!done) ev = cs.SpecStep(1);
      }
      assert(got == target_str);
    }
    // A reply with a call in its open thought can continue under the constraint that the server added by itself.
    for (const bool implicit : {true, false}) {
      OpenRequest req;
      req.ids = {1, 3, kThinkStart, tok('a'), kToolCalls, tok('f'), tok('n'), kArgs, tok('{')};
      req.max_tokens = 8;
      req.constraint = crucible::ConstraintSpec{"structural_tag", auto_dispatch, true, false, implicit};
      req.constraint_from = 2;
      bool opened = true;
      try {
        cs.Open(1, req);
        cs.Close(1);
      } catch (const crucible::ffi::Failure& e) {
        opened = false;
        assert(std::string(e.what()).starts_with("constraint_replay"));
      }
      assert(opened == implicit);
    }

    // Medium #5b: constraint_dead_end isolation in a 2-slot concurrent VerifyStep batch.
    // Slot 1 hits an empty grammar node after 1 token -> CRUCIBLE_EVENT_ERROR with kConstraintDeadEndMessage.
    // Slot 2 runs concurrently in the same batch and completes cleanly with CRUCIBLE_EVENT_DONE and !Poisoned().
    struct DeadEndAfterOne final : crucible::GrammarState {
      int step = 0;
      bool Accept(int token) override {
        if (step == 0 && token == 64 + '{') { ++step; return true; }
        return false;
      }
      void Rollback(int n) override { step -= n; }
      void FillMask(std::span<uint32_t> words) override {
        std::fill(words.begin(), words.end(), 0u);
        if (step == 0) words[(64 + '{') / 32] |= 1u << ((64 + '{') % 32);
      }
      bool Terminated() const override { return false; }
    };
    struct TwoSlotConstrained : Model {
      std::array<std::vector<int>, 2> want;
      std::vector<float> logits = std::vector<float>(16 * 192, -10.f);
      std::array<int, 16> greedy{};
      int selected = 0, prompt_len = 4;
      void Configure(int n, bool) override { assert(n == 2); }
      void Select(int i) override { selected = i; }
      void Reset() override {}
      size_t SnapshotBytes(int, bool) const override { return 4; }
      void Transfer(int, uint8_t*, bool, bool) override {}
      void Readout() override {}
      void Save() override {}
      void Rollback(std::span<const int>, int) override {}
      void Synchronize() override {}
      std::span<const int> Greedy() const override { return greedy; }
      std::span<const float> Logits(int row) override { return {logits.data() + row * 192, 192}; }
      std::vector<int> Propose(int, int pos, int depth) override {
        std::vector<int> out;
        for (int i = 0; i < depth; ++i) {
          size_t idx = size_t(std::max(0, pos - prompt_len + 1 + i));
          out.push_back(idx < want[selected].size() ? want[selected][idx] : kEos);
        }
        return out;
      }
      void Target(std::span<const int> ids, int pos, int rows) override {
        const int first_out = pos + int(ids.size()) - rows;
        for (int r = 0; r < rows; ++r) {
          std::fill_n(logits.data() + r * 192, 192, -10.f);
          size_t idx = size_t(std::max(0, first_out + r - prompt_len + 1));
          int tok_id = idx < want[selected].size() ? want[selected][idx] : kEos;
          logits[r * 192 + tok_id] = 20.f;
          greedy[r] = tok_id;
        }
      }
      void Commit(std::span<const int>, int, bool) override {}
      void DecodeBatch(std::span<const DecodeRow> rows, const AcceptRows& accept) override {
        std::vector<std::vector<int>> windows;
        int offset = 0;
        for (const auto& r : rows) {
          selected = r.slot;
          auto& input = windows.emplace_back(1, r.token);
          if (r.depth) {
            auto drafts = Propose(r.token, r.pos, r.depth);
            input.insert(input.end(), drafts.begin(), drafts.end());
          }
          const int first_out = r.pos;
          for (size_t k = 0; k < input.size(); ++k) {
            std::fill_n(logits.data() + (offset + k) * 192, 192, -10.f);
            size_t idx = size_t(std::max(0, first_out + int(k) - prompt_len + 1));
            int tok_id = idx < want[r.slot].size() ? want[r.slot][idx] : kEos;
            logits[(offset + k) * 192 + tok_id] = 20.f;
            greedy[offset + k] = tok_id;
          }
          offset += int(input.size());
        }
        offset = 0;
        for (size_t i = 0; i < rows.size(); ++i) {
          const int kept = accept(int(i), offset, windows[i], {});
          assert(kept >= 1 && kept <= int(windows[i].size()));
          offset += int(windows[i].size());
        }
      }
    } two;
    two.want[0] = {tok('{'), tok('}')};
    for (char ch : target_str) two.want[1].push_back(tok(ch));
    two.want[1].push_back(kEos);

    NemoSession iso(two, 256, true, 0, false, 2, [vocab](const crucible::ConstraintSpec& s) {
      if (s.spec == "DEAD_END") {
        return std::make_shared<crucible::Constraint>(std::make_unique<DeadEndAfterOne>(), 192, kEos, false, kThinkEnd, kThinkStart);
      }
      return crucible::MakeConstraint(*vocab, s, kThinkEnd, kThinkStart);
    });
    OpenRequest r1, r2;
    r1.ids = {1, 3, tok('a'), 4};
    r1.max_tokens = 8;
    r1.spec = 3;
    r1.constraint = crucible::ConstraintSpec{"json_schema", "DEAD_END", false};
    r2.ids = {1, 3, tok('b'), 4};
    r2.max_tokens = 32;
    r2.spec = 3;
    r2.constraint = crucible::ConstraintSpec{"json_schema", json_spec.spec, false};
    iso.Open(1, r1);
    iso.Open(2, r2);
    auto pf = iso.PrefillBatch({1, 2});
    assert(pf.size() == 2 && pf[0].token == tok('{') && pf[1].token == tok('{'));
    std::string got2(1, '{');
    bool req1_err = false, req2_done = false;
    auto batch_ev = iso.VerifyStep({1, 2});
    for (const auto& e : batch_ev) {
      if (e.request_id == 1) {
        assert(e.kind == CRUCIBLE_EVENT_ERROR && e.message == crucible::kConstraintDeadEndMessage);
        req1_err = true;
      } else {
        assert(e.request_id == 2);
        if (e.kind == CRUCIBLE_EVENT_TOKEN && e.token != kEos) got2.push_back(char(e.token - 64));
        if (e.kind == CRUCIBLE_EVENT_DONE) req2_done = true;
      }
    }
    assert(req1_err && !iso.Poisoned());
    while (!req2_done) {
      for (const auto& e : iso.VerifyStep({2})) {
        assert(e.request_id == 2);
        if (e.kind == CRUCIBLE_EVENT_TOKEN && e.token != kEos) got2.push_back(char(e.token - 64));
        if (e.kind == CRUCIBLE_EVENT_DONE) {
          assert(e.stopped && e.constraint_counts.has_value());
          req2_done = true;
        }
      }
    }
    assert(got2 == target_str && !iso.Poisoned());
  }

  // Vision staging, override injection, and image-aware prefix cache hit/miss.
  {
    struct VisionFake : Fake {
      int encoded_calls = 0;
      int override_rows_seen = 0;
      bool HasVision() const override { return true; }
      std::vector<float> EncodeVisionImage(const uint8_t* rgb, int h, int w) override {
        ++encoded_calls;
        const int n = (h / kVisionUnit) * (w / kVisionUnit);
        return std::vector<float>(size_t(n) * kWidth, float(rgb[0]) / 255.f);
      }
      void PrefillWithOverrides(std::span<const int> ids, int pos, int logits, bool mtp,
                                std::span<const int> local_rows, std::span<const float> flat_embeds) override {
        override_rows_seen += int(local_rows.size());
        assert(flat_embeds.size() == local_rows.size() * kWidth);
        Prefill(ids, pos, logits, mtp);
      }
    };
    auto write_rgb = [](const std::string& path, uint8_t fill) {
      std::vector<uint8_t> rgb(28u * 56u * 3u, fill);
      FILE* f = std::fopen(path.c_str(), "wb");
      assert(f && std::fwrite(rgb.data(), 1, rgb.size(), f) == rgb.size());
      std::fclose(f);
      return ComputeImageDigest(28, 56, rgb.data(), rgb.size());
    };
    const std::string p1 = "/tmp/nemochonk_test_vis1_" + std::to_string(getpid()) + ".rgb";
    const std::string p2 = "/tmp/nemochonk_test_vis2_" + std::to_string(getpid()) + ".rgb";
    const std::string d1 = write_rgb(p1, 42);
    const std::string d2 = write_rgb(p2, 99);

    VisionFake vm;
    NemoSession vs(vm, 128, false, 16, true, 1);
    // Prompt: [1, 3, 10, 10, 13, 4] (1x2 image -> [10, 10, 13] at offset 2, len 3)
    OpenRequest r1;
    r1.ids = {1, 3, 10, 10, 13, 4};
    r1.max_tokens = 1;
    r1.images = {{2, 28, 56, d1, p1}};
    auto ev1 = vs.Open(1, r1);
    assert(ev1.size() == 1 && ev1[0].cached_tokens == 0);
    auto pf1 = vs.Prefill(1, {}, 16, {});
    assert(!pf1.empty() && vm.encoded_calls == 1 && vm.override_rows_seen == 2);

    // Turn 2: SAME image + follow-up tokens -> cache hit covering image, NO re-encode!
    OpenRequest r2 = r1;
    r2.ids = {1, 3, 10, 10, 13, 4, 20, 21};
    auto ev2 = vs.Open(2, r2);
    assert(ev2.size() == 1 && ev2[0].cached_tokens == 6);
    auto pf2 = vs.Prefill(2, {}, 16, {});
    assert(!pf2.empty() && vm.encoded_calls == 1 && vm.override_rows_seen == 2);

    // Turn 3: DIFFERENT image (same dims, different digest) -> cache MISS, re-encode!
    OpenRequest r3 = r2;
    r3.images = {{2, 28, 56, d2, p2}};
    auto ev3 = vs.Open(3, r3);
    assert(ev3.size() == 1 && ev3[0].cached_tokens == 0);
    auto pf3 = vs.Prefill(3, {}, 16, {});
    assert(!pf3.empty() && vm.encoded_calls == 2 && vm.override_rows_seen == 4);

    // Bad digest -> recoverable REFUSED without poisoning
    OpenRequest rbad = r1;
    rbad.images[0].digest = d2;
    try { vs.Open(4, rbad); assert(false); }
    catch (const Failure& e) { assert(e.Status() == CRUCIBLE_E_REFUSED); }
    assert(!vs.Poisoned());

    // Regression: cancelling a multi-chunk vision prefill mid-image must NOT leave a reusable
    // live prefix that a later text-only or multimodal request can match across the split image.
    {
      struct ChunkVisionFake : VisionFake {
        int PassRows() const override { return 16; }
      };
      const std::string pm = "/tmp/nemochonk_test_vis_mid_" + std::to_string(getpid()) + ".rgb";
      std::vector<uint8_t> rgbm(56u * 84u * 3u, 77);
      FILE* fm = std::fopen(pm.c_str(), "wb");
      assert(fm && std::fwrite(rgbm.data(), 1, rgbm.size(), fm) == rgbm.size());
      std::fclose(fm);
      const std::string dm = ComputeImageDigest(56, 84, rgbm.data(), rgbm.size());

      // Image spans [10, 18) (56x84 => 2x3 merged => [10,10,10,12, 10,10,10,13]), straddling chunk=16.
      std::vector<int> split_ids = {1, 3, 20, 21, 22, 23, 24, 25, 26, 27,
                                    10, 10, 10, 12, 10, 10, 10, 13, 4, 28};
      const std::vector<ImageInput> split_imgs = {{10, 56, 84, dm, pm}};
      const auto split_meta = ExtractCachedImageMeta(split_imgs, 16);
      assert(split_meta.size() == 1 && split_meta[0].offset == 10 && split_meta[0].end == 18);
      assert(!CachedImagesMatch(split_meta, {}, 16));
      assert(!CachedImagesMatch(split_meta, split_imgs, 16));

      ChunkVisionFake cvm;
      NemoSession cvs(cvm, 128, false, 16, true, 1);
      OpenRequest r_split;
      r_split.ids = split_ids;
      r_split.max_tokens = 1;
      r_split.images = {{10, 56, 84, dm, pm}};
      auto ev_open = cvs.Open(10, r_split);
      assert(ev_open.size() == 1 && ev_open[0].cached_tokens == 0);
      // First chunk prefills [0, 16), stopping mid-image, then client cancels.
      auto ev_chunk1 = cvs.Prefill(10, {}, 16, {});
      assert(ev_chunk1.empty());
      cvs.Close(10);

      // Next request with identical prefix (text-only) MUST NOT reuse the split-image live slot.
      OpenRequest r_text;
      r_text.ids = split_ids;
      r_text.max_tokens = 1;
      auto ev_text = cvs.Open(11, r_text);
      assert(ev_text.size() == 1 && ev_text[0].cached_tokens == 0);
      cvs.Close(11);

      // Next request with the same image MUST ALSO NOT reuse the split-image live slot.
      auto ev_same = cvs.Open(12, r_split);
      assert(ev_same.size() == 1 && ev_same[0].cached_tokens == 0);
      cvs.Close(12);

      std::remove(pm.c_str());
    }

    // Keep the original vision offsets on both sides of a tile boundary.
    {
      struct SplitVisionFake : Fake {
        struct Call {
          int pos = 0;
          int size = 0;
          int logits = 0;
          std::vector<int> rows;
          std::vector<float> first_vals;
        };
        std::vector<Call> calls;
        int encoded_calls = 0;
        int PassRows() const override { return 4096; }
        bool HasVision() const override { return true; }
        std::vector<float> EncodeVisionImage(const uint8_t* rgb, int h, int w) override {
          ++encoded_calls;
          const int n = (h / kVisionUnit) * (w / kVisionUnit);
          std::vector<float> out(size_t(n) * kWidth, 0.f);
          for (int i = 0; i < n; ++i) {
            const float v = float(rgb[0]) * 100.f + float(i);
            std::fill_n(out.data() + size_t(i) * kWidth, kWidth, v);
          }
          return out;
        }
        void Prefill(std::span<const int> ids, int pos, int logits, bool mtp) override {
          calls.push_back({pos, int(ids.size()), logits, {}, {}});
          Model::Prefill(ids, pos, logits, mtp);
        }
        void PrefillWithOverrides(std::span<const int> ids, int pos, int logits, bool mtp,
                                  std::span<const int> local_rows, std::span<const float> flat_embeds) override {
          assert(flat_embeds.size() == local_rows.size() * kWidth);
          Call c{pos, int(ids.size()), logits, {local_rows.begin(), local_rows.end()}, {}};
          for (size_t i = 0; i < local_rows.size(); ++i) {
            assert(local_rows[i] >= 0 && local_rows[i] < int(ids.size()));
            c.first_vals.push_back(flat_embeds[i * kWidth]);
          }
          calls.push_back(std::move(c));
          Model::Prefill(ids, pos, logits, mtp);
        }
      } svf;

      const std::string ps1 = "/tmp/nemochonk_test_vis_split1_" + std::to_string(getpid()) + ".rgb";
      const std::string ps2 = "/tmp/nemochonk_test_vis_split2_" + std::to_string(getpid()) + ".rgb";
      std::vector<uint8_t> rgb1(56u * 84u * 3u, 11);  // 2x3 merged -> 8 prompt tokens [10,10,10,12, 10,10,10,13]
      std::vector<uint8_t> rgb2(28u * 56u * 3u, 22);  // 1x2 merged -> 3 prompt tokens [10,10,13]
      {
        FILE* f1 = std::fopen(ps1.c_str(), "wb");
        assert(f1 && std::fwrite(rgb1.data(), 1, rgb1.size(), f1) == rgb1.size());
        std::fclose(f1);
        FILE* f2 = std::fopen(ps2.c_str(), "wb");
        assert(f2 && std::fwrite(rgb2.data(), 1, rgb2.size(), f2) == rgb2.size());
        std::fclose(f2);
      }
      const std::string ds1 = ComputeImageDigest(56, 84, rgb1.data(), rgb1.size());
      const std::string ds2 = ComputeImageDigest(28, 56, rgb2.data(), rgb2.size());

      // Prompt of 600 tokens (>512, unaligned):
      //   Image 1 at [508, 516): rows 508,509,510=[IMG], 511=[IMG_BREAK], 512,513,514=[IMG], 515=[IMG_END]
      //   Image 2 at [520, 523): rows 520,521=[IMG], 522=[IMG_END] (wholly inside tail [512, 600))
      OpenRequest rsplit;
      rsplit.ids.assign(600, 7);
      const int span1[8] = {10, 10, 10, 12, 10, 10, 10, 13};
      for (int i = 0; i < 8; ++i) rsplit.ids[508 + i] = span1[i];
      const int span2[3] = {10, 10, 13};
      for (int i = 0; i < 3; ++i) rsplit.ids[520 + i] = span2[i];
      rsplit.max_tokens = 1;
      rsplit.default_stop = false;
      rsplit.images = {{508, 56, 84, ds1, ps1}, {520, 28, 56, ds2, ps2}};

      NemoSession svs(svf, 4096, true, 16, true, 1);
      auto open_ev = svs.Open(1, rsplit);
      assert(open_ev.size() == 1 && open_ev[0].cached_tokens == 0);
      auto pf_ev = svs.Prefill(1, {}, 16, {});
      assert(pf_ev.size() == 2 && pf_ev[0].kind == CRUCIBLE_EVENT_TOKEN && pf_ev[1].kind == CRUCIBLE_EVENT_DONE);
      assert(svf.encoded_calls == 2);
      assert(svf.calls.size() == 1);
      assert(svf.calls[0].pos == 0 && svf.calls[0].size == 600 && svf.calls[0].logits == 1);
      assert((svf.calls[0].rows == std::vector<int>{508, 509, 510, 512, 513, 514, 520, 521}));
      assert((svf.calls[0].first_vals == std::vector<float>{1100.f, 1101.f, 1102.f, 1103.f, 1104.f, 1105.f, 2200.f, 2201.f}));
      svf.calls.clear();
      OpenRequest rtail;
      rtail.ids.assign(600, 7);
      for (int i = 0; i < 3; ++i) rtail.ids[520 + i] = span2[i];
      rtail.max_tokens = 1;
      rtail.default_stop = false;
      rtail.cache_control = "bypass";
      rtail.images = {{520, 28, 56, ds2, ps2}};
      svs.Open(2, rtail);
      auto pf_tail = svs.Prefill(2, {}, 16, {});
      assert(pf_tail.size() == 2 && svf.calls.size() == 1);
      assert(svf.calls[0].pos == 0 && svf.calls[0].size == 600 && (svf.calls[0].rows == std::vector<int>{520, 521}));
      assert((svf.calls[0].first_vals == std::vector<float>{2200.f, 2201.f}));

      std::remove(ps1.c_str());
      std::remove(ps2.c_str());
    }

    std::remove(p1.c_str());
    std::remove(p2.c_str());
  }

  // Unified dynamic paged KV pool + async SSD spill + thermal drop + FIFO admission integration test.
  {
    struct PagedMock final : Packed {
      uint32_t pool_pages = 0;
      std::array<std::vector<int32_t>, kMaxSlots> bound_pages;
      int extract_kv_calls = 0, restore_kv_calls = 0, overflow_copies = 0;
      bool SupportsPagedKv() const override { return true; }
      bool AblateRequestMode() const override { return true; }
      uint32_t ConfigureKvPool(uint32_t requested_pages, int n, bool live) override {
        pool_pages = requested_pages;
        Configure(n, live);
        return pool_pages;
      }
      void BindSlotPages(int slot, std::span<const int32_t> pages) override {
        bound_pages[slot].assign(pages.begin(), pages.end());
      }
      void CopyOverflowToPage(int, int32_t, int, bool) override { ++overflow_copies; }
      void ExtractGdpCheckpoint(int slot, uint8_t* dst) override {
        std::memset(dst, 0, crucible::kNemoGdpCheckpointBytes);
        std::memcpy(dst, &banks[slot].state, sizeof(uint32_t));
        std::memcpy(dst + 4, &banks[slot].end, sizeof(int));
      }
      void RestoreGdpCheckpoint(int slot, const uint8_t* src) override {
        std::memcpy(&banks[slot].state, src, sizeof(uint32_t));
        std::memcpy(&banks[slot].end, src + 4, sizeof(int));
      }
      void ExtractKvPage(int32_t pid, uint8_t* dst) override {
        ++extract_kv_calls;
        std::memset(dst, uint8_t((pid + 17) & 0xff), crucible::kNemoPagePayloadBytes);
      }
      void RestoreKvPage(int32_t, const uint8_t*) override { ++restore_kv_calls; }
      void TransferPartialTail(int, int, int rem, uint8_t* host, bool restore, bool) override {
        if (!restore) std::memset(host, uint8_t(rem), 16);
      }
    };

    const std::string spill_dir = "/tmp/crucible-nemo-paged-spill-" + std::to_string(::getpid());
    std::filesystem::remove_all(spill_dir);
    {
      PagedMock model;
      NemoPagedOptions opts;
      opts.kv_pool_pages = 8;
      opts.state_dir = spill_dir;
      opts.state_disk_gib = 1;
      opts.state_disk_max_temp_c = 73;
      opts.state_disk_write_gib_per_day = 10;
      NemoSession session(model, 512, true, 128, true, 4, {}, opts);
      // The write-through count below needs an open thermal gate, whatever the real drive reads.
      session.SetNvmeTempOverrideForTest(45.0);
      assert(session.PagePool() && session.PagePool()->TotalPages() == 8);
      assert(session.SpillStore() != nullptr);

      // 1. Open and prefill a 128-token prompt (2 full pages) -> attaches O(1) GDP checkpoint on page 1.
      OpenRequest r;
      r.ids.resize(128);
      for (int i = 0; i < 128; ++i) r.ids[i] = 100 + i;
      r.max_tokens = 2;
      r.default_stop = false;
      auto ev1 = session.Open(1, r);
      assert(ev1.front().cached_tokens == 0);
      session.PrefillBatch({1});
      session.Step({1});  // finishes and releases to ColdCached (2 full pages, 1 GDP checkpoint)
      assert(session.PagePool()->Counts().cold_cached_pages == 2);
      assert(session.PagePool()->GdpCheckpointCount() >= 1);

      // 2. Abliterated request with IDENTICAL tokens must NOT hit stock prefix pages!
      OpenRequest r_abl = r;
      r_abl.ablate = true;
      auto ev_abl = session.Open(2, r_abl);
      assert(ev_abl.front().cached_tokens == 0);
      session.Close(2);

      // 3. Stock continuation hits all 128 tokens zero-copy via O(1) GDP checkpoint!
      OpenRequest r_cont = r;
      r_cont.ids.push_back(777);
      auto ev_cont = session.Open(3, r_cont);
      assert(ev_cont.front().cached_tokens == 128);
      session.Close(3);
      // The prefix hit proves both pages shared, so Close(3) writes them through to SSD (#169).
      assert(model.extract_kv_calls == 2);

      // 4. Async SSD spill of cold leaves -> persists to state_dir and frees UMA pages!
      session.SetNvmeTempOverrideForTest(45.0);
      const size_t spilled = session.SpillColdPages(2);
      assert(spilled == 2);
      session.FlushSpills();
      assert(session.PagePool()->Counts().cold_cached_pages == 0);
      assert(session.PagePool()->Counts().free_pages == 8);
      assert(model.extract_kv_calls == 4);

      // 5. Reopen stock prompt -> reloads BOTH pages + GDP checkpoint from SSD with SHA-256 verification!
      auto ev_reload = session.Open(4, r_cont);
      assert(ev_reload.front().cached_tokens == 128);
      assert(model.restore_kv_calls == 2);
      session.Close(4);

      // 6. Thermal saturation (>= 73.0 C) drops cold leaves in O(1) to Free without writing to SSD!
      session.SetNvmeTempOverrideForTest(74.5);
      const uint64_t prev_extracts = uint64_t(model.extract_kv_calls);
      assert(session.SpillColdPages(2) == 2);
      assert(session.PagePool()->Counts().free_pages == 8);
      assert(session.PagePool()->Counts().spilling_pages == 0);
      assert(uint64_t(model.extract_kv_calls) == prev_extracts);
      assert(session.PagePool()->GetSpillBudget().Stats().drop_thermal == 2);
      crucible::spill_test::CheckDropCounters(session.KvPoolStatusJson(), session.PagePool()->GetSpillBudget().Stats());

      // 7. Strict FIFO admission under constrained 8-page pool:
      // Active seq 10 takes 5 pages (320 tokens); seq 11 needing 5 pages queues cleanly!
      OpenRequest big;
      big.ids.assign(320, 42);
      big.max_tokens = 2;
      big.default_stop = false;
      big.cache_control = "bypass";
      OpenRequest big2 = big;
      big2.ids.assign(320, 43);
      auto a10 = session.SubmitFifo(10, big);
      assert(a10.status == crucible::AdmitStatus::Admitted);
      auto a11 = session.SubmitFifo(11, big2);
      assert(a11.status == crucible::AdmitStatus::Queued);
      assert(session.AdmissionController()->QueueSize() == 1);
      // Tiny request arriving behind queued head MUST NOT jump ahead!
      OpenRequest tiny = big;
      tiny.ids.assign(64, 99);
      auto a12 = session.SubmitFifo(12, tiny);
      assert(a12.status == crucible::AdmitStatus::Queued);
      assert(session.AdmissionController()->QueueSize() == 2);
      // Synchronous Open also refuses cleanly with kv_pool_busy while FIFO head waits.
      bool busy_refused = false;
      try {
        session.Open(13, tiny);
      } catch (const Failure& e) {
        busy_refused = (e.Status() == CRUCIBLE_E_REFUSED &&
                        std::string_view(e.what()).starts_with("kv_pool_busy:"));
      }
      assert(busy_refused);
      // Complete seq 10 -> admits seq 11 and seq 12 in strict FIFO order (5 + 1 <= 8).
      auto woken = session.AdmissionController()->CompleteSequence(10, crucible::PoolClock{10.0, 1, 45.0});
      assert(woken.size() == 2 && woken[0] == 11 && woken[1] == 12);
      assert(session.AdmissionController()->QueueSize() == 0);
      session.AdmissionController()->CompleteSequence(11, crucible::PoolClock{11.0, 1, 45.0});
      session.AdmissionController()->CompleteSequence(12, crucible::PoolClock{12.0, 1, 45.0});
      session.AdmissionController()->CheckInvariants();
    }
    std::filesystem::remove_all(spill_dir);
    std::puts("NemoChonk unified paged KV, SSD spill, thermal drop, and FIFO admission test passed");
  }

  // Adversarial review regression suite: C1, C2, C3, C4, H2, H3.
  {
    struct AuditPagedMock final : Packed {
      uint32_t pool_pages = 0;
      std::string identity = "stock-exact0";
      const crucible::KvPagePool* audit_pool = nullptr;
      std::array<std::vector<int32_t>, kMaxSlots> bound_pages;
      int active_slot = 0;
      int extract_kv_calls = 0, restore_kv_calls = 0;
      int prefill_calls = 0;
      bool saw_shared_prefill_write = false;
      void Select(int slot) override { active_slot = slot; Packed::Select(slot); }
      bool SupportsPagedKv() const override { return true; }
      bool AblateRequestMode() const override { return true; }
      std::string SpillIdentityKey(bool draft) const override {
        return identity + "|draft=" + (draft ? "1" : "0");
      }
      uint32_t ConfigureKvPool(uint32_t requested_pages, int n, bool live) override {
        pool_pages = requested_pages;
        Configure(n, live);
        return pool_pages;
      }
      void BindSlotPages(int slot, std::span<const int32_t> pages) override {
        bound_pages[slot].assign(pages.begin(), pages.end());
      }
      void Prefill(std::span<const int> ids, int pos, int logits, bool mtp) override {
        ++prefill_calls;
        if (audit_pool && !ids.empty()) {
          const int first_pg = pos / int(crucible::kKvPageTokens);
          const int last_pg = (pos + int(ids.size()) - 1) / int(crucible::kKvPageTokens);
          for (int p = first_pg; p <= last_pg; ++p) {
            const int32_t pid = bound_pages[active_slot].at(size_t(p));
            if (audit_pool->GetPageActiveRef(pid) != 1) saw_shared_prefill_write = true;
          }
        }
        Packed::Prefill(ids, pos, logits, mtp);
      }
      void CopyOverflowToPage(int, int32_t, int, bool) override {}
      void ExtractGdpCheckpoint(int slot, uint8_t* dst) override {
        std::memset(dst, 0, crucible::kNemoGdpCheckpointBytes);
        std::memcpy(dst, &banks[slot].state, sizeof(uint32_t));
        std::memcpy(dst + 4, &banks[slot].end, sizeof(int));
      }
      void RestoreGdpCheckpoint(int slot, const uint8_t* src) override {
        std::memcpy(&banks[slot].state, src, sizeof(uint32_t));
        std::memcpy(&banks[slot].end, src + 4, sizeof(int));
      }
      void ExtractKvPage(int32_t pid, uint8_t* dst) override {
        ++extract_kv_calls;
        std::memset(dst, uint8_t((pid + 33) & 0xff), crucible::kNemoPagePayloadBytes);
      }
      void RestoreKvPage(int32_t, const uint8_t*) override { ++restore_kv_calls; }
      void TransferPartialTail(int, int, int rem, uint8_t* host, bool restore, bool) override {
        if (!restore) std::memset(host, uint8_t(rem), 16);
      }
    };

    // C1: Same-size decode deduplication (NeedsRebase()==false) MUST rebind DevPageIds to P_canon!
    {
      AuditPagedMock model;
      NemoPagedOptions opts;
      opts.kv_pool_pages = 8;
      NemoSession session(model, 512, true, 128, true, 2, {}, opts);
      model.audit_pool = session.PagePool();

      OpenRequest r63;
      r63.ids.resize(63);
      for (int i = 0; i < 63; ++i) r63.ids[i] = 200 + i;
      r63.max_tokens = 3;
      r63.default_stop = false;
      // Seq 1 prefills 63 tokens + decodes 1 token (completes 64-token page -> P_canon).
      session.Open(1, r63);
      const int s1_slot = model.active_slot;
      auto pf1 = session.PrefillBatch({1});
      session.Step({1});  // commits token 63 -> page 0 full -> canonical P_canon!
      const int32_t p_canon = model.bound_pages[s1_slot].at(0);
      session.Step({1});  // finishes seq 1 -> P_canon is ColdCached!
      assert(session.PagePool()->GetPageState(p_canon) == crucible::PageState::ColdCached);

      // Seq 2 prefills the SAME 63 tokens (gets private partial page P_priv), then Step({2})
      // commits token 63 -> deduplicates P_priv -> P_canon with allocated_pages==0, cow_copy==nullopt!
      session.Open(2, r63);
      const int s2_slot = model.active_slot;
      const int32_t p_priv = model.bound_pages[s2_slot].at(0);
      assert(p_priv != p_canon);
      session.PrefillBatch({2});
      session.Step({2});
      assert(model.bound_pages[s2_slot].at(0) == p_canon);
      assert(session.PagePool()->GetPageState(p_priv) == crucible::PageState::Free);
      session.Close(2);
      session.PagePool()->CheckInvariants();
    }

    // C2: Up-front prompt reservation prevents Prefill poisoning, and active decode overflow never
    // poisons the session or silently preempts a peer live GPU slot!
    {
      AuditPagedMock model;
      NemoPagedOptions opts;
      opts.kv_pool_pages = 10;
      NemoSession session(model, 1024, true, 0, false, 2, {}, opts);
      OpenRequest r6;
      r6.ids.assign(384, 55);  // 6 pages
      r6.max_tokens = 2;
      r6.default_stop = false;
      r6.cache_control = "bypass";
      OpenRequest r6b = r6;
      r6b.ids.assign(384, 56);
      session.Open(1, r6);
      bool busy = false;
      try {
        session.Open(2, r6b);
      } catch (const Failure& e) {
        busy = (e.Status() == CRUCIBLE_E_REFUSED && std::string_view(e.what()).starts_with("kv_pool_busy:"));
      }
      assert(busy && !session.Poisoned());
      session.PrefillBatch({1});
      session.Step({1});  // completes cleanly without poisoning!
      assert(!session.Poisoned());
      session.PagePool()->CheckInvariants();
    }
    {
      AuditPagedMock model;
      NemoPagedOptions opts;
      opts.kv_pool_pages = 8;
      NemoSession session(model, 1024, true, 0, false, 2, {}, opts);
      OpenRequest r4a;
      r4a.ids.assign(256, 71);  // 4 pages
      r4a.max_tokens = 3;
      r4a.default_stop = false;
      r4a.cache_control = "bypass";
      OpenRequest r4b = r4a;
      r4b.ids.assign(256, 72);
      session.Open(1, r4a);
      session.Open(2, r4b);
      const auto peer_pages_before = model.bound_pages[1];
      assert(peer_pages_before.size() == 4);
      session.PrefillBatch({1, 2});
      // Both slots hold 4 pages each (8/8 full). Stepping older seq 1 needs a 5th page -> Phase 2C LIFO
      // pauses newest peer seq 2 cleanly (kEventPaused) so older seq 1 gets its 5th page and completes!
      auto ev = session.Step({1});
      bool got_seq2_paused = false, got_seq1_token = false;
      for (const auto& e : ev) {
        assert(e.kind != CRUCIBLE_EVENT_ERROR);
        if (e.kind == kEventPaused && e.request_id == 2) got_seq2_paused = true;
        if (e.kind == CRUCIBLE_EVENT_TOKEN && e.request_id == 1) got_seq1_token = true;
      }
      assert(got_seq2_paused && got_seq1_token && !session.Poisoned());
      // Older seq 1 finishes cleanly using freed pages!
      auto ev2 = session.Step({1});
      assert(!ev2.empty() && ev2.back().kind == CRUCIBLE_EVENT_DONE && ev2.back().request_id == 1);
      assert(!session.Poisoned());
      session.PagePool()->CheckInvariants();
    }

    // R2-H1 companion C++ regressions:
    // 1. Non-terminal decode overflow with resume=true must clear cache.live/cache.ids so FinishTail
    //    never replays unallocated tokens during Release!
    // 2. Terminal decode step (reaching max_tokens) when pool is full must still emit DONE cleanly
    //    (not ERROR) and clear cache.live so FinishTail never touches unallocated pages!
    {
      struct TailTrackingMock final : Packed {
        uint32_t pool_pages = 0;
        int finish_tail_calls = 0;
        bool SupportsPagedKv() const override { return true; }
        bool NeedsRebase() const override { return true; }
        uint32_t ConfigureKvPool(uint32_t requested_pages, int n, bool live) override {
          pool_pages = requested_pages;
          Configure(n, live);
          return pool_pages;
        }
        void BindSlotPages(int, std::span<const int32_t>) override {}
        void CopyOverflowToPage(int, int32_t, int, bool) override {}
        void FinishTail(std::span<const int>, int, bool) override { ++finish_tail_calls; }
        void ExtractGdpCheckpoint(int, uint8_t* dst) override {
          std::memset(dst, 0, crucible::kNemoGdpCheckpointBytes);
        }
        bool ExtractPromptGdpCheckpoint(int, uint8_t* dst) override {
          std::memset(dst, 0, crucible::kNemoGdpCheckpointBytes);
          return true;
        }
        void RestoreGdpCheckpoint(int, const uint8_t*) override {}
        void ExtractKvPage(int32_t, uint8_t* dst) override {
          std::memset(dst, 0, crucible::kNemoPagePayloadBytes);
        }
        void RestoreKvPage(int32_t, const uint8_t*) override {}
        void TransferPartialTail(int, int, int, uint8_t*, bool, bool) override {}
      };
      TailTrackingMock model;
      NemoPagedOptions opts;
      opts.kv_pool_pages = 8;
      NemoSession session(model, 1024, true, 128, /*resume=*/true, 2, {}, opts);

      // Part A: Non-terminal overflow with 2 active slots (8/8 full) -> LIFO pauses newest seq 2 cleanly
      // without calling FinishTail on unallocated tokens or poisoning the session!
      OpenRequest r_nonterm;
      r_nonterm.ids.assign(256, 61);
      r_nonterm.max_tokens = 3;
      r_nonterm.default_stop = false;
      OpenRequest r_peer = r_nonterm;
      r_peer.ids.assign(256, 62);
      session.Open(1, r_nonterm);
      session.Open(2, r_peer);
      session.PrefillBatch({1, 2});
      auto ev_nt = session.Step({1});
      bool saw_paused = false, saw_err = false;
      for (const auto& e : ev_nt) {
        if (e.kind == kEventPaused && e.request_id == 2) saw_paused = true;
        if (e.kind == CRUCIBLE_EVENT_ERROR) saw_err = true;
      }
      assert(saw_paused && !saw_err && !session.Poisoned());
      assert(model.finish_tail_calls == 0);
      session.Close(1);
      model.finish_tail_calls = 0;

      // Part B: Terminal decode step (max_tokens = 2 -> Prefill emits tok 1, Step emits tok 2 = final!)
      // while 8/8 pages are active -> must emit DONE (not ERROR) and NOT run FinishTail on unallocated page 5!
      OpenRequest r_term;
      r_term.ids.assign(256, 63);
      r_term.max_tokens = 2;
      r_term.default_stop = false;
      OpenRequest r_peer2 = r_term;
      r_peer2.ids.assign(256, 64);
      session.Open(3, r_term);
      session.Open(4, r_peer2);
      session.PrefillBatch({3, 4});
      auto ev_t = session.Step({3});
      bool term_err = false, term_done = false;
      for (const auto& e : ev_t) {
        if (e.kind == CRUCIBLE_EVENT_ERROR) term_err = true;
        if (e.kind == CRUCIBLE_EVENT_DONE) term_done = true;
      }
      assert(term_done && !term_err && !session.Poisoned());
      assert(model.finish_tail_calls == 0);
      session.Close(4);
      session.PagePool()->CheckInvariants();
    }

    // C3: Prefill writes ONLY to private pages (active_ref==1) and never indexes refresh or !want_mtp blocks!
    {
      AuditPagedMock model;
      NemoPagedOptions opts;
      opts.kv_pool_pages = 16;
      NemoSession session(model, 512, true, 0, false, 2, {}, opts);  // draft=true, cache_mib=0, resume=false
      model.audit_pool = session.PagePool();

      // spec=0 with cache_mib=0, resume=false => want_mtp==false => must NOT index blocks into prefix tree!
      OpenRequest no_mtp;
      no_mtp.ids.assign(128, 88);
      no_mtp.max_tokens = 1;
      no_mtp.default_stop = false;
      no_mtp.spec = 0;
      session.Open(1, no_mtp);
      session.PrefillBatch({1});
      assert(!model.saw_shared_prefill_write);
      assert(session.PagePool()->Counts().cold_cached_pages == 0);

      // Two concurrent identical spec=1 prompts + one "refresh" prompt: Prefill must NEVER write to shared pages!
      OpenRequest r_auto = no_mtp;
      r_auto.spec = 1;
      session.Open(2, r_auto);
      session.Open(3, r_auto);
      session.PrefillBatch({2, 3});
      assert(!model.saw_shared_prefill_write);
      assert(session.PagePool()->Counts().cold_cached_pages == 2);

      OpenRequest r_ref = r_auto;
      r_ref.cache_control = "refresh";
      session.Open(4, r_ref);
      session.PrefillBatch({4});
      assert(!model.saw_shared_prefill_write);
      session.PagePool()->CheckInvariants();
    }

    // C4 + H2: Cross-run runtime identity spill isolation + GDP spill budget charging + persisted daily ledger!
    {
      const std::string dir = "/tmp/crucible-nemo-c4-h2-" + std::to_string(::getpid());
      std::filesystem::remove_all(dir);
      OpenRequest r128;
      r128.ids.resize(128);
      for (int i = 0; i < 128; ++i) r128.ids[i] = 300 + i;
      r128.max_tokens = 2;
      r128.default_stop = false;

      // Run 1: identity = stock-exact0, spill 2 pages + 1 GDP checkpoint (31.67 MB) asynchronously.
      uint64_t written_run1 = 0;
      {
        AuditPagedMock m1;
        m1.identity = "stock-exact0";
        NemoPagedOptions opts;
        opts.kv_pool_pages = 8;
        opts.state_dir = dir;
        opts.state_disk_gib = 1;
        opts.state_disk_write_gib_per_day = 1;
        NemoSession s1(m1, 512, true, 128, true, 2, {}, opts);
        s1.SetNvmeTempOverrideForTest(45.0);
        s1.Open(1, r128);
        s1.PrefillBatch({1});
        s1.Step({1});
        assert(s1.SpillColdPages(2) == 2);
        s1.FlushSpills();
        written_run1 = s1.PagePool()->GetSpillBudget().DayWrittenBytes();
        assert(written_run1 >= 2 * crucible::kNemoPagePayloadBytes + crucible::kNemoGdpCheckpointBytes);
        assert(s1.PagePool()->GetSpillBudget().PendingPages() == 0);
        assert(s1.PagePool()->GetSpillBudget().PendingBytes() == 0);
      }

      // Run 2: DIFFERENT runtime identity (exact1 / proc:ablate / draft=0) MUST NOT reload Run 1's pages,
      // AND MUST inherit Run 1's persisted daily NVMe write ledger!
      for (const char* other_id : {"stock-exact1", "proc:ablate_sha1", "proc:ablate_sha2"}) {
        AuditPagedMock m2;
        m2.identity = other_id;
        NemoPagedOptions opts;
        opts.kv_pool_pages = 8;
        opts.state_dir = dir;
        opts.state_disk_gib = 1;
        opts.state_disk_write_gib_per_day = 1;
        NemoSession s2(m2, 512, true, 128, true, 2, {}, opts);
        assert(s2.PagePool()->GetSpillBudget().DayWrittenBytes() == written_run1);
        auto ev = s2.Open(1, r128);
        assert(ev.front().cached_tokens == 0);
        assert(m2.restore_kv_calls == 0);
        s2.Close(1);
      }

      // Run 3: SAME runtime identity (stock-exact0) reloads both pages + GDP checkpoint cleanly!
      {
        AuditPagedMock m3;
        m3.identity = "stock-exact0";
        NemoPagedOptions opts;
        opts.kv_pool_pages = 8;
        opts.state_dir = dir;
        opts.state_disk_gib = 1;
        opts.state_disk_write_gib_per_day = 1;
        NemoSession s3(m3, 512, true, 128, true, 2, {}, opts);
        auto ev = s3.Open(1, r128);
        assert(ev.front().cached_tokens == 128);
        assert(m3.restore_kv_calls == 2);
        s3.Close(1);
      }
      std::filesystem::remove_all(dir);
    }

    // H3: NvmeThermalReader multi-device max, separate error_code, and fail-closed on unreadable Sensor 2.
    {
      namespace fs = std::filesystem;
      const fs::path hw = "/tmp/crucible-hwmon-test-" + std::to_string(::getpid());
      fs::remove_all(hw);
      assert(crucible::nemochonk::NvmeThermalReader::ProbeSysfs(hw) == 40.0);

      fs::create_directories(hw / "hwmon0");
      fs::create_directories(hw / "hwmon1");
      fs::create_directories(hw / "hwmon2");
      auto write_str = [](const fs::path& p, const std::string& s) {
        std::ofstream f(p);
        f << s;
      };
      write_str(hw / "hwmon0/name", "nvme\n");
      write_str(hw / "hwmon0/temp1_label", "Composite\n");
      write_str(hw / "hwmon0/temp1_input", "35000\n");
      write_str(hw / "hwmon0/temp2_label", "Sensor 2\n");
      write_str(hw / "hwmon0/temp2_input", "45500\n");

      write_str(hw / "hwmon1/name", "nvme\n");
      write_str(hw / "hwmon1/temp3_label", "Sensor 2\n");
      write_str(hw / "hwmon1/temp3_input", "68250\n");

      write_str(hw / "hwmon2/name", "k10temp\n");
      write_str(hw / "hwmon2/temp1_input", "99000\n");

      const double t_multi = crucible::nemochonk::NvmeThermalReader::ProbeSysfs(hw);
      assert(std::abs(t_multi - 68.25) < 1e-6);

      // Corrupt/missing Sensor 2 input on hwmon1 -> fail closed (+inf)!
      fs::remove(hw / "hwmon1/temp3_input");
      assert(!std::isfinite(crucible::nemochonk::NvmeThermalReader::ProbeSysfs(hw)));
      fs::remove_all(hw);
    }

    std::puts("NemoChonk Phase 2B adversarial regression suite (C1, C2, C3, C4, H2, H3) passed");
  }

  // Phase 2C: Dynamic segment expand/shrink + relocation, LIFO multi-session pause,
  // single-session hard length ceiling, and KvPoolStatusJson telemetry (including pages_shared).
  {
    struct DynamicMock final : Packed {
      int alloc_calls = 0;
      int free_calls = 0;
      int copy_calls = 0;
      int sync_calls = 0;
      int sync_before_free = 0;
      std::optional<uint32_t> fail_alloc_seg;
      std::function<void(uint32_t)> on_alloc;
      std::function<void(uint32_t)> on_free;
      bool SupportsPagedKv() const override { return true; }
      uint32_t ConfigureKvPool(uint32_t req, int n, bool live) override {
        Configure(n, live);
        return req;
      }
      uint32_t ConfigureDynamicKvPool(uint32_t pps, uint32_t init, uint32_t, int n, bool live) override {
        Configure(n, live);
        return pps * init;
      }
      void AllocateKvSegment(uint32_t seg) override {
        ++alloc_calls;
        if (on_alloc) on_alloc(seg);
      }
      bool TryAllocateKvSegment(uint32_t seg) override {
        if (fail_alloc_seg.has_value() && *fail_alloc_seg == seg) return false;
        AllocateKvSegment(seg);
        return true;
      }
      void FreeKvSegment(uint32_t seg) override {
        sync_before_free = sync_calls;
        ++free_calls;
        if (on_free) on_free(seg);
      }
      void CopyPageRows(int32_t, int, int32_t, int, int, bool) override { ++copy_calls; }
      void Synchronize() override { ++sync_calls; }
      void ExtractKvPage(int32_t, uint8_t* dst) override {
        std::memset(dst, 0x5A, crucible::kNemoPagePayloadBytes);
      }
    };

    // 1. Lean startup -> auto-expand on demand -> host pressure shrink with active-page relocation + KvPoolStatusJson!
    {
      DynamicMock m;
      NemoPagedOptions opts;
      opts.kv_pages_per_segment = 4;
      opts.kv_min_segments = 1;
      opts.kv_max_segments = 4;
      opts.reserve_bytes = 8ULL << 30;
      NemoSession session(m, 1024, true, 64, true, 4, {}, opts);
      session.SetHostPressureOverrideForTest(crucible::nemochonk::HostPressureSample{64ULL << 30, 0.12, true, {}, false, {}});
      assert(session.PagePool()->AllocatedSegments() == 1);
      assert(session.PagePool()->TotalPages() == 4);

      // Open seq 1 (3 pages = 192 tokens) + seq 2 (3 pages = 192 tokens) -> triggers smooth segment expansion!
      OpenRequest r1;
      r1.ids.resize(192);
      for (int i = 0; i < 192; ++i) r1.ids[i] = 100 + i;
      r1.max_tokens = 10;
      r1.default_stop = false;
      OpenRequest r2 = r1;
      for (int i = 0; i < 192; ++i) r2.ids[i] = 5000 + i;

      session.Open(1, r1);
      session.Open(2, r2);
      assert(session.PagePool()->AllocatedSegments() >= 2);
      assert(m.alloc_calls >= 1);

      // Check KvPoolStatusJson schema fields including segments.items[].pages_shared!
      const std::string json = session.KvPoolStatusJson();
      assert(json.find("\"object\":\"crucible.kv_pool\"") != std::string::npos);
      assert(json.find("\"schema_version\":1") != std::string::npos);
      assert(json.find("\"supported\":true") != std::string::npos);
      assert(json.find("\"pages_shared\":") != std::string::npos);
      assert(json.find("\"segment_expands\":") != std::string::npos);
      assert(json.find("\"psi_some_avg10\":0.12") != std::string::npos);

      // Close seq 1 (frees pages in segment 0 while seq 2 holds pages in segment 1), then trigger host pressure!
      session.Close(1);
      const int copies_before = m.copy_calls;
      const int syncs_before = m.sync_calls;
      const uint32_t segs_before = session.PagePool()->AllocatedSegments();
      session.SetHostPressureOverrideForTest(crucible::nemochonk::HostPressureSample{4ULL << 30, 15.5, true, {}, false, {}});
      session.TickMaintenance();
      assert(session.PagePool()->AllocatedSegments() < segs_before);
      assert(m.free_calls >= 1);
      assert(m.copy_calls > copies_before);
      assert(m.sync_calls > syncs_before);
      session.PagePool()->CheckInvariants();
      session.Close(2);

      // Three active pages exceed the two-page idle threshold. Start the idle interval on release.
      session.SetHostPressureOverrideForTest(HostPressureSample{64ULL << 30, 0.0, true, {}, false, {}});
      session.Open(3, r1);
      session.Open(4, r2);
      session.Close(3);
      session.AdvanceTimeForTest(std::chrono::seconds(46));
      session.TickMaintenance();
      session.Close(4);
      assert(session.PagePool()->AllocatedSegments() == 2);
      session.AdvanceTimeForTest(std::chrono::seconds(46));
      session.TickMaintenance();
      assert(session.PagePool()->AllocatedSegments() == 1);
    }

    // 2. Multi-session hard ceiling -> newest active session pauses LIFO (kEventPaused), older session progresses!
    {
      DynamicMock m;
      NemoPagedOptions opts;
      opts.kv_pages_per_segment = 2;
      opts.kv_min_segments = 1;
      opts.kv_max_segments = 1;  // Hard ceiling at 2 pages (128 tokens)!
      NemoSession session(m, 512, true, 0, false, 2, {}, opts);

      OpenRequest r1;
      r1.ids.assign(63, 42);  // 63 tokens -> 1 page; after prefill token + 1 decode step -> crosses to page 2!
      r1.max_tokens = 10;
      r1.default_stop = false;
      OpenRequest r2;
      r2.ids.assign(63, 77);  // 63 tokens -> 1 page (fills 2/2 pages!).
      r2.max_tokens = 10;
      r2.default_stop = false;

      session.Open(1, r1);
      session.Open(2, r2);
      session.PrefillBatch({1, 2});
      // Step both: token 64 fills page 1 (still 1 page each); next step crosses 64 -> 65 tokens (needs 2nd page!).
      auto ev1 = session.Step({1, 2});
      assert(!ev1.empty());
      auto ev2 = session.Step({1, 2});
      bool saw_req2_paused = false;
      bool saw_req1_token = false;
      for (const auto& e : ev2) {
        if (e.request_id == 2 && e.kind == kEventPaused) saw_req2_paused = true;
        if (e.request_id == 1 && e.kind == CRUCIBLE_EVENT_TOKEN) saw_req1_token = true;
      }
      assert(saw_req2_paused && "newest session 2 must pause LIFO on multi-session ceiling");
      assert(saw_req1_token && "oldest session 1 must continue making forward progress");
      // Older session 1 can continue stepping!
      auto ev3 = session.Step({1});
      assert(!ev3.empty() && ev3.front().kind == CRUCIBLE_EVENT_TOKEN);
      session.Close(1);
      session.PagePool()->CheckInvariants();
    }

    // 3. Single-session hard ceiling -> ends cleanly with finish_reason="length" (pool_limit=true, NOT error!).
    {
      DynamicMock m;
      NemoPagedOptions opts;
      opts.kv_pages_per_segment = 1;
      opts.kv_min_segments = 1;
      opts.kv_max_segments = 1;  // Hard ceiling at 1 page (64 tokens)!
      NemoSession session(m, 512, true, 0, false, 2, {}, opts);

      OpenRequest r;
      r.ids.assign(63, 99);  // 63 tokens; prefill emits token 64 (committed on step 1 -> 64 tokens); step 2 needs page 2!
      r.max_tokens = 20;
      r.default_stop = false;
      session.Open(1, r);
      session.PrefillBatch({1});
      bool saw_done_length = false;
      for (int step = 0; step < 5 && !saw_done_length; ++step) {
        auto ev = session.Step({1});
        for (const auto& e : ev) {
          assert(e.kind != CRUCIBLE_EVENT_ERROR && "single-session ceiling must NOT emit ERROR");
          if (e.kind == CRUCIBLE_EVENT_DONE) {
            assert(!e.stopped && e.pool_limit);
            saw_done_length = true;
          }
        }
      }
      assert(saw_done_length && "single-session hard ceiling must emit DONE with pool_limit=true");
      session.PagePool()->CheckInvariants();
    }

    // 4. C1 regression: interleaved Prefill where VerifyStep(decoders) LIFO-pauses the prefilling slot!
    {
      DynamicMock m;
      NemoPagedOptions opts;
      opts.kv_pages_per_segment = 2;
      opts.kv_min_segments = 1;
      opts.kv_max_segments = 1;  // Hard ceiling at 2 pages (128 tokens)!
      NemoSession session(m, 512, true, 0, false, 2, {}, opts);

      OpenRequest r1;
      r1.ids.assign(63, 41);  // 63 tokens -> 1 page; after prefill + 1 step, sits at 64 tokens.
      r1.max_tokens = 10;
      r1.default_stop = false;
      OpenRequest r2;
      r2.ids.assign(63, 83);  // 63 tokens -> 1 page (fills 2/2 pages), NOT yet prefilled!
      r2.max_tokens = 10;
      r2.default_stop = false;

      session.Open(1, r1);
      session.PrefillBatch({1});
      auto s1 = session.Step({1});  // seq 1 now at 64 tokens (page 0 full; next decode needs page 1!).
      assert(!s1.empty());
      session.Open(2, r2);  // seq 2 holds page 1 (pool 2/2 full!).

      bool saw_seq2_paused_in_part = false;
      auto part_cb = [&](const Events& part_ev) {
        for (const auto& e : part_ev) {
          if (e.request_id == 2 && e.kind == kEventPaused) saw_seq2_paused_in_part = true;
        }
      };
      // Interleaved Prefill of seq 2 runs VerifyStep({1}), which crosses 64 -> 65 tokens and LIFO-pauses seq 2!
      auto prefill_ev = session.Prefill(2, {1}, 4, part_cb);
      assert(saw_seq2_paused_in_part && "C1: interleaved VerifyStep must pause newest prefilling seq 2");
      assert(prefill_ev.empty() && "C1: Prefill must return empty without running PrefillOne on paused slot");
      // Older seq 1 stays healthy and keeps stepping!
      auto cont = session.Step({1});
      assert(!cont.empty() && cont.front().kind == CRUCIBLE_EVENT_TOKEN);
      session.Close(1);
      session.PagePool()->CheckInvariants();
    }

    // 5. C2 regression: HostPressureReader invalidates on every expand/shrink so expand stops at reserve
    //    and host-pressure shrink stops after freeing just enough segments to recover headroom!
    {
      DynamicMock m;
      const uint64_t seg_bytes = 4ULL * crucible::kNemoPagePayloadBytes;
      uint64_t fake_avail = (8ULL << 30) + seg_bytes;  // Room for ONLY 1 expand above 8 GiB reserve!
      m.on_alloc = [&](uint32_t) { fake_avail = fake_avail >= seg_bytes ? fake_avail - seg_bytes : 0; };
      m.on_free = [&](uint32_t) { fake_avail += seg_bytes; };

      NemoPagedOptions opts;
      opts.kv_pages_per_segment = 4;
      opts.kv_min_segments = 1;
      opts.kv_max_segments = 6;
      opts.reserve_bytes = 8ULL << 30;
      NemoSession session(m, 2048, true, 64, true, 4, {}, opts);
      session.SetHostPressureProbeForTest([&]() {
        return crucible::nemochonk::HostPressureSample{fake_avail, 0.0, true, {}, false, {}};
      });

      // Request needing 10 pages -> must expand ONLY 1 segment (1 -> 2), NOT blow past 8 GiB reserve!
      OpenRequest r_big;
      r_big.ids.assign(640, 12);  // 10 pages
      r_big.max_tokens = 4;
      r_big.default_stop = false;
      bool busy = false;
      try {
        session.Open(1, r_big);
      } catch (const Failure&) {
        busy = true;
      }
      assert(busy && "C2: expansion must stop at reserve_bytes instead of blowing past via stale cache");
      assert(session.PagePool()->AllocatedSegments() == 2);

      // Now grant headroom to expand to 4 segments (advance past the 5s ceiling backoff), then dip
      // fake_avail by 1 segment below reserve: contraction must stop after freeing ONLY 1 segment!
      fake_avail = (8ULL << 30) + 4 * seg_bytes;
      session.AdvanceTimeForTest(std::chrono::seconds(6));
      OpenRequest r_fit;
      r_fit.ids.assign(512, 19);  // 8 pages -> expands 2 -> 3 -> 4 (due to low-water)!
      r_fit.max_tokens = 4;
      r_fit.default_stop = false;
      session.Open(2, r_fit);
      session.Close(2);
      const uint32_t segs_before_dip = session.PagePool()->AllocatedSegments();
      assert(segs_before_dip >= 3);
      fake_avail = (8ULL << 30) - seg_bytes / 2;  // 0.5 segment below reserve -> freeing 1 segment recovers!
      session.TickMaintenance();
      assert(session.PagePool()->AllocatedSegments() == segs_before_dip - 1 &&
             "C2: host-pressure contraction must stop as soon as fresh meminfo recovers above reserve");
      session.PagePool()->CheckInvariants();
    }

    // 6. C3 regression: non-fatal TryAllocateKvSegment OOM leaves KvPagePool untouched and sets ceiling!
    {
      DynamicMock m;
      m.fail_alloc_seg = 1;  // Inject GPU hipMalloc OOM on segment 1!
      NemoPagedOptions opts;
      opts.kv_pages_per_segment = 4;
      opts.kv_min_segments = 1;
      opts.kv_max_segments = 4;
      opts.reserve_bytes = 1ULL << 30;
      NemoSession session(m, 1024, true, 64, true, 2, {}, opts);
      session.SetHostPressureOverrideForTest(crucible::nemochonk::HostPressureSample{64ULL << 30, 0.0, true, {}, false, {}});

      OpenRequest r;
      r.ids.assign(256, 33);  // 4 pages (fills seg 0, triggers low-water expand attempt for seg 1 -> OOM!)
      r.max_tokens = 4;
      r.default_stop = false;
      session.Open(1, r);
      assert(session.PagePool()->AllocatedSegments() == 1 && "C3: failed TryAllocateKvSegment must NOT mutate KvPagePool");
      assert(session.KvPoolStatusJson().find("\"pressure_state\":\"ceiling\"") != std::string::npos);
      session.Close(1);
      session.PagePool()->CheckInvariants();
    }

    // 7. H1 + H3 + M3 regressions:
    //    - M3: ShrinkTailSegmentNow(true) without --state-dir drops cold pages directly to Free (0 Spilling) and syncs before FreeKvSegment!
    //    - H1: With --state-dir, drained retiring segment finalizes automatically inside DrainSpillCompletions / EnsurePagesOrExpand!
    {
      // M3 + H3 (no spill store):
      DynamicMock m;
      NemoPagedOptions opts;
      opts.kv_pages_per_segment = 4;
      opts.kv_min_segments = 1;
      opts.kv_max_segments = 4;
      opts.reserve_bytes = 1ULL << 30;
      NemoSession session(m, 1024, true, 64, true, 2, {}, opts);
      session.SetHostPressureOverrideForTest(crucible::nemochonk::HostPressureSample{64ULL << 30, 0.0, true, {}, false, {}});
      OpenRequest r;
      r.ids.assign(320, 55);  // 5 pages -> expands to 2 segments
      r.max_tokens = 2;
      r.default_stop = false;
      session.Open(1, r);
      session.PrefillBatch({1});
      session.Close(1);  // Cold pages in seg 0 and seg 1
      assert(session.PagePool()->AllocatedSegments() >= 2);
      const int syncs_before = m.sync_calls;
      assert(session.ShrinkTailSegmentNow(/*allow_spill_cold=*/true));
      assert(session.PagePool()->Counts().spilling_pages == 0 && "M3: must not spill without spill_store_");
      assert(m.sync_before_free > syncs_before && "H3: Synchronize must run before FreeKvSegment even with 0 relocations");
      session.PagePool()->CheckInvariants();
      // #297: a release takes the pool to its floor at normal headroom.
      r.ids.assign(640, 56);
      session.Open(2, r);
      session.PrefillBatch({2});
      session.Close(2);
      const uint32_t segs = session.PagePool()->AllocatedSegments();
      assert(segs >= 3);
      const std::string rel = session.KvPoolReleaseJson(0);
      assert(session.PagePool()->AllocatedSegments() == 1);
      assert(rel.find("\"released_segments\":" + std::to_string(segs - 1)) != std::string::npos);
      session.PagePool()->CheckInvariants();
    }
    {
      // #297: the release drops the off-grid checkpoints of the pages that it evicts.
      DynamicMock m;
      NemoPagedOptions opts;
      opts.kv_pages_per_segment = 4;
      opts.kv_min_segments = 1;
      opts.kv_max_segments = 4;
      opts.reserve_bytes = 1ULL << 30;
      NemoSession session(m, 1024, true, 4096, true, 2, {}, opts);
      session.SetHostPressureOverrideForTest(crucible::nemochonk::HostPressureSample{64ULL << 30, 0.0, true, {}, false, {}});
      OpenRequest r;
      r.ids.assign(650, 57);
      r.max_tokens = 2;
      r.default_stop = false;
      PrefillAndClose(session, 1, r);
      assert(session.OffGridCheckpointCountForTest() > 0);
      session.KvPoolReleaseJson(0);
      assert(session.OffGridCheckpointCountForTest() == 0);
      // A device failure during a release leaves the session state uncertain.
      PrefillAndClose(session, 2, r);
      assert(session.PagePool()->AllocatedSegments() > 1);
      m.on_free = [](uint32_t) { throw std::runtime_error("injected free failure"); };
      bool threw = false;
      try {
        session.KvPoolReleaseJson(0);
      } catch (const std::runtime_error&) {
        threw = true;
      }
      assert(threw && session.Poisoned());
      m.on_free = {};
    }
    {
      // H1 (with --state-dir): drained retiring segment finalizes in DrainSpillCompletions / EnsurePagesOrExpand!
      const std::string spill_dir = "/tmp/crucible-test-h1-retire-" + std::to_string(::getpid());
      std::filesystem::remove_all(spill_dir);
      DynamicMock m;
      NemoPagedOptions opts;
      opts.kv_pages_per_segment = 4;
      opts.kv_min_segments = 1;
      opts.kv_max_segments = 4;
      opts.reserve_bytes = 1ULL << 30;
      opts.state_dir = spill_dir;
      opts.state_disk_gib = 1;
      opts.state_disk_write_gib_per_day = 10;
      {
        NemoSession session(m, 1024, true, 64, true, 2, {}, opts);
        session.SetHostPressureOverrideForTest(crucible::nemochonk::HostPressureSample{64ULL << 30, 0.0, true, {}, false, {}});
        session.SetNvmeTempOverrideForTest(45.0);
        OpenRequest r;
        r.ids.assign(320, 66);  // 5 pages -> expands to 2+ segments
        r.max_tokens = 2;
        r.default_stop = false;
        session.Open(1, r);
        session.PrefillBatch({1});
        session.Close(1);  // Cold page(s) in tail segment
        const uint32_t segs_peak = session.PagePool()->AllocatedSegments();
        assert(segs_peak >= 2);
        // Start retiring tail segment with cold spill -> enters Retiring while spill is in flight.
        session.ShrinkTailSegmentNow(/*allow_spill_cold=*/true);
        session.FlushSpills();  // Flushes disk writes and calls DrainSpillCompletions() -> must finalize retiring seg!
        assert(!session.PagePool()->HasRetiringSegment() && "H1: drained retiring segment must finalize in DrainSpillCompletions");
        assert(session.PagePool()->AllocatedSegments() == segs_peak - 1);
        assert(session.PagePool()->CanExpandSegment());
        session.PagePool()->CheckInvariants();
        // #297: a tail segment that already waits for disk writes counts as the one released segment.
        r.ids.assign(640, 67);
        session.SpillStore()->SetWorkerPausedForTest(true);
        PrefillAndClose(session, 2, r);
        const uint32_t segs = session.PagePool()->AllocatedSegments();
        assert(segs >= 3);
        session.ShrinkTailSegmentNow(/*allow_spill_cold=*/true);
        assert(session.PagePool()->HasRetiringSegment());
        session.SpillStore()->SetWorkerPausedForTest(false);
        session.SpillStore()->Flush();  // The writes are complete, but the session did not collect them.
        session.KvPoolReleaseJson(segs - 1);
        assert(session.PagePool()->AllocatedSegments() == segs - 1);
        session.PagePool()->CheckInvariants();
      }
      std::filesystem::remove_all(spill_dir);
    }
    std::puts("NemoChonk Phase 2C dynamic segments, LIFO pause, length ceiling, and telemetry passed");
  }
  CheckDecodeHotPathDoesNoHostProbes();
  CheckExpandBeforeEvictingColdPages();
  CheckOffGridCheckpointsSupersededAndPruned();
  CheckIdleContraction(45.0, true);
  CheckIdleContraction(45.0, false);
  CheckIdleContraction(0.0, false);
  CheckIdleContraction(0.0, true);
  CheckColdMaxIdle(600.0);
  CheckColdMaxIdle(0.0);
  CheckFailedMaintenancePoisons();
  CheckFourSessionsExpandWithoutEvicting();
  CheckThermalGateStaysClosedAfterDeviceLoss();
  CheckBranchCheckpointsSurviveSupersede();
  CheckIdleConversationKeepsItsCheckpoint();
  CheckOrphanPruneWaitsForPendingSpills();
  CheckGpuCountersRefreshInBackground();
  // RED tests for v0.51.0 stall hardening:
  // 1) Low-water expand backoff must suppress repeated probes even when cold_cached_pages == 0.
  {
    HotPathPagedMock model;
    NemoPagedOptions opts;
    opts.kv_pages_per_segment = 8;  // low_water = 2
    opts.kv_min_segments = 1;
    opts.kv_max_segments = 4;
    opts.reserve_bytes = 8ULL << 30;
    NemoSession session(model, 2048, true, 128, true, 4, {}, opts);
    int probes = 0;
    session.SetHostPressureProbeForTest([&]() {
      ++probes;
      return HostPressureSample{4ULL << 30, 0.0, true, {}, false, {}};  // Below reserve -> ceiling backoff
    });
    // Slot 1 uses 6 pages (384 tok) -> free=2, cold=0; 8 >= 6 + 2 -> 0 probes so far.
    OpenRequest r1;
    r1.ids.resize(384);
    for (int i = 0; i < 384; ++i) r1.ids[i] = 100 + i;
    r1.max_tokens = 2;
    r1.default_stop = false;
    session.Open(1, r1);
    session.PrefillBatch({1});
    assert(session.PagePool()->Counts().cold_cached_pages == 0);
    assert(probes == 0);
    // Slot 2 uses 1 page -> free=2 < 1 + 2 -> triggers 1 probe and enters 5s backoff; leaves free=1, cold=0.
    OpenRequest r2;
    r2.ids.resize(64);
    for (int i = 0; i < 64; ++i) r2.ids[i] = 9000 + i;
    r2.max_tokens = 2;
    r2.default_stop = false;
    session.Open(2, r2);
    session.PrefillBatch({2});
    assert(session.PagePool()->Counts().cold_cached_pages == 0);
    const int probes_after_r2 = probes;
    assert(probes_after_r2 == 1);
    // Slot 3 uses 1 page (free=1 >= 1, cold=0): still in 5s backoff -> must NOT re-probe!
    OpenRequest r3;
    r3.ids.resize(64);
    for (int i = 0; i < 64; ++i) r3.ids[i] = 12000 + i;
    r3.max_tokens = 2;
    r3.default_stop = false;
    r3.cache_control = "bypass";
    session.Open(3, r3);
    session.PrefillBatch({3});
    assert(probes == probes_after_r2 && "backoff must suppress low-water probes when cold_cached_pages == 0");
    // Release slot 3 (bypass -> free=1, cold=0), advance past 5s backoff -> next open probes again.
    session.Close(3);
    session.AdvanceTimeForTest(std::chrono::seconds(6));
    OpenRequest r4;
    r4.ids.resize(64);
    for (int i = 0; i < 64; ++i) r4.ids[i] = 15000 + i;
    r4.max_tokens = 2;
    r4.default_stop = false;
    r4.cache_control = "bypass";
    session.Open(4, r4);
    assert(probes > probes_after_r2 && "probe must resume after backoff expires");
    session.Close(4);
    session.Close(2);
    session.Close(1);
    std::puts("NemoChonk zero-cold expand backoff test passed");
  }
  // 2) Shared host checkpoint budget caps combined gdp_store_ + off_grid_ckpts_ to cache_mib.
  {
    HotPathPagedMock model;
    NemoPagedOptions opts;
    opts.kv_pool_pages = 128;
    const int budget_mib = 128;
    const size_t budget_bytes = size_t(budget_mib) << 20;
    NemoSession session(model, 4096, true, budget_mib, true, 2, {}, opts);
    for (int i = 0; i < 5; ++i) {
      // Exact 64-token multiple prompt -> grid GDP checkpoint (~30.19 MiB each).
      OpenRequest g;
      g.ids.resize(64);
      for (int t = 0; t < 64; ++t) g.ids[t] = 1000 * (i + 1) + t;
      g.max_tokens = 1;
      g.default_stop = false;
      RunTurn(session, uint64_t(10 + i), g);
      // Off-grid prompt (70 tokens) -> off-grid checkpoint (~30.2+ MiB each).
      OpenRequest o;
      o.ids.resize(70);
      for (int t = 0; t < 70; ++t) o.ids[t] = 20000 * (i + 1) + t;
      o.max_tokens = 1;
      o.default_stop = false;
      RunTurn(session, uint64_t(100 + i), o);
      assert(session.HostCheckpointBytesForTest() <= budget_bytes);
    }
    assert(session.GdpCheckpointCountForTest() >= 1);
    assert(session.OffGridCheckpointCountForTest() >= 1);
    // The grid checkpoints leave with their pages.
    session.SpillColdPages(1000);
    session.TickMaintenance();
    assert(session.GdpCheckpointCountForTest() == 0);
    std::puts("NemoChonk shared host checkpoint budget test passed");
  }
  // 3) Issue #270: multi-slot server keeps depth=5 when one decoder is active (even on non-zero slot),
  //    caps at depth=3 while two decoders share a batch, and restores depth=5 when solo again.
  {
    struct DepthSpy : Packed {
      std::vector<std::vector<std::pair<int, int>>> calls;
      void DecodeBatch(std::span<const DecodeRow> rows, const AcceptRows& accept) override {
        std::vector<std::pair<int, int>> seen;
        for (const auto& r : rows) seen.emplace_back(r.slot, r.depth);
        calls.push_back(std::move(seen));
        Packed::DecodeBatch(rows, accept);
      }
    };
    DepthSpy spy;
    NemoSession session(spy, 256, true, 0, false, 8);
    OpenRequest r;
    r.ids = {1, 2, 3, 4};
    r.max_tokens = 32;
    r.spec = 5;
    r.default_stop = false;
    session.Open(1, r);
    session.PrefillBatch({1});
    session.SpecStep(1);
    assert(spy.calls.size() == 1 && spy.calls.back().size() == 1 && spy.calls.back()[0].second == 5);
    // Open a second request (slot 1): while both decode together, depth caps at 3.
    OpenRequest r2 = r;
    r2.ids = {1, 5, 6, 7};
    session.Open(2, r2);
    session.PrefillBatch({2});
    session.VerifyStep({1, 2});
    assert(spy.calls.back().size() == 2 && spy.calls.back()[0].second == 3 && spy.calls.back()[1].second == 3);
    // Close slot 0; solo decode on non-zero slot 1 restores full depth=5.
    session.Close(1);
    session.SpecStep(2);
    assert(spy.calls.back().size() == 1 && spy.calls.back()[0].first == 1 && spy.calls.back()[0].second == 5);
    session.Close(2);
    std::puts("NemoChonk multi-slot single-active depth-5 test passed");
  }
  // 4) C2 regression: OpenFork copies donor DFlash2 KV state and fails closed on ResetDFlash when copy fails,
  //    never leaking a previous tenant's DFlash2 KV ring into the forked child slot.
  {
    struct ForkDFlashModel : ForkModel {
      bool allow_copy_dflash = true;
      std::array<int, kMaxSlots> dflash_tag{};
      int copy_calls = 0;
      int reset_calls = 0;
      bool HasDFlash() const override { return true; }
      int DFlashMaxSpec() const override { return 15; }
      void ResetDFlash(int slot) override {
        ++reset_calls;
        dflash_tag[size_t(slot)] = 0;
      }
      bool CopyDFlash(int dst, int src) override {
        ++copy_calls;
        if (!allow_copy_dflash) return false;
        dflash_tag[size_t(dst)] = dflash_tag[size_t(src)];
        return true;
      }
      void Target(std::span<const int> ids, int pos, int count) override {
        ForkModel::Target(ids, pos, count);
        if (dflash_tag[size_t(selected)] == 0) dflash_tag[size_t(selected)] = 100 + selected;
      }
    };
    ForkDFlashModel model;
    NemoSession session(model, 512, false, 16, true, 4);
    // Populate slot 1 with a foreign tenant's DFlash state, then close it so slot 1 is free and dirty.
    OpenRequest foreign;
    foreign.ids.resize(70, 9);
    foreign.max_tokens = 4;
    foreign.spec = 15;
    foreign.default_stop = false;
    foreign.tenant[0] ^= 0x5A;
    session.Open(10, foreign);
    session.PrefillBatch({10});
    const int foreign_slot = model.selected;
    model.dflash_tag[size_t(foreign_slot)] = 999;

    // Open donor on another slot and finish its prompt.
    OpenRequest donor;
    donor.ids.resize(70, 7);
    donor.max_tokens = 4;
    donor.spec = 15;
    donor.default_stop = false;
    session.Open(1, donor);
    session.PrefillBatch({1});
    const int donor_slot = model.selected;
    model.dflash_tag[size_t(donor_slot)] = 42;
    session.Close(10);  // Free foreign_slot (still tagged 999 in device ring).

    // Fork child 2 with CopyDFlash enabled: child receives donor tag 42 (not stale foreign tag 999).
    OpenRequest child = donor;
    child.seed = 2;
    const auto ev2 = session.OpenFork(2, child, 1);
    assert(ev2.size() == 1 && ev2[0].cached_tokens == 70);
    const int child2_slot = model.selected;
    assert(child2_slot != donor_slot);
    assert(model.copy_calls == 1);
    assert(model.dflash_tag[size_t(child2_slot)] == 42);

    // Fork child 3 with CopyDFlash failing: must fail closed via ResetDFlash (tag 0, zero leak!).
    model.allow_copy_dflash = false;
    OpenRequest child3 = donor;
    child3.seed = 3;
    const int resets_before = model.reset_calls;
    const auto ev3 = session.OpenFork(3, child3, 1);
    assert(ev3.size() == 1 && ev3[0].cached_tokens == 70);
    const int child3_slot = model.selected;
    assert(model.reset_calls == resets_before + 1);
    assert(model.dflash_tag[size_t(child3_slot)] == 0);
    session.Close(3);
    session.Close(2);
    session.Close(1);
    std::puts("NemoChonk OpenFork DFlash2 copy & fail-closed reset test passed");
  }
  // 5) Issue #347 + #349 Ask #3: mid-system cache_breakpoints + periodic prefill checkpoints +
  //    resident gdp_lru_ promotion under burst + CRUCIBLE_EXACT=1 invariance.
  {
    struct SpanSpyMock : HotPathPagedMock {
      std::vector<int> span_lengths;
      int PassRows() const override { return 4096; }
      bool SupportsLayerInterleave() const override { return true; }
      void Prefill(std::span<const int> ids, int pos, int logits, bool mtp) override {
        span_lengths.push_back(int(ids.size()));
        HotPathPagedMock::Prefill(ids, pos, logits, mtp);
      }
    };
    // Static system (260) + dynamic system suffix (90) + 40 tools (250) + user turn (100) = 700 tokens.
    SpanSpyMock model;
    NemoPagedOptions opts;
    opts.kv_pool_pages = 128;
    opts.prefill_checkpoint_interval = 128;
    NemoSession session(model, 4096, true, 512, true, 2, {}, opts);

    OpenRequest r1;
    r1.ids.resize(700);
    std::iota(r1.ids.begin(), r1.ids.end(), 100);
    r1.max_tokens = 1;
    r1.default_stop = false;
    r1.cache_breakpoints = {260};
    RunTurn(session, 1, r1);
    // Expected cuts at 128, 256, 384, 512, 640 -> spans {128, 128, 128, 128, 128, 60}.
    assert(model.span_lengths == (std::vector<int>{128, 128, 128, 128, 128, 60}));

    // Turn 2: dynamic system suffix changes at token 260 -> hits snapped mid-system breakpoint at 256.
    OpenRequest r2 = r1;
    r2.cache_breakpoints.clear();
    r2.ids[260] = 99999;
    int cached = 0;
    RunTurn(session, 2, r2, &cached);
    assert(cached == 256);

    // Turn 3: shares 384 tokens -> hits periodic checkpoint at 384.
    OpenRequest r3 = r1;
    r3.cache_breakpoints.clear();
    r3.ids[384] = 88888;
    RunTurn(session, 3, r3, &cached);
    assert(cached == 384);

    // Turn 4: shares 512 tokens -> hits periodic checkpoint at 512.
    OpenRequest r4 = r1;
    r4.cache_breakpoints.clear();
    r4.ids[512] = 77777;
    RunTurn(session, 4, r4, &cached);
    assert(cached == 512);

    // Turn 5: bypass runs unsplit and saves zero checkpoints.
    model.span_lengths.clear();
    const size_t gdp_before = session.GdpCheckpointCountForTest();
    OpenRequest byp = r1;
    for (int& t : byp.ids) t += 50000;
    byp.cache_control = "bypass";
    RunTurn(session, 5, byp, &cached);
    assert(cached == 0);
    assert(model.span_lengths.size() == 1 && model.span_lengths[0] == 700);
    assert(session.GdpCheckpointCountForTest() == gdp_before);

    // Resident gdp_lru_ promotion: shared prefix survives a burst of mid-prefill checkpoints.
    {
      HotPathPagedMock lru_model;
      NemoPagedOptions lru_opts;
      lru_opts.kv_pool_pages = 128;
      // 128 MiB holds 4 x ~30.19 MiB GDP checkpoints.
      NemoSession lru_sess(lru_model, 4096, true, 128, true, 2, {}, lru_opts);
      auto make_req = [](int base, size_t len) {
        OpenRequest r;
        r.ids.resize(len);
        for (size_t i = 0; i < len; ++i) r.ids[i] = base + int(i);
        r.max_tokens = 1;
        r.default_stop = false;
        return r;
      };
      const auto shared_a = make_req(1000, 128);
      RunTurn(lru_sess, 1, shared_a);           // [A]
      RunTurn(lru_sess, 2, make_req(2000, 64)); // [A, B]
      RunTurn(lru_sess, 3, make_req(3000, 64)); // [A, B, C]
      RunTurn(lru_sess, 4, make_req(4000, 64)); // [A, B, C, D]
      // Hit A -> must promote A to MRU [B, C, D, A].
      auto hit_a = shared_a;
      hit_a.ids.push_back(99991);
      auto ev1 = lru_sess.Open(5, hit_a);
      assert(ev1.front().cached_tokens == 128);
      lru_sess.Close(5);
      // Burst 2 new checkpoints E, F -> evicts B, C; A must survive.
      RunTurn(lru_sess, 6, make_req(5000, 64));
      RunTurn(lru_sess, 7, make_req(6000, 64));
      auto hit_a2 = shared_a;
      hit_a2.ids.push_back(99992);
      auto ev2 = lru_sess.Open(8, hit_a2);
      assert(ev2.front().cached_tokens == 128);
      lru_sess.Close(8);
    }

    // CRUCIBLE_EXACT=1: positive interval fails closed; cache_breakpoints runs unsplit with zero mid-prefill captures.
    setenv("CRUCIBLE_EXACT", "1", 1);
    {
      bool threw = false;
      try {
        SpanSpyMock bad_m;
        NemoPagedOptions bad_opts;
        bad_opts.kv_pool_pages = 32;
        bad_opts.prefill_checkpoint_interval = 128;
        NemoSession bad_s(bad_m, 4096, true, 256, true, 2, {}, bad_opts);
      } catch (const std::exception&) {
        threw = true;
      }
      assert(threw);

      SpanSpyMock exact_m;
      NemoPagedOptions exact_opts;
      exact_opts.kv_pool_pages = 64;
      exact_opts.prefill_checkpoint_interval = 0;
      NemoSession exact_s(exact_m, 4096, true, 256, true, 2, {}, exact_opts);
      OpenRequest er;
      er.ids.resize(700);
      std::iota(er.ids.begin(), er.ids.end(), 100);
      er.max_tokens = 1;
      er.default_stop = false;
      er.cache_breakpoints = {260, 520};
      RunTurn(exact_s, 1, er);
      assert(exact_m.span_lengths.size() == 1 && exact_m.span_lengths[0] == 700);
      // Mid-prefill checkpoints at 256 and 512 were NOT saved.
      OpenRequest er2 = er;
      er2.cache_breakpoints.clear();
      er2.ids[260] = 54321;
      int exact_cached = 0;
      RunTurn(exact_s, 2, er2, &exact_cached);
      assert(exact_cached == 0);
    }
    unsetenv("CRUCIBLE_EXACT");
    std::puts("NemoChonk prefill checkpoints, LRU promotion, and exact-mode tests passed");
  }
  {
    // Native prefill StateTenant & SpillIdentityKey isolation: empty tag is identity; distinct tags isolate cleanly.
    const crucible::StateTenant base{};
    assert(NemoNativePrefillTenant(base, "") == base);
    const auto t_all = NemoNativePrefillTenant(base, "all");
    const auto t_fp32 = NemoNativePrefillTenant(base, "fp32_gdp");
    const auto t_mx8 = NemoNativePrefillTenant(base, "mx8");
    assert(t_all != base && t_fp32 != base && t_mx8 != base);
    assert(t_all != t_fp32 && t_all != t_mx8 && t_fp32 != t_mx8);
    const auto t_ablate = crucible::AblatedTenant(base);
    assert(NemoNativePrefillTenant(t_ablate, "all") != t_all);

    struct NativeTagMock final : HotPathPagedMock {
      std::string tag;
      explicit NativeTagMock(std::string t) : tag(std::move(t)) {}
      std::string_view NativePrefillTag() const override { return tag; }
      std::string SpillIdentityKey(bool draft) const override {
        return trunk::FormatSpillIdentityKey({"mock", false, draft, false, false, {}, false, {}, true, {}, tag, {}});
      }
    };
    const auto key_off = trunk::FormatSpillIdentityKey(
        {"/ckpt", false, false, false, false, {}, false, {}, true, "abc", trunk::NativePrefillTag(trunk::NativePrefill::kOff), {}});
    const auto key_default_non_exact = trunk::FormatSpillIdentityKey(
        {"/ckpt", false, false, false, false, {}, false, {}, true, "abc",
         trunk::NativePrefillTag(trunk::ParseOption(nullptr, false).native_prefill), {}});
    const auto key_explicit_off = trunk::FormatSpillIdentityKey(
        {"/ckpt", false, false, false, false, {}, false, {}, true, "abc",
         trunk::NativePrefillTag(trunk::ParseOption("native_prefill=off", false).native_prefill), {}});
    const auto key_all = trunk::FormatSpillIdentityKey(
        {"/ckpt", false, false, false, false, {}, false, {}, true, "abc", trunk::NativePrefillTag(trunk::NativePrefill::kAll), {}});
    const auto key_mx8 = trunk::FormatSpillIdentityKey(
        {"/ckpt", false, false, false, false, {}, false, {}, true, "abc", trunk::NativePrefillTag(trunk::NativePrefill::kMx8), {}});
    const auto key_fp32 = trunk::FormatSpillIdentityKey(
        {"/ckpt", false, false, false, false, {}, false, {}, true, "abc", trunk::NativePrefillTag(trunk::NativePrefill::kAllFp32Gdp), {}});
    assert(key_off.find("|native_prefill=") == std::string::npos);
    assert(key_default_non_exact == key_all);
    assert(key_explicit_off == key_off);
    assert(key_all.find("|native_prefill=all") != std::string::npos);
    assert(key_mx8.find("|native_prefill=mx8") != std::string::npos);
    assert(key_fp32.find("|native_prefill=fp32_gdp") != std::string::npos);
    assert(key_off != key_all && key_all != key_mx8 && key_all != key_fp32);
    NativeTagMock m_stock(""), m_native("all");
    assert(m_stock.SpillIdentityKey(false) != m_native.SpillIdentityKey(false));
    NemoPagedOptions opts;
    opts.kv_pool_pages = 32;
    NemoSession s_stock(m_stock, 256, false, 64, true, 1, {}, opts);
    NemoSession s_native(m_native, 256, false, 64, true, 1, {}, opts);
    OpenRequest r;
    r.ids.resize(70);
    std::iota(r.ids.begin(), r.ids.end(), 10);
    r.max_tokens = 1;
    r.default_stop = false;
    (void)RunTurn(s_stock, 1, r);
    (void)RunTurn(s_native, 1, r);
    assert(s_stock.PagePool()->PlanPrefix(base, r.ids).matched_nodes.size() == 1);
    assert(s_stock.PagePool()->PlanPrefix(t_all, r.ids).matched_nodes.empty());
    assert(s_native.PagePool()->PlanPrefix(t_all, r.ids).matched_nodes.size() == 1);
    assert(s_native.PagePool()->PlanPrefix(base, r.ids).matched_nodes.empty());
    std::puts("NemoChonk native prefill StateTenant and SpillIdentityKey isolation test passed");
  }
  {
    // Part A warm-serve overhead tests:
    // (1) Off-grid prompts with mid-pass checkpoint fusion run in one Prefill span (no grid split).
    // (2) Deferred prompt capture skips ExtractGdpCheckpoint during PrefillOne and Decode Step 1, then flushes
    //     from PromptBank on Step 2 or Release/Open so regenerates hit the exact prompt state.
    // (3) Silent [THINK] Token 0 opener skips speculation on Step 1 (root-only Target(1)), restores spec on Step 2,
    //     and preserves CRUCIBLE_EXACT=1 behavior.
    // (4) HostCheckpointStore recycles superseded GDP buffers with zero leaked bytes, and M1: a failing refresh
    //     extract preserves the previously stored grid checkpoint.
    struct WarmSpyMock final : HotPathPagedMock {
      std::vector<int> span_lengths;
      std::vector<int> step_depths;
      std::vector<size_t> step_lookups;
      int extract_live_calls = 0;
      int extract_prompt_calls = 0;
      int extract_mid_calls = 0;
      int save_prompt_calls = 0;
      bool rebase = true;
      bool emit_think_first = false;
      bool fail_live_extract = false;
      int active_mid_row = 0;
      uint32_t saved_mid_state = 0;
      int saved_mid_end = 0;
      bool saved_mid_valid = false;
      std::array<std::vector<uint8_t>, kMaxSlots> saved_prompt_bank;
      int PassRows() const override { return 4096; }
      bool NeedsRebase() const override { return rebase; }
      bool SupportsMidPassCheckpoint() const override { return true; }
      void SetMidPassCheckpointRow(int row) override { active_mid_row = row > 0 ? row : 0; }
      void SavePrompt() override {
        ++save_prompt_calls;
        HotPathPagedMock::SavePrompt();
        auto& bank = saved_prompt_bank[size_t(selected)];
        bank.resize(crucible::kNemoGdpCheckpointBytes);
        HotPathPagedMock::ExtractGdpCheckpoint(selected, bank.data());
      }
      void ExtractGdpCheckpoint(int slot, uint8_t* dst) override {
        ++extract_live_calls;
        if (fail_live_extract) throw std::runtime_error("injected extract failure");
        HotPathPagedMock::ExtractGdpCheckpoint(slot, dst);
      }
      void ExtractMidPassCheckpoint(int slot, uint8_t* dst) override {
        assert(slot == selected && saved_mid_valid && dst != nullptr);
        std::memcpy(dst, &saved_mid_state, sizeof(saved_mid_state));
        std::memcpy(dst + 4, &saved_mid_end, sizeof(saved_mid_end));
        saved_mid_valid = false;
        ++extract_mid_calls;
      }
      bool ExtractPromptGdpCheckpoint(int slot, uint8_t* dst) override {
        ++extract_prompt_calls;
        const auto& bank = saved_prompt_bank[size_t(slot)];
        if (bank.size() != crucible::kNemoGdpCheckpointBytes) return false;
        std::memcpy(dst, bank.data(), bank.size());
        return true;
      }
      void Prefill(std::span<const int> ids, int pos, int logits, bool mtp) override {
        span_lengths.push_back(int(ids.size()));
        saved_mid_valid = false;
        if (active_mid_row > 0 && active_mid_row < int(ids.size())) {
          HotPathPagedMock::Prefill(ids.first(size_t(active_mid_row)), pos, 0, mtp);
          saved_mid_state = banks[selected].state;
          saved_mid_end = banks[selected].end;
          saved_mid_valid = true;
          HotPathPagedMock::Prefill(ids.subspan(size_t(active_mid_row)), pos + active_mid_row, logits, mtp);
        } else {
          HotPathPagedMock::Prefill(ids, pos, logits, mtp);
        }
        if (emit_think_first && logits > 0) banks[selected].greedy[0] = kThinkStart;
      }
      void DecodeBatch(std::span<const DecodeRow> rows, const AcceptRows& accept) override {
        for (const auto& r : rows) {
          step_depths.push_back(r.depth);
          step_lookups.push_back(r.lookup.size());
        }
        HotPathPagedMock::DecodeBatch(rows, accept);
      }
    };

    // (1) + (2) + (3): 540-token thinking prompt runs in ONE Prefill span (fusing grid=512), defers off-grid
    // prompt capture until Step 2, and uses root-only depth=0 / lookup=0 on the silent [THINK] opener step.
    WarmSpyMock spy;
    spy.emit_think_first = true;
    NemoPagedOptions opts;
    opts.kv_pool_pages = 64;
    NemoSession sess(spy, 4096, true, 512, true, 1, {}, opts);
    OpenRequest r;
    r.ids.resize(540);
    std::iota(r.ids.begin(), r.ids.end(), 1000);
    r.ids.back() = kEndInst;
    r.max_tokens = 12;
    r.spec = 3;
    r.lookup = 7;
    r.lookup_min = 3;
    r.default_stop = false;
    r.phases.in_thinking = true;
    r.phases.think_end_id = kThinkEnd;
    sess.Open(1, r);
    const auto ev_pre = sess.PrefillBatch({1});
    assert(ev_pre.size() == 1 && ev_pre[0].token == kThinkStart);
    assert(spy.span_lengths == (std::vector<int>{540}));  // Single unsplit 540-token pass!
    assert(spy.save_prompt_calls == 1);
    assert(spy.extract_mid_calls == 1);
    assert(spy.extract_live_calls == 0 && spy.extract_prompt_calls == 0);  // Off-grid prompt capture deferred!

    // Step 1: silent [THINK] opener -> depth=0 and no lookup, still no prompt capture flush!
    (void)sess.VerifyStep({1});
    assert(spy.step_depths.size() == 1 && spy.step_depths[0] == 0 && spy.step_lookups[0] == 0);
    assert(spy.extract_live_calls == 0 && spy.extract_prompt_calls == 0);

    // Step 2: flushes deferred prompt capture from PromptBank and restores full spec depth=3!
    (void)sess.VerifyStep({1});
    assert(spy.extract_prompt_calls == 1 && spy.extract_live_calls == 0);
    assert(spy.step_depths.size() == 2 && spy.step_depths[1] == 3);
    sess.Close(1);

    // Regenerate must hit all 540 tokens from the deferred prompt-bank capture!
    const auto ev_regen = sess.Open(2, r);
    assert(ev_regen.front().cached_tokens == 540);
    sess.Close(2);

    // M1 regression: a failing refresh extract on a grid-aligned prompt must leave the existing grid checkpoint intact.
    {
      WarmSpyMock m1_spy;
      NemoSession m1_sess(m1_spy, 4096, true, 512, true, 1, {}, opts);
      OpenRequest r_grid = r;
      r_grid.ids.resize(512);
      r_grid.max_tokens = 1;
      (void)RunTurn(m1_sess, 1, r_grid);
      assert(m1_sess.GdpCheckpointCountForTest() == 1);
      const size_t before_bytes = m1_sess.HostCheckpointBytesForTest();
      assert(before_bytes >= crucible::kNemoGdpCheckpointBytes);
      r_grid.cache_control = "refresh";
      m1_spy.fail_live_extract = true;
      bool threw = false;
      try {
        m1_sess.Open(2, r_grid);
        (void)m1_sess.PrefillBatch({2});
      } catch (const std::runtime_error&) {
        threw = true;
      }
      assert(threw);
      assert(m1_sess.GdpCheckpointCountForTest() == 1);
      assert(m1_sess.HostCheckpointBytesForTest() == before_bytes);
    }

    // Multi-turn supersede recycles checkpoint buffers cleanly while keeping bounded memory.
    OpenRequest mt = r;
    for (int t = 0; t < 4; ++t) {
      for (int k = 0; k < 36; ++k) mt.ids.push_back(2000 + t * 37 + k);
      mt.ids.push_back(kEndInst);
      mt.max_tokens = 4;
      const auto rep = RunTurn(sess, uint64_t(10 + t), mt);
      mt.ids.insert(mt.ids.end(), rep.begin(), rep.end());
    }
    // Request 1's sibling reply branch (1) + latest turn prompt & reply on mt's lineage (2) = 3 total.
    assert(sess.OffGridCheckpointCountForTest() == 3);
    assert(sess.HostCheckpointBytesForTest() <= (256ULL << 20));

    // CRUCIBLE_EXACT=1 keeps normal spec depth on Step 1.
    setenv("CRUCIBLE_EXACT", "1", 1);
    {
      WarmSpyMock ex_spy;
      ex_spy.emit_think_first = true;
      ex_spy.rebase = false;
      NemoSession ex_sess(ex_spy, 4096, true, 512, true, 1, {}, opts);
      ex_sess.Open(1, r);
      (void)ex_sess.PrefillBatch({1});
      (void)ex_sess.VerifyStep({1});
      assert(ex_spy.step_depths.size() == 1 && ex_spy.step_depths[0] == 3);
      ex_sess.Close(1);
    }
    unsetenv("CRUCIBLE_EXACT");
    std::puts("NemoChonk Part A warm-serve overhead tests passed");
  }
  {
    // DRY-only thinking loop guard and grammar screening certification + lazy Readout fallback.
    struct CertModel final : Fake {
      Race race{};
      Packet packet{};
      std::array<float, 16> logits{};
      int logit_calls = 0;
      void SetRace(Race r) override { race = r; }
      const Packet* Candidates(int) const override { return &packet; }
      void Target(std::span<const int>, int, int) override {}
      void Rollback(std::span<const int>, int) override {}
      std::span<const float> Logits(int) override {
        ++logit_calls;
        return logits;
      }
    };
    struct ForbidOne final : crucible::GrammarState {
      int banned = -1;
      explicit ForbidOne(int b) : banned(b) {}
      bool Accept(int token) override { return token != banned; }
      void Rollback(int) override {}
      void FillMask(std::span<uint32_t> words) override {
        std::fill(words.begin(), words.end(), ~0u);
        if (banned >= 0 && size_t(banned / 32) < words.size()) words[banned / 32] &= ~(1u << (banned % 32));
      }
      bool Terminated() const override { return false; }
    };

    // 1. Greedy + DRY: certified unpenalized winner skips Logits(), penalized winner falls back.
    {
      CertModel cm;
      cm.logits.fill(-20.f);
      cm.logits[5] = 0.f;
      cm.logits[6] = -1.f;
      cm.greedy.fill(5);
      NemoSession sess(cm, 64, false);
      OpenRequest r;
      r.ids = {1, 2, 3, 4};
      r.default_stop = false;
      r.temperature = 0;
      crucible::sampling::Options dry_opt;
      dry_opt.temperature = 0;
      dry_opt.dry_multiplier = 2.0;
      dry_opt.dry_allowed_length = 2;
      dry_opt.dry_range = 64;
      r.phases.output_sampling = dry_opt;
      r.max_tokens = 10;
      sess.Open(1, r);
      assert(cm.race.screen && cm.race.temperature == 0);
      auto ev = sess.PrefillBatch({1});
      assert(ev.back().token == 5 && cm.logit_calls == 0);
      // Emit 10, 11, 5, 9, 10, 11 so no intermediate token has a length-2 repeat, then [10, 11] -> 5 triggers DRY.
      for (int tok : {10, 11, 5, 9, 10, 11}) {
        cm.logits.fill(-20.f);
        cm.logits[tok] = 0.f;
        cm.greedy.fill(tok);
        ev = sess.Step({1});
        assert(ev.back().token == tok && cm.logit_calls == 0);
      }
      cm.logits.fill(-20.f);
      cm.logits[5] = 0.f;
      cm.logits[6] = -0.5f;
      cm.greedy.fill(5);
      ev = sess.Step({1});
      // DRY penalizes token 5 by 2.0 -> -2.0 < -0.5, so token 6 wins via lazy Logits() fallback.
      assert(ev.back().token == 6 && cm.logit_calls == 1);
      sess.Close(1);
    }

    // 2. Sampled min-p + DRY + grammar: certified packet skips Logits(), masked/penalized max falls back.
    {
      auto make_vocab = [](int banned) {
        return [banned](const crucible::ConstraintSpec&) {
          return std::make_shared<crucible::Constraint>(std::make_unique<ForbidOne>(banned), 16, 2, false);
        };
      };
      // 2a. Legal unpenalized argmax -> certified, 0 Logits() calls, bit-exact with ChoosePenalized.
      CertModel cm;
      cm.logits.fill(-20.f);
      cm.logits[5] = 0.f;
      cm.logits[6] = -1.f;
      cm.logits[7] = -2.f;
      cm.logits[8] = -9.f;
      cm.packet.count = 3;
      cm.packet.items[0] = {7, -2.f};
      cm.packet.items[1] = {5, 0.f};
      cm.packet.items[2] = {6, -1.f};
      NemoSession sess(cm, 64, false, 0, false, 1, make_vocab(7));
      OpenRequest r;
      r.ids = {1, 2};
      r.default_stop = true;
      r.temperature = 1.0;
      r.min_p = 0.005;
      r.max_tokens = 2;
      r.constraint = crucible::ConstraintSpec{"json_schema", "{}", false};
      for (uint64_t seed = 0; seed < 64; ++seed) {
        r.seed = seed;
        crucible::sampling::Options opt{1.0, 0, 1.0, 0.005, seed};
        opt.dry_multiplier = 2.0;
        opt.dry_allowed_length = 2;
        opt.dry_range = 64;
        r.phases.output_sampling = opt;
        cm.logit_calls = 0;
        sess.Open(1, r);
        assert(cm.race.screen && cm.race.temperature == 1.0);
        auto ev = sess.PrefillBatch({1});
        assert(cm.logit_calls == 0);
        crucible::Constraint ref_c(std::make_unique<ForbidOne>(7), 16, 2, false);
        auto hist = crucible::sampling::RequestPenalties(r.ids, opt, 16);
        const int expected = crucible::ChoosePenalized(ref_c, cm.logits, opt, hist, r.ids.size());
        assert(ev.back().token == expected);
        sess.Close(1);
      }

      // 2b. Forbidden argmax (banned == 5) -> eff_peak != raw_peak -> lazy Logits() fallback.
      CertModel cm2;
      cm2.logits = cm.logits;
      cm2.packet = cm.packet;
      NemoSession sess2(cm2, 64, false, 0, false, 1, make_vocab(5));
      crucible::sampling::Options opt2{1.0, 0, 1.0, 0.005, 99};
      opt2.dry_multiplier = 2.0;
      opt2.dry_allowed_length = 2;
      opt2.dry_range = 64;
      r.seed = 99;
      r.phases.output_sampling = opt2;
      sess2.Open(1, r);
      auto ev2 = sess2.PrefillBatch({1});
      assert(cm2.logit_calls == 1);
      crucible::Constraint ref_c2(std::make_unique<ForbidOne>(5), 16, 2, false);
      auto hist2 = crucible::sampling::RequestPenalties(r.ids, opt2, 16);
      assert(ev2.back().token == crucible::ChoosePenalized(ref_c2, cm2.logits, opt2, hist2, r.ids.size()));
      sess2.Close(1);
    }
    std::puts("NemoChonk DRY and grammar screen certification test passed");
  }
  {
    // Mid-pass grid checkpoint fusion: warm multi-turn crossing a 64-token page grid runs ONE prefill span
    // instead of splitting into [cursor..grid) + [grid..end), while capturing bit-exact grid GDP state.
    struct MidPassSpyMock final : HotPathPagedMock {
      std::vector<int> span_lengths;
      std::vector<int> mid_rows;
      int active_mid_row = 0;
      uint32_t saved_mid_state = 0;
      int saved_mid_end = 0;
      bool saved_mid_valid = false;
      int mid_extracts = 0;

      bool SupportsMidPassCheckpoint() const override { return true; }
      void SetMidPassCheckpointRow(int row) override { active_mid_row = row > 0 ? row : 0; }
      void Prefill(std::span<const int> ids, int pos, int rows, bool mtp) override {
        span_lengths.push_back(int(ids.size()));
        mid_rows.push_back(active_mid_row);
        auto& b = banks[selected];
        assert(b.end == pos);
        saved_mid_valid = false;
        if (active_mid_row > 0 && active_mid_row < int(ids.size())) {
          b.Prefill(ids.first(size_t(active_mid_row)), pos, 0, mtp);
          saved_mid_state = b.state;
          saved_mid_end = b.end;
          saved_mid_valid = true;
          b.Prefill(ids.subspan(size_t(active_mid_row)), pos + active_mid_row, rows, mtp);
        } else {
          b.Prefill(ids, pos, rows, mtp);
        }
      }
      void ExtractMidPassCheckpoint(int slot, uint8_t* dst) override {
        assert(slot == selected && saved_mid_valid && dst != nullptr);
        std::memcpy(dst, &saved_mid_state, sizeof(saved_mid_state));
        std::memcpy(dst + 4, &saved_mid_end, sizeof(saved_mid_end));
        saved_mid_valid = false;
        ++mid_extracts;
      }
    };

    MidPassSpyMock m_fused;
    HotPathPagedMock m_ref;
    NemoPagedOptions opts;
    opts.kv_pool_pages = 64;
    NemoSession s_fused(m_fused, 2048, true, 256, true, 2, {}, opts);
    NemoSession s_ref(m_ref, 2048, true, 256, true, 2, {}, opts);

    // Turn 1: prime off-grid prefix of 208 tokens (3*64 + 16).
    OpenRequest t1;
    t1.ids.resize(208);
    std::iota(t1.ids.begin(), t1.ids.end(), 100);
    t1.max_tokens = 1;
    t1.default_stop = false;
    const auto out1_f = RunTurn(s_fused, 1, t1);
    const auto out1_r = RunTurn(s_ref, 1, t1);
    assert(out1_f == out1_r);
    // Turn 1 itself fused its trailing grid (192) into a single 208-token pass!
    assert(m_fused.span_lengths.size() == 1 && m_fused.span_lengths[0] == 208);
    assert(m_fused.mid_rows[0] == 192 && m_fused.mid_extracts == 1);

    // Turn 2: warm append of 400 tokens (208 -> 608; grid = 576, cut = 368, tail = 32, within mock PassRows=512).
    m_fused.span_lengths.clear();
    m_fused.mid_rows.clear();
    m_fused.mid_extracts = 0;
    OpenRequest t2 = t1;
    t2.ids.resize(608);
    std::iota(t2.ids.begin() + 208, t2.ids.end(), 5000);
    int cached_f = 0, cached_r = 0;
    const auto out2_f = RunTurn(s_fused, 2, t2, &cached_f);
    const auto out2_r = RunTurn(s_ref, 2, t2, &cached_r);
    assert(cached_f == 208 && cached_r == 208);
    assert(out2_f == out2_r);
    assert(m_fused.span_lengths.size() == 1 && m_fused.span_lengths[0] == 400);
    assert(m_fused.mid_rows[0] == 368 && m_fused.mid_extracts == 1);

    // Turn 3: branch right after grid=576 -> must hit the fused grid checkpoint at 576 with identical state!
    OpenRequest t3 = t2;
    t3.ids[576] = 99999;
    int cached3_f = 0, cached3_r = 0;
    const auto out3_f = RunTurn(s_fused, 3, t3, &cached3_f);
    const auto out3_r = RunTurn(s_ref, 3, t3, &cached3_r);
    assert(cached3_f == 576 && cached3_r == 576);
    assert(out3_f == out3_r);
    assert(m_fused.banks[m_fused.selected].state == m_ref.banks[m_ref.selected].state);

    // Turn 4 (H1 regression): restore 248 tokens, append 16 tokens to reach 264 across grid=256,
    // then branch at 256 and confirm saved bank, anchor, and output match an explicit split.
    OpenRequest s1;
    s1.ids.resize(248);
    std::iota(s1.ids.begin(), s1.ids.end(), 8000);
    s1.max_tokens = 1;
    s1.default_stop = false;
    assert(RunTurn(s_fused, 4, s1) == RunTurn(s_ref, 4, s1));
    m_fused.span_lengths.clear();
    m_fused.mid_rows.clear();
    m_fused.mid_extracts = 0;
    OpenRequest s2 = s1;
    s2.ids.resize(264);
    std::iota(s2.ids.begin() + 248, s2.ids.end(), 9000);
    int cs_f = 0, cs_r = 0;
    assert(RunTurn(s_fused, 5, s2, &cs_f) == RunTurn(s_ref, 5, s2, &cs_r));
    assert(cs_f == 248 && cs_r == 248);
    assert(m_fused.span_lengths.size() == 1 && m_fused.span_lengths[0] == 16);
    assert(m_fused.mid_rows[0] == 8 && m_fused.mid_extracts == 1);
    OpenRequest s3 = s2;
    s3.ids[256] = 77777;
    int cb_f = 0, cb_r = 0;
    assert(RunTurn(s_fused, 6, s3, &cb_f) == RunTurn(s_ref, 6, s3, &cb_r));
    assert(cb_f == 256 && cb_r == 256);
    assert(m_fused.banks[m_fused.selected].state == m_ref.banks[m_ref.selected].state);
    std::puts("NemoChonk mid-pass grid checkpoint fusion test passed");
  }
}
