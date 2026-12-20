// SPDX-License-Identifier: Apache-2.0
// Exercise every physical leaf against scalar decode. Synthetic tokens only.
#include "../../engine/gfx1151/runtime_memory_policy.h"
#include "../../engine/model/nemochonk/forward.h"
#include <cstdio>
#include <cstring>

namespace {
using namespace crucible::nemochonk;

void Exercise(Network& net,int pos,MoeRoute route={}) {
  std::vector<int> prefix(pos,1460);
  prefix.front()=1;
  net.Reset();
  net.SetRace({1.,std::log(.005)-1e-6,42,true});
  net.Prefill(prefix,0,1,true);
  std::vector<uint8_t> saved(net.SnapshotBytes(pos,true));
  net.Transfer(pos,saved.data(),false,true);
  auto restore=[&] {
    net.Transfer(pos,saved.data(),true,true);
    net.Readout();
  };
  int rows=0,commits=0;
  struct Case { int count; TreeFork fork; };
  auto two_branch = []() {
    TreeFork f;
    f.branched = true;
    // [0 -> 1 -> 2 -> 3] + [0 -> 4 -> 5]
    f.parent[4] = 0;
    f.parent[5] = 4;
    return f;
  }();
  auto wide_two_branch = []() {
    TreeFork f;
    f.branched = true;
    // [0 -> 1 -> 2] + [0 -> 3 -> 4] + [1 -> 5]
    f.parent[3] = 0;
    f.parent[4] = 3;
    f.parent[5] = 1;
    return f;
  }();
  const Case cases[] = {
      {3, TreeFork::Legacy(0,2)},
      {4, TreeFork::Legacy(0,3)},
      {4, TreeFork::Legacy(1,3)},
      {6, TreeFork::Legacy(0,4,1)},
      {7, TreeFork::Legacy(1,5,0)},
      {8, TreeFork::Legacy(0,6,1)},
      {8, TreeFork::Legacy(1,6,0)},
      {6, two_branch},
      {6, wide_two_branch},
  };
  for (const auto& [count, fork] : cases) {
    TreeWindow window{{1032,1050,1043,1418,1034,1055,1077,1110},count,fork};
    const auto input=window.Input();
    for (int last=-1;last<window.count;++last) {
      restore();
      // The first draft always writes the KV row at pos-1. Later draft
      // predictions can be wrong. Force both accepted and rejected siblings.
      net.Propose(input[0],pos,3);
      std::vector<float> raw;
      struct Cancel {};
      try {
        net.VerifyTree(pos,window,route,[&](int,int,std::span<const int> tokens,TreeFork plan) {
          Require(plan==fork && tokens.size()==input.size(),"tree changed");
          if (last<0) throw Cancel{};
          for (int j=0;j<window.count;++j) {
            auto row=net.Logits(j);
            raw.insert(raw.end(),row.begin(),row.end());
          }
          return last+1;
        });
        Require(last>=0,"tree ignored cancellation");
      } catch (const Cancel&) {
        Require(last<0 && !net.LogitRows(),"cancelled tree exposed logits");
        std::vector<uint8_t> cancelled(saved.size());
        net.Transfer(pos,cancelled.data(),false,true);
        Require(cancelled==saved,"cancelled tree changed the live prefix");
        continue;
      }
      int8_t path[kTreeMaxRows];
      const int kept=fork.Path(last,path)+1;
      Require(net.LogitRows()==kept,"rejected row visible");
      std::vector<uint8_t> expected(net.SnapshotBytes(pos+kept,true)),actual(expected.size());
      net.Transfer(pos+kept,actual.data(),false,true);
      auto check=[&](int j,int row) {
        const auto logits=net.Logits(row);
        if (std::memcmp(raw.data()+j*kVocab,logits.data(),kVocab*sizeof(float))) {
          std::fprintf(stderr,"pos=%d k=%d count=%d last=%d physical=%d logical=%d\n",
                       pos,route.top_k,count,last,j,row);
          throw std::runtime_error("tree logit mismatch");
        }
      };
      for (int j=0;j<kept;++j) check(path[j],j);
      restore();
      for (int j=0;j<kept;++j) {
        const int index=path[j];
        auto token=input.subspan(index,1);
        auto target=[&] { net.Target(token,pos+j,1); };
        if (route.top_k==kTop) target();
        else net.WithRoutes({&route,1},target);
        net.Commit(token,pos+j,true);
        check(index,0);
        ++rows;
      }
      net.Transfer(pos+kept,expected.data(),false,true);
      Require(actual==expected,"tree left a different GDP, anchor, KV or index prefix");
      ++commits;
    }
  }
  std::printf("pos=%d k=%d rows=%d commits=%d full-logit and full-state parity\n",pos,route.top_k,rows,commits);
}
}  // namespace

int main(int argc,char** argv) {
  if (argc!=2) return 2;
  try {
    Require(crucible::SetRuntimeMemoryDefaults(),"cannot configure HIP memory defaults");
    Require(!crucible::NumericsExact(),"use default numerics for the sampled tree test");
    Network net(argv[1],4096);
    net.Configure(1,false);
    // Cross a 64-entry index page and the first sparse-selection boundary.
    for (int pos:{62,2046,2110}) Exercise(net,pos);
    Exercise(net,62,{12,false});
    Exercise(net,2046,{32,true});
  } catch (const std::exception& e) {
    std::fprintf(stderr,"tree: %s\n",e.what());
    return 1;
  }
}
